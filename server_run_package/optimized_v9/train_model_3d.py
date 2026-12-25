"""Train on paired WEDGE endpoints. Use baseline/ for the original experiment."""
import csv
import math
import time
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
import torch.nn.functional as F
import trimesh

from target_reference import prepare_reference
from convex_reference import add_convex_reference
from concave_reference import build_reference
from config import Files, General, MeshGeneration as Mesh, PINN, Training as Train
from utils import SmoothHashPINN, WallDistance, calculate_f_d, mixed_field, smooth_loss


def paired_surfaces(path):
    grid = pv.read(path)
    if not isinstance(grid, pv.UnstructuredGrid) or pv.CellType.WEDGE not in grid.celltypes:
        raise ValueError("Expected a single WEDGE layer")
    cells = grid.cells_dict[pv.CellType.WEDGE]
    inner, outer = cells[:, :3], cells[:, 3:]
    wall_ids, first, inverse = np.unique(inner.ravel(), return_index=True, return_inverse=True)
    outer_ids = outer.ravel()[first]
    faces = inverse.reshape(-1, 3)
    if (not np.array_equal(outer_ids[faces], outer)
            or len(np.unique(outer_ids)) != len(wall_ids)
            or np.intersect1d(wall_ids, outer_ids).size):
        raise ValueError("Expected one-to-one, disjoint inner/outer vertex IDs in a single WEDGE layer")
    wall, end = (np.asarray(grid.points[ids], dtype=np.float64) for ids in (wall_ids, outer_ids))
    center = (wall.min(0) + wall.max(0)) * .5
    scale = np.linalg.norm(np.ptp(wall, axis=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid wall extent")
    wall, end = (wall - center) / scale, (end - center) / scale
    edges = end - wall
    lengths = np.linalg.norm(edges, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
        raise ValueError("Invalid or zero WEDGE growth edge")
    targets = edges / lengths[:, None]
    mesh = trimesh.Trimesh(vertices=wall, faces=faces, process=False)
    mesh.fix_normals(multibody=True)
    # Also orient open patches and internal walls using local extrusion directions.
    for component in trimesh.graph.connected_components(
            mesh.face_adjacency, nodes=np.arange(len(faces)), min_len=1):
        ids = np.asarray(component)
        align = np.einsum("ij,ij->i", mesh.face_normals[ids], targets[mesh.faces[ids]].mean(1))
        if np.median(align) < 0:
            mesh.faces[ids] = mesh.faces[ids, ::-1]
    normals = np.array(mesh.vertex_normals)
    if not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) < .99):
        raise ValueError("Undefined wall normals; inspect degenerate triangles")
    return mesh, normals, end, targets, center, scale, wall_ids, outer_ids


def feature_mask(faces, normals, targets):
    # Both sharp geometry and intentional departures from the wall normal matter.
    threshold = math.cos(math.radians(Train.FEATURE_ANGLE_DEG))
    mask = np.einsum("ij,ij->i", normals, targets) < threshold
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    for field in (normals, targets):
        sharp = np.einsum("ij,ij->i", field[i], field[j]) < threshold
        mask[i[sharp]] = True
        mask[j[sharp]] = True
    return mask


def batch_counts(n, features):
    if not (0 < Train.OUTER_BATCH_RATIO <= 1 and 0 <= Train.OUTER_FEATURE_FRACTION < 1
            and 0 < Train.OUTER_BATCH_MIN <= Train.OUTER_BATCH_MAX):
        raise ValueError("Invalid outer sampling parameters")
    size = min(n, Train.OUTER_BATCH_MAX, max(Train.OUTER_BATCH_MIN,
                                            math.ceil(n * Train.OUTER_BATCH_RATIO)))
    extra = min(features, int(size * Train.OUTER_FEATURE_FRACTION)) if size < n else 0
    return size - extra, extra


def outer_batches(mask, device):
    # Each shuffled sweep covers every vertex. Feature slots intentionally resample
    # from a separate population, so a feature may have double weight in one step.
    n = len(mask)
    feature_ids = torch.as_tensor(np.flatnonzero(mask), device=device)
    regular, extra = batch_counts(n, len(feature_ids))
    print(f"Outer: vertices={n}, features={len(feature_ids)}, regular={regular}, "
          f"extra_features={extra}, sweep_steps={math.ceil(n / regular)}")
    if regular == n:
        while True:
            yield slice(None)
    while True:
        order = torch.randperm(n, device=device)
        for batch in order.split(regular):
            if len(batch) < regular:
                batch = torch.cat((batch, order[:regular - len(batch)]))
            if extra:
                picks = torch.randperm(len(feature_ids), device=device)[:extra]
                batch = torch.cat((batch, feature_ids[picks]))
            yield batch


def near_limit(wall, end):
    """Fraction of each guide edge inside the requested total path length."""
    heights = Mesh.FIRST_LAYER_THICKNESS * Mesh.GROWTH_RATE ** np.arange(Mesh.REFERENCE_LAYERS)
    if not len(heights) or not np.isfinite(heights).all() or np.any(heights <= 0):
        raise ValueError("Invalid layer settings")
    return np.minimum(1.0, heights.sum() / np.linalg.norm(end - wall, axis=1))


def distance_table(wall, end, outer_distance, locator, intervals):
    """Sample true nearest-wall distance, not traveled distance along the edge."""
    if intervals < 1:
        raise ValueError("DISTANCE_INTERVALS must be positive")
    table = np.empty((len(wall), intervals + 1), dtype=np.float32)
    table[:, 0], table[:, -1] = 0., outer_distance
    for k in range(1, intervals):
        print(f"Preparing training wall distances {k}/{intervals - 1}", flush=True)
        table[:, k] = locator(wall + (k / intervals) * (end - wall))
    return table


def interpolated_distance(table, ids, fraction):
    pos = fraction * (table.shape[1] - 1)
    j = pos.long().clamp(max=table.shape[1] - 2)
    return torch.lerp(table[ids, j], table[ids, j + 1], pos - j)


def sample_domain(wall, end, limit, generator):
    """Fresh positions on input edges. Repeated IDs get independent fractions."""
    size = Train.DOMAIN_BATCH_SIZE
    ids = torch.randint(len(wall), (size,), device=wall.device, generator=generator)
    s = torch.rand(size, device=wall.device, generator=generator)
    count = int(size * Train.DOMAIN_NEAR_FRACTION)
    s[:count] *= limit[ids[:count]]
    xyz = torch.lerp(wall[ids], end[ids], s[:, None])
    return xyz, ids, s


def direction_loss(field, target, weights):
    # Do not divide by the sum of weights: an all-feature batch should stay weak.
    cosine = F.cosine_similarity(field, target, dim=1).clamp(-1., 1.)
    return ((1 - cosine) * weights).mean()


def validation_points(wall, end, limit, locator):
    """A fixed independent probe, never used in backpropagation."""
    rng = np.random.default_rng(314159)
    size = Train.DOMAIN_CHECK_POINTS
    ids = rng.integers(len(wall), size=size)
    s = rng.random(size)
    count = int(size * Train.DOMAIN_NEAR_FRACTION)
    s[:count] *= limit[ids[:count]]
    xyz = wall[ids] + s[:, None] * (end[ids] - wall[ids])
    return xyz, ids, s, locator(xyz)


@torch.no_grad()
def check_domain(model, check, reference, normals, targets, mask, step, writer):
    xyz, ids, distance = check
    net = model(xyz)
    field = mixed_field(net, reference[ids], calculate_f_d(distance[:, None]))
    smooth = smooth_loss(model, xyz, 2.0 / PINN.HASH_MAX_RES, center=net).item()
    cosine = F.cosine_similarity(field, targets[ids], dim=1)
    angles = torch.rad2deg(torch.acos(cosine.clamp(-1, 1))).cpu().numpy()
    normal_dot = (field * normals[ids]).sum(dim=1).cpu().numpy()
    if not np.isfinite(angles).all() or not math.isfinite(smooth):
        raise FloatingPointError(f"Nonfinite domain metrics at step {step}")
    feature = mask[ids.cpu().numpy()]
    for name, keep in (("all", np.ones(len(angles), dtype=bool)),
                       ("nonfeature", ~feature), ("feature", feature)):
        if keep.any():
            median, p95 = np.percentile(angles[keep], [50, 95])
            backward = int(np.count_nonzero(normal_dot[keep] < 0))
            writer.writerow([step, name, int(keep.sum()), smooth, median, p95, backward])
            if name == "all":
                print(f"Domain check {step}: smooth={smooth:.6g}, guide p95={p95:.2f} deg, "
                      f"backward={backward}/{len(angles)}")


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32, device=General.DEVICE)


def cosine_loss(a, b):
    return (1 - F.cosine_similarity(a, b, dim=1)).mean()


def train(wall, normals, reference, end, targets, mask, weight, limit, table, probe):
    print("Outer f(d)/HYBRID quantiles (min/median/max):",
          np.round(np.percentile(weight.cpu().numpy() / PINN.HYBRID, [0, 50, 100]), 5))
    all_points = np.vstack((wall, end))
    model = SmoothHashPINN(all_points.min(0) - .1, all_points.max(0) + .1, PINN).to(General.DEVICE)
    optimizer = torch.optim.Adam([
        {"params": [model.embeddings], "lr": Train.LR_HASH_EMBEDDING},
        {"params": model.mlp.parameters(), "lr": Train.LR_HASH_NET}
    ], betas=(.9, .99), eps=1e-15)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=.8)
    wall, normals, end, targets, limit = map(tensor, (wall, normals, end, targets, limit))
    reference = tensor(reference)
    domain_rng = torch.Generator(device=wall.device).manual_seed(torch.initial_seed() + 1)
    dir_weights = tensor(np.where(mask, Train.FEATURE_DIR_WEIGHT, 1.0))
    if table is not None:
        table = tensor(table)
    if probe is not None:
        xyz, indices, s, d = probe
        check = tensor(xyz), torch.as_tensor(indices, device=wall.device), tensor(d)
        if table is not None:
            approx = interpolated_distance(table, check[1], tensor(s))
            error = (calculate_f_d(approx) - calculate_f_d(check[2])).abs() / PINN.HYBRID
            print("Domain f(d)/HYBRID interpolation abs error (median/p95/max):",
                  np.percentile(error.cpu().numpy(), [50, 95, 100]))
    batches = outer_batches(mask, General.DEVICE)
    steps = int(Train.EPOCHS * .8)
    if steps < 1:
        raise ValueError("Expected positive training steps")
    print(f"Training on {General.DEVICE}: {steps} updates, "
          f"outer={Train.LAMBDA_BC_OUTER}, inner={Train.LAMBDA_BC_INNER}, "
          f"smooth={Train.LAMBDA_SMOOTH}, domain_dir={Train.LAMBDA_DOMAIN_DIR}, "
          f"domain_batch={Train.DOMAIN_BATCH_SIZE}, feature_weight={Train.FEATURE_DIR_WEIGHT}")
    log = Path(Files.MODEL_SAVE_HASH).with_name("loss_log.csv")
    with log.open("w", newline="") as stream, log.with_name("domain_check.csv").open("w", newline="") as checks:
        metrics = csv.writer(checks)
        metrics.writerow(["step", "group", "count", "smooth_all", "median_deg", "p95_deg", "backward"])
        writer = csv.writer(stream)
        writer.writerow(["Epoch", "Total_Loss", "BC_Outer_Loss", "BC_Inner_Loss", "Smooth_Loss",
                         "Domain_Dir_Loss"])
        pending = []
        start = time.monotonic()
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            oi = next(batches)
            field = mixed_field(model(end[oi]), reference[oi], weight[oi])
            outer = cosine_loss(field, targets[oi])
            ii = (torch.randperm(len(wall), device=wall.device)[:Train.NUM_INNER_BOUNDARY_POINTS]
                  if len(wall) > Train.NUM_INNER_BOUNDARY_POINTS else slice(None))
            inner = cosine_loss(model(wall[ii]), reference[ii])
            smooth = direction = outer.new_zeros(())
            if Train.LAMBDA_SMOOTH or Train.LAMBDA_DOMAIN_DIR:
                xyz, ids, s = sample_domain(wall, end, limit, domain_rng)
                center = model(xyz)
                if Train.LAMBDA_SMOOTH:
                    smooth = smooth_loss(model, xyz, 2.0 / PINN.HASH_MAX_RES, center=center)
                if Train.LAMBDA_DOMAIN_DIR:
                    distance = interpolated_distance(table, ids, s)
                    mixed = mixed_field(center, reference[ids], calculate_f_d(distance[:, None]))
                    direction = direction_loss(mixed, targets[ids], dir_weights[ids])
            loss = (Train.LAMBDA_BC_OUTER * outer + Train.LAMBDA_BC_INNER * inner
                    + Train.LAMBDA_SMOOTH * smooth + Train.LAMBDA_DOMAIN_DIR * direction)
            loss.backward()
            optimizer.step()
            scheduler.step()
            pending.append(torch.stack([loss, outer, inner, smooth, direction]).detach())
            if probe is not None and (step % Train.DOMAIN_CHECK_EVERY == 0 or step == steps):
                model.eval()
                check_domain(model, check, reference, normals, targets, mask, step, metrics)
                checks.flush()
                model.train()
            if step % 100 == 0 or step == steps:
                rows = torch.stack(pending).cpu().numpy()
                if not np.isfinite(rows).all():
                    raise FloatingPointError(f"Nonfinite loss by step {step}")
                writer.writerows([i, *row] for i, row in enumerate(rows, step + 1 - len(rows)))
                stream.flush()
                print(f"Step {step}/{steps} total/outer/inner/smooth/domain_dir={rows[-1]} "
                      f"({time.monotonic() - start:.2f}s for {len(rows)} steps)")
                pending.clear()
                start = time.monotonic()
    return model


@torch.no_grad()
def report_angles(model, end, normals, targets, mask, weight):
    """Full-vertex diagnostics, independent of the last training batch."""
    parts = []
    for start in range(0, len(end), 8192):
        sl = slice(start, start + 8192)
        net = model(tensor(end[sl]))
        field = mixed_field(net, tensor(normals[sl]), weight[sl])
        cosine = F.cosine_similarity(field, tensor(targets[sl]), dim=1)
        parts.append(torch.rad2deg(torch.acos(cosine.clamp(-1, 1))).cpu().numpy())
    angles = np.concatenate(parts)
    if not np.isfinite(angles).all():
        raise FloatingPointError("Nonfinite endpoint errors")
    for name, subset in (("all", angles), ("feature", angles[mask])):
        if len(subset):
            print(f"Outer direction error {name} (deg), n={len(subset)}, "
                  f"median={np.median(subset):.3f}, p95={np.percentile(subset, 95):.3f}")
    return angles


def supervision_targets(original, reference, shift):
    """Use the V7 inner label only on columns corrected by the geometry solve."""
    changed = shift > 0
    labels = original.copy()
    labels[changed] = reference[changed]
    return labels, changed


def main():
    if PINN.MODEL_TYPE != "HashGrid":
        raise ValueError("Use run_case.py --model mlp --variant baseline for MLP")
    Path(Files.MODEL_SAVE_HASH).parent.mkdir(parents=True, exist_ok=True)
    mesh, normals, end, targets, center, scale, wall_ids, outer_ids = paired_surfaces(Files.INPUT_VTK)
    wall = np.asarray(mesh.vertices)
    mask = feature_mask(mesh.faces, normals, targets)
    reference, alpha, crease_distance = build_reference(mesh, normals, targets, scale)
    reference, beta, rows, axes, bounds = add_convex_reference(
        mesh, normals, targets, reference, alpha, crease_distance)
    reference, shift = prepare_reference(
        wall, mesh.faces, normals, targets, center, scale, reference, alpha, crease_distance,
        wall_ids, Path(Files.MODEL_SAVE_HASH).with_name("target_reference.csv"))
    # Preserve the original endpoints, feature mask and sampling distribution.
    input_targets = targets
    targets, corrected = supervision_targets(input_targets, reference, shift)
    print(f"V9 outer/domain labels replaced: {corrected.sum()}/{len(targets)}")
    np.savez(Path(Files.MODEL_SAVE_HASH).with_name("fan_groups.npz"), rows=rows,
             axes=axes, wall_ids=wall_ids[rows], input_bounds_rad=bounds)
    if not (0 <= Train.DOMAIN_NEAR_FRACTION <= 1 and 0 <= Train.FEATURE_DIR_WEIGHT <= 1
            and Train.DOMAIN_BATCH_SIZE > 0 and Train.DOMAIN_CHECK_POINTS > 0
            and Train.DOMAIN_CHECK_EVERY > 0 and Train.LAMBDA_DOMAIN_DIR >= 0):
        raise ValueError("Invalid domain sampling or loss settings")
    limit = near_limit(wall, end)
    locator = WallDistance(mesh)
    distances = locator(end)
    table = (distance_table(wall, end, distances, locator, Train.DISTANCE_INTERVALS)
             if Train.LAMBDA_DOMAIN_DIR else None)
    probe = (validation_points(wall, end, limit, locator)
             if Train.LAMBDA_SMOOTH or Train.LAMBDA_DOMAIN_DIR else None)
    weight = calculate_f_d(tensor(distances[:, None]))
    # When the unit residual is weaker than the wall term it can only tilt the
    # mixed direction by arcsin(weight / HYBRID), even with perfect training.
    ratio = weight[:, 0].cpu().numpy() / PINN.HYBRID
    tilt = np.arccos(np.clip(np.einsum("ij,ij->i", reference, targets), -1, 1))
    tilt_limit = np.where(ratio <= 1, np.arcsin(np.minimum(1, ratio)), np.pi)
    floor_deg = np.rad2deg(np.maximum(0, tilt - tilt_limit))
    print(f"Outer vertices with unavoidable error >1 degree: {(floor_deg > 1).sum()}/{len(end)}")
    model = train(wall, normals, reference, end, targets, mask, weight, limit, table, probe)
    model.eval()
    errors = report_angles(model, end, reference, targets, mask, weight)
    print("Endpoint diagnostic against original input chords:")
    input_errors = report_angles(model, end, reference, input_targets, mask, weight)
    torch.save(model.state_dict(), Files.MODEL_SAVE_HASH)
    np.savez(Files.GEOMETRY_SAVE_HASH, direction_version=6, target_layers=Mesh.NUM_LAYERS, reference_shift_deg=shift, inner_vertices=wall,
             convex_alpha=beta, fan_rows=rows, fan_axes=axes,
             reference_directions=reference, concave_alpha=alpha, crease_distance=crease_distance,
             inner_faces=mesh.faces, inner_vertex_normals=normals, center=center, scale=scale,
             wall_ids=wall_ids, outer_ids=outer_ids, outer_vertices=end,
             target_directions=input_targets, supervision_directions=targets,
             supervision_changed=corrected, input_outer_error_deg=input_errors,
             feature_mask=mask, outer_error_deg=errors,
             outer_wall_distance=distances, min_error_deg=floor_deg)
    faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
    inner, outer = pv.PolyData(wall, faces), pv.PolyData(end, faces)
    for region, surface, direction in [(0, inner, normals), (1, outer, targets)]:
        surface.point_data["normals"] = direction
        surface.point_data["region"] = np.full(len(wall), region, dtype=np.int32)
        surface.point_data["feature"] = mask.astype(np.int32)
        surface.point_data["wall_id"] = wall_ids
        surface.point_data["concave_alpha"] = alpha
        surface.point_data["convex_alpha"] = beta
        surface.point_data["reference_directions"] = reference
        surface.point_data["supervision_changed"] = corrected.astype(np.int32)
        surface.point_data["supervision_directions"] = targets
        surface.point_data["input_directions"] = input_targets
    for key, values in (("outer_error_deg", errors), ("min_error_deg", floor_deg),
                        ("f_over_hybrid", ratio)):
        inner.point_data[key] = np.zeros_like(values)
        outer.point_data[key] = values
    inner.merge(outer, merge_points=False).save(Files.BOUNDARY_VIZ_HASH, binary=True)
    if probe is not None:
        xyz, ids, s, d = probe
        points = pv.PolyData(xyz)
        points["wall_id"] = wall_ids[ids]
        points["edge_fraction"] = s
        points["distance"] = d
        points["feature"] = mask[ids].astype(np.int32)
        points.save(Files.SOLUTION_VIZ_HASH, binary=True)


if __name__ == "__main__":
    main()
