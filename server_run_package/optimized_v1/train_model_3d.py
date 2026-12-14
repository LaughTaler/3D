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


def domain_points(wall, normals, mask):
    layers = sorted({k for k in [1, 2, 5, 10, 15, 20, 25, Mesh.NUM_LAYERS]
                     if 1 <= k <= Mesh.NUM_LAYERS})
    heights = np.cumsum(Mesh.FIRST_LAYER_THICKNESS * Mesh.GROWTH_RATE ** np.arange(Mesh.NUM_LAYERS))
    if not layers or not np.isfinite(heights).all() or np.any(heights <= 0):
        raise ValueError("Invalid layer settings")
    # Sample layer/vertex pairs directly, retaining coverage away from sharp edges.
    weights = np.tile(1.0 + 2.0 * mask, len(layers))
    idx = np.random.choice(len(weights), min(len(weights), Train.NUM_DOMAIN_POINTS),
                           replace=False, p=weights / weights.sum())
    level, vertex = np.divmod(idx, len(wall))
    offsets = heights[np.asarray(layers)[level] - 1]
    return wall[vertex] + offsets[:, None] * normals[vertex]


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32, device=General.DEVICE)


def cosine_loss(a, b):
    return (1 - F.cosine_similarity(a, b, dim=1)).mean()


def train(wall, normals, end, targets, mask, domain, weight):
    print("Outer f(d)/HYBRID quantiles (min/median/max):",
          np.round(np.percentile(weight.cpu().numpy() / PINN.HYBRID, [0, 50, 100]), 5))
    all_points = np.vstack((wall, end, domain))
    model = SmoothHashPINN(all_points.min(0) - .1, all_points.max(0) + .1, PINN).to(General.DEVICE)
    optimizer = torch.optim.Adam([
        {"params": [model.embeddings], "lr": Train.LR_HASH_EMBEDDING},
        {"params": model.mlp.parameters(), "lr": Train.LR_HASH_NET}
    ], betas=(.9, .99), eps=1e-15)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=.8)
    wall, normals, end, targets, domain = map(tensor, (wall, normals, end, targets, domain))
    batches = outer_batches(mask, General.DEVICE)
    steps = int(Train.EPOCHS * .8)
    if steps < 1 or (Train.LAMBDA_SMOOTH and (Train.SMOOTH_BATCH_SIZE <= 0 or not len(domain))):
        raise ValueError("Expected positive training and sampling counts")
    print(f"Training on {General.DEVICE}: {steps} updates, "
          f"outer={Train.LAMBDA_BC_OUTER}, inner={Train.LAMBDA_BC_INNER}, smooth={Train.LAMBDA_SMOOTH}")
    log = Path(Files.MODEL_SAVE_HASH).with_name("loss_log.csv")
    with log.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Epoch", "Total_Loss", "BC_Outer_Loss", "BC_Inner_Loss", "Smooth_Loss"])
        pending = []
        start = time.monotonic()
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            oi = next(batches)
            field = mixed_field(model(end[oi]), normals[oi], weight[oi])
            outer = cosine_loss(field, targets[oi])
            ii = (torch.randperm(len(wall), device=wall.device)[:Train.NUM_INNER_BOUNDARY_POINTS]
                  if len(wall) > Train.NUM_INNER_BOUNDARY_POINTS else slice(None))
            inner = cosine_loss(model(wall[ii]), normals[ii])
            smooth = outer.new_zeros(())
            if Train.LAMBDA_SMOOTH:
                di = torch.randperm(len(domain), device=domain.device)[:Train.SMOOTH_BATCH_SIZE]
                smooth = smooth_loss(model, domain[di], 2.0 / PINN.HASH_MAX_RES)
            loss = (Train.LAMBDA_BC_OUTER * outer + Train.LAMBDA_BC_INNER * inner
                    + Train.LAMBDA_SMOOTH * smooth)
            loss.backward()
            optimizer.step()
            scheduler.step()
            pending.append(torch.stack([loss, outer, inner, smooth]).detach())
            if step % 100 == 0 or step == steps:
                rows = torch.stack(pending).cpu().numpy()
                if not np.isfinite(rows).all():
                    raise FloatingPointError(f"Nonfinite loss by step {step}")
                writer.writerows([i, *row] for i, row in enumerate(rows, step + 1 - len(rows)))
                stream.flush()
                print(f"Step {step}/{steps} total/outer/inner/smooth={rows[-1]} "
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


def main():
    if PINN.MODEL_TYPE != "HashGrid":
        raise ValueError("Use run_case.py --model mlp --variant baseline for MLP")
    Path(Files.MODEL_SAVE_HASH).parent.mkdir(parents=True, exist_ok=True)
    mesh, normals, end, targets, center, scale, wall_ids, outer_ids = paired_surfaces(Files.INPUT_VTK)
    wall = np.asarray(mesh.vertices)
    mask = feature_mask(mesh.faces, normals, targets)
    domain = domain_points(wall, normals, mask) if Train.LAMBDA_SMOOTH else np.empty((0, 3))
    distances = WallDistance(mesh)(end)
    weight = calculate_f_d(tensor(distances[:, None]))
    # When the unit residual is weaker than the wall term it can only tilt the
    # mixed direction by arcsin(weight / HYBRID), even with perfect training.
    ratio = weight[:, 0].cpu().numpy() / PINN.HYBRID
    tilt = np.arccos(np.clip(np.einsum("ij,ij->i", normals, targets), -1, 1))
    limit = np.where(ratio <= 1, np.arcsin(np.minimum(1, ratio)), np.pi)
    floor_deg = np.rad2deg(np.maximum(0, tilt - limit))
    print(f"Outer vertices with unavoidable error >1 degree: {(floor_deg > 1).sum()}/{len(end)}")
    model = train(wall, normals, end, targets, mask, domain, weight)
    model.eval()
    errors = report_angles(model, end, normals, targets, mask, weight)
    torch.save(model.state_dict(), Files.MODEL_SAVE_HASH)
    np.savez(Files.GEOMETRY_SAVE_HASH, direction_version=2, inner_vertices=wall,
             inner_faces=mesh.faces, inner_vertex_normals=normals, center=center, scale=scale,
             wall_ids=wall_ids, outer_ids=outer_ids, outer_vertices=end,
             target_directions=targets, feature_mask=mask, outer_error_deg=errors,
             outer_wall_distance=distances, min_error_deg=floor_deg)
    faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
    inner, outer = pv.PolyData(wall, faces), pv.PolyData(end, faces)
    for region, surface, direction in [(0, inner, normals), (1, outer, targets)]:
        surface.point_data["normals"] = direction
        surface.point_data["region"] = np.full(len(wall), region, dtype=np.int32)
        surface.point_data["feature"] = mask.astype(np.int32)
        surface.point_data["wall_id"] = wall_ids
    for key, values in (("outer_error_deg", errors), ("min_error_deg", floor_deg),
                        ("f_over_hybrid", ratio)):
        inner.point_data[key] = np.zeros_like(values)
        outer.point_data[key] = values
    inner.merge(outer, merge_points=False).save(Files.BOUNDARY_VIZ_HASH, binary=True)
    if len(domain):
        pv.PolyData(domain).save(Files.SOLUTION_VIZ_HASH, binary=True)


if __name__ == "__main__":
    main()
