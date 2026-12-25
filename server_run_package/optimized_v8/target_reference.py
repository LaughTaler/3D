"""Fit straight-column reference directions before training, only near concave seams."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from config import MeshGeneration as Mesh, TargetReference as Settings
from fan_geometry import norm, dot


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1.0e-14)


def inverted(a, b, faces):
    x, y = a[faces], b[faces]
    step = y - x
    bad = np.zeros(len(x), bool)
    for z in (x, y):
        e = np.roll(z, -1, axis=1) - z
        v = np.roll(z, 1, axis=1) - z
        bad |= (
            dot(np.cross(e, v), step)
            < -1e-12 * np.sqrt(0.75) * norm(e) * norm(v) * norm(step)
        ).any(1)
    z = (x + y) * 0.5
    e = z[:, 1] - z[:, 0]
    v = z[:, 2] - z[:, 0]
    s = step.mean(1)
    return bad | (
        dot(np.cross(e, v), s) < -1e-12 * np.sqrt(0.75) * norm(e) * norm(v) * norm(s)
    )


def design(w, f, t, travel, margin, radius):
    seed = np.unique(f[inverted(w, w + travel * t, f)])
    if not seed.size:
        return t
    free = np.flatnonzero(cKDTree(w[seed]).query(w)[0] < radius)
    fs = f[np.isin(f, free).any(1)]
    nodes, ix = np.unique(fs.ravel(), return_inverse=True)
    ix = ix.reshape(-1, 3)
    which = np.searchsorted(nodes, free)
    x = w[nodes]
    ref = t[nodes]
    a = x[ix]
    base = norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]))

    # Signed volume per unit height is quadratic along each straight column.
    # Its three Bernstein coefficients bound the entire interval.
    def func(v, weight):
        u = ref.copy()
        v = v.reshape(-1, 3)
        u[which] = unit(v)
        b = u[ix]
        a1 = a[:, 1] - a[:, 0]
        a2 = a[:, 2] - a[:, 0]
        b1 = (b[:, 1] - b[:, 0]) * travel
        b2 = (b[:, 2] - b[:, 0]) * travel
        end1 = a1 + b1
        end2 = a2 + b2
        co = np.stack(
            [
                np.cross(a1, a2),
                0.5 * (np.cross(a1, end2) + np.cross(end1, a2)),
                np.cross(end1, end2),
            ],
            1,
        )
        vol = co @ np.swapaxes(b, 1, 2)
        # Require positive height relative to both base and final triangle area.
        area = norm(co)
        target = np.maximum(base[:, None], area)
        residual = np.minimum(vol - margin * target[:, :, None], 0.0)
        pen = (
            weight
            * (residual / (base[:, None, None] ** 0.75 * target[:, :, None] ** 0.25))
            ** 2
        )
        dv = (
            2
            * weight
            * residual
            / (base[:, None, None] ** 1.5 * target[:, :, None] ** 0.5)
        )
        dc = dv @ b
        da = (-margin * dv.sum(2) - 0.5 * pen.sum(2) / target) * (area > base[:, None])
        dc += unit(co) * da[..., None]
        db = dv.transpose(0, 2, 1) @ co
        e1 = travel * (np.cross(end2, dc[:, 2]) + 0.5 * np.cross(a2, dc[:, 1]))
        e2 = travel * (np.cross(dc[:, 2], end1) + 0.5 * np.cross(dc[:, 1], a1))
        db[:, 1] += e1
        db[:, 2] += e2
        db[:, 0] -= e1 + e2
        grad = np.zeros_like(u)
        np.add.at(grad, ix, db)
        dv0 = grad[which]
        uv = u[which]
        delta = v - ref[which]
        val = pen.sum() + np.sum(delta**2)
        grad = (dv0 - dot(dv0, uv)[:, None] * uv) / norm(v)[:, None] + 2 * delta
        return val, grad.ravel()

    v = ref[which].ravel()
    for weight in [0.03, 1.0, 10.0]:
        sol = minimize(
            func,
            v,
            args=(weight,),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-10, "maxcor": 10},
        )
        v = sol.x
        out = t.copy()
        out[free] = unit(v.reshape(-1, 3))
        if not np.isfinite(sol.fun) or not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite direction optimization")
        print(
            f"Reference penalty={weight}, iterations={sol.nit}, status={sol.message}",
            flush=True,
        )
    return out


def prepare_reference(
    wall,
    faces,
    normals,
    targets,
    center,
    scale,
    reference,
    alpha,
    crease_distance,
    wall_ids,
    csv_path,
):
    if Mesh.NUM_LAYERS < 1 or Settings.RADIUS <= 0 or not 0 < Settings.MARGIN < 1:
        raise ValueError("Check target layers, radius and margin")
    xyz = wall * scale + center
    step = (
        scale
        * Mesh.FIRST_LAYER_THICKNESS
        * Mesh.GROWTH_RATE ** np.arange(max(Mesh.REFERENCE_LAYERS, Mesh.NUM_LAYERS))
    )
    travel = step[: Mesh.NUM_LAYERS].sum()
    seam = crease_distance == 0
    result = reference.copy()
    if seam.any() and np.any(alpha > 0):
        near = cKDTree(xyz[seam]).query(xyz)[0] <= step[: Mesh.REFERENCE_LAYERS].sum()
        ids = np.flatnonzero(near)
        local = np.full(len(wall), -1)
        local[ids] = np.arange(len(ids))
        f = local[faces[near[faces].all(1)]]
        x, t = xyz[ids], targets[ids]
        guide = design(x, f, t, travel, Settings.MARGIN, Settings.RADIUS)
        changed = (norm(guide - t) > 1.0e-8) & (alpha[ids] > 0)
        idx = ids[changed]
        a = alpha[idx, None]
        mixed = (1 - a) * normals[idx] + a * guide[changed]
        if np.any(norm(mixed) < 1.0e-8):
            raise ValueError("Undefined target reference")
        result[idx] = unit(mixed)
        before = inverted(x, x + travel * t, f).sum()
        after = inverted(x, x + travel * guide, f).sum()
        print(
            f"Straight guide inversion screen: {before} -> {after} (not generated mesh)"
        )
    shift = np.degrees(2 * np.arcsin(np.clip(norm(result - reference) / 2, 0, 1)))
    use = shift > 0
    np.savetxt(
        csv_path,
        np.column_stack((wall_ids[use], shift[use], result[use])),
        fmt=["%d"] + ["%.12g"] * 4,
        delimiter=",",
        header="wall_id,change_deg,ref_x,ref_y,ref_z",
        comments="",
    )
    print(
        f"Target reference: layers={Mesh.NUM_LAYERS}, travel={travel:.8g}, "
        f"changed={use.sum()}, max angle={shift.max():.4f} deg"
    )
    return result, shift
