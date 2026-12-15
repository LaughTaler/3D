"""Measure actual generated WEDGE fronts without doing any training rollouts."""
import csv
import numpy as np


def fan_stats(displacement, axes, travel):
    uv = displacement @ axes.transpose(0, 2, 1)
    theta = np.arctan2(uv[..., 1], uv[..., 0])
    gaps = np.degrees(np.angle(np.exp(-1j*np.diff(theta, axis=1))))
    cv = gaps.std(1) / np.maximum(abs(gaps.mean(1)), 1.e-6)
    progress = np.linalg.norm(uv[:, 1:-1], axis=-1) / travel
    return gaps, cv, progress


def report_fans(points, prisms, inverted, geometry, steps, folder):
    rows, axes = geometry["fan_rows"], geometry["fan_axes"]
    if not len(rows):
        print("No qualifying convex strips. Skipping fan measurements.")
        return
    size = len(geometry["inner_faces"])
    if len(prisms) != len(steps)*size:
        raise ValueError("Fan measurements require complete layers")
    # Global point numbering changes at every step. Inherit column IDs.
    col = np.full(len(points), -1, dtype=np.int32)
    col[rows.ravel()] = np.arange(rows.size)
    current = np.empty(rows.size, dtype=np.int64)
    wall = points[rows]
    with (folder/"fan_check.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layer","sections","median_cv","p95_cv","min_deg","max_deg",
                         "nonpositive_gaps","interior_columns","min_progress","p05_progress",
                         "median_progress","below_min_progress","fan_cells","fan_inverted",
                         "adjacent_cells","adjacent_inverted","median_spacing_ratio"])
        for k, travel in enumerate(np.cumsum(steps)):
            sl = slice(k*size, (k+1)*size)
            cells = np.asarray(prisms[sl])
            ids = col[cells[:, :3]]
            selected = ids >= 0
            new = cells[:, 3:][selected]
            col[new] = ids[selected]
            current.fill(-1)
            current[ids[selected]] = new
            if (current < 0).any():
                raise ValueError("Missing column in generated fan")
            pos = points[current.reshape(rows.shape)]
            gaps, cv, progress = fan_stats(pos-wall, axes, travel)
            ds = np.linalg.norm(np.diff(pos, axis=1), axis=2)
            ratio = ds.min(1)/np.maximum(ds.max(1), 1.e-15)
            core = selected.all(1)
            rim = selected.any(1) & ~core
            bad = inverted[sl]
            writer.writerow([k+1, len(rows), np.median(cv), np.percentile(cv,95),
                             gaps.min(), gaps.max(), (gaps<=0).sum(), progress.size,
                             progress.min(), np.percentile(progress,5), np.median(progress),
                             (progress < .9).sum(), core.sum(), bad[core].sum(),
                             rim.sum(), bad[rim].sum(), np.median(ratio)])
    np.savetxt(folder/"fan_angles_deg.csv", gaps, delimiter=",", fmt="%.7f")
    np.savetxt(folder/"fan_progress.csv", progress, delimiter=",", fmt="%.8f")
