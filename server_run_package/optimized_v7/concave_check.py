"""Read-only same-front checks around the original concave chains."""
import csv
import numpy as np
from scipy.spatial import cKDTree


def dot(a, b):
    return (a*b).sum(axis=-1)


def pierces(a, b):
    """An open edge of a pierces the interior of b. Exclude grazing contacts."""
    direction = np.roll(a, -1, axis=1) - a
    e = b[:, 1:2] - b[:, :1]
    f = b[:, 2:] - b[:, :1]
    r = a - b[:, :1]
    y = np.cross(direction, f)
    det = dot(e, y)
    scale = np.sqrt(dot(e, e)*dot(f, f)*dot(direction, direction))
    valid = abs(det) > 1.e-12*scale
    den = np.where(valid, det, 1.)
    cross = np.cross(r, e)
    u, v, s = dot(r, y)/den, dot(direction, cross)/den, dot(f, cross)/den
    eps = 1.e-9
    return (valid & (u > eps) & (v > eps) & (u+v < 1-eps)
            & (s > eps) & (s < 1-eps)).any(axis=1)


def crossing_count(points, faces):
    """Count unordered, vertex-disjoint triangle pairs with a strict crossing."""
    if not len(faces):
        return 0
    triangles = points[faces]
    lo, hi = triangles.min(1), triangles.max(1)
    center = (lo+hi)*.5
    radius = (hi-lo).max(1)*.5
    tree = cKDTree(center)
    count = 0
    # A pair with intersecting boxes lies within twice the larger radius
    # in the infinity norm. Only the larger box needs to query the pair.
    for start in range(0, len(faces), 512):
        ids = np.arange(start, min(start+512, len(faces)))
        near = tree.query_ball_point(center[ids], 2*radius[ids]+1.e-12, p=np.inf)
        i = np.repeat(ids, [len(js) for js in near])
        j = np.concatenate(near).astype(np.intp)
        keep = ((radius[i] > radius[j]) | ((radius[i] == radius[j]) & (i < j)))
        keep &= ((lo[i] <= hi[j]) & (lo[j] <= hi[i])).all(1)
        i, j = i[keep], j[keep]
        disjoint = ~(faces[i, :, None] == faces[j, None, :]).any((1, 2))
        a, b = triangles[i[disjoint]], triangles[j[disjoint]]
        count += int((pierces(a, b) | pierces(b, a)).sum())
    return count


def report_layers(points, prisms, inverted, geometry, height, output):
    """Trace wall membership through the actual WEDGE connectivity after generation."""
    wall = geometry['inner_vertices']
    seam = geometry['crease_distance'] == 0
    if not seam.any():
        print("No qualifying concave chains. Skipping local front checks.")
        return
    # Same Euclidean evaluation region as the F6 V4 audit, independent of alpha.
    near = cKDTree(wall[seam]).query(wall)[0] <= height
    inside = np.zeros(len(points), dtype=bool)
    inside[:len(wall)] = near
    size = len(geometry['inner_faces'])
    if len(prisms) % size:
        raise ValueError("Concave diagnostics require full layers")
    with open(output, 'w', newline='') as stream:
        wr = csv.writer(stream)
        wr.writerow(['layer', 'local_prisms', 'strict_front_pairs', 'local_inverted', 'global_inverted'])
        for start in range(0, len(prisms), size):
            cells = np.asarray(prisms[start:start+size])
            inside[cells[:, 3:]] = inside[cells[:, :3]]
            mask = inside[cells[:, :3]].all(1)
            pairs = crossing_count(points, cells[mask, 3:])
            bad = inverted[start:start+size]
            layer = start // size + 1
            wr.writerow([layer, mask.sum(), pairs, bad[mask].sum(), bad.sum()])
            print(f"Concave check {layer}: front pairs={pairs}, inverted={bad[mask].sum()}/{mask.sum()}")
