"""Additional per-cell quality measures for six-node triangular prisms.

Node order is (base 0, 1, 2, top 0, 1, 2). All arrays keep input cell order.
The signed scaled Jacobian is normalized by sin(60 degrees), so a straight
equilateral prism has quality 1. Negative values signal a local inversion.
"""

import numpy as np


METRIC_FILES = {
    "scaled_jacobian": "scaled_jacobians.npy",
    "minimum_angle_deg": "minimum_angles_deg.npy",
    "edge_aspect_ratio": "edge_aspect_ratios.npy",
    "boundary_layer_aspect_ratio": "boundary_layer_aspect_ratios.npy",
    "inverted": "inverted_cells.npy",
}


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _angle(a, b):
    lengths = _norm(a) * _norm(b)
    cosine = np.divide(np.einsum("ij,ij->i", a, b), lengths,
                       out=np.ones(len(a)), where=lengths > 0)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _corner_angles(points, indices):
    return [_angle(points[:, indices[(i - 1) % len(indices)]] - points[:, indices[i]],
                   points[:, indices[(i + 1) % len(indices)]] - points[:, indices[i]])
            for i in range(len(indices))]


def evaluate_prism_quality_chunk(points, prisms):
    """Return five additional metrics for one chunk of prisms.

    Edge aspect ratio is max/min among the nine prism edges. Boundary-layer
    aspect ratio is the longest base edge divided by mean projected thickness
    of its three growth edges. Zero-length edges yield infinite ratios.
    """
    p = np.asarray(points)[np.asarray(prisms, dtype=np.int64)]
    n = len(p)
    if not n:
        return {name: np.empty(0, dtype=bool if name == "inverted" else float)
                for name in METRIC_FILES}

    base_normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    base_normal_length = _norm(base_normal)
    growth = p[:, 3:] - p[:, :3]
    thickness = np.abs(np.einsum("nij,nj->ni", growth, base_normal))
    thickness = np.divide(thickness, base_normal_length[:, None],
                          out=np.zeros_like(thickness),
                          where=base_normal_length[:, None] > 0)
    mean_thickness = thickness.mean(axis=1)

    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3),
             (0, 3), (1, 4), (2, 5)]
    lengths = np.stack([_norm(p[:, j] - p[:, i]) for i, j in edges], axis=1)
    edge_aspect = np.divide(lengths.max(axis=1), lengths.min(axis=1),
                            out=np.full(n, np.inf), where=lengths.min(axis=1) > 0)
    layer_aspect = np.divide(lengths[:, :3].max(axis=1), mean_thickness,
                             out=np.full(n, np.inf), where=mean_thickness > 0)

    faces = ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3),
             (1, 2, 5, 4), (2, 0, 3, 5))
    minimum_angle = np.minimum.reduce(
        [angle for face in faces for angle in _corner_angles(p, face)])
    minimum_angle[lengths.min(axis=1) == 0] = 0

    # At each triangular corner the cyclic in-plane edges have the same
    # orientation. The third vector follows the corresponding growth edge.
    jacobians = []
    for layer in (0, 3):
        for i in range(3):
            a = p[:, layer + (i + 1) % 3] - p[:, layer + i]
            b = p[:, layer + (i + 2) % 3] - p[:, layer + i]
            c = growth[:, i]
            det = np.einsum("ij,ij->i", np.cross(a, b), c)
            scale = _norm(a) * _norm(b) * _norm(c) * (np.sqrt(3) / 2)
            jacobians.append(np.divide(det, scale, out=np.zeros(n), where=scale > 0))
    # The centroid catches interior inversions missed by vertex samples.
    a = (p[:, 1] - p[:, 0] + p[:, 4] - p[:, 3]) / 2
    b = (p[:, 2] - p[:, 0] + p[:, 5] - p[:, 3]) / 2
    c = growth.mean(axis=1)
    det = np.einsum("ij,ij->i", np.cross(a, b), c)
    scale = _norm(a) * _norm(b) * _norm(c) * (np.sqrt(3) / 2)
    jacobians.append(np.divide(det, scale, out=np.zeros(n), where=scale > 0))
    scaled_jacobian = np.clip(np.minimum.reduce(jacobians), -1, 1)
    return {
        "scaled_jacobian": scaled_jacobian,
        "minimum_angle_deg": minimum_angle,
        "edge_aspect_ratio": edge_aspect,
        "boundary_layer_aspect_ratio": layer_aspect,
        "inverted": scaled_jacobian < -1e-12,
    }


def print_quality_summary(metrics):
    for name, values in metrics.items():
        if name == "inverted":
            print(f"  [Inverted cells] {np.count_nonzero(values)} / {len(values)}")
            continue
        finite = values[np.isfinite(values)]
        if len(finite):
            print(f"  [{name}] min={finite.min():.4g}, max={finite.max():.4g}, "
                  f"mean={finite.mean():.4g}, nonfinite={len(values)-len(finite)}")
        else:
            print(f"  [{name}] no finite values")
