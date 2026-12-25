"""Thin convex strips use the input WEDGE direction, with V5 concave priority."""
import numpy as np
from scipy.sparse.csgraph import dijkstra

from config import ConcaveReference, ConvexReference, MeshGeneration
from fan_geometry import detect_fans, unit, norm, wall_graph


def fan_sections(mesh, normals, guides, height):
    # Freeze the frame to the physical wall normals for both V6 runs.
    strips, _ = detect_fans(mesh, guides, height)
    if not strips:
        return np.empty((0, 0), dtype=int), np.empty((0, 2, 3)), np.empty((0, 2))
    rows = np.vstack(strips)
    wall = np.asarray(mesh.vertices)
    axis = unit(normals[rows[:, 1:-1]].mean(1))
    span = unit(np.cross(axis, wall[rows[:, 0]] - wall[rows[:, -1]]))
    axes = np.stack([axis, np.cross(span, axis)], axis=1)
    uv = guides[rows[:, [0, -1]]] @ axes.transpose(0, 2, 1)
    bounds = np.arctan2(uv[..., 1], uv[..., 0])
    width = bounds[:, 0] - bounds[:, 1]
    valid = (width > np.deg2rad(30)) & (width < np.deg2rad(160))
    return rows[valid], axes[valid], bounds[valid]


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def convex_weights(distance, crease_distance, height):
    radius = ConvexReference.OUTER_FRACTION * height
    protect = ConcaveReference.OUTER_FRACTION * height
    if not (0 < radius <= height and 0 < protect < height):
        raise ValueError("Invalid convex transition or concave protection width")
    return (smoothstep(1.-distance/radius)
            * smoothstep((crease_distance-protect)/(height-protect)))


def add_convex_reference(mesh, normals, guides, reference, concave_alpha, crease_distance):
    h = MeshGeneration.FIRST_LAYER_THICKNESS * MeshGeneration.GROWTH_RATE**np.arange(MeshGeneration.REFERENCE_LAYERS)
    height = h.sum()
    rows, axes, bounds = fan_sections(mesh, normals, guides, height)
    beta = np.zeros(len(normals))
    result = reference.copy()
    if len(rows) and ConvexReference.ENABLED:
        distance = dijkstra(wall_graph(mesh), indices=rows.ravel(), min_only=True)
        beta = convex_weights(distance, crease_distance, height)
        if np.any((beta > 0) & (concave_alpha > 0)) or not np.all(beta[rows] == 1.):
            raise ValueError("Convex strip overlaps the protected concave region")
        band = (beta > 0) & (beta < 1)
        a = beta[band, None]
        mixed = (1.-a)*normals[band] + a*guides[band]
        if np.any(norm(mixed) < 1.e-8) or not np.isfinite(mixed).all():
            raise ValueError("Undefined convex reference. Inspect input directions.")
        result[band] = unit(mixed)
        result[beta == 1] = guides[beta == 1]
    print(f"Convex reference: enabled={ConvexReference.ENABLED}, sections={len(rows)}, "
          f"core={(beta==1).sum()}, transition={((beta>0)&(beta<1)).sum()}. "
          "Fan and progress losses disabled.")
    return result, beta, rows, axes, bounds
