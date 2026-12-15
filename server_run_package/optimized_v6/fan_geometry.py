"""Identify thin convex strips with a fan of input WEDGE directions."""
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-12)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def sharp_chains(mesh, convex):
    """Share V4's crease definition between reference and fan selection."""
    sharp = mesh.face_adjacency_angles > np.deg2rad(45.)
    a = mesh.face_adjacency_edges[sharp & (mesh.face_adjacency_convex == convex)]
    size = len(mesh.vertices)
    graph = csr_matrix((np.ones(len(a)), a.T), shape=(size, size))
    _, idx = connected_components(graph, directed=False)
    return [np.flatnonzero(idx == k) for k in np.where(np.bincount(idx) >= 16)[0]]


def wall_graph(mesh):
    a, b = mesh.edges_unique.T
    wall = np.asarray(mesh.vertices)
    lengths = norm(wall[a] - wall[b])
    graph = csr_matrix((lengths, (a, b)), shape=(len(wall), len(wall)))
    return graph + graph.T


def detect_fans(mesh, guides, height):
    """Match opposite convex rims and walk short transverse mesh edges.

    The longest regular strips are candidates. Never select columns within
    one requested height of a long sharp concave junction.
    """
    wall = np.asarray(mesh.vertices)
    creases = sharp_chains(mesh, False)
    safe = np.ones(len(wall), bool)
    if creases:
        safe = cKDTree(wall[np.concatenate(creases)]).query(wall)[0] > height
    rims = sharp_chains(mesh, True)
    graph = wall_graph(mesh)
    paths = []
    for k, left in enumerate(rims):
        for right in rims[k + 1:]:
            d, matches = cKDTree(wall[right]).query(wall[left])
            reverse = cKDTree(wall[left]).query(wall[right])[1]
            good = np.flatnonzero((d < .15 * height) & (reverse[matches] == np.arange(len(left))))
            if len(good) < 8:
                continue
            for i in good:
                start, end = left[i], right[matches[i]]
                if not (safe[start] and safe[end]):
                    continue
                length, prev = dijkstra(graph, indices=start, limit=1.15*d[i], return_predecessors=True)
                if not np.isfinite(length[end]):
                    continue
                row = [end]
                while row[-1] != start:
                    row.append(prev[row[-1]])
                if len(row) < 5 or not safe[row].all():
                    continue
                # Require a substantial, ordered turn in the input guide field.
                u = guides[row]
                delta = np.arccos(dot(u[1:], u[:-1]).clip(-1., 1.))
                turn = np.arccos(np.clip(u[0] @ u[-1], -1., 1.))
                if np.deg2rad(35.) < turn < np.deg2rad(155.) and delta.sum() < 1.25*turn:
                    paths.append(row)
    if not paths:
        return [], safe
    width = Counter(map(len, paths)).most_common(1)[0][0]
    rows = np.asarray([row for row in paths if len(row) == width])
    if len(np.unique(rows)) != rows.size:
        raise ValueError("Ambiguous overlapping fan sections")
    # Demand spanwise neighbors across the strip and a consistent strip width.
    edge_set = {tuple(v) for v in mesh.edges_unique}
    pairs = []
    for k, row in enumerate(rows):
        for h in range(k):
            if all(tuple(sorted([int(i), int(j)])) in edge_set for i, j in zip(row, rows[h])):
                pairs.append((k, h))
    if not pairs:
        return [], safe
    graph = csr_matrix((np.ones(len(pairs)), np.asarray(pairs).T), shape=(len(rows),)*2)
    _, idx = connected_components(graph, directed=False)
    # Order the paths along each open rim pair, independent of vertex numbering.
    strips = []
    graph = graph + graph.T
    for k in np.flatnonzero(np.bincount(idx) >= 5):
        part = np.flatnonzero(idx == k)
        degrees = graph[part].sum(axis=1).A1
        if (degrees == 1).sum() != 2 or degrees.max() > 2:
            continue
        dist = dijkstra(graph, indices=part[degrees == 1][0], unweighted=True)
        strips.append(rows[part[np.argsort(dist[part])]])
    if not strips:
        return [], safe
    return strips, safe
