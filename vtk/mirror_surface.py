"""Mirror a half-surface across y=0, welding patch and symmetry seams."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import meshio
import numpy as np


def edge_counts(triangles: np.ndarray) -> Counter[tuple[int, int]]:
    edges = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
    )
    return Counter(map(tuple, np.sort(edges, axis=1)))


def mirror_surface(source: Path, destination: Path) -> None:
    mesh = meshio.read(source)
    if set(mesh.cells_dict) != {"triangle", "line"}:
        raise ValueError(f"Unexpected cell types: {set(mesh.cells_dict)}")
    if mesh.point_data or mesh.cell_data:
        raise ValueError("Input has data arrays that this script does not mirror")

    # The original has five surface patches. Their matching interface nodes
    # have identical coordinates but different IDs, so weld them first.
    points, original_to_welded = np.unique(
        mesh.points, axis=0, return_inverse=True
    )
    triangles = original_to_welded[mesh.cells_dict["triangle"]]
    if np.any(points[:, 1] < 0):
        raise ValueError("Expected a half-model in y >= 0")
    on_plane = points[:, 1] == 0
    if not np.any(on_plane):
        raise ValueError("No vertices on the symmetry plane y=0")

    source_edges = edge_counts(triangles)
    if any(count > 2 for count in source_edges.values()):
        raise ValueError("Source has non-manifold edges after patch welding")
    boundary = np.array(
        [edge for edge, count in source_edges.items() if count == 1], dtype=int
    )
    if len(boundary) == 0 or not np.all(on_plane[boundary]):
        raise ValueError("Source has an open edge away from the symmetry plane")
    if any(len(set(face)) < 3 for face in triangles):
        raise ValueError("Source has a collapsed triangle after welding")

    # Plane vertices are shared by both halves. Only off-plane vertices get
    # new IDs. Reflection reverses handedness, so reverse triangle winding.
    off_plane = np.flatnonzero(~on_plane)
    mirrored_ids = np.arange(len(points))
    mirrored_ids[off_plane] = len(points) + np.arange(len(off_plane))
    reflected = points[off_plane].copy()
    reflected[:, 1] *= -1
    full_points = np.concatenate((points, reflected))
    full_triangles = np.concatenate(
        (triangles, mirrored_ids[triangles[:, [0, 2, 1]]])
    )

    # A closed surface has a meaningful signed volume. Use outward winding
    # even if the input half-surface was wound inward.
    a, b, c = (full_points[full_triangles[:, i]] for i in range(3))
    signed_volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    if signed_volume == 0:
        raise ValueError("Mirrored surface has zero enclosed volume")
    if signed_volume < 0:
        full_triangles = full_triangles[:, [0, 2, 1]]

    full_edges = edge_counts(full_triangles)
    if any(count != 2 for count in full_edges.values()):
        raise ValueError("Mirrored surface is not closed and edge-manifold")
    if len(np.unique(np.sort(full_triangles, axis=1), axis=0)) != len(
        full_triangles
    ):
        raise ValueError("Mirrored surface contains duplicate triangles")

    destination.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(
        destination,
        meshio.Mesh(full_points, [("triangle", full_triangles)]),
        file_format="vtk",
        binary=False,
    )
    print(
        f"Wrote {destination}: {len(full_points)} vertices, "
        f"{len(full_triangles)} triangles, 0 open edges; "
        f"welded {len(mesh.points) - len(points)} duplicate patch vertices "
        f"and shared {np.count_nonzero(on_plane)} symmetry vertices."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    mirror_surface(args.source, args.destination)
