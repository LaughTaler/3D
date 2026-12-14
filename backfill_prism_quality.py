"""Compute additional prism metrics from an existing legacy VTK mesh.

Usage: python backfill_prism_quality.py mesh.vtk [--output-dir results]
"""

import argparse
from pathlib import Path

import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

from prism_quality import METRIC_FILES, evaluate_prism_quality_chunk, print_quality_summary


def backfill(mesh_path, output_dir, overwrite=False, chunk_size=250000):
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(str(mesh_path))
    reader.Update()
    grid = reader.GetOutput()
    if not grid or grid.GetNumberOfCells() == 0:
        raise ValueError(f"No cells found in {mesh_path}")
    cell_types = vtk_to_numpy(grid.GetCellTypesArray())
    if not np.all(cell_types == vtk.VTK_WEDGE):
        raise ValueError("Input mesh must contain only six-node triangular prisms (VTK_WEDGE)")
    cells = grid.GetCells()
    offsets = vtk_to_numpy(cells.GetOffsetsArray())
    connectivity = vtk_to_numpy(cells.GetConnectivityArray())
    if not np.all(np.diff(offsets) == 6):
        raise ValueError("Input contains a cell with unexpected connectivity")
    prisms = connectivity.reshape(-1, 6)
    points = vtk_to_numpy(grid.GetPoints().GetData())

    for filename in ("ortho_qualities.npy", "skewnesses.npy"):
        old_path = output_dir / filename
        if old_path.exists() and len(np.load(old_path, mmap_mode="r")) != len(prisms):
            raise ValueError(f"{old_path} does not match VTK cell count")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in METRIC_FILES.values():
        if (output_dir / filename).exists() and not overwrite:
            raise FileExistsError(f"{output_dir / filename} exists; pass --overwrite to replace it")

    chunks = {name: [] for name in METRIC_FILES}
    for start in range(0, len(prisms), chunk_size):
        metrics = evaluate_prism_quality_chunk(points, prisms[start:start + chunk_size])
        for name, values in metrics.items():
            chunks[name].append(values)
    metrics = {name: np.concatenate(values) for name, values in chunks.items()}
    for name, filename in METRIC_FILES.items():
        np.save(output_dir / filename, metrics[name])
    print_quality_summary(metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    backfill(args.mesh, args.output_dir or args.mesh.parent, args.overwrite)
