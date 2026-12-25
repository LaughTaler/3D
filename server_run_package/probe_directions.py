"""Trace selected wall vertices through the optimized field without building cells."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import trimesh

# One section of the supplied f6_fixed input. These IDs never enter training.
F6_FIXED_SECTION = [52904, 53087, 53270, 53331, 53392, 53453, 53514, 37589,
                    37585, 37587, 37762, 37826, 37890, 37954, 38018, 38209, 38401]


def angle(u, v):
    denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    return np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i", u, v) / denom, -1, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Existing optimized run directory")
    parser.add_argument("--ids", type=int, nargs="+", help="Zero-based wall point IDs from the input VTK")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent / args.output
    meta = json.loads((root / "run.json").read_text(encoding="utf8"))
    if meta.get("variant") not in ("optimized", "optimized_v1", "optimized_v2", "optimized_v3", "optimized_v4", "optimized_v5", "optimized_v6", "optimized_v7", "optimized_v8", "optimized_v9"):
        parser.error("This diagnostic uses the optimized field only.")
    if not args.ids and meta["case"] != "f6_fixed":
        parser.error("Specify --ids for inputs other than f6_fixed.")
    os.environ.update(BL_MESH_DEVICE=args.device, BL_MESH_MODEL="HashGrid")
    spec = importlib.util.spec_from_file_location("config", root / "config_snapshot.py")
    cfg = importlib.util.module_from_spec(spec)
    sys.modules["config"] = cfg
    spec.loader.exec_module(cfg)
    from utils import WallDistance, SmoothHashPINN, evaluate_pinn_field_3d

    mesh = cfg.MeshGeneration
    with np.load(root / cfg.Files.GEOMETRY_SAVE_HASH) as geo:
        wall = geo["inner_vertices"]
        ids = np.asarray(args.ids or F6_FIXED_SECTION)
        wall_ids = geo["wall_ids"]
        idx = np.searchsorted(wall_ids, ids)
        if (idx >= len(wall_ids)).any() or not np.array_equal(wall_ids[idx], ids):
            parser.error("One or more IDs do not belong to the original wall.")
        n, t = geo["inner_vertex_normals"][idx], geo["target_directions"][idx]
        ref = geo["reference_directions"][idx] if meta["variant"] in ("optimized_v5", "optimized_v6", "optimized_v7", "optimized_v8", "optimized_v9") else n
        endpoint_error = geo["input_outer_error_deg" if meta["variant"] in ("optimized_v8", "optimized_v9") else "outer_error_deg"][idx]
        distance = WallDistance(trimesh.Trimesh(wall, geo["inner_faces"], process=False))
    model = SmoothHashPINN(wall.min(0), wall.max(0), cfg.PINN).to(cfg.General.DEVICE)
    state = torch.load(root / cfg.Files.MODEL_SAVE_HASH, map_location=cfg.General.DEVICE, weights_only=True)
    model.load_state_dict(state)
    start = wall[idx]
    x = start.copy()
    h = mesh.FIRST_LAYER_THICKNESS
    print(f"Median direction error at guide endpoints (deg): {np.median(endpoint_error):.3f}")
    output = root / "probe_directions.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["wall_id", "layer", "endpoint_error_deg", "network_ratio",
                         "step_to_guide_deg", "step_to_wall_normal_deg", "displacement_to_guide_deg"])
        for layer in range(1, mesh.NUM_LAYERS + 1):
            d = distance(x) if layer > 1 else np.zeros(len(x))
            u, debug = evaluate_pinn_field_3d(model, x, ref, d)
            u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
            x += h * u
            h *= mesh.GROWTH_RATE
            step, displacement = angle(u, t), angle(x - start, t)
            writer.writerows(zip(ids, [layer] * len(ids), endpoint_error, debug["effective_ratio"],
                                 step, angle(u, n), displacement))
            print(f"Layer {layer}: median angle to guide (deg) step={np.median(step):.3f} "
                  f"displacement={np.median(displacement):.3f}")
    print(output)


if __name__ == "__main__":
    main()
