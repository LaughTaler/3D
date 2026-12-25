"""Train and generate a 3D boundary-layer mesh in a dedicated run directory."""

import argparse
from datetime import datetime, timezone
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
SOURCES = {"baseline": ROOT / "baseline", "optimized_v1": ROOT / "optimized_v1",
           "optimized_v2": ROOT, "optimized_v3": ROOT / "optimized_v3",
           "optimized_v4": ROOT / "optimized_v4", "optimized_v5": ROOT / "optimized_v5",
           "optimized_v6": ROOT / "optimized_v6", "optimized_v7": ROOT / "optimized_v7",
           "optimized_v8": ROOT / "optimized_v8", "optimized_v9": ROOT / "optimized_v9"}


def canonical_variant(name):
    # Historical run.json files and V1 commands used "optimized".
    return "optimized_v1" if name == "optimized" else name


INPUTS = {
    "pl001": "pl001_xit.vtk",
    "pl002": "e24.vtk",
    "rabbit": "latest_r.vtk",
    "f6": "f6.vtk",
    "f6_fixed": "f6_fixed.vtk",
    "f6_oldmethod": "f6_oldmethod.vtk",
}
STAGE_ENTRY = """
import importlib.util
import runpy
import sys
from pathlib import Path

script, config_path, seed, steps = sys.argv[1:]
sys.path.insert(0, str(Path(script).parent))
spec = importlib.util.spec_from_file_location('config', config_path)
config = importlib.util.module_from_spec(spec)
sys.modules['config'] = config
spec.loader.exec_module(config)
import numpy as np
import torch
import random
np.random.seed(int(seed))
random.seed(int(seed))
torch.manual_seed(int(seed))
if steps:
    # Both training loops use int(EPOCHS * 0.8).
    config.Training.EPOCHS = (int(steps) * 5 + 3) // 4
runpy.run_path(script, run_name='__main__')
"""


def require_files(paths):
    missing = [str(path) for path in paths if not path.is_file() or not path.stat().st_size]
    if missing:
        raise RuntimeError("Missing or empty files: " + ", ".join(missing))


def run_stage(script, config_path, output, env, stage, *script_args):
    command = [sys.executable, "-u"]
    if config_path is None:
        command.extend([str(script), *map(str, script_args)])
    else:
        command.extend(["-c", STAGE_ENTRY, str(script), str(config_path), env["BL_SEED"], env["BL_STEPS"]])
    with (output / f"{stage}.log").open("a", encoding="utf-8", buffering=1) as log:
        print(f"\n[{stage} started {datetime.now(timezone.utc).isoformat()}]", file=log)
        with subprocess.Popen(command, cwd=output, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                log.write(line)
                print(line, end="", flush=True)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)


def run(args):
    input_path = ROOT / "inputs" / INPUTS[args.case]
    args.variant = canonical_variant(args.variant)
    if args.stage in ("generate", "plot"):
        if args.output is None:
            raise ValueError(f"--stage {args.stage} requires --output pointing to an existing run.")
        meta = ROOT.parent / args.output / "run.json"
        require_files([meta])
        previous = json.loads(meta.read_text(encoding="utf-8"))
        if previous["case"] != args.case or previous["model"] != args.model:
            raise ValueError("Case or model differs from the training run.")
        saved = canonical_variant(previous.get("variant", "baseline"))
        if args.variant and args.variant != saved:
            raise ValueError("Variant differs from the training run. Omit --variant to auto-select.")
        args.variant = saved
        args.seed = previous.get("seed", 42)
    variant = args.variant or ("optimized_v2" if args.model == "hashgrid" else "baseline")
    if variant not in SOURCES or (variant != "baseline" and args.model != "hashgrid"):
        raise ValueError("Optimized training requires HashGrid. Use --variant baseline for MLP.")
    source = SOURCES[variant]
    if args.no_fan and (variant != "optimized_v3" or args.stage not in ("all", "train")):
        raise ValueError("--no-fan is for optimized_v3 training only.")
    if args.no_progress and (variant != "optimized_v4" or args.stage not in ("all", "train")):
        raise ValueError("--no-progress is for optimized_v4 training only.")
    if args.no_concave and (variant != "optimized_v5" or args.stage not in ("all", "train")):
        raise ValueError("--no-concave is for optimized_v5 training only.")
    if args.no_convex and (variant != "optimized_v6" or args.stage not in ("all", "train")):
        raise ValueError("--no-convex is for optimized_v6 training only.")
    print(f"Variant: {variant}, seed: {args.seed}", flush=True)
    scripts = {"train": source / "train_model_3d.py", "generate": source / "generate_mesh_3d.py"}
    plots = {"loss": ROOT / "drawloss.py", "quality": ROOT / "drawhistograms.py"}
    required_files = [source / "prism_quality.py"]
    if variant in ("optimized_v3", "optimized_v4", "optimized_v5") and args.stage in ("train", "all", "check"):
        required_files.extend([source / "fan_geometry.py", source / "fan_loss.py"])
        if variant == "optimized_v5":
            required_files.append(source / "concave_reference.py")
    if args.stage != "plot":
        required_files.extend([input_path, *scripts.values(), source / "config.py", source / "utils.py"])
        if variant in ("optimized_v5", "optimized_v6", "optimized_v7", "optimized_v8", "optimized_v9"):
            required_files.append(source / "concave_check.py")
        if variant in ("optimized_v7", "optimized_v8", "optimized_v9"):
            required_files.append(source / "target_reference.py")
        if variant in ("optimized_v6", "optimized_v7", "optimized_v8", "optimized_v9"):
            required_files.extend(source / name for name in (
                "fan_geometry.py", "concave_reference.py", "convex_reference.py", "fan_check.py"))
    if args.stage in ("check", "all", "generate", "plot"):
        required_files.extend(plots.values())
    require_files(required_files)
    if args.stage == "check":
        print(f"Package files found for {args.case}: {input_path}")
        return

    if args.stage in ("all", "generate", "plot"):
        missing = [module for module in ("numpy", "pandas", "matplotlib", "plotly") if find_spec(module) is None]
        if missing:
            raise RuntimeError("Install the plotting dependencies in requirements.txt: " + ", ".join(missing))

    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{args.case}_{args.model}_{variant}_{uuid4().hex[:6]}"
    output = (ROOT.parent / (args.output or Path("runs") / run_id)).resolve()
    if output.is_relative_to(ROOT):
        raise ValueError(f"Choose an output directory outside the server package: {output}")
    metadata = output / "run.json"
    config_path = output / "config_snapshot.py"
    identity = {"case": args.case, "model": args.model, "variant": variant,
                "seed": args.seed, "steps_override": args.steps}
    model_dir = output / ("hash" if args.model == "hashgrid" else "old")
    checkpoint = model_dir / "pinn_model_3d.pth"
    geometry = model_dir / "geometry_data_3d.npz"

    if args.stage in ("generate", "plot"):
        if args.stage == "generate":
            require_files([checkpoint, geometry])
            if not config_path.is_file():
                print("This older run has no configuration snapshot. Generation will use the current config.py.")
                config_path = source / "config.py"
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError(f"Choose a new or empty output directory: {output}")
        (output / "hash").mkdir()
        (output / "old").mkdir()
        shutil.copyfile(source / "config.py", config_path)
        if variant == "optimized_v3":
            identity["fan_disabled_by_cli"] = args.no_fan
            if args.no_fan:
                with config_path.open("a", encoding="utf8") as cfg:
                    cfg.write("\nTraining.LAMBDA_FAN = 0.0  # --no-fan\n")

        if variant == "optimized_v4":
            identity["progress_disabled_by_cli"] = args.no_progress
            if args.no_progress:
                with config_path.open("a", encoding="utf8") as cfg:
                    cfg.write("\nTraining.LAMBDA_PROGRESS = 0.0  # --no-progress\n")

        if variant == "optimized_v5":
            identity["concave_disabled_by_cli"] = args.no_concave
            if args.no_concave:
                with config_path.open("a", encoding="utf8") as cfg:
                    cfg.write("\nConcaveReference.ENABLED = False  # --no-concave\n")

        if variant == "optimized_v6":
            identity["convex_disabled_by_cli"] = args.no_convex
            if args.no_convex:
                with config_path.open("a", encoding="utf8") as cfg:
                    cfg.write("\nConvexReference.ENABLED = False  # --no-convex\n")

    env = dict(os.environ)
    env.update(
        BL_SEED=str(args.seed),
        BL_STEPS=str(args.steps or ""),
        BL_MESH_INPUT=str(input_path),
        BL_MESH_MODEL="HashGrid" if args.model == "hashgrid" else "MLP",
        BL_MESH_DEVICE=args.device,
        MPLBACKEND="Agg",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"Run directory: {output}", flush=True)

    if args.stage in ("train", "all"):
        run_stage(scripts["train"], config_path, output, env, "train")
        require_files([checkpoint, geometry, model_dir / "loss_log.csv"])
        metadata.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    if args.stage in ("generate", "all"):
        results = [model_dir / "pinn_prism_mesh_3d.vtk", output / "ortho_qualities.npy", output / "skewnesses.npy"]
        results.extend(output / filename for filename in (
            "scaled_jacobians.npy", "minimum_angles_deg.npy",
            "edge_aspect_ratios.npy", "boundary_layer_aspect_ratios.npy",
            "inverted_cells.npy", "mesh_quality_summary.json"))
        before = {path: path.stat().st_mtime_ns for path in results if path.is_file()}
        run_stage(scripts["generate"], config_path, output, env, "generate")
        require_files(results)
        stale = [str(path) for path in before if path.stat().st_mtime_ns == before[path]]
        if stale:
            raise RuntimeError("Generation did not refresh these results: " + ", ".join(stale))
    if args.stage in ("plot", "all", "generate"):
        loss_csv = model_dir / "loss_log.csv"
        require_files([loss_csv, output / "ortho_qualities.npy", output / "skewnesses.npy"])
        run_stage(plots["loss"], None, output, env, "plot", loss_csv)
        run_stage(plots["quality"], None, output, env, "plot")
        require_files([output / name for name in (
            "loss_convergence.pdf", "mesh_quality_histogram.html", "mesh_quality_stats.csv")])
        extra_arrays = ("scaled_jacobians.npy", "minimum_angles_deg.npy", "edge_aspect_ratios.npy",
                        "boundary_layer_aspect_ratios.npy", "inverted_cells.npy")
        if all((output / name).is_file() for name in extra_arrays):
            require_files([output / "mesh_quality_extended.html", output / "mesh_quality_extended_stats.csv"])
    print(f"Finished: {output}")


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=INPUTS, required=True)
    parser.add_argument("--model", choices=("hashgrid", "mlp"), default="hashgrid")
    parser.add_argument("--variant", choices=(*SOURCES, "optimized"),
                        help="HashGrid defaults to optimized_v2. optimized is the legacy alias for optimized_v1.")
    parser.add_argument("--no-fan", action="store_true",
                        help="V3 sampling fix with no fan loss, for a controlled comparison.")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable only V4's projected progress penalty. Keep fan angle supervision.")
    parser.add_argument("--no-concave", action="store_true",
                        help="V5 control with original wall normals and all V4 losses.")
    parser.add_argument("--no-convex", action="store_true",
                        help="V6 control: keep concave adaptation, disable only convex adaptation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="Override actual Adam steps for a short trial.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--stage", choices=("check", "all", "train", "generate", "plot"), default="all")
    parser.add_argument("--output", type=Path,
                        help="Run directory outside the package. Relative paths start at the package's parent.")
    try:
        args = parser.parse_args()
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be in [0, 2**32)")
        if args.steps is not None and (args.steps < 1 or args.stage not in ("all", "train")):
            parser.error("--steps must be positive and is only valid for all/train")
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
