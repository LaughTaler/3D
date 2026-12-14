"""Run a migrated 3D case without writing into the preserved experiment archive.

The current and git-head sources are reference versions, not verified frozen
publication implementations. Existing archived parameters may also differ from
the parameters used to produce the archived results.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {"pl001": "pl001_xit.vtk", "pl002": "e24.vtk", "rabbit": "latest_r.vtk"}
ARCHIVE_ROOT = ROOT / "hash" / "Ablation_new" / "newinput"
SOURCE_NAMES = ("train_model_3d.py", "generate_mesh_3d.py", "utils.py")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Check or run one migrated 3D structure experiment in an isolated directory.",
        epilog=(
            "Neither current nor git-head is a verified publication-frozen version. "
            "This wrapper relocates paths; it does not promise exact historical reproduction. "
            "check uses only the Python standard library and does not test runtime dependencies. "
            "generate uses archived weights; train starts a new training run."
        ),
    )
    result.add_argument("--case", choices=tuple(INPUTS), required=True)
    result.add_argument("--variant", choices=("hashgrid", "mlp"), default="hashgrid")
    result.add_argument("--action", choices=("check", "train", "generate"), default="check")
    result.add_argument("--source", choices=("current", "git-head"), default="current")
    result.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    result.add_argument("--output", type=Path, help="New or empty output directory; default: runs/<unique>.")
    return result


def source_dir(source: str) -> Path:
    return ROOT if source == "current" else ROOT / "snapshots" / "git_HEAD"


def literal_model_type(path: Path) -> str | None:
    """Read the archived selector without executing config.py or importing torch."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PINN":
            for statement in node.body:
                if isinstance(statement, ast.Assign):
                    for target in statement.targets:
                        if isinstance(target, ast.Name) and target.id == "MODEL_TYPE":
                            try:
                                return ast.literal_eval(statement.value)
                            except (ValueError, TypeError):
                                return None
    return None


def inspect(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    archive = ARCHIVE_ROOT / "structure" / args.case / args.variant
    sources = source_dir(args.source)
    input_path = ROOT / INPUTS[args.case]
    required = [input_path, archive / "config.py", *(sources / name for name in SOURCE_NAMES)]
    if args.source == "current":
        required.append(sources / "prism_quality.py")
    # A new training run only needs its configuration and input. check verifies
    # that the preserved inference inputs are also available after restoration.
    if args.action in ("check", "generate"):
        required += [archive / "pinn_model_3d.pth", archive / "geometry_data_3d.npz"]
    missing = []
    for path in required:
        ok = path.is_file() and path.stat().st_size > 0
        print(f"[{'OK' if ok else 'MISSING'}] {path}")
        if not ok:
            missing.append(path)
    if missing:
        raise ValueError("Required files are missing or empty. Restore the data archives first.")
    expected = "HashGrid" if args.variant == "hashgrid" else "MLP"
    archived_type = literal_model_type(archive / "config.py")
    if archived_type != expected:
        raise ValueError(f"Archived MODEL_TYPE={archived_type!r}; expected {expected!r}. No override made.")
    print(f"Archived MODEL_TYPE: {archived_type}; source: {args.source}.")
    print("This is a file check, not a runtime test or proof of historical reproduction.")
    return archive, sources, input_path


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def create_output(args: argparse.Namespace) -> Path:
    name = f"{datetime.now(timezone(timedelta(hours=8))):%Y%m%dT%H%M%S%z}_{args.case}_{args.variant}_{args.action}_{uuid.uuid4().hex[:8]}"
    output = (args.output if args.output is not None else ROOT / "runs" / name).resolve()
    if is_within(output, ARCHIVE_ROOT.resolve()) or is_within(output, (ROOT / "snapshots").resolve()):
        raise ValueError("Output must be outside the preserved experiment archive and source snapshots.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be new or empty; refusing to reuse: {output}")
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("hash", "old", "inputs"):
        (output / folder).mkdir()
    return output


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path, device: str):
    # Hide CUDA before torch/config import when CPU was explicitly selected.
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but torch reports CUDA unavailable.")
    spec = importlib.util.spec_from_file_location("config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load archived config: {path}")
    config = importlib.util.module_from_spec(spec)
    sys.modules["config"] = config
    spec.loader.exec_module(config)
    use_cuda = device != "cpu" and torch.cuda.is_available()
    config.General.USE_DEVICE = "cuda" if use_cuda else "cpu"
    config.General.DEVICE = torch.device("cuda:0" if use_cuda else "cpu")
    return config


def relocate(config, archive: Path, output: Path, input_path: Path, action: str) -> dict[str, str]:
    files = config.Files
    for name, value in list(vars(files).items()):
        if name.startswith("_") or not isinstance(value, str):
            continue
        if name == "INPUT_VTK":
            setattr(files, name, str(input_path.resolve()))
        else:
            directory = output / ("hash" if name.endswith("_HASH") else "old")
            basename = Path(value.replace("\\", "/")).name
            if not basename or basename in (".", ".."):
                raise ValueError(f"Invalid archived Files.{name}: {value!r}")
            setattr(files, name, str(directory / basename))
    if action == "generate":
        for basename, attributes in (
            ("pinn_model_3d.pth", ("MODEL_SAVE", "MODEL_SAVE_HASH")),
            ("geometry_data_3d.npz", ("GEOMETRY_SAVE", "GEOMETRY_SAVE_HASH")),
        ):
            staged = output / "inputs" / basename
            shutil.copy2(archive / basename, staged)
            for name in attributes:
                setattr(files, name, str(staged))
    if hasattr(config, "MeshGeneration"):
        config.MeshGeneration.HI_SHRINK_DEBUG_CSV = str(output / "hash" / "hi_shrink_debug.csv")
    return {name: value for name, value in vars(files).items() if not name.startswith("_") and isinstance(value, str)}


def execute(args: argparse.Namespace, archive: Path, sources: Path, input_path: Path) -> Path:
    output = create_output(args)
    manifest_path = output / "run_manifest.json"
    manifest = {
        "status": "starting", "case": args.case, "variant": args.variant,
        "action": args.action, "source": args.source, "archive": str(archive),
        "input": str(input_path), "output": str(output), "python": sys.version,
        "warning": "Current and HEAD sources are not verified publication-frozen versions.",
        "source_sha256": {name: sha256(sources / name) for name in SOURCE_NAMES},
        "archive_config_sha256": sha256(archive / "config.py"),
    }
    previous_cwd = Path.cwd()
    previous_path = sys.path[:]
    try:
        shutil.copy2(archive / "config.py", output / "archive_config.py")
        sys.path.insert(0, str(sources))
        config = load_config(archive / "config.py", args.device)
        manifest["device"] = str(config.General.DEVICE)
        manifest["resolved_files"] = relocate(config, archive, output, input_path, args.action)
        manifest["status"] = "running"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.chdir(output)
        print(f"Output directory: {output}", flush=True)
        script = "train_model_3d.py" if args.action == "train" else "generate_mesh_3d.py"
        runpy.run_path(str(sources / script), run_name="__main__")
        suffix = "_HASH" if args.variant == "hashgrid" else ""
        if args.action == "train":
            expected = [Path(getattr(config.Files, name + suffix)) for name in (
                "MODEL_SAVE", "GEOMETRY_SAVE", "BOUNDARY_VIZ", "SOLUTION_VIZ")]
            expected.append(output / ("hash" if args.variant == "hashgrid" else "old") / "loss_log.csv")
        else:
            expected = [Path(getattr(config.Files, "FINAL_PRISM_MESH" + suffix)),
                        output / "ortho_qualities.npy", output / "skewnesses.npy"]
            if args.source == "current":
                expected.extend(output / filename for filename in (
                    "scaled_jacobians.npy", "minimum_angles_deg.npy",
                    "edge_aspect_ratios.npy", "boundary_layer_aspect_ratios.npy",
                    "inverted_cells.npy"))
        absent = [str(path) for path in expected if not path.is_file() or path.stat().st_size == 0]
        if absent:
            raise RuntimeError("Original script did not produce all required outputs (it may have caught an exception): " + "; ".join(absent))
        manifest["status"] = "complete"
        manifest["verified_outputs"] = [str(path) for path in expected]
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        os.chdir(previous_cwd)
        sys.path[:] = previous_path
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def main() -> int:
    args = parser().parse_args()
    try:
        archive, sources, input_path = inspect(args)
        if args.action == "check":
            return 0
        output = execute(args, archive, sources, input_path)
        print(f"Completed; required outputs verified: {output}")
        return 0
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
