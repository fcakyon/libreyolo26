"""Shared UL37 runner and evaluation helpers for LibreYOLO26."""

from __future__ import annotations

import fcntl
import functools
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

for library in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ.setdefault(f"{library}_NUM_THREADS", "1")

REPO = Path(__file__).resolve().parents[1]
CONFIG_PROTOCOL = "081026"
PROTOCOL = "191026"
CONF_THRES = 0.001
MAX_DET = 300


def add_repo_paths():
    """Add src/ and benchmarks/ to sys.path and return the benchmarks._load module."""
    for subdir in ("src", "benchmarks"):
        path = str(REPO / subdir)
        if path not in sys.path:
            sys.path.insert(0, path)
    import _load as build

    return build


def repo_sha() -> str:
    """Return the current HEAD commit SHA of this repository."""
    return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()


def weight_path(weights_root: Path, size: str, task: str = "det") -> Path:
    """Resolve a released LibreYOLO26 checkpoint under either weights/libreyolo26/ or weights/."""
    suffix = "" if task == "det" else f"-{task}"
    name = f"LibreYOLO26{size}{suffix}.pt"
    nested = weights_root / "libreyolo26" / name
    return nested if nested.is_file() else weights_root / name


def load_fused_model(weights: Path, *, wrap: bool = False):
    """Load and fuse one released LibreYOLO26 checkpoint, optionally wrapping for clean export."""
    import torch

    build = add_repo_paths()
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    model = build.load(ck["arch"], ck["model"])
    model.fuse()
    if wrap:
        from ly26.core import CleanExportWrapper

        model = CleanExportWrapper(model, imgsz=int(ck["imgsz"]))
    return model, ck


def eval_det_kwargs(imgsz: int) -> dict:
    """Return deterministic validation dataset kwargs shared by COCO evaluators."""
    return {
        "imgsz": imgsz,
        "augment": False,
        "mosaic_prob": 0.0,
        "mixup_prob": 0.0,
        "gpu_augment": False,
        "hwc_output": True,
    }


def run_benchmark(benchmark: Path, *args: str, **kwargs) -> subprocess.CompletedProcess:
    """Run the benchmark checkout's isolated UL37 Python runtime."""
    env = {
        **os.environ,
        "YOLO_CONFIG_DIR": str(benchmark / f".config-ul37-{CONFIG_PROTOCOL}"),
        "YOLO_AUTOINSTALL": "False",
    }
    return subprocess.run(
        [str(benchmark / ".venv-ul37/bin/python"), *args], cwd=benchmark, check=True, text=True, env=env, **kwargs
    )


def lock_dataset(run_dir: Path, name: str):
    """Hold an exclusive POSIX lock for one dataset inside the shared run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = (run_dir / f".{name}.lock").open("w")
    fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def benchmark_json(benchmark: Path, code: str, *args: str):
    """Return the JSON printed on the last stdout line of Python executed in the benchmark runtime."""
    return json.loads(run_benchmark(benchmark, "-c", code, *args, stdout=subprocess.PIPE).stdout.splitlines()[-1])


def load_roster(benchmark: Path) -> tuple[list, dict[str, str], dict[str, Path], str]:
    """Return the benchmark fraction, Platform URIs, pinned data.yaml paths and Ultralytics commit SHA."""
    code = (
        "import json, importlib.metadata as m; from val_ultrabench import FRACTION, load_datasets, load_dataset_yamls; "
        "sha = json.loads(m.distribution('ultralytics').read_text('direct_url.json'))['vcs_info']['commit_id']; "
        "print(json.dumps([FRACTION, load_datasets(), {k: str(v) for k, v in load_dataset_yamls().items()}, sha]))"
    )
    fraction, datasets, data_yamls, sha = benchmark_json(benchmark, code)
    return fraction, datasets, {name: Path(path).resolve() for name, path in data_yamls.items()}, sha


def select_datasets(names: list[str], subset: str) -> list[str]:
    """Select a START:STOP slice or comma-separated dataset names in canonical roster order."""
    if ":" in subset:
        selected = names[slice(*(int(value) if value else None for value in subset.split(":")))]
    else:
        requested = subset.split(",")
        if unknown := set(requested) - set(names):
            raise ValueError(f"Unknown UL37 datasets: {sorted(unknown)}")
        selected = [name for name in names if name in requested]
    if not selected:
        raise ValueError(f"Subset {subset!r} selects no datasets")
    return selected


def pending_datasets(run_dir: Path, datasets: dict[str, str], subset: str | None, common: dict) -> dict[str, dict]:
    """Return selected datasets missing args.yaml and reject finished ones with changed provenance."""
    pending = {}
    for name in select_datasets(list(datasets), subset) if subset else datasets:
        expected = {"platform_uri": datasets[name], **common}
        args_path = run_dir / name / "args.yaml"
        if not args_path.is_file():
            pending[name] = expected
            continue
        saved = yaml.safe_load(args_path.read_text())
        if mismatched := {key: (saved.get(key), value) for key, value in expected.items() if saved.get(key) != value}:
            raise ValueError(f"Refusing to skip {name} with changed provenance: {mismatched}")
        print(f"{name}: complete, skipping", flush=True)
    return pending


def write_args(output_dir: Path, provenance: dict) -> None:
    """Write args.yaml atomically as the completion marker for one dataset."""
    temporary = output_dir / "args.tmp"
    temporary.write_text(yaml.safe_dump(provenance, sort_keys=False))
    temporary.replace(output_dir / "args.yaml")


@functools.lru_cache
def sha256(path: Path) -> str:
    """Calculate the SHA-256 hex digest of a file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
