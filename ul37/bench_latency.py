#!/usr/bin/env python3
"""Build, guard, and time RTX PRO 6000 TensorRT FP16 latency for LibreYOLO26 alongside YOLO26n and YOLO27.

Usage (from ~/dev/ultralytics-private with CUDA_VISIBLE_DEVICES unset):
    .venv-latency/bin/python bench_latency.py build SESSION GPU STAGE [variants]
    .venv-latency/bin/python bench_latency.py time SESSION GPU [variants] [--rounds 8]
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

YOLOS = ("yolo26n", "yolo27n", "yolo27s", "yolo27m", "yolo27l")
LY26 = ("n", "s", "m", "l", "xl")


def query(gpu: str, fields: str) -> list[str]:
    """Return one nvidia-smi query line for a physical GPU as a flat list of strings."""
    kind = "compute-apps" if fields == "pid" else "gpu"
    cmd = ["nvidia-smi", "-i", gpu, f"--query-{kind}={fields}", "--format=csv,noheader,nounits"]
    return subprocess.check_output(cmd, text=True).replace(",", " ").split()


def sorted_cos(a, b) -> float:
    """Return cosine similarity after sorting each array along the query axis."""
    import numpy as np

    x, y = np.sort(a, 1).ravel(), np.sort(b, 1).ravel()
    return float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))


def run_time(args: argparse.Namespace) -> None:
    """Run alternating forward and reversed latency timing rounds on an exclusive GPU."""
    from latency_bench_common import env_info

    def wait_exclusive() -> None:
        for _ in range(1080):
            mem, util = map(int, query(args.gpu, "memory.used,utilization.gpu"))
            if mem < 100 and util < 5 and not query(args.gpu, "pid"):
                return
            time.sleep(20)
        sys.exit(f"ABORT gpu {args.gpu} not exclusive after 6 h")

    def settle(done) -> int:
        prev, flat = 999, 0
        while True:
            temp = int(query(args.gpu, "temperature.gpu")[0])
            flat = flat + 1 if temp >= prev else 0
            prev = temp
            if done(temp, flat):
                return temp
            time.sleep(20)

    dest = Path("runs/latency") / args.session
    variants = json.loads((dest / "variants.json").read_text())
    env = {**env_info(args.gpu), "cohort": "rtx6000_trt11_profilemodels_w10_n100_min60_fresh_cooldown"}
    out, smi = dest / "results.csv", dest / "smi"
    smi.mkdir(exist_ok=True)
    fields = "timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu"
    logger = [
        "nvidia-smi",
        "-i",
        args.gpu,
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
        "-lms",
        "1000",
    ]
    wait_exclusive()
    floor = settle(lambda _t, flat: flat >= 3)
    print(f"gpu {args.gpu} idle floor {floor}C", flush=True)
    order = args.variants.split(",") if args.variants else list(variants)
    for r in range(1, args.rounds + 1):
        for name in order if r % 2 else order[::-1]:
            v = variants[name]
            t0 = settle(lambda t, flat: (t <= floor + 1 and flat >= 2) or flat >= 4)
            wait_exclusive()
            log = smi / f"{name}-gpu{args.gpu}-r{r}.csv"
            with log.open("w") as f:
                smi_log = subprocess.Popen(logger, stdout=f)
                cmd = [sys.executable, __file__, "measure", args.gpu, v["engine"], str(v["imgsz"])]
                ms = float(subprocess.check_output(cmd, text=True, timeout=3600).split()[-1])
                smi_log.terminate()
                smi_log.wait(timeout=5)
            samples = [line.split(", ") for line in log.read_text().splitlines() if line.strip()]
            busy = [int(s[2]) for s in samples if int(s[4]) >= 50]
            row = {
                "variant": name,
                "round": r,
                "imgsz": v["imgsz"],
                "ms": ms,
                "temp_start": t0,
                "temp_peak": max((int(s[1]) for s in samples), default=t0),
                "sm_mhz_busy": round(statistics.mean(busy)) if busy else "",
                "load1": os.getloadavg()[0],
                "utc": time.strftime("%FT%TZ", time.gmtime()),
                **env,
            }
            with out.open("a", newline="") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                writer = csv.DictWriter(f, fieldnames=list(row))
                if not f.tell():
                    writer.writeheader()
                writer.writerow(row)
            print(f"ROUND {r} {name} {ms:.4f} ms {t0}->{row['temp_peak']}C {row['sm_mhz_busy']} MHz", flush=True)


def run_build(args: argparse.Namespace) -> None:
    """Build static batch-1 FP16 TensorRT engines and verify LibreYOLO26 outputs against .ref.npz."""
    import numpy as np
    import torch
    from latency_bench_common import build_variant, env_info
    from ultralytics.engine import exporter
    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.utils.export.engine import onnx2engine

    exporter.check_data_portable = lambda _data: False
    dest = Path("runs/latency") / args.session
    stage = Path(args.stage)
    assert not query(args.gpu, "pid"), f"GPU {args.gpu} is not exclusive"
    ly_dir = stage / "libreyolo26-onnx"
    ly_info = json.loads((ly_dir / "export_info.json").read_text())
    only = set(args.variants.split(",")) if args.variants else None

    dest.mkdir(parents=True, exist_ok=False)
    print(env_info(args.gpu), flush=True)
    uv = [str(Path.home() / ".local/bin/uv"), "pip", "freeze", "--python", sys.executable]
    (dest / "pip-freeze.txt").write_text(subprocess.check_output(uv, text=True))

    shas = dict(line.split()[::-1] for line in (stage / "weights/sha256.txt").read_text().splitlines())
    passed, failed = {}, []
    for name in YOLOS:
        if only and name not in only:
            continue
        weights = dest / "weights" / f"{name}.pt"
        weights.parent.mkdir(exist_ok=True)
        shutil.copy2(stage / "weights" / f"{name}.pt", weights)
        with weights.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        assert digest == shas[f"{name}.pt"], f"{name} sha256 mismatch"
        engine = build_variant(name, weights, dest, [640, 640], "0").engine
        passed[name] = {"engine": str(engine.resolve()), "imgsz": 640}
        print(f"BUILT {name} {engine.name}", flush=True)

    for s in LY26:
        name = f"libreyolo26-{s}"
        if only and name not in only:
            continue
        info = ly_info[s]
        imgsz, nc = int(info["imgsz"]), int(info["nc"])
        src, engine = dest / f"{name}.onnx", dest / f"{name}.engine"
        shutil.copy2(ly_dir / f"{name}.onnx", src)
        meta = {
            "description": f"{name} COCO, latency timing only",
            "task": "detect",
            "stride": 32,
            "batch": 1,
            "imgsz": [imgsz, imgsz],
            "names": {i: f"class{i}" for i in range(nc)},
            "args": {"batch": 1, "quantize": 16, "nms": False, "dynamic": False},
        }
        onnx2engine(
            str(src), engine, quantize=16, shape=(1, 3, imgsz, imgsz), metadata=meta, has_deim=False, prefix=name
        )
        ref = np.load(ly_dir / f"{name}.ref.npz")
        keys = dict.fromkeys(k.split("/")[0] for k in ref.files)
        backend = AutoBackend(str(engine), device=torch.device("cuda", 0))
        ok = True
        for key in keys:
            im = ref[f"{key}/images"]
            ref_boxes, ref_scores = ref[f"{key}/boxes"], ref[f"{key}/scores"]
            raw = backend(torch.from_numpy(im).cuda())
            outs = dict(zip(backend.output_names, (t.float().cpu().numpy() for t in raw)))
            boxes, scores = outs["boxes"], outs["scores"]
            cos = min(sorted_cos(ref_boxes, boxes), sorted_cos(ref_scores, scores))
            good = bool(np.isfinite(boxes).all() and np.isfinite(scores).all()) and cos >= 0.99
            ok &= good
            print(f"GUARD {name} {key:14s} {'OK' if good else 'FAIL'} min sorted_cos {cos:.6f}", flush=True)
        del backend
        if ok:
            passed[name] = {"engine": str(engine.resolve()), "imgsz": imgsz}
        else:
            failed.append(name)
        print(f"BUILT {name} {engine.name} guard={'OK' if ok else 'FAIL'}", flush=True)

    (dest / "variants.json").write_text(json.dumps(passed, indent=2))
    if failed:
        sys.exit(f"STOP guard failed: {failed}")
    print(f"DONE {len(passed)} variants in {dest}", flush=True)


def main() -> None:
    """Dispatch build, time, or measure mode for LibreYOLO26 vs YOLO27 RTX PRO 6000 latency."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("build")
    p.add_argument("session")
    p.add_argument("gpu")
    p.add_argument("stage")
    p.add_argument("variants", nargs="?")
    p = modes.add_parser("time")
    p.add_argument("session")
    p.add_argument("gpu")
    p.add_argument("variants", nargs="?")
    p.add_argument("--rounds", type=int, default=8)
    p = modes.add_parser("measure")
    p.add_argument("gpu")
    p.add_argument("engine")
    p.add_argument("imgsz")
    args = parser.parse_args()

    sys.path.insert(0, str(Path.cwd()))
    if args.mode == "time":
        run_time(args)
        return

    os.environ |= {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": args.gpu, "YOLO_AUTOINSTALL": "false"}
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.home() / "latency-ul37/ycfg"))
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    import tensorrt  # noqa: F401
    import torch

    assert f"GPU-{torch.cuda.get_device_properties(0).uuid}" == query(args.gpu, "uuid")[0], "GPU pinning mismatch"
    if args.mode == "measure":
        from ultralytics.utils.benchmarks import ProfileModels

        print(ProfileModels([], imgsz=int(args.imgsz), device="0").profile_tensorrt_model(args.engine)[0])
        return
    run_build(args)


if __name__ == "__main__":
    main()
