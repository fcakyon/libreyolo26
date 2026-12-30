#!/usr/bin/env python3
"""Train LibreYOLO26 on Platform-backed UL37 datasets and save canonical prediction artifacts."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ul37_common import (
    CONF_THRES,
    MAX_DET,
    PROTOCOL,
    REPO,
    benchmark_json,
    load_roster,
    lock_dataset,
    pending_datasets,
    repo_sha,
    run_benchmark,
    sha256,
    weight_path,
    write_args,
)

RUNNER_SHA256 = sha256(Path(__file__))
BATCH, SEED, IMGSZ = 16, 0, 640
TRAIN_WORKERS = 8
IOU_THRES = 0.65
CLS_HEAD = "head.cls_preds."
DROP_CKPT_KEYS = ("optimizer", "train_model", "ema", "rng_state", "scaler")

DATA_INFO_BATCH = """
import json, sys
import ultralytics.data.utils as data_utils
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
data_utils.is_dir_writeable = lambda path: False
imgsz, batch = int(sys.argv[1]), int(sys.argv[2])
cfg = get_cfg(overrides={"task": "detect", "imgsz": imgsz, "cache": False, "workers": 0})
out = {}
for name, yaml_path in json.loads(sys.argv[3]).items():
    data = check_det_dataset(yaml_path, autodownload=False)
    train_ds = build_yolo_dataset(cfg, data["train"], batch, data, mode="val", stride=32)
    val_ds = build_yolo_dataset(cfg, data["val"], batch, data, mode="val", stride=32)
    max_boxes = max((len(lbl["cls"]) for lbl in train_ds.labels), default=0)
    out[name] = [len(data["names"]), max_boxes, val_ds.im_files]
print(json.dumps(out))
"""


def build_init(size: str, weights: Path) -> tuple[Path, Path]:
    """Save the released LibreYOLO26 detector without its class head and return (source, init)."""
    import torch

    source = weight_path(weights, size)
    init = REPO / f"weights/ul37/libreyolo26_{size}_ul37_init.pt"
    if not init.is_file():
        ck = torch.load(source, map_location="cpu", weights_only=True)
        stripped = {k: v for k, v in ck["model"].items() if not k.startswith(CLS_HEAD)}
        assert len(stripped) < len(ck["model"]), f"No {CLS_HEAD}* keys found in {source}"
        init.parent.mkdir(parents=True, exist_ok=True)
        tmp = init.with_suffix(".tmp")
        torch.save({"model": stripped, "model_family": ck["model_family"]}, tmp)
        tmp.replace(init)
    return source, init


def strip_checkpoint(src: Path, dst: Path) -> int:
    """Save an inference-only copy of best.pt and return its recorded best epoch."""
    import torch

    ck = torch.load(src, map_location="cpu", weights_only=True)
    epoch = int(ck.get("best_epoch", ck.get("epoch", -1)))
    slim = {k: v for k, v in ck.items() if k not in DROP_CKPT_KEYS}
    tmp = dst.with_suffix(".tmp")
    torch.save(slim, tmp)
    tmp.replace(dst)
    dst.chmod(0o664)
    return epoch


def save_predictions(size: str, checkpoint: Path, val_files: list[str], output: Path) -> tuple[int, int]:
    """Write FP32 detections for val_files in canonical Ultra Benchmark JSON format."""
    import cv2
    import numpy as np
    import torch
    from libreyolo.models.libreyolo26.model import LibreYOLO26
    from libreyolo.postprocess.libreyolo26 import postprocess
    from libreyolo.preprocess.libreyolo26 import letterbox

    wrapper = LibreYOLO26(str(checkpoint), size=size, device="cuda")
    model = wrapper.model.eval()
    records = []
    with torch.inference_mode():
        for start in range(0, len(val_files), BATCH):
            batch_paths = val_files[start : start + BATCH]
            imgs, metas = [], []
            for img_path in batch_paths:
                bgr = cv2.imread(img_path)
                if bgr is None:
                    raise FileNotFoundError(f"Failed to read validation image: {img_path}")
                h, w = bgr.shape[:2]
                canvas = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), IMGSZ)
                imgs.append(canvas.transpose(2, 0, 1))
                metas.append((Path(img_path).name, (w, h)))
            x = torch.from_numpy(np.stack(imgs)).to(device="cuda", dtype=torch.float32).div_(255.0)
            boxes_all, scores_all = model(x)
            for i, (file_name, orig_size) in enumerate(metas):
                det = postprocess(
                    (boxes_all[i : i + 1], scores_all[i : i + 1]),
                    task="detect",
                    size=size,
                    conf_thres=CONF_THRES,
                    iou_thres=IOU_THRES,
                    input_size=IMGSZ,
                    original_size=orig_size,
                    max_det=MAX_DET,
                )
                for (x1, y1, x2, y2), score, label in zip(
                    det["boxes"].tolist(), det["scores"].tolist(), det["classes"].tolist()
                ):
                    records.append(
                        {
                            "file_name": file_name,
                            "category_id": int(label) + 1,
                            "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],
                            "score": round(score, 5),
                        }
                    )
    output.write_text(json.dumps(records))
    return int(wrapper.nb_classes), len(val_files)


def train_data_yaml(data_yaml: Path, output_dir: Path) -> Path:
    """Return data_yaml, or an RGB copy in output_dir when channels is unsupported multispectral."""
    from libreyolo.data.utils import _resolve_dataset_path
    from libreyolo.utils.input_channels import dataset_channels

    cfg = yaml.safe_load(data_yaml.read_text())
    try:
        dataset_channels(cfg)
        return data_yaml
    except ValueError:
        channels = cfg.get("channels")
        if type(channels) is not int or channels <= 3:
            raise
    del cfg["channels"]
    cfg["path"] = str(_resolve_dataset_path(cfg, data_yaml))
    path = output_dir / "train_data.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"{data_yaml}: unsupported channels={channels}, training as RGB via {path}", flush=True)
    return path


def _train_dataset(
    args: argparse.Namespace,
    run_dir: Path,
    name: str,
    expected: dict,
    data_yaml: Path,
    info: tuple[int, int, list[str]],
    source: Path,
    init: Path,
) -> None:
    """Train, predict, clean up scratch files and write args.yaml for one locked dataset."""
    import torch
    from libreyolo.models.libreyolo26.model import LibreYOLO26

    output_dir = run_dir / name
    if (output_dir / "args.yaml").is_file():
        return
    scratch_root = run_dir / ".scratch"
    scratch = scratch_root / name
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    num_classes, max_boxes, val_files = info
    max_labels = max(300, max_boxes)
    last = scratch / "weights/last.pt"
    resuming = last.is_file()
    print(
        f"{name}: {data_yaml.parent} num_classes={num_classes} "
        f"max_boxes={max_boxes} max_labels={max_labels} val={len(val_files)} resume={resuming}",
        flush=True,
    )
    model = LibreYOLO26(None, size=args.size, nb_classes=num_classes, task="detect", device="cuda")
    if not resuming:
        before = {k: v.clone() for k, v in model.model.state_dict().items() if k.startswith(CLS_HEAD)}
        loaded_count = model.load_pretrained(init)
        after = model.model.state_dict()
        assert loaded_count == len(after) - len(before), (loaded_count, len(after), len(before))
        assert all(torch.equal(v, after[k]) for k, v in before.items()), "head.cls_preds overwritten"
    model.train(
        data=str(train_data_yaml(data_yaml, output_dir)),
        epochs=args.epochs,
        batch=BATCH,
        imgsz=IMGSZ,
        seed=SEED,
        device="0",
        resume=str(last) if resuming else False,
        pretrained=None,
        project=str(scratch_root),
        name=name,
        exist_ok=True,
        workers=TRAIN_WORKERS,
        amp_dtype="bfloat16",
        patience=0,
        eval_interval=1,
        max_labels=max_labels,
    )
    best_src = scratch / "weights/best.pt"
    assert best_src.is_file(), f"Missing best checkpoint: {best_src}"
    best_dst = output_dir / "best.pt"
    final_epoch = strip_checkpoint(best_src, best_dst)
    del model

    head_nc, val_count = save_predictions(args.size, best_dst, val_files, output_dir / "predictions.json")
    assert head_nc == num_classes, (head_nc, num_classes)
    for item in scratch.iterdir():
        if item.name == "weights":
            continue
        dest = output_dir / item.name
        if dest.exists():
            shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
        shutil.move(str(item), str(dest))
    shutil.rmtree(scratch)
    gc.collect()
    torch.cuda.empty_cache()
    write_args(
        output_dir,
        {
            **expected,
            "runner_sha256": RUNNER_SHA256,
            "data": str(data_yaml),
            "num_classes": num_classes,
            "max_boxes": max_boxes,
            "max_labels": max_labels,
            "num_workers": TRAIN_WORKERS,
            "source_model": str(source),
            "final_epoch": final_epoch,
            "val_images": val_count,
            "prediction_checkpoint": str(best_dst),
        },
    )


def train_run(args: argparse.Namespace, run_dir: Path) -> None:
    """Train every pending UL37 dataset assigned to this shard and write canonical outputs."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    import torch

    fraction, datasets, data_yamls, ultralytics_sha = load_roster(args.benchmark)
    source, init = build_init(args.size, args.weights)
    common = {
        "family": "libreyolo26",
        "size": args.size,
        "repo_sha": repo_sha(),
        "libreyolo_version": importlib.metadata.version("libreyolo"),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "ultralytics_sha": ultralytics_sha,
        "roster_sha256": sha256(args.benchmark / "ul37_platform_uris.txt"),
        "dataset_pins_sha256": sha256(args.benchmark / "ul37_datasets.txt"),
        "source_sha256": sha256(source),
        "init_sha256": sha256(init),
        "fraction": fraction,
        "epochs": args.epochs,
        "batch": BATCH,
        "imgsz": IMGSZ,
        "seed": SEED,
        "conf_thres": CONF_THRES,
        "iou_thres": IOU_THRES,
        "max_det": MAX_DET,
    }
    pending = pending_datasets(run_dir, datasets, args.subset, common)
    if not pending:
        return
    infos = benchmark_json(
        args.benchmark,
        DATA_INFO_BATCH,
        str(IMGSZ),
        str(BATCH),
        json.dumps({name: str(data_yamls[name]) for name in pending}),
    )
    for name, expected in pending.items():
        try:
            lock = lock_dataset(run_dir, name)
        except BlockingIOError:
            print(f"{name}: locked by another runner, skipping", flush=True)
            continue
        with lock:
            _train_dataset(args, run_dir, name, expected, data_yamls[name], infos[name], source, init)


def main() -> None:
    """Train or score one LibreYOLO26 UL37 run."""
    os.umask(0o002)
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=("n", "s", "m", "l", "xl"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--subset", help="Dataset slice like 0:19 or comma-separated dataset names")
    parser.add_argument("--name")
    parser.add_argument("--project", type=Path, required=True, help="Output root, runs go to PROJECT/NAME/multitrain")
    parser.add_argument("--benchmark", type=Path, required=True, help="UL37 benchmark checkout with val_ultrabench.py")
    parser.add_argument("--weights", type=Path, required=True, help="Released weights root holding libreyolo26/")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--native-size-bins", action="store_true")
    args = parser.parse_args()

    name = args.name or f"ultrabench-{PROTOCOL}-libreyolo26-{args.size}"
    run_dir = (args.project / name / "multitrain").resolve()
    if not args.val_only:
        train_run(args, run_dir)
    if args.val_only or not args.subset:
        run_benchmark(
            args.benchmark,
            "val_ultrabench.py",
            str(run_dir),
            *(["--native-size-bins"] if args.native_size_bins else []),
        )


if __name__ == "__main__":
    main()
