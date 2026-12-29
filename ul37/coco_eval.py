#!/usr/bin/env python3
"""Evaluate a released LibreYOLO26 COCO detector on COCO val2017 and COCO-SAMA in FP32.

Predict runs the repo's own COCODetDataset (640 letterbox) and fused CleanExportWrapper in FP32 with
conf=0.001, checkpoint nms_iou (0.70) and max_det=300, saving 91-space COCO category ids and xywh boxes in
original image pixels. Score evaluates those detections with faster-coco-eval==1.7.0 against each annotation file.

Usage:
    CUDA_VISIBLE_DEVICES=0 python ul37/coco_eval.py /path/to/LibreYOLO26n.pt \
        --images /data/shared-datasets/coco/images/val2017 --name libreyolo26-n --output out \
        --ann coco=/data/shared-datasets/coco/annotations/instances_val2017.json \
        sama-coco=/data/shared-datasets/sama-coco/annotations/instances_val2017.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ul37_common import (
    CONF_THRES,
    MAX_DET,
    add_repo_paths,
    eval_det_kwargs,
    load_fused_model,
    sha256,
)

add_repo_paths()
from ly26.core import (
    COCO80_CAT_IDS,
    CleanExportWrapper,
    COCODetDataset,
    collate_det_batch,
    postprocess,
)

STATS_MAP = {
    "map50_95": "AP_all",
    "map50": "AP_50",
    "map50_95_small": "AP_small",
    "map50_95_medium": "AP_medium",
    "map50_95_large": "AP_large",
}


def predict(
    weights: Path,
    images: Path,
    ann_file: Path,
    output: Path,
    batch: int,
    engine: Path | None = None,
    *,
    model=None,
    ck: dict | None = None,
    loader: DataLoader | None = None,
) -> tuple[list[dict], int, float, str]:
    """Write COCO-format detections and return (records, imgsz, iou_thresh, sha256)."""
    if ck is None:
        if engine is None:
            model, ck = load_fused_model(weights, wrap=True)
        else:
            ck = torch.load(weights, map_location="cpu", weights_only=True)
    imgsz = int(ck["imgsz"])
    iou_thresh = float(ck["nms_iou"])
    if loader is None:
        data = COCODetDataset(images, ann_file, **eval_det_kwargs(imgsz))
        loader = DataLoader(data, batch_size=batch, num_workers=2, pin_memory=True, collate_fn=collate_det_batch)

    if engine is not None:
        import tensorrt as trt

        raw = engine.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        ctx = runtime.deserialize_cuda_engine(raw[4 + int.from_bytes(raw[:4], "little") :]).create_execution_context()
        io = {}
        for name in map(ctx.engine.get_tensor_name, range(ctx.engine.num_io_tensors)):
            dtype = getattr(torch, trt.nptype(ctx.engine.get_tensor_dtype(name)).__name__)
            io[name] = torch.empty(tuple(ctx.engine.get_tensor_shape(name)), dtype=dtype, device="cuda")
            ctx.set_tensor_address(name, io[name].data_ptr())
        out_names = ("boxes", "scores") if {"boxes", "scores"} <= io.keys() else tuple(n for n in io if n != "images")

        def run_model(x: torch.Tensor):
            io["images"].copy_(x.to(io["images"].dtype))
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            return tuple(io[name] for name in out_names)
    else:
        digest = sha256(weights)
        if not isinstance(model, CleanExportWrapper):
            model = CleanExportWrapper(model, imgsz=imgsz)
        run_model = model.cuda().eval()

    records = []
    with torch.inference_mode():
        for imgs, _gb, _gl, _gm, metas in loader:
            imgs = imgs.cuda(non_blocking=True)
            if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
                imgs = imgs.permute(0, 3, 1, 2)
            if imgs.dtype == torch.uint8:
                imgs = imgs.float().mul_(1.0 / 255.0)
            boxes_xyxy, scores = run_model(imgs)
            dets = postprocess(
                boxes_xyxy.float(), scores.float(), conf_thresh=CONF_THRES, iou_thresh=iou_thresh, max_det=MAX_DET
            )
            for (b, s, c), meta in zip(dets, metas):
                if len(b) == 0:
                    continue
                b_np = b.cpu().numpy()
                s_np = s.cpu().numpy()
                c_np = c.cpu().numpy()
                scale, px, py = float(meta["scale"]), float(meta["pad_x"]), float(meta["pad_y"])
                b_np[:, 0::2] = np.clip((b_np[:, 0::2] - px) / scale, 0.0, float(meta["orig_w"]))
                b_np[:, 1::2] = np.clip((b_np[:, 1::2] - py) / scale, 0.0, float(meta["orig_h"]))
                ws, hs = b_np[:, 2] - b_np[:, 0], b_np[:, 3] - b_np[:, 1]
                keep = (ws > 0.0) & (hs > 0.0)
                img_id = int(meta["img_id"])
                for x1, y1, bw, bh, sc, ci in zip(
                    np.round(b_np[keep, 0], 2).tolist(),
                    np.round(b_np[keep, 1], 2).tolist(),
                    np.round(ws[keep], 2).tolist(),
                    np.round(hs[keep], 2).tolist(),
                    np.round(s_np[keep], 5).tolist(),
                    c_np[keep].tolist(),
                ):
                    records.append(
                        {"image_id": img_id, "category_id": COCO80_CAT_IDS[ci], "bbox": [x1, y1, bw, bh], "score": sc}
                    )
    output.write_text(json.dumps(records))
    return records, imgsz, iou_thresh, digest


def score(detections: list[dict], anns: dict[str, Path]) -> tuple[dict[str, list[float]], dict[str, dict[str, float]]]:
    """Score COCO detections in memory with faster-coco-eval against every given annotation file."""
    from faster_coco_eval import COCO, COCOeval_faster

    stat_keys = tuple(STATS_MAP.values())
    pct, frac, reference = {}, {}, None
    for name, path in anns.items():
        gt = COCO(str(path))
        ids = (sorted(gt.getImgIds()), gt.getCatIds())
        assert reference in (None, ids), f"{path} differs from first annotation file"
        reference = ids
        ev = COCOeval_faster(gt, gt.loadRes(detections), iouType="bbox", print_function=lambda *_: None)
        ev.params.imgIds = ids[0]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        stats = ev.stats_as_dict
        pct[name] = [round(stats[k] * 100, 2) for k in stat_keys]
        frac[name] = {k: round(float(stats[v]), 4) for k, v in STATS_MAP.items()}
    return pct, frac


def run_coco_eval(
    weights: Path,
    images: Path,
    anns: dict[str, Path],
    output: Path,
    name: str,
    *,
    batch: int = 16,
    engine: Path | None = None,
    model=None,
    ck: dict | None = None,
    loader: DataLoader | None = None,
) -> dict:
    """Predict, score, save JSON receipts, and return the summary dict for one checkpoint or engine."""
    output.mkdir(parents=True, exist_ok=True)
    results = output / f"{name}.json"
    detections, imgsz, iou_thresh, full_sha = predict(
        weights, images, next(iter(anns.values())), results, batch, engine, model=model, ck=ck, loader=loader
    )
    pct, frac = score(detections, anns)
    summary = {
        "model": name,
        "sha256": full_sha,
        "weights": str(weights.resolve()),
        "engine": str(engine.resolve()) if engine else None,
        "predictions": str(results.resolve()),
        "imgsz": imgsz,
        "nms_iou": iou_thresh,
        "precision": "trt-fp16" if engine else "fp32",
        "metrics_frac": frac,
        "metrics_pct": pct,
    }
    (output / f"{name}.scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SCORE", json.dumps({"model": name, "sha256": full_sha[:8], **pct}), flush=True)
    return summary


def main() -> None:
    """Predict COCO val detections for one LibreYOLO26 checkpoint and score them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("weights", type=Path)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--ann", nargs="+", required=True, help="NAME=PATH annotation jsons")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--engine", type=Path)
    args = parser.parse_args()

    anns = {name: Path(path) for name, path in (item.split("=", 1) for item in args.ann)}
    run_coco_eval(args.weights, args.images, anns, args.output, args.name, batch=args.batch, engine=args.engine)


if __name__ == "__main__":
    main()
