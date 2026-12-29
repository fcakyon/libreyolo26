#!/usr/bin/env python3
"""Evaluate released LibreYOLO26 checkpoints across all five tasks in FP16 and FP32.

Tasks:
  det:  COCO val2017 (+ COCO-SAMA in FP32 faster-coco-eval), 640 px
  seg:  COCO val2017 mask + box mAP, 640 px
  pose: COCO val2017 keypoints (both all 5,000 and 2,346 labelled-people images), 640 px
  obb:  DOTAv1 untiled (458) and DOTAv1-split tiled (5,297), 1024 px
  cls:  ImageNet-1K val (50,000 images from synset subdirectories), 224 px
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_eval import run_coco_eval
from ul37_common import (
    CONF_THRES,
    add_repo_paths,
    eval_det_kwargs,
    load_fused_model,
    sha256,
    weight_path,
)

add_repo_paths()
import export as ly_export
from ly26 import core
from ly26.tasks.obb import YOLOOBBDataset, collate_obb_batch, evaluate_obb_model
from ly26.tasks.pose import COCOPoseDataset, collate_pose_batch
from ly26.tasks.train_cls import GPUBatchAugment, build_cpu_transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageNetFolderDataset(Dataset):
    """Load ImageNet-1K val images arranged as sorted synset subdirectories."""

    def __init__(self, root: Path, transform) -> None:
        self.classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        assert len(self.classes) == 1000 and self.classes[0] == "n01440764", self.classes[:3]
        self.samples = [
            (img, idx)
            for idx, cls in enumerate(self.classes)
            for img in sorted((root / cls).iterdir())
            if img.suffix.lower() in IMG_EXTS
        ]
        assert len(self.samples) == 50000, f"Expected 50000 ImageNet val images, got {len(self.samples)}"
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


def round_metrics(result: dict, count: int) -> dict:
    """Convert float fraction metrics from ly26 evaluators into rounded percentages."""
    return {"images": count, **{k: round(v * 100, 3) for k, v in result.items() if isinstance(v, float)}}


class EvalCache:
    """Cache validation loaders, pose subsets and ImageNet normalization across sizes and precisions."""

    def __init__(self, datasets: Path) -> None:
        self.datasets = datasets
        self._loaders: dict[tuple, DataLoader] = {}
        self._pose_ids: dict[Path, set[int]] = {}
        self._cls_norm = None

    def coco_loader(self, task: str, imgsz: int, *, people_only: bool = False) -> tuple[DataLoader, Path]:
        is_pose = task == "pose"
        images = self.datasets / ("coco-pose" if is_pose else "coco") / "images/val2017"
        ann = self.datasets / (
            "coco-pose/annotations/person_keypoints_val2017.json"
            if is_pose
            else "coco/annotations/instances_val2017.json"
        )
        key = (task, imgsz, people_only)
        if key not in self._loaders:
            base_key = (task, imgsz, False)
            if base_key not in self._loaders:
                kw = eval_det_kwargs(imgsz)
                ds = (
                    COCOPoseDataset(images, ann, filter_empty=False, **kw)
                    if is_pose
                    else core.COCODetDataset(images, ann, **kw)
                )
                self._loaders[base_key] = DataLoader(
                    ds,
                    batch_size=16,
                    num_workers=4,
                    pin_memory=True,
                    collate_fn=collate_pose_batch if is_pose else core.collate_det_batch,
                )
            if people_only:
                if ann not in self._pose_ids:
                    self._pose_ids[ann] = {
                        a["image_id"] for a in json.loads(ann.read_text())["annotations"] if a["num_keypoints"] > 0
                    }
                base_ds = self._loaders[base_key].dataset
                labelled = self._pose_ids[ann]
                sub = Subset(base_ds, [i for i, img in enumerate(base_ds.sample_ids) if int(img) in labelled])
                self._loaders[key] = DataLoader(
                    sub, batch_size=16, num_workers=4, pin_memory=True, collate_fn=collate_pose_batch
                )
        return self._loaders[key], ann

    def obb_loader(self, split_dir: str, imgsz: int) -> DataLoader:
        key = ("obb", split_dir, imgsz)
        if key not in self._loaders:
            dota_dir = self.datasets / split_dir
            ds = YOLOOBBDataset(
                dota_dir / "images/val", dota_dir / "labels/val", imgsz=imgsz, augment=False, hwc_output=True
            )
            self._loaders[key] = DataLoader(ds, batch_size=8, num_workers=2, collate_fn=collate_obb_batch)
        return self._loaders[key]

    def cls_loader(self, size: int):
        key = ("cls", size)
        if key not in self._loaders:
            ds = ImageNetFolderDataset(self.datasets / "imagenet/val", build_cpu_transforms(size, is_train=False))
            self._loaders[key] = DataLoader(ds, batch_size=128, num_workers=8, pin_memory=True)
        if self._cls_norm is None:
            self._cls_norm = GPUBatchAugment(num_classes=1000, device=torch.device("cuda")).normalize
        return self._loaders[key], self._cls_norm


def eval_coco(
    model,
    ck: dict,
    loader: DataLoader,
    ann: Path,
    amp_dtype: torch.dtype | None,
    *,
    use_faster: bool,
) -> dict:
    """Evaluate one already-loaded detection, segmentation or pose model on a cached COCO loader."""
    prev = os.environ.get("LY26_DISABLE_FASTER_COCO_EVAL")
    os.environ["LY26_DISABLE_FASTER_COCO_EVAL"] = "0" if use_faster else "1"
    try:
        r = core.evaluate_model(
            model,
            loader,
            torch.device("cuda"),
            amp_dtype,
            coco_ann_json=ann,
            conf_thresh=CONF_THRES,
            iou_thresh=float(ck["nms_iou"]),
            channels_last=True,
            mask_iou_alpha=float(ck.get("mask_iou_alpha", 0.0)),
            pose_oks_alpha=float(ck.get("pose_oks_alpha", 0.0)),
        )
    finally:
        if prev is None:
            os.environ.pop("LY26_DISABLE_FASTER_COCO_EVAL", None)
        else:
            os.environ["LY26_DISABLE_FASTER_COCO_EVAL"] = prev
    return round_metrics(r, len(loader.dataset))


def eval_obb(model, ck: dict, loader: DataLoader, amp_dtype: torch.dtype | None) -> dict:
    """Evaluate one already-loaded oriented-box model on a cached DOTA loader."""
    r = evaluate_obb_model(
        model,
        loader,
        torch.device("cuda"),
        amp_dtype,
        conf_thresh=CONF_THRES,
        iou_thresh=float(ck["nms_iou"]),
        max_det=1500,
        obb_iou_alpha=float(ck.get("obb_iou_alpha", 0.0)),
    )
    return round_metrics(r, len(loader.dataset))


@torch.inference_mode()
def eval_cls(model, loader: DataLoader, normalize, amp_dtype: torch.dtype | None) -> dict:
    """Evaluate one already-loaded classifier on ImageNet-1K val (50,000 images)."""
    n = 0
    top1 = torch.zeros((), device="cuda", dtype=torch.long)
    top5 = torch.zeros((), device="cuda", dtype=torch.long)
    for imgs, labels in loader:
        x = normalize(imgs.cuda(non_blocking=True)).to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        hit = logits.float().topk(5).indices == labels.cuda(non_blocking=True)[:, None]
        n += len(labels)
        top1 += hit[:, 0].sum()
        top5 += hit.sum()
    return {"images": n, "top1": round(top1.item() / n * 100, 3), "top5": round(top5.item() / n * 100, 3)}


def save_json(path: Path, data: dict) -> None:
    """Write JSON atomically so partial runs preserve completed entries."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def eval_checkpoint(task: str, size: str, wp: Path, cache: EvalCache, out_dir: Path) -> dict:
    """Load one checkpoint once and run all precision and split evaluations for its task."""
    entry: dict = {"task": task, "size": size, "weights": str(wp.resolve()), "sha256": sha256(wp)}
    if task == "cls":
        model, imgsz = ly_export.load(wp)
        model = model.cuda().to(memory_format=torch.channels_last)
        loader, normalize = cache.cls_loader(imgsz)
        entry["fp16"] = eval_cls(model, loader, normalize, torch.float16)
        entry["fp32"] = eval_cls(model, loader, normalize, None)
    else:
        model, ck = load_fused_model(wp, wrap=False)
        imgsz = int(ck["imgsz"])
        model = model.cuda() if task == "obb" else model.cuda().to(memory_format=torch.channels_last)
        if task == "det":
            loader, coco_ann = cache.coco_loader("det", imgsz)
            sama_ann = cache.datasets / "sama-coco/annotations/instances_val2017.json"
            entry["fp16_pycocotools"] = eval_coco(model, ck, loader, coco_ann, torch.float16, use_faster=False)
            summary = run_coco_eval(
                wp,
                cache.datasets / "coco/images/val2017",
                {"coco": coco_ann, "sama-coco": sama_ann},
                out_dir / "coco",
                f"libreyolo26-{size}",
                model=model,
                ck=ck,
                loader=loader,
            )
            entry["fp32_faster_coco"] = summary["metrics_pct"]["coco"]
            entry["fp32_faster_sama"] = summary["metrics_pct"]["sama-coco"]
            entry["fp32_faster_frac"] = summary["metrics_frac"]
        elif task == "seg":
            loader, coco_ann = cache.coco_loader("seg", imgsz)
            entry["fp16_pycocotools"] = eval_coco(model, ck, loader, coco_ann, torch.float16, use_faster=False)
            entry["fp32_faster_coco"] = eval_coco(model, ck, loader, coco_ann, None, use_faster=True)
        elif task == "pose":
            loader_all, ann = cache.coco_loader("pose", imgsz, people_only=False)
            loader_ppl, _ = cache.coco_loader("pose", imgsz, people_only=True)
            entry["fp16_pycocotools_all"] = eval_coco(model, ck, loader_all, ann, torch.float16, use_faster=False)
            entry["fp16_pycocotools_people"] = eval_coco(model, ck, loader_ppl, ann, torch.float16, use_faster=False)
            entry["fp32_faster_all"] = eval_coco(model, ck, loader_all, ann, None, use_faster=True)
            entry["fp32_faster_people"] = eval_coco(model, ck, loader_ppl, ann, None, use_faster=True)
        elif task == "obb":
            for split_key, split_dir in (("untiled", "DOTAv1"), ("tiled", "DOTAv1-split")):
                loader = cache.obb_loader(split_dir, imgsz)
                entry[f"{split_key}_fp16"] = eval_obb(model, ck, loader, torch.float16)
                entry[f"{split_key}_fp32"] = eval_obb(model, ck, loader, None)
    del model
    torch.cuda.empty_cache()
    return entry


def main() -> None:
    """Run requested LibreYOLO26 five-task evaluations and save provenance receipts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", type=Path, required=True, help="Directory holding LibreYOLO26*.pt files")
    parser.add_argument("--datasets", type=Path, required=True, help="Shared datasets root (/data/shared-datasets)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", default="n,s,m,l,xl")
    parser.add_argument("--tasks", default="det,seg,pose,obb,cls")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.out.read_text()) if args.out.is_file() else {}
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    cache = EvalCache(args.datasets)

    for task in tasks:
        for size in sizes:
            wp = weight_path(args.weights, size, task)
            stem = wp.stem
            if stem in results:
                print(f"SKIP {stem}", flush=True)
                continue
            t0 = time.time()
            entry = eval_checkpoint(task, size, wp, cache, args.out.parent)
            entry["elapsed_s"] = round(time.time() - t0, 1)
            results[stem] = entry
            save_json(args.out, results)
            print(f"DONE {stem} ({entry['elapsed_s']}s): {json.dumps(entry)}", flush=True)


if __name__ == "__main__":
    main()
