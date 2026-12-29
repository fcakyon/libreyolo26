#!/usr/bin/env python3
"""Export LibreYOLO26 COCO detectors to static batch-1 FP32 ONNX at 640 and save PyTorch FP32 references."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxsim
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ul37_common import add_repo_paths, load_fused_model, repo_sha, weight_path

add_repo_paths()


def main() -> None:
    """Export one LibreYOLO26 detection checkpoint to ONNX with reference outputs."""
    out, size, weights_root, *image_args = sys.argv[1:]
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = weight_path(Path(weights_root), size, "det")
    images = [Path(p) for p in image_args]

    model, ck = load_fused_model(weights, wrap=True)
    model = model.eval()
    imgsz = int(ck["imgsz"])
    nc = int(ck.get("nc", 80))

    torch.manual_seed(0)
    xs = {"randn": torch.randn(1, 3, imgsz, imgsz)}
    for path in images:
        img = torchvision.io.read_image(str(path), torchvision.io.ImageReadMode.RGB)[None].float() / 255.0
        xs[path.stem] = F.interpolate(img, (imgsz, imgsz), mode="bilinear", align_corners=False)

    name = f"libreyolo26-{size}"
    arrays = {}
    with torch.no_grad():
        for key, x in xs.items():
            boxes, scores = model(x)
            arrays |= {f"{key}/images": x, f"{key}/boxes": boxes, f"{key}/scores": scores}
            top = scores.flatten(1).topk(5)
            print(name, key, [(round(v, 3), c % nc) for v, c in zip(top.values[0].tolist(), top.indices[0].tolist())])
    np.savez(out_dir / f"{name}.ref.npz", **{k: v.float().numpy() for k, v in arrays.items()})

    onnx_path = out_dir / f"{name}.onnx"
    trace_key = images[0].stem if images else "randn"
    torch.onnx.export(
        model,
        (xs[trace_key],),
        str(onnx_path),
        opset_version=17,
        input_names=["images"],
        output_names=["boxes", "scores"],
        do_constant_folding=True,
        dynamo=False,
    )
    simplified, ok = onnxsim.simplify(onnx.load(str(onnx_path)))
    assert ok, f"onnxsim failed for {name}"
    onnx.save(simplified, str(onnx_path))

    info_path = out_dir / "export_info.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    info[size] = {
        "nc": nc,
        "imgsz": imgsz,
        "repo": repo_sha(),
        "weights": str(weights.resolve()),
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"EXPORTED {onnx_path}", flush=True)


if __name__ == "__main__":
    main()
