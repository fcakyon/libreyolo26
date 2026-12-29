# UL37 benchmark runner

`run_ul37.py` fine-tunes LibreYOLO26 (`n`, `s`, `m`, `l`, `xl`) on each of the 37 UL37 detection datasets and saves the
predictions the benchmark scores. Per dataset it loads the benchmark's pinned YOLO dataset YAML, starts from the
released detector without `head.cls_preds.*`, trains 100 epochs at batch 16 (seed 0, 640 square), and writes
`predictions.json`, a stripped `best.pt`, `data.yaml`, and `args.yaml`. A dataset with `args.yaml` is skipped only when
its saved provenance, this repo commit included, matches the current run.

## Setup

```bash
git clone --single-branch -b ul37 git@github.com:fcakyon/libreyolo26.git libreyolo26 && cd libreyolo26
git checkout SHA && bash ul37/setup_env.sh
```

## Run

`--benchmark` is a UL37 benchmark checkout holding `ul37_platform_uris.txt`, `ul37_datasets.txt`, `.venv-ul37`, and
`.config-ul37-081026`. `--weights` holds `libreyolo26/LibreYOLO26{n,s,m,l,xl}.pt`.

```bash
.venv/bin/python -u ul37/run_ul37.py SIZE --name RUN --device 0 \
  --project RUNS --benchmark BENCH --weights WEIGHTS
```

Results go to `RUNS/RUN/multitrain`. Pass `--subset START:STOP` (or comma-separated dataset names) and the same
`--name` to run disjoint shards, then score once with `--val-only` after all shards finish.

## Latency export

`export_libreyolo26.py` writes the static batch-1 FP32 ONNX model (`images` input, `boxes` and `scores` outputs) and
PyTorch FP32 reference outputs (`<name>.ref.npz`) for the TensorRT parity check.

```bash
.venv/bin/python ul37/export_libreyolo26.py STAGE/libreyolo26-onnx SIZE WEIGHTS IMAGES
```

## COCO eval

`coco_eval.py` scores a released COCO detector on COCO val2017 and COCO-SAMA in FP32 with `conf=0.001`, checkpoint
`nms_iou`, `max_det=300`, and `faster-coco-eval==1.7.0`. Pass `--engine ENGINE --batch 1` to score a TensorRT engine
for the accuracy gate.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python ul37/coco_eval.py WEIGHTS/libreyolo26/LibreYOLO26n.pt \
  --images coco/images/val2017 --name libreyolo26-n --output OUT \
  --ann coco=coco/annotations/instances_val2017.json \
  sama-coco=sama-coco/annotations/instances_val2017.json
```

## COCO-SAMA labels

COCO-SAMA re-annotates COCO val2017 images. Build its `instances_val2017.json` from Sama's release:

```bash
curl -LO https://sama-documentation-assets.s3.amazonaws.com/sama-coco/sama-coco-val.zip
echo "c55454f6657ce63891783136cc5dfe5f1e9c5e1748c0d8ca08b456a804eab15f  sama-coco-val.zip" | sha256sum -c
unzip -j sama-coco-val.zip '*sama_coco_coco_format_val_*.json'
python3 -c "import json; s = [json.load(open(f'sama_coco_coco_format_val_{i}.json')) for i in range(5)]; open('instances_val2017.json', 'w').write(json.dumps({k: s[0][k] for k in ('info', 'licenses', 'categories')} | {'images': sorted((x for d in s for x in d['images']), key=lambda x: x['id']), 'annotations': [x for d in s for x in d['annotations']]}))"
sha256sum instances_val2017.json # c8575a4b8eb39a8f7316c3e6f51349834ca0dc3b11e35f615497064c5d0b79b0
```
