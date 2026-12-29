# UL37 benchmark runner

`run_ul37.py` fine-tunes LibreYOLO26 (`n`, `s`, `m`, `l`, `xl`) on the 37 UL37 detection datasets and saves the
predictions that `yolo27-benchmarks` scores. Each dataset loads the benchmark's pinned YOLO dataset YAML, starts from
the released detector without `head.cls_preds.*`, trains 100 epochs at batch 16 (seed 0, 640 square), and writes
`predictions.json`, a stripped `best.pt`, `data.yaml`, and `args.yaml`. A dataset with `args.yaml` is skipped only when
its saved provenance, including this repo commit, matches the current run.

## Setup

```bash
git clone --single-branch -b ul37 git@github.com:fcakyon/libreyolo26.git libreyolo26 && cd libreyolo26
git checkout SHA && bash ul37/setup_env.sh
```

## UL37 fine-tuning

`--benchmark` points to a `yolo27-benchmarks` checkout holding `ul37_platform_uris.txt`, `ul37_datasets.txt`,
`.venv-ul37`, and `.config-ul37-081026`. `--weights` holds `libreyolo26/LibreYOLO26{n,s,m,l,xl}.pt`.

```bash
.venv/bin/python -u ul37/run_ul37.py SIZE --name RUN --device 0 \
  --project RUNS --benchmark BENCH --weights WEIGHTS
```

Results go to `RUNS/RUN/multitrain`. Pass `--subset START:STOP` (or comma-separated dataset names) with the same
`--name` to run disjoint shards, then run once with `--val-only` after all shards finish.

## Five-task evaluation

`eval_tasks.py` evaluates released LibreYOLO26 weights across detect, segment, pose, obb, and classify in both FP16
(`pycocotools`) and FP32 (`faster-coco-eval==1.7.0`).

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u ul37/eval_tasks.py \
  --weights WEIGHTS --datasets DATASETS --out OUT/eval_tasks.json
```

## Latency export, TensorRT timing, and COCO gate

`export_libreyolo26.py` exports static batch-1 FP32 ONNX (`images` input, `boxes` and `scores` outputs) and saves
PyTorch FP32 reference arrays (`<name>.ref.npz`) plus `export_info.json`.

```bash
.venv/bin/python ul37/export_libreyolo26.py STAGE/libreyolo26-onnx SIZE WEIGHTS IMAGES...
```

`bench_latency.py` builds TensorRT 11 FP16 static batch-1 engines alongside `yolo26n` and `yolo27{n,s,m,l}`, checks
finite outputs with sorted cosine similarity at least `0.99` against `.ref.npz`, and times alternating forward and
reversed rounds with `ProfileModels.profile_tensorrt_model()` on an exclusive US RTX PRO 6000 (`ultra1-8`). Run it from
`~/dev/ultralytics-private` with `CUDA_VISIBLE_DEVICES` unset.

```bash
.venv-latency/bin/python ~/dev/libreyolo26/ul37/bench_latency.py build SESSION GPU STAGE
.venv-latency/bin/python ~/dev/libreyolo26/ul37/bench_latency.py time SESSION GPU --rounds 8
```

Verify every timed engine passes the COCO gate (within `0.1` AP of PyTorch FP32) with `coco_eval.py --engine`:

```bash
CUDA_VISIBLE_DEVICES=GPU PYTHONPATH=TRT OMP_NUM_THREADS=16 .venv/bin/python ul37/coco_eval.py \
  WEIGHTS/libreyolo26/LibreYOLO26n.pt --engine ENGINE --batch 1 \
  --images coco/images/val2017 --name libreyolo26-n-trt --output OUT \
  --ann coco=coco/annotations/instances_val2017.json
```

## COCO and COCO-SAMA FP32 evaluation

`coco_eval.py` scores a released detection checkpoint on COCO val2017 and COCO-SAMA in FP32 with `conf=0.001`,
checkpoint `nms_iou`, `max_det=300`, and `faster-coco-eval==1.7.0`.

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
