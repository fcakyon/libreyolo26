#!/bin/bash
# Build this LibreYOLO26 clone's .venv for UL37 and five-task evaluations. Check out the pinned commit first.
# Usage: ul37/setup_env.sh (idempotent)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
if [ ! -d .venv ]; then
  uv venv -q --python 3.12 .venv
fi
uv pip install -q --python .venv/bin/python -e ".[train]" -r ul37/requirements-ul37-lock.txt
.venv/bin/python -c "import torch, libreyolo, faster_coco_eval; print('$(git rev-parse --short=8 HEAD)', libreyolo.__version__, torch.__version__, torch.cuda.is_available())"
