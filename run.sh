#!/usr/bin/env bash
# Full A100/H100 study. Extra arguments are native Hydra study overrides.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --locked --extra gpu
uv run --no-sync python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else "CUDA unavailable")'
CUDA_VISIBLE_DEVICES="" uv run --no-sync pytest -q
exec uv run --no-sync python -m recsys task=study task.prepare_data=true "$@"
