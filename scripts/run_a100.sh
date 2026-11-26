#!/usr/bin/env bash
# Whole study on one machine with an A100 (or any Ampere+ GPU), no notebook.
#   bash scripts/run_a100.sh                       # everything, resumable: rerun to continue
#   PER_GPU=12 GPUS=0,1 bash scripts/run_a100.sh   # more parallel runs / several GPUs
#   USE_MPS=0 bash scripts/run_a100.sh             # if MPS causes trouble on your machine
# Long run: nohup bash scripts/run_a100.sh > run.log 2>&1 &   then   tail -f run.log
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS=${GPUS:-0}          # comma-separated GPU ids
PER_GPU=${PER_GPU:-8}    # SASRec is small: one run uses a fraction of an A100, 8 at once keep it busy
HOURS=${HOURS:-72}       # launch budget; finished runs are skipped on restart
TRIALS=${TRIALS:-25}
USE_MPS=${USE_MPS:-1}    # CUDA MPS lets kernels of the parallel runs execute concurrently instead of time-slicing

stop_mps() { [ "$USE_MPS" = 1 ] && echo quit | nvidia-cuda-mps-control 2>/dev/null || true; }
if [ "$USE_MPS" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null; then
  export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/mps-pipe}
  export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/tmp/mps-log}
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d 2>/dev/null && echo "CUDA MPS on" || { echo "MPS not available, continuing without"; USE_MPS=0; }
  trap stop_mps EXIT
fi
# utilization log every 60 s -> results/gpu_util.csv (check with: tail results/gpu_util.csv)
mkdir -p results
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 > results/gpu_util.csv &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null; stop_mps' EXIT

pip install -q -r requirements.txt
[ -f data/processed/ml-1m-ts.npz ] || bash scripts/download_data.sh --with-ts
python -m pytest -q tests
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/run_all.py --hours "$HOURS" --gpus "$GPUS" --per_gpu "$PER_GPU" --trials "$TRIALS"
python scripts/run_all.py --dry
echo "tables: results/tables/summary.md   figures: results/figures/"
