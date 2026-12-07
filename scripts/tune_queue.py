"""Tune every (dataset, variant) of a sweep on several GPUs, skipping pairs that are already tuned.

    python scripts/tune_queue.py --datasets ml-1m beauty5 --gpus 0,1 --per_gpu 2 --trials 25
"""
import argparse
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.gpu_queue import run_jobs, start_worker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="configs/sweeps/main.yaml")
    ap.add_argument("--study", default="configs/study.yaml")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--variants", nargs="*", default=None, help="default: all variants of the sweep")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--per_gpu", type=int, default=1)
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--retries", type=int, default=1)
    a, extra = ap.parse_known_args()

    with open(a.sweep) as f:
        variants = [v["id"] for v in yaml.safe_load(f)["variants"] if v.get("tune", True)]
    if a.variants:
        variants = [v for v in variants if v in a.variants]
    todo = [(d, v) for d in a.datasets for v in variants
            if not os.path.exists(f"results/tuning/best/{d}__{v}.json")]
    print(f"{len(todo)} studies to tune", flush=True)
    os.makedirs("results/logs", exist_ok=True)

    def launch(pair, device, attempt):
        dataset, variant = pair
        overrides = [*extra, "--set", "device=cpu"] if device == "cpu" else extra
        command = [sys.executable, "scripts/tune.py", "--dataset", dataset, "--variant", variant,
                   "--study", a.study, "--sweep", a.sweep, "--trials", str(a.trials), *overrides]
        log_path = f"results/logs/tune_{dataset}__{variant}.log"
        return start_worker(command, device, log_path, attempt)

    jobs = [(f"{dataset}__{variant}", (dataset, variant)) for dataset, variant in todo]
    failed = run_jobs(jobs, a.gpus, a.per_gpu, time.time() + a.hours * 3600, a.retries, launch)
    if failed:
        raise SystemExit("Failed studies: " + ", ".join(failed))


if __name__ == "__main__":
    main()
