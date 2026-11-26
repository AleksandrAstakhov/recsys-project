"""Tune every (dataset, variant) of a sweep on several GPUs, skipping pairs that are already tuned.

    python scripts/tune_queue.py --datasets ml-1m beauty5 --gpus 0,1 --per_gpu 2 --trials 25
"""
import argparse
import os
import subprocess
import sys
import time

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="configs/sweeps/main.yaml")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--variants", nargs="*", default=None, help="default: all variants of the sweep")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--per_gpu", type=int, default=2)
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--hours", type=float, default=11.0)
    a, extra = ap.parse_known_args()

    with open(a.sweep) as f:
        variants = [v["id"] for v in yaml.safe_load(f)["variants"] if v.get("tune", True)]
    if a.variants:
        variants = [v for v in variants if v in a.variants]
    todo = [(d, v) for d in a.datasets for v in variants
            if not os.path.exists(f"results/tuning/best/{d}__{v}.json")]
    print(f"{len(todo)} studies to tune", flush=True)
    os.makedirs("results/logs", exist_ok=True)
    slots = [g for g in a.gpus.split(",") for _ in range(a.per_gpu)]
    running, deadline = {}, time.time() + a.hours * 3600
    while todo or running:
        for s, (p, job) in list(running.items()):
            if p.poll() is not None:
                print(f"[{'ok' if p.returncode == 0 else 'FAIL'}] {job}", flush=True)
                del running[s]
        for s, dev in enumerate(slots):
            if s in running or not todo or time.time() > deadline:
                continue
            d, v = todo.pop(0)
            env = dict(os.environ)
            env.setdefault("OMP_NUM_THREADS", "2")
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            env.setdefault("MKL_NUM_THREADS", "2")
            if dev != "cpu":
                env["CUDA_VISIBLE_DEVICES"] = dev
            cmd = [sys.executable, "scripts/tune.py", "--dataset", d, "--variant", v, "--sweep", a.sweep,
                   "--trials", str(a.trials), *extra]
            if dev == "cpu":
                cmd += ["--set", "device=cpu"]
            log = open(f"results/logs/tune_{d}__{v}.log", "w")
            running[s] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), f"{d}__{v}")
        if time.time() > deadline and not running:
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
