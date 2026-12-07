"""Run the whole study in one command, resumable across Kaggle sessions.

Order (stops launching new work when the time budget is used up; the next session continues from there):
    1. tuning   : lr / dropout / weight decay for every main-sweep variant on the tuning datasets
    2. transfer : copy tuned params to datasets that are not tuned (beauty, steam <- beauty5; ml-1m-ts <- ml-1m)
    3. main     : RQ1 + RQ3
    4. alpha    : RQ2
    5. temporal : RQ4 (skipped if data/processed/ml-1m-ts.npz is missing)
    6. negatives: ablation on k and popularity sampling
    7. analysis : tables, significance, figures (always runs on whatever is finished)

    python scripts/run_all.py --hours 11 --gpus 0,1 --per_gpu 2
    python scripts/run_all.py --dry      # only print what is left
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.make_sweep import expand  # noqa: E402
from src.config import compose_config  # noqa: E402


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main_variants():
    with open(os.path.join(ROOT, "configs/sweeps/main.yaml")) as f:
        return [v["id"] for v in yaml.safe_load(f)["variants"] if v.get("tune", True)]


def untuned(datasets):
    return [(d, v) for d in datasets for v in main_variants()
            if not os.path.exists(os.path.join(ROOT, f"results/tuning/best/{d}__{v}.json"))]


def transfer_tuned(sources):
    for dst, src in sources.items():
        for p in glob.glob(os.path.join(ROOT, f"results/tuning/best/{src}__*.json")):
            q = p.replace(f"/{src}__", f"/{dst}__")
            if not os.path.exists(q):
                with open(p) as f:
                    r = json.load(f)
                r.update({"dataset": dst, "transferred_from": src})
                with open(q, "w") as f:
                    json.dump(r, f, indent=2)


def left_in_stage(stage):
    _, jobs, _ = expand(os.path.join(ROOT, f"configs/sweeps/{stage}.yaml"),
                        os.path.join(ROOT, "results/tuning/best"), os.path.join(ROOT, "configs/datasets.yaml"))
    return [j for j in jobs if not os.path.exists(os.path.join(ROOT, j["output_dir"], j["run_name"], "result.json"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="configs/study.yaml")
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--per_gpu", type=int, default=1)
    ap.add_argument("--tune_datasets", nargs="+")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--skip_tuning", action="store_true", help="use base config params everywhere")
    ap.add_argument("--stages", nargs="+")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    study = compose_config(a.study)
    stages = a.stages or study.stages
    tune_datasets = a.tune_datasets or study.tune_datasets
    deadline = time.time() + a.hours * 3600

    def left_h():
        return (deadline - time.time()) / 3600

    # ---- status ----
    todo_tune = [] if a.skip_tuning else untuned(tune_datasets)
    print(f"tuning: {len(todo_tune)} studies left")
    for st in stages:
        print(f"{st}: {len(left_in_stage(st))} runs left")
    if a.dry:
        return

    # ---- 1. tuning ----
    if todo_tune and left_h() > 0.2:
        sh([sys.executable, "scripts/tune_queue.py", "--study", a.study, "--datasets", *tune_datasets, "--gpus", a.gpus,
            "--per_gpu", str(a.per_gpu), "--trials", str(a.trials), "--hours", f"{left_h():.3f}"])
    if not a.skip_tuning and untuned(tune_datasets):
        print("tuning not finished in this session; experiments start in the next one")
    else:
        # ---- 2. transfer + 3-6. experiments ----
        if not a.skip_tuning:
            transfer_tuned(study.transfer)
        for st in stages:
            if st == "temporal" and not os.path.exists("data/processed/ml-1m-ts.npz"):
                print("skip temporal: data/processed/ml-1m-ts.npz missing (run scripts/download_data.sh --with-ts)")
                continue
            if not left_in_stage(st):
                continue
            if left_h() < 0.2:
                print(f"time budget used up before stage {st}")
                break
            sh([sys.executable, "scripts/make_sweep.py", f"configs/sweeps/{st}.yaml"])
            sh([sys.executable, "scripts/run_queue.py", f"jobs/{st}.jsonl", "--gpus", a.gpus,
                "--per_gpu", str(a.per_gpu), "--hours", f"{left_h():.3f}"])

    # ---- 7. analysis ----
    if glob.glob("results/runs/*/result.json"):
        sh([sys.executable, "analysis/aggregate.py"])
        sh([sys.executable, "analysis/stats.py"])
        sh([sys.executable, "analysis/plots.py"])
    print("\nstatus after this session:")
    print(f"tuning: {0 if a.skip_tuning else len(untuned(tune_datasets))} studies left")
    for st in stages:
        print(f"{st}: {len(left_in_stage(st))} runs left")


if __name__ == "__main__":
    main()
