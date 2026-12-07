"""Expand a sweep YAML into a jobs file (one JSON per line) for scripts/run_queue.py.

Override precedence (later wins):
    configs/base.yaml < configs/datasets.yaml[dataset] < sweep.fixed < tuned params < variant < grid values

    python scripts/make_sweep.py configs/sweeps/main.yaml                 # -> jobs/main.jsonl
    python scripts/make_sweep.py configs/sweeps/main.yaml --only data.name=ml-1m
"""
import argparse
import glob
import itertools
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import apply_overrides, auto_run_name, compose_config, dataset_defaults  # noqa: E402


def load_tuned(tuned_dir):
    best = {}
    for p in glob.glob(os.path.join(tuned_dir, "*.json")):
        with open(p) as f:
            r = json.load(f)
        best[(r["dataset"], r["variant"])] = r["params"]
    return best


def expand(sweep_path, tuned_dir="results/tuning/best", datasets_path="configs/datasets.yaml", only=()):
    with open(sweep_path) as f:
        sw = yaml.safe_load(f)
    ds_defaults = dataset_defaults(datasets_path)
    tuned = load_tuned(tuned_dir)
    base_path = sw.get("base", "configs/base.yaml")
    base = compose_config(base_path)
    grid = sw.get("grid", {})
    keys = list(grid)
    jobs, missing_tuned = [], set()
    for values in itertools.product(*[grid[k] for k in keys]):
        g = dict(zip(keys, values))
        if any(g.get(k) != v and str(g.get(k)) != v for k, v in only):
            continue
        for var0 in sw["variants"]:
            var0 = dict(var0)
            vid = var0.pop("id")
            tune_as = var0.pop("tune_as", vid)
            var0.pop("tune", None)
            # list-valued variant fields are expanded too (e.g. a per-variant alpha grid)
            lkeys = [k for k, v in var0.items() if isinstance(v, list)]
            for lvals in itertools.product(*[var0[k] for k in lkeys]):
                var = {**var0, **dict(zip(lkeys, lvals))}
                ds = g.get("data.name", var.get("data.name"))
                ov = {}
                ov.update(ds_defaults.get(ds, {}))
                ov.update(sw.get("fixed", {}))
                if (ds, tune_as) in tuned:
                    ov.update(tuned[(ds, tune_as)])
                else:
                    missing_tuned.add((ds, tune_as))
                ov.update(var)
                ov.update(g)
                ov["tag"] = vid
                ov_list = [f"{k}={json.dumps(v)}" for k, v in ov.items()]
                cfg = apply_overrides(base, ov_list)
                job = {"run_name": cfg.run_name or auto_run_name(cfg), "output_dir": cfg.output_dir,
                       "tag": vid, "overrides": ov_list}
                if base_path != "configs/base.yaml":
                    job["config"] = base_path
                jobs.append(job)
    # de-duplicate (e.g. alpha grid hitting a run that already exists in another sweep)
    seen, uniq = set(), []
    for j in jobs:
        if j["run_name"] not in seen:
            seen.add(j["run_name"])
            uniq.append(j)
    return sw["name"], uniq, missing_tuned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tuned_dir", default="results/tuning/best")
    ap.add_argument("--only", nargs="*", default=[], help="filter grid, e.g. data.name=ml-1m seed=1")
    a = ap.parse_args()
    only = [tuple(s.split("=", 1)) for s in a.only]
    only = [(k, yaml.safe_load(v)) for k, v in only]
    name, jobs, missing = expand(a.sweep, a.tuned_dir, only=only)
    out = a.out or os.path.join("jobs", f"{name}.jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} jobs -> {out}")
    if missing:
        print(f"note: no tuned params for {len(missing)} (dataset, variant) pairs, base config used: "
              f"{sorted(missing)[:6]}{' ...' if len(missing) > 6 else ''}")


if __name__ == "__main__":
    main()
