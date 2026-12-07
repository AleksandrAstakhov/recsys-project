"""Optuna tuning of lr / dropout / weight_decay for one (dataset, variant), same budget for every variant.

The variant is taken from a sweep file by id. Best params go to results/tuning/best/<dataset>__<variant>.json
and are picked up automatically by scripts/make_sweep.py. Several processes (e.g. one per GPU) can work on the
same study in parallel because the study is stored in sqlite.

    CUDA_VISIBLE_DEVICES=0 python scripts/tune.py --dataset ml-1m --variant L4_ce --trials 25 &
    CUDA_VISIBLE_DEVICES=1 python scripts/tune.py --dataset ml-1m --variant L7_ssm_logq --trials 25 &
"""
import argparse
import json
import os
import sys

import optuna
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import compose_config, dataset_defaults, load_config  # noqa: E402
from src.train import train  # noqa: E402

def sample_parameters(trial, search_space):
    params = {}
    for key, spec in search_space.items():
        match spec.kind:
            case "loguniform":
                params[key] = trial.suggest_float(key, spec.low, spec.high, log=True)
            case "categorical":
                params[key] = trial.suggest_categorical(key, list(spec.choices))
            case _:
                raise ValueError(f"Unknown distribution {spec.kind!r} for {key}")
    return params


def variant_overrides(sweep_path, vid):
    with open(sweep_path) as f:
        sw = yaml.safe_load(f)
    for v in sw["variants"]:
        if v["id"] == vid:
            v = dict(v)
            v.pop("id")
            v.pop("tune_as", None)
            v.pop("tune", None)
            return v
    raise KeyError(vid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--study", default="configs/study.yaml")
    ap.add_argument("--sweep", default="configs/sweeps/main.yaml")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--val_users", type=int, default=5000)
    ap.add_argument("--storage", default=None, help="default: one sqlite file per study (parallel-safe)")
    ap.add_argument("--set", nargs="*", action="extend", default=[])
    a = ap.parse_args()

    os.makedirs("results/tuning/best", exist_ok=True)
    ds = dataset_defaults().get(a.dataset, {})
    var = variant_overrides(a.sweep, a.variant)
    # BCE-family sits on a popularity plateau early in training; a short patience prunes every trial there
    patience = max(a.patience, 30) if var.get("loss.name") in ("bce", "gbce") else a.patience
    var = {k: v for k, v in var.items() if not k.startswith("train.patience") and not k.startswith("train.max_epochs")}
    base_ov = {**ds, **var, "data.name": a.dataset, "seed": 0,
               "train.max_epochs": a.max_epochs, "train.patience": patience, "eval.val_users": a.val_users,
               "eval.save_preds": False, "output_dir": "results/tuning/runs"}
    study_name = f"{a.dataset}__{a.variant}"
    storage = a.storage or f"sqlite:///results/tuning/{study_name}.db"
    study = optuna.create_study(study_name=study_name, storage=storage, direction="maximize",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))

    search_space = compose_config(a.study).search_space

    def objective(trial):
        params = sample_parameters(trial, search_space)
        ov = {**base_ov, **params, "run_name": f"{study_name}__t{trial.number}"}
        cfg = load_config("configs/base.yaml", [f"{k}={json.dumps(v)}" for k, v in ov.items()] + a.set)

        def cb(epoch, ndcg):
            trial.report(ndcg, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        res = train(cfg, verbose=False, trial_callback=cb, final_eval=False)
        return res["best_val_ndcg_during_training"]

    done = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)))
    study.optimize(objective, n_trials=max(0, a.trials - done))
    best = {"dataset": a.dataset, "variant": a.variant, "params": study.best_params,
            "val_ndcg": study.best_value, "n_trials": len(study.trials)}
    with open(f"results/tuning/best/{study_name}.json", "w") as f:
        json.dump(best, f, indent=2)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
