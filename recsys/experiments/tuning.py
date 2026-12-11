"""Build and resume Optuna studies, then publish their selected parameters."""
import json
from pathlib import Path

from omegaconf import OmegaConf

from recsys.config import with_parameters

from .grid import Job, variant_parameters


def read_best(directory):
    records = (json.loads(path.read_text()) for path in (Path(directory) / "best").glob("*.json"))
    return {(r["dataset"], r["variant"]): r["params"] for r in records}


def write_best(directory, record):
    path = Path(directory) / "best" / f"{record['dataset']}__{record['variant']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def transfer_best(cfg):
    directory = Path(cfg.dir) / "best"
    for target, source in cfg.transfer.items():
        for path in directory.glob(f"{source}__*.json"):
            record = json.loads(path.read_text())
            if not (directory / f"{target}__{record['variant']}.json").exists():
                write_best(cfg.dir, {**record, "dataset": target, "transferred_from": source})


def tuning_jobs(base, sweep, datasets, tuning, finished):
    jobs = []
    for dataset in tuning.datasets:
        defaults = OmegaConf.merge(base, datasets.get(dataset, {}))
        for variant in sweep.variants:
            name = variant.id
            if (dataset, name) in finished or not variant.get("tune", True):
                continue
            if tuning.variants is not None and name not in tuning.variants:
                continue
            params = variant_parameters(variant)
            patience = tuning.patience
            if params.get("loss.name") in {"bce", "gbce"}:
                patience = max(patience, tuning.bce_patience)
            cfg = with_parameters(defaults, params, {
                "data.name": dataset, "seed": tuning.seed, "train.max_epochs": tuning.max_epochs,
                "train.patience": patience, "eval.val_users": tuning.val_users, "eval.save_preds": False,
                "output_dir": str(Path(tuning.dir) / "runs"),
            })
            settings = OmegaConf.create({"variant": name, "dir": tuning.dir, "trials": tuning.trials,
                                         "seed": tuning.seed, "search_space": tuning.search_space})
            jobs.append(Job(f"{dataset}__{name}", cfg, settings))
    return jobs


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


def optimize(base, settings):
    import optuna

    from recsys.training.fit import train

    directory = Path(settings.dir)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{base.data.name}__{settings.variant}"
    study = optuna.create_study(
        study_name=name, storage=f"sqlite:///{directory / (name + '.db')}", direction="maximize",
        load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=settings.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )

    def objective(trial):
        cfg = with_parameters(base, sample_parameters(trial, settings.search_space),
                              {"run_name": f"{name}__t{trial.number}"})

        def on_validation(epoch, ndcg):
            trial.report(ndcg, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        result = train(cfg, verbose=False, trial_callback=on_validation, final_eval=False)
        return result["best_val_ndcg_during_training"]

    finished = study.get_trials(states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED))
    study.optimize(objective, n_trials=max(0, settings.trials - len(finished)))
    write_best(directory, {"dataset": base.data.name, "variant": settings.variant, "params": study.best_params,
                           "val_ndcg": study.best_value, "n_trials": len(study.trials)})
