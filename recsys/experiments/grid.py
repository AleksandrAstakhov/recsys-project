"""Expand the research grids in their declared order, including variant-specific axes."""
import itertools
from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf

from recsys.config import run_name_for, with_parameters


@dataclass
class Job:
    name: str
    training: DictConfig
    tuning: DictConfig | None = None


def combinations(fields):
    choices = [value if isinstance(value, list) else [value] for value in fields.values()]
    for values in itertools.product(*choices):
        yield dict(zip(fields, values))


def variant_parameters(variant):
    return {key: value for key, value in variant.items() if key not in {"id", "tune", "tune_as"}}


def expand(base, sweep, datasets, tuned):
    sweep = OmegaConf.to_container(sweep, resolve=True)
    jobs = {}
    for point in combinations(sweep["grid"]):
        for variant in sweep["variants"]:
            tag = variant["id"]
            for values in combinations(variant_parameters(variant)):
                dataset = point.get("data.name", values.get("data.name"))
                defaults = OmegaConf.merge(base, datasets.get(dataset, {}))
                params = tuned.get((dataset, variant.get("tune_as", tag)), {})
                cfg = with_parameters(defaults, sweep.get("fixed", {}), params, values, point, {"tag": tag})
                name = run_name_for(cfg)
                jobs.setdefault(name, Job(name, cfg))
    return list(jobs.values())
