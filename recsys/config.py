"""Run identity and composition of typed sweep parameters."""
from pathlib import Path

from omegaconf import OmegaConf


def with_parameters(base, *layers):
    cfg = base.copy()
    for layer in layers:
        for key, value in layer.items():
            OmegaConf.update(cfg, key, value, merge=False)
    return cfg


def result_path(cfg):
    return Path(cfg.output_dir) / run_name_for(cfg) / "result.json"


def run_name_for(cfg):
    if cfg.run_name:
        return cfg.run_name
    L = cfg.loss
    parts = [cfg.data.name, cfg.data.split, L.name]
    if L.name in ("bce", "gbce"):
        parts += [L.sampler, f"k{L.num_neg}"]
        if L.sampler == "pop":
            parts.append(f"g{L.pop_gamma}")
        if L.name == "gbce":
            parts.append(f"t{L.gbce_t}")
    elif L.name == "ssm":
        parts.append(L.sampler)
        if L.sampler in ("uniform", "pop", "mixed"):
            parts.append(f"k{L.num_neg}")
        if L.sampler in ("inbatch", "mixed"):
            parts.append(f"ib{L.num_inbatch}")
        parts.append(L.correction)
        if L.correction != "none":
            parts.append(f"a{L.alpha}")
    parts.append(f"s{cfg.seed}")
    return "_".join(str(p) for p in parts)
