"""Compose training configurations with Hydra; retain legacy --set value parsing."""
import json
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict

_MISSING = object()


def compose_config(path="configs/base.yaml", overrides=()):
    """Hydra composition without a working-directory change or output files."""
    path = Path(path).resolve()
    if path.suffix != ".yaml":
        # Archived flat configs also use .yml and custom file names.
        return apply_overrides(OmegaConf.load(path), overrides)
    with initialize_config_dir(version_base="1.3", config_dir=str(path.parent)):
        return compose(config_name=path.stem, overrides=list(overrides))


def apply_overrides(cfg, overrides=(), extra=None):
    """Apply the legacy JSON/YAML values used in archived jobs, in their original order."""
    cfg = cfg.copy()
    if extra:
        with open_dict(cfg):
            cfg.merge_with(extra)
    for override in overrides or ():
        key, value = override.split("=", 1)
        try:
            value = json.loads(value)
        except ValueError:
            value = yaml.safe_load(value)
        if OmegaConf.select(cfg, key, default=_MISSING) is _MISSING:
            raise KeyError(f"unknown config key: {key}")
        OmegaConf.update(cfg, key, value, merge=False)
    return cfg


def load_config(path="configs/base.yaml", overrides=None, extra=None):
    return apply_overrides(compose_config(path), overrides, extra)


def to_dict(cfg: DictConfig) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)


def auto_run_name(cfg):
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


def dataset_defaults(path="configs/datasets.yaml"):
    """Read the dataset overlays as dotted sweep overrides, including old flat manifests."""
    datasets = to_dict(compose_config(path))
    defaults = {}
    for name, config in datasets.items():
        values = {}
        for section, fields in config.items():
            if isinstance(fields, dict):
                values.update({f"{section}.{key}": value for key, value in fields.items()})
            else:
                values[section] = fields
        # The grid (or tuning command) supplies the dataset name.
        values.pop("data.name", None)
        defaults[name] = values
    return defaults
