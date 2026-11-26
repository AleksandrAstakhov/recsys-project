"""Tiny config system: YAML + dotted CLI overrides, no extra dependencies."""
import copy
import json

import yaml


class Cfg(dict):
    """dict with attribute access (cfg.loss.name)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _wrap(d):
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_wrap(v) for v in d]
    return d


def _unwrap(d):
    if isinstance(d, dict):
        return {k: _unwrap(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_unwrap(v) for v in d]
    return d


def deep_update(base, upd):
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def set_dotted(d, key, value):
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur:
            raise KeyError(f"unknown config key: {key}")
        cur = cur[p]
    if parts[-1] not in cur:
        raise KeyError(f"unknown config key: {key}")
    cur[parts[-1]] = value


def load_config(path="configs/base.yaml", overrides=None, extra=None):
    """overrides: list of 'a.b=value' strings (values parsed as YAML). extra: dict merged on top."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if extra:
        cfg = deep_update(copy.deepcopy(cfg), extra)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        try:
            val = json.loads(v)          # exact for numbers like 1e-06 (YAML 1.1 reads that as a string)
        except ValueError:
            val = yaml.safe_load(v)
        set_dotted(cfg, k, val)
    return _wrap(cfg)


def to_dict(cfg):
    return _unwrap(cfg)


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
