from pathlib import Path

from .aggregate import aggregate
from .plots import figures
from .stats import significance


def report(cfg):
    if not any(Path(cfg.runs).glob("*/result.json")):
        print(f"No completed runs in {cfg.runs}")
        return False
    aggregate(cfg.runs, cfg.tables, cfg.k)
    significance(cfg.runs, Path(cfg.tables) / "significance.csv", cfg.k, cfg.split)
    figures(cfg.tables, cfg.figures, cfg.metrics, cfg.k)
    return True
