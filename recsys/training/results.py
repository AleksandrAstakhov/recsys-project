"""Evaluate the selected checkpoint and persist metrics, ranks and predictions."""
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from omegaconf import OmegaConf

from recsys.config import result_path, run_name_for
from recsys.metrics import (
    accuracy_from_ranks,
    accuracy_from_topk,
    full_report,
    logit_popularity_slope,
    popularity_metrics,
)

from .evaluate import run_eval


@dataclass
class FitResult:
    best_epoch: int
    best_ndcg: float
    stop_reason: str
    seconds: float
    history: list
    epoch_times: list


def validate(model, data, cfg, device, val_idx):
    out = run_eval(model, data.valid, cfg, data.item_counts, device, idx=val_idx, topk=cfg.eval.k)
    acc, _, _ = accuracy_from_ranks(out["ranks"], cfg.eval.k)
    return acc["ndcg"], acc["recall"]


def finish_run(cfg, model, data, device, fit, verbose):
    path = result_path(cfg)
    out_dir = path.parent
    run_name = run_name_for(cfg)
    k = cfg.eval.k
    val_out = run_eval(model, data.valid, cfg, data.item_counts, device, topk=cfg.eval.topk_save)
    test_out = run_eval(model, data.test, cfg, data.item_counts, device, topk=cfg.eval.topk_save,
                        posthoc_betas=cfg.eval.posthoc_betas, collect_logits=True)
    val_rep = full_report(val_out["ranks"], val_out["topk"], data.valid.targets, data.item_counts,
                          data.buckets, k)
    test_rep = full_report(test_out["ranks"], test_out["topk"], data.test.targets, data.item_counts,
                           data.buckets, k, histories=data.test.inputs)
    posthoc = []
    for b, top in test_out["posthoc"].items():
        acc, ndcg, hit = accuracy_from_topk(top, data.test.targets, k)
        row = {"beta": b, f"ndcg@{k}": acc["ndcg"], f"recall@{k}": acc["recall"]}
        tb = data.buckets[data.test.targets]
        for bi, name in enumerate(("head", "mid", "tail")):
            sel = tb == bi
            row[f"ndcg@{k}_{name}"] = float(ndcg[sel].mean()) if sel.any() else float("nan")
        row.update({f"{m}@{k}": v for m, v in popularity_metrics(
            top, k, data.item_counts, data.buckets, data.test.targets, data.test.inputs).items()})
        posthoc.append(row)

    result = {
        "run_name": run_name,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "data_info": data.info,
        "best_epoch": fit.best_epoch,
        "best_val_ndcg_during_training": fit.best_ndcg,
        "stop_reason": fit.stop_reason,
        "valid": val_rep,
        "test": test_rep,
        "posthoc": posthoc,
        "logit_pop": logit_popularity_slope(test_out["mean_logit"], data.item_counts),
        "cost": {
            "train_sec": fit.seconds,
            "epochs": len(fit.history),
            "epoch_sec_mean": float(np.mean(fit.epoch_times)) if fit.epoch_times else None,
            "peak_mem_mb": (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "n_params": sum(p.numel() for p in model.parameters()),
        },
        "history": fit.history,
    }
    os.makedirs(out_dir, exist_ok=True)
    if cfg.eval.save_preds:
        np.savez_compressed(os.path.join(out_dir, "preds.npz"),
                            test_topk=test_out["topk"][:, :cfg.eval.save_topk],
                            test_ranks=test_out["ranks"].astype(np.int32), test_targets=data.test.targets,
                            test_users=data.test.users, mean_logit=test_out["mean_logit"],
                            item_counts=data.item_counts)
    if cfg.save_model:
        torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    tmp = os.path.join(out_dir, "result.json.tmp")
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
    os.replace(tmp, path)  # atomic: result.json exists only when complete
    if verbose:
        print(f"[done] {run_name}  test ndcg@{k}={test_rep[f'ndcg@{k}']:.4f}  "
              f"aplt={test_rep[f'aplt@{k}']:.3f}  arp_ratio={test_rep[f'arp_ratio@{k}']:.2f}  "
              f"({fit.seconds / 60:.1f} min)", flush=True)
    return result
