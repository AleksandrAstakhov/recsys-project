"""Train one configuration and write results/runs/<run_name>/result.json (+ preds.npz).

    python -m src.train --config configs/base.yaml --set data.name=ml-1m loss.name=ce seed=1
"""
import argparse
import json
import math
import os
import random
import time
import sys

import hydra
import numpy as np
import torch

from .config import auto_run_name, load_config, to_dict
from .data import TrainDataset, load_split
from .evaluate import run_eval
from .losses import LossComputer
from .metrics import accuracy_from_ranks, accuracy_from_topk, full_report, logit_popularity_slope, popularity_metrics
from .models.sasrec import SASRec
from .samplers import NegativeSampler


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_dtype(device):
    """bf16 on Ampere+ (A100, H100, RTX 30xx+): no loss scaling needed; fp16 + GradScaler on older GPUs (T4, P100)."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_sampler(cfg, data, device):
    L = cfg.loss
    if L.name == "ce":
        return None
    if L.name in ("bce", "gbce") and L.sampler not in ("uniform", "pop"):
        raise ValueError("bce/gbce support sampler=uniform|pop")
    return NegativeSampler(L.sampler, data.n_items, data.item_counts, num_neg=L.num_neg,
                           num_inbatch=L.num_inbatch, gamma=L.pop_gamma, device=device)


def validate(model, data, cfg, device, val_idx):
    out = run_eval(model, data.valid, cfg, data.item_counts, device, idx=val_idx, topk=cfg.eval.k)
    acc, _, _ = accuracy_from_ranks(out["ranks"], cfg.eval.k)
    return acc["ndcg"], acc["recall"]


def train(cfg, verbose=True, trial_callback=None, final_eval=True):
    """Returns the result dict. trial_callback(epoch, val_ndcg) may raise to prune (Optuna)."""
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    run_name = cfg.run_name or auto_run_name(cfg)
    out_dir = os.path.join(cfg.output_dir, run_name)

    t0 = time.time()
    data = load_split(cfg)
    sampler = build_sampler(cfg, data, device)
    model = SASRec(data.n_items, cfg.data.max_len, cfg.model.hidden, cfg.model.blocks,
                   cfg.model.heads, cfg.model.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    use_amp = cfg.train.amp and device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    loss_fn = LossComputer(cfg, sampler, data.n_items)

    # The whole padded training set lives on the GPU (a few hundred MB at most for our datasets), so batches are
    # sliced on the device: no DataLoader workers, no host-to-device copies, the GPU is never waiting for the CPU.
    ds = TrainDataset(data.train_seqs, cfg.data.max_len)
    X = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    Y = torch.stack([ds[i][1] for i in range(len(ds))]).to(device)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    bs = cfg.train.batch_size
    rng = np.random.default_rng(cfg.seed)
    n_val = len(data.valid.targets)
    val_idx = None
    if cfg.eval.val_users and cfg.eval.val_users < n_val:
        val_idx = np.sort(rng.choice(n_val, cfg.eval.val_users, replace=False))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best = {"ndcg": -1.0, "epoch": -1, "state": None}
    history, epoch_times, bad, stop_reason = [], [], 0, "max_epochs"
    deadline = t0 + cfg.train.max_hours * 3600
    for epoch in range(1, cfg.train.max_epochs + 1):
        model.train()
        te = time.time()
        tot = torch.zeros((), device=device)
        nb = 0
        perm = torch.randperm(X.shape[0], device=device, generator=gen)
        for step in range(0, (X.shape[0] + bs - 1) // bs):
            idx = perm[step * bs:(step + 1) * bs]
            x, y = X[idx], Y[idx]
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                H = model(x)
                loss = loss_fn(H, y, model.item_weights)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.detach().float()   # no .item() per step: it would sync the GPU every batch
            nb += 1
            if cfg.train.log_every and step % cfg.train.log_every == 0 and verbose:
                print(f"  ep {epoch} step {step} loss {loss.item():.4f}", flush=True)
        tot = tot.item()
        epoch_times.append(time.time() - te)
        if not math.isfinite(tot):
            stop_reason = "nan_loss"
            break
        rec = {"epoch": epoch, "loss": tot / max(nb, 1), "epoch_sec": epoch_times[-1]}
        if epoch % cfg.train.eval_every == 0:
            ndcg, recall = validate(model, data, cfg, device, val_idx)
            rec.update({"val_ndcg": ndcg, "val_recall": recall})
            if ndcg > best["ndcg"]:
                best = {"ndcg": ndcg, "epoch": epoch,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                bad = 0
            else:
                bad += 1
            if trial_callback is not None:
                trial_callback(epoch, ndcg)
        history.append(rec)
        if verbose:
            print(json.dumps(rec), flush=True)
        if bad >= cfg.train.patience:
            stop_reason = "early_stop"
            break
        if time.time() > deadline:
            stop_reason = "time_budget"
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    train_sec = time.time() - t0
    if not final_eval:
        return {"run_name": run_name, "best_val_ndcg_during_training": best["ndcg"],
                "best_epoch": best["epoch"], "stop_reason": stop_reason, "train_sec": train_sec}

    # ---- final evaluation ----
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
        "config": to_dict(cfg),
        "data_info": data.info,
        "best_epoch": best["epoch"],
        "best_val_ndcg_during_training": best["ndcg"],
        "stop_reason": stop_reason,
        "valid": val_rep,
        "test": test_rep,
        "posthoc": posthoc,
        "logit_pop": logit_popularity_slope(test_out["mean_logit"], data.item_counts),
        "cost": {
            "train_sec": train_sec,
            "epochs": len(history),
            "epoch_sec_mean": float(np.mean(epoch_times)) if epoch_times else None,
            "peak_mem_mb": (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "n_params": sum(p.numel() for p in model.parameters()),
        },
        "history": history,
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
    os.replace(tmp, os.path.join(out_dir, "result.json"))  # atomic: result.json exists only when complete
    if verbose:
        print(f"[done] {run_name}  test ndcg@{k}={test_rep[f'ndcg@{k}']:.4f}  "
              f"aplt={test_rep[f'aplt@{k}']:.3f}  arp_ratio={test_rep[f'arp_ratio@{k}']:.2f}  "
              f"({train_sec / 60:.1f} min)", flush=True)
    return result


def run_from_config(cfg, force=False):
    run_name = cfg.run_name or auto_run_name(cfg)
    if not force and os.path.exists(os.path.join(cfg.output_dir, run_name, "result.json")):
        print(f"[skip] {run_name} already done")
        return
    train(cfg)


@hydra.main(version_base="1.3", config_path="../configs", config_name="base")
def hydra_main(cfg):
    run_from_config(cfg)


def main():
    # Keep existing jobs.jsonl, --force and custom YAML files usable.
    legacy_flags = {"--config", "--set", "--force"}
    if any(arg.split("=", 1)[0] in legacy_flags for arg in sys.argv[1:]):
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", default="configs/base.yaml")
        parser.add_argument("--set", nargs="*", default=[])
        parser.add_argument("--force", action="store_true")
        args = parser.parse_args()
        run_from_config(load_config(args.config, args.set), force=args.force)
    else:
        hydra_main()


if __name__ == "__main__":
    main()
