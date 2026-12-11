import json
import math
import random
import time

import numpy as np
import torch

from recsys.config import run_name_for
from recsys.data.sequences import load_split, training_tensors
from recsys.losses import LossComputer
from recsys.models.sasrec import SASRec
from recsys.samplers import NegativeSampler

from .results import FitResult, finish_run, validate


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


def train(cfg, verbose=True, trial_callback=None, final_eval=True):
    """Returns the result dict. trial_callback(epoch, val_ndcg) may raise to prune (Optuna)."""
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    t0 = time.time()
    data = load_split(cfg)
    sampler = build_sampler(cfg, data, device)
    model = SASRec(data.n_items, cfg.data.max_len, cfg.model.hidden, cfg.model.blocks,
                   cfg.model.heads, cfg.model.dropout).to(device)
    fit = fit_model(cfg, model, data, sampler, device, t0, trial_callback, verbose)
    if final_eval:
        return finish_run(cfg, model, data, device, fit, verbose)
    return {"run_name": run_name_for(cfg), "best_val_ndcg_during_training": fit.best_ndcg,
            "best_epoch": fit.best_epoch, "stop_reason": fit.stop_reason, "train_sec": fit.seconds}


def fit_model(cfg, model, data, sampler, device, t0, trial_callback, verbose):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    use_amp = cfg.train.amp and device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    loss_fn = LossComputer(cfg, sampler, data.n_items)

    inputs, targets = training_tensors(data.train_seqs, cfg.data.max_len, device)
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
        perm = torch.randperm(inputs.shape[0], device=device, generator=gen)
        for step, idx in enumerate(perm.split(bs)):
            x, y = inputs[idx], targets[idx]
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
    return FitResult(best["epoch"], best["ndcg"], stop_reason, time.time() - t0, history, epoch_times)
