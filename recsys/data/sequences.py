"""Splits, popularity statistics and PyTorch datasets."""
import os
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class EvalSet:
    users: np.ndarray        # (U,) user ids
    inputs: list             # list of np.int32 arrays: history used as model input
    targets: np.ndarray      # (U,) target item ids


@dataclass
class SplitData:
    n_items: int
    train_seqs: list         # list of np.int32 arrays (training sequences)
    valid: EvalSet
    test: EvalSet
    item_counts: np.ndarray  # (n_items+1,) interaction counts in the training part; index 0 = padding
    buckets: np.ndarray      # (n_items+1,) 0=head 1=mid 2=tail, -1 for padding
    info: dict


def load_processed(dir_, name):
    z = np.load(os.path.join(dir_, f"{name}.npz"))
    items, ts, off = z["seq_items"], z["seq_ts"], z["offsets"]
    seqs = [items[off[u]:off[u + 1]] for u in range(len(off) - 1)]
    tss = [ts[off[u]:off[u + 1]] for u in range(len(off) - 1)]
    return seqs, tss, int(z["n_items"])


def popularity_buckets(counts, head_share=0.2, tail_share=0.2):
    """Head = most popular items producing the first `head_share` of interactions,
    tail = least popular items producing the last `tail_share` (incl. zero-count items), mid = rest.
    Same definition as Prakash et al. (2024)."""
    n = len(counts) - 1
    c = counts[1:].astype(np.float64)
    order = np.argsort(-c, kind="stable")
    cum = np.cumsum(c[order]) / max(c.sum(), 1.0)
    b = np.ones(n, dtype=np.int8)  # mid
    # an item is head if the cumulative share *before* it is < head_share
    prev = np.concatenate([[0.0], cum[:-1]])
    b[order[prev < head_share]] = 0
    b[order[cum > 1.0 - tail_share]] = 2
    b[order[c[order] == 0]] = 2
    return np.concatenate([[-1], b]).astype(np.int8)


def split_loo(seqs, n_items, min_len=3):
    train, v_u, v_in, v_t, t_u, t_in, t_t = [], [], [], [], [], [], []
    for u, s in enumerate(seqs):
        if len(s) < min_len:
            continue
        train.append(s[:-2])
        v_u.append(u); v_in.append(s[:-2]); v_t.append(s[-2])
        t_u.append(u); t_in.append(s[:-1]); t_t.append(s[-1])
    counts = np.bincount(np.concatenate(train), minlength=n_items + 1).astype(np.int64)
    counts[0] = 0
    return train, EvalSet(np.array(v_u), v_in, np.array(v_t)), EvalSet(np.array(t_u), t_in, np.array(t_t)), counts, {}


def split_temporal(seqs, tss, n_items, val_q, test_q):
    """Global temporal split (no leakage of future interactions into training).
    train: all interactions before T_val.
    valid: users with an interaction in [T_val, T_test): input = history before it, target = first such item.
    test : users with an interaction >= T_test: input = full history before it, target = first such item.
    Targets whose item never occurs in the training part are dropped (and counted)."""
    all_ts = np.concatenate(tss)
    t_val, t_test = np.quantile(all_ts, val_q), np.quantile(all_ts, test_q)
    train = []
    for s, t in zip(seqs, tss):
        tr = s[t < t_val]
        if len(tr) >= 2:
            train.append(tr)
    counts = np.bincount(np.concatenate(train), minlength=n_items + 1).astype(np.int64)
    counts[0] = 0
    known = counts > 0

    def make(lo, hi):
        us, ins, tg, dropped = [], [], [], 0
        for u, (s, t) in enumerate(zip(seqs, tss)):
            idx = np.nonzero((t >= lo) & (t < hi))[0]
            if len(idx) == 0 or idx[0] == 0:
                continue
            j = idx[0]
            if not known[s[j]]:
                dropped += 1
                continue
            us.append(u); ins.append(s[:j]); tg.append(s[j])
        return EvalSet(np.array(us), ins, np.array(tg)), dropped

    valid, dv = make(t_val, t_test)
    test, dt = make(t_test, np.inf)
    return train, valid, test, counts, {"t_val": float(t_val), "t_test": float(t_test),
                                        "dropped_cold_valid": dv, "dropped_cold_test": dt}


def load_split(cfg):
    seqs, tss, n_items = load_processed(cfg.data.dir, cfg.data.name)
    if cfg.data.split == "loo":
        train, valid, test, counts, info = split_loo(seqs, n_items)
    elif cfg.data.split == "temporal":
        train, valid, test, counts, info = split_temporal(seqs, tss, n_items,
                                                          cfg.data.temporal_val_q, cfg.data.temporal_test_q)
    else:
        raise ValueError(cfg.data.split)
    info.update({"n_items": n_items, "n_train_seqs": len(train), "n_valid": len(valid.targets),
                 "n_test": len(test.targets), "n_train_interactions": int(counts.sum())})
    return SplitData(n_items, train, valid, test, counts, popularity_buckets(counts), info)


def left_pad(seq, max_len):
    out = np.zeros(max_len, dtype=np.int64)
    s = seq[-max_len:]
    if len(s):
        out[-len(s):] = s
    return out


def training_tensors(seqs, max_len, device):
    """Right-align each user's input/next-item pairs and transfer both arrays together."""
    sequences = [seq for seq in seqs if len(seq) >= 2]
    pairs = np.zeros((2, len(sequences), max_len), dtype=np.int64)
    for row, seq in enumerate(sequences):
        window = seq[-(max_len + 1):]
        width = len(window) - 1
        pairs[0, row, -width:] = window[:-1]
        pairs[1, row, -width:] = window[1:]
    inputs, targets = torch.from_numpy(pairs).to(device)
    return inputs, targets


def eval_batches(es: EvalSet, max_len, batch_size, idx=None):
    """Yields (row_indices, padded_inputs[LongTensor], targets[LongTensor], full_histories[list])."""
    idx = np.arange(len(es.targets)) if idx is None else idx
    for st in range(0, len(idx), batch_size):
        rows = idx[st:st + batch_size]
        x = np.stack([left_pad(es.inputs[r], max_len) for r in rows])
        yield rows, torch.from_numpy(x), torch.from_numpy(es.targets[rows].astype(np.int64)), [es.inputs[r] for r in rows]
