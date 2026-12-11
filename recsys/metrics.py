"""Accuracy and popularity-bias metrics. Pure numpy, runs on CPU.

Inputs are top-K recommendation lists (U, K) of item ids, target items (U,), and training item counts.
"""
import numpy as np

BUCKETS = ("head", "mid", "tail")


def accuracy_from_ranks(ranks, k):
    """ranks: 0-based rank of the target among all candidates (full ranking)."""
    hit = ranks < k
    ndcg = np.where(hit, 1.0 / np.log2(ranks + 2.0), 0.0)
    return {"ndcg": float(ndcg.mean()), "recall": float(hit.mean())}, ndcg, hit


def accuracy_from_topk(topk, targets, k):
    """Same as accuracy_from_ranks but from a top-K list (used for post-hoc re-ranked lists)."""
    m = topk[:, :k] == targets[:, None]
    hit = m.any(1)
    pos = np.where(hit, m.argmax(1), k)
    ndcg = np.where(hit, 1.0 / np.log2(pos + 2.0), 0.0)
    return {"ndcg": float(ndcg.mean()), "recall": float(hit.mean())}, ndcg, hit


def per_bucket(values, targets, buckets, prefix):
    out = {}
    tb = buckets[targets]
    for b, name in enumerate(BUCKETS):
        sel = tb == b
        out[f"{prefix}_{name}"] = float(values[sel].mean()) if sel.any() else float("nan")
        out[f"n_{name}"] = int(sel.sum())
    return out


def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def js_divergence(p, q, eps=1e-12):
    p = p / p.sum(-1, keepdims=True).clip(eps)
    q = q / q.sum(-1, keepdims=True).clip(eps)
    m = 0.5 * (p + q)

    def kl(a, b):
        return np.where(a > 0, a * np.log2((a + eps) / (b + eps)), 0.0).sum(-1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def popularity_metrics(topk, k, counts, buckets, targets, histories=None):
    """Beyond-accuracy metrics of the top-k lists.
    arp       : average count of recommended items
    arp_ratio : arp divided by the average count of the true targets (>1: recs more popular than consumption)
    aplt      : share of tail items in the lists; head_share: share of head items
    coverage  : share of the catalogue recommended to at least one user
    gini      : Gini index of how often each item is recommended (incl. never)
    pop_miscal: mean JS divergence between the head/mid/tail mix of each user's history and of their list
                (Abdollahpouri et al., 2021); needs histories
    """
    rec = topk[:, :k]
    n_items = len(counts) - 1
    c = counts[rec]
    b = buckets[rec]
    freq = np.bincount(rec.ravel(), minlength=n_items + 1)[1:]
    out = {
        "arp": float(c.mean()),
        "arp_ratio": float(c.mean() / max(counts[targets].mean(), 1e-9)),
        "aplt": float((b == 2).mean()),
        "head_share": float((b == 0).mean()),
        "coverage": float((freq > 0).mean()),
        "gini": gini(freq),
    }
    if histories is not None:
        hist_mix = np.stack([np.bincount(buckets[h][buckets[h] >= 0], minlength=3)[:3] for h in histories]).astype(float)
        rec_mix = np.stack([np.bincount(row, minlength=3)[:3] for row in b]).astype(float)
        out["pop_miscal"] = float(js_divergence(hist_mix + 1e-9, rec_mix + 1e-9).mean())
    return out


def full_report(ranks, topk, targets, counts, buckets, k, histories=None):
    acc, ndcg, hit = accuracy_from_ranks(ranks, k)
    rep = {f"ndcg@{k}": acc["ndcg"], f"recall@{k}": acc["recall"]}
    rep.update(per_bucket(ndcg, targets, buckets, f"ndcg@{k}"))
    rep.update({k_: v for k_, v in per_bucket(hit.astype(float), targets, buckets, f"recall@{k}").items()
                if not k_.startswith("n_")})
    rep.update({f"{m}@{k}": v for m, v in popularity_metrics(topk, k, counts, buckets, targets, histories).items()})
    return rep


def logit_popularity_slope(mean_logit, counts):
    """OLS slope and R^2 of the per-item mean logit on log(count) over items seen in training.
    Wu et al. (TOIS 2023): sampled softmax with in-batch negatives shifts logits by about -log(pop),
    so the slope of an uncorrected in-batch SSM model should be ~1 lower than that of full CE / logQ."""
    c = counts[1:]
    sel = c > 0
    x, y = np.log(c[sel]), mean_logit[sel]
    xm, ym = x - x.mean(), y - y.mean()
    slope = float(xm.dot(ym) / max(xm.dot(xm), 1e-12))
    r2 = float((xm.dot(ym) ** 2) / max(xm.dot(xm) * ym.dot(ym), 1e-12))
    return {"logit_pop_slope": slope, "logit_pop_r2": r2}
