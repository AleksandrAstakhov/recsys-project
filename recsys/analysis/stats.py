import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .aggregate import variant_tag


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m, running = len(p), 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def significance(runs, out, k, split):
    per = defaultdict(list)  # (dataset, variant_key) -> list of per-user ndcg arrays (one per seed)
    for d in sorted(glob.glob(os.path.join(runs, "*"))):
        rj, pz = os.path.join(d, "result.json"), os.path.join(d, "preds.npz")
        if not (os.path.exists(rj) and os.path.exists(pz)):
            continue
        r = json.load(open(rj))
        if r["config"]["data"]["split"] != split:
            continue
        L = r["config"]["loss"]
        key = variant_tag(r["config"])
        if L["name"] == "ssm" and L["correction"] != "none":
            key += f"_a{L['alpha']}"
        ranks = np.load(pz)["test_ranks"]
        per[(r["config"]["data"]["name"], key)].append(np.where(ranks < k, 1 / np.log2(ranks + 2.0), 0.0))

    rows = []
    for ds in sorted({d for d, _ in per}):
        cand = {v: np.mean(np.stack(x), 0) for (d, v), x in per.items() if d == ds}
        best = max(cand, key=lambda v: cand[v].mean())
        others = [v for v in cand if v != best]
        ps = []
        for v in others:
            diff = cand[best] - cand[v]
            ps.append(wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0)
        adj = holm(ps) if ps else []
        rows.append({"dataset": ds, "variant": best, f"ndcg@{k}": cand[best].mean(), "is_best": True,
                     "p_raw": np.nan, "p_holm": np.nan, "n_seeds": len(per[(ds, best)])})
        for v, p, pa in zip(others, ps, adj):
            rows.append({"dataset": ds, "variant": v, f"ndcg@{k}": cand[v].mean(), "is_best": False,
                         "p_raw": p, "p_holm": pa, "n_seeds": len(per[(ds, v)])})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
