import glob
import json
import os

import numpy as np
import pandas as pd

KEY = ["dataset", "split", "tag", "loss", "sampler", "num_neg", "num_inbatch", "correction", "alpha", "gbce_t"]


# variants whose number of negatives is varied in the negatives sweep; 256 is the main-sweep setting
K_VARIED = {"L2_bce": 256, "L3_gbce": 256, "L5_ssm_uni": 256, "L2_bce_pop": None}


def variant_tag(c):
    """Tag of a run's config, with _k<num_neg> appended for runs of the negatives ablation, so that they
    never mix with the main-sweep variant of the same name (e.g. L2_bce with 16 vs 256 negatives)."""
    tag = c.get("tag") or "untagged"
    k = c["loss"]["num_neg"]
    if tag in K_VARIED and k != K_VARIED[tag]:
        tag = f"{tag}_k{k}"
    return tag


def flat_row(r):
    c = r["config"]
    L = c["loss"]
    row = {
        "run_name": r["run_name"], "dataset": c["data"]["name"], "split": c["data"]["split"],
        "tag": variant_tag(c), "loss": L["name"],
        "sampler": L["sampler"] if L["name"] != "ce" else "-",
        "num_neg": L["num_neg"] if L["name"] != "ce" and L["sampler"] in ("uniform", "pop", "mixed") else 0,
        "num_inbatch": L["num_inbatch"] if L["name"] == "ssm" and L["sampler"] in ("inbatch", "mixed") else 0,
        "correction": L["correction"] if L["name"] == "ssm" else "-",
        "alpha": L["alpha"] if L["name"] == "ssm" and L["correction"] != "none" else 0.0,
        "gbce_t": L["gbce_t"] if L["name"] == "gbce" else np.nan,
        "seed": c["seed"], "best_epoch": r["best_epoch"], "stop_reason": r["stop_reason"],
    }
    row.update({f"test_{k}": v for k, v in r["test"].items() if not k.startswith("n_")})
    row.update({f"val_{k}": v for k, v in r["valid"].items() if k.startswith(("ndcg", "recall"))})
    row.update(r["logit_pop"])
    row.update({f"cost_{k}": v for k, v in r["cost"].items() if isinstance(v, (int, float)) or v is None})
    return row


def load(runs_glob):
    rows, post = [], []
    for p in sorted(glob.glob(runs_glob)):
        with open(p) as f:
            r = json.load(f)
        row = flat_row(r)
        rows.append(row)
        for ph in r["posthoc"]:
            post.append({**{k: row[k] for k in KEY + ["seed", "run_name"]}, **ph})
    posthoc = pd.DataFrame(post) if post else pd.DataFrame(columns=[*KEY, "seed", "run_name", "beta"])
    return pd.DataFrame(rows), posthoc


def summarize(df, metrics):
    g = df.groupby(KEY, dropna=False)
    mean, std = g[metrics].mean(), g[metrics].std()
    out = mean.copy()
    for m in metrics:
        out[m + "_std"] = std[m]
    out["n_seeds"] = g.size()
    return out.reset_index()


def to_markdown(summary, metrics, k=10):
    lines = []
    for ds, sub in summary.groupby("dataset"):
        lines.append(f"\n### {ds}\n")
        cols = ["tag"] + metrics
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * len(cols))
        for _, r in sub.sort_values(["tag", "alpha"]).iterrows():
            show_a = r["correction"] not in ("-", "none")
            cells = [f"{r['tag']}" + (f" a={r['alpha']:g}" if show_a else "")]
            for m in metrics:
                v, s = r[m], r.get(m + "_std", np.nan)
                cells.append(f"{v:.4f} ± {s:.4f}" if pd.notna(s) else f"{v:.4f}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def aggregate(runs, out, k):
    df, post = load(os.path.join(runs, "*/result.json"))
    if df.empty:
        print("no results found")
        return
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "runs.csv"), index=False)
    post.to_csv(os.path.join(out, "posthoc.csv"), index=False)
    metrics = [f"test_ndcg@{k}", f"test_ndcg@{k}_head", f"test_ndcg@{k}_mid", f"test_ndcg@{k}_tail",
               f"test_arp_ratio@{k}", f"test_aplt@{k}", f"test_coverage@{k}", f"test_gini@{k}",
               f"test_pop_miscal@{k}", "logit_pop_slope", "cost_epoch_sec_mean", "cost_peak_mem_mb"]
    metrics = [m for m in metrics if m in df.columns]
    summ = summarize(df, metrics)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    md_metrics = [m for m in metrics if not m.startswith("cost")][:8]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(to_markdown(summ, md_metrics, k))
    print(f"{len(df)} runs, {summ.shape[0]} configurations -> {out}/")
    print(to_markdown(summ, md_metrics[:5], k))
