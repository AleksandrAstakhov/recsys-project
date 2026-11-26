"""Figures for the report (CPU only). Run analysis/aggregate.py first.

    python analysis/plots.py --x test_aplt@10      # -> results/figures/*.png|pdf

pareto_<ds>   : NDCG@10 vs popularity-bias metric. Lines: alpha curves of logQ / corrected logQ (training-time),
                beta curves of post-hoc re-scoring (inference-time); points: other losses.  (RQ1-RQ3)
slope_<ds>    : slope of per-item mean logit on log(popularity), the Wu et al. mechanism check.
buckets_<ds>  : NDCG@10 on head / mid / tail targets per variant.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# fixed categorical order (colour follows the variant, never its rank)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc7", "#8a8a85"]
VARIANT_COLOR = {
    "L1_bce1": PALETTE[7], "L2_bce": PALETTE[7], "L3_gbce": PALETTE[3], "L4_ce": PALETTE[0],
    "L5_ssm_uni": PALETTE[4], "L6_ssm_mix": PALETTE[2], "L7_ssm_logq": PALETTE[1], "L8_ssm_corr": PALETTE[6],
    "L9_ssm_ib_logq": PALETTE[5],
}
INK, MUTED, GRID = "#2b2b29", "#6b6b66", "#e6e5e0"
plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "font.size": 10, "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def pareto(summ, post, ds, x, out, k=10):
    y = f"test_ndcg@{k}"
    s = summ[(summ.dataset == ds) & (summ.split == "loo")]
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    # training-time correction: alpha curves (alpha = 0 is the uncorrected L6 run)
    base0 = s[s.tag == "L6_ssm_mix"]
    for tag, label in [("L7_ssm_logq", "logQ, varying α"), ("L8_ssm_corr", "corrected logQ, varying α"),
                       ("L9_ssm_ib_logq", "logQ (in-batch only), varying α")]:
        c = s[s.tag == tag].sort_values("alpha")
        if tag != "L9_ssm_ib_logq":
            c = pd.concat([base0.assign(alpha=0.0), c]).sort_values("alpha")
        if len(c) < 2:
            continue
        ax.plot(c[x], c[y], "-o", color=VARIANT_COLOR[tag], ms=5, label=label, zorder=3)
        for _, r in c.iloc[[0, -1]].iterrows():
            ax.annotate(f"α={r['alpha']:g}", (r[x], r[y]), textcoords="offset points", xytext=(5, 4),
                        fontsize=8, color=MUTED)
    # inference-time correction: beta curves (mean over seeds)
    p = post[(post.dataset == ds) & (post.split == "loo")]
    xk = x.replace("test_", "")
    for tag, label in [("L4_ce", "full CE + post-hoc β"), ("L7_ssm_logq", "logQ (α=1) + post-hoc β")]:
        q = p[(p.tag == tag) & ((p.alpha == 1.0) | (tag == "L4_ce"))]
        if q.empty or xk not in q.columns:
            continue
        q = q.groupby("beta")[[f"ndcg@{k}", xk]].mean().reset_index().sort_values("beta")
        ax.plot(q[xk], q[f"ndcg@{k}"], "--", color=VARIANT_COLOR[tag], lw=1.5, marker="s", ms=4,
                label=label, zorder=2)
    # other losses as single points
    for tag in ["L1_bce1", "L2_bce", "L3_gbce", "L4_ce", "L5_ssm_uni"]:
        r = s[s.tag == tag]
        if r.empty:
            continue
        r = r.iloc[0]
        ax.errorbar(r[x], r[y], yerr=r.get(y + "_std", 0), fmt="D", ms=6, color=VARIANT_COLOR[tag],
                    mec="white", mew=1.5, zorder=4)
        ax.annotate(tag.split("_", 1)[1], (r[x], r[y]), textcoords="offset points", xytext=(6, -10),
                    fontsize=8, color=INK)
    ax.set_xlabel({"test_aplt@10": "share of tail items in top-10 (APLT@10)",
                   "test_arp_ratio@10": "avg. popularity of recs / of true targets (ARP ratio)",
                   "test_coverage@10": "catalogue coverage@10"}.get(x, x))
    ax.set_ylabel(f"NDCG@{k}")
    ax.set_title(f"{ds}: accuracy vs popularity bias", loc="left", color=INK, fontsize=11)
    ax.legend(loc="best", fontsize=8)
    save(fig, out, f"pareto_{ds}_{x.replace('test_', '').replace('@', '')}")


def slope(summ, ds, out):
    s = summ[(summ.dataset == ds) & (summ.split == "loo") & summ.tag.isin(list(VARIANT_COLOR))].copy()
    if s.empty:
        return
    s = s[(s.alpha.isin([0.0, 1.0]))].sort_values("tag")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    xs = range(len(s))
    ax.bar(xs, s["logit_pop_slope"], color=[VARIANT_COLOR.get(t, PALETTE[7]) for t in s.tag], width=0.6,
           edgecolor="white", linewidth=2)
    ax.set_xticks(list(xs), [t.split("_", 1)[1] for t in s.tag], rotation=30, ha="right")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("slope of mean logit on log(pop)")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_title(f"{ds}: how strongly logits encode popularity", loc="left", color=INK, fontsize=11)
    save(fig, out, f"slope_{ds}")


def buckets(summ, ds, out, k=10):
    s = summ[(summ.dataset == ds) & (summ.split == "loo") & (summ.alpha.isin([0.0, 1.0]))
             & summ.tag.isin(list(VARIANT_COLOR))].sort_values("tag")
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.26
    for i, (b, col) in enumerate(zip(["head", "mid", "tail"], ["#184f95", "#3987e5", "#9ec5f4"])):
        m = f"test_ndcg@{k}_{b}"
        ax.bar([j + (i - 1) * w for j in range(len(s))], s[m], width=w - 0.03, color=col, label=b,
               yerr=s.get(m + "_std"), error_kw={"ecolor": MUTED, "lw": 1})
    ax.set_xticks(range(len(s)), [t.split("_", 1)[1] for t in s.tag], rotation=30, ha="right")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"NDCG@{k}")
    ax.legend(title="target item", fontsize=8, title_fontsize=8, ncol=3, loc="upper right")
    ax.set_title(f"{ds}: accuracy by popularity of the target", loc="left", color=INK, fontsize=11)
    save(fig, out, f"buckets_{ds}")


def negatives(summ, ds, out, k=10):
    """Ablation: NDCG@10 and popularity of the recommendations vs number of negatives (small multiples)."""
    s = summ[(summ.dataset == ds) & (summ.split == "loo")].copy()
    s["base"] = s.tag.str.replace(r"_k\d+$", "", regex=True)
    fams = [("L2_bce", "BCE, uniform"), ("L3_gbce", "gBCE, uniform"), ("L5_ssm_uni", "sampled softmax, uniform"),
            ("L2_bce_pop", "BCE, pop^0.75")]
    s = s[s.base.isin([f for f, _ in fams])]
    if s.num_neg.nunique() < 3:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    colors = [PALETTE[7], PALETTE[3], PALETTE[4], PALETTE[5]]
    for (fam, label), col in zip(fams, colors):
        c = s[s.base == fam].sort_values("num_neg")
        if c.empty:
            continue
        for ax, m in zip(axes, [f"test_ndcg@{k}", f"test_arp_ratio@{k}"]):
            ax.errorbar(c.num_neg, c[m], yerr=c.get(m + "_std"), fmt="-o", ms=5, color=col, label=label, capsize=2)
    ce = s.iloc[0:0]
    for ax, m, title in zip(axes, [f"test_ndcg@{k}", f"test_arp_ratio@{k}"], [f"NDCG@{k}", "ARP ratio (popularity of recs)"]):
        ref = summ[(summ.dataset == ds) & (summ.split == "loo") & (summ.tag == "L4_ce")]
        if not ref.empty:
            ax.axhline(ref.iloc[0][m], color=PALETTE[0], lw=1.2, ls="--", label="full CE")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("number of negatives k")
        ax.set_title(title, loc="left", color=INK, fontsize=10)
    axes[1].axhline(1.0, color=MUTED, lw=0.8, ls=":")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{ds}: effect of the number of negatives", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, out, f"negatives_{ds}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--x", nargs="+", default=["test_aplt@10", "test_arp_ratio@10"])
    a = ap.parse_args()
    summ = pd.read_csv(os.path.join(a.tables, "summary.csv"))
    post = pd.read_csv(os.path.join(a.tables, "posthoc.csv"))
    for ds in summ.dataset.unique():
        for x in a.x:
            pareto(summ, post, ds, x, a.out)
        slope(summ, ds, a.out)
        buckets(summ, ds, a.out)
        negatives(summ, ds, a.out)
    print(f"figures -> {a.out}/")


if __name__ == "__main__":
    main()
