"""Convert chronological interaction logs to the common NPZ sequence format."""
import gzip
import json
import os

import numpy as np
import pandas as pd


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def load_raw(fmt, path, cols=None, min_rating=None):
    if fmt == "ml-1m":
        df = pd.read_csv(path, sep="::", engine="python", names=["user", "item", "rating", "ts"])
    elif fmt == "ml-20m":
        df = pd.read_csv(path)
        df = df.rename(columns={"userId": "user", "movieId": "item", "timestamp": "ts"})
    elif fmt == "amazon":
        if ".json" in path:
            rows = []
            with _open(path) as f:
                for line in f:
                    r = json.loads(line)
                    u = r.get("reviewerID", r.get("user_id"))
                    i = r.get("asin", r.get("parent_asin"))
                    t = r.get("unixReviewTime", r.get("timestamp"))
                    rows.append((u, i, r.get("overall", r.get("rating", 5.0)), t))
            df = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
        else:
            df = pd.read_csv(path, names=["user", "item", "rating", "ts"])
    elif fmt == "csv":
        u, i, t = cols.split(",")
        df = pd.read_csv(path)
        df = df.rename(columns={u: "user", i: "item", t: "ts"})
    elif fmt == "txt":
        df = pd.read_csv(path, sep=r"\s+", names=["user", "item"], engine="python")
        df["ts"] = np.arange(len(df))  # file order is chronological
    else:
        raise ValueError(f"unknown format {fmt}")
    if min_rating is not None and "rating" in df.columns:
        df = df[df["rating"] >= min_rating]
    return df[["user", "item", "ts"]]


def k_core(df, k_user, k_item):
    """Iteratively drop users/items with fewer than k interactions."""
    while True:
        n = len(df)
        if k_item > 1:
            ic = df["item"].value_counts()
            df = df[df["item"].isin(ic[ic >= k_item].index)]
        if k_user > 1:
            uc = df["user"].value_counts()
            df = df[df["user"].isin(uc[uc >= k_user].index)]
        if len(df) == n:
            return df


def build(df, dedup=False):
    if dedup:
        df = df.drop_duplicates(["user", "item"], keep="first")
    # stable sort: ties in ts keep file order
    df = df.reset_index(drop=True)
    df["_ord"] = np.arange(len(df))
    df = df.sort_values(["user", "ts", "_ord"], kind="stable")
    user_codes, _ = pd.factorize(df["user"], sort=False)
    # item ids by descending popularity is convenient for debugging; ids start at 1
    ic = df["item"].value_counts()
    item_map = {it: j + 1 for j, it in enumerate(ic.index)}
    items = df["item"].map(item_map).to_numpy(np.int32)
    ts = df["ts"].to_numpy(np.int64)
    counts = np.bincount(user_codes)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return items, ts, offsets, len(counts), len(item_map)


def prepare(*, name, input, format, out_dir, cols="user,item,ts", k_user=5, k_item=5,
            min_rating=None, dedup=False):
    df = load_raw(format, input, cols, min_rating)
    n_raw = len(df)
    df = k_core(df, k_user, k_item)
    if df.empty:
        raise ValueError(f"No interactions remain for {name} after filtering")
    items, ts, offsets, n_users, n_items = build(df, dedup)

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, f"{name}.npz"),
        seq_items=items, seq_ts=ts, offsets=offsets, n_users=n_users, n_items=n_items,
    )
    lens = np.diff(offsets)
    stats = {
        "name": name, "raw_interactions": int(n_raw), "interactions": int(len(items)),
        "users": int(n_users), "items": int(n_items),
        "density": float(len(items) / (n_users * n_items)),
        "seq_len_mean": float(lens.mean()), "seq_len_median": float(np.median(lens)),
        "k_core": [k_user, k_item], "min_rating": min_rating, "dedup": dedup,
    }
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
