"""Preprocess raw interaction logs into a common format.

Output: data/processed/<name>.npz with
    seq_items  : int32, concatenated item ids of all users (ids start at 1, 0 = padding)
    seq_ts     : int64, matching timestamps
    offsets    : int64, user u owns seq_items[offsets[u]:offsets[u+1]]
    n_users, n_items
and data/processed/<name>.json with statistics.

Supported raw formats (--format):
    ml-1m     ratings.dat        "user::item::rating::ts"
    ml-20m    ratings.csv        header userId,movieId,rating,timestamp  (also ml-25m / ml-32m)
    amazon    ratings_<Cat>.csv  no header: user,item,rating,ts  (McAuley 2014 "ratings only")
              or *.json(.gz) / *.jsonl(.gz) reviews with reviewerID|user_id, asin|parent_asin, unixReviewTime|timestamp
    csv       any csv with columns given by --cols user,item,ts
    txt       SASRec-style "user item" per line, already in chronological order (Beauty.txt, Steam.txt)

Examples:
    python data/prepare.py --format ml-1m  --input raw/ml-1m/ratings.dat --name ml-1m
    python data/prepare.py --format ml-20m --input raw/ml-20m/ratings.csv --name ml-20m
    python data/prepare.py --format amazon --input raw/ratings_Beauty.csv --name beauty
    python data/prepare.py --format txt    --input raw/Steam.txt --name steam
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--cols", default="user,item,ts")
    ap.add_argument("--k_user", type=int, default=5)
    ap.add_argument("--k_item", type=int, default=5)
    ap.add_argument("--min_rating", type=float, default=None)
    ap.add_argument("--dedup", action="store_true", help="keep only first (user,item) interaction")
    args = ap.parse_args()

    df = load_raw(args.format, args.input, args.cols, args.min_rating)
    n_raw = len(df)
    df = k_core(df, args.k_user, args.k_item)
    items, ts, offsets, n_users, n_items = build(df, args.dedup)

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.out_dir, f"{args.name}.npz"),
        seq_items=items, seq_ts=ts, offsets=offsets, n_users=n_users, n_items=n_items,
    )
    lens = np.diff(offsets)
    stats = {
        "name": args.name, "raw_interactions": int(n_raw), "interactions": int(len(items)),
        "users": int(n_users), "items": int(n_items),
        "density": float(len(items) / (n_users * n_items)),
        "seq_len_mean": float(lens.mean()), "seq_len_median": float(np.median(lens)),
        "k_core": [args.k_user, args.k_item], "min_rating": args.min_rating, "dedup": args.dedup,
    }
    with open(os.path.join(args.out_dir, f"{args.name}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
