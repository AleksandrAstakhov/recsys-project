"""Synthetic sequential data with a long-tailed item popularity, for smoke tests without downloads.

Items are grouped into topics; each user follows a sticky random walk over topics and picks items inside a topic
by Zipf popularity, so there is both sequential signal and popularity skew.

    python scripts/make_synthetic.py --name synth --users 2000 --items 1000
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="synth")
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--items", type=int, default=1000)
    ap.add_argument("--topics", type=int, default=20)
    ap.add_argument("--min_len", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=60)
    ap.add_argument("--zipf", type=float, default=1.1)
    ap.add_argument("--stay", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="data/processed")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    topic_of = rng.integers(0, a.topics, a.items)
    pop = 1.0 / np.arange(1, a.items + 1) ** a.zipf
    rng.shuffle(pop)
    topic_items = [np.nonzero(topic_of == t)[0] for t in range(a.topics)]
    topic_probs = [pop[ti] / pop[ti].sum() for ti in topic_items]

    seqs = []
    for _ in range(a.users):
        L = rng.integers(a.min_len, a.max_len + 1)
        t = rng.integers(a.topics)
        s = []
        for _ in range(L):
            if rng.random() > a.stay:
                t = rng.integers(a.topics)
            s.append(rng.choice(topic_items[t], p=topic_probs[t]) + 1)
        seqs.append(np.array(s, dtype=np.int32))
    items = np.concatenate(seqs)
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
    ts = np.arange(len(items), dtype=np.int64)  # global order: users interleaved below
    ts = np.concatenate([np.sort(rng.integers(0, 10**6, len(s))) for s in seqs]).astype(np.int64)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(a.out_dir, f"{a.name}.npz"), seq_items=items, seq_ts=ts, offsets=offsets,
                        n_users=a.users, n_items=a.items)
    stats = {"name": a.name, "users": a.users, "items": a.items, "interactions": int(len(items))}
    with open(os.path.join(a.out_dir, f"{a.name}.json"), "w") as f:
        json.dump(stats, f)
    print(stats)


if __name__ == "__main__":
    main()
