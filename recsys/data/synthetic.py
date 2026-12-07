"""Generate sequences from a sticky random walk over topics with Zipf item popularity."""
import json
import os

import numpy as np


def generate(cfg):
    rng = np.random.default_rng(cfg.seed)

    topic_of = rng.integers(0, cfg.topics, cfg.num_items)
    pop = 1.0 / np.arange(1, cfg.num_items + 1) ** cfg.zipf
    rng.shuffle(pop)
    topic_items = [np.nonzero(topic_of == t)[0] for t in range(cfg.topics)]
    topic_probs = [pop[ti] / pop[ti].sum() for ti in topic_items]

    seqs = []
    for _ in range(cfg.num_users):
        L = rng.integers(cfg.min_len, cfg.max_len + 1)
        t = rng.integers(cfg.topics)
        s = []
        for _ in range(L):
            if rng.random() > cfg.stay:
                t = rng.integers(cfg.topics)
            s.append(rng.choice(topic_items[t], p=topic_probs[t]) + 1)
        seqs.append(np.array(s, dtype=np.int32))
    items = np.concatenate(seqs)
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
    ts = np.concatenate([np.sort(rng.integers(0, 10**6, len(s))) for s in seqs]).astype(np.int64)
    os.makedirs(cfg.out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(cfg.out_dir, f"{cfg.name}.npz"), seq_items=items, seq_ts=ts, offsets=offsets,
                        n_users=cfg.num_users, n_items=cfg.num_items)
    stats = {"name": cfg.name, "users": cfg.num_users, "items": cfg.num_items, "interactions": int(len(items))}
    with open(os.path.join(cfg.out_dir, f"{cfg.name}.json"), "w") as f:
        json.dump(stats, f)
    print(stats)
