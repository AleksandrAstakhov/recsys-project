import numpy as np
import torch

from recsys.data.sequences import popularity_buckets, split_loo, split_temporal
from recsys.metrics import (
    accuracy_from_ranks,
    accuracy_from_topk,
    gini,
    logit_popularity_slope,
    popularity_metrics,
)
from recsys.models.sasrec import SASRec


def test_accuracy():
    ranks = np.array([0, 1, 9, 10, 100])
    acc, ndcg, hit = accuracy_from_ranks(ranks, 10)
    assert acc["recall"] == 3 / 5
    assert np.isclose(ndcg[0], 1.0) and np.isclose(ndcg[1], 1 / np.log2(3))
    topk = np.array([[5, 1, 2], [3, 4, 6]])
    acc2, _, _ = accuracy_from_topk(topk, np.array([1, 9]), 3)
    assert np.isclose(acc2["ndcg"], 0.5 / np.log2(3))


def test_gini_and_buckets():
    assert abs(gini(np.ones(10))) < 1e-9
    assert gini(np.array([0, 0, 0, 10])) > 0.7
    counts = np.array([0, 100, 50, 20, 10, 5, 5, 5, 3, 1, 1])
    b = popularity_buckets(counts)
    assert b[0] == -1 and b[1] == 0 and b[-1] == 2
    # head items must account for roughly the first 20% of interactions, tail for the last 20%
    c = counts[1:]
    assert c[b[1:] == 0].sum() / c.sum() >= 0.2 - 1e-9
    assert c[b[1:] == 2].sum() / c.sum() <= 0.2 + c.max() / c.sum()


def test_popularity_metrics_shapes():
    counts = np.array([0, 10, 5, 1, 0])
    b = popularity_buckets(counts)
    topk = np.array([[1, 2], [1, 3]])
    m = popularity_metrics(topk, 2, counts, b, np.array([2, 3]), histories=[np.array([1]), np.array([2, 4])])
    assert 0 <= m["aplt"] <= 1 and 0 <= m["coverage"] <= 1 and "pop_miscal" in m


def test_slope():
    counts = np.array([0, 100, 10, 1, 1000])
    ml = np.log(counts[1:])  # mean logit = log pop -> slope 1
    s = logit_popularity_slope(ml, counts)
    assert abs(s["logit_pop_slope"] - 1) < 1e-6


def test_splits():
    seqs = [np.array([1, 2, 3, 4]), np.array([2, 3]), np.array([3, 1, 2])]
    tss = [np.array([1, 2, 3, 9]), np.array([1, 2]), np.array([4, 5, 8])]
    train, v, t, counts, _ = split_loo(seqs, 4)
    assert len(train) == 2 and list(t.targets) == [4, 2] and list(v.targets) == [3, 1]
    train, v, t, counts, info = split_temporal(seqs, tss, 4, 0.6, 0.8)
    assert counts[0] == 0


def test_model_no_nan_with_padding():
    m = SASRec(20, 6, hidden=8, blocks=2, heads=2, dropout=0.0)
    x = torch.tensor([[0, 0, 0, 0, 0, 3], [0, 0, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6]])
    h = m(x)
    assert torch.isfinite(h).all()
    # causality: changing a future item must not change earlier hidden states
    x2 = x.clone()
    x2[2, -1] = 7
    m.eval()
    assert torch.allclose(m(x)[2, :-1], m(x2)[2, :-1], atol=1e-5)
