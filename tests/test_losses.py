import math

import numpy as np
import torch
import torch.nn.functional as F

from recsys.losses import bce_loss, ce_loss, gbce_beta, ssm_loss
from recsys.samplers import NegativeSampler


def _setup(n=40, d=8, N=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n + 1, d, generator=g)
    W[0] = 0
    h = torch.randn(N, d, generator=g)
    pos = torch.randint(1, n + 1, (N,), generator=g)
    return h, pos, W


def test_gbce_t0_is_bce():
    h, pos, W = _setup()
    neg = torch.randint(1, 41, (6, 5))
    assert abs(gbce_beta(5, 40, 0.0) - 1.0) < 1e-12
    assert torch.allclose(bce_loss(h, pos, W, neg, beta=gbce_beta(5, 40, 0.0)), bce_loss(h, pos, W, neg))
    # t=1 gives beta = sampling rate
    assert abs(gbce_beta(5, 40, 1.0) - 5 / 39) < 1e-12


def _grad(loss_fn, h):
    h = h.clone().requires_grad_(True)
    loss_fn(h).backward()
    return h.grad.flatten()


def _cos(a, b):
    return float(F.cosine_similarity(a, b, dim=0))


def test_logq_corrections_recover_full_softmax_gradient():
    """With a skewed proposal q and many samples:
    - no correction gives a biased gradient direction,
    - standard logQ fixes the direction (but the scale is off by 1 - P(p)),
    - corrected logQ recovers the full-CE gradient in direction and scale."""
    torch.manual_seed(0)
    n = 40
    h, pos, W = _setup(n=n, N=6)
    W = W * 1.5
    counts = np.concatenate([[0], (1000 / np.arange(1, n + 1) ** 1.2).astype(int) + 1])
    smp = NegativeSampler("pop", n, counts, num_neg=200_000, gamma=1.0)
    neg = smp.shared(pos, "cpu")
    lq_neg, lq_pos = smp.log_q(neg), smp.log_q(pos)

    g_full = _grad(lambda x: ce_loss(x, pos, W), h)
    g_none = _grad(lambda x: ssm_loss(x, pos, W, neg, lq_neg, lq_pos, "none"), h)
    g_logq = _grad(lambda x: ssm_loss(x, pos, W, neg, lq_neg, lq_pos, "logq", 1.0), h)
    g_corr = _grad(lambda x: ssm_loss(x, pos, W, neg, lq_neg, lq_pos, "corrected", 1.0), h)

    assert _cos(g_corr, g_full) > 0.995
    assert abs(g_corr.norm() / g_full.norm() - 1) < 0.05
    assert _cos(g_logq, g_full) > 0.97
    assert _cos(g_none, g_full) < _cos(g_logq, g_full) - 0.02


def test_alpha_zero_equals_no_correction():
    h, pos, W = _setup()
    counts = np.concatenate([[0], np.arange(40, 0, -1)])
    smp = NegativeSampler("mixed", 40, counts, num_neg=16, num_inbatch=16)
    neg = smp.shared(pos, "cpu")
    a = ssm_loss(h, pos, W, neg, smp.log_q(neg), smp.log_q(pos), "none")
    b = ssm_loss(h, pos, W, neg, smp.log_q(neg), smp.log_q(pos), "logq", 0.0)
    assert torch.allclose(a, b)


def test_uniform_logq_is_noop():
    h, pos, W = _setup()
    counts = np.concatenate([[0], np.arange(40, 0, -1)])
    smp = NegativeSampler("uniform", 40, counts, num_neg=32)
    neg = smp.shared(pos, "cpu")
    a = ssm_loss(h, pos, W, neg, smp.log_q(neg), smp.log_q(pos), "none")
    b = ssm_loss(h, pos, W, neg, smp.log_q(neg), smp.log_q(pos), "logq", 1.0)
    assert torch.allclose(a, b, atol=1e-5)


def test_mixed_proposal_is_distribution():
    counts = np.concatenate([[0], np.arange(50, 0, -1)])
    smp = NegativeSampler("mixed", 50, counts, num_neg=10, num_inbatch=30)
    assert math.isclose(float(smp.q.sum()), 1.0, rel_tol=1e-5)


def test_bce_paths_agree():
    """Full-catalogue scoring + gather must equal the per-negative gather path."""
    h, pos, W = _setup(n=40, d=8, N=6)
    neg = torch.randint(1, 41, (6, 3))      # 3*8 < 41 -> einsum path
    neg_big = torch.randint(1, 41, (6, 8))  # 8*8 >= 41 -> gather path
    ref = lambda ng: -(F.logsigmoid((h * W[pos]).sum(-1)) + F.logsigmoid(-torch.einsum("nd,nkd->nk", h, W[ng]))
                       .masked_fill(ng == pos.unsqueeze(1), 0).sum(-1)).mean()
    assert torch.allclose(bce_loss(h, pos, W, neg), ref(neg), atol=1e-6)
    assert torch.allclose(bce_loss(h, pos, W, neg_big), ref(neg_big), atol=1e-6)
