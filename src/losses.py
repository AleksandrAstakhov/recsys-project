"""Training objectives for next-item prediction.

Notation: h (N, d) hidden states of valid positions, pos (N,) target items, W (n_items+1, d) item embeddings.

bce  : binary cross-entropy with k negatives per position (SASRec uses k=1)
gbce : generalised BCE from gSASRec (Petrov & Macdonald, RecSys 2023): the positive term is raised to beta,
       beta = a * (t * (1 - 1/a) + 1/a), a = k / (n_items - 1). t = 0 gives plain BCE.
ce   : full softmax cross-entropy over the whole catalogue
ssm  : sampled softmax with m negatives shared across the batch, optional logit correction:
       none      : logits as is (in-batch negatives then implicitly penalise popular items, Wu et al. TOIS 2023)
       logq      : standard logQ correction (Yi et al. 2019): every logit l_j -> l_j - alpha * log q(j)
                   (the positive is also shifted if logq_on_positive)
       corrected : corrected logQ (Khrylchenko et al., RecSys 2025). The full-softmax gradient is
                   (1 - P(p|u)) * grad[ -s_p + log sum_{d != p} exp(s_d) ]; the negative sum is estimated with
                   importance sampling over negatives only, the positive is excluded from the denominator,
                   and the weight w = stopgrad(1 - P_hat(p|u)) is the estimated misclassification probability.
       alpha in [0, 1] interpolates between no correction (0) and the full correction (1).
NOTE: the `corrected` variant follows our reading of the paper's derivation; check it against the authors'
code before reporting final numbers (tests/test_losses.py verifies it converges to the full-CE gradient).
"""
import math

import torch
import torch.nn.functional as F


def gbce_beta(num_neg, n_items, t):
    a = num_neg / (n_items - 1)
    return a * (t * (1.0 - 1.0 / a) + 1.0 / a)


def bce_loss(h, pos, W, neg, beta=1.0):
    """neg: (N, k). beta=1 -> BCE, beta<1 -> gBCE."""
    s_pos = (h * W[pos]).sum(-1)
    if neg.shape[1] * W.shape[1] >= W.shape[0]:
        # gathering (N, k, d) negative embeddings costs more memory than scoring the whole catalogue (N, n):
        # e.g. ml-1m, k=256, d=64 -> 16384 floats per position vs 3417. Score everything, then pick columns.
        s_neg = (h @ W.T).gather(1, neg)
    else:
        s_neg = torch.einsum("nd,nkd->nk", h, W[neg])
    hit = neg == pos.unsqueeze(1)
    neg_term = F.logsigmoid(-s_neg).masked_fill(hit, 0.0).sum(-1)
    return -(beta * F.logsigmoid(s_pos) + neg_term).mean()


def ce_loss(h, pos, W):
    logits = h @ W[1:].T                      # drop padding row
    return F.cross_entropy(logits.float(), pos - 1)


def ssm_loss(h, pos, W, neg, log_q_neg, log_q_pos=None, correction="none", alpha=1.0, logq_on_positive=True):
    """neg: (m,) shared negatives; log_q_neg: (m,); log_q_pos: (N,)."""
    s_pos = (h * W[pos]).sum(-1).float()                      # (N,)
    s_neg = (h @ W[neg].T).float()                            # (N, m)
    hit = neg.unsqueeze(0) == pos.unsqueeze(1)                # accidental hits
    if correction != "none":
        s_neg = s_neg - alpha * log_q_neg.unsqueeze(0)
    s_neg = s_neg.masked_fill(hit, float("-inf"))

    if correction in ("none", "logq"):
        if correction == "logq" and logq_on_positive:
            s_pos_c = s_pos - alpha * log_q_pos
        else:
            s_pos_c = s_pos
        logits = torch.cat([s_pos_c.unsqueeze(1), s_neg], dim=1)
        return -(s_pos_c - torch.logsumexp(logits, dim=1)).mean()

    if correction == "corrected":
        m_eff = (~hit).sum(1).clamp_min(1).float()
        lse = torch.logsumexp(s_neg, dim=1)                   # log sum_j exp(s_j - alpha log q_j)
        log_S = lse - torch.log(m_eff)                        # IS estimate of log sum_{d != p} exp(s_d)
        w = torch.sigmoid(log_S - s_pos).detach()             # 1 - P_hat(p | u)
        return (w * (lse - s_pos)).mean()

    raise ValueError(correction)


class LossComputer:
    """Glues config, sampler and loss together. Call with hidden states and padded targets."""

    def __init__(self, cfg, sampler, n_items):
        self.L, self.sampler, self.n_items = cfg.loss, sampler, n_items
        if self.L.name == "gbce":
            self.beta = gbce_beta(self.L.num_neg, n_items, self.L.gbce_t)
        else:
            self.beta = 1.0

    def __call__(self, H, targets, W):
        mask = targets > 0
        h, pos = H[mask], targets[mask]
        match self.L.name:
            case "bce" | "gbce":
                neg = self.sampler.per_position(h.shape[0], h.device)
                return bce_loss(h, pos, W, neg, beta=self.beta)
            case "ce":
                return ce_loss(h, pos, W)
            case "ssm":
                neg = self.sampler.shared(pos, h.device)
                return ssm_loss(h, pos, W, neg, self.sampler.log_q(neg), self.sampler.log_q(pos),
                                self.L.correction, self.L.alpha, self.L.logq_on_positive)
            case name:
                raise ValueError(name)
