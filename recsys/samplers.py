"""Negative samplers and their proposal distributions q (needed for logQ correction).

All samplers return item ids in [1, n_items] (0 is padding) and expose log_q(items):
the log-probability that an item is drawn as a negative under the sampler's proposal.
"""
import torch


class NegativeSampler:
    """kind:
        uniform : q(j) = 1/n
        pop     : q(j) ~ count(j)^gamma
        inbatch : negatives are targets of other positions in the batch, i.e. q(j) ~ count(j) (unigram)
        mixed   : num_inbatch in-batch + num_neg uniform negatives (Yang et al., 2020);
                  q is the mixture of the two proposals weighted by their sample counts
    """

    def __init__(self, kind, n_items, counts, num_neg=0, num_inbatch=0, gamma=1.0, device="cpu"):
        self.kind, self.n, self.num_neg, self.num_inbatch = kind, n_items, num_neg, num_inbatch
        c = torch.as_tensor(counts[1:], dtype=torch.float64)
        uni = torch.full((n_items,), 1.0 / n_items, dtype=torch.float64)
        unigram = c / c.sum()
        match kind:
            case "uniform":
                q = uni
            case "pop":
                p = c.clamp_min(0) ** gamma
                q = p / p.sum()
            case "inbatch":
                q = unigram
            case "mixed":
                tot = num_neg + num_inbatch
                q = (num_inbatch * unigram + num_neg * uni) / tot
            case _:
                raise ValueError(kind)
        self.q = q.float().to(device)                     # indexed by item_id - 1
        self.pop_probs = (c ** gamma / (c ** gamma).sum()).float().to(device) if kind == "pop" else None
        # log q with a floor so that never-seen items do not produce -inf
        self.log_q_table = torch.cat([torch.zeros(1, device=device),
                                      torch.log(self.q.clamp_min(1e-12))])  # indexed by item_id

    def log_q(self, items):
        return self.log_q_table[items]

    # ---- drawing ----
    def _uniform(self, shape, device):
        return torch.randint(1, self.n + 1, shape, device=device)

    def _pop(self, shape, device):
        n = int(torch.tensor(shape).prod())
        return (torch.multinomial(self.pop_probs, n, replacement=True) + 1).view(shape).to(device)

    def per_position(self, n_pos, device):
        """(n_pos, num_neg) negatives, independent for each position (BCE / gBCE)."""
        shape = (n_pos, self.num_neg)
        if self.kind == "uniform":
            return self._uniform(shape, device)
        if self.kind == "pop":
            return self._pop(shape, device)
        raise ValueError(f"per-position sampling supports uniform|pop, got {self.kind}")

    def shared(self, batch_targets, device):
        """(m,) negatives shared by all positions in the batch (sampled softmax).
        batch_targets: 1D tensor of the valid target items in the current batch."""
        parts = []
        if self.kind in ("uniform", "mixed"):
            parts.append(self._uniform((self.num_neg,), device))
        if self.kind == "pop":
            parts.append(self._pop((self.num_neg,), device))
        if self.kind in ("inbatch", "mixed"):
            # drawing positions uniformly with replacement = drawing from the empirical unigram distribution
            idx = torch.randint(0, batch_targets.numel(), (self.num_inbatch,), device=device)
            parts.append(batch_targets[idx])
        return torch.cat(parts)
