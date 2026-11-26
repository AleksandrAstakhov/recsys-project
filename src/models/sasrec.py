"""SASRec (Kang & McAuley, 2018) with pre-LN blocks and tied input/output item embeddings."""
import math

import torch
import torch.nn as nn


class SASRec(nn.Module):
    def __init__(self, n_items, max_len, hidden=64, blocks=2, heads=1, dropout=0.2):
        super().__init__()
        self.n_items, self.max_len, self.hidden, self.heads = n_items, max_len, hidden, heads
        self.item_emb = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=blocks, enable_nested_tensor=False)
        self.final_ln = nn.LayerNorm(hidden)
        causal = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", causal, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.item_emb.weight, std=1.0 / math.sqrt(self.hidden))
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def _attn_mask(self, x):
        """(B*heads, L, L) bool mask, True = blocked. Causal + padded keys.
        The diagonal is always allowed so that rows of padded queries are never fully masked (avoids NaN)."""
        B, L = x.shape
        pad = x == 0
        m = self.causal[:L, :L].unsqueeze(0) | pad.unsqueeze(1)
        eye = torch.eye(L, dtype=torch.bool, device=x.device).unsqueeze(0)
        m = m & ~eye
        return m.repeat_interleave(self.heads, dim=0)

    def forward(self, x):
        """x: (B, L) item ids, left-padded with 0. Returns hidden states (B, L, d)."""
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.item_emb(x) * math.sqrt(self.hidden) + self.pos_emb(pos)
        h = self.drop(h) * (x != 0).unsqueeze(-1)
        h = self.encoder(h, mask=self._attn_mask(x))
        return self.final_ln(h)

    @property
    def item_weights(self):
        return self.item_emb.weight  # (n_items+1, d), row 0 = padding

    def last_hidden(self, x):
        return self.forward(x)[:, -1, :]
