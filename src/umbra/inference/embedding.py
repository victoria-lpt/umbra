"""Embedding network: compresses padded timing data into a summary vector.

Masked DeepSets: each observed transit is embedded independently, then
pooled with masked mean + max. This makes the summary invariant to padding,
to the number of transits and to gaps, which is exactly the structure of
Kepler + TESS timing data. The context (period, stellar mass) joins after pooling.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from umbra.simulation.features import N_CHANNELS, N_CONTEXT


class TimingEmbedding(nn.Module):
    def __init__(self, max_transits: int, hidden: int = 128, out_dim: int = 64) -> None:
        super().__init__()
        self.max_transits = max_transits
        self.phi = nn.Sequential(
            nn.Linear(N_CHANNELS - 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden + N_CONTEXT, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        b = x.shape[0]
        n_block = self.max_transits * N_CHANNELS
        rows = x[:, :n_block].reshape(b, self.max_transits, N_CHANNELS)
        context = x[:, n_block:]
        feats, mask = rows[..., :-1], rows[..., -1:]

        h = self.phi(feats) * mask
        count = mask.sum(dim=1).clamp(min=1.0)
        mean = h.sum(dim=1) / count
        neg_inf = torch.finfo(h.dtype).min
        maxed = h.masked_fill(mask == 0, neg_inf).amax(dim=1)
        out: Tensor = self.rho(torch.cat([mean, maxed, context], dim=-1))
        return out
