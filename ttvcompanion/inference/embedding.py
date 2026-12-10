"""Embedding networks: compress padded timing data into a summary vector.

All three read the dense layout of `pad_batch` (rows of
[time_frac, asinh(O-C), log(sigma), mask], zero-padded, then the context) and
are exactly invariant to the padding width. The context (period, stellar mass)
joins after pooling.

- `TimingEmbedding` (``deepsets``): each transit is embedded on its own, then
  pooled with masked mean + max. Invariant to row order: it sees the transits
  as an unordered set of (time, O-C) points.
- `ConvEmbedding` (``conv``): dilated 1D convolutions along the time-ordered
  transits, so each position sees its neighbours (slopes, curvature, the local
  shape of the TTV curve) before pooling. Receptive field ~125 transits.
- `TransformerEmbedding` (``transformer``): self-attention lets every transit
  compare itself with every other; times enter through sinusoidal features of
  `time_frac`, then a learned query pools the sequence (attention pooling).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ttvcompanion.config import EmbeddingKind
from ttvcompanion.simulation.features import N_CHANNELS, N_CONTEXT


def _split(x: Tensor, max_transits: int) -> tuple[Tensor, Tensor, Tensor]:
    """Dense batch -> (features (b, n, 3), mask (b, n, 1), context (b, 2))."""
    b = x.shape[0]
    n_block = max_transits * N_CHANNELS
    rows = x[:, :n_block].reshape(b, max_transits, N_CHANNELS)
    return rows[..., :-1], rows[..., -1:], x[:, n_block:]


def _mean_max(h: Tensor, mask: Tensor) -> Tensor:
    """Masked mean and max over the transit axis (dim 1) of h (b, n, d)."""
    h = h * mask
    mean = h.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    maxed = h.masked_fill(mask == 0, torch.finfo(h.dtype).min).amax(dim=1)
    return torch.cat([mean, maxed], dim=-1)


class TimingEmbedding(nn.Module):
    """Masked DeepSets (the original embedding)."""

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
        feats, mask, context = _split(x, self.max_transits)
        pooled = _mean_max(self.phi(feats), mask)
        out: Tensor = self.rho(torch.cat([pooled, context], dim=-1))
        return out


class ConvEmbedding(nn.Module):
    """Residual dilated 1D convolutions over time-ordered transits.

    Padded positions are re-zeroed after every layer, so a real transit near
    the end of the sequence sees the same zeros whether they come from padding
    or from the convolution's own zero padding: the output does not depend on
    the padding width.
    """

    def __init__(
        self,
        max_transits: int,
        hidden: int = 64,
        out_dim: int = 64,
        kernel: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
    ) -> None:
        super().__init__()
        self.max_transits = max_transits
        self.inp = nn.Conv1d(N_CHANNELS, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            nn.Conv1d(hidden, hidden, kernel, dilation=d, padding=d * (kernel - 1) // 2)
            for d in dilations
        )
        self.act = nn.GELU()
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden + N_CONTEXT, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        feats, mask, context = _split(x, self.max_transits)
        m = mask.transpose(1, 2)  # (b, 1, n)
        # The mask is an input channel too, so the network can see gaps/edges.
        h = self.inp(torch.cat([feats, mask], dim=-1).transpose(1, 2)) * m
        for conv in self.blocks:
            h = (h + self.act(conv(h))) * m
        pooled = _mean_max(h.transpose(1, 2), mask)
        out: Tensor = self.rho(torch.cat([pooled, context], dim=-1))
        return out


class TransformerEmbedding(nn.Module):
    """Masked transformer encoder over transits with attention pooling.

    Each transit is a token: its (O-C, sigma) plus sinusoidal features of its
    time, so attention can relate transits by their separation in time
    (e.g. one TTV super-period apart). Being built on times rather than on
    row indices, it is invariant to row order, like a set of time-stamped
    points, but unlike DeepSets it models interactions between transits.
    """

    freqs: Tensor

    def __init__(
        self,
        max_transits: int,
        d_model: int = 64,
        out_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        n_freqs: int = 16,
        max_freq: float = 128.0,
    ) -> None:
        super().__init__()
        self.max_transits = max_transits
        # Angular frequencies 2*pi*k, k = 1 .. max_freq (geometric): from the
        # whole baseline (time_frac spans ~1) down to about one transit spacing.
        # Fixed, not tied to max_transits, so weights transfer between widths.
        k = torch.logspace(0, math.log10(max_freq), n_freqs)
        self.register_buffer("freqs", 2 * math.pi * k, persistent=False)
        self.inp = nn.Linear(N_CHANNELS - 1 + 2 * n_freqs, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.query = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.rho = nn.Sequential(
            nn.Linear(2 * d_model + N_CONTEXT, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        feats, mask, context = _split(x, self.max_transits)
        phase = feats[..., :1] * self.freqs  # (b, n, n_freqs)
        tokens = torch.cat([feats, torch.sin(phase), torch.cos(phase)], dim=-1)
        pad = mask[..., 0] == 0  # True where padded
        h = self.norm(self.encoder(self.inp(tokens), src_key_padding_mask=pad))
        scores = (h @ self.query) / math.sqrt(h.shape[-1])
        weights = torch.softmax(scores.masked_fill(pad, float("-inf")), dim=1)
        attended = (weights.unsqueeze(-1) * h).sum(dim=1)
        mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        out: Tensor = self.rho(torch.cat([attended, mean, context], dim=-1))
        return out


def make_embedding(kind: EmbeddingKind, max_transits: int, out_dim: int) -> nn.Module:
    """Build the embedding selected by `training.embedding`."""
    if kind == "deepsets":
        return TimingEmbedding(max_transits=max_transits, out_dim=out_dim)
    if kind == "conv":
        return ConvEmbedding(max_transits=max_transits, out_dim=out_dim)
    if kind == "transformer":
        return TransformerEmbedding(max_transits=max_transits, out_dim=out_dim)
    raise ValueError(f"unknown embedding {kind!r}")
