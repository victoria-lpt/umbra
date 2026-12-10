"""Encode timing data for the network.

Storage is *ragged*: each system keeps only its real transits, as rows of
N_ROW_CHANNELS float32 values, plus a small context vector. Padding to a
fixed width happens per training batch (`pad_batch`), so RAM scales with the
number of transits actually observed, not with the worst case.

Dense layout produced by `pad_batch` (what the embedding network reads),
length = width * N_CHANNELS + N_CONTEXT:

    per-transit block, zero-padded to `width` rows, flattened row-major:
        [time_frac, asinh(O-C minutes), log(sigma minutes), mask]
    context:
        [log(period_b_days), stellar_mass_msun]
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ttvcompanion.domain import FloatArray, TimingResiduals

N_ROW_CHANNELS = 3  # stored per transit
N_CHANNELS = N_ROW_CHANNELS + 1  # + mask, added when padding
N_CONTEXT = 2
MINUTES_PER_DAY = 1440.0

F32Array = NDArray[np.float32]


def feature_dim(width: int) -> int:
    return width * N_CHANNELS + N_CONTEXT


def encode_rows(residuals: TimingResiduals, *, t_ref: float, span_days: float) -> F32Array:
    """Per-transit features, shape (n_transits, N_ROW_CHANNELS), float32."""
    rows = np.empty((len(residuals.epochs), N_ROW_CHANNELS), dtype=np.float32)
    rows[:, 0] = (residuals.times_bjd - t_ref) / span_days
    rows[:, 1] = np.arcsinh(residuals.oc_days * MINUTES_PER_DAY)
    rows[:, 2] = np.log(residuals.sigma_days * MINUTES_PER_DAY)
    return rows


def encode_context(context: FloatArray) -> F32Array:
    """Context features: [log(period_b_days), stellar_mass_msun], float32."""
    return np.array([np.log(context[0]), context[1]], dtype=np.float32)


def pad_batch(rows: Sequence[F32Array], contexts: F32Array, width: int) -> F32Array:
    """Build the dense (batch, feature_dim(width)) array the network expects."""
    batch = np.zeros((len(rows), width, N_CHANNELS), dtype=np.float32)
    for i, r in enumerate(rows):
        if len(r) > width:
            raise ValueError(f"{len(r)} transits exceeds width={width}; raise max_transits")
        batch[i, : len(r), :N_ROW_CHANNELS] = r
        batch[i, : len(r), N_ROW_CHANNELS] = 1.0
    return np.concatenate([batch.reshape(len(rows), -1), contexts], axis=1)


def decode_block(x: FloatArray | F32Array, width: int) -> tuple[FloatArray, FloatArray]:
    """Split one dense vector back into (rows block, context). For tests/diagnostics."""
    block = np.asarray(x[: width * N_CHANNELS], dtype=np.float64).reshape(width, N_CHANNELS)
    return block, np.asarray(x[width * N_CHANNELS :], dtype=np.float64)
