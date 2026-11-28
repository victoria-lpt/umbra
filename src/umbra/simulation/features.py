"""Encode variable-length timing data as a fixed-size vector for the network.

Layout of x (length = max_transits * N_CHANNELS + N_CONTEXT):

    per-transit block, zero-padded to max_transits rows, flattened row-major:
        [time_frac, asinh(O-C minutes), log(sigma minutes), mask]
    context:
        [log(period_b_days), stellar_mass_msun]

The embedding network (umbra.inference.embedding) un-flattens this and pools
over the masked rows, so the result is invariant to padding and to gaps.
"""

from __future__ import annotations

import numpy as np

from umbra.domain import FloatArray, TimingResiduals

N_CHANNELS = 4
N_CONTEXT = 2
MINUTES_PER_DAY = 1440.0


def feature_dim(max_transits: int) -> int:
    return max_transits * N_CHANNELS + N_CONTEXT


def encode(
    residuals: TimingResiduals,
    context: FloatArray,
    *,
    t_ref: float,
    span_days: float,
    max_transits: int,
) -> FloatArray:
    n = len(residuals.epochs)
    if n > max_transits:
        raise ValueError(f"{n} transits exceeds max_transits={max_transits}; raise it in config")
    block = np.zeros((max_transits, N_CHANNELS))
    block[:n, 0] = (residuals.times_bjd - t_ref) / span_days
    block[:n, 1] = np.arcsinh(residuals.oc_days * MINUTES_PER_DAY)
    block[:n, 2] = np.log(residuals.sigma_days * MINUTES_PER_DAY)
    block[:n, 3] = 1.0
    ctx = np.array([np.log(context[0]), context[1]])
    return np.concatenate([block.ravel(), ctx])


def decode_block(x: FloatArray, max_transits: int) -> tuple[FloatArray, FloatArray]:
    """Inverse of the layout above (used by tests and diagnostics)."""
    block = x[: max_transits * N_CHANNELS].reshape(max_transits, N_CHANNELS)
    return block, x[max_transits * N_CHANNELS :]
