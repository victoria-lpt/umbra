"""Is the posterior honest? Simulation-based calibration (SBC) and coverage.

If the network is calibrated, the rank of the true parameter among posterior
samples is uniform, and a nominal 68% credible interval contains the truth
68% of the time. Overconfident networks fail both checks; that failure is the
main thing that separates a trustworthy SBI result from a pretty plot.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from ttvcompanion.domain import FloatArray

Sampler = Callable[[NDArray[Any], int], FloatArray]


def sbc_ranks(
    theta_true: FloatArray, x: NDArray[Any], sampler: Sampler, n_samples: int
) -> NDArray[np.int64]:
    """Rank of each true parameter among n_samples posterior draws.

    Returns an array of shape (n_test, n_params) with values in [0, n_samples].
    """
    ranks = np.empty(theta_true.shape, dtype=np.int64)
    for i in range(len(theta_true)):
        samples = sampler(x[i], n_samples)
        ranks[i] = np.sum(samples < theta_true[i], axis=0)
    return ranks


def rank_uniformity_pvalues(ranks: NDArray[np.int64], n_samples: int) -> FloatArray:
    """KS test p-value per parameter for rank uniformity (low p = miscalibrated)."""
    u = (ranks + 0.5) / (n_samples + 1)
    return np.array([stats.kstest(u[:, j], "uniform").pvalue for j in range(u.shape[1])])


def central_interval_coverage(
    ranks: NDArray[np.int64], n_samples: int, levels: FloatArray
) -> FloatArray:
    """Empirical coverage of central credible intervals at each nominal level.

    Returns shape (len(levels), n_params). Calibrated => coverage ~= levels.
    """
    q = ranks / n_samples
    out = np.empty((len(levels), ranks.shape[1]))
    for k, level in enumerate(levels):
        lo, hi = 0.5 - level / 2, 0.5 + level / 2
        out[k] = np.mean((q >= lo) & (q <= hi), axis=0)
    return out
