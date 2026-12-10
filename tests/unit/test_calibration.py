"""Calibration tests on a toy problem with a known exact posterior.

Model: theta ~ N(0, 1), x ~ N(theta, s^2). Exact posterior is Gaussian with
mean x / (1 + s^2) and variance s^2 / (1 + s^2).
"""

import numpy as np

from ttvcompanion.validation.calibration import (
    central_interval_coverage,
    rank_uniformity_pvalues,
    sbc_ranks,
)

S = 0.5
POST_VAR = S**2 / (1 + S**2)


def _toy(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    theta = rng.normal(size=(n, 1))
    return theta, theta + rng.normal(scale=S, size=(n, 1))


def _sampler(rng: np.random.Generator, width_factor: float):
    def sample(x: np.ndarray, n: int) -> np.ndarray:
        mean = x / (1 + S**2)
        return rng.normal(mean, width_factor * np.sqrt(POST_VAR), size=(n, 1))

    return sample


def test_exact_posterior_is_calibrated() -> None:
    rng = np.random.default_rng(0)
    theta, x = _toy(rng, 500)
    ranks = sbc_ranks(theta, x, _sampler(rng, 1.0), n_samples=200)
    assert rank_uniformity_pvalues(ranks, 200)[0] > 0.01
    cov = central_interval_coverage(ranks, 200, np.array([0.68, 0.95]))
    np.testing.assert_allclose(cov[:, 0], [0.68, 0.95], atol=0.05)


def test_overconfident_posterior_is_flagged() -> None:
    rng = np.random.default_rng(0)
    theta, x = _toy(rng, 500)
    ranks = sbc_ranks(theta, x, _sampler(rng, 0.4), n_samples=200)
    assert rank_uniformity_pvalues(ranks, 200)[0] < 1e-3
    cov = central_interval_coverage(ranks, 200, np.array([0.68]))
    assert cov[0, 0] < 0.5
