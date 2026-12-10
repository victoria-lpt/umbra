"""MCMC sampling coordinates and sampler (no simulator, no torch)."""

import numpy as np
import pytest

from ttvcompanion.inference.mcmc import LogPosterior, SamplingSpace, run_mcmc
from ttvcompanion.simulation.prior import PriorBounds

NAMES = (
    "log10_mass_c_earth",
    "period_ratio",
    "ecc_c",
    "omega_c",
    "mean_anomaly_c",
    "log10_mass_b_earth",
    "ecc_b",
    "omega_b",
    "period_b_offset",
)
BOUNDS = PriorBounds(
    low=np.array([-0.5, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.03]),
    high=np.array([3.0, 3.5, 0.3, 2 * np.pi, 2 * np.pi, 1.7, 0.2, 2 * np.pi, 0.03]),
)
THETA = np.array([2.33, 2.04, 0.058, 4.70, 5.55, 1.06, 0.056, 1.56, -0.0032])


def test_round_trip_and_fixed_offset() -> None:
    space = SamplingSpace(NAMES, BOUNDS, THETA)
    assert space.ndim == 8
    z = space.to_free(THETA)
    assert space.in_prior(z)
    np.testing.assert_allclose(space.to_theta(z), THETA, atol=1e-12)
    z[0] += 0.1
    assert space.to_theta(z)[-1] == THETA[-1]  # period_b_offset never moves


def test_prior_support() -> None:
    space = SamplingSpace(NAMES, BOUNDS, THETA)
    z = space.to_free(THETA)
    too_eccentric = z.copy()
    too_eccentric[3] = 0.6  # sqrt(e) cos w with sqrt(e_max) ~ 0.55
    assert not space.in_prior(too_eccentric)
    too_heavy = z.copy()
    too_heavy[0] = 3.5
    assert not space.in_prior(too_heavy)
    assert LogPosterior(_Gaussian(THETA, 0.01), space)(too_heavy) == -np.inf


class _Gaussian:
    """chi2 of an independent Gaussian around `mu` in log mass and period ratio."""

    names = NAMES

    def __init__(self, mu: np.ndarray, sigma: float) -> None:
        self.mu, self.sigma = mu, sigma

    def chi2(self, theta: np.ndarray) -> float:
        return float(np.sum(((theta[:2] - self.mu[:2]) / self.sigma) ** 2))


def test_sampler_recovers_a_known_posterior() -> None:
    model = _Gaussian(THETA, 0.02)
    res = run_mcmc(model, THETA, BOUNDS, n_walkers=24, n_steps=1500, seed=1)
    assert 0.1 < res.acceptance < 0.9
    for j in range(2):
        assert np.median(res.theta[:, j]) == pytest.approx(THETA[j], abs=0.01)
        assert np.std(res.theta[:, j]) == pytest.approx(0.02, rel=0.25)
    # Unconstrained eccentricity spreads over its uniform prior: mean e_max / 2.
    assert np.mean(res.theta[:, 2]) == pytest.approx(0.15, abs=0.03)
    assert set(res.summary()) == set(NAMES)


def test_start_outside_prior_is_rejected() -> None:
    bad = THETA.copy()
    bad[0] = 5.0
    with pytest.raises(ValueError):
        run_mcmc(_Gaussian(THETA, 0.02), bad, BOUNDS, n_walkers=16, n_steps=10)
