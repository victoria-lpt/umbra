"""Prior over hidden-companion parameters and the conditioning context.

theta (inferred):   parameters the posterior is over.
context (observed): quantities known from data or catalogs (transiting period,
                    stellar mass). Sampled here so one network generalizes
                    across systems, then passed to the network as part of x.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from umbra.config import PriorConfig
from umbra.domain import FloatArray, PlanetarySystem, PlanetParams, StarParams

THETA_NAMES: tuple[str, ...] = (
    "log10_mass_c_earth",  # hidden companion mass
    "period_ratio",  # P_c / P_b
    "ecc_c",
    "omega_c",  # argument of pericentre [rad]
    "mean_anomaly_c",  # orbital phase at t=0 [rad]
    "log10_mass_b_earth",  # transiting planet mass (nuisance; rarely known without RVs)
)
CONTEXT_NAMES: tuple[str, ...] = ("period_b_days", "stellar_mass_msun")

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True, slots=True)
class PriorBounds:
    low: FloatArray
    high: FloatArray


class CompanionPrior:
    """Independent uniform priors, matching the bounds in PriorConfig."""

    def __init__(self, cfg: PriorConfig) -> None:
        self.cfg = cfg
        m_lo, m_hi = cfg.transiting_mass_earth
        self.theta_bounds = PriorBounds(
            low=np.array(
                [
                    cfg.log10_mass_earth[0],
                    cfg.period_ratio[0],
                    cfg.eccentricity[0],
                    0.0,
                    0.0,
                    np.log10(m_lo),
                ]
            ),
            high=np.array(
                [
                    cfg.log10_mass_earth[1],
                    cfg.period_ratio[1],
                    cfg.eccentricity[1],
                    TWO_PI,
                    TWO_PI,
                    np.log10(m_hi),
                ]
            ),
        )
        self.context_bounds = PriorBounds(
            low=np.array([cfg.transiting_period_days[0], cfg.stellar_mass_msun[0]]),
            high=np.array([cfg.transiting_period_days[1], cfg.stellar_mass_msun[1]]),
        )

    def sample(self, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
        theta = rng.uniform(self.theta_bounds.low, self.theta_bounds.high)
        context = rng.uniform(self.context_bounds.low, self.context_bounds.high)
        return theta, context


def to_system(theta: FloatArray, context: FloatArray) -> PlanetarySystem:
    """Map (theta, context) vectors to a physical two-planet system."""
    log_mc, p_ratio, ecc_c, omega_c, mean_c, log_mb = theta
    period_b, m_star = context
    transiting = PlanetParams(mass_earth=float(10**log_mb), period_days=float(period_b))
    companion = PlanetParams(
        mass_earth=float(10**log_mc),
        period_days=float(period_b * p_ratio),
        eccentricity=float(ecc_c),
        omega=float(omega_c),
        mean_anomaly=float(mean_c),
    )
    return PlanetarySystem(
        star=StarParams(mass_msun=float(m_star)), planets=(transiting, companion)
    )
