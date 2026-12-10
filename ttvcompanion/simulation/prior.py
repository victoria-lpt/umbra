"""Prior over hidden-companion parameters and the conditioning context.

theta (inferred):   parameters the posterior is over. The core six are always
                    present; the transiting planet's eccentricity and
                    pericentre are added as nuisance parameters when
                    `prior.transiting_eccentricity` is set.
context (observed): quantities known from data or catalogs (transiting period,
                    stellar mass). Sampled here so one network generalizes
                    across systems, then passed to the network as part of x.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ttvcompanion.config import PriorConfig
from ttvcompanion.domain import FloatArray, PlanetarySystem, PlanetParams, StarParams

CORE_THETA_NAMES: tuple[str, ...] = (
    "log10_mass_c_earth",  # hidden companion mass
    "period_ratio",  # P_c / P_b
    "ecc_c",
    "omega_c",  # argument of pericentre [rad]
    "mean_anomaly_c",  # orbital phase at t=0 [rad]
    "log10_mass_b_earth",  # transiting planet mass (nuisance; rarely known without RVs)
)
ECC_B_NAMES: tuple[str, ...] = ("ecc_b", "omega_b")  # optional nuisance pair
# Optional second companion d (exterior to c), for exact-likelihood fits.
D_NAMES: tuple[str, ...] = (
    "log10_mass_d_earth",
    "period_ratio_d",  # P_d / P_b
    "ecc_d",
    "omega_d",
    "mean_anomaly_d",
)
# Derived (not sampled): osculating period of the transiting planet relative to
# its mean period measured from transit times. Inferred so that posterior draws
# can be re-simulated exactly; real data only reveal the mean period.
DERIVED_NAMES: tuple[str, ...] = ("period_b_offset",)
DERIVED_BOUNDS: dict[str, tuple[float, float]] = {"period_b_offset": (-0.03, 0.03)}
# Viewing geometry (design docs/design/tdv.md §3-4): mean impact parameters of
# the transiting planet and of the companion. They change only the transit
# durations, never the dynamics, so they are removed by name before the
# simulator input is built (`system_from_posterior`), never by position.
GEOMETRY_NAMES: tuple[str, ...] = ("impact_b", "impact_b_c")
GEOMETRY_BOUNDS: dict[str, tuple[float, float]] = {"impact_b": (0.0, 1.0), "impact_b_c": (0.0, 1.0)}
THETA_NAMES = CORE_THETA_NAMES  # backwards-compatible default (circular transiting planet)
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
        low = [
            cfg.log10_mass_earth[0],
            cfg.period_ratio[0],
            cfg.eccentricity[0],
            0.0,
            0.0,
            np.log10(m_lo),
        ]
        high = [
            cfg.log10_mass_earth[1],
            cfg.period_ratio[1],
            cfg.eccentricity[1],
            TWO_PI,
            TWO_PI,
            np.log10(m_hi),
        ]
        self.names: tuple[str, ...] = CORE_THETA_NAMES
        if cfg.transiting_eccentricity is not None:
            low += [cfg.transiting_eccentricity[0], 0.0]
            high += [cfg.transiting_eccentricity[1], TWO_PI]
            self.names = CORE_THETA_NAMES + ECC_B_NAMES
        if cfg.third_planet is not None:
            d = cfg.third_planet
            low += [d.log10_mass_earth[0], d.period_ratio[0], d.eccentricity[0], 0.0, 0.0]
            high += [d.log10_mass_earth[1], d.period_ratio[1], d.eccentricity[1], TWO_PI, TWO_PI]
            self.names = self.names + D_NAMES
        self.sampled_names = self.names
        self.derived_bounds = DERIVED_BOUNDS
        # Full parameter vector the network learns = sampled + derived.
        self.names = self.sampled_names + DERIVED_NAMES
        self.sampled_bounds = PriorBounds(low=np.array(low), high=np.array(high))
        self.theta_bounds = PriorBounds(
            low=np.array(low + [DERIVED_BOUNDS[n][0] for n in DERIVED_NAMES]),
            high=np.array(high + [DERIVED_BOUNDS[n][1] for n in DERIVED_NAMES]),
        )
        self.context_bounds = PriorBounds(
            low=np.array([cfg.transiting_period_days[0], cfg.stellar_mass_msun[0]]),
            high=np.array([cfg.transiting_period_days[1], cfg.stellar_mass_msun[1]]),
        )

    def sample(self, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
        """Sampled parameters only (derived ones are computed after simulation)."""
        theta = rng.uniform(self.sampled_bounds.low, self.sampled_bounds.high)
        context = rng.uniform(self.context_bounds.low, self.context_bounds.high)
        return theta, context


def mean_anomaly_at_transit(ecc: float, omega: float) -> float:
    """Mean anomaly at mid-transit for an observer along +x (true longitude 0).

    Transit happens at true anomaly f = -omega. For a circular orbit this is
    simply -omega; for eccentric orbits convert via the eccentric anomaly.
    """
    f = -omega
    e_anom = 2.0 * np.arctan2(np.sqrt(1 - ecc) * np.sin(f / 2), np.sqrt(1 + ecc) * np.cos(f / 2))
    return float((e_anom - ecc * np.sin(e_anom)) % TWO_PI)


def to_system(theta: FloatArray, context: FloatArray, phase_b: float = 0.0) -> PlanetarySystem:
    """Map *sampled* (theta, context) to a physical two- or three-planet system.

    context[0] is the osculating period used by the N-body code. phase_b is
    the transiting planet's mean anomaly elapsed since mid-transit at t=0
    (0 = transiting at t=0), for any eccentricity. theta may carry the optional
    (ecc_b, omega_b) pair and, last, the optional D_NAMES block for a second
    companion d (planets[2]). The layout follows from the length: 6 core,
    8 with (ecc_b, omega_b), 11 or 13 with d.
    """
    n = len(theta)
    if n not in (6, 8, 11, 13):
        raise ValueError(f"theta has {n} sampled parameters; expected 6, 8, 11 or 13")
    log_mc, p_ratio, ecc_c, omega_c, mean_c, log_mb = theta[:6]
    has_ecc_b = n in (8, 13)
    ecc_b, omega_b = (float(theta[6]), float(theta[7])) if has_ecc_b else (0.0, 0.0)
    period_b, m_star = context
    transiting = PlanetParams(
        mass_earth=float(10**log_mb),
        period_days=float(period_b),
        eccentricity=ecc_b,
        omega=omega_b,
        mean_anomaly=float((mean_anomaly_at_transit(ecc_b, omega_b) + phase_b) % TWO_PI),
    )
    companion = PlanetParams(
        mass_earth=float(10**log_mc),
        period_days=float(period_b * p_ratio),
        eccentricity=float(ecc_c),
        omega=float(omega_c),
        mean_anomaly=float(mean_c),
    )
    planets: tuple[PlanetParams, ...] = (transiting, companion)
    if n in (11, 13):
        log_md, p_ratio_d, ecc_d, omega_d, mean_d = theta[-5:]
        planets += (
            PlanetParams(
                mass_earth=float(10**log_md),
                period_days=float(period_b * p_ratio_d),
                eccentricity=float(ecc_d),
                omega=float(omega_d),
                mean_anomaly=float(mean_d),
            ),
        )
    return PlanetarySystem(star=StarParams(mass_msun=float(m_star)), planets=planets)


def system_from_posterior(
    theta_full: FloatArray,
    names: tuple[str, ...],
    period_b_mean: float,
    stellar_mass: float,
    phase_b: float,
) -> PlanetarySystem:
    """Rebuild the simulator input from one posterior draw (incl. derived params).

    Derived and geometry parameters (`DERIVED_NAMES`, `GEOMETRY_NAMES`) are
    dropped by name; `to_system` dispatches on the length of what is left.
    """
    idx = {n: i for i, n in enumerate(names)}
    skip = DERIVED_NAMES + GEOMETRY_NAMES
    sampled = np.array([theta_full[i] for n, i in idx.items() if n not in skip])
    # Models trained before the offset existed: assume osculating == mean period.
    offset = float(theta_full[idx["period_b_offset"]]) if "period_b_offset" in idx else 0.0
    p_osc = period_b_mean * (1.0 + offset)
    return to_system(sampled, np.array([p_osc, stellar_mass]), phase_b=phase_b)
