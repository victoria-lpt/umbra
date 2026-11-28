"""Core domain types. Pure data: no I/O, no ML framework imports.

Everything downstream (simulation, inference, catalog) speaks in these types,
so physics code and ML code can evolve independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class Mission(StrEnum):
    KEPLER = "kepler"
    TESS = "tess"


@dataclass(frozen=True, slots=True)
class TransitTimes:
    """Measured mid-transit times of one planet.

    Attributes:
        epochs: Integer transit numbers relative to a reference transit.
        times_bjd: Mid-transit times in BJD_TDB (days).
        sigma_days: 1-sigma timing uncertainty per transit (days).
        missions: Which instrument observed each transit.
    """

    epochs: NDArray[np.int64]
    times_bjd: FloatArray
    sigma_days: FloatArray
    missions: tuple[Mission, ...] = field(default=())

    def __post_init__(self) -> None:
        n = len(self.epochs)
        if not (len(self.times_bjd) == len(self.sigma_days) == n):
            raise ValueError("epochs, times_bjd and sigma_days must have equal length")
        if self.missions and len(self.missions) != n:
            raise ValueError("missions must be empty or match the number of transits")
        if n and np.any(self.sigma_days <= 0):
            raise ValueError("timing uncertainties must be positive")
        if n > 1 and np.any(np.diff(self.epochs) <= 0):
            raise ValueError("epochs must be strictly increasing")

    def __len__(self) -> int:
        return len(self.epochs)


@dataclass(frozen=True, slots=True)
class LinearEphemeris:
    """T(n) = t0 + n * period, fitted by weighted least squares."""

    t0_bjd: float
    period_days: float
    t0_err: float
    period_err: float


@dataclass(frozen=True, slots=True)
class TimingResiduals:
    """Observed minus calculated (O - C) transit times: the TTV signal."""

    epochs: NDArray[np.int64]
    times_bjd: FloatArray
    oc_days: FloatArray
    sigma_days: FloatArray
    ephemeris: LinearEphemeris


@dataclass(frozen=True, slots=True)
class StarParams:
    mass_msun: float
    radius_rsun: float | None = None


@dataclass(frozen=True, slots=True)
class PlanetParams:
    """Orbital elements of one planet. Angles in radians, mass in Earth masses."""

    mass_earth: float
    period_days: float
    eccentricity: float = 0.0
    omega: float = 0.0
    mean_anomaly: float = 0.0

    def __post_init__(self) -> None:
        if self.mass_earth < 0 or self.period_days <= 0:
            raise ValueError("mass must be >= 0 and period > 0")
        if not 0.0 <= self.eccentricity < 1.0:
            raise ValueError("eccentricity must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class PlanetarySystem:
    """A star with planets. By convention planets[0] is the transiting one."""

    star: StarParams
    planets: tuple[PlanetParams, ...]

    @property
    def transiting(self) -> PlanetParams:
        return self.planets[0]
