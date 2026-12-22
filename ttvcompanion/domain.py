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

    @property
    def label(self) -> str:
        """Name as written in text."""
        return "TESS" if self is Mission.TESS else self.value.capitalize()


def _check_durations(tdv: FloatArray | None, sigma_tdv: FloatArray | None, n: int) -> None:
    """Both or neither; one value per transit; positive errors where measured."""
    if (tdv is None) != (sigma_tdv is None):
        raise ValueError("tdv and sigma_tdv must be given together")
    if tdv is None or sigma_tdv is None:
        return
    if not (len(tdv) == len(sigma_tdv) == n):
        raise ValueError("tdv and sigma_tdv must match the number of transits")
    measured = np.isfinite(tdv)
    if np.any(np.isfinite(sigma_tdv) != measured):
        raise ValueError("sigma_tdv must be finite exactly where tdv is")
    if np.any(sigma_tdv[measured] <= 0):
        raise ValueError("duration uncertainties must be positive")


@dataclass(frozen=True, slots=True)
class TransitTimes:
    """Measured mid-transit times of one planet.

    Attributes:
        epochs: Integer transit numbers relative to a reference transit.
        times_bjd: Mid-transit times in BJD_TDB (days).
        sigma_days: 1-sigma timing uncertainty per transit (days).
        missions: Which instrument observed each transit.
        tdv: Optional transit duration variation per transit: the fractional
            change of the duration relative to the planet's transit template
            (Holczer et al. 2016 definition). NaN where not measured.
        sigma_tdv: 1-sigma error of `tdv`; NaN where `tdv` is NaN.
    """

    epochs: NDArray[np.int64]
    times_bjd: FloatArray
    sigma_days: FloatArray
    missions: tuple[Mission, ...] = field(default=())
    tdv: FloatArray | None = None
    sigma_tdv: FloatArray | None = None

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
        _check_durations(self.tdv, self.sigma_tdv, n)

    @property
    def has_durations(self) -> bool:
        return self.tdv is not None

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
    tdv: FloatArray | None = None  # copied from TransitTimes
    sigma_tdv: FloatArray | None = None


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
