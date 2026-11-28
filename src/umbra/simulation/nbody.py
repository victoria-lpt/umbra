"""N-body transit-time simulators.

`TransitTimeSimulator` is the interface; `ReboundSimulator` is the reference
implementation. A faster backend (e.g. TTVFast) can be added behind the same
interface without touching the inference code.
"""

from __future__ import annotations

from typing import Protocol

import astropy.units as u
import numpy as np
import rebound

from umbra.domain import FloatArray, PlanetarySystem

EARTH_TO_SUN: float = float((1 * u.M_earth).to(u.M_sun).value)


class UnstableSystemError(RuntimeError):
    """Raised when a simulated system is dynamically unstable."""


class TransitTimeSimulator(Protocol):
    def transit_times(self, system: PlanetarySystem, span_days: float) -> FloatArray:
        """Mid-transit times (days from t=0) of planets[0] over [0, span_days]."""
        ...


def is_hill_stable(system: PlanetarySystem) -> bool:
    """Cheap pre-filter: Gladman (1993) two-planet Hill criterion.

    Uses apocentre/pericentre distances to be conservative for eccentric
    orbits. Not a guarantee of long-term stability; the integrator still checks.
    """
    star = system.star.mass_msun
    a = [((p.period_days / 365.25) ** 2 * star) ** (1 / 3) for p in system.planets]
    m = [p.mass_earth * EARTH_TO_SUN for p in system.planets]
    inner_apo = a[0] * (1 + system.planets[0].eccentricity)
    outer_peri = a[1] * (1 - system.planets[1].eccentricity)
    mutual_hill = ((m[0] + m[1]) / (3 * star)) ** (1 / 3) * (a[0] + a[1]) / 2
    return bool((outer_peri - inner_apo) > 2 * np.sqrt(3) * mutual_hill)


class ReboundSimulator:
    """Coplanar, edge-on system integrated with IAS15.

    The observer looks along +x. A transit is when planet 0, relative to the
    star, crosses y = 0 with x > 0. Each crossing is refined with Newton steps
    on y(t) to ~1e-7 day (~0.01 s), far below any real timing error.
    """

    def __init__(self, steps_per_orbit: int = 20, tol_days: float = 1e-7) -> None:
        self.steps_per_orbit = steps_per_orbit
        self.tol_days = tol_days

    def _build(self, system: PlanetarySystem) -> rebound.Simulation:
        sim = rebound.Simulation()
        sim.units = ("day", "AU", "Msun")
        sim.add(m=system.star.mass_msun)
        for p in system.planets:
            sim.add(
                m=p.mass_earth * EARTH_TO_SUN,
                P=p.period_days,
                e=p.eccentricity,
                omega=p.omega,
                M=p.mean_anomaly,
            )
        sim.move_to_com()
        return sim

    def transit_times(self, system: PlanetarySystem, span_days: float) -> FloatArray:
        if not is_hill_stable(system):
            raise UnstableSystemError("fails Hill stability criterion")

        sim = self._build(system)
        star, planet = sim.particles[0], sim.particles[1]
        dt = system.transiting.period_days / self.steps_per_orbit
        times: list[float] = []

        def rel_y() -> float:
            return float(planet.y - star.y)

        while sim.t < span_days:
            y_old = rel_y()
            sim.integrate(sim.t + dt)
            if y_old < 0.0 <= rel_y() and planet.x - star.x > 0.0:
                for _ in range(10):  # Newton refinement on y(t) = 0
                    step = -rel_y() / float(planet.vy - star.vy)
                    sim.integrate(sim.t + step)
                    if abs(step) < self.tol_days:
                        break
                if 0.0 <= sim.t <= span_days:
                    times.append(float(sim.t))
                sim.integrate(sim.t + dt / 2)  # move past this crossing

        expected = span_days / system.transiting.period_days
        if abs(len(times) - expected) > 0.05 * expected + 2:
            raise UnstableSystemError(
                f"found {len(times)} transits, expected ~{expected:.0f}; orbit likely unstable"
            )
        return np.asarray(times, dtype=np.float64)


class TTVFastSimulator:
    """TTVFast backend (Deck et al. 2014): ~25x faster than REBOUND here.

    Angle convention: TTVFast measures the argument of pericentre from a
    direction 90 deg away from ours (verified against REBOUND), so omega is
    shifted by +90 deg. Agreement with ReboundSimulator: ~0.3 min for
    moderate systems, ~6 min (0.7% of a 12-hour signal) for a Jupiter-mass
    companion near 2:1 resonance. Use one backend consistently per model.
    """

    def __init__(self, steps_per_orbit: int = 30) -> None:
        self.steps_per_orbit = steps_per_orbit

    def transit_times(self, system: PlanetarySystem, span_days: float) -> FloatArray:
        import ttvfast  # deferred: optional dependency ([fast] extra)
        from ttvfast import models

        if not is_hill_stable(system):
            raise UnstableSystemError("fails Hill stability criterion")
        planets = [
            models.Planet(
                mass=p.mass_earth * EARTH_TO_SUN,
                period=p.period_days,
                eccentricity=p.eccentricity,
                inclination=90.0,
                longnode=0.0,
                argument=(np.degrees(p.omega) + 90.0) % 360.0,
                mean_anomaly=np.degrees(p.mean_anomaly) % 360.0,
            )
            for p in system.planets
        ]
        dt = system.transiting.period_days / self.steps_per_orbit
        result = ttvfast.ttvfast(planets, system.star.mass_msun, 0.0, dt, span_days)
        planet_idx, _, times, _, _ = (np.asarray(a) for a in result["positions"])
        out: FloatArray = np.sort(times[(planet_idx == 0) & (times > -1.0)].astype(np.float64))
        expected = span_days / system.transiting.period_days
        if abs(len(out) - expected) > 0.05 * expected + 2:
            raise UnstableSystemError(f"found {len(out)} transits, expected ~{expected:.0f}")
        return out


def make_simulator(backend: str) -> TransitTimeSimulator:
    if backend == "rebound":
        return ReboundSimulator()
    if backend == "ttvfast":
        return TTVFastSimulator()
    raise ValueError(f"unknown simulator backend '{backend}'")
