"""N-body transit-time simulators.

`TransitTimeSimulator` is the interface; `ReboundSimulator` is the reference
implementation. A faster backend (e.g. TTVFast) can be added behind the same
interface without touching the inference code.
"""

from __future__ import annotations

import itertools
from typing import Protocol

import astropy.units as u
import numpy as np
import rebound

from umbra.domain import FloatArray, PlanetarySystem

EARTH_TO_SUN: float = float((1 * u.M_earth).to(u.M_sun).value)


class UnstableSystemError(RuntimeError):
    """Raised when a simulated system is dynamically unstable."""


class TransitTimeSimulator(Protocol):
    def transit_times(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> FloatArray:
        """Mid-transit times (days from t=0) of planets[planet] over [0, span_days]."""
        ...


def is_hill_stable(system: PlanetarySystem) -> bool:
    """Cheap pre-filter: Gladman (1993) Hill criterion for each neighbouring pair.

    Planets must be listed in order of increasing period (b, c, then d).
    Uses apocentre/pericentre distances to be conservative for eccentric
    orbits. Not a guarantee of long-term stability; the integrator still checks.
    """
    star = system.star.mass_msun
    planets = system.planets
    if any(o.period_days <= i.period_days for i, o in itertools.pairwise(planets)):
        return False
    a = [((p.period_days / 365.25) ** 2 * star) ** (1 / 3) for p in planets]
    m = [p.mass_earth * EARTH_TO_SUN for p in planets]
    for k in range(len(planets) - 1):
        inner_apo = a[k] * (1 + planets[k].eccentricity)
        outer_peri = a[k + 1] * (1 - planets[k + 1].eccentricity)
        mutual_hill = ((m[k] + m[k + 1]) / (3 * star)) ** (1 / 3) * (a[k] + a[k + 1]) / 2
        if (outer_peri - inner_apo) <= 2 * np.sqrt(3) * mutual_hill:
            return False
    return True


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

    def transit_times(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> FloatArray:
        if not is_hill_stable(system):
            raise UnstableSystemError("fails Hill stability criterion")

        sim = self._build(system)
        star, body = sim.particles[0], sim.particles[1 + planet]
        period = system.planets[planet].period_days
        dt = period / self.steps_per_orbit
        times: list[float] = []

        def rel_y() -> float:
            return float(body.y - star.y)

        while sim.t < span_days:
            y_old = rel_y()
            sim.integrate(sim.t + dt)
            if y_old < 0.0 <= rel_y() and body.x - star.x > 0.0:
                for _ in range(10):  # Newton refinement on y(t) = 0
                    step = -rel_y() / float(body.vy - star.vy)
                    sim.integrate(sim.t + step)
                    if abs(step) < self.tol_days:
                        break
                if 0.0 <= sim.t <= span_days:
                    times.append(float(sim.t))
                sim.integrate(sim.t + dt / 2)  # move past this crossing

        expected = span_days / period
        if abs(len(times) - expected) > 0.05 * expected + 2:
            raise UnstableSystemError(
                f"found {len(times)} transits, expected ~{expected:.0f}; orbit likely unstable"
            )
        return np.asarray(times, dtype=np.float64)


class TTVFastSimulator:
    """TTVFast backend (Deck et al. 2014): a fast symplectic integrator.

    Initial conditions come from REBOUND (`ReboundSimulator._build`), passed
    to TTVFast as astrocentric positions and velocities (input_flag=2), so
    both backends start from exactly the same state. Passing orbital elements
    to TTVFast instead (as before) let it apply its own element convention,
    which disagreed with REBOUND by ~9 min for a Jupiter-mass companion near
    2:1 and by up to ~1 h for eccentric ones: near resonance, TTVs are very
    sensitive to how a period is turned into an orbit.

    Remaining difference is integration error, scaling as step^2: with the
    default P/120 step it is <= ~0.3 min for e up to 0.3 (P/30: up to ~5 min).

    Frame: REBOUND observes along +x with orbits in the x-y plane; TTVFast
    observes along +z. The cyclic relabelling (x, y, z) -> (z, x, y), a proper
    rotation, maps one onto the other.
    """

    def __init__(self, steps_per_orbit: int = 120) -> None:
        self.steps_per_orbit = steps_per_orbit

    def transit_times(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> FloatArray:
        from ttvfast._ttvfast import _ttvfast  # deferred: optional dependency ([fast] extra)

        if not is_hill_stable(system):
            raise UnstableSystemError("fails Hill stability criterion")
        sim = ReboundSimulator()._build(system)
        star = sim.particles[0]
        params: list[float] = [float(sim.G), system.star.mass_msun]
        for p in sim.particles[1:]:
            rel = (p.x - star.x, p.y - star.y, p.z - star.z)
            vel = (p.vx - star.vx, p.vy - star.vy, p.vz - star.vz)
            params += [float(p.m), rel[1], rel[2], rel[0], vel[1], vel[2], vel[0]]
        dt = system.transiting.period_days / self.steps_per_orbit
        n_planets = len(system.planets)
        positions, _ = _ttvfast(params, dt, 0.0, span_days, n_planets, 2, 0, None)
        planet_idx, _, times, _, _ = (np.asarray(a) for a in positions)
        out: FloatArray = np.sort(times[(planet_idx == planet) & (times > -1.0)].astype(np.float64))
        out = out[out <= span_days]
        expected = span_days / system.planets[planet].period_days
        if abs(len(out) - expected) > 0.05 * expected + 2:
            raise UnstableSystemError(f"found {len(out)} transits, expected ~{expected:.0f}")
        return out


def make_simulator(backend: str) -> TransitTimeSimulator:
    if backend == "rebound":
        return ReboundSimulator()
    if backend == "ttvfast":
        return TTVFastSimulator()
    raise ValueError(f"unknown simulator backend '{backend}'")
