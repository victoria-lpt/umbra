"""N-body transit-time simulators.

`TransitTimeSimulator` is the interface; `ReboundSimulator` is the reference
implementation. A faster backend (e.g. TTVFast) can be added behind the same
interface without touching the inference code.

`TransitStateSimulator` adds `transit_states`: the mid-transit times plus the
star-planet distance and sky-plane speed at each transit, the inputs of the
duration model (`ttvcompanion.simulation.duration`, design docs/design/tdv.md §2).
"""

from __future__ import annotations

import itertools
from typing import NamedTuple, Protocol

import astropy.units as u
import numpy as np
import rebound

from ttvcompanion.domain import FloatArray, PlanetarySystem

EARTH_TO_SUN: float = float((1 * u.M_earth).to(u.M_sun).value)


class UnstableSystemError(RuntimeError):
    """Raised when a simulated system is dynamically unstable."""


class TransitTimeSimulator(Protocol):
    def transit_times(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> FloatArray:
        """Mid-transit times (days from t=0) of planets[planet] over [0, span_days]."""
        ...


class TransitStates(NamedTuple):
    """Per-transit state of one planet, in the edge-on frame of the simulators."""

    times: FloatArray  # days from t=0
    r: FloatArray  # AU, star-planet distance at mid-transit
    v_sky: FloatArray  # AU/day, sky-plane speed relative to the star at mid-transit


class TransitStateSimulator(TransitTimeSimulator, Protocol):
    def transit_states(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> TransitStates:
        """Times, distances and sky speeds of planets[planet] over [0, span_days]."""
        ...


def _check_count(n_found: int, span_days: float, period_days: float) -> None:
    expected = span_days / period_days
    if abs(n_found - expected) > 0.05 * expected + 2:
        raise UnstableSystemError(
            f"found {n_found} transits, expected ~{expected:.0f}; orbit likely unstable"
        )


HILL_FACTOR: float = float(2 * np.sqrt(3))
"""Default separation, in mutual Hill radii, that `is_hill_stable` requires (Gladman 1993)."""


def is_hill_stable(system: PlanetarySystem, factor: float | None = HILL_FACTOR) -> bool:
    """Cheap pre-filter: Gladman (1993) Hill criterion for each neighbouring pair.

    Planets must be listed in order of increasing period (b, c, then d).
    Uses apocentre/pericentre distances to be conservative for eccentric
    orbits. Not a guarantee of long-term stability; the integrator still checks.

    `factor` is the gap (outer pericentre - inner apocentre) required, in
    mutual Hill radii. The default 2 sqrt(3) is Gladman's two-planet
    criterion: sufficient for Hill stability, not necessary, so near-resonant
    pairs can be long-term stable below it (research log section 23). 0 only
    rejects crossing orbits; None skips the separation test (period order is
    always checked) and leaves stability to the N-body run.
    """
    star = system.star.mass_msun
    planets = system.planets
    if any(o.period_days <= i.period_days for i, o in itertools.pairwise(planets)):
        return False
    if factor is None:
        return True
    a = [((p.period_days / 365.25) ** 2 * star) ** (1 / 3) for p in planets]
    m = [p.mass_earth * EARTH_TO_SUN for p in planets]
    for k in range(len(planets) - 1):
        inner_apo = a[k] * (1 + planets[k].eccentricity)
        outer_peri = a[k + 1] * (1 - planets[k + 1].eccentricity)
        mutual_hill = ((m[k] + m[k + 1]) / (3 * star)) ** (1 / 3) * (a[k] + a[k + 1]) / 2
        if (outer_peri - inner_apo) <= factor * mutual_hill:
            return False
    return True


class ReboundSimulator:
    """Coplanar, edge-on system integrated with IAS15.

    The observer looks along +x. A transit is when planet 0, relative to the
    star, crosses y = 0 with x > 0. Each crossing is refined with Newton steps
    on y(t) to ~1e-7 day (~0.01 s), far below any real timing error.
    """

    def __init__(
        self,
        steps_per_orbit: int = 20,
        tol_days: float = 1e-7,
        hill_factor: float | None = HILL_FACTOR,
    ) -> None:
        self.steps_per_orbit = steps_per_orbit
        self.tol_days = tol_days
        self.hill_factor = hill_factor  # see is_hill_stable; relax only for exact-likelihood fits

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
        return self.transit_states(system, span_days, planet).times

    def transit_states(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> TransitStates:
        """Transit times plus |r| and the sky speed sqrt(vy^2 + vz^2), relative to the star.

        Inclining a coplanar system to the sky is a rigid rotation about the
        sky-plane y axis (design §2): the dynamics and the y = 0 transit
        condition do not change, so neither do the times. The impact parameter
        then scales with r, which is why r is reported.
        """
        if not is_hill_stable(system, self.hill_factor):
            raise UnstableSystemError("fails Hill stability criterion")

        sim = self._build(system)
        star, body = sim.particles[0], sim.particles[1 + planet]
        period = system.planets[planet].period_days
        dt = period / self.steps_per_orbit
        times: list[float] = []
        dist: list[float] = []
        speed: list[float] = []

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
                    dx, dy, dz = body.x - star.x, body.y - star.y, body.z - star.z
                    dist.append(float(np.sqrt(dx * dx + dy * dy + dz * dz)))
                    speed.append(float(np.hypot(body.vy - star.vy, body.vz - star.vz)))
                sim.integrate(sim.t + dt / 2)  # move past this crossing

        _check_count(len(times), span_days, period)
        return TransitStates(
            np.asarray(times, dtype=np.float64),
            np.asarray(dist, dtype=np.float64),
            np.asarray(speed, dtype=np.float64),
        )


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

    def __init__(
        self,
        steps_per_orbit: int = 120,
        tilt_rad: float = 1e-3,
        hill_factor: float | None = HILL_FACTOR,
    ) -> None:
        self.steps_per_orbit = steps_per_orbit
        self.tilt_rad = tilt_rad
        self.hill_factor = hill_factor  # see is_hill_stable; relax only for exact-likelihood fits

    def _run(
        self, system: PlanetarySystem, span_days: float, planet: int, tilt: float
    ) -> TransitStates:
        """One TTVFast run; the initial state is tilted by `tilt` rad about the sky y axis."""
        from ttvfast._ttvfast import _ttvfast  # deferred: optional dependency ([fast] extra)

        if not is_hill_stable(system, self.hill_factor):
            raise UnstableSystemError("fails Hill stability criterion")
        sim = ReboundSimulator()._build(system)
        star = sim.particles[0]
        c, s = np.cos(tilt), np.sin(tilt)
        params: list[float] = [float(sim.G), system.star.mass_msun]
        for p in sim.particles[1:]:
            x, y, z = p.x - star.x, p.y - star.y, p.z - star.z
            vx, vy, vz = p.vx - star.vx, p.vy - star.vy, p.vz - star.vz
            # Rotation about the (REBOUND) y axis; tilt = 0 is the identity.
            x, z = c * x + s * z, -s * x + c * z
            vx, vz = c * vx + s * vz, -s * vx + c * vz
            params += [float(p.m), y, z, x, vy, vz, vx]
        dt = system.transiting.period_days / self.steps_per_orbit
        n_planets = len(system.planets)
        positions, _ = _ttvfast(params, dt, 0.0, span_days, n_planets, 2, 0, None)
        planet_idx, _, times, rsky, vsky = (np.asarray(a, dtype=np.float64) for a in positions)
        keep = (planet_idx == planet) & (times > -1.0) & (times <= span_days)
        order = np.argsort(times[keep])
        out = TransitStates(times[keep][order], rsky[keep][order], vsky[keep][order])
        _check_count(len(out.times), span_days, system.planets[planet].period_days)
        return out

    def transit_times(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> FloatArray:
        return self._run(system, span_days, planet, tilt=0.0).times

    def transit_states(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> TransitStates:
        """Transit times, r and sky speed from TTVFast's rsky/vsky with a small tilt.

        TTVFast defines mid-transit as the minimum of the astrocentric sky
        separation (x*vx + y*vy = 0 in its frame, observer along +z) and
        reports rsky = sqrt(x^2 + y^2) and vsky = sqrt(vx^2 + vy^2) there. In
        the edge-on frame rsky is ~0, so the initial state is rotated by
        `tilt_rad` about the sky axis: then rsky = r sin(tilt) up to a relative
        O(e^2 tilt^2), and the times move by ~e P tilt^2 / (2 pi) (0.01 s for
        e = 0.1, P = 10 d and the default 1e-3 rad), so `transit_times` and
        `transit_states` agree to well below a second.
        """
        st = self._run(system, span_days, planet, tilt=self.tilt_rad)
        return TransitStates(st.times, st.r / np.sin(self.tilt_rad), st.v_sky)


def make_simulator(backend: str, hill_factor: float | None = HILL_FACTOR) -> TransitStateSimulator:
    """A simulator by name.

    `hill_factor` (see `is_hill_stable`) may be relaxed for exact-likelihood
    fits only; training data and the network's prior keep the default.
    """
    if backend == "rebound":
        return ReboundSimulator(hill_factor=hill_factor)
    if backend == "ttvfast":
        return TTVFastSimulator(hill_factor=hill_factor)
    raise ValueError(f"unknown simulator backend '{backend}'")
