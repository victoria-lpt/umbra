"""Posterior predictive transit times: simulate forward from posterior draws."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from umbra.domain import FloatArray, LinearEphemeris
from umbra.simulation.nbody import TransitTimeSimulator, UnstableSystemError
from umbra.simulation.prior import system_from_posterior


@dataclass(frozen=True, slots=True)
class PredictiveTimes:
    """times[d, k]: transit k (real epoch = first_epoch + k) in posterior draw d."""

    first_epoch: int
    times: FloatArray  # (n_draws, n_transits), BJD_TDB

    def for_epoch(self, epoch: int) -> FloatArray:
        return self.times[:, epoch - self.first_epoch]


def phase_at(t_ref: float, ephemeris: LinearEphemeris) -> tuple[float, int]:
    """Transiting-planet mean anomaly at t_ref, and the epoch of the next transit."""
    p, t0 = ephemeris.period_days, ephemeris.t0_bjd
    n_next = int(np.ceil((t_ref - t0) / p))
    first = t0 + n_next * p
    return float((2 * np.pi * (1 - (first - t_ref) / p)) % (2 * np.pi)), n_next


def predictive_times(
    samples: FloatArray,
    names: tuple[str, ...],
    period_b: float,
    stellar_mass: float,
    ephemeris: LinearEphemeris,
    t_ref: float,
    t_end: float,
    simulator: TransitTimeSimulator,
    n_draws: int,
    rng: np.random.Generator,
    match_until: float | None = None,
    match_iterations: int = 2,
) -> PredictiveTimes:
    """Simulate transit times from t_ref to t_end for random posterior draws.

    period_b is the *mean* period measured from the data; each draw's
    osculating period is rebuilt from its inferred `period_b_offset`.

    Mean-period matching: the network infers that offset only to ~0.1%, but
    forecasting individual transits over hundreds of orbits needs ~0.01%. So
    each draw's osculating period is rescaled until its simulated mean period
    over the observed window [t_ref, match_until] equals period_b. This
    conditions the forecast on the observed mean ephemeris; inference itself
    is unchanged. Set match_iterations=0 to disable.

    Draws whose simulation is unstable are skipped. Each simulated transit is
    assigned the epoch nearest to it on the linear ephemeris (valid while
    |TTV| < P/2), so draws are aligned even if their first transit differs.
    """
    phase_b, _ = phase_at(t_ref, ephemeris)
    rows: list[FloatArray] = []
    for theta in samples[rng.choice(len(samples), size=n_draws, replace=False)]:
        system = system_from_posterior(theta, names, period_b, stellar_mass, phase_b)
        try:
            times = simulator.transit_times(system, t_end - t_ref) + t_ref
            for _ in range(match_iterations):
                window = times[times <= (match_until or t_end)]
                p_sim = float(np.polyfit(np.arange(len(window)), window, 1)[0])
                planets = list(system.planets)
                scale = period_b / p_sim
                planets[0] = replace(planets[0], period_days=planets[0].period_days * scale)
                planets[1] = replace(planets[1], period_days=planets[1].period_days * scale)
                system = replace(system, planets=tuple(planets))
                times = simulator.transit_times(system, t_end - t_ref) + t_ref
            rows.append(times)
        except UnstableSystemError:
            continue
    if not rows:
        raise RuntimeError("all posterior draws were unstable")
    p, t0 = ephemeris.period_days, ephemeris.t0_bjd
    epochs = [np.rint((r - t0) / p).astype(np.int64) for r in rows]
    first = max(int(np.min(e)) for e in epochs)
    last = min(int(np.max(e)) for e in epochs)
    out = np.full((len(rows), last - first + 1), np.nan)
    for i, (r, e) in enumerate(zip(rows, epochs, strict=True)):
        keep = (e >= first) & (e <= last)
        out[i, e[keep] - first] = r[keep]
    return PredictiveTimes(first_epoch=first, times=out)
