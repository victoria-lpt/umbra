"""Turn noiseless simulated transit times into realistic observations.

Per window (mission season): keep only transits inside it, drop a random
fraction (data gaps), and add Gaussian timing noise. The noise level is
either constant (`sigma_minutes`) or, better, drawn per transit from the
errors actually measured for that mission (`sigma_file`), so the network sees
the same spread of good and poor transits as the real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.config import ObservationConfig
from ttvcompanion.domain import FloatArray, Mission, TransitTimes

MINUTES_PER_DAY = 1440.0


def load_measured_sigmas(path: Path, mission: Mission) -> FloatArray:
    """Timing errors (days) of one mission from an `ttvcompanion measure` ECSV file."""
    t = Table.read(path, format="ascii.ecsv")
    sel = np.asarray(t["mission"]) == mission.value
    sig = np.asarray(t["sigma"][sel].to("d").value, dtype=np.float64)
    if len(sig) == 0:
        raise ValueError(f"no {mission.value} transits in {path}")
    return sig


class ObservationModel:
    """Applies the mission cadence: observation windows, random gaps and noise."""

    def __init__(self, cfg: ObservationConfig) -> None:
        self.cfg = cfg
        self.t_start = min(w.start for w in cfg.windows)
        self.t_end = max(w.end for w in cfg.windows)
        self._sigma_pools: list[FloatArray | None] = [
            load_measured_sigmas(w.sigma_file, w.mission) if w.sigma_file else None
            for w in cfg.windows
        ]

    @property
    def span_days(self) -> float:
        return self.t_end - self.t_start

    def observe(self, true_times: FloatArray, rng: np.random.Generator) -> TransitTimes:
        """Select, thin and perturb transit times.

        Args:
            true_times: Noiseless times in days since the first window start.
            rng: Random generator (injected for reproducibility).
        """
        bjd = true_times + self.t_start
        epochs = np.arange(len(bjd), dtype=np.int64)
        sigma = np.full(len(bjd), np.nan)
        missions: list[Mission | None] = [None] * len(bjd)
        for w, pool in zip(self.cfg.windows, self._sigma_pools, strict=True):
            inside = np.flatnonzero((bjd >= w.start) & (bjd <= w.end))
            if pool is None:
                sigma[inside] = w.sigma_minutes / MINUTES_PER_DAY
            else:
                sigma[inside] = rng.choice(pool, size=len(inside), replace=True)
            for i in inside:
                missions[i] = w.mission

        keep = ~np.isnan(sigma)
        keep &= rng.random(len(bjd)) >= self.cfg.missing_fraction
        idx = np.flatnonzero(keep)
        observed = bjd[idx] + rng.normal(0.0, sigma[idx])
        return TransitTimes(
            epochs=epochs[idx],
            times_bjd=observed,
            sigma_days=sigma[idx],
            missions=tuple(m for m in (missions[i] for i in idx) if m is not None),
        )
