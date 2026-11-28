"""Turn noiseless simulated transit times into realistic Kepler + TESS observations."""

from __future__ import annotations

import numpy as np

from umbra.config import ObservationConfig
from umbra.domain import FloatArray, Mission, TransitTimes

MINUTES_PER_DAY = 1440.0


class ObservationModel:
    """Applies the mission cadence: observation windows, random gaps and noise."""

    def __init__(self, cfg: ObservationConfig) -> None:
        self.cfg = cfg
        self.t_start = min(w.start for w in cfg.windows)
        self.t_end = max(w.end for w in cfg.windows)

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
        for w in self.cfg.windows:
            inside = (bjd >= w.start) & (bjd <= w.end)
            sigma[inside] = w.sigma_minutes / MINUTES_PER_DAY
            for i in np.flatnonzero(inside):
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
