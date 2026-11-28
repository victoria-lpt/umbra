"""Typed experiment configuration loaded from YAML.

Validation happens at load time, so a typo in a config file fails immediately
instead of hours into a simulation run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from umbra.domain import Mission

Range = Annotated[tuple[float, float], Field(description="[low, high] uniform prior bounds")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PriorConfig(_Strict):
    log10_mass_earth: Range
    period_ratio: Range
    eccentricity: Range
    transiting_period_days: Range
    transiting_mass_earth: Range
    stellar_mass_msun: Range

    @model_validator(mode="after")
    def _check_bounds(self) -> PriorConfig:
        for name, (lo, hi) in self.model_dump().items():
            if lo >= hi:
                raise ValueError(f"prior '{name}': low ({lo}) must be < high ({hi})")
        if self.period_ratio[0] <= 1.0:
            raise ValueError("period_ratio lower bound must be > 1 (companion is exterior)")
        if not (self.eccentricity[0] >= 0.0 and self.eccentricity[1] < 1.0):
            raise ValueError("eccentricity bounds must lie in [0, 1)")
        return self


class ObservationWindow(_Strict):
    mission: Mission
    start: float
    end: float
    sigma_minutes: float = Field(gt=0)


class ObservationConfig(_Strict):
    windows: tuple[ObservationWindow, ...]
    max_transits: int = Field(gt=0)
    missing_fraction: float = Field(ge=0.0, lt=1.0)


class SimulationConfig(_Strict):
    n_simulations: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    n_workers: int = Field(ge=0, description="0 = all CPU cores")
    output_dir: Path


class TrainingConfig(_Strict):
    density_estimator: str = "nsf"
    embedding_dim: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    validation_fraction: float = Field(gt=0.0, lt=1.0)
    patience: int = Field(gt=0)
    output_dir: Path


class ValidationConfig(_Strict):
    n_test: int = Field(gt=0)
    n_posterior_samples: int = Field(gt=0)


class ExperimentConfig(_Strict):
    seed: int
    prior: PriorConfig
    observation: ObservationConfig
    simulation: SimulationConfig
    training: TrainingConfig
    validation: ValidationConfig


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open() as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig.model_validate(raw)
