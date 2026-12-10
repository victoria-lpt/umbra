"""Typed experiment configuration loaded from YAML.

Validation happens at load time, so a typo in a config file fails immediately
instead of hours into a simulation run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ttvcompanion.domain import Mission

Range = Annotated[tuple[float, float], Field(description="[low, high] uniform prior bounds")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ThirdPlanetPrior(_Strict):
    """A second, non-transiting companion d, exterior to c (exact-likelihood fits).

    period_ratio is P_d / P_b. d is coplanar with b and c; it need not transit.
    """

    log10_mass_earth: Range
    period_ratio: Range
    eccentricity: Range

    @model_validator(mode="after")
    def _check_bounds(self) -> ThirdPlanetPrior:
        for name, (lo, hi) in self.model_dump().items():
            if lo >= hi:
                raise ValueError(f"third_planet '{name}': low ({lo}) must be < high ({hi})")
        if self.period_ratio[0] <= 1.0:
            raise ValueError("third_planet period_ratio lower bound must be > 1")
        if not (self.eccentricity[0] >= 0.0 and self.eccentricity[1] < 1.0):
            raise ValueError("third_planet eccentricity bounds must lie in [0, 1)")
        return self


class PriorConfig(_Strict):
    log10_mass_earth: Range
    period_ratio: Range
    eccentricity: Range
    transiting_period_days: Range
    transiting_mass_earth: Range
    stellar_mass_msun: Range
    # Optional nuisance: eccentric transiting planet. None = circular (6 parameters).
    transiting_eccentricity: Range | None = None
    # Optional second companion d, exterior to c. None = two planets.
    third_planet: ThirdPlanetPrior | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> PriorConfig:
        for name, bounds in self.model_dump().items():
            if bounds is None or name == "third_planet":  # validated by its own model
                continue
            lo, hi = bounds
            if lo >= hi:
                raise ValueError(f"prior '{name}': low ({lo}) must be < high ({hi})")
        if self.period_ratio[0] <= 1.0:
            raise ValueError("period_ratio lower bound must be > 1 (companion is exterior)")
        for ecc in (self.eccentricity, self.transiting_eccentricity):
            if ecc is not None and not (ecc[0] >= 0.0 and ecc[1] < 1.0):
                raise ValueError("eccentricity bounds must lie in [0, 1)")
        return self


class ObservationWindow(_Strict):
    mission: Mission
    start: float
    end: float
    sigma_minutes: float = Field(gt=0, description="used when sigma_file is not set")
    # ECSV of measured transit times (ttvcompanion measure). When set, each simulated
    # transit's timing error is drawn from the measured errors of this mission,
    # so simulations see the same spread of precisions as the real data.
    sigma_file: Path | None = None


class ObservationConfig(_Strict):
    windows: tuple[ObservationWindow, ...]
    max_transits: int = Field(gt=0)
    missing_fraction: float = Field(ge=0.0, lt=1.0)


class SimulationConfig(_Strict):
    backend: Literal["rebound", "ttvfast"] = "rebound"
    n_simulations: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    n_workers: int = Field(ge=0, description="0 = all CPU cores")
    output_dir: Path


EmbeddingKind = Literal["deepsets", "conv", "transformer"]


class TrainingConfig(_Strict):
    density_estimator: str = "nsf"
    # How transits are summarised before the flow: "deepsets" (unordered set,
    # the original), "conv" (dilated 1D convolutions over time-ordered transits)
    # or "transformer" (self-attention between transits, attention pooling).
    embedding: EmbeddingKind = "deepsets"
    # Online training: simulate this many NEW systems for every epoch instead of
    # reusing the stored training set (which then only supplies the validation
    # split). Removes overfitting when simulation is cheap. None = off.
    fresh_simulations_per_epoch: int | None = Field(default=None, gt=0)
    simulation_workers: int = Field(default=0, ge=0)  # 0 = half the CPU cores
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


def default_config_path() -> Path:
    """`configs/default.yaml` in the working directory, else the copy shipped with the package.

    In a source checkout the shipped copy is the repository's own file; in an
    installed wheel it is packaged as `ttvcompanion/default.yaml`.
    """
    local = Path("configs/default.yaml")
    if local.exists():
        return local
    packaged = Path(__file__).with_name("default.yaml")
    if packaged.exists():
        return packaged
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open() as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig.model_validate(raw)
