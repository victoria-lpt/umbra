from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.config import ExperimentConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg() -> ExperimentConfig:
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
