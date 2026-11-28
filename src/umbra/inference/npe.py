"""Train and use an amortized neural posterior estimator with the `sbi` library."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from umbra.config import ExperimentConfig
from umbra.domain import FloatArray
from umbra.inference.embedding import TimingEmbedding
from umbra.simulation.dataset import SimulatedDataset
from umbra.simulation.prior import THETA_NAMES, CompanionPrior


def make_prior(cfg: ExperimentConfig) -> BoxUniform:
    bounds = CompanionPrior(cfg.prior).theta_bounds
    return BoxUniform(
        low=torch.as_tensor(bounds.low, dtype=torch.float32),
        high=torch.as_tensor(bounds.high, dtype=torch.float32),
    )


@dataclass
class TrainedPosterior:
    """Thin wrapper so callers never touch sbi/torch types directly."""

    posterior: Any
    theta_names: tuple[str, ...] = THETA_NAMES

    def sample(self, x: FloatArray, n: int, seed: int | None = None) -> FloatArray:
        if seed is not None:
            torch.manual_seed(seed)
        x_t = torch.as_tensor(x, dtype=torch.float32)
        samples = self.posterior.sample((n,), x=x_t, show_progress_bars=False)
        return np.asarray(samples.cpu().numpy(), dtype=np.float64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"posterior": self.posterior, "theta_names": self.theta_names}, path)

    @classmethod
    def load(cls, path: Path) -> TrainedPosterior:
        blob = torch.load(path, weights_only=False)
        return cls(posterior=blob["posterior"], theta_names=tuple(blob["theta_names"]))


def train_npe(cfg: ExperimentConfig, data: SimulatedDataset) -> TrainedPosterior:
    torch.manual_seed(cfg.seed)
    embedding = TimingEmbedding(
        max_transits=cfg.observation.max_transits, out_dim=cfg.training.embedding_dim
    )
    estimator = posterior_nn(model=cfg.training.density_estimator, embedding_net=embedding)
    inference = NPE(prior=make_prior(cfg), density_estimator=estimator)
    inference.append_simulations(
        torch.as_tensor(data.theta, dtype=torch.float32),
        torch.as_tensor(data.x, dtype=torch.float32),
    )
    net = inference.train(
        training_batch_size=cfg.training.batch_size,
        learning_rate=cfg.training.learning_rate,
        max_num_epochs=cfg.training.max_epochs,
    )
    return TrainedPosterior(posterior=inference.build_posterior(net))
