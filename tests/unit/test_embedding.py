import numpy as np
import pytest

torch = pytest.importorskip("torch")

from umbra.inference.embedding import TimingEmbedding  # noqa: E402
from umbra.simulation.features import N_CHANNELS  # noqa: E402

pytestmark = pytest.mark.ml


def _x(rows: np.ndarray, max_t: int) -> "torch.Tensor":
    block = np.zeros((max_t, N_CHANNELS))
    block[: len(rows)] = rows
    flat = np.concatenate([block.ravel(), [2.0, 1.0]])
    return torch.as_tensor(flat[None], dtype=torch.float32)


def test_invariant_to_padding_size_and_row_order() -> None:
    """Same transits, different padding and order -> identical summary."""
    rows = np.column_stack([np.linspace(0, 1, 7), np.sin(np.arange(7)), np.zeros(7), np.ones(7)])
    torch.manual_seed(0)
    small = TimingEmbedding(max_transits=16)
    big = TimingEmbedding(max_transits=32)
    big.load_state_dict(small.state_dict())  # weights don't depend on max_transits

    out_small = small(_x(rows, 16))
    out_big = big(_x(rows[::-1].copy(), 32))
    torch.testing.assert_close(out_small, out_big, atol=1e-5, rtol=1e-5)
