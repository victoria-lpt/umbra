"""Loading files saved before the package was renamed from `umbra` to `ttvcompanion`.

Trained models (`posterior.pt`) and training checkpoints are pickles that name their
classes by module path, e.g. `umbra.inference.embedding`. `torch_load` maps those paths
to `ttvcompanion.*` while unpickling, so old files load without the `umbra` alias package.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from types import ModuleType
from typing import Any

OLD, NEW = "umbra", "ttvcompanion"


def new_module_name(module: str) -> str:
    """`umbra.x.y` -> `ttvcompanion.x.y`; anything else unchanged."""
    if module == OLD or module.startswith(OLD + "."):
        return NEW + module[len(OLD) :]
    return module


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        return super().find_class(new_module_name(module), name)


def _load(file: Any, **kwargs: Any) -> Any:
    return _Unpickler(file, **kwargs).load()


# A stand-in for the `pickle` module, as torch.load(pickle_module=...) expects.
legacy_pickle = ModuleType("ttvcompanion_legacy_pickle")
legacy_pickle.Unpickler = _Unpickler  # type: ignore[attr-defined]
legacy_pickle.load = _load  # type: ignore[attr-defined]
legacy_pickle.__dict__.update(
    {k: getattr(pickle, k) for k in ("dumps", "loads", "dump", "HIGHEST_PROTOCOL")}
)


def torch_load(path: Path) -> Any:
    """`torch.load` that also reads files pickled under the old package name."""
    import torch

    return torch.load(path, weights_only=False, pickle_module=legacy_pickle)
