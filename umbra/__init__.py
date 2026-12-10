"""Old import name of `ttvcompanion`, kept so existing code and saved files keep working.

`import umbra` and `from umbra.x import y` give the very same modules as `ttvcompanion`
(no second copy), with a DeprecationWarning. New code should import `ttvcompanion`.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from collections.abc import Sequence
from types import ModuleType

from ttvcompanion import *  # noqa: F403
from ttvcompanion import __version__

__all__ = ["__version__"]

warnings.warn(
    "the package 'umbra' is now called 'ttvcompanion'; please update your imports",
    DeprecationWarning,
    stacklevel=2,
)


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve `umbra.<sub>` to the already-importable `ttvcompanion.<sub>` module."""

    def __init__(self) -> None:
        self._specs: dict[str, importlib.machinery.ModuleSpec | None] = {}

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith("umbra."):
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        real = importlib.import_module("ttvcompanion" + spec.name[len("umbra") :])
        self._specs[spec.name] = real.__spec__
        return real

    def exec_module(self, module: ModuleType) -> None:
        # The import system set __spec__ to the alias spec; give the real one back.
        real_spec = self._specs.pop(_alias_of(module), None)
        if real_spec is not None:
            module.__spec__ = real_spec


def _alias_of(module: ModuleType) -> str:
    return "umbra" + module.__name__[len("ttvcompanion") :]


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
