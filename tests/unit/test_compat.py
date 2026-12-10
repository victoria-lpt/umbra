"""The old name `umbra` keeps working: imports, the command, and files pickled under it."""

from __future__ import annotations

import io
import pickle
import subprocess
import sys
import warnings

import ttvcompanion
from ttvcompanion._compat import legacy_pickle, new_module_name
from ttvcompanion.domain import LinearEphemeris


def test_new_module_name() -> None:
    assert new_module_name("umbra") == "ttvcompanion"
    assert new_module_name("umbra.inference.embedding") == "ttvcompanion.inference.embedding"
    assert new_module_name("umbrella.x") == "umbrella.x"
    assert new_module_name("torch.nn") == "torch.nn"


def test_old_pickles_load() -> None:
    # A pickle made before the rename names classes as `umbra.<module>`.
    blob = pickle.dumps(LinearEphemeris, protocol=2)
    blob = blob.replace(b"ttvcompanion.domain", b"umbra.domain")
    assert b"umbra.domain" in blob
    assert legacy_pickle.load(io.BytesIO(blob)) is LinearEphemeris


def test_import_umbra_is_the_same_package() -> None:
    code = (
        "import warnings; warnings.simplefilter('error', DeprecationWarning)\n"
        "try:\n    import umbra\nexcept DeprecationWarning:\n    print('warned')\n"
        "warnings.simplefilter('ignore')\n"
        "import umbra, ttvcompanion.domain as d\n"
        "from umbra.domain import LinearEphemeris\n"
        "import umbra.inference.check as c, ttvcompanion.inference.check as c2\n"
        "assert LinearEphemeris is d.LinearEphemeris and c is c2\n"
        "assert umbra.__version__ == ttvcompanion.__version__\n"
        "assert c.__spec__.name == 'ttvcompanion.inference.check'\n"
        "print('same')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", "import ttvcompanion\n" + code],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == ["warned", "same"]


def test_version_without_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ttvcompanion.__version__
