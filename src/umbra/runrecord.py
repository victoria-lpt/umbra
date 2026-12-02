"""Run records: a JSON file next to every trained model.

`models/kepler88/posterior.pt` gets `models/kepler88/posterior.run.json` with
everything needed to trust or reproduce it: config, git commit, dataset
checksum, training curve summary, peak RAM, library versions and, after
`umbra validate`, the calibration result that gates `umbra infer`.
"""

from __future__ import annotations

import hashlib
import json
import platform
import resource
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

# Gate: a model is "calibrated" when, for every parameter and nominal level,
# empirical coverage is not below nominal by more than this (overconfidence is
# the dangerous failure; mild underconfidence only costs precision).
MAX_OVERCONFIDENCE = 0.08


def record_path(model_path: Path) -> Path:
    return model_path.with_suffix(".run.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_info(cwd: Path | None = None) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def environment() -> dict[str, Any]:
    from umbra import __version__

    versions = {"umbra": __version__}  # distribution is "umbra-ttv"; the package is umbra
    for pkg in ("numpy", "astropy", "torch", "sbi", "rebound", "ttvfast"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "packages": versions}


def write_record(model_path: Path, record: dict[str, Any]) -> Path:
    path = record_path(model_path)
    record = {"created": datetime.now(UTC).isoformat(timespec="seconds"), **record}
    path.write_text(json.dumps(record, indent=2, default=str))
    return path


def read_record(model_path: Path) -> dict[str, Any]:
    path = record_path(model_path)
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def update_record(model_path: Path, **sections: Any) -> None:
    record = read_record(model_path)
    record.update(sections)
    record_path(model_path).write_text(json.dumps(record, indent=2, default=str))


def calibration_verdict(
    levels: list[float], coverage: dict[str, list[float]]
) -> tuple[bool, list[str]]:
    """Apply the gate; return (passed, human-readable problems)."""
    problems = []
    for name, cov in coverage.items():
        for lvl, c in zip(levels, cov, strict=True):
            if c < lvl - MAX_OVERCONFIDENCE:
                problems.append(f"{name}: {c:.2f} coverage at nominal {lvl:.2f} (overconfident)")
    return not problems, problems
