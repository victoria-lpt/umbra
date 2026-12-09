"""Assemble the Hugging Face Space folder: everything the Space repo needs, nothing more.

    python deploy/hf-space/stage.py --out ~/umbra-space [--models models] [--wheel]

Copies the Dockerfile and Space README, the configs and example data the demo uses, the
precomputed examples (`deploy/hf-space/demo/`) and the trained models it ships, from your
local `models/` (never in git). `--wheel` also builds umbra from this checkout and puts the
wheel in `wheels/`, so the image runs exactly this code instead of the PyPI release.

The output folder must be outside this repository, so models can't end up in git.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# model folder -> config it was trained with (the UI reads the config from the run record)
MODELS = {
    "kepler88/tsnpe": "configs/kepler88.yaml",  # Kepler-88 b (TSNPE, 10.5-11.5 d)
    "benchmarks": "configs/benchmarks.yaml",  # Kepler-396 b and similar (42.5-45.7 d)
    "catalog_10_30": "configs/catalog_10_30.yaml",  # any planet with a 10-30 d period
}
EXAMPLE_DATA = [
    # files the configs point to (error-bar templates)
    "examples/data/kepler88b.ecsv",
    "examples/data/benchmark_sigmas.ecsv",
    "examples/data/catalog/sigmas.ecsv",
    # transit tables and reports offered in the UI's file lists
    "examples/data/kepler396b_kepler_tess.ecsv",
    "examples/data/kepler396b.ecsv",
    "examples/data/kepler51b.ecsv",
    "examples/data/kepler88_infer_check.json",
    "examples/data/kepler396_infer_check.json",
]
SPACE_FILES = ["Dockerfile", "README.md", ".dockerignore"]


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="Space folder to (re)create")
    ap.add_argument("--models", type=Path, default=REPO / "models", help="trained models")
    ap.add_argument("--wheel", action="store_true", help="build umbra from this checkout")
    a = ap.parse_args()

    out = a.out.expanduser().resolve()
    if out == REPO or REPO in out.parents:
        sys.exit(f"--out must be outside the repository ({REPO}), so models stay out of git")
    missing = [m for m in MODELS if not (a.models / m / "posterior.pt").exists()]
    if missing:
        sys.exit(f"missing models in {a.models}: {', '.join(missing)}")
    if out.exists():
        keep = {".git", ".gitattributes"}  # if the Space was cloned with git
        for p in out.iterdir():
            if p.name not in keep:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    out.mkdir(parents=True, exist_ok=True)

    for name in SPACE_FILES:
        copy(HERE / name, out / name)
    for cfg in sorted(set(MODELS.values())):
        copy(REPO / cfg, out / cfg)
    for f in EXAMPLE_DATA:
        copy(REPO / f, out / f)
    for m in MODELS:
        for f in ("posterior.pt", "posterior.run.json"):
            copy(a.models / m / f, out / "models" / m / f)
    demo = HERE / "demo"
    if (demo / "examples").exists():
        shutil.copytree(demo / "examples", out / "demo" / "examples")
    if (demo / "cache").exists():  # archive answers for the examples: they load offline
        shutil.copytree(demo / "cache", out / "data" / "raw" / "cache")
    (out / "wheels").mkdir(exist_ok=True)
    (out / "wheels" / ".keep").touch()
    if a.wheel:
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(out / "wheels")], cwd=REPO, check=True
        )

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"Space folder ready: {out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
