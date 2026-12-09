"""Precompute the demo's examples: a full search (network posterior + physics check).

Run from a staged Space folder (it has the configs, example data and models at the paths
the UI expects), then copy the results back into the repository:

    python deploy/hf-space/stage.py --out ~/umbra-space
    cd ~/umbra-space
    python <repo>/deploy/hf-space/precompute.py --out <repo>/deploy/hf-space/demo

Writes `examples/<id>/` (the UI's saved-analysis format: transits, report, samples, meta)
and `cache/` (the archive answers for these stars, so the examples load offline).
Takes a few minutes on 2 cores.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

EXAMPLES = [
    {
        "id": "kepler88",
        "planet": "KOI-142 b",
        "koi": "142.01",
        "file": "examples/data/kepler88b.ecsv",
        "model": "models/kepler88/tsnpe/posterior.pt",
    },
    {
        "id": "kepler396",
        "planet": "Kepler-396 b",
        "koi": "2672.02",
        "file": "examples/data/kepler396b_kepler_tess.ecsv",
        "model": "models/benchmarks/posterior.pt",
    },
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()

    from umbra.data.store import load_transit_times
    from umbra.inference import check
    from umbra.ui import server

    orig = check.physics_check  # the UI uses every core; use --workers instead

    def limited(*p: object, workers: int = 1, **k: object) -> object:
        return orig(*p, workers=a.workers, **k)  # type: ignore[arg-type]

    check.physics_check = limited  # type: ignore[assignment]

    out = a.out.resolve()
    tmp = out / "_runs"
    shutil.rmtree(tmp, ignore_errors=True)
    server.HISTORY = tmp
    server.CACHE = out / "_raw"
    for ex in EXAMPLES:
        t0 = time.time()
        server._set_target(ex["planet"], ex["koi"])
        server.S.update(measured=load_transit_times(Path(ex["file"])), source=ex["file"])
        m_star = float(server.S["info"].stellar_mass_msun)
        job: dict[str, list[str]] = {"log": []}
        server._infer(job, server.Infer(model=ex["model"], m_star=m_star, n=a.n))
        (run,) = list(tmp.iterdir())  # the one saved analysis (each is moved out)
        dest = out / "examples" / ex["id"]
        shutil.rmtree(dest, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(run, dest)
        verdict = server.S["check"].verdict.value
        print(f"{ex['id']}: {verdict} ({time.time() - t0:.0f} s) -> {dest}")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(out / "cache", ignore_errors=True)
    shutil.move(out / "_raw" / "cache", out / "cache")
    shutil.rmtree(out / "_raw", ignore_errors=True)


if __name__ == "__main__":
    main()
