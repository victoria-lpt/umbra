"""Catalog run: the physics check on every KOI of one period band.

For each KOI prepared by examples/catalog_data.py: network posterior from the
band's amortized model, then the physics check with jitter (catalog error bars
are often optimistic). Results go to one JSON file with a row per KOI:
verdict, best period-ratio family, best-fit companion, jitter, residual
pattern test, and, for validation, the period ratios of the other planets
already known in the same system (from the NASA Exoplanet Archive KOI table).

A KOI whose best family sits near a known neighbour's period ratio is a
check that the finder finds real planets; a "confirmed" family with no known
neighbour there is a candidate for a non-transiting companion.

Run (after training and validating the band's model):
    uv run python examples/research/catalog_run.py --model models/catalog_10_30/posterior.pt \\
        --config configs/catalog_10_30.yaml --results examples/data/catalog/results_10_30.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import time
import urllib.parse
from pathlib import Path

from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.archive import TAP_URL
from ttvcompanion.data.http import cached_get
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.apply import encode_observation
from ttvcompanion.inference.check import best_family, physics_check
from ttvcompanion.inference.npe import TrainedPosterior
from ttvcompanion.runrecord import read_record

CACHE = Path("data/raw/cache")
DATA = Path("examples/data/catalog")


def koi_star(koi: str) -> int:
    return int(koi.split(".")[0])


def system_periods(kois: list[str]) -> dict[int, list[tuple[str, float]]]:
    """All KOIs (not false positives) around each star: {star: [(koi, period)]}."""
    stars = sorted({koi_star(k) for k in kois})
    likes = " or ".join(f"kepoi_name like 'K{s:05d}.%'" for s in stars)
    query = (
        "select kepoi_name,koi_period,koi_disposition from cumulative "
        f"where ({likes}) and koi_disposition != 'FALSE POSITIVE'"
    )
    url = f"{TAP_URL}?{urllib.parse.urlencode({'query': query, 'format': 'csv'})}"
    out: dict[int, list[tuple[str, float]]] = {}
    for r in csv.DictReader(io.StringIO(cached_get(url, CACHE, accept="kepoi_name"))):
        name = r["kepoi_name"][1:]
        star, num = int(name.split(".")[0]), name.split(".")[1]
        out.setdefault(star, []).append((f"{star}.{num}", float(r["koi_period"])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000, help="network draws per KOI")
    ap.add_argument("--limit", type=int, default=0, help="only the first N KOIs (0 = all)")
    args = ap.parse_args()

    if not (read_record(args.model).get("calibration") or {}).get("passed"):
        raise SystemExit(f"{args.model} has not passed the calibration gate")
    cfg = load_config(args.config)
    post = TrainedPosterior.load(args.model)
    targets = Table.read(DATA / "targets.ecsv")
    if args.limit:
        targets = targets[: args.limit]
    kois = [str(k) for k in targets["koi"]]
    neighbours = system_periods(kois)
    done: dict[str, dict[str, object]] = {}
    if args.results.exists():  # resume: skip KOIs already done
        done = {r["koi"]: r for r in json.loads(args.results.read_text())["kois"]}

    workers = os.cpu_count() or 1
    for row in targets:
        koi = str(row["koi"])
        if koi in done:
            continue
        t0 = time.time()
        tt = load_transit_times(DATA / f"koi{koi}.ecsv")
        m_star = float(row["stellar_mass_msun"])
        period = float(row["period_days"])
        others = [
            {"koi": k, "period_days": p, "ratio": round(p / period, 4)}
            for k, p in neighbours.get(koi_star(koi), [])
            if k != koi
        ]
        rec: dict[str, object] = {
            "koi": koi,
            "kepler_name": str(row["kepler_name"]),
            "period_days": period,
            "n_transits": len(tt),
            "median_sigma_min": float(row["median_sigma_min"]),
            "ttv_amplitude_min": float(row["ttv_amplitude_min"]),
            "known_neighbours": others,
        }
        try:
            rows, ctx, p_b = encode_observation(tt, cfg, m_star)
            samples = post.sample(rows, ctx, n=args.n, seed=0)
            res = physics_check(
                tt, post.theta_names, m_star, cfg, samples, workers=workers, jitter=True
            )
        except ValueError as exc:  # outside the model's range (e.g. stellar mass)
            rec["skipped"] = str(exc)
            print(f"KOI {koi}: skipped ({exc})")
        else:
            best = best_family(res)
            assert best.theta is not None
            idx = {n: i for i, n in enumerate(post.theta_names)}
            ratio = float(best.theta[idx["period_ratio"]])
            rec.update(
                verdict=res.verdict.value,
                best_family=res.best,
                companion_mass_earth=float(10 ** best.theta[idx["log10_mass_c_earth"]]),
                period_ratio=ratio,
                companion_period_days=ratio * p_b,
                ecc_c=float(best.theta[idx["ecc_c"]]),
                jitter_minutes=best.jitter_minutes,
                residual_fap=res.residual_fap,
                chi2=best.chi2,
                check=res.to_dict(),
                nearest_known_ratio=min(
                    (o["ratio"] for o in others),
                    key=lambda r: abs(float(r) - ratio),  # type: ignore[arg-type]
                    default=None,
                ),
            )
            print(
                f"KOI {koi}: {res.verdict.value:9s} best {res.best:5s} ratio {ratio:.3f} "
                f"jitter {best.jitter_minutes:.1f} min, known ratios "
                f"{[o['ratio'] for o in others]}  ({time.time() - t0:.0f} s)"
            )
        rec["seconds"] = round(time.time() - t0, 1)
        done[koi] = rec
        args.results.write_text(
            json.dumps({"model": str(args.model), "kois": list(done.values())}, indent=1) + "\n"
        )
    verdicts = [str(r.get("verdict", "skipped")) for r in done.values()]
    print({v: verdicts.count(v) for v in sorted(set(verdicts))})


if __name__ == "__main__":
    main()
