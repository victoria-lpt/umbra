"""Kepler-396: the dated prediction page (Dec 2026 - Sep 2027), per candidate d.

Builds the files behind docs/predictions/kepler396.md from the predictions in
examples/data/kepler396_tess_predictions.json (kepler396_tess_predictions.py):

- ~196 d: the MCMC best point on Holczer + TESS times ("d196").
- ~158 d: the best profile point near 157.5 d on Holczer + TESS times ("d158_tess").
- 144 d: Yeh et al.'s (2026) model 3pA2 on their own times ("d144_yeh3pA2").

The 144 d solution had no spread (sigma = 0) in that file. Here it gets one with
the same calibrated-Laplace method as the others: a refit of all parameters from
Yeh's elements on Yeh's times (Hill pre-filter off, as for 3pA2; d's period held
within 1% of 144 d), the residual-Jacobian covariance there, shrunk until the
draws' median delta-chi2 matches the chi2_k median, and --draws draws propagated
through the integrator. The central times stay those of 3pA2 as reproduced. The
refit moves b by 12-15 min and c by 7-18 min, far more than the Laplace spread
for b (~1 min): our reproduction of 3pA2 is not exact (chi2 104 against Yeh's
96). So the 144 d sigma is the Laplace spread and that shift in quadrature.

Times: TTVFast gives BJD_TDB. The UTC column is the geocentric UTC of the same
instant (barycentric light-travel time to Kepler-396 and TDB - UTC removed).

Outputs: docs/predictions/kepler396_predictions_2026-12.csv, the figure
docs/images/predictions/kepler396_predictions.png, the 144 d spread in
examples/data/kepler396_predictions_2026-12.json, and the Markdown tables on stdout.

Run (~2 min on 4 cores; --reuse skips the 144 d fit and redraws from the json):
    uv run python examples/kepler396_prediction_page.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

sys.path.insert(0, str(Path(__file__).parent))
import kepler396_tess_predictions as k396

DATA = Path("examples/data")
DASH = "\u2013"
START = Time("2026-12-01").jd
STOP = Time("2027-10-01").jd
TARGET = SkyCoord(296.1330 * u.deg, 48.9770 * u.deg)  # Kepler-396 (KOI-2672)
GEOCENTRE = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
CANDIDATES = {  # key in kepler396_tess_predictions.json -> (short name, colour)
    "d196": ("~196 d", "#2a78d6"),
    "d158_tess": ("~158 d", "#eb6834"),
    "d144_yeh3pA2": ("144 d", "#1baf7a"),
}


def bjd_tdb_to_utc(bjd: float) -> str:
    """Geocentric UTC (ISO, to the minute) of a BJD_TDB instant towards Kepler-396."""
    t = Time(bjd, format="jd", scale="tdb")
    guess = t
    for _ in range(2):
        guess = t - guess.light_travel_time(TARGET, location=GEOCENTRE)
    return guess.utc.iso[:16]


def fit_144(workers: int, draws: int) -> dict[str, Any]:
    """Calibrated-Laplace spread around a full refit of Yeh's 3pA2 on Yeh's times."""
    rng = np.random.default_rng(144)
    t0, th, _ = k396.fit_yeh_3pa2()
    k396._hill(True)
    like, prior = k396.make_like(k396.YEH, t0)
    names = like.names
    x0 = np.array([th[n] for n in names])
    low, high = prior.theta_bounds.low.copy(), prior.theta_bounds.high.copy()
    low, high = np.minimum(low, x0 - 1e-6), np.maximum(high, x0 + 1e-6)
    i_d = names.index("period_ratio_d")
    low[i_d], high[i_d] = x0[i_d] * 0.99, x0[i_d] * 1.01
    chi2_0 = like.chi2(x0)
    x, chi2 = k396.refine(like, x0, low, high, max_evals=400)
    print(f"144 d: chi2 {chi2_0:.1f} (3pA2 as reproduced) -> {chi2:.1f} (all free)", flush=True)
    with Pool(workers, initializer=k396._init, initargs=(k396.YEH, t0, True)) as pool:
        cov, scale = k396.laplace_cov(pool, like, x, low, high)
        shrink = k396.calibrate_shrink(pool, rng, x, cov, low, high, chi2 / scale, scale)
        d = rng.multivariate_normal(x, cov * shrink**2, size=draws, method="eigh")
        evals = k396.evaluate(pool, d, low, high)
    ok = [e for e in evals if e is not None]
    preds = [e[1] for e in ok]
    best_pub = k396.predict(like, x0)
    best_fit = k396.predict(like, x)
    k396._hill(False)
    assert best_pub is not None and best_fit is not None
    ref = json.loads((DATA / "kepler396_tess_predictions.json").read_text())["reference_ephemeris"]

    class Eph:
        def __init__(self, r: dict[str, float]) -> None:
            self.t0_bjd, self.period_days = r["t0_bjd"], r["period_days"]

    ephs = (Eph(ref["b"]), Eph(ref["c"]))
    w = np.full(len(preds), 1.0 / max(len(preds), 1))
    s_pub = k396.summarise(preds, w, best_pub, ephs)
    s_fit = k396.summarise(preds, w, best_fit, ephs)
    t = dict(zip(names, x, strict=True))
    return {
        "method": "calibrated Laplace at a full refit of 3pA2 on Yeh's times (Hill filter off, "
        "P_d within 1% of 144 d); centre = 3pA2 as reproduced; sigma = Laplace spread and "
        "(refit - 3pA2) in quadrature",
        "t_ref_bjd": t0,
        "chi2_3pA2_as_reproduced": round(float(chi2_0), 2),
        "chi2_refit": round(float(chi2), 2),
        "laplace_scale_chi2_per_dof": round(float(scale), 3),
        "laplace_shrink": round(float(shrink), 3),
        "draws_stable": f"{len(preds)}/{draws}",
        "refit_masses_earth": {p: round(10 ** t[f"log10_mass_{p}_earth"], 2) for p in "bcd"},
        "refit_period_d_days": round(
            t["period_ratio_d"] * like.ephemeris.period_days * (1 + t["period_b_offset"]), 3
        ),
        "predicted": {
            p: {
                str(e): {
                    "bjd_3pA2": round(s_pub[p][e][0], 5),
                    "bjd_refit": round(s_fit[p][e][0], 5),
                    "sigma_laplace_min": round(s_pub[p][e][1], 1),
                    "sigma_min": round(
                        float(np.hypot(s_pub[p][e][1], (s_fit[p][e][0] - s_pub[p][e][0]) * 1440)),
                        1,
                    ),
                }
                for e in sorted(s_pub[p])
                if START <= s_pub[p][e][0] <= STOP
            }
            for p in "bc"
        },
    }


def rows_for(preds: dict[str, Any], spread144: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for key, (name, _) in CANDIDATES.items():
        for planet in "bc":
            for r in preds["solutions"][key]["predicted"][planet]:
                if not START <= r["bjd"] <= STOP:
                    continue
                sigma = r["sigma_min"]
                if key == "d144_yeh3pA2":
                    sigma = spread144["predicted"][planet][str(r["epoch"])]["sigma_min"]
                rows.append(
                    {
                        "candidate": name,
                        "planet": planet,
                        "epoch": r["epoch"],
                        "bjd_tdb": f"{r['bjd']:.5f}",
                        "utc": bjd_tdb_to_utc(r["bjd"]),
                        "sigma_min": f"{sigma:.0f}",
                        "tess_sector": "" if r["tess_sector"] is None else r["tess_sector"],
                    }
                )
    return rows


def tables(rows: list[dict[str, Any]]) -> str:
    out = []
    names = [n for n, _ in CANDIDATES.values()]
    for planet in "cb":
        out.append(f"\n**Kepler-396 {planet}** (UTC, ±1\u03c3 in minutes; BJD_TDB in the CSV)\n")
        out.append("| Epoch | TESS | " + " | ".join(f"d {n}" for n in names) + " |")
        out.append("|---|---|" + "---|" * len(names))
        for e in sorted({r["epoch"] for r in rows if r["planet"] == planet}):
            cells = {r["candidate"]: r for r in rows if r["planet"] == planet and r["epoch"] == e}
            sector = next(iter(cells.values()))["tess_sector"]
            out.append(
                f"| {e} | {'S' + str(sector) if sector else DASH} | "
                + " | ".join(
                    f"{cells[n]['utc']} ± {cells[n]['sigma_min']}" if n in cells else "\u2013"
                    for n in names
                )
                + " |"
            )
    return "\n".join(out)


def plot(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    names = [n for n, _ in CANDIDATES.values()]
    colours = {n: c for n, c in CANDIDATES.values()}
    for ax, planet, unit, scale in ((axes[0], "c", "hours", 60.0), (axes[1], "b", "minutes", 1.0)):
        ref = {
            r["epoch"]: float(r["bjd_tdb"])
            for r in rows
            if r["planet"] == planet and r["candidate"] == names[0]
        }
        a, b = Time("2027-07-03").datetime, Time("2027-09-19").datetime
        ax.axvspan(a, b, color="#eda100", alpha=0.18, lw=0, zorder=0)
        ax.axhline(0, color="0.6", lw=0.8, zorder=1)
        for k, n in enumerate(names):
            sel = sorted(
                (r for r in rows if r["planet"] == planet and r["candidate"] == n),
                key=lambda r: r["epoch"],
            )
            x = np.array([Time(float(r["bjd_tdb"]), format="jd").datetime for r in sel])
            y = np.array([(float(r["bjd_tdb"]) - ref[r["epoch"]]) * 1440.0 / scale for r in sel])
            s = np.array([float(r["sigma_min"]) / scale for r in sel])
            dx = np.timedelta64(int((k - 1) * 2.5 * 24), "h").astype("O")
            ax.fill_between(x, y - s, y + s, color=colours[n], alpha=0.18, lw=0)
            ax.plot(x, y, "-", color=colours[n], lw=2)
            ax.errorbar(
                x + dx, y, yerr=s, fmt="o", ms=8, color=colours[n], mec="white", mew=1.5,
                elinewidth=2, capsize=0, label=f"d at {n}", zorder=3,
            )  # fmt: skip
        ax.set_ylabel(f"offset from ~196 d [{unit}]")
        ax.set_title(f"Kepler-396 {planet}", loc="left", fontsize=14, fontweight="bold")
        ax.grid(axis="y", color="0.9", lw=0.8)
    axes[0].text(
        Time("2027-08-11").datetime, axes[0].get_ylim()[0] + 0.2, "TESS\nJul\u2013Sep 2027",
        ha="center", va="bottom", fontsize=11, color="0.25",
    )  # fmt: skip
    axes[0].annotate(
        "14 Dec 2026", xy=(Time("2026-12-14").datetime, 0), xytext=(8, 14),
        textcoords="offset points", fontsize=11, color="0.25",
    )  # fmt: skip
    axes[0].legend(loc="center right", fontsize=12, frameon=False)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(12, 3, 6, 9)))
    fig.suptitle(
        "Kepler-396: predicted transit times per candidate planet d\n"
        "(made 9 Dec 2026; points ±1\u03c3)",
        fontsize=14,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--reuse", action="store_true", help="read the 144 d spread from the json")
    ap.add_argument("--spread", type=Path, default=DATA / "kepler396_predictions_2026-12.json")
    ap.add_argument(
        "--csv", type=Path, default=Path("docs/predictions/kepler396_predictions_2026-12.csv")
    )
    ap.add_argument(
        "--plot", type=Path, default=Path("docs/images/predictions/kepler396_predictions.png")
    )
    args = ap.parse_args()
    preds = json.loads((DATA / "kepler396_tess_predictions.json").read_text())
    if args.reuse:
        spread = json.loads(args.spread.read_text())
    else:
        spread = fit_144(args.workers, args.draws)
        args.spread.write_text(json.dumps(spread, indent=1) + "\n")
    print(json.dumps({k: v for k, v in spread.items() if k != "predicted"}, indent=1))
    rows = rows_for(preds, spread)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(tables(rows))
    plot(args.plot, rows)


if __name__ == "__main__":
    main()
