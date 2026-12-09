"""Figure 1 of the Kepler-396 research note.

Predicted mid-transit times of Kepler-396 b and c for each candidate period of planet d,
as offsets from the ~196 d solution, read from the dated prediction table
docs/predictions/kepler396_predictions_2026-12.csv (tag kepler396-predictions-2026-12).

    uv run --extra plots python paper/kepler396-rnaas/make_figure.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "docs" / "predictions" / "kepler396_predictions_2026-12.csv"
OUT = Path(__file__).resolve().parent / "kepler396_predictions"

CANDIDATES = [
    ("~196 d", "$P_d \\approx 196$ d", "#1f6fd1", "o"),
    ("~158 d", "$P_d \\approx 158$ d", "#e8622c", "s"),
    ("144 d", "$P_d = 144$ d (3pA2)", "#159e6f", "D"),
]
TESS = (datetime(2027, 7, 3), datetime(2027, 9, 19))  # sectors 119-121


def load() -> dict:
    rows: dict = defaultdict(dict)
    with CSV.open() as fh:
        for r in csv.DictReader(fh):
            rows[(r["planet"], int(r["epoch"]))][r["candidate"]] = (
                float(r["bjd_tdb"]),
                datetime.strptime(r["utc"], "%Y-%m-%d %H:%M"),
                float(r["sigma_min"]),
            )
    return rows


def main() -> None:
    rows = load()
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "dejavuserif"})
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.4), sharex=True, constrained_layout=True)
    for ax, planet, scale, unit in ((axes[0], "c", 60.0, "h"), (axes[1], "b", 1.0, "min")):
        epochs = sorted(e for (p, e) in rows if p == planet)
        ax.axvspan(*TESS, color="0.88", lw=0)
        for k, (cand, label, colour, marker) in enumerate(CANDIDATES):
            t = [rows[(planet, e)][cand][1] for e in epochs]
            dt = [
                (rows[(planet, e)][cand][0] - rows[(planet, e)]["~196 d"][0]) * 1440.0 / scale
                for e in epochs
            ]
            sig = [rows[(planet, e)][cand][2] / scale for e in epochs]
            shift = [x + (k - 1) * (t[1] - t[0]) * 0.04 for x in t] if len(t) > 1 else t
            ax.errorbar(
                shift,
                dt,
                yerr=sig,
                fmt=marker,
                ms=3.5,
                color=colour,
                capsize=0,
                elinewidth=1.1,
                label=label,
            )
        ax.axhline(0, color="0.5", lw=0.5, zorder=0)
        ax.set_ylabel(f"$\\Delta t$ ({planet}) [{unit}]")
    axes[0].text(
        TESS[0], axes[0].get_ylim()[0] * 0.92, " TESS S119\u2013121", fontsize=7, va="bottom"
    )
    axes[0].legend(fontsize=7, loc="center left", frameon=False)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300)
    print(f"wrote {OUT}.pdf/.png")


if __name__ == "__main__":
    main()
