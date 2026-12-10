"""Is the catalog run better than guessing? Chance baselines for section 16.

For every KOI with a known neighbour whose period ratio is inside the prior
(1.2-4), count how often a guess lands within 3% of a known neighbour's ratio:
the finder's best fit, fixed guesses (always 2.0, ...), a uniform random ratio, and
the finder's own ratios shuffled between KOIs. Then the family-level check: when a
known neighbour sits in a resonant family (2:1, 5:2, 3:1), did the finder exclude it?

Run:
    uv run python examples/research/catalog_baseline.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ttvcompanion.inference.likelihood import RESONANCES

TOL = 0.03  # relative match tolerance
HALF_WIDTH = 0.15  # family window, as in mode_of


def hit(guess: float, known: list[float]) -> bool:
    return any(abs(k - guess) / k < TOL for k in known)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results", type=Path, default=Path("examples/data/catalog/results_10_30.json")
    )
    ap.add_argument("--shuffles", type=int, default=5000)
    args = ap.parse_args()

    rows = json.loads(args.results.read_text())["kois"]
    sel = [
        r
        for r in rows
        if "period_ratio" in r and any(1.2 <= o["ratio"] <= 4 for o in r["known_neighbours"])
    ]
    known = [[float(o["ratio"]) for o in r["known_neighbours"]] for r in sel]
    print(f"{len(sel)} KOIs with a known neighbour in 1.2-4")

    finder = sum(hit(r["period_ratio"], k) for r, k in zip(sel, known, strict=True))
    print(f"finder best fit: {finder}")
    for g in (1.5, 2.0, 2.5, 3.0):
        print(f"always {g}: {sum(hit(g, k) for k in known)}")
    grid = np.linspace(1.2, 4.0, 1401)
    uniform = sum(np.mean([hit(g, k) for g in grid]) for k in known)
    print(f"uniform random (expected): {uniform:.1f}")
    ratios = np.array([r["period_ratio"] for r in rows if "period_ratio" in r])
    rng = np.random.default_rng(0)
    shuffled = np.array(
        [
            sum(hit(g, k) for g, k in zip(rng.choice(ratios, len(sel)), known, strict=True))
            for _ in range(args.shuffles)
        ]
    )
    print(
        f"shuffled finder ratios: mean {shuffled.mean():.1f}, "
        f">= {finder} in {np.mean(shuffled >= finder):.1%}"
    )

    cases = excluded = best = 0
    for r, k in zip(sel, known, strict=True):
        status = {f["name"]: f["status"] for f in r["check"]["families"]}
        for name, centre in RESONANCES.items():
            if any(abs(x - centre) < HALF_WIDTH for x in k):
                cases += 1
                excluded += status[name] == "excluded"
                best += status[name] == "best"
    total_excl = sum(f["status"] == "excluded" for r in sel for f in r["check"]["families"])
    n_slots = sum(len(r["check"]["families"]) for r in sel)
    print(
        f"true family: {cases} cases, excluded {excluded}, ranked best {best}; "
        f"the finder excluded {total_excl} of {n_slots} families overall"
    )


if __name__ == "__main__":
    main()
