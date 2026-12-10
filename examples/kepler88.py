"""End-to-end real-data example: Kepler-88 (KOI-142).

    real Kepler light curves -> transit times -> O-C -> posterior for the
    hidden planet -> comparison with the published Kepler-88 c
    -> posterior-guided search for the planet in TESS (2021-2024).

Prerequisites (see README "Real data: Kepler-88"):
    uv run ttvcompanion simulate --config configs/kepler88.yaml
    uv run ttvcompanion simulate --config configs/kepler88.yaml --n 300 --seed 1088
    uv run ttvcompanion train data/simulations/sims_60000_seed88.npz --config configs/kepler88.yaml
    uv run ttvcompanion validate models/kepler88/posterior.pt \\
        data/simulations/sims_300_seed1088.npz --config configs/kepler88.yaml \\
        --plot docs/images/kepler88_calibration.png

Run:
    uv run python examples/kepler88.py

Writes figures to docs/images/, transit times and results to examples/data/.
Peak RAM ~0.6 GB; downloads ~25 MB of Kepler + TESS light curves (cached).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from ttvcompanion.config import load_config
from ttvcompanion.data.archive import fetch_planet, fetch_system
from ttvcompanion.data.catalogs import holczer_transit_times
from ttvcompanion.data.lightcurves import measure_mission
from ttvcompanion.data.store import save_transit_times
from ttvcompanion.domain import Mission
from ttvcompanion.inference.apply import encode_observation, summarize
from ttvcompanion.inference.predict import predictive_times
from ttvcompanion.plots import (
    KEPLER,
    REFERENCE,
    plot_guided_search,
    plot_oc,
    plot_posterior,
    plot_predictive_band,
    plot_training,
    plot_transit_examples,
)
from ttvcompanion.runrecord import read_record
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris, timing_residuals
from ttvcompanion.timing.stacked import Segment, stacked_offset_search

CACHE = Path("data/raw")
OUT_DATA = Path("examples/data")
TESS_END_BJD = 2460600.0  # after TESS sector 82 (Sept 2024)
LABELS = {
    "log10_mass_c_earth": "log10 hidden-planet mass [M⊕]",
    "period_ratio": "period ratio  P_c / P_b",
    "ecc_c": "hidden-planet eccentricity",
}


MAX_SEARCH_HALF_WIDTH = 1.0  # days; wider forecasts cannot meaningfully guide a search


def tess_guided_search(info, pred, depth, duration):  # type: ignore[no-untyped-def]
    """Stack TESS transits per season (consecutive sectors) at predicted times.

    Returns (label, segments, result-or-None, forecast_3sigma_days) per season;
    result is None when the forecast is too uncertain to guide the search.
    """
    import lightkurve as lk

    search = lk.search_lightcurve(info.coord, radius=5, mission="TESS", author="SPOC", exptime=120)
    sectors = sorted(
        (int(str(search.table["mission"][i]).split()[-1]), i) for i in range(len(search))
    )
    groups: list[list[tuple[int, int]]] = []
    for sector, i in sectors:  # consecutive sectors form one observing season
        if groups and sector - groups[-1][-1][0] == 1:
            groups[-1].append((sector, i))
        else:
            groups.append([(sector, i)])

    results = []
    for group in groups:
        label = f"S{group[0][0]}" + (f"-{group[-1][0]}" if len(group) > 1 else "")
        segs: list[Segment] = []
        spreads: list[float] = []
        for _, i in group:
            lc = search[i].download(download_dir=str(CACHE / "lightcurves")).remove_nans()
            t = np.asarray(lc.time.tdb.jd)
            epochs = [
                e
                for e in range(pred.first_epoch, pred.first_epoch + pred.times.shape[1])
                if t.min() < np.nanmedian(pred.for_epoch(e)) < t.max()
            ]
            mus = {e: float(np.nanmedian(pred.for_epoch(e))) for e in epochs}
            spread = {e: float(np.nanstd(pred.for_epoch(e))) for e in epochs}
            spreads += list(spread.values())
            protect = {e: min(3 * spread[e], MAX_SEARCH_HALF_WIDTH) + duration for e in epochs}
            mask = np.zeros(len(t), dtype=bool)
            for e in epochs:  # keep predicted transits out of the detrending fit
                mask |= np.abs(t - mus[e]) < protect[e]
            lc = lc.flatten(window_length=1441, mask=mask).normalize()
            f, err = np.asarray(lc.flux.value), np.asarray(lc.flux_err.value)
            for e in epochs:
                sel = np.abs(t - mus[e]) < protect[e] + 5 * duration
                if sel.sum() > 50:
                    segs.append(Segment(t[sel], f[sel], err[sel], mus[e]))
        width = 3 * max(spreads) if spreads else np.inf
        if not segs or width > MAX_SEARCH_HALF_WIDTH:
            results.append((label, segs, None, width))
            continue
        half = max(width, duration)
        null = np.concatenate(
            [np.linspace(-5.0, -1.5 - half, 20), np.linspace(1.5 + half, 5.0, 20)]
        )
        results.append(
            (label, segs, stacked_offset_search(segs, depth, duration, half, null), width)
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/kepler88.yaml"))
    ap.add_argument("--model", type=Path, default=Path("models/kepler88/posterior.pt"))
    ap.add_argument("--images", type=Path, default=Path("docs/images"))
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--draws", type=int, default=200, help="posterior-predictive simulations")
    ap.add_argument("--allow-uncalibrated", action="store_true")
    ap.add_argument("--results", type=Path, default=OUT_DATA / "kepler88_results.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(args.config)

    # 1. Real data -------------------------------------------------------------
    info = fetch_planet("KOI-142 b", CACHE / "cache")
    holczer = holczer_transit_times("142.01", CACHE / "cache")
    eph = fit_linear_ephemeris(holczer)  # mean ephemeris (archive period is osculating)
    report = measure_mission(
        info.coord,
        Mission.KEPLER,
        eph,
        info.duration_days,
        info.depth,
        CACHE / "lightcurves",
        search_days=1.0,
    )
    measured = report.to_transit_times()
    save_transit_times(
        measured,
        OUT_DATA / "kepler88b.ecsv",
        meta={"planet": info.name, "stellar_mass_msun": str(info.stellar_mass_msun)},
    )
    _, i1, i2 = np.intersect1d(measured.epochs, holczer.epochs, return_indices=True)
    diff_min = (measured.times_bjd[i1] - holczer.times_bjd[i2]) * 1440
    results: dict[str, object] = {
        "kepler_measured": len(measured),
        "kepler_predicted": report.n_predicted,
        "vs_holczer_median_abs_diff_min": round(float(np.median(np.abs(diff_min))), 2),
        "median_timing_error_min": round(float(np.median(measured.sigma_days) * 1440), 2),
    }
    print(json.dumps(results))

    # 2. Figures of the measurement --------------------------------------------
    by_err = sorted(report.transits, key=lambda m: m.fit.tc_err)
    picks = [by_err[len(by_err) // 10], by_err[len(by_err) // 2], by_err[9 * len(by_err) // 10]]
    plot_transit_examples(picks, args.images / "kepler88_transits.png")
    plot_oc(
        [
            ("Holczer et al. 2016 (published)", holczer, REFERENCE),
            ("finder measurement (this repo)", measured, KEPLER),
        ],
        eph,
        args.images / "kepler88_oc.png",
        "Kepler-88 b: transits arrive up to ±12 h off a fixed schedule",
    )

    # 3. Posterior for the hidden planet (gated on calibration) ----------------
    if not args.model.exists():
        print(f"no model at {args.model}; train it first (see docstring)")
        return
    calib = read_record(args.model).get("calibration")
    if not (calib and calib.get("passed")) and not args.allow_uncalibrated:
        print("model has not passed `ttvcompanion validate`; refusing (use --allow-uncalibrated)")
        return
    from ttvcompanion.inference.npe import TrainedPosterior

    post = TrainedPosterior.load(args.model)
    rows, context, period = encode_observation(measured, cfg, info.stellar_mass_msun)
    samples = post.sample(rows, context, n=args.samples, seed=0)
    published = {r["pl_name"]: r for r in fetch_system(info.host, CACHE / "cache")}["KOI-142 c"]
    truths = {
        "log10_mass_c_earth": float(np.log10(float(published["pl_bmasse"]))),
        "period_ratio": float(published["pl_orbper"]) / period,
        "ecc_c": float(published["pl_orbeccen"]),
    }
    summary = {
        s.name: [round(s.median, 4), round(s.lo68, 4), round(s.hi68, 4)]
        for s in summarize(samples, post.theta_names)
    }
    m_c, p_c = 10 ** samples[:, 0], samples[:, 1] * period
    ratio = samples[:, 1]
    hist, edges = np.histogram(ratio, bins=np.arange(1.2, 3.52, 0.02))
    results["period_ratio_mode"] = round(float(edges[np.argmax(hist)] + 0.01), 3)
    results["posterior_mass_near_published_ratio"] = round(
        float(np.mean(np.abs(ratio - truths["period_ratio"]) < 0.04)), 3
    )
    results |= {
        "posterior_median_68": summary,
        "mass_c_earth": [round(float(np.percentile(m_c, q)), 1) for q in (50, 16, 84)],
        "period_c_days": [round(float(np.percentile(p_c, q)), 3) for q in (50, 16, 84)],
        "published": {
            "mass_c_earth": float(published["pl_bmasse"]),
            "period_c_days": float(published["pl_orbper"]),
            "ecc_c": float(published["pl_orbeccen"]),
        },
    }
    bounds = CompanionPrior(cfg.prior).theta_bounds
    plot_posterior(
        samples,
        post.theta_names,
        LABELS,
        (bounds.low, bounds.high),
        truths,
        args.images / "kepler88_posterior.png",
    )
    plot_training(post.history, args.images / "kepler88_training.png")

    # 4. Posterior predictive: Kepler fit + forecast into the TESS era ---------
    observer = ObservationModel(cfg.observation)
    resid = timing_residuals(measured)
    pred = predictive_times(
        samples,
        post.theta_names,
        period,
        info.stellar_mass_msun,
        resid.ephemeris,
        observer.t_start,
        TESS_END_BJD,
        make_simulator(cfg.simulation.backend),
        args.draws,
        np.random.default_rng(1),
        match_until=float(measured.times_bjd.max()),
    )
    epochs = np.arange(pred.first_epoch, pred.first_epoch + pred.times.shape[1])
    kep = epochs <= measured.epochs.max() + 1
    plot_predictive_band(
        measured,
        resid.ephemeris,
        epochs[kep],
        pred.times[:, kep],
        args.images / "kepler88_predictive.png",
        title="Posterior predictive check on the Kepler data",
    )

    # 5. Posterior-guided TESS search ------------------------------------------
    tess = tess_guided_search(info, pred, info.depth, info.duration_days)
    searched = [(label, r) for label, _, r, _ in tess if r is not None]
    if searched:
        plot_guided_search(searched, args.images / "kepler88_tess_guided.png")
    extra = []
    tess_summary = []
    for label, segs, r, width in tess:
        if r is None:
            tess_summary.append(
                {
                    "season": label,
                    "transits": len(segs),
                    "guided": False,
                    "forecast_3sigma_h": round(width * 24, 1),
                }
            )
            continue
        mu_mean = float(np.mean([s.mu for s in segs]))
        e_mean = float(np.round((mu_mean - resid.ephemeris.t0_bjd) / period))
        lin = resid.ephemeris.t0_bjd + e_mean * resid.ephemeris.period_days
        detected = r.false_alarm_prob < 0.05
        tess_summary.append(
            {
                "season": label,
                "transits": len(segs),
                "guided": True,
                "forecast_3sigma_h": round(width * 24, 1),
                "best_offset_h": round(r.best_offset * 24, 2),
                "offset_err_h": round(r.offset_err * 24, 2),
                "delta_chi2": round(r.best_delta_chi2, 1),
                "false_alarm_prob": round(r.false_alarm_prob, 3),
                "detected": detected,
            }
        )
        if detected:
            extra.append(
                (
                    mu_mean + r.best_offset,
                    mu_mean + r.best_offset - lin,
                    r.offset_err,
                    "TESS season (guided stack)",
                )
            )
    results["tess_guided"] = tess_summary
    plot_predictive_band(
        measured,
        resid.ephemeris,
        epochs,
        pred.times,
        args.images / "kepler88_forecast.png",
        extra=extra,
        title="Forecast into the TESS era from Kepler-only posterior",
    )
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"figures written to {args.images}/")


if __name__ == "__main__":
    main()
