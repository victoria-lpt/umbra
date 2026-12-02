"""UI pages. Each page reads/writes `st.session_state` and calls library code.

State keys:
    info, koi, ephemeris, holczer, system  - set on the Target page
    measured, report                       - set on the Transits page
    samples, sample_names, period_b, check - set on the Hidden planet page
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from umbra.data.store import load_transit_times, save_transit_times
from umbra.domain import TransitTimes
from umbra.runrecord import peak_rss_mb, read_record
from umbra.timing.ephemeris import fit_linear_ephemeris, timing_residuals
from umbra.ui import charts

CACHE = Path("data/raw")
DATA_DIRS = (Path("examples/data"), Path("data/processed"))
EXAMPLE = {"planet": "KOI-142 b", "koi": "142.01"}
LABELS = {
    "log10_mass_c_earth": "log10 mass [M⊕]",
    "period_ratio": "period ratio P_c/P_b",
    "ecc_c": "eccentricity",
}


# --- cached library calls ----------------------------------------------------


@st.cache_data(show_spinner="Querying the NASA Exoplanet Archive…")
def _planet(name: str) -> Any:
    from umbra.data.archive import fetch_planet

    return fetch_planet(name, CACHE / "cache")


@st.cache_data(show_spinner=False)
def _system(host: str) -> list[dict[str, str]]:
    from umbra.data.archive import fetch_system

    return fetch_system(host, CACHE / "cache")


@st.cache_data(show_spinner="Fetching Holczer et al. 2016 transit times…")
def _holczer(koi: str) -> TransitTimes | None:
    from umbra.data.catalogs import holczer_transit_times

    try:
        return holczer_transit_times(koi, CACHE / "cache")
    except (LookupError, ConnectionError):
        return None


@st.cache_resource(show_spinner="Loading model…")
def _model(path: str) -> Any:
    from umbra.inference.npe import TrainedPosterior

    return TrainedPosterior.load(Path(path))


@st.cache_data(show_spinner=False)
def _simulate(params: tuple[float, ...], span: float, backend: str) -> np.ndarray | str:
    from umbra.domain import PlanetarySystem, PlanetParams, StarParams
    from umbra.simulation.nbody import UnstableSystemError, make_simulator

    p_b, m_star, m_b, e_b, m_c, ratio, e_c, w_c, mean_c, phase_b = params
    system = PlanetarySystem(
        StarParams(m_star),
        (
            PlanetParams(m_b, p_b, e_b, 0.0, phase_b),
            PlanetParams(m_c, p_b * ratio, e_c, np.radians(w_c), np.radians(mean_c)),
        ),
    )
    try:
        return make_simulator(backend).transit_times(system, span)
    except UnstableSystemError as exc:
        return str(exc)


def _ecsv_bytes(tt: TransitTimes, meta: dict[str, str]) -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.ecsv"
        save_transit_times(tt, path, meta=meta)
        return path.read_bytes()


def _need(key: str, page: str) -> bool:
    if key not in st.session_state:
        st.info(f"Start on the **{page}** page first.")
        return False
    return True


# --- sidebar -----------------------------------------------------------------


def sidebar() -> None:
    with st.sidebar:
        st.markdown("### 🌘 Umbra")
        st.caption("Hidden planets from transit timing variations")
        info = st.session_state.get("info")
        if info is not None:
            st.markdown(f"**Target:** {info.name}")
        measured = st.session_state.get("measured")
        if measured is not None:
            st.markdown(f"**Transits:** {len(measured)}")
        st.divider()
        st.caption(f"UI process peak memory: {peak_rss_mb():.0f} MB")


# --- 1. Target ---------------------------------------------------------------


def target() -> None:
    st.title("Target")
    st.write(
        "Look up a transiting planet. Archive names for Kepler systems are often the "
        "KOI alias, e.g. **KOI-142 b** for Kepler-88 b."
    )
    with st.form("target"):
        c1, c2 = st.columns([3, 1])
        name = c1.text_input("Planet (NASA Exoplanet Archive name)", EXAMPLE["planet"])
        koi = c2.text_input(
            "KOI (optional)",
            EXAMPLE["koi"],
            help="Used to fetch published Kepler transit times and a mean "
            "ephemeris. Archive periods can be osculating.",
        )
        submitted = st.form_submit_button("Look up", type="primary")
    if submitted:
        try:
            info = _planet(name.strip())
        except (LookupError, OSError) as exc:
            st.error(str(exc))
            return
        holczer = _holczer(koi.strip()) if koi.strip() else None
        eph = fit_linear_ephemeris(holczer) if holczer is not None else None
        st.session_state.update(
            info=info, koi=koi.strip(), holczer=holczer, ephemeris=eph, system=_system(info.host)
        )
        for key in ("measured", "report", "samples"):
            st.session_state.pop(key, None)

    info = st.session_state.get("info")
    if info is None:
        return
    eph = st.session_state.get("ephemeris")
    c = st.columns(5)
    c[0].metric(
        "Mean period" if eph else "Archive period",
        f"{(eph.period_days if eph else info.period_days):.4f} d",
    )
    c[1].metric("Depth", f"{info.depth * 1e6:.0f} ppm")
    c[2].metric("Duration", f"{info.duration_days * 24:.2f} h")
    c[3].metric("Star mass", f"{info.stellar_mass_msun:.2f} M☉")
    holczer = st.session_state.get("holczer")
    c[4].metric("Published Kepler transits", len(holczer) if holczer is not None else "–")
    if eph is not None and abs(eph.period_days - info.period_days) > 1e-3:
        st.warning(
            f"Archive period {info.period_days:.5f} d differs from the mean transit "
            f"spacing {eph.period_days:.5f} d (osculating value). Using the mean."
        )
    st.subheader(f"Known planets around {info.host}")
    st.dataframe(st.session_state["system"], width="stretch", hide_index=True)


# --- 2. Transits -------------------------------------------------------------


def transits() -> None:
    st.title("Transit times")
    if not _need("info", "Target"):
        return
    info = st.session_state["info"]
    load_tab, measure_tab = st.tabs(["Load measured times", "Measure from MAST"])

    with load_tab:
        files = sorted(p for d in DATA_DIRS if d.exists() for p in d.glob("*.ecsv"))
        choice = st.selectbox(
            "Saved file", files, format_func=str, index=None, placeholder="choose a file…"
        )
        upload = st.file_uploader("…or upload an ECSV from `umbra measure`", type="ecsv")
        if st.button("Load", disabled=choice is None and upload is None):
            if upload is not None:
                tmp = Path(CACHE / "uploads" / upload.name)
                tmp.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(upload.getvalue())
                choice = tmp
            if choice is not None:
                st.session_state.update(measured=load_transit_times(Path(choice)), report=None)

    with measure_tab:
        eph = st.session_state.get("ephemeris")
        if eph is None:
            st.warning(
                "No KOI ephemeris: measuring with the archive period (fine for non-TTV "
                "planets, unreliable for large TTVs)."
            )
        missions = st.multiselect("Missions", ["kepler", "tess"], default=["kepler"])
        c1, c2 = st.columns(2)
        search_h = c1.slider("TTV search half-width [h]", 2, 48, 24)
        thresh = c2.slider(
            "Detection threshold Δχ²",
            9,
            49,
            25,
            help="25 = 5σ. Lower finds more transits but more false ones.",
        )
        if st.button("Measure", type="primary"):
            _measure(info, eph, missions, search_h, thresh)

    measured: TransitTimes | None = st.session_state.get("measured")
    if measured is None or len(measured) < 2:
        return
    resid = timing_residuals(measured)
    c = st.columns(4)
    c[0].metric("Transits", len(measured))
    c[1].metric("Median timing error", f"{np.median(measured.sigma_days) * 1440:.1f} min")
    c[2].metric("TTV peak-to-peak", f"{np.ptp(resid.oc_days) * 24:.1f} h")
    c[3].metric("Span", f"{np.ptp(measured.times_bjd) / 365.25:.1f} yr")
    series = [("measured", measured)]
    holczer = st.session_state.get("holczer")
    if holczer is not None and st.toggle("Overlay published (Holczer et al. 2016)", True):
        series.append(("published (Holczer 2016)", holczer))
    st.plotly_chart(charts.oc_figure(series, resid.ephemeris), width="stretch")

    report = st.session_state.get("report")
    if report:
        by_epoch = {m.epoch: m for m in report.transits}
        epoch = st.select_slider("Inspect a transit (epoch)", options=sorted(by_epoch))
        m = by_epoch[epoch]
        st.caption(
            f"{m.mission.value} {m.label}: mid-time ±{m.fit.tc_err * 1440:.1f} min, "
            f"Δχ² {m.fit.delta_chi2:.0f}"
        )
        st.plotly_chart(charts.transit_figure(m.time, m.flux, m.flux_err, m.fit), width="stretch")
    st.download_button(
        "Download transit times (ECSV)",
        _ecsv_bytes(
            measured, {"planet": info.name, "stellar_mass_msun": str(info.stellar_mass_msun)}
        ),
        file_name=f"{info.name.replace(' ', '_')}.ecsv",
    )


def _measure(info: Any, eph: Any, missions: list[str], search_h: int, thresh: int) -> None:
    from umbra.data.lightcurves import MeasurementReport, measure_mission
    from umbra.data.store import merge
    from umbra.domain import LinearEphemeris, Mission

    eph = eph or LinearEphemeris(info.t0_bjd, info.period_days, 0.0, 0.0)
    combined = MeasurementReport()
    parts = []
    with st.status("Downloading (cached) and measuring light curves…", expanded=True) as status:
        for name in missions:
            st.write(f"{name}: searching every predicted transit…")
            rep = measure_mission(
                info.coord,
                Mission(name),
                eph,
                info.duration_days,
                info.depth,
                CACHE / "lightcurves",
                search_days=search_h / 24,
                min_delta_chi2=float(thresh),
            )
            tt = rep.to_transit_times()
            st.write(
                f"{name}: **{len(tt)}** measured of {rep.n_predicted} predicted "
                f"({rep.n_weak} below threshold, {rep.n_no_coverage} partial)"
            )
            combined.transits += rep.transits
            if len(tt):
                parts.append(tt)
        status.update(label="Measurement finished", state="complete")
    if parts:
        st.session_state.update(measured=merge(*parts), report=combined)
    else:
        st.error("No transits passed the threshold.")


# --- 3. Hidden planet --------------------------------------------------------


def hidden_planet() -> None:
    st.title("Hidden planet")
    if not _need("measured", "Transits"):
        return
    measured: TransitTimes = st.session_state["measured"]
    info = st.session_state["info"]
    models = sorted(p for p in Path("models").glob("**/*.pt") if not p.stem.startswith("round"))
    if not models:
        st.warning("No trained models in `models/`. See the **Models** page.")
        return
    model_path = st.selectbox("Model", models, format_func=str)
    record = read_record(model_path)
    calib = record.get("calibration") or {}
    if calib.get("passed"):
        st.success(
            "Calibration gate passed: credible intervals are trustworthy on held-out simulations.",
            icon=":material/verified:",
        )
    else:
        why = "not validated yet" if not calib else "failed: " + "; ".join(calib["problems"][:3])
        st.error(f"Calibration gate {why}.", icon=":material/gpp_bad:")
    override = not calib.get("passed") and st.checkbox("Run anyway (results may be overconfident)")

    from umbra.config import default_config_path, load_config

    config_path = Path(record.get("config_file") or default_config_path())
    cfg = load_config(config_path)
    c1, c2 = st.columns(2)
    m_star = c1.number_input("Stellar mass [M☉]", 0.1, 3.0, float(info.stellar_mass_msun))
    n = c2.select_slider("Posterior samples", [1000, 2000, 5000, 10000], 5000)
    run_check = st.checkbox(
        "Physics check: refit each period-ratio family with the exact N-body likelihood "
        "(recommended; about a minute)",
        value=True,
    )
    jitter = st.checkbox(
        "Allow for underestimated error bars (fit an extra timing error, 'jitter')",
        value=False,
        disabled=not run_check,
    )
    if st.button(
        "Infer hidden planet", type="primary", disabled=not (calib.get("passed") or override)
    ):
        from umbra.inference.apply import encode_observation

        try:
            rows, ctx, period = encode_observation(measured, cfg, m_star)
        except ValueError as exc:
            st.error(f"This model can't be applied to this target: {exc}")
            return
        post = _model(str(model_path))
        samples = post.sample(rows, ctx, n=n, seed=0)
        st.session_state.update(
            samples=samples,
            sample_names=post.theta_names,
            period_b=period,
            cfg_path=str(config_path),
            model_path=str(model_path),
        )
        st.session_state.pop("check", None)
        if run_check:
            _run_check(measured, samples, post.theta_names, m_star, cfg, jitter)

    samples = st.session_state.get("samples")
    if samples is None:
        return
    names = list(st.session_state["sample_names"])
    period = st.session_state["period_b"]
    check = st.session_state.get("check")
    if check is not None:
        _show_check(check, period)
    elif st.button("Run physics check"):
        _run_check(measured, samples, names, m_star, cfg, jitter)
        st.rerun()
    st.subheader("Network posterior (fast first guess)")
    st.caption(
        "The network's draws, before the physics check. They can mix several "
        "period-ratio families; the check above says which one the data support."
    )
    m_c = 10 ** samples[:, names.index("log10_mass_c_earth")]
    p_c = samples[:, names.index("period_ratio")] * period
    c = st.columns(3)
    c[0].metric(
        "Hidden-planet mass",
        f"{np.median(m_c):.0f} M⊕",
        f"68%: {np.percentile(m_c, 16):.0f}–{np.percentile(m_c, 84):.0f}",
        delta_color="off",
    )
    c[1].metric(
        "Hidden-planet period",
        f"{np.median(p_c):.2f} d",
        f"68%: {np.percentile(p_c, 16):.2f}–{np.percentile(p_c, 84):.2f}",
        delta_color="off",
    )
    e_c = samples[:, names.index("ecc_c")]
    c[2].metric(
        "Eccentricity",
        f"{np.median(e_c):.3f}",
        f"68%: {np.percentile(e_c, 16):.3f}–{np.percentile(e_c, 84):.3f}",
        delta_color="off",
    )

    others = [r for r in st.session_state.get("system", []) if r["pl_name"] != info.name]
    compare = st.selectbox(
        "Compare with a known planet",
        [None, *others],
        format_func=lambda r: "none" if r is None else f"{r['pl_name']} ({r['discoverymethod']})",
    )
    truths: dict[str, float] = {}
    if compare is not None:
        truths = {
            "log10_mass_c_earth": float(np.log10(float(compare["pl_bmasse"]))),
            "period_ratio": float(compare["pl_orbper"]) / period,
            "ecc_c": float(compare["pl_orbeccen"] or "nan"),
        }
    from umbra.config import load_config as _load
    from umbra.simulation.prior import CompanionPrior

    bounds = CompanionPrior(_load(Path(st.session_state["cfg_path"])).prior).theta_bounds
    st.plotly_chart(
        charts.posterior_figure(samples, names, LABELS, (bounds.low, bounds.high), truths),
        width="stretch",
    )

    with st.expander("Posterior predictive check (simulate TTVs from posterior draws)"):
        draws = st.slider("Draws", 20, 300, 100, 20)
        end_year = st.slider("Forecast until year", 2013, 2030, 2013)
        if st.button("Run predictive check"):
            _predictive(measured, samples, tuple(names), period, m_star, cfg, draws, end_year)


def _run_check(
    measured: TransitTimes, samples: Any, names: Any, m_star: float, cfg: Any, jitter: bool
) -> None:
    import os

    from umbra.inference.check import physics_check

    with st.spinner("Physics check: exact N-body fit of each period-ratio family…"):
        st.session_state["check"] = physics_check(
            measured, names, m_star, cfg, samples, workers=os.cpu_count() or 1, jitter=jitter
        )


VERDICT_STYLE = {
    "confirmed": (st.success, ":material/verified:"),
    "ambiguous": (st.warning, ":material/help:"),
    "poor fit": (st.error, ":material/report:"),
}


def _show_check(res: Any, period: float) -> None:
    """Verdict, per-family table and best-fit companion of the physics check."""
    from umbra.inference.check import Verdict, best_family, explain

    st.subheader("Physics check")
    show, icon = VERDICT_STYLE[res.verdict.value]
    show(f"**Verdict: {explain(res)}**", icon=icon)
    st.dataframe(
        [
            {
                "family": f.name,
                "network share": f"{f.network_fraction:.1%}",
                "χ² (exact fit)": round(f.chi2, 1) if np.isfinite(f.chi2) else None,
                "status": f.status.value,
                **({"jitter [min]": round(f.jitter_minutes, 2)} if res.jitter else {}),
            }
            for f in res.families
        ],
        hide_index=True,
    )
    best = best_family(res)
    idx = {n: i for i, n in enumerate(res.names)}
    th = best.theta
    assert th is not None  # the best family always has a fit
    c = st.columns(4)
    c[0].metric("Best-fit mass", f"{10 ** th[idx['log10_mass_c_earth']]:.1f} M⊕")
    c[1].metric("Best-fit period", f"{th[idx['period_ratio']] * period:.3f} d")
    c[2].metric("Best-fit eccentricity", f"{th[idx['ecc_c']]:.3f}")
    c[3].metric(
        "χ²",
        f"{best.chi2:.1f}",
        f"{res.n_transits} transits, ~{res.dof} expected",
        delta_color="off",
    )
    if res.residual_fap is not None:
        st.caption(
            f"Periodic pattern left in the best fit's residuals: false-alarm probability "
            f"{res.residual_fap:.2g} (below 0.001 means a signal the model misses; "
            f"large means the residuals look like noise)."
        )
    if res.verdict is Verdict.POOR_FIT:
        st.caption(
            "Shown for reference only: this fit misses the data, so do not quote it as a "
            "detection. The data likely contain something the two-planet simulator lacks."
        )
    elif res.verdict is Verdict.CONFIRMED:
        st.caption(
            "These are point estimates. For error bars, run MCMC from the report "
            "(`examples/mcmc_from_check.py`)."
        )
    st.caption(
        f"χ² measures the distance between model and measured transit times in units of the "
        f"error bars; pure noise gives about {res.dof}. A family is excluded when its χ² is "
        f"worse than the best by more than {res.delta_chi2:g}."
    )
    st.download_button(
        "Download check report (JSON)",
        json.dumps(res.to_dict(), indent=2),
        file_name="physics_check.json",
        mime="application/json",
    )


def _predictive(
    measured: TransitTimes,
    samples: Any,
    names: tuple[str, ...],
    period: float,
    m_star: float,
    cfg: Any,
    draws: int,
    end_year: int,
) -> None:
    from umbra.inference.predict import predictive_times
    from umbra.simulation.nbody import make_simulator
    from umbra.simulation.observe import ObservationModel

    resid = timing_residuals(measured)
    t_ref = ObservationModel(cfg.observation).t_start
    t_end = max(2451544.5 + (end_year + 1 - 2000) * 365.25, float(np.max(measured.times_bjd)) + 10)
    with st.spinner(f"Simulating {draws} systems ({cfg.simulation.backend})…"):
        pred = predictive_times(
            samples,
            names,
            period,
            m_star,
            resid.ephemeris,
            t_ref,
            t_end,
            make_simulator(cfg.simulation.backend),
            draws,
            np.random.default_rng(1),
            match_until=float(np.max(measured.times_bjd)),
        )
    epochs = np.arange(pred.first_epoch, pred.first_epoch + pred.times.shape[1])
    st.plotly_chart(
        charts.predictive_figure(measured, resid.ephemeris, epochs, pred.times),
        width="stretch",
    )


# --- 4. Simulator playground -------------------------------------------------


def playground() -> None:
    st.title("Simulator playground")
    st.write(
        "Move the sliders to see how a hidden planet shapes the transit timing of the "
        "planet you can see. Strong TTVs appear near period ratios 2:1, 3:2, 4:3…"
    )
    st.caption(
        "Starts from Kepler-88 c's published mass, period ratio and eccentricity. Its orbital "
        "angles aren't published, so the curve's exact shape and size differ from the real "
        "data; finding them is the Hidden planet page's job."
    )
    kepler88 = {
        "pg_pb": 10.95,
        "pg_mb": 0.98,
        "pg_eb": 0.0,
        "pg_mc": 2.33,
        "pg_ratio": 2.033,
        "pg_ec": 0.057,
        "pg_wc": 120,
        "pg_mean": 230,
        "pg_mstar": 0.99,
        "pg_years": 4,
    }
    for key, value in kepler88.items():  # defaults live only in session state
        st.session_state.setdefault(key, value)
    if st.button("Kepler-88 c-like settings"):
        st.session_state.update(kepler88)
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Visible planet**")
        p_b = st.slider("Period [d]", 1.0, 60.0, step=0.05, key="pg_pb")
        m_b = 10 ** st.slider("log10 mass [M⊕]", 0.0, 2.5, step=0.01, key="pg_mb")
        e_b = st.slider("Eccentricity", 0.0, 0.3, step=0.01, key="pg_eb")
        st.markdown("**Hidden planet**")
        m_c = 10 ** st.slider("log10 mass [M⊕] ", -0.5, 3.5, step=0.01, key="pg_mc")
        ratio = st.slider("Period ratio P_c/P_b", 1.1, 5.0, step=0.001, key="pg_ratio")
        e_c = st.slider("Eccentricity ", 0.0, 0.5, step=0.005, key="pg_ec")
        w_c = st.slider("Argument of pericentre [deg]", 0, 359, key="pg_wc")
        mean_c = st.slider("Phase (mean anomaly) [deg]", 0, 359, key="pg_mean")
        st.markdown("**Setup**")
        m_star = st.slider("Star mass [M☉]", 0.3, 2.0, step=0.01, key="pg_mstar")
        years = st.slider("Time span [years]", 1, 16, key="pg_years")
        backends = ["ttvfast", "rebound"]
        try:
            import ttvfast  # noqa: F401
        except ImportError:
            backends = ["rebound"]
        backend = st.radio("N-body backend", backends, horizontal=True)
    with right:
        times = _simulate(
            (p_b, m_star, m_b, e_b, m_c, ratio, e_c, w_c, mean_c, 0.0), years * 365.25, backend
        )
        if isinstance(times, str):
            st.error(
                f"Unstable configuration ({times}). Move the planets apart or reduce "
                "masses/eccentricities."
            )
            return
        times = times + 2454953.5  # start at the beginning of Kepler, for the time axis
        n = np.arange(len(times))
        oc = times - np.polyval(np.polyfit(n, times, 1), n)
        j = max(2, round(ratio / (ratio - 1)))
        super_period = 1 / abs(j / (p_b * ratio) - (j - 1) / p_b)
        c = st.columns(3)
        c[0].metric("TTV peak-to-peak", f"{np.ptp(oc) * 24 * 60:.1f} min")
        c[1].metric(f"Nearest {j}:{j - 1} resonance", f"Δ = {ratio / (j / (j - 1)) - 1:+.3f}")
        c[2].metric("Super-period", f"{super_period:.0f} d" if super_period < 1e5 else "∞")
        st.plotly_chart(charts.ttv_curve_figure(times), width="stretch")
        st.caption(
            f"{len(times)} transits simulated with {backend}. Linear ephemeris removed, "
            "as for real data."
        )


# --- 5. Models ---------------------------------------------------------------


def models_page() -> None:
    st.title("Models")
    models = sorted(p for p in Path("models").glob("**/*.pt") if not p.stem.startswith("round"))
    if models:
        model_path = st.selectbox("Trained model", models, format_func=str)
        rec = read_record(model_path)
        if not rec:
            st.warning("No run record (trained before run records existed).")
        else:
            tr, data, git = rec.get("training", {}), rec.get("data", {}), rec.get("git", {})
            c = st.columns(5)
            c[0].metric("Training systems", f"{data.get('n_systems', 0):,}")
            c[1].metric(
                "Epochs",
                tr.get("epochs", "–"),
                f"best {tr.get('best_epoch', '–')}",
                delta_color="off",
            )
            c[2].metric("Training time", f"{tr.get('seconds', 0) / 60:.1f} min")
            c[3].metric("Peak RAM (training)", f"{tr.get('peak_rss_mb', 0):.0f} MB")
            commit = (git.get("commit") or "")[:7] + (" (dirty)" if git.get("dirty") else "")
            c[4].metric("Git commit", commit or "–")
            method = rec.get("method", "Amortized NPE (one network for any system in the prior)")
            st.caption(f"Method: {method}")
            rounds = rec.get("rounds")
            if rounds:
                st.markdown("**Sequential rounds**")
                st.dataframe(
                    [
                        {
                            "round": r["round"],
                            "kept / simulated": f"{r['accepted']:,} / {r['simulated']:,}",
                            "acceptance": f"{r['acceptance']:.1%}",
                            "training systems": f"{r['training_systems']:,}",
                            "epochs": r["epochs"],
                            "minutes": round(r["seconds"] / 60, 1),
                            "period ratio 16/50/84%": " / ".join(
                                f"{v:.3f}" for v in r["quantiles_16_50_84"]["period_ratio"]
                            ),
                        }
                        for r in rounds
                    ],
                    hide_index=True,
                    width="stretch",
                )
            calib = rec.get("calibration")
            if calib:
                scope = calib.get("scope", "global (whole prior)")
                (st.success if calib["passed"] else st.error)(
                    "Calibration gate "
                    + ("passed" if calib["passed"] else "failed")
                    + f" on {calib['n_test']} held-out simulations, {scope}."
                )
                curve = calib.get("curve") or {
                    "levels": calib["levels"],
                    "coverage": calib["coverage"],
                }
                st.plotly_chart(
                    charts.coverage_figure(curve["levels"], curve["coverage"]),
                    width="stretch",
                )
            else:
                st.info("Not validated yet: run `umbra validate` (command below).")
            if st.toggle("Show training curve (loads the model)"):
                st.plotly_chart(
                    charts.training_figure(_model(str(model_path)).history),
                    width="stretch",
                )
            with st.expander("Full run record (JSON)"):
                st.code(json.dumps(rec, indent=2), language="json")
    else:
        st.info("No trained models yet.")

    st.subheader("Train a new model")
    st.write(
        "Simulation and training run from the terminal so they can't block the UI. "
        "Progress and ETA are printed per chunk and per epoch."
    )
    configs = sorted(Path("configs").glob("*.yaml"))
    cfg = st.selectbox("Config", configs, format_func=str)
    name = Path(str(cfg)).stem
    buf = io.StringIO()
    buf.write(f"uv run umbra simulate --config {cfg}\n")
    buf.write(f"uv run umbra simulate --config {cfg} --n 300 --seed 1001   # test set\n")
    buf.write(f"uv run umbra train data/simulations/<sims file> --config {cfg}\n")
    buf.write(
        f"uv run umbra validate models/{name}/posterior.pt "
        f"data/simulations/sims_300_seed1001.npz --config {cfg}"
    )
    st.code(buf.getvalue(), language="bash")
