"""Local web server for the UI (`ttvcompanion ui`). Requires the [ui] extra.

One analysis at a time (a local, single-user tool): the state lives in memory
and long tasks run one by one in a background thread, polled by the page.
Every endpoint calls the same library functions as the CLI.
"""

from __future__ import annotations

import json
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ttvcompanion.data.store import load_transit_times, save_transit_times
from ttvcompanion.domain import TransitTimes
from ttvcompanion.inference.check import JointFit
from ttvcompanion.runrecord import read_record
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris
from ttvcompanion.ui import analysis as payload

STATIC = Path(__file__).parent / "static"
CACHE = Path("data/raw")
DATA_DIRS = (Path("examples/data"), Path("data/processed"))
EXAMPLE = {"planet": "KOI-142 b", "koi": "142.01", "file": "examples/data/kepler88b.ecsv"}

app = FastAPI(title="TTV Companion Finder", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, dict[str, Any]] = {}
S: dict[str, Any] = {}  # the analysis state


def reset(keys: tuple[str, ...]) -> None:
    for k in keys:
        S.pop(k, None)


DOWNSTREAM = (
    "samples",
    "names",
    "check",
    "fit",
    "model",
    "forecast",
    "m_star",
    "cfg_path",
    "n",
    "report_file",
    "jitter",
    "candidate_orbits",
)
HISTORY = Path("data/ui_history")  # one folder per finished search (gitignored)


def _check_out() -> dict[str, Any]:
    """The current result as JSON: a family check or a joint fit."""
    out = payload.result_payload(S["check"], S["period_b"], bool(S.get("jitter")))
    # known candidate orbits for the possible extra planet (from research, not the check)
    out["extra_planet"]["candidates"] = S.get("candidate_orbits")
    return out


def _keep_previous() -> None:
    """Before a new result replaces the current one, keep it for comparison."""
    if S.get("check") is not None and S.get("fit") is not None:
        c = _check_out()
        comp = dict(c.get("companion") or {})
        planets = S["fit"]["system"]["planets"]
        if comp and len(planets) > 1:  # same kind of period as the current result: osculating
            comp["period_days"] = planets[1]["P"]
        model = S.get("model")
        label = Path(model).parent.name if model else Path(S.get("report_file") or "report").stem
        S["previous"] = {
            "label": label,
            "verdict": c["verdict"],
            "companion": comp or None,
            "oc_min": S["fit"]["oc_min"],
        }


def _refit(tt: TransitTimes, res: Any, m_star: float, cfg: Any) -> dict[str, Any] | None:
    """Model curves of a result (family check or joint fit) for the timeline."""
    if isinstance(res, JointFit):
        return payload.joint_best_fit(tt, S["companion"], res, m_star, cfg)
    return payload.best_fit(tt, res, m_star, cfg)


def _save_history() -> None:
    """Save the finished search so it can be reopened after a restart."""
    import datetime

    info, tt, res = S.get("info"), S.get("measured"), S.get("check")
    if info is None or tt is None or res is None:
        return
    now = datetime.datetime.now()
    base = HISTORY / f"{now:%Y%m%d-%H%M%S}_{info.name.replace(' ', '_')}"
    d, n = base, 1
    while d.exists():  # two results in the same second must not overwrite each other
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    d.mkdir(parents=True)
    save_transit_times(tt, d / "transits.ecsv", meta={"planet": info.name})
    joint = S.get("companion") is not None and isinstance(res, JointFit)
    if joint:  # a joint fit: keep the companion's times with it
        save_transit_times(S["companion"], d / "companion.ecsv", meta={"planet": "companion"})
    (d / ("joint.json" if joint else "check.json")).write_text(json.dumps(res.to_dict(), indent=2))
    if S.get("samples") is not None:
        np.save(d / "samples.npy", S["samples"])
    out = _check_out()
    c = out.get("companion") or {}
    fit = S.get("fit")
    if c and fit and len(fit["system"]["planets"]) > 1:  # osculating, as shown in the UI
        c["period_days"] = fit["system"]["planets"][1]["P"]
    meta = {
        "when": now.isoformat(timespec="seconds"),
        "planet": info.name,
        "koi": S.get("koi", ""),
        "source": S.get("source", ""),
        "model": S.get("model"),
        "names": list(S["names"]) if S.get("names") is not None else None,
        "cfg_path": S.get("cfg_path"),
        "m_star": S.get("m_star"),
        "n": S.get("n"),
        "kind": "joint" if joint else "families",
        "companion_source": S.get("companion_source") if joint else None,
        "jitter": bool(S.get("jitter")),
        "verdict": out["verdict"],
        "best": out.get("best"),
        "extra_planet": res.extra_planet.value,
        "mass_earth": c.get("mass_earth"),
        "period_days": c.get("period_days"),
    }
    if S.get("candidate_orbits"):
        meta["candidate_orbits"] = S["candidate_orbits"]
    (d / "meta.json").write_text(json.dumps(meta, indent=2))


# --- jobs --------------------------------------------------------------------


def _submit(kind: str, fn: Any, *args: Any) -> dict[str, str]:
    jid = uuid.uuid4().hex[:8]
    job: dict[str, Any] = {"id": jid, "kind": kind, "status": "running", "log": [], "error": None}
    _jobs[jid] = job

    def run() -> None:
        try:
            fn(job, *args)
            job["status"] = "done"
        except Exception as exc:  # surfaced to the page, not swallowed
            job["status"], job["error"] = "error", f"{type(exc).__name__}: {exc}"

    _pool.submit(run)
    return {"job": jid}


@app.get("/api/jobs/{jid}")
def job_status(jid: str) -> dict[str, Any]:
    if jid not in _jobs:
        raise HTTPException(404, "unknown job")
    return _jobs[jid]


# --- pages and state ---------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """The page, with CSS/JS links stamped by modification time so updates are never cached."""
    html = (STATIC / "index.html").read_text()
    for name in ("app.css", "app.js"):
        stamp = int((STATIC / name).stat().st_mtime)
        html = html.replace(f"/static/{name}", f"/static/{name}?v={stamp}")
    return html


@app.get("/vendor/plotly.min.js")
def plotly_js() -> FileResponse:
    import plotly

    return FileResponse(Path(plotly.__file__).parent / "package_data" / "plotly.min.js")


@app.get("/api/state")
def state_endpoint() -> dict[str, Any]:
    return state()


def state() -> dict[str, Any]:
    """The whole analysis as JSON (undecorated, so it stays typed without the [ui] extra)."""
    out: dict[str, Any] = {"busy": any(j["status"] == "running" for j in _jobs.values())}
    info = S.get("info")
    if info is not None:
        out["target"] = {
            "name": info.name,
            "host": info.host,
            "period": info.period_days,
            "depth_ppm": info.depth * 1e6,
            "duration_h": info.duration_days * 24,
            "mstar": info.stellar_mass_msun,
            "koi": S.get("koi", ""),
            "system": S.get("system", []),
            "look": S.get("look", {}),
        }
    tt: TransitTimes | None = S.get("measured")
    if tt is not None and len(tt) > 1:
        tp = payload.transits_payload(tt)
        tp["source"] = S.get("source", "")
        out["transits"] = tp
        if S.get("holczer") is not None:
            out["published"] = payload.oc_against(S["holczer"], tt)
        fit = S.get("fit")
        resid = np.array(fit["resid_min"] if fit else tp["oc_min"], dtype=float)
        out["periodogram"] = payload.periodogram(
            tt.times_bjd, resid, np.array(tp["sigma_min"]), tp["period"]
        )
        out["periodogram"]["of"] = "residuals" if fit else "raw"
    ct: TransitTimes | None = S.get("companion")
    if ct is not None and len(ct) > 1:
        cp = payload.transits_payload(ct)
        cp["source"] = S.get("companion_source", "")
        out["companion_transits"] = cp
    if S.get("check") is not None:
        out["check"] = _check_out()
        out["fit"] = S.get("fit")
    if S.get("samples") is not None:
        from ttvcompanion.config import load_config
        from ttvcompanion.simulation.prior import CompanionPrior

        b = CompanionPrior(load_config(Path(S["cfg_path"])).prior).theta_bounds
        out["corner"] = payload.corner_payload(S["samples"], list(S["names"]), (b.low, b.high))
    if S.get("samples") is not None:
        out["posterior"] = payload.posterior_summary(S["samples"], list(S["names"]), S["period_b"])
    if S.get("previous") is not None:
        out["previous"] = S["previous"]
    if S.get("forecast") is not None:
        out["forecast"] = S["forecast"]
    out["run"] = {
        k: S.get(k)
        for k in ("model", "cfg_path", "m_star", "n", "report_file")
        if S.get(k) is not None
    }
    return out


# --- step 1: star ------------------------------------------------------------


def _star_look(host: str) -> dict[str, Any]:
    """Star temperature and radius, planet radii: only for drawing (cached; empty if offline)."""
    import csv
    import io
    import urllib.parse

    from ttvcompanion.data.archive import TAP_URL
    from ttvcompanion.data.http import cached_get

    query = f"select pl_name,pl_rade,st_teff,st_rad from pscomppars where hostname = '{host}'"
    url = f"{TAP_URL}?{urllib.parse.urlencode({'query': query, 'format': 'csv'})}"
    try:
        rows = list(csv.DictReader(io.StringIO(cached_get(url, CACHE / "cache", accept="pl_name"))))
    except (OSError, ValueError):
        return {}

    def num(x: str | None) -> float | None:
        try:
            return float(x) if x else None
        except ValueError:
            return None

    first = rows[0] if rows else {}
    return {
        "teff": num(first.get("st_teff")),
        "radius_rsun": num(first.get("st_rad")),
        "planet_radius_earth": {r["pl_name"]: num(r.get("pl_rade")) for r in rows},
    }


def _set_target(name: str, koi: str) -> None:
    from ttvcompanion.data.archive import fetch_planet, fetch_system
    from ttvcompanion.data.catalogs import holczer_transit_times

    try:
        info = fetch_planet(name.strip(), CACHE / "cache")
    except (LookupError, OSError) as exc:
        raise HTTPException(404, str(exc)) from exc
    holczer = None
    if koi.strip():
        try:
            holczer = holczer_transit_times(koi.strip(), CACHE / "cache")
        except (LookupError, ConnectionError):
            holczer = None
    with _lock:
        S.clear()
        S.update(
            info=info,
            koi=koi.strip(),
            holczer=holczer,
            system=fetch_system(info.host, CACHE / "cache"),
        )
        S["ephemeris"] = fit_linear_ephemeris(holczer) if holczer is not None else None
    look = _star_look(info.host)  # outside the lock: may hit the network once
    S["look"] = look


@app.get("/api/planet")
def planet(name: str, koi: str = "") -> dict[str, Any]:
    _set_target(name, koi)
    return state()


@app.post("/api/example")
def example() -> dict[str, Any]:
    _set_target(EXAMPLE["planet"], EXAMPLE["koi"])
    S.update(measured=load_transit_times(Path(EXAMPLE["file"])), source=EXAMPLE["file"])
    return state()


# --- step 2: transit times ---------------------------------------------------


@app.get("/api/files")
def files() -> dict[str, list[str]]:
    return {
        "transits": [str(p) for d in DATA_DIRS if d.exists() for p in sorted(d.glob("*.ecsv"))],
        "reports": [str(p) for p in sorted(Path("examples/data").glob("*_check.json"))],
        "configs": [str(p) for p in sorted(Path("configs").glob("*.yaml"))],
    }


class Source(BaseModel):
    path: str | None = None
    text: str | None = None
    name: str | None = None


@app.post("/api/transits")
def transits(src: Source) -> dict[str, Any]:
    if S.get("info") is None:
        raise HTTPException(400, "Choose a star first.")
    tt, path = _read_source(src)
    reset((*DOWNSTREAM, "previous"))
    S.update(measured=tt, source=str(path))
    return state()


def _read_source(src: Source) -> tuple[TransitTimes, Path]:
    if src.text is not None:
        up = CACHE / "uploads" / Path(src.name or "upload.ecsv").name
        up.parent.mkdir(parents=True, exist_ok=True)
        up.write_text(src.text)
        path = up
    elif src.path:
        path = Path(src.path)
    else:
        raise HTTPException(400, "No file given.")
    try:
        return load_transit_times(path), path
    except Exception as exc:
        raise HTTPException(400, f"Could not read {path.name}: {exc}") from exc


class Companion(Source):
    clear: bool = False


@app.post("/api/companion")
def companion(src: Companion) -> dict[str, Any]:
    """Transit times of the companion too (it transits): the search then fits both planets."""
    if S.get("measured") is None:
        raise HTTPException(400, "Load the transit times of the visible planet first.")
    if src.clear:
        reset((*DOWNSTREAM, "previous", "companion", "companion_source"))
        return state()
    ct, path = _read_source(src)
    if len(ct) < 2:
        raise HTTPException(400, "The companion needs at least two transit times.")
    p_b = fit_linear_ephemeris(S["measured"]).period_days
    p_c = fit_linear_ephemeris(ct).period_days
    if abs(p_c / p_b - 1) < 0.02:
        raise HTTPException(
            400, f"These look like the same planet's transits (period {p_c:.2f} d vs {p_b:.2f} d)."
        )
    reset((*DOWNSTREAM, "previous"))
    S.update(companion=ct, companion_source=str(path))
    return state()


class Measure(BaseModel):
    missions: list[str] = ["kepler"]
    search_h: float = 24
    thresh: float = 25


def _measure(job: dict[str, Any], req: Measure) -> None:
    from ttvcompanion.data.lightcurves import MeasurementReport, measure_mission
    from ttvcompanion.data.store import merge
    from ttvcompanion.domain import LinearEphemeris, Mission

    info = S["info"]
    eph = S.get("ephemeris") or LinearEphemeris(info.t0_bjd, info.period_days, 0.0, 0.0)
    combined, parts = MeasurementReport(), []
    for name in req.missions:
        job["log"].append(f"{name}: downloading (cached) and searching every predicted transit…")
        rep = measure_mission(
            info.coord,
            Mission(name),
            eph,
            info.duration_days,
            info.depth,
            CACHE / "lightcurves",
            search_days=req.search_h / 24,
            min_delta_chi2=req.thresh,
        )
        tt = rep.to_transit_times()
        job["log"].append(
            f"{name}: {len(tt)} measured of {rep.n_predicted} predicted "
            f"({rep.n_weak} below threshold, {rep.n_no_coverage} partial)"
        )
        combined.transits += rep.transits
        if len(tt):
            parts.append(tt)
    if not parts:
        raise RuntimeError("No transits passed the threshold.")
    reset((*DOWNSTREAM, "previous"))
    S.update(measured=merge(*parts), report=combined, source="measured from MAST")


@app.post("/api/measure")
def measure(req: Measure) -> dict[str, str]:
    if S.get("info") is None:
        raise HTTPException(400, "Choose a star first.")
    return _submit("measure", _measure, req)


@app.get("/api/download/transits.ecsv")
def download_transits() -> Response:
    tt = S.get("measured")
    if tt is None:
        raise HTTPException(404, "No transit times loaded.")
    info = S["info"]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.ecsv"
        save_transit_times(
            tt, p, meta={"planet": info.name, "stellar_mass_msun": str(info.stellar_mass_msun)}
        )
        body = p.read_bytes()
    name = info.name.replace(" ", "_") + ".ecsv"
    return Response(
        body,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


# --- step 3: model and physics check -----------------------------------------


def _model_paths() -> list[Path]:
    return sorted(p for p in Path("models").glob("**/*.pt") if not p.stem.startswith("round"))


def _model_name(p: Path) -> str:
    """models/kepler88/tsnpe/posterior.pt -> 'kepler88 · tsnpe'."""
    parts = p.relative_to("models").parent.parts if p.is_relative_to("models") else p.parent.parts
    return " · ".join(parts) or p.stem


def _suits(cfg: Any, tt: TransitTimes | None, m_star: float | None) -> tuple[bool | None, str]:
    """Whether a model's training range covers the loaded star (None = nothing loaded)."""
    if tt is None or len(tt) < 2:
        return None, ""
    period = fit_linear_ephemeris(tt).period_days
    lo, hi = cfg.prior.transiting_period_days
    if not lo <= period <= hi:
        return False, f"trained for periods {lo:g}–{hi:g} d; this planet has {period:.2f} d"
    if len(tt) > cfg.observation.max_transits:
        return (
            False,
            f"trained on at most {cfg.observation.max_transits} transits; this star has {len(tt)}",
        )
    if m_star is not None:
        slo, shi = cfg.prior.stellar_mass_msun
        if not slo <= m_star <= shi:
            return (
                False,
                f"trained for star masses {slo:g}–{shi:g} M☉; this star is {m_star:.2f} M☉",
            )
    return True, "covers this star"


@app.get("/api/models")
def models() -> list[dict[str, Any]]:
    from ttvcompanion.config import default_config_path, load_config

    tt: TransitTimes | None = S.get("measured")
    info = S.get("info")
    m_star = float(info.stellar_mass_msun) if info is not None else None
    out = []
    for p in _model_paths():
        rec = read_record(p)
        calib = rec.get("calibration") or {}
        cfg_path = Path(rec.get("config_file") or default_config_path())
        try:
            cfg = load_config(cfg_path)
            suits, why = _suits(cfg, tt, m_star)
            ranges = {
                "period_days": list(cfg.prior.transiting_period_days),
                "ratio": list(cfg.prior.period_ratio),
                "log10_mass": list(cfg.prior.log10_mass_earth),
            }
        except (OSError, ValueError) as exc:
            suits, why, ranges = False, f"config unreadable: {exc}", {}
        method = rec.get("method", "Amortized NPE")
        out.append(
            {
                "path": str(p),
                "name": _model_name(p),
                "config": str(cfg_path),
                "method": method,
                "passed": bool(calib.get("passed")),
                "validated": bool(calib),
                "problems": calib.get("problems", [])[:3],
                "scope": calib.get("scope", "global (whole prior)") if calib else None,
                "ranges": ranges,
                "suits": suits,
                "suits_why": why,
                "record": rec,
            }
        )

    # recommend: covers this star, passed calibration, targeted (sequential) training first
    def score(m: dict[str, Any]) -> tuple[int, int, int]:
        return (m["suits"] is True, m["passed"], "TSNPE" in m["method"])

    if out:
        best = max(out, key=score)
        best["recommended"] = best["suits"] is not False and best["passed"]
    return out


@app.get("/api/models/history")
def model_history(path: str) -> list[dict[str, float]]:
    from ttvcompanion.inference.npe import TrainedPosterior

    hist: list[dict[str, float]] = TrainedPosterior.load(Path(path)).history
    return hist


class Infer(BaseModel):
    model: str
    m_star: float
    n: int = 5000
    check: bool = True
    jitter: bool = False
    override: bool = False


def _infer(job: dict[str, Any], req: Infer) -> None:
    import os

    from ttvcompanion.config import default_config_path, load_config
    from ttvcompanion.inference import check
    from ttvcompanion.inference.apply import encode_observation
    from ttvcompanion.inference.npe import TrainedPosterior

    tt, companion = S["measured"], S.get("companion")
    rec = read_record(Path(req.model))
    cfg_path = Path(rec.get("config_file") or default_config_path())
    cfg = load_config(cfg_path)
    job["log"].append("Encoding the transit times for the network…")
    try:
        rows, ctx, period = encode_observation(tt, cfg, req.m_star)
    except ValueError as exc:
        raise RuntimeError(f"This model can't be applied to this target: {exc}") from exc
    job["log"].append(f"Drawing {req.n} posterior samples…")
    post = TrainedPosterior.load(Path(req.model))
    if companion is not None and req.check and "log10_mass_b_earth" not in post.theta_names:
        raise RuntimeError(
            "This model doesn't fit the visible planet's mass, so it can't fit both planets."
        )
    samples = post.sample(rows, ctx, n=req.n, seed=0)
    _keep_previous()
    reset(DOWNSTREAM)
    S.update(
        samples=samples,
        names=list(post.theta_names),
        period_b=period,
        m_star=req.m_star,
        cfg_path=str(cfg_path),
        model=req.model,
        n=req.n,
        jitter=req.jitter,
    )
    if req.check and companion is not None:
        job["log"].append(
            f"Joint fit: exact N-body fit of both planets' transit times "
            f"({len(tt)} + {len(companion)}, a few minutes)…"
        )
        joint = check.joint_physics_check(
            tt,
            companion,
            post.theta_names,
            req.m_star,
            cfg,
            samples,
            workers=os.cpu_count() or 1,
            jitter=req.jitter,
        )
        S["check"] = joint
        S["fit"] = payload.joint_best_fit(tt, companion, joint, req.m_star, cfg)
        _save_history()
    elif req.check:
        job["log"].append(
            "Physics check: exact N-body fit of each period-ratio family (about a minute)…"
        )
        res = check.physics_check(
            tt,
            post.theta_names,
            req.m_star,
            cfg,
            samples,
            workers=os.cpu_count() or 1,
            jitter=req.jitter,
        )
        S["check"] = res
        S["fit"] = payload.best_fit(tt, res, req.m_star, cfg)
        _save_history()


@app.post("/api/infer")
def infer(req: Infer) -> dict[str, str]:
    if S.get("measured") is None:
        raise HTTPException(400, "Load transit times first.")
    rec = read_record(Path(req.model))
    if not (rec.get("calibration") or {}).get("passed") and not req.override:
        raise HTTPException(400, "This model has not passed the calibration gate.")
    return _submit("infer", _infer, req)


class Report(BaseModel):
    path: str | None = None
    text: str | None = None
    config: str


@app.post("/api/report")
def open_report(req: Report) -> dict[str, Any]:
    from ttvcompanion.config import load_config
    from ttvcompanion.inference.check import CheckResult

    tt = S.get("measured")
    if tt is None:
        raise HTTPException(400, "Load transit times first.")
    text = req.text if req.text is not None else Path(req.path or "").read_text()
    res: CheckResult | JointFit
    try:
        d = json.loads(text)
        res = JointFit.from_dict(d) if "chi2_b" in d else CheckResult.from_dict(d)
    except Exception as exc:
        raise HTTPException(400, f"Not a physics-check report: {exc}") from exc
    companion = S.get("companion")
    if isinstance(res, JointFit) and companion is None:
        raise HTTPException(
            400, "This is a joint fit of both planets: load the companion's transit times first."
        )
    m_star = float(S["info"].stellar_mass_msun)
    _keep_previous()
    reset(DOWNSTREAM)
    S.update(
        check=res,
        period_b=fit_linear_ephemeris(tt).period_days,
        m_star=m_star,
        cfg_path=req.config,
        report_file=req.path or "uploaded",
        candidate_orbits=payload.candidate_orbits(d.get("candidate_orbits")),
    )
    S["fit"] = _refit(tt, res, m_star, load_config(Path(req.config)))
    _save_history()
    return state()


@app.get("/api/download/check.json")
def download_check() -> Response:
    if S.get("check") is None:
        raise HTTPException(404, "No physics check yet.")
    return Response(
        json.dumps(S["check"].to_dict(), indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="physics_check.json"'},
    )


class Forecast(BaseModel):
    draws: int = 100
    end_year: int = 2013


def _forecast(job: dict[str, Any], req: Forecast) -> None:
    from ttvcompanion.config import load_config
    from ttvcompanion.inference.predict import predictive_times
    from ttvcompanion.simulation.nbody import make_simulator
    from ttvcompanion.simulation.observe import ObservationModel

    tt = S["measured"]
    cfg = load_config(Path(S["cfg_path"]))
    eph = fit_linear_ephemeris(tt)
    t_end = max(2451544.5 + (req.end_year + 1 - 2000) * 365.25, float(np.max(tt.times_bjd)) + 10)
    job["log"].append(f"Simulating {req.draws} systems drawn from the posterior…")
    pred = predictive_times(
        S["samples"],
        tuple(S["names"]),
        S["period_b"],
        S["m_star"],
        eph,
        ObservationModel(cfg.observation).t_start,
        t_end,
        make_simulator(cfg.simulation.backend),
        req.draws,
        np.random.default_rng(1),
        match_until=float(np.max(tt.times_bjd)),
    )
    epochs = np.arange(pred.first_epoch, pred.first_epoch + pred.times.shape[1])
    oc = (pred.times - (eph.t0_bjd + epochs * eph.period_days)[None, :]) * 1440
    q = np.nanpercentile(oc, [2.5, 16, 50, 84, 97.5], axis=0)
    S["forecast"] = {"epochs": epochs.tolist(), "q": np.nan_to_num(q).tolist()}


@app.post("/api/forecast")
def forecast(req: Forecast) -> dict[str, str]:
    if S.get("samples") is None:
        raise HTTPException(400, "Run a model first.")
    return _submit("forecast", _forecast, req)


# --- recent analyses ---------------------------------------------------------


@app.get("/api/history")
def history() -> list[dict[str, Any]]:
    if not HISTORY.exists():
        return []
    out = []
    for d in sorted(HISTORY.iterdir(), reverse=True)[:12]:
        try:
            out.append({"id": d.name, **json.loads((d / "meta.json").read_text())})
        except (OSError, ValueError):
            continue
    return out


class Restore(BaseModel):
    id: str


@app.post("/api/history/restore")
def restore(req: Restore) -> dict[str, Any]:
    from ttvcompanion.config import load_config
    from ttvcompanion.inference.check import CheckResult

    d = HISTORY / Path(req.id).name
    if not (d / "meta.json").exists():
        raise HTTPException(404, "That analysis is no longer on disk.")
    meta = json.loads((d / "meta.json").read_text())
    _set_target(meta["planet"], meta.get("koi", ""))
    tt = load_transit_times(d / "transits.ecsv")
    res: CheckResult | JointFit
    if (d / "joint.json").exists():  # a joint fit of both planets
        res = JointFit.from_dict(json.loads((d / "joint.json").read_text()))
        S.update(
            companion=load_transit_times(d / "companion.ecsv"),
            companion_source=meta.get("companion_source") or str(d / "companion.ecsv"),
        )
    else:
        res = CheckResult.from_dict(json.loads((d / "check.json").read_text()))
    S.update(
        jitter=bool(meta.get("jitter")),
        measured=tt,
        source=meta.get("source") or str(d / "transits.ecsv"),
        check=res,
        period_b=fit_linear_ephemeris(tt).period_days,
        m_star=meta.get("m_star"),
        cfg_path=meta.get("cfg_path"),
        model=meta.get("model"),
        n=meta.get("n"),
        candidate_orbits=payload.candidate_orbits(meta.get("candidate_orbits")),
    )
    if (d / "samples.npy").exists() and meta.get("names"):
        S.update(samples=np.load(d / "samples.npy"), names=meta["names"])
    if meta.get("cfg_path") and meta.get("m_star"):
        cfg = load_config(Path(meta["cfg_path"]))
        S["fit"] = _refit(tt, res, float(meta["m_star"]), cfg)
    return state()


# --- explorer ----------------------------------------------------------------


@app.get("/api/simulate")
def simulate(
    p_b: float = 10.95,
    m_b: float = 0.98,
    e_b: float = 0.0,
    m_c: float = 2.33,
    ratio: float = 2.033,
    e_c: float = 0.057,
    w_c: float = 120,
    mean_c: float = 230,
    m_star: float = 0.99,
    years: float = 4,
    backend: str = "",
) -> dict[str, Any]:
    """Exact N-body transit times of the visible planet; masses as log10 [M⊕], angles in deg."""
    from ttvcompanion.domain import PlanetarySystem, PlanetParams, StarParams
    from ttvcompanion.simulation.nbody import UnstableSystemError, make_simulator

    if not backend:
        try:
            import ttvfast  # noqa: F401

            backend = "ttvfast"
        except ImportError:
            backend = "rebound"
    system = PlanetarySystem(
        StarParams(m_star),
        (
            PlanetParams(10**m_b, p_b, e_b, 0.0, 0.0),
            PlanetParams(10**m_c, p_b * ratio, e_c, np.radians(w_c), np.radians(mean_c)),
        ),
    )
    try:
        times = make_simulator(backend).transit_times(system, years * 365.25)
    except UnstableSystemError as exc:
        return {
            "error": f"Unstable configuration ({exc}). "
            "Move the planets apart or reduce masses/eccentricities."
        }
    n = np.arange(len(times))
    oc = (times - np.polyval(np.polyfit(n, times, 1), n)) * 1440
    j = max(2, round(ratio / (ratio - 1)))
    return {
        "backend": backend,
        "t_rel": times.tolist(),
        "epochs": n.tolist(),
        "oc_min": oc.tolist(),
        "ptp_min": float(np.ptp(oc)),
        "resonance": f"{j}:{j - 1}",
        "offset": ratio / (j / (j - 1)) - 1,
        "super_period": payload.super_period(p_b, ratio),
        "system": payload.system_payload(system),
    }
