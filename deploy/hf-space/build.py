"""Build the static Hugging Face Space: the web UI with precomputed analyses, no server.

    uv run python deploy/hf-space/build.py --out ~/ttvcompanion-space
    uv run python deploy/hf-space/build.py --precompute   # only after the models change

The site is the normal UI (`src/ttvcompanion/ui/static/`) plus `static-demo.js`, which answers
the page's API calls from JSON files saved here at build time. So the examples open
instantly and nothing runs on Hugging Face; new searches need the installed app.

`--precompute` reruns the full analyses (network posterior + physics check, a few minutes
on 2 cores) into `deploy/hf-space/demo/` (committed): `examples/<id>/` in the UI's saved-
analysis format and `cache/` with the archive answers for these stars, so the build is
offline. Both steps read the trained models from `--models` (default: `models/`, never in
git); a build without them still works but shows no model cards. The output folder must
be outside the repository.

An example's `meta.json` may also carry `candidate_orbits`: known candidate orbits for a
possible extra planet, drawn as faint rings in the orbit view (Kepler-396 d). They come
from research, not from the precomputed check, so `--precompute` keeps them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEMO = HERE / "demo"
UI = REPO / "src" / "ttvcompanion" / "ui" / "static"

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
        # c transits too: fit both planets (b alone hides the extra-planet signal)
        "companion": "examples/data/kepler396c_kepler_tess.ecsv",
        "model": "models/benchmarks/posterior.pt",
    },
]
# trained models listed on the Models page (the ones the examples use, and a general one)
MODELS = ["kepler88/tsnpe", "benchmarks", "catalog_10_30"]


@contextmanager
def workspace(models: Path) -> Iterator[Path]:
    """A temporary working directory laid out like the repo root, with only the chosen models."""
    old = Path.cwd()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name in ("configs", "examples"):
            (root / name).symlink_to(REPO / name)
        for m in MODELS:
            if (models / m / "posterior.pt").exists():  # files, not dirs: glob skips dir links
                (root / "models" / m).mkdir(parents=True)
                for f in ("posterior.pt", "posterior.run.json"):
                    (root / "models" / m / f).symlink_to((models / m / f).resolve())
        os.chdir(root)
        try:
            yield root
        finally:
            os.chdir(old)


def _candidates(meta: Path) -> Any:
    """An example's `candidate_orbits` (orbits for a possible extra planet), if it has any."""
    try:
        return json.loads(meta.read_text()).get("candidate_orbits")
    except (OSError, ValueError):
        return None


def precompute(models: Path, workers: int, n: int) -> None:
    from ttvcompanion.data.store import load_transit_times
    from ttvcompanion.inference import check
    from ttvcompanion.ui import server

    # the UI uses every core; keep both checks to `workers`
    orig = {name: getattr(check, name) for name in ("physics_check", "joint_physics_check")}

    def limited(fn: Any) -> Any:
        def run(*p: Any, **k: Any) -> Any:
            k["workers"] = workers
            return fn(*p, **k)

        return run

    for name, fn in orig.items():
        setattr(check, name, limited(fn))
    with workspace(models) as root:
        runs = root / "_runs"
        server.HISTORY, server.CACHE = runs, root / "_raw"
        try:
            for ex in EXAMPLES:
                t0 = time.time()
                server._set_target(ex["planet"], ex["koi"])
                tt = load_transit_times(Path(ex["file"]))
                server.S.update(measured=tt, source=ex["file"])
                if "companion" in ex:
                    server.S.update(
                        companion=load_transit_times(Path(ex["companion"])),
                        companion_source=ex["companion"],
                    )
                m_star = float(server.S["info"].stellar_mass_msun)
                server._infer({"log": []}, server.Infer(model=ex["model"], m_star=m_star, n=n))
                (run,) = list(runs.iterdir())  # the one saved analysis (each is moved out)
                dest = DEMO / "examples" / ex["id"]
                # candidate orbits come from research, not the check: keep them across reruns
                cands = _candidates(dest / "meta.json")
                shutil.rmtree(dest, ignore_errors=True)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(run, dest)
                if cands:
                    meta = json.loads((dest / "meta.json").read_text())
                    (dest / "meta.json").write_text(
                        json.dumps({**meta, "candidate_orbits": cands}, indent=2)
                    )
                out = server._check_out()
                fit = server.S.get("fit") or {}
                print(
                    f"{ex['id']}: {out['verdict']}, extra planet {out['extra_planet']['level']}, "
                    f"refit mismatch {fit.get('mismatch')} ({time.time() - t0:.0f} s)"
                )
        finally:
            for name, fn in orig.items():
                setattr(check, name, fn)
        shutil.rmtree(DEMO / "cache", ignore_errors=True)
        shutil.move(root / "_raw" / "cache", DEMO / "cache")


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(json.dumps(data, separators=(",", ":")))


def page() -> str:
    """The UI page with relative asset paths and the static shim loaded first."""
    html = (UI / "index.html").read_text()
    html = html.replace('"/static/', '"static/').replace('"/vendor/', '"vendor/')
    first = '<script src="vendor/plotly.min.js">'
    return html.replace(first, '<script src="static/static-demo.js"></script>\n' + first, 1)


def build(out: Path, models: Path) -> None:
    from fastapi.testclient import TestClient

    from ttvcompanion.ui import server

    if out == REPO or REPO in out.parents:
        raise SystemExit(f"--out must be outside the repository ({REPO})")
    if out.exists():
        for p in out.iterdir():
            if p.name not in {".git", ".gitattributes"}:  # a cloned Space keeps its git data
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    api = out / "api"
    with workspace(models):
        server.HISTORY, server.CACHE = DEMO / "examples", DEMO
        c = TestClient(server.app)
        history = c.get("/api/history").json()
        _write(api / "history.json", history)
        models_seen: dict[str, Any] = {}
        for r in history:
            st = c.post("/api/history/restore", json={"id": r["id"]})
            st.raise_for_status()
            _write(api / "state" / f"{r['id']}.json", st.json())
            ms = c.get("/api/models").json()
            _write(api / "models" / f"{r['id']}.json", ms)
            models_seen.update({m["path"]: m for m in ms})
            for f in ("transits.ecsv", "check.json"):
                _write(out / "download" / r["id"] / f, c.get(f"/api/download/{f}").content)
        hist_index = {}
        for i, path in enumerate(sorted(models_seen)):
            h = c.get("/api/models/history", params={"path": path})
            if h.status_code == 200:
                _write(api / "model-history" / f"{i}.json", h.json())
                hist_index[path] = f"api/model-history/{i}.json"
        _write(api / "model-history.json", hist_index)
        _write(api / "simulate.json", c.get("/api/simulate").json())  # explorer start
    _write(api / "files.json", {"transits": [], "reports": [], "configs": []})

    import plotly

    (out / "static").mkdir(parents=True, exist_ok=True)
    (out / "vendor").mkdir(exist_ok=True)
    (out / "index.html").write_text(page())
    for name in ("app.js", "app.css"):
        shutil.copy2(UI / name, out / "static" / name)
    shutil.copy2(HERE / "static-demo.js", out / "static" / "static-demo.js")
    shutil.copy2(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", out / "vendor")
    shutil.copy2(HERE / "README.md", out / "README.md")
    shutil.copy2(
        HERE / "thumbnail.png", out / "thumbnail.png"
    )  # social preview (README `thumbnail:`)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"Static Space ready: {out} ({len(history)} examples, {size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, help="Space folder to (re)create")
    ap.add_argument("--models", type=Path, default=REPO / "models", help="trained models")
    ap.add_argument("--precompute", action="store_true", help="rerun the example analyses")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=5000, help="posterior samples per example")
    a = ap.parse_args()
    if not a.precompute and a.out is None:
        ap.error("give --out, or --precompute")
    models = a.models.resolve()
    if a.precompute:
        precompute(models, a.workers, a.n)
    if a.out is not None:
        build(a.out.expanduser().resolve(), models)


if __name__ == "__main__":
    main()
