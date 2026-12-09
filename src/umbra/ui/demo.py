"""Public demo mode for the web UI (`UMBRA_DEMO=1`), e.g. on a free Hugging Face Space.

The local UI is a single-user tool: one analysis in memory, jobs use every CPU core and
run as long as they need. On a shared, free 2-vCPU machine that won't do, so demo mode
wraps the same server (no change to its endpoints) with:

* one analysis per visitor: the page sends a random session id, and the server keeps a
  small, least-recently-used set of analyses instead of a single one;
* one long job at a time for the whole server: a second search gets a "busy" answer
  instead of queueing behind the first;
* a hard wall-clock limit on the physics check (it runs in its own process group, which
  is killed when time is up) and a cap on its worker processes;
* request limits: upload size and transit count, posterior samples, forecast draws,
  simulation length; no light-curve downloads, only the shipped files and models;
* precomputed examples instead of the local "recent analyses": the history panel lists
  the finished analyses in `UMBRA_DEMO_EXAMPLES` (default `demo/examples`), which load
  instantly, and nothing new is written there.

Everything is configured by environment variables (see `Limits.from_env`).
"""

from __future__ import annotations

import contextvars
import json
import multiprocessing as mp
import os
import re
import signal
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, MutableMapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs

SESSION_HEADER = "x-umbra-session"
_SID_OK = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_session: contextvars.ContextVar[str] = contextvars.ContextVar("umbra_session", default="anon")


def enabled() -> bool:
    return os.environ.get("UMBRA_DEMO", "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Limits:
    check_seconds: int = 600  # wall-clock cap of one physics check (~2-4 min on 2 vCPU)
    workers: int = 2  # worker processes for the N-body fits (CPU Basic has 2 vCPU)
    max_samples: int = 5000  # posterior draws per search
    max_transits: int = 300  # rows in an uploaded transit-time file
    max_body_bytes: int = 200_000  # any POST body (uploads included)
    max_draws: int = 100  # forecast systems
    max_end_year: int = 2040  # forecast horizon
    max_years: float = 20  # explorer simulation length
    max_sessions: int = 64  # analyses kept in memory (least recently used dropped)
    examples: str = "demo/examples"

    @classmethod
    def from_env(cls) -> Limits:
        def num(name: str, default: float) -> float:
            raw = os.environ.get(f"UMBRA_DEMO_{name.upper()}")
            return float(raw) if raw else default

        d = cls()
        return cls(
            check_seconds=int(num("check_seconds", d.check_seconds)),
            workers=max(1, int(num("workers", d.workers))),
            max_samples=int(num("max_samples", d.max_samples)),
            max_transits=int(num("max_transits", d.max_transits)),
            max_body_bytes=int(num("max_body_bytes", d.max_body_bytes)),
            max_draws=int(num("max_draws", d.max_draws)),
            max_end_year=int(num("max_end_year", d.max_end_year)),
            max_years=num("max_years", d.max_years),
            max_sessions=int(num("max_sessions", d.max_sessions)),
            examples=os.environ.get("UMBRA_DEMO_EXAMPLES", d.examples),
        )


# --- one analysis per visitor -------------------------------------------------


class SessionState(MutableMapping[str, Any]):
    """A dict per session id (from a context variable), least recently used dropped."""

    def __init__(self, max_sessions: int) -> None:
        self._max = max_sessions
        self._all: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def _current(self) -> dict[str, Any]:
        sid = _session.get()
        with self._lock:
            d = self._all.get(sid)
            if d is None:
                d = self._all[sid] = {}
                while len(self._all) > self._max:
                    self._all.popitem(last=False)
            self._all.move_to_end(sid)
            return d

    def __getitem__(self, key: str) -> Any:
        return self._current()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._current()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._current()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._current()))

    def __len__(self) -> int:
        return len(self._current())

    def clear(self) -> None:
        self._current().clear()

    @property
    def sessions(self) -> int:
        return len(self._all)


class ContextExecutor(ThreadPoolExecutor):
    """Runs each job in the submitting request's context, so it writes to that visitor's state."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)


# --- physics check with a hard time limit -------------------------------------


class DemoLimitError(RuntimeError):
    pass


def _child(conn: Any, fn: Callable[..., Any], args: tuple[Any, ...], kw: dict[str, Any]) -> None:
    os.setsid()  # own process group: the parent can kill it together with its workers
    try:
        conn.send(("ok", fn(*args, **kw)))
    except Exception as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _physics_check(*args: Any, **kwargs: Any) -> Any:
    """The unpatched `physics_check`, by a name a spawned process can import."""
    from umbra.inference import check

    fn = getattr(check.physics_check, "original", check.physics_check)
    return fn(*args, **kwargs)


def run_limited(seconds: float, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """`fn(*args, **kwargs)` in a separate process group, killed after `seconds`.

    `fn` must be importable (a module-level function): the child is spawned fresh.
    """
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(send, fn, args, kwargs))
    proc.start()
    send.close()
    try:
        if not recv.poll(seconds):
            raise DemoLimitError(
                f"Stopped: the demo allows {seconds:g} s for this step. Try fewer samples or "
                "no jitter, or install umbra and run it locally without limits."
            )
        try:
            status, value = recv.recv()
        except EOFError:
            raise RuntimeError("The worker process stopped unexpectedly.") from None
    finally:
        if proc.is_alive() and proc.pid:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
        proc.join(5)
        recv.close()
    if status != "ok":
        raise RuntimeError(value)
    return value


# --- request limits -----------------------------------------------------------


class RejectedError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def _data_rows(text: str) -> int:
    """Rows of a transit-time table: non-empty, non-comment lines minus the header."""
    rows = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return max(0, len(rows) - 1)


class Guard:
    """The checks demo mode applies before a request reaches the normal server."""

    def __init__(self, server: ModuleType, limits: Limits) -> None:
        self.server, self.limits = server, limits
        self.busy_lock = threading.Lock()

    def busy(self) -> bool:
        return any(j["status"] == "running" for j in self.server._jobs.values())

    def check(self, method: str, path: str, query: dict[str, list[str]], body: bytes) -> None:
        lim, srv = self.limits, self.server
        if path == "/api/measure":
            raise RejectedError(
                403,
                "Measuring transits from light curves downloads gigabytes, so it is off in "
                "the demo. Upload a transit-time table, or install umbra to measure locally.",
            )
        models = {str(p) for p in srv._model_paths()}
        if path == "/api/models/history" and query.get("path", [""])[0] not in models:
            raise RejectedError(403, "Only the demo's models are available.")
        if path == "/api/simulate":
            years = float(query.get("years", ["4"])[0])
            if not 0 < years <= lim.max_years:
                raise RejectedError(400, f"The demo simulates at most {lim.max_years:g} years.")
            if query.get("backend", [""])[0] not in {"", "ttvfast", "rebound"}:
                raise RejectedError(400, "Unknown backend.")
        if method != "POST":
            return
        try:
            req = json.loads(body) if body else {}
        except ValueError:
            return  # let the server answer malformed JSON
        if not isinstance(req, dict):
            return
        files = srv.files()
        if path == "/api/transits":
            if req.get("text") is not None:
                if _data_rows(str(req["text"])) > lim.max_transits:
                    raise RejectedError(
                        413, f"The demo accepts at most {lim.max_transits} transits."
                    )
            elif req.get("path") and req["path"] not in files["transits"]:
                raise RejectedError(403, "Choose one of the listed files or upload your own.")
        elif path == "/api/report":
            if req.get("text") is None and req.get("path") not in files["reports"]:
                raise RejectedError(403, "Choose one of the listed reports or upload your own.")
            if req.get("config") not in files["configs"]:
                raise RejectedError(403, "Choose one of the listed configs.")
        elif path == "/api/infer":
            if req.get("model") not in models:
                raise RejectedError(403, "Only the demo's models are available.")
            if int(req.get("n", 5000)) > lim.max_samples:
                raise RejectedError(400, f"The demo draws at most {lim.max_samples} samples.")
        elif path == "/api/forecast":
            if int(req.get("draws", 100)) > lim.max_draws:
                raise RejectedError(400, f"The demo simulates at most {lim.max_draws} systems.")
            if int(req.get("end_year", 2013)) > lim.max_end_year:
                raise RejectedError(400, f"The demo forecasts up to {lim.max_end_year}.")
        if path in ("/api/infer", "/api/forecast") and self.busy():
            raise RejectedError(
                429,
                "The demo is busy with another search (one at a time on this free machine). "
                "Try again in a minute, or open one of the precomputed examples.",
            )


class DemoMiddleware:
    """Pure ASGI: sets the visitor's session, applies `Guard`, adds the demo script to the page."""

    def __init__(self, app: Any, guard: Guard, page: Callable[[], str]) -> None:
        self.app, self.guard, self.page = app, guard, page

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        sid = headers.get(SESSION_HEADER) or query.get("sid", [""])[0]
        token = _session.set(sid if _SID_OK.match(sid) else "anon")
        try:
            await self._handle(scope, receive, send, query)
        finally:
            _session.reset(token)

    async def _handle(self, scope: dict[str, Any], receive: Any, send: Any, query: Any) -> None:
        method, path = scope["method"], scope["path"]
        if method == "GET" and path == "/":
            await _respond(send, 200, self.page().encode(), "text/html; charset=utf-8")
            return
        body = b""
        if method == "POST":
            more = True
            while more:
                msg = await receive()
                body += msg.get("body", b"")
                more = msg.get("more_body", False)
                if len(body) > self.guard.limits.max_body_bytes:
                    await _json(send, 413, "Upload too large for the demo.")
                    return
        try:
            self.guard.check(method, path, query, body)
        except RejectedError as r:
            await _json(send, r.status, r.detail)
            return
        except (TypeError, ValueError):
            await _json(send, 400, "Invalid parameters.")
            return
        sent = False

        async def replay() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            msg: dict[str, Any] = await receive()
            return msg

        await self.app(scope, replay if method == "POST" else receive, send)


async def _respond(send: Any, status: int, body: bytes, ctype: str) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", ctype.encode()), (b"cache-control", b"no-store")],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _json(send: Any, status: int, detail: str) -> None:
    await _respond(send, status, json.dumps({"detail": detail}).encode(), "application/json")


# --- wiring --------------------------------------------------------------------


def install(server: ModuleType, limits: Limits | None = None) -> Limits:
    """Switch the UI server module to demo mode (called at import when `UMBRA_DEMO` is set)."""
    from umbra.inference import check

    lim = limits or Limits.from_env()
    srv: Any = server
    srv.S = SessionState(lim.max_sessions)
    srv._pool = ContextExecutor(max_workers=1)
    srv.HISTORY = Path(lim.examples)  # the precomputed examples, read-only
    srv._save_history = lambda: None

    original_check = check.physics_check

    def limited_check(*args: Any, workers: int = 1, **kwargs: Any) -> Any:
        return run_limited(
            lim.check_seconds, _physics_check, *args, workers=min(workers, lim.workers), **kwargs
        )

    limited_check.original = original_check  # type: ignore[attr-defined]
    check.physics_check = limited_check

    job_session: dict[str, str] = {}
    submit, state = srv._submit, srv.state

    def submit_tagged(kind: str, fn: Any, *args: Any) -> dict[str, str]:
        out: dict[str, str] = submit(kind, fn, *args)
        job_session[out["job"]] = _session.get()
        return out

    def state_scoped() -> dict[str, Any]:
        out: dict[str, Any] = state()
        sid = _session.get()
        out["busy"] = any(
            j["status"] == "running" and job_session.get(jid) == sid for jid, j in srv._jobs.items()
        )
        return out

    srv._submit, srv.state = submit_tagged, state_scoped

    @srv.app.get("/api/demo")
    def demo_info() -> dict[str, Any]:
        return {"demo": True, "limits": asdict(lim), "busy": guard.busy()}

    def page() -> str:
        html: str = srv.index()
        stamp = int((srv.STATIC / "demo.js").stat().st_mtime)
        tag = f'<script src="/static/demo.js?v={stamp}"></script>\n'
        first = '<script src="/vendor/plotly.min.js">'
        return html.replace(first, tag + first, 1)

    guard = Guard(server, lim)
    srv.app.add_middleware(DemoMiddleware, guard=guard, page=page)
    return lim
