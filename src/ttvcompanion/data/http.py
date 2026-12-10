"""Tiny cached HTTP GET helper (stdlib only)."""

from __future__ import annotations

import hashlib
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from ttvcompanion import __version__

USER_AGENT = f"ttvcompanion/{__version__} (scientific data access)"


def cached_get(url: str, cache_dir: Path, accept: str = "", timeout: float = 60.0) -> str:
    """GET a URL as text, caching it on disk keyed by the URL hash.

    The body is cached only if it contains `accept`, so error pages from a
    server outage are never cached as if they were data.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".txt")
    if path.exists():
        return path.read_text()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body: str = resp.read().decode("utf-8")
    if accept not in body:
        raise ValueError("unexpected response (server error page?)")
    path.write_text(body)
    return body


def get_first_working(urls: Sequence[str], cache_dir: Path, accept: str) -> str:
    """Try mirrors in order; return the first valid body."""
    errors = []
    for url in urls:
        try:
            return cached_get(url, cache_dir, accept=accept)
        except (OSError, ValueError) as exc:
            errors.append(f"{urllib.parse.urlsplit(url).netloc}: {exc}")
    raise ConnectionError("all mirrors failed: " + "; ".join(errors))
