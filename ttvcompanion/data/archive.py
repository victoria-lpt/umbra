"""Planet and star parameters from the NASA Exoplanet Archive (TAP, CSV)."""

from __future__ import annotations

import csv
import io
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from astropy.coordinates import SkyCoord

from ttvcompanion.data.http import cached_get

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
_COLUMNS = (
    "pl_name,hostname,pl_orbper,pl_tranmid,pl_trandur,pl_trandep,"
    "pl_bmasse,st_mass,ra,dec,tic_id,sy_kepmag,sy_tmag"
)


@dataclass(frozen=True, slots=True)
class PlanetInfo:
    """Archive parameters. Periods there can be osculating values; for TTV
    systems derive the mean ephemeris from measured transit times instead."""

    name: str
    host: str
    period_days: float
    t0_bjd: float
    duration_days: float
    depth: float  # fractional
    mass_earth: float | None
    stellar_mass_msun: float
    coord: SkyCoord
    tic_id: str


def parse_planet_csv(text: str, name: str) -> PlanetInfo:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise LookupError(f"'{name}' not found in pscomppars (try the KOI/host alias)")
    r = rows[0]
    return PlanetInfo(
        name=r["pl_name"],
        host=r["hostname"],
        period_days=float(r["pl_orbper"]),
        t0_bjd=float(r["pl_tranmid"]),
        duration_days=float(r["pl_trandur"]) / 24.0,
        depth=float(r["pl_trandep"]) / 100.0,
        mass_earth=float(r["pl_bmasse"]) if r["pl_bmasse"] else None,
        stellar_mass_msun=float(r["st_mass"]),
        coord=SkyCoord(float(r["ra"]), float(r["dec"]), unit="deg"),
        tic_id=r["tic_id"],
    )


def fetch_planet(name: str, cache_dir: Path) -> PlanetInfo:
    query = f"select {_COLUMNS} from pscomppars where pl_name = '{name}'"
    url = f"{TAP_URL}?{urllib.parse.urlencode({'query': query, 'format': 'csv'})}"
    return parse_planet_csv(cached_get(url, cache_dir, accept="pl_name"), name)


def fetch_system(host: str, cache_dir: Path) -> list[dict[str, str]]:
    """All planets of one host (works for non-transiting ones too)."""
    query = (
        "select pl_name,pl_orbper,pl_bmasse,pl_orbeccen,discoverymethod "
        f"from pscomppars where hostname = '{host}' order by pl_orbper"
    )
    url = f"{TAP_URL}?{urllib.parse.urlencode({'query': query, 'format': 'csv'})}"
    return list(csv.DictReader(io.StringIO(cached_get(url, cache_dir, accept="pl_name"))))
