"""Published transit-time catalogs from VizieR (ASU-TSV over HTTP, cached).

Holczer et al. (2016, ApJS 225, 9) is the reference Kepler transit-time
catalog. Table 3 holds one row per transit: KOI, epoch N, calculated time
tn (BJD - 2454900, Holczer's convention), and O-C with its error in minutes.
"""

from __future__ import annotations

import urllib.parse
from pathlib import Path

import numpy as np
from astropy.table import Table

from umbra.data.http import get_first_working
from umbra.domain import Mission, TransitTimes

VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")
HOLCZER_2016_TIMES = "J/ApJS/225/9/table3"
HOLCZER_OFFSET = 2454900.0  # Holczer times are BJD - 2454900 (not BKJD!)
MINUTES_PER_DAY = 1440.0


def parse_asu_tsv(text: str) -> Table:
    """Parse VizieR ASU-TSV: '#' comments, header, units, dashes, data rows."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 3:
        return Table()
    names = [c.strip() for c in lines[0].split("\t")]
    data = [ln.split("\t") for ln in lines[3:] if not ln.startswith("--")]
    columns = {}
    for j, name in enumerate(names):
        values = [row[j].strip() if j < len(row) else "" for row in data]
        try:
            columns[name] = np.array([float(v) if v else np.nan for v in values])
        except ValueError:
            columns[name] = np.array(values)
    return Table(columns)


def fetch_vizier(source: str, constraints: dict[str, str], cache_dir: Path) -> Table:
    params = {"-source": source, "-out.max": "unlimited", **constraints}
    query = urllib.parse.urlencode(params)
    urls = [f"https://{host}/viz-bin/asu-tsv?{query}" for host in VIZIER_SERVERS]
    return parse_asu_tsv(get_first_working(urls, cache_dir, accept="VizieR Astronomical Server"))


def holczer_from_table(table: Table) -> TransitTimes:
    """Transit times from Holczer rows, dropping those whose O-C is flagged.

    `f_O-C = *` marks an unreliable O-C; e.g. KOI-2672.01 (Kepler-396 c) epoch 0
    has O-C pinned at exactly -230.0000 min with a 0.8 min error. (`Out` is not
    such a flag: it is non-zero for 12% of all rows, up to 62.)
    """
    if "f_O-C" in table.colnames:
        table = table[np.array([str(f).strip() != "*" for f in table["f_O-C"]], dtype=bool)]
    order = np.argsort(table["N"])
    t = table[order]
    tn = np.asarray(t["tn"], dtype=np.float64) + HOLCZER_OFFSET
    oc = np.asarray(t["O-C"], dtype=np.float64) / MINUTES_PER_DAY
    return TransitTimes(
        epochs=np.asarray(t["N"], dtype=np.int64),
        times_bjd=tn + oc,
        sigma_days=np.asarray(t["e_O-C"], dtype=np.float64) / MINUTES_PER_DAY,
        missions=tuple(Mission.KEPLER for _ in range(len(t))),
    )


def holczer_transit_times(koi: str, cache_dir: Path) -> TransitTimes:
    """Published Kepler transit times for one KOI, e.g. '142.01' (Kepler-88 b)."""
    table = fetch_vizier(HOLCZER_2016_TIMES, {"KOI": koi}, cache_dir)
    if len(table) == 0:
        raise LookupError(f"KOI {koi} not in Holczer et al. 2016")
    return holczer_from_table(table)
