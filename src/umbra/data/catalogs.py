"""Published transit-time catalogs from VizieR, cached locally as ECSV.

Holczer et al. (2016) is the reference Kepler transit-time catalog. Check the
table name on https://vizier.cds.unistra.fr before first use; VizieR table
names are not always what the paper calls them.
"""

from __future__ import annotations

from pathlib import Path

from astropy.table import Table

HOLCZER_2016 = "J/ApJS/225/9"


def fetch_vizier_table(catalog: str, table: str, cache_dir: Path) -> Table:
    """Download one VizieR table once, then read it from the cache."""
    cache = cache_dir / f"{catalog.replace('/', '_')}__{table}.ecsv"
    if cache.exists():
        return Table.read(cache, format="ascii.ecsv")

    from astroquery.vizier import Vizier  # deferred: optional dependency

    vizier = Vizier(row_limit=-1)
    result = vizier.get_catalogs(catalog)
    key = next((k for k in result if k.endswith(table)), None)
    if key is None:
        raise KeyError(f"table '{table}' not in {catalog}; available: {list(result.keys())}")
    tbl: Table = result[key]
    cache.parent.mkdir(parents=True, exist_ok=True)
    tbl.write(cache, format="ascii.ecsv", overwrite=True)
    return tbl
