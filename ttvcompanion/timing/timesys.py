"""Conversions between mission time systems using astropy.time.

Kepler and TESS both publish barycentric times in the TDB scale, but with
different offsets:

    BKJD = BJD_TDB - 2454833.0   (Kepler)
    BTJD = BJD_TDB - 2457000.0   (TESS)

Mixing them silently shifts transits by ~6.4 years, and mixing UTC with TDB
introduces a ~69 s error, larger than many TTV amplitudes. All internal
times in this package are BJD_TDB floats; convert at the I/O boundary only.
"""

from __future__ import annotations

import numpy as np
from astropy.time import Time

from ttvcompanion.domain import FloatArray, Mission

BKJD_OFFSET = 2454833.0
BTJD_OFFSET = 2457000.0

MISSION_OFFSETS: dict[Mission, float] = {
    Mission.KEPLER: BKJD_OFFSET,
    Mission.TESS: BTJD_OFFSET,
}


def mission_to_bjd(values: FloatArray | float, mission: Mission) -> Time:
    """Convert BKJD/BTJD values to an astropy Time in BJD_TDB."""
    jd = np.asarray(values, dtype=np.float64) + MISSION_OFFSETS[mission]
    return Time(jd, format="jd", scale="tdb")


def bjd_to_mission(time: Time, mission: Mission) -> FloatArray:
    """Convert an astropy Time (any scale) to BKJD/BTJD floats."""
    jd: FloatArray = np.asarray(time.tdb.jd, dtype=np.float64)
    return jd - MISSION_OFFSETS[mission]
