"""Transit duration variations (TDVs) from simulated transit states.

Design: docs/design/tdv.md §2. A coplanar system seen at mean impact parameter
b̄ is the edge-on system rigidly tilted about the sky axis, so the N-body code
only reports, per transit n, the star-planet distance r_n and the sky speed
v_n (`ttvcompanion.simulation.nbody.TransitStates`). This module turns those into
the quantity Holczer et al. (2016) measure: the fractional *stretch* of a
fixed-shape template fitted to each transit.

::

    b_n   = b̄ · r_n / mean(r)          # coplanar: b ∝ r at conjunction
    s_n   = S(b_n; b̄, p) · v̄ / v_n       # stretch vs the template at (b̄, v̄)
    tdv_n = s_n / mean_w(s) - 1        # the template is ~ a fit to all transits

- The velocity part is exact: a different sky speed only rescales time.
- The impact-parameter part is approximate: S(b) is the ratio of
  mid-ingress-to-mid-egress durations,
  D(b) = [√((1+p)² - b²) + √((1-p)² - b²)] / 2, divided by D(b̄). For a
  grazing transit (b > 1 - p) the second (T23) term is zero, so D is
  continuous. If any b_n ≥ 1 + p the planet stops transiting and
  `NonTransitingError` is raised (the sample is rejected).

Linearised about b̄, with δk the change of e·cos ω at transit (the finder's frame:
observer along +x, so the sky speed is ∝ 1 + e cos ω; the usual astronomical
form is 1 + e sin ω):

    d ln s ≈ -δk · (1 - b̄² / (A B)),   A = √((1+p)² - b̄²),  B = √((1-p)² - b̄²)

so the b term works against the velocity term and cancels it near b̄ ≈ 0.7.
The stellar radius cancels in every ratio, so none is needed.
"""

from __future__ import annotations

import numpy as np

from ttvcompanion.domain import FloatArray


class NonTransitingError(ValueError):
    """Raised when the impact parameter of some transit reaches 1 + p (no transit)."""


def chord_duration(b: FloatArray | float, p: float) -> FloatArray:
    """Mid-ingress to mid-egress duration in units of 2 R*/v: [A(b) + B(b)] / 2.

    A = √((1+p)² - b²) is half of T14, B = √((1-p)² - b²) half of T23; B is
    taken as 0 for grazing transits (b > 1 - p).
    """
    b = np.asarray(b, dtype=np.float64)
    a_term = np.sqrt(np.clip((1.0 + p) ** 2 - b**2, 0.0, None))
    b_term = np.sqrt(np.clip((1.0 - p) ** 2 - b**2, 0.0, None))
    out: FloatArray = 0.5 * (a_term + b_term)
    return out


def impact_parameters(r: FloatArray, impact_b: float) -> FloatArray:
    """b_n = b̄ · r_n / mean(r): a coplanar tilted orbit has b ∝ r at conjunction."""
    r = np.asarray(r, dtype=np.float64)
    out: FloatArray = impact_b * r / np.mean(r)
    return out


def stretch(
    r: FloatArray, v_sky: FloatArray, impact_b: float = 0.0, radius_ratio: float = 0.0
) -> FloatArray:
    """Per-transit stretch s_n = S(b_n; b̄, p) · v̄ / v_n (relative to the template at b̄, v̄)."""
    if impact_b < 0.0:
        raise ValueError(f"impact_b must be >= 0, got {impact_b}")
    if not 0.0 <= radius_ratio < 1.0:
        raise ValueError(f"radius_ratio must be in [0, 1), got {radius_ratio}")
    v = np.asarray(v_sky, dtype=np.float64)
    b = impact_parameters(r, impact_b)
    limit = 1.0 + radius_ratio
    if impact_b >= limit or np.any(b >= limit):
        raise NonTransitingError(
            f"impact parameter reaches {float(np.max(b)):.4f} >= 1 + p = {limit:.4f}"
        )
    shape = chord_duration(b, radius_ratio) / chord_duration(impact_b, radius_ratio)
    out: FloatArray = shape * np.mean(v) / v
    return out


def transit_duration_variations(
    r: FloatArray,
    v_sky: FloatArray,
    impact_b: float = 0.0,
    radius_ratio: float = 0.0,
    weights: FloatArray | None = None,
) -> FloatArray:
    """Fractional TDVs, tdv_n = s_n / mean_w(s) - 1, as in Holczer et al. (2016).

    `weights` (e.g. 1/sigma_TDV²) set the reference mean; uniform by default.
    """
    s = stretch(r, v_sky, impact_b, radius_ratio)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64)
    out: FloatArray = s / (np.sum(w * s) / np.sum(w)) - 1.0
    return out


def linear_coefficient(impact_b: float, radius_ratio: float = 0.0) -> float:
    """c in d ln s ≈ -c · δk: 1 - b̄²/(A B) (velocity term minus impact-parameter term).

    Valid for non-grazing transits (b̄ < 1 - p).
    """
    a_term = np.sqrt((1.0 + radius_ratio) ** 2 - impact_b**2)
    b_term = np.sqrt((1.0 - radius_ratio) ** 2 - impact_b**2)
    return float(1.0 - impact_b**2 / (a_term * b_term))
