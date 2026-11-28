"""Interactive Plotly figures for the UI. Pure functions: data in, figure out."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go

from umbra.domain import FloatArray, LinearEphemeris, TransitTimes
from umbra.palette import KEPLER, POSTERIOR, PUBLISHED, REFERENCE, TESS

_LAYOUT: dict[str, Any] = {
    "template": "plotly_white",
    "xaxis": {"tickformat": ".5~g"},  # no thousands separator: 2009.5, not 2,009.5
    "margin": {"l": 50, "r": 20, "t": 40, "b": 45},
    "legend": {"orientation": "h", "y": 1.12, "x": 0},
    "height": 380,
}


def _year(bjd: FloatArray) -> FloatArray:
    out: FloatArray = 2000.0 + (np.asarray(bjd) - 2451544.5) / 365.25
    return out


def oc_hours(tt: TransitTimes, eph: LinearEphemeris) -> FloatArray:
    out: FloatArray = (tt.times_bjd - (eph.t0_bjd + tt.epochs * eph.period_days)) * 24
    return out


def oc_figure(
    series: Sequence[tuple[str, TransitTimes]],
    eph: LinearEphemeris,
    title: str = "",
) -> go.Figure:
    """O-C (hours) vs year. Hover shows epoch, O-C and error in minutes."""
    colors = [KEPLER, REFERENCE, TESS, POSTERIOR]
    fig = go.Figure()
    for i, (label, tt) in enumerate(series):
        oc = oc_hours(tt, eph)
        is_ref = "published" in label.lower()
        fig.add_trace(
            go.Scatter(
                x=_year(tt.times_bjd),
                y=oc,
                mode="markers",
                name=label,
                error_y={"type": "data", "array": tt.sigma_days * 24, "thickness": 1},
                marker={
                    "color": colors[i % len(colors)],
                    "size": 9 if is_ref else 6,
                    "symbol": "circle-open" if is_ref else "circle",
                },
                customdata=np.column_stack([tt.epochs, oc * 60, tt.sigma_days * 1440]),
                hovertemplate=(
                    "epoch %{customdata[0]:.0f}<br>O−C %{customdata[1]:.1f} min"
                    " ± %{customdata[2]:.1f}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    fig.add_hline(y=0, line={"color": REFERENCE, "width": 1})
    fig.update_layout(title=title, xaxis_title="Year", yaxis_title="O − C [hours]", **_LAYOUT)
    return fig


def transit_figure(time: FloatArray, flux: FloatArray, flux_err: FloatArray, fit: Any) -> go.Figure:
    """One measured transit: detrended data and the fitted trapezoid."""
    from umbra.timing.measure import trapezoid

    b0, b1 = fit.baseline
    dt_h = (time - fit.tc) * 24
    grid = np.linspace(float(np.min(time)), float(np.max(time)), 400)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dt_h,
            y=flux / (b0 + b1 * (time - fit.tc)),
            error_y={"type": "data", "array": flux_err / b0, "thickness": 0.8},
            mode="markers",
            name="data",
            marker={"color": KEPLER, "size": 5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=(grid - fit.tc) * 24,
            y=trapezoid(grid, fit.tc, fit.depth, fit.duration, fit.ingress),
            mode="lines",
            name="fit",
            line={"color": PUBLISHED, "width": 2},
        )
    )
    fig.update_layout(
        xaxis_title="hours from fitted mid-transit",
        yaxis_title="relative flux",
        **{**_LAYOUT, "height": 320},
    )
    return fig


def posterior_figure(
    samples: FloatArray,
    names: Sequence[str],
    labels: dict[str, str],
    bounds: tuple[FloatArray, FloatArray],
    truths: dict[str, float],
) -> go.Figure:
    """Histograms of selected marginals with prior level and published values."""
    from plotly.subplots import make_subplots

    keys = [k for k in labels if k in names]
    fig = make_subplots(rows=1, cols=len(keys), subplot_titles=[labels[k] for k in keys])
    for c, key in enumerate(keys, start=1):
        j = list(names).index(key)
        lo, hi = float(bounds[0][j]), float(bounds[1][j])
        fig.add_trace(
            go.Histogram(
                x=samples[:, j],
                xbins={"start": lo, "end": hi, "size": (hi - lo) / 60},
                histnorm="probability density",
                marker_color=POSTERIOR,
                opacity=0.85,
                name="posterior",
                showlegend=c == 1,
            ),
            row=1,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[1 / (hi - lo)] * 2,
                mode="lines",
                line={"color": REFERENCE, "dash": "dash"},
                name="prior",
                showlegend=c == 1,
            ),
            row=1,
            col=c,
        )
        if key in truths:
            fig.add_vline(x=truths[key], line={"color": PUBLISHED, "width": 2}, row=1, col=c)
    fig.update_layout(**{**_LAYOUT, "height": 320}, bargap=0)
    return fig


def predictive_figure(
    observed: TransitTimes | None,
    eph: LinearEphemeris,
    epochs: FloatArray,
    times: FloatArray,
) -> go.Figure:
    """Posterior-predictive O-C band (68% and 95%) with observed points."""
    lin = eph.t0_bjd + epochs * eph.period_days
    oc = (times - lin[None, :]) * 24
    q = np.nanpercentile(oc, [2.5, 16, 50, 84, 97.5], axis=0)
    x = _year(np.nanmedian(times, axis=0))
    fig = go.Figure()
    for lo, hi, name, alpha in (
        (q[0], q[4], "95% predicted", 0.15),
        (q[1], q[3], "68% predicted", 0.35),
    ):
        fig.add_trace(
            go.Scatter(
                x=x, y=hi, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=lo,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=f"rgba(0,158,115,{alpha})",
                name=name,
                hoverinfo="skip",
            )
        )
    if observed is not None:
        fig.add_trace(
            go.Scatter(
                x=_year(observed.times_bjd),
                y=oc_hours(observed, eph),
                error_y={"type": "data", "array": observed.sigma_days * 24, "thickness": 1},
                mode="markers",
                name="measured",
                marker={"color": KEPLER, "size": 5},
            )
        )
    fig.update_layout(xaxis_title="Year", yaxis_title="O − C [hours]", **_LAYOUT)
    return fig


def ttv_curve_figure(
    sim_times: FloatArray,
    observed: TransitTimes | None = None,
    observed_eph: LinearEphemeris | None = None,
) -> go.Figure:
    """Simulated O-C curve (own linear fit removed), optionally with real data."""
    n = np.arange(len(sim_times))
    oc = (sim_times - np.polyval(np.polyfit(n, sim_times, 1), n)) * 24
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=_year(sim_times),
            y=oc,
            mode="lines+markers",
            name="simulated",
            line={"color": POSTERIOR, "width": 1.5},
            marker={"size": 3},
        )
    )
    if observed is not None and observed_eph is not None:
        fig.add_trace(
            go.Scatter(
                x=_year(observed.times_bjd),
                y=oc_hours(observed, observed_eph),
                mode="markers",
                name="measured",
                marker={"color": KEPLER, "size": 5},
            )
        )
    fig.update_layout(xaxis_title="Year", yaxis_title="O − C [hours]", **_LAYOUT)
    return fig


def training_figure(history: Sequence[dict[str, float]]) -> go.Figure:
    ep = [h["epoch"] for h in history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=ep, y=[h["train_loss"] for h in history], name="train", line={"color": KEPLER})
    )
    fig.add_trace(
        go.Scatter(
            x=ep, y=[h["val_loss"] for h in history], name="validation", line={"color": TESS}
        )
    )
    fig.update_layout(xaxis_title="epoch", yaxis_title="loss", **{**_LAYOUT, "height": 300})
    return fig


def coverage_figure(levels: Sequence[float], coverage: dict[str, list[float]]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="perfect",
            line={"color": REFERENCE, "dash": "dash"},
        )
    )
    for name, cov in coverage.items():
        fig.add_trace(go.Scatter(x=list(levels), y=cov, mode="lines+markers", name=name))
    fig.update_layout(
        xaxis_title="nominal level", yaxis_title="empirical coverage", **{**_LAYOUT, "height": 320}
    )
    return fig
