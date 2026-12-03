from __future__ import annotations

from typing import Sequence

import numpy as np
import plotly.graph_objects as go

from amo_spectrum import Interval


def _label(pq: tuple[int, int], name: str) -> str:
    p, q = pq
    return f"{name}: {p}/{q} (q={q})"


def spectrum_containment_figure(
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    sample0: Sequence[float],
    sample1: Sequence[float],
    sample2: Sequence[float],
    intervals: Sequence[Interval],
    escaping_points: Sequence[float],
    pad: float,
) -> go.Figure:
    fig = go.Figure()
    rows = [
        (_label(pq0, "Sigma n"), np.asarray(sample0), 0.0, "#3568d4"),
        (_label(pq1, "Sigma n+1"), np.asarray(sample1), 1.0, "#159a74"),
        (_label(pq2, "Sigma n+2"), np.asarray(sample2), 2.0, "#6b4bc3"),
    ]

    for label, sample, y, color in rows:
        fig.add_trace(
            go.Scattergl(
                x=sample,
                y=np.full(sample.shape, y),
                mode="markers",
                name=label,
                marker={"size": 4, "color": color, "opacity": 0.55},
                hovertemplate=f"{label}<br>energy=%{{x:.10f}}<extra></extra>",
            )
        )

    for i, (start, end) in enumerate(intervals):
        fig.add_trace(
            go.Scatter(
                x=[start - pad, end + pad],
                y=[-0.42, -0.42],
                mode="lines",
                name="padded cover" if i == 0 else None,
                showlegend=i == 0,
                line={"color": "#111827", "width": 8},
                hovertemplate="cover interval<br>energy=%{x:.10f}<extra></extra>",
            )
        )

    escaping = np.asarray(escaping_points)
    if escaping.size:
        fig.add_trace(
            go.Scattergl(
                x=escaping,
                y=np.full(escaping.shape, 2.28),
                mode="markers",
                name="escaping points",
                marker={
                    "size": 9,
                    "color": "#e11d48",
                    "symbol": "x",
                    "line": {"width": 2, "color": "#e11d48"},
                },
                hovertemplate="escape<br>energy=%{x:.10f}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Sampled Spectra and Containment Cover",
        xaxis_title="Energy",
        yaxis={
            "tickmode": "array",
            "tickvals": [-0.42, 0, 1, 2, 2.28],
            "ticktext": ["cover", "n", "n+1", "n+2", "escapes"],
            "range": [-0.75, 2.55],
        },
        height=520,
        margin={"l": 40, "r": 20, "t": 60, "b": 45},
        legend={"orientation": "h", "y": 1.08},
        hovermode="closest",
        template="plotly_white",
    )
    return fig


def interval_spectrum_figure(
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    spectrum0: Sequence[Interval],
    spectrum1: Sequence[Interval],
    spectrum2: Sequence[Interval],
    cover_intervals: Sequence[Interval],
    union12_intervals: Sequence[Interval],
    escape_intervals: Sequence[Interval],
    x_range: tuple[float, float] | None = None,
) -> go.Figure:
    def interval_trace_points(intervals: Sequence[Interval], y: float) -> tuple[list[float | None], list[float | None]]:
        xs: list[float | None] = []
        ys: list[float | None] = []
        for start, end in intervals:
            xs.extend([start, end, None])
            ys.extend([y, y, None])
        return xs, ys

    fig = go.Figure()
    rows = [
        ("cover n+n+1", cover_intervals, -0.55, "#111827", 9),
        (_label(pq0, "Sigma n"), spectrum0, 0.0, "#3568d4", 7),
        (_label(pq1, "Sigma n+1"), spectrum1, 1.0, "#159a74", 7),
        (_label(pq2, "Sigma n+2"), spectrum2, 2.0, "#6b4bc3", 7),
        ("union n+1+n+2", union12_intervals, 3.0, "#d97706", 8),
    ]

    for label, intervals, y, color, width in rows:
        xs, ys = interval_trace_points(intervals, y)
        fig.add_trace(
            go.Scattergl(
                x=xs,
                y=ys,
                mode="lines",
                name=label,
                line={"color": color, "width": width},
                hovertemplate=f"{label}<br>%{{x:.10f}}<extra></extra>",
            )
        )

    if escape_intervals:
        xs, ys = interval_trace_points(escape_intervals, 2.32)
        fig.add_trace(
            go.Scattergl(
                x=xs,
                y=ys,
                mode="lines",
                name="escape intervals",
                line={"color": "#e11d48", "width": 12},
                hovertemplate="escape interval<br>%{x:.10f}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Chambers Interval Spectrum Strips",
        xaxis_title="Energy",
        yaxis={
            "tickmode": "array",
            "tickvals": [-0.55, 0, 1, 2, 2.32, 3],
            "ticktext": ["cover", "n", "n+1", "n+2", "escapes", "n+1 union n+2"],
            "range": [-0.9, 3.35],
        },
        height=620,
        margin={"l": 40, "r": 20, "t": 60, "b": 45},
        legend={"orientation": "h", "y": 1.08},
        hovermode="closest",
        template="plotly_white",
    )
    if x_range is not None:
        fig.update_xaxes(range=[float(x_range[0]), float(x_range[1])])
    return fig


def density_figure(
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    sample0: Sequence[float],
    sample1: Sequence[float],
    sample2: Sequence[float],
) -> go.Figure:
    fig = go.Figure()
    traces = [
        (_label(pq0, "Sigma n"), sample0, "#3568d4"),
        (_label(pq1, "Sigma n+1"), sample1, "#159a74"),
        (_label(pq2, "Sigma n+2"), sample2, "#6b4bc3"),
    ]
    for label, sample, color in traces:
        fig.add_trace(
            go.Histogram(
                x=np.asarray(sample),
                name=label,
                opacity=0.55,
                marker_color=color,
                nbinsx=180,
                hovertemplate=f"{label}<br>energy bin=%{{x}}<br>count=%{{y}}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Sampled Eigenvalue Density",
        xaxis_title="Energy",
        yaxis_title="Count",
        barmode="overlay",
        height=420,
        margin={"l": 40, "r": 20, "t": 60, "b": 45},
        legend={"orientation": "h", "y": 1.08},
        template="plotly_white",
    )
    return fig
