"""Plotly figures for the SmartDrive AI dashboard. Pure functions: data in, figure out."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src import config, risk, signal_processing

NAVY, PANEL, GRID, TEXT, MUTED = "#0B1628", "#13233D", "#22365A", "#E6EDF7", "#8EA0BD"
NORMAL, AGGRESSIVE, REFERENCE = "#338ced", "#e76624", "#00a888"   # validated (dataviz validator, dark surfaces)
CLASS_COLORS = {"Normal": NORMAL, "Aggressive": AGGRESSIVE}
AXIS_COLORS = ["#5AA9FF", "#FF7A90", "#B69CFF"]
BAND_COLORS = {"Low": "#3a6f8f", "Moderate": "#8a7a3a", "High": "#a8572a", "Very High": "#b03a3a"}  # muted: experimental


def _layout(fig: go.Figure, title: str | None = None, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, y=0.985, yanchor="top", yref="container", font=dict(size=15))
        if title else None,
        template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL, height=height,
        margin=dict(l=55, r=25, t=80 if title else 30, b=45), font=dict(color=TEXT, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11)),
        **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def _decimate(df: pd.DataFrame, max_points: int = 6000) -> pd.DataFrame:
    step = max(1, len(df) // max_points)
    return df.iloc[::step]


def shade_segments(fig: go.Figure, segments: pd.DataFrame | None, row: int | None = None) -> None:
    """Shade labelled ground-truth Aggressive segments (labelled demo trips only)."""
    if segments is None:
        return
    for s in segments[segments["label"] == 1].itertuples():
        kw = dict(row=row, col=1) if row else {}
        fig.add_vrect(x0=s.t_start, x1=s.t_end, fillcolor=AGGRESSIVE, opacity=0.18, line_width=0, layer="below",
                      **kw)


# ------------------------------------------------------------------------------ sensor plots
def sensor_timeseries(sig: pd.DataFrame, segments: pd.DataFrame | None = None, title: str | None = None) -> go.Figure:
    d = _decimate(sig)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Linear acceleration (m/s²)", "Angular velocity (rad/s)", "Magnitudes"))
    for i, c in enumerate(config.ACC_COLS):
        fig.add_scattergl(x=d.t, y=d[c], name=c, line=dict(width=1, color=AXIS_COLORS[i]), row=1, col=1)
    for i, c in enumerate(config.GYRO_COLS):
        fig.add_scattergl(x=d.t, y=d[c], name=c, line=dict(width=1, color=AXIS_COLORS[i]), row=2, col=1)
    fig.add_scattergl(x=d.t, y=d.acc_mag, name="|a| (m/s²)", line=dict(width=1, color="#FF7A90"), row=3, col=1)
    fig.add_scattergl(x=d.t, y=d.gyro_mag * 10, name="|ω| × 10 (rad/s)", line=dict(width=1, color=REFERENCE), row=3, col=1)
    for r in (1, 2, 3):
        shade_segments(fig, segments, row=r)
    fig.update_xaxes(title_text="Time since trip start (s)", row=3, col=1)
    _layout(fig, title, height=680)
    fig.update_layout(legend=dict(yanchor="top", y=-0.09, xanchor="left", x=0), margin=dict(b=90))
    return fig


def raw_vs_filtered(raw_grid: pd.DataFrame, sig: pd.DataFrame, column: str, t0: float, t1: float) -> go.Figure:
    r = raw_grid[(raw_grid.t >= t0) & (raw_grid.t <= t1)]
    s = sig[(sig.t >= t0) & (sig.t <= t1)]
    fig = go.Figure()
    fig.add_scatter(x=r.t, y=r[column], name="before filter", line=dict(width=1, color=MUTED))
    fig.add_scatter(x=s.t, y=s[column], name=f"after {config.LOWPASS_CUTOFF_HZ:g} Hz low-pass",
                    line=dict(width=2, color=NORMAL))
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text=column)
    return _layout(fig, f"{column}: before and after filtering")


def spectrum(sig: pd.DataFrame, columns: list[str]) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(columns):
        x = sig[c].dropna().to_numpy()
        if len(x) < 32:
            continue
        f, p = signal_processing.power_spectrum(x, config.TARGET_HZ)
        fig.add_scatter(x=f, y=p, name=c, line=dict(width=1.5, color=AXIS_COLORS[i % 3]))
    fig.add_vline(x=config.LOWPASS_CUTOFF_HZ, line_dash="dash", line_color=MUTED,
                  annotation_text="filter cutoff", annotation_font_color=MUTED)
    fig.update_yaxes(type="log", title_text="Power spectral density", dtick=1, exponentformat="power")
    fig.update_xaxes(title_text="Frequency (Hz)")
    return _layout(fig, "Frequency content (Welch PSD)")


def magnitude_histogram(sig: pd.DataFrame, reference: pd.DataFrame | None, column: str, unit: str) -> go.Figure:
    fig = go.Figure()
    fig.add_histogram(x=sig[column], name="this trip", histnorm="probability density", nbinsx=60,
                      marker_color="#5AA9FF", opacity=0.75)
    if reference is not None:
        for cls, g in reference.groupby("class"):
            fig.add_histogram(x=g[column], name=f"training: {cls}", histnorm="probability density", nbinsx=60,
                              marker_color=CLASS_COLORS[cls], opacity=0.45)
    fig.update_layout(barmode="overlay")
    hi = float(np.nanpercentile(sig[column], 99.5))
    if reference is not None:
        hi = max(hi, float(np.nanpercentile(reference[column], 99)))
    fig.update_xaxes(title_text=f"{column} ({unit})", range=[0, hi])
    fig.update_yaxes(title_text="density")
    return _layout(fig, f"Distribution of {column}")


# ------------------------------------------------------------------------------ predictions
def window_probabilities(win: pd.DataFrame, segments: pd.DataFrame | None = None) -> go.Figure:
    centre = (win.t_start + win.t_end) / 2
    fig = go.Figure()
    shade_segments(fig, segments)
    fig.add_scatter(x=centre, y=win.prob_aggressive, mode="markers+lines", name="P(aggressive) per window",
                    line=dict(color=MUTED, width=1),
                    marker=dict(size=8, color=[CLASS_COLORS[c] for c in win.predicted_class],
                                line=dict(width=0)),
                    customdata=np.c_[win.t_start, win.t_end, win.predicted_class],
                    hovertemplate="window %{customdata[0]:.0f}–%{customdata[1]:.0f}s<br>"
                                  "P(aggressive)=%{y:.2f}<br>%{customdata[2]}<extra></extra>")
    fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED)
    fig.update_yaxes(range=[-0.03, 1.03], title_text="P(aggressive)")
    fig.update_xaxes(title_text="Window centre (s)")
    note = " · shaded = ground-truth Aggressive segments" if segments is not None else ""
    return _layout(fig, f"Window predictions (blue = Normal, orange = Aggressive){note}")


def class_donut(summary: dict) -> go.Figure:
    counts = summary["window_counts"]
    fig = go.Figure(go.Pie(labels=list(counts), values=list(counts.values()), hole=0.6, sort=False,
                           marker=dict(colors=[CLASS_COLORS[k] for k in counts]), textinfo="label+value"))
    fig.update_layout(showlegend=False)
    return _layout(fig, "Windows per predicted class", height=300)


def confidence_histogram(win: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for cls, g in win.groupby("predicted_class"):
        fig.add_histogram(x=g.confidence, name=cls, marker_color=CLASS_COLORS[cls], nbinsx=10,
                          xbins=dict(start=0.5, end=1.0, size=0.05))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Model confidence (probability of the predicted class)", range=[0.5, 1.0])
    fig.update_yaxes(title_text="windows")
    return _layout(fig, "Prediction confidence", height=300)


def contribution_bars(contrib: list[tuple[str, float]], describe) -> go.Figure:
    names = [describe(f) for f, _ in contrib][::-1]
    vals = [v for _, v in contrib][::-1]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                           marker_color=[AGGRESSIVE if v > 0 else NORMAL for v in vals]))
    fig.update_xaxes(title_text="contribution (→ Aggressive, ← Normal)")
    return _layout(fig, "What pushed this window's prediction", height=260)


# ------------------------------------------------------------------------------ risk
def risk_gauge(score: float, band: str) -> go.Figure:
    steps = []
    lo = 0
    for hi, name in config.RISK_BANDS:
        steps.append(dict(range=[lo, hi], color=BAND_COLORS[name]))
        lo = hi
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=0 if np.isnan(score) else score,
        number=dict(suffix=" / 100", font=dict(size=36)),
        title=dict(text=f"Experimental risk index · <b>{band}</b>", font=dict(size=15)),
        gauge=dict(axis=dict(range=[0, 100], tickcolor=MUTED), bar=dict(color=TEXT, thickness=0.25),
                   steps=steps, bgcolor=PANEL)))
    _layout(fig, height=300)
    fig.update_layout(margin=dict(l=40, r=40, t=60, b=20))
    return fig


def risk_timeline(win: pd.DataFrame, segments: pd.DataFrame | None = None) -> go.Figure:
    tl = risk.coverage_timeline(win)
    fig = go.Figure()
    shade_segments(fig, segments)
    fig.add_scatter(x=tl.t, y=tl.prob_aggressive, mode="lines", name="mean P(aggressive) per 0.1 s",
                    line=dict(color=TEXT, width=1.5))
    # bars of exactly one sample width: each 0.1 s moment counted aggressive is drawn once, no interpolation
    agg = tl[tl.aggressive]
    fig.add_bar(x=agg.t, y=agg.prob_aggressive, width=1 / config.TARGET_HZ, name="counted as aggressive time",
                marker=dict(color="rgba(231,102,36,0.55)", line=dict(width=0)))
    fig.update_layout(bargap=0)
    fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED)
    fig.update_yaxes(range=[0, 1.02], title_text="P(aggressive)")
    fig.update_xaxes(title_text="Time since trip start (s)")
    return _layout(fig, "Risk timeline: each moment is counted once (overlapping windows averaged)", height=340)


def cumulative_risk(win: pd.DataFrame) -> go.Figure:
    tl = risk.coverage_timeline(win)
    cum = 100 * tl.aggressive.cumsum() / np.arange(1, len(tl) + 1)
    fig = go.Figure(go.Scatter(x=tl.t, y=cum, line=dict(color="#5AA9FF", width=2), name="running index"))
    lo = 0
    for hi, name in config.RISK_BANDS:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=BAND_COLORS[name], opacity=0.08, line_width=0)
        lo = hi
    fig.update_yaxes(range=[0, 100], title_text="risk index so far")
    fig.update_xaxes(title_text="Time since trip start (s)")
    return _layout(fig, "Running risk index over the trip", height=300)


# ------------------------------------------------------------------------------ model performance
def model_comparison(tbl: pd.DataFrame, baseline: float | None = None, selected: str | None = None) -> go.Figure:
    fig = go.Figure()
    for col, name, color in [("val_macro_f1", "validation (used for selection)", "#5f7896"),
                             ("test_macro_f1", "test (held-out drivers)", NORMAL)]:
        fig.add_bar(x=tbl.model, y=tbl[col], name=name, marker_color=color,
                    text=tbl[col].round(2), textposition="outside")
    if baseline is not None:
        fig.add_hline(y=baseline, line_dash="dash", line_color=REFERENCE)
        # labelled in the legend, not on the plot, so the label never overlaps the bars
        fig.add_scatter(x=[None], y=[None], mode="lines", line=dict(dash="dash", color=REFERENCE),
                        name=f"GPS speed only (reference) {baseline:.2f}")
    fig.update_yaxes(range=[0, 1.1], title_text="macro-F1")
    fig.update_layout(barmode="group")
    title = "Algorithms compared (leave-one-driver-out)" + (f" · selected: {selected}" if selected else "")
    return _layout(fig, title, height=380)


def confusion_heatmap(row: pd.Series) -> go.Figure:
    z = [[row.test_tn, row.test_fp], [row.test_fn, row.test_tp]]
    fig = go.Figure(go.Heatmap(z=z, x=["pred Normal", "pred Aggressive"], y=["true Normal", "true Aggressive"],
                               colorscale=[[0, PANEL], [1, "#2E7BD6"]], showscale=False,
                               text=[[f"TN {z[0][0]}", f"FP {z[0][1]}"], [f"FN {z[1][0]}", f"TP {z[1][1]}"]],
                               texttemplate="%{text}", textfont=dict(size=16)))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, f"Confusion matrix: {row.model}", height=300)


def window_effect(summary: pd.DataFrame, selected: str | None = None) -> go.Figure:
    fig = go.Figure()
    for m, g in summary.groupby("model", sort=False):
        g = g.sort_values("window_s")
        sel = m == selected
        fig.add_scatter(x=g.window_s, y=g.val_macro_f1, name=m, mode="lines+markers",
                        line=dict(width=3 if sel else 1.2, color=AGGRESSIVE if sel else "#6c7f99"),
                        marker=dict(size=9 if sel else 6))
    fig.update_xaxes(title_text="window length (s)", tickvals=sorted(summary.window_s.unique()))
    fig.update_yaxes(title_text="validation macro-F1")
    return _layout(fig, "Effect of window length (selected algorithm highlighted)", height=340)


def px_colors() -> list[str]:
    return ["#5AA9FF", NORMAL, AGGRESSIVE, "#B69CFF", "#FF7A90"]


def segment_bar(segments: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for cls in ["Normal", "Aggressive"]:
        g = segments[segments["class"] == cls]
        fig.add_bar(y=g.recording_id, x=g.t_end - g.t_start, base=g.t_start, orientation="h", name=cls,
                    marker_color=CLASS_COLORS[cls], customdata=g.mean_speed_mps,
                    hovertemplate="%{base:.0f}–%{x:.0f}s<br>mean speed %{customdata:.1f} m/s<extra></extra>")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Time since trip start (s)")
    return _layout(fig, "Labelled segments per trip", height=230)


def speed_vs_label(segments: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for cls in ["Normal", "Aggressive"]:
        g = segments[segments["class"] == cls]
        fig.add_scatter(x=g.t_end - g.t_start, y=g.mean_speed_mps, mode="markers", name=cls,
                        marker=dict(size=12, color=CLASS_COLORS[cls]), text=g.segment_uid)
    fig.add_hline(y=config.MOVING_SPEED_THRESHOLD, line_dash="dot", line_color=MUTED,
                  annotation_text="2 m/s", annotation_font_color=MUTED)
    fig.update_xaxes(title_text="segment duration (s)")
    fig.update_yaxes(title_text="mean GPS speed (m/s)")
    return _layout(fig, "Every Normal segment is slower than every Aggressive one", height=320)


# ------------------------------------------------------------------------------ pipeline v2 motion signals
def motion_timeseries(sig: pd.DataFrame, title: str | None = None) -> go.Figure:
    d = _decimate(sig)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Horizontal acceleration a_h (m/s²): braking, accelerating, cornering",
                                        "Vertical acceleration a_v (m/s²): road vibration",
                                        "Yaw rate (rad/s): turning"))
    fig.add_scattergl(x=d.t, y=d.a_h, name="a_h", line=dict(width=1, color="#C9D3E3"), row=1, col=1)
    fig.add_scattergl(x=d.t, y=d.a_v, name="a_v", line=dict(width=1, color="#8EA0BD"), row=2, col=1)
    fig.add_scattergl(x=d.t, y=d.yaw_rate, name="yaw rate", line=dict(width=1, color=NORMAL), row=3, col=1)
    fig.update_xaxes(title_text="Time since trip start (s)", row=3, col=1)
    _layout(fig, title, height=620)
    fig.update_layout(showlegend=False)
    return fig


def feature_vs_training(X: pd.DataFrame, ref: pd.DataFrame, features: list[str], describe) -> go.Figure:
    """This trip's window-feature medians against the training distribution per class
    (5th-95th percentile bars and median tick, from reports/v2/training_feature_reference.csv)."""
    fig = go.Figure()
    names = [describe(f) for f in features]
    for cls, color, off in [("Normal", NORMAL, -0.18), ("Aggressive", AGGRESSIVE, 0.18)]:
        r = ref[ref["class"] == cls].set_index("feature").loc[features]
        y = np.arange(len(features)) + off
        fig.add_scatter(x=r["p50"], y=y, mode="markers", name=f"training {cls} (median, 5–95 %)",
                        marker=dict(color=color, size=9, symbol="line-ns-open", line=dict(width=3)),
                        error_x=dict(type="data", symmetric=False, array=r["p95"] - r["p50"],
                                     arrayminus=r["p50"] - r["p5"], color=color, thickness=2, width=0))
    med = X[features].median()
    fig.add_scatter(x=med.values, y=np.arange(len(features)), mode="markers", name="this trip (median window)",
                    marker=dict(color=TEXT, size=11, symbol="diamond"))
    fig.update_yaxes(tickvals=np.arange(len(features)), ticktext=names, autorange="reversed")
    fig.update_xaxes(type="log", title_text="feature value (log scale)")
    return _layout(fig, "This trip compared with the training data", height=110 + 46 * len(features))
