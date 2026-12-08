"""Plotly figures for the SmartDrive AI dashboard. Pure functions: data in, figure out.

Colours: Normal = blue, Aggressive = amber, experimental risk = purple, sensor signals = cyan,
GPS-only reference = slate (dashed). All values plotted come from the pipeline or from the
saved evaluation files; nothing here invents data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.theme import (AGGRESSIVE, ALERT, BORDER, CYAN, EXPERIMENTAL, FAINT, MUTED, NORMAL, OK, PANEL, PANEL_HI,
                       REFERENCE, TEXT)
from src import config, risk, signal_processing

CLASS_COLORS = {"Normal": NORMAL, "Aggressive": AGGRESSIVE}
AXIS_COLORS = [CYAN, NORMAL, AGGRESSIVE]
BAND_COLORS = {"Low": "#2B2F5C", "Moderate": "#46387A", "High": "#644A9E", "Very High": "#8A63D2"}  # purple: experimental
PROB_SCALE = [[0, NORMAL], [0.5, "#8C93B0"], [1, AGGRESSIVE]]
FONT = "Inter, system-ui, sans-serif"
MONO = "JetBrains Mono, ui-monospace, monospace"
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def _layout(fig: go.Figure, title: str | None = None, height: int = 340, **kw) -> go.Figure:
    fig.update_layout(
        # an explicit empty title: with plotly 7, title=None makes the browser draw the word "undefined"
        title=dict(text=title or "", x=0.015, y=0.97, yanchor="top", yref="container", font=dict(size=14, color=TEXT)),
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        margin=dict(l=52, r=20, t=58 if title else 22, b=40), font=dict(color=TEXT, size=12, family=FONT),
        hoverlabel=dict(bgcolor=PANEL_HI, bordercolor=BORDER, font=dict(family=FONT, color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11, color=MUTED)),
        **kw)
    fig.update_xaxes(gridcolor="rgba(28,42,69,.7)", zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="rgba(28,42,69,.7)", zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED))
    return fig


def _decimate(df: pd.DataFrame, max_points: int = 4000) -> pd.DataFrame:
    step = max(1, len(df) // max_points)
    return df.iloc[::step]


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ------------------------------------------------------------------------------ trip geometry
def route_xy(route: pd.DataFrame) -> pd.DataFrame:
    """Local east/north coordinates (km) of a GPS route, for an offline track view."""
    lat0, lon0 = route.lat.mean(), route.lon.mean()
    return route.assign(x=(route.lon - lon0) * np.cos(np.radians(lat0)) * 111.32,
                        y=(route.lat - lat0) * 110.54)


def _prob_at(tl: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    p = np.interp(t, tl.t, tl.prob_aggressive.fillna(-1), left=np.nan, right=np.nan)
    return np.where(p < 0, np.nan, p)


# ------------------------------------------------------------------------------ behaviour strip
def behaviour_strip(win: pd.DataFrame, height: int = 120, title: str | None = None) -> go.Figure:
    """Trip timeline coloured by P(aggressive) of each 0.1 s moment (mean of the covering windows)."""
    tl = risk.coverage_timeline(win)
    d = _decimate(tl, 2500)
    fig = go.Figure(go.Heatmap(x=d.t, y=[0], z=[d.prob_aggressive], zmin=0, zmax=1, colorscale=PROB_SCALE, showscale=False,
                               hovertemplate="t %{x:.0f} s<br>P(aggressive) %{z:.2f}<extra></extra>"))
    fig.update_yaxes(visible=False)
    fig.update_xaxes(title_text="time (s)", showgrid=False)
    _layout(fig, title, height=height)
    fig.update_layout(margin=dict(l=12, r=12, t=40 if title else 8, b=36))
    return fig


# ------------------------------------------------------------------------------ trip replay
def _runs(t, mask):
    """(start, end) times of contiguous True runs: shaded spans (Plotly's fill ignores NaN gaps)."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    return [(t[a], t[b - 1]) for a, b in zip(edges[::2], edges[1::2])]


def replay_figure(sig: pd.DataFrame, win: pd.DataFrame, route: pd.DataFrame | None, events: pd.DataFrame,
                  n_frames: int = 150) -> go.Figure:
    """Animated replay: vehicle marker on the GPS track (if available) synchronised with cursors on
    speed / horizontal acceleration / P(aggressive). Animation runs in the browser (play, pause, scrub)."""
    tl = risk.coverage_timeline(win)
    s = _decimate(sig, 2500)
    has_route = route is not None and len(route) > 2
    labels = (["Speed (km/h) · GPS, display only"] if has_route else ["Yaw rate (rad/s)"]) + \
             ["Horizontal acceleration a_h (m/s²)", "P(aggressive) · model output"]
    if has_route:
        fig = make_subplots(rows=3, cols=2, column_widths=[0.42, 0.58], horizontal_spacing=0.06, vertical_spacing=0.14,
                            specs=[[{"rowspan": 3}, {}], [None, {}], [None, {}]],
                            subplot_titles=["Route · coloured by P(aggressive)", *labels])
        rc = [(1, 2), (2, 2), (3, 2)]
    else:
        fig = make_subplots(rows=3, cols=1, vertical_spacing=0.12, subplot_titles=labels, shared_xaxes=True)
        rc = [(1, 1), (2, 1), (3, 1)]

    # ---- static traces
    if has_route:
        r = route_xy(route)
        p = _prob_at(tl, r.t.to_numpy())
        fig.add_scatter(x=r.x, y=r.y, mode="lines", line=dict(color=BORDER, width=9), hoverinfo="skip", row=1, col=1)
        fig.add_scatter(x=r.x, y=r.y, mode="markers", row=1, col=1, name="route",
                        marker=dict(size=5, color=np.nan_to_num(p, nan=0.5), colorscale=PROB_SCALE, cmin=0, cmax=1),
                        customdata=np.c_[r.t, r.speed_kmh, np.nan_to_num(p, nan=-1)],
                        hovertemplate="t %{customdata[0]:.0f} s · %{customdata[1]:.0f} km/h<br>P(aggr.) %{customdata[2]:.2f}<extra></extra>")
        fig.add_scatter(x=r.x.iloc[[0]], y=r.y.iloc[[0]], mode="markers+text", text=["START"], textposition="bottom center",
                        textfont=dict(size=10, color=MUTED, family=MONO), marker=dict(size=11, color=OK, symbol="circle"),
                        hoverinfo="skip", row=1, col=1)
        if len(events):
            ex = np.interp(events.t, r.t, r.x)
            ey = np.interp(events.t, r.t, r.y)
            for kind, g in events.assign(x=ex, y=ey).groupby("kind"):
                fig.add_scatter(x=g.x, y=g.y, mode="markers", name=kind, row=1, col=1,
                                marker=dict(size=11, symbol=EVENT_STYLE[kind][1], color=EVENT_STYLE[kind][0],
                                            line=dict(color="#060B16", width=1.5)),
                                customdata=np.c_[g.t, g.value], hovertemplate=kind + " · t %{customdata[0]:.0f} s · %{customdata[1]:.2f}<extra></extra>")
        fig.update_xaxes(visible=False, row=1, col=1)
        fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1, row=1, col=1)
        rs = route.set_index("t").speed_kmh
        top_x, top_y = route.t, route.speed_kmh
        fig.add_scatter(x=top_x, y=top_y, mode="lines", line=dict(color=REFERENCE, width=1.6), fill="tozeroy",
                        fillcolor=_rgba(REFERENCE, .08), name="speed", hovertemplate="%{y:.0f} km/h<extra></extra>",
                        row=rc[0][0], col=rc[0][1])
        top_range = [0, float(rs.max()) * 1.1 + 1]
    else:
        fig.add_scatter(x=s.t, y=s.yaw_rate, mode="lines", line=dict(color=NORMAL, width=1.2), name="yaw rate",
                        hovertemplate="%{y:.3f} rad/s<extra></extra>", row=rc[0][0], col=rc[0][1])
        lim = float(np.nanmax(np.abs(s.yaw_rate))) * 1.1 + 1e-3
        top_range = [-lim, lim]
    fig.add_scatter(x=s.t, y=s.a_h, mode="lines", line=dict(color=CYAN, width=1.2), name="a_h",
                    hovertemplate="%{y:.2f} m/s²<extra></extra>", row=rc[1][0], col=rc[1][1])
    ah_hi = float(np.nanmax(s.a_h)) * 1.15 + 0.1
    if len(events):
        for kind, g in events.groupby("kind"):
            fig.add_scatter(x=g.t, y=np.full(len(g), ah_hi * 0.93), mode="markers", showlegend=not has_route, name=kind, legendgroup=kind,
                            marker=dict(size=9, symbol=EVENT_STYLE[kind][1], color=EVENT_STYLE[kind][0]),
                            hovertemplate=kind + " · t %{x:.0f} s<extra></extra>", row=rc[1][0], col=rc[1][1])
    d = _decimate(tl, 2500)
    for t0, t1 in _runs(d.t.to_numpy(), (d.prob_aggressive >= 0.5).to_numpy()):
        fig.add_vrect(x0=t0, x1=t1, fillcolor=AGGRESSIVE, opacity=0.25, line_width=0, layer="below",
                      row=rc[2][0], col=rc[2][1])
    fig.add_scatter(x=d.t, y=d.prob_aggressive, mode="lines", line=dict(color=TEXT, width=1.4), name="P(aggressive)",
                    hovertemplate="P %{y:.2f}<extra></extra>", row=rc[2][0], col=rc[2][1])
    fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED, row=rc[2][0], col=rc[2][1])
    fig.update_yaxes(range=top_range, row=rc[0][0], col=rc[0][1])
    fig.update_yaxes(range=[0, ah_hi], row=rc[1][0], col=rc[1][1])
    fig.update_yaxes(range=[-0.02, 1.02], row=rc[2][0], col=rc[2][1])
    t_lo, t_hi = float(sig.t.min()), float(sig.t.max())
    for rr, cc in rc:
        fig.update_xaxes(range=[t_lo, t_hi], row=rr, col=cc)
    fig.update_xaxes(title_text="time (s)", row=rc[2][0], col=rc[2][1])

    # ---- animated traces: vehicle marker + three cursors
    times = np.linspace(t_lo, t_hi, n_frames)
    ranges = [top_range, [0, ah_hi], [-0.02, 1.02]]
    first = len(fig.data)

    def frame_traces(t: float) -> list[go.Scatter]:
        out = []
        if has_route:
            out.append(go.Scatter(x=[np.interp(t, r.t, r.x)], y=[np.interp(t, r.t, r.y)], mode="markers",
                                  marker=dict(size=18, color=CYAN, symbol="circle", line=dict(color="#E0FBFF", width=3)),
                                  hoverinfo="skip", showlegend=False))
        for lo_hi in ranges:
            out.append(go.Scatter(x=[t, t], y=lo_hi, mode="lines", line=dict(color=CYAN, width=1.5), hoverinfo="skip",
                                  showlegend=False))
        return out

    targets = ([(1, 1)] if has_route else []) + rc
    for tr, (rr, cc) in zip(frame_traces(times[0]), targets):
        fig.add_trace(tr, row=rr, col=cc)
    anim_idx = list(range(first, len(fig.data)))

    def readout(t: float) -> str:
        p = _prob_at(tl, np.array([t]))[0]
        sp = f" · {np.interp(t, route.t, route.speed_kmh):.0f} km/h" if has_route else ""
        pr = "—" if np.isnan(p) else f"{p:.2f}"
        return f"▶ {int(t // 60)}:{int(t % 60):02d}{sp} · P(aggr.) {pr}"

    # the readout lives in the layout title, so frames update it without touching the subplot titles
    fig.frames = [go.Frame(name=f"{k}", data=frame_traces(t), traces=anim_idx, layout=go.Layout(title=dict(text=readout(t))))
                  for k, t in enumerate(times)]
    _layout(fig, readout(times[0]), height=560 if has_route else 600)
    fig.update_layout(
        title=dict(font=dict(family=MONO, size=13, color=CYAN), x=0.015),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
        margin=dict(l=20, r=16, t=60, b=110),
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0.0, y=-0.2, xanchor="left", yanchor="top",
                          bgcolor=PANEL_HI, bordercolor=BORDER, font=dict(color=TEXT, family=MONO, size=12), pad=dict(r=8, t=4),
                          buttons=[dict(label="▶  Play", method="animate",
                                        args=[None, dict(frame=dict(duration=110, redraw=False), transition=dict(duration=0),
                                                         fromcurrent=True, mode="immediate")]),
                                   dict(label="❚❚  Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.17, y=-0.17, len=0.83, xanchor="left", yanchor="top", pad=dict(t=4, b=4),
                      bgcolor=PANEL_HI, bordercolor=BORDER, activebgcolor=CYAN, tickcolor=FAINT,
                      font=dict(color=MUTED, size=10, family=MONO),
                      currentvalue=dict(visible=False),
                      steps=[dict(method="animate", label=f"{t:.0f}" if k % 25 == 0 else "",
                                  args=[[f"{k}"], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                                       transition=dict(duration=0))])
                             for k, t in enumerate(times)])])
    for tr in fig.data:
        if tr.name not in EVENT_STYLE:
            tr.showlegend = False
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=MUTED, family=FONT)
    return fig


EVENT_STYLE = {
    "Strong horizontal force": (AGGRESSIVE, "triangle-down"),
    "Turn": (NORMAL, "diamond"),
    "Outside training range": (ALERT, "x"),
}


def route_map(route: pd.DataFrame, win: pd.DataFrame, events: pd.DataFrame) -> go.Figure:
    """Street-map view (MapLibre, CARTO dark tiles fetched by the browser) of the GPS route."""
    tl = risk.coverage_timeline(win)
    p = _prob_at(tl, route.t.to_numpy())
    fig = go.Figure()
    fig.add_scattermap(lat=route.lat, lon=route.lon, mode="lines", line=dict(color="#1C2A45", width=8), hoverinfo="skip",
                       showlegend=False)
    fig.add_scattermap(lat=route.lat, lon=route.lon, mode="markers", name="route",
                       marker=dict(size=6, color=np.nan_to_num(p, nan=0.5), colorscale=PROB_SCALE, cmin=0, cmax=1),
                       customdata=np.c_[route.t, route.speed_kmh], showlegend=False,
                       hovertemplate="t %{customdata[0]:.0f} s · %{customdata[1]:.0f} km/h<extra></extra>")
    if len(events):
        for kind, g in events.groupby("kind"):
            fig.add_scattermap(lat=np.interp(g.t, route.t, route.lat), lon=np.interp(g.t, route.t, route.lon),
                               mode="markers", name=kind, marker=dict(size=11, color=EVENT_STYLE[kind][0]),
                               hovertemplate=kind + "<extra></extra>")
    fig.update_layout(map=dict(style="carto-darkmatter", center=dict(lat=route.lat.mean(), lon=route.lon.mean()),
                               zoom=_zoom(route)))
    _layout(fig, None, height=520)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top",
                                                                   bgcolor=_rgba(PANEL, .85)))
    return fig


def _zoom(route: pd.DataFrame) -> float:
    span = max(route.lat.max() - route.lat.min(), (route.lon.max() - route.lon.min()) * np.cos(np.radians(route.lat.mean())))
    return float(np.clip(np.log2(360 / max(span, 1e-4)) - 1.3, 3, 16))


def window_probabilities(win: pd.DataFrame) -> go.Figure:
    centre = (win.t_start + win.t_end) / 2
    fig = go.Figure()
    fig.add_scatter(x=centre, y=win.prob_aggressive, mode="lines+markers", name="P(aggressive) per window",
                    line=dict(color=FAINT, width=1.2, shape="spline"),
                    marker=dict(size=10, color=[CLASS_COLORS[c] for c in win.predicted_class],
                                line=dict(width=1.5, color="#060B16"),
                                symbol=["circle" if ok else "x" for ok in win.get("in_training_range", pd.Series(True, index=win.index))]),
                    customdata=np.c_[win.t_start, win.t_end, win.predicted_class],
                    hovertemplate="window %{customdata[0]:.0f}–%{customdata[1]:.0f} s<br>P(aggressive) %{y:.2f}<br>%{customdata[2]}<extra></extra>")
    fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED, annotation_text="decision 0.5", annotation_font_color=MUTED,
                  annotation_position="top left")
    fig.update_yaxes(range=[-0.03, 1.05], title_text="P(aggressive)")
    fig.update_xaxes(title_text="window centre (s)")
    return _layout(fig, None, height=300)


def class_donut(summary: dict, height: int = 260) -> go.Figure:
    counts = summary["window_counts"]
    fig = go.Figure(go.Pie(labels=list(counts), values=list(counts.values()), hole=0.72, sort=False,
                           marker=dict(colors=[CLASS_COLORS[k] for k in counts], line=dict(color="#060B16", width=3)),
                           textinfo="none", hovertemplate="%{label}: %{value} windows<extra></extra>"))
    total = sum(counts.values())
    fig.add_annotation(text=f"<b>{total}</b><br><span style='font-size:11px;color:{MUTED}'>windows</span>", showarrow=False,
                       font=dict(size=24, family=MONO, color=TEXT))
    _layout(fig, None, height=height)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center", yanchor="top"),
                      margin=dict(l=10, r=10, t=10, b=30))
    return fig


def contribution_bars(contrib: list[tuple[str, float]], describe) -> go.Figure:
    names = [describe(f) for f, _ in contrib][::-1]
    vals = [v for _, v in contrib][::-1]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker=dict(color=[AGGRESSIVE if v > 0 else NORMAL for v in vals],
                                                                          cornerradius=4)))
    fig.add_vline(x=0, line_color=BORDER)
    fig.update_xaxes(title_text="← towards Normal · change in P(aggressive) · towards Aggressive →")
    return _layout(fig, None, height=280)


# ------------------------------------------------------------------------------ risk (experimental)
def risk_gauge(score: float, band: str) -> go.Figure:
    steps, lo = [], 0
    for hi, name in config.RISK_BANDS:
        steps.append(dict(range=[lo, hi], color=BAND_COLORS[name]))
        lo = hi
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=0 if np.isnan(score) else score,
        number=dict(suffix="", font=dict(size=46, family=MONO, color=EXPERIMENTAL)),
        title=dict(text=f"<span style='font-size:12px;color:{MUTED}'>EXPERIMENTAL RISK INDEX</span><br><b>{band}</b>",
                   font=dict(size=16)),
        gauge=dict(shape="angular", axis=dict(range=[0, 100], tickcolor=MUTED, tickfont=dict(color=MUTED)),
                   bar=dict(color=EXPERIMENTAL, thickness=0.28), steps=steps, bgcolor=PANEL, borderwidth=0)))
    _layout(fig, None, height=290)
    fig.update_layout(margin=dict(l=30, r=30, t=70, b=10))
    return fig


def risk_timeline(win: pd.DataFrame, events: pd.DataFrame) -> go.Figure:
    """Colour-coded segments (Normal / Aggressive / not analysed), events lane and the probability curve."""
    tl = risk.coverage_timeline(win)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.2, 0.16, 0.64], vertical_spacing=0.04)
    for seg in episodes(win, all_states=True).itertuples():
        color = {"Aggressive": AGGRESSIVE, "Normal": NORMAL, "Not analysed": "#26324A"}[seg.state]
        fig.add_shape(type="rect", x0=seg.t0, x1=seg.t1, y0=0, y1=1, fillcolor=color, line=dict(width=1, color="#060B16"),
                      row=1, col=1)
        fig.add_scatter(x=[(seg.t0 + seg.t1) / 2], y=[0.5], mode="markers", marker=dict(size=1, color=color, opacity=0),
                        hovertemplate=f"{seg.state}: {seg.t0:.0f}–{seg.t1:.0f} s<extra></extra>", showlegend=False, row=1, col=1)
    if len(events):
        for kind, g in events.groupby("kind"):
            fig.add_scatter(x=g.t, y=np.full(len(g), 0.5), mode="markers", name=kind, row=2, col=1,
                            marker=dict(size=11, symbol=EVENT_STYLE[kind][1], color=EVENT_STYLE[kind][0]),
                            customdata=g.value, hovertemplate=kind + " · t %{x:.0f} s · %{customdata:.2f}<extra></extra>")
    for t0, t1 in _runs(tl.t.to_numpy(), tl.aggressive.fillna(False).to_numpy(bool)):
        fig.add_vrect(x0=t0, x1=t1, fillcolor=AGGRESSIVE, opacity=0.22, line_width=0, layer="below", row=3, col=1)
    fig.add_scatter(x=tl.t, y=tl.prob_aggressive, mode="lines", line=dict(color=TEXT, width=1.5), name="P(aggressive)",
                    hovertemplate="t %{x:.0f} s · P %{y:.2f}<extra></extra>", row=3, col=1)
    fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED, row=3, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=1, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=2, col=1)
    fig.update_yaxes(range=[0, 1.02], title_text="P(aggressive)", row=3, col=1)
    fig.update_xaxes(title_text="time since trip start (s)", row=3, col=1)
    _layout(fig, None, height=420)
    fig.update_layout(legend=dict(y=1.04))
    fig.add_annotation(text="SEGMENTS", xref="paper", yref="y domain", x=0, y=1.25, showarrow=False, xanchor="left",
                       font=dict(size=10, color=MUTED, family=MONO))
    fig.add_annotation(text="EVENTS · threshold rules", xref="paper", yref="y2 domain", x=0, y=1.3, showarrow=False,
                       xanchor="left", font=dict(size=10, color=MUTED, family=MONO))
    return fig


def episodes(win: pd.DataFrame, all_states: bool = False) -> pd.DataFrame:
    """Contiguous runs of the coverage timeline: Aggressive (mean P ≥ 0.5), Normal, or Not analysed."""
    tl = risk.coverage_timeline(win)
    dt = 1 / config.TARGET_HZ
    state = np.where(tl.n_windows == 0, "Not analysed", np.where(tl.aggressive, "Aggressive", "Normal"))
    change = np.r_[True, state[1:] != state[:-1]]
    gid = np.cumsum(change)
    out = (pd.DataFrame({"g": gid, "t": tl.t, "state": state, "p": tl.prob_aggressive})
           .groupby("g").agg(state=("state", "first"), t0=("t", "min"), t1=("t", "max"), mean_p=("p", "mean"),
                             peak_p=("p", "max")))
    out["t1"] = out.t1 + dt
    out["duration_s"] = out.t1 - out.t0
    return out if all_states else out[out.state == "Aggressive"].reset_index(drop=True)


def cumulative_risk(win: pd.DataFrame) -> go.Figure:
    tl = risk.coverage_timeline(win)
    analysed = tl.n_windows > 0
    cum = 100 * (tl.aggressive & analysed).cumsum() / np.maximum(1, analysed.cumsum())
    fig = go.Figure()
    lo = 0
    for hi, name in config.RISK_BANDS:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=BAND_COLORS[name], opacity=0.18, line_width=0,
                      annotation_text=name, annotation_position="right", annotation_font=dict(size=10, color=MUTED))
        lo = hi
    fig.add_scatter(x=tl.t, y=cum, line=dict(color=EXPERIMENTAL, width=2.4), name="running index",
                    hovertemplate="t %{x:.0f} s · index %{y:.0f}<extra></extra>")
    fig.update_yaxes(range=[0, 100], title_text="index so far")
    fig.update_xaxes(title_text="time since trip start (s)")
    _layout(fig, None, height=290)
    fig.update_layout(margin=dict(r=80))
    return fig


# ------------------------------------------------------------------------------ sensor lab
def axis_traces(sig: pd.DataFrame, cols: list[str], unit: str, height: int = 260) -> go.Figure:
    d = _decimate(sig)
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_scattergl(x=d.t, y=d[c], name=c.replace("a", "acc ").replace("g", "gyro ") if len(c) == 2 else c,
                          line=dict(width=1, color=AXIS_COLORS[i % 3]), hovertemplate=f"{c} %{{y:.3f}} {unit}<extra></extra>")
    fig.update_yaxes(title_text=unit)
    fig.update_xaxes(title_text="time (s)")
    return _layout(fig, None, height=height)


def motion_timeseries(sig: pd.DataFrame) -> go.Figure:
    d = _decimate(sig)
    rows = [("a_h", "a_h · horizontal (m/s²)", CYAN), ("a_v", "a_v · vertical (m/s²)", EXPERIMENTAL),
            ("jerk_h", "jerk_h (m/s³)", AGGRESSIVE), ("yaw_rate", "yaw rate (rad/s)", NORMAL)]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05, subplot_titles=[r[1] for r in rows])
    for k, (c, _, col) in enumerate(rows, 1):
        fig.add_scattergl(x=d.t, y=d[c], name=c, line=dict(width=1, color=col), row=k, col=1,
                          hovertemplate=f"{c} %{{y:.3f}}<extra></extra>")
    fig.update_xaxes(title_text="time (s)", row=4, col=1)
    _layout(fig, None, height=600)
    fig.update_layout(showlegend=False)
    for a in fig.layout.annotations:
        a.font = dict(size=11, color=MUTED, family=MONO)
        a.x, a.xanchor = 0, "left"
    return fig


def raw_vs_filtered(raw_grid: pd.DataFrame, sig: pd.DataFrame, column: str, t0: float, t1: float) -> go.Figure:
    r = raw_grid[(raw_grid.t >= t0) & (raw_grid.t <= t1)]
    s = sig[(sig.t >= t0) & (sig.t <= t1)]
    fig = go.Figure()
    fig.add_scatter(x=r.t, y=r[column], name="before filter", line=dict(width=1, color=FAINT))
    fig.add_scatter(x=s.t, y=s[column], name=f"after {config.LOWPASS_CUTOFF_HZ:g} Hz low-pass", line=dict(width=2.2, color=CYAN))
    fig.update_xaxes(title_text="time (s)")
    fig.update_yaxes(title_text=column)
    return _layout(fig, None, height=280)


def spectrum(sig: pd.DataFrame, columns: list[str]) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(columns):
        x = sig[c].dropna().to_numpy()
        if len(x) < 32:
            continue
        f, p = signal_processing.power_spectrum(x, config.TARGET_HZ)
        fig.add_scatter(x=f, y=p, name=c, line=dict(width=1.6, color=AXIS_COLORS[i % 3]))
    fig.add_vrect(x0=config.LOWPASS_CUTOFF_HZ, x1=config.TARGET_HZ / 2, fillcolor=FAINT, opacity=0.18, line_width=0,
                  annotation_text="removed by filter", annotation_font=dict(color=MUTED, size=10), annotation_position="top left")
    fig.update_yaxes(type="log", title_text="PSD", dtick=1, exponentformat="power")
    fig.update_xaxes(title_text="frequency (Hz)")
    return _layout(fig, None, height=280)


def feature_vs_training(X: pd.DataFrame, ref: pd.DataFrame, features: list[str], describe) -> go.Figure:
    """This trip's median window features against the training distribution per class (5–95 % bars)."""
    fig = go.Figure()
    names = [describe(f) for f in features]
    for cls, color, off in [("Normal", NORMAL, -0.2), ("Aggressive", AGGRESSIVE, 0.2)]:
        r = ref[ref["class"] == cls].set_index("feature").loc[features]
        y = np.arange(len(features)) + off
        fig.add_scatter(x=r["p50"], y=y, mode="markers", name=f"training {cls} (median, 5–95 %)",
                        marker=dict(color=color, size=9, symbol="line-ns-open", line=dict(width=3)),
                        error_x=dict(type="data", symmetric=False, array=r["p95"] - r["p50"], arrayminus=r["p50"] - r["p5"],
                                     color=color, thickness=2.5, width=0))
    med = X[features].median()
    fig.add_scatter(x=med.values, y=np.arange(len(features)), mode="markers", name="this trip (median window)",
                    marker=dict(color=CYAN, size=12, symbol="diamond", line=dict(color="#060B16", width=1.5)))
    fig.update_yaxes(tickvals=np.arange(len(features)), ticktext=names, autorange="reversed")
    fig.update_xaxes(type="log", title_text="feature value (log scale)")
    return _layout(fig, None, height=90 + 48 * len(features))


def sparkline(t: pd.Series, y: pd.Series, color: str, height: int = 90) -> go.Figure:
    d = _decimate(pd.DataFrame({"t": t, "y": y}), 800)
    fig = go.Figure(go.Scatter(x=d.t, y=d.y, mode="lines", line=dict(color=color, width=1.4), fill="tozeroy",
                               fillcolor=_rgba(color, .08), hovertemplate="%{y:.2f}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    _layout(fig, None, height=height)
    fig.update_layout(margin=dict(l=4, r=4, t=4, b=4), showlegend=False)
    return fig


# ------------------------------------------------------------------------------ model performance
def model_comparison(tbl: pd.DataFrame, baseline: float | None = None, selected: str | None = None) -> go.Figure:
    tbl = tbl.sort_values("test_macro_f1")
    fig = go.Figure()
    fig.add_bar(y=tbl.model, x=tbl.val_macro_f1, orientation="h", name="validation (selection)",
                marker=dict(color=_rgba(MUTED, .35), cornerradius=4), text=tbl.val_macro_f1.round(3), textposition="inside",
                insidetextfont=dict(family=MONO, size=11))
    fig.add_bar(y=tbl.model, x=tbl.test_macro_f1, orientation="h", name="test · unseen drivers",
                marker=dict(color=[CYAN if m == selected else NORMAL for m in tbl.model], cornerradius=4),
                text=tbl.test_macro_f1.round(3), textposition="inside", insidetextfont=dict(family=MONO, size=11))
    if baseline is not None:
        fig.add_vline(x=baseline, line_dash="dash", line_color=REFERENCE)
        fig.add_scatter(x=[None], y=[None], mode="lines", line=dict(dash="dash", color=REFERENCE),
                        name=f"GPS speed only (reference) {baseline:.2f}")
    fig.update_xaxes(range=[0, 1], title_text="macro-F1")
    fig.update_layout(barmode="group", bargap=0.25)
    fig = _layout(fig, None, height=380)
    fig.update_layout(legend=dict(orientation="h", x=0, y=-0.3, xanchor="left", yanchor="top"),
                      margin=dict(b=110))
    return fig


def confusion_heatmap(tn: int, fp: int, fn: int, tp: int) -> go.Figure:
    z = np.array([[tn, fp], [fn, tp]], dtype=float)
    rown = z / z.sum(axis=1, keepdims=True)
    text = [[f"<b>{int(z[i, j])}</b><br><span style='font-size:11px'>{100 * rown[i, j]:.0f} % of row</span>"
             for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=rown, x=["pred. Normal", "pred. Aggressive"], y=["true Normal", "true Aggressive"],
                               colorscale=[[0, "#0B1528"], [1, "#0E7490"]], zmin=0, zmax=1, showscale=False, text=text,
                               texttemplate="%{text}", textfont=dict(size=18, family=MONO), xgap=4, ygap=4,
                               hovertemplate="%{y} → %{x}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return _layout(fig, None, height=300)


def roc_pr(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], kind: str, selected: str, prevalence: float | None = None) -> go.Figure:
    fig = go.Figure()
    if kind == "roc":
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=FAINT, dash="dot"), name="chance", hoverinfo="skip")
    elif prevalence is not None:
        fig.add_hline(y=prevalence, line_dash="dot", line_color=FAINT, annotation_text=f"chance {prevalence:.2f}",
                      annotation_position="bottom left", annotation_font_color=MUTED)
    for name, (x, y, area) in curves.items():
        sel = name == selected
        fig.add_scatter(x=x, y=y, mode="lines", name=f"{name} {area:.2f}",
                        line=dict(color=CYAN if sel else _rgba(MUTED, .55), width=3 if sel else 1.3),
                        hovertemplate=f"{name}<extra></extra>")
    if kind == "roc":
        fig.update_xaxes(title_text="false-positive rate", range=[0, 1])
        fig.update_yaxes(title_text="true-positive rate (aggressive recall)", range=[0, 1.01])
    else:
        fig.update_xaxes(title_text="recall (aggressive)", range=[0, 1])
        fig.update_yaxes(title_text="precision (aggressive)", range=[0, 1.01])
    _layout(fig, None, height=360)
    fig.update_layout(legend=dict(orientation="v", x=0.98 if kind == "roc" else 0.02, xanchor="right" if kind == "roc" else "left",
                                  y=0.02, yanchor="bottom", bgcolor=_rgba(PANEL, .8)))
    return fig


def validity_bars(rows: list[tuple[str, float, str]]) -> go.Figure:
    names = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = [r[2] for r in rows][::-1]
    fig = go.Figure()
    fig.add_bar(x=vals, y=names, orientation="h", marker=dict(color=cols, cornerradius=4), text=[f"{v:.2f}" for v in vals],
                textposition="outside", textfont=dict(family=MONO, size=12, color=TEXT), hoverinfo="skip")
    fig.update_xaxes(range=[0, 1.08], title_text="macro-F1 (held-out drivers)")
    _layout(fig, None, height=60 + 38 * len(rows))
    fig.update_layout(showlegend=False)
    return fig


def per_driver(per: dict) -> go.Figure:
    d = pd.DataFrame(per).T
    fig = go.Figure()
    fig.add_bar(x=d.index, y=d.macro_f1, name="macro-F1", marker=dict(color=CYAN, cornerradius=4),
                text=d.macro_f1, texttemplate="%{text:.2f}", textposition="outside", textfont=dict(family=MONO, size=10))
    fig.add_bar(x=d.index, y=d.recall_aggressive, name="aggressive recall", marker=dict(color=AGGRESSIVE, cornerradius=4),
                text=d.recall_aggressive, texttemplate="%{text:.2f}", textposition="outside", textfont=dict(family=MONO, size=10))
    fig.update_yaxes(range=[0, 1.12])
    fig.update_xaxes(title_text="held-out driver")
    fig.update_layout(barmode="group", bargap=0.2, bargroupgap=0.2, uniformtext=dict(minsize=9, mode="show"))
    return _layout(fig, None, height=320)


def ablation(ab: dict) -> go.Figure:
    names = {"acc": "Accelerometer only", "rot": "Rotation only", "fusion_no_vertical": "Fusion, no vertical",
             "fusion": "Full fusion (deployed)"}
    keys = [k for k in names if k in ab]
    fig = go.Figure(go.Bar(x=[ab[k]["macro_f1"] for k in keys], y=[f"{names[k]} · {int(ab[k]['n_features'])}" for k in keys],
                           orientation="h", marker=dict(color=[CYAN if k == "fusion" else NORMAL for k in keys], cornerradius=4),
                           text=[f"{ab[k]['macro_f1']:.3f}" for k in keys], textposition="outside",
                           textfont=dict(family=MONO, color=TEXT)))
    fig.update_xaxes(range=[0, 1], title_text="test macro-F1")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, None, height=250)


def importance(imp: pd.DataFrame, describe, top: int = 10) -> go.Figure:
    d = imp.sort_values("mean", ascending=False).head(top)[::-1]
    fig = go.Figure(go.Bar(x=d["mean"], y=[describe(f) for f in d.feature], orientation="h",
                           marker=dict(color=CYAN, cornerradius=4),
                           error_x=dict(type="data", array=d["std"], color=FAINT, thickness=1.5)))
    fig.update_xaxes(title_text="macro-F1 drop when shuffled")
    return _layout(fig, None, height=60 + 30 * len(d))


def window_effect(summary: pd.DataFrame, selected: str | None = None) -> go.Figure:
    fig = go.Figure()
    for m, g in summary.groupby("model", sort=False):
        g = g.sort_values("window_s")
        sel = m == selected
        fig.add_scatter(x=g.window_s, y=g.val_macro_f1, name=m, mode="lines+markers",
                        line=dict(width=3 if sel else 1.2, color=CYAN if sel else _rgba(MUTED, .5)),
                        marker=dict(size=9 if sel else 5))
    fig.update_xaxes(title_text="window length (s)", tickvals=sorted(summary.window_s.unique()))
    fig.update_yaxes(title_text="validation macro-F1")
    return _layout(fig, None, height=320)


# ------------------------------------------------------------------------------ dataset explorer
def class_distribution(rows: list[tuple[str, float, float, str]]) -> go.Figure:
    """rows: (behaviour, trips, minutes, colour)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Trips", "Driving minutes"], horizontal_spacing=0.07,
                        shared_yaxes=True)
    for name, trips, minutes, color in rows:
        fig.add_bar(x=[trips], y=[name], orientation="h", marker=dict(color=color, cornerradius=4), text=[f"{trips:.0f}"],
                    textposition="outside", textfont=dict(family=MONO, color=TEXT), showlegend=False, row=1, col=1)
        fig.add_bar(x=[minutes], y=[name], orientation="h", marker=dict(color=color, cornerradius=4), text=[f"{minutes:.0f}"],
                    textposition="outside", textfont=dict(family=MONO, color=TEXT), showlegend=False, row=1, col=2)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(r[1] for r in rows) * 1.25], row=1, col=1)
    fig.update_xaxes(range=[0, max(r[2] for r in rows) * 1.25], row=1, col=2)
    _layout(fig, None, height=240)
    for a in fig.layout.annotations:
        a.font = dict(size=11, color=MUTED, family=MONO)
    return fig


def trips_per_driver(tl: pd.DataFrame) -> go.Figure:
    c = tl.groupby(["driver", "label"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for lab, name in [(0, "Normal"), (1, "Aggressive")]:
        if lab in c:
            fig.add_bar(x=c.index, y=c[lab], name=name, marker=dict(color=CLASS_COLORS[name], cornerradius=3))
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_yaxes(title_text="trips")
    return _layout(fig, None, height=260)


def quality_bars(inv: pd.DataFrame) -> go.Figure:
    d = inv.sort_values("exact_repeat_pct")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=["Exact repeated rows (%)", "Genuine (non-frozen) seconds"])
    fig.add_bar(y=d.label, x=d.exact_repeat_pct, orientation="h", marker=dict(color=ALERT, cornerradius=3), row=1, col=1,
                hovertemplate="%{x:.0f} %<extra></extra>")
    fig.add_bar(y=d.label, x=d.genuine_seconds_est, orientation="h", marker=dict(color=OK, cornerradius=3), row=1, col=2,
                hovertemplate="%{x:.0f} s<extra></extra>")
    _layout(fig, None, height=80 + 20 * len(d))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[0, 100], row=1, col=1)
    for a in fig.layout.annotations:
        a.font = dict(size=11, color=MUTED, family=MONO)
    return fig


def speed_vs_label(segments: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for cls in ["Normal", "Aggressive"]:
        g = segments[segments["class"] == cls]
        fig.add_scatter(x=g.t_end - g.t_start, y=g.mean_speed_mps, mode="markers", name=cls,
                        marker=dict(size=13, color=CLASS_COLORS[cls], line=dict(color="#060B16", width=1.5)), text=g.segment_uid)
    fig.add_hline(y=config.MOVING_SPEED_THRESHOLD, line_dash="dot", line_color=MUTED, annotation_text="2 m/s",
                  annotation_font_color=MUTED)
    fig.update_xaxes(title_text="segment duration (s)")
    fig.update_yaxes(title_text="mean GPS speed (m/s)")
    return _layout(fig, None, height=300)
