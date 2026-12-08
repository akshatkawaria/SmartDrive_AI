"""SmartDrive AI: Streamlit dashboard.

Run from the project root:   streamlit run app/dashboard.py

Every trip result shown comes from ``src.predict`` (the training pipeline); every evaluation number
comes from ``reports/v2/``. Provenance tags mark what each number is (model output, held-out evaluation,
experimental indicator, display-only GPS, threshold rule or illustration).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import components as ui  # noqa: E402
from app import theme as th  # noqa: E402
from app import visualizations as viz  # noqa: E402
from src import config, predict  # noqa: E402

PAGES = ["Overview", "Upload Trip", "Trip Replay", "Risk Timeline", "Sensor Lab", "Model Performance",
         "Dataset Explorer", "About"]
GLYPHS = ["◉", "⇪", "▶", "▤", "◎", "◆", "▦", "ⓘ"]
PLOT = dict(width="stretch", config=viz.CONFIG)

# Verified dataset facts (notebook 01, reports/dataset_documentation.md): trips and minutes per behaviour.
UAH_FACTS = [("Normal", 17, 221.9, th.NORMAL), ("Aggressive", 11, 134.1, th.AGGRESSIVE),
             ("Drowsy · excluded", 12, 168.0, th.FAINT)]


def go_to(page: str) -> None:
    st.session_state["page"] = page


def _num(d: dict, *keys, default=float("nan")):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _fmt_t(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


def _chart(fig) -> None:
    st.plotly_chart(fig, **PLOT)


def _verdict_color(v: str) -> str:
    return th.AGGRESSIVE if v == "Aggressive" else th.NORMAL


def _trip_kpis(sm: dict) -> None:
    oor = sm.get("share_windows_outside_training_range")
    counts = " · ".join(f"{k} {v}" for k, v in sm["window_counts"].items())
    th.kpi_row([
        th.kpi("Trip verdict", sm["overall_prediction"], "Aggressive if mean P ≥ 0.5", _verdict_color(sm["overall_prediction"]),
               tag_kind="model"),
        th.kpi("Mean P(aggressive)", f"{sm['mean_prob_aggressive']:.2f}", f"{sm['model']} · {sm['window_s']:g} s windows",
               th.TEXT, fill=sm["mean_prob_aggressive"], tag_kind="model"),
        th.kpi("Windows", f"{sm['n_windows']}", counts + (f" · {100 * oor:.0f} % out of range" if oor is not None else ""),
               th.ALERT if (oor or 0) > 0.25 else th.TEXT, tag_kind="model"),
        th.kpi("Risk index", f"{sm['risk_index']:.0f}", f"{sm['risk_band']} · aggressive {100 * sm['aggressive_time_share']:.0f} % of time",
               th.EXPERIMENTAL, fill=sm["risk_index"] / 100, tag_kind="experimental"),
    ])


# ================================================================================ Overview
def page_overview() -> None:
    a = ui.analysis_results()
    tp, tl = a.get("test_pooled", {}), a.get("trip_level", {})
    st.markdown(
        f'<div class="sd-hero"><div><div class="sd-kicker">Smartphone motion intelligence</div>'
        f'<h1>Read driving <span class="grad">behaviour</span><br>from phone sensors</h1>'
        f'<p>Accelerometer + gyroscope → Normal or Aggressive, checked on drivers the model never saw.</p>'
        f'<div style="margin-top:14px;display:flex;gap:8px;flex-wrap:wrap">{th.tag("heldout", "6 drivers · leave-one-driver-out")}'
        f'{th.tag("model", "no GPS input")}</div></div>'
        f'<div>{th.HERO_SVG}<div style="text-align:right">{th.tag("illustrative")}</div></div></div>',
        unsafe_allow_html=True)
    st.write("")
    b1, b2, b3, _ = st.columns([1.1, 1, 1.25, 1.6])
    b1.button("⇪  Analyse a trip", on_click=go_to, args=("Upload Trip",), type="primary", width="stretch")
    b2.button("▶  Trip replay", on_click=go_to, args=("Trip Replay",), width="stretch")
    b3.button("◆  Model performance", on_click=go_to, args=("Model Performance",), width="stretch")

    th.section("Validated performance", "every number from drivers held out of training", th.tag("heldout"))
    if not a:
        th.empty_state("Results missing", "Run <code>python -m src.experiment</code> and <code>python -m src.analysis_v2</code>.", "chart")
    else:
        th.kpi_row([
            th.kpi("Macro-F1 · unseen drivers", f"{_num(tp, 'macro_f1'):.2f}", f"AUC {_num(tp, 'roc_auc'):.2f}", th.CYAN,
                   fill=_num(tp, "macro_f1")),
            th.kpi("Trips correct", f"{int(_num(tl, 'tp', default=0) + _num(tl, 'tn', default=0))}/"
                   f"{int(_num(tl, 'support_normal', default=0) + _num(tl, 'support_aggressive', default=0))}",
                   f"trip macro-F1 {_num(tl, 'macro_f1'):.2f}", th.TEXT, fill=_num(tl, "accuracy")),
            th.kpi("Aggressive recall", f"{_num(tp, 'recall_aggressive'):.2f}", f"precision {_num(tp, 'precision_aggressive'):.2f}",
                   th.AGGRESSIVE, fill=_num(tp, "recall_aggressive")),
            th.kpi("At equal speeds", f"{_num(a, 'speed_matched', 'macro_f1'):.2f}", "speed-matched subsets", th.NORMAL,
                   fill=_num(a, "speed_matched", "macro_f1")),
            th.kpi("GPS speed alone", f"{_num(a, 'baselines', 'gps_speed_only', 'macro_f1'):.2f}", "reference · never an input",
                   th.REFERENCE, fill=_num(a, "baselines", "gps_speed_only", "macro_f1")),
        ])

    trip = ui.current_trip()
    left, right = st.columns([1.45, 1])
    with left:
        th.section("Current trip", tags=th.tag("model"))
        if trip is None or trip.result is None:
            th.empty_state("No trip loaded", "Analyse a demo trip, a UAH-DriveSet trip or your own CSV to see its behaviour timeline here.", "route")
        else:
            sm = trip.result.summary
            label, color = ui.KIND[trip.kind]
            st.markdown(f'<div class="sd-trip"><span class="sd-tag" style="color:{color};background:{color}1f;border:1px solid {color}55">'
                        f'{label}</span><span class="name">{th.esc(trip.name)}</span>'
                        f'<span class="meta">{_fmt_t(sm["analysed_duration_s"])} analysed</span></div>', unsafe_allow_html=True)
            th.kpi_row([th.kpi("Verdict", sm["overall_prediction"], f"mean P {sm['mean_prob_aggressive']:.2f}",
                               _verdict_color(sm["overall_prediction"])),
                        th.kpi("Windows", str(sm["n_windows"]), " · ".join(f"{k} {v}" for k, v in sm["window_counts"].items())),
                        th.kpi("Risk index", f"{sm['risk_index']:.0f}", sm["risk_band"], th.EXPERIMENTAL, tag_kind="experimental")])
            th.legend([("Normal", th.NORMAL), ("Aggressive", th.AGGRESSIVE), ("uncertain ≈ 0.5", "#8C93B0")])
            _chart(viz.behaviour_strip(trip.result.windows, height=110))
    with right:
        th.section("Recent trips", "this session")
        hist = ui.history()
        if not hist:
            th.empty_state("Nothing yet", "Trips you analyse in this session are listed here.", "chart")
        else:
            rows = []
            for h in hist:
                c = _verdict_color(h["verdict"])
                oor = h.get("out_of_range") or 0
                flag = f' <span style="color:{th.ALERT}">⚑ {100 * oor:.0f} % out of range</span>' if oor > 0.25 else ""
                rows.append(f'<div class="sd-row"><span class="time">{_fmt_t(h["duration"])}</span>'
                            f'<span class="what">{th.esc(h["name"][:46])}<small>{ui.KIND[h["kind"]][0]} · risk {h["risk"]:.0f}{flag}</small></span>'
                            f'<span class="sd-tag" style="color:{c};background:{c}1f;border:1px solid {c}55">{h["verdict"]} {h["p"]:.2f}</span></div>')
            st.markdown('<div class="sd-list">' + "".join(rows) + "</div>", unsafe_allow_html=True)

    th.section("How a trip is analysed", "the same code runs for training, the CLI and this app")
    sel = a.get("selection", {})
    th.steps([("check", "Validate", "columns · time · rate"), ("clean", "Clean", "repeats · stale values"),
              ("grid", "Resample", "10 Hz grid · sync"), ("gravity", "Gravity", f"{config.MOTION_GRAVITY_CUTOFF_HZ:g} Hz estimate"),
              ("motion", "Motion", "horizontal · vertical · yaw"), ("window", "Windows", f"{sel.get('window_s', 60):g} s · 50 % overlap"),
              ("model", "Classify", "17 features → SVM"), ("flag", "Summarise", "verdict · risk · range check")])
    ui.disclaimer()


# ================================================================================ Upload
def page_upload() -> None:
    th.page_header("Trip input", "Upload Trip", "Processed by exactly the code used in training. Nothing is stored.")
    uah = ui.uah_trips()
    sources = ["Demo trip"] + (["UAH-DriveSet trip"] if len(uah) else []) + ["Single CSV", "Sensor Record pair"]
    left, right = st.columns([1.7, 1])
    with right:
        st.markdown('<div class="sd-card"><div class="lbl">Requirements</div>' + "".join(
            f'<div class="sd-check"><span class="ic" style="background:{th.CYAN}22;color:{th.CYAN}">{i}</span>{t}</div>'
            for i, t in [("1", "Raw accelerometer <b>including gravity</b> (m/s²)"), ("2", "Gyroscope in rad/s or °/s"),
                         ("3", "≥ 60 s gap-free · several minutes is better"), ("4", "≈ 10 Hz or faster"),
                         ("5", "Phone fixed in a mount")]) +
            '<div class="sub" style="margin-top:10px">CSV columns <code>time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z</code> '
            '(aliases such as <code>t, ax, gx</code> work) or an <code>Accelerometer.csv</code> + <code>Gyroscope.csv</code> pair.</div></div>',
            unsafe_allow_html=True)
        with st.expander("Input settings"):
            gyro_unit = st.radio("Gyroscope unit", ["rad/s", "deg/s"], horizontal=True)
            accel = st.radio("Accelerometer", ["auto", "raw", "linear"], horizontal=True,
                             help="auto: gravity detected from the median magnitude (8–11.8 m/s² → raw). Linear-only input is refused.")
    state, run = None, None
    with left:
        src = st.radio("Source", sources, horizontal=True, label_visibility="collapsed")
        if src == "Demo trip":
            label = st.selectbox("Demo trip", list(ui.DEMO_TRIPS))
            st.caption("Wawage 2022 field recordings (CC BY 4.0): unlabelled, short urban trips.")
            if st.button("Analyse demo trip", type="primary"):
                run = lambda: ui.analyse_demo(label, gyro_unit, accel)  # noqa: E731
        elif src == "UAH-DriveSet trip":
            tid = st.selectbox("Trip (instructed behaviour in the name)", uah.trip_id.tolist(),
                               format_func=lambda t: f"{t.split('-')[2]} · {t.split('-')[3]} · {t.split('-')[4]} · {t[:8]}")
            st.caption("Your licensed local copy. Includes GPS, so the replay shows the route.")
            if st.button("Analyse UAH trip", type="primary"):
                run = lambda: ui.analyse_uah(tid)  # noqa: E731
        elif src == "Single CSV":
            f = st.file_uploader("Drop a trip CSV here", type=["csv", "txt"])
            if f is not None and st.button("Analyse upload", type="primary"):
                run = lambda: ui.analyse_upload(f.name, f.getvalue(), gyro_unit, accel)  # noqa: E731
        else:
            a_, g_ = st.columns(2)
            fa = a_.file_uploader("Accelerometer.csv", type=["csv"])
            fg = g_.file_uploader("Gyroscope.csv", type=["csv"])
            if fa is not None and fg is not None and st.button("Analyse pair", type="primary"):
                run = lambda: ui.analyse_sensor_record(f"{fa.name} + {fg.name}", fa.getvalue(), fg.getvalue(), gyro_unit, accel)  # noqa: E731
        if run is not None:
            with st.status("Processing trip through the training pipeline…", expanded=True) as status:
                state = run()
                if state.report is not None:
                    st.write(f"✓ Read and validated {state.report.stats.get('rows', 0):,} rows")
                if state.result is not None:
                    rep = state.result.preprocessing_report
                    st.write(f"✓ Cleaned, resampled to {config.TARGET_HZ:g} Hz, {len(state.result.signals):,} grid points")
                    st.write(f"✓ Motion signals: gravity {'found' if rep.get('accel_includes_gravity') else 'missing'}")
                    st.write(f"✓ {state.result.summary['n_windows']} windows classified")
                    status.update(label="Trip analysed", state="complete", expanded=False)
                else:
                    status.update(label="Trip refused", state="error", expanded=False)
            ui.set_trip(state)

    trip = ui.current_trip()
    if trip is None:
        return
    th.section("Result", tags=th.tag("model") if trip.result is not None else "")
    ui.trip_badge(trip)
    if trip.report is not None:
        s_ = trip.report.stats
        checks = [("Rows", f"{s_.get('rows', 0):,}", True), ("Duration", f"{s_.get('duration_s', 0):.0f} s", True),
                  ("Sampling", f"{s_.get('estimated_hz') or float('nan'):.1f} Hz", (s_.get("estimated_hz") or 0) >= 8),
                  ("Missing", f"{s_.get('missing_pct', 0):.1f} %", s_.get("missing_pct", 0) < 5)]
        cols = st.columns(4)
        for c, (lbl, val, ok) in zip(cols, checks):
            c.markdown(th.kpi(lbl, val, "✓ ok" if ok else "⚠ check", th.OK if ok else th.AGGRESSIVE), unsafe_allow_html=True)
        for e in trip.report.errors:
            th.note(e, th.ALERT, "✕")
        for w in trip.report.warnings:
            th.note(w, th.AGGRESSIVE, "⚠")
    if trip.error:
        th.note(f"<b>The trip could not be analysed.</b> {th.esc(trip.error)}", th.ALERT, "✕")
        return
    st.write("")
    _trip_kpis(trip.result.summary)
    st.write("")
    b1, b2, b3, _ = st.columns([1, 1, 1, 1.4])
    b1.button("▶  Open trip replay", on_click=go_to, args=("Trip Replay",), type="primary", width="stretch")
    b2.button("▤  Risk timeline", on_click=go_to, args=("Risk Timeline",), width="stretch")
    b3.button("◎  Sensor lab", on_click=go_to, args=("Sensor Lab",), width="stretch")
    with st.expander("Preprocessing report"):
        st.json(ui.preprocessing_details(trip), expanded=False)


# ================================================================================ Trip Replay
def page_replay() -> None:
    th.page_header("Model output", "Trip Replay", "Play the trip back: route, signals and window predictions in sync.")
    trip = ui.require_trip("Trip Replay")
    if trip is None:
        return
    ui.trip_badge(trip, on_analysis_page=True)
    res, sm = trip.result, trip.result.summary
    win = res.windows
    _trip_kpis(sm)

    if trip.kind == "uah":
        ho, tlt = ui.heldout_predictions(), ui.trip_level_table()
        h = ho[ho.trip_id == trip.recording_id] if ho is not None else pd.DataFrame()
        if len(h):
            truth = config.CLASS_NAMES[int(h.label.iloc[0])]
            pm = h.proba.mean()
            verdict = config.CLASS_NAMES[int(pm >= 0.5)]
            ok = verdict == truth
            th.section("Genuine held-out result", "scored by the model trained without this driver", th.tag("heldout"))
            th.kpi_row([th.kpi("Instructed behaviour", truth, "dataset ground truth", _verdict_color(truth), tag_kind="data"),
                        th.kpi(f"Held-out verdict · {h.driver.iloc[0]} unseen", verdict, f"mean P {pm:.2f}", _verdict_color(verdict),
                               fill=pm),
                        th.kpi("Windows correct", f"{100 * (h.pred == h.label).mean():.0f} %", f"of {len(h)} windows",
                               th.OK if ok else th.ALERT, fill=(h.pred == h.label).mean())])

    route, events = ui.trip_route(trip), ui.detect_events(trip)
    th.section("Replay", "press ▶ Play or drag the slider", th.tag("model") + (th.tag("gps") if route is not None else ""))
    th.legend([("P(aggressive) low → Normal", th.NORMAL), ("high → Aggressive", th.AGGRESSIVE), ("vehicle / cursor", th.CYAN),
               ("speed · GPS reference", th.REFERENCE)])
    if route is None:
        th.note("This recording has <b>no GPS</b>, so there is no route to draw: the replay shows the signal timeline. "
                "Route views are available for UAH-DriveSet trips.", th.REFERENCE, "ℹ")
        _chart(viz.replay_figure(res.signals, win, None, events))
    else:
        tabs = st.tabs(["Track replay", "Street map"])
        with tabs[0]:
            _chart(viz.replay_figure(res.signals, win, route, events))
        with tabs[1]:
            st.caption("Map tiles © CARTO / OpenStreetMap contributors are loaded by your browser from the internet, so the map "
                       "is off until you switch it on. GPS is shown for context only and is never a model input.")
            if st.toggle("Load street map"):
                _chart(viz.route_map(route, win, events))

    th.section("Event markers", "threshold rules on the model's motion signals, not model predictions", th.tag("rule"))
    if len(events) == 0:
        th.empty_state("No threshold events", f"No horizontal force above {ui.motion.FIRM_ACC:g} m/s², no sustained turn above "
                       f"{ui.motion.TURN_RATE:g} rad/s and no out-of-range window.", "flag")
    else:
        counts = events.kind.value_counts()
        cols = st.columns(3)
        for c, kind in zip(cols, viz.EVENT_STYLE):
            color = viz.EVENT_STYLE[kind][0]
            sub = {"Strong horizontal force": f"a_h > {ui.motion.FIRM_ACC:g} m/s²", "Turn": f"|yaw rate| > {ui.motion.TURN_RATE:g} rad/s ≥ 1.5 s",
                   "Outside training range": "window features outside UAH range"}[kind]
            c.markdown(th.kpi(kind, str(int(counts.get(kind, 0))), sub, color), unsafe_allow_html=True)

    th.section("Window predictions", f"{sm['window_s']:g} s windows, 50 % overlap · ✕ = outside training range", th.tag("model"))
    l, r = st.columns([2.4, 1])
    with l:
        _chart(viz.window_probabilities(win))
    with r:
        _chart(viz.class_donut(sm, height=300))

    th.section("Explain a window", "occlusion: change in P(aggressive) when a feature is set to this trip's median", th.tag("model"))
    labels = [f"#{i} · {_fmt_t(w.t_start)}–{_fmt_t(w.t_end)} · {w.predicted_class} ({w.prob_aggressive:.2f})"
              for i, w in enumerate(win.itertuples())]
    i = st.selectbox("Window", range(len(win)), index=int(np.argmax(win.prob_aggressive.to_numpy())), format_func=lambda k: labels[k])
    contrib = predict.explain_window(ui.get_bundle(), res.features, i, top_k=6)
    l, r = st.columns([2, 1])
    with l:
        _chart(viz.contribution_bars(contrib, predict.describe_feature))
    with r:
        row = win.iloc[i]
        up = [predict.describe_feature(f) for f, v in contrib[:3] if v > 0]
        down = [predict.describe_feature(f) for f, v in contrib[:3] if v < 0]
        st.markdown(th.kpi("Prediction", row.predicted_class, f"confidence {row.confidence:.2f}", _verdict_color(row.predicted_class))
                    + (f'<div class="sd-note" style="border-color:{th.AGGRESSIVE}55;background:{th.AGGRESSIVE}12;margin-top:10px">'
                       f'<div><b>→ Aggressive:</b> {"; ".join(up)}</div></div>' if up else "")
                    + (f'<div class="sd-note" style="border-color:{th.NORMAL}55;background:{th.NORMAL}12">'
                       f'<div><b>→ Normal:</b> {"; ".join(down)}</div></div>' if down else ""), unsafe_allow_html=True)
        st.caption("What the model relies on, not physical causes.")
    with st.expander("All windows"):
        cols = ["t_start", "t_end", "predicted_class", "prob_aggressive", "confidence"]
        cols += [c for c in ("in_training_range", "n_features_out_of_range") if c in win]
        show = win[cols].round(3)
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("Download window predictions (CSV)", show.to_csv(index=False).encode(), "smartdrive_windows.csv", "text/csv")
    ui.disclaimer()


# ================================================================================ Risk timeline
def page_risk() -> None:
    th.page_header("Experimental indicator", "Risk Timeline", "Where in the trip the model saw aggressive driving, and for how long.",
                   th.tag("experimental"))
    trip = ui.require_trip("Risk Timeline")
    if trip is None:
        return
    ui.trip_badge(trip)
    th.note("<b>Experimental.</b> The index re-expresses the model's window predictions as a share of time. It is not an accident "
            "probability and was not validated against crashes, claims or expert ratings. Validated outputs are on Trip Replay.",
            th.EXPERIMENTAL, "⚗")
    sm, win = trip.result.summary, trip.result.windows
    events, eps = ui.detect_events(trip), viz.episodes(win)
    l, r = st.columns([1, 1.5])
    with l:
        _chart(viz.risk_gauge(sm["risk_index"], sm["risk_band"]))
    with r:
        agg_s = sm["aggressive_time_share"] * sm["analysed_duration_s"]
        c1, c2 = st.columns(2)
        c1.markdown(th.kpi("Aggressive time", f"{agg_s:.0f} s", f"of {sm['analysed_duration_s']:.0f} s analysed", th.AGGRESSIVE,
                           fill=sm["aggressive_time_share"]), unsafe_allow_html=True)
        c2.markdown(th.kpi("Episodes", str(len(eps)), f"longest {eps.duration_s.max():.0f} s" if len(eps) else "none",
                           th.TEXT), unsafe_allow_html=True)
        st.write("")
        st.latex(r"R = 100 \times \frac{\text{time with mean } P(\text{aggr.}) \geq 0.5}{\text{time analysed}}")
        bands = " · ".join(f"{name} ≤ {hi}" for hi, name in config.RISK_BANDS)
        st.caption(f"Each 0.1 s moment takes the mean probability of the windows covering it, so it is counted once. Bands: {bands} "
                   "(presentation choices, not calibrated thresholds).")
    th.section("Timeline", "segments · events · probability")
    th.legend([("Normal", th.NORMAL), ("Aggressive", th.AGGRESSIVE), ("not analysed (gap)", "#26324A")])
    _chart(viz.risk_timeline(win, events))
    left, right = st.columns([1.1, 1])
    with left:
        th.section("Detected aggressive episodes", "contiguous time with mean P ≥ 0.5", th.tag("model"))
        if len(eps) == 0:
            th.empty_state("No aggressive episodes", "No moment of this trip reached mean P(aggressive) ≥ 0.5.", "check")
        else:
            rows = []
            for e in eps.sort_values("t0").itertuples():
                inside = events[(events.t >= e.t0) & (events.t <= e.t1)].kind.value_counts()
                ev = " · ".join(f"{n} {k.lower()}" for k, n in inside.items()) or "no threshold events"
                rows.append(f'<div class="sd-row"><span class="time">{_fmt_t(e.t0)}</span><span class="what">'
                            f'<span class="sd-dot" style="background:{th.AGGRESSIVE}"></span>{e.duration_s:.0f} s aggressive'
                            f'<small>until {_fmt_t(e.t1)} · {ev}</small></span>'
                            f'<span class="sd-tag" style="color:{th.AGGRESSIVE};background:{th.AGGRESSIVE}1f;border:1px solid {th.AGGRESSIVE}55">'
                            f'peak {e.peak_p:.2f}</span></div>')
            st.markdown('<div class="sd-list">' + "".join(rows) + "</div>", unsafe_allow_html=True)
    with right:
        th.section("Running index", tags=th.tag("experimental"))
        _chart(viz.cumulative_risk(win))


# ================================================================================ Sensor lab
def page_sensors() -> None:
    th.page_header("Signals", "Sensor Lab", "From raw phone axes to the orientation-independent signals the model reads.")
    trip = ui.require_trip("Sensor Lab")
    if trip is None:
        return
    ui.trip_badge(trip)
    sig, rep = trip.result.signals, trip.result.preprocessing_report
    l, r = st.columns([1, 1.6])
    with l:
        st.markdown(f'<div class="sd-card" style="text-align:center">{th.PHONE_SVG}'
                    f'<div style="margin-top:6px">{th.tag("illustrative", "Illustration · device frame")}</div></div>',
                    unsafe_allow_html=True)
    with r:
        g = ui.gravity_axis(trip)
        dur = float(sig.t.max() - sig.t.min()) if len(sig) else 0
        th.kpi_row([
            th.kpi("Gravity axis", f"{g['sign']}{g['axis']}" if g else "n/a",
                   f"mount tilt {g['tilt_deg']:.0f}° off that axis" if g else "needs a single raw-accelerometer file", th.EXPERIMENTAL),
            th.kpi("Accelerometer", "raw" if rep.get("accel_includes_gravity") else "linear", "gravity included" if rep.get(
                "accel_includes_gravity") else "vertical not measurable", th.OK if rep.get("accel_includes_gravity") else th.ALERT),
        ])
        st.write("")
        th.kpi_row([
            th.kpi("Grid", f"{config.TARGET_HZ:g} Hz", f"{len(sig):,} points · {dur / 60:.1f} min", th.CYAN),
            th.kpi("Segments", str(sig["segment"].nunique()), "gap-free pieces"),
            th.kpi("Filters", f"{config.MOTION_GRAVITY_CUTOFF_HZ:g} / {config.LOWPASS_CUTOFF_HZ:g}", "Hz · gravity / noise"),
        ])
        st.markdown(
            '<div class="sd-card" style="margin-top:12px"><div class="lbl">What the model reads</div>' + "".join(
                f'<div class="sd-check"><span class="ic" style="background:{c}22;color:{c}">{s}</span><span><b>{n}</b> · {d}</span></div>'
                for s, n, d, c in [("h", "a_h", "horizontal acceleration: braking, accelerating, cornering", th.CYAN),
                                   ("v", "a_v", "vertical acceleration: road vibration", th.EXPERIMENTAL),
                                   ("j", "jerk_h", "how abruptly the horizontal force changes", th.AGGRESSIVE),
                                   ("ψ", "yaw rate", "rotation about gravity: turning", th.NORMAL)])
            + '<div class="sub" style="margin-top:8px">Projections onto gravity: the same for any phone orientation.</div></div>',
            unsafe_allow_html=True)
    tabs = st.tabs(["Accelerometer", "Gyroscope", "Motion signals", "Filtering & spectrum", "vs training data"])
    with tabs[0]:
        th.legend([("x", th.CYAN), ("y", th.NORMAL), ("z", th.AGGRESSIVE)])
        _chart(viz.axis_traces(sig, config.ACC_COLS, "m/s² (gravity removed)"))
    with tabs[1]:
        th.legend([("x", th.CYAN), ("y", th.NORMAL), ("z", th.AGGRESSIVE)])
        _chart(viz.axis_traces(sig, config.GYRO_COLS, "rad/s"))
    with tabs[2]:
        _chart(viz.motion_timeseries(sig))
    with tabs[3]:
        unf = ui.unfiltered_signals(trip)
        if unf is None:
            th.empty_state("Unfiltered signal unavailable", "Before/after views need a single-file trip.", "motion")
        else:
            c1, c2 = st.columns([1, 2])
            col = c1.selectbox("Signal", config.SENSOR_COLS)
            t0 = float(sig.t.min())
            start = c2.slider("Start of 30 s view (s)", t0, max(t0, float(sig.t.max()) - 30), t0, step=5.0)
            _chart(viz.raw_vs_filtered(unf, sig, col, start, start + 30))
        c1, c2 = st.columns(2)
        base = unf if unf is not None else sig
        with c1:
            st.caption("Accelerometer spectrum")
            _chart(viz.spectrum(base, config.ACC_COLS))
        with c2:
            st.caption("Gyroscope spectrum")
            _chart(viz.spectrum(base, config.GYRO_COLS))
    with tabs[4]:
        ref = ui.feature_reference()
        if ref is None:
            th.empty_state("Training reference missing", "Run <code>python -m src.analysis_v2</code>.", "chart")
        else:
            feats = [f for f in ["a_h__p95", "a_h__std", "jerk_h__p95", "a_v__std", "yaw_rate__p95abs", "w_mag__mean"]
                     if f in trip.result.features.columns]
            _chart(viz.feature_vs_training(trip.result.features + 1e-4,
                                           ref.assign(p5=ref.p5 + 1e-4, p50=ref.p50 + 1e-4, p95=ref.p95 + 1e-4), feats,
                                           predict.describe_feature))
            st.caption("Outside both training ranges = different phone, mount, car or road (domain shift): predictions are less reliable.")


# ================================================================================ Model performance
def page_performance() -> None:
    th.page_header("Evaluation", "Model Performance", "Six algorithms, each scored on drivers it never saw.", th.tag("heldout"))
    res, a = ui.results_table(), ui.analysis_results()
    if res is None or not a:
        th.empty_state("Results missing", "Run <code>python -m src.experiment</code> and <code>python -m src.analysis_v2</code>.", "chart")
        return
    sel, tp = a["selection"], a["test_pooled"]
    th.steps([("route", "Outer loop", "leave one driver out · 6 folds"), ("grid", "Inner loop", "grid search on 5 other drivers"),
              ("check", "Selection", f"validation only → {sel['model']} {sel['window_s']:g} s ({sel['val_macro_f1']:.3f})"),
              ("model", "Imbalance", "class weights from training folds")])
    st.write("")
    th.kpi_row([th.kpi("Macro-F1", f"{tp['macro_f1']:.3f}", "pooled held-out windows", th.CYAN, fill=tp["macro_f1"]),
                th.kpi("Balanced accuracy", f"{tp['balanced_accuracy']:.3f}", "", th.TEXT, fill=tp["balanced_accuracy"]),
                th.kpi("ROC-AUC", f"{tp['roc_auc']:.3f}", "", th.TEXT, fill=tp["roc_auc"]),
                th.kpi("Aggressive recall", f"{tp['recall_aggressive']:.3f}", f"precision {tp['precision_aggressive']:.3f}",
                       th.AGGRESSIVE, fill=tp["recall_aggressive"]),
                th.kpi("Normal recall", f"{tp['recall_normal']:.3f}", f"precision {tp['precision_normal']:.3f}", th.NORMAL,
                       fill=tp["recall_normal"])])
    tbl = res[res.window_s == sel["window_s"]].copy()
    l, r = st.columns([1.5, 1])
    with l:
        th.section("Algorithms compared", f"{sel['window_s']:g} s windows · selected on validation")
        _chart(viz.model_comparison(tbl, _num(a, "baselines", "gps_speed_only", "macro_f1"), sel["model"]))
    with r:
        th.section("Confusion matrix")
        model = st.selectbox("Model", tbl.model.tolist(), index=tbl.model.tolist().index(sel["model"]), label_visibility="collapsed")
        row = tbl[tbl.model == model].iloc[0]
        _chart(viz.confusion_heatmap(int(row.test_tn), int(row.test_fp), int(row.test_fn), int(row.test_tp)))
    cv = ui.curves(float(sel["window_s"]), sel["features"])
    if cv.get("roc"):
        l, r = st.columns(2)
        with l:
            th.section("ROC curves", "area under curve in legend")
            _chart(viz.roc_pr(cv["roc"], "roc", sel["model"]))
        with r:
            th.section("Precision–recall", "average precision in legend")
            _chart(viz.roc_pr(cv["pr"], "pr", sel["model"], cv["prevalence"]))
    th.section("Validity checks", "is it more than a speed or motion detector?")
    b = a["baselines"]
    rows = [("Selected model", tp["macro_f1"], th.CYAN), ("Speed-matched subsets", a["speed_matched"]["macro_f1"], th.NORMAL),
            ("Moving > 20 km/h only", a["moving_only"]["macro_f1"], th.NORMAL), ("Trip level (28 trips)", a["trip_level"]["macro_f1"], th.NORMAL),
            ("Rule: a_h 95th percentile", b["rule_a_h_p95"]["macro_f1"], th.REFERENCE),
            ("GPS speed only (reference)", b["gps_speed_only"]["macro_f1"], th.REFERENCE),
            ("Majority class", b["majority_class"]["macro_f1"], th.FAINT),
            ("Leaky random split (wrong)", a["leaky_random_split"]["macro_f1"], th.ALERT)]
    l, r = st.columns([1.5, 1])
    with l:
        _chart(viz.validity_bars(rows))
    with r:
        sm_ = a["speed_matched"]
        for txt, c in [(f"<b>Speed is not the shortcut.</b> Equal speed distributions (speed AUC {sm_['speed_auc']:.2f}) and the model keeps "
                        f"{sm_['macro_f1']:.2f}.", th.NORMAL),
                       (f"<b>Moving only:</b> {a['moving_only']['macro_f1']:.2f} on {a['moving_only']['n']} windows.", th.NORMAL),
                       (f"<b>Leaky split</b> reports {a['leaky_random_split']['macro_f1']:.2f}; every number here uses driver splits.", th.ALERT)]:
            th.note(txt, c, "•")
    l, r = st.columns(2)
    with l:
        th.section("Each unseen driver")
        _chart(viz.per_driver(a["per_group"]["driver"]))
    with r:
        th.section("Sensor ablation", "which sensors carry the signal")
        _chart(viz.ablation(a["ablation"]))
        _chart(viz.window_effect(res, sel["model"]))
    imp = ui.permutation_importance()
    l, r = st.columns(2)
    with l:
        th.section("Permutation importance", "associations the model uses, not causes")
        if imp is not None:
            _chart(viz.importance(imp, predict.describe_feature))
    with r:
        th.section("SHAP · final model")
        p = ui.figure_path("shap_summary.png")
        if p:
            st.image(str(p), width="stretch")
    with st.expander("All metrics"):
        cols = {"model": "Model", "val_macro_f1": "Val F1", "test_accuracy": "Accuracy", "test_precision_aggressive": "Precision (Agg)",
                "test_recall_aggressive": "Recall (Agg)", "test_recall_normal": "Recall (Norm)", "test_macro_f1": "Test macro-F1",
                "test_balanced_accuracy": "Balanced acc.", "test_roc_auc": "ROC-AUC", "test_macro_f1_driver_min": "Worst driver F1"}
        st.dataframe(tbl[list(cols)].rename(columns=cols).round(3), hide_index=True, width="stretch")
    event_experiment_section()


def event_experiment_section() -> None:
    """Separate experiment on a different task and dataset: shown apart from the deployed model's results."""
    ev = ui.event_results()
    th.section("Separate experiment · driving-event classification", "Zenodo Driving Events Dataset · 7 classes · not the deployed model",
               th.tag("heldout", "Held-out trips · separate task"))
    if not ev:
        th.empty_state("Event results missing", "Run <code>python -m src.event_experiment</code> after downloading the dataset "
                       "(<code>scripts/download_dataset.py --dataset zenodo_events</code>).", "chart")
        return
    m, pt, cx = ev["main"]["pooled"], ev["permutation_test"], ev.get("cross_dataset_ferreira", {})
    th.kpi_row([th.kpi("Macro-F1 · 7 classes", f"{m['macro_f1']:.3f}", "nested leave-one-trip-out · 169 events", th.CYAN, fill=m["macro_f1"]),
                th.kpi("Balanced accuracy", f"{m['balanced_accuracy']:.3f}", "", th.TEXT, fill=m["balanced_accuracy"]),
                th.kpi("Permutation null (max)", f"{pt['null_max']:.3f}", f"labels shuffled within trip · p = {pt['p_value']:.3f}", th.REFERENCE),
                th.kpi("Majority class", f"{ev['majority_baseline']['macro_f1']:.3f}", "", th.FAINT),
                th.kpi("Ferreira transfer", f"{_num(cx, 'zenodo_to_ferreira', 'test', 'macro_f1'):.3f}",
                       "same 7 classes · not compatible", th.ALERT)])
    l, r = st.columns([1.15, 1])
    with l:
        p = ui.event_figure("confusion_matrix.png")
        if p:
            st.image(str(p), width="stretch")
    with r:
        p = ui.event_figure("validity_checks.png")
        if p:
            st.image(str(p), width="stretch")
        for txt, c in [("One driver, one car, one phone, three trips: this measures generalisation to <b>a new trip of the same driver</b>, "
                        "not to new drivers or vehicles.", th.AGGRESSIVE),
                       ("Each event is classified from its <b>annotated interval</b>. A deployed system would first have to find events; "
                        "that step is not evaluated here.", th.AGGRESSIVE),
                       (f"Trip-mixed folds report {ev['trip_mixed_stratified_5fold']['pooled']['macro_f1']:.2f}; every number above keeps "
                        "trips apart.", th.ALERT)]:
            th.note(txt, c, "•")
    with st.expander("Per-class and per-trip results"):
        st.dataframe(pd.DataFrame(m["per_class"]).T.round(3), width="stretch")
        st.dataframe(pd.DataFrame(ev["main"]["folds"])[["held_out", "n_test", "selected", "macro_f1", "balanced_accuracy"]].round(3),
                     hide_index=True, width="stretch")


# ================================================================================ Dataset explorer
def page_dataset() -> None:
    th.page_header("Data", "Dataset Explorer", "Five datasets, verified from the files, never pooled.")
    a = ui.analysis_results()
    ev = ui.event_results()
    fx = a.get("ferreira_within_dataset", {})
    cards = [
        ("UAH-DriveSet", "Romera et al. 2016 · IEEE ITSC", "Training + test", th.CYAN,
         [("6", "drivers"), ("28", "trips used"), ("10 Hz", "iPhone")], "Non-commercial · not redistributed"),
        ("Ferreira 2017", "PLoS ONE 12(4) e0174959", "Cross-dataset test", th.EXPERIMENTAL,
         [(str(int(_num(fx, "n_events", default=69))), "manoeuvres"), ("2", "drivers"), ("~51 Hz", "Android")], "No licence · analysed locally"),
        ("Wawage 2022", "Mendeley Data · CC BY 4.0", "Demos only", th.NORMAL, [("0", "labels"), ("3", "demo trips"), ("rad/s", "gyro")],
         "Unlabelled field data"),
        ("Zenodo events 2022", "Escottá & Beccaro · CC BY 4.0", "Separate event study", th.REFERENCE,
         [("169", "events"), ("7", "classes"), ("3", "trips · 1 driver")], "Not compatible with Ferreira"),
        ("Nazirkar 2021", "Mendeley Data · CC BY 4.0", "v1 · retired", th.FAINT, [("1", "driver"), ("2", "trips"), ("72 %", "Normal stationary")],
         "Labels encode motion (audit)"),
    ]
    cols = st.columns(5)
    for c, (name, cite, role, color, stats, lic) in zip(cols, cards):
        c.markdown(f'<div class="sd-ds" style="--c:{color}"><span class="sd-tag" style="color:{color};background:{color}1f;'
                   f'border:1px solid {color}55">{role}</span><h4>{name}</h4><div class="cite">{cite}</div><div class="stats">'
                   + "".join(f"<div>{v}<small>{k}</small></div>" for v, k in stats) +
                   f'</div><div class="cite" style="margin-top:10px">{lic}</div></div>', unsafe_allow_html=True)
    l, r = st.columns([1.4, 1])
    with l:
        th.section("UAH class distribution", "instructed trip-level behaviour", th.tag("data"))
        _chart(viz.class_distribution(UAH_FACTS))
        tp = a.get("test_pooled", {})
        if tp:
            st.caption(f"60 s windows used: {int(tp['support_normal'])} Normal · {int(tp['support_aggressive'])} Aggressive. "
                       "Drowsy is a different construct: excluded, never relabelled.")
    with r:
        th.section("Trips per driver")
        tl = ui.trip_level_table()
        if tl is not None:
            _chart(viz.trips_per_driver(tl))
    l, r = st.columns([1, 1.2])
    with l:
        th.section("Sensor preview", "processed demo trip · Wawage Driver-1 (CC BY 4.0)")
        pv = ui.preview_signals()
        if pv is None:
            th.empty_state("Preview unavailable", "Demo trip files are missing.", "motion")
        else:
            for col, name, color in [("a_h", "a_h · horizontal acceleration", th.CYAN), ("a_v", "a_v · vertical vibration", th.EXPERIMENTAL),
                                     ("yaw_rate", "yaw rate · turning", th.NORMAL)]:
                st.markdown(f'<div class="sd-kicker" style="color:{color};margin-top:6px">{name}</div>', unsafe_allow_html=True)
                _chart(viz.sparkline(pv.t, pv[col], color, height=80))
    with r:
        th.section("Data quality", tags=th.tag("data"))
        checks = [("UAH: gravity on phone x axis", "40 / 40 trips", True), ("UAH: z axis longitudinal vs GPS", "median r 0.33, all > 0", True),
                  ("UAH: yaw rate vs GPS course", "median r −0.79", True), ("UAH: duplicates / frozen values", "none", True),
                  ("Wawage: exact repeated rows", "63–97 %", False), ("Wawage: values freeze after", "1–3 min", False),
                  ("Wawage: behaviour labels", "none", False)]
        st.markdown('<div class="sd-card">' + "".join(
            f'<div class="sd-check"><span class="ic" style="background:{(th.OK if ok else th.ALERT)}22;color:{th.OK if ok else th.ALERT}">'
            f'{"✓" if ok else "!"}</span><span style="flex:1">{n}</span><b style="font-family:var(--mono);font-size:.8rem">{v}</b></div>'
            for n, v, ok in checks) + "</div>", unsafe_allow_html=True)
        inv = ui.field_inventory()
        if inv is not None and len(inv):
            st.caption("Wawage recordings: repeated rows and genuine (non-frozen) seconds")
            _chart(viz.quality_bars(inv))
    tabs = st.tabs(["UAH trips", "Ferreira 2017", "Zenodo events", "Nazirkar audit (v1)"])
    with tabs[0]:
        tl = ui.trip_level_table()
        if tl is not None:
            st.dataframe(tl.assign(label=tl.label.map(config.CLASS_NAMES)).round(3), hide_index=True, width="stretch", height=300)
        st.caption("Labels are the behaviour each driver was instructed to perform for the whole trip; a window means "
                   "\"from an aggressively driven trip\", not \"contains a harsh manoeuvre\".")
    with tabs[1]:
        st.markdown(f"Video-annotated aggressive braking, acceleration, turns and lane changes. Within Ferreira our features reach "
                    f"macro-F1 **{_num(fx, 'macro_f1'):.2f}** (AUC {_num(fx, 'roc_auc'):.2f}); the UAH model does **not** transfer "
                    f"(macro-F1 {_num(a, 'ferreira_cross_dataset', 'all_events', 'macro_f1'):.2f}).")
        p = ui.figure_path("ferreira_cross_dataset.png")
        if p:
            st.image(str(p), width=760)
    with tabs[2]:
        zenodo_tab(ev)
    with tabs[3]:
        leg = ui.legacy_results()
        au, la = leg.get("nazirkar_audit", {}), leg.get("analysis_results", {})
        pl = au.get("per_label", {})
        th.kpi_row([th.kpi("Normal time stationary", f"{100 * _num(pl, 'Normal', 'time_share_stationary'):.0f} %", "< 0.5 m/s", th.ALERT),
                    th.kpi("v1 macro-F1", f"{_num(la, 'proper_leave_one_trip_out', 'macro_f1'):.2f}", "leave-one-trip-out"),
                    th.kpi("GPS speed alone", f"{_num(la, 'speed_only_baseline', 'macro_f1'):.2f}", "beat v1", th.REFERENCE),
                    th.kpi("v1 moving only", f"{_num(la, 'moving_only', 'macro_f1'):.2f}", "chance", th.ALERT)])
        seg = ui.segments()
        if seg is not None:
            _chart(viz.speed_vs_label(seg))
        st.caption("The v1 labels encode moving vs stopped, which is why pipeline v2 moved to UAH-DriveSet.")
        rc = leg.get("nazirkar_recheck", {})
        if rc:
            ok = rc.get("user_copy_identical_to_mendeley") and all(v for v in rc.get("matches_stored_audit", {}).values() if isinstance(v, bool))
            th.note(f"<b>Re-check of the copy in <code>data/raw/nazirkar</code>:</b> {rc['conclusion']} "
                    f"Rows {rc['recomputed']['rows_per_label']['Normal']:,} Normal / {rc['recomputed']['rows_per_label']['Aggressive']:,} Aggressive; "
                    f"the rule \"speed > 1 m/s ⇒ Aggressive\" is right for "
                    f"{100 * rc['recomputed']['rule_speed_gt_1mps_is_aggressive_row_accuracy']:.1f} % of rows.", th.OK if ok else th.ALERT,
                    "✓" if ok else "!")


def zenodo_tab(ev: dict) -> None:
    if not ev:
        th.empty_state("Zenodo results missing", "Run <code>python -m src.event_experiment</code>.", "chart")
        return
    d = ev["dataset"]
    st.markdown("Escottá & Beccaro (2022), doi:10.5281/zenodo.6570972, CC BY 4.0. One driver annotated 169 manoeuvres by voice "
                "during three trips (VW Fox, Redmi Note 8 Pro fixed to the panel). It has **linear acceleration only**, so the "
                "gravity-based projection of the deployed pipeline cannot be applied; the phone axes were identified from the data "
                "(x forward, y left, z up). The `timesync` column is already applied in the annotations.")
    l, r = st.columns([1, 1.25])
    with l:
        p = ui.event_figure("class_by_trip.png")
        if p:
            st.image(str(p), width="stretch")
    with r:
        lp = pd.DataFrame(ev["label_plausibility"])
        th.section("Label plausibility", "physics check of each annotation", th.tag("data"))
        st.dataframe(lp[["class_name", "rule", "n", "consistent", "inconsistent_ids"]], hide_index=True, width="stretch")
        st.caption(f"MD5 of all {len(d['md5_verified'])} files verified against Zenodo: {all(d['md5_verified'].values())}.")
    cx = ev.get("cross_dataset_ferreira", {})
    if "decision" in cx:
        th.section("Compatibility with Ferreira 2017", "same 7-class taxonomy · criterion fixed before the analysis")
        p = ui.event_figure("cross_dataset_compatibility.png")
        if p:
            st.image(str(p), width="stretch")
        th.note(f"<b>{cx['decision']}.</b> Non-aggressive events look alike in both datasets, but the aggressive manoeuvres "
                "differ in intensity and annotated duration, so a dataset classifier separates them almost perfectly.", th.ALERT, "!")


# ================================================================================ About
def page_about() -> None:
    th.page_header("Project", "About SmartDrive AI", "AIML Engineering Laboratory · Domain: Automobiles")
    l, r = st.columns([1.2, 1])
    with l:
        th.section("Limitations")
        for t in ["6 drivers, one phone app, two routes in Spain (motorway and secondary road).",
                  "No transfer to urban manoeuvres (Ferreira: macro-F1 0.45, most windows out of range): out-of-range windows are flagged.",
                  "Phone handling produces out-of-range windows that must not be read as aggressive driving.",
                  "Labels are instructed trip-level behaviour; single windows of an aggressive trip can be calm.",
                  "UAH has no gyroscope rates: rotation comes from attitude angles; uploads use a real gyroscope.",
                  "Two classes only. Drowsy trips were never merged into either class.",
                  "The risk index is experimental and does not predict accidents."]:
            th.note(t, th.AGGRESSIVE, "•")
    with r:
        th.section("Datasets")
        st.markdown(
            "1. Romera, E., Bergasa, L. M. & Arroyo, R. (2016). *Need data for driving behavior analysis? Presenting the public "
            "UAH-DriveSet.* IEEE ITSC, 387–392. **Training and evaluation.**\n"
            "2. Ferreira Júnior, J. et al. (2017). *Driver behavior profiling.* PLoS ONE 12(4): e0174959. **Cross-dataset test.**\n"
            f"3. Wawage, P. & Deshpande, Y. (2022). *{config.FIELD_DATASET['name']}*. doi:{config.FIELD_DATASET['doi']}. **Demos.**\n"
            f"4. Nazirkar, S. (2021). *{config.LABELLED_DATASET['name']}*. doi:{config.LABELLED_DATASET['doi']}. **v1, retired.**\n"
            "5. Escottá, Á. T. & Beccaro, W. (2022). *Driving Events Dataset.* Zenodo. doi:10.5281/zenodo.6570972. "
            "**Separate 7-class event experiment.**")
        th.section("Reproduce")
        st.code("pip install -r requirements.txt\npython scripts/download_dataset.py --dataset uah --accept-uah-licence\n"
                "python -m src.experiment && python -m src.analysis_v2\npython -m pytest\nstreamlit run app/dashboard.py", language="bash")
    card = ui.model_card()
    if card:
        with st.expander("Model card"):
            st.json({k: card[k] for k in card if k != "feature_names"}, expanded=False)
    ui.disclaimer()


RENDER = dict(zip(PAGES, [page_overview, page_upload, page_replay, page_risk, page_sensors, page_performance, page_dataset,
                          page_about]))


def main() -> None:
    st.set_page_config(page_title="SmartDrive AI", page_icon="◉", layout="wide")
    ui.inject_css()
    st.session_state.setdefault("page", PAGES[0])
    with st.sidebar:
        st.markdown(f'<div class="sd-brand">{th.LOGO_SVG}<div><b>SmartDrive AI</b><small>driving behaviour from phone sensors</small>'
                    f'</div></div>', unsafe_allow_html=True)
        st.write("")
        st.radio("Navigate", PAGES, key="page", format_func=lambda p: f"{GLYPHS[PAGES.index(p)]}   {p}", label_visibility="collapsed")
        st.write("")
        trip_box = st.container()
        try:
            b = ui.get_bundle()
            st.caption(f"Model {b['algorithm']} v{b.get('model_version', '?')} · pipeline v{b.get('pipeline_version', '?')}")
        except predict.ModelLoadError as exc:
            st.error(str(exc))
            st.stop()
    RENDER[st.session_state["page"]]()
    trip = ui.current_trip()                      # after the page, so a new analysis shows immediately
    with trip_box:
        if trip and trip.result is not None:
            sm = trip.result.summary
            c = _verdict_color(sm["overall_prediction"])
            st.markdown(f'<div class="sd-side-trip"><div class="sd-kicker" style="font-size:.62rem">Current trip</div>'
                        f'<div style="margin:4px 0 6px">{th.esc(trip.name[:60])}</div><span class="v" style="color:{c}">'
                        f'{sm["overall_prediction"]}</span> <span style="color:{th.MUTED}">P {sm["mean_prob_aggressive"]:.2f} · '
                        f'risk {sm["risk_index"]:.0f}</span></div>', unsafe_allow_html=True)
        else:
            st.caption("No trip analysed yet.")


main()
