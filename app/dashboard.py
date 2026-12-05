"""SmartDrive AI: Streamlit dashboard.

Run from the project root:   streamlit run app/dashboard.py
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
from app import visualizations as viz  # noqa: E402
from src import config, predict  # noqa: E402

PAGES = ["Home", "Dataset Explorer", "Upload Trip", "Driving Behaviour Analysis", "Risk Timeline",
         "Sensor Analytics", "Model Performance", "About"]
ICONS = ["🏠", "🗂️", "⬆️", "🚗", "📈", "📡", "🧪", "ℹ️"]


def go_to(page: str) -> None:
    st.session_state["page"] = page


# ================================================================================ pages
def _num(d: dict, *keys, default=float("nan")):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def page_home() -> None:
    ui.hero("SmartDrive AI",
            "Smartphone accelerometer and gyroscope → Normal vs Aggressive driving, validated on drivers "
            "the model has never seen, with an experimental risk index.")
    a = ui.analysis_results()
    sel = a.get("selection", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Deployed model", sel.get("model", "n/a"),
                f"{sel.get('window_s', 0):g} s windows · 17 motion features")
    with c2:
        ui.card("Unseen-driver macro-F1", f"{_num(a, 'test_pooled', 'macro_f1'):.2f}",
                f"AUC {_num(a, 'test_pooled', 'roc_auc'):.2f} · 6-fold leave-one-driver-out", viz.NORMAL)
    with c3:
        ui.card("At equal speeds", f"{_num(a, 'speed_matched', 'macro_f1'):.2f}",
                "speed-matched test subsets (speed carries no signal)", viz.AGGRESSIVE)
    with c4:
        ui.card("GPS speed alone", f"{_num(a, 'baselines', 'gps_speed_only', 'macro_f1'):.2f}",
                "reference only, never a model input", viz.REFERENCE)
    st.write("")
    st.markdown("#### How a trip is analysed")
    steps = ["<b>1</b> Validate<br>columns, time, rate", "<b>2</b> Clean<br>duplicates, stale values",
             "<b>3</b> Resample<br>10 Hz grid, sync", "<b>4</b> Gravity<br>0.05 Hz estimate",
             "<b>5</b> Motion<br>horizontal, vertical, yaw", f"<b>6</b> Window<br>{sel.get('window_s', 60):g} s, 50 % overlap",
             "<b>7</b> Classify<br>17 features → SVM", "<b>8</b> Summarise<br>trip verdict + risk"]
    cols = st.columns(len(steps))
    for c, s_ in zip(cols, steps):
        c.markdown(f'<div class="sd-step">{s_}</div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### What the results mean")
        st.markdown(
            f"* Trained on **UAH-DriveSet**: 6 drivers and cars, each driving the same routes normally and "
            f"aggressively on instruction. Tested on each driver **after leaving that driver out**.\n"
            f"* Unseen drivers: macro-F1 **{_num(a, 'test_pooled', 'macro_f1'):.2f}**, aggressive recall "
            f"**{_num(a, 'test_pooled', 'recall_aggressive'):.2f}**; whole trips: macro-F1 "
            f"**{_num(a, 'trip_level', 'macro_f1'):.2f}** over 28 trips.\n"
            f"* Not a speed detector: GPS speed alone reaches only {_num(a, 'baselines', 'gps_speed_only', 'macro_f1'):.2f}, "
            f"and on subsets where both classes have identical speeds the model still scores "
            f"{_num(a, 'speed_matched', 'macro_f1'):.2f}.\n"
            "* The first version (Nazirkar 2021 data) mostly learned *moving vs stopped*; the audit that showed this "
            "is on the Dataset Explorer page.")
    with right:
        st.markdown("#### Get started")
        st.button("⬆️  Analyse a trip", on_click=go_to, args=("Upload Trip",), width="stretch", type="primary")
        st.button("🗂️  Explore the datasets", on_click=go_to, args=("Dataset Explorer",), width="stretch")
        st.button("🧪  See model performance", on_click=go_to, args=("Model Performance",), width="stretch")
    if not a:
        st.warning("Results are missing: run `python -m src.experiment` and `python -m src.analysis_v2`.")
    ui.disclaimer()


def page_dataset() -> None:
    st.title("Dataset Explorer")
    tabs = st.tabs(["UAH-DriveSet (training)", "Ferreira 2017 (cross-dataset)", "Wawage 2022 (field, unlabelled)",
                    "Nazirkar 2021 (v1, audited)"])
    a = ui.analysis_results()
    with tabs[0]:
        st.markdown("**UAH-DriveSet**: Romera, Bergasa & Arroyo (2016), *Need data for driving behavior analysis? "
                    "Presenting the public UAH-DriveSet*, IEEE ITSC, pp. 387–392. Non-commercial research licence; "
                    "the raw data may **not** be redistributed, so it is not part of this repository "
                    "(download it with `python scripts/download_dataset.py --dataset uah`).")
        c = st.columns(5)
        facts = [("Drivers", "6", "different cars"), ("Trips used", "28", "17 Normal · 11 Aggressive"),
                 ("Driving time", "356 min", "222 Normal · 134 Aggressive"), ("Sampling", "10 Hz", "iPhone, windscreen mount"),
                 ("Drowsy trips", "12", "kept separate, never relabelled")]
        for col, (l, v, s_) in zip(c, facts):
            with col:
                ui.card(l, v, s_)
        st.write("")
        st.markdown(
            "* **Labels** are the behaviour each driver was *instructed* to perform for the whole trip, on the same "
            "motorway (25 km) and secondary-road (16 km) routes. A window inherits its trip's label: it means "
            "\"from an aggressively driven trip\", not \"contains a harsh manoeuvre\".\n"
            "* **Sensors**: user acceleration (gravity removed, device frame, in g) and attitude angles "
            "(roll, pitch, yaw: radians, although the reader tool says degrees). No gyroscope rates: rotation "
            "rates are reconstructed from the attitude.\n"
            "* **Checks**: the phone x-axis is vertical (gravity), z is longitudinal (correlates with GPS speed "
            "changes, positive in every trip, GPS lagging about 1 s), and the yaw rate follows the GPS course rate (median r −0.79).")
        tl = ui.trip_level_table()
        if tl is not None:
            st.markdown("##### Trips and their held-out trip-level scores")
            st.dataframe(tl.assign(label=tl.label.map(config.CLASS_NAMES)).round(3), hide_index=True,
                         width="stretch", height=300)
    with tabs[1]:
        fx = a.get("ferreira_within_dataset", {})
        st.markdown("**Ferreira Júnior et al. (2017)**, *Driver behavior profiling: an investigation with different "
                    "smartphone sensors and machine learning*, PLoS ONE 12(4): e0174959; data on GitHub "
                    "(jair-jr/driverBehaviorDataset, no licence file: used for analysis only, not redistributed).")
        st.markdown(
            f"* 2 drivers, 4 trips, Android phone at ~51 Hz (accelerometer **with** gravity and gyroscope).\n"
            f"* **{int(_num(fx, 'n_events', default=69))} video-annotated manoeuvres**: aggressive braking, acceleration, "
            "left/right turns and lane changes, plus non-aggressive events. Time between events is **not** labelled.\n"
            f"* Used two ways: (1) the UAH model, unchanged, on these events (cross-dataset); (2) a small "
            f"manoeuvre-level classifier, leave-one-trip-out: macro-F1 **{_num(fx, 'macro_f1'):.2f}**, "
            f"AUC {_num(fx, 'roc_auc'):.2f}.")
        p = ui.figure_path("ferreira_cross_dataset.png")
        if p:
            st.image(str(p), width=720)
    with tabs[2]:
        st.markdown(f"**{config.FIELD_DATASET['name']}**: {config.FIELD_DATASET['author']} (2022), Mendeley "
                    f"Data, doi:{config.FIELD_DATASET['doi']}; *Data in Brief* 41:107992. "
                    f"{config.FIELD_DATASET['licence']}.")
        st.markdown(
            "* **No behaviour labels** exist (folder suffixes S/R mean start/return trip), so it cannot train or test.\n"
            "* 63–97 % of rows are exact repeats and values **freeze** after the first 1–3 minutes of each "
            "recording; only that early part is genuine. The demo files contain only that part.\n"
            "* Gyroscope values are in rad/s (documented as °/s); the accelerometer includes gravity.")
        inv_p = config.REPORTS_DIR / "dataset_inventory.csv"
        if inv_p.exists():
            inv = pd.read_csv(inv_p)
            inv = inv[inv.present.astype(bool)][["recording_id", "collection", "sensor", "rows_raw", "ms_span_s",
                                                 "exact_repeat_pct", "frozen_seconds", "genuine_seconds_est"]]
            st.dataframe(inv, hide_index=True, width="stretch", height=300)
    with tabs[3]:
        leg = ui.legacy_results()
        au, la = leg.get("nazirkar_audit", {}), leg.get("analysis_results", {})
        st.markdown(f"**{config.LABELLED_DATASET['name']}**: {config.LABELLED_DATASET['author']} (2021), "
                    f"doi:{config.LABELLED_DATASET['doi']}, CC BY 4.0. **Trained pipeline v1; no longer deployed.**")
        pl = au.get("per_label", {})
        st.markdown(
            f"* One driver, two trips, 17 segments whose labels strictly alternate Normal/Aggressive.\n"
            f"* **{100 * _num(pl, 'Normal', 'time_share_stationary'):.0f} %** of *Normal* time is stationary "
            f"(< 0.5 m/s); every Normal segment averages ≤ {_num(pl, 'Normal', 'max_segment_mean_speed'):.1f} m/s, every "
            f"Aggressive one ≥ {_num(pl, 'Aggressive', 'min_segment_mean_speed'):.1f} m/s.\n"
            f"* Only {_num(au, 'windows_10s', 'moving_windows_per_label', 'Normal', default=0):.0f} moving Normal "
            "10 s windows exist, most from one segment, so driving *style* cannot be learned or tested.\n"
            f"* v1 results: macro-F1 {_num(la, 'proper_leave_one_trip_out', 'macro_f1'):.2f}, but GPS speed alone "
            f"{_num(la, 'speed_only_baseline', 'macro_f1'):.2f} and moving-only {_num(la, 'moving_only', 'macro_f1'):.2f} "
            "(chance). Conclusion: the labels encode moving vs stopped. This is why pipeline v2 moved to UAH-DriveSet.")
        seg = ui.segments()
        if seg is not None:
            st.plotly_chart(viz.speed_vs_label(seg), width="stretch")


def page_upload() -> None:
    st.title("Upload Trip")
    st.markdown("Analyse a demo trip, a UAH-DriveSet trip (if you downloaded the licensed dataset), or your own recording.")
    with st.expander("Accepted file formats", expanded=False):
        st.markdown(
            "**Single CSV** with columns `time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z` (time in seconds, "
            "acceleration in m/s², angular velocity in rad/s or deg/s). Common aliases (`t`, `ax`, `gx`, …) are "
            "recognised.\n\n"
            "**Sensor Record pair**: `Accelerometer.csv` + `Gyroscope.csv` with `Timestamp, Milliseconds, X, Y, Z`.\n\n"
            "Requirements: the **raw accelerometer including gravity** (the model needs gravity's direction to "
            "separate driving forces from road vibration; linear-only data is refused with an explanation), a phone "
            "fixed in a mount, at least one full window of gap-free data (preferably several minutes), sampled at "
            "≈10 Hz or faster. Processing is exactly the code used in training.")
    c1, c2 = st.columns(2)
    gyro_unit = c1.radio("Gyroscope unit", ["rad/s", "deg/s"], horizontal=True)
    accel = c2.radio("Accelerometer", ["auto", "raw", "linear"], horizontal=True,
                     help="auto: detect gravity from the median magnitude (8–11.8 m/s² → raw)")
    uah = ui.uah_trips()
    sources = ["Demo trip"] + (["UAH-DriveSet trip (local copy)"] if len(uah) else []) + \
              ["Upload single CSV", "Upload Sensor Record pair"]
    src = st.radio("Source", sources, horizontal=True)
    state = None
    if src == "Demo trip":
        label = st.selectbox("Demo trip", list(ui.DEMO_TRIPS))
        if st.button("Analyse demo trip", type="primary"):
            with st.spinner("Processing…"):
                state = ui.analyse_demo(label, gyro_unit, accel)
    elif src.startswith("UAH"):
        opts = uah.trip_id.tolist()
        tid = st.selectbox("Trip (instructed behaviour in the name)", opts,
                           format_func=lambda t: f"{t.split('-')[2]} · {t.split('-')[3]} · {t.split('-')[4]} · {t[:8]}")
        if st.button("Analyse UAH trip", type="primary"):
            with st.spinner("Converting and processing…"):
                state = ui.analyse_uah(tid)
    elif src == "Upload single CSV":
        f = st.file_uploader("Trip CSV", type=["csv", "txt"])
        if f is not None and st.button("Analyse upload", type="primary"):
            with st.spinner("Validating and processing…"):
                state = ui.analyse_upload(f.name, f.getvalue(), gyro_unit, accel)
    else:
        a_, g_ = st.columns(2)
        fa = a_.file_uploader("Accelerometer.csv", type=["csv"])
        fg = g_.file_uploader("Gyroscope.csv", type=["csv"])
        if fa is not None and fg is not None and st.button("Analyse pair", type="primary"):
            with st.spinner("Synchronising and processing…"):
                state = ui.analyse_sensor_record(f"{fa.name} + {fg.name}", fa.getvalue(), fg.getvalue(),
                                                 gyro_unit, accel)
    if state is not None:
        ui.set_trip(state)
    trip = ui.current_trip()
    if trip is None:
        return
    st.divider()
    ui.trip_badge(trip)
    if trip.report is not None:
        r = trip.report
        st.markdown("##### Validation")
        s_ = r.stats
        cols = st.columns(4)
        cols[0].metric("Rows", f"{s_.get('rows', 0):,}")
        cols[1].metric("Duration", f"{s_.get('duration_s', 0):.1f} s")
        cols[2].metric("Estimated rate", f"{s_.get('estimated_hz') or float('nan'):.1f} Hz")
        cols[3].metric("Missing", f"{s_.get('missing_pct', 0):.1f} %")
        for e in r.errors:
            st.error(e)
        for w in r.warnings:
            st.warning(w)
    if trip.error:
        st.error(f"The trip could not be analysed: {trip.error}")
        return
    with st.expander("Preprocessing report"):
        st.json(ui.preprocessing_details(trip), expanded=False)
    sm = trip.result.summary
    st.success(f"Analysed {sm['analysed_duration_s']:.0f} s in {sm['n_windows']} windows. Trip verdict: "
               f"**{sm['overall_prediction']}** (mean P(aggressive) {sm['mean_prob_aggressive']:.2f}) · experimental "
               f"risk index {sm['risk_index']:.0f} ({sm['risk_band']}).")
    b1, b2, b3 = st.columns(3)
    b1.button("🚗 Behaviour analysis", on_click=go_to, args=("Driving Behaviour Analysis",), width="stretch")
    b2.button("📈 Risk timeline", on_click=go_to, args=("Risk Timeline",), width="stretch")
    b3.button("📡 Sensor analytics", on_click=go_to, args=("Sensor Analytics",), width="stretch")


def page_behaviour() -> None:
    st.title("Driving Behaviour Analysis")
    trip = ui.require_trip()
    if trip is None:
        return
    ui.trip_badge(trip, on_analysis_page=True)
    res, sm = trip.result, trip.result.summary
    win = res.windows
    st.markdown("##### Validated outputs")
    c = st.columns(4)
    color = viz.AGGRESSIVE if sm["overall_prediction"] == "Aggressive" else viz.NORMAL
    with c[0]:
        ui.card("Trip verdict", sm["overall_prediction"], "rule: Aggressive if mean P ≥ 0.5", color)
    with c[1]:
        ui.card("Mean P(aggressive)", f"{sm['mean_prob_aggressive']:.2f}", f"{sm['model']} · {sm['window_s']:g} s windows")
    with c[2]:
        sub = " · ".join(f"{k} {v}" for k, v in sm["window_counts"].items())
        if sm.get("share_windows_outside_training_range") is not None:
            sub += f" · {100 * sm['share_windows_outside_training_range']:.0f} % outside training range"
        ui.card("Windows", f"{sm['n_windows']}", sub)
    with c[3]:
        ui.card("Aggressive time", f"{100 * sm['aggressive_time_share']:.0f} %",
                f"of {sm['analysed_duration_s']:.0f} s analysed")
    st.write("")
    st.plotly_chart(viz.window_probabilities(win), width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(viz.class_donut(sm), width="stretch")
    r.plotly_chart(viz.confidence_histogram(win), width="stretch")
    st.caption("Window probabilities come from a model whose discrimination was validated on unseen drivers "
               "(AUC on the Model Performance page). They are not calibrated to any real-world rate of aggressive driving.")

    if trip.kind == "uah":
        ho = ui.heldout_predictions()
        tl = ui.trip_level_table()
        if ho is not None:
            h = ho[ho.trip_id == trip.recording_id]
            if len(h):
                truth = config.CLASS_NAMES[int(h.label.iloc[0])]
                st.markdown("##### Genuine held-out result for this trip")
                t = tl[tl.trip_id == trip.recording_id].iloc[0] if tl is not None else None
                st.markdown(
                    f"Instructed behaviour: **{truth}**. Scored by the model trained **without driver "
                    f"{h.driver.iloc[0]}**: mean P(aggressive) **{h.proba.mean():.2f}** → trip verdict "
                    f"**{config.CLASS_NAMES[int(h.proba.mean() >= 0.5)]}**; "
                    f"{100 * (h.pred == h.label).mean():.0f} % of its {len(h)} windows correct.")

    st.markdown("##### Inspect a window")
    labels = [f"#{i}: {r_.t_start:.0f}–{r_.t_end:.0f} s · {r_.predicted_class} ({r_.prob_aggressive:.2f})"
              for i, r_ in enumerate(win.itertuples())]
    default = int(np.argmax(win.prob_aggressive.to_numpy()))
    i = st.selectbox("Window", range(len(win)), index=default, format_func=lambda k: labels[k])
    contrib = predict.explain_window(ui.get_bundle(), res.features, i, top_k=6)
    l, r = st.columns([3, 2])
    l.plotly_chart(viz.contribution_bars(contrib, predict.describe_feature), width="stretch")
    with r:
        row = win.iloc[i]
        st.markdown(f"**Prediction:** {row.predicted_class} (confidence {row.confidence:.2f})")
        top = [predict.describe_feature(f) for f, v in contrib[:3] if v > 0]
        low = [predict.describe_feature(f) for f, v in contrib[:3] if v < 0]
        if top:
            st.markdown("Pushing towards *Aggressive*: " + "; ".join(top) + ".")
        if low:
            st.markdown("Pushing towards *Normal*: " + "; ".join(low) + ".")
        st.caption("Occlusion contributions: change in P(aggressive) when the feature is replaced by this trip's "
                   "median. They describe what the model relies on, not physical causes.")
    with st.expander("All windows"):
        cols = ["t_start", "t_end", "predicted_class", "prob_aggressive", "confidence"]
        cols += [c for c in ("in_training_range", "n_features_out_of_range") if c in win]
        show = win[cols].round(3)
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("Download window predictions (CSV)", show.to_csv(index=False).encode(),
                           "smartdrive_windows.csv", "text/csv")
    ui.disclaimer()


def page_risk() -> None:
    st.title("Risk Timeline")
    trip = ui.require_trip()
    if trip is None:
        return
    ui.trip_badge(trip)
    st.warning("**Experimental indicator.** The risk index re-expresses the model's window predictions as a share "
               "of time. It is not an accident probability and was not validated against crashes, claims or expert "
               "ratings. The validated outputs are on the Driving Behaviour Analysis page.", icon="🧪")
    sm, win = trip.result.summary, trip.result.windows
    l, r = st.columns([2, 3])
    l.plotly_chart(viz.risk_gauge(sm["risk_index"], sm["risk_band"]), width="stretch")
    with r:
        st.markdown("##### How the index is computed")
        st.latex(r"R = 100 \times \frac{\text{time predicted aggressive}}{\text{time analysed}}")
        st.markdown(
            "Windows overlap by 50 %, so most moments are covered by two windows. Each 0.1 s moment gets the "
            "**average** P(aggressive) of the windows covering it and counts as aggressive if that average is "
            "≥ 0.5. **Every moment is counted exactly once.**")
        st.markdown(f"Analysed **{sm['analysed_duration_s']:.0f} s**, of which predicted aggressive: "
                    f"**{sm['aggressive_time_share'] * sm['analysed_duration_s']:.0f} s** → R = "
                    f"**{sm['risk_index']:.1f}** ({sm['risk_band']}).")
        bands = " · ".join(f"{name} ≤ {hi}" for hi, name in config.RISK_BANDS)
        st.caption(f"Bands: {bands}. Presentation choices, not calibrated thresholds.")
    st.plotly_chart(viz.risk_timeline(win), width="stretch")
    st.plotly_chart(viz.cumulative_risk(win), width="stretch")


def page_sensors() -> None:
    st.title("Sensor Analytics")
    trip = ui.require_trip()
    if trip is None:
        return
    ui.trip_badge(trip)
    sig = trip.result.signals
    rep = trip.result.preprocessing_report
    c = st.columns(4)
    c[0].metric("Analysed grid points", f"{len(sig):,}")
    c[1].metric("Gap-free segments", f"{sig['segment'].nunique()}")
    c[2].metric("Input accelerometer", "raw" if rep.get("accel_includes_gravity") else "linear",
                 help="raw = gravity included, so vertical and yaw can be measured")
    c[3].metric("Filters (Hz)", f"{config.MOTION_GRAVITY_CUTOFF_HZ:g} / {config.LOWPASS_CUTOFF_HZ:g}",
                help="gravity estimate low-pass / noise low-pass")
    st.plotly_chart(viz.motion_timeseries(sig, "Model input signals (orientation-independent, 10 Hz)"), width="stretch")
    ref = ui.feature_reference()
    b = ui.get_bundle()
    if ref is not None:
        feats = [f for f in ["a_h__p95", "a_h__std", "jerk_h__p95", "a_v__std", "yaw_rate__p95abs", "w_mag__mean"]
                 if f in trip.result.features.columns]
        st.plotly_chart(viz.feature_vs_training(trip.result.features + 1e-4, ref.assign(
            p5=ref.p5 + 1e-4, p50=ref.p50 + 1e-4, p95=ref.p95 + 1e-4), feats, predict.describe_feature),
                        width="stretch")
        st.caption("If this trip's medians lie outside both training ranges, the phone, mount, car or road differ "
                   "from UAH-DriveSet and predictions are less reliable (domain shift).")
    with st.expander("Raw axes, filtering and spectra"):
        st.plotly_chart(viz.sensor_timeseries(sig, None, "Processed sensor axes (linear acceleration, angular velocity)"),
                        width="stretch")
        unf = ui.unfiltered_signals(trip)
        if unf is not None:
            col = st.selectbox("Signal for before/after filtering", config.SENSOR_COLS)
            t0 = float(sig.t.min())
            start = st.slider("Start of 30 s view (s)", t0, max(t0, float(sig.t.max()) - 30), t0, step=5.0)
            st.plotly_chart(viz.raw_vs_filtered(unf, sig, col, start, start + 30), width="stretch")
        l, r = st.columns(2)
        l.plotly_chart(viz.spectrum(unf if unf is not None else sig, config.ACC_COLS), width="stretch")
        r.plotly_chart(viz.spectrum(unf if unf is not None else sig, config.GYRO_COLS), width="stretch")
    st.caption(f"Model: {b['algorithm']}, features: {', '.join(b['feature_names'][:4])}, … ({len(b['feature_names'])}).")


def page_performance() -> None:
    st.title("Model Performance")
    res, a = ui.results_table(), ui.analysis_results()
    if res is None or not a:
        st.warning("Run `python -m src.experiment` and `python -m src.analysis_v2` to produce the results.")
        return
    sel = a["selection"]
    st.markdown(
        f"**Protocol.** Outer loop: **leave-one-driver-out** (6 folds): each driver's trips are scored by a model "
        f"that never saw that driver, car or mount. Inner loop: leave-one-driver-out grid search over the other 5 "
        f"drivers. Window length and algorithm were **selected on validation macro-F1 only**: **{sel['model']}**, "
        f"{sel['window_s']:g} s windows (validation {sel['val_macro_f1']:.3f}). Class weights from training folds only.")
    tbl = res[res.window_s == sel["window_s"]].copy()
    st.plotly_chart(viz.model_comparison(tbl, _num(a, "baselines", "gps_speed_only", "macro_f1"), sel["model"]),
                    width="stretch")
    cols = {"model": "Model", "val_macro_f1": "Val F1", "test_accuracy": "Accuracy",
            "test_precision_aggressive": "Precision (Agg)", "test_recall_aggressive": "Recall (Agg)",
            "test_recall_normal": "Recall (Norm)", "test_macro_f1": "Test macro-F1",
            "test_balanced_accuracy": "Balanced acc.", "test_roc_auc": "ROC-AUC",
            "test_macro_f1_driver_min": "Worst driver F1"}
    st.dataframe(tbl[list(cols)].rename(columns=cols).round(3), hide_index=True, width="stretch")
    l, r = st.columns(2)
    model = l.selectbox("Confusion matrix for", tbl.model.tolist(), index=tbl.model.tolist().index(sel["model"]))
    l.plotly_chart(viz.confusion_heatmap(tbl[tbl.model == model].iloc[0]), width="stretch")
    r.plotly_chart(viz.window_effect(res, sel["model"]), width="stretch")

    st.markdown("### Validity checks")
    b = a["baselines"]
    v = pd.DataFrame({
        "Selected model": a["test_pooled"],
        "Majority class": b["majority_class"],
        "GPS speed only (reference)": b["gps_speed_only"],
        "Rule: a_h 95th percentile": b["rule_a_h_p95"],
        "Moving > 20 km/h only": a["moving_only"],
        "Speed-matched subsets": a["speed_matched"],
        "Trip level (28 trips)": a["trip_level"],
        "Leaky random split (wrong)": a["leaky_random_split"],
    }).reindex(["macro_f1", "balanced_accuracy", "roc_auc", "recall_aggressive"]).T.astype(float).round(3)
    st.dataframe(v, width="stretch")
    sm_ = a["speed_matched"]
    st.markdown(
        f"* **Speed is not the shortcut.** GPS speed alone: macro-F1 {b['gps_speed_only']['macro_f1']:.2f}. In "
        f"speed-matched subsets (equal speed distributions per road type, speed AUC {sm_['speed_auc']:.2f}) the "
        f"model keeps macro-F1 {sm_['macro_f1']:.2f}.\n"
        f"* **Moving only** (every sample > 20 km/h): macro-F1 {a['moving_only']['macro_f1']:.2f} on "
        f"{a['moving_only']['n']} windows.\n"
        f"* **Leaky split**: a random window split reports {a['leaky_random_split']['macro_f1']:.2f}; all reported "
        f"numbers use driver-level splits.")
    st.markdown("### Sensor ablation")
    ab = pd.DataFrame(a["ablation"]).T[["n_features", "val_macro_f1", "macro_f1", "roc_auc", "recall_aggressive"]]
    st.dataframe(ab.astype(float).round(3), width="stretch")
    st.markdown("### Figures")
    figs = [("per_driver.png", "Each unseen driver"), ("trip_level.png", "Trip-level scores"),
            ("speed_vs_probability.png", "Predictions vs speed"), ("permutation_importance.png", "Permutation importance"),
            ("shap_summary.png", "SHAP (final model)"), ("roc_curves.png", "ROC curves")]
    for i in range(0, len(figs), 2):
        cs = st.columns(2)
        for c_, (f, cap) in zip(cs, figs[i:i + 2]):
            p = ui.figure_path(f)
            if p:
                c_.image(str(p), caption=cap, width="stretch")


def page_about() -> None:
    st.title("About SmartDrive AI")
    card = ui.model_card()
    st.markdown(
        "SmartDrive AI is an AIML Engineering Laboratory project (domain: automobiles). It classifies driving "
        "behaviour (Normal vs Aggressive) from smartphone motion sensors. One preprocessing and feature pipeline "
        "is shared by training, the command-line tool and this dashboard.")
    st.markdown("#### Datasets")
    st.markdown(
        "1. Romera, E., Bergasa, L. M. & Arroyo, R. (2016). Need data for driving behavior analysis? Presenting the "
        "public UAH-DriveSet. *IEEE ITSC*, 387–392. **Training and evaluation** (non-commercial licence, not redistributed).\n"
        "2. Ferreira Júnior, J. et al. (2017). Driver behavior profiling: an investigation with different smartphone "
        "sensors and machine learning. *PLoS ONE* 12(4): e0174959. **Cross-dataset test.**\n"
        f"3. Wawage, P. & Deshpande, Y. (2022). *{config.FIELD_DATASET['name']}* (v2). Mendeley Data. "
        f"https://doi.org/{config.FIELD_DATASET['doi']}. **Unlabelled demos** (CC BY 4.0).\n"
        f"4. Nazirkar, S. (2021). *{config.LABELLED_DATASET['name']}* (v1). Mendeley Data. "
        f"https://doi.org/{config.LABELLED_DATASET['doi']}. **Pipeline v1, audited and retired** (CC BY 4.0).")
    st.markdown("#### Limitations")
    st.markdown(
        "* 6 drivers, one phone model and app, two routes in Spain (motorway and secondary road). The model did "
        "**not** transfer to Ferreira's urban manoeuvres (macro-F1 0.45; most windows outside the training range), "
        "so it is only validated for similar highway/secondary-road driving.\n"
        "* Predictions on windows whose features lie outside the training range are flagged; phone handling "
        "(picking up or moving the phone) produces such windows and must not be read as aggressive driving.\n"
        "* Labels are *instructed* trip-level behaviour; individual windows of an aggressive trip can be calm.\n"
        "* UAH has no gyroscope rates; rotation features come from attitude angles, while uploads use a gyroscope.\n"
        "* Two classes only. *Drowsy* trips exist in UAH but are a different construct and were never merged into "
        "either class.\n"
        "* The risk index is experimental and not an accident predictor.")
    st.markdown("#### Model card")
    if card:
        st.json({k: card[k] for k in card if k != "feature_names"}, expanded=False)
    st.markdown("#### Reproduce")
    st.code("pip install -r requirements.txt\npython scripts/download_dataset.py --dataset uah --accept-uah-licence   # non-commercial; not redistributed\n"
            "python -m src.experiment && python -m src.analysis_v2 && python -m src.figures_v2\n"
            "python -m pytest\nstreamlit run app/dashboard.py", language="bash")
    ui.disclaimer()


RENDER = dict(zip(PAGES, [page_home, page_dataset, page_upload, page_behaviour, page_risk, page_sensors,
                          page_performance, page_about]))


def main() -> None:
    st.set_page_config(page_title="SmartDrive AI", page_icon="🚗", layout="wide")
    ui.inject_css()
    st.session_state.setdefault("page", PAGES[0])
    with st.sidebar:
        st.markdown("## 🚗 SmartDrive AI")
        st.caption("Driving behaviour from phone sensors")
        st.radio("Navigate", PAGES, key="page", format_func=lambda p: f"{ICONS[PAGES.index(p)]}  {p}",
                 label_visibility="collapsed")
        st.divider()
        trip_box = st.container()
        try:
            b = ui.get_bundle()
            st.caption(f"Model: {b['algorithm']} v{b.get('model_version', '?')}")
        except predict.ModelLoadError as exc:
            st.error(str(exc))
            st.stop()
    RENDER[st.session_state["page"]]()
    trip = ui.current_trip()                      # after the page, so a new analysis shows immediately
    with trip_box:
        if trip and trip.result is not None:
            sm = trip.result.summary
            st.markdown(f"**Current trip**  \n{trip.name}")
            st.markdown(f"{sm['overall_prediction']} (P {sm['mean_prob_aggressive']:.2f}) · experimental risk "
                        f"{sm['risk_index']:.0f}")
        else:
            st.caption("No trip analysed yet.")


main()
