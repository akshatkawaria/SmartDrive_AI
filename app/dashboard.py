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
from src import config, evaluate, predict  # noqa: E402

PAGES = ["Home", "Dataset Explorer", "Upload Trip", "Driving Behaviour Analysis", "Risk Timeline",
         "Sensor Analytics", "Model Performance", "About"]
ICONS = ["🏠", "🗂️", "⬆️", "🚗", "📈", "📡", "🧪", "ℹ️"]


def go_to(page: str) -> None:
    st.session_state["page"] = page


# ================================================================================ pages
def page_home() -> None:
    ui.hero("SmartDrive AI",
            "Smartphone accelerometer and gyroscope data → driving-behaviour classification "
            "(Normal vs Aggressive) with an experimental, time-based risk index.")
    a = ui.analysis_results()
    res = ui.results_table()
    sel = a.get("selection", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Deployed model", {"LogisticRegression": "Logistic Reg."}.get(sel.get("model"), sel.get("model", "n/a")),
                f"{sel.get('window_s', 0):g} s windows · {sel.get('feature_set', '').replace('_', '-')} features")
    p = a.get("proper_leave_one_trip_out", {})
    with c2:
        ui.card("Held-out macro-F1", f"{p.get('macro_f1', float('nan')):.2f}",
                "leave-one-trip-out (2 trips)", viz.NORMAL)
    with c3:
        ui.card("Speed-only baseline", f"{a.get('speed_only_baseline', {}).get('macro_f1', float('nan')):.2f}",
                "one feature: mean GPS speed", viz.AGGRESSIVE)
    with c4:
        ui.card("Moving-only macro-F1", f"{a.get('moving_only', {}).get('macro_f1', float('nan')):.2f}",
                "test windows with speed > 2 m/s", "#FF5A5F")
    st.write("")
    st.markdown("#### How a trip is analysed")
    steps = ["<b>1</b> Validate<br>columns, time, rate", "<b>2</b> Clean<br>duplicates, stale values",
             "<b>3</b> Resample<br>10 Hz grid, sync", "<b>4</b> Filter<br>gravity, 2 Hz low-pass",
             "<b>5</b> Window<br>10 s, 50 % overlap", "<b>6</b> Features<br>36 magnitude stats",
             "<b>7</b> Classify<br>Normal / Aggressive", "<b>8</b> Risk index<br>time-based, 0–100"]
    cols = st.columns(len(steps))
    for c, s in zip(cols, steps):
        c.markdown(f'<div class="sd-step">{s}</div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### What the results mean")
        st.markdown(
            "* On a trip it has never seen, the model labels 10-second windows with **macro-F1 ≈ 0.79** "
            "(accuracy 0.80, ROC-AUC 0.86).\n"
            "* The dataset's *Normal* segments are mostly stationary and its *Aggressive* segments are "
            "all moving. A model that only knows the GPS speed scores **higher (0.84)**.\n"
            "* When only moving windows are considered, performance drops to **chance level**. The model has "
            "mainly learned *moving vs stopped*, not *driving style*.\n"
            "* SmartDrive AI is therefore a **complete, leakage-free pipeline and prototype**, whose honest "
            "evaluation shows what the available labels can and cannot support.")
    with right:
        st.markdown("#### Get started")
        st.button("⬆️  Analyse a trip", on_click=go_to, args=("Upload Trip",), width="stretch", type="primary")
        st.button("🗂️  Explore the dataset", on_click=go_to, args=("Dataset Explorer",), width="stretch")
        st.button("🧪  See model performance", on_click=go_to, args=("Model Performance",), width="stretch")
    if res is None:
        st.warning("Results files are missing: run `python -m src.train` and `python -m src.evaluate`.")
    ui.disclaimer()


def page_dataset() -> None:
    st.title("Dataset Explorer")
    tab1, tab2, tab3 = st.tabs(["Labelled dataset (training)", "Field dataset (unlabelled)", "Label vs speed"])
    seg = ui.segments()
    with tab1:
        st.markdown(f"**{config.LABELLED_DATASET['name']}**: {config.LABELLED_DATASET['author']} (2021), "
                    f"Mendeley Data, doi:{config.LABELLED_DATASET['doi']}, {config.LABELLED_DATASET['licence']}.")
        c = st.columns(5)
        facts = [("Trips", "2", "17 Mar 2021"), ("Sampling", "10 Hz", "1-s clock + row order"),
                 ("Labelled segments", "17", "9 Normal · 8 Aggressive"),
                 ("Labelled time", "23.7 min", "9.7 Normal · 14.1 Aggressive"),
                 ("Drivers", "1", "driver-independent test impossible")]
        for col, (l, v, s) in zip(c, facts):
            with col:
                ui.card(l, v, s)
        st.write("")
        st.markdown("Accelerometer: **linear acceleration** (gravity removed) in m/s². Gyroscope: **rad/s** "
                    "(verified against the GPS heading rate). Phone upright on the dashboard. Labels are "
                    "**segment-level** and were attached to trip rows by verifying that the merged label "
                    "file equals the two trips concatenated.")
        if seg is not None:
            st.plotly_chart(viz.segment_bar(seg), width="stretch")
            trip_id = st.selectbox("Inspect a labelled trip", ["trip_1714", "trip_1845"])
            fname = {"trip_1714": "nazirkar_trip_1714.csv", "trip_1845": "nazirkar_trip_1845.csv"}[trip_id]
            label = next(k for k, v in ui.DEMO_TRIPS.items() if v[0] == fname)
            state = ui.analyse_demo(label)
            st.plotly_chart(viz.sensor_timeseries(state.result.signals, ui.trip_segments(trip_id),
                                                  "Processed signals (shaded = labelled Aggressive)"),
                            width="stretch")
            st.dataframe(seg[seg.recording_id == trip_id].round(2), hide_index=True, width="stretch")
    with tab2:
        st.markdown(f"**{config.FIELD_DATASET['name']}**: {config.FIELD_DATASET['author']} (2022), Mendeley "
                    f"Data, doi:{config.FIELD_DATASET['doi']}; *Data in Brief* 41:107992. "
                    f"{config.FIELD_DATASET['licence']}.")
        st.markdown(
            "* **No behaviour labels** are included, so this dataset cannot train or test a classifier.\n"
            "* Accelerometer and gyroscope are in separate files with millisecond counters; they are aligned "
            "by time on a shared grid.\n"
            "* **63–97 %** of rows are exact repeats. After the first 1–3 minutes of every recording the "
            "values **freeze** (logger stall), so only that early part is genuine.\n"
            "* Gyroscope values are in rad/s (documented as °/s); the accelerometer includes gravity "
            "(phone lying nearly flat).\n"
            "* The demo files contain only the genuine, de-duplicated part.")
        inv_p = config.REPORTS_DIR / "dataset_inventory.csv"
        if inv_p.exists():
            inv = pd.read_csv(inv_p)
            inv = inv[inv.present.astype(bool)][["recording_id", "collection", "sensor", "rows_raw", "ms_span_s",
                                                 "exact_repeat_pct", "frozen_seconds", "genuine_seconds_est"]]
            st.dataframe(inv, hide_index=True, width="stretch", height=320)
    with tab3:
        if seg is not None:
            st.plotly_chart(viz.speed_vs_label(seg), width="stretch")
            st.markdown("Every *Normal* segment has a mean speed of at most 2.2 m/s and every *Aggressive* "
                        "segment at least 4.3 m/s. Labels and vehicle motion are therefore entangled. Speed "
                        "is never a model input, but the inertial signals reflect motion, so a classifier can "
                        "succeed by detecting motion alone. The Model Performance page quantifies this.")


def page_upload() -> None:
    st.title("Upload Trip")
    st.markdown("Analyse one of the demo trips, or upload your own recording.")
    with st.expander("Accepted file formats", expanded=False):
        st.markdown(
            "**Single CSV** with columns `time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z` (time in seconds, "
            "acceleration in m/s², angular velocity in rad/s or deg/s). Common aliases (`t`, `ax`, `gx`, …) "
            "and the Nazirkar trip format (`Time`, `Acc X`, …, `gyro_z`) are recognised.\n\n"
            "**Sensor Record pair**: `Accelerometer.csv` + `Gyroscope.csv` with `Timestamp, Milliseconds, X, Y, Z` "
            "(the Wawage dataset's format).\n\n"
            "Requirements: at least 10 s of data, sampled at roughly 10 Hz or faster. Raw accelerometer data "
            "(including gravity) is detected automatically and gravity is removed. Readings are cleaned, "
            "resampled to 10 Hz and filtered exactly as in training.")
    c1, c2 = st.columns(2)
    gyro_unit = c1.radio("Gyroscope unit", ["rad/s", "deg/s"], horizontal=True)
    accel = c2.radio("Accelerometer", ["auto", "linear", "raw"], horizontal=True,
                     help="auto: detect gravity from the median magnitude (8–11.8 m/s² → raw)")
    src = st.radio("Source", ["Demo trip", "Upload single CSV", "Upload Sensor Record pair"], horizontal=True)
    state = None
    if src == "Demo trip":
        label = st.selectbox("Demo trip", list(ui.DEMO_TRIPS))
        if st.button("Analyse demo trip", type="primary"):
            with st.spinner("Processing…"):
                state = ui.analyse_demo(label, gyro_unit, accel)
    elif src == "Upload single CSV":
        f = st.file_uploader("Trip CSV", type=["csv", "txt"])
        if f is not None and st.button("Analyse upload", type="primary"):
            with st.spinner("Validating and processing…"):
                state = ui.analyse_upload(f.name, f.getvalue(), gyro_unit, accel)
    else:
        a, g = st.columns(2)
        fa = a.file_uploader("Accelerometer.csv", type=["csv"])
        fg = g.file_uploader("Gyroscope.csv", type=["csv"])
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
        s = r.stats
        cols = st.columns(4)
        cols[0].metric("Rows", f"{s.get('rows', 0):,}")
        cols[1].metric("Duration", f"{s.get('duration_s', 0):.1f} s")
        cols[2].metric("Estimated rate", f"{s.get('estimated_hz') or float('nan'):.1f} Hz")
        cols[3].metric("Missing", f"{s.get('missing_pct', 0):.1f} %")
        for e in r.errors:
            st.error(e)
        for w in r.warnings:
            st.warning(w)
    if trip.error:
        st.error(f"The trip could not be analysed: {trip.error}")
        return
    rep = ui.preprocessing_details(trip)
    with st.expander("Preprocessing report"):
        st.json(rep, expanded=False)
    sm = trip.result.summary
    st.success(f"Analysed {sm['analysed_duration_s']:.0f} s in {sm['n_windows']} windows. "
               f"Overall: **{sm['overall_prediction']}** · risk index **{sm['risk_index']:.0f}** ({sm['risk_band']}).")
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
    c = st.columns(4)
    color = viz.AGGRESSIVE if sm["overall_prediction"] == "Aggressive" else viz.NORMAL
    with c[0]:
        ui.card("Overall prediction", sm["overall_prediction"], "majority of analysed time", color)
    with c[1]:
        ui.card("Aggressive time", f"{100 * sm['aggressive_time_share']:.0f} %",
                f"of {sm['analysed_duration_s']:.0f} s analysed")
    with c[2]:
        ui.card("Windows", f"{sm['n_windows']}",
                " · ".join(f"{k} {v}" for k, v in sm["window_counts"].items()))
    with c[3]:
        ui.card("Mean P(aggressive)", f"{sm['mean_prob_aggressive']:.2f}",
                f"{sm['model']} · {sm['window_s']:g} s windows")
    st.write("")
    segs = ui.trip_segments(trip.recording_id)
    st.plotly_chart(viz.window_probabilities(win, segs), width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(viz.class_donut(sm), width="stretch")
    r.plotly_chart(viz.confidence_histogram(win), width="stretch")

    if trip.kind == "labelled":
        ho = ui.heldout_predictions()
        if ho is not None:
            h = ho[ho.test_trip == trip.recording_id]
            m = evaluate.compute_metrics(h.y_true, h.y_pred, h.prob_aggressive)
            st.markdown("##### Genuine held-out performance on this trip")
            st.markdown(f"When this trip was held out (the model was trained on the *other* trip only): "
                        f"accuracy **{m['accuracy']:.2f}**, macro-F1 **{m['macro_f1']:.2f}**, "
                        f"aggressive recall **{m['recall_aggressive']:.2f}**, normal recall "
                        f"**{m['recall_normal']:.2f}** over {len(h)} windows (TN {m['tn']}, FP {m['fp']}, "
                        f"FN {m['fn']}, TP {m['tp']}).")

    st.markdown("##### Inspect a window")
    labels = [f"#{i}: {r.t_start:.0f}–{r.t_end:.0f} s · {r.predicted_class} ({r.prob_aggressive:.2f})"
              for i, r in enumerate(win.itertuples())]
    default = int(np.argmax(win.prob_aggressive.to_numpy()))
    i = st.selectbox("Window", range(len(win)), index=default, format_func=lambda k: labels[k])
    contrib = predict.explain_window(ui.get_bundle(), res.features, i, top_k=6)
    l, r = st.columns([3, 2])
    l.plotly_chart(viz.contribution_bars(contrib, predict.describe_feature), width="stretch")
    with r:
        row = win.iloc[i]
        st.markdown(f"**Prediction:** {row.predicted_class} (confidence {row.confidence:.2f})")
        top = [predict.describe_feature(f) for f, v in contrib[:3] if v > 0]
        if row.predicted_class == "Aggressive" and top:
            st.markdown("Main factors towards *Aggressive*: " + ", ".join(top) + ".")
        else:
            low = [predict.describe_feature(f) for f, v in contrib[:3] if v < 0]
            if low:
                st.markdown("Main factors towards *Normal*: " + ", ".join(low) + ".")
        st.caption("Contributions are standardised feature value × model coefficient (log-odds). They describe "
                   "what the model relies on, not physical causes.")
    with st.expander("All windows"):
        show = win[["t_start", "t_end", "predicted_class", "prob_aggressive", "confidence"]].round(3)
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
    sm, win = trip.result.summary, trip.result.windows
    l, r = st.columns([2, 3])
    l.plotly_chart(viz.risk_gauge(sm["risk_index"], sm["risk_band"]), width="stretch")
    with r:
        st.markdown("##### How the index is computed")
        st.latex(r"R = 100 \times \frac{\text{time predicted aggressive}}{\text{time analysed}}")
        st.markdown(
            "Windows overlap by 50 %, so most moments are covered by two windows. Each 0.1 s moment gets the "
            "**average** P(aggressive) of the windows covering it and counts as aggressive if that average is "
            "≥ 0.5. **Every moment is counted exactly once**, avoiding the double counting of a per-window count.")
        st.markdown(f"Analysed **{sm['analysed_duration_s']:.0f} s**, of which predicted aggressive: "
                    f"**{sm['aggressive_time_share'] * sm['analysed_duration_s']:.0f} s** → R = "
                    f"**{sm['risk_index']:.1f}** ({sm['risk_band']}). Per-window count for comparison: "
                    f"{sm['naive_window_risk']:.1f}.")
        bands = " · ".join(f"{name} ≤ {hi}" for hi, name in config.RISK_BANDS)
        st.caption(f"Bands: {bands}. The thresholds are a presentation choice, not calibrated against crash data.")
    segs = ui.trip_segments(trip.recording_id)
    st.plotly_chart(viz.risk_timeline(win, segs), width="stretch")
    st.plotly_chart(viz.cumulative_risk(win), width="stretch")
    st.error("The risk index summarises model predictions. It is **experimental**, it is **not** an accident "
             "probability, and it has not been validated against safety outcomes.", icon="⚠️")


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
    c[2].metric("Input accelerometer", "raw → gravity removed" if rep.get("accel_includes_gravity") else "linear")
    c[3].metric("Low-pass cutoff", f"{config.LOWPASS_CUTOFF_HZ:g} Hz")
    segs = ui.trip_segments(trip.recording_id)
    st.plotly_chart(viz.sensor_timeseries(sig, segs, "Processed sensor signals (10 Hz)"), width="stretch")
    unf = ui.unfiltered_signals(trip)
    if unf is not None:
        col = st.selectbox("Signal for before/after filtering", config.SENSOR_COLS)
        t0 = float(sig.t.min())
        start = st.slider("Start of 30 s view (s)", t0, max(t0, float(sig.t.max()) - 30), t0, step=5.0)
        st.plotly_chart(viz.raw_vs_filtered(unf, sig, col, start, start + 30), width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(viz.spectrum(unf if unf is not None else sig, config.ACC_COLS), width="stretch")
    r.plotly_chart(viz.spectrum(unf if unf is not None else sig, config.GYRO_COLS), width="stretch")
    st.markdown("##### Compared with the training data")
    ref = ui.training_reference()
    l, r = st.columns(2)
    l.plotly_chart(viz.magnitude_histogram(sig, ref, "acc_mag", "m/s²"), width="stretch")
    r.plotly_chart(viz.magnitude_histogram(sig, ref, "gyro_mag", "rad/s"), width="stretch")
    st.caption("If this trip's distributions lie far outside the training data, predictions are less reliable "
               "(different phone, mount, vehicle or road).")


def page_performance() -> None:
    st.title("Model Performance")
    res, a = ui.results_table(), ui.analysis_results()
    if res is None or not a:
        st.warning("Run `python -m src.train` and `python -m src.evaluate` to produce the results.")
        return
    sel = a["selection"]
    st.markdown(
        f"**Protocol.** Outer loop: leave-one-trip-out test (train on one trip, test on the other). "
        f"Inner loop: segment-grouped 4-fold cross-validation for tuning. Window size, feature set and algorithm "
        f"were **selected on validation macro-F1 only**: **{sel['model']}**, {sel['window_s']:g} s windows, "
        f"{sel['feature_set'].replace('_', '-')} features (validation {sel['val_macro_f1']:.3f}).")
    tbl = res[(res.window_s == sel["window_s"]) & (res.feature_set == sel["feature_set"])].copy()
    st.plotly_chart(viz.model_comparison(tbl, a["speed_only_baseline"]["macro_f1"]), width="stretch")
    cols = {"model": "Model", "train_macro_f1": "Train F1", "val_macro_f1": "Val F1", "test_accuracy": "Accuracy",
            "test_precision_aggressive": "Precision (Agg)", "test_recall_aggressive": "Recall (Agg)",
            "test_recall_normal": "Recall (Norm)", "test_macro_f1": "Test macro-F1", "test_balanced_accuracy":
            "Balanced acc.", "test_roc_auc": "ROC-AUC", "moving_macro_f1": "Moving-only F1"}
    st.dataframe(tbl[list(cols)].rename(columns=cols).round(3), hide_index=True, width="stretch")
    l, r = st.columns(2)
    model = l.selectbox("Confusion matrix for", tbl.model.tolist(), index=tbl.model.tolist().index(sel["model"]))
    l.plotly_chart(viz.confusion_heatmap(tbl[tbl.model == model].iloc[0]), width="stretch")
    fs = r.radio("Feature set", config.FEATURE_SETS, index=config.FEATURE_SETS.index(sel["feature_set"]),
                 horizontal=True)
    r.plotly_chart(viz.window_effect(res, fs), width="stretch")

    st.markdown("### Validity checks")
    v = pd.DataFrame({
        "Selected model (inertial)": a["proper_leave_one_trip_out"],
        "GPS-speed-only baseline": a["speed_only_baseline"],
        "Leaky random split (wrong)": a["leaky_random_split"],
        "Moving windows only": a["moving_only"],
    }).loc[["macro_f1", "balanced_accuracy", "roc_auc"]].T.round(3)
    st.dataframe(v, width="stretch")
    st.markdown(
        "* **Speed baseline:** a one-feature model using mean GPS speed beats every inertial model, so the labels "
        "are largely predictable from motion.\n"
        "* **Moving windows only:** restricted to windows where the car moves, the model is at chance level. "
        "Models trained only on moving windows also fail (AUC < 0.5).\n"
        "* **Leaky split:** random window splits share overlapping samples between train and test and inflate "
        "the score. Every reported result uses trip-level splits.")
    st.markdown("### Explainability and figures")
    figs = [("shap_summary.png", "SHAP values of the deployed model"),
            ("permutation_importance.png", "Permutation importance on held-out trips"),
            ("speed_confound.png", "Predictions vs speed"), ("roc_curves.png", "ROC curves"),
            ("classwise_precision_recall.png", "Class-wise precision and recall"),
            ("confusion_matrices.png", "Confusion matrices (all models)")]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for c, (f, cap) in zip(cols, figs[i:i + 2]):
            p = ui.figure_path(f)
            if p:
                c.image(str(p), caption=cap, width="stretch")


def page_about() -> None:
    st.title("About SmartDrive AI")
    card = ui.model_card()
    st.markdown(
        "SmartDrive AI is an AIML Engineering Laboratory project (domain: automobiles). It classifies driving "
        "behaviour from smartphone accelerometer and gyroscope data and summarises a trip with an experimental "
        "risk index. Everything, from data verification to the GUI, is implemented in Python and shares one "
        "preprocessing and feature pipeline between training, the command-line tool and this dashboard.")
    st.markdown("#### Datasets (both CC BY 4.0)")
    st.markdown(
        f"1. Nazirkar, S. (2021). *{config.LABELLED_DATASET['name']}* (v1). Mendeley Data. "
        f"https://doi.org/{config.LABELLED_DATASET['doi']}. **Training and evaluation.**\n"
        f"2. Wawage, P. & Deshpande, Y. (2022). *{config.FIELD_DATASET['name']}* (v2). Mendeley Data. "
        f"https://doi.org/{config.FIELD_DATASET['doi']}; *Data in Brief* 41, 107992. **Unlabelled field "
        "demonstrations only.**")
    st.markdown("#### Limitations")
    st.markdown(
        "* One driver, one phone, two trips, 17 labelled segments: results cannot generalise to other drivers, "
        "vehicles or phones, and driver-independent evaluation was impossible.\n"
        "* Labels coincide with moving vs stationary; the model does not demonstrably detect driving *style*.\n"
        "* Two classes only (Normal/Aggressive). The dataset has no 'drowsy' or 'risky' class, and none was "
        "invented.\n"
        "* The field dataset has no labels, freezes after the first minutes of each recording, and comes from a "
        "different phone mount (domain shift).\n"
        "* The risk index is not an accident predictor and is not calibrated against safety outcomes.")
    st.markdown("#### Model card")
    if card:
        st.json({k: card[k] for k in card if k != "feature_names"}, expanded=False)
    st.markdown("#### Reproduce")
    st.code("pip install -r requirements.txt\npython scripts/download_dataset.py   # field dataset\n"
            "python -m src.train && python -m src.evaluate\npython -m pytest\nstreamlit run app/dashboard.py",
            language="bash")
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
            st.markdown(f"{sm['overall_prediction']} · risk {sm['risk_index']:.0f} ({sm['risk_band']})")
        else:
            st.caption("No trip analysed yet.")


main()
