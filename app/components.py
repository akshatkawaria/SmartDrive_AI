"""Shared state, cached loaders and UI building blocks for the dashboard.

All analysis goes through ``src.predict``: the app never re-implements preprocessing,
features or the model, so GUI and CLI results are identical (tested in tests/test_app.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app import theme
from src import config, data_loader, motion, predict, validation

DEMO_TRIPS = {
    "Field session Driver-1 (Wawage 2022, unlabelled)": ("wawage_driver-1.csv", "field", None),
    "Field session Driver-4 (Wawage 2022, unlabelled)": ("wawage_driver-4.csv", "field", None),
    "Field session Driver-6 (Wawage 2022, unlabelled)": ("wawage_driver-6.csv", "field", None),
}

DISCLAIMER = (
    "SmartDrive AI is an academic prototype. Its classifier was trained on UAH-DriveSet: 6 drivers who were "
    "*instructed* to drive normally or aggressively (28 trips, Spain, one iPhone app). Window and trip "
    "predictions were validated on unseen drivers; the risk index is **experimental**. Nothing here is a safety "
    "certification, and it **does not predict accidents**."
)


@dataclass
class TripState:
    name: str
    kind: str                                   # uah | field | upload
    raw: pd.DataFrame | None = None             # canonical, before cleaning (single-file trips)
    result: predict.TripResult | None = None
    report: validation.ValidationReport | None = None
    recording_id: str | None = None             # UAH trip id (labelled trips only)
    error: str | None = None
    options: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner=False)
def get_bundle() -> dict:
    return predict.load_bundle()


@st.cache_data(show_spinner=False)
def model_card() -> dict:
    return json.loads(config.MODEL_CARD_PATH.read_text()) if config.MODEL_CARD_PATH.exists() else {}


@st.cache_data(show_spinner=False)
def results_table() -> pd.DataFrame | None:
    p = config.V2_REPORTS_DIR / "model_results.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def analysis_results() -> dict:
    p = config.V2_REPORTS_DIR / "analysis_results.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def legacy_results() -> dict:
    out = {}
    for name in ("analysis_results.json", "nazirkar_audit.json", "nazirkar_recheck.json"):
        p = config.LEGACY_REPORTS_DIR / name
        out[name.split(".")[0]] = json.loads(p.read_text()) if p.exists() else {}
    return out


@st.cache_data(show_spinner=False)
def event_results() -> dict:
    """Separate 7-class driving-event experiment (Zenodo Driving Events Dataset); never the deployed model."""
    p = config.EVENTS_REPORTS_DIR / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


def event_figure(name: str) -> Path | None:
    p = config.EVENTS_REPORTS_DIR / "figures" / name
    return p if p.exists() else None


@st.cache_data(show_spinner=False)
def heldout_predictions() -> pd.DataFrame | None:
    """Leave-one-driver-out test predictions of the selected configuration: each window was
    scored by a model that never saw its driver."""
    p = config.V2_REPORTS_DIR / "selected_predictions.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def trip_level_table() -> pd.DataFrame | None:
    p = config.V2_REPORTS_DIR / "trip_level_predictions.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def feature_reference() -> pd.DataFrame | None:
    p = config.V2_REPORTS_DIR / "training_feature_reference.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def uah_trips() -> pd.DataFrame:
    """UAH-DriveSet trips available locally (licensed copy downloaded by the user; never shipped)."""
    try:
        t = data_loader.list_uah_trips()
    except (FileNotFoundError, data_loader.DataFormatError):
        return pd.DataFrame()
    return t[t.behaviour.isin(["NORMAL", "AGGRESSIVE"])].reset_index(drop=True) if len(t) else t


@st.cache_data(show_spinner=False)
def segments() -> pd.DataFrame | None:
    p = config.DEMO_DIR / "nazirkar_segments.csv"
    return pd.read_csv(p) if p.exists() else None


def trip_segments(recording_id: str | None) -> pd.DataFrame | None:
    s = segments()
    if recording_id is None or s is None:
        return None
    return s[s.recording_id == recording_id]


@st.cache_data(show_spinner=False)
def _analyse_demo(fname: str, gyro_unit: str, accel: str):
    df = data_loader.read_trip_csv(config.DEMO_DIR / fname)
    rep = validation.validate_trip(df)
    res = predict.predict_trip(df, get_bundle(), gyro_unit=gyro_unit, accel=accel, validate=False)
    return df, rep, res


# ------------------------------------------------------------------------------ trip loading
def analyse_demo(label: str, gyro_unit: str = "rad/s", accel: str = "auto") -> TripState:
    fname, kind, rid = DEMO_TRIPS[label]
    df, rep, res = _analyse_demo(fname, gyro_unit, accel)
    return TripState(name=label, kind=kind, raw=df, result=res, report=rep, recording_id=rid,
                     options=dict(gyro_unit=gyro_unit, accel=accel))


@st.cache_data(show_spinner=False)
def _analyse_uah(trip_id: str):
    row = uah_trips().set_index("trip_id").loc[trip_id]
    canon = data_loader.uah_to_canonical(data_loader.load_uah_trip(row.path))
    df = canon[[config.TIME_COL, *config.SENSOR_COLS]]
    rep = validation.validate_trip(df)
    res = predict.predict_trip(df, get_bundle(), accel="raw", validate=False)
    return df, rep, res


def analyse_uah(trip_id: str) -> TripState:
    df, rep, res = _analyse_uah(trip_id)
    return TripState(name=f"UAH-DriveSet {trip_id}", kind="uah", raw=df, result=res, report=rep,
                     recording_id=trip_id, options=dict(gyro_unit="rad/s", accel="raw"))


def analyse_upload(name: str, data: bytes, gyro_unit: str, accel: str) -> TripState:
    state = TripState(name=name, kind="upload", options=dict(gyro_unit=gyro_unit, accel=accel))
    try:
        df = data_loader.read_trip_csv(data_loader.read_text_upload(data))
    except data_loader.DataFormatError as exc:
        state.error = str(exc)
        return state
    state.raw = df
    state.report = validation.validate_trip(df)
    if not state.report.ok:
        state.error = "; ".join(state.report.errors)
        return state
    return _run(state, lambda b: predict.predict_trip(df, b, gyro_unit=gyro_unit, accel=accel, validate=False))


def analyse_sensor_record(name: str, acc: bytes, gyr: bytes, gyro_unit: str, accel: str) -> TripState:
    state = TripState(name=name, kind="upload", options=dict(gyro_unit=gyro_unit, accel=accel, pair=True))
    try:
        acc_buf, gyr_buf = data_loader.read_text_upload(acc), data_loader.read_text_upload(gyr)
    except data_loader.DataFormatError as exc:
        state.error = str(exc)
        return state
    return _run(state, lambda b: predict.predict_sensor_record(acc_buf, gyr_buf, b, gyro_unit=gyro_unit,
                                                               accel=accel))


def _run(state: TripState, fn) -> TripState:
    try:
        state.result = fn(get_bundle())
    except (validation.TripValidationError, data_loader.DataFormatError, ValueError) as exc:
        state.error = str(exc)
    return state


def current_trip() -> TripState | None:
    return st.session_state.get("trip")


def set_trip(state: TripState) -> None:
    st.session_state["trip"] = state
    if state.result is not None:                  # session history for the Overview page
        sm = state.result.summary
        hist = [h for h in st.session_state.get("history", []) if h["name"] != state.name]
        hist.insert(0, dict(name=state.name, kind=state.kind, verdict=sm["overall_prediction"],
                            p=sm["mean_prob_aggressive"], risk=sm["risk_index"], band=sm["risk_band"],
                            windows=sm["n_windows"], duration=sm["analysed_duration_s"],
                            out_of_range=sm.get("share_windows_outside_training_range")))
        st.session_state["history"] = hist[:8]


def history() -> list[dict]:
    return st.session_state.get("history", [])


# ------------------------------------------------------------------------------ derived trip views
@st.cache_data(show_spinner=False)
def _uah_route(trip_id: str) -> pd.DataFrame | None:
    row = uah_trips().set_index("trip_id").loc[trip_id]
    try:
        gps = data_loader.load_uah_gps(row.path)
        t0 = float(data_loader.load_uah_trip(row.path)[config.TIME_COL].iloc[0])
    except (OSError, ValueError, data_loader.DataFormatError):
        return None
    gps = gps.assign(t=gps[config.TIME_COL] - t0)          # same clock as the processed signals (start = 0)
    return gps if len(gps) > 2 else None


def trip_route(trip: TripState) -> pd.DataFrame | None:
    """GPS route for display (UAH trips only; uploads carry no position). Never a model input."""
    if trip.kind == "uah" and trip.recording_id:
        return _uah_route(trip.recording_id)
    return None


def detect_events(trip: TripState) -> pd.DataFrame:
    """Signal events for markers: threshold rules on the model's own motion signals, using the thresholds
    of the model's features (motion.FIRM_ACC, motion.TURN_RATE), plus windows outside the training range.
    These are descriptive markers, NOT model predictions."""
    sig, win = trip.result.signals, trip.result.windows
    rows = []
    t = sig.t.to_numpy()
    for col, thr, kind, use_abs in [("a_h", motion.FIRM_ACC, "Strong horizontal force", False),
                                    ("yaw_rate", motion.TURN_RATE, "Turn", True)]:
        x = sig[col].to_numpy()
        x = np.abs(x) if use_abs else x
        above = np.nan_to_num(x) > thr
        edges = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if (t[b - 1] - t[a]) >= (0.3 if kind != "Turn" else 1.5):
                k = a + int(np.argmax(x[a:b]))
                rows.append(dict(t=float(t[k]), kind=kind, value=float(sig[col].iloc[k]), t0=float(t[a]), t1=float(t[b - 1])))
    if "in_training_range" in win:
        for w in win[~win.in_training_range.astype(bool)].itertuples():
            rows.append(dict(t=float((w.t_start + w.t_end) / 2), kind="Outside training range",
                             value=float(w.n_features_out_of_range), t0=float(w.t_start), t1=float(w.t_end)))
    return pd.DataFrame(rows, columns=["t", "kind", "value", "t0", "t1"]).sort_values("t").reset_index(drop=True)


def gravity_axis(trip: TripState) -> dict | None:
    """Which phone axis carries gravity, and the mount tilt, from the raw accelerometer (single-file trips)."""
    if trip.raw is None or not trip.result.preprocessing_report.get("accel_includes_gravity"):
        return None
    g = trip.raw[config.ACC_COLS].median().to_numpy(float)
    n = np.linalg.norm(g)
    if not np.isfinite(n) or n < 1:
        return None
    u = g / n
    k = int(np.argmax(np.abs(u)))
    return dict(axis="xyz"[k], sign="+" if u[k] > 0 else "−", share=float(abs(u[k])),
                tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(u[k]))))), vector=u)


@st.cache_data(show_spinner=False)
def curves(window_s: float, features: str) -> dict:
    """ROC and PR curves of every algorithm from the saved leave-one-driver-out predictions."""
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
    p = config.V2_REPORTS_DIR / "test_predictions.parquet"
    if not p.exists():
        return {}
    d = pd.read_parquet(p)
    d = d[(d.window_s == window_s) & (d.features == features)]
    out = {"roc": {}, "pr": {}, "prevalence": float(d.groupby("model").label.mean().iloc[0]) if len(d) else None}
    for m, g in d.groupby("model"):
        fpr, tpr, _ = roc_curve(g.label, g.proba)
        pr, rc, _ = precision_recall_curve(g.label, g.proba)
        out["roc"][m] = (fpr, tpr, auc(fpr, tpr))
        out["pr"][m] = (rc, pr, average_precision_score(g.label, g.proba))
    return out


@st.cache_data(show_spinner=False)
def permutation_importance() -> pd.DataFrame | None:
    p = config.V2_REPORTS_DIR / "permutation_importance.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def field_inventory() -> pd.DataFrame | None:
    p = config.REPORTS_DIR / "dataset_inventory.csv"
    if not p.exists():
        return None
    inv = pd.read_csv(p)
    inv = inv[inv.present.astype(bool) & (inv.sensor == "Accelerometer")].copy()
    inv["label"] = inv.recording_id
    return inv


@st.cache_data(show_spinner=False)
def preview_signals() -> pd.DataFrame | None:
    """Processed motion signals of the first demo trip (CC BY 4.0) for the dataset preview."""
    label = next(iter(DEMO_TRIPS))
    try:
        return _analyse_demo(DEMO_TRIPS[label][0], "rad/s", "auto")[2].signals
    except Exception:          # noqa: BLE001  (preview only; the page shows an empty state)
        return None


# ------------------------------------------------------------------------------ UI pieces
def inject_css() -> None:
    theme.inject_css()


def require_trip(page: str) -> TripState | None:
    """Return the analysed trip, or show an empty state and return None."""
    trip = current_trip()
    if trip is None or trip.result is None:
        theme.empty_state("No trip analysed yet",
                          f"{page} needs an analysed trip. Open <b>Upload Trip</b> and pick a demo trip, a UAH-DriveSet "
                          "trip or your own recording.", icon="upload")
        return None
    return trip


KIND = {"uah": ("Labelled UAH-DriveSet trip", theme.AGGRESSIVE), "field": ("Unlabelled field data", theme.NORMAL),
        "upload": ("Your upload", theme.CYAN)}


def trip_badge(trip: TripState, on_analysis_page: bool = False) -> None:
    label, color = KIND[trip.kind]
    sm = trip.result.summary if trip.result is not None else {}
    meta = (f"{sm['analysed_duration_s']:.0f} s analysed · {sm['n_windows']} windows · {sm['model']} {sm['window_s']:g} s"
            if sm else "")
    st.markdown(f'<div class="sd-trip"><span class="sd-tag" style="color:{color};background:{color}1f;border:1px solid {color}55">'
                f'{theme.esc(label)}</span><span class="name">{theme.esc(trip.name)}</span><span class="meta">{meta}</span></div>',
                unsafe_allow_html=True)
    if trip.kind == "uah":
        theme.note("<b>In-sample.</b> The deployed model was trained on all 28 UAH trips, including this one. The genuine "
                   "result for this trip, from the model that never saw this driver, is shown "
                   + ("below." if on_analysis_page else "on the Trip Replay page."), theme.AGGRESSIVE, "⚠")
    elif trip.kind == "field":
        theme.note("<b>No labels exist</b> for this recording, so its predictions cannot be checked. Different phone, mount, "
                   "vehicle and country than the training data (domain shift).", theme.NORMAL, "ℹ")
    for n in sm.get("notes", []):
        if "outside the range seen in training" in n:
            theme.note(n, theme.ALERT, "⚑")
        else:
            st.caption("ℹ️ " + n)



def disclaimer() -> None:
    theme.footer("⚠ " + DISCLAIMER.replace("*", ""))


def preprocessing_details(trip: TripState) -> dict:
    rep = dict(trip.result.preprocessing_report) if trip.result else {}
    rep.pop("segments_detail", None)
    return rep


@st.cache_data(show_spinner=False)
def _unfiltered(raw: pd.DataFrame, gyro_unit: str, accel: str) -> pd.DataFrame:
    sig, _ = predict.process_trip(raw, gyro_unit=gyro_unit, accel=accel, lowpass=False)
    return sig


def unfiltered_signals(trip: TripState) -> pd.DataFrame | None:
    """Same processing as the model input but without the low-pass filter (single-file trips),
    for before/after plots."""
    if trip.raw is None:
        return None
    return _unfiltered(trip.raw, trip.options.get("gyro_unit", "rad/s"), trip.options.get("accel", "auto"))


def figure_path(name: str) -> Path | None:
    for d in (config.V2_FIGURES_DIR, config.FIGURES_DIR):
        p = d / name
        if p.exists():
            return p
    return None
