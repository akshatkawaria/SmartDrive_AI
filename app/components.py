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

from src import config, data_loader, predict, validation

DEMO_TRIPS = {
    "Labelled trip 17:14 (Nazirkar 2021, used for training)": ("nazirkar_trip_1714.csv", "labelled", "trip_1714"),
    "Labelled trip 18:45 (Nazirkar 2021, used for training)": ("nazirkar_trip_1845.csv", "labelled", "trip_1845"),
    "Field session Driver-1 (Wawage 2022, unlabelled)": ("wawage_driver-1.csv", "field", None),
    "Field session Driver-4 (Wawage 2022, unlabelled)": ("wawage_driver-4.csv", "field", None),
    "Field session Driver-6 (Wawage 2022, unlabelled)": ("wawage_driver-6.csv", "field", None),
}

DISCLAIMER = (
    "SmartDrive AI is an academic prototype. Its classifier was trained on **two trips by one driver**, "
    "and its labels are strongly associated with whether the car was moving. Predictions and the risk index "
    "describe the model's output only. They are **not** a validated safety assessment and **do not predict accidents**."
)


@dataclass
class TripState:
    name: str
    kind: str                                   # labelled | field | upload
    raw: pd.DataFrame | None = None             # canonical, before cleaning (single-file trips)
    result: predict.TripResult | None = None
    report: validation.ValidationReport | None = None
    recording_id: str | None = None             # labelled demo trips only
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
    p = config.REPORTS_DIR / "model_results.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def analysis_results() -> dict:
    p = config.REPORTS_DIR / "analysis_results.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def heldout_predictions() -> pd.DataFrame | None:
    """Leave-one-trip-out test predictions of the selected configuration (never seen in training)."""
    p = config.REPORTS_DIR / "test_predictions.parquet"
    sel = analysis_results().get("selection")
    if not p.exists() or not sel:
        return None
    d = pd.read_parquet(p)
    return d[(d.window_s == sel["window_s"]) & (d.feature_set == sel["feature_set"]) & (d.model == sel["model"])]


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
def training_reference() -> pd.DataFrame | None:
    """Processed 10 Hz signals of the labelled demo trips, tagged with their ground-truth class.
    Used to compare an uploaded trip's distributions with the training data."""
    s = segments()
    if s is None:
        return None
    frames = []
    for fname, kind, rid in DEMO_TRIPS.values():
        if kind != "labelled":
            continue
        sig, _ = predict.process_trip(data_loader.read_trip_csv(config.DEMO_DIR / fname))
        seg = s[s.recording_id == rid]
        idx = np.searchsorted(seg.t_start.to_numpy(), sig.t.to_numpy(), side="right") - 1
        sig = sig.assign(**{"class": seg["class"].to_numpy()[np.clip(idx, 0, len(seg) - 1)]})
        frames.append(sig[["t", "acc_mag", "gyro_mag", "jerk_mag", "class"]])
    return pd.concat(frames, ignore_index=True)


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


# ------------------------------------------------------------------------------ UI pieces
CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.sd-hero {background: linear-gradient(120deg,#13233D 0%,#0F2A3F 60%,#123A35 100%); border:1px solid #22365A;
          border-radius:14px; padding:26px 30px; margin-bottom:18px;}
.sd-hero h1 {margin:0; font-size:2.1rem;} .sd-hero p {color:#B9C6DA; margin:.4rem 0 0 0; font-size:1.05rem;}
.sd-card {background:#13233D; border:1px solid #22365A; border-radius:12px; padding:14px 18px; height:100%;}
.sd-card .lbl {color:#8EA0BD; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em;}
.sd-card .val {font-size:1.7rem; font-weight:700; margin-top:2px;}
.sd-card .sub {color:#8EA0BD; font-size:.85rem;}
.sd-pill {display:inline-block; padding:2px 10px; border-radius:99px; font-size:.8rem; font-weight:600;}
.sd-step {background:#13233D; border:1px solid #22365A; border-radius:10px; padding:10px 12px; text-align:center;
          font-size:.85rem;}
.sd-step b {color:#3DDC97;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", color: str | None = None) -> None:
    style = f' style="color:{color}"' if color else ""
    st.markdown(f'<div class="sd-card"><div class="lbl">{label}</div><div class="val"{style}>{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="sd-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def disclaimer() -> None:
    st.caption("⚠️ " + DISCLAIMER)


def require_trip() -> TripState | None:
    """Return the analysed trip, or show guidance and return None."""
    trip = current_trip()
    if trip is None or trip.result is None:
        st.info("No trip analysed yet. Open **Upload Trip** and choose a demo trip or upload your own CSV.")
        return None
    return trip


def trip_badge(trip: TripState, on_analysis_page: bool = False) -> None:
    kind = {"labelled": ("Labelled training trip", "#F5A524"), "field": ("Unlabelled field data", "#5AA9FF"),
            "upload": ("Your upload", "#3DDC97")}[trip.kind]
    st.markdown(f'<span class="sd-pill" style="background:{kind[1]}22;color:{kind[1]};border:1px solid {kind[1]}">'
                f'{kind[0]}</span> &nbsp; <b>{trip.name}</b>', unsafe_allow_html=True)
    if trip.kind == "labelled":
        st.warning("This trip was part of the training data, so the deployed model's predictions on it are "
                   "**in-sample** and optimistic. Its genuine held-out (leave-one-trip-out) performance is shown "
                   + ("below." if on_analysis_page else "on the Driving Behaviour Analysis page."), icon="⚠️")
    elif trip.kind == "field":
        st.info("No behaviour labels exist for this recording, so its predictions cannot be checked. It comes "
                "from a different phone, mount and vehicle than the training data (domain shift).", icon="ℹ️")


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
    p = config.FIGURES_DIR / name
    return p if p.exists() else None
