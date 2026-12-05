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
    for name in ("analysis_results.json", "nazirkar_audit.json"):
        p = config.LEGACY_REPORTS_DIR / name
        out[name.split(".")[0]] = json.loads(p.read_text()) if p.exists() else {}
    return out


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
    kind = {"uah": ("Labelled UAH-DriveSet trip", "#e76624"), "field": ("Unlabelled field data", "#338ced"),
            "upload": ("Your upload", "#00a888")}[trip.kind]
    st.markdown(f'<span class="sd-pill" style="background:{kind[1]}22;color:{kind[1]};border:1px solid {kind[1]}">'
                f'{kind[0]}</span> &nbsp; <b>{trip.name}</b>', unsafe_allow_html=True)
    if trip.kind == "uah":
        st.warning("The deployed model was trained on all 28 UAH trips, including this one, so its predictions here "
                   "are **in-sample**. The genuine result for this trip, from the model that never saw this driver, "
                   "is shown " + ("below." if on_analysis_page else "on the Driving Behaviour Analysis page."), icon="⚠️")
    elif trip.kind == "field":
        st.info("No behaviour labels exist for this recording, so its predictions cannot be checked. It comes "
                "from a different phone, mount, vehicle and country than the training data (domain shift).", icon="ℹ️")
    notes = trip.result.summary.get("notes", []) if trip.result is not None else []
    for n in notes:
        if "outside the range seen in training" in n:
            st.warning(n, icon="🚧")
        else:
            st.caption("ℹ️ " + n)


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
