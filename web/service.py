"""Analysis service behind the website: loads the model and the saved reports, analyses trips.

All analysis goes through ``src.predict`` (the training pipeline): the website never re-implements
preprocessing, features or the model, so website and CLI results are identical (tests/test_web.py).
Everything returned by the ``*_payload`` functions is plain JSON (NaN becomes null).
"""
from __future__ import annotations

import json
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data_loader, motion, predict, risk, validation

DEMO_TRIPS = {
    "Field session Driver-1 (Wawage 2022, unlabelled)": ("wawage_driver-1.csv", "field", None),
    "Field session Driver-4 (Wawage 2022, unlabelled)": ("wawage_driver-4.csv", "field", None),
    "Field session Driver-6 (Wawage 2022, unlabelled)": ("wawage_driver-6.csv", "field", None),
}
HERO_TRIP = "wawage_driver-6.csv"

DISCLAIMER = (
    "SmartDrive AI is an academic prototype. Its classifier was trained on UAH-DriveSet: 6 drivers who were "
    "instructed to drive normally or aggressively (28 trips, Spain, one iPhone app). Window and trip "
    "predictions were validated on unseen drivers; the risk index is experimental. Nothing here is a safety "
    "certification, and it does not predict accidents."
)

KIND = {"uah": "Labelled UAH-DriveSet trip", "field": "Unlabelled field data", "upload": "Your upload"}

# Verified dataset facts (notebook 01, reports/dataset_documentation.md): trips and minutes per behaviour.
UAH_FACTS = [("Normal", 17, 221.9), ("Aggressive", 11, 134.1), ("Drowsy, excluded", 12, 168.0)]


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
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


# ------------------------------------------------------------------------------ JSON helpers
def clean(x):
    """Recursively convert numpy / pandas values to JSON-safe Python (NaN and inf become None)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return None if not math.isfinite(f) else f
    if isinstance(x, pd.DataFrame):
        return clean(x.to_dict(orient="records"))
    return x


def _r(x, nd=4):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _num(d: dict, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# ------------------------------------------------------------------------------ cached resources
_bundle_lock = threading.Lock()
_bundle: dict | None = None


def get_bundle() -> dict:
    global _bundle
    with _bundle_lock:
        if _bundle is None:
            _bundle = predict.load_bundle()
        return _bundle


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _csv(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


@lru_cache(maxsize=1)
def model_card() -> dict:
    return _json(config.MODEL_CARD_PATH)


@lru_cache(maxsize=1)
def results_table() -> pd.DataFrame | None:
    return _csv(config.V2_REPORTS_DIR / "model_results.csv")


@lru_cache(maxsize=1)
def analysis_results() -> dict:
    return _json(config.V2_REPORTS_DIR / "analysis_results.json")


@lru_cache(maxsize=1)
def legacy_results() -> dict:
    return {n.split(".")[0]: _json(config.LEGACY_REPORTS_DIR / n)
            for n in ("analysis_results.json", "nazirkar_audit.json", "nazirkar_recheck.json")}


@lru_cache(maxsize=1)
def event_results() -> dict:
    """Separate 7-class driving-event experiment (Zenodo Driving Events Dataset); never the deployed model."""
    return _json(config.EVENTS_REPORTS_DIR / "results.json")


@lru_cache(maxsize=1)
def heldout_predictions() -> pd.DataFrame | None:
    """Leave-one-driver-out predictions of the selected configuration: each window was scored by a model
    that never saw its driver."""
    p = config.V2_REPORTS_DIR / "selected_predictions.parquet"
    return pd.read_parquet(p) if p.exists() else None


@lru_cache(maxsize=1)
def trip_level_table() -> pd.DataFrame | None:
    return _csv(config.V2_REPORTS_DIR / "trip_level_predictions.csv")


@lru_cache(maxsize=1)
def feature_reference() -> pd.DataFrame | None:
    return _csv(config.V2_REPORTS_DIR / "training_feature_reference.csv")


@lru_cache(maxsize=1)
def permutation_importance() -> pd.DataFrame | None:
    return _csv(config.V2_REPORTS_DIR / "permutation_importance.csv")


@lru_cache(maxsize=1)
def uah_trips() -> pd.DataFrame:
    """UAH-DriveSet trips available locally (licensed copy downloaded by the user; never shipped)."""
    try:
        t = data_loader.list_uah_trips()
    except (FileNotFoundError, data_loader.DataFormatError):
        return pd.DataFrame()
    return t[t.behaviour.isin(["NORMAL", "AGGRESSIVE"])].reset_index(drop=True) if len(t) else t


# ------------------------------------------------------------------------------ trip analysis
@lru_cache(maxsize=8)
def _analyse_demo(fname: str, gyro_unit: str, accel: str):
    df = data_loader.read_trip_csv(config.DEMO_DIR / fname)
    rep = validation.validate_trip(df)
    res = predict.predict_trip(df, get_bundle(), gyro_unit=gyro_unit, accel=accel, validate=False)
    return df, rep, res


def analyse_demo(label: str, gyro_unit: str = "rad/s", accel: str = "auto") -> TripState:
    fname, kind, rid = DEMO_TRIPS[label]
    df, rep, res = _analyse_demo(fname, gyro_unit, accel)
    return TripState(name=label, kind=kind, raw=df, result=res, report=rep, recording_id=rid,
                     options=dict(gyro_unit=gyro_unit, accel=accel))


@lru_cache(maxsize=8)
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
    return _run(state, lambda b: predict.predict_sensor_record(acc_buf, gyr_buf, b, gyro_unit=gyro_unit, accel=accel))


def _run(state: TripState, fn) -> TripState:
    try:
        state.result = fn(get_bundle())
    except (validation.TripValidationError, data_loader.DataFormatError, ValueError) as exc:
        state.error = str(exc)
    return state


# ------------------------------------------------------------------------------ trip store (in memory)
class TripStore:
    """The last few analysed trips, so follow-up requests (window explanations) can find them."""

    def __init__(self, size: int = 32):
        self.size, self._d, self._lock = size, OrderedDict(), threading.Lock()

    def put(self, state: TripState) -> None:
        with self._lock:
            self._d[state.id] = state
            self._d.move_to_end(state.id)
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def get(self, trip_id: str) -> TripState | None:
        with self._lock:
            return self._d.get(trip_id)


STORE = TripStore()


# ------------------------------------------------------------------------------ derived trip views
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
    """Signal events for markers: threshold rules on the model's own motion signals (motion.FIRM_ACC,
    motion.TURN_RATE), plus windows outside the training range. Descriptive markers, NOT model predictions."""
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


def episodes(win: pd.DataFrame, all_states: bool = False) -> pd.DataFrame:
    """Contiguous runs of the coverage timeline: Aggressive (mean P >= 0.5), Normal, or Not analysed."""
    tl = risk.coverage_timeline(win)
    if len(tl) == 0:
        return pd.DataFrame(columns=["state", "t0", "t1", "mean_p", "peak_p", "duration_s"])
    dt = 1 / config.TARGET_HZ
    state = np.where(tl.n_windows == 0, "Not analysed", np.where(tl.aggressive, "Aggressive", "Normal"))
    change = np.r_[True, state[1:] != state[:-1]]
    gid = np.cumsum(change)
    out = (pd.DataFrame({"g": gid, "t": tl.t, "state": state, "p": tl.prob_aggressive})
           .groupby("g").agg(state=("state", "first"), t0=("t", "min"), t1=("t", "max"), mean_p=("p", "mean"),
                             peak_p=("p", "max")))
    out["t1"] = out.t1 + dt
    out["duration_s"] = out.t1 - out.t0
    out = out.reset_index(drop=True)
    return out if all_states else out[out.state == "Aggressive"].reset_index(drop=True)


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
    return dict(axis="xyz"[k], sign="+" if u[k] > 0 else "-", tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(u[k]))))))


def heldout_for(trip: TripState) -> dict | None:
    """Genuine leave-one-driver-out result for a UAH trip (scored by the model that never saw its driver)."""
    if trip.kind != "uah":
        return None
    ho = heldout_predictions()
    h = ho[ho.trip_id == trip.recording_id] if ho is not None else pd.DataFrame()
    if not len(h):
        return None
    truth = config.CLASS_NAMES[int(h.label.iloc[0])]
    pm = float(h.proba.mean())
    return dict(truth=truth, verdict=config.CLASS_NAMES[int(pm >= 0.5)], mean_p=pm, driver=str(h.driver.iloc[0]),
                windows=int(len(h)), windows_correct=float((h.pred == h.label).mean()))


def _downsample(df: pd.DataFrame, n: int = 1500) -> pd.DataFrame:
    step = max(1, int(math.ceil(len(df) / n)))
    return df.iloc[::step]


def trip_payload(trip: TripState) -> dict:
    """Everything the trip screen draws, as JSON."""
    out = dict(id=trip.id, name=trip.name, kind=trip.kind, kind_label=KIND[trip.kind], recording_id=trip.recording_id,
               error=trip.error, report=None, result=None)
    if trip.report is not None:
        out["report"] = dict(ok=trip.report.ok, stats=trip.report.stats, errors=trip.report.errors,
                             warnings=trip.report.warnings)
    res = trip.result
    if res is None:
        return clean(out)
    win, sig = res.windows, res.signals
    events = detect_events(trip)
    sig_cols = [c for c in ["t", "a_h", "a_v", "jerk_h", "yaw_rate", "ax", "ay", "az", "gx", "gy", "gz"] if c in sig]
    ref = feature_reference()
    feats = []
    if ref is not None:
        for f in ["a_h__p95", "a_h__std", "jerk_h__p95", "a_v__std", "yaw_rate__p95abs", "w_mag__mean"]:
            if f not in res.features:
                continue
            r = ref[ref.feature == f].set_index("class")
            feats.append(dict(feature=f, description=predict.describe_feature(f), trip_median=_r(res.features[f].median()),
                              trip_p5=_r(res.features[f].quantile(0.05)), trip_p95=_r(res.features[f].quantile(0.95)),
                              training={c: dict(p5=_r(r.loc[c, "p5"]), p50=_r(r.loc[c, "p50"]), p95=_r(r.loc[c, "p95"]))
                                        for c in r.index}))
    route = trip_route(trip)
    win_cols = ["t_start", "t_end", "predicted_class", "prob_aggressive", "confidence"]
    win_cols += [c for c in ("in_training_range", "n_features_out_of_range") if c in win]
    prep = dict(res.preprocessing_report)
    prep.pop("segments_detail", None)
    out["result"] = dict(
        summary=res.summary,
        windows=win[win_cols],
        signals=_downsample(sig[sig_cols]),
        events=events,
        episodes=episodes(win, all_states=True),
        heldout=heldout_for(trip),
        gravity=gravity_axis(trip),
        grid=dict(hz=config.TARGET_HZ, points=len(sig), segments=int(sig["segment"].nunique()),
                  duration_s=float(sig.t.max() - sig.t.min()) if len(sig) else 0.0,
                  gravity_cutoff_hz=config.MOTION_GRAVITY_CUTOFF_HZ, lowpass_hz=config.LOWPASS_CUTOFF_HZ),
        features_vs_training=feats,
        route=None if route is None else _downsample(route[[c for c in ("t", "lat", "lon", "speed_kmh") if c in route]], 800),
        preprocessing=prep,
        thresholds=dict(firm_acc=motion.FIRM_ACC, turn_rate=motion.TURN_RATE),
        risk_bands=[dict(upper=hi, name=n) for hi, n in config.RISK_BANDS],
    )
    return clean(out)


def explain_payload(trip: TripState, i: int) -> dict:
    win = trip.result.windows
    if not 0 <= i < len(win):
        raise IndexError(i)
    contrib = predict.explain_window(get_bundle(), trip.result.features, i, top_k=6)
    row = win.iloc[i]
    return clean(dict(index=i, t_start=row.t_start, t_end=row.t_end, predicted_class=row.predicted_class,
                      prob_aggressive=row.prob_aggressive, confidence=row.confidence,
                      contributions=[dict(feature=f, description=predict.describe_feature(f), value=v) for f, v in contrib]))


# ------------------------------------------------------------------------------ site-wide payloads
def meta_payload() -> dict:
    b = get_bundle()
    uah = uah_trips()
    return clean(dict(
        model=dict(algorithm=b["algorithm"], model_version=b.get("model_version"), pipeline_version=b.get("pipeline_version"),
                   window_s=b["window_config"]["window_s"]),
        demo_trips=list(DEMO_TRIPS),
        uah_trips=uah.trip_id.tolist() if len(uah) else [],
        disclaimer=DISCLAIMER,
    ))


def landing_payload() -> dict:
    """Held-out headline figures and the real demo trip the landing page is built around."""
    a = analysis_results()
    tp, tl, b = a.get("test_pooled", {}), a.get("trip_level", {}), a.get("baselines", {})
    per_driver = _num(a, "per_group", "driver", default={}) or {}
    f1s = [v.get("macro_f1") for v in per_driver.values() if isinstance(v, dict)]
    label = next(k for k, v in DEMO_TRIPS.items() if v[0] == HERO_TRIP)
    trip = analyse_demo(label)
    res = trip.result
    sig = res.signals
    return clean(dict(
        headline=dict(macro_f1=_num(tp, "macro_f1"), roc_auc=_num(tp, "roc_auc"),
                      recall_aggressive=_num(tp, "recall_aggressive"), precision_aggressive=_num(tp, "precision_aggressive"),
                      driver_min=min(f1s) if f1s else None, driver_max=max(f1s) if f1s else None, n_drivers=len(f1s),
                      trips_correct=(_num(tl, "tp", default=0) or 0) + (_num(tl, "tn", default=0) or 0),
                      trips_total=(_num(tl, "support_normal", default=0) or 0) + (_num(tl, "support_aggressive", default=0) or 0),
                      trip_macro_f1=_num(tl, "macro_f1")),
        comparison=[
            dict(name="Selected model: RBF-SVM, 60 s windows", macro_f1=_num(tp, "macro_f1"), kind="model"),
            dict(name="At equal speeds (speed-matched subsets)", macro_f1=_num(a, "speed_matched", "macro_f1"), kind="check"),
            dict(name="Rule: horizontal acceleration p95 above a threshold", macro_f1=_num(b, "rule_a_h_p95", "macro_f1"), kind="baseline"),
            dict(name="GPS speed only (never a model input)", macro_f1=_num(b, "gps_speed_only", "macro_f1"), kind="baseline"),
            dict(name="Majority class", macro_f1=_num(b, "majority_class", "macro_f1"), kind="baseline"),
        ],
        demo=dict(name=label, summary=res.summary, windows=res.windows[["t_start", "t_end", "prob_aggressive", "predicted_class"]
                                                                       + (["in_training_range"] if "in_training_range" in res.windows else [])],
                  signal=_downsample(sig[["t", "a_h"]], 900)),
        disclaimer=DISCLAIMER,
    ))


@lru_cache(maxsize=1)
def hero_cloud() -> dict:
    """The landing page's point cloud: a spectrogram terrain of a real demo trip (Wawage Driver-6, CC BY 4.0).
    x = time, z = frequency, y = vibration energy of the acceleration magnitude. Each point carries the
    model's mean P(aggressive) at its time, so the page can mark what the model found."""
    from scipy.signal import spectrogram
    df = data_loader.read_trip_csv(config.DEMO_DIR / HERO_TRIP)
    t = df[config.TIME_COL].to_numpy(float)
    fs = float(1 / np.median(np.diff(t)))
    mag = np.linalg.norm(df[config.ACC_COLS].to_numpy(float), axis=1)
    mag = mag - pd.Series(mag).rolling(int(fs * 4), center=True, min_periods=1).mean().to_numpy()
    nper = int(round(fs * 2))
    f, ts, S = spectrogram(mag, fs=fs, nperseg=nper, noverlap=nper - max(1, int(round(fs * 0.25))))
    keep = f <= 10
    f, S = f[keep], S[keep]
    E = np.log10(S + 1e-6)
    lo, hi = np.percentile(E, 2), np.percentile(E, 99.5)
    E = np.clip((E - lo) / (hi - lo), 0, 1)
    label = next(k for k, v in DEMO_TRIPS.items() if v[0] == HERO_TRIP)
    win = analyse_demo(label).result.windows
    tl = risk.coverage_timeline(win)
    p_at = np.interp(ts + t[0], tl.t, tl.prob_aggressive) if len(tl) else np.zeros_like(ts)
    covered = (ts + t[0] >= win.t_start.min()) & (ts + t[0] <= win.t_end.max()) if len(win) else np.zeros_like(ts, bool)
    pts = []
    for j in range(len(ts)):
        for i in range(len(f)):
            pts.append((round(float(ts[j] / ts[-1]), 4), round(float(f[i] / f[-1]), 4), round(float(E[i, j]), 3),
                        round(float(p_at[j]) if covered[j] else -1.0, 3)))
    return dict(source=f"{label}: Wawage, P. & Deshpande, Y. (2022), doi:10.17632/9vr83n7z5j.2, CC BY 4.0",
                duration_s=float(t[-1] - t[0]), max_hz=float(f[-1]), points=pts,
                windows=clean(win[["t_start", "t_end", "prob_aggressive"]].assign(
                    t_start=(win.t_start - t[0]) / (t[-1] - t[0]), t_end=(win.t_end - t[0]) / (t[-1] - t[0]))))


def evaluation_payload() -> dict:
    res, a = results_table(), analysis_results()
    if res is None or not a:
        return dict(available=False)
    sel, tp, b = a["selection"], a["test_pooled"], a["baselines"]
    tbl = res[res.window_s == sel["window_s"]]
    sel_rows = res[res.model == sel["model"]].sort_values("window_s")
    imp = permutation_importance()
    ev = event_results()
    event = None
    if ev:
        m, pt, cx = ev["main"]["pooled"], ev["permutation_test"], ev.get("cross_dataset_ferreira", {})
        event = dict(macro_f1=m["macro_f1"], balanced_accuracy=m["balanced_accuracy"], null_max=pt["null_max"],
                     p_value=pt["p_value"], majority=_num(ev, "majority_baseline", "macro_f1"),
                     ferreira_transfer=_num(cx, "zenodo_to_ferreira", "test", "macro_f1"),
                     trip_mixed=_num(ev, "trip_mixed_stratified_5fold", "pooled", "macro_f1"),
                     per_class=[dict(cls=k, **v) for k, v in m.get("per_class", {}).items()],
                     folds=[{k: f.get(k) for k in ("held_out", "n_test", "selected", "macro_f1", "balanced_accuracy")}
                            for f in ev["main"].get("folds", [])],
                     decision=cx.get("decision"))
    card = model_card()
    return clean(dict(
        available=True,
        selection=sel,
        pooled=tp,
        models=[dict(model=r.model, val_macro_f1=r.val_macro_f1, test_macro_f1=r.test_macro_f1, accuracy=r.test_accuracy,
                     balanced_accuracy=r.test_balanced_accuracy, roc_auc=r.test_roc_auc,
                     precision_aggressive=r.test_precision_aggressive, recall_aggressive=r.test_recall_aggressive,
                     recall_normal=r.test_recall_normal, driver_min=r.test_macro_f1_driver_min,
                     tn=r.test_tn, fp=r.test_fp, fn=r.test_fn, tp=r.test_tp) for r in tbl.itertuples()],
        window_effect=[dict(window_s=r.window_s, macro_f1=r.test_macro_f1) for r in sel_rows.itertuples()],
        validity=[
            dict(name="Selected model", macro_f1=tp["macro_f1"], kind="model"),
            dict(name="Speed-matched subsets", macro_f1=_num(a, "speed_matched", "macro_f1"), kind="check"),
            dict(name="Moving above 20 km/h only", macro_f1=_num(a, "moving_only", "macro_f1"), kind="check"),
            dict(name="Trip level (28 trips)", macro_f1=_num(a, "trip_level", "macro_f1"), kind="check"),
            dict(name="Rule: a_h 95th percentile", macro_f1=_num(b, "rule_a_h_p95", "macro_f1"), kind="baseline"),
            dict(name="GPS speed only (reference)", macro_f1=_num(b, "gps_speed_only", "macro_f1"), kind="baseline"),
            dict(name="Majority class", macro_f1=_num(b, "majority_class", "macro_f1"), kind="baseline"),
            dict(name="Leaky random split (wrong)", macro_f1=_num(a, "leaky_random_split", "macro_f1"), kind="wrong"),
        ],
        speed_matched=a.get("speed_matched", {}),
        moving_only=dict(macro_f1=_num(a, "moving_only", "macro_f1"), n=_num(a, "moving_only", "n")),
        leaky=_num(a, "leaky_random_split", "macro_f1"),
        per_driver=[dict(driver=k, **v) for k, v in _num(a, "per_group", "driver", default={}).items()],
        ablation=[dict(group=k, n_features=v.get("n_features"), macro_f1=v.get("macro_f1"), roc_auc=v.get("roc_auc"))
                  for k, v in a.get("ablation", {}).items()],
        importance=None if imp is None else [dict(feature=r.feature, description=predict.describe_feature(r.feature),
                                                  mean=r.mean, std=r.std) for r in imp.sort_values("mean", ascending=False).head(10).itertuples()],
        event_experiment=event,
        model_card={k: v for k, v in card.items() if k != "feature_names"},
    ))


def data_payload() -> dict:
    a, ev, leg = analysis_results(), event_results(), legacy_results()
    fx = a.get("ferreira_within_dataset", {})
    tl = trip_level_table()
    au, la, rc = leg.get("nazirkar_audit", {}), leg.get("analysis_results", {}), leg.get("nazirkar_recheck", {})
    tp = a.get("test_pooled", {})
    return clean(dict(
        datasets=[
            dict(name="UAH-DriveSet", cite="Romera, Bergasa & Arroyo (2016), IEEE ITSC, 387-392", role="Training and leave-one-driver-out test",
                 facts=[["6", "drivers"], ["28", "trips used"], ["10 Hz", "iPhone app"]], licence="Non-commercial research and teaching; not redistributed"),
            dict(name="Ferreira 2017", cite="Ferreira Junior et al. (2017), PLoS ONE 12(4): e0174959", role="Event study and cross-dataset test",
                 facts=[[str(int(_num(fx, "n_events", default=69) or 69)), "manoeuvres"], ["2", "drivers"], ["~51 Hz", "Android"]],
                 licence="No licence file: analysed locally, not redistributed"),
            dict(name="Wawage 2022", cite=f"Wawage & Deshpande (2022), Mendeley Data, doi:{config.FIELD_DATASET['doi']}", role="Unlabelled demo trips",
                 facts=[["0", "labels"], ["3", "demo trips"], ["25 Hz", "after resampling"]], licence="CC BY 4.0 (derived demos in data/demo)"),
            dict(name="Zenodo driving events 2022", cite="Escotta & Beccaro (2022), Zenodo, doi:10.5281/zenodo.6570972", role="Separate 7-class event experiment",
                 facts=[["169", "events"], ["7", "classes"], ["3", "trips, 1 driver"]], licence="CC BY 4.0; not compatible with Ferreira (tested)"),
            dict(name="Nazirkar 2021", cite=f"Nazirkar (2021), Mendeley Data, doi:{config.LABELLED_DATASET['doi']}", role="v1 only, retired after audit",
                 facts=[["1", "driver"], ["2", "trips"], ["72 %", "of Normal time stationary"]], licence="CC BY 4.0; labels encode moving vs stopped"),
        ],
        uah_classes=[dict(name=n, trips=t, minutes=m) for n, t, m in UAH_FACTS],
        windows_used=dict(normal=_num(tp, "support_normal"), aggressive=_num(tp, "support_aggressive")),
        trips=None if tl is None else tl.assign(label=tl.label.map(config.CLASS_NAMES)).round(3),
        quality=[dict(check=c, value=v, ok=ok) for c, v, ok in [
            ("UAH: gravity on phone x axis", "40 / 40 trips", True), ("UAH: z axis longitudinal vs GPS", "median r 0.33, all above 0", True),
            ("UAH: yaw rate vs GPS course", "median r -0.79", True), ("UAH: duplicates or frozen values", "none", True),
            ("Wawage: exact repeated rows", "63-97 %", False), ("Wawage: values freeze after", "1-3 min", False),
            ("Wawage: behaviour labels", "none", False)]],
        ferreira=dict(within_macro_f1=_num(fx, "macro_f1"), within_auc=_num(fx, "roc_auc"),
                      cross_macro_f1=_num(a, "ferreira_cross_dataset", "all_events", "macro_f1")),
        zenodo=None if not ev else dict(md5_ok=all(ev["dataset"]["md5_verified"].values()), n_files=len(ev["dataset"]["md5_verified"]),
                                        plausibility=ev.get("label_plausibility")),
        nazirkar=dict(normal_stationary=_num(au, "per_label", "Normal", "time_share_stationary"),
                      v1_macro_f1=_num(la, "proper_leave_one_trip_out", "macro_f1"),
                      speed_only=_num(la, "speed_only_baseline", "macro_f1"), moving_only=_num(la, "moving_only", "macro_f1"),
                      recheck=rc.get("conclusion")),
    ))
