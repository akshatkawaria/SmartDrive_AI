"""Inference: the one code path used by the CLI, the tests and the Streamlit app.

    raw trip -> validation -> preprocessing (clean, 10 Hz grid, sync)
             -> signal processing (gravity estimate, low-pass, magnitudes, jerk)
             -> motion signals (horizontal / vertical acceleration, yaw rate; pipeline v2)
             -> windowing (bundle's window config) -> features (bundle's feature order)
             -> model.predict_proba -> window table -> trip summary + experimental risk index

Pipeline v2 bundles (``pipeline_version == 2``, trained on UAH-DriveSet) need a raw
accelerometer that still contains gravity: the gravity direction is what separates
horizontal driving forces from vertical road vibration. Linear-only uploads are refused
with an explanation rather than classified with unvalidated features.

CLI:
    python -m src.predict TRIP.csv [--gyro-unit rad/s|deg/s] [--accel auto|linear|raw] [--out windows.csv]
    python -m src.predict --sensor-record Accelerometer.csv Gyroscope.csv
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config, data_loader, feature_extraction, motion, preprocessing, risk, signal_processing, validation, windowing

REQUIRED_BUNDLE_KEYS = {"model", "feature_names", "feature_set", "window_config", "class_names", "algorithm"}


class ModelLoadError(RuntimeError):
    """The model file is missing, corrupted or incompatible."""


@dataclass
class TripResult:
    windows: pd.DataFrame                      # one row per window with prediction
    signals: pd.DataFrame                      # processed 10 Hz signals used for features
    features: pd.DataFrame
    summary: dict
    validation: validation.ValidationReport | None = None
    preprocessing_report: dict = field(default_factory=dict)


def load_bundle(path: str | Path = config.MODEL_BUNDLE_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Model file not found: {path}. Run `python -m src.train` first.")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # corrupted pickle, truncated file, wrong format
        raise ModelLoadError(f"Model file {path.name} could not be loaded ({type(exc).__name__}): "
                             "it may be corrupted. Re-run `python -m src.train`.") from exc
    if not isinstance(bundle, dict) or not REQUIRED_BUNDLE_KEYS.issubset(bundle):
        raise ModelLoadError(f"{path.name} is not a SmartDrive model bundle")
    if bundle.get("pipeline_version", 1) >= 2:
        expected = motion.FEATURE_GROUPS[bundle["feature_set"].removeprefix("motion_")]
    else:
        expected = feature_extraction.feature_names(bundle["feature_set"])
    if list(bundle["feature_names"]) != expected:
        raise ModelLoadError("Feature definition in the bundle does not match this code version")
    return bundle


def process_trip(df: pd.DataFrame, gyro_unit: str = "rad/s", accel: str = "auto",
                 lowpass: bool = True) -> tuple[pd.DataFrame, dict]:
    """Canonical single-table trip -> processed 10 Hz signals (+ preprocessing report)."""
    grid, rep = preprocessing.prepare_canonical(df, gyro_unit=gyro_unit)
    if grid.empty:
        raise validation.TripValidationError("No usable data remained after cleaning")
    return process_grid(grid, rep, accel, lowpass)


def process_grid(grid: pd.DataFrame, rep: dict, accel: str = "auto", lowpass: bool = True) -> tuple[pd.DataFrame, dict]:
    includes_gravity = preprocessing.accel_includes_gravity(grid) if accel == "auto" else accel == "raw"
    rep["accel_includes_gravity"] = bool(includes_gravity)
    cutoff = config.LOWPASS_CUTOFF_HZ if lowpass else None
    sig = signal_processing.process_frame(grid, accel_includes_gravity=includes_gravity, lowpass_cutoff_hz=cutoff)
    mot = motion.process_raw_frame(grid, accel_includes_gravity=includes_gravity, lowpass_cutoff_hz=cutoff)
    if len(mot) != len(sig) or not np.allclose(mot[config.TIME_COL], sig[config.TIME_COL]):
        raise RuntimeError("internal: motion and legacy signal frames are misaligned")
    for c in motion.MOTION_SIGNALS:
        sig[c] = mot[c].to_numpy()
    sig.attrs["vertical_known"] = bool(includes_gravity)
    return sig, rep


def predict_signals(sig: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    wc = bundle["window_config"]
    wcfg = windowing.WindowConfig(wc["window_s"], wc["overlap"], wc["fs"])
    win = windowing.make_windows(sig, wcfg, ["segment"])
    if win.empty:
        raise validation.TripValidationError(
            f"Trip has no gap-free stretch of at least {wcfg.window_s:g}s; nothing to classify")
    if bundle.get("pipeline_version", 1) >= 2:
        if not sig.attrs.get("vertical_known", True) or sig[["a_v", "yaw_rate"]].isna().all().any():
            raise validation.TripValidationError(
                "This trip's accelerometer has no gravity component (linear acceleration only), so the "
                "vertical direction cannot be measured. The model needs the raw accelerometer (including "
                "gravity) to separate driving forces from road vibration. Export the raw accelerometer, "
                "or choose 'raw' if auto-detection was wrong.")
        X = motion.extract_motion_features(sig, win, wcfg.fs, list(bundle["feature_names"]))
    else:
        X = feature_extraction.extract_features(sig, win, bundle["feature_set"])
    X = X[bundle["feature_names"]]                           # enforce training feature order
    proba = bundle["model"].predict_proba(X)[:, 1]
    win = win.copy()
    win["prob_aggressive"] = proba
    win["predicted_label"] = (proba >= 0.5).astype(int)
    win["predicted_class"] = win["predicted_label"].map(bundle["class_names"])
    win["confidence"] = np.where(proba >= 0.5, proba, 1 - proba)
    if bundle.get("training_feature_range"):
        n_out = motion.features_outside_range(X, bundle["training_feature_range"]).to_numpy()
        win["n_features_out_of_range"] = n_out
        win["in_training_range"] = n_out == 0
    return win, X


def summarise_trip(win: pd.DataFrame, sig: pd.DataFrame, bundle: dict) -> dict:
    """Trip summary.

    * ``overall_prediction`` (the validated output for pipeline v2): Aggressive if the MEAN
      window probability is >= 0.5. This is the trip-level rule evaluated leave-one-driver-out
      on UAH-DriveSet trips of 10-25 min; shorter trips carry a reliability note.
    * ``risk_index``: experimental, time-coverage share of predicted-aggressive time.
    """
    r = risk.risk_index(win)
    counts = win["predicted_class"].value_counts().reindex(list(bundle["class_names"].values()), fill_value=0)
    share = r["aggressive_s"] / r["covered_s"] if r["covered_s"] else float("nan")
    mean_p = float(win["prob_aggressive"].mean())
    v2 = bundle.get("pipeline_version", 1) >= 2
    decision = mean_p if v2 else share
    overall = bundle["class_names"][1] if decision >= 0.5 else bundle["class_names"][0]
    notes = []
    if v2 and r["covered_s"] < 300:
        notes.append("Trip-level accuracy was validated on 10-25 min trips; this trip is shorter than 5 min, "
                     "so the trip verdict rests on few windows.")
    out_share = None
    if "in_training_range" in win:
        out_share = float(1 - win["in_training_range"].mean())
        if out_share > 0.25:
            notes.append(f"{out_share:.0%} of the windows have feature values outside the range seen in training "
                         "(UAH-DriveSet, motorway and secondary roads). The model was not validated on such "
                         "driving; treat these predictions as unreliable.")
    return dict(
        overall_prediction=overall,
        overall_rule="mean window probability >= 0.5" if v2 else "aggressive time share >= 0.5",
        aggressive_time_share=round(float(share), 4),
        mean_prob_aggressive=round(mean_p, 4),
        n_windows=int(len(win)),
        window_counts={k: int(v) for k, v in counts.items()},
        trip_duration_s=round(float(sig[config.TIME_COL].max() - sig[config.TIME_COL].min()), 1),
        analysed_duration_s=r["covered_s"],
        risk_index=r["score"], risk_band=r["band"], naive_window_risk=r["naive_window_score"],
        model=bundle["algorithm"], model_version=bundle.get("model_version"),
        pipeline_version=bundle.get("pipeline_version", 1),
        window_s=bundle["window_config"]["window_s"], feature_set=bundle["feature_set"],
        share_windows_outside_training_range=None if out_share is None else round(out_share, 4),
        notes=notes,
    )


def predict_trip(df: pd.DataFrame, bundle: dict | None = None, gyro_unit: str = "rad/s",
                 accel: str = "auto", validate: bool = True) -> TripResult:
    """Full pipeline on a canonical trip frame (from ``data_loader.read_trip_csv``)."""
    bundle = bundle or load_bundle()
    vrep = validation.require_valid(df) if validate else None
    sig, prep = process_trip(df, gyro_unit=gyro_unit, accel=accel)
    win, X = predict_signals(sig, bundle)
    return TripResult(windows=win, signals=sig, features=X, summary=summarise_trip(win, sig, bundle),
                      validation=vrep, preprocessing_report=prep)


def predict_sensor_record(acc_src, gyr_src, bundle: dict | None = None, gyro_unit: str = "rad/s",
                          accel: str = "auto") -> TripResult:
    """Two 'Sensor Record' files (Accelerometer.csv + Gyroscope.csv)."""
    bundle = bundle or load_bundle()
    acc = data_loader.read_sensor_record_csv(acc_src)
    gyr = data_loader.read_sensor_record_csv(gyr_src)
    grid, rep = preprocessing.synchronize_streams(acc, gyr, gyro_unit=gyro_unit)
    if len(grid) < config.MIN_TRIP_DURATION_S * config.TARGET_HZ:
        raise validation.TripValidationError("Less than 10 s of synchronised, gap-free data")
    sig, rep = process_grid(grid, rep, accel)
    win, X = predict_signals(sig, bundle)
    return TripResult(windows=win, signals=sig, features=X, summary=summarise_trip(win, sig, bundle),
                      preprocessing_report=rep)


def explain_window(bundle: dict, X: pd.DataFrame, i: int, background: pd.DataFrame | None = None,
                   top_k: int = 3) -> list[tuple[str, float]]:
    """Top features pushing one window's prediction, as (feature, contribution) pairs.

    Linear model: coefficient x standardised value. Trees: SHAP TreeExplainer. Other models:
    a simple occlusion score (change in P(aggressive) when the feature is set to the
    training-set median). These describe the model, not physical causes."""
    model, row = bundle["model"], X.iloc[[i]]
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        z = model.named_steps["scale"].transform(row)[0]
        contrib = clf.coef_[0] * z
    elif hasattr(clf, "feature_importances_"):
        import shap
        sv = shap.TreeExplainer(clf).shap_values(row)
        sv = sv[1] if isinstance(sv, list) else sv
        contrib = np.asarray(sv).reshape(-1, X.shape[1])[0] if np.asarray(sv).ndim < 3 else np.asarray(sv)[0, :, 1]
    else:
        ref = (background if background is not None else X).median()
        base = model.predict_proba(row)[0, 1]
        contrib = np.empty(X.shape[1])
        for j, c in enumerate(X.columns):
            r2 = row.copy()
            r2[c] = ref[c]
            contrib[j] = base - model.predict_proba(r2)[0, 1]
    order = np.argsort(-np.abs(contrib))[:top_k]
    return [(X.columns[j], float(contrib[j])) for j in order]


def describe_feature(name: str) -> str:
    if name in motion.FEATURE_SPEC:
        return motion.FEATURE_SPEC[name][3]
    sig, stat = name.split("__")
    sig_txt = {"acc_mag": "acceleration magnitude", "gyro_mag": "angular velocity magnitude",
               "jerk_mag": "jerk magnitude", "acc": "acceleration", "gyro": "angular velocity"}.get(sig, sig)
    stat_txt = {"std": "variation", "var": "variance", "iqr": "spread", "range": "range", "rms": "RMS level",
                "energy": "energy", "max": "peak", "min": "minimum", "mean": "average", "median": "median",
                "skew": "asymmetry", "kurt": "spikiness", "sma": "signal magnitude area"}.get(stat, stat)
    return f"{sig_txt} {stat_txt}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SmartDrive AI trip analysis")
    ap.add_argument("trip", nargs="?", help="single CSV trip (SmartDrive or Nazirkar format)")
    ap.add_argument("--sensor-record", nargs=2, metavar=("ACC", "GYRO"), help="Sensor Record file pair")
    ap.add_argument("--gyro-unit", default="rad/s", choices=["rad/s", "deg/s"])
    ap.add_argument("--accel", default="auto", choices=["auto", "linear", "raw"])
    ap.add_argument("--model", default=str(config.MODEL_BUNDLE_PATH))
    ap.add_argument("--out", help="write window predictions to this CSV")
    a = ap.parse_args(argv)
    if not (a.sensor_record or a.trip):
        ap.error("give a trip CSV or --sensor-record ACC GYRO")
    bundle = load_bundle(a.model)
    try:
        if a.sensor_record:
            res = predict_sensor_record(*a.sensor_record, bundle=bundle, gyro_unit=a.gyro_unit, accel=a.accel)
        else:
            res = predict_trip(data_loader.read_trip_csv(a.trip), bundle, a.gyro_unit, a.accel)
    except validation.TripValidationError as e:
        raise SystemExit(f"Trip refused: {e}") from None
    print(json.dumps(res.summary, indent=2))
    if a.out:
        res.windows.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
