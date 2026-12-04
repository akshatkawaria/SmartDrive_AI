"""Window feature extraction. This is the single definition shared by training,
evaluation, the CLI and the Streamlit app.

For a window x_1..x_N of one signal:

=========  =========================================  =======================================
feature    formula                                    meaning
=========  =========================================  =======================================
mean       (1/N) sum x_i                              average level
median     middle value of sorted x                   robust level
std        sqrt(var)                                  variability
var        (1/N) sum (x_i - mean)^2                   variability (squared units)
min / max  smallest / largest x_i                     extremes (e.g. hardest braking)
range      max - min                                  peak-to-peak swing
rms        sqrt((1/N) sum x_i^2)                      overall intensity incl. offset
iqr        Q3 - Q1                                    robust spread
skew       E[(x-mean)^3] / std^3                      asymmetry (e.g. braking vs accelerating)
kurt       E[(x-mean)^4] / std^4 - 3                  peakedness / spikes (Fisher)
energy     (1/N) sum x_i^2                            mean power (= rms^2)
=========  =========================================  =======================================

Plus SMA = (1/N) sum (|x_i| + |y_i| + |z_i|) for the accelerometer and gyroscope.

Signals: linear acceleration axes ``ax ay az`` (m/s^2), angular velocity ``gx gy gz``
(rad/s), magnitudes ``acc_mag``, ``gyro_mag`` and ``jerk_mag`` (m/s^3).

Population statistics (divide by N) are used throughout. For a constant window, skew and
kurtosis are undefined; they are set to 0 (a constant signal has no asymmetry or tails).

Feature sets:
* ``all``: every feature above (110 columns).
* ``orientation_invariant``: only features of the three magnitude signals (36 columns),
  which do not depend on how the phone is rotated in the car.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

AXIS_SIGNALS = ["ax", "ay", "az", "gx", "gy", "gz"]
MAGNITUDE_SIGNALS = ["acc_mag", "gyro_mag", "jerk_mag"]
STATS = ["mean", "median", "std", "var", "min", "max", "range", "rms", "iqr", "skew", "kurt", "energy"]

SIGNAL_INFO = {
    "ax": ("Accelerometer", "m/s^2"), "ay": ("Accelerometer", "m/s^2"), "az": ("Accelerometer", "m/s^2"),
    "gx": ("Gyroscope", "rad/s"), "gy": ("Gyroscope", "rad/s"), "gz": ("Gyroscope", "rad/s"),
    "acc_mag": ("Accelerometer", "m/s^2"), "gyro_mag": ("Gyroscope", "rad/s"),
    "jerk_mag": ("Accelerometer (derivative)", "m/s^3"),
}


def feature_names(feature_set: str = "all") -> list[str]:
    """Deterministic, ordered feature list. The order is stored in the model bundle and
    checked at inference time."""
    if feature_set == "all":
        signals = AXIS_SIGNALS + MAGNITUDE_SIGNALS
        names = [f"{s}__{st}" for s in signals for st in STATS]
        return names + ["acc__sma", "gyro__sma"]
    if feature_set == "orientation_invariant":
        return [f"{s}__{st}" for s in MAGNITUDE_SIGNALS for st in STATS]
    raise ValueError(f"unknown feature set {feature_set!r}")


def _stats(w: np.ndarray) -> dict[str, np.ndarray]:
    """w: (n_windows, N). Returns each statistic as an (n_windows,) array."""
    mean = w.mean(axis=1)
    centred = w - mean[:, None]
    var = (centred ** 2).mean(axis=1)
    std = np.sqrt(var)
    q1, med, q3 = np.percentile(w, [25, 50, 75], axis=1)
    mn, mx = w.min(axis=1), w.max(axis=1)
    energy = (w ** 2).mean(axis=1)
    safe = std > 1e-12
    denom = np.where(safe, std, 1.0)
    skew = np.where(safe, (centred ** 3).mean(axis=1) / denom ** 3, 0.0)
    kurt = np.where(safe, (centred ** 4).mean(axis=1) / denom ** 4 - 3.0, 0.0)
    return dict(mean=mean, median=med, std=std, var=var, min=mn, max=mx, range=mx - mn,
                rms=np.sqrt(energy), iqr=q3 - q1, skew=skew, kurt=kurt, energy=energy)


def extract_features(signals: pd.DataFrame, windows: pd.DataFrame, feature_set: str = "all") -> pd.DataFrame:
    """Compute features for every window.

    ``signals``: output of ``signal_processing.process_frame`` (same row order used to build
    ``windows``). ``windows``: output of ``windowing.make_windows``; all windows must have
    the same length. Returns a frame with columns ``feature_names(feature_set)`` in order.
    """
    names = feature_names(feature_set)
    if windows is None or len(windows) == 0:
        return pd.DataFrame(columns=names, dtype=float)
    sizes = (windows["row_end"] - windows["row_start"]).unique()
    if len(sizes) != 1:
        raise ValueError("all windows must have the same length")
    size = int(sizes[0])
    idx = windows["row_start"].to_numpy()[:, None] + np.arange(size)[None, :]

    needed = MAGNITUDE_SIGNALS + (AXIS_SIGNALS if feature_set == "all" else [])
    missing = [c for c in needed if c not in signals.columns]
    if missing:
        raise ValueError(f"signals frame lacks columns {missing}; run process_frame first")

    feats: dict[str, np.ndarray] = {}
    for sig in needed:
        w = signals[sig].to_numpy(float)[idx]
        if not np.isfinite(w).all():
            raise ValueError(f"non-finite values in signal {sig!r}")
        for st, val in _stats(w).items():
            feats[f"{sig}__{st}"] = val
    if feature_set == "all":
        acc = np.abs(signals[config.ACC_COLS].to_numpy(float))[idx].sum(axis=2)
        gyr = np.abs(signals[config.GYRO_COLS].to_numpy(float))[idx].sum(axis=2)
        feats["acc__sma"] = acc.mean(axis=1)
        feats["gyro__sma"] = gyr.mean(axis=1)
    out = pd.DataFrame(feats, index=windows.index)[names]
    return out


def feature_documentation() -> pd.DataFrame:
    """Feature table for the report: name, formula, sensor, interpretation, reason."""
    formula = {
        "mean": "(1/N)·Σ{s}", "median": "median({s})", "std": "√var({s})", "var": "(1/N)·Σ({s}−μ)²",
        "min": "min({s})", "max": "max({s})", "range": "max({s})−min({s})", "rms": "√((1/N)·Σ{s}²)",
        "iqr": "Q3({s})−Q1({s})", "skew": "E[({s}−μ)³]/σ³", "kurt": "E[({s}−μ)⁴]/σ⁴ − 3", "energy": "(1/N)·Σ{s}²",
    }
    meaning = {
        "mean": "average level", "median": "robust average", "std": "variability",
        "var": "variability (squared units)", "min": "most negative excursion",
        "max": "largest excursion", "range": "peak-to-peak swing", "rms": "overall intensity",
        "iqr": "robust spread", "skew": "asymmetry of the distribution",
        "kurt": "spikiness / heavy tails", "energy": "mean signal power",
    }
    reason = {
        "acc": "Harsh acceleration/braking/cornering changes linear acceleration level and variability",
        "gyro": "Sharp turns and lane changes raise angular velocity",
        "jerk": "Abrupt manoeuvres produce rapid changes in acceleration",
    }
    rows = []
    for name in feature_names("all"):
        sig, st = name.split("__")
        if st == "sma":
            src = "Accelerometer" if sig == "acc" else "Gyroscope"
            rows.append(dict(feature=name, formula="(1/N)·Σ(|x|+|y|+|z|)", sensor=src,
                             unit="m/s^2" if sig == "acc" else "rad/s",
                             interpretation="overall motion intensity across axes",
                             reason=reason["acc" if sig == "acc" else "gyro"],
                             orientation_invariant=False))
            continue
        sensor, unit = SIGNAL_INFO[sig]
        kind = "jerk" if sig == "jerk_mag" else ("gyro" if sensor == "Gyroscope" else "acc")
        rows.append(dict(feature=name, formula=formula[st].format(s=sig),
                         sensor=sensor, unit=("" if st in ("skew", "kurt") else unit + ("²" if st in ("var", "energy") else "")),
                         interpretation=f"{meaning[st]} of {sig}", reason=reason[kind],
                         orientation_invariant=sig in MAGNITUDE_SIGNALS))
    return pd.DataFrame(rows)
