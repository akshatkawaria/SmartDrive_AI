"""Vehicle-motion signals and window features (pipeline v2).

Why this module exists
----------------------
The first model used statistics of ``|a|``, ``|ω|`` and ``|jerk|``. Those magnitudes mix
*driving manoeuvres* (braking, accelerating, cornering: horizontal forces) with *road
vibration* (mostly vertical) and engine vibration, all of which grow with speed. That is
one reason the first model mostly learned "moving vs stopped".

Pipeline v2 splits the motion physically, using the gravity direction ĝ measured by the
phone itself, so the features do not depend on how the phone is mounted:

* ``a_h``  = |a_lin − (a_lin·ĝ)ĝ|  horizontal (in-road-plane) acceleration, m/s²:
  braking, acceleration and cornering forces;
* ``a_v``  = a_lin·ĝ                vertical acceleration, m/s²: road roughness, bumps;
* ``jerk_h`` = |d a_h_vec / dt|     rate of change of horizontal acceleration, m/s³:
  abruptness of a manoeuvre;
* ``yaw_rate`` = ω·ĝ                rotation about the vertical axis, rad/s: turning;
* ``w_mag`` = |ω|                   total rotation rate, rad/s.

These are invariant to any rotation of the phone (a rigid mount is assumed within a trip;
the gravity estimate tracks slow changes). Heading (longitudinal vs lateral) is NOT
identifiable without extra information, so braking and cornering are not separated.

GPS speed is never an input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .signal_processing import butter_lowpass

MOTION_SIGNALS = ["a_h", "a_v", "jerk_h", "yaw_rate", "w_mag"]

# A-priori thresholds (fixed before any experiment; not tuned): 2 m/s² ≈ 0.2 g is a firm
# manoeuvre, 3 m/s² ≈ 0.3 g is in the range commonly used as "harsh" in telematics.
FIRM_ACC = 2.0
HARSH_ACC = 3.0
TURN_RATE = 0.15        # rad/s ≈ 8.6 °/s: a clear turn
PEAK_MIN_SEP_S = 1.0


def derive_motion_signals(lin_acc: np.ndarray, gravity: np.ndarray, gyro: np.ndarray,
                          fs: float = config.TARGET_HZ,
                          lowpass_cutoff_hz: float | None = config.LOWPASS_CUTOFF_HZ) -> pd.DataFrame:
    """Per-sample motion signals for ONE gap-free segment.

    ``lin_acc`` (n×3, m/s², gravity removed), ``gravity`` (n×3, any scale: only its
    direction is used) and ``gyro`` (n×3, rad/s, NaN if unavailable) share one frame.
    """
    lin = np.asarray(lin_acc, float)
    gyr = np.asarray(gyro, float)
    if lowpass_cutoff_hz is not None:
        lin = butter_lowpass(lin, lowpass_cutoff_hz, fs)
        if np.isfinite(gyr).all():
            gyr = butter_lowpass(gyr, lowpass_cutoff_hz, fs)
    g = np.asarray(gravity, float)
    norm = np.linalg.norm(g, axis=1, keepdims=True)
    gh = g / np.where(norm > 0, norm, np.nan)
    a_v = np.sum(lin * gh, axis=1)
    a_hvec = lin - a_v[:, None] * gh
    j = np.diff(a_hvec, axis=0, prepend=a_hvec[:1]) * fs
    j[0] = j[1] if len(j) > 1 else 0.0
    return pd.DataFrame({
        "a_h": np.linalg.norm(a_hvec, axis=1),
        "a_v": a_v,
        "jerk_h": np.linalg.norm(j, axis=1),
        "yaw_rate": np.sum(gyr * gh, axis=1),
        "w_mag": np.linalg.norm(gyr, axis=1),
    })


def process_raw_frame(df: pd.DataFrame, fs: float = config.TARGET_HZ, accel_includes_gravity: bool = True,
                      lowpass_cutoff_hz: float | None = config.LOWPASS_CUTOFF_HZ) -> pd.DataFrame:
    """Canonical uniform frame (``ax..gz`` + ``segment``) -> frame with motion signals.

    Raw accelerometer: gravity = ``MOTION_GRAVITY_CUTOFF_HZ`` (0.05 Hz) low-pass, linear = raw − gravity.
    A rigid mount is assumed: gravity's direction in the phone frame then changes only slowly
    (road grade, car pitch), while manoeuvres (1-10 s) stay in the linear part. The faster 0.3 Hz
    estimate of pipeline v1 removed about a third of the horizontal acceleration amplitude (see notebook 04).
    Linear-only accelerometer: the vertical direction cannot be measured; ``a_h`` then
    falls back to |a| (vertical included) and ``a_v``/``yaw_rate`` are NaN; the frame is
    flagged with ``attrs['vertical_known'] = False``.
    """
    from .signal_processing import remove_gravity
    if "segment" not in df.columns:
        df = df.assign(segment=0)
    parts = []
    for _, seg in df.groupby("segment", sort=False):
        seg = seg.copy()
        acc = seg[config.ACC_COLS].to_numpy(float)
        gyr = seg[config.GYRO_COLS].to_numpy(float)
        if accel_includes_gravity:
            lin, grav = remove_gravity(acc, fs, config.MOTION_GRAVITY_CUTOFF_HZ)
            m = derive_motion_signals(lin, grav, gyr, fs, lowpass_cutoff_hz)
        else:
            lin = butter_lowpass(acc, lowpass_cutoff_hz, fs) if lowpass_cutoff_hz else acc
            gyf = butter_lowpass(gyr, lowpass_cutoff_hz, fs) if lowpass_cutoff_hz else gyr
            jj = np.diff(lin, axis=0, prepend=lin[:1]) * fs
            m = pd.DataFrame({"a_h": np.linalg.norm(lin, axis=1), "a_v": np.nan,
                              "jerk_h": np.linalg.norm(jj, axis=1), "yaw_rate": np.nan,
                              "w_mag": np.linalg.norm(gyf, axis=1)})
        for c in MOTION_SIGNALS:
            seg[c] = m[c].to_numpy()
        parts.append(seg)
    out = pd.concat(parts).reset_index(drop=True) if parts else df.assign(**{c: np.nan for c in MOTION_SIGNALS})
    out.attrs["vertical_known"] = bool(accel_includes_gravity)
    return out


# --------------------------------------------------------------------------- window features
FEATURE_SPEC = {
    # name: (signal, statistic, unit, description)
    "a_h__mean": ("a_h", "mean", "m/s²", "mean horizontal acceleration"),
    "a_h__std": ("a_h", "std", "m/s²", "variability of horizontal acceleration"),
    "a_h__p95": ("a_h", "p95", "m/s²", "95th percentile horizontal acceleration (strong manoeuvres)"),
    "a_h__max": ("a_h", "max", "m/s²", "peak horizontal acceleration"),
    "a_h__frac_firm": ("a_h", "frac>2", "fraction", f"share of time with |a_h| > {FIRM_ACC} m/s²"),
    "a_h__frac_harsh": ("a_h", "frac>3", "fraction", f"share of time with |a_h| > {HARSH_ACC} m/s²"),
    "a_h__peaks_per_min": ("a_h", "peaks", "1/min", f"distinct peaks of a_h above {FIRM_ACC} m/s² per minute"),
    "jerk_h__rms": ("jerk_h", "rms", "m/s³", "RMS horizontal jerk (abruptness)"),
    "jerk_h__p95": ("jerk_h", "p95", "m/s³", "95th percentile horizontal jerk"),
    "a_v__std": ("a_v", "std", "m/s²", "vertical vibration (road roughness)"),
    "a_v__p95abs": ("a_v", "p95abs", "m/s²", "95th percentile |vertical acceleration|"),
    "yaw_rate__meanabs": ("yaw_rate", "meanabs", "rad/s", "mean |yaw rate| (turning)"),
    "yaw_rate__std": ("yaw_rate", "std", "rad/s", "variability of yaw rate"),
    "yaw_rate__p95abs": ("yaw_rate", "p95abs", "rad/s", "95th percentile |yaw rate| (sharp turns)"),
    "yaw_rate__frac_turn": ("yaw_rate", "frac>turn", "fraction", f"share of time with |yaw rate| > {TURN_RATE} rad/s"),
    "w_mag__mean": ("w_mag", "mean", "rad/s", "mean total rotation rate"),
    "w_mag__p95": ("w_mag", "p95", "rad/s", "95th percentile total rotation rate"),
}
FEATURE_GROUPS = {
    "acc": [f for f, s in FEATURE_SPEC.items() if s[0] in ("a_h", "jerk_h", "a_v")],
    "rot": [f for f, s in FEATURE_SPEC.items() if s[0] in ("yaw_rate", "w_mag")],
}
FEATURE_GROUPS["fusion"] = FEATURE_GROUPS["acc"] + FEATURE_GROUPS["rot"]
# horizontal-only acceleration set (no vertical vibration): used to test the road-roughness confound
FEATURE_GROUPS["fusion_no_vertical"] = [f for f in FEATURE_GROUPS["fusion"] if not f.startswith("a_v")]


def _peaks_per_min(x: np.ndarray, fs: float) -> float:
    from scipy.signal import find_peaks
    if not np.isfinite(x).all():
        return np.nan
    p, _ = find_peaks(x, height=FIRM_ACC, distance=max(1, int(PEAK_MIN_SEP_S * fs)))
    return len(p) / (len(x) / fs / 60.0)


def _stat(x: np.ndarray, stat: str, fs: float) -> float:
    if stat == "peaks":
        return _peaks_per_min(x, fs)
    if not np.isfinite(x).all():
        return np.nan
    if stat == "mean":
        return float(x.mean())
    if stat == "std":
        return float(x.std(ddof=1)) if len(x) > 1 else 0.0
    if stat == "p95":
        return float(np.percentile(x, 95))
    if stat == "max":
        return float(x.max())
    if stat == "rms":
        return float(np.sqrt(np.mean(x ** 2)))
    if stat == "p95abs":
        return float(np.percentile(np.abs(x), 95))
    if stat == "meanabs":
        return float(np.mean(np.abs(x)))
    if stat == "frac>2":
        return float(np.mean(x > FIRM_ACC))
    if stat == "frac>3":
        return float(np.mean(x > HARSH_ACC))
    if stat == "frac>turn":
        return float(np.mean(np.abs(x) > TURN_RATE))
    raise ValueError(stat)


def extract_motion_features(sig: pd.DataFrame, windows: pd.DataFrame, fs: float = config.TARGET_HZ,
                            features: list[str] | None = None) -> pd.DataFrame:
    """One row per window (``row_start``/``row_end`` index ``sig``)."""
    features = features or list(FEATURE_SPEC)
    arrays = {s: sig[s].to_numpy(float) for s in MOTION_SIGNALS}
    rows = []
    for r0, r1 in zip(windows["row_start"].to_numpy(), windows["row_end"].to_numpy()):
        rows.append({f: _stat(arrays[FEATURE_SPEC[f][0]][r0:r1], FEATURE_SPEC[f][1], fs) for f in features})
    return pd.DataFrame(rows, columns=features)


def feature_documentation() -> pd.DataFrame:
    return pd.DataFrame([dict(feature=f, signal=s, statistic=st, unit=u, description=d,
                              group="rotation" if s in ("yaw_rate", "w_mag") else "acceleration")
                         for f, (s, st, u, d) in FEATURE_SPEC.items()])


def training_range(X: pd.DataFrame) -> dict:
    """Per-feature [min, max] of the training windows, stored in the model bundle."""
    return {c: [float(X[c].min()), float(X[c].max())] for c in X.columns}


def features_outside_range(X: pd.DataFrame, rng: dict) -> pd.Series:
    """Number of features of each window that lie outside the training [min, max].

    An RBF-SVM extrapolates poorly: far from every training window its decision value tends to
    the intercept, so the probability becomes almost constant (observed on Ferreira, see
    reports/methodology.md §Cross-dataset). Such windows are flagged, never silently trusted."""
    out = np.zeros(len(X), dtype=int)
    for c, (lo, hi) in rng.items():
        if c in X.columns:
            v = X[c].to_numpy(float)
            out += ((v < lo) | (v > hi)).astype(int)
    return pd.Series(out, index=X.index, name="n_features_out_of_range")
