"""Signal processing on uniformly sampled, synchronised frames.

Pipeline for each contiguous ``segment`` (filters never run across a gap):

1. **Gravity removal** (raw accelerometers only). Gravity is the slowly varying part of
   the accelerometer signal, so it is estimated with a zero-phase low-pass Butterworth
   filter (``GRAVITY_CUTOFF_HZ``) and subtracted: ``a_lin = a - g_est``. This approximates
   Android's ``TYPE_LINEAR_ACCELERATION``, which is what the labelled training data contains.
2. **Noise low-pass** (``LOWPASS_CUTOFF_HZ``, zero-phase ``filtfilt``) on linear acceleration
   and angular velocity. The cutoff is chosen from the spectra in notebook 04.
3. **Derived signals**:
   ``acc_mag = sqrt(ax^2+ay^2+az^2)``, ``gyro_mag = sqrt(gx^2+gy^2+gz^2)`` and
   jerk ``j(t) = (a(t) - a(t-dt)) / dt`` per axis, with ``jerk_mag = |j|``.

The magnitudes do not change when the phone is rotated, which reduces (but does not remove)
sensitivity to how the phone was mounted: gravity removal and filtering still depend on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from . import config

DERIVED_COLS = ["acc_mag", "gyro_mag", "jx", "jy", "jz", "jerk_mag"]


def butter_lowpass(x: np.ndarray, cutoff_hz: float, fs: float, order: int = config.FILTER_ORDER) -> np.ndarray:
    """Zero-phase Butterworth low-pass along axis 0. Signals too short for ``filtfilt``'s
    padding are returned unchanged (this is reported by ``process_frame``)."""
    x = np.asarray(x, dtype=float)
    nyq = fs / 2.0
    if not 0 < cutoff_hz < nyq:
        raise ValueError(f"cutoff {cutoff_hz} Hz must be between 0 and Nyquist {nyq} Hz")
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    padlen = 3 * max(len(a), len(b))
    if x.shape[0] <= padlen:
        return x.copy()
    return filtfilt(b, a, x, axis=0)


def remove_gravity(acc: np.ndarray, fs: float, cutoff_hz: float = config.GRAVITY_CUTOFF_HZ) -> tuple[np.ndarray, np.ndarray]:
    """Return (linear_acceleration, gravity_estimate)."""
    gravity = butter_lowpass(acc, cutoff_hz, fs, order=2)
    return acc - gravity, gravity


def jerk(acc: np.ndarray, fs: float) -> np.ndarray:
    """Backward difference (a[t] - a[t-1]) * fs; the first sample repeats the second."""
    acc = np.asarray(acc, dtype=float)
    if len(acc) < 2:
        return np.zeros_like(acc)
    j = np.diff(acc, axis=0) * fs
    return np.vstack([j[:1], j])


def process_frame(df: pd.DataFrame, fs: float = config.TARGET_HZ, accel_includes_gravity: bool = False,
                  lowpass_cutoff_hz: float | None = config.LOWPASS_CUTOFF_HZ) -> pd.DataFrame:
    """Apply gravity removal, filtering and derived signals segment by segment.

    ``df`` must come from ``preprocessing`` (uniform grid, ``segment`` column).
    Set ``lowpass_cutoff_hz=None`` to skip noise filtering (e.g. to show raw vs filtered).
    """
    if "segment" not in df.columns:
        df = df.assign(segment=0)
    parts = []
    for _, seg in df.groupby("segment", sort=False):
        seg = seg.copy()
        acc = seg[config.ACC_COLS].to_numpy(float)
        gyr = seg[config.GYRO_COLS].to_numpy(float)
        if accel_includes_gravity:
            acc, _ = remove_gravity(acc, fs)
        if lowpass_cutoff_hz is not None:
            acc = butter_lowpass(acc, lowpass_cutoff_hz, fs)
            gyr = butter_lowpass(gyr, lowpass_cutoff_hz, fs)
        seg[config.ACC_COLS] = acc
        seg[config.GYRO_COLS] = gyr
        j = jerk(acc, fs)
        seg["acc_mag"] = np.linalg.norm(acc, axis=1)
        seg["gyro_mag"] = np.linalg.norm(gyr, axis=1)
        seg[["jx", "jy", "jz"]] = j
        seg["jerk_mag"] = np.linalg.norm(j, axis=1)
        parts.append(seg)
    if not parts:
        return df.assign(**{c: np.nan for c in DERIVED_COLS}).iloc[0:0]
    return pd.concat(parts).reset_index(drop=True)


def power_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density (used in notebook 04 to choose the cutoff)."""
    from scipy.signal import welch
    x = np.asarray(x, dtype=float)
    x = x - np.nanmean(x)
    nper = min(256, len(x))
    return welch(x, fs=fs, nperseg=nper)
