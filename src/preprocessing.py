"""Cleaning, time-base repair, resampling and accelerometer/gyroscope synchronisation.

Design decisions (justified in reports/methodology.md and notebook 02):

* **Exact repeated rows** (same counter value *and* same X/Y/Z as the previous row) are
  logging artefacts of the Sensor Record app, not observations: they are removed.
* **Frozen stretches**: identical X/Y/Z values held for longer than ``MAX_FROZEN_S`` while
  the clock advances are logger stalls (a real MEMS sensor always shows noise). The
  repeated copies are removed so that the stretch becomes a gap. Only the first sample,
  the last genuine reading, is kept.
* Rows sharing a timestamp but with different values are **averaged**.
* A counter that **resets** marks recordings appended into one file; these become
  separate ``session`` values and are never merged.
* Streams are put on a **uniform grid** (``config.TARGET_HZ``) by *bin averaging*:
  every grid point takes the mean of the raw samples within +-half a grid step. This is
  an anti-aliasing (boxcar) decimation that tolerates irregular sampling. Empty bins are
  linearly interpolated only when the gap is at most ``MAX_INTERP_GAP_S``; longer gaps
  stay missing and split the recording into separate ``segment`` values. Nothing is
  zero-filled.
* Accelerometer and gyroscope are synchronised **by time on that shared grid**, never by
  row index. Only grid points where both sensors are valid are kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


@dataclass
class CleaningReport:
    rows_in: int = 0
    non_numeric_rows: int = 0
    exact_repeats_removed: int = 0
    duplicate_timestamps_averaged: int = 0
    frozen_rows_removed: int = 0
    frozen_seconds: float = 0.0
    sessions: int = 1
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# --------------------------------------------------------------------------- unit helpers
def gyro_to_rad_s(values: np.ndarray | pd.DataFrame, unit: str):
    """Convert gyroscope readings to rad/s. ``unit`` is 'rad/s' or 'deg/s'."""
    unit = unit.lower().replace(" ", "")
    if unit in ("rad/s", "rads", "radians"):
        return values
    if unit in ("deg/s", "°/s", "dps", "degrees"):
        return values * (np.pi / 180.0)
    raise ValueError(f"Unknown gyroscope unit {unit!r}; use 'rad/s' or 'deg/s'")


def accel_includes_gravity(df: pd.DataFrame) -> bool:
    """True if the accelerometer looks like a raw sensor including gravity
    (median |a| close to 9.81 m/s^2) rather than linear acceleration (median ~0-2)."""
    mag = np.sqrt((df[config.ACC_COLS].astype(float) ** 2).sum(axis=1))
    med = float(np.nanmedian(mag)) if len(mag) else 0.0
    lo, hi = config.GRAVITY_MAGNITUDE_RANGE
    return lo <= med <= hi


# --------------------------------------------------------------------------- cleaning
def frozen_mask(t: np.ndarray, values: np.ndarray, max_frozen_s: float = config.MAX_FROZEN_S) -> np.ndarray:
    """True for rows that repeat the previous row's values inside a run of identical
    values lasting longer than ``max_frozen_s`` (the first row of the run is kept)."""
    t = np.asarray(t, dtype=float)
    v = np.asarray(values, dtype=float)
    n = len(t)
    if n < 2:
        return np.zeros(n, dtype=bool)
    same = np.r_[False, (v[1:] == v[:-1]).all(axis=1)]
    run_id = np.cumsum(~same)                       # each run starts at a value change
    starts = np.flatnonzero(~same)
    ends = np.r_[starts[1:], n] - 1
    dur = t[ends] - t[starts]
    long_run = dur > max_frozen_s
    return same & long_run[run_id - 1]


def clean_sensor_stream(raw: pd.DataFrame, value_cols=("x", "y", "z")) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean one raw sensor stream with columns ``t``, value columns and optional ``session``."""
    rep = CleaningReport(rows_in=len(raw))
    df = raw.copy()
    if "session" not in df.columns:
        df["session"] = 0
    value_cols = list(value_cols)

    bad = df[["t", *value_cols]].isna().any(axis=1)
    rep.non_numeric_rows = int(bad.sum())
    df = df[~bad]

    key = ["session", "t", *value_cols]
    repeat = df[key].eq(df[key].shift()).all(axis=1)
    rep.exact_repeats_removed = int(repeat.sum())
    df = df[~repeat]
    # non-consecutive exact duplicates too
    dup = df.duplicated(subset=key)
    rep.exact_repeats_removed += int(dup.sum())
    df = df[~dup]

    df = df.sort_values(["session", "t"], kind="stable")
    frozen = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby("session").indices.items():
        sub = df.iloc[idx]
        frozen[idx] = frozen_mask(sub["t"].to_numpy(), sub[value_cols].to_numpy())
    rep.frozen_rows_removed = int(frozen.sum())
    if frozen.any():
        tt = df["t"].to_numpy()
        rep.frozen_seconds = round(float(np.sum(np.diff(tt, prepend=tt[0])[frozen])), 1)
    df = df[~frozen]

    n_before = len(df)
    df = (df.groupby(["session", "t"], as_index=False, sort=True)[value_cols].mean())
    rep.duplicate_timestamps_averaged = n_before - len(df)
    rep.sessions = int(df["session"].nunique())
    if rep.sessions > 1:
        rep.notes.append(f"{rep.sessions} sessions found (counter resets); kept separate")
    return df.reset_index(drop=True), rep


# --------------------------------------------------------------------------- resampling
def resample_to_grid(t: np.ndarray, values: np.ndarray, fs: float = config.TARGET_HZ,
                     max_gap_s: float = config.MAX_INTERP_GAP_S,
                     t_start: float | None = None, t_end: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Bin-average irregular samples onto a uniform grid ``k / fs``.

    Returns (grid_t, grid_values); grid points inside gaps longer than ``max_gap_s``
    are NaN.
    """
    t = np.asarray(t, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if len(t) == 0:
        return np.empty(0), np.empty((0, values.shape[1]))
    t_start = t.min() if t_start is None else t_start
    t_end = t.max() if t_end is None else t_end
    k0, k1 = int(np.ceil(t_start * fs - 1e-9)), int(np.floor(t_end * fs + 1e-9))
    if k1 < k0:
        return np.empty(0), np.empty((0, values.shape[1]))
    bins = np.rint(t * fs).astype(np.int64)
    keep = (bins >= k0) & (bins <= k1)
    frame = pd.DataFrame(values[keep]).groupby(bins[keep]).mean()
    grid_k = np.arange(k0, k1 + 1)
    frame = frame.reindex(grid_k)
    limit = int(np.floor(max_gap_s * fs))      # max number of consecutive empty bins to fill
    missing = frame.isna().all(axis=1)
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("size")
    long_gap = (missing & (run_len > limit)).to_numpy()
    if limit > 0 and missing.any():
        frame = frame.interpolate(method="index", limit_area="inside")
    arr = frame.to_numpy(dtype=float, copy=True)
    arr[long_gap] = np.nan                     # gaps longer than max_gap_s stay missing
    return grid_k / fs, arr


def _segments_from_valid(valid: np.ndarray, min_len: int) -> np.ndarray:
    """Contiguous runs of True -> segment ids (0,1,...); invalid or too-short runs -> -1."""
    seg = np.full(len(valid), -1, dtype=int)
    run_id = np.cumsum(np.r_[True, valid[1:] != valid[:-1]]) if len(valid) else np.array([], int)
    next_id = 0
    for r in np.unique(run_id):
        idx = np.flatnonzero(run_id == r)
        if valid[idx[0]] and len(idx) >= min_len:
            seg[idx] = next_id
            next_id += 1
    return seg


def _finalise(grid_t: np.ndarray, data: dict[str, np.ndarray], fs: float) -> pd.DataFrame:
    df = pd.DataFrame({config.TIME_COL: grid_t, **data})
    valid = df[config.SENSOR_COLS].notna().all(axis=1).to_numpy()
    df["segment"] = _segments_from_valid(valid, int(round(config.MIN_SEGMENT_S * fs)))
    return df[df["segment"] >= 0].reset_index(drop=True)


def _best_session_pair(acc: pd.DataFrame, gyr: pd.DataFrame) -> tuple[int, int, float]:
    best = (0, 0, -np.inf)
    for sa, ga in acc.groupby("session"):
        for sg, gg in gyr.groupby("session"):
            ov = min(ga.t.max(), gg.t.max()) - max(ga.t.min(), gg.t.min())
            if ov > best[2]:
                best = (sa, sg, ov)
    return best


def synchronize_streams(acc_raw: pd.DataFrame, gyr_raw: pd.DataFrame, fs: float = config.TARGET_HZ,
                        gyro_unit: str = "rad/s") -> tuple[pd.DataFrame, dict]:
    """Clean two separate sensor streams and align them on a common time grid.

    Assumes both files' millisecond counters start at the same instant (the Sensor
    Record app starts all sensors together; checked by cross-correlation in notebook 02).
    """
    acc, rep_a = clean_sensor_stream(acc_raw)
    gyr, rep_g = clean_sensor_stream(gyr_raw)
    if acc.empty or gyr.empty:
        raise ValueError("A sensor stream is empty after cleaning")
    sa, sg, overlap = _best_session_pair(acc, gyr)
    if overlap <= 0:
        raise ValueError("Accelerometer and gyroscope recordings do not overlap in time")
    acc, gyr = acc[acc.session == sa], gyr[gyr.session == sg]
    t0, t1 = max(acc.t.min(), gyr.t.min()), min(acc.t.max(), gyr.t.max())
    grid_t, a = resample_to_grid(acc.t, acc[["x", "y", "z"]], fs, t_start=t0, t_end=t1)
    _, g = resample_to_grid(gyr.t, gyr[["x", "y", "z"]], fs, t_start=t0, t_end=t1)
    g = gyro_to_rad_s(g, gyro_unit)
    data = {c: a[:, i] for i, c in enumerate(config.ACC_COLS)}
    data.update({c: g[:, i] for i, c in enumerate(config.GYRO_COLS)})
    out = _finalise(grid_t - t0, data, fs)
    report = dict(accelerometer=rep_a.as_dict(), gyroscope=rep_g.as_dict(),
                  sessions_used=dict(accelerometer=int(sa), gyroscope=int(sg)),
                  overlap_s=round(float(t1 - t0), 2), grid_points=len(grid_t),
                  valid_points=len(out), valid_fraction=round(len(out) / max(len(grid_t), 1), 4),
                  segments=int(out["segment"].nunique()) if len(out) else 0)
    return out, report


def prepare_canonical(df: pd.DataFrame, fs: float = config.TARGET_HZ, gyro_unit: str = "rad/s",
                      extra_numeric: tuple[str, ...] = (), extra_categorical: tuple[str, ...] = ()) -> tuple[pd.DataFrame, dict]:
    """Clean and resample a single-table recording (both sensors share timestamps).

    ``extra_numeric`` columns (e.g. speed) are bin-averaged; ``extra_categorical`` columns
    (e.g. label, segment_uid) take the first value in each bin and are never interpolated.
    """
    cols = [config.TIME_COL, *config.SENSOR_COLS]
    work = df.copy()
    rep = CleaningReport(rows_in=len(work))
    bad = work[cols].isna().any(axis=1)
    rep.non_numeric_rows = int(bad.sum())
    work = work[~bad]
    key = cols
    repeat = work[key].eq(work[key].shift()).all(axis=1)
    rep.exact_repeats_removed = int(repeat.sum())
    work = work[~repeat].sort_values(config.TIME_COL, kind="stable")
    frozen = frozen_mask(work[config.TIME_COL].to_numpy(), work[config.SENSOR_COLS].to_numpy())
    rep.frozen_rows_removed = int(frozen.sum())
    if frozen.any():
        tt = work[config.TIME_COL].to_numpy()
        rep.frozen_seconds = round(float(np.sum(np.diff(tt, prepend=tt[0])[frozen])), 1)
    work = work[~frozen]
    if work.empty:
        raise ValueError("No valid sensor rows after cleaning")

    t = work[config.TIME_COL].to_numpy(float)
    t0 = t.min()
    numeric = [*config.SENSOR_COLS, *extra_numeric]
    grid_t, vals = resample_to_grid(t - t0, work[numeric].to_numpy(float), fs)
    data = {c: vals[:, i] for i, c in enumerate(numeric)}
    data["gx"], data["gy"], data["gz"] = (gyro_to_rad_s(data[c], gyro_unit) for c in config.GYRO_COLS)
    if extra_categorical:
        bins = np.rint((t - t0) * fs).astype(np.int64)
        firsts = work.assign(_bin=bins).groupby("_bin")[list(extra_categorical)].first()
        firsts = firsts.reindex(np.rint(grid_t * fs).astype(np.int64))
        firsts = firsts.ffill(limit=int(config.MAX_INTERP_GAP_S * fs))
        for c in extra_categorical:
            data[c] = firsts[c].to_numpy()
    out = _finalise(grid_t, data, fs)
    if extra_categorical:
        out = out.dropna(subset=list(extra_categorical)).reset_index(drop=True)
    report = dict(cleaning=rep.as_dict(), grid_points=len(grid_t), valid_points=len(out),
                  valid_fraction=round(len(out) / max(len(grid_t), 1), 4),
                  segments=int(out["segment"].nunique()) if len(out) else 0)
    return out, report


def prepare_labelled(raw: pd.DataFrame, fs: float = config.TARGET_HZ) -> tuple[pd.DataFrame, dict]:
    """Labelled Nazirkar data -> per-recording uniform frames, concatenated."""
    parts, reports = [], {}
    for rid, g in raw.groupby("recording_id", sort=False):
        out, rep = prepare_canonical(g, fs, extra_numeric=("speed",),
                                     extra_categorical=("label", "segment_uid", "label_provenance"))
        out.insert(0, "recording_id", rid)
        out["label"] = out["label"].astype(int)
        parts.append(out)
        reports[rid] = rep
    return pd.concat(parts, ignore_index=True), reports
