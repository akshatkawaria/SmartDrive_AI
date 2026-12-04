"""Loading raw recordings into a canonical schema.

Canonical sensor frame: columns ``t`` (s from recording start), ``ax ay az`` (m/s^2) and
``gx gy gz`` (rad/s). Extra columns (``speed``, ``label``, ``segment_uid``) are only
present for the labelled dataset.

Three raw formats are supported:

* Nazirkar (2021) trip CSVs + the merged labelled CSV (training data).
* Wawage & Deshpande (2022) "Sensor Record" folders: separate ``Accelerometer.csv`` and
  ``Gyroscope.csv`` with a millisecond counter (unlabelled field data / uploads).
* A user CSV with a time column and six sensor columns (see ``config.UPLOAD_ALIASES``).
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Union

import numpy as np
import pandas as pd

from . import config

FileLike = Union[str, Path, IO[bytes], IO[str]]

NAZIRKAR_TRIP_FILES = {
    # file name                   -> recording id (start time of the trip)
    "2_20210317_171452.csv": "trip_1714",
    "1_20210317_184512.csv": "trip_1845",
}
NAZIRKAR_MERGED_FILE = "3_FinalDatasetCsv.csv"
NAZIRKAR_SENSOR_MAP = {"Acc X": "ax", "Acc Y": "ay", "Acc Z": "az",
                       "gyro_x": "gx", "gyro_y": "gy", "gyro_z": "gz"}


class DataFormatError(ValueError):
    """Raised when a file cannot be interpreted as a supported sensor recording."""


# =========================================================================== Nazirkar
def _seconds_from_hms(series: pd.Series) -> np.ndarray:
    """``HH-MM-SS`` strings -> seconds since midnight."""
    parts = series.astype(str).str.split("-", expand=True)
    if parts.shape[1] != 3:
        raise DataFormatError("Time column is not in HH-MM-SS format")
    hms = parts.apply(pd.to_numeric, errors="coerce")
    if hms.isna().any().any():
        raise DataFormatError("Time column contains invalid HH-MM-SS values")
    return (hms[0] * 3600 + hms[1] * 60 + hms[2]).to_numpy(dtype=float)


def time_from_second_resolution(clock_s: np.ndarray) -> np.ndarray:
    """Build a sub-second time base from a 1-second-resolution clock.

    Rows sharing a clock second are assumed equally spaced within that second
    (row k of n -> sec + k/n). The labelled data logs exactly 10 rows per second,
    so this reproduces its 10 Hz sampling. Returns seconds from the first row.
    """
    clock_s = np.asarray(clock_s, dtype=float)
    if len(clock_s) == 0:
        return clock_s
    if np.any(np.diff(clock_s) < 0):
        raise DataFormatError("Clock times are not in chronological order")
    s = pd.Series(clock_s)
    k = s.groupby(s).cumcount().to_numpy()
    n = s.groupby(s).transform("size").to_numpy()
    t = clock_s + k / n
    return t - t[0]


def load_nazirkar_trip(path: Path) -> pd.DataFrame:
    """One Nazirkar trip CSV -> canonical frame with ``speed`` and ``heading``."""
    raw = pd.read_csv(path)
    missing = {"Time", "Speed", "Heading", *NAZIRKAR_SENSOR_MAP} - set(raw.columns)
    if missing:
        raise DataFormatError(f"{path.name}: missing columns {sorted(missing)}")
    df = raw.rename(columns=NAZIRKAR_SENSOR_MAP)
    clock = _seconds_from_hms(df["Time"])
    out = pd.DataFrame({config.TIME_COL: time_from_second_resolution(clock)})
    for c in config.SENSOR_COLS:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    out["speed"] = pd.to_numeric(df["Speed"], errors="coerce")       # m/s (verified)
    out["heading"] = pd.to_numeric(df["Heading"], errors="coerce")   # degrees
    out["clock"] = df["Time"].astype(str).values
    return out


def load_nazirkar(raw_dir: Path = config.NAZIRKAR_DIR) -> pd.DataFrame:
    """Labelled training data: both trips with labels taken from the merged CSV.

    The merged file was verified (Phase 0b) to be trip_1714 followed by trip_1845,
    row for row. That alignment is re-checked here; a mismatch raises instead of
    silently attaching labels to the wrong samples. A label segment that runs across
    the trip boundary is split, so every ``segment_uid`` lies inside one trip.
    """
    raw_dir = Path(raw_dir)
    trips = [load_nazirkar_trip(raw_dir / f).assign(recording_id=rid)
             for f, rid in NAZIRKAR_TRIP_FILES.items()]
    df = pd.concat(trips, ignore_index=True)

    merged = pd.read_csv(raw_dir / NAZIRKAR_MERGED_FILE).rename(columns=NAZIRKAR_SENSOR_MAP)
    if len(merged) != len(df):
        raise DataFormatError(f"Merged file has {len(merged)} rows, trips have {len(df)}")
    diff = np.abs(merged[config.SENSOR_COLS].to_numpy(float) - df[config.SENSOR_COLS].to_numpy(float))
    if np.nanmax(diff) > 1e-4:
        raise DataFormatError("Merged file rows do not match trip rows; labels cannot be aligned")
    df["label"] = merged["label"].astype(int).to_numpy()

    new_seg = (df["label"].ne(df["label"].shift())) | (df["recording_id"].ne(df["recording_id"].shift()))
    seg_idx = new_seg.cumsum() - 1
    df["segment_uid"] = df["recording_id"] + "_seg" + seg_idx.map("{:02d}".format)
    df["label_provenance"] = "segment label from 3_FinalDatasetCsv.csv (Nazirkar 2021)"
    return df


# =========================================================================== Wawage
def list_wawage_recordings(raw_dir: Path = config.WAWAGE_DIR) -> pd.DataFrame:
    """Folders of the field dataset. 'Daywise data' is canonical (the top-level Day-*
    archives are byte-identical copies, verified in Phase 0)."""
    raw_dir = Path(raw_dir)
    rows = []
    daywise = raw_dir / "Daywise data" / "Daywise data"
    candidates = [(d.name, "daywise_2020", d) for d in sorted(daywise.glob("*")) if d.is_dir()]
    candidates += [(d.name, "driver_sessions_2021", d / d.name)
                   for d in sorted(raw_dir.glob("Driver-*")) if (d / d.name).is_dir()]
    for rid, coll, folder in candidates:
        rows.append(dict(recording_id=rid, collection=coll, folder=str(folder),
                         has_accelerometer=(folder / "Accelerometer.csv").exists(),
                         has_gyroscope=(folder / "Gyroscope.csv").exists()))
    return pd.DataFrame(rows)


def read_sensor_record_csv(src: FileLike) -> pd.DataFrame:
    """A 'Sensor Record' CSV (Timestamp, [Unix Timestamp,] Milliseconds, X, Y, Z).

    Returns raw rows with ``t`` = Milliseconds/1000, ``x y z`` and ``session``
    (incremented whenever the millisecond counter resets, i.e. where several
    recordings were appended into one file). Embedded header rows are dropped.
    No de-duplication happens here; see ``preprocessing.clean_sensor_stream``.
    """
    df = pd.read_csv(src, dtype=str, on_bad_lines="skip")
    required = {"Milliseconds", "X", "Y", "Z"}
    if not required.issubset(df.columns):
        raise DataFormatError(f"Expected columns {sorted(required)}, found {list(df.columns)}")
    df = df[df["Milliseconds"] != "Milliseconds"]                  # embedded headers
    out = pd.DataFrame({
        "t": pd.to_numeric(df["Milliseconds"], errors="coerce") / 1000.0,
        "x": pd.to_numeric(df["X"], errors="coerce"),
        "y": pd.to_numeric(df["Y"], errors="coerce"),
        "z": pd.to_numeric(df["Z"], errors="coerce"),
    }).dropna(subset=["t"]).reset_index(drop=True)
    out["session"] = (out["t"].diff() < 0).cumsum().astype(int)
    return out


def load_wawage_recording(folder: FileLike) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(accelerometer, gyroscope) raw frames of one field-dataset folder."""
    folder = Path(folder)
    acc_p, gyr_p = folder / "Accelerometer.csv", folder / "Gyroscope.csv"
    if not acc_p.exists() or not gyr_p.exists():
        raise DataFormatError(f"{folder.name}: needs both Accelerometer.csv and Gyroscope.csv")
    return read_sensor_record_csv(acc_p), read_sensor_record_csv(gyr_p)


# =========================================================================== user uploads
def _read_table(src: FileLike) -> pd.DataFrame:
    if hasattr(src, "seek"):
        src.seek(0)
    try:
        df = pd.read_csv(src)
    except pd.errors.EmptyDataError as exc:
        raise DataFormatError("The file is empty") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataFormatError(f"The file is not a readable CSV: {exc}") from exc
    if df.shape[1] == 0 or len(df) == 0:
        raise DataFormatError("The file contains no data rows")
    return df


def read_trip_csv(src: FileLike) -> pd.DataFrame:
    """Read a single-file trip upload into the canonical schema (no cleaning).

    Accepted layouts:
    1. SmartDrive format: ``time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z``
       (aliases in ``config.UPLOAD_ALIASES``; case-insensitive).
    2. Nazirkar trip format: ``Time`` as HH-MM-SS plus ``Acc X ... gyro_z``.
    Non-numeric cells become NaN and are reported by validation, not silently dropped.
    """
    df = _read_table(src)
    cols = {c: c.strip() for c in df.columns}
    df = df.rename(columns=cols)

    if "Time" in df.columns and set(NAZIRKAR_SENSOR_MAP).issubset(df.columns):
        out = pd.DataFrame({config.TIME_COL: time_from_second_resolution(_seconds_from_hms(df["Time"]))})
        for src_col, dst in NAZIRKAR_SENSOR_MAP.items():
            out[dst] = pd.to_numeric(df[src_col], errors="coerce")
        if "Speed" in df.columns:
            out["speed"] = pd.to_numeric(df["Speed"], errors="coerce")
        out.attrs["source_format"] = "nazirkar_trip"
        return out

    rename = {}
    for c in df.columns:
        key = c.lower().strip()
        if key in config.UPLOAD_ALIASES and config.UPLOAD_ALIASES[key] not in rename.values():
            rename[c] = config.UPLOAD_ALIASES[key]
    df = df.rename(columns=rename)
    missing = [c for c in [config.TIME_COL, *config.SENSOR_COLS] if c not in df.columns]
    if missing:
        raise DataFormatError(
            "Missing required columns: " + ", ".join(missing)
            + ". Expected time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z.")
    out = df[[config.TIME_COL, *config.SENSOR_COLS]].apply(pd.to_numeric, errors="coerce")
    out.attrs["source_format"] = "smartdrive"
    return out


def read_text_upload(data: bytes) -> io.StringIO:
    """Decode uploaded bytes (UTF-8 with BOM tolerance) into a text buffer."""
    try:
        return io.StringIO(data.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise DataFormatError("The file is not UTF-8 text") from exc
