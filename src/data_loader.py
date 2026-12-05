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


# =========================================================================== Ferreira Júnior et al. (2017)
FERREIRA_DIR = config.RAW_DIR / "ferreira_2017"
FERREIRA_EVENTS = {
    # Portuguese event code -> (English name, aggressive?)  (dataset README)
    "evento_nao_agressivo": ("non-aggressive event", 0),
    "freada_agressiva": ("aggressive braking", 1),
    "aceleracao_agressiva": ("aggressive acceleration", 1),
    "curva_esquerda_agressiva": ("aggressive left turn", 1),
    "curva_direita_agressiva": ("aggressive right turn", 1),
    "troca_faixa_esquerda_agressiva": ("aggressive left lane change", 1),
    "troca_faixa_direita_agressiva": ("aggressive right lane change", 1),
}


def load_ferreira_trip(trip: str, raw_dir: Path = FERREIRA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One Ferreira Júnior et al. (2017) trip -> (sensor frame, events).

    Sensor frame: ``t`` (s since the app's first collection, the origin of the event times),
    ``ax..az`` = *raw* accelerometer incl. gravity (m/s², Earth frame, z up) and ``gx..gz``
    (rad/s, Earth frame), matched on the shared ``uptimeNanos`` clock.
    Events: ``event``, ``event_name``, ``aggressive``, ``t_start``, ``t_end`` (ground truth
    from video annotation; time between events is **not** labelled).
    """
    import json
    folder = Path(raw_dir) / str(trip)
    meta = json.loads((folder / "viagem.json").read_text())
    t0 = meta["firstCollectionUptimeNanos"]
    acc = pd.read_csv(folder / "acelerometro_terra.csv")
    gyr = pd.read_csv(folder / "giroscopio_terra.csv")
    ta = (acc["uptimeNanos"].to_numpy(np.int64) - t0) / 1e9
    tg = (gyr["uptimeNanos"].to_numpy(np.int64) - t0) / 1e9
    # gyroscope interpolated onto accelerometer timestamps (both ~51 Hz, separate clocks ticks)
    order = np.argsort(tg)
    out = pd.DataFrame({config.TIME_COL: ta})
    for src, dst in zip("xyz", config.ACC_COLS):
        out[dst] = acc[src].to_numpy(float)
    for src, dst in zip("xyz", config.GYRO_COLS):
        out[dst] = np.interp(ta, tg[order], gyr[src].to_numpy(float)[order], left=np.nan, right=np.nan)
    out = out.dropna().sort_values(config.TIME_COL).reset_index(drop=True)
    ev = pd.read_csv(folder / "groundTruth.csv", skipinitialspace=True)
    ev.columns = [c.strip() for c in ev.columns]
    ev = ev.rename(columns={"evento": "event", "inicio": "t_start", "fim": "t_end"})
    unknown = set(ev["event"]) - set(FERREIRA_EVENTS)
    if unknown:
        raise DataFormatError(f"unknown Ferreira event codes: {sorted(unknown)}")
    ev["event_name"] = ev["event"].map(lambda e: FERREIRA_EVENTS[e][0])
    ev["aggressive"] = ev["event"].map(lambda e: FERREIRA_EVENTS[e][1]).astype(int)
    ev.insert(0, "trip", str(trip))
    return out, ev.sort_values("t_start").reset_index(drop=True)


def list_ferreira_trips(raw_dir: Path = FERREIRA_DIR) -> list[str]:
    return sorted(p.name for p in Path(raw_dir).iterdir() if (p / "groundTruth.csv").exists()) \
        if Path(raw_dir).exists() else []


# =========================================================================== UAH-DriveSet (Romera et al., 2016)
UAH_DIR = config.RAW_DIR / "uah_driveset" / "UAH-DRIVESET-v1"
UAH_BEHAVIOURS = ("NORMAL", "AGGRESSIVE", "DROWSY")
G0 = 9.80665


def list_uah_trips(root: Path = UAH_DIR) -> pd.DataFrame:
    """One row per trip folder ``Date-Distance-Driver-Behaviour-Road``.

    ``behaviour`` is the behaviour the driver was *instructed* to perform for the whole
    trip (the dataset's ground truth). NORMAL1/NORMAL2 are two normal repetitions."""
    rows = []
    for d in sorted(Path(root).glob("D*/*")):
        if not (d / "RAW_ACCELEROMETERS.txt").exists():
            continue
        date, dist, driver, beh, road = d.name.split("-")
        base = beh.rstrip("0123456789")
        if base not in UAH_BEHAVIOURS:
            raise DataFormatError(f"unexpected UAH behaviour in {d.name}")
        rows.append(dict(trip_id=d.name, driver=driver, behaviour=base, repetition=beh,
                         road=road, distance_km=int(dist.rstrip("km")), start=date, path=str(d)))
    return pd.DataFrame(rows)


def load_uah_trip(path: FileLike) -> pd.DataFrame:
    """UAH trip -> 10 Hz frame.

    RAW_ACCELEROMETERS.txt columns (reader tool + verification in reports/dataset_documentation.md):
    t (s), activation flag (speed > 50 km/h; NOT used), acc x/y/z (g), acc x/y/z Kalman-filtered (g),
    roll, pitch, yaw. The reader tool labels the angles "degrees" but their ranges (|yaw| ≤ π)
    show they are **radians**. Acceleration is the phone's user acceleration (gravity removed)
    in the device frame. GPS speed (1 Hz, km/h) is interpolated for analysis only.

    Returns columns: t, ax, ay, az (m/s², raw, device frame), grav_x/y/z (unit gravity
    direction in the device frame from roll/pitch), roll, pitch, yaw (rad, yaw unwrapped),
    speed (m/s, analysis only).
    """
    p = Path(path)
    a = np.loadtxt(p / "RAW_ACCELEROMETERS.txt", ndmin=2)
    g = np.loadtxt(p / "RAW_GPS.txt", ndmin=2)
    if a.shape[1] < 11:
        raise DataFormatError(f"{p.name}: RAW_ACCELEROMETERS has {a.shape[1]} columns, expected ≥ 11")
    a = a[np.isfinite(a[:, [0, 2, 3, 4, 8, 9, 10]]).all(axis=1)]
    a = a[np.r_[True, np.diff(a[:, 0]) > 0]]
    roll, pitch = a[:, 8], a[:, 9]
    out = pd.DataFrame({
        config.TIME_COL: a[:, 0],
        "ax": a[:, 2] * G0, "ay": a[:, 3] * G0, "az": a[:, 4] * G0,
        # gravity direction in the device frame for iOS attitude R = Rz(yaw)·Rx(pitch)·Ry(roll):
        # R^T·(0,0,-1) = (sin r cos p, -sin p, -cos r cos p)
        "grav_x": np.sin(roll) * np.cos(pitch), "grav_y": -np.sin(pitch), "grav_z": -np.cos(roll) * np.cos(pitch),
        "roll": roll, "pitch": pitch, "yaw": np.unwrap(a[:, 10]),
    })
    g = g[np.isfinite(g[:, :2]).all(axis=1)]
    g = g[np.r_[True, np.diff(g[:, 0]) > 0]] if len(g) else g
    out["speed"] = (np.interp(out[config.TIME_COL], g[:, 0], g[:, 1], left=np.nan, right=np.nan) / 3.6
                    if len(g) > 1 else np.nan)
    return out


def load_uah_gps(path: FileLike) -> pd.DataFrame:
    """UAH RAW_GPS.txt (1 Hz) -> t (s, same clock as RAW_ACCELEROMETERS), speed_kmh, lat, lon, course (deg).

    For **display only** (route replay in the app). GPS is never a model input."""
    g = np.loadtxt(Path(path) / "RAW_GPS.txt", ndmin=2)
    if g.shape[1] < 8:
        raise DataFormatError(f"{Path(path).name}: RAW_GPS has {g.shape[1]} columns, expected ≥ 8")
    g = g[np.isfinite(g[:, [0, 1, 2, 3]]).all(axis=1)]
    g = g[(np.abs(g[:, 2]) > 1e-6) & (np.abs(g[:, 3]) > 1e-6)]          # drop (0, 0) fixes
    g = g[np.r_[True, np.diff(g[:, 0]) > 0]] if len(g) else g
    return pd.DataFrame({config.TIME_COL: g[:, 0], "speed_kmh": g[:, 1], "lat": g[:, 2], "lon": g[:, 3],
                         "course": g[:, 7]})


def uah_to_canonical(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert a ``load_uah_trip`` frame into the canonical *upload* format (raw accelerometer
    incl. gravity + 3-axis gyroscope), so UAH trips go through exactly the same inference
    pipeline (``predict.process_trip``) as user uploads.

    * Raw accelerometer = user acceleration + g0·ĝ, with ĝ the gravity direction from the
      phone's own attitude (this is how iOS composes the raw accelerometer).
    * UAH has no gyroscope rates. A 3-axis rate vector is reconstructed from the attitude-angle
      rates: ``ω = (dyaw/dt)·ĝ + (droll/dt)·e1 + (dpitch/dt)·e2`` with e1, e2 ⟂ ĝ. It reproduces
      exactly the two quantities the model uses, the rotation about the vertical (``ω·ĝ``)
      and the Euler-rate norm (an approximation of |ω|); its split across the two horizontal
      axes is arbitrary and unused.
    """
    t = frame[config.TIME_COL].to_numpy(float)
    gh = frame[["grav_x", "grav_y", "grav_z"]].to_numpy(float)
    gh = gh / np.linalg.norm(gh, axis=1, keepdims=True)
    lin = frame[["ax", "ay", "az"]].to_numpy(float)
    raw = lin + G0 * gh
    rates = np.gradient(frame[["roll", "pitch", "yaw"]].to_numpy(float), t, axis=0)
    ref = np.tile([0.0, 0.0, 1.0], (len(gh), 1))
    near = np.abs(gh @ np.array([0.0, 0.0, 1.0])) > 0.9
    ref[near] = [0.0, 1.0, 0.0]
    e1 = np.cross(gh, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(gh, e1)
    omega = rates[:, [2]] * gh + rates[:, [0]] * e1 + rates[:, [1]] * e2
    out = pd.DataFrame({config.TIME_COL: t})
    out[config.ACC_COLS] = raw
    out[config.GYRO_COLS] = omega
    out["speed"] = frame["speed"].to_numpy(float)
    return out
