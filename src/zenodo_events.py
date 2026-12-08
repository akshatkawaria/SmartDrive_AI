"""Driving Events Dataset (Escottá & Beccaro 2022) and manoeuvre-level event features.

Source: Escottá, Á. T. & Beccaro, W. (2022). *Driving Events Dataset: a smartphone inertial
measurement unit for driving events* (v1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.6570972
(CC BY 4.0). One driver, one car (VW Fox 2010), one phone (Redmi Note 8 Pro, Android 10) fixed
to the instrument panel; three trips; 169 driver-annotated events in 7 classes.

What this module does, and why
------------------------------
* **Synchronisation.** Each trip has two independent sensor streams at ~400 Hz
  (``Linear_Acceleration_k.csv``, ``Gyroscope_k.csv``; separate timestamps on one clock) and an
  event table with ``start``/``end`` in seconds on that clock. Both streams are low-pass filtered
  at their native rate (anti-aliasing) and interpolated onto one uniform grid; events are cut
  from that grid by their annotated interval. The ``timesync`` column is **not** added: the
  authors' own extraction notebook uses ``start``/``end`` directly, and the event-locked rotation
  rate peaks at lag 0 in all three trips while shifting by ±timesync halves it
  (:func:`alignment_lag_scan`, notebook 03).
* **Frame.** The dataset provides *linear* acceleration only (gravity already removed by
  Android), so the gravity-based projection of pipeline v2 (:mod:`src.motion`) cannot be used.
  Instead the axes are identified from the data without labels (:func:`identify_axes`): the phone
  frame already coincides with the vehicle frame (x forward, y left, z up). This holds for this
  fixed mount only; it is a property of the dataset, not a method for arbitrary uploads.
* **Labels.** The integer ``target`` is authoritative. Event names are normalised only to check
  that they agree with ``target`` (one trip-2 name is Portuguese, one has a trailing space). No
  event is relabelled; time between events is unlabelled and never used as a class.

The same event features are computed for Ferreira et al. (2017), which uses the same 7-class
taxonomy, to test cross-dataset compatibility (:mod:`src.event_experiment`).
"""
from __future__ import annotations

import hashlib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from . import config
from .data_loader import DataFormatError

ZENODO_DIR = config.ZENODO_EVENTS_DIR
TRIPS = (1, 2, 3)
EVENT_FS = 25.0              # common grid (Hz); events are 1.3-9.4 s, manoeuvre content is < 2 Hz
EVENT_LOWPASS_HZ = 2.0       # same noise/anti-alias cut-off as pipeline v2
G0 = 9.80665

ZENODO_MD5 = {   # Zenodo record 6570972 (v1), as published by Zenodo
    "Gyroscope_1.csv": "cb8da9ceb9390a7c1643a64bb33a7dab", "Gyroscope_2.csv": "4d89e89793faa72d9d31533e80ea0200",
    "Gyroscope_3.csv": "8247d49fdde70254a493383861ae2343",
    "Linear_Acceleration_1.csv": "827d8dad5372fb010f021389eca42301",
    "Linear_Acceleration_2.csv": "0da0764a9c515a572bd8862fccc702af",
    "Linear_Acceleration_3.csv": "a9b6e5afeb9e9a5b77c9141a3dd68942",
    "Labeled_events_1.csv": "1eb2f1fc6de961cd366a5470f18ab731", "Labeled_events_2.csv": "234b1209a1e3585bdc2fc9f6935228e0",
    "Labeled_events_3.csv": "19f84699e6690b078a92d49e0899144d",
}

# Shared 7-class taxonomy (Zenodo integer codes). Ferreira's Portuguese codes map 1:1 onto it.
EVENT_CLASSES = {0: "non-aggressive", 1: "aggr. right turn", 2: "aggr. left turn", 3: "aggr. right lane change",
                 4: "aggr. braking", 5: "aggr. acceleration", 6: "aggr. left lane change"}
CLASS_ORDER = list(EVENT_CLASSES)
_NAME_TO_TARGET = {
    "non-aggressive event": 0, "evento nao agressivo": 0,
    "aggressive right-turn": 1, "aggressive left-turn": 2,
    "aggressive lane change to the right": 3, "aggressive braking": 4,
    "aggressive acceleration": 5, "aggressive lane change to the left": 6,
}
FERREIRA_TO_TARGET = {
    "evento_nao_agressivo": 0, "curva_direita_agressiva": 1, "curva_esquerda_agressiva": 2,
    "troca_faixa_direita_agressiva": 3, "freada_agressiva": 4, "aceleracao_agressiva": 5,
    "troca_faixa_esquerda_agressiva": 6,
}


def normalise_event_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace("�", "").split())


def md5(path: Path) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(raw_dir: Path = ZENODO_DIR) -> dict[str, bool]:
    return {name: (Path(raw_dir) / name).exists() and md5(Path(raw_dir) / name) == digest
            for name, digest in ZENODO_MD5.items()}


def available(raw_dir: Path = ZENODO_DIR) -> bool:
    return all((Path(raw_dir) / f"Labeled_events_{k}.csv").exists() for k in TRIPS)


# --------------------------------------------------------------------------- resampling
def resample_uniform(t: np.ndarray, values: np.ndarray, grid: np.ndarray,
                     cutoff_hz: float | None = EVENT_LOWPASS_HZ) -> np.ndarray:
    """Low-pass ``values`` (n×k) at their native rate (median sample interval), then linearly
    interpolate them at ``grid``. Requires strictly increasing ``t``."""
    t = np.asarray(t, float)
    v = np.asarray(values, float).reshape(len(t), -1)
    if np.any(np.diff(t) <= 0):
        raise DataFormatError("timestamps are not strictly increasing")
    if cutoff_hz is not None:
        fs_native = 1.0 / np.median(np.diff(t))
        if cutoff_hz < fs_native / 2:
            v = sosfiltfilt(butter(4, cutoff_hz, fs=fs_native, output="sos"), v, axis=0)
    return np.column_stack([np.interp(grid, t, v[:, j]) for j in range(v.shape[1])])


def _read_stream(path: Path, kind: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] != 4 or not str(df.columns[0]).startswith("Time"):
        raise DataFormatError(f"{path.name}: expected 'Time (s)' + 3 axis columns, got {list(df.columns)}")
    cols = ["t"] + [f"{kind}{a}" for a in "xyz"]
    df.columns = cols
    return df.astype(float)


def read_events(path: Path, trip: int) -> pd.DataFrame:
    """Annotated events of one trip; validated, never relabelled."""
    ev = pd.read_csv(path)
    need = {"start", "end", "event", "target"}
    if not need <= set(ev.columns):
        raise DataFormatError(f"{path.name}: missing columns {sorted(need - set(ev.columns))}")
    ev = ev.rename(columns={"start": "t_start", "end": "t_end", "event": "raw_event_name"})
    ev["target"] = ev["target"].astype(int)
    by_name = ev["raw_event_name"].map(lambda s: _NAME_TO_TARGET.get(normalise_event_name(s), -1))
    if (by_name != ev["target"]).any():
        bad = ev.loc[by_name != ev["target"], ["raw_event_name", "target"]].to_dict("records")
        raise DataFormatError(f"{path.name}: event names disagree with target codes: {bad}")
    if (ev.t_end <= ev.t_start).any():
        raise DataFormatError(f"{path.name}: event with end <= start")
    ev = ev.sort_values("t_start").reset_index(drop=True)
    ev["class_name"] = ev["target"].map(EVENT_CLASSES)
    ev["duration_s"] = ev.t_end - ev.t_start
    ev["name_was_normalised"] = ev["raw_event_name"].map(lambda s: s != s.strip() or not str(s).isascii())
    ev.insert(0, "event_id", [f"Z{trip}-{i:02d}" for i in range(len(ev))])
    ev.insert(0, "trip", f"zenodo_{trip}")
    return ev


def load_zenodo_trip(trip: int, raw_dir: Path = ZENODO_DIR, fs: float = EVENT_FS,
                     cutoff_hz: float | None = EVENT_LOWPASS_HZ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One trip -> (synchronised frame, events, quality info).

    Frame columns: ``t`` (s, sensor clock), ``ax, ay, az`` linear acceleration (m/s², gravity
    removed; x forward, y left, z up, see module doc), ``gx, gy, gz`` (rad/s, same frame).
    """
    raw_dir = Path(raw_dir)
    acc = _read_stream(raw_dir / f"Linear_Acceleration_{trip}.csv", "a")
    gyr = _read_stream(raw_dir / f"Gyroscope_{trip}.csv", "g")
    ev = read_events(raw_dir / f"Labeled_events_{trip}.csv", trip)
    t0 = max(acc.t.iloc[0], gyr.t.iloc[0])
    t1 = min(acc.t.iloc[-1], gyr.t.iloc[-1])
    grid = np.arange(np.ceil(t0 * fs) / fs, t1, 1 / fs)
    frame = pd.DataFrame({config.TIME_COL: grid})
    frame[config.ACC_COLS] = resample_uniform(acc.t.to_numpy(), acc[["ax", "ay", "az"]].to_numpy(), grid, cutoff_hz)
    frame[config.GYRO_COLS] = resample_uniform(gyr.t.to_numpy(), gyr[["gx", "gy", "gz"]].to_numpy(), grid, cutoff_hz)
    if ((ev.t_start < t0) | (ev.t_end > t1)).any():
        raise DataFormatError(f"trip {trip}: an event lies outside the sensor recording")
    dta, dtg = np.diff(acc.t.to_numpy()), np.diff(gyr.t.to_numpy())
    info = dict(trip=f"zenodo_{trip}", duration_s=float(t1 - t0), acc_rows=int(len(acc)), gyro_rows=int(len(gyr)),
                acc_rate_hz=float(1 / np.median(dta)), gyro_rate_hz=float(1 / np.median(dtg)),
                max_gap_s=float(max(dta.max(), dtg.max())),
                acc_repeated_rows=float(np.mean(np.all(np.diff(acc[["ax", "ay", "az"]].to_numpy(), axis=0) == 0, axis=1))),
                shared_timestamps=int(np.intersect1d(acc.t.round(7), gyr.t.round(7)).size),
                timesync=float(pd.read_csv(raw_dir / f"Labeled_events_{trip}.csv")["timesync"].iloc[0]),
                n_events=int(len(ev)), events_overlapping=int((ev.t_start.to_numpy()[1:] < ev.t_end.to_numpy()[:-1]).sum()),
                min_gap_between_events_s=float((ev.t_start.to_numpy()[1:] - ev.t_end.to_numpy()[:-1]).min()))
    return frame, ev, info


def load_zenodo(raw_dir: Path = ZENODO_DIR, fs: float = EVENT_FS) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    frames, events, infos = {}, [], []
    for k in TRIPS:
        f, e, i = load_zenodo_trip(k, raw_dir, fs)
        frames[f"zenodo_{k}"] = f
        events.append(e)
        infos.append(i)
    return frames, pd.concat(events, ignore_index=True), pd.DataFrame(infos)


# --------------------------------------------------------------------------- Ferreira on the same grid
def ferreira_available() -> bool:
    from . import data_loader
    return bool(data_loader.list_ferreira_trips())


def load_ferreira_events(fs: float = EVENT_FS) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Ferreira 2017 trips on the same grid and filter. Earth frame (z up): gravity is removed by
    subtracting each trip's median of every axis (z carries g); x/y are East/North, so only
    frame-invariant horizontal quantities are comparable with the vehicle frame of Zenodo."""
    from . import data_loader
    frames, events = {}, []
    for trip in data_loader.list_ferreira_trips():
        s, ev = data_loader.load_ferreira_trip(trip)
        t = s[config.TIME_COL].to_numpy()
        keep = np.r_[True, np.diff(t) > 0]
        s = s[keep]
        t = s[config.TIME_COL].to_numpy()
        grid = np.arange(np.ceil(t[0] * fs) / fs, t[-1], 1 / fs)
        f = pd.DataFrame({config.TIME_COL: grid})
        acc = s[config.ACC_COLS].to_numpy(float)
        f[config.ACC_COLS] = resample_uniform(t, acc - np.median(acc, axis=0), grid)
        f[config.GYRO_COLS] = resample_uniform(t, s[config.GYRO_COLS].to_numpy(float), grid)
        name = f"ferreira_{trip}"
        frames[name] = f
        e = ev.rename(columns={"event": "raw_event_name"}).copy()
        e["trip"] = name
        e["target"] = e["raw_event_name"].map(FERREIRA_TO_TARGET).astype(int)
        e["class_name"] = e["target"].map(EVENT_CLASSES)
        e["duration_s"] = e.t_end - e.t_start
        e.insert(0, "event_id", [f"F{trip}-{i:02d}" for i in range(len(e))])
        events.append(e[["trip", "event_id", "t_start", "t_end", "raw_event_name", "target", "class_name", "duration_s"]])
    return frames, pd.concat(events, ignore_index=True) if events else pd.DataFrame()


# --------------------------------------------------------------------------- axes and alignment
def identify_axes(frame: pd.DataFrame, fs: float = EVENT_FS) -> dict:
    """Label-free axis identification for a rigidly mounted phone reporting *linear* acceleration.

    * yaw axis = gyroscope axis with the largest variance (turning dominates rotation);
    * vertical axis = accelerometer axis with the least low-frequency (< 0.5 Hz) variance
      (sustained horizontal forces from braking/cornering vs zero-mean road vibration);
    * lateral axis = remaining accelerometer axis most correlated with the yaw rate
      (centripetal acceleration = speed × yaw rate); longitudinal = the last one.
    """
    G = frame[config.GYRO_COLS].to_numpy()
    A = frame[config.ACC_COLS].to_numpy()
    yaw = int(np.argmax(G.var(axis=0)))
    low = sosfiltfilt(butter(4, 0.5, fs=fs, output="sos"), A, axis=0)
    vert = int(np.argmin(low.std(axis=0)))
    rest = [i for i in range(3) if i != vert]
    corr = {i: float(np.corrcoef(A[:, i], G[:, yaw])[0, 1]) for i in rest}
    lat = max(rest, key=lambda i: abs(corr[i]))
    lon = [i for i in rest if i != lat][0]
    return dict(yaw_axis="xyz"[yaw], yaw_variance_share=float(G.var(axis=0)[yaw] / G.var(axis=0).sum()),
                vertical_axis="xyz"[vert], lowfreq_std=dict(zip("xyz", low.std(axis=0).round(3).tolist())),
                lateral_axis="xyz"[lat], corr_lateral_yaw=corr[lat], longitudinal_axis="xyz"[lon])


def alignment_lag_scan(frame: pd.DataFrame, events: pd.DataFrame, lags=np.arange(-15, 15.01, 0.25)) -> pd.DataFrame:
    """Mean rotation magnitude |ω| inside the annotated intervals shifted by each lag.
    If annotations are on the sensor clock, the profile peaks near lag 0."""
    t = frame[config.TIME_COL].to_numpy()
    w = np.linalg.norm(frame[config.GYRO_COLS].to_numpy(), axis=1)
    cs = np.r_[0, np.cumsum(w)]
    out = []
    for lag in lags:
        i0 = np.searchsorted(t, events.t_start.to_numpy() + lag)
        i1 = np.searchsorted(t, events.t_end.to_numpy() + lag, side="right")
        ok = i1 > i0
        out.append(float(np.mean((cs[i1[ok]] - cs[i0[ok]]) / (i1[ok] - i0[ok]))))
    return pd.DataFrame({"lag_s": lags, "mean_w_mag_in_events": out})


# --------------------------------------------------------------------------- event features
def _stats(x: np.ndarray, name: str) -> dict:
    return {f"{name}__mean": float(np.mean(x)), f"{name}__std": float(np.std(x)),
            f"{name}__min": float(np.min(x)), f"{name}__max": float(np.max(x))}


def event_signals(seg: pd.DataFrame, fs: float) -> dict[str, np.ndarray]:
    A = seg[config.ACC_COLS].to_numpy(float)
    G = seg[config.GYRO_COLS].to_numpy(float)
    jx = np.gradient(A[:, 0]) * fs if len(A) > 1 else np.zeros(len(A))
    jy = np.gradient(A[:, 1]) * fs if len(A) > 1 else np.zeros(len(A))
    return dict(a_lon=A[:, 0], a_lat=A[:, 1], a_v=A[:, 2], a_h=np.hypot(A[:, 0], A[:, 1]),
                jerk_h=np.hypot(jx, jy), yaw=G[:, 2], w_mag=np.linalg.norm(G, axis=1), jerk_lon=jx, jerk_lat=jy)


def _half_means(x: np.ndarray, name: str) -> dict:
    h = max(1, len(x) // 2)
    return {f"{name}__first_half_mean": float(np.mean(x[:h])), f"{name}__second_half_mean": float(np.mean(x[h:] if len(x) > h else x[:h]))}


def features_for_event(seg: pd.DataFrame, fs: float = EVENT_FS) -> dict:
    """All candidate features of one annotated interval. Which ones a model may use is set by
    :data:`FEATURE_SETS` (``shared`` = computable in any frame with a vertical axis)."""
    s = event_signals(seg, fs)
    f: dict = {}
    # frame-invariant (shared with Ferreira's Earth frame): yaw about vertical, |ω|, horizontal and vertical acceleration
    f.update(_stats(s["yaw"], "yaw"))
    f.update(_half_means(s["yaw"], "yaw"))
    f["yaw__heading_change"] = float(np.sum(s["yaw"]) / fs)
    f["w_mag__mean"], f["w_mag__max"] = float(s["w_mag"].mean()), float(s["w_mag"].max())
    f["a_h__mean"], f["a_h__std"], f["a_h__max"] = float(s["a_h"].mean()), float(s["a_h"].std()), float(s["a_h"].max())
    f["jerk_h__max"], f["jerk_h__rms"] = float(s["jerk_h"].max()), float(np.sqrt(np.mean(s["jerk_h"] ** 2)))
    f["a_v__std"], f["a_v__max_abs"] = float(s["a_v"].std()), float(np.abs(s["a_v"]).max())
    # vehicle frame only (Zenodo): longitudinal and lateral components
    f.update(_stats(s["a_lon"], "a_lon"))
    f.update(_stats(s["a_lat"], "a_lat"))
    f.update(_half_means(s["a_lat"], "a_lat"))
    f["jerk_lon__max_abs"] = float(np.abs(s["jerk_lon"]).max())
    f["jerk_lat__max_abs"] = float(np.abs(s["jerk_lat"]).max())
    f["duration_s"] = float(len(seg) / fs)
    return f


def extract_event_features(frames: dict[str, pd.DataFrame], events: pd.DataFrame, fs: float = EVENT_FS) -> pd.DataFrame:
    """One row per event: identifiers, label and every candidate feature. Each event uses only
    the samples inside its own annotated interval [t_start, t_end]."""
    rows = []
    for _, e in events.iterrows():
        fr = frames[e.trip]
        t = fr[config.TIME_COL].to_numpy()
        i0, i1 = np.searchsorted(t, e.t_start), np.searchsorted(t, e.t_end, side="right")
        if i1 - i0 < 3:
            raise DataFormatError(f"{e.event_id}: fewer than 3 samples inside the interval")
        rows.append(dict(trip=e.trip, event_id=e.event_id, target=int(e.target), **features_for_event(fr.iloc[i0:i1], fs)))
    return pd.DataFrame(rows)


SHARED = ["yaw__mean", "yaw__std", "yaw__min", "yaw__max", "yaw__first_half_mean", "yaw__second_half_mean",
          "yaw__heading_change", "w_mag__mean", "w_mag__max", "a_h__mean", "a_h__std", "a_h__max",
          "jerk_h__max", "jerk_h__rms", "a_v__std", "a_v__max_abs"]
VEHICLE_ONLY = ["a_lon__mean", "a_lon__std", "a_lon__min", "a_lon__max", "a_lat__mean", "a_lat__std", "a_lat__min",
                "a_lat__max", "a_lat__first_half_mean", "a_lat__second_half_mean", "jerk_lon__max_abs", "jerk_lat__max_abs"]
FEATURE_SETS = {
    "vehicle_frame": SHARED + VEHICLE_ONLY,           # main Zenodo set
    "shared": SHARED,                                  # frame-invariant, also computable for Ferreira
    "accelerometer_only": [f for f in SHARED + VEHICLE_ONLY if f.split("__")[0] in ("a_h", "jerk_h", "a_v", "a_lon", "a_lat", "jerk_lon", "jerk_lat")],
    "gyroscope_only": [f for f in SHARED if f.split("__")[0] in ("yaw", "w_mag")],
    "vehicle_frame_plus_duration": SHARED + VEHICLE_ONLY + ["duration_s"],
}


# --------------------------------------------------------------------------- label plausibility
def label_plausibility(feat: pd.DataFrame) -> pd.DataFrame:
    """Physical consistency of each annotated event with its label (descriptive; uses only
    the sign conventions x forward, y left, z up). Thresholds are a-priori, not tuned:
    a turn should change heading by more than 20° in its direction; a lane change should start
    by yawing towards its side and change heading by less than 20° net; braking / acceleration
    should have a mean longitudinal acceleration of the right sign."""
    hd = np.degrees(feat["yaw__heading_change"])
    first = feat["yaw__first_half_mean"]
    checks = {
        1: (hd < -20, "heading change < -20°"),
        2: (hd > 20, "heading change > +20°"),
        3: ((first < 0) & (hd.abs() < 20), "yaws right first, |net heading| < 20°"),
        6: ((first > 0) & (hd.abs() < 20), "yaws left first, |net heading| < 20°"),
        4: (feat["a_lon__mean"] < 0, "mean a_lon < 0"),
        5: (feat["a_lon__mean"] > 0, "mean a_lon > 0"),
    }
    rows = []
    for k, (ok, rule) in checks.items():
        m = feat.target == k
        rows.append(dict(target=k, class_name=EVENT_CLASSES[k], rule=rule, n=int(m.sum()), consistent=int(ok[m].sum()),
                         inconsistent_ids=", ".join(feat.loc[m & ~ok, "event_id"])))
    return pd.DataFrame(rows)
