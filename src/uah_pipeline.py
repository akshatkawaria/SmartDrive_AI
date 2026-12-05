"""UAH-DriveSet -> 10 Hz motion signals -> labelled windows (pipeline v2 training data).

Labels: the behaviour each driver was *instructed* to perform for the whole trip
(NORMAL / AGGRESSIVE / DROWSY). Windows inherit their trip's label, so a label means
"this window comes from a trip driven aggressively", not "this window contains an aggressive
manoeuvre". DROWSY trips are never merged into either class; they are kept aside and only
described (``behaviour`` column), never used for training or for the Normal/Aggressive metrics.

GPS speed is carried along **only** for the confound analyses (speed baseline, moving-only
and speed-matched evaluation). It is never a model feature.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, data_loader, motion, preprocessing, windowing

LABELS = {"NORMAL": 0, "AGGRESSIVE": 1}


def trip_signals(path: str, lowpass: bool = True) -> pd.DataFrame:
    """One UAH trip -> 10 Hz frame with motion signals, through EXACTLY the inference code.

    The trip is converted to the canonical upload format (raw accelerometer incl. gravity +
    reconstructed 3-axis rates, ``data_loader.uah_to_canonical``) and then processed by
    ``preprocessing.prepare_canonical`` and ``predict.process_grid``, the functions every
    uploaded trip goes through. GPS speed is resampled alongside for analysis only.
    """
    from . import predict
    canon = data_loader.uah_to_canonical(data_loader.load_uah_trip(path))
    grid, rep = preprocessing.prepare_canonical(canon, extra_numeric=("speed",))
    sig, _ = predict.process_grid(grid, rep, accel="raw", lowpass=lowpass)
    return sig


@lru_cache(maxsize=4)
def all_signals(lowpass: bool = True) -> pd.DataFrame:
    trips = data_loader.list_uah_trips()
    parts = []
    for _, r in trips.iterrows():
        s = trip_signals(r.path, lowpass=lowpass)
        for c in ("trip_id", "driver", "behaviour", "road"):
            s.insert(0, c, r[c])
        s["segment"] = r.trip_id + "_" + s["segment"].astype(str)
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


@lru_cache(maxsize=16)
def window_dataset(window_s: float, include_drowsy: bool = False, lowpass: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(X, meta) of all motion features for one window length.

    ``meta``: trip_id, driver, behaviour, road, t_start, t_end, label (0/1, NaN for DROWSY),
    mean_speed / min_speed (m/s, analysis only)."""
    sig = all_signals(lowpass)
    if not include_drowsy:
        sig = sig[sig.behaviour.isin(list(LABELS))].reset_index(drop=True)
    win = windowing.make_windows(sig, windowing.WindowConfig(window_s), ["trip_id", "segment"])
    X = motion.extract_motion_features(sig, win)
    meta = win.copy()
    first = win["row_start"].to_numpy()
    for c in ("driver", "behaviour", "road"):
        meta[c] = sig[c].to_numpy()[first]
    meta["label"] = meta["behaviour"].map(LABELS)
    sp = sig["speed"].to_numpy(float)
    meta["mean_speed"] = [np.nanmean(sp[a:b]) if np.isfinite(sp[a:b]).any() else np.nan
                          for a, b in zip(win.row_start, win.row_end)]
    meta["min_speed"] = [np.nanmin(sp[a:b]) if np.isfinite(sp[a:b]).any() else np.nan
                         for a, b in zip(win.row_start, win.row_end)]
    X = X.copy()
    ok = X.notna().all(axis=1).to_numpy()
    return X[ok].reset_index(drop=True), meta[ok].reset_index(drop=True)
