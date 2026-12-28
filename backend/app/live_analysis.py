"""Adapter for timestamped, independent phone sensors. GPS never enters inference."""
from functools import lru_cache

import numpy as np
import pandas as pd

from src import config, predict, preprocessing, validation, windowing


@lru_cache(maxsize=1)
def bundle():
    return predict.load_bundle()


def settings():
    wc = bundle()["window_config"]
    return windowing.WindowConfig(wc["window_s"], wc["overlap"], wc["fs"])


def analyse(streams, previous, final):
    cfg = settings()
    frames = [pd.DataFrame(rows, columns=["t", "x", "y", "z"]) for rows in streams]
    if any(len(f) < 2 for f in frames):
        raise ValueError("Missing accelerometer or gyroscope readings.")
    if any(np.median(np.diff(f.t)) > 1 / (cfg.fs * .8) for f in frames):
        raise ValueError("Sensor rate too low. Keep the phone awake and record at about 10 Hz or faster.")

    # synchronize_streams rebases time to the first common cleaned reading.
    # Restore phone time only in exported rows, never in feature generation.
    origin = max(preprocessing.clean_sensor_stream(f)[0].t.min() for f in frames)
    grid, quality = preprocessing.synchronize_streams(*frames)
    if grid.empty:
        raise ValueError("No usable synchronized readings. Check both sensors.")
    signals, quality = predict.process_grid(grid, quality)
    if not quality["accel_includes_gravity"]:
        raise ValueError("Gravity missing. Raw acceleration is required.")
    segment = signals[signals.segment == signals.segment.iloc[-1]]
    step = cfg.step / cfg.fs
    n = max(0, (len(segment) - cfg.size) // cfg.step + 1)
    next_at = float(origin + segment.t.iloc[0] + cfg.window_s + n * step)
    columns = ["t", "segment", *config.SENSOR_COLS, "a_h", "a_v", "jerk_h", "yaw_rate", "w_mag"]
    stride = max(1, (len(signals) + 999) // 1000)
    view = signals.loc[(signals.index % stride == 0) | signals.segment.ne(signals.segment.shift(-1)), columns].copy()
    view.t += origin
    output = dict(signals=view.to_dict("records"), quality=quality, next_at=next_at,
                  warnings=[], summary=None, windows=[])
    if final:
        candidates = windowing.make_windows(signals, cfg, ["segment"])
        if candidates.empty:
            output["warnings"].append("No continuous minute of usable data. No verdict.")
            return output
        windows, _ = predict.predict_signals(signals, bundle())
        output["summary"] = predict.summarise_trip(windows, signals, bundle())
        output["warnings"] = output["summary"]["notes"]
    else:
        # Issue each complete window once, with all available filtering context.
        seen = {round(w["t_start"], 4) for w in previous}
        new = []
        for w in windowing.make_windows(signals, cfg, ["segment"]).itertuples():
            if round(w.t_start + origin, 4) not in seen:
                part = signals.iloc[w.row_start:w.row_end].reset_index(drop=True)
                new.append(predict.predict_signals(part, bundle())[0])
        if not new:
            return output
        windows = pd.concat(new)
    for w in windows.to_dict("records"):
        output["windows"].append({
            **{k: w[k] for k in ("predicted_class", "prob_aggressive", "confidence",
                                 "in_training_range", "n_features_out_of_range")},
            "t_start": round(float(w["t_start"] + origin), 6),
            "t_end": round(float(w["t_end"] + origin), 6),
        })
    return output
