"""Input validation for uploaded trips (used by the CLI and the Streamlit app).

``validate_trip`` never modifies data: it inspects a canonical frame (from
``data_loader.read_trip_csv``) and returns errors (analysis impossible) and warnings
(analysis possible, but the user should know).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


class TripValidationError(ValueError):
    """Raised by ``require_valid`` when a trip cannot be analysed."""


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_trip(df: pd.DataFrame, min_duration_s: float = config.MIN_TRIP_DURATION_S) -> ValidationReport:
    rep = ValidationReport()
    required = [config.TIME_COL, *config.SENSOR_COLS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        rep.errors.append(f"Missing required columns: {', '.join(missing)}")
        return rep
    n = len(df)
    rep.stats["rows"] = n
    if n == 0:
        rep.errors.append("The file contains no readings")
        return rep

    na = df[required].isna()
    rep.stats["missing_per_column"] = {c: int(v) for c, v in na.sum().items()}
    rep.stats["missing_pct"] = round(100 * na.any(axis=1).mean(), 2)
    t_missing = int(na[config.TIME_COL].sum())
    if t_missing == n:
        rep.errors.append("No valid timestamps (time column is empty or non-numeric)")
        return rep
    if t_missing:
        rep.warnings.append(f"{t_missing} rows have missing/invalid timestamps and will be dropped")
    sensor_missing = int(na[config.SENSOR_COLS].any(axis=1).sum())
    if sensor_missing == n:
        rep.errors.append("Sensor columns contain no numeric readings")
        return rep
    if sensor_missing:
        rep.warnings.append(f"{sensor_missing} rows ({100*sensor_missing/n:.1f}%) have missing or non-numeric "
                            "sensor values; short gaps are interpolated, long gaps split the trip")

    t = df[config.TIME_COL].dropna().to_numpy(float)
    dt = np.diff(t)
    if len(dt) and (dt < 0).any():
        rep.warnings.append(f"{int((dt < 0).sum())} backwards time steps; rows will be sorted by time")
    duration = float(t.max() - t.min()) if len(t) else 0.0
    rep.stats["duration_s"] = round(duration, 2)
    pos = dt[dt > 0]
    fs = float(1.0 / np.median(pos)) if len(pos) else float("nan")
    rep.stats["estimated_hz"] = round(fs, 2) if np.isfinite(fs) else None
    if len(pos):
        cv = float(np.std(pos) / np.mean(pos))
        rep.stats["sampling_irregularity_cv"] = round(cv, 3)
        gaps = int((pos > config.MAX_INTERP_GAP_S).sum())
        rep.stats["gaps_over_limit"] = gaps
        if gaps:
            rep.warnings.append(f"{gaps} gaps longer than {config.MAX_INTERP_GAP_S}s; the trip will be split there")
        if cv > 0.5:
            rep.warnings.append("Sampling is irregular; readings are bin-averaged onto a 10 Hz grid")
    if np.isfinite(fs) and fs < config.TARGET_HZ * 0.8:
        rep.errors.append(f"Sampling rate {fs:.1f} Hz is below the required ~{config.TARGET_HZ:.0f} Hz")
    if duration < min_duration_s:
        rep.errors.append(f"Recording is {duration:.1f}s long; at least {min_duration_s:.0f}s is needed")

    std = df[config.SENSOR_COLS].std(numeric_only=True)
    const = [c for c in config.SENSOR_COLS if not np.isfinite(std.get(c, np.nan)) or std.get(c, 0) < 1e-9]
    if len(const) == len(config.SENSOR_COLS):
        rep.warnings.append("All sensor values are constant; the phone may not have been recording motion")
    elif const:
        rep.warnings.append(f"Constant sensor columns: {', '.join(const)}")
    return rep


def require_valid(df: pd.DataFrame) -> ValidationReport:
    rep = validate_trip(df)
    if not rep.ok:
        raise TripValidationError("; ".join(rep.errors))
    return rep
