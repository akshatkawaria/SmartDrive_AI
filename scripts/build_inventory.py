"""Build a per-recording, per-sensor inventory of the raw Mendeley dataset.

Reads only raw CSVs; writes reports/dataset_inventory.csv. No data is modified.

"Exact repeat" = a row identical to the previous row in every column
(timestamp, millisecond counter and X/Y/Z). These are logging artefacts, not
new sensor observations, and are counted here only - cleaning is a later phase.

Usage:  python scripts/build_inventory.py [--raw data/raw/extracted] [--out reports/dataset_inventory.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data_loader, preprocessing  # noqa: E402

AXES = ["X", "Y", "Z"]


def recording_dirs(raw: Path) -> list[tuple[str, str, Path]]:
    """(recording_id, collection, folder). The top-level Day-* archives are byte-identical
    copies of folders inside 'Daywise data', so 'Daywise data' is the canonical source."""
    daywise = raw / "Daywise data" / "Daywise data"
    out = [(d.name, "daywise_2020", d) for d in sorted(daywise.iterdir()) if d.is_dir()]
    out += [(d.name, "driver_sessions_2021", d / d.name)
            for d in sorted(raw.glob("Driver-*")) if (d / d.name).is_dir()]
    return out


def describe(path: Path) -> dict:
    raw = pd.read_csv(path, dtype=str, on_bad_lines="warn")
    n_raw = len(raw)
    header_rows = int((raw.iloc[:, 0] == raw.columns[0]).sum()) if n_raw else 0
    df = raw[raw.iloc[:, 0] != raw.columns[0]].copy() if n_raw else raw
    num = df[["Milliseconds", *AXES]].apply(pd.to_numeric, errors="coerce")
    ms = num["Milliseconds"].to_numpy()
    xyz = num[AXES].to_numpy()

    repeat = np.r_[False, (df.iloc[1:].to_numpy() == df.iloc[:-1].to_numpy()).all(axis=1)] if len(df) else np.array([])
    uniq = ~repeat
    ums = ms[uniq]
    dt = np.diff(ums)
    span_s = (np.nanmax(ms) - np.nanmin(ms)) / 1000 if len(ms) > 1 else 0.0
    mag = np.sqrt(np.nansum(xyz[uniq] ** 2, axis=1)) if len(df) else np.array([np.nan])

    # longest run of exact repeats
    longest = cur = 0
    for r in repeat:
        cur = cur + 1 if r else 0
        longest = max(longest, cur)

    return dict(
        columns="|".join(raw.columns), rows_raw=n_raw, embedded_header_rows=header_rows,
        first_timestamp=df.iloc[0, 0] if len(df) else None,
        last_timestamp=df.iloc[-1, 0] if len(df) else None,
        ms_span_s=round(span_s, 1),
        ms_non_decreasing=bool((np.diff(ms) >= 0).all()) if len(ms) > 1 else None,
        non_numeric_cells=int(num.isna().sum().sum()),
        exact_repeat_rows=int(repeat.sum()),
        exact_repeat_pct=round(100 * repeat.mean(), 1) if len(df) else None,
        longest_repeat_run=longest,
        unique_rows=int(uniq.sum()),
        unique_rows_per_s=round(uniq.sum() / span_s, 1) if span_s else None,
        median_dt_ms_unique=float(np.median(dt)) if len(dt) else None,
        p95_dt_ms_unique=float(np.percentile(dt, 95)) if len(dt) else None,
        gaps_over_1s=int((dt > 1000).sum()) if len(dt) else 0,
        max_gap_s=round(float(dt.max()) / 1000, 2) if len(dt) else None,
        magnitude_mean=round(float(np.nanmean(mag)), 3),
        abs_p99=round(float(np.nanpercentile(np.abs(xyz[uniq]), 99)), 3) if len(df) else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/extracted", type=Path)
    ap.add_argument("--out", default="reports/dataset_inventory.csv", type=Path)
    args = ap.parse_args()

    rows = []
    for rec, collection, folder in recording_dirs(args.raw):
        files = sorted(p.name for p in folder.iterdir())
        for sensor in ("Accelerometer", "Gyroscope"):
            path = folder / f"{sensor}.csv"
            base = dict(recording_id=rec, collection=collection, sensor=sensor,
                        other_files=";".join(f for f in files if not f.startswith(sensor)))
            if not path.exists():
                rows.append({**base, "present": False})
                continue
            info = describe(path)
            clean, rep = preprocessing.clean_sensor_stream(data_loader.read_sensor_record_csv(path))
            # genuine = time covered by samples that are neither duplicates nor stale holds
            info["frozen_seconds"] = rep.frozen_seconds
            info["genuine_seconds_est"] = round(max(info["ms_span_s"] - rep.frozen_seconds, 0.0), 1)
            rows.append({**base, "present": True, **info})

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.drop(columns=["columns", "other_files"]).to_string(index=False))


if __name__ == "__main__":
    main()
