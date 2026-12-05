"""LEGACY (pipeline v1, Nazirkar 2021): generates notebooks/legacy_nazirkar/01..07.

Kept as the record of the first model, whose labels turned out to encode moving vs
stationary (see reports/legacy_nazirkar/nazirkar_audit.json). The current notebooks are
built by scripts/build_notebooks.py. Some report paths used here moved to
reports/legacy_nazirkar/; re-executing is not needed to read the stored outputs.


Keeping notebook source here makes them reviewable in diffs and reproducible:
    python scripts/build_notebooks.py            # write + execute all
    python scripts/build_notebooks.py --no-exec  # write only
All heavy logic lives in src/ (shared with training and the app); notebooks call it and
explain it. Interpretations were written after inspecting the executed outputs.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "legacy_nazirkar"

SETUP = """import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import Image, display, Markdown
from src import config, data_loader as dl, preprocessing as pp, signal_processing as sp
from src import windowing as wd, feature_extraction as fe, train, evaluate, predict, risk
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
sns.set_theme(style="whitegrid", context="notebook")
PAL = {"Normal": "#2E9E5B", "Aggressive": "#E8A317"}
%matplotlib inline
"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


# =============================================================================== 01
def nb01():
    return [
        md("""
# 01 · Data Understanding
**SmartDrive AI**: smartphone-based driving behaviour classification.

This notebook inspects the raw files **before any modelling**: the directory structure, file shapes, columns, data types, sample records, recording-level statistics, label verification, sampling frequency and initial missing values.

| Role | Dataset | Citation |
|---|---|---|
| **Labelled** (training/evaluation) | *Phone sensor data while driving a car and normal or aggressive driving behaviour classification*, v1 | Nazirkar, S. (2021), Mendeley Data, doi:10.17632/5stn873wft.1, CC BY 4.0 |
| **Unlabelled** (field data, demonstration) | *Driver Behavior Detection Using Smartphone – Dataset*, v2 | Wawage, P. & Deshpande, Y. (2022), Mendeley Data, doi:10.17632/9vr83n7z5j.2; *Data in Brief* 41:107992, CC BY 4.0 |

Why two datasets: the Wawage dataset, the originally proposed primary source, ships **no behaviour labels** (`reports/dataset_feasibility_report.md`, §4).
"""),
        code(SETUP),
        md("## 1. Directory inspection"),
        code("""
def tree(root, max_depth=3):
    rows = []
    for p in sorted(root.rglob("*")):
        depth = len(p.relative_to(root).parts)
        if depth <= max_depth and p.is_dir():
            files = [f for f in p.iterdir() if f.is_file()]
            rows.append(dict(folder=str(p.relative_to(root)), files=len(files),
                             size_MB=round(sum(f.stat().st_size for f in files) / 1e6, 2)))
    return pd.DataFrame(rows)

print("Labelled dataset:", sorted(f.name for f in config.NAZIRKAR_DIR.iterdir()))
t = tree(config.WAWAGE_DIR)
print(f"Field dataset: {len(t)} folders, {t.files.sum()} files")
t[t.files > 0].head(40)
"""),
        md("""
**Interpretation.** The labelled dataset has three CSVs: two trip recordings and one merged file with a `label` column. The field dataset has 12 top-level `Day-*` archives (byte-identical copies of folders inside `Daywise data`, verified with `diff -r` in Phase 0), 16 `Daywise data` folders and 7 `Driver-*` folders. Each folder holds one CSV per sensor.
"""),
        md("## 2. Labelled dataset: shapes, columns, data types, sample records"),
        code("""
trip_files = {f: pd.read_csv(config.NAZIRKAR_DIR / f) for f in dl.NAZIRKAR_TRIP_FILES}
merged = pd.read_csv(config.NAZIRKAR_DIR / dl.NAZIRKAR_MERGED_FILE)
for name, df in {**trip_files, dl.NAZIRKAR_MERGED_FILE: merged}.items():
    print(f"{name}: shape={df.shape}")
print()
print(trip_files["1_20210317_184512.csv"].dtypes)
trip_files["1_20210317_184512.csv"].head()
"""),
        code("""
print(merged.dtypes); merged.head()
"""),
        md("""
**Interpretation.** The trip files store GPS (`Longitude, Latitude, Speed, Distance, Heading`), a clock `Time` (`HH-MM-SS`, **1-second resolution**), linear acceleration `Acc X/Y/Z` and angular velocity `gyro_x/y/z`. The merged file keeps only the six inertial channels plus `label`. GPS coordinates are personal location data: we use speed only for analysis, never display coordinates, and never use GPS as a model input.
"""),
        md("## 3. Label verification"),
        code("""
cols = ["Acc X", "Acc Y", "Acc Z", "gyro_x", "gyro_y", "gyro_z"]
f1, f2 = trip_files["1_20210317_184512.csv"], trip_files["2_20210317_171452.csv"]
for order, (a, b) in {"trip 17:14 then 18:45": (f2, f1), "trip 18:45 then 17:14": (f1, f2)}.items():
    stacked = np.vstack([a[cols].to_numpy(), b[cols].to_numpy()])
    print(f"{order}: max |difference| to merged file = {np.abs(stacked - merged[cols].to_numpy()).max():.2e}")
print("label values:", merged.label.value_counts().to_dict())
print("label change points:", (np.flatnonzero(np.diff(merged.label)) + 1).tolist())
"""),
        code("""
raw = dl.load_nazirkar()      # re-checks the alignment and raises if it fails
seg = (raw.groupby("segment_uid", sort=False)
          .agg(trip=("recording_id", "first"), label=("label", "first"), start=("clock", "first"),
               end=("clock", "last"), rows=("t", "size"), mean_speed_mps=("speed", "mean")))
seg["duration_s"] = seg.rows / 10
seg["class"] = seg.label.map(config.CLASS_NAMES)
seg.round(2)
"""),
        md("""
**Interpretation (label granularity).**
* The merged file is **exactly** the 17:14 trip followed by the 18:45 trip (differences ≈ 5e-7, i.e. rounding). The reverse order does not match. Labels can therefore be attached to the trip rows with their timestamps.
* Labels are **segment-level**: 15 change points give 16 runs. One run crosses the trip boundary, so after splitting at the boundary there are **17 segments** (9 normal, 8 aggressive) of 14–210 s. Labels are therefore assigned neither per sample independently nor per whole trip.
* Every "Normal" segment has a mean GPS speed of at most 2.2 m/s, and every "Aggressive" segment at least 4.3 m/s. This is the **speed confound**, analysed in notebooks 03 and 07.
* The labelling procedure is undocumented. We treat the labels as given and make no claims beyond them.
"""),
        md("## 4. Sampling frequency"),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (name, f) in zip(axes, trip_files.items()):
    per_sec = f.groupby("Time").size()
    per_sec.value_counts().sort_index().plot.bar(ax=ax, color="#4C72B0")
    ax.set_xlabel("Rows logged within one clock second"); ax.set_ylabel("Number of seconds")
    ax.set_title(f"{name}: rows per second (median {per_sec.median():.0f})")
plt.tight_layout(); plt.show()
"""),
        md("""
**Interpretation.** Almost every clock second contains exactly 10 rows, so the labelled data is sampled at **10 Hz**. Sub-second timestamps are reconstructed from row order (`data_loader.time_from_second_resolution`).
"""),
        code("""
recs = dl.list_wawage_recordings().set_index("recording_id")
acc_raw = dl.read_sensor_record_csv(Path(recs.loc["Driver-1", "folder"]) / "Accelerometer.csv")
dt_ms = np.diff(acc_raw.t.to_numpy()) * 1000
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(dt_ms[dt_ms < 60], bins=60, color="#8172B2")
ax.set_yscale("log"); ax.set_xlabel("Interval between consecutive rows (ms)"); ax.set_ylabel("Count (log)")
ax.set_title("Field dataset, Driver-1 accelerometer: raw row intervals")
plt.show()
print(f"share of zero intervals (duplicate rows): {np.mean(dt_ms == 0):.2%}; median non-zero interval: {np.median(dt_ms[dt_ms>0]):.0f} ms")
print(acc_raw.head())
"""),
        md("""
**Interpretation.** The field logger writes about **100 rows per second** (the paper documents 50 Hz). In about 68 % of consecutive rows (Driver-1) the millisecond counter does not advance (mostly exact duplicate rows). When it does advance, it steps by either ~10 ms or ~40–50 ms, so the *effective* sampling is irregular. Notebook 02 shows that, beyond duplicates, the values themselves are frozen for most of each recording.
"""),
        md("## 5. Recording-level statistics and initial missing values"),
        code("""
inv = pd.read_csv(config.REPORTS_DIR / "dataset_inventory.csv")
inv[inv.present][["recording_id", "collection", "sensor", "rows_raw", "ms_span_s", "exact_repeat_pct",
                  "non_numeric_cells", "frozen_seconds", "genuine_seconds_est"]]
"""),
        code("""
print("Labelled dataset missing values per column:")
print(pd.concat([f.isna().sum() for f in trip_files.values()], axis=1, keys=["trip_1845", "trip_1714"]).T)
"""),
        md("""
**Interpretation.** The labelled trips have **no missing values**. In the field dataset there are only 13 non-numeric cells, in 5 files (e.g. a truncated final line in the Day-4S and Day-4E2 gyroscope files). The serious problem there is **stale data** (`frozen_seconds`): only the first ~1–3 min of each recording is genuine.
"""),
        md("## 6. Dataset metadata table"),
        code("""
meta = pd.DataFrame([
    dict(dataset="Nazirkar 2021 (labelled)", recordings="2 trips (17:14, 18:45; 2021-03-17)", drivers="1 (not stated)",
         vehicles="1 (not stated)", phones="1 Android (dashboard, upright)", labels="binary, 17 segments",
         rate="10 Hz", accel="linear accel, m/s²", gyro="rad/s (verified, nb02)", licence="CC BY 4.0"),
    dict(dataset="Wawage 2022 (unlabelled)", recordings="16 day folders + 7 driver sessions", drivers="'3' (no mapping)",
         vehicles="Figo/Swift/Nexon (no mapping)", phones="Redmi 4 / Mi A3, flat in utility box", labels="none",
         rate="~100 Hz logging; mostly frozen", accel="raw incl. gravity, m/s²", gyro="rad/s (documented °/s)",
         licence="CC BY 4.0")])
meta.T
"""),
        md("""
## Summary
1. The labelled data: 2 trips, 10 Hz, clean, with **binary segment-level** labels attached by verified row alignment.
2. The field data: unlabelled, heavily duplicated and mostly stale, with no driver/vehicle/phone mapping.
3. The supervised task is therefore **binary Normal vs Aggressive** on 2 trips. Evaluation must be grouped by trip/segment, and the speed confound must be controlled.
"""),
    ]


# =============================================================================== 02
def nb02():
    return [
        md("""
# 02 · Data Cleaning and Preprocessing
Implements and justifies each step of `src/preprocessing.py`: missing values, duplicates, timestamps, **stale (frozen) values**, synchronisation, units, filtering, magnitudes and orientation. Processed data is saved to `data/processed/`, separately from raw data.
"""),
        code(SETUP),
        md("## A. Missing-value analysis"),
        code("""
raw = dl.load_nazirkar()
print("Labelled: missing cells per column ->", raw[config.SENSOR_COLS + ["speed"]].isna().sum().to_dict())
inv = pd.read_csv(config.REPORTS_DIR / "dataset_inventory.csv")
print(inv[inv.non_numeric_cells > 0][["recording_id", "sensor", "non_numeric_cells"]])
"""),
        md("""
The labelled trips have no missing readings. The field files have 13 non-numeric cells in 5 of the 46 sensor files (malformed rows such as truncated final lines); these rows are dropped. No value is ever replaced by zero. Small gaps (≤ 0.5 s) are interpolated on the resampling grid, and longer gaps split a recording into separate segments.
"""),
        md("## B. Duplicates and C. stale (frozen) values"),
        code("""
recs = dl.list_wawage_recordings().set_index("recording_id")
acc_raw, gyr_raw = dl.load_wawage_recording(recs.loc["Driver-1", "folder"])
clean, rep = pp.clean_sensor_stream(acc_raw)
print(json.dumps(rep.as_dict(), indent=1))
"""),
        code("""
s = acc_raw[acc_raw.t < 300]
mask = pp.frozen_mask(s.t.to_numpy(), s[["x", "y", "z"]].to_numpy())
fig, ax = plt.subplots(figsize=(13, 3.8))
ax.plot(s.t, s.x, lw=0.6, color="#4C72B0", label="raw X")
ax.scatter(s.t[mask], s.x[mask], s=2, color="crimson", label="stale (held > 0.5 s)")
ax.set_xlabel("Time since recording start (s)"); ax.set_ylabel("Acceleration X (m/s²)")
ax.set_title("Field dataset Driver-1: genuine signal for ~121 s, then the logger repeats the last value")
ax.legend(); plt.show()
"""),
        md("""
**Decisions.**
* *Exact repeated rows* (same counter **and** same values) are logging artefacts, not observations: removed.
* *Rows sharing a timestamp but with different values*: averaged.
* *Stale values*: identical X/Y/Z held for > 0.5 s while the counter advances. A real MEMS sensor always shows noise, so this is a logger stall. In the field data this covers 68–93 % of the time span of each Driver session (Driver-2, a 1.6 s fragment, has none) and 67–98 % of the Daywise recordings (except the 5 s Day-3R). Those samples become **missing data** (a gap), not "perfectly still driving". Missingness is therefore **not random**: it is concentrated after the first ~1–3 minutes of every recording. The labelled trips contain no stale stretches.
"""),
        md("## D. Timestamp processing"),
        code("""
for rid, g in raw.groupby("recording_id"):
    dt = np.diff(g.t.to_numpy())
    print(f"{rid}: {len(g)} rows, monotonic={bool((dt > 0).all())}, dt median={np.median(dt):.3f}s, "
          f"seconds with ≠10 rows={(g.groupby('clock').size() != 10).sum()}")
proc, prep = pp.prepare_labelled(raw)
print({k: (v["grid_points"], v["valid_points"], v["segments"]) for k, v in prep.items()})
"""),
        md("""
Labelled trips: the clock is monotonic. The few seconds with fewer or more than 10 rows give slightly uneven spacing, which the 10 Hz bin-averaging grid absorbs. Both trips map to a single gap-free segment (7,621 and 6,669 grid points).
"""),
        md("## E. Sensor synchronisation (field dataset)"),
        code("""
sync, srep = pp.synchronize_streams(acc_raw, gyr_raw)
print({k: srep[k] for k in ["overlap_s", "grid_points", "valid_points", "valid_fraction", "segments"]})
rows = []
for rid in ["Driver-1", "Driver-3", "Driver-4", "Driver-5", "Driver-6", "Driver-7", "Day-3S"]:
    a, g = dl.load_wawage_recording(recs.loc[rid, "folder"])
    df, _ = pp.synchronize_streams(a, g)
    s0 = df[df.segment == 0]
    lin, _ = sp.remove_gravity(s0[config.ACC_COLS].to_numpy(), 10)
    am = np.linalg.norm(lin, axis=1); gm = np.linalg.norm(s0[config.GYRO_COLS].to_numpy(), axis=1)
    am, gm = (am - am.mean()) / am.std(), (gm - gm.mean()) / gm.std()
    lags = np.arange(-30, 31)
    xc = [np.mean(am[max(0, l):len(am) + min(0, l)] * gm[max(0, -l):len(gm) - max(0, l)]) for l in lags]
    rows.append(dict(recording=rid, genuine_s=len(s0) / 10, best_lag_s=lags[int(np.argmax(xc))] / 10, r=max(xc)))
pd.DataFrame(rows).round(2)
"""),
        md("""
Accelerometer and gyroscope are stored in separate files, at different times and rates. They are aligned **by time** on a shared 10 Hz grid (bin averaging; `synchronize_streams`), **never by row index**: a test (`test_synchronize_uses_time_not_row_index`) shows why row-index merging would be wrong.

Both files' millisecond counters are assumed to start together. The cross-correlation between acceleration and rotation intensity supports this in 4 of 7 recordings (peak at ≤ 0.3 s, r = 0.37–0.71). In the other 3 (Driver-4, -5, -7) the peak lies at or near the edge of the ±3 s search range with r ≤ 0.38, so they are inconclusive, not contradictory.
"""),
        md("## F. Units: gyroscope rad/s check"),
        code("""
rows = []
for f in dl.NAZIRKAR_TRIP_FILES:
    t = pd.read_csv(config.NAZIRKAR_DIR / f)
    g = t.groupby("Time", sort=False).agg(Heading=("Heading", "last"), Speed=("Speed", "mean"),
                                          gx=("gyro_x", "mean"), gy=("gyro_y", "mean"), gz=("gyro_z", "mean"))
    rate = np.gradient(np.unwrap(np.deg2rad(g.Heading.to_numpy())))    # rad/s from GPS heading
    mv = g.Speed.to_numpy() > 2
    for ax in ["gx", "gy", "gz"]:
        rows.append(dict(trip=f, axis=ax, corr=np.corrcoef(g[ax][mv], rate[mv])[0, 1],
                         slope=np.polyfit(g[ax][mv], rate[mv], 1)[0]))
pd.DataFrame(rows).round(2)
"""),
        md("""
`gyro_y` tracks the GPS heading rate (|r| ≈ 0.64–0.73) with a slope of magnitude ≈ 0.6–0.9 rad/s per unit, close to 1. In °/s the slope would be ≈ 0.017. The gyroscope is therefore in **rad/s**, and the phone was upright (y = vertical/yaw axis). Accelerometer: mean ≈ 0 with |a| ≈ 1.6, so this is **linear acceleration in m/s²** (gravity already removed). The field accelerometer includes gravity (|a| ≈ 9.8), so it is removed in signal processing.
"""),
        md("## G. Orientation"),
        code("""
rows = []
for rid in ["Driver-1", "Driver-3", "Driver-4", "Driver-5", "Driver-6", "Driver-7", "Day-3S"]:
    a, g = dl.load_wawage_recording(recs.loc[rid, "folder"])
    df, _ = pp.synchronize_streams(a, g)
    _, grav = sp.remove_gravity(df[config.ACC_COLS].to_numpy(), 10)
    gm = grav.mean(axis=0)
    rows.append(dict(recording=rid, g_x=gm[0], g_y=gm[1], g_z=gm[2],
                     tilt_deg=np.degrees(np.arccos(gm[2] / np.linalg.norm(gm)))))
pd.DataFrame(rows).round(2)
"""),
        md("""
Field phones lay almost flat (gravity mostly on +z; tilt 7–11°, varying between sessions). The labelled phone stood upright on the dashboard (its yaw axis is y). Axis-wise features therefore **do not transfer** between datasets. Magnitudes |a| and |ω| do not change when the phone is rotated, so they reduce orientation dependency. They do not remove it entirely: gravity removal and mounting vibration still depend on placement. Both feature families are kept and compared in notebooks 05–06.
"""),
        md("## H. Filtering and magnitudes (overview; cutoff selection in notebook 04)"),
        code("""
g = proc[proc.recording_id == "trip_1845"].assign(segment=0)
filt = sp.process_frame(g, lowpass_cutoff_hz=config.LOWPASS_CUTOFF_HZ)
unf = sp.process_frame(g, lowpass_cutoff_hz=None)
w = (filt.t > 100) & (filt.t < 160)
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
axes[0].plot(unf.t[w], unf.ax[w], lw=0.7, alpha=0.6, label="raw (10 Hz)")
axes[0].plot(filt.t[w], filt.ax[w], lw=1.5, label=f"low-pass {config.LOWPASS_CUTOFF_HZ} Hz (zero-phase)")
axes[0].set_ylabel("Acc X (m/s²)"); axes[0].legend(); axes[0].set_title("Raw vs filtered, trip_1845, 100–160 s")
axes[1].plot(filt.t[w], filt.acc_mag[w], color="#C44E52", label="|a| = √(ax²+ay²+az²)")
axes[1].plot(filt.t[w], filt.gyro_mag[w] * 10, color="#55A868", label="|ω| × 10 (rad/s)")
axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Magnitude"); axes[1].legend()
plt.tight_layout(); plt.show()
"""),
        md("## I. Save processed data"),
        code("""
config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
proc.to_parquet(config.PROCESSED_DIR / "nazirkar_10hz.parquet", index=False)
saved = []
for rid in ["Driver-1", "Driver-3", "Driver-4", "Driver-5", "Driver-6", "Driver-7"]:
    a, g = dl.load_wawage_recording(recs.loc[rid, "folder"])
    df, _ = pp.synchronize_streams(a, g)
    df.to_parquet(config.PROCESSED_DIR / f"wawage_{rid.lower()}_10hz.parquet", index=False)
    saved.append((rid, len(df)))
print(saved)
"""),
        md("""
## Summary of preprocessing decisions
| Step | Decision | Reason |
|---|---|---|
| Missing values | drop non-numeric rows; interpolate gaps ≤ 0.5 s; split at longer gaps | never invent data across long gaps; never zero-fill |
| Duplicates | remove exact repeats; average same-time rows | logger artefacts, not observations |
| Stale values | held > 0.5 s → missing | MEMS sensors are never noise-free |
| Time base | labelled: clock + row order; field: ms counter | only sub-second sources available |
| Resampling | 10 Hz bin averaging | labelled-data rate; anti-alias decimation for faster sources |
| Synchronisation | shared time grid, both sensors valid | no row-index merging |
| Units | m/s², rad/s; deg/s converted | verified empirically |
| Gravity | removed from raw accelerometers (0.3 Hz low-pass estimate) | the labelled data is linear acceleration |
"""),
    ]


# =============================================================================== 03
def nb03():
    return [
        md("""
# 03 · Exploratory Data Analysis
EDA of the **labelled** data (processed, 10 Hz, filtered; `train.labelled_signals()`), compared with the genuine part of the field data. Each plot has units and an interpretation, and a findings summary closes the notebook.
"""),
        code(SETUP),
        code("""
raw = dl.load_nazirkar()
sig = train.labelled_signals()
sig["class"] = sig.label.map(config.CLASS_NAMES)
X10, meta10 = train.build_dataset(10, "all")
meta10["class"] = meta10.label.map(config.CLASS_NAMES)
"""),
        md("## 1–4. Dimensions, data types, missing values, duplicates"),
        code("""
print("raw labelled rows/cols:", raw.shape, "| processed:", sig.shape)
print(raw.dtypes.to_string())
print("missing cells:", int(raw[config.SENSOR_COLS].isna().sum().sum()))
print("exact duplicate rows (sensor + time):", int(raw.duplicated(subset=["recording_id", "t"] + config.SENSOR_COLS).sum()))
print("rows with sensor values identical to the previous row:", int((raw[config.SENSOR_COLS].diff().abs().sum(axis=1) == 0).sum()))
"""),
        md("The labelled data is small (14,249 rows, 2 trips), fully numeric and complete. The handful of repeated rows (identical values in consecutive rows) are negligible."),
        md("## 5. Class distribution"),
        code("""
seg = raw.groupby("segment_uid").agg(label=("label", "first"), n=("t", "size"))
cd = pd.DataFrame({
    "rows": raw.label.value_counts(), "seconds": raw.label.value_counts() / 10,
    "segments": seg.label.value_counts(), "10s windows": meta10.label.value_counts()}).rename(index=config.CLASS_NAMES)
cd["share_rows"] = (cd.rows / cd.rows.sum()).round(3)
display(cd)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
cd["seconds"].plot.bar(ax=axes[0], color=[PAL[c] for c in cd.index]); axes[0].set_ylabel("Duration (s)")
axes[0].set_title("Labelled time per class"); axes[0].tick_params(axis="x", rotation=0)
pd.crosstab(raw.recording_id, raw.label.map(config.CLASS_NAMES)).div(10).plot.bar(ax=axes[1], color=PAL)
axes[1].set_ylabel("Duration (s)"); axes[1].set_title("Per trip"); axes[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()
"""),
        md("The data is mildly imbalanced (59 % aggressive by rows) and both trips contain both classes, which makes leave-one-trip-out evaluation possible. Imbalance is handled with class weights rather than resampling."),
        md("## 6. Recording and segment durations"),
        code("""
segd = raw.groupby("segment_uid").agg(label=("label", "first"), dur=("t", lambda t: t.max() - t.min() + 0.1))
fig, ax = plt.subplots(figsize=(9, 3.5))
sns.stripplot(data=segd.assign(cls=segd.label.map(config.CLASS_NAMES)), x="dur", y="cls", hue="cls",
              palette=PAL, size=9, ax=ax, legend=False)
ax.set_xlabel("Segment duration (s)"); ax.set_ylabel(""); ax.set_title("Duration of the 17 labelled segments")
plt.show()
print("trip durations (s):", raw.groupby("recording_id").t.max().round(1).to_dict())
"""),
        md("Segments last 14–210 s, and aggressive segments are longer on average (106 s vs 65 s). With only 17 segments, the number of *independent* labelled units is very small, far fewer than the number of windows suggests."),
        md("## 7. Sampling interval distribution"),
        code("""
dt = raw.groupby("recording_id").t.diff().dropna()
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.hist(dt, bins=40, color="#4C72B0"); ax.set_xlabel("Δt between rows (s)"); ax.set_ylabel("Count")
ax.set_title("Sampling interval, labelled trips (reconstructed)"); plt.show()
print(dt.describe().round(4))
"""),
        md("Intervals concentrate at 0.1 s (10 Hz). The small spread comes from the rare seconds with 9 or 11 rows."),
        md("## 8–11. Time series: accelerometer, gyroscope, magnitudes (with labels and GPS speed)"),
        code("""
def shade(ax, d):
    for _, s in d.groupby("segment_uid"):
        if s.label.iloc[0] == 1:
            ax.axvspan(s.t.min(), s.t.max(), color=PAL["Aggressive"], alpha=0.15, lw=0)
d = sig[sig.recording_id == "trip_1714"]
fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
for c in config.ACC_COLS: axes[0].plot(d.t, d[c], lw=0.6, label=c)
axes[0].set_ylabel("Linear acc. (m/s²)"); axes[0].legend(ncol=3); axes[0].set_title("trip_1714, shaded = labelled Aggressive")
for c in config.GYRO_COLS: axes[1].plot(d.t, d[c], lw=0.6, label=c)
axes[1].set_ylabel("Angular vel. (rad/s)"); axes[1].legend(ncol=3)
axes[2].plot(d.t, d.acc_mag, lw=0.6, color="#C44E52", label="|a|"); axes[2].plot(d.t, d.gyro_mag * 10, lw=0.6, color="#55A868", label="|ω|×10")
axes[2].set_ylabel("Magnitude"); axes[2].legend()
axes[3].plot(d.t, d.speed, color="k"); axes[3].set_ylabel("GPS speed (m/s)"); axes[3].set_xlabel("Time since trip start (s)")
for ax in axes: shade(ax, d)
plt.tight_layout(); plt.show()
"""),
        md("""
**Interpretation.** Aggressive-labelled segments coincide with larger acceleration and rotation magnitudes. They also coincide almost exactly with the periods when the car is **moving** (bottom panel): "Normal" segments are mostly at 0 m/s. Sensor intensity therefore separates the labels, but we cannot tell whether it reflects driving style or simply motion. This is the central threat to validity, quantified in notebook 07. The pattern is visible in this trip; claims about aggressive driving in general are not made.
"""),
        md("## 12–15. Distributions by class: histograms, boxplots, violins"),
        code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, c, u in zip(axes, ["acc_mag", "gyro_mag", "jerk_mag"], ["m/s²", "rad/s", "m/s³"]):
    sns.histplot(data=sig, x=c, hue="class", palette=PAL, bins=60, stat="density", common_norm=False,
                 element="step", ax=ax, log_scale=(False, True))
    ax.set_xlabel(f"{c} ({u})"); ax.set_title(f"{c} per sample, by class")
plt.tight_layout(); plt.show()
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, c, u in zip(axes, ["acc_mag__std", "gyro_mag__mean", "jerk_mag__mean"], ["m/s²", "rad/s", "m/s³"]):
    sns.boxplot(data=pd.concat([X10, meta10], axis=1), x="class", y=c, hue="class", palette=PAL, ax=ax, legend=False)
    ax.set_ylabel(f"{c} ({u})"); ax.set_xlabel(""); ax.set_title(f"10 s window feature: {c}")
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(figsize=(8, 3.8))
sns.violinplot(data=pd.concat([X10, meta10], axis=1), x="recording_id", y="acc_mag__mean", hue="class",
               palette=PAL, split=True, inner="quart", ax=ax)
ax.set_ylabel("Window mean |a| (m/s²)"); ax.set_xlabel("Trip"); ax.set_title("Mean acceleration magnitude per 10 s window")
plt.show()
"""),
        code("""
sig.groupby("class")[["acc_mag", "gyro_mag", "jerk_mag"]].describe().T.round(3)
"""),
        md("Median |a| is 0.37 m/s² for Normal vs 1.27 m/s² for Aggressive, and |ω| 0.021 vs 0.111 rad/s. The distributions overlap but are clearly shifted, and the shift is consistent in both trips (violin plot)."),
        md("## 16. Correlation heatmap"),
        code("""
cm = sig[config.SENSOR_COLS + ["acc_mag", "gyro_mag", "jerk_mag", "speed", "label"]].corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
ax.set_title("Pearson correlation, labelled samples (10 Hz)"); plt.show()
"""),
        md("Individual axes are only weakly correlated with each other (|r| ≤ 0.45, the largest being gy–gz). The magnitudes correlate with the label, and so does **speed**: a model never sees speed, but the label is entangled with it."),
        md("## 17. Outlier analysis"),
        code("""
rows = []
for c in ["acc_mag", "gyro_mag", "jerk_mag"]:
    q1, q3 = np.percentile(sig[c], [25, 75]); hi = q3 + 1.5 * (q3 - q1)
    o = sig[c] > hi
    rows.append(dict(signal=c, iqr_upper_fence=hi, outlier_share=o.mean(),
                     share_in_normal=o[sig.label == 0].mean(), share_in_aggressive=o[sig.label == 1].mean(),
                     max=sig[c].max()))
pd.DataFrame(rows).round(3)
"""),
        md("By the 1.5·IQR rule about 5.5 % of samples are 'outliers', and **over 90 % of them fall in aggressive segments** (≈9 % of aggressive vs ≤ 2 % of normal samples). These high values are plausibly the very events of interest (hard braking, bumps), not sensor errors, so they are **kept**. Tree models and standardised linear models tolerate them, and robust statistics (median, IQR) are included among the features."),
        md("## 18–19. Class-wise and trip-wise comparison (driver-wise not possible)"),
        code("""
sig.groupby(["recording_id", "class"])[["acc_mag", "gyro_mag", "jerk_mag", "speed"]].mean().round(3)
"""),
        md("Only one driver is present, so **driver-wise comparison is not supported**; trips are the only grouping. The Normal-segment intensity differs between trips (|a| 0.69 vs 0.33 m/s²), reflecting more moving time in trip_1714's Normal segments. This variation is why leave-one-trip-out scores differ between folds."),
        md("## 20. Device / dataset comparison (field data, unlabelled)"),
        code("""
rows = []
for rid in ["driver-1", "driver-3", "driver-4", "driver-5", "driver-6", "driver-7"]:
    df = pd.read_parquet(config.PROCESSED_DIR / f"wawage_{rid}_10hz.parquet")
    s = sp.process_frame(df, accel_includes_gravity=True)
    rows.append(s.assign(source=f"Wawage {rid}")[["source", "acc_mag", "gyro_mag"]])
comp = pd.concat(rows + [sig.assign(source="Nazirkar " + sig["class"])[["source", "acc_mag", "gyro_mag"]]])
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, c, u in zip(axes, ["acc_mag", "gyro_mag"], ["m/s²", "rad/s"]):
    sns.boxplot(data=comp, y="source", x=c, ax=ax, showfliers=False, color="#9ecae1")
    ax.set_xlabel(f"{c} ({u})"); ax.set_ylabel(""); ax.set_title(f"{c}: labelled data vs field sessions (genuine part)")
plt.tight_layout(); plt.show()
"""),
        md("The genuine part of the field sessions (first ~2 min of each) shows intensities similar to or below the labelled **Normal** class. Driver-6 is almost motionless. Different phones, mounts (flat in a utility box vs upright on a dashboard) and vehicles produce a **domain shift**, so field predictions are unvalidated demonstrations."),
        md("## Interactive view (Plotly)"),
        code("""
import plotly.graph_objects as go
d = sig[sig.recording_id == "trip_1845"]
fig = go.Figure()
fig.add_scatter(x=d.t, y=d.acc_mag, name="|a| (m/s²)", line=dict(width=1))
fig.add_scatter(x=d.t, y=d.speed, name="GPS speed (m/s)", yaxis="y2", line=dict(width=1, color="black"))
for _, s in d.groupby("segment_uid"):
    if s.label.iloc[0] == 1:
        fig.add_vrect(x0=s.t.min(), x1=s.t.max(), fillcolor=PAL["Aggressive"], opacity=0.15, line_width=0)
fig.update_layout(title="trip_1845: |a| and speed (shaded = labelled Aggressive)", xaxis_title="Time (s)",
                  yaxis_title="|a| (m/s²)", yaxis2=dict(overlaying="y", side="right", title="speed (m/s)"), height=380)
fig.show()
"""),
        md("""
## EDA findings summary
1. **Small**: 2 trips, 17 labelled segments, ~24 min in total. The number of independent units is small.
2. **Separable by intensity**: aggressive segments have ~3–5× higher median |a|, |ω| and jerk.
3. **Confounded with motion**: normal segments are mostly stationary, so intensity differences may reflect moving vs stopped rather than driving style. The models must be tested on moving-only data (notebook 07).
4. **Outliers are informative**, concentrated in aggressive segments, and kept.
5. **Orientation and devices differ** between datasets, which favours orientation-invariant magnitude features for deployment.
6. Mild imbalance (59/41) is handled by class weights.
"""),
    ]


# =============================================================================== 04
def nb04():
    return [
        md("""
# 04 · Signal Processing and Windowing
Choice of the low-pass cutoff, gravity removal, derived signals and sliding-window segmentation (`src/signal_processing.py`, `src/windowing.py`).
"""),
        code(SETUP),
        code("raw = dl.load_nazirkar()\nproc, _ = pp.prepare_labelled(raw)"),
        md("## 1. Spectra: where is the signal energy?"),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
rows = []
for c in config.SENSOR_COLS:
    f, p = sp.power_spectrum(proc[c].to_numpy(), config.TARGET_HZ)
    (axes[0] if c in config.ACC_COLS else axes[1]).semilogy(f, p, label=c)
    rows.append(dict(signal=c, peak_hz=f[1:][np.argmax(p[1:])], power_above_2hz=p[f > 2].sum() / p.sum()))
for ax, t, u in zip(axes, ["Linear acceleration", "Angular velocity"], ["(m/s²)²/Hz", "(rad/s)²/Hz"]):
    ax.axvline(config.LOWPASS_CUTOFF_HZ, color="k", ls="--", lw=1); ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(f"PSD {u}"); ax.set_title(f"Welch PSD, labelled data: {t}"); ax.legend()
plt.tight_layout(); plt.show()
pd.DataFrame(rows).round(3)
"""),
        md("Dominant frequencies lie between 0.04 and 1.3 Hz, the range of vehicle manoeuvres (accelerating, braking, turning). Still, 19–45 % of the power lies above 2 Hz (engine/road vibration and noise, partly aliased at 10 Hz sampling). Because a cutoff could remove useful content, it is chosen **experimentally** below."),
        md("## 2. Filter design and raw vs filtered"),
        code("""
from scipy.signal import butter, freqz
b, a = butter(config.FILTER_ORDER, config.LOWPASS_CUTOFF_HZ / (config.TARGET_HZ / 2))
w, h = freqz(b, a, worN=512, fs=config.TARGET_HZ)
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
axes[0].plot(w, np.abs(h) ** 2, label="single pass"); axes[0].plot(w, np.abs(h) ** 4, label="filtfilt (zero-phase)")
axes[0].set_xlabel("Frequency (Hz)"); axes[0].set_ylabel("Power gain"); axes[0].legend()
axes[0].set_title(f"Butterworth order {config.FILTER_ORDER}, cutoff {config.LOWPASS_CUTOFF_HZ} Hz")
d = proc[(proc.recording_id == "trip_1714") & proc.t.between(300, 330)]
axes[1].plot(d.t, d.ay, lw=0.8, alpha=0.6, label="raw")
for cut in [1.0, 2.0, 4.0]:
    axes[1].plot(d.t, sp.butter_lowpass(d.ay.to_numpy(), cut, 10), lw=1.3, label=f"{cut} Hz")
axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Acc Y (m/s²)"); axes[1].legend(); axes[1].set_title("Effect of cutoff")
plt.tight_layout(); plt.show()
"""),
        md("Zero-phase filtering (`filtfilt`) does not shift events in time. A 1 Hz cutoff visibly blunts sharp peaks, 4 Hz keeps most of the vibration, and 2 Hz is a compromise."),
        md("## 3. Cutoff experiment (selection on validation only)"),
        code("""
cut = pd.read_csv(config.REPORTS_DIR / "lowpass_cutoff_experiment.csv")
display(cut.round(3))
cut.groupby("cutoff")[["val_macro_f1", "test_macro_f1"]].mean().round(3)
"""),
        md("""
Protocol: nested leave-one-trip-out with segment-grouped inner CV, Logistic Regression and Random Forest, 5 and 10 s windows, orientation-invariant features. Validation macro-F1 varies only between **0.863 and 0.881** across cutoffs, a smaller difference than the variation between folds. The cutoff does not materially change what the models learn. We keep **2 Hz**:
1. Its validation score is within 0.006 of the best.
2. It keeps the dominant manoeuvre frequencies.
3. It suppresses device-specific vibration, which matters when transferring to other phones.

The unfiltered variant happens to score best on the *test* trips (0.808). Choosing it for that reason would use the test set for selection, so we don't.
"""),
        md("## 4. Gravity removal (field data / raw accelerometers)"),
        code("""
df = pd.read_parquet(config.PROCESSED_DIR / "wawage_driver-1_10hz.parquet")
lin, grav = sp.remove_gravity(df[config.ACC_COLS].to_numpy(), 10)
fig, ax = plt.subplots(figsize=(13, 3.5))
ax.plot(df.t, df.az, lw=0.6, label="raw az (includes gravity)")
ax.plot(df.t, grav[:, 2], lw=1.5, label=f"gravity estimate ({config.GRAVITY_CUTOFF_HZ} Hz low-pass)")
ax.plot(df.t, lin[:, 2], lw=0.6, label="linear az = raw − gravity")
ax.set_xlabel("Time (s)"); ax.set_ylabel("m/s²"); ax.legend(); ax.set_title("Gravity removal, field Driver-1 (genuine part)")
plt.show()
"""),
        md("The labelled model was trained on linear acceleration, so raw accelerometer input must have gravity removed in exactly the same way at inference (`predict.process_trip` detects gravity automatically: median |a| between 8 and 11.8 m/s²)."),
        md("## 5. Sliding windows"),
        code("""
sig = train.labelled_signals()
rows = []
for w in config.WINDOW_SIZES_S:
    cfg = wd.WindowConfig(w)
    win = wd.make_windows(sig, cfg, ["recording_id", "segment", "segment_uid"])
    rows.append(dict(window_s=w, samples=cfg.size, step=cfg.step, windows=len(win),
                     normal=(win.label == 0).sum(), aggressive=(win.label == 1).sum()))
display(pd.DataFrame(rows))
win = wd.make_windows(sig, wd.WindowConfig(10), ["recording_id", "segment", "segment_uid"])
win.head()
"""),
        code("""
d = sig[sig.recording_id == "trip_1845"]
w = win[(win.recording_id == "trip_1845") & (win.t_start < 260)]
fig, ax = plt.subplots(figsize=(13, 3.5))
ax.plot(d.t[d.t < 260], d.acc_mag[d.t < 260], color="grey", lw=0.6)
for i, r in enumerate(w.itertuples()):
    ax.hlines(-0.3 - 0.25 * (i % 2), r.t_start, r.t_end, color=PAL[config.CLASS_NAMES[r.label]], lw=4)
for _, s in d[d.t < 260].groupby("segment_uid"):
    ax.axvline(s.t.min(), color="k", ls=":", lw=1)
ax.set_xlabel("Time (s)"); ax.set_ylabel("|a| (m/s²)")
ax.set_title("10 s windows with 50 % overlap, cut inside labelled segments (dotted lines = segment boundaries)")
plt.show()
"""),
        md("""
**Window labelling and leakage.**
* At 10 Hz: 2 s = 20, 3 s = 30, 5 s = 50 and 10 s = 100 samples, with step = half a window (50 % overlap).
* Windows are cut **inside** each labelled segment, so a window never mixes two labels. Each window inherits its segment's label, with provenance recorded (`label_provenance`). The tail of a segment shorter than one window is dropped.
* Consecutive windows share 50 % of their samples. If windows from one segment fell in both training and test sets, the model would be tested on data it had partly seen. Every split is therefore made by **trip** (outer) or **segment** (inner) *before* windows are used, never by random window.
* On uploaded trips the window class is a **prediction**, not ground truth.
"""),
    ]


# =============================================================================== 05
def nb05():
    return [
        md("""
# 05 · Feature Extraction and Selection
Definitions, documentation table, distributions, correlation, and selection experiments evaluated with the leakage-free protocol.
"""),
        code(SETUP),
        md("""
## 1. Definitions
For a window $x_1..x_N$:
$\\mu=\\frac1N\\sum x_i$, $\\sigma^2=\\frac1N\\sum (x_i-\\mu)^2$, $\\sigma=\\sqrt{\\sigma^2}$, $RMS=\\sqrt{\\frac1N\\sum x_i^2}$, $E=\\frac1N\\sum x_i^2$,
$IQR=Q_3-Q_1$, skewness $=E[(x-\\mu)^3]/\\sigma^3$, excess kurtosis $=E[(x-\\mu)^4]/\\sigma^4-3$, range $=\\max-\\min$.
Magnitudes: $A=\\sqrt{a_x^2+a_y^2+a_z^2}$, $G=\\sqrt{g_x^2+g_y^2+g_z^2}$. Jerk $J(t)=\\frac{a(t)-a(t-\\Delta t)}{\\Delta t}$ (m/s³). Signal magnitude area $SMA=\\frac1N\\sum(|a_x|+|a_y|+|a_z|)$.

The 12 statistics are computed on 9 signals (6 axes + 3 magnitudes), plus 2 SMA features, giving **110 features** (`all`). The **36** features of the three magnitude signals form the `orientation_invariant` set.

*Gravity:* all features use **linear** acceleration (gravity removed), because gravity's projection depends only on how the phone is tilted, not on driving.
"""),
        code("""
doc = fe.feature_documentation()
doc.to_csv(config.REPORTS_DIR / "feature_documentation.csv", index=False)
print(len(doc), "features;", int(doc.orientation_invariant.sum()), "orientation-invariant")
doc.iloc[list(range(0, 12)) + [96, 97, 108, 109]]
"""),
        md("## 2. Feature dataset generation"),
        code("""
config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
for w in config.WINDOW_SIZES_S:
    X, meta = train.build_dataset(w, "all")
    pd.concat([meta, X], axis=1).to_parquet(config.FEATURES_DIR / f"nazirkar_features_{w}s.parquet", index=False)
    print(f"{w:>2}s windows -> {X.shape}, NaN={int(X.isna().sum().sum())}")
X, meta = train.build_dataset(10, "all")
meta["class"] = meta.label.map(config.CLASS_NAMES)
"""),
        md("## 3. Feature distributions by class (10 s windows)"),
        code("""
from scipy.stats import mannwhitneyu
inv = fe.feature_names("orientation_invariant")
eff = []
for c in inv:
    a, b = X.loc[meta.label == 0, c], X.loc[meta.label == 1, c]
    u = mannwhitneyu(a, b).statistic
    eff.append(dict(feature=c, auc_like=max(u, len(a) * len(b) - u) / (len(a) * len(b))))
eff = pd.DataFrame(eff).sort_values("auc_like", ascending=False)
display(eff.head(10).round(3))
top = eff.feature.head(6).tolist()
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, c in zip(axes.flat, top):
    sns.histplot(data=pd.concat([X, meta], axis=1), x=c, hue="class", palette=PAL, element="step",
                 stat="density", common_norm=False, ax=ax)
    ax.set_title(c)
plt.suptitle("Most class-separating orientation-invariant features (10 s windows)"); plt.tight_layout(); plt.show()
"""),
        md("Single features already separate the labels well (rank-AUC up to 0.95, `auc_like`): window intensity of |a|, |ω| and jerk. As notebook 07 shows, the same intensity also separates *moving* from *stopped*."),
        md("## 4. Correlation and redundancy"),
        code("""
C = X[inv].corr()
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(C, cmap="vlag", center=0, ax=ax, xticklabels=True, yticklabels=True)
ax.set_title("Correlation of the 36 orientation-invariant features (10 s windows)"); plt.show()
upper = C.where(np.triu(np.ones(C.shape, bool), 1)).abs().stack().dropna()
print(f"pairs with |r| > 0.95: {(upper > 0.95).sum()} of {len(upper)}")
"""),
        md("Many features are near-duplicates by construction (std vs var, RMS vs energy, mean vs median of |a|). Rather than dropping them blindly, the experiment below checks whether removing them **changes model performance**."),
        md("## 5. Feature selection experiments (inside the pipeline: no leakage)"),
        code("""
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

class CorrelationFilter(BaseEstimator, TransformerMixin):
    \"\"\"Drop a feature if |r| > threshold with an earlier kept feature (fit on training data only).\"\"\"
    def __init__(self, threshold=0.95): self.threshold = threshold
    def fit(self, X, y=None):
        C = np.abs(np.corrcoef(np.asarray(X, float), rowvar=False)); keep = []
        for j in range(C.shape[0]):
            if all(C[j, k] <= self.threshold for k in keep): keep.append(j)
        self.keep_ = np.array(keep); return self
    def transform(self, X): return np.asarray(X)[:, self.keep_]

def lr(*steps): return Pipeline([("scale", StandardScaler()), *steps,
                                 ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))])
variants = {
    "all 110": ("all", lr(), {}),
    "invariant 36": ("orientation_invariant", lr(), {}),
    "invariant + corr<0.95": ("orientation_invariant", lr(("sel", CorrelationFilter(0.95))), {}),
    "invariant + SelectKBest(10)": ("orientation_invariant", lr(("sel", SelectKBest(f_classif, k=10))), {}),
    "invariant + SelectKBest(5)": ("orientation_invariant", lr(("sel", SelectKBest(f_classif, k=5))), {}),
}
rows = []
for name, (fs, pipe, _) in variants.items():
    Xv, mv = train.build_dataset(10, fs); y = mv.label.values
    vals, yt, pp_ = [], [], []
    for trip in mv.recording_id.unique():
        tr, te = (mv.recording_id != trip).values, (mv.recording_id == trip).values
        gs = GridSearchCV(clone(pipe), {"clf__C": [0.01, 0.1, 1, 10]}, scoring="f1_macro",
                          cv=train.inner_cv(mv.segment_uid.values[tr], y[tr]), n_jobs=-1)
        gs.fit(Xv[tr], y[tr], groups=mv.segment_uid.values[tr]); vals.append(gs.best_score_)
        p = gs.predict_proba(Xv[te])[:, 1]; yt += list(y[te]); pp_ += list(p)
    m = evaluate.compute_metrics(yt, (np.array(pp_) >= 0.5).astype(int), pp_)
    rows.append(dict(variant=name, val_macro_f1=np.mean(vals), test_macro_f1=m["macro_f1"], test_auc=m["roc_auc"]))
sel = pd.DataFrame(rows).round(3); sel.to_csv(config.REPORTS_DIR / "feature_selection_experiment.csv", index=False); sel
"""),
        md("""
**Interpretation.** With Logistic Regression on 10 s windows, the validation macro-F1 of the variants lies within about ±0.03 of each other. Removing correlated features or keeping only the top-k does not clearly help, and L2 regularisation already handles the redundancy. We therefore keep the full **36-feature orientation-invariant set** for the deployed model. It is interpretable and robust to phone orientation, and correlated features are not removed without evidence. The model comparison in notebook 06 also includes the 110-feature set.
"""),
    ]


# =============================================================================== 06
def nb06():
    return [
        md("""
# 06 · Model Training
Five algorithms, hyperparameter tuning and the leakage-free protocol (`src/train.py`). The full grid (5 models × 4 window sizes × 2 feature sets × 2 outer folds) is produced by `python -m src.train`; this notebook explains it, re-runs one configuration live, and loads the saved results.
"""),
        code(SETUP),
        md("""
## 1. Algorithms

**Logistic Regression.** Models $P(y=1\\mid x)=\\sigma(w^\\top x+b)$ with $\\sigma(z)=1/(1+e^{-z})$. It minimises the regularised cross-entropy $-\\sum[y\\log p+(1-y)\\log(1-p)]+\\frac{1}{2C}\\lVert w\\rVert^2$ and gives a linear decision boundary. Features are standardised, and smaller $C$ means stronger regularisation.

**K-Nearest Neighbours.** Predicts the majority (or distance-weighted) class among the $k$ training windows closest in Euclidean distance $d(x,x')=\\sqrt{\\sum_j (x_j-x'_j)^2}$. It needs standardisation and has no training phase, so prediction cost grows with the data.

**Support Vector Machine (RBF).** Finds the maximum-margin boundary: minimise $\\frac12\\lVert w\\rVert^2 + C\\sum\\xi_i$ subject to $y_i(w^\\top\\phi(x_i)+b)\\ge1-\\xi_i$, with kernel $K(x,x')=\\exp(-\\gamma\\lVert x-x'\\rVert^2)$. Probabilities come from Platt scaling (a sigmoid fitted on cross-validated decision values of the training data).

**Random Forest.** An ensemble of decision trees, each grown on a bootstrap sample with a random subset of features at every split (Gini impurity $1-\\sum_k p_k^2$). Predictions average the trees, which reduces variance. No scaling is needed.

**XGBoost.** Gradient-boosted trees added sequentially: $\\hat y^{(t)}=\\hat y^{(t-1)}+\\eta f_t(x)$, where each tree minimises a second-order approximation of the log-loss plus the regulariser $\\Omega(f)=\\gamma T+\\frac12\\lambda\\lVert w\\rVert^2$. Class balance comes from `scale_pos_weight` = $n_{neg}/n_{pos}$ of the training fold.

**Class imbalance (59/41):** `class_weight="balanced"` (LR, SVM, RF), `scale_pos_weight` (XGBoost) and distance weighting as an option for KNN. SMOTE is not used, because synthetic windows would interpolate between overlapping windows of the same segment.
"""),
        md("""
## 2. Split methodology
* **Outer (test)**: leave-one-trip-out. Train on trip A and test on trip B, then the reverse; each window is predicted once by a model that never saw its trip.
* **Inner (validation)**: `StratifiedGroupKFold` (4 folds) over the **labelled segments** of the training trip. `GridSearchCV` maximises macro-F1.
* All learned transforms (scaler, calibration, models) sit inside a `Pipeline`, so they are fitted on training folds only.
* **Selection** of window size, feature set and algorithm uses mean **validation** macro-F1. Test scores are reported, never used to choose.
* Driver-independent evaluation is **impossible** (one driver), and with 2 trips the outer estimate rests on 2 folds. Results describe this driver, phone and route only.
"""),
        md("## 3. Live run: 10 s windows, orientation-invariant features"),
        code("""
folds_live, preds_live = train.run_experiments(window_sizes=[10], feature_sets=["orientation_invariant"], verbose=False)
folds_live[["model", "test_trip", "val_macro_f1", "train_macro_f1", "best_params"]].round(3)
"""),
        md("""
**Interpretation.** When the model is trained on trip_1845 (test = trip_1714), the inner segment-grouped validation is almost perfect (macro-F1 ≈ 0.97–1.00). In trip_1845, the Normal segments are nearly all stationary (mean speed 0.03–1.3 m/s) and the Aggressive ones are all moving, so separating them is easy. Trained on trip_1714, whose Normal segments include more movement (up to 2.2 m/s), the validation drops to 0.74–0.80. The mean validation score of 0.90 therefore averages an easy fold and a hard one, and the test trip is harder still for the model trained on the easy trip.
"""),
        md("## 4. Full grid results (from `python -m src.train`)"),
        code("""
folds = pd.read_csv(config.REPORTS_DIR / "model_results_by_fold.csv")
summary = pd.read_csv(config.REPORTS_DIR / "model_results.csv")
pv = summary.pivot_table(index=["feature_set", "window_s"], columns="model", values="val_macro_f1").round(3)
display(Markdown("**Validation macro-F1 (inner CV, mean of the 2 outer folds)**")); display(pv)
display(Markdown("**Test macro-F1 (pooled leave-one-trip-out)**"))
summary.pivot_table(index=["feature_set", "window_s"], columns="model", values="test_macro_f1").round(3)
"""),
        code("Image(str(config.FIGURES_DIR / 'window_size_effect.png'))"),
        md("""
**Interpretation.**
* Longer windows give higher validation scores: 10 s windows average out short fluctuations, and the labels describe minute-long segments.
* All five algorithms land within a few points of each other on test (macro-F1 ≈ 0.77–0.84). A stronger learner brings no consistent gain, which is consistent with a simple, intensity-driven decision rule.
* Training macro-F1 of 1.0 for KNN and XGBoost (and for Random Forest on one fold) against ~0.8 on test indicates over-fitting by the flexible models; Logistic Regression (train 0.93) over-fits least.
"""),
        md("## 5. Final model selection"),
        code("""
bundle = predict.load_bundle()
print(json.dumps(bundle["training_config"], indent=1, default=str))
"""),
        md("""
The highest validation macro-F1 within the orientation-invariant set belongs to **Logistic Regression on 10 s windows** (0.901; the best overall, with all 110 features, is 0.906). It was refit on both trips, with $C$ re-tuned by segment-grouped CV over all 17 segments. The chosen $C = 0.01$ means **strong regularisation**, consistent with the small number of independent segments. A linear model is also the most transparent choice for explanation in the GUI.
"""),
        md("## 6. Why random splitting would mislead"),
        code("""
a = json.load(open(config.REPORTS_DIR / "analysis_results.json"))
pd.DataFrame({"leaky random 5-fold over windows": a["leaky_random_split"],
              "leave-one-trip-out (correct)": a["proper_leave_one_trip_out"]}).loc[
    ["accuracy", "macro_f1", "balanced_accuracy", "roc_auc"]].round(3)
"""),
        md("Randomly shuffling overlapping windows puts near-copies of test windows into training and inflates macro-F1 from **0.79 to 0.88** (AUC from 0.86 to 0.96). This is why every reported score uses group-aware splits."),
    ]


# =============================================================================== 07
def nb07():
    return [
        md("""
# 07 · Model Evaluation, Validity Analysis and Explainability
All values come from real held-out predictions (`reports/test_predictions.parquet`). Test metrics are pooled over the two leave-one-trip-out folds.

**Positive class = Aggressive.**
* **TP**: an aggressive window predicted aggressive.
* **FP**: a normal window predicted aggressive (false alarm).
* **TN**: a normal window predicted normal.
* **FN**: an aggressive window predicted normal (a missed aggressive period). For a safety-oriented tool this is the costlier error, so we look at **Aggressive recall** = TP/(TP+FN).

Other metrics:
* Precision = TP/(TP+FP); F1 = 2PR/(P+R).
* Macro-F1 is the unweighted mean of the per-class F1; weighted-F1 weights each class by its support.
* Balanced accuracy is the mean of the per-class recalls.
* ROC-AUC is the probability that a random aggressive window scores higher than a random normal one.
"""),
        code(SETUP),
        code("""
summary = pd.read_csv(config.REPORTS_DIR / "model_results.csv")
preds = pd.read_parquet(config.REPORTS_DIR / "test_predictions.parquet")
a = json.load(open(config.REPORTS_DIR / "analysis_results.json"))
sel = a["selection"]; W, FS = sel["window_s"], sel["feature_set"]
cols = ["model", "train_macro_f1", "val_macro_f1", "test_accuracy", "test_precision_aggressive", "test_recall_aggressive",
        "test_f1_aggressive", "test_recall_normal", "test_macro_f1", "test_weighted_f1", "test_balanced_accuracy",
        "test_roc_auc", "test_macro_f1_folds"]
tbl = summary[(summary.window_s == W) & (summary.feature_set == FS)][cols]
display(Markdown(f"**Model comparison: {W:g} s windows, {FS} features (train / validation / test clearly separated)**"))
tbl.round(3)
"""),
        code("Image(str(config.FIGURES_DIR / 'model_comparison.png'))"),
        code("Image(str(config.FIGURES_DIR / 'classwise_precision_recall.png'))"),
        code("Image(str(config.FIGURES_DIR / 'confusion_matrices.png'))"),
        code("Image(str(config.FIGURES_DIR / 'roc_curves.png'))"),
        code("print(a['classification_report'])"),
        md("""
**Interpretation.**
* On held-out trips the selected Logistic Regression reaches **accuracy 0.803, macro-F1 0.791, ROC-AUC 0.856**, with aggressive recall **0.860** (135 of 157 aggressive windows found; 22 FN) and 29 false alarms among 102 normal windows.
* KNN has the highest test macro-F1 (0.838) but a lower validation score and a large difference between the two trips (0.76 vs 0.93); it was not selected because selection uses validation.
* Per-trip macro-F1 varies by up to ±0.09 depending on which trip is held out, so differences of a few points between models are **not meaningful** with 2 folds.
"""),
        md("## Validity check 1: a GPS-speed-only baseline"),
        code("""
b = a["speed_only_baseline"]; p = a["proper_leave_one_trip_out"]
pd.DataFrame({"speed-only logistic regression (1 feature)": b, f"selected model ({sel['model']}, inertial only)": p}).loc[
    ["accuracy", "macro_f1", "balanced_accuracy", "recall_aggressive", "roc_auc"]].round(3)
"""),
        md("A one-feature model using only **mean GPS speed** (macro-F1 **0.843**, AUC 0.901) beats every inertial model. The labels are largely predictable from whether, and how fast, the car is moving."),
        md("## Validity check 2: performance when the car is moving"),
        code("Image(str(config.FIGURES_DIR / 'speed_confound.png'))"),
        code("""
mo = a["moving_only"]; mt = a["moving_only_training"]
print(f"Selected model on test windows with speed > {config.MOVING_SPEED_THRESHOLD} m/s: n={mo['n']}, "
      f"share aggressive={mo['share_aggressive']:.2f}, macro-F1={mo['macro_f1']:.3f}, "
      f"balanced acc={mo['balanced_accuracy']:.3f}, AUC={mo['roc_auc']:.3f}")
print("Moving-only windows per trip:", mt["moving_windows_per_trip_and_label"])
pd.DataFrame({m: mt[m] for m in ["LogisticRegression", "RandomForest"]}).loc[
    ["macro_f1", "balanced_accuracy", "roc_auc", "recall_normal", "recall_aggressive"]].round(3)
"""),
        code("""
summary.groupby("feature_set")[["moving_macro_f1", "moving_roc_auc"]].describe().round(3)
"""),
        md("""
**This is the most important result of the project.**
* Restricted to windows where the car is moving, the selected model falls to **macro-F1 0.48 / AUC 0.48**, i.e. chance level. Across all 40 configurations the moving-only AUC stays at or below ~0.56.
* Even models **trained and tested only on moving windows** (2 s windows, the only size with enough moving "normal" examples) reach AUC **0.36–0.43**, below chance.
* Conclusion: **on this dataset the classifiers learned to distinguish moving from stopped, not normal from aggressive driving.** The labels contain no detectable driving-style signal beyond motion, either because the labelling captured "driving vs waiting", or because 1 driver and 2 trips are far too little data.
* So the high headline scores must not be read as aggressive-driving detection. They are reported with this qualification throughout, including in the GUI.
"""),
        md("## Explainability"),
        code("Image(str(config.FIGURES_DIR / 'permutation_importance.png'))"),
        code("Image(str(config.FIGURES_DIR / 'impurity_importance.png'))"),
        code("Image(str(config.FIGURES_DIR / 'shap_summary.png'))"),
        code("""
bundle = predict.load_bundle()
X, meta = train.build_dataset(W, FS)
i = int(np.argmax(bundle["model"].predict_proba(X)[:, 1]))
top = predict.explain_window(bundle, X, i)
print(f"Window {i} (trip {meta.recording_id[i]}, t={meta.t_start[i]:.0f}s), P(aggressive)="
      f"{bundle['model'].predict_proba(X.iloc[[i]])[0,1]:.2f}")
for f, c in top:
    print(f"  {predict.describe_feature(f):40s} contribution {c:+.3f} (log-odds)")
"""),
        md("""
Across permutation importance (on held-out trips), tree impurity and SHAP (exact linear SHAP for the deployed model), the most influential features are **acceleration-magnitude level and spread** (mean, median, IQR, RMS of |a|), **jerk-magnitude spread** and **angular-velocity magnitude** (min, median). In words: *high and variable acceleration, abrupt changes in acceleration and sustained rotation push a window towards "Aggressive".* These describe what the **model** relies on, not physical causes. Given validity check 2, they mostly measure how much the vehicle is moving.
"""),
        md("## Field data (unlabelled): what the model says, and why it cannot be checked"),
        code("""
rows = []
for f in ["wawage_driver-1.csv", "wawage_driver-4.csv", "wawage_driver-6.csv"]:
    r = predict.predict_trip(dl.read_trip_csv(config.DEMO_DIR / f), bundle)
    rows.append(dict(trip=f, analysed_s=r.summary["analysed_duration_s"], windows=r.summary["n_windows"],
                     aggressive_share=r.summary["aggressive_time_share"], mean_p=r.summary["mean_prob_aggressive"],
                     risk_index=r.summary["risk_index"], acc_mag_mean_median=r.features["acc_mag__mean"].median()))
pd.DataFrame(rows).round(3)
"""),
        md("""
On the genuine ~2 minutes of each field session, the model predicts almost entirely **Normal** (risk index 0–3). Window intensities there resemble the labelled data's Normal (mostly stationary) class. The field data has no labels and no GPS, so it is impossible to say whether these were calm starts, a stationary car, or a domain-shift effect (different phone, mount and vehicle). These outputs demonstrate the pipeline; they are **not** evidence about the drivers.

## Overall conclusions
1. The pipeline is leakage-free and reproducible: segment- and trip-grouped evaluation, all transforms inside pipelines, and selection on validation only.
2. Headline test performance: macro-F1 0.79 (selected LR) to 0.84 (KNN). It is **below a GPS-speed-only baseline** and at chance on moving-only data.
3. The available labels therefore support at most "**motion intensity resembling the dataset's aggressive segments**", not validated aggressive-driving detection.
4. A meaningful driving-style classifier needs labels recorded *while driving*, from several drivers (e.g. UAH-DriveSet, or a new controlled collection), together with evaluation on moving-only data.
"""),
    ]


NOTEBOOKS = {
    "01_data_understanding.ipynb": nb01, "02_data_cleaning.ipynb": nb02, "03_eda.ipynb": nb03,
    "04_signal_processing.ipynb": nb04, "05_feature_extraction.ipynb": nb05,
    "06_model_training.ipynb": nb06, "07_model_evaluation.ipynb": nb07,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    NB_DIR.mkdir(exist_ok=True)
    for name, fn in NOTEBOOKS.items():
        if args.only and not any(o in name for o in args.only):
            continue
        nb = nbf.v4.new_notebook()
        nb.cells = fn()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = NB_DIR / name
        nbf.write(nb, path)
        if not args.no_exec:
            print("executing", name, flush=True)
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", "--ExecutePreprocessor.timeout=1200", str(path)], check=True, cwd=NB_DIR)
    print("done")


if __name__ == "__main__":
    main()
