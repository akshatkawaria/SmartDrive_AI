"""Generate and execute notebooks/01..07 for pipeline v2 (UAH-DriveSet, driver-wise evaluation).

    python scripts/build_notebooks.py            # write + execute all
    python scripts/build_notebooks.py --no-exec  # write only
    python scripts/build_notebooks.py --only 03  # one notebook

Needs the licensed UAH-DriveSet copy (scripts/download_dataset.py --dataset uah) and the
Ferreira data (--dataset ferreira). All logic lives in src/ (shared with the app); the
notebooks call it, show the evidence and interpret it. Notebooks 06-07 read the stored
experiment outputs (reports/v2/) rather than re-running the 24-configuration nested grid;
the commands that regenerate them are given in each notebook.
The v1 (Nazirkar) notebooks are archived in notebooks/legacy_nazirkar/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
from src import config, data_loader as dl, preprocessing as pp, motion, windowing as wd, predict
from src import uah_pipeline as up
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6"})
PAL = {"Normal": "#257de0", "Aggressive": "#f47230", "Drowsy": "#8a8a8a", "ref": "#00b894"}
V2 = config.V2_REPORTS_DIR
RES = json.loads((V2 / "analysis_results.json").read_text())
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
# 01 · Data understanding: why the first model failed and which data can fix it

**Question.** The first SmartDrive model (pipeline v1, Nazirkar 2021 data) scored macro-F1 0.79 on held-out trips, yet a GPS-speed-only baseline scored 0.84 and moving-only performance was at chance. Is the problem the model or the labels? And which dataset supports a genuine *driving-style* classifier?

This notebook (1) audits the v1 labels, (2) inventories the four datasets considered, and (3) describes the UAH-DriveSet, which becomes the training data of pipeline v2.
"""),
        code(SETUP),
        md("## 1. Audit of the Nazirkar (2021) labels\n`scripts/audit_nazirkar.py` recomputes everything below from the raw files; we read its output."),
        code("""
audit = json.loads((config.LEGACY_REPORTS_DIR / "nazirkar_audit.json").read_text())
print("labels strictly alternate within each trip:", audit["labels_alternate_strictly_within_each_trip"])
display(pd.DataFrame(audit["per_label"]).T.round(3))
display(pd.DataFrame(audit["segments"])[["segment_uid", "label", "duration_s", "mean_speed_mps",
                                          "share_stationary", "share_moving"]].round(2))
"""),
        code("""
w = audit["windows_10s"]
print("10 s windows:", w["total"], "| moving windows per label:", w["moving_windows_per_label"])
print("moving Normal windows by segment:", w["moving_normal_windows_per_segment"])
display(pd.DataFrame({"all windows": audit["univariate_auc_all_windows"],
                      "moving windows only": audit["univariate_auc_moving_windows"]}).round(3))
display(pd.Series(audit["spearman_with_speed"], name="Spearman rho with GPS speed").round(3))
"""),
        md("""
**Interpretation.**
* Labels alternate Normal/Aggressive segment by segment, and the *Normal* segments are mostly the car **standing still** (72 % of Normal time below 0.5 m/s, every Normal segment's mean speed ≤ 2.2 m/s), while *Aggressive* segments are 90 % moving.
* At 10 s only 19 moving Normal windows exist, 15 of them from a single segment, so "Normal while driving" is almost absent.
* Speed alone separates the classes (AUC 0.94), and the inertial features are strongly correlated with speed (ρ ≈ 0.7). The v1 model therefore learned **moving vs stationary**. It is not a modelling problem that tuning could fix; the labels cannot support a driving-style claim.
* v1 is kept as an audited baseline (`reports/legacy_nazirkar/`, `models/legacy_nazirkar_model.joblib`) and not deployed.
"""),
        md("## 2. Datasets considered"),
        code("""
inv = pd.DataFrame([
    dict(dataset="UAH-DriveSet (Romera et al., ITSC 2016)", role="training + driver-wise test",
         labels="trip-level instructed behaviour: NORMAL / AGGRESSIVE / DROWSY", drivers=6, rate_hz=10,
         sensors="user acceleration + attitude (iPhone), GPS", licence="non-commercial, no redistribution"),
    dict(dataset="Ferreira et al. (PLOS ONE 2017)", role="separate event study + cross-dataset test",
         labels="69 timed manoeuvres (55 aggressive, 14 non-aggressive)", drivers=2, rate_hz="~51",
         sensors="raw accel + gyro, Earth frame (Android)", licence="no licence file: analysis only, not redistributed"),
    dict(dataset="Wawage & Deshpande (2022)", role="unlabelled field demo trips",
         labels="none", drivers="several", rate_hz="~50", sensors="raw accel + gyro", licence="CC BY 4.0"),
    dict(dataset="Nazirkar (2021)", role="v1 only; audited, not used by v2",
         labels="segment Normal/Aggressive (encodes motion)", drivers=1, rate_hz=10,
         sensors="linear accel + gyro", licence="CC BY 4.0"),
])
inv
"""),
        md("""
**Why datasets are not pooled.** The label meanings differ (whole-trip instructed style vs single manoeuvre vs motion state), as do the phones, frames and rates. Pooling would mix incompatible targets. UAH is the only one with several drivers, both classes recorded *while driving* on the same routes, and enough data for driver-wise evaluation, so it is the training set. Ferreira is evaluated separately, and the UAH model is tested on it unchanged (notebook 07).
"""),
        md("## 3. UAH-DriveSet inventory"),
        code("""
trips = dl.list_uah_trips()
print(len(trips), "trips,", trips.driver.nunique(), "drivers")
display(pd.crosstab([trips.driver], [trips.behaviour, trips.road]))
"""),
        code("""
dur = []
for r in trips.itertuples():
    f = dl.load_uah_trip(r.path)
    dur.append(dict(trip_id=r.trip_id, driver=r.driver, behaviour=r.behaviour, road=r.road,
                    minutes=(f.t.iloc[-1] - f.t.iloc[0]) / 60, rate_hz=1 / np.median(np.diff(f.t)),
                    mean_speed_kmh=f.speed.mean() * 3.6))
dur = pd.DataFrame(dur)
display(dur.groupby("behaviour")[["minutes"]].agg(["count", "sum", "mean"]).round(1))
display(dur.groupby(["road", "behaviour"]).mean_speed_kmh.describe()[["count", "mean", "min", "max"]].round(1))
print("median sampling rate:", dur.rate_hz.median().round(2), "Hz")
"""),
        md("""
**Interpretation.**
* 40 trips by 6 drivers in 6 different cars. NORMAL 17 (two repetitions on the secondary road), AGGRESSIVE 11 (D6 has no aggressive secondary-road trip), DROWSY 12. About 222 min Normal and 134 min Aggressive driving at 10 Hz.
* **Labels are trip-level instructions**: a window inherits "from an aggressively driven trip", not "contains a harsh event". Some windows of aggressive trips will look calm (cruising), which caps achievable window accuracy.
* **Drowsy** is a third behaviour. It is never renamed Aggressive or Normal, and is excluded from the binary task (described separately in notebook 07).
* Aggressive trips are somewhat faster on the same road. Speed is never a model input, and its confounding effect is measured explicitly (notebooks 03 and 07).
* The SEMANTIC files contain scores from the recording app. They are **not** used as labels (they are another algorithm's output).
"""),
    ]


# =============================================================================== 02
def nb02():
    return [
        md("""
# 02 · Data preparation: UAH-DriveSet → the app's upload format

The app accepts a raw accelerometer (gravity included) and a gyroscope. UAH-DriveSet provides **user acceleration** (gravity removed, device frame, in g) and **attitude angles** (roll, pitch, yaw), not gyroscope rates. To guarantee that training and deployment use *identical* processing, each UAH trip is converted into the upload format and then sent through the very same `preprocessing.prepare_canonical` → `predict.process_grid` code as an uploaded CSV. This notebook verifies the axis conventions and the conversion.
"""),
        code(SETUP),
        code("""
trips = dl.list_uah_trips()
r = trips.iloc[0]
raw = dl.load_uah_trip(r.path)
print(r.trip_id)
# UAH-DriveSet may not be redistributed, so no sample values are printed; only the structure.
print(len(raw), "rows,", f"{raw.t.iloc[-1] - raw.t.iloc[0]:.0f} s, median step {raw.t.diff().median():.2f} s")
print("columns:", list(raw.columns))
"""),
        md("## 1. Axis conventions, checked against GPS\nIf the phone's *z* axis points along the car, the longitudinal acceleration must match the GPS speed change (allowing for GPS latency); gravity must lie mainly along one axis."),
        code("""
rows = []
for r in trips.itertuples():
    f = dl.load_uah_trip(r.path)
    g = f[["grav_x", "grav_y", "grav_z"]].abs().mean()
    ok = np.isfinite(f.speed.to_numpy())                     # GPS starts a few seconds after the IMU
    az, sp, tt = f.az.to_numpy()[ok], f.speed.to_numpy()[ok], f.t.to_numpy()[ok]
    dv = np.gradient(sp, tt)                                  # GPS longitudinal acceleration
    lon = max(((lag, np.corrcoef(az[:len(az) - lag], dv[lag:])[0, 1]) for lag in range(0, 40, 2)), key=lambda x: abs(x[1]))
    # yaw rate (from attitude) vs GPS course rate, while moving > 20 km/h
    gps = np.loadtxt(Path(r.path) / "RAW_GPS.txt", ndmin=2)
    gps = gps[np.unique(gps[:, 0], return_index=True)[1]]
    course_rate = np.interp(f.t, gps[:, 0], np.gradient(np.unwrap(np.deg2rad(gps[:, 7])), gps[:, 0]), left=np.nan, right=np.nan)
    yaw_rate = pd.Series(np.gradient(f.yaw.to_numpy(), f.t.to_numpy())).rolling(20, center=True).mean().to_numpy()
    m = np.isfinite(course_rate) & np.isfinite(yaw_rate) & (f.speed.to_numpy() > 20 / 3.6)
    yr, cr = yaw_rate[m], course_rate[m]
    yaw = max(((lag, np.corrcoef(yr[:len(yr) - lag], cr[lag:])[0, 1]) for lag in range(0, 40, 2)), key=lambda x: abs(x[1]))
    rows.append(dict(trip=r.trip_id[:22], driver=r.driver, g_x=g.grav_x, g_y=g.grav_y, g_z=g.grav_z,
                     lag_long_s=lon[0] / 10, r_long=lon[1], lag_yaw_s=yaw[0] / 10, r_yaw_vs_course=yaw[1]))
ax_check = pd.DataFrame(rows)
display(ax_check.round(2).head(10))
print("gravity mainly on x in", round((ax_check[["g_x", "g_y", "g_z"]].idxmax(axis=1) == "g_x").mean() * 100), "% of trips")
print("z vs GPS acceleration: median r", ax_check.r_long.median().round(2), "range", ax_check.r_long.min().round(2), "to",
      ax_check.r_long.max().round(2), "| median GPS lag", ax_check.lag_long_s.median(), "s")
print("yaw rate vs GPS course rate: median r", ax_check.r_yaw_vs_course.median().round(2),
      "| trips with r < -0.5:", int((ax_check.r_yaw_vs_course < -0.5).sum()), "of", len(ax_check),
      "| median lag", ax_check.lag_yaw_s.median(), "s")
"""),
        md("""
**Interpretation.** Gravity lies along the phone's *x* axis in every trip (phone mounted on its side in landscape). *z* is longitudinal: its correlation with the GPS acceleration is positive in every trip (see the printed median and range; it is modest because GPS speed is a 1 Hz, delayed and noisy measurement), with the GPS lagging by about a second. The attitude yaw rate follows the GPS course rate with a strong negative correlation in most trips (the yaw angle and the compass course increase in opposite directions). The attitude angles are in **radians** (the dataset's reader tool labels them degrees; roll ≈ −1.5 only makes sense in radians).
"""),
        md("""
## 2. Conversion to the upload format (`data_loader.uah_to_canonical`)
* **Raw accelerometer** = user acceleration + g₀·ĝ, where ĝ = (sin r·cos p, −sin p, −cos r·cos p) is the gravity direction from roll *r* and pitch *p* (iOS convention R = Rz·Rx·Ry). |raw| ≈ 9.81 m/s² at rest, like a real phone.
* **Gyroscope** = dyaw/dt·ĝ + droll/dt·e₁ + dpitch/dt·e₂ (Euler-rate approximation). By construction ω·ĝ equals the yaw rate, the only rotation feature the model's turning statistics use. |ω| is the norm of the attitude rates.
* These are **reconstructed** rates, smoothed by the app's attitude filter, and will be smoother than a real gyroscope's. This is a documented limitation and part of why cross-dataset transfer is hard (notebook 07).
"""),
        code("""
canon = dl.uah_to_canonical(raw)
print("|raw acc| median:", np.linalg.norm(canon[config.ACC_COLS], axis=1).round(3).tolist()[:1],
      "→ median over trip", np.median(np.linalg.norm(canon[config.ACC_COLS], axis=1)).round(3))
gh = raw[["grav_x", "grav_y", "grav_z"]].to_numpy()
yaw_rate = np.gradient(raw.yaw.to_numpy(), raw.t.to_numpy())
print("max |w·g - dyaw/dt|:", np.abs((canon[config.GYRO_COLS].to_numpy() * gh).sum(1) - yaw_rate).max())
print("upload-format columns:", list(canon.columns))   # no sample values printed (licence)
"""),
        md("## 3. Same code path as an upload\nThe converted trip goes through validation, cleaning, 10 Hz resampling and segmenting exactly as an uploaded CSV does."),
        code("""
from src import validation
rep = validation.validate_trip(canon[[config.TIME_COL, *config.SENSOR_COLS]])
print("validation ok:", rep.ok, "| warnings:", rep.warnings)
grid, prep = pp.prepare_canonical(canon[[config.TIME_COL, *config.SENSOR_COLS]])
sig, prep = predict.process_grid(grid, prep, accel="auto")
print("auto-detected raw accelerometer:", prep["accel_includes_gravity"], "| segments:", sig.segment.nunique(),
      "| rows:", len(sig))
sig[["t", *motion.MOTION_SIGNALS]].describe().round(3)
"""),
        md("""
**Interpretation.** The converted trip passes validation, is auto-detected as a raw accelerometer (so a user would get the same treatment) and yields the five motion signals. `tests/test_inference.py::test_uah_trip_through_upload_path_reproduces_training_features` checks that the training windows are reproduced bit for bit by the upload path.

**Cleaning summary for UAH.** No duplicate timestamps or stale (frozen) values were found, and the rate is a stable 10 Hz. The GPS speed is used **only** for analysis (speed confound, moving-only checks), never as a feature.
"""),
    ]


# =============================================================================== 03
def nb03():
    return [
        md("""
# 03 · Exploratory analysis of UAH-DriveSet

Goals: (1) see whether Normal and Aggressive driving differ in the *motion* signals; (2) measure how much class information GPS speed carries, since speed confounded v1; (3) look at the variability between drivers that a driver-wise evaluation must cope with.
"""),
        code(SETUP),
        code("""
sig = up.all_signals()
sig = sig[sig.behaviour.isin(["NORMAL", "AGGRESSIVE", "DROWSY"])]
print(sig.groupby("behaviour").size().div(config.TARGET_HZ * 60).round(1).rename("minutes"))
"""),
        md("## 1. Distribution of the motion signals by behaviour"),
        code("""
fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
for ax, col, lim in zip(axs, ["a_h", "jerk_h", "yaw_rate", "a_v"], [2.5, 8, 0.15, 1.5]):
    for b, c in [("NORMAL", PAL["Normal"]), ("AGGRESSIVE", PAL["Aggressive"]), ("DROWSY", PAL["Drowsy"])]:
        v = sig.loc[sig.behaviour == b, col].abs().clip(upper=lim)
        ax.hist(v, bins=60, density=True, histtype="step", lw=1.6, color=c, label=b.title())
    ax.set_title(f"|{col}|"); ax.set_yscale("log")
axs[0].legend(); plt.tight_layout()
display(sig.groupby("behaviour")[["a_h", "jerk_h", "w_mag"]].quantile(0.95).round(3))
"""),
        md("""
**Interpretation.** Aggressive trips have heavier tails of horizontal acceleration and horizontal jerk (stronger braking, acceleration and cornering), and a higher rotation magnitude. Vertical acceleration (road vibration) differs much less. The distributions overlap substantially: much of an aggressive trip is ordinary cruising, as expected from trip-level labels.
"""),
        md("## 2. Speed: how much class information does it carry?"),
        code("""
X, meta = up.window_dataset(60.0)
meta["kmh"] = meta.mean_speed * 3.6
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for (road, g), a in zip(meta.groupby("road"), ax):
    for lab, name in [(0, "Normal"), (1, "Aggressive")]:
        a.hist(g.loc[g.label == lab, "kmh"], bins=30, alpha=0.55, color=PAL[name], label=name)
    a.set_title(f"{road}: window mean speed"); a.set_xlabel("km/h")
ax[0].legend(); plt.tight_layout()
from sklearn.metrics import roc_auc_score
print("AUC of window mean speed (all windows, in-sample):", round(roc_auc_score(meta.label, meta.mean_speed), 3))
display(meta.groupby(["road", "label"]).kmh.median().unstack().rename(columns={0: "Normal", 1: "Aggressive"}).round(1))
rho = X.corrwith(meta.mean_speed, method="spearman").abs().sort_values(ascending=False)
print("largest |Spearman rho| between a model feature and speed:", rho.round(2).head(4).to_dict())
"""),
        md("""
**Interpretation.** Aggressive windows were faster on the same road (median about +11 km/h on the motorway and +5.5 km/h on the secondary road), so speed carries *some* class information (in-sample AUC 0.71; held-out speed-only baseline macro-F1 0.68 in notebook 07), much less than in v1 (AUC 0.94). The motion features are only weakly related to speed (largest |ρ| = 0.30, for the yaw-rate features; the acceleration features lower), unlike v1 (ρ ≈ 0.7). Notebook 07 tests directly whether the model still works when speed is equalised between the classes.
"""),
        md("## 3. Between-driver variability"),
        code("""
f = X[["a_h__p95", "jerk_h__rms", "yaw_rate__p95abs"]].assign(driver=meta.driver, label=meta.label.map({0: "Normal", 1: "Aggressive"}))
display(f.groupby(["driver", "label"]).median().unstack().round(3))
"""),
        md("""
**Interpretation.** Drivers differ a lot. D1's aggressive driving is barely different from D1's normal driving (a_h p95 0.67 vs 0.54, jerk RMS 1.26 vs 1.22), whereas D2 and D6 differ strongly. D6's *Normal* jerk (1.69) is higher than the *Aggressive* jerk of D1 and D3 (1.26–1.28). Each car and phone mount also scales the signals differently. This is why a random window split would overstate performance: windows of the same driver share the mount and style. All evaluation is **leave-one-driver-out**.
"""),
        md("## 4. Drowsy trips (descriptive only)"),
        code("""
display(sig.groupby("behaviour")[["a_h", "jerk_h", "yaw_rate", "w_mag"]].agg(lambda v: np.abs(v).mean()).round(4))
"""),
        md("Drowsy trips are a separate behaviour (drifting, delayed corrections). They are **not** relabelled as Aggressive or Normal; how the binary model reacts to them is reported descriptively in notebook 07."),

        md("""
## 5. Zenodo Driving Events Dataset (separate event study)

Escottá & Beccaro (2022), doi:10.5281/zenodo.6570972, CC BY 4.0: one driver, one car, one phone, three trips, 169 voice-annotated manoeuvres in 7 classes. It is **not** used by the deployed model; its task (classify one annotated manoeuvre) differs from v2's (trip-level behaviour). Module `src/zenodo_events.py`.
"""),
        code("""
from src import zenodo_events as ze
print("MD5 of every file matches Zenodo:", all(ze.verify_checksums().values()))
zframes, zevents, zinfo = ze.load_zenodo()
display(zinfo[["trip", "duration_s", "acc_rate_hz", "gyro_rate_hz", "max_gap_s", "acc_repeated_rows", "timesync", "n_events",
               "events_overlapping", "min_gap_between_events_s"]].round(3))
display(zevents.groupby(["class_name", "trip"]).size().unstack(fill_value=0))
display(zevents.groupby("class_name").duration_s.describe()[["count", "min", "50%", "max"]].round(2))
"""),
        md("""
**Data quality.** Both streams run at 400 Hz on one clock (99.7 % of timestamps shared), with no gap above 15 ms and no frozen stretches. About 10–13 % of linear-acceleration rows repeat the previous value: the fused sensor updates slightly slower than it is logged, which the 2 Hz low-pass and the 25 Hz resampling absorb. Events never overlap (smallest gap 0.65 s). **Class balance** is good overall (21–29 per class) but very uneven by trip: trip 3 has no left turns and no braking, and two thirds of it is lane changes. Two trip-2 labels need normalising (one Portuguese name, six with a trailing space); the integer `target` is used and agrees with every name. The authors' notebook lists per-trip counts that do not match the files (class totals do).
"""),
        code("""
for k, f in zframes.items():
    print(k, ze.identify_axes(f))
fig, ax = plt.subplots(figsize=(9, 3))
for (k, f), c in zip(zframes.items(), [PAL["Normal"], PAL["Aggressive"], PAL["ref"]]):
    sc = ze.alignment_lag_scan(f, zevents[zevents.trip == k])
    ax.plot(sc.lag_s, sc.mean_w_mag_in_events, color=c, label=k)
ax.axvline(0, color="grey", ls=":"); ax.set_xlabel("shift of annotated intervals (s)"); ax.set_ylabel("mean |ω| in events"); ax.legend()
"""),
        md("""
**Synchronisation and frame.** Rotation inside the annotated intervals peaks at a shift of 0 s (−0.25 s for trips 1–2) and halves at ±`timesync`, so `timesync` is already applied in `start`/`end`, as the authors' own extraction code assumes. There is no raw accelerometer, so v2's gravity projection is impossible. Without labels, the data show that the phone frame is the vehicle frame: gyroscope z carries 81–84 % of the rotation variance (yaw), accelerometer z has the least sustained (< 0.5 Hz) acceleration (vertical), and accelerometer y follows the yaw rate (r 0.63–0.71, lateral).
"""),
        code("""
zfeat = ze.extract_event_features(zframes, zevents)
display(ze.label_plausibility(zfeat))
display(zfeat.assign(cls=zfeat.target.map(ze.EVENT_CLASSES)).groupby("cls")[["a_lon__mean", "a_lat__mean", "yaw__heading_change", "a_h__max", "w_mag__max"]].median().round(2))
"""),
        md("""
**Label reliability.** Checked against a-priori physical rules, 164 of 169 annotations are consistent: every turn changes heading by more than 20° in its direction (median ±83–92°), lane changes yaw towards their side first and end with almost no net heading change, braking always has negative longitudinal acceleration. Five aggressive accelerations have mean a_lon ≤ 0 over their interval (Z1-16, Z1-59, Z2-05, Z2-14, Z2-21; possibly a gear change or late annotation) and one right lane change fails the rule (Z3-36). They are kept as labelled: no relabelling.
"""),
        md("""
## 6. Nazirkar copy in `data/raw/nazirkar`: re-check

The project owner supplied a copy of Nazirkar (2021). `scripts/recheck_nazirkar.py` compares it with the Mendeley release and recomputes the v1 audit.
"""),
        code("""
rc = json.loads((config.LEGACY_REPORTS_DIR / "nazirkar_recheck.json").read_text())
print("identical to Mendeley (SHA-256):", rc["user_copy_identical_to_mendeley"])
print(json.dumps(rc["recomputed"], indent=1)); print(rc["matches_stored_audit"]); print(rc["conclusion"])
"""),
        md("""
**Result.** The copy is byte-identical to the Mendeley files audited in v1, so nothing differs: 5,805 Normal / 8,444 Aggressive rows (40.7 / 59.3 %), 9 Normal and 8 Aggressive segments that strictly alternate, 71.9 % of Normal time stationary, and "speed > 1 m/s ⇒ Aggressive" right for 87.2 % of rows. The stationary-vs-moving leakage is unchanged; the dataset stays retired.
"""),
    ]


# =============================================================================== 04
def nb04():
    return [
        md("""
# 04 · Signal processing: gravity, orientation-invariant motion signals, filtering

A phone can be mounted in any orientation, so per-axis features (ax, ay, …) would encode the mount, not the driving. Pipeline v2 derives **orientation-invariant** signals:

| Signal | Definition | Meaning |
|---|---|---|
| `a_h` | ‖a_lin − (a_lin·ĝ)ĝ‖ | horizontal acceleration: braking, accelerating, cornering |
| `a_v` | a_lin·ĝ | vertical acceleration: road vibration, bumps |
| `jerk_h` | ‖d a_lin,h / dt‖ | how abruptly horizontal forces change |
| `yaw_rate` | ω·ĝ | turning rate about the vertical |
| `w_mag` | ‖ω‖ | total rotation |

ĝ is the gravity direction, estimated by a low-pass filter on the raw accelerometer. Everything is in `src/motion.py`.
"""),
        code(SETUP),
        md("## 1. Choosing the gravity low-pass cutoff (calibration against UAH attitude)\nUAH gives the *true* gravity direction (from the phone's attitude filter), so the low-pass estimate can be checked. The question is which cutoff keeps braking and accelerating (1–10 s) in the linear part."),
        code("""
from src.signal_processing import remove_gravity
trips = dl.list_uah_trips(); trips = trips[trips.behaviour != "DROWSY"]
rows = []
for r in trips.itertuples():
    f = dl.load_uah_trip(r.path)
    true_lin = f[["ax", "ay", "az"]].to_numpy(); gh = f[["grav_x", "grav_y", "grav_z"]].to_numpy()
    true_h = np.linalg.norm(true_lin - (true_lin * gh).sum(1, keepdims=True) * gh, axis=1)
    raw = dl.uah_to_canonical(f)[config.ACC_COLS].to_numpy()
    for cut in [0.02, 0.05, 0.1, 0.3]:
        lin, grav = remove_gravity(raw, config.TARGET_HZ, cut)
        g = grav / np.linalg.norm(grav, axis=1, keepdims=True)
        est_h = np.linalg.norm(lin - (lin * g).sum(1, keepdims=True) * g, axis=1)
        n = len(est_h) // 600 * 600
        tw, ew = true_h[:n].reshape(-1, 600), est_h[:n].reshape(-1, 600)
        rows.append(dict(trip=r.trip_id, cutoff_hz=cut,
                         r_window_p95=np.corrcoef(np.percentile(tw, 95, 1), np.percentile(ew, 95, 1))[0, 1],
                         amplitude_ratio=np.percentile(est_h, 95) / np.percentile(true_h, 95)))
cal = pd.DataFrame(rows)
cal.groupby("cutoff_hz")[["r_window_p95", "amplitude_ratio"]].median().round(3)
"""),
        md("""
**Interpretation.** The 0.3 Hz cutoff of pipeline v1 is too fast: the gravity estimate follows sustained braking and cornering, so the horizontal acceleration loses about a third of its amplitude (p95 ratio 0.66) and the window statistics agree less with the attitude-based truth (r 0.81). 0.05 Hz and 0.1 Hz agree equally well (r ≈ 0.93). 0.05 Hz slightly over-estimates (ratio 1.09: slow slope and tilt changes leak into a_h), and 0.1 Hz slightly under-estimates (0.92). 0.02 Hz is worse (r 0.90, ratio 1.27). **0.05 Hz** (`config.MOTION_GRAVITY_CUTOFF_HZ`) was fixed on this physical calibration **before** any classification experiment. 0.1 Hz would have been an equally defensible choice, and the classifier was deliberately not re-run with it, to avoid choosing a filter on test results. Trade-off at 0.05 Hz: a 2–3 s, 4 m/s² braking pulse keeps about 73 % of its peak (`tests/test_motion_v2.py`).
"""),
        md("## 2. Orientation invariance"),
        code("""
from scipy.spatial.transform import Rotation
r = trips.iloc[0]
canon = dl.uah_to_canonical(dl.load_uah_trip(r.path))[[config.TIME_COL, *config.SENSOR_COLS]]
R = Rotation.from_euler("xyz", [35, -60, 120], degrees=True).as_matrix()
rot = canon.copy()
rot[config.ACC_COLS] = canon[config.ACC_COLS].to_numpy() @ R.T
rot[config.GYRO_COLS] = canon[config.GYRO_COLS].to_numpy() @ R.T
def feats(df):
    grid, rep = pp.prepare_canonical(df)
    s, _ = predict.process_grid(grid, rep, accel="raw")
    w = wd.make_windows(s, wd.WindowConfig(60.0), ["segment"])
    return motion.extract_motion_features(s, w)
a, b = feats(canon), feats(rot)
print("max |feature difference| after rotating the phone by (35°, -60°, 120°):", float(np.abs(a.values - b.values).max()))
"""),
        md("## 3. Noise filter and the signals of one trip"),
        code("""
grid, rep = pp.prepare_canonical(canon)
s_f, _ = predict.process_grid(grid, dict(rep), accel="raw", lowpass=True)
s_u, _ = predict.process_grid(grid, dict(rep), accel="raw", lowpass=False)
fig, axs = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
for ax, col in zip(axs, ["a_h", "a_v", "jerk_h", "yaw_rate"]):
    ax.plot(s_u.t, s_u[col], color="#c8c8c8", lw=0.6, label="no low-pass")
    ax.plot(s_f.t, s_f[col], color=PAL["Normal"], lw=0.8, label="2 Hz low-pass")
    ax.set_ylabel(col)
axs[0].legend(loc="upper right"); axs[-1].set_xlabel("time (s)"); plt.tight_layout()
"""),
        md("""
**Interpretation.** A 4th-order zero-phase Butterworth low-pass at 2 Hz removes engine and road vibration above the band of driving manoeuvres (< 1–2 Hz) and mainly reduces jerk noise, which is a differentiated signal. UAH's 10 Hz rate limits the usable band to 5 Hz anyway. Filters run per gap-free segment, never across gaps.
"""),
        md("""
## 4. Inputs the v2 model refuses
With **linear-only** acceleration (gravity already removed, as in the Nazirkar data) the vertical direction is unknown, so `a_v` and `yaw_rate` cannot be computed. The app then refuses the trip with an explanation instead of guessing (tested in `tests/test_app.py`).
"""),
    ]


# =============================================================================== 05
def nb05():
    return [
        md("""
# 05 · Windowing and features

* **Windows**: length W ∈ {10, 20, 30, 60} s (selected on validation in notebook 06), 50 % overlap, cut **inside one trip** (never across trips or gaps). Each window inherits its trip's instructed label.
* **Features**: 17 per window, chosen a priori for what they mean physically (`motion.FEATURE_SPEC`). No speed feature exists.
"""),
        code(SETUP),
        code("""
doc = motion.feature_documentation()
doc.to_csv(V2 / "feature_documentation.csv", index=False)
doc
"""),
        md("""
**Thresholds** (firm 2 m/s², harsh 3 m/s², turning 0.15 rad/s) are fixed values from the literature on harsh-event detection, not tuned on the data. On UAH (highway and secondary roads) they are rarely exceeded, so the `frac_*` and `peaks_per_min` features are mostly zero. They are kept because they matter for urban driving, and the model is free to give them little weight.
"""),
        code("""
counts = {}
for w in [10, 20, 30, 60]:
    X, meta = up.window_dataset(float(w))
    counts[f"{w} s"] = meta.groupby("label").size().rename({0: "Normal", 1: "Aggressive"}).to_dict() | {"trips": meta.trip_id.nunique()}
pd.DataFrame(counts).T
"""),
        code("""
X, meta = up.window_dataset(60.0)
from sklearn.metrics import roc_auc_score
uni = pd.DataFrame({f: dict(auc=roc_auc_score(meta.label, X[f]),
                            median_normal=X.loc[meta.label == 0, f].median(),
                            median_aggressive=X.loc[meta.label == 1, f].median()) for f in X.columns}).T
uni.sort_values("auc", ascending=False).round(3)
"""),
        code("""
C = X.corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C)), C.columns, rotation=90, fontsize=8); ax.set_yticks(range(len(C)), C.columns, fontsize=8)
plt.colorbar(im, fraction=0.04); ax.grid(False); plt.tight_layout()
"""),
        md("""
**Interpretation.**
* Windows never cross a trip boundary (`tests/test_motion_v2.py`). With leave-one-driver-out splits a driver's overlapping windows are always on the same side, so overlap cannot leak.
* Horizontal-acceleration statistics are the most separating single features (in-sample AUC 0.84–0.86), followed by rotation magnitude (0.74–0.78) and jerk (0.74–0.77). Vertical (0.62) and yaw-rate features (0.55–0.61) are weak on these mostly straight roads, and the threshold features are zero in most windows.
* Several features are strongly correlated (the `a_h` statistics among themselves). This is handled by regularisation (SVM C, logistic L2) and tree models rather than by a data-driven selection, which would need its own nested loop. The **feature-group ablation** in notebook 07 is the selection experiment: accelerometer-only, rotation-only, fusion without vertical, full fusion.
* The univariate AUCs here are in-sample and descriptive only; all model performance comes from held-out drivers.
"""),
    ]


# =============================================================================== 06
def nb06():
    return [
        md("""
# 06 · Model training and selection

**Protocol** (`src/experiment.py`):
* **Outer loop: leave-one-driver-out** (6 folds). Each test driver's trips are scored by a model that never saw that driver, car or mount.
* **Inner loop:** `GridSearchCV` with **leave-one-driver-out over the 5 training drivers**, macro-F1.
* **Class imbalance:** class weights computed from the training fold only (`class_weight="balanced"`, or `scale_pos_weight` for XGBoost). No resampling. SMOTE would interpolate between overlapping windows of the same trip.
* **Grid:** 4 window lengths × 6 algorithms (LR, KNN, RBF-SVM with sigmoid calibration, Random Forest, histogram Gradient Boosting, XGBoost) = 24 configurations, all on the full fusion feature set.
* **Selection:** highest mean **inner-validation** macro-F1. Test scores are reported only after selection and were never used to choose.

Regenerate with `python -m src.experiment` (about 30–60 min), then `python -m src.analysis_v2`.
"""),
        code(SETUP),
        code("""
from src import experiment
for name, (pipe, grid) in experiment.make_models().items():
    print(f"{name:20s}", {k.split("__")[-1]: v for k, v in grid.items()})
"""),
        code("""
tbl = pd.read_csv(V2 / "model_results.csv")
sel = json.loads((V2 / "selection.json").read_text()); print("selected:", sel)
show = tbl[["window_s", "model", "val_macro_f1", "test_macro_f1", "test_balanced_accuracy", "test_recall_aggressive",
            "test_roc_auc", "test_macro_f1_driver_min"]]
show.sort_values("val_macro_f1", ascending=False).round(3).reset_index(drop=True)
"""),
        code("""
display(Image(str(config.V2_FIGURES_DIR / "window_size_effect.png")))
display(Image(str(config.V2_FIGURES_DIR / "model_comparison.png")))
"""),
        code("""
print("validation-test rank agreement (Spearman):",
      round(tbl[["val_macro_f1", "test_macro_f1"]].corr(method="spearman").iloc[0, 1], 3))
pd.DataFrame(RES["per_fold_selected"]).round(3)
"""),
        md("""
**Interpretation.**
* Longer windows help every algorithm (validation macro-F1 rises from 0.69–0.72 at 10 s to 0.79–0.82 at 60 s): a trip-level style shows up more reliably over a minute than over 10 s, since most 10 s stretches of an aggressive trip are ordinary cruising.
* **Selected: 60 s RBF-SVM** (validation macro-F1 0.820). The algorithms are close at 60 s (validation 0.79–0.82), so the choice of algorithm matters less than the window length and the features.
* **Caveat:** 60 s is the longest window in the a-priori grid and the trend was still rising. Longer windows were not tried afterwards because choosing them after seeing results would be optimising on the test results, and because a 60 s window is already the practical limit for a per-minute timeline. This is stated in the report.
* Validation and test rankings agree closely (Spearman 0.96 over the 24 configurations), with no sign of selection overfitting. Per-driver test scores range from 0.70 (D1) to 0.90 (D2). The final model is refitted on all six drivers with the same tuning procedure (C = 10, γ = scale; CV macro-F1 0.825) and saved with its feature list, window config and training feature ranges (`models/smartdrive_model.joblib`).
"""),
    ]


# =============================================================================== 07
def nb07():
    return [
        md("""
# 07 · Evaluation, validity checks, explainability and cross-dataset test

All window metrics are pooled over the six held-out drivers (each window predicted once, by a model that never saw its driver). Positive class = Aggressive. Results come from `src/analysis_v2.py` → `reports/v2/analysis_results.json`.
"""),
        code(SETUP),
        code("""
keys = ["accuracy", "balanced_accuracy", "macro_f1", "precision_aggressive", "recall_aggressive", "recall_normal", "roc_auc"]
rows = {"majority class": RES["baselines"]["majority_class"], "GPS speed only (reference)": RES["baselines"]["gps_speed_only"],
        "rule: a_h p95 threshold": RES["baselines"]["rule_a_h_p95"], "selected model (60 s SVM)": RES["test_pooled"],
        "moving only (> 20 km/h)": RES["moving_only"], "leaky random split (WRONG)": RES["leaky_random_split"]}
pd.DataFrame({k: {m: v.get(m) for m in keys} for k, v in rows.items()}).T.round(3)
"""),
        code("""
t = RES["test_pooled"]
cm = pd.DataFrame([[t["tn"], t["fp"]], [t["fn"], t["tp"]]], index=["true Normal", "true Aggressive"],
                  columns=["pred Normal", "pred Aggressive"]); display(cm)
display(Image(str(config.V2_FIGURES_DIR / "validity_checks.png")))
"""),
        md("""
**Interpretation: baselines.** The model (macro-F1 0.832, balanced accuracy 0.824, aggressive recall 0.734, AUC 0.863) clearly beats the majority class (0.384), GPS speed alone (0.681) and a single-threshold rule on horizontal acceleration learned on the training drivers (0.743). The rule has high aggressive recall (0.86) but many false alarms.
"""),
        md("## 1. Is it still a speed detector? Speed-matched evaluation"),
        code("""
sm = RES["speed_matched"]; print(json.dumps(sm, indent=1))
display(Image(str(config.V2_FIGURES_DIR / "speed_vs_probability.png")))
"""),
        md("""
**Interpretation.** In subsets where Normal and Aggressive windows are matched by road and 5 km/h speed bin (20 random repetitions), speed itself has AUC 0.50, i.e. no information, yet the model keeps macro-F1 0.840 and AUC 0.889. Moving-only evaluation is unchanged, because UAH windows are almost all above 20 km/h. Unlike v1, the model is **not** a motion or speed detector.
"""),
        md("## 2. Per driver, per road, trip level"),
        code("""
display(pd.DataFrame(RES["per_group"]["driver"]).T.round(3))
display(pd.DataFrame(RES["per_group"]["road"]).T.round(3))
display(Image(str(config.V2_FIGURES_DIR / "per_driver.png")))
"""),
        code("""
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in RES["trip_level"].items()}, indent=1))
display(pd.read_csv(V2 / "trip_level_predictions.csv").round(3))
"""),
        md("""
**Interpretation.**
* **Driver variability is the main weakness.** D1's aggressive recall is only 0.41: D1's aggressive driving is mild compared with the other drivers, so a model trained on the others misses much of it. The worst-driver macro-F1 (0.70) is the honest lower bound for a new driver.
* Aggressive recall is lower on secondary roads (0.67) than on the motorway (0.77).
* **Trip level** (mean window probability ≥ 0.5): 26 of 28 held-out trips correct (macro-F1 0.922). Both errors are aggressive trips of D1 called Normal; no Normal trip was called Aggressive. With 28 trips this estimate is coarse (one trip = 3.6 %).
"""),
        md("## 3. Error analysis"),
        code("""
display(pd.DataFrame(RES["error_analysis"]["median_by_outcome"]).T)
display(pd.DataFrame(RES["error_analysis"]["outcome_by_road"]).T)
"""),
        md("""
**Interpretation.** False negatives are aggressive-trip windows whose horizontal acceleration is as low as typical Normal windows (median a_h p95 0.64 vs 0.53 for TN): calm stretches of an aggressive trip, which a trip-level label cannot distinguish. False positives are Normal windows with above-typical acceleration and turning (e.g. roundabouts on the secondary road). Errors therefore follow the physics rather than speed (FN windows are actually *faster* than TN).
"""),
        md("## 4. Sensor fusion ablation"),
        code("""
ab = pd.DataFrame({k: {m: v[m] for m in ["n_features", "val_macro_f1", "macro_f1", "roc_auc", "recall_aggressive"]}
                   for k, v in RES["ablation"].items()}).T
display(ab.round(3))
display(pd.DataFrame({k: v["macro_f1_per_driver"] for k, v in RES["ablation"].items()}))
"""),
        md("""
**Interpretation.** The accelerometer alone already carries most of the signal (test 0.826). Rotation alone is weaker (0.765, with reconstructed rates). Fusion is best on validation (0.820 vs 0.811 for accelerometer only) and on pooled test macro-F1 (0.832). The gain is **small and not uniform**: fusion helps the hardest driver (D1 0.64 → 0.70) but is worse for D6 (0.92 → 0.80). Removing the vertical features lowers macro-F1 slightly (0.817) but gives the highest AUC (0.884), so the vertical features mainly shift the decision threshold. Overall, fusion is a defensible but modest improvement over the accelerometer alone, and its size is within the between-driver spread.
"""),
        md("## 5. Explainability (associations, not causes)"),
        code("""
display(Image(str(config.V2_FIGURES_DIR / "permutation_importance.png")))
display(Image(str(config.V2_FIGURES_DIR / "shap_summary.png")))
display(pd.Series(RES["feature_direction_spearman_with_label"], name="Spearman with label").sort_values(ascending=False).round(3))
"""),
        md("""
**Interpretation.** Held-out permutation importance and SHAP agree that **mean horizontal acceleration** dominates, followed by horizontal-acceleration spread and maximum, jerk and vertical variability. Higher values push towards *Aggressive*, matching the physical meaning. Because many features are correlated, importance is shared among them, and individual SHAP signs can flip between correlated features (e.g. jerk p95 vs jerk RMS). These are **associations learned from 6 drivers**, not causal effects: they say what the model uses, not what makes driving dangerous.
"""),
        md("## 6. Drowsy trips (descriptive)"),
        code("print(json.dumps(RES['drowsy_description'], indent=1))"),
        md("The binary model calls about a third of Drowsy windows Aggressive, with large differences between drivers (D2 0.78, D6 0.09). This shows that **Drowsy is neither class**: a binary Normal/Aggressive model must not be used to judge drowsiness. No metric is computed, because no correct answer exists in a two-class model."),
        md("## 7. Ferreira (2017): within-dataset study and cross-dataset test"),
        code("""
fw = RES["ferreira_within_dataset"]
print("Within Ferreira, leave-one-trip-out LR on event-interval features:",
      {k: round(fw[k], 3) for k in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "recall_aggressive", "recall_normal"]})
cd = RES["ferreira_cross_dataset"]
print("UAH model applied unchanged to 60 s windows centred on each event:",
      {k: round(cd["all_events"][k], 3) for k in ["macro_f1", "balanced_accuracy", "roc_auc"]})
print("out of distribution:", cd["out_of_distribution"])
display(Image(str(config.V2_FIGURES_DIR / "ferreira_cross_dataset.png")))
"""),
        md("""
**Interpretation.**
* **Within Ferreira** (2 drivers, 4 trips, 69 manoeuvres), the same motion features separate aggressive from non-aggressive *manoeuvres* well (macro-F1 0.84, AUC 0.96, leave-one-trip-out). The features capture manoeuvre intensity in a second dataset with a real gyroscope. With 14 non-aggressive events this estimate is fragile.
* **Cross-dataset, the UAH model does not transfer** (macro-F1 0.45, AUC 0.57). It predicts *Aggressive* for every event with an almost constant probability. 83 % of the event windows have features outside the UAH training range: Ferreira is urban driving with tight turns (yaw-rate p95 ≈ 0.45 rad/s vs ≈ 0.02–0.08 on UAH roads) and scripted harsh manoeuvres. An RBF-SVM far from all its training data falls back to a constant output.
* **Consequences, implemented in the app:** every prediction now reports the share of windows outside the training range, and a trip with more than 25 % of them gets an explicit "not validated for this kind of driving" note. The validated scope is **highway and secondary-road driving similar to UAH-DriveSet**.
"""),
        md("""
## 8. Separate experiment: 7-class driving events (Zenodo)

Not the deployed model, and never pooled with UAH. Unit = one annotated event. **Nested leave-one-trip-out**: each of the 3 trips is held out once; the algorithm (logistic regression, RBF-SVM, random forest, kNN) and its hyper-parameters are chosen by leave-one-trip-out over the 2 remaining trips. Class weights are fitted on the training trips only. `python -m src.event_experiment`.
"""),
        code("""
EV = json.loads((config.EVENTS_REPORTS_DIR / "results.json").read_text())
m = EV["main"]["pooled"]
print({k: round(m[k], 3) for k in ["accuracy", "balanced_accuracy", "macro_f1"]})
display(pd.DataFrame(EV["main"]["folds"])[["held_out", "n_test", "selected", "params", "inner_macro_f1", "macro_f1", "balanced_accuracy"]].round(3))
display(pd.DataFrame(m["per_class"]).T.round(3))
display(pd.read_csv(config.EVENTS_REPORTS_DIR / "model_results.csv"))
print("majority:", round(EV["majority_baseline"]["macro_f1"], 3), "| trip-mixed 5-fold:", round(EV["trip_mixed_stratified_5fold"]["pooled"]["macro_f1"], 3))
print("ablation:", {k: round(v["macro_f1"], 3) for k, v in EV["feature_set_ablation"].items()})
print("permutation:", EV["permutation_test"])
print("collapsed to aggressive vs non-aggressive:", EV["main"]["pooled"]["aggregated_aggressive_vs_non"])
display(Image(str(config.EVENTS_REPORTS_DIR / "figures" / "confusion_matrix.png")))
display(Image(str(config.EVENTS_REPORTS_DIR / "figures" / "validity_checks.png")))
"""),
        md("""
**Interpretation.**
* Held-out trips: **macro-F1 0.913**, balanced accuracy 0.912 (folds 0.86 / 0.94 / 0.76; trip 3 is lower because the model predicts left turns and braking that trip 3 does not contain). Turns, braking and acceleration reach F1 0.89–0.98; the main confusions are non-aggressive vs a turn, and left vs right lane change.
* Not chance or trip context: shuffling labels within each trip gives at most 0.23 (p = 0.005, 200 permutations); the majority class gives 0.02. Mixing trips across folds would report 0.96, which is optimistic.
* Sensors: accelerometer-only 0.87, gyroscope-only 0.70, frame-invariant shared set 0.88; the vehicle-frame components add about 0.04. Adding the annotated duration does not help (0.90), so the model does not rely on how long the driver's annotation lasted.
* **Limits:** one driver, one car, one phone, one city. This estimates generalisation to **a new trip of the same driver and mount**, not to new drivers, cars or phones. Events are classified from their annotated intervals; detecting them in a continuous stream is not evaluated. Inner selection rests on 2 trips, so the chosen algorithm varies between folds (SVM, LR, LR); random forest scored 0.935 on the outer folds, but picking it from that number would be selection on test results.
"""),
        md("""
## 9. Is Zenodo compatible with Ferreira (2017)?

Same 7-class taxonomy, different driver, car, phone, city and annotation method. Ferreira's sensors are in an Earth frame (z up; x/y = East/North), so only frame-invariant features are comparable: yaw rate about the vertical axis, |ω|, horizontal and vertical acceleration magnitude, jerk. The rule was fixed before the analysis.
"""),
        code("""
cx = EV["cross_dataset_ferreira"]
print(cx["rule"]); print(cx["criteria"], "->", cx["decision"])
print("Ferreira classes per trip:", cx["ferreira_classes_per_trip"])
print("domain classifier:", cx["domain_classifier"])
print("median |SMD| by class:", {k: round(v, 2) for k, v in cx["median_abs_smd_by_class"].items()})
display(pd.DataFrame(cx["duration_by_class"]).T.round(3))
print("within:", {k: round(v, 3) for k, v in cx["within"].items() if k != "ferreira_folds"})
for d in ["zenodo_to_ferreira", "ferreira_to_zenodo"]:
    t = cx[d]; print(d, t["selected"], "macro-F1", round(t["test"]["macro_f1"], 3), "| outside training range:", round(t["share_test_events_outside_training_range"], 3),
                     {k: round(v["recall"], 2) for k, v in t["test"]["per_class"].items()})
display(Image(str(config.EVENTS_REPORTS_DIR / "figures" / "cross_dataset_compatibility.png")))
"""),
        md("""
**Interpretation: not compatible, so the datasets stay separate.** All three criteria fail. Turns themselves match well: median heading change about ±1.45 rad in both datasets, and yaw signs agree. But a dataset classifier separates aggressive turns and lane changes almost perfectly (AUC 0.99–1.00). Ferreira's lane changes are about twice as intense and a third shorter, and Zenodo's annotated intervals are longer in 6 of 7 classes. Non-aggressive events are indistinguishable (AUC 0.32). Transfer halves macro-F1 in both directions (0.49 vs 0.88 and 0.72 within). Zenodo→Ferreira misses every lane change, because Ferreira's would be "turns" by Zenodo's standard. "Aggressive" is calibrated to each driver and protocol, so the shared class names do not mean shared labels. No joint model is trained and no results are pooled. Ferreira's own leave-one-trip-out figure (0.72) is fragile: each of its trips contains only some classes, and left lane changes occur in one trip only.
"""),
        md("""
## Summary of what the model can and cannot claim
* **Can:** distinguish trips that drivers were instructed to drive aggressively from normal trips, on unseen drivers, on motorway and secondary roads, from phone accelerometer and gyroscope only (window macro-F1 0.83, trip-level 26/28), and not via speed.
* **Cannot:** detect drowsiness; generalise to urban/manoeuvre-level data (Ferreira); predict accidents; certify a driver. The risk index is an **experimental** re-expression of the window predictions, not a validated risk measure.
* **Evidence base:** 6 drivers, 28 trips, one phone model and app, reconstructed gyroscope rates. Every number above would change with more drivers, so the per-driver spread (0.70–0.90) is the best guide to uncertainty.
"""),
    ]


NOTEBOOKS = {
    "01_data_understanding.ipynb": nb01, "02_data_preparation.ipynb": nb02, "03_eda.ipynb": nb03,
    "04_signal_processing.ipynb": nb04, "05_windows_and_features.ipynb": nb05,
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
                            "--inplace", "--ExecutePreprocessor.timeout=1800", str(path)], check=True, cwd=NB_DIR)
    print("done")


if __name__ == "__main__":
    main()
