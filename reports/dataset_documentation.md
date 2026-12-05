# SmartDrive AI: Dataset Documentation (pipeline v2)

This document describes every dataset SmartDrive AI uses, how each was obtained and verified, and what each can and cannot support. Every figure was measured on the downloaded files (notebooks 01–03, `scripts/audit_nazirkar.py`, `reports/dataset_feasibility_report.md`).

| | **UAH-DriveSet** | **Ferreira et al. 2017** | Wawage & Deshpande 2022 | Nazirkar 2021 |
|---|---|---|---|---|
| Role in v2 | **training + leave-one-driver-out test** | separate event study + cross-dataset test | unlabelled demo trips | v1 only, audited, not used by v2 |
| Labels | trip-level instructed behaviour: NORMAL / AGGRESSIVE / DROWSY | 69 timed manoeuvres (55 aggressive, 14 non-aggressive) | none | segment Normal/Aggressive (encodes motion) |
| Drivers | 6 (6 cars) | 2 | several | 1 |
| Sensors | user acceleration + attitude (iPhone), GPS | raw accelerometer + gyroscope, Earth frame (Android) | raw accelerometer + gyroscope | linear acceleration + gyroscope, GPS |
| Rate | 10 Hz | ~51 Hz | ~50 Hz (mostly stale) | 10 Hz |
| Licence | non-commercial research/teaching; **no redistribution** | no licence file: analysed locally, **not redistributed** | CC BY 4.0 | CC BY 4.0 |

**Datasets are never pooled.** Their labels mean different things (whole-trip instructed style, single manoeuvre, motion state), and they differ in phone, frame and rate. Results on each are reported separately.

---

## 1. UAH-DriveSet (training and evaluation)

### 1.1 Source and licence
Romera, Bergasa & Arroyo (2016), IEEE ITSC, pp. 387–392; http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/. The licence permits non-commercial research and teaching and forbids redistributing the data. The project owner accepted these terms. `python scripts/download_dataset.py --dataset uah --accept-uah-licence` downloads the archive (size and SHA-256 checked) and extracts it without the videos into `data/raw/uah_driveset/` (git-ignored). No sensor samples and no window feature vectors are committed (`reports/v2/shap_features.parquet` is ignored). Shared, as model outputs rather than data: aggregate results (including class-level feature percentiles), the trained model, per-window SHAP values, and per-window held-out predictions (trip id, label, probability, and the window's mean GPS speed used for the speed checks). The terms allow sharing these.

### 1.2 Files used (per trip folder `D?/<start>-<km>km-D?-<BEHAVIOUR>-<ROAD>`)

| File | Columns used | Notes |
|---|---|---|
| `RAW_ACCELEROMETERS.txt` | t (s); acc x/y/z (g); roll, pitch, yaw | column 2 is an "activation" flag (speed > 50 km/h), **not used**; Kalman-filtered acc not used |
| `RAW_GPS.txt` | t, speed (km/h), course (°) | **analysis only** (speed confound, axis checks); never a model input |
| `SEMANTIC_*`, `EVENTS_*`, `PROC_*` | none | scores and events produced by the recording app's own algorithms; **not used as labels** |

### 1.3 Verified conventions (notebook 02)
* Accelerometer = **user acceleration** (gravity removed) in the device frame, in g.
* Gravity lies on the phone's **x** axis in all 40 trips. **z** is longitudinal: its correlation with the GPS acceleration is positive in every trip (median r 0.33, range 0.13–0.55, GPS lag ≈ 1.2 s). **y** is lateral.
* Attitude angles are **radians**, although the dataset's reader tool labels them degrees. The attitude yaw rate follows the GPS course rate (median r −0.79; r < −0.5 in 36 of 40 trips).
* Gravity direction in the device frame: ĝ = (sin r·cos p, −sin p, −cos r·cos p) (iOS R = Rz·Rx·Ry).
* No gyroscope rates are provided. `data_loader.uah_to_canonical` reconstructs a raw accelerometer and a gyroscope from attitude (see `reports/methodology.md` §3), so that UAH trips go through the app's upload code path.

### 1.4 Labels and volume

| Behaviour | Trips | Driving time | Use |
|---|---|---|---|
| NORMAL | 17 (6 motorway, 11 secondary: two repetitions per driver, D6 one) | 221.9 min | class 0 |
| AGGRESSIVE | 11 (6 motorway, 5 secondary: D6 has no aggressive secondary trip) | 134.1 min | class 1 |
| DROWSY | 12 | 168.0 min | **excluded; never relabelled**; described separately |

* Labels are **instructions given to the driver for the whole trip** on the same motorway (~25 km) and secondary-road (~16 km) routes. A window inherits its trip's label: it means "from an aggressively driven trip", not "contains a harsh manoeuvre".
* Mean trip speed is higher for aggressive trips on the same road (motorway 108.8 vs 98.1 km/h; secondary 97.2 vs 87.5 km/h). The resulting speed confound is measured (speed-only baseline, speed-matched test) and is much weaker than in v1.

### 1.5 Independence structure

| Unit | Count | Use |
|---|---|---|
| Drivers (each with own car) | 6 | outer **leave-one-driver-out** test; inner leave-one-driver-out tuning |
| Normal/Aggressive trips | 28 | trip-level evaluation |
| 60 s windows (50 % overlap) | 669 (417 Normal / 252 Aggressive) | samples, **not** independent |

### 1.6 Quality
Stable 10 Hz sampling, no duplicate timestamps, no stale (frozen) values. GPS starts a few seconds after the inertial stream, so speed is missing at the start of each trip (analysis only).

---

## 2. Ferreira et al. (2017): manoeuvre-level events

### 2.1 Source and licence
Ferreira Júnior, J. et al. (2017), *Driver behavior profiling: an investigation with different smartphone sensors and machine learning*, PLOS ONE 12(4): e0174959. Data: https://github.com/jair-jr/driverBehaviorDataset, cloned at the pinned commit `b65118d794432a559932a4f58b9b6dd612f0bb22` by `scripts/download_dataset.py --dataset ferreira`. The repository has **no licence file**, so the data is analysed locally and not redistributed (git-ignored).

### 2.2 Content (verified)
* 4 trips (16, 17, 20, 21) by 2 drivers (per the dataset README). `acelerometro_terra.csv` (raw accelerometer including gravity, **Earth frame, z up**) and `giroscopio_terra.csv`, at ~51 Hz. The gyroscope is interpolated onto the accelerometer timestamps.
* `groundTruth.csv`: **69 events**, 55 aggressive (acceleration 12, braking 12, left/right turn 11/11, left/right lane change 4/5) and **14 non-aggressive**. Trip 17 has no non-aggressive event (counts tested).
* Event times are aligned using `viagem.json` firstCollectionUptimeNanos.

### 2.3 Use
* **Within-dataset event study:** features over each event interval, leave-one-trip-out logistic regression (macro-F1 0.844, AUC 0.964; only 14 non-aggressive events, so this estimate is fragile).
* **Cross-dataset test:** the UAH model applied unchanged. It **does not transfer** (macro-F1 0.445, AUC 0.567; 83 % of event windows are outside the UAH training range). Ferreira is urban driving with scripted manoeuvres, and its label means "this manoeuvre was aggressive", not "this trip was driven aggressively".

---

## 3. Nazirkar (2021): v1 training data, audited and retired

> **Status:** used only by pipeline v1 (archived). The audit (`scripts/audit_nazirkar.py`, notebook 01) shows that its labels encode moving vs stationary, so v2 does not use it. The verification below is kept as the record.

### 3.1 Source and files

Downloaded from Mendeley Data; the SHA-256 of every file matches the Mendeley API manifest (`data/raw/nazirkar_2021/mendeley_file_manifest.json`).

| File | Rows | Content |
|---|---|---|
| `2_20210317_171452.csv` | 7,603 | trip starting 17:14:52 (`trip_1714`), 762 s |
| `1_20210317_184512.csv` | 6,646 | trip starting 18:45:12 (`trip_1845`), 667 s |
| `3_FinalDatasetCsv.csv` | 14,249 | the six inertial columns of both trips plus `label` |

### 3.2 Columns and units

| Column | Meaning | Unit (verified) | How it was verified |
|---|---|---|---|
| `Time` | wall clock `HH-MM-SS` | 1 s resolution | 10 rows per clock second → 10 Hz; sub-second time reconstructed from row order |
| `Acc X/Y/Z` | linear acceleration (gravity removed) | m/s² | per-axis mean ≈ 0, mean \|a\| ≈ 1.6 m/s² (raw accelerometers read ≈ 9.8) |
| `gyro_x/y/z` | angular velocity | rad/s | `gyro_y` follows the GPS heading rate (r = −0.73 / −0.64, slope ≈ −0.9 / −0.6); in °/s the slope would be ≈ 0.017 |
| `Speed` | GPS speed | m/s | distance / duration consistent |
| `Longitude, Latitude, Distance, Heading` | GPS | degrees / m / degrees | **not used** as inputs; coordinates are never displayed or redistributed |
| `label` (merged file) | 0 = Normal, 1 = Aggressive | — | from the dataset description |

Orientation: the phone stood upright on the dashboard; its y axis is the vehicle's yaw axis.

### 3.3 Labels

* **Alignment.** The merged file equals the 17:14 trip followed by the 18:45 trip, row for row (maximum absolute difference 4.9 × 10⁻⁷, i.e. rounding). The reverse order differs by up to 20 m/s². `data_loader.load_nazirkar()` re-checks this every time it runs, and raises an error if the check fails.
* **Granularity.** Labels are **segment-level**. The label changes 15 times (16 runs). One Normal run crosses the trip boundary, so after splitting at that boundary there are **17 segments: 9 Normal and 8 Aggressive**, 14–210 s long.
* **Volume.** 5,805 Normal rows (580.5 s, 40.7 %) and 8,444 Aggressive rows (844.4 s, 59.3 %).
* **Procedure.** The way segments were labelled (instructed manoeuvres or judgement after the drive) is **not documented**. We use the labels as given, call them "labelled Normal/Aggressive segments", and make no claim beyond them.
* **No third class.** There is no "Risky" or "Drowsy" label, and the project does not create one.

### 3.4 Independence structure

| Unit | Count | Use |
|---|---|---|
| Drivers / vehicles / phones | 1 / 1 / 1 (not stated; presumed) | driver-independent evaluation **impossible** |
| Trips | 2 (same day, roughly opposite directions) | outer **leave-one-trip-out** test |
| Labelled segments | 17 | inner **segment-grouped** cross-validation |
| 10 s windows (50 % overlap) | 259 (102 Normal / 157 Aggressive) | samples, **not** independent |

### 3.5 Quality

No missing values; no frozen stretches; 3–4 exact duplicate rows per file; 17–19 clock seconds per trip with a row count other than 10. Outliers (1.5·IQR rule on magnitudes, ≈ 5.5 % of samples) are concentrated in aggressive segments (≈ 9 % of aggressive vs ≤ 2 % of normal samples) and are kept as genuine events.

### 3.6 Why it was retired: labels coincide with motion

| | mean speed of each segment |
|---|---|
| Normal segments (9) | 0.03–2.24 m/s; 75.8 % of Normal rows below 1 m/s |
| Aggressive segments (8) | 4.27–8.65 m/s; 5.0 % of Aggressive rows below 1 m/s |

The rule "speed > 1 m/s ⇒ Aggressive" alone gives 87.2 % row accuracy. Labels strictly alternate within each trip; 71.9 % of Normal time is stationary; at 10 s only 19 moving Normal windows exist (15 from one segment); window speed AUC 0.94 (`reports/legacy_nazirkar/nazirkar_audit.json`). The v1 model was at chance level on moving windows. This is why v2 moved to UAH-DriveSet.

---

## 4. Field dataset (Wawage & Deshpande 2022)

### 4.1 Source and structure

20 RAR archives (23.9 MB) from Mendeley; all SHA-256 hashes match. `python scripts/download_dataset.py` downloads, verifies and extracts them.

* `Daywise data/Daywise data/Day-*`: 16 folders from May 2020 (`S` = start/outbound, `R` = return trip, per the paper's Table 4; `E` folders are undocumented). The 12 top-level `Day-*` archives are byte-identical copies.
* `Driver-1 … Driver-7`: 7 recording sessions from 2–4 Feb 2021. The paper does not map folders to drivers, vehicles (Figo, Swift, Nexon) or phones (Redmi 4, Mi A3).
* Per folder: `Accelerometer.csv`, `Gyroscope.csv` (`Timestamp, [Unix Timestamp,] Milliseconds, X, Y, Z`), plus some proximity, pressure and rotation-vector files. **Every `GPS.csv` is empty.**

### 4.2 Labels

**None.** No file, column or folder name encodes a behaviour. The paper mentions Normal/Aggressive/Risky classes but does not release them. `S`/`R` mean start/return, not safe/risky. The dataset therefore **cannot train or test a classifier**.

### 4.3 Units (verified)

* Accelerometer: raw, **including gravity**, in m/s² (mean magnitude 9.1–10.6). The phone lay nearly flat: gravity is mostly on +z, with a tilt of 7–11° that varies between sessions.
* Gyroscope: **rad/s**, not the documented °/s. The 99th percentile of |ω| is 0.13–1.5; in °/s, a whole urban trip would never turn faster than ~1.5 °/s.

### 4.4 Data quality

| Issue | Extent | Handling (`src/preprocessing.py`) |
|---|---|---|
| Exact repeated rows (same counter and values) | 63–97 % of rows | removed |
| Rows sharing a timestamp with different values | a few per file | averaged |
| **Stale values**: X/Y/Z held bit-identical for > 0.5 s while the counter advances | 68–93 % of each Driver session's span; 67–98 % of the Daywise recordings | treated as **missing**; the recording is split at the gap and the gap is never interpolated |
| Truncated or malformed rows | 13 non-numeric cells in 5 of 46 sensor files | dropped |
| Missing gyroscope | `Day-2R`, `Day-6R`; `Day-1S` gyroscope covers 209 of 1,033 s | only the overlapping time is used |
| Near-empty folders | `Day-4E1` (1–2 rows), `Driver-2` (12 s), `Day-3R` (5 s) | excluded by the minimum-duration rule |

**Usable field data:** about 2 minutes at the start of each Driver session (Driver-1, 3, 4, 5, 7: 121–131 s; Driver-6: 176 s) and about 1 minute per Daywise trip.

### 4.5 Use in the project

* Unlabelled demonstration trips in the GUI (`data/demo/wawage_driver-{1,4,6}.csv`: de-duplicated, stale values removed, synchronised at 25 Hz).
* Only ~2 minutes of genuine data per session survive cleaning, so the demo trips are short (the app notes that trip verdicts on trips under 5 min rest on few windows). Phone, mount, vehicle and roads differ from UAH. **Predictions on these trips cannot be verified**, and the app shows how many windows fall outside the training range.

---

## 5. Licensing and redistribution

* **UAH-DriveSet:** non-commercial use, no redistribution. Raw files are git-ignored and downloaded by script after accepting the licence. Window feature vectors are not committed. Aggregate results, the trained model, SHAP values and held-out predictions (with each window's mean speed) are shared.
* **Ferreira 2017:** no licence file, so it is analysed locally and not redistributed.
* **Wawage and Nazirkar:** CC BY 4.0, which permits redistribution and modification with attribution and an indication of changes.

* Raw data is **not committed** (`.gitignore`). It is re-downloaded by script, and the labelled CSVs are placed in `data/raw/nazirkar_2021/`.
* Small derived demo files are committed in `data/demo/` with attribution and a description of the changes (`data/demo/README.md`). GPS coordinates are removed from them.

## 6. Citations

1. Nazirkar, S. (2021). *Phone sensor data while driving a car and normal or aggressive driving behaviour classification* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/5stn873wft.1
2. Wawage, P. (2022). *Driver Behavior Detection Using Smartphone – Dataset* (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/9vr83n7z5j.2
3. Wawage, P., & Deshpande, Y. (2022). Smartphone sensor dataset for driver behavior analysis. *Data in Brief*, 41, 107992. https://doi.org/10.1016/j.dib.2022.107992
4. Romera, E., Bergasa, L. M., & Arroyo, R. (2016). Need data for driver behaviour analysis? Presenting the public UAH-DriveSet. *IEEE 19th International Conference on Intelligent Transportation Systems (ITSC)*, 387–392.
5. Ferreira Júnior, J., Carvalho, E., Ferreira, B. V., de Souza, C., Suhara, Y., Pentland, A., & Pessin, G. (2017). Driver behavior profiling: An investigation with different smartphone sensors and machine learning. *PLOS ONE*, 12(4), e0174959. https://doi.org/10.1371/journal.pone.0174959
