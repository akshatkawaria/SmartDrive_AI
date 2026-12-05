# SmartDrive AI — Dataset Acquisition and Feasibility Report

> **Summary:** Dataset A (Wawage 2022, §1–9) has no labels. Dataset B (Nazirkar 2021, §10) has binary segment-level labels that are strongly confounded with vehicle motion. Dataset C (UAH-DriveSet, §11) could not be obtained. **Decision (§13): binary Normal/Aggressive on B, with leave-one-trip-out testing and explicit confound controls; A used as unlabelled field data.**

*Status: Phase 0 (dataset verification). Prepared before any model work, as required.*
*Every number here comes from `scripts/build_inventory.py` → `reports/dataset_inventory.csv`, run on the files downloaded from Mendeley. Nothing has been cleaned or modified.*

## 1. Acquisition

| Item | Value |
|---|---|
| Dataset | *Driver Behavior Detection Using Smartphone – Dataset*, version 2 |
| DOI | 10.17632/9vr83n7z5j.2 (the paper's specification table cites `.1` but links to v2) |
| Published | 2022-01-28 |
| Author / institution | Pawan Wawage; Vishwakarma Institute of Information Technology, Pune |
| Licence | **CC BY 4.0** (redistribution and modification allowed with attribution and a note of changes) |
| Paper | Wawage P., Deshpande Y. "Smartphone Sensor Dataset for Driver Behavior Analysis", *Data in Brief* 41 (2022) 107992, doi:10.1016/j.dib.2022.107992, PMC8914310 |
| Files | 20 RAR archives, 23.9 MB in total; **all 20 SHA-256 hashes match** the Mendeley API manifest |
| Reproduce | `python scripts/download_dataset.py` (needs `curl` and `unar` or `7z`) |

## 2. Directory structure (verified)

```
Day-1R … Day-7S   (12 archives)   ── byte-identical copies of folders inside "Daywise data"
Daywise data/Daywise data/
    Day-1S Day-1R Day-2S Day-2R Day-3S Day-3R Day-3E
    Day-4S Day-4R Day-4E1 Day-4E2 Day-4E3 Day-5S Day-6S Day-6R Day-7S     (16 folders)
Driver-1 … Driver-7                (7 folders)
```

* Per folder: `Accelerometer.csv`, `Gyroscope.csv`, plus some of `Proximity.csv`, `Pressure.csv`, `RotationVector.csv`, `GPS.csv` (**every GPS.csv is 0 bytes**), and a few `.xlsx` duplicates of the CSVs (same 5 columns, no extra sheets).
* I checked the 12 top-level `Day-*` archives with `diff -r`: each is identical to its counterpart in `Daywise data`. **`Daywise data` is therefore the canonical source**, and 3 folders exist only there: `Day-3E`, `Day-4E1`, `Day-4E2`, `Day-4E3`.
* Meaning of the names, **from the paper (Table 4)**: `S` = **start** (outbound) trip and `R` = **return** trip. They do **not** mean *Safe*/*Risky*. The `E` folders are not described anywhere.
* `Driver-N` folders (paper Table 3): seven recording sessions on 2–4 Feb 2021.

## 3. File formats

| Collection | Columns | Timestamp text | Notes |
|---|---|---|---|
| Daywise 2020 (Day-1S, 1R, 2S) | `Timestamp, Milliseconds, X, Y, Z` | `23-05-2020 13:17` (minute resolution) | |
| Daywise 2020 (others) | `Timestamp, Milliseconds, X, Y, Z` | `2020-05-25 08:01:43` (second resolution) | two date formats in one collection |
| Driver sessions 2021 | `Timestamp, Unix Timestamp, Milliseconds, X, Y, Z` | `02-02-21 10:28` (minute) | Unix column holds seconds |

`Milliseconds` is a per-file counter from the start of recording and is the only sub-second time base. *Correction (Phase 1):* Phase 0 said two gyroscope files (`Day-4S`, `Day-4E2`) contained embedded header rows and concatenated sessions. That was a misreading of the inventory: the "4" was the count of empty cells in a **truncated final line** (an incomplete write, e.g. `2`). The counter is otherwise monotonic and each file holds a single session. Day-4S's gyroscope simply kept logging ~48 min longer than its accelerometer (to 09:01); only the overlapping period is usable. The loader still handles embedded headers and counter resets defensively. `Day-2R` and `Day-6R` have **no gyroscope file**, and `Day-1S`'s gyroscope covers only 209 s of a 1,033 s trip. `Day-4E1` holds 1–2 rows.

## 4. Labels — the critical finding

* **No CSV, XLSX or metadata file contains a behaviour label.** No column, file name or folder name encodes Normal/Aggressive/Risky.
* The paper says only: *"We were able classify the driving behavior into normal/aggressive/risky driving category after applying different MLAs on the dataset [3]."* Reference [3] is Baheti et al., *Detection of Distracted Driver Using Convolutional Neural Network* (CVPRW 2018), an **image-based** distracted-driver paper. It does not describe how this sensor data was labelled.
* The paper does not say which trips, segments or sessions were driven normally, aggressively or riskily. Nor does it say whether drivers were instructed to drive in a given style.

**Conclusion: the published dataset provides no ground-truth labels at any granularity: not per sample, not per event, not per trip.** The three classes are mentioned in the description but never released. A supervised Normal/Aggressive/Risky classifier **cannot be trained or evaluated on this dataset alone** without inventing labels, which the project rules forbid.

## 5. Discrepancies between the description, the paper and the files

| Topic | Mendeley description | Paper | Files |
|---|---|---|---|
| Drivers | 3 | "drivers"; Table 3 lists 7 folders | 7 `Driver-N` folders + 16 day folders; **no folder→driver mapping** |
| Driver age | 35–40 | 30–35 | — |
| Phones | Redmi 4, Mi A3 | Redmi 4 only (Table 5) | no device metadata |
| Vehicles | Figo, Swift, Nexon | same | **no folder→vehicle mapping** |
| Sampling | 50 Hz | 50 Hz | logging cadence **~100 Hz (10 ms)**; unique samples far fewer (see §6) |
| Gyro units | °/s | °/s | values strongly indicate **rad/s** (see §7) |
| Driver-2 | — | 10:45–10:54 (9 min) | **12 s** of data |
| Trip length | — | ~25 min, 17.2 km | Daywise outbound accel ≈ 16–19 min |
| Folders | — | "seven subfolders" per day | up to 16 day folders, incl. undocumented `E` folders |

## 6. Data quality: duplicated rows and effective sampling

An *exact repeat* is a row identical to the previous row in every column (timestamp, counter and X/Y/Z). These rows are logging artefacts, not observations.

| Collection | Exact-repeat rows | Longest repeat run | Unique samples / s | Median Δt between unique samples |
|---|---|---|---|---|
| Daywise 2020 | **74–97 %** (typically ~90 %) | 218–556 rows (median ~270) | **3–26 /s** (typically 7–13) | 10 ms |
| Driver sessions 2021 (excl. Driver-2) | **63–71 %** | 4–6 rows (Driver-3: 271–328) | **29–37 /s** | 23–44 ms |

Interpretation, preliminary and to be confirmed in Phase 2:

* **Daywise files**: the logger wrote genuine 100 Hz data in short bursts, then froze, repeating the last row for ~265 rows at a time. In Day-3S, for example, 102,051 rows cover 1,020 s, but only 8,445 rows are unique: **about 85 s of real signal per 17-minute trip, fragmented across the trip**. Most of each trip is unobserved.
* **Driver files**: ~~the signal is continuous, ~30 Hz, 6 usable sessions, ~1.8 h~~. *Superseded by §6a:* the counter advances with gaps ≤0.06 s, but the values are frozen for most of each session; only the first ~2 min is genuine (100 Hz). (Driver-2 is unusable at 12 s.)

No NaNs or non-numeric cells occur apart from the two truncated final lines.

### 6a. Correction (Phase 2): frozen sensor values. Most field data is stale

Phase 0 described the Driver sessions as "continuous, ~30 Hz, ~1.8 h usable". **That was wrong.** Phase 0 removed only rows whose counter *and* values repeated. During Phase 2, prediction outputs that were implausibly uniform led to a second check, `preprocessing.frozen_mask`. It flags samples where X/Y/Z stay *bit-identical* for more than 0.5 s while the counter keeps advancing. A real MEMS accelerometer or gyroscope always shows noise, so such holds are logger stalls, not measurements. Results (`genuine_seconds_est` in `reports/dataset_inventory.csv`):

| Collection | Recording span | Genuine (non-stale) data | Where |
|---|---|---|---|
| Driver sessions (6 usable) | 548–1,783 s | **122–178 s each (~13.5 min in total)** | the first ~2 min of each session, plus a few seconds at the end |
| Daywise trips | 245–1,112 s | **~61–80 s each** | the first ~1 min of each trip, plus a few seconds at the end |
| Nazirkar (labelled) | 666–762 s | 100 % (no frozen stretches) | — |

Both sensors stall at the same moment, which suggests the recording app stopped receiving sensor events after a fixed period (possibly when the screen switched off; this is a **hypothesis**, not verified). The pipeline now treats stale stretches as missing data: they become gaps that split the recording and are never interpolated or classified. **The usable field data is therefore ~13.5 min of Driver sessions plus ~1 min per day-wise trip**, all from the start of each recording.

## 7. Units

* **Accelerometer**: the mean magnitude is 9.1–10.6 over all recordings. This is consistent with **m/s² including gravity** (raw `TYPE_ACCELEROMETER`). Gravity removal will be needed for longitudinal and lateral features.
* **Gyroscope**: the 99th percentile of |ω| is 0.13–1.5 and the maximum is ~6. In °/s, a whole urban trip would then never turn faster than ~1 °/s, which is physically implausible: a 90° turn over 3 s is ~30 °/s. In **rad/s** (Android's native gyroscope unit) these values are 7–86 °/s, which is plausible. *Planned confirmation:* integrate yaw rate over an identified turn, where the result should be ≈ π/2.

## 8. Feasibility verdict

| Proposed component | Supported by this dataset? |
|---|---|
| Sensor loading, cleaning, de-duplication, synchronisation | **Yes**, and it is a substantive, demonstrable cleaning task |
| Signal processing, magnitudes, jerk, filtering, EDA | **Yes** (Driver sessions best; Daywise heavily fragmented) |
| Windowing and feature extraction | **Yes** |
| **Supervised Normal/Aggressive/Risky classification with real ground truth** | **No.** No labels exist |
| Group-aware evaluation by driver | **No** driver identities; only sessions or days can serve as groups |
| Vehicle/phone comparisons | **No.** No mapping exists |
| Trip-level summaries, risk timeline, GUI | Yes, *if* a model trained on genuine labels exists |

## 9. Options considered in Phase 0

1. Ask the Wawage authors for labels (still open; not relied upon).
2. Train on a publicly labelled dataset and use Wawage as unlabelled field data (**chosen; see §10–§13**).
3. Unsupervised analysis of Wawage only (rejected: it cannot meet the supervised-evaluation requirement).

Not acceptable under the project rules: treating `S`/`R` suffixes, Driver numbers or thresholded signals as behaviour ground truth.

---

# Phase 0b: additional candidate datasets (2026-12-04)

## 10. Candidate B: Nazirkar (2021), Mendeley `5stn873wft` v1 (downloaded and verified)

| Item | Value |
|---|---|
| Title | *Phone sensor data while driving a car and normal or aggressive driving behaviour classification* |
| DOI / licence | 10.17632/5stn873wft.1 / **CC BY 4.0**; published 2021-06-03; contributor Shardul Nazirkar; no paper, no institution |
| Files (SHA-256 verified) | `1_20210317_184512.csv` (6,646 rows), `2_20210317_171452.csv` (7,603 rows), `3_FinalDatasetCsv.csv` (14,249 rows) |
| Trip files' columns | `Longitude, Latitude, Speed, Distance, Time, Acc X, Acc Y, Acc Z, Heading, gyro_x, gyro_y, gyro_z` |
| Merged file's columns | `Acc X, Acc Y, Acc Z, gyro_x, gyro_y, gyro_z, label` (0 = normal, 1 = aggressive per the description) |
| Location stored in raw files | GPS coordinates in Pune; we do not redistribute or display them |

**Verified structure**

* The merged file is **exactly** trip 2 (17:14–17:27) followed by trip 1 (18:45–18:56), row for row (max abs difference 5e-7, i.e. rounding). The opposite order does not match. Only the `label` column is new.
* Recordings: **2 trips, the same day (2021-03-17), 1 phone, presumably 1 driver and 1 car** (not stated). Durations are 762 s and 666 s, ~2.1 km each, roughly opposite directions on the same roads.
* Sampling: **exactly 10 rows in every wall-clock second** (5th–95th percentile 10/10/10) with no missing seconds → **10 Hz**. The timestamp has 1 s resolution (`HH-MM-SS`), so sub-second times come from row order.
* Quality: no NaNs; 3–4 exact duplicate rows per file; 5–6 repeated sensor rows. Clean.
* Accelerometer: per-axis mean ≈ 0, mean |a| ≈ 1.6 → **gravity already removed** (linear acceleration); units consistent with **m/s²**.
* Gyroscope: `gyro_y` correlates with the GPS heading rate (r = −0.64 / −0.73) with slope ≈ −0.6 to −0.9 rad/s per unit, so the unit is **rad/s**, with y as the yaw axis (phone upright on the dashboard). The Wawage phone lay flat, so **the axes are not comparable across datasets**.
* `Speed` is in m/s: distance 2,074 m over 666 s gives 3.1 m/s, against a mean `Speed` of 4.0.

**Label granularity: segment-level, not per trip.** The label switches 15 times, giving 16 contiguous segments (8 normal, 8 aggressive) of 16–210 s. *(Phase 1 note: the run that crosses the trip boundary is split at the boundary, giving the **17 segments, 9 normal and 8 aggressive, 14–210 s**, used everywhere else in the project.)* One "normal" segment runs straight from the end of trip 2 into the start of trip 1, so the labels were evidently applied after merging. 5,805 rows are normal (40.7 %) and 8,444 aggressive (59.3 %). Nothing documents how segments were labelled (instructed manoeuvres or post-hoc judgement).

**Critical confound: label ≈ vehicle moving vs stopped.**

| | Speed p10 | p25 | median | p75 | p90 | Share of rows with speed < 1 m/s |
|---|---|---|---|---|---|---|
| label 0 "normal" | 0.0 | 0.0 | 0.0 | 0.94 | 4.47 | **75.8 %** |
| label 1 "aggressive" | 2.04 | 3.85 | 5.62 | 7.83 | 10.27 | 5.0 % |

The rule **"speed > 1 m/s ⇒ aggressive" alone reaches 87.2 % row accuracy** (majority baseline 59.3 %). A model trained on these labels can score well simply by detecting whether the car is moving. Any evaluation must therefore control for this, and claims must be scoped accordingly.

**Independence for evaluation:** 2 trips and 16 segments; 1 driver/car/phone. Driver-independent evaluation is impossible. The defensible options are **leave-one-trip-out** (each trip contains both classes) for the held-out test, and **segment-grouped CV** inside the training trip for tuning.

## 11. Candidate C: UAH-DriveSet (not verified, server unreachable)

> **Superseded by §14:** the download succeeded in Phase 2 and every point below was then checked against the files.

Romera, E., Bergasa, L. M., & Arroyo, R. (2016). *Need data for driver behaviour analysis? Presenting the public UAH-DriveSet.* IEEE ITSC 2016, 387–392.

I added its host (www.robesafe.uah.es) to this environment's allow-list, but the server reset every HTTPS connection, so **nothing below was verified from files**. As reported in the publication: 6 drivers with their own vehicles; **trip-level** instructed behaviours Normal, Drowsy and Aggressive on a motorway and a secondary road; ~500 min; recorded with the DriveSafe iPhone app (accelerometer at 10 Hz, plus GPS, lane and vehicle detection, and video). To our knowledge it provides accelerometer and orientation angles **but no raw gyroscope angular-velocity stream**; this must be checked before use. Drowsy is a distinct state and **must not be relabelled as Risky**.

## 12. Comparison

| Criterion | A: Wawage 2022 (9vr83n7z5j) | B: Nazirkar 2021 (5stn873wft) | C: UAH-DriveSet 2016 |
|---|---|---|---|
| Accessible here / verified | ✅ / ✅ | ✅ / ✅ | ❌ / ❌ (from the publication only) |
| Licence | CC BY 4.0 | CC BY 4.0 | research use (unverified) |
| Accelerometer + gyroscope | ✅ raw accel (with gravity) + gyro (rad/s) | ✅ linear accel + gyro (rad/s) | accel + orientation; raw gyro doubtful |
| Behaviour labels | ❌ none | ✅ binary, **segment-level** | ✅ 3 states, trip-level (reported) |
| Independent groups | 6 usable sessions, no driver mapping | 2 trips, 16 segments, 1 driver | 6 drivers (reported) |
| Effective sampling | ~30 Hz (Driver sessions); fragmented 100 Hz bursts (Daywise); *only the first 1–3 min genuine (§6a)* | 10 Hz, very regular | 10 Hz accel (reported) |
| Data quality | poor: 63–97 % duplicate rows; only the first 1–3 min of each recording is genuine (§6a) | good | unknown |
| Main threat to validity | no ground truth | **label confounded with moving/stopped**; single driver | not obtainable here; no gyro |

## 13. Recommendation and decision (Phase 0b, superseded by §15)

**Supervised scope: binary Normal (0) vs Aggressive (1) window classification, trained and evaluated on Nazirkar (B).** It is the only verified, obtainable dataset that has genuine behaviour labels *and* both sensors the project is about. Wawage (A) is kept as **real unlabelled field data**: cleaning showcase, EDA, GUI demo trips and a domain-shift analysis. UAH-DriveSet (C) is documented as the stronger multi-driver benchmark for future work if the team obtains it manually.

To keep this defensible:

1. **No three-class claim.** The binary labels are not mapped to three classes, and nothing is called "Risky". The dashboard reports Normal/Aggressive and an experimental share of aggressive-predicted time.
2. **Leakage control.** Windows are cut *inside* each labelled segment, so no window mixes labels. Outer test = **leave-one-trip-out** (both directions reported). Hyperparameters are tuned with **segment-grouped CV inside the training trip only**.
3. **Confound control.** GPS speed is **never a model input** (the GUI uses phone inertial sensors only). We report a **speed-only baseline**, and evaluate the models again on the **moving-only subset** (window mean speed above a threshold), to measure how much of the performance comes from detecting motion rather than aggressiveness.
4. **Orientation.** Phones differ in orientation across datasets, so we compare axis-wise and **orientation-invariant (magnitude-based)** feature sets. The model applied to uploaded trips uses the orientation-invariant set unless the results show it is clearly inadequate.
5. **Unit harmonisation.** Gyroscope in rad/s for both datasets. For raw accelerometer input (Wawage, user uploads), gravity is removed with a low-pass gravity estimate before features are computed, which matches the linear acceleration the model was trained on.
6. **Common rate.** Everything is resampled to the **10 Hz** grid of the labelled dataset, with anti-alias filtering before downsampling.
7. **Stated limitations.** One driver, one phone, two trips; undocumented labelling procedure; label/motion confound. Reported metrics describe this dataset only, not general driver behaviour.


---

# Phase 2: the v1 failure and the move to UAH-DriveSet (2026-12-05)

## 14. Why the Phase 0b decision failed, and what was verified next

**Audit of v1** (`scripts/audit_nazirkar.py` → `reports/legacy_nazirkar/nazirkar_audit.json`, notebook 01). The confound predicted in §10 is worse than a nuisance: Nazirkar labels **strictly alternate** within each trip, and Normal time is **71.9 % stationary**. At 10 s only 19 moving Normal windows exist (15 from one segment). Window speed AUC is 0.94, and the inertial features correlate with speed (ρ 0.68–0.76). The trained v1 model lost to a GPS-speed-only baseline (0.791 vs 0.843) and was at chance on moving windows. The labels encode motion state, so no change of model can fix this.

**UAH-DriveSet, verified from the files** (licence accepted by the project owner: non-commercial use, no redistribution, cite Romera et al. 2016):

| Item | Verified value |
|---|---|
| Trips / drivers | 40 / 6 (each driver with own car) |
| Behaviours | NORMAL 17 (two secondary-road repetitions per driver, D6 one), AGGRESSIVE 11 (D6 has no aggressive secondary trip), DROWSY 12 |
| Driving time | 221.9 / 134.1 / 168.0 min |
| Inertial data | 10 Hz user acceleration (g, gravity removed, device frame) + roll/pitch/yaw in **radians** (the reader tool says degrees) |
| Gyroscope | **not provided**; rates reconstructed from attitude (ω·ĝ = yaw rate exactly) |
| Axes | gravity on x (40/40 trips); z longitudinal (r with GPS acceleration > 0 in every trip, median 0.33); yaw rate vs GPS course rate median r −0.79 |
| Labels | trip-level driver instructions; `SEMANTIC` files are the app's own scores and are **not** used as labels |
| Speed confound | aggressive trips ~5–11 km/h faster on the same road; held-out speed-only macro-F1 0.68 (vs 0.84 in v1) |

**Ferreira et al. (2017)**, verified: 4 trips, 2 drivers (per README), Earth-frame raw accelerometer and gyroscope at ~51 Hz, 69 timed events (55 aggressive, 14 non-aggressive). No licence file, so it is analysed only and not redistributed.

## 15. Decision (Phase 2)

* **Train and evaluate on UAH-DriveSet**, Normal vs Aggressive, with **nested leave-one-driver-out** evaluation. Drowsy is excluded and never relabelled.
* **Ferreira**: separate within-dataset event study plus a cross-dataset test of the UAH model, never pooled.
* **Wawage**: unlabelled demo trips. **Nazirkar**: v1 record, audited.
* Results (details in `reports/methodology.md` §11): leave-one-driver-out macro-F1 **0.832** (speed-only 0.681; speed-matched 0.840 with speed AUC 0.50), trip level 26/28. The model does **not** transfer to Ferreira's urban manoeuvres (macro-F1 0.445; 83 % of windows outside the training range).
