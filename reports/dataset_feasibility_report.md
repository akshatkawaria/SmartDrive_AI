# SmartDrive AI — Dataset Acquisition and Feasibility Report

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

`Milliseconds` is a per-file counter from the start of recording and is the only sub-second time base. Two gyroscope files (`Day-4S`, `Day-4E2`) contain **4 embedded header rows and a counter that resets**: several sessions were appended into one file (Day-4S's gyroscope spans 3,882 s against 996 s for its accelerometer). `Day-2R` and `Day-6R` have **no gyroscope file**, and `Day-1S`'s gyroscope covers only 209 s of a 1,033 s trip. `Day-4E1` holds 1–2 rows.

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
* **Driver files**: the signal is continuous, with gaps ≤0.06 s except for one 5.7 s gap in Driver-3. Each unique value is repeated 2–4 times, giving an effective rate of **~30 Hz**, below the documented 50 Hz. These are the cleanest recordings: **6 usable sessions of 9–30 min, ~1.8 h in total** (Driver-2 is unusable at 12 s).

No NaNs or non-numeric cells occur outside the concatenated header rows.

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

## 9. Options (decision needed from the team)

1. **Request the labels from the authors** (corresponding authors' e-mails are in the paper). This is worth doing in parallel, but the project cannot depend on a reply.
2. **Recommended: train and evaluate on a publicly labelled smartphone driving dataset, and use this Mendeley dataset as real, unlabelled field data.** The Mendeley data would serve for cleaning/EDA demonstrations, out-of-distribution inference in the GUI, and a domain-shift discussion. Candidates are listed below. Each one's access, licence, sensors and label granularity **must be verified before adoption**, exactly as was done here, and the class set may differ from Normal/Aggressive/Risky.
   * Ferreira Jr. et al., *Driver behavior profiling: An investigation with different smartphone sensors and machine learning*, PLoS ONE 12(4) e0174959, 2017. This is reference [1] of the Mendeley paper and is reported to have **event-level** ground truth for aggressive manoeuvres versus non-aggressive events.
   * UAH-DriveSet (Romera, Bergasa & Arroyo, IEEE ITSC 2016). It is reported to have **trip-level** Normal / Aggressive / Drowsy behaviours performed by several drivers and vehicles.
3. **Use only this dataset and change the task to an unsupervised one.** Cluster windows into driving-intensity regimes, and add a transparent, literature-threshold harsh-event detector that is clearly presented as a heuristic, not ground truth. This is honest, but it **cannot meet "model evaluation with appropriate metrics"** in the supervised sense. Training classifiers on rule-made labels would be circular, so this option is not recommended as the primary design.

Not acceptable under the project rules: treating `S`/`R` folder suffixes, Driver numbers or thresholded signals as behaviour ground truth.
