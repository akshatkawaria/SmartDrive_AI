# SmartDrive AI: Dataset Documentation

This document describes the two datasets used by SmartDrive AI, how each was obtained and verified, and what each can and cannot support. Every figure was measured on the downloaded files: see `notebooks/01_data_understanding.ipynb`, `reports/dataset_inventory.csv` and `reports/dataset_feasibility_report.md` (the full verification log, including corrections).

| | Labelled dataset (training and evaluation) | Field dataset (unlabelled demonstration) |
|---|---|---|
| Title | *Phone sensor data while driving a car and normal or aggressive driving behaviour classification*, v1 | *Driver Behavior Detection Using Smartphone – Dataset*, v2 |
| Creator | Shardul Nazirkar | Pawan Wawage, Yogesh Deshpande (Vishwakarma Institute of Information Technology, Pune) |
| Published | 2021-06-03 | 2022-01-28 |
| DOI | 10.17632/5stn873wft.1 | 10.17632/9vr83n7z5j.2; article doi:10.1016/j.dib.2022.107992 |
| Licence | CC BY 4.0 | CC BY 4.0 |
| Role | supervised training, validation, testing | cleaning showcase, domain-shift analysis, GUI demo trips |

---

## 1. Labelled dataset (Nazirkar 2021)

### 1.1 Source and files

Downloaded from Mendeley Data; the SHA-256 of every file matches the Mendeley API manifest (`data/raw/nazirkar_2021/mendeley_file_manifest.json`).

| File | Rows | Content |
|---|---|---|
| `2_20210317_171452.csv` | 7,603 | trip starting 17:14:52 (`trip_1714`), 762 s |
| `1_20210317_184512.csv` | 6,646 | trip starting 18:45:12 (`trip_1845`), 667 s |
| `3_FinalDatasetCsv.csv` | 14,249 | the six inertial columns of both trips plus `label` |

### 1.2 Columns and units

| Column | Meaning | Unit (verified) | How it was verified |
|---|---|---|---|
| `Time` | wall clock `HH-MM-SS` | 1 s resolution | 10 rows per clock second → 10 Hz; sub-second time reconstructed from row order |
| `Acc X/Y/Z` | linear acceleration (gravity removed) | m/s² | per-axis mean ≈ 0, mean \|a\| ≈ 1.6 m/s² (raw accelerometers read ≈ 9.8) |
| `gyro_x/y/z` | angular velocity | rad/s | `gyro_y` follows the GPS heading rate (r = −0.73 / −0.64, slope ≈ −0.9 / −0.6); in °/s the slope would be ≈ 0.017 |
| `Speed` | GPS speed | m/s | distance / duration consistent |
| `Longitude, Latitude, Distance, Heading` | GPS | degrees / m / degrees | **not used** as inputs; coordinates are never displayed or redistributed |
| `label` (merged file) | 0 = Normal, 1 = Aggressive | — | from the dataset description |

Orientation: the phone stood upright on the dashboard; its y axis is the vehicle's yaw axis.

### 1.3 Labels

* **Alignment.** The merged file equals the 17:14 trip followed by the 18:45 trip, row for row (maximum absolute difference 4.9 × 10⁻⁷, i.e. rounding). The reverse order differs by up to 20 m/s². `data_loader.load_nazirkar()` re-checks this every time it runs, and raises an error if the check fails.
* **Granularity.** Labels are **segment-level**. The label changes 15 times (16 runs). One Normal run crosses the trip boundary, so after splitting at that boundary there are **17 segments: 9 Normal and 8 Aggressive**, 14–210 s long.
* **Volume.** 5,805 Normal rows (580.5 s, 40.7 %) and 8,444 Aggressive rows (844.4 s, 59.3 %).
* **Procedure.** The way segments were labelled (instructed manoeuvres or judgement after the drive) is **not documented**. We use the labels as given, call them "labelled Normal/Aggressive segments", and make no claim beyond them.
* **No third class.** There is no "Risky" or "Drowsy" label, and the project does not create one.

### 1.4 Independence structure

| Unit | Count | Use |
|---|---|---|
| Drivers / vehicles / phones | 1 / 1 / 1 (not stated; presumed) | driver-independent evaluation **impossible** |
| Trips | 2 (same day, roughly opposite directions) | outer **leave-one-trip-out** test |
| Labelled segments | 17 | inner **segment-grouped** cross-validation |
| 10 s windows (50 % overlap) | 259 (102 Normal / 157 Aggressive) | samples, **not** independent |

### 1.5 Quality

No missing values; no frozen stretches; 3–4 exact duplicate rows per file; 17–19 clock seconds per trip with a row count other than 10. Outliers (1.5·IQR rule on magnitudes, ≈ 5.5 % of samples) are concentrated in aggressive segments (≈ 9 % of aggressive vs ≤ 2 % of normal samples) and are kept as genuine events.

### 1.6 Known threat to validity: labels coincide with motion

| | mean speed of each segment |
|---|---|
| Normal segments (9) | 0.03–2.24 m/s; 75.8 % of Normal rows below 1 m/s |
| Aggressive segments (8) | 4.27–8.65 m/s; 5.0 % of Aggressive rows below 1 m/s |

The rule "speed > 1 m/s ⇒ Aggressive" alone gives 87.2 % row accuracy. Notebook 07 and `reports/analysis_results.json` show that the trained models are at chance level once only moving windows are considered. Every result must be read in this light.

---

## 2. Field dataset (Wawage & Deshpande 2022)

### 2.1 Source and structure

20 RAR archives (23.9 MB) from Mendeley; all SHA-256 hashes match. `python scripts/download_dataset.py` downloads, verifies and extracts them.

* `Daywise data/Daywise data/Day-*`: 16 folders from May 2020 (`S` = start/outbound, `R` = return trip, per the paper's Table 4; `E` folders are undocumented). The 12 top-level `Day-*` archives are byte-identical copies.
* `Driver-1 … Driver-7`: 7 recording sessions from 2–4 Feb 2021. The paper does not map folders to drivers, vehicles (Figo, Swift, Nexon) or phones (Redmi 4, Mi A3).
* Per folder: `Accelerometer.csv`, `Gyroscope.csv` (`Timestamp, [Unix Timestamp,] Milliseconds, X, Y, Z`), plus some proximity, pressure and rotation-vector files. **Every `GPS.csv` is empty.**

### 2.2 Labels

**None.** No file, column or folder name encodes a behaviour. The paper mentions Normal/Aggressive/Risky classes but does not release them. `S`/`R` mean start/return, not safe/risky. The dataset therefore **cannot train or test a classifier**.

### 2.3 Units (verified)

* Accelerometer: raw, **including gravity**, in m/s² (mean magnitude 9.1–10.6). The phone lay nearly flat: gravity is mostly on +z, with a tilt of 7–11° that varies between sessions.
* Gyroscope: **rad/s**, not the documented °/s. The 99th percentile of |ω| is 0.13–1.5; in °/s, a whole urban trip would never turn faster than ~1.5 °/s.

### 2.4 Data quality

| Issue | Extent | Handling (`src/preprocessing.py`) |
|---|---|---|
| Exact repeated rows (same counter and values) | 63–97 % of rows | removed |
| Rows sharing a timestamp with different values | a few per file | averaged |
| **Stale values**: X/Y/Z held bit-identical for > 0.5 s while the counter advances | 68–93 % of each Driver session's span; 67–98 % of the Daywise recordings | treated as **missing**; the recording is split at the gap and the gap is never interpolated |
| Truncated or malformed rows | 13 non-numeric cells in 5 of 46 sensor files | dropped |
| Missing gyroscope | `Day-2R`, `Day-6R`; `Day-1S` gyroscope covers 209 of 1,033 s | only the overlapping time is used |
| Near-empty folders | `Day-4E1` (1–2 rows), `Driver-2` (12 s), `Day-3R` (5 s) | excluded by the minimum-duration rule |

**Usable field data:** about 2 minutes at the start of each Driver session (Driver-1, 3, 4, 5, 7: 121–131 s; Driver-6: 176 s) and about 1 minute per Daywise trip.

### 2.5 Use in the project

* Unlabelled demonstration trips in the GUI (`data/demo/wawage_driver-{1,4,6}.csv`: de-duplicated, stale values removed, synchronised at 25 Hz).
* Domain-shift analysis: different phone, mount, vehicle and orientation. On the genuine data the deployed model predicts 0–3 % aggressive time; window intensities resemble the labelled Normal class. **These predictions cannot be verified.**

---

## 3. Dataset considered but not used: UAH-DriveSet

Romera, Bergasa & Arroyo (2016), *IEEE ITSC*, 387–392. It reports 6 drivers and trip-level Normal/Drowsy/Aggressive behaviour. Its server reset every connection from this environment, so nothing could be verified. As far as the publication describes it, it provides no raw gyroscope stream, and "Drowsy" is a distinct state that must not be renamed "Risky". It is recommended future work (see the final report, chapter 23).

---

## 4. Licensing and redistribution

Both datasets are CC BY 4.0, which permits redistribution and modification with attribution and an indication of changes.

* Raw data is **not committed** (`.gitignore`). It is re-downloaded by script, and the labelled CSVs are placed in `data/raw/nazirkar_2021/`.
* Small derived demo files are committed in `data/demo/` with attribution and a description of the changes (`data/demo/README.md`). GPS coordinates are removed from them.

## 5. Citations

1. Nazirkar, S. (2021). *Phone sensor data while driving a car and normal or aggressive driving behaviour classification* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/5stn873wft.1
2. Wawage, P. (2022). *Driver Behavior Detection Using Smartphone – Dataset* (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/9vr83n7z5j.2
3. Wawage, P., & Deshpande, Y. (2022). Smartphone sensor dataset for driver behavior analysis. *Data in Brief*, 41, 107992. https://doi.org/10.1016/j.dib.2022.107992
4. Romera, E., Bergasa, L. M., & Arroyo, R. (2016). Need data for driver behaviour analysis? Presenting the public UAH-DriveSet. *IEEE 19th International Conference on Intelligent Transportation Systems (ITSC)*, 387–392.
