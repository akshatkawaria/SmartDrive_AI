# SmartDrive AI: Methodology

This document describes the complete pipeline from raw files to the dashboard. Each step names the module that implements it. Training, the command-line tool (`python -m src.predict`) and the Streamlit app call **the same functions**, and a test (`tests/test_app.py::test_gui_upload_matches_cli_exactly`) checks that GUI and CLI results are identical.

```
raw CSV ─► validation ─► cleaning ─► 10 Hz grid + sync ─► gravity removal ─► low-pass ─► magnitudes, jerk
        (validation.py)  (preprocessing.py)               (signal_processing.py)
   ─► sliding windows ─► 36 features ─► scaler + model ─► window probabilities ─► time-coverage risk index
      (windowing.py)    (feature_extraction.py)  (train.py / predict.py)          (risk.py)
```

## 1. Problem definition

* **Task:** binary classification of 10-second windows of smartphone inertial data as **Normal (0)** or **Aggressive (1)** driving, as labelled in Nazirkar (2021). The trip summary is the share of time predicted aggressive.
* **Why binary:** the only verified, obtainable dataset with genuine labels and both sensors has two classes (`reports/dataset_feasibility_report.md` §13). Binary labels are not converted into three classes, and no "Risky" class is invented.
* **Inputs:** accelerometer and gyroscope only. GPS speed is never a model input; it is used only to analyse the confound.
* **Not claimed:** accident prediction, driver identification, or validated detection of aggressive driving style.

## 2. Data loading (`src/data_loader.py`)

* Labelled trips: `Time` (`HH-MM-SS`) → seconds since trip start. Rows within a clock second are spread evenly (row *k* of *n* → second + *k*/*n*). The merged label file is aligned with the trips by verified row equality (max |Δ| < 10⁻³ required), and each row receives `segment_uid` and `label_provenance`.
* Field data (`Accelerometer.csv`/`Gyroscope.csv`): the `Milliseconds` counter → seconds. Embedded header rows are dropped; counter resets start a new session.
* Uploads: SmartDrive format (`time_s, acc_x … gyro_z`, case-insensitive aliases) or the Nazirkar trip format. Non-numeric cells become NaN and are reported by validation, never silently replaced.

## 3. Validation (`src/validation.py`)

Errors (analysis refused): missing columns, empty file, no valid timestamps, no numeric sensor values, sampling rate below 8 Hz, duration under 10 s.
Warnings (analysis continues): partially missing or non-numeric values, backward time steps, gaps over 0.5 s, irregular sampling (coefficient of variation of Δt > 0.5), constant columns.

## 4. Cleaning, resampling and synchronisation (`src/preprocessing.py`)

1. **Exact repeats** (same time and values): removed. They are logging artefacts.
2. **Duplicate timestamps** with different values: averaged.
3. **Stale values:** X/Y/Z bit-identical for more than `MAX_FROZEN_S` = 0.5 s while the time advances. Real MEMS sensors always show noise, so these are logger stalls; they are removed and become gaps. (This affects 68–93 % of the field recordings and none of the labelled data.)
4. **Non-numeric rows:** dropped.
5. **Resampling to 10 Hz** (the labelled data's native rate) by **bin averaging**: each 0.1 s bin takes the mean of the samples inside it. For faster sources this is an anti-aliasing (boxcar) decimation. Empty bins in gaps ≤ 0.5 s are linearly interpolated; longer gaps stay missing and **split the recording into segments**. Segments shorter than 2 s are discarded.
6. **Synchronisation** (separate accelerometer and gyroscope files): both are resampled onto the **same time grid** over their overlapping period, and only grid points where both are valid are kept. Rows are never merged by index. A cross-correlation check between |a| and |ω| supports the shared start time (lag ≤ 0.3 s) in 4 of 7 field recordings; the other 3 are inconclusive.
7. **Units:** gyroscope converted to rad/s if the user declares °/s (×π/180).

## 5. Signal processing (`src/signal_processing.py`)

Applied **per gap-free segment**, so filters never run across gaps.

* **Gravity removal** (raw accelerometers only, detected automatically when the median |a| is in 8–11.8 m/s²): gravity is estimated with a 4th-order Butterworth low-pass at 0.3 Hz (zero-phase `filtfilt`) and subtracted. The labelled data is already linear acceleration.
* **Noise filter:** 4th-order Butterworth low-pass, **2 Hz**, zero-phase, on all six channels. The cutoff was chosen by experiment (§9.3).
* **Derived signals:** |a| = √(ax²+ay²+az²); |ω| = √(gx²+gy²+gz²); jerk j = Δa/Δt per axis (m/s³) and |j|.

## 6. Windowing (`src/windowing.py`)

* Window length *W* ∈ {2, 3, 5, 10} s (20–100 samples), 50 % overlap (step *W*/2); only complete windows.
* **Training windows are cut inside each labelled segment**, so a window never contains two labels and inherits its segment's label (recorded as `label_provenance`).
* Uploaded trips are windowed per gap-free segment; their window classes are **predictions**.
* Counts: 1,402 / 927 / 546 / 259 windows for 2 / 3 / 5 / 10 s.

## 7. Features (`src/feature_extraction.py`, `reports/feature_documentation.csv`)

12 statistics per signal: mean, median, standard deviation, variance, min, max, range, RMS, IQR, skewness, excess kurtosis, energy (mean square). A constant window gets skewness = kurtosis = 0, so features are always finite.

| Set | Signals | Count | Notes |
|---|---|---|---|
| `all` | ax, ay, az, gx, gy, gz, \|a\|, \|ω\|, \|j\| + SMA of acc and gyro | 110 | depends on phone orientation |
| `orientation_invariant` | \|a\|, \|ω\|, \|j\| | 36 | unchanged by phone rotation (tested) |

Feature order is fixed, stored in the model bundle and enforced at inference time.

**Feature selection** (notebook 05; evaluated inside the leakage-free protocol): a correlation filter (|r| > 0.95, fitted on training folds) and SelectKBest (k = 5, 10) did not improve validation macro-F1 (0.878–0.884 vs 0.901 for all 36 invariant features). The full orientation-invariant set is therefore kept; L2 regularisation handles the redundancy.

## 8. Models (`src/train.py`)

All models are scikit-learn `Pipeline`s, so every learned transform is fitted on training data only.

| Model | Pipeline | Grid | Imbalance |
|---|---|---|---|
| Logistic Regression | StandardScaler → LR (L2, max_iter 5000) | C ∈ {0.01, 0.1, 1, 10} | class_weight = balanced |
| KNN | StandardScaler → KNN | k ∈ {5, 11, 21, 41} × weights ∈ {uniform, distance} | (distance weighting option) |
| SVM | StandardScaler → CalibratedClassifierCV(SVC rbf, sigmoid) | C ∈ {0.1, 1, 10} × γ ∈ {scale, 0.01, 0.1} | class_weight = balanced |
| Random Forest | RF, 300 trees | max_depth ∈ {None, 4, 8} × min_samples_leaf ∈ {1, 5, 20} | class_weight = balanced |
| XGBoost | XGBClassifier, 300 trees, subsample 0.8, colsample 0.8 | max_depth ∈ {2, 4} × learning_rate ∈ {0.03, 0.1} × min_child_weight ∈ {1, 5} | scale_pos_weight = n₀/n₁ (training fold) |

`random_state` = 42 everywhere. SMOTE is not used: synthetic windows would interpolate between overlapping windows of the same segment.

## 9. Evaluation protocol

### 9.1 Splits (leakage control)

* **Outer test:** leave-one-trip-out. Train on one trip and test on the other, both directions. Each test window is predicted exactly once by a model that never saw its trip, and the predictions are pooled for metrics (259 windows at 10 s).
* **Inner validation:** `StratifiedGroupKFold` (4 folds, groups = labelled segments) inside the training trip; `GridSearchCV` maximises macro-F1.
* **Selection** of window size × feature set × algorithm (40 configurations) uses the **mean inner-validation macro-F1** only. Test scores are reported and never used to choose.
* **Final model:** the selected configuration refitted on both trips, with hyperparameters re-tuned by 5-fold segment-grouped CV over all 17 segments (CV macro-F1 0.841, C = 0.01).
* The test (`tests/test_windowing_features.py::test_training_windows_are_group_disjoint_across_trips`) checks that train and test windows never share a segment or trip.

### 9.2 Metrics

Positive class = Aggressive. Reported: accuracy, precision, recall, F1 per class, macro-F1 (primary), weighted F1, balanced accuracy, ROC-AUC, confusion matrix (TN/FP/FN/TP), and per-fold macro-F1.

### 9.3 Additional experiments

| Experiment | Purpose | Location |
|---|---|---|
| Low-pass cutoff ∈ {1, 2, 3, 4 Hz, none} | choose the filter on validation | `reports/lowpass_cutoff_experiment.csv`, notebook 04 |
| Window length 2–10 s | choose the window on validation | `reports/model_results.csv`, notebook 06 |
| Feature selection variants | test whether redundancy hurts | `reports/feature_selection_experiment.csv`, notebook 05 |
| **GPS-speed-only baseline** (LR on window mean speed) | how much of the task is "is the car moving?" | `analysis_results.json` |
| **Moving-only evaluation** (test windows with mean speed > 2 m/s) | performance once motion is controlled | `model_results.csv` (`moving_*`) |
| **Moving-only training** (2 s windows) | is there any style signal in the labels? | `analysis_results.json` |
| **Leaky random split** (deliberately wrong) | show inflation from leakage | `analysis_results.json` |

### 9.4 Explainability

Permutation importance on held-out trips (all models), impurity importance (RF, XGBoost), SHAP values for the deployed model (exact linear SHAP with an independent masker on the full training set), and per-window contributions in the GUI (coefficient × standardised feature, in log-odds).

## 10. Experimental risk index (`src/risk.py`)

The proposal's formula R = 100·(N_A + 2N_R)/(2N) counts windows. With 50 % overlap each moment is covered by about two windows, so window counts double-count time, and the "Risky" class does not exist. SmartDrive AI therefore computes the index on **time coverage**:

1. Each 0.1 s grid sample receives the **mean** P(aggressive) of all windows covering it.
2. A sample counts as aggressive if that mean is ≥ 0.5.
3. **R = 100 × aggressive time / analysed time**, in [0, 100].

Bands (a presentation choice, not calibrated): Low ≤ 25, Moderate ≤ 50, High ≤ 75, Very High ≤ 100. The index summarises model predictions; it is **not** an accident probability. A test (`test_risk_counts_time_not_windows`) checks that it counts time and not windows.

## 11. Serialisation

`models/smartdrive_model.joblib` holds a dictionary: the fitted pipeline, the feature names in order, the feature set, the window configuration, the preprocessing configuration, class names, metrics and a version. `models/model_card.json` contains the same metadata in readable form. `predict.load_bundle` rejects missing, corrupted or incompatible files with a clear message (tested).

## 12. Reproducibility

```bash
python scripts/download_dataset.py           # field dataset (SHA-256 verified)
# labelled dataset: place the three Mendeley CSVs in data/raw/nazirkar_2021/
python scripts/build_inventory.py
python -m src.train                          # 40 configurations, selection, final model
python -m src.evaluate                       # figures, baselines, explainability
python scripts/build_notebooks.py            # regenerate and execute notebooks 01–07
python -m pytest                             # 76 tests
streamlit run app/dashboard.py
```
