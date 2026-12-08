# SmartDrive AI: Methodology (pipeline v2)

This document describes the complete pipeline from raw files to the dashboard, and justifies every change from the first version (v1). Each step names the module that implements it. Training, the command-line tool (`python -m src.predict`) and the Streamlit app call **the same functions**. Two tests check this: `tests/test_inference.py::test_uah_trip_through_upload_path_reproduces_training_features` (training windows are reproduced exactly by the upload path) and `tests/test_app.py::test_gui_upload_matches_cli_exactly`.

```
raw CSV ─► validation ─► cleaning ─► 10 Hz grid + sync ─► gravity (0.05 Hz) ─► 2 Hz low-pass ─► motion signals
        (validation.py)  (preprocessing.py)               (motion.py, signal_processing.py)    a_h, a_v, jerk_h, yaw_rate, |ω|
   ─► 60 s windows ─► 17 features ─► scaler + RBF-SVM ─► window P(aggressive) ─► trip verdict (validated)
      (windowing.py)  (motion.py)    (experiment.py, analysis_v2.py, predict.py)   └► time-coverage risk index (experimental)
```

## 0. Why v2 exists (root cause of the v1 failure)

v1 was trained on Nazirkar (2021). The audit (`scripts/audit_nazirkar.py` → `reports/legacy_nazirkar/nazirkar_audit.json`, notebook 01) showed:

* Labels **strictly alternate** Normal/Aggressive segment by segment within each trip.
* Normal time is **71.9 % stationary** (< 0.5 m/s) and only 18.2 % moving. Every Normal segment's mean speed is ≤ 2.24 m/s, and every Aggressive segment's is ≥ 4.27 m/s. Aggressive time is 90.4 % moving.
* At 10 s only 19 moving Normal windows exist, and 15 of them come from one segment.
* GPS speed alone separates the labels (window AUC 0.94); the inertial features correlate with speed (Spearman ρ 0.68–0.76).

The labels therefore encode **moving vs stationary**. No preprocessing or model choice can turn them into a driving-style target. v1 is archived (`reports/legacy_nazirkar/`, `models/legacy_nazirkar_model.joblib`, `notebooks/legacy_nazirkar/`) and v2 uses a dataset with genuine style labels recorded while driving.

## 1. Problem definition

* **Task:** binary classification of 60-second windows of smartphone accelerometer and gyroscope data as **Normal (0)** or **Aggressive (1)** driving, with labels taken from UAH-DriveSet trips in which drivers were *instructed* to drive normally or aggressively. The trip verdict is Aggressive if the mean window probability is ≥ 0.5.
* **Drowsy** trips (the third UAH behaviour) are excluded from the binary task. They are **never relabelled** as Normal or Aggressive, and the model's reaction to them is reported descriptively only.
* **Inputs:** accelerometer (raw, gravity included) and gyroscope only. GPS speed is never an input. It is used only to measure the speed confound.
* **Not claimed:** accident prediction, drowsiness detection, driver identification, manoeuvre-level event detection, or validity outside motorway/secondary-road driving similar to UAH-DriveSet.

## 2. Data (details: `reports/dataset_documentation.md`)

| Dataset | Use in v2 | Why |
|---|---|---|
| **UAH-DriveSet** (Romera et al., ITSC 2016) | training + leave-one-driver-out test | 6 drivers / 6 cars, both classes recorded while driving the same two routes, 10 Hz |
| **Ferreira et al. (2017)** | separate event study + cross-dataset test of the UAH model | real gyroscope, timed manoeuvre labels, but only 2 drivers and a different label meaning |
| Wawage & Deshpande (2022) | unlabelled demo trips in the app | no labels |
| Nazirkar (2021) | v1 only (audited) | labels encode motion |

Datasets are **not pooled**: their labels mean different things (whole-trip instructed style vs single manoeuvre vs motion state), and they differ in phone, frame and rate. Cross-dataset results are reported separately (§10).

UAH licence: non-commercial research and teaching, no redistribution of the data. The raw files are downloaded by `scripts/download_dataset.py --dataset uah --accept-uah-licence` and never committed. Derived per-window feature vectors are also kept out of git. Ferreira has no licence file, so its data is analysed locally and not redistributed.

## 3. UAH → upload format (`data_loader.uah_to_canonical`)

UAH provides user acceleration (gravity removed, device frame, in g) and attitude angles, but no gyroscope rates. To guarantee train/inference parity, each trip is converted to what a phone would export and then processed by the **upload code path**:

* **Axes verified against GPS** (notebook 02): gravity lies on the phone's x axis in all 40 trips. z is longitudinal: its correlation with the GPS acceleration is positive in every trip (median r 0.33, range 0.13–0.55, GPS lagging a median 1.2 s; GPS speed is a 1 Hz, delayed, noisy reference). y is lateral. The attitude yaw rate follows the GPS course rate (median r −0.79; r < −0.5 in 36 of 40 trips). The attitude angles are **radians**, although the dataset's reader labels them degrees.
* **Gravity direction:** ĝ = (sin r·cos p, −sin p, −cos r·cos p) (iOS R = Rz·Rx·Ry).
* **Raw accelerometer** = user acceleration·g₀ + g₀·ĝ (g₀ = 9.80665 m/s²).
* **Gyroscope** = (dyaw/dt)·ĝ + (droll/dt)·e₁ + (dpitch/dt)·e₂. Then ω·ĝ = yaw rate exactly, and |ω| is the norm of the attitude rates (tested).
* **Limitation:** these rates are reconstructed from filtered attitude, so they are smoother than a real gyroscope's. This is one reason cross-dataset transfer is hard (§10).

## 4. Validation, cleaning, resampling (`validation.py`, `preprocessing.py`): unchanged from v1

Errors refuse a trip: missing columns, empty file, no valid timestamps, no numeric values, rate < 8 Hz, duration < 10 s. Warnings do not: missing/non-numeric values, backward time steps, gaps > 0.5 s, irregular sampling, constant columns. Exact repeats are removed, duplicate timestamps averaged, and stale (frozen) values removed. Data is bin-averaged onto a 10 Hz grid (anti-aliasing for faster sources), gaps ≤ 0.5 s are interpolated, and longer gaps split the trip into segments. Separate accelerometer and gyroscope files are synchronised on one time grid, never by row index. UAH needed none of the repairs (stable 10 Hz, no duplicates or stale values).

## 5. Motion signals (`motion.py`): new in v2

Per gap-free segment:

1. **Gravity estimate:** 2nd-order zero-phase Butterworth low-pass of the raw accelerometer at **0.05 Hz** (`config.MOTION_GRAVITY_CUTOFF_HZ`); linear acceleration = raw − gravity; ĝ = gravity/|gravity|.
2. **Noise low-pass:** 4th-order zero-phase Butterworth at **2 Hz** on linear acceleration and gyroscope (manoeuvres lie below 1–2 Hz; the v1 cutoff experiment chose 2 Hz).
3. **Orientation-invariant signals:**

| Signal | Definition | Meaning |
|---|---|---|
| `a_h` | ‖a − (a·ĝ)ĝ‖ | horizontal acceleration (braking, accelerating, cornering) |
| `a_v` | a·ĝ | vertical acceleration (road vibration, bumps) |
| `jerk_h` | ‖d a_h-vector / dt‖ | abruptness of horizontal force changes |
| `yaw_rate` | ω·ĝ | turning about the vertical |
| `w_mag` | ‖ω‖ | total rotation |

**Justification of the change from v1.** v1 used per-axis and magnitude statistics. Per-axis features depend on how the phone is mounted, and |a| mixes road vibration with driving forces. Splitting along gravity separates the two and makes every feature invariant to phone orientation (tested: rotating accelerometer and gyroscope together changes no feature by more than 10⁻⁶).

**Justification of the 0.05 Hz cutoff (calibration, not tuning).** UAH provides the true gravity direction from the phone's attitude filter, so the low-pass estimate can be checked physically (notebook 04: correlation of 60 s window a_h p95 with the attitude-based truth, and the p95 amplitude ratio, median over 28 trips). 0.3 Hz (v1): r 0.81, ratio 0.66; the gravity estimate follows sustained braking and cornering and removes about a third of the amplitude. 0.1 Hz: r 0.93, ratio 0.92. **0.05 Hz: r 0.93, ratio 1.09.** 0.02 Hz: r 0.90, ratio 1.27. 0.05 Hz was fixed on this calibration **before** any classification experiment. 0.1 Hz would have been equally defensible, and the classifier was deliberately not re-run with it, to avoid choosing a filter on test results. Trade-offs at 0.05 Hz: slow slope and tilt changes leak slightly into a_h (ratio > 1), and a 2–3 s, 4 m/s² braking pulse keeps about 73 % of its peak (`tests/test_motion_v2.py`).

**Linear-only input.** Without gravity the vertical direction is unknown, so a_v and yaw_rate cannot be formed. The v2 model **refuses** such trips with an explanation rather than guessing (tested).

## 6. Windowing (`windowing.py`)

* Length W ∈ {10, 20, 30, 60} s (selected on validation, §8), 50 % overlap, complete windows only, cut inside one gap-free segment of **one trip**. A window never spans two trips or labels (tested).
* Each window inherits its trip's instructed label (trip-level label; see the limitation in §11).
* Counts at 60 s: **669 windows (417 Normal, 252 Aggressive)** from 28 trips. Windows containing NaN features are dropped.

## 7. Features (`motion.FEATURE_SPEC`, `reports/v2/feature_documentation.csv`)

17 features chosen a priori for their physical meaning (no speed feature):

| Signal | Features |
|---|---|
| a_h | mean, std, p95, max, fraction of time > 2 m/s² (firm), fraction > 3 m/s² (harsh), peaks > 2 m/s² per minute |
| jerk_h | RMS, p95 |
| a_v | std, p95 of \|a_v\| |
| yaw_rate | mean \|·\|, std, p95 of \|·\|, fraction of time > 0.15 rad/s |
| w_mag | mean, p95 |

The thresholds (2 / 3 m/s², 0.15 rad/s) are fixed from the harsh-event literature and were not tuned. On UAH roads they are rarely exceeded, so these features are mostly zero there.

**Feature selection** is done through the **group ablation** (§9.4: accelerometer-only 11, rotation-only 6, fusion without vertical 15, full fusion 17), evaluated with the full nested protocol. Data-driven univariate selection was not used: it would need its own nested loop, and with 6 drivers it would mostly add variance. Correlated features are handled by regularisation (SVM C, LR L2) and by tree models.

## 8. Models, tuning and selection (`src/experiment.py`)

All models are scikit-learn `Pipeline`s, so scaling is fitted on training data only.

| Model | Pipeline | Grid |
|---|---|---|
| Logistic Regression | StandardScaler → LR (L2, balanced) | C ∈ {0.01, 0.1, 1, 10} |
| KNN | StandardScaler → KNN | k ∈ {11, 31, 61} × {uniform, distance} |
| SVM | StandardScaler → CalibratedClassifierCV(SVC rbf, balanced; sigmoid) | C ∈ {0.1, 1, 10} × γ ∈ {scale, 0.01} |
| Random Forest | 300 trees, balanced | max_depth ∈ {4, 8, None} × min_samples_leaf ∈ {5, 20} |
| Gradient Boosting | HistGradientBoosting, 200 iterations, balanced | lr ∈ {0.03, 0.1} × depth ∈ {2, 4} × min_leaf ∈ {20, 50} |
| XGBoost | 300 trees, subsample/colsample 0.8 | depth ∈ {2, 4} × lr ∈ {0.03, 0.1} × min_child_weight ∈ {1, 10}; scale_pos_weight from the training fold |

* **Imbalance:** class weights from the training fold only. No resampling: SMOTE would interpolate between overlapping windows of the same trip.
* **Outer loop: leave-one-driver-out** (6 folds). **Inner loop:** `GridSearchCV` with leave-one-driver-out over the 5 training drivers, scoring macro-F1.
* **Selection** over 4 windows × 6 algorithms = 24 configurations on the **mean inner-validation macro-F1** (ties → shorter window, then simpler model). Test scores were computed for all configurations but **never used to choose**.
* **Result:** 60 s RBF-SVM, validation macro-F1 0.820 (the next best were XGBoost 0.804 and GradientBoosting 0.803). Validation and test rankings agree.
* **Boundary caveat:** 60 s is the longest window of the a-priori grid and performance was still rising with window length. Longer windows were **not** tried afterwards: choosing them after seeing results would be optimising on the test results, and longer windows coarsen the timeline. This is reported as a limitation.
* **Final model:** the selected configuration retuned with leave-one-driver-out CV on all 6 drivers (C = 10, γ = scale; CV macro-F1 0.825) and refitted on all 669 windows. It is saved with feature order, window configuration, preprocessing configuration and the **training feature range** (`models/smartdrive_model.joblib`, `models/model_card.json`).
* `random_state` = 42 everywhere; the bundle refit is deterministic (the refresh path checks that the hyperparameters are identical).

## 9. Evaluation (`src/analysis_v2.py`, notebook 07)

### 9.1 Splits and leakage control
* Test predictions come only from the outer leave-one-driver-out loop. A driver's trips, car, phone mount and all overlapping windows are on one side, so window overlap cannot leak.
* A deliberately **leaky random 5-fold split** is reported to show the size of the bias.

### 9.2 Metrics
Positive class = Aggressive. Accuracy, balanced accuracy, macro-F1 (primary), weighted F1, per-class precision/recall/F1, ROC-AUC, confusion matrix, per-driver and per-road scores, trip-level scores.

### 9.3 Baselines and validity checks (held-out, same folds)

| Check | Definition | Purpose |
|---|---|---|
| Majority class | training drivers' majority | floor |
| GPS speed only | LR on window mean speed (reference; never a model input) | how far speed alone goes |
| Rule | a_h p95 > threshold, threshold learned on training drivers (max balanced accuracy) | is ML needed at all? |
| Moving only | windows whose every sample is > 20 km/h | v1's failure mode |
| **Speed-matched** | 20 random subsets with equal class counts per road × 5 km/h bin | does performance survive when speed has no information? |
| Trip level | mean window probability ≥ 0.5 | the app's verdict rule |
| Leaky split | random windows (wrong) | size of the leakage bias |

### 9.4 Ablation, error analysis, explainability
* **Sensor-fusion ablation:** acc (11) / rot (6) / fusion_no_vertical (15) / fusion (17), each with the full nested protocol.
* **Error analysis:** median features and speed of TP/FP/FN/TN windows; outcomes by road and driver.
* **Explainability:** held-out permutation importance (macro-F1 drop, per outer fold), SHAP (permutation explainer, 400 windows) on the final model, and the Spearman correlation of each feature with the label. These are reported as **associations used by the model, not causes**.
* **Drowsy:** the outer-fold models applied to the held-out driver's Drowsy windows. Descriptive only, with no metric.

### 9.5 Independent check (`scripts/independent_check.py`)
A script that does not use `experiment.py` or `analysis_v2.py`:
* recomputes the held-out metrics from the saved predictions (exact match);
* re-runs leave-one-driver-out with the final hyperparameters (0.837, consistent; slightly optimistic by construction) and asserts trip-disjoint splits;
* runs a 20-permutation trip-label test (null macro-F1 mean 0.43, max 0.63; the real model beats every permutation);
* checks that the deployed bundle has no speed or GPS feature.

## 10. Ferreira (2017): within-dataset and cross-dataset

* Earth-frame raw accelerometer and gyroscope at ~51 Hz go through the same upload pipeline (resampled to 10 Hz). The event times are aligned with `viagem.json` firstCollectionUptimeNanos. 69 events: 55 aggressive, 14 non-aggressive (counts tested).
* **Within Ferreira:** features over each labelled event interval, logistic regression (C = 1, balanced, not tuned because there are too few events), leave-one-trip-out over 4 trips.
* **Cross-dataset:** the final UAH model, unchanged, applied to 60 s windows centred on each event. Windows overlapping other events are counted and also reported separately. The share of windows outside the UAH training feature range is reported.
* The UAH and Ferreira results are never pooled.

## 11. Results summary (all from `reports/v2/analysis_results.json`)

| | macro-F1 | bal. acc. | recall Aggr. | ROC-AUC |
|---|---|---|---|---|
| Majority class | 0.384 | 0.500 | 0.000 | – |
| GPS speed only (reference) | 0.681 | 0.682 | 0.619 | 0.698 |
| Rule a_h p95 | 0.743 | 0.768 | 0.857 | 0.837 |
| **Selected model (60 s SVM)** | **0.832** | **0.824** | **0.734** | **0.863** |
| Speed-matched subsets (mean of 20; speed AUC 0.500) | 0.840 ± 0.009 | 0.840 | 0.787 | 0.889 |
| Trip level (28 trips) | 0.922 | 0.909 | 0.818 (9/11) | 1.000 |
| Leaky random split (wrong) | 0.843 | 0.834 | 0.742 | 0.907 |

Per held-out driver macro-F1: D1 0.700, D2 0.905, D3 0.786, D4 0.847, D5 0.897, D6 0.803. Ablation (test macro-F1): acc 0.826, rot 0.765, fusion_no_vertical 0.817, fusion 0.832. Ferreira within-dataset: macro-F1 0.844, AUC 0.964. Ferreira cross-dataset: macro-F1 0.445, AUC 0.567; 83 % of event windows are outside the training range and the output is almost constant (does not transfer).

**Limitations that follow from the method:** trip-level labels (calm stretches of aggressive trips count as aggressive), 6 drivers (wide per-driver spread), reconstructed gyroscope rates, one phone and app, a 60 s window at the grid boundary, two road types. Out-of-range input is flagged rather than trusted (§13).

## 12. Experimental risk index (`src/risk.py`): unchanged formula, relabelled

Each 0.1 s grid sample receives the mean P(aggressive) of the windows covering it and counts as aggressive if that mean is ≥ 0.5. **R = 100 × aggressive time / analysed time.** Bands (Low ≤ 25 < Moderate ≤ 50 < High ≤ 75 < Very High) are presentation choices. The index re-expresses the model's window predictions and was **not validated** against crashes, claims or expert ratings. The app labels it *experimental* and separates it from the validated outputs (window probabilities and trip verdict).

## 13. Deployment safeguards (`predict.py`)

* The bundle declares `pipeline_version = 2` and its feature set. `load_bundle` rejects missing, corrupted or incompatible files, and the legacy v1 bundle still loads for comparison.
* Linear-only accelerometer input is refused, with an explanation.
* **Out-of-distribution flag:** every window reports how many features lie outside the training [min, max]. If more than 25 % of a trip's windows are outside, the summary carries a "not validated for this kind of driving" note. This was introduced after the Ferreira test showed that the RBF-SVM returns an almost constant probability far from its training data.
* Trips shorter than 5 min get a note that the trip verdict rests on few windows (validation trips were 10–25 min).

## 14. Changes from v1 and their justification

| Change | Justification |
|---|---|
| Training data Nazirkar → UAH-DriveSet | v1 labels encode motion (§0); UAH has 6 drivers with both behaviours recorded while driving |
| Leave-one-trip-out → **leave-one-driver-out** (nested) | generalisation to new drivers is the deployment question; windows of a driver share mount and style |
| Linear magnitude features → **orientation-invariant motion signals** | invariance to phone mount; separates vibration (vertical) from driving forces (horizontal) |
| Gravity cutoff 0.3 Hz → **0.05 Hz** for motion signals | physical calibration against UAH attitude (§5); 0.3 Hz removed about a third of the horizontal amplitude (r 0.81 vs 0.93) |
| 36 statistical features → **17 physically meaningful features** | interpretability; fewer features for 6 drivers; no speed feature |
| Windows 2–10 s → **10–60 s** | trip-level labels: style shows over longer spans (validation rose with length) |
| + GradientBoosting; − nothing | the brief's algorithm list; LR, KNN, SVM, RF and XGBoost kept |
| + speed-matched check, rule baseline, ablation, trip-level, Ferreira | the brief's validity requirements; v1's speed confound must be ruled out, not assumed away |
| Trip verdict: aggressive time share → **mean window probability ≥ 0.5** | the rule evaluated at trip level; risk index kept but labelled experimental |
| Linear-only uploads accepted → **refused** | the vertical direction is unmeasurable; refusing beats a silent wrong answer |
| + out-of-range flag | the Ferreira cross-dataset failure (§10) |
| Drowsy | never relabelled; excluded from the binary task; described separately |

## 15. Reproducibility

```bash
python scripts/download_dataset.py --dataset uah --accept-uah-licence   # non-commercial licence, not redistributed
python scripts/download_dataset.py --dataset ferreira                    # pinned commit
python scripts/download_dataset.py --dataset field                       # Wawage demo trips (CC BY 4.0)
python scripts/audit_nazirkar.py        # v1 audit (needs the Nazirkar CSVs in data/raw/nazirkar_2021/)
python -m src.experiment                # 24-configuration nested LODO grid  -> reports/v2/model_results*.csv
python -m src.analysis_v2               # baselines, checks, ablation, explainability, Ferreira, final model
python -m src.figures_v2                # reports/v2/figures/
python scripts/independent_check.py     # re-derives the headline result + permutation test
python scripts/download_dataset.py --dataset zenodo_events             # Zenodo Driving Events (CC BY 4.0, MD5-checked)
python -m src.event_experiment && python -m src.figures_events        # separate 7-class event experiment (§16)
python scripts/recheck_nazirkar.py      # re-check of a user-supplied Nazirkar copy against the audit
python scripts/build_notebooks.py       # notebooks 01-07 (executed)
python scripts/build_presentation.py && python scripts/export_slides_outline.py
python -m pytest                        # test suite
streamlit run app/dashboard.py
node scripts/screenshot_app.js          # app screenshots (app running on port 8599)
```

## 16. Separate experiment: 7-class driving events (Zenodo Driving Events Dataset)

A different task on a different dataset, kept apart from the deployed model (`models/smartdrive_model.joblib` is neither read nor written). Code: `src/zenodo_events.py`, `src/event_experiment.py`, `src/figures_events.py`; outputs: `reports/zenodo_events/`.

* **Data and synchronisation.** Three trips of one driver (169 annotated events, 7 classes; dataset documentation §5). The linear-acceleration and gyroscope streams (400 Hz, separate timestamps) are each low-pass filtered at 2 Hz and interpolated onto one 25 Hz grid. Events are cut by their annotated `[start, end]`; `timesync` is already applied (checked by a lag scan).
* **Frame.** Only linear acceleration exists, so v2's gravity projection is impossible. Label-free axis identification shows the phone frame is the vehicle frame (x forward, y left, z up). This holds for this fixed mount only.
* **Features (fixed a priori, 28):** per event, mean/SD/min/max of yaw rate, longitudinal and lateral acceleration; first-half and second-half means of yaw rate and lateral acceleration (left/right lane-change shape); heading change (∫yaw); mean/max |ω|; mean/SD/max horizontal acceleration; max and RMS horizontal jerk; max |longitudinal| and |lateral| jerk; SD and max |vertical| acceleration. The annotated duration is **excluded** (a deployed detector would not know it) and tested only as an ablation.
* **Protocol.** Nested leave-one-trip-out. Outer: each trip held out once. Inner: leave-one-trip-out over the two training trips selects the algorithm (logistic regression C ∈ {0.1, 1, 10}; RBF-SVM C ∈ {1, 10, 100}; random forest 300 trees, depth ∈ {none, 6}, min leaf ∈ {1, 3}; kNN k ∈ {3, 5, 9}) on macro-F1. Balanced class weights come from the training fold. `random_state` 42.
* **Checks.** Majority class; trip-mixed stratified 5-fold (shows the optimism of mixing trips); 200 label permutations within each trip (keeps each trip's class mix); feature-group ablation; physical label-plausibility rules.
* **Results.** Macro-F1 **0.913**, balanced accuracy 0.912, accuracy 0.911 (folds: trip 1 0.858, trip 2 0.945, trip 3 0.755; trip 3 is penalised for predicting left turns and braking it does not contain). Per-class F1 0.83 (non-aggressive) to 0.98 (right turn). Majority 0.022; permutation null mean 0.14, max 0.23, p = 0.005; trip-mixed 0.959. Ablation: shared frame-invariant 0.876, accelerometer only 0.865, gyroscope only 0.703, plus duration 0.900. Collapsed afterwards to aggressive vs non-aggressive (no model trained on it): recall 0.965 / 0.846.
* **Cross-dataset compatibility with Ferreira 2017** (same 7 classes; shared frame-invariant features only, because Ferreira's x/y are East/North). Rule fixed in advance: dataset-classifier AUC ≤ 0.70, transfer within 0.05 of the target's own leave-one-trip-out score in both directions, median per-class |standardised mean difference| ≤ 0.5. **All three fail:** AUC 0.79 (aggressive turns and lane changes 0.99–1.00; non-aggressive 0.32); Zenodo→Ferreira 0.485 vs 0.718 within Ferreira; Ferreira→Zenodo 0.490 vs 0.876 within Zenodo; median per-class |SMD| 1.23, above 0.5 for five of the six aggressive classes (braking 0.46; lane changes 3.7–4.5). Ferreira's lane changes are about twice as intense and a third shorter, so Zenodo's model calls all 9 of them turns. **Decision: no joint training, no pooled results.**
* **Limits.** One driver, car and phone: the estimate is for a new trip of the same driver and mount, not for new drivers. Events are classified from annotated intervals; detection in a continuous stream is not evaluated. With two trips per inner fold the selected algorithm varies between folds. Random forest's outer score (0.935) is reported but was not chosen from it, which would be selection on test data.
