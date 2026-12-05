# SmartDrive AI: Smartphone-Based Driving Behaviour Classification and Experimental Risk Analysis

**AIML Engineering Laboratory project · Domain: Automobiles**
**Team:** Student 1 (data science and machine learning), Student 2 (application and integration)
**Repository:** `SmartDrive_AI` · pipeline v2 · all results produced by the code in this repository (`python -m src.experiment`, `python -m src.analysis_v2`)

---

## 1. Abstract

SmartDrive AI classifies driving behaviour as Normal or Aggressive from a smartphone's accelerometer and gyroscope, and summarises a trip with a validated verdict and an experimental risk index.

The first version (v1) was trained on the Nazirkar (2021) dataset and reached macro-F1 0.79 on held-out trips, but an audit showed that its labels encode **moving vs stationary**. Labels alternate segment by segment, 72 % of "Normal" time is a stationary car, and GPS speed alone outscored the model (0.84). v1 was retired.

Pipeline v2 is trained on the **UAH-DriveSet** (Romera et al., 2016): 6 drivers in 6 cars, each instructed to drive the same motorway and secondary-road routes normally and aggressively (28 trips; Drowsy trips excluded and never relabelled). Each trip is converted into the app's upload format and processed by the same code as a user upload. That code estimates gravity with a 0.05 Hz low-pass (calibrated against the phone's attitude) and derives **orientation-invariant** horizontal and vertical acceleration, horizontal jerk, yaw rate and rotation magnitude. It then computes 17 physically meaningful features over 60 s windows. Six algorithms (LR, KNN, SVM, RF, Gradient Boosting, XGBoost) were compared over four window lengths with **nested leave-one-driver-out** evaluation and selection on validation only.

The selected RBF-SVM reaches, on drivers it never saw, **macro-F1 0.832, balanced accuracy 0.824, aggressive recall 0.734 and ROC-AUC 0.863**, and classifies **26 of 28 trips** correctly. It beats the majority class (0.384), GPS speed alone (0.681) and a learned threshold rule (0.743). On subsets where speed carries no class information (speed AUC 0.50) it keeps macro-F1 0.840, so it is **not** a speed detector. Per-driver macro-F1 ranges from 0.70 to 0.90. On a second dataset of urban manoeuvres (Ferreira et al., 2017), the same features work within that dataset (macro-F1 0.84), but the UAH model **does not transfer** (macro-F1 0.45). 83 % of those windows lie outside its training range, and the app now flags such inputs.

**Keywords:** driving behaviour, smartphone sensors, orientation invariance, leave-one-driver-out, confounding, data leakage, domain shift.

---

## 2. Introduction

Road traffic crashes kill about 1.19 million people a year (World Health Organization, 2023), and driver behaviour (speeding, harsh acceleration and braking, aggressive cornering) is a major contributing factor. Telematics systems that score driving behaviour are used by insurers and fleet operators, but they often need dedicated hardware.

Every modern smartphone contains a three-axis **accelerometer** (linear acceleration, m/s²) and a three-axis **gyroscope** (angular velocity, rad/s). These sensors respond directly to manoeuvres: braking and accelerating change longitudinal acceleration, turning changes lateral acceleration and yaw rate, and abrupt manoeuvres produce high **jerk** (the rate of change of acceleration). A phone in a vehicle is therefore a low-cost platform for monitoring driving behaviour (Johnson & Trivedi, 2011; Castignani et al., 2015).

This report describes SmartDrive AI from dataset verification to a working dashboard. It places particular emphasis on what the available data can and cannot show, including how the first version failed and how that failure was diagnosed and fixed.

## 3. Background and Motivation

**Why phone sensors.** Phones are ubiquitous, need no installation in the vehicle, and record at tens to hundreds of hertz. Accelerometer and gyroscope are complementary: the accelerometer captures translational dynamics and the gyroscope rotational dynamics, such as yaw during turns.

**Why machine learning.** Hand-made thresholds such as "|a| > 3 m/s² is harsh braking" depend on the phone, mount and vehicle. Learning a decision rule from labelled windows can combine many signal statistics.

**Why careful evaluation.** Sensor recordings are time series. Overlapping windows from the same recording are highly correlated, and random train/test splits leak information and inflate scores (Kaufman et al., 2012; Saeb et al., 2017; Roberts et al., 2017). A defensible project must split by independent units (driver, trip or segment) and check whether the labels are confounded with something trivial.

**Motivation for this project.** We wanted to build a full pipeline (data verification, signal processing, ML, GUI) as an engineer would, and to report results that are genuinely reproducible rather than optimistic.


## 4. Problem Statement

> Given a trip recorded by a smartphone's accelerometer and gyroscope, decide whether it was driven **normally or aggressively**, and show which parts of the trip drive that decision. The model must be trained and evaluated on genuinely labelled data, without leakage, and on **drivers it has never seen**. Its decision must not reduce to a trivial covariate such as speed or whether the car is moving. Present everything in a GUI that accepts user uploads and separates validated outputs from experimental indicators.

Constraints:
* No fabricated data, labels or results. No class that the data does not contain ("Drowsy" is never renamed "Aggressive" or "Risky").
* GPS speed is never a model input, either openly or as a hidden shortcut.
* No optimisation on the test set. Identical preprocessing in training and inference.
* No accident-prediction claims.

## 5. Objectives

1. Find out why v1 failed (labels, imbalance, recording bias, GPS leakage, orientation, window leakage) and document the evidence.
2. Find, verify and integrate better labelled data: files, annotations, drivers, sampling rates and licences. Never combine incompatible datasets, and test cross-dataset generalisation separately.
3. Improve the signal processing: synchronisation, gravity removal, orientation-invariant signals, filtering, windows and temporal features (peaks, jerk, braking, turning).
4. Compare at least five algorithms with proper tuning and class-imbalance handling on training data only; select on validation.
5. Evaluate driver-wise against majority, GPS-only and rule-based baselines, with speed-controlled and moving-only checks, sensor-fusion ablation, error analysis, trip-level scores and a cross-dataset test.
6. Explain the model with permutation importance and SHAP, without causal claims.
7. Update the dashboard so it uses the training preprocessing exactly, refuses inputs it cannot handle, flags out-of-range inputs and labels the risk index as experimental.
8. Keep everything reproducible and tested, and document every methodological change.

## 6. Literature Review

*The descriptions below summarise each cited work qualitatively. We deliberately do not quote numeric results from other papers.*

* **Johnson & Trivedi (2011)** used a smartphone mounted in the vehicle as a sensor platform for recognising driving style, fusing the phone's motion sensors. Manoeuvres were matched against templates with Dynamic Time Warping, and events were classified as normal or aggressive. This work established the phone as a practical driving-style sensor.
* **Eren et al. (2012)** estimated driving behaviour with a smartphone's accelerometer, gyroscope and magnetometer. They detected events such as turns, lane changes and braking, and used Dynamic Time Warping and Bayesian classification to label drivers as safe or risky.
* **Castignani et al. (2015)** presented a smartphone platform (SenseFleet) for driver monitoring. It detects risky events with sensor fusion and scores drivers with a fuzzy system, while addressing differences between devices.
* **Ferreira Júnior et al. (2017)** collected labelled aggressive-driving events with several Android sensors and systematically compared machine-learning algorithms and sensor combinations for event detection. They concluded that accelerometer and gyroscope (and their combinations) are among the most informative sensors, and their study shows how strongly results depend on the sensor and algorithm choice.
* **Romera et al. (2016)** released the UAH-DriveSet: several drivers performing instructed normal, drowsy and aggressive behaviours on two road types, recorded with a smartphone app. It is a multi-driver benchmark with trip-level behaviour labels.
* **Kwapisz et al. (2011)** showed for human activity recognition that simple statistical features over fixed-length accelerometer windows support accurate classification. Our windowed statistical features follow the same pattern.
* **Wawage & Deshpande (2022)** published the smartphone dataset proposed as this project's primary source. They mention Normal/Aggressive/Risky classes but do not release labels.
* **Nazirkar (2021)** published a two-trip, one-driver dataset with segment-level Normal/Aggressive labels. Our audit shows that its labels coincide with whether the car is moving (§11).
* **Methodology:** Kaufman et al. (2012) formalise data leakage. Saeb et al. (2017) show that record-wise cross-validation overestimates accuracy compared with subject-wise splits. Roberts et al. (2017) recommend blocked or grouped cross-validation for structured data. These works motivate our evaluation design.

## 7. Existing Systems

| Type | Examples | Inputs | Limitations relevant here |
|---|---|---|---|
| Insurance telematics ("pay how you drive") | OEM or plug-in devices, insurer smartphone apps | accelerometer, GPS, sometimes gyroscope | proprietary scoring; not transparent; usually GPS-heavy |
| Fleet management | dedicated in-vehicle units | CAN bus, GPS, inertial | hardware cost; closed models |
| Research prototypes | MIROAD-style apps (Johnson & Trivedi, 2011); SenseFleet (Castignani et al., 2015) | phone sensors | event-level labels, small cohorts |
| Public datasets | UAH-DriveSet; Ferreira Júnior et al. (2017); Wawage (2022); Nazirkar (2021) | phone sensors | small, few drivers; labels missing, coarse, undocumented or confounded |

Most systems combine GPS speed with inertial data. Because SmartDrive AI must work with only an uploaded accelerometer/gyroscope CSV, it uses **inertial sensors only**. GPS speed is used solely to check that the model has not learned speed.


## 8. Research Gap

1. **Label validity.** Public phone datasets are small, and their labels are often coarse or undocumented. v1 showed that labels can coincide with a trivial covariate (motion), so a model scores well for the wrong reason.
2. **Evaluation practice.** Random splits over overlapping windows, or splits that keep a driver on both sides, inflate scores. Driver-wise testing is the deployment-relevant protocol.
3. **Confound checks.** Few studies test whether a style classifier survives when speed is equalised between classes. We test it directly (speed-matched subsets).
4. **Cross-dataset honesty.** Results are rarely checked on a second dataset; we report a negative cross-dataset result and act on it (out-of-range flag).
5. **Deployment consistency.** Training and inference preprocessing often diverge. SmartDrive AI converts its training data to the upload format and uses one code path, with tests.

## 9. Proposed Methodology (pipeline v2)

```
 UAH trip ─► uah_to_canonical ─┐
                               ├─► validation ─► cleaning ─► 10 Hz grid ─► gravity 0.05 Hz ─► 2 Hz low-pass
 user CSV ─────────────────────┘                                            │
                                                                            ▼
  trip verdict ◄── mean P ◄── RBF-SVM ◄── 17 features ◄── 60 s windows ◄── a_h, a_v, jerk_h, yaw_rate, |ω|
  risk index (experimental) ◄─┘          (scaler fitted on training folds)
```

Key decisions (justified in `reports/methodology.md` §14):
* **UAH-DriveSet** for training, with genuine style labels recorded while driving, from 6 drivers.
* **One code path:** UAH is converted to what a phone exports and goes through the upload pipeline.
* **Orientation-invariant motion signals** that separate driving forces (horizontal) from road vibration (vertical).
* **Nested leave-one-driver-out** evaluation, with selection on inner validation only.
* **Baselines and confound checks** reported alongside the main results.

## 10. Dataset Description

Full details: `reports/dataset_documentation.md`; verification log: `reports/dataset_feasibility_report.md` §14–15.

| | UAH-DriveSet | Ferreira 2017 | Wawage 2022 | Nazirkar 2021 |
|---|---|---|---|---|
| Role | training + driver-wise test | event study + cross-dataset test | unlabelled demos | v1 only (audited) |
| Labels | trip-level instructed NORMAL / AGGRESSIVE / DROWSY | 69 timed manoeuvres (55 / 14) | none | segment-level (encodes motion) |
| Drivers | 6 | 2 | several | 1 |
| Rate | 10 Hz | ~51 Hz | ~50 Hz (mostly stale) | 10 Hz |
| Licence | non-commercial, no redistribution | no licence file (analysis only) | CC BY 4.0 | CC BY 4.0 |

**UAH-DriveSet, as used:** 17 Normal trips (221.9 min) and 11 Aggressive trips (134.1 min) on a ~25 km motorway and a ~16 km secondary road. D6 has no aggressive secondary-road trip. 12 Drowsy trips (168.0 min) are excluded and described separately. Data: 10 Hz user acceleration (g, gravity removed, device frame) and attitude angles (radians), but no gyroscope rates. Labels are the instruction given to the driver for the whole trip. The app's own `SEMANTIC` scores are not used as labels. At 60 s: 669 windows (417 Normal / 252 Aggressive).

**Datasets are not pooled.** Their labels mean different things (trip style, single manoeuvre, motion state) and their sensors, frames and rates differ.

## 11. Root-Cause Analysis of v1

`scripts/audit_nazirkar.py` → `reports/legacy_nazirkar/nazirkar_audit.json`; notebook 01.

| Question | Finding |
|---|---|
| Labels | strictly alternate Normal/Aggressive within each trip (17 segments) |
| Recording bias | **71.9 % of Normal time stationary** (< 0.5 m/s); every Normal segment's mean speed ≤ 2.24 m/s, every Aggressive one ≥ 4.27 m/s |
| Class balance while moving | at 10 s only **19 moving Normal windows**, 15 of them from one segment |
| GPS leakage | speed was never a feature, but the inertial features encode it (Spearman ρ 0.68–0.76); window speed AUC 0.94 |
| Orientation | v1 used magnitudes (invariant) but mixed vibration with driving forces |
| Window leakage | v1's protocol was leakage-free (leave-one-trip-out); a random split inflated macro-F1 0.79 → 0.88 |
| Result | GPS speed alone 0.843 > model 0.791; moving-only macro-F1 0.47–0.50 (chance) |

**Conclusion:** the labels encode motion state. No preprocessing or model choice can recover a style signal that the labels do not contain, so v1 was retired and kept as an audited record (`reports/legacy_nazirkar/`, `models/legacy_nazirkar_model.joblib`, `notebooks/legacy_nazirkar/`).

## 12. Data Preparation and Preprocessing

**UAH conventions, checked against GPS** (notebook 02):
* Gravity lies on the phone's x axis in 40/40 trips.
* z is longitudinal: its correlation with GPS acceleration is positive in every trip (median r 0.33, range 0.13–0.55; GPS lags ≈ 1.2 s).
* The attitude yaw rate follows the GPS course rate (median r −0.79; r < −0.5 in 36/40 trips).
* Angles are radians, although the reader tool says degrees.

**Conversion** (`data_loader.uah_to_canonical`):
* raw accelerometer = g₀·(user acceleration + ĝ), with ĝ from roll and pitch;
* gyroscope = dyaw/dt·ĝ + droll/dt·e₁ + dpitch/dt·e₂. This makes ω·ĝ exactly the yaw rate (tested to 10⁻¹⁷).

The converted trip passes validation and is auto-detected as a raw accelerometer. A test confirms that the upload path reproduces the training windows bit for bit.

**Cleaning, resampling and synchronisation** are unchanged from v1:
* exact repeats removed, duplicate timestamps averaged, stale values removed;
* 10 Hz bin-averaged grid; gaps over 0.5 s split the trip;
* time-based synchronisation of separate accelerometer and gyroscope files.

UAH needed no repairs (stable 10 Hz, no duplicates).

## 13. Exploratory Data Analysis (notebook 03)

* Aggressive trips have heavier tails of horizontal acceleration and jerk (95th percentile of |a_h| 1.01 vs 0.65 m/s²; jerk 2.97 vs 2.41 m/s³). Vertical vibration differs much less. The distributions overlap heavily, because much of an aggressive trip is ordinary cruising.
* **Speed:** aggressive windows were faster on the same road (median +11 km/h on the motorway, +5.5 km/h on the secondary road). Window speed has in-sample AUC 0.71 (v1: 0.94). Model features correlate only weakly with speed (largest |ρ| 0.30, yaw-rate features).
* **Drivers differ strongly.** D1's aggressive driving is close to D1's normal driving (a_h p95 0.67 vs 0.54), while D6's *Normal* jerk exceeds the *Aggressive* jerk of D1 and D3. This is why only driver-wise evaluation is meaningful.

## 14. Signal Processing (notebook 04, `src/motion.py`)

| Signal | Definition | Meaning |
|---|---|---|
| a_h | ‖a − (a·ĝ)ĝ‖ | horizontal acceleration (braking, accelerating, cornering) |
| a_v | a·ĝ | vertical acceleration (road vibration) |
| jerk_h | ‖d a_h / dt‖ | abruptness |
| yaw_rate | ω·ĝ | turning |
| w_mag | ‖ω‖ | total rotation |

**Gravity cutoff by physical calibration.** UAH supplies the true gravity direction from the phone's attitude filter. For each cutoff we computed the median, over 28 trips, of the correlation between estimated and attitude-based 60 s window a_h p95, and the amplitude ratio:

| cutoff | r | amplitude ratio |
|---|---|---|
| 0.02 Hz | 0.90 | 1.27 |
| **0.05 Hz (chosen)** | **0.93** | **1.09** |
| 0.1 Hz | 0.93 | 0.92 |
| 0.3 Hz (v1) | 0.81 | 0.66 |

v1's 0.3 Hz estimate follows sustained braking and removes about a third of the horizontal amplitude. 0.05 Hz was fixed on this calibration **before** any classification experiment. 0.1 Hz would have been equally defensible, and the classifier was deliberately not re-run with it.

Trade-offs:
* a 2–3 s, 4 m/s² braking pulse keeps about 73 % of its peak;
* after the phone is moved, the estimate needs roughly 10–20 s to settle (§21).

**Noise filter:** a 4th-order zero-phase Butterworth at 2 Hz, applied per gap-free segment.

**Orientation invariance** is tested: rotating the phone by (35°, −60°, 120°) changes features by less than 10⁻¹².

**Linear-only input** (gravity already removed) cannot provide a_v and yaw_rate, so the v2 model refuses it with an explanation.

## 15. Feature Engineering (notebook 05, `motion.FEATURE_SPEC`)

17 features per window, fixed a priori; no speed feature.

| Signal | Features |
|---|---|
| a_h | mean, std, p95, max, fraction of time above 2 m/s² (firm) and above 3 m/s² (harsh), peaks above 2 m/s² per minute |
| jerk_h | RMS, p95 |
| a_v | std, p95 of \|a_v\| |
| yaw_rate | mean \|·\|, std, p95 of \|·\|, fraction of time above 0.15 rad/s |
| w_mag | mean, p95 |

**Windows:** 10/20/30/60 s with 50 % overlap, cut inside one trip, each inheriting the trip's label.

**Univariate in-sample AUCs:**
* a_h statistics 0.84–0.86;
* rotation magnitude 0.74–0.78;
* jerk 0.74–0.77;
* vertical 0.62;
* yaw rate 0.55–0.61.

The thresholds come from the harsh-event literature and are rarely exceeded on UAH roads.

**Feature selection** is done through the sensor-fusion ablation (§17.5), evaluated with the full nested protocol. Correlated features are handled by regularisation.

## 16. Algorithms and Training (notebook 06, `src/experiment.py`)

| Model | Grid |
|---|---|
| Logistic Regression (L2, balanced) | C ∈ {0.01, 0.1, 1, 10} |
| KNN | k ∈ {11, 31, 61} × {uniform, distance} |
| **SVM** (RBF, balanced, sigmoid-calibrated) | C ∈ {0.1, 1, 10} × γ ∈ {scale, 0.01} |
| Random Forest (300 trees, balanced) | depth ∈ {4, 8, None} × min leaf ∈ {5, 20} |
| Gradient Boosting (HistGB, balanced) | lr ∈ {0.03, 0.1} × depth ∈ {2, 4} × min leaf ∈ {20, 50} |
| XGBoost (300 trees) | depth ∈ {2, 4} × lr ∈ {0.03, 0.1} × min child weight ∈ {1, 10}; scale_pos_weight from the training fold |

**Protocol:**
* The outer loop is **leave-one-driver-out** (6 folds). The inner loop is `GridSearchCV` with leave-one-driver-out over the 5 training drivers, scoring macro-F1.
* Class weights come from the training fold only. No resampling is used: SMOTE would interpolate overlapping windows of one trip.
* 24 configurations (4 windows × 6 algorithms) were selected on **mean inner-validation macro-F1**. Test scores were never used for selection.

**Validation macro-F1 by window length:**

| | 10 s | 20 s | 30 s | 60 s |
|---|---|---|---|---|
| LR | 0.688 | 0.713 | 0.729 | 0.792 |
| KNN | 0.709 | 0.739 | 0.754 | 0.786 |
| **SVM** | 0.717 | 0.761 | 0.766 | **0.820** |
| RF | 0.711 | 0.748 | 0.763 | 0.790 |
| GB | 0.711 | 0.744 | 0.765 | 0.803 |
| XGBoost | 0.709 | 0.747 | 0.771 | 0.804 |

**Selected:** 60 s RBF-SVM (validation 0.820). Validation and test rankings agree (Spearman 0.96 over the 24 configurations).

**Caveat:** 60 s is the longest window in the a-priori grid, and the trend was still rising. Longer windows were not tried afterwards, because choosing them after seeing results would be optimising on the test results.

**Final model:** retuned with leave-one-driver-out CV on all 6 drivers (C = 10, γ = scale; CV macro-F1 0.825), refitted on all 669 windows, and saved with its feature order, configuration and training feature range.

## 17. Evaluation (notebook 07, `src/analysis_v2.py`)

All window metrics are pooled over the 6 held-out drivers. Each window is predicted once, by a model that never saw its driver. The positive class is Aggressive.

### 17.1 Main result and baselines

| | accuracy | bal. acc. | macro-F1 | precision A | recall A | recall N | AUC |
|---|---|---|---|---|---|---|---|
| Majority class | 0.623 | 0.500 | 0.384 | – | 0.000 | 1.000 | – |
| GPS speed only (reference) | 0.698 | 0.682 | 0.681 | 0.595 | 0.619 | 0.746 | 0.698 |
| Rule: a_h p95 > learned threshold | 0.746 | 0.768 | 0.743 | 0.617 | 0.857 | 0.679 | 0.837 |
| **Selected model (60 s SVM)** | **0.846** | **0.824** | **0.832** | **0.837** | **0.734** | **0.914** | **0.863** |
| Leaky random split (wrong) | 0.857 | 0.834 | 0.843 | 0.858 | 0.742 | 0.926 | 0.907 |

Confusion matrix (rows true, columns predicted; Normal / Aggressive): **[[381, 36], [67, 185]]**. Missed aggressive windows (67) outnumber false alarms (36). The model is conservative.

![validity](v2/figures/validity_checks.png)

### 17.2 Is it a speed detector? No.

* **Speed-matched subsets:** 20 random subsets with equal class counts per road × 5 km/h bin. In these subsets speed itself has AUC 0.500, while the model keeps macro-F1 **0.840 ± 0.009** (AUC 0.889).
* **Moving only** (every sample above 20 km/h; 98 % of windows): macro-F1 0.832, unchanged. v1 collapsed to chance on the same check.
* **Error analysis:** missed aggressive windows are *faster* than correctly classified normal ones (median 108 vs 91 km/h). The errors follow the motion physics, not speed.

![speed](v2/figures/speed_vs_probability.png)

### 17.3 Drivers, roads, trips

| Held-out driver | D1 | D2 | D3 | D4 | D5 | D6 |
|---|---|---|---|---|---|---|
| macro-F1 | 0.700 | 0.905 | 0.786 | 0.847 | 0.897 | 0.803 |
| recall Aggressive | 0.410 | 0.936 | 0.688 | 0.843 | 0.816 | 0.621 |

* D1's mild aggressive style is the main failure: a model trained on the other five misses 59 % of D1's aggressive windows.
* By road, macro-F1 is 0.820 on the motorway and 0.828 on the secondary road. Aggressive recall is lower on the secondary road (0.667 vs 0.772).
* **Trip level** (mean window probability ≥ 0.5): **26/28 correct**, macro-F1 0.922, no Normal trip called Aggressive. Both errors are D1's aggressive trips (mean P 0.43 and 0.39). With 28 trips, one trip moves accuracy by 3.6 points.

![drivers](v2/figures/per_driver.png)

### 17.4 Error analysis

| outcome | a_h p95 | jerk_h p95 | yaw p95 | a_v std | speed |
|---|---|---|---|---|---|
| TP | 0.913 | 2.77 | 0.032 | 0.259 | 105 km/h |
| FN | 0.639 | 2.25 | 0.021 | 0.243 | 108 km/h |
| FP | 0.789 | 2.43 | 0.033 | 0.266 | 90 km/h |
| TN | 0.529 | 2.06 | 0.023 | 0.229 | 91 km/h |

* **False negatives** are calm stretches of aggressive trips. A trip-level label cannot distinguish them, so they are an inherent limit of the labels.
* **False positives** are normal windows with above-typical acceleration and turning.

### 17.5 Sensor-fusion ablation

| Feature group | n | validation | test macro-F1 | AUC | recall A |
|---|---|---|---|---|---|
| Accelerometer only | 11 | 0.811 | 0.826 | 0.845 | 0.750 |
| Rotation only | 6 | 0.753 | 0.765 | 0.818 | 0.635 |
| Fusion without vertical | 15 | 0.816 | 0.817 | 0.884 | 0.718 |
| **Fusion** | 17 | **0.820** | **0.832** | 0.863 | 0.734 |

* The accelerometer carries most of the signal. Rotation alone is weaker, partly because the UAH rates are reconstructed.
* Fusion is best on validation and on pooled macro-F1, but the gain is small and not uniform: D1 improves from 0.64 to 0.70, while D6 drops from 0.92 to 0.80.

### 17.6 Explainability

* Held-out permutation importance and SHAP (final model, 400 windows) agree. Mean horizontal acceleration dominates, followed by its spread and maximum, vertical variability and jerk. Higher values push towards Aggressive, consistent with the physical meaning.
* Correlated features share importance, and SHAP signs can flip between correlated pairs (e.g. jerk p95 vs RMS).
* These are **associations the model uses, learned from 6 drivers**, not causes of dangerous driving.

![shap](v2/figures/shap_summary.png)

### 17.7 Drowsy trips (descriptive)

* The outer-fold models call 33 % of the 318 held-out Drowsy windows Aggressive, varying from 9 % (D6) to 78 % (D2) across drivers.
* This shows that Drowsy is a different construct. A binary model must not be used to judge drowsiness, and no metric is computed.

### 17.8 Cross-dataset: Ferreira (2017)

* **Within Ferreira:** event-interval features, leave-one-trip-out logistic regression over 69 events, reach macro-F1 0.844, AUC 0.964, aggressive recall 0.873 and non-aggressive recall 0.929. The same features describe manoeuvre intensity in a dataset with a real gyroscope. With only 14 non-aggressive events, this result is fragile.
* **UAH model applied unchanged** (60 s windows centred on each event): macro-F1 **0.445**, AUC 0.567. Every event is predicted Aggressive, with an almost constant probability (SD 0.05).
* 83 % of the windows have features outside the UAH training range (median 6 features). Ferreira's urban turns reach yaw-rate p95 ≈ 0.45 rad/s, against ≈ 0.02–0.08 on UAH roads. The RBF-SVM, far from all its training data, falls back to a constant output.
* **Action taken:** every prediction now reports its share of out-of-range windows, and trips above 25 % carry a prominent "not validated for this kind of driving" warning.

![ferreira](v2/figures/ferreira_cross_dataset.png)

### 17.9 Independent check (`scripts/independent_check.py`)

A separate script, written without the experiment and analysis modules, re-derives the headline result (`reports/v2/independent_check.json`):
* **Recomputed metrics:** recomputing from the saved held-out predictions with plain scikit-learn reproduces every reported metric exactly, including the confusion matrix and 26/28 trips.
* **From-scratch rerun:** a leave-one-driver-out SVM with the final hyperparameters gives macro-F1 0.837 (AUC 0.871). This is consistent with the nested 0.832, and slightly optimistic because those hyperparameters were tuned on all drivers. The script also asserts that no trip is ever on both sides of a split.
* **Trip-label permutation test:** whole-trip labels were shuffled 20 times and the same evaluation re-run. The null distribution averages macro-F1 0.43 (maximum 0.63) and AUC 0.39 (maximum 0.71). The real model beats every permutation (p ≤ 0.048 with 20 permutations).
* **No speed input:** the deployed bundle contains no speed or GPS feature.

## 18. Results and Discussion

1. **The v1 failure was a data problem, not a modelling problem.** It was diagnosed with an explicit audit and fixed by changing the data, not by tuning.
2. **On unseen drivers, v2 detects instructed aggressive driving**: macro-F1 0.83 at window level and 26/28 at trip level. It is clearly better than speed, a learned threshold rule and the majority class.
3. **It is not a speed or motion detector**: performance is unchanged with speed equalised and on moving-only windows.
4. **Driver variability is the main uncertainty.** Per-driver macro-F1 spans 0.70–0.90, and one mild-mannered driver's aggressive trips are missed. Six drivers are too few for confidence intervals that would mean much. The worst driver is the honest lower bound.
5. **Validity is narrow:** highway and secondary-road driving similar to UAH. The model does not transfer to urban manoeuvre data, and the app says so whenever inputs fall outside the training range.
6. **Unlabelled field demos:** all three Wawage demo trips are predicted Aggressive (mean P 0.63–0.85). However, 33–100 % of their windows are outside the training range: they are 2-minute urban recordings, and in Driver-6 the first 10 s are the phone being handled (raw acceleration std 2.5 m/s², |ω| 0.41 rad/s). These verdicts are **unreliable and unverifiable**, and the app shows the warning on them.

## 19. System Architecture

```
SmartDrive_AI/
├── src/
│   ├── config.py              constants: paths, rates, cutoffs, windows, bands
│   ├── data_loader.py         UAH / Ferreira / Wawage / Nazirkar readers; uah_to_canonical; upload readers
│   ├── validation.py          upload validation (errors and warnings)
│   ├── preprocessing.py       cleaning, stale values, 10 Hz grid, synchronisation
│   ├── signal_processing.py   Butterworth filters, gravity low-pass, PSD (shared)
│   ├── motion.py              v2 motion signals, 17 features, training range, out-of-range check
│   ├── windowing.py           sliding windows inside segments
│   ├── uah_pipeline.py        UAH trips through the upload path → window dataset
│   ├── experiment.py          nested leave-one-driver-out grid, selection
│   ├── analysis_v2.py         baselines, checks, ablation, explainability, Ferreira, final bundle
│   ├── figures_v2.py          report figures
│   ├── risk.py                time-coverage risk index (experimental)
│   ├── predict.py             inference API + CLI (v1 and v2 bundles)
│   └── train.py, evaluate.py, feature_extraction.py   pipeline v1 (legacy, kept working)
├── app/                       Streamlit dashboard
├── models/                    smartdrive_model.joblib (v2) + model_card.json; legacy_nazirkar_model.*
├── notebooks/                 01–07 (v2, executed); legacy_nazirkar/ (v1)
├── reports/                   docs; v2/ results + figures; legacy_nazirkar/ (v1 results, audit)
├── scripts/                   download, audit, notebook builders, presentation, screenshots
└── tests/                     92 pytest tests
```

**Inference** (`predict.predict_trip`): validate → `prepare_canonical` → `process_grid` (legacy signals plus motion signals) → `make_windows` → `extract_motion_features` (in the bundle's feature order) → `predict_proba` → out-of-range count → `summarise_trip`.

The bundle declares `pipeline_version = 2`, the feature set, the window, preprocessing and training configuration, the dataset and licence metadata, the metrics and the training feature range. `load_bundle` validates all of these.

**Risk index (experimental):** each 0.1 s sample takes the mean P(aggressive) of the windows covering it, and R = 100 × time with mean P ≥ 0.5 / analysed time. It counts time, not windows, and was not validated against outcomes.

## 20. GUI Implementation

Streamlit (`streamlit run app/dashboard.py`) with a custom dark "automotive analytics" theme (`app/theme.py`): navy/graphite panels, cyan for signals and UI, blue for Normal, amber for Aggressive, purple only for the experimental risk index, grey for references. Every number carries a provenance tag — *model output*, *held-out evaluation*, *experimental*, *in-sample*, *illustration*, *GPS · display only*, *threshold rule* or *dataset facts* — so illustrative graphics are never mistaken for predictions. Charts are Plotly; nothing on any page is hard-coded except the dataset facts read from the dataset documentation.

| Page | Content |
|---|---|
| Overview | hero illustration (labelled), held-out headline numbers (unseen-driver macro-F1, trips correct, aggressive recall, speed-matched score, GPS-only reference), current trip with its behaviour strip, recent trips of the session, pipeline steps |
| Upload Trip | demo trip, UAH trip (local licensed copy), single CSV (drag and drop) or Sensor Record pair; requirements card; staged progress; validation checks; linear-only input refused with explanation |
| Trip Replay | **validated outputs** (trip verdict, mean probability, windows, aggressive time); the genuine held-out result for UAH trips; animated replay (play / slider) of route, speed, horizontal acceleration and P(aggressive); optional street map; threshold events; window probabilities; per-window explanation; CSV download with per-window range flags |
| Risk Timeline | **experimental** index with formula and gauge; colour-coded segments, threshold events and probability on one time axis; aggressive episodes; running index |
| Sensor Lab | phone axis illustration, detected gravity axis and tilt, raw accelerometer and gyroscope, the motion signals, filtering and spectrum, comparison with the UAH training distribution |
| Model Performance | protocol, six algorithms vs GPS reference, metrics, confusion matrix per algorithm, ROC and precision–recall curves (pooled held-out predictions), validity checks, per-driver scores, ablation, window-length effect, permutation importance, SHAP |
| Dataset Explorer | the four datasets, UAH class distribution (Drowsy shown as excluded), trips per driver, sensor preview, data-quality checklist |
| About | datasets and licences, limitations, model card, reproduction |

* GPS (UAH trips only) is used to draw the route and the speed trace. It is never a model input, and the page says so.
* Event markers come from fixed thresholds (horizontal force > 2 m/s², sustained yaw rate > 0.15 rad/s, out-of-range windows). They are descriptive and labelled *threshold rule*, not model predictions.
* UAH trips carry an "in-sample" warning that points to the held-out result.
* Field trips carry a "no labels / domain shift" notice.
* Short trips and out-of-range trips carry notes or warnings.
* `scripts/screenshot_app.js` captures every page at desktop and phone width and fails on any page error.

![Overview](figures/app/1_overview.png)
![Trip Replay](figures/app/3_replay.png)
![Model Performance](figures/app/6_performance.png)

## 21. Testing

`python -m pytest`: **92 tests, all passing.** Tests that need the downloaded UAH or Ferreira data, or the trained model, skip themselves when those are absent.

| Area | Examples |
|---|---|
| Physics of v2 signals | orientation invariance under 3-D rotation; vertical vibration is not horizontal acceleration; braking pulse retained; yaw rate = rotation about gravity |
| UAH conversion | \|raw\| = g; ω·ĝ = dyaw/dt; ‖ω‖ = attitude-rate norm |
| Parity | a UAH trip through the upload path reproduces the training features exactly |
| Leakage and labels | windows never span two trips; one driver per trip; no speed feature; Drowsy windows unlabelled; UAH inventory 17/11/12; Ferreira 69/55/14 |
| Model bundle | v2 bundle declared and loadable; legacy bundle still loads; corrupted or wrong files rejected |
| Uploads | empty, header-only, invalid, missing columns or timestamps, irregular, too short, constant, non-numeric, non-UTF-8; linear-only refused with "gravity" explanation, also as a clean CLI message |
| Preprocessing and signal processing (v1 tests kept) | repeats, duplicate timestamps, gaps, stale values, synchronisation by time, filters |
| Risk | bounds, bands, counts time not windows |
| GUI | all 8 pages render; guidance without a trip; UAH trip analysis; Sensor Record pair; **CLI output == GUI output** |

The running app was also checked in a browser (`scripts/screenshot_app.js`), with no page errors or exceptions on any page.

## 22. Limitations

1. **Six drivers**, one phone model and app, two routes in one country. The per-driver spread (0.70–0.90) dominates the uncertainty.
2. **Trip-level labels:** calm stretches of aggressive trips are labelled aggressive. This caps window accuracy and produces most false negatives.
3. **Reconstructed rotation rates** for UAH (from attitude), whereas uploads use a real gyroscope. This contributes to domain shift.
4. **60 s window at the grid boundary**, so a longer window might score higher. It was not tested, to avoid selecting on test results.
5. **No transfer to urban manoeuvre data** (Ferreira). Validity is limited to similar highway and secondary-road driving.
6. **Gravity estimate trade-offs:** about 27 % of a short braking peak is lost, and estimates need 10–20 s to settle after the phone is moved. Phone handling produces out-of-range windows (flagged).
7. **Drowsiness** is not modelled.
8. **Risk index:** experimental and uncalibrated; not an accident probability.
9. **Unlabelled demo trips** are too short and out of range, so their verdicts are unreliable (flagged).

## 23. Future Scope

* More drivers, phones and road types (urban), with a documented protocol and both trip-level and manoeuvre-level labels.
* Real gyroscope data for training, removing the reconstructed-rate mismatch.
* Domain adaptation or per-driver calibration (D1's mild style); uncertainty estimates per prediction.
* Phone-handling detection, so that handling periods are excluded rather than only flagged.
* A separate drowsiness model, trained on its own labels.
* Sequence models (1-D CNN/LSTM) once the data supports them; calibrated, outcome-validated risk scores.

## 24. Conclusion

SmartDrive AI went from a model that only looked right to one that is defensible. The audit showed that v1's labels encoded whether the car was moving. v2 retrains on a multi-driver dataset with genuine style labels, uses physically meaningful, orientation-invariant features processed by the same code as user uploads, and evaluates on drivers the model never saw.

The result is macro-F1 0.83 at window level and 26/28 correct trips. It clearly beats speed and rule baselines, survives speed matching, and is explained by plausible, non-causal associations. The project also reports the model's limits: one driver whose aggressive driving is mostly missed, no transfer to urban manoeuvre data, and unreliable verdicts on short out-of-range recordings. The dashboard displays these limits next to every prediction.

## 25. References

1. Nazirkar, S. (2021). *Phone sensor data while driving a car and normal or aggressive driving behaviour classification* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/5stn873wft.1
2. Wawage, P. (2022). *Driver Behavior Detection Using Smartphone – Dataset* (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/9vr83n7z5j.2
3. Wawage, P., & Deshpande, Y. (2022). Smartphone sensor dataset for driver behavior analysis. *Data in Brief*, 41, 107992. https://doi.org/10.1016/j.dib.2022.107992
4. Romera, E., Bergasa, L. M., & Arroyo, R. (2016). Need data for driver behaviour analysis? Presenting the public UAH-DriveSet. *IEEE 19th International Conference on Intelligent Transportation Systems (ITSC)*, 387–392.
5. Johnson, D. A., & Trivedi, M. M. (2011). Driving style recognition using a smartphone as a sensor platform. *14th International IEEE Conference on Intelligent Transportation Systems (ITSC)*, 1609–1615.
6. Eren, H., Makinist, S., Akin, E., & Yilmaz, A. (2012). Estimating driving behavior by a smartphone. *IEEE Intelligent Vehicles Symposium*, 234–239.
7. Castignani, G., Derrmann, T., Frank, R., & Engel, T. (2015). Driver behavior profiling using smartphones: A low-cost platform for driver monitoring. *IEEE Intelligent Transportation Systems Magazine*, 7(1), 91–102.
8. Ferreira Júnior, J., Carvalho, E., Ferreira, B. V., de Souza, C., Suhara, Y., Pentland, A., & Pessin, G. (2017). Driver behavior profiling: An investigation with different smartphone sensors and machine learning. *PLoS ONE*, 12(4), e0174959. https://doi.org/10.1371/journal.pone.0174959
9. Kwapisz, J. R., Weiss, G. M., & Moore, S. A. (2011). Activity recognition using cell phone accelerometers. *ACM SIGKDD Explorations Newsletter*, 12(2), 74–82.
10. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15.
11. Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C., & Kording, K. P. (2017). The need to approximate the use-case in clinical machine learning. *GigaScience*, 6(5), 1–9.
12. Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
13. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
14. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
15. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, 61–74. MIT Press.
16. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
17. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
18. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
19. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
20. Butterworth, S. (1930). On the theory of filter amplifiers. *Experimental Wireless and the Wireless Engineer*, 7, 536–541.
21. Welch, P. (1967). The use of fast Fourier transform for the estimation of power spectra. *IEEE Transactions on Audio and Electroacoustics*, 15(2), 70–73.
22. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
23. World Health Organization (2023). *Global status report on road safety 2023*. Geneva: WHO.

---
*All numerical results in this report come from `reports/v2/model_results.csv`, `reports/v2/model_results_by_fold.csv`, `reports/v2/analysis_results.json`, `reports/legacy_nazirkar/nazirkar_audit.json` and the executed notebooks, all produced by the code in this repository. Literature is summarised qualitatively. Readers should consult the original works before relying on details of their methods.*
