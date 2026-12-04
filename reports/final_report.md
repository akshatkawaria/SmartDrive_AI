# SmartDrive AI: Smartphone-Based Driving Behaviour Classification and Experimental Risk Analysis

**AIML Engineering Laboratory project · Domain: Automobiles**
**Team:** Student 1 (data science and machine learning), Student 2 (application and integration)
**Repository:** `SmartDrive_AI` · all results produced by the code in this repository (`python -m src.train`, `python -m src.evaluate`)

---

## 1. Abstract

SmartDrive AI classifies driving behaviour from smartphone accelerometer and gyroscope signals and summarises a trip with an experimental risk index.

We first verified the proposed primary dataset (Wawage & Deshpande, 2022). It contains **no behaviour labels**, and after the first one to three minutes of every recording its sensor values are **frozen**. We therefore trained on the only verified, obtainable labelled dataset with both sensors (Nazirkar, 2021): two trips by one driver, with 17 segments labelled Normal or Aggressive. The Wawage data serves as unlabelled field data.

The pipeline cleans and synchronises the streams, resamples to 10 Hz, removes gravity, low-pass filters at 2 Hz, cuts 10-second windows with 50 % overlap, and extracts 36 orientation-invariant statistical features. We compared five algorithms (Logistic Regression, KNN, SVM, Random Forest, XGBoost) over four window lengths and two feature sets. Evaluation used nested, group-aware validation: leave-one-trip-out testing with segment-grouped tuning.

The selected model (Logistic Regression, chosen on validation macro-F1) reaches **accuracy 0.803, macro-F1 0.791 and ROC-AUC 0.856** on held-out trips. Validity checks show, however, that a **one-feature GPS-speed baseline scores higher (macro-F1 0.843)**, and that on windows where the car is moving **every model is at chance level** (moving-only macro-F1 0.47–0.50). The dataset's labels coincide with moving versus stationary, and the models learned that distinction rather than driving style.

SmartDrive AI delivers a complete, tested, leakage-free pipeline and Streamlit dashboard, together with an honest account of what the available labels can support.

**Keywords:** driving behaviour, smartphone sensors, inertial signals, time-series windows, group-aware cross-validation, data leakage, confounding.

---

## 2. Introduction

Road traffic crashes kill about 1.19 million people a year (World Health Organization, 2023), and driver behaviour (speeding, harsh acceleration and braking, aggressive cornering) is a major contributing factor. Telematics systems that score driving behaviour are used by insurers and fleet operators, but they often need dedicated hardware.

Every modern smartphone contains a three-axis **accelerometer** (linear acceleration, m/s²) and a three-axis **gyroscope** (angular velocity, rad/s). These sensors respond directly to manoeuvres: braking and accelerating change longitudinal acceleration, turning changes lateral acceleration and yaw rate, and abrupt manoeuvres produce high **jerk** (the rate of change of acceleration). A phone in a vehicle is therefore a low-cost platform for monitoring driving behaviour (Johnson & Trivedi, 2011; Castignani et al., 2015).

This report describes SmartDrive AI from dataset verification to a working dashboard. It places particular emphasis on what the available data can and cannot show.

## 3. Background and Motivation

**Why phone sensors.** Phones are ubiquitous, need no installation in the vehicle, and record at tens to hundreds of hertz. Accelerometer and gyroscope are complementary: the accelerometer captures translational dynamics and the gyroscope rotational dynamics, such as yaw during turns.

**Why machine learning.** Hand-made thresholds such as "|a| > 3 m/s² is harsh braking" depend on the phone, mount and vehicle. Learning a decision rule from labelled windows can combine many signal statistics.

**Why careful evaluation.** Sensor recordings are time series. Overlapping windows from the same recording are highly correlated, and random train/test splits leak information and inflate scores (Kaufman et al., 2012; Saeb et al., 2017; Roberts et al., 2017). A defensible project must split by independent units (driver, trip or segment) and check whether the labels are confounded with something trivial.

**Motivation for this project.** We wanted to build a full pipeline (data verification, signal processing, ML, GUI) as an engineer would, and to report results that are genuinely reproducible rather than optimistic.

## 4. Problem Statement

> Given a trip recorded by a smartphone's accelerometer and gyroscope, classify each time window as **Normal** or **Aggressive** driving, using a model trained and evaluated on genuinely labelled data without train/test leakage. Summarise the trip with an interpretable, time-based risk index, and present everything in a GUI that accepts user uploads.

Constraints:
* No fabricated data or labels.
* No class that the data does not contain (the originally proposed "Risky" class does not exist in any obtainable dataset).
* No accident-prediction claims.
* Identical preprocessing in training and inference.

## 5. Objectives

1. Acquire and **verify** candidate datasets: files, labels, units, sampling, quality and licence.
2. Implement cleaning, de-duplication, stale-value detection, resampling and time-based synchronisation.
3. Implement signal processing: gravity removal, filtering, magnitudes and jerk.
4. Segment signals into sliding windows without crossing label boundaries, and extract documented features.
5. Compare five ML algorithms with hyperparameter tuning under **group-aware** evaluation.
6. Select the final model on validation results only, explain it, and serialise it with its configuration.
7. Quantify threats to validity: leakage, the speed confound and domain shift.
8. Build a Streamlit dashboard: upload, validation, predictions, risk timeline, sensor analytics and model performance.
9. Test every module, including edge cases and CLI–GUI consistency.
10. Document everything reproducibly: notebooks, report, presentation and viva preparation.

## 6. Literature Review

*The descriptions below summarise each cited work qualitatively. We deliberately do not quote numeric results from other papers.*

* **Johnson & Trivedi (2011)** used a smartphone mounted in the vehicle as a sensor platform for recognising driving style, fusing the phone's motion sensors. Manoeuvres were matched against templates with Dynamic Time Warping, and events were classified as normal or aggressive. This work established the phone as a practical driving-style sensor.
* **Eren et al. (2012)** estimated driving behaviour with a smartphone's accelerometer, gyroscope and magnetometer. They detected events such as turns, lane changes and braking, and used Dynamic Time Warping and Bayesian classification to label drivers as safe or risky.
* **Castignani et al. (2015)** presented a smartphone platform (SenseFleet) for driver monitoring. It detects risky events with sensor fusion and scores drivers with a fuzzy system, while addressing differences between devices.
* **Ferreira Júnior et al. (2017)** collected labelled aggressive-driving events with several Android sensors and systematically compared machine-learning algorithms and sensor combinations for event detection. They concluded that accelerometer and gyroscope (and their combinations) are among the most informative sensors, and their study shows how strongly results depend on the sensor and algorithm choice.
* **Romera et al. (2016)** released the UAH-DriveSet: several drivers performing instructed normal, drowsy and aggressive behaviours on two road types, recorded with a smartphone app. It is a multi-driver benchmark with trip-level behaviour labels.
* **Kwapisz et al. (2011)** showed for human activity recognition that simple statistical features over fixed-length accelerometer windows support accurate classification. Our windowed statistical features follow the same pattern.
* **Wawage & Deshpande (2022)** published the smartphone dataset proposed as this project's primary source. They mention Normal/Aggressive/Risky classes but do not release labels.
* **Methodology:** Kaufman et al. (2012) formalise data leakage. Saeb et al. (2017) show that record-wise cross-validation overestimates accuracy compared with subject-wise splits. Roberts et al. (2017) recommend blocked or grouped cross-validation for structured data. These works motivate our evaluation design.

## 7. Existing Systems

| Type | Examples | Inputs | Limitations relevant here |
|---|---|---|---|
| Insurance telematics ("pay how you drive") | OEM or plug-in devices, insurer smartphone apps | accelerometer, GPS, sometimes gyroscope | proprietary scoring; not transparent; usually GPS-heavy |
| Fleet management | dedicated in-vehicle units | CAN bus, GPS, inertial | hardware cost; closed models |
| Research prototypes | MIROAD-style apps (Johnson & Trivedi, 2011); SenseFleet (Castignani et al., 2015) | phone sensors | event-level labels, small cohorts |
| Public datasets | UAH-DriveSet; Ferreira Júnior et al. (2017); Wawage (2022); Nazirkar (2021) | phone sensors | small, few drivers; labels missing, coarse or undocumented |

Most systems combine GPS speed with inertial data. Because SmartDrive AI must work with only an uploaded accelerometer/gyroscope CSV, it uses **inertial sensors only**, which turns out to be central to the findings.

## 8. Research Gap

1. **Label availability.** The proposed primary dataset has no labels, and other public phone datasets are small, have few drivers, or come with undocumented labelling procedures.
2. **Evaluation practice.** Many small-dataset studies use random splits over overlapping windows, which inflate results (demonstrated here: macro-F1 0.879 with random splits versus 0.791 with trip-level splits).
3. **Confound checks.** Studies rarely test whether "aggressive" labels are separable from trivial covariates such as whether the car is moving. We make this check explicit with a speed-only baseline and moving-only evaluation.
4. **Deployment consistency.** Research code often preprocesses training and inference data differently. SmartDrive AI uses one code path for training, the CLI and the GUI, and tests it.
5. **Risk aggregation.** Window-count scores double-count time when windows overlap. We propose a time-coverage risk index.

## 9. Proposed Methodology

```
            ┌────────────┐   ┌──────────────┐   ┌──────────────────┐   ┌──────────────────┐
 raw CSV ──►│ validation │──►│ cleaning     │──►│ 10 Hz grid, sync │──►│ gravity removal  │
            └────────────┘   │ repeats,     │   │ bin averaging,   │   │ 2 Hz Butterworth │
                             │ stale values │   │ gaps split trip  │   │ |a|, |ω|, jerk   │
                             └──────────────┘   └──────────────────┘   └────────┬─────────┘
                                                                                │
   risk index ◄── window probabilities ◄── scaler + classifier ◄── 36 features ◄── 10 s windows (50 %)
   (time-based)                            (Logistic Regression)
```

Design decisions (justified in later chapters and in `reports/methodology.md`):
* Binary Normal/Aggressive scope, because no obtainable dataset has a genuine third class.
* 10 Hz common grid, the native rate of the labelled data.
* Windows cut inside labelled segments.
* Nested group-aware evaluation, with selection on validation only.
* Orientation-invariant features, because phone orientation differs between datasets.
* Confound and leakage experiments reported alongside the main results.

## 10. Dataset Description

Full details: `reports/dataset_documentation.md`, `reports/dataset_feasibility_report.md`, notebook 01.

**10.1 Labelled dataset: Nazirkar (2021), CC BY 4.0.**
* Two trips on 17 March 2021: 762 s and 667 s, 7,603 and 6,646 rows at **10 Hz**.
* Linear acceleration in m/s² (gravity removed); angular velocity in rad/s, verified because `gyro_y` follows the GPS heading rate (r = −0.73 / −0.64).
* A merged file adds `label` (0 Normal, 1 Aggressive). We verified that it is the 17:14 trip followed by the 18:45 trip row for row (max |Δ| = 4.9 × 10⁻⁷).
* Labels are **segment-level**: **17 segments** (9 Normal, 8 Aggressive; 14–210 s); 580.5 s Normal and 844.4 s Aggressive.
* One driver, phone and car (presumed): driver-independent evaluation is impossible.
* **Confound:** every Normal segment has a mean GPS speed ≤ 2.24 m/s, and every Aggressive segment ≥ 4.27 m/s.

**10.2 Field dataset: Wawage & Deshpande (2022), CC BY 4.0.**
* 16 day-wise trips (2020) and 7 driver sessions (2021).
* Raw accelerometer including gravity, in m/s²; gyroscope in **rad/s** (documented as °/s).
* **No labels.**
* 63–97 % exact-repeat rows. After the first ~1–3 minutes, values freeze while the counter continues (68–98 % of each recording's span).
* Used only as unlabelled demonstration data.

**10.3 Not obtained:** UAH-DriveSet (server unreachable from our environment; documented as future work).

## 11. Data Cleaning and Preprocessing

(`src/preprocessing.py`, notebook 02)

| Step | Rule | Effect |
|---|---|---|
| Non-numeric rows | dropped and reported | 13 cells in 5 field files; 0 in the labelled data |
| Exact repeats | removed | e.g. Driver-1: 68,095 of 100,199 rows |
| Same-time, different values | averaged | e.g. Driver-1: 20 timestamps |
| **Stale values** | X/Y/Z held identical for > 0.5 s → missing | e.g. Driver-1: 879.9 s removed; 121 s genuine |
| Resampling | 10 Hz bin average; interpolate gaps ≤ 0.5 s | labelled trips: 7,621 and 6,669 grid points, 1 segment each |
| Long gaps | > 0.5 s split the recording; segments < 2 s dropped | filters and windows never cross gaps |
| Synchronisation | accelerometer and gyroscope on a shared time grid; both must be valid | never merged by row index |
| Units | gyroscope → rad/s | checked empirically |

**Missing-value strategy.** Never zero-fill; interpolate only gaps up to 0.5 s; never bridge long gaps. In the field data, missingness is *not* random: it is concentrated after the first minutes of each recording, so only the early part is usable.

**Bin averaging.** For a grid time $t_k = k/f_s$, the resampled value is
$$\hat{x}(t_k) = \frac{1}{|B_k|}\sum_{i \in B_k} x_i,\qquad B_k = \{\, i : |t_i - t_k| < \tfrac{1}{2f_s} \,\}.$$
This is a moving-average (boxcar) low-pass followed by decimation, which reduces aliasing when faster sources are downsampled.

## 12. Exploratory Data Analysis

(notebook 03; 20 analyses with interpretations)

* **Class balance:** 59.3 % Aggressive by rows. At 10 s, 157 Aggressive and 102 Normal windows. Handled with class weights.
* **Intensity:** median |a| is 0.37 m/s² (Normal) vs 1.27 m/s² (Aggressive); |ω| 0.021 vs 0.111 rad/s; |j| 2.19 vs 7.54 m/s³. The difference is consistent in both trips.
* **Correlation:** individual axes are weakly correlated (|r| ≤ 0.45). The magnitudes and **speed** correlate with the label.
* **Outliers:** ≈ 5.5 % of samples exceed the 1.5·IQR fence, and over 90 % of them lie in aggressive segments. They are genuine events and are kept.
* **Trip differences:** Normal segments of `trip_1714` include more motion (mean |a| 0.69 vs 0.33 m/s²; its last Normal segment contains driving at 4–6 m/s). This explains the differences between folds.
* **Time series with speed** (figure in notebook 03): aggressive-labelled stretches coincide with the car moving, and most Normal stretches with the car stationary.
* **Field data:** genuine field intensities resemble the labelled Normal class (domain shift: different phone, mount and vehicle).

## 13. Signal Processing

(`src/signal_processing.py`, notebook 04)

**Gravity removal** (raw accelerometers only). Gravity is estimated with a low-pass filter and subtracted:
$$\mathbf{g}(t) = \mathrm{LP}_{0.3\,\mathrm{Hz}}\{\mathbf{a}_{raw}(t)\},\qquad \mathbf{a}_{lin}(t) = \mathbf{a}_{raw}(t) - \mathbf{g}(t).$$

**Butterworth low-pass.** The magnitude response of an order-$n$ Butterworth filter with cutoff $f_c$ is
$$|H(f)|^2 = \frac{1}{1 + (f/f_c)^{2n}}.$$
It is maximally flat in the passband (Butterworth, 1930). We use $n = 4$, $f_c = 2$ Hz, applied forward and backward (`filtfilt`). This gives zero phase shift, so events are not displaced in time, and an effective power response of $|H|^4$.

**Cutoff choice.** Welch power spectra (Welch, 1967) place the dominant frequencies at 0.04–1.33 Hz, with 19–45 % of power above 2 Hz. We tested cutoffs in a nested experiment (validation macro-F1: 1 Hz 0.881, **2 Hz 0.875**, 3 Hz 0.877, 4 Hz 0.872, none 0.863). The differences are smaller than the fold-to-fold variation. 2 Hz was kept because it is within 0.006 of the best, preserves manoeuvre frequencies and suppresses device-specific vibration. The unfiltered variant scored best on *test* (0.808), but choosing on test data would be leakage.

**Derived signals.**
$$|a| = \sqrt{a_x^2 + a_y^2 + a_z^2},\quad |\omega| = \sqrt{g_x^2+g_y^2+g_z^2},\quad \mathbf{j}(t_k) = \frac{\mathbf{a}(t_k) - \mathbf{a}(t_{k-1})}{\Delta t}.$$
Magnitudes do not change when the phone is rotated, because a rotation $R$ preserves the norm: $\lVert R\mathbf{a}\rVert = \lVert\mathbf{a}\rVert$.

**Windowing.** Windows of $W \in \{2,3,5,10\}$ s ($N = W f_s$ samples) with step $N/2$. They are cut inside each labelled segment, giving 1,402 / 927 / 546 / 259 windows.

## 14. Feature Engineering

(`src/feature_extraction.py`, `reports/feature_documentation.csv`, notebook 05)

For a window $x_1, \dots, x_N$:

$$\mu = \tfrac{1}{N}\textstyle\sum x_i,\quad \sigma^2 = \tfrac{1}{N}\textstyle\sum (x_i-\mu)^2,\quad \mathrm{RMS} = \sqrt{\tfrac{1}{N}\textstyle\sum x_i^2},\quad E = \tfrac1N\textstyle\sum x_i^2,$$
$$\mathrm{IQR} = Q_3 - Q_1,\quad \mathrm{skew} = \frac{\tfrac1N\sum(x_i-\mu)^3}{\sigma^3},\quad \mathrm{kurt} = \frac{\tfrac1N\sum(x_i-\mu)^4}{\sigma^4} - 3,$$

plus median, min, max and range, and the signal magnitude area $\mathrm{SMA} = \tfrac1N\sum(|x_i|+|y_i|+|z_i|)$.

* `all` set: 12 statistics × 9 signals + 2 SMA = **110 features**.
* `orientation_invariant` set: 12 statistics × {|a|, |ω|, |j|} = **36 features**. A test checks that rotating the phone leaves these features unchanged.

**Selection.** Single features already separate the labels strongly (rank-AUC up to 0.95 for |a| IQR/RMS). Many pairs are redundant (41 of 630 pairs have |r| > 0.95). Correlation filtering and SelectKBest (fitted inside training folds) did **not** improve validation macro-F1 (0.878–0.884 vs 0.901), so all 36 invariant features were kept, with L2 regularisation handling the redundancy.

## 15. Algorithms Used

**Logistic Regression** models $P(y{=}1\mid\mathbf{x}) = \sigma(\mathbf{w}^\top\mathbf{x}+b)$ with $\sigma(z) = 1/(1+e^{-z})$. It minimises
$$\mathcal{L} = -\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big] + \frac{1}{2C}\lVert\mathbf{w}\rVert^2 .$$
The decision boundary is linear, and $w_j$ is the change in log-odds per standard deviation of feature $j$.

**K-Nearest Neighbours** (Cover & Hart, 1967) predicts the (optionally distance-weighted) majority class of the $k$ nearest training windows under the Euclidean distance $d(\mathbf{x},\mathbf{x}') = \lVert\mathbf{x}-\mathbf{x}'\rVert_2$, which requires standardised features.

**Support Vector Machine** (Cortes & Vapnik, 1995) solves
$$\min_{\mathbf{w},b,\xi}\ \tfrac12\lVert\mathbf{w}\rVert^2 + C\sum_i\xi_i\ \ \text{s.t.}\ \ y_i(\mathbf{w}^\top\phi(\mathbf{x}_i)+b) \ge 1-\xi_i,\ \xi_i \ge 0,$$
with the RBF kernel $K(\mathbf{x},\mathbf{x}') = \exp(-\gamma\lVert\mathbf{x}-\mathbf{x}'\rVert^2)$. Probabilities come from Platt scaling (Platt, 1999): a sigmoid fitted on cross-validated decision values of the training data.

**Random Forest** (Breiman, 2001) averages $B$ decision trees, each grown on a bootstrap sample with a random feature subset at every split. Splits minimise Gini impurity $G = 1-\sum_k p_k^2$. Averaging de-correlated trees reduces variance.

**XGBoost** (Chen & Guestrin, 2016) adds trees sequentially, $\hat{y}^{(t)} = \hat{y}^{(t-1)} + \eta f_t(\mathbf{x})$. Each tree minimises a second-order approximation of the loss plus $\Omega(f) = \gamma T + \tfrac12\lambda\lVert\mathbf{w}\rVert^2$, where $T$ is the number of leaves.

**Class imbalance.** "Balanced" class weights $w_c = n/(2 n_c)$ for LR, SVM and RF; `scale_pos_weight` $= n_0/n_1$ for XGBoost; a distance-weighting option for KNN. SMOTE was rejected because synthetic samples would interpolate between overlapping windows of the same segment.

## 16. Model Training

(`src/train.py`, notebook 06)

* **Outer loop:** leave-one-trip-out. Two folds: train on `trip_1845` and test on `trip_1714`, then the reverse. Test predictions are pooled.
* **Inner loop:** `StratifiedGroupKFold` with 4 folds over the training trip's **segments**; `GridSearchCV` maximises macro-F1 (grids in `reports/methodology.md` §8).
* **Search space:** 5 models × 4 window lengths × 2 feature sets = 40 configurations, each run on both outer folds.
* **Selection rule:** highest mean inner-validation macro-F1; ties go to the orientation-invariant set (portability).

Validation macro-F1 (mean of the two outer folds):

| feature_set | window_s | KNN | LogisticRegression | RandomForest | SVM | XGBoost |
|---|---|---|---|---|---|---|
| all | 2 | 0.847 | 0.841 | 0.850 | 0.847 | 0.829 |
| all | 3 | 0.858 | 0.845 | 0.843 | 0.850 | 0.828 |
| all | 5 | 0.882 | 0.870 | 0.863 | 0.851 | 0.838 |
| all | 10 | 0.899 | **0.906** | 0.896 | 0.866 | 0.854 |
| orientation_invariant | 2 | 0.846 | 0.845 | 0.842 | 0.850 | 0.830 |
| orientation_invariant | 3 | 0.855 | 0.842 | 0.834 | 0.850 | 0.824 |
| orientation_invariant | 5 | 0.871 | 0.865 | 0.848 | 0.864 | 0.861 |
| orientation_invariant | 10 | 0.888 | **0.901** | 0.887 | 0.872 | 0.862 |

**Selected:** Logistic Regression, 10 s windows, orientation-invariant features (validation 0.901; the best overall was the 110-feature variant at 0.906, a difference of 0.005). The invariant set was preferred because the deployed model must work on phones mounted in any orientation, as in the field data.

**Final model:** refitted on both trips, with $C$ re-tuned by 5-fold segment-grouped CV over all 17 segments (selected $C = 0.01$, i.e. strong regularisation; CV macro-F1 0.841).

**Observation:** inner validation on `trip_1845` is almost perfect (0.97–1.00 for all models), because its Normal segments are almost all stationary. On `trip_1714` it is 0.74–0.80. The mean validation score therefore averages an easy fold and a hard one.

## 17. Model Evaluation

(`src/evaluate.py`, notebook 07, `reports/model_results.csv`)

Positive class = Aggressive.
* Precision = TP/(TP+FP); recall = TP/(TP+FN); $F_1 = 2PR/(P+R)$.
* **Macro-F1** = mean of the per-class F1 scores (primary metric; insensitive to the class ratio).
* Balanced accuracy = mean of the per-class recalls.
* ROC-AUC = P(score of a random aggressive window > score of a random normal window).

**Held-out test results** (10 s windows, orientation-invariant, 259 pooled windows):

| model | train F1 | val F1 | accuracy | precision (Agg) | recall (Agg) | recall (Norm) | **test macro-F1** | balanced acc. | ROC-AUC | moving-only F1 | moving-only AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LogisticRegression** | 0.927 | 0.901 | 0.803 | 0.823 | 0.860 | 0.716 | **0.791** | 0.788 | 0.856 | 0.485 | 0.477 |
| KNN | 1.000 | 0.888 | 0.853 | 0.829 | 0.955 | 0.696 | 0.838 | 0.826 | 0.793 | 0.502 | 0.286 |
| SVM | 0.924 | 0.872 | 0.788 | 0.787 | 0.892 | 0.627 | 0.768 | 0.760 | 0.813 | 0.470 | 0.384 |
| RandomForest | 0.945 | 0.887 | 0.807 | 0.813 | 0.885 | 0.686 | 0.792 | 0.786 | 0.826 | 0.470 | 0.367 |
| XGBoost | 1.000 | 0.862 | 0.822 | 0.845 | 0.866 | 0.755 | 0.813 | 0.811 | 0.875 | 0.491 | 0.563 |

Confusion matrices (TN / FP / FN / TP): LR 73/29/22/135; KNN 71/31/7/150; SVM 64/38/17/140; RF 70/32/18/139; XGBoost 77/25/21/136.
Per-fold test macro-F1 (test = `trip_1714` / `trip_1845`): LR 0.769 / 0.817; KNN 0.758 / 0.934; SVM 0.687 / 0.857; RF 0.742 / 0.849; XGBoost 0.802 / 0.825.

Test macro-F1 for all 40 configurations ranges from 0.766 to 0.838 (`reports/model_results.csv`).

![Model comparison](figures/model_comparison.png)
![Confusion matrices](figures/confusion_matrices.png)
![ROC curves](figures/roc_curves.png)

**Validity experiments:**

| protocol | macro-F1 | balanced acc. | ROC-AUC |
|---|---|---|---|
| Selected model, leave-one-trip-out (**correct**) | 0.791 | 0.788 | 0.856 |
| **GPS-speed-only** LR (1 feature, leave-one-trip-out) | **0.843** | 0.843 | 0.901 |
| Leaky random 5-fold over windows (**wrong**) | 0.879 | 0.882 | 0.957 |
| Selected model, test windows with mean speed > 2 m/s (n = 165, 88 % aggressive) | 0.485 | 0.484 | 0.477 |
| LR / RF **trained and tested** on moving windows only (2 s) | 0.429 / 0.477 | 0.425 / 0.490 | 0.364 / 0.426 |

![Speed confound](figures/speed_confound.png)

**Explainability.** The mean |SHAP| values of the deployed model put |ω| min (0.108), |a| IQR (0.107), |a| median (0.103), |a| RMS (0.099), |a| mean (0.098) and |j| IQR (0.097) on top. Permutation importance on held-out trips and RF/XGBoost impurity importance agree that **acceleration-magnitude level and spread, jerk spread and rotation magnitude** dominate. In the GUI, per-window contributions (coefficient × standardised value) explain each prediction, e.g. "jerk magnitude spread, jerk RMS level and jerk average pushed this window towards Aggressive".

![SHAP](figures/shap_summary.png)

## 18. Results and Discussion

1. **Headline performance.** On a trip it has never seen, the selected model labels 10 s windows with macro-F1 0.79 and ROC-AUC 0.86. It finds 86 % of aggressive windows and raises false alarms on 28 % of normal windows.
2. **Model choice barely matters.** All five algorithms reach 0.77–0.84 on test, with per-fold variation of up to ±0.09. KNN scored highest on test (0.838) but was not selected, because selection uses validation; its two folds differ widely (0.76 vs 0.93). With two folds, differences of a few points between models are not statistically meaningful. Flexible models over-fit (training F1 = 1.0 for KNN and XGBoost).
3. **Longer windows help.** Validation macro-F1 rises from ~0.84 (2 s) to ~0.90 (10 s), because the labels describe minute-long segments and longer windows average out short fluctuations.
4. **Leakage inflates results.** Random splitting of overlapping windows raises macro-F1 from 0.79 to 0.88 and AUC from 0.86 to 0.96. Reporting that figure would have been misleading.
5. **The main finding: the labels encode motion.** A single feature, mean GPS speed, beats every inertial model (0.843). Restricted to windows where the car moves, every model is at chance level (macro-F1 0.47–0.50; AUC ≤ 0.56). Models trained only on moving windows do *worse* than chance (AUC 0.36–0.43). The inertial models therefore learned *moving vs stopped*. On this dataset there is no detectable driving-style signal beyond motion, either because of how the segments were labelled (undocumented) or because one driver and two trips are far too little data.
6. **Field data.** On the genuine ~2 minutes of three Wawage sessions, the model predicts 0 %, 0 % and 2.9 % aggressive time (risk index 0–3). These windows resemble the labelled Normal class in intensity, but without labels or GPS it is impossible to say whether this reflects calm driving, a stationary car or domain shift.
7. **What the system legitimately offers:** a robust, tested pipeline from raw phone CSVs to window-level predictions and a time-based summary. Its classifier is valid only for what its labels support: distinguishing intensity patterns that resemble the dataset's aggressive segments. With better labels, the same pipeline can be retrained unchanged (`python -m src.train`).

## 19. System Architecture

```
SmartDrive_AI/
├── src/                       shared library (one code path for training, CLI and GUI)
│   ├── config.py              constants: paths, rates, cutoffs, windows, bands
│   ├── data_loader.py         dataset and upload readers; label alignment check
│   ├── validation.py          upload validation (errors and warnings)
│   ├── preprocessing.py       cleaning, stale values, 10 Hz grid, synchronisation
│   ├── signal_processing.py   gravity, Butterworth, magnitudes, jerk, PSD
│   ├── windowing.py           sliding windows inside segments
│   ├── feature_extraction.py  36/110 features, documentation table
│   ├── train.py               nested group-aware experiments, selection, bundle
│   ├── evaluate.py            metrics, baselines, figures, explainability
│   ├── risk.py                time-coverage risk index
│   └── predict.py             inference API + CLI
├── app/                       Streamlit dashboard (dashboard.py, components.py, visualizations.py)
├── models/                    smartdrive_model.joblib + model_card.json
├── notebooks/                 01–07, executed, generated by scripts/build_notebooks.py
├── data/{raw,processed,features,demo}/
├── reports/                   documentation, results CSV/JSON, figures
├── scripts/                   download, inventory, demo trips, notebook builder
└── tests/                     76 pytest tests
```

**Inference flow** (`predict.predict_trip`): validate → `prepare_canonical` → `process_frame` → `make_windows` → `extract_features` (enforcing the bundle's feature order) → `predict_proba` → `summarise_trip` (risk index). The **model bundle** stores the pipeline, feature names, feature set, window and preprocessing configuration, class names, metrics and version. Loading checks all of them.

**Risk index** (`src/risk.py`). Each 0.1 s sample takes the mean probability $\bar p(t)$ of the windows covering it:
$$R = 100\cdot\frac{\sum_t \mathbb{1}[\bar p(t) \ge 0.5]}{\#\{t \text{ covered}\}}.$$
This counts **time, not windows**, so the overlap is not double-counted. On `trip_1714` the per-window count gives 53.6 versus 55.9 for the time-based index. Bands: Low ≤ 25, Moderate ≤ 50, High ≤ 75, Very High ≤ 100 (presentation choices, not validated safety thresholds).

## 20. GUI Implementation

Streamlit (`streamlit run app/dashboard.py`), dark navy theme with green (Normal) and amber (Aggressive) accents. All analysis calls `src.predict`.

| Page | Content |
|---|---|
| Home | summary cards (held-out F1, speed baseline, moving-only F1), pipeline steps, plain-language meaning of the results |
| Dataset Explorer | labelled dataset facts, segment timeline, processed signals with label shading, field-data inventory, label vs speed |
| Upload Trip | demo trips, single CSV or Sensor Record pair; gyroscope-unit and accelerometer-type options; validation metrics, errors and warnings; preprocessing report |
| Driving Behaviour Analysis | overall prediction, aggressive time share, window probabilities over time (with ground truth for labelled demos), class donut, confidence histogram, **genuine held-out performance** for the labelled trips, per-window explanation, CSV download |
| Risk Timeline | gauge, formula, time-based timeline, running index, disclaimer |
| Sensor Analytics | processed signals, before/after filtering, spectra, comparison with training distributions |
| Model Performance | protocol, model comparison against the speed baseline, metrics table, confusion matrix, window-length effect, validity checks, figures |
| About | datasets and citations, limitations, model card, reproduction commands |

Labelled demo trips carry an "in-sample" warning; field trips carry a "no labels / domain shift" notice.

![Home](figures/app/1_home.png)
![Behaviour](figures/app/4_behaviour.png)
![Risk](figures/app/5_risk.png)

## 21. Testing

`python -m pytest`: **76 tests, all passing.**

| Area | Examples |
|---|---|
| Data loading and timestamps | second-resolution clock spreading, invalid clock, Nazirkar alignment, aliases, embedded headers and counter resets |
| Edge cases | **empty CSV, header-only, invalid CSV, missing columns, missing timestamps, irregular sampling, too few readings, constant values, non-numeric readings**, non-UTF-8 upload, low sampling rate |
| Preprocessing | repeat removal, duplicate-timestamp averaging, gap interpolation vs split, stale-value detection, synchronisation by time (not index), session selection, unit conversion, gravity detection |
| Signal processing | low-pass attenuation, invalid cutoff, gravity recovery, magnitudes, jerk, constant signals |
| Windows and features | sizes, no window crosses a segment, feature values match formulas, fixed order, orientation invariance, finite on constant input, train/test windows disjoint across trips |
| Model | missing, **corrupted** and wrong-object model files; bundle contents; output structure; determinism; deg/s input equals rad/s input |
| Risk | bounds, bands, counts time not windows, empty input |
| GUI | all 8 pages render (AppTest), guidance without a trip, bad uploads rejected with messages, Sensor Record pair upload, **CLI output == GUI output** (summary and every window probability) |

Integration tests that need the downloaded data or the trained model skip themselves when those files are absent. Unit tests use small synthetic fixtures, which are clearly marked as test fixtures and never presented as driving data.

## 22. Limitations

1. **Data scale:** one driver, one phone, one car, two trips, 17 labelled segments. The 259 windows are not independent. Results describe this dataset only.
2. **Label validity:** the labelling procedure is undocumented, and the labels coincide with moving vs stationary. The classifier does **not** demonstrably detect driving style.
3. **Two outer folds:** test estimates are noisy (per-fold macro-F1 varies by up to ±0.09), and no confidence intervals can be estimated meaningfully.
4. **No driver-independent evaluation** is possible.
5. **Binary scope:** there is no Risky or Drowsy class.
6. **Field data:** no labels, mostly stale values, different phone and mount, so its predictions are unverifiable.
7. **Risk index:** an experimental summary of predictions, uncalibrated, and **not** an accident probability.
8. **Upload assumptions:** the accelerometer and gyroscope must share a time base; the sampling rate must be at least ~8 Hz.

## 23. Future Scope

* Obtain a multi-driver dataset with instructed, trip-level behaviours (e.g. UAH-DriveSet). The pipeline retrains unchanged, and leave-one-driver-out evaluation becomes possible.
* Collect a controlled dataset: several drivers and phones, labelled manoeuvres while moving, documented protocol, plus moving-only evaluation as standard.
* Event-level labels (harsh braking, acceleration, cornering) aligned to GPS-verified manoeuvres.
* Orientation normalisation (projecting onto vehicle axes using gravity and the heading) to enable axis-specific features across phones.
* Sequence models (1-D CNN/LSTM) once the data supports them.
* Calibrated probabilities and uncertainty, and risk-index thresholds grounded in outcome data.
* On-device inference in a mobile app.

## 24. Conclusion

SmartDrive AI delivers a complete, modular and tested system: verified data acquisition, robust cleaning (including the discovery of stale sensor values in the field data), synchronisation, signal processing, documented features, five tuned algorithms under nested group-aware evaluation, explainability, a serialised model, a CLI and an eight-page dashboard whose predictions match the CLI exactly.

On held-out trips the selected model achieves macro-F1 0.79. Our validity checks show that this performance comes from detecting whether the vehicle is moving, which a GPS-speed rule does even better, and not from recognising aggressive driving style. Reporting this, rather than the 0.88 a leaky split would give, is the project's most important methodological result. The engineering is ready for a better-labelled dataset.

## 25. References

1. Nazirkar, S. (2021). *Phone sensor data while driving a car and normal or aggressive driving behaviour classification* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/5stn873wft.1
2. Wawage, P. (2022). *Driver Behavior Detection Using Smartphone – Dataset* (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/9vr83n7z5j.2
3. Wawage, P., & Deshpande, Y. (2022). Smartphone sensor dataset for driver behavior analysis. *Data in Brief*, 41, 107992. https://doi.org/10.1016/j.dib.2022.107992
4. Romera, E., Bergasa, L. M., & Arroyo, R. (2016). Need data for driver behaviour analysis? Presenting the public UAH-DriveSet. *IEEE 19th International Conference on Intelligent Transportation Systems (ITSC)*, 387–392.
5. Johnson, D. A., & Trivedi, M. M. (2011). Driving style recognition using a smartphone as a sensor platform. *14th International IEEE Conference on Intelligent Transportation Systems (ITSC)*, 1609–1615.
6. Eren, H., Makinist, S., Akin, E., & Yilmaz, A. (2012). Estimating driving behavior by a smartphone. *IEEE Intelligent Vehicles Symposium*, 234–239.
7. Castignani, G., Derrmann, T., Frank, R., & Engel, T. (2015). Driver behavior profiling using smartphones: A low-cost platform for driver monitoring. *IEEE Intelligent Transportation Systems Magazine*, 7(1), 91–102.
8. Ferreira Júnior, J., Carvalho, E., Ferreira, B. V., de Souza, C., Suhara, Y., Pentland, A., & Pessin, G. (2017). Driver behavior profiling: An investigation with different smartphone sensors and machine learning. *PLoS ONE*, 12(4), e0174959.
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
*All numerical results in this report come from `reports/model_results.csv`, `reports/model_results_by_fold.csv`, `reports/analysis_results.json`, `reports/lowpass_cutoff_experiment.csv` and `reports/feature_selection_experiment.csv`, produced by the code in this repository. Literature is summarised qualitatively. Readers should consult the original works before relying on details of their methods.*
