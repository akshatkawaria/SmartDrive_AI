# SmartDrive AI: Viva Questions and Answers (pipeline v2)

All numbers come from this project's own result files: `reports/v2/analysis_results.json`, `reports/v2/model_results.csv` and, for v1, `reports/legacy_nazirkar/`. Both students should be able to answer every question. Section A covers the v1 failure; examiners are likely to start there.

## A. From v1 to v2

**1. What does SmartDrive AI do?**
It takes a phone's accelerometer and gyroscope recording of a trip. It validates and cleans the data, computes orientation-invariant motion signals and classifies 60-second windows as Normal or Aggressive. It then gives a trip verdict: Aggressive if the mean window probability is ≥ 0.5. An experimental, time-based risk index is shown separately. The same code runs in a Streamlit dashboard and a command-line tool.

**2. What was wrong with your first version?**
v1 was trained on Nazirkar (2021): one driver, two trips. Its held-out macro-F1 of 0.79 looked acceptable, but an audit showed what the labels actually meant:
* Labels strictly alternate Normal/Aggressive within each trip.
* 71.9 % of Normal time the car is stationary.
* Only 19 Normal windows are moving, and 15 of them come from one segment.
* A GPS-speed-only model scored 0.84, beating v1.

The labels encode "moving vs stationary", so v1 learned motion, not driving style. No model or tuning can fix that; the data had to change.

**3. How did you discover it?**
Through a baseline that should be weaker than the model. A one-feature GPS-speed logistic regression beat the inertial model. We then measured the speed distribution per label, the label sequence inside each trip, and the correlation of the inertial features with speed (ρ 0.68–0.76). Finally, we evaluated on moving windows only, where v1 was at chance.

**4. Why not just fix v1 by removing stationary windows?**
Only 19 moving Normal windows would remain, mostly from one segment. That is far too few to learn from, and every Aggressive example would still differ from them in speed. The confound is in the labels, so the only sound fix was a different dataset.

**5. Why UAH-DriveSet?**
It has 6 drivers in 6 cars. Each driver drove the same two routes (motorway and secondary road) while instructed to drive normally, aggressively or drowsily, and all three behaviours were recorded while driving. Both classes therefore move at comparable speeds, and we can test on drivers the model has never seen. It is cited as Romera, Bergasa & Arroyo, ITSC 2016.

**6. What are its licence terms, and how do you comply?**
Non-commercial research and teaching use only, with citation and no redistribution. The raw data is downloaded by a script after explicit acceptance (`--accept-uah-licence`) and is never committed. Derived window feature vectors are kept out of git too. Models and aggregate results may be shared.

**7. What happened to the Drowsy trips?**
We excluded them from the binary task. They are never relabelled as Normal, Aggressive or "Risky". As a descriptive check only, the outer-fold models were applied to held-out drivers' Drowsy windows: 33 % were called Aggressive (9 % to 78 % by driver). The binary model must therefore not be used to judge drowsiness.

**8. Did you combine datasets to get more data?**
No. The labels mean different things:
* UAH: whole-trip instructed style.
* Ferreira: a single timed manoeuvre.
* Nazirkar: in practice, motion state.

Phones, frames and rates also differ. Pooling them would mix label definitions. Ferreira is used as a separate within-dataset study and as a cross-dataset test.

## B. Data preparation

**9. UAH has no gyroscope. How did you get rotation rates?**
UAH provides gravity-free acceleration (in g) and attitude angles. We rebuilt what a phone would export:
* Raw acceleration = g₀(user acceleration + ĝ), where ĝ is the gravity direction from roll and pitch.
* Angular velocity ω = ψ̇ĝ + φ̇e₁ + θ̇e₂, where ψ̇, φ̇ and θ̇ are the yaw, roll and pitch rates from the attitude angles.

Then ω·ĝ equals the yaw rate exactly (tested). These rates come from filtered attitude, so they are smoother than a real gyroscope's. That limitation is stated.

**10. How did you verify the axes and units?**
Against GPS, per trip:
* Gravity lies on x in all 40 trips.
* z correlates positively with GPS acceleration in every trip (median r 0.33, with GPS lagging about 1.2 s), so z is longitudinal.
* The attitude yaw rate follows the GPS course rate (median r −0.79).
* The angles had to be in radians, although the dataset's reader labels them degrees.

**11. Why convert UAH into the upload format instead of computing features directly?**
For train/inference parity. Training windows pass through exactly the code that processes a user's upload: validation, cleaning, the 10 Hz grid and motion signals. A test checks that the upload path reproduces the training features exactly.

**12. What cleaning does the pipeline do?**
* Remove exact repeats.
* Average duplicate timestamps.
* Remove stale (frozen) values.
* Drop non-numeric rows, with a warning.
* Bin-average onto a 10 Hz grid, interpolating gaps ≤ 0.5 s and splitting the recording at longer gaps.
* Synchronise separate sensor files on one time grid, never by row index.

UAH itself needed none of these repairs. The Wawage demo trips need most of them.

## C. Signal processing and features

**13. How do you remove gravity?**
A 2nd-order zero-phase Butterworth low-pass at 0.05 Hz estimates gravity from the raw accelerometer; linear acceleration is the raw signal minus that estimate. The cutoff was calibrated, not tuned: UAH supplies the true gravity direction, so we compared estimates over 28 trips.

| Cutoff | Correlation with truth | Amplitude ratio |
|---|---|---|
| 0.3 Hz (v1) | 0.81 | 0.66 |
| 0.1 Hz | 0.93 | 0.92 |
| 0.05 Hz | 0.93 | 1.09 |

The choice was fixed before any classification run, and 0.1 Hz would have been equally defensible.

**14. Why was 0.3 Hz wrong?**
Sustained braking and cornering last a few seconds. A 0.3 Hz filter partly follows them and treats them as gravity, removing about a third of the horizontal amplitude. At 0.05 Hz, a 2–3 s braking pulse keeps about 73 % of its peak (unit-tested).

**15. What are the motion signals?**
With ĝ the unit gravity direction:
* a_h = ‖a − (a·ĝ)ĝ‖: horizontal acceleration (braking, accelerating, cornering).
* a_v = a·ĝ: vertical acceleration (vibration, bumps).
* jerk_h: the rate of change of the horizontal vector.
* yaw_rate = ω·ĝ: turning.
* |ω|: total rotation.

A 2 Hz, 4th-order zero-phase low-pass removes noise first.

**16. Why orientation-invariant signals?**
Users mount their phones in arbitrary orientations. Projections onto gravity do not depend on the mount: rotating the accelerometer and gyroscope together changes no feature by more than 10⁻¹² (tested). Splitting along gravity also separates road vibration (vertical) from driving forces (horizontal), which |a| mixes.

**17. What happens if a user uploads linear (gravity-free) acceleration?**
The trip is refused with an explanation. Without gravity the vertical direction cannot be measured, so a_v and yaw_rate cannot be formed. Guessing would give a silent wrong answer.

**18. List the 17 features.**
* a_h: mean, std, p95, max, time fraction > 2 m/s², time fraction > 3 m/s², peaks > 2 m/s² per minute.
* jerk_h: RMS, p95.
* a_v: std, p95 of |a_v|.
* yaw_rate: mean |·|, std, p95 |·|, time fraction > 0.15 rad/s.
* |ω|: mean, p95.

The thresholds come from the harsh-event literature and were not tuned. There is no speed feature.

**19. Why 60-second windows?**
Labels are trip-level, and style shows over longer spans. Validation macro-F1 rose with window length over the a-priori grid {10, 20, 30, 60} s, and 60 s won on validation.

**20. Isn't 60 s at the edge of your grid?**
Yes, and we report it as a limitation. Extending the grid after seeing results would mean choosing on observed performance, and longer windows coarsen the timeline. We kept the a-priori grid.

**21. How are windows labelled, and can overlap leak?**
Each window inherits its trip's instructed label and never spans two trips. Windows overlap by 50 %, but all of one driver's windows are on the same side of every split, so overlapping windows never straddle train and test.

**22. Did you do feature selection?**
As a group ablation with the full nested protocol:

| Feature group | Test macro-F1 |
|---|---|
| Accelerometer only (11) | 0.826 |
| Rotation only (6) | 0.765 |
| Fusion without vertical (15) | 0.817 |
| Full fusion (17) | 0.832 |

Univariate data-driven selection was not used: it needs its own nested loop and would mostly add variance with 6 drivers.

## D. Algorithms

**23. Which algorithms did you compare?**
Logistic Regression, KNN, SVM (RBF), Random Forest, Gradient Boosting and XGBoost, each in a pipeline with scaling where needed. 4 windows × 6 algorithms gives 24 configurations, each tuned by grid search.

**24. Explain the SVM you selected.**
It maximises the margin with soft-margin slack, minimising ½‖w‖² + C Σξᵢ. The RBF kernel k(x, x′) = exp(−γ‖x − x′‖²) gives a non-linear boundary. The final model uses C = 10 and γ = "scale" with balanced class weights. Sigmoid (Platt) calibration turns its scores into probabilities.

**25. Why does the SVM output an almost constant probability on Ferreira?**
The RBF kernel decays with distance. Far from every training point, all kernel values are near 0, so the decision value collapses towards the bias and the probability barely varies (SD 0.047). That is why we added the out-of-range flag.

**26. Logistic regression, Random Forest and XGBoost in one sentence each.**
* LR: a linear score through a sigmoid, fitted by L2-regularised log-loss.
* Random Forest: many deep trees on bootstrap samples and random feature subsets, averaged to reduce variance.
* XGBoost: shallow trees added sequentially, each fitting the gradient of the loss, with shrinkage and regularisation.

## E. Evaluation

**27. Describe your evaluation protocol.**
* Outer loop: leave-one-driver-out over 6 folds.
* Inner loop: `GridSearchCV` with leave-one-driver-out over the 5 training drivers, scoring macro-F1.
* Configuration choice: mean inner-validation macro-F1 only.

Every held-out driver's car, phone mount and style are unseen during training and tuning.

**28. Did you look at the test scores when choosing?**
Test scores were computed for all 24 configurations but never used to choose. Selection used validation only (SVM, 0.820). The validation and test rankings agree (Spearman 0.96).

**29. What are the main results?**
On unseen drivers:

| Metric | Value |
|---|---|
| Macro-F1 | 0.832 |
| Balanced accuracy | 0.824 |
| Accuracy | 0.846 |
| ROC-AUC | 0.863 |
| Aggressive recall / precision | 0.734 / 0.837 |

Confusion matrix: TN 381, FP 36, FN 67, TP 185. At trip level, 26 of 28 trips are correct (macro-F1 0.922).

**30. What baselines did you use?**
Each on the same folds, by macro-F1:
* Majority class: 0.384.
* GPS speed only: 0.681. This is a reference and never a model input.
* Rule "a_h p95 above a threshold learned on training drivers": 0.743, with higher aggressive recall (0.857) but many more false alarms.

The model beats all three.

**31. How do you know it is not a speed detector?**
Four pieces of evidence:
* In 20 speed-matched subsets (equal class counts per road and 5 km/h bin), speed itself has AUC 0.500, and the model still scores 0.840 ± 0.009.
* On windows where the car always moves faster than 20 km/h, it scores 0.832.
* No feature correlates with speed by more than |ρ| 0.30.
* Missed aggressive windows are faster (median 108 km/h) than correctly recognised normal ones (91 km/h).

**32. Why is the leaky random split only slightly higher (0.843)?**
A random split puts windows of the same trip on both sides. That helps a model that memorises trips or drivers. The gap is small here, which suggests the model is not relying on a driver-specific shortcut. In v1 the same comparison showed a large gap (0.879 vs 0.791).

**33. Why macro-F1 as the primary metric?**
Classes are imbalanced (417 vs 252 windows). Macro-F1 weighs both classes equally, so ignoring the minority class is punished. Aggressive recall is reported separately because missing aggressive driving matters most.

**34. How did you handle class imbalance?**
With class weights computed on the training fold only (`balanced`, or `scale_pos_weight` for XGBoost). There was no SMOTE: interpolating between overlapping windows of the same trip creates near-duplicates and leaks trip identity.

**35. Where does the model fail?**
Driver D1, with macro-F1 0.70 and aggressive recall 0.41: their "aggressive" driving is mild, and the only two misclassified trips are theirs. Most false negatives are calm stretches of aggressive trips, a consequence of trip-level labels. Per-driver macro-F1 ranges from 0.70 to 0.90, and that spread is the honest uncertainty for a new driver.

**36. What did the cross-dataset test show?**
* Within Ferreira, our features separate aggressive manoeuvres well: macro-F1 0.844, AUC 0.964, leave-one-trip-out.
* The UAH model applied unchanged scores macro-F1 0.445 (AUC 0.567). 83 % of event windows lie outside the UAH training range: urban manoeuvres, a different phone and real gyroscope data.

It does not transfer. We report that, and the app now flags out-of-range input.

## F. Explainability, system and risk

**37. Which features matter most?**
Both methods rank mean horizontal acceleration first:
* Held-out permutation importance: then a_h max and std, a_v std and jerk.
* SHAP on the final model: then jerk p95/RMS, a_h std and a_v std.

Higher values push towards Aggressive. These are associations the model uses, not causes. Correlated features share importance, and their SHAP signs can flip.

**38. How do you guarantee that training and inference match?**
One library (`src/`) serves training, the CLI and the app, and the model bundle stores the feature order and preprocessing configuration. Two tests check parity:
* the upload path reproduces the training features exactly;
* the GUI and CLI predictions are identical.

The bundle also declares a pipeline version, and incompatible files are rejected.

**39. Explain the risk index. Is it validated?**
Each 0.1 s sample takes the mean probability of the windows covering it. R = 100 × aggressive time / analysed time, so overlapping windows are never double-counted. The bands (Low/Moderate/High/Very High at 25/50/75) are presentation choices. The index only re-expresses model outputs and has **not** been validated against crashes or expert ratings, so the app labels it experimental and keeps it separate from the validated verdict.

**40. What does the app do with a Wawage demo trip?**
It analyses the trip but warns that it is outside the validated range: 33–100 % of its windows have features outside the training range, and the trips are short urban recordings with phone handling. All three demos come out "Aggressive", and we say that verdict is not reliable.

**41. What do your tests cover?**
92 pytest tests, including:
* validation errors and warnings;
* cleaning (repeats, stale values, gaps);
* synchronisation;
* orientation invariance;
* the gravity-filter braking pulse;
* the UAH conversion;
* windows never mixing trips or including Drowsy;
* the model bundle;
* the out-of-range flag;
* refusal of linear-only input (in the app and as a clean CLI message);
* GUI pages, and GUI == CLI.

## G. Limitations and outlook

**42. What are the main limitations?**
* 6 drivers, one phone app, two road types, one country.
* Trip-level labels.
* Rotation rates reconstructed from attitude.
* A 60 s window at the edge of the grid.
* No transfer to urban manoeuvres.
* No drowsiness model.
* An unvalidated risk index.

**43. What would you do with another month?**
* Collect or obtain multi-driver urban data with a real gyroscope and manoeuvre-level labels.
* Try per-driver calibration or domain adaptation.
* Detect and exclude phone handling.
* Build a separate drowsiness model with its own labels.

**44. Is the model useful?**
Within its validated domain, highway and secondary-road driving similar to UAH-DriveSet, it identifies instructed aggressive trips of unseen drivers well (26 of 28 trips correct) and is not explained by speed. Outside it, the app says so instead of producing a confident answer.

**45. What did each student contribute?**
* Student 1, data science and ML: the v1 audit, dataset verification, the UAH conversion, signal processing and calibration, features, experiments, evaluation and explainability.
* Student 2, application and integration: architecture, validation, the Streamlit dashboard, out-of-range safeguards, the risk timeline, tests and the presentation.

**46. How did you check your own results independently?**
A separate script (`scripts/independent_check.py`) does not use the experiment code:
* It recomputes every metric from the saved held-out predictions and gets an exact match.
* It re-runs leave-one-driver-out from scratch (0.837), asserting that no trip is on both sides of a split.
* It runs a permutation test: whole-trip labels are shuffled 20 times. The null averages macro-F1 0.43 (maximum 0.63), and the real 0.83 beats every permutation.
* It confirms that the deployed model has no speed feature.
