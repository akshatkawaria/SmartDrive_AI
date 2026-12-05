# SmartDrive AI: Pitch and Detailed Explanation (pipeline v2)

All figures come from `reports/v2/analysis_results.json` and `reports/legacy_nazirkar/`.

## 2-minute pitch (≈ 300 words)

> Every smartphone already carries the two sensors a driving monitor needs: an accelerometer and a gyroscope. **SmartDrive AI** turns a phone's recording of a trip into a Normal or Aggressive verdict, explains it window by window, and shows an experimental risk timeline.
>
> Our first version scored a respectable 0.79 on unseen trips. Then we checked it against a model that only knows the GPS speed, and the speed model won. An audit showed why: in that dataset, "Normal" meant the car was mostly standing still. Our model had learned to tell moving from stopped, not careful from aggressive.
>
> So we rebuilt it. We moved to **UAH-DriveSet**: six drivers in six cars, all driving the same routes normally and aggressively. We split the acceleration along gravity into horizontal (braking, accelerating, cornering) and vertical (road vibration), which makes every feature independent of how the phone is mounted. We calibrated gravity removal against the phone's true attitude. We compared six algorithms, and always tested on a **driver the model had never seen**.
>
> On unseen drivers the model reaches a macro-F1 of **0.83** and gets **26 of 28 trips** right, against 0.68 for GPS speed alone. When we equalise speed between the classes, so that speed carries no information at all, it still scores 0.84. This time the model really measures driving behaviour.
>
> We are also clear about its limits. One driver's mild "aggressive" driving is mostly missed. On a second dataset of urban manoeuvres the model does not transfer, so the app now detects out-of-range input and warns instead of guessing. The risk index is labelled experimental.
>
> Everything runs through one code path, from training to the command line to the dashboard, backed by 92 tests.

---

## 5-minute detailed explanation (≈ 750 words)

**1. Goal (20 s).** Classify driving behaviour from a phone's accelerometer and gyroscope, for drivers the system has never seen, without the answer reducing to speed. Output: a trip verdict, window probabilities with explanations, and an experimental risk index.

**2. Why v1 was retired (60 s).** v1 used Nazirkar (2021): one driver, two trips. The audit found:
* Labels alternate segment by segment within each trip.
* 71.9 % of Normal time is stationary, and only 19 Normal windows are moving.
* GPS speed alone separates the labels (window AUC 0.94) and beats the model (0.84 vs 0.79).
* On moving windows, v1 is at chance.

The labels encode motion, so the data, not the model, had to change. v1 is archived with its audit.

**3. Data (50 s).** UAH-DriveSet: 6 drivers, 40 trips, motorway and secondary roads, 10 Hz.
* We use 17 Normal trips (222 min) and 11 Aggressive trips (134 min).
* 12 Drowsy trips are excluded and never relabelled.
* Licence: non-commercial, no redistribution, so the data is downloaded after acceptance and never committed.
* Ferreira (2017), with 69 timed manoeuvres from 2 drivers, is a separate study and cross-dataset test.
* Wawage (2022) is unlabelled and serves only as app demos.

Datasets are never pooled, because their labels mean different things.

**4. One code path (40 s).** UAH has user acceleration and attitude angles but no gyroscope. We verified the axes against GPS: gravity is on x in all trips, z is longitudinal, the yaw rate follows the GPS course and the angles are in radians. We then rebuilt the raw accelerometer and gyroscope a phone would export, and every training trip passes through exactly the upload code. A test confirms that the training features are reproduced exactly.

**5. Motion signals and features (60 s).**
* Gravity is estimated with a 0.05 Hz low-pass, calibrated against the true attitude (r 0.93). v1's 0.3 Hz removed a third of the braking and cornering signal.
* Noise is removed with a 2 Hz low-pass.
* We project onto gravity: horizontal acceleration a_h, vertical a_v, horizontal jerk, yaw rate and |ω|. These are invariant to phone orientation (tested).
* 17 features were fixed a priori for their meaning, such as mean and p95 of a_h, jerk RMS and yaw-rate percentiles. There is no speed feature.

Linear-only uploads are refused, because the vertical cannot be measured.

**6. Models and protocol (50 s).** Six algorithms: LR, KNN, SVM, RF, Gradient Boosting and XGBoost. Four window lengths (10–60 s) give 24 configurations.
* **Outer loop:** leave-one-driver-out.
* **Inner loop:** grid search, also leave-one-driver-out.
* **Imbalance:** class weights from training folds only; no SMOTE.
* **Selection:** validation macro-F1 only. The winner was the 60 s RBF-SVM (0.820).

60 s is the longest window in the grid; we did not extend the grid after seeing the results.

**7. Results (60 s).** On unseen drivers:
* Macro-F1 0.832, balanced accuracy 0.824, ROC-AUC 0.863.
* Aggressive recall 0.73 at precision 0.84.
* Trip level: 26 of 28 correct.
* Baselines: majority 0.38, GPS speed 0.68, a learned acceleration rule 0.74.
* Speed-matched subsets: 0.84 (speed AUC 0.50).
* Moving-only windows: 0.83.

The leaky random split is only slightly higher (0.84), so there is no hidden within-driver shortcut.

**8. Where it struggles (45 s).**
* Per-driver macro-F1 ranges from 0.70 to 0.90. Driver D1's aggressive recall is only 0.41, and both misclassified trips are D1's.
* False negatives are mostly calm stretches inside aggressive trips, a consequence of trip-level labels.
* The ablation shows that fusing rotation with acceleration helps on average (0.826 → 0.832) but not for every driver.
* Drowsy trips: 33 % of windows are called Aggressive, so the model must not judge drowsiness.

**9. Cross-dataset and safeguards (40 s).** Within Ferreira our features work (macro-F1 0.84). The UAH model does not transfer (0.45): 83 % of event windows are outside the training range, and the SVM returns an almost constant probability. We turned this into a feature: every window reports how many features are out of range, and trips with more than 25 % out-of-range windows carry a "not validated" warning. The Wawage demos trigger it.

**10. Explainability and app (35 s).** Permutation importance and SHAP agree: mean horizontal acceleration dominates, followed by its spread, jerk and vertical variability. These are associations, not causes. The dashboard separates validated outputs (verdict, window probabilities, held-out results for UAH trips) from the experimental risk index. It is checked by 92 tests and screenshot runs.

**11. Close (10 s).** We found why v1 was wrong, built a model that works on unseen drivers and is not a speed detector, and made the app state its own limits.
