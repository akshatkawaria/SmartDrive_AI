# SmartDrive AI: Viva Questions and Answers

All numbers refer to this project's own results (`reports/model_results.csv`, `reports/analysis_results.json`). Both students should be able to answer every question.

## A. Project and data

**1. What does SmartDrive AI do?**
It takes a smartphone accelerometer and gyroscope recording of a trip. It validates, cleans and processes the recording, classifies each 10-second window as Normal or Aggressive, and summarises the trip with an experimental, time-based risk index. All of this is shown in a Streamlit dashboard and is also available from a command-line tool.

**2. Why did you not use the dataset given in the brief (Wawage 2022) for training?**
We inspected every file and found no behaviour labels: no column, file or folder encodes Normal, Aggressive or Risky. The paper mentions those classes but never releases them. Training on it would have meant inventing labels, which is forbidden. We use it only as unlabelled field data.

**3. What other problems did that dataset have?**
* 63–97 % exact duplicate rows.
* Values that freeze after the first 1–3 minutes of every recording while the counter keeps running (stale values).
* A gyroscope in rad/s, though documented as °/s.
* Empty GPS files, and no mapping from folders to drivers, vehicles or phones.

**4. Describe the training dataset.**
Nazirkar (2021), CC BY 4.0: two trips on one day (762 s and 667 s) at 10 Hz, with linear acceleration in m/s² and gyroscope in rad/s. A merged file holds the labels. We verified that it equals the 17:14 trip followed by the 18:45 trip, row for row. The labels form 17 segments (9 Normal, 8 Aggressive).

**5. How did you verify the units?**
* Accelerometer: per-axis mean ≈ 0 and |a| ≈ 1.6 m/s², so gravity has already been removed (a raw accelerometer reads ≈ 9.8).
* Gyroscope: `gyro_y` tracks the GPS heading rate (r = −0.73 / −0.64) with a slope of magnitude 0.6–0.9 when the heading rate is in rad/s. In °/s the slope would be about 0.017.

**6. Why binary instead of three classes?**
The only verified, labelled dataset has two classes. Converting binary labels into three, or renaming another dataset's "Drowsy" class as "Risky", would fabricate labels.

## B. Preprocessing and signal processing

**7. What is a "stale value", and how do you detect it?**
A run in which X, Y and Z stay bit-identical for more than 0.5 s while the timestamps advance. Real MEMS sensors always show noise, so this is a logger stall. We mark such samples as missing, split the recording at the gap, and never interpolate across it.

**8. How are the accelerometer and gyroscope synchronised?**
Both streams are resampled onto one shared 10 Hz time grid over their overlapping period, and only grid points where both sensors are valid are kept. We never merge by row index, because the two sensors log at different rates.

**9. Why 10 Hz, and why bin averaging?**
10 Hz is the native rate of the labelled data, so features are computed identically for every input. Bin averaging takes the mean of all samples inside each 0.1 s bin. This is a boxcar low-pass followed by decimation, so faster inputs are downsampled with some anti-aliasing.

**10. How do you handle missing values?**
* Non-numeric rows are dropped and reported.
* Gaps of at most 0.5 s are linearly interpolated.
* Longer gaps split the recording into segments; segments shorter than 2 s are discarded.
* We never fill with zeros, and never bridge long gaps.

**11. How is gravity removed?**
Gravity changes slowly, so we estimate it with a 0.3 Hz Butterworth low-pass, g = LP(a_raw), and subtract it: a_lin = a_raw − g. This is applied only when the median |a| lies between 8 and 11.8 m/s².

**12. Write the Butterworth magnitude response. Why filtfilt?**
|H(f)|² = 1 / (1 + (f/f_c)^{2n}). We use n = 4 and f_c = 2 Hz. `filtfilt` runs the filter forward and then backward, which cancels the phase shift so events stay at their true times, and squares the magnitude response.

**13. How was the 2 Hz cutoff chosen?**
By a nested experiment on validation data. Validation macro-F1 was 1 Hz 0.881, 2 Hz 0.875, 3 Hz 0.877, 4 Hz 0.872 and no filter 0.863. The differences are smaller than the fold-to-fold variation. We kept 2 Hz because it is close to the best, keeps the 0.04–1.3 Hz manoeuvre band and suppresses device-specific vibration. The unfiltered variant had the best *test* score, but choosing it for that reason would have been leakage.

**14. What is jerk and why use it?**
Jerk is the time derivative of acceleration, j = Δa/Δt (m/s³). Abrupt manoeuvres change acceleration quickly, so jerk highlights them.

## C. Windows and features

**15. Why sliding windows, and how are they labelled?**
Classifiers need fixed-length inputs. We use W-second windows (here 10 s = 100 samples) with 50 % overlap. Training windows are cut *inside* each labelled segment, so every window has exactly one label: the label of its segment.

**16. Why does 50 % overlap create a leakage risk?**
Neighbouring windows share half their samples. If one window is in training and its neighbour in test, the model has effectively seen part of the test data. We therefore split by trip and segment, never by individual window.

**17. List and define some features.**
* Mean μ = Σx/N; variance σ² = Σ(x−μ)²/N; RMS = √(Σx²/N).
* IQR = Q3 − Q1.
* Skewness = E[(x−μ)³]/σ³; excess kurtosis = E[(x−μ)⁴]/σ⁴ − 3.
* Energy = Σx²/N.
These 12 statistics are computed on |a|, |ω| and |j|, giving 36 features.

**18. Why "orientation-invariant" features?**
A rotation R preserves vector length: ‖Ra‖ = ‖a‖. Magnitude features therefore do not depend on how the phone is mounted. This matters because the labelled phone stood upright on the dashboard while the field phones lay flat. A unit test rotates a trip and checks that the features do not change.

**19. Did you do feature selection?**
Yes, inside the training folds: a correlation filter (|r| > 0.95) and SelectKBest (k = 5, 10). Neither beat using all 36 features (validation 0.878–0.884 vs 0.901), so we kept all 36; L2 regularisation handles the redundancy.

## D. Algorithms (mathematics)

**20. Explain logistic regression and its loss.**
p = σ(wᵀx + b), where σ(z) = 1/(1+e^{−z}). Training minimises the cross-entropy −Σ[y log p + (1−y) log(1−p)] plus the L2 penalty ‖w‖²/(2C). Smaller C means stronger regularisation; our model uses C = 0.01. Each coefficient is the change in log-odds per standard deviation of its feature.

**21. How does KNN classify, and why scale the features?**
It takes the (optionally distance-weighted) majority class of the k nearest training windows under Euclidean distance. Without scaling, features with large units (e.g. jerk energy) would dominate the distance.

**22. What is the SVM optimisation problem? What does the RBF kernel do?**
Minimise ½‖w‖² + CΣξᵢ subject to yᵢ(wᵀφ(xᵢ)+b) ≥ 1 − ξᵢ. The RBF kernel K(x,x′) = exp(−γ‖x−x′‖²) implicitly maps the data into an infinite-dimensional space. Probabilities come from Platt scaling: a sigmoid fitted to cross-validated decision values.

**23. How does a Random Forest reduce over-fitting?**
Each tree is trained on a bootstrap sample and considers a random subset of features at each split (minimising Gini impurity 1 − Σp_k²). Averaging many de-correlated trees reduces variance.

**24. How does XGBoost differ from a Random Forest?**
It builds trees *sequentially*: each new tree fits the gradient of the loss of the current ensemble, ŷ ← ŷ + η f_t(x). It optimises a second-order approximation of the loss with the regularisation γT + ½λ‖w‖². A Random Forest builds independent trees in parallel and averages them.

## E. Evaluation, leakage and imbalance

**25. Describe your evaluation protocol.**
Nested and group-aware:
* **Outer:** leave-one-trip-out (train on one trip, test on the other, both ways; predictions pooled).
* **Inner:** StratifiedGroupKFold over labelled segments for GridSearchCV.
* **Selection:** window size, feature set and algorithm chosen on mean validation macro-F1 only.

**26. What would a random split have given?**
Macro-F1 0.879 and AUC 0.957, against 0.791 and 0.856 with the correct protocol. Overlapping windows from the same segment end up on both sides of the split.

**27. Why macro-F1 as the primary metric?**
It averages the F1 of both classes equally, so it is not dominated by the majority class (59 % aggressive). Accuracy alone could look good while one class is ignored.

**28. Define precision, recall, F1, balanced accuracy and ROC-AUC.**
* Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R).
* Balanced accuracy = mean of the per-class recalls.
* ROC-AUC = the probability that a random positive window scores higher than a random negative one.
For our model: TN 73, FP 29, FN 22, TP 135, so aggressive recall = 135/157 = 0.86.

**29. How did you handle class imbalance? Why not SMOTE?**
Class weights (`class_weight="balanced"`, w_c = n/(2n_c)) for LR, SVM and RF, and `scale_pos_weight` = n₀/n₁ for XGBoost. SMOTE would interpolate between windows that overlap and come from the same segment, creating near-duplicates and distorting the evaluation.

**30. Which model did you select, and why not KNN, which had the best test score?**
Logistic Regression with 10 s windows and orientation-invariant features, because it had the highest validation macro-F1 (0.901). KNN's test macro-F1 (0.838) is higher, but choosing on test scores would be leakage. KNN's two folds also differ widely (0.76 vs 0.93), and it over-fits (training F1 = 1.0).

**31. What is the speed confound, and how did you measure it?**
Normal segments are slow or stationary and Aggressive segments are moving. We measured it two ways:
1. A one-feature model on mean GPS speed gets macro-F1 0.843, better than the inertial model.
2. Restricted to moving windows (mean speed > 2 m/s), the selected model scores macro-F1 0.485 and AUC 0.477, which is chance. Models trained only on moving windows reach AUC 0.36–0.43.
Conclusion: the classifiers detect motion, not driving style.

**32. Why is GPS speed not a model input?**
The GUI accepts accelerometer and gyroscope data only. Using speed would also make the confound explicit: the model would predict "moving", not "aggressive". We use speed only for analysis.

**33. How did you explain the model?**
* Permutation importance on held-out trips.
* Impurity importance for the tree models.
* Exact linear SHAP values for the deployed model.
* Per-window contributions in the GUI (coefficient × standardised value).
The top features are |ω| min, |a| IQR, median, RMS and mean, and jerk IQR.

## F. System, risk index and testing

**34. How do you guarantee that training and inference use the same preprocessing?**
There is one library (`src/`) used by training, the CLI and the GUI. The model bundle stores the feature order and the configuration, and they are checked at load time. A test compares the GUI and CLI outputs window by window.

**35. Explain the risk index. Why not the formula from the brief?**
The brief proposed R = 100(N_A + 2N_R)/(2N), which counts *windows*. With 50 % overlap that counts most seconds twice, and the "Risky" class does not exist. We give each 0.1 s sample the mean probability of the windows covering it, count it as aggressive if that mean is ≥ 0.5, and compute R = 100 × aggressive time / analysed time. It is an experimental summary, not an accident probability.

**36. What edge cases do your tests cover?**
Empty CSV, header-only CSV, invalid CSV, missing columns, missing timestamps, irregular sampling, too few readings, constant values, non-numeric readings, non-UTF-8 files, low sampling rate, corrupted model file, the wrong object in the model file, unit conversion, rotation invariance, windows never crossing segments, train/test disjointness, and CLI = GUI. 76 tests in total.

**37. What happens if a user uploads a 5-second file?**
Validation reports an error ("Recording is 5.0s long; at least 10s is needed") and the analysis is refused; the GUI shows the message instead of crashing (tested).

## G. Research gap and limitations

**38. What is your research gap?**
Public phone-sensor driving datasets often lack labels, have few drivers or come with undocumented labelling procedures. Studies often split overlapping windows randomly and rarely test confounds such as motion. We contribute a pipeline that is consistent from training to deployment, a time-based risk index, and a transparent validity analysis.

**39. What are the main limitations?**
* One driver, one phone, two trips and 17 segments, so the results do not generalise.
* An undocumented labelling procedure, with labels confounded with motion.
* Only two outer folds, so the estimates are noisy.
* No driver-independent test is possible.
* The field data is unlabelled and mostly stale.
* The risk index is uncalibrated.

**40. If you had another month, what would you do?**
Obtain multi-driver labelled data (e.g. UAH-DriveSet) or collect a controlled dataset with manoeuvres labelled while moving. Evaluate leave-one-driver-out with moving-only checks. Add vehicle-frame orientation normalisation. Only then consider sequence models.

**41. Is your model useful at all?**
As a validated detector of aggressive driving style, no, and we say so. As a system, yes: the pipeline, validation, synchronisation, GUI and tests are correct and reusable. The model faithfully reproduces what its labels encode. Showing *why* the high-looking numbers are misleading is a legitimate engineering result.

**42. What did each student contribute?**
* Student 1: dataset verification, cleaning, EDA, signal processing, windows, features, models, tuning, evaluation, model selection and serialisation.
* Student 2: repository and architecture, Streamlit GUI, upload and validation, visualisations, prediction integration, risk timeline, testing and integration.
* Together: literature review, documentation, presentation and viva preparation. Both students understand the whole pipeline.
