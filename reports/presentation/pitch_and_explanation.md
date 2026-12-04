# SmartDrive AI: Pitch and Detailed Explanation

## 2-minute pitch (≈ 280 words)

> Every smartphone already carries the two sensors a driving monitor needs: an accelerometer and a gyroscope. When you brake hard, accelerate or take a corner fast, those signals change. **SmartDrive AI** turns a phone's sensor recording into a window-by-window assessment of driving behaviour, Normal or Aggressive, plus a simple risk summary for the trip.
>
> We built it as a real engineering pipeline. We first checked the proposed dataset and found it has **no labels at all**, and that its sensor values freeze after the first couple of minutes of every recording. So we trained on a different public dataset with genuine Normal/Aggressive labels and kept the first one as real-world test data.
>
> Our pipeline cleans duplicate and frozen readings, aligns the two sensors by time, resamples to 10 Hz, removes gravity and noise, cuts 10-second windows, and computes 36 orientation-independent features. We compared five algorithms. Crucially, we always tested on a **trip the model had never seen**.
>
> The selected model reaches a macro-F1 of **0.79** on unseen trips. But we did not stop at the headline number. A model that only knows the **GPS speed** does better (0.84), and when the car is moving our models are at **chance level**. In this dataset, "aggressive" mostly means "moving". Had we split the data randomly, we would have reported 0.88 and never noticed.
>
> The result is a working Streamlit app with upload, validation, predictions, an explainable risk timeline and full model diagnostics, backed by 76 tests and the same code path for training, command line and GUI. It is ready for better-labelled data, and honest about what today's data can show.

---

## 5-minute detailed explanation (≈ 700 words)

**1. Goal (30 s).** SmartDrive AI classifies driving behaviour from a phone's accelerometer (linear acceleration, m/s²) and gyroscope (angular velocity, rad/s). It predicts Normal or Aggressive for each 10-second window and summarises a trip with an experimental risk index. Everything is in Python, from data verification to a Streamlit dashboard.

**2. Data: what we verified (60 s).** The suggested dataset (Wawage & Deshpande, 2022) has 23 folders of phone recordings. We downloaded all of it, checked the hashes and inspected every file:
* It contains **no behaviour labels**.
* 63–97 % of rows are duplicates.
* After the first one to three minutes, the values stop changing while the timestamps continue: a logger stall that we detect as "stale values".
* Its gyroscope is in rad/s, not the documented °/s.

So it cannot train a classifier. We therefore used Nazirkar (2021): two trips by one driver, 10 Hz, with 17 segments labelled Normal or Aggressive. We verified that its label file aligns row by row with the trips, and we found that every Normal segment is slow or stationary while every Aggressive segment is moving. That observation drives the rest of the evaluation.

**3. Preprocessing and signal processing (60 s).**
* Remove duplicates, and treat stale values as missing.
* Resample onto a 10 Hz grid by bin averaging, interpolating only gaps of at most 0.5 s and splitting recordings at longer gaps.
* Align the accelerometer and gyroscope by time, never by row number.
* For raw accelerometers, estimate gravity with a 0.3 Hz low-pass and subtract it.
* Apply a 4th-order Butterworth low-pass at 2 Hz with zero phase. The cutoff was chosen on validation data: all cutoffs from 1–4 Hz scored within 0.01 of each other.
* Compute magnitudes |a| and |ω|, and jerk (the derivative of acceleration).

**4. Windows and features (45 s).** 10-second windows with 50 % overlap, cut inside labelled segments so that no window mixes labels. We compute 12 statistics (mean, median, standard deviation, variance, min, max, range, RMS, IQR, skewness, kurtosis, energy) on the three magnitude signals: 36 features. Magnitudes do not change when the phone is rotated, which matters because the two datasets mount the phone differently.

**5. Models and evaluation (75 s).** We compared Logistic Regression, KNN, SVM, Random Forest and XGBoost over 4 window lengths and 2 feature sets: 40 configurations.
* **Outer test:** leave-one-trip-out.
* **Inner tuning:** grid search with cross-validation grouped by labelled segment.
* **Selection:** validation macro-F1 only.
* All transforms sit inside pipelines.

Logistic Regression with 10-second windows won on validation (0.901). On unseen trips it scores accuracy 0.80, macro-F1 0.79 and ROC-AUC 0.86, catching 86 % of aggressive windows. The other algorithms reach 0.77–0.84, but with only two test trips those differences are within noise.

**6. Validity checks: the key result (60 s).**
* A random split of overlapping windows would report 0.88: leakage.
* A one-feature GPS-speed model scores 0.84, *better* than our inertial models.
* On windows where the car is moving, every model is at chance (macro-F1 ≈ 0.48); trained only on moving data, the models do worse than chance.

So the models learned "moving vs stopped", because that is what the labels encode. We state this in the report, the notebooks and the GUI, rather than claiming an aggressive-driving detector.

**7. System and GUI (45 s).** One library, `src/`, serves training, the command line and the dashboard; a test checks that the CLI and the GUI give identical predictions. The model bundle stores the fitted pipeline together with the feature order and configuration. The dashboard has eight pages: Home, Dataset Explorer, Upload Trip (with validation errors and warnings), Driving Behaviour Analysis (window probabilities, per-window explanations, held-out performance for labelled trips), Risk Timeline, Sensor Analytics, Model Performance and About. The risk index counts **time**: each moment takes the average probability of the windows covering it, so overlapping windows are not double-counted. It is explicitly not an accident probability.

**8. Close (15 s).** 76 tests pass. The limitations are one driver, two trips and labels confounded with motion. The next step is multi-driver, carefully labelled data. The pipeline retrains on it unchanged.
