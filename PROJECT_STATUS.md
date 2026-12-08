# Project status

_Last updated: 2026-12-09 (pipeline v2 + separate Zenodo event experiment)_

## Summary

The v1 classifier, trained on Nazirkar 2021, was audited and **retired**: its labels encode moving vs stationary, and GPS speed alone beat it. Pipeline v2 is trained on **UAH-DriveSet** with orientation-invariant motion features and evaluated with **nested leave-one-driver-out** cross-validation.

On unseen drivers:

| Measure | Result |
|---|---|
| Macro-F1 | 0.832 |
| ROC-AUC | 0.863 |
| Aggressive recall | 0.734 |
| Trips correct | 26/28 |
| GPS speed alone (reference) | 0.681 |
| Speed-matched subsets | 0.840 |

The results were re-derived independently, and a label-permutation test was run (`scripts/independent_check.py`). The model **does not transfer** to urban manoeuvres (Ferreira 2017), so the app flags out-of-range input.

**2026-12-09: two user-supplied datasets were integrated where appropriate. The deployed model was not changed.**

| Dataset | Finding | Use |
|---|---|---|
| Zenodo Driving Events (Escottá & Beccaro 2022; 1 driver, 3 trips, 169 events, 7 classes) | all 9 MD5s match Zenodo; streams synchronised; `timesync` already applied; 164/169 labels physically consistent | **separate** 7-class experiment: nested leave-one-trip-out macro-F1 **0.913** (permutation null max 0.23, majority 0.02) |
| Zenodo vs Ferreira 2017 (same 7 classes) | dataset-classifier AUC 0.79; transfer 0.49 both ways vs 0.88 / 0.72 within | **not compatible**: kept separate, no joint model |
| Nazirkar copy in `data/raw/nazirkar` | SHA-256 identical to the Mendeley release; every audit number reproduces | unchanged: still retired (labels encode stationary vs moving) |

## Checklist: "Critical ML Improvement and Project Refinement"

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Root-cause analysis of v1 (labels, imbalance, recording bias, GPS, orientation, leakage) | ✅ | `scripts/audit_nazirkar.py` → `reports/legacy_nazirkar/nazirkar_audit.json`; methodology §0; report ch. 11; notebook 01 |
| 2 | Better datasets, verified, never pooled; cross-dataset tested separately | ✅ | UAH-DriveSet (training/test), Ferreira 2017 (event study + cross-dataset), Wawage (demos); `reports/dataset_documentation.md`; feasibility report §14–15 |
| 3 | Improved methodology: synchronisation, gravity removal, orientation invariance, filtering, windows, temporal features, selection, imbalance on training folds, tuning | ✅ | `src/motion.py`, `src/experiment.py`; 0.05 Hz gravity calibrated against attitude (notebook 04); group ablation; class weights per training fold; nested grid search |
| 3b | Algorithms LR, RF, SVM, XGB, GB and others; selection on validation | ✅ | 6 algorithms × 4 windows (`reports/v2/model_results.csv`); 60 s SVM chosen on validation (0.820); validation/test rank agreement ρ 0.96 |
| 4 | Driver-wise splits without overlap leakage | ✅ | nested LODO; trip-disjointness tested and asserted in `independent_check.py`; leaky split reported (0.843) for comparison |
| 4b | Moving-only evaluation; majority, GPS-only and rule baselines | ✅ | moving-only 0.832; majority 0.384; GPS 0.681; rule 0.743; speed-matched 0.840 ± 0.009 |
| 4c | Full metrics, confusion matrices, aggressive recall, FP/FN analysis | ✅ | `analysis_results.json`; report §17.1–17.4; notebook 07 |
| 4d | Fusion ablation; cross-dataset test | ✅ | acc 0.826 / rot 0.765 / no-vertical 0.817 / fusion 0.832; Ferreira cross-dataset 0.445 (reported as a negative result) |
| 5 | Explainability (importance, permutation, SHAP), without causal claims | ✅ | `permutation_importance.csv`, `shap_values.parquet`, figures; "associations, not causes" in report, slides, app |
| 6 | App: same preprocessing; validated vs experimental outputs separated; misleading claims removed | ✅ | train/upload parity test; GUI == CLI test; verdict vs experimental risk index; out-of-range warning; linear-only refused; screenshots `reports/figures/app/` (no page errors) |
| 7 | All documentation updated | ✅ | notebooks 01–07 (v2, executed); dataset documentation; feasibility report; methodology; final report; presentation (22 slides, speaker notes) + outline; pitch; viva (46 Q&A); README |
| 8 | Reproducible metrics | ✅ | methodology §15 commands; `random_state` 42; `independent_check.py` reproduces every metric exactly from the saved predictions |
| 9 | Zenodo Driving Events: verify, synchronise, separate trip-wise experiment, Ferreira compatibility test | ✅ | `src/zenodo_events.py`, `src/event_experiment.py` → `reports/zenodo_events/`; dataset documentation §5–6; methodology §16; notebooks 03 §5 and 07 §8–9; dashboard (Model Performance, Dataset Explorer) |
| 10 | Nazirkar user copy: label distribution and leakage re-checked | ✅ | `scripts/recheck_nazirkar.py` → `reports/legacy_nazirkar/nazirkar_recheck.json`; dataset documentation §3.7; notebook 03 §6 |
| – | Full test suite after modifications | ✅ | **107 passed, 1 skipped** (`python -m pytest`, 2026-12-09; skipped: Wawage field data not downloaded on this machine) |
| – | Independent check of capabilities and limitations | ✅ | `reports/v2/independent_check.json`: exact metric match; from-scratch LODO 0.837; trip-label permutation null macro-F1 mean 0.43 / max 0.63, real model above all 20 permutations; no speed feature in the bundle |
| – | Version control | ⚠️ | committed on `claude/dazzling-thompson-2w1jzk`; **push blocked (HTTP 403, read-only GitHub access)**, see below |

## Phase log

- **v1, Phases 0–10** (to 2026-12-04): Wawage verified (no labels); Nazirkar pipeline, 40-configuration experiments, dashboard, documentation. Now archived under `legacy_nazirkar/`.
- **v2.1 Audit:** v1 labels shown to encode motion (71.9 % of Normal time stationary; speed AUC 0.94; speed-only 0.843 > v1 0.791).
- **v2.2 Data:** UAH-DriveSet licence accepted by the project owner; axes, units and angles verified against GPS; UAH converted to the upload format (raw accelerometer + reconstructed gyroscope). Ferreira 2017 events aligned and counted (69 / 55 / 14).
- **v2.3 Pipeline:** motion signals (a_h, a_v, jerk_h, yaw_rate, |ω|), gravity cutoff calibrated at 0.05 Hz, 17 a-priori features, nested LODO grid (24 configurations), final SVM.
- **v2.4 Evaluation:** baselines, moving-only, speed-matched, trip-level, per-driver and per-road results, ablation, error analysis, permutation importance, SHAP, Drowsy description, Ferreira within- and cross-dataset.
- **v2.5 Safeguards:** training feature range stored in the bundle; out-of-range flag per window and trip warning; linear-only input refused, also as a clean CLI message.
- **v2.6 App and docs:** dashboard updated and screenshot-checked; notebooks rebuilt and executed; all reports, slides, outline, pitch, viva and README rewritten for v2.
- **v2.7 Verification:** full test suite (92 passed); independent re-derivation and permutation test.
- **v2.8 UI/UX redesign (app only, no model change):** new theme (`app/theme.py`) and pages Overview, Upload Trip, Trip Replay, Risk Timeline, Sensor Lab, Model Performance, Dataset Explorer, About. Every number carries a provenance tag (model output / held-out evaluation / experimental / in-sample / illustration / GPS display only / threshold rule / dataset facts). New: animated trip replay; UAH GPS route and speed (display only, never a model input); threshold event markers (descriptive, not predictions); ROC/PR curves from the saved held-out predictions. Model, features and metrics unchanged; GUI == CLI test still passes. 95 tests passed; desktop and phone screenshots of all 8 pages without page errors.

- **v2.9 New datasets (2026-12-09, deployed model unchanged):** Zenodo Driving Events verified (MD5), synchronised (25 Hz common grid, lag-scan check of `timesync`), axes identified without labels (phone = vehicle frame), labels checked against physics; separate nested leave-one-trip-out 7-class experiment (0.913); pre-registered compatibility test with Ferreira failed on all three criteria, so no joint use. Nazirkar user copy byte-identical to the audited release; config falls back to it, so the legacy tests now run. Notebooks 03 and 07 extended and re-executed; dashboard extended (browser-checked, no page errors).

## Known issues and limitations

- **6 drivers** (one country, one phone app, two road types). Per-driver macro-F1 is 0.70–0.90; D1's mild aggressive driving is mostly missed (recall 0.41), and both misclassified trips are D1's.
- **Trip-level labels:** calm stretches of aggressive trips count as aggressive, which explains most false negatives.
- **Reconstructed rotation:** UAH rotation rates come from attitude angles and are smoother than a real gyroscope's.
- **60 s window at the edge of the a-priori grid;** not extended, to avoid choosing on results.
- **No transfer to urban manoeuvres** (Ferreira: 0.445, 83 % of windows out of range). The out-of-range flag warns users; it does not fix the model.
- **Wawage demo trips** are short, urban and partly phone handling: all three come out "Aggressive", with 33–100 % of windows out of range. The app says this verdict is unreliable.
- **Drowsy** is excluded: 33 % of Drowsy windows are called Aggressive, so the model must not be used for drowsiness.
- **Risk index** is experimental (not validated against crashes or expert ratings).
- **Zenodo event experiment:** one driver, car and phone (generalises to a new trip of the same driver only). Events are classified from their annotated intervals (no event detection). Trip 3 has no left turns or braking. It is a separate task and is not offered for uploads in the app.
- **Environment note:** this machine has scikit-learn 1.8.0, but the bundles were pickled with 1.9.1. Loading them gives an `InconsistentVersionWarning`; all inference tests still pass.
- `reports/implementation_plan.md` (Phase 0 plan) and the v1 sections of the feasibility report are kept for the record and marked superseded.

## Action needed from the team

- **GitHub write access.** Pushes to `akshatkawaria/SmartDrive_AI` fail with HTTP 403 because the connected GitHub account has read-only permission. Reconnect GitHub with write access at https://claude.ai/connect-github and install the Claude GitHub App on the repository; then the local commits can be pushed.
- **UAH-DriveSet is not in the repository** (licence). To retrain, or to analyse UAH trips in the app, each user downloads it with `python scripts/download_dataset.py --dataset uah --accept-uah-licence` and accepts the non-commercial terms.
- Replace "Student 1 / Student 2" with your names in `reports/final_report.md`, the slides (`scripts/build_presentation.py`, then rebuild and run `scripts/export_slides_outline.py`) and `README.md`.
