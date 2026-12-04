# Project status

_Last updated: 2026-12-04_

## Completion checklist (from the project brief)

| Item | Status | Evidence |
|---|---|---|
| Dataset downloaded and inspected | ✅ | `scripts/download_dataset.py` (both datasets, SHA-256 verified); `reports/dataset_inventory.csv` |
| Dataset structure documented | ✅ | `reports/dataset_documentation.md`, `reports/dataset_feasibility_report.md`, notebook 01 |
| Original labels verified | ✅ | Wawage: none exist. Nazirkar: merged label file aligned row-by-row (`data_loader.load_nazirkar`, tested); 17 segments |
| Data cleaning | ✅ | `src/preprocessing.py` (repeats, duplicate timestamps, **stale values**, non-numeric rows); notebook 02 |
| Sensor synchronisation | ✅ | `preprocessing.synchronize_streams` (shared time grid; tested against row-index merging) |
| Signal processing | ✅ | `src/signal_processing.py`; cutoff experiment in notebook 04 |
| Complete EDA notebook | ✅ | `notebooks/03_eda.ipynb` (20 analyses, interpretations, findings summary) |
| Sliding-window segmentation | ✅ | `src/windowing.py` (windows inside labelled segments; tested) |
| Feature extraction | ✅ | `src/feature_extraction.py`; `reports/feature_documentation.csv` |
| Feature dataset generated | ✅ | `data/features/nazirkar_features_{2,3,5,10}s.parquet` (notebook 05; regenerable) |
| Five ML algorithms compared | ✅ | LR, KNN, SVM, RF, XGBoost × 4 windows × 2 feature sets (`reports/model_results.csv`) |
| Group-aware evaluation | ✅ | leave-one-trip-out outer loop, segment-grouped inner CV |
| Data leakage checked | ✅ | pipelines; disjointness test; leaky-split comparison (0.879 vs 0.791) |
| Hyperparameter tuning | ✅ | `GridSearchCV` with grouped CV (`src/train.py`) |
| Evaluation metrics | ✅ | accuracy, P/R/F1 per class, macro/weighted F1, balanced accuracy, ROC-AUC, per-fold |
| Confusion matrices | ✅ | `reports/figures/confusion_matrices.png`; dashboard |
| Final model selected on actual results | ✅ | validation-based: LR, 10 s, orientation-invariant (val 0.901; test 0.791) |
| Explainability | ✅ | permutation, impurity, SHAP; per-window contributions in the GUI |
| Model saved and loadable | ✅ | `models/smartdrive_model.joblib` + `model_card.json`; refit reproduces it exactly (max \|Δp\| = 0) |
| Streamlit GUI functional | ✅ | `app/` (8 pages); AppTest + Playwright screenshots (`reports/figures/app/`) |
| CSV upload | ✅ | single CSV and Sensor Record pair; validation errors/warnings shown |
| Predictions | ✅ | GUI == CLI (`tests/test_app.py`) |
| Risk timeline | ✅ | time-coverage index, no double counting (`src/risk.py`, tested) |
| Sensor analytics | ✅ | processed signals, before/after filter, PSD, comparison with training data |
| Testing | ✅ | **76 passed** (`python -m pytest`) |
| README | ✅ | `README.md` |
| Academic report | ✅ | `reports/final_report.md` (25 chapters), `reports/methodology.md` |
| Presentation | ✅ | `reports/presentation/SmartDrive_AI.pptx` (21 slides) + outline |
| Viva preparation | ✅ | `reports/presentation/viva_questions.md` (42 Q&A), `pitch_and_explanation.md` |
| GitHub repository organised | ⚠️ | committed locally on `claude/dazzling-thompson-2w1jzk`; **push blocked: the connected GitHub account has read-only access** (see below) |

## Phase log
- **Phase 0** – Wawage dataset acquired and verified: no labels (feasibility report §1–9).
- **Phase 0b** – Nazirkar verified (binary, segment-level, speed-confounded); UAH-DriveSet unreachable; decision: binary scope on Nazirkar (§10–13).
- **Phases 1–3** – loaders, cleaning, stale-value detection (correcting a Phase 0 error), synchronisation, signal processing.
- **Phases 4–6** – windowing, features, 40-configuration nested experiments, final model.
- **Phase 7** – evaluation, baselines, confound and leakage analysis, explainability, field-data predictions.
- **Phase 8** – notebooks 01–07, generated and executed.
- **Phase 9** – Streamlit dashboard, GUI tests.
- **Phase 10** – documentation, report, presentation, viva preparation.

## Known issues and limitations
- **Labels ≈ moving vs stationary**: speed-only baseline 0.843 > model 0.791; moving-only performance is chance. The classifier does not demonstrably detect driving style (stated in the report, notebooks and GUI).
- One driver and two trips: only two outer folds; no driver-independent evaluation.
- Field data: unlabelled; only the first ~1–3 min of each recording is genuine (stale values afterwards); 13 malformed cells in 5 files; `Day-2R`/`Day-6R` lack a gyroscope; `Day-4E1`, `Driver-2`, `Day-3R` are too short.
- Field accel/gyro alignment assumes both counters start together (supported in 4 of 7 recordings by cross-correlation; inconclusive in 3).
- UAH-DriveSet could not be downloaded (server reset connections); documented as future work.
- `reports/implementation_plan.md` is the Phase 0 plan (three-class proposal), kept for the record; it is superseded by the feasibility report §13 and `reports/methodology.md`.

## Action needed from the team
- **GitHub write access.** Pushes to `akshatkawaria/SmartDrive_AI` fail with HTTP 403 because the connected GitHub account has read-only permission. Reconnect GitHub with write access at https://claude.ai/connect-github and make sure the Claude GitHub App is installed on the repository; then the local commits can be pushed.
- Replace "Student 1 / Student 2" with your names in `reports/final_report.md`, the slides (`scripts/build_presentation.py`, then rebuild) and `README.md`.
