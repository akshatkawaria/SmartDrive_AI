# SmartDrive AI — Implementation Plan (v0, awaiting approval)

> **Historical document (Phase 0).** This plan predates the dataset decision. The project was implemented as a **binary Normal/Aggressive** classifier on the Nazirkar (2021) dataset; see `reports/dataset_feasibility_report.md` §13 and `reports/methodology.md`. The three-class and 'split concatenated sessions' items below were superseded.

Read `reports/dataset_feasibility_report.md` first. **The Mendeley dataset ships no behaviour labels.** This plan is written so that everything except the label source is fixed. The *labelled training dataset* (§6, "Label source") is the one decision left open.

## 1. Understanding of SmartDrive AI
SmartDrive AI is a Python pipeline and a Streamlit dashboard. It takes a smartphone accelerometer + gyroscope recording of a car trip and:

1. cleans and synchronises the two streams;
2. cuts them into fixed time windows;
3. computes interpretable motion features;
4. classifies each window's driving behaviour with a model trained on genuinely labelled data, selected from five algorithms under group-aware evaluation;
5. aggregates the window predictions into a trip summary and an *experimental* risk index, with no double-counting of overlapping windows.

It is an academic prototype. It does not predict accidents and does not produce official safety scores.

## 2. Final proposed ML architecture
```
raw CSVs ─► data_loader (schema detection: 2020 / 2021 / user CSV formats)
        ─► preprocessing: drop exact-repeat rows, drop embedded headers, split concatenated
           sessions, build a monotonic time base from the ms counter, flag gaps > G
        ─► synchronisation: resample both sensors onto a common uniform grid
           (linear interpolation only inside gaps ≤ G; larger gaps become segment breaks)
        ─► signal_processing: zero-phase Butterworth low-pass (cutoff chosen from PSD),
           gravity estimate (low-pass) → dynamic acceleration, |a|, |ω|, jerk
        ─► windowing: W ∈ {2,3,5,10} s, 50 % overlap, never across a gap;
           metadata (recording, group, t_start, t_end, n, label, label_provenance)
        ─► feature_extraction: per axis + magnitudes: mean, median, std, var, min, max,
           range, RMS, IQR, skew, kurtosis, SMA, energy, jerk stats (single shared module)
        ─► sklearn Pipeline[ (StandardScaler) → (selector) → classifier ]
           models: LogReg, KNN, SVM(RBF), RandomForest, XGBoost; class_weight / sample weights
        ─► evaluation: StratifiedGroupKFold (or leave-one-group-out) for tuning on the
           development groups; held-out test groups touched once
        ─► model bundle (joblib): pipeline + feature list + label encoder + all configs + metrics
        ─► predict.py ◄── used identically by the CLI, the tests and the Streamlit app
```
Design rules: one feature definition (`feature_extraction.py`) imported by training and GUI; all learned transforms live inside the sklearn Pipeline, so they are fitted only on training folds; the risk index is computed on **time coverage** (each second is counted once, taking the majority or max-risk label over the windows covering it).

The Driver-session recordings run at ~30 Hz effective and the Daywise ones at 100 Hz in bursts, so the common grid will probably be **25 Hz** (not 50 Hz), which avoids inventing samples. This will be decided from the PSD in Phase 2.

## 3. Folder structure
```
SmartDrive_AI/
├── data/{raw,processed,features}/         (git-ignored; raw re-creatable by script)
├── scripts/download_dataset.py, build_inventory.py
├── notebooks/01_data_understanding … 07_model_evaluation.ipynb
├── src/__init__.py, config.py, data_loader.py, preprocessing.py, signal_processing.py,
│       windowing.py, feature_extraction.py, train.py, evaluate.py, predict.py, risk.py
├── models/                                (bundle + model_card.json)
├── app/dashboard.py, components.py, visualizations.py, pages/
├── tests/                                 (pytest; small real-data fixtures)
├── reports/figures/, dataset_feasibility_report.md, dataset_documentation.md,
│          methodology.md, model_results.csv, final_report.md
├── presentation/  (slides outline, pitch scripts, viva Q&A)
├── PROJECT_STATUS.md, README.md, requirements.txt, .gitignore, LICENSE
```
`risk.py` is added to the requested structure so that the risk index is tested separately from inference. `presentation/` holds the non-report deliverables.

## 4. Phase roadmap
| Phase | Content | Exit criterion |
|---|---|---|
| 0 ✅ | Download, checksum, inventory, paper review, feasibility | this report + team decision on labels |
| 1 | Verify the chosen labelled dataset the same way; `01_data_understanding.ipynb`; `dataset_documentation.md` | label granularity and groups documented |
| 2 | `data_loader.py`, `preprocessing.py`; de-dup, header/session repair, time base, gaps, sync; gyro-unit check; `02_data_cleaning.ipynb` | processed parquet files + tests pass |
| 3 | EDA (20 required analyses) `03_eda.ipynb` | each plot titled, with units and interpretation |
| 4 | `signal_processing.py`, `windowing.py`; filter cutoff from PSD; `04_signal_processing.ipynb` | window table with provenance |
| 5 | `feature_extraction.py`, feature documentation table, correlation + selection experiments | feature matrix for each W |
| 6 | `train.py`: 5 models × 4 window sizes, group-aware CV, tuning | CV results logged |
| 7 | `evaluate.py`: held-out test, all metrics, ROC, confusion matrices, risky/aggressive recall | `model_results.csv`, figures |
| 8 | Explainability (impurity, permutation, SHAP for tree models); model selection; serialisation | bundle loads, predictions reproducible |
| 9 | `predict.py`, `risk.py`; inference on the unlabelled Mendeley trips | CLI output == GUI output |
| 10 | Streamlit app, 8 pages | manual walkthrough + screenshots |
| 11 | Test suite incl. edge cases; README | `pytest` green |
| 12 | Report (25 chapters), slides, pitches, ≥30 viva Q&A | all deliverables in repo |

## 5. Work division
* **Student 1 (Data science / ML):** Phases 1–8. Owns `src/` up to `evaluate.py`, notebooks 01–07, methodology and results chapters.
* **Student 2 (Application / integration):** repo and CI hygiene, `predict.py`, `risk.py`, the whole `app/`, input validation, the test suite, README, GUI and architecture chapters, screenshots.
* **Shared:** literature review, research gap, limitations, slides, viva preparation. Each student presents the other's half in a mock viva.

## 6. Open decision — label source
| Option | Supervised metrics? | Matches 3 classes? | Effort / risk |
|---|---|---|---|
| A. Ask the Mendeley authors for labels | yes, if they reply | yes | outside our control; do it in parallel |
| **B. Labelled public dataset for training + Mendeley as unlabelled field data (recommended)** | yes | classes follow that dataset's labels | needs verification of access/licence/sensors |
| C. Mendeley only, unsupervised regimes + heuristic event detector | no | no | academically weak on the evaluation requirement |

## 7. Software
Python 3.11–3.13; pandas, numpy, scipy, matplotlib, seaborn, plotly, scikit-learn, xgboost, shap, streamlit, joblib, pyarrow, jupyter, pytest. Versions will be pinned in `requirements.txt` in Phase 2, after installing and testing them here. System: `curl`, `unar` (or `p7zip-full`) for the dataset script.

## 8. Risks and mitigations
| Risk | Mitigation |
|---|---|
| No labels in the primary dataset | Option B/A; never fabricate |
| Few independent groups → noisy estimates | Leave-one-group-out, report mean ± std across folds, state the limitation |
| Overlapping-window leakage | Split by recording/group before windowing; assert disjoint groups in tests |
| Duplicate/frozen samples inflate data | De-dup before resampling; never interpolate across frozen gaps |
| Unit mismatch (gyro rad/s vs °/s) | Empirical check; one canonical unit in `config.py`; GUI asks for the unit of uploads |
| Phone orientation differs between recordings | Magnitude features + gravity-aligned projection; keep axis features and report their effect |
| Domain shift between training dataset and Mendeley trips | Present Mendeley predictions as an unvalidated demonstration; compare feature distributions |
| Train/GUI feature drift | Single module, feature-order assertion stored in the bundle, a consistency test |
