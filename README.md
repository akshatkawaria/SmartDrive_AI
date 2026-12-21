# SmartDrive AI

**Smartphone-based driving behaviour classification, validated on unseen drivers, with an experimental risk index.**
AIML Engineering Laboratory project · Domain: Automobiles

SmartDrive AI takes a phone's accelerometer and gyroscope recording of a trip, validates and cleans it, and computes **orientation-invariant motion signals**. These are horizontal and vertical acceleration, horizontal jerk, yaw rate and total rotation. It classifies 60-second windows as **Normal** or **Aggressive** and gives a trip verdict: Aggressive if the mean window probability is ≥ 0.5. The **experimental**, time-based risk index is shown separately from that validated verdict. A website (FastAPI API plus a hand-built front end, shipped as a Docker image) and a command-line tool run the same code as training.

![Website](docs/website.png)

## Key results (pipeline v2, held-out drivers)

Trained and evaluated on UAH-DriveSet with **nested leave-one-driver-out** cross-validation. Every number below comes from a driver the model never saw during training or tuning (`reports/v2/analysis_results.json`).

| | macro-F1 | ROC-AUC | Aggressive recall |
|---|---|---|---|
| **Selected model: RBF-SVM, 60 s windows, 17 motion features** | **0.832** | 0.863 | 0.734 (precision 0.837) |
| Trip verdict (28 trips) | 0.922 (26/28 correct) | 1.000 | 9/11 |
| GPS speed only (reference, never a model input) | 0.681 | 0.698 | 0.619 |
| Learned rule: horizontal-acceleration p95 > threshold | 0.743 | 0.837 | 0.857 |
| Majority class | 0.384 | – | 0 |
| Speed-matched subsets (speed AUC 0.50; mean of 20) | 0.840 ± 0.009 | 0.889 | 0.787 |
| Moving windows only (> 20 km/h) | 0.832 | 0.862 | 0.728 |

**Limits, read before use:**
* Only 6 drivers. Per-driver macro-F1 ranges from 0.70 to 0.90; driver D1's mild "aggressive" driving is mostly missed (recall 0.41).
* Labels are trip-level, so calm stretches of aggressive trips count as aggressive.
* The model was validated on motorway and secondary roads only. It does **not** transfer to urban manoeuvres: on the Ferreira (2017) data it scores macro-F1 0.445, with 83 % of windows out of range. The app therefore flags out-of-range trips.
* It does not detect drowsiness.
* The risk index is **not** an accident probability.

Details: `reports/final_report.md`, `reports/methodology.md`.

### Why there is a v2

The first version (v1) was trained on Nazirkar (2021) and scored macro-F1 0.79 on held-out trips, but an audit showed that its labels encode *moving vs stationary*:
* 72 % of Normal time the car is standing still.
* A GPS-speed-only model scored 0.84, beating v1.
* On moving windows, v1 was at chance.

v1 is archived with its audit (`reports/legacy_nazirkar/`, `notebooks/legacy_nazirkar/`, `models/legacy_nazirkar_model.joblib`). Methodology §0 and §14 list every change and its justification.

## Datasets

| Role | Dataset | Licence |
|---|---|---|
| Training + leave-one-driver-out test | Romera, E., Bergasa, L. M., Arroyo, R. (2016). *Need data for driver behaviour analysis? Presenting the public UAH-DriveSet.* IEEE ITSC, 387–392. 6 drivers, 40 trips; Normal 17 / Aggressive 11 used, **Drowsy 12 excluded (never relabelled)** | Non-commercial research/teaching; **no redistribution**: not in this repository |
| Separate event study + cross-dataset test | Ferreira Júnior, J. et al. (2017). *Driver behavior profiling: An investigation with different smartphone sensors and machine learning.* PLoS ONE 12(4): e0174959. 69 labelled manoeuvres | No licence file: analysed locally, not redistributed |
| Unlabelled demo trips | Wawage, P. & Deshpande, Y. (2022). *Driver Behavior Detection Using Smartphone – Dataset*, v2. Mendeley Data. doi:10.17632/9vr83n7z5j.2 | CC BY 4.0 (derived demos in `data/demo/`) |
| Separate 7-class event experiment (leave-one-trip-out) | Escottá, Á. T. & Beccaro, W. (2022). *Driving Events Dataset.* Zenodo. doi:10.5281/zenodo.6570972. 1 driver, 3 trips, 169 manoeuvres; **not compatible with Ferreira** (tested), kept separate | CC BY 4.0 (raw files not committed) |
| v1 only (audited, retired) | Nazirkar, S. (2021). Mendeley Data. doi:10.17632/5stn873wft.1. A user-supplied copy was re-checked: byte-identical, same leakage | CC BY 4.0 |

The datasets are **never pooled**, because their labels mean different things. See `reports/dataset_documentation.md`.

## Quick start

Python 3.11+ (tested on 3.13).

```bash
pip install -r requirements.txt
```

Run the website with Docker, then open http://localhost:8000. The trained model, the saved reports and the Wawage demo trips are baked into the image; the UAH trip analysis needs your own licensed copy (mount it as shown in `docker-compose.yml`).

```bash
docker compose up --build
```

Or without Docker:

```bash
pip install -r requirements-web.txt
```

```bash
uvicorn web.server:app --port 8000
```

The site has four pages: the landing page (`/`), **Analyse a trip** (`/analyse`: demo trips, UAH trips, a single CSV or a Sensor Record pair; verdict, window predictions, explanations, signals, the experimental risk index and the training-range check), **Evaluation** (`/evaluation`) and **Data** (`/data`). The JSON API behind them is documented at `/api/docs`.

Analyse a trip from the command line. Input needs the raw accelerometer including gravity; linear-only data is refused with an explanation.

```bash
python -m src.predict data/demo/wawage_driver-1.csv --out windows.csv
```

Run the tests:

```bash
python -m pytest
```

### Reproduce everything from the raw data

Download the data. UAH requires accepting its licence: non-commercial use, citation, no redistribution.

```bash
python scripts/download_dataset.py --dataset uah --accept-uah-licence
```

```bash
python scripts/download_dataset.py --dataset ferreira
```

```bash
python scripts/download_dataset.py --dataset field
```

Run the 24-configuration nested leave-one-driver-out grid. Then run the baselines, validity checks, ablation, explainability, Ferreira study and final model, and draw the figures:

```bash
python -m src.experiment
```

```bash
python -m src.analysis_v2
```

```bash
python -m src.figures_v2
```

Re-derive the headline result independently: recomputed metrics, a from-scratch run, a 20-permutation label test and the no-speed-feature check.

```bash
python scripts/independent_check.py
```

Build the executed notebooks, the slides and the slide outline:

```bash
python scripts/build_notebooks.py
```

```bash
python scripts/build_presentation.py
```

```bash
python scripts/export_slides_outline.py
```


The v1 audit (`python scripts/audit_nazirkar.py`) needs the Nazirkar CSVs in `data/raw/nazirkar_2021/`.

## Upload format

A single CSV with `time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`:
* time in seconds;
* the **raw** accelerometer in m/s², including gravity;
* angular velocity in rad/s or deg/s (selectable);
* at least one full 60 s window of gap-free data at about 10 Hz or faster. Several minutes are better: trip verdicts were validated on 10–25 min trips.

Common aliases (`t`, `ax`, `gx`, …) are accepted. Alternatively, upload an `Accelerometer.csv` + `Gyroscope.csv` pair in the "Sensor Record" format (`Timestamp, Milliseconds, X, Y, Z`). The phone should be fixed in a mount.

## Pipeline

```
CSV ─► validate ─► clean (repeats, duplicates, stale values) ─► 10 Hz grid + sync
    ─► gravity: 0.05 Hz low-pass (calibrated against UAH attitude) ─► 2 Hz noise low-pass
    ─► a_h, a_v, jerk_h, yaw_rate, |ω| (orientation-invariant) ─► 60 s windows (50 %) ─► 17 features
    ─► StandardScaler + RBF-SVM (calibrated) ─► window P(aggressive) ─► trip verdict (mean ≥ 0.5)
                                                                     └► experimental risk index
```

Each window also reports how many features lie outside the training range. If more than 25 % of a trip's windows are out of range, the summary warns that the prediction is not validated for that kind of driving. The risk index is R = 100 × (time predicted aggressive) / (time analysed), with each 0.1 s sample taking the mean probability of its covering windows. Its bands (25/50/75) are presentation choices, not validated thresholds.

## Repository layout

```
src/        config, data_loader (incl. UAH → upload-format conversion), validation, preprocessing,
            signal_processing, motion (v2 signals + features), windowing, uah_pipeline, experiment
            (nested LODO grid), analysis_v2 (checks, ablation, explainability, Ferreira, final model),
            figures_v2, risk, predict (CLI); zenodo_events + event_experiment + figures_events (separate
            7-class event study); train/evaluate/feature_extraction are the v1 pipeline
web/        website: server.py (FastAPI routes), service.py (analysis and report payloads), static/ (pages, CSS, JS)
Dockerfile, docker-compose.yml, requirements-web.txt   container for the website
models/     smartdrive_model.joblib + model_card.json (v2); legacy_nazirkar_model.* (v1, archived)
notebooks/  01_data_understanding … 07_model_evaluation (v2, executed); legacy_nazirkar/ (v1)
data/       raw/ (not committed), demo/ (Wawage demos, attributed)
reports/    final_report.md, methodology.md, dataset_documentation.md, dataset_feasibility_report.md,
            v2/ (results, figures), zenodo_events/ (event experiment), legacy_nazirkar/ (v1 audit + re-check),
            figures/app/ (screenshots of the retired Streamlit dashboard),
            presentation/ (slides, outline, pitch, viva Q&A)
scripts/    download_dataset, build_notebooks, build_presentation, export_slides_outline, independent_check,
            make_demo_trips, audit_nazirkar, recheck_nazirkar, build_inventory, build_notebooks_legacy
tests/      117 pytest tests (data, preprocessing, motion signals, UAH conversion, model bundle,
            out-of-range flag, website pages and API, CLI == website, training == upload path, Zenodo events, Nazirkar re-check)
```

## Documentation

* `reports/final_report.md`: the academic report
* `reports/methodology.md`: every pipeline step, with parameters and the v1 → v2 change log
* `reports/dataset_documentation.md`: all datasets, verified facts, licensing
* `reports/presentation/`: `SmartDrive_AI.pptx` (22 slides with speaker notes), `slides_outline.md`, `pitch_and_explanation.md`, `viva_questions.md` (46 Q&A)
* `PROJECT_STATUS.md`: status, phase log and known issues

## Team

* Student 1: data science and ML
* Student 2: application and integration

## Licence

Code: MIT (see `LICENSE`). Data belongs to the original authors cited above. UAH-DriveSet and Ferreira data are not redistributed; the Wawage and Nazirkar derivatives are CC BY 4.0.
