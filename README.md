# SmartDrive AI

**Smartphone-based driving behaviour classification and experimental risk analysis from accelerometer and gyroscope data.**
AIML Engineering Laboratory project · Domain: Automobiles

SmartDrive AI takes a phone's accelerometer and gyroscope recording of a trip. It validates and cleans the data, synchronises the two sensors, filters them, cuts 10-second windows, and classifies each window as **Normal** or **Aggressive**. The trip is summarised with an **experimental, time-based risk index**. Everything is available in an 8-page Streamlit dashboard and a command-line tool, and both use the same code.

![Dashboard](reports/figures/app/4_behaviour.png)

## Key results (genuine, held-out)

| | macro-F1 | ROC-AUC |
|---|---|---|
| Selected model: Logistic Regression, 10 s windows, 36 orientation-invariant features, **leave-one-trip-out** | **0.791** | 0.856 |
| GPS-speed-only baseline (one feature) | 0.843 | 0.901 |
| Selected model on **moving** windows only | 0.485 | 0.477 |
| Same model with a (wrong) random window split | 0.879 | 0.957 |

**Read this before using the results.** The labelled dataset (one driver, two trips) labels stationary or slow stretches as Normal and moving stretches as Aggressive. The models learned *moving vs stopped*: a speed-only rule does better, and when the car is moving they are at chance level. The system is a complete, leakage-free pipeline, but its classifier is **not** a validated detector of aggressive driving style, and the risk index is **not** an accident probability. See `reports/final_report.md`, chapters 17–18 and 22.

## Datasets

| Role | Dataset | Licence |
|---|---|---|
| Training and evaluation (labelled) | Nazirkar, S. (2021). *Phone sensor data while driving a car and normal or aggressive driving behaviour classification*, v1. Mendeley Data. doi:10.17632/5stn873wft.1 | CC BY 4.0 |
| Unlabelled field data / demos | Wawage, P. (2022). *Driver Behavior Detection Using Smartphone – Dataset*, v2. Mendeley Data. doi:10.17632/9vr83n7z5j.2; Wawage & Deshpande, *Data in Brief* 41, 107992 | CC BY 4.0 |

The Wawage dataset (the one proposed in the brief) contains **no behaviour labels**, and its values freeze after the first 1–3 minutes of each recording. See `reports/dataset_feasibility_report.md` and `reports/dataset_documentation.md`. Raw data is not committed. Small derived demo trips with attribution are in `data/demo/`.

## Quick start

Python 3.11+ (tested on 3.13).

```bash
pip install -r requirements.txt
```

Run the dashboard (the trained model and demo trips are included):

```bash
streamlit run app/dashboard.py
```

Analyse a trip from the command line:

```bash
python -m src.predict data/demo/wawage_driver-1.csv --out windows.csv
```

Run the tests:

```bash
python -m pytest
```

### Reproduce everything from the raw data

Download both datasets (SHA-256 verified; needs `curl`, plus `unar` or `7z` for the RAR archives):

```bash
python scripts/download_dataset.py
```

```bash
python scripts/build_inventory.py
```

Train (40 configurations, nested group-aware CV, model selection) and evaluate (figures, baselines, explainability):

```bash
python -m src.train
```

```bash
python -m src.evaluate
```

Regenerate the demo trips, executed notebooks and slides:

```bash
python scripts/make_demo_trips.py
```

```bash
python scripts/build_notebooks.py
```

```bash
python scripts/build_presentation.py
```

## Upload format

A single CSV with `time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`:
* time in seconds; acceleration in m/s² (raw with gravity, or linear: detected automatically); angular velocity in rad/s or deg/s (selectable);
* at least 10 s of data at roughly ≥ 10 Hz;
* common aliases (`t`, `ax`, `gx`, …) and the Nazirkar trip format are accepted.

Alternatively, a pair `Accelerometer.csv` + `Gyroscope.csv` in the Wawage "Sensor Record" format (`Timestamp, Milliseconds, X, Y, Z`).

## Pipeline

```
CSV ─► validate ─► clean (duplicates, stale values) ─► 10 Hz grid + time sync ─► gravity removal
    ─► 2 Hz Butterworth (zero-phase) ─► |a|, |ω|, jerk ─► 10 s windows (50 %) ─► 36 features
    ─► StandardScaler + Logistic Regression ─► window probabilities ─► time-coverage risk index
```

The risk index is R = 100 × (time predicted aggressive) / (time analysed). Each 0.1 s sample takes the mean probability of the windows covering it, so overlapping windows are never double-counted. Bands: Low ≤ 25, Moderate ≤ 50, High ≤ 75, Very High ≤ 100. The bands are presentation choices, not validated safety thresholds.

## Repository layout

```
src/        shared library: config, data_loader, validation, preprocessing, signal_processing,
            windowing, feature_extraction, train, evaluate, risk, predict (CLI)
app/        Streamlit dashboard: dashboard.py, components.py, visualizations.py
models/     smartdrive_model.joblib (pipeline + feature order + configuration), model_card.json
notebooks/  01_data_understanding … 07_model_evaluation (executed; built by scripts/build_notebooks.py)
data/       raw/ (not committed), processed/, features/ (generated), demo/ (committed, attributed)
reports/    final_report.md, methodology.md, dataset_documentation.md, dataset_feasibility_report.md,
            model_results.csv, analysis_results.json, figures/, presentation/ (slides, pitch, viva Q&A)
scripts/    download_dataset, build_inventory, make_demo_trips, build_notebooks, build_presentation
tests/      76 pytest tests (data, preprocessing, features, model, risk, GUI, CLI == GUI)
```

## Documentation

* `reports/final_report.md`: the academic report (25 chapters)
* `reports/methodology.md`: every pipeline step, with parameters
* `reports/dataset_documentation.md`: both datasets, verified facts, licensing
* `reports/presentation/`: `SmartDrive_AI.pptx` (21 slides), `slides_outline.md`, `pitch_and_explanation.md`, `viva_questions.md` (42 Q&A)
* `PROJECT_STATUS.md`: phases, status and known issues

## Team

* Student 1: data science and ML (data verification, cleaning, EDA, signal processing, features, models, evaluation)
* Student 2: application and integration (architecture, Streamlit GUI, validation, visualisations, risk timeline, testing)

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, from the original authors cited above.
