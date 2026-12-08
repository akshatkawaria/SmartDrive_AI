# Zenodo Driving Events: separate 7-class event experiment

Produced by `python -m src.event_experiment` and `python -m src.figures_events`. This experiment is separate from the deployed
SmartDrive model (`models/smartdrive_model.joblib` is not read or changed). See `reports/methodology.md` §16 and
`reports/dataset_documentation.md` §5.

**Data attribution.** Derived from Escottá, Á. T. & Beccaro, W. (2022). *Driving Events Dataset: a smartphone inertial
measurement unit for driving events* (v1). Zenodo. https://doi.org/10.5281/zenodo.6570972. Licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). **Changes:** streams low-pass filtered at 2 Hz, resampled to 25 Hz and
summarised into per-event features over each annotated interval; event names normalised (labels unchanged). The raw
files are not in this repository: `python scripts/download_dataset.py --dataset zenodo_events`.

| File | Content |
|---|---|
| `results.json` | everything: dataset checks (MD5, timing, axes, timesync), label plausibility, nested leave-one-trip-out results, baselines, ablation, permutation test, Ferreira compatibility |
| `model_results.csv` | outer macro-F1 per algorithm (each tuned in the inner loop) and the majority baseline |
| `loto_predictions.csv` | held-out prediction for each of the 169 events |
| `zenodo_event_features.csv` | the 28 features (+ duration) per event (CC BY 4.0, derived) |
| `label_plausibility.csv` | physical consistency of each class's annotations |
| `compatibility_smd.csv` | per-class standardised mean differences, Zenodo vs Ferreira (aggregates only) |
| `ferreira_transfer_predictions.csv` | Zenodo-trained predictions for Ferreira's 69 events (event ids and labels only; no sensor data) |
| `figures/` | confusion matrix, validity checks, class × trip counts, timesync check, compatibility |
