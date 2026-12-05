"""LEGACY pipeline v1 (Nazirkar 2021): training with group-aware, leakage-free evaluation.

Not deployed. Kept, unchanged in method, to reproduce the root-cause audit that showed its
labels encode moving vs stationary (reports/legacy_nazirkar/). The deployed pipeline v2 is
``src.experiment`` + ``src.analysis_v2`` on UAH-DriveSet.


Experimental protocol (details in reports/methodology.md):

* **Data**: Nazirkar (2021) labelled trips, windowed *inside* labelled segments.
* **Outer loop (test)**: leave-one-trip-out. 2 folds: train on one trip, test on the other.
  Both trips contain both classes. The test trip is never seen during fitting, scaling,
  feature processing or hyperparameter search.
* **Inner loop (validation)**: ``StratifiedGroupKFold`` over the *labelled segments* of the
  training trip. Overlapping windows from one segment never fall in both the inner-train
  and the validation part. ``GridSearchCV`` optimises macro-F1.
* **Selection**: the deployed configuration (window size, feature set, algorithm) is chosen
  on **validation** macro-F1 (mean of the inner-CV best scores over the two outer folds),
  never on test scores. Orientation-invariant features are preferred for deployment
  because uploaded trips come from phones mounted in unknown orientations.
* **Final model**: the selected configuration is refit on both trips, with
  hyperparameters re-tuned by segment-grouped CV over all segments, and serialised.

Run:  python -m src.train
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import __version__, config
from . import data_loader, feature_extraction, preprocessing, signal_processing, windowing

MODEL_ORDER = ["LogisticRegression", "KNN", "SVM", "RandomForest", "XGBoost"]


# =========================================================================== data
_DEFAULT = object()


@lru_cache(maxsize=8)
def labelled_signals(lowpass_cutoff_hz=_DEFAULT) -> pd.DataFrame:
    """Processed (cleaned, 10 Hz, filtered, derived) labelled signals.
    ``lowpass_cutoff_hz`` defaults to ``config.LOWPASS_CUTOFF_HZ``; None disables filtering."""
    cutoff = config.LOWPASS_CUTOFF_HZ if lowpass_cutoff_hz is _DEFAULT else lowpass_cutoff_hz
    raw = data_loader.load_nazirkar()
    proc, _ = preprocessing.prepare_labelled(raw)
    # filtering runs over each gap-free stretch of a trip (the physical signal is continuous
    # across label boundaries); windows are later cut inside label segments only
    proc["segment"] = proc["recording_id"] + "_" + proc["segment"].astype(str)
    return signal_processing.process_frame(proc, accel_includes_gravity=False, lowpass_cutoff_hz=cutoff)


def build_dataset(window_s: float, feature_set: str = "all",
                  lowpass_cutoff_hz=_DEFAULT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(X, meta) for one window size. ``meta`` holds groups, labels, times and the mean GPS
    speed per window. Speed is used only for the confound analysis, never as a feature."""
    sig = labelled_signals(lowpass_cutoff_hz)
    win = windowing.make_windows(sig, windowing.WindowConfig(window_s),
                                 ["recording_id", "segment", "segment_uid"])
    X = feature_extraction.extract_features(sig, win, feature_set)
    idx = win["row_start"].to_numpy()[:, None] + np.arange(int(win["n_samples"].iloc[0]))[None, :]
    meta = win.copy()
    meta["mean_speed"] = sig["speed"].to_numpy(float)[idx].mean(axis=1)
    return X.reset_index(drop=True), meta.reset_index(drop=True)


# =========================================================================== models
def make_models(random_state: int = config.RANDOM_STATE) -> dict[str, tuple[Pipeline, dict]]:
    """name -> (pipeline, parameter grid). Scaling only where the algorithm needs it."""
    return {
        "LogisticRegression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]}),
        "KNN": (
            Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [5, 11, 21, 41], "clf__weights": ["uniform", "distance"]}),
        "SVM": (
            # Platt-calibrated RBF SVM: probabilities come from a sigmoid fitted on internal
            # cross-validated decision values of the *training* data only.
            Pipeline([("scale", StandardScaler()),
                      ("clf", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"),
                                                     method="sigmoid", ensemble=False))]),
            {"clf__estimator__C": [0.1, 1.0, 10.0], "clf__estimator__gamma": ["scale", 0.01, 0.1]}),
        "RandomForest": (
            Pipeline([("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                     random_state=random_state, n_jobs=1))]),
            {"clf__max_depth": [None, 4, 8], "clf__min_samples_leaf": [1, 5, 20]}),
        "XGBoost": (
            Pipeline([("clf", XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                            eval_metric="logloss", random_state=random_state,
                                            n_jobs=1, verbosity=0))]),
            {"clf__max_depth": [2, 4], "clf__learning_rate": [0.03, 0.1],
             "clf__min_child_weight": [1, 5]}),
    }


def _with_class_balance(pipe: Pipeline, y: np.ndarray) -> Pipeline:
    """XGBoost has no class_weight; weight the positive class by n_neg / n_pos of the
    *training* labels only."""
    if isinstance(pipe.named_steps["clf"], XGBClassifier):
        pos = max(int((y == 1).sum()), 1)
        pipe.set_params(clf__scale_pos_weight=float((y == 0).sum()) / pos)
    return pipe


def inner_cv(groups: np.ndarray, y: np.ndarray, max_splits: int = 4) -> StratifiedGroupKFold:
    n_groups = len(np.unique(groups))
    return StratifiedGroupKFold(n_splits=min(max_splits, n_groups), shuffle=True,
                                random_state=config.RANDOM_STATE)


def tune(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, max_splits: int = 4) -> GridSearchCV:
    pipe, grid = make_models()[name]
    pipe = _with_class_balance(clone(pipe), y)
    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=inner_cv(groups, y, max_splits),
                          n_jobs=-1, refit=True, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        search.fit(X, y, groups=groups)
    return search


# =========================================================================== experiments
def run_experiments(window_sizes=config.WINDOW_SIZES_S, feature_sets=config.FEATURE_SETS,
                    models=MODEL_ORDER, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested leave-one-trip-out experiments.

    Returns (fold_results, predictions): one row per (window, feature set, model, test
    trip), and one row per test window with its predicted probability.
    """
    rows, preds = [], []
    for w in window_sizes:
        for fs_name in feature_sets:
            X, meta = build_dataset(w, fs_name)
            y = meta["label"].to_numpy()
            for test_trip in meta["recording_id"].unique():
                tr, te = meta["recording_id"] != test_trip, meta["recording_id"] == test_trip
                for name in models:
                    t0 = time.time()
                    search = tune(name, X[tr], y[tr], meta.loc[tr, "segment_uid"].to_numpy())
                    proba = search.predict_proba(X[te])[:, 1]
                    pred = (proba >= 0.5).astype(int)
                    rows.append(dict(window_s=w, feature_set=fs_name, model=name, test_trip=test_trip,
                                     n_train=int(tr.sum()), n_test=int(te.sum()),
                                     val_macro_f1=search.best_score_,
                                     train_macro_f1=float(_macro_f1(y[tr], search.predict(X[tr]))),
                                     best_params=json.dumps(search.best_params_),
                                     fit_seconds=round(time.time() - t0, 1)))
                    preds.append(pd.DataFrame(dict(
                        window_s=w, feature_set=fs_name, model=name, test_trip=test_trip,
                        window_id=meta.loc[te, "window_id"].to_numpy(),
                        segment_uid=meta.loc[te, "segment_uid"].to_numpy(),
                        t_start=meta.loc[te, "t_start"].to_numpy(),
                        mean_speed=meta.loc[te, "mean_speed"].to_numpy(),
                        y_true=y[te], y_pred=pred, prob_aggressive=proba)))
                    if verbose:
                        print(f"w={w:>2}s {fs_name:22s} {name:18s} test={test_trip} "
                              f"val_F1={search.best_score_:.3f} ({time.time() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def _macro_f1(y_true, y_pred) -> float:
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def select_configuration(fold_results: pd.DataFrame, preferred_feature_set: str = "orientation_invariant") -> dict:
    """Pick (window, feature set, model) by mean validation macro-F1 over outer folds,
    within the preferred feature set. Test scores are not used."""
    agg = (fold_results.groupby(["window_s", "feature_set", "model"], as_index=False)["val_macro_f1"].mean())
    cand = agg[agg["feature_set"] == preferred_feature_set]
    best = cand.sort_values(["val_macro_f1", "window_s"], ascending=[False, False]).iloc[0]
    best_all = agg.sort_values("val_macro_f1", ascending=False).iloc[0]
    return dict(window_s=float(best["window_s"]), feature_set=best["feature_set"], model=best["model"],
                val_macro_f1=float(best["val_macro_f1"]),
                best_overall=dict(window_s=float(best_all["window_s"]), feature_set=best_all["feature_set"],
                                  model=best_all["model"], val_macro_f1=float(best_all["val_macro_f1"])))


def fit_final_model(selection: dict) -> tuple[Pipeline, dict, pd.DataFrame, pd.DataFrame]:
    """Refit the selected configuration on both trips (segment-grouped CV over all 17
    segments for hyperparameters)."""
    X, meta = build_dataset(selection["window_s"], selection["feature_set"])
    y = meta["label"].to_numpy()
    search = tune(selection["model"], X, y, meta["segment_uid"].to_numpy(), max_splits=5)
    return search.best_estimator_, dict(best_params=search.best_params_, cv_macro_f1=search.best_score_), X, meta


def save_bundle(model: Pipeline, selection: dict, final_info: dict, metrics: dict,
                path=config.LEGACY_MODEL_BUNDLE_PATH) -> dict:
    """Serialise the full inference contract: pipeline + feature order + configs + metrics."""
    wcfg = windowing.WindowConfig(selection["window_s"])
    bundle = dict(
        model=model,
        model_version=__version__,
        algorithm=selection["model"],
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        feature_set=selection["feature_set"],
        feature_names=feature_extraction.feature_names(selection["feature_set"]),
        class_names=config.CLASS_NAMES,
        window_config=wcfg.as_dict(),
        preprocessing_config=dict(target_hz=config.TARGET_HZ, max_interp_gap_s=config.MAX_INTERP_GAP_S,
                                  min_segment_s=config.MIN_SEGMENT_S,
                                  gravity_cutoff_hz=config.GRAVITY_CUTOFF_HZ,
                                  lowpass_cutoff_hz=config.LOWPASS_CUTOFF_HZ,
                                  filter_order=config.FILTER_ORDER,
                                  accel_input="linear acceleration (gravity removed) in m/s^2",
                                  gyro_input="rad/s"),
        training_config=dict(selection=selection, final_hyperparameters=final_info["best_params"],
                             final_cv_macro_f1=final_info["cv_macro_f1"],
                             protocol="nested leave-one-trip-out (outer) x StratifiedGroupKFold by segment (inner)",
                             random_state=config.RANDOM_STATE),
        dataset=config.LABELLED_DATASET,
        metrics=metrics,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    card = {k: v for k, v in bundle.items() if k != "model"}
    config.LEGACY_MODEL_CARD_PATH.write_text(json.dumps(card, indent=2, default=str))
    return bundle


def main() -> None:
    from . import evaluate
    config.LEGACY_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    folds, preds = run_experiments()
    folds.to_csv(config.LEGACY_REPORTS_DIR / "model_results_by_fold.csv", index=False)
    preds.to_parquet(config.LEGACY_REPORTS_DIR / "test_predictions.parquet", index=False)
    selection = select_configuration(folds)
    print("Selected:", selection)
    model, final_info, X, meta = fit_final_model(selection)
    summary = evaluate.summarise(folds, preds)
    summary.to_csv(config.LEGACY_REPORTS_DIR / "model_results.csv", index=False)
    sel_row = summary[(summary.window_s == selection["window_s"]) & (summary.feature_set == selection["feature_set"])
                      & (summary.model == selection["model"])].iloc[0].to_dict()
    save_bundle(model, selection, final_info, metrics=dict(
        validation_macro_f1=selection["val_macro_f1"],
        test_leave_one_trip_out={k: sel_row[k] for k in sel_row if k.startswith("test_")},
        note="Test metrics are pooled over the two leave-one-trip-out folds."))
    print(f"Saved bundle to {config.LEGACY_MODEL_BUNDLE_PATH} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
