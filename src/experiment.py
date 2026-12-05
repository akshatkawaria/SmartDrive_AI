"""Pipeline v2 experiments on UAH-DriveSet: nested leave-one-DRIVER-out evaluation.

Protocol (justification in reports/methodology.md):

* **Outer loop (test)**: leave-one-driver-out (6 folds). The test driver's trips, car and
  phone mounting are never seen during fitting, scaling, tuning or model selection. Because
  every window of a trip goes to the same side, overlapping windows cannot leak.
* **Inner loop (validation)**: leave-one-driver-out over the 5 training drivers
  (``GroupKFold``); ``GridSearchCV`` maximises macro-F1.
* **Class imbalance**: class weights (or ``scale_pos_weight``) computed from the training
  labels of each fit only.
* **Selection**: window length and algorithm are chosen on mean *validation* macro-F1 over
  the outer folds. Test scores are never used to choose anything.
* **Features**: the 17 orientation-invariant motion features of ``src.motion``. GPS speed is
  never a feature; it is used only for baselines and confound analyses.

Run: python -m src.experiment   (results in reports/v2/)
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import config, motion, uah_pipeline
from .evaluate import compute_metrics

OUT_DIR = config.V2_REPORTS_DIR
WINDOWS_S = [10.0, 20.0, 30.0, 60.0]
MODEL_ORDER = ["LogisticRegression", "KNN", "SVM", "RandomForest", "GradientBoosting", "XGBoost"]
MAIN_FEATURES = "fusion"


def make_models(rs: int = config.RANDOM_STATE) -> dict[str, tuple[Pipeline, dict]]:
    return {
        "LogisticRegression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]}),
        "KNN": (
            Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [11, 31, 61], "clf__weights": ["uniform", "distance"]}),
        "SVM": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"),
                                                     method="sigmoid", ensemble=False))]),
            {"clf__estimator__C": [0.1, 1.0, 10.0], "clf__estimator__gamma": ["scale", 0.01]}),
        "RandomForest": (
            Pipeline([("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                     random_state=rs, n_jobs=1))]),
            {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [5, 20]}),
        "GradientBoosting": (
            Pipeline([("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=rs,
                                                             max_iter=200))]),
            {"clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 4], "clf__min_samples_leaf": [20, 50]}),
        "XGBoost": (
            Pipeline([("clf", XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                            eval_metric="logloss", random_state=rs, n_jobs=1, verbosity=0))]),
            {"clf__max_depth": [2, 4], "clf__learning_rate": [0.03, 0.1], "clf__min_child_weight": [1, 10]}),
    }


def _balance(pipe: Pipeline, y: np.ndarray) -> Pipeline:
    if isinstance(pipe.named_steps["clf"], XGBClassifier):
        pipe.set_params(clf__scale_pos_weight=float((y == 0).sum()) / max(int((y == 1).sum()), 1))
    return pipe


def tune(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> GridSearchCV:
    pipe, grid = make_models()[name]
    pipe = _balance(clone(pipe), y)
    cv = GroupKFold(n_splits=len(np.unique(groups)))
    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y, groups=groups)
    return search


def dataset(window_s: float, features: str = MAIN_FEATURES):
    X, meta = uah_pipeline.window_dataset(float(window_s))
    return X[motion.FEATURE_GROUPS[features]], meta


def nested_lodo(window_s: float, model: str, features: str = MAIN_FEATURES):
    """Outer leave-one-driver-out. Returns (fold rows, out-of-fold predictions)."""
    X, meta = dataset(window_s, features)
    y = meta["label"].to_numpy(int)
    drivers = meta["driver"].to_numpy()
    folds, preds = [], []
    for d in sorted(np.unique(drivers)):
        tr, te = drivers != d, drivers == d
        search = tune(model, X[tr], y[tr], drivers[tr])
        p = search.predict_proba(X[te])[:, 1]
        folds.append(dict(window_s=window_s, model=model, features=features, test_driver=d,
                          val_macro_f1=search.best_score_, best_params=json.dumps(search.best_params_),
                          **{f"test_{k}": v for k, v in compute_metrics(y[te], (p >= 0.5).astype(int), p).items()}))
        preds.append(meta.loc[te, ["window_id", "trip_id", "driver", "road", "behaviour", "label",
                                   "t_start", "t_end", "mean_speed", "min_speed"]].assign(
            proba=p, pred=(p >= 0.5).astype(int), window_s=window_s, model=model, features=features))
    return pd.DataFrame(folds), pd.concat(preds, ignore_index=True)


def pooled(preds: pd.DataFrame) -> dict:
    return compute_metrics(preds["label"], preds["pred"], preds["proba"])


def run_grid(windows=WINDOWS_S, models=MODEL_ORDER, features: str = MAIN_FEATURES, verbose=True):
    all_f, all_p = [], []
    for w in windows:
        for m in models:
            t0 = time.time()
            f, p = nested_lodo(w, m, features)
            all_f.append(f)
            all_p.append(p)
            if verbose:
                pm = pooled(p)
                print(f"{w:>4.0f}s {m:<18} val={f.val_macro_f1.mean():.3f}  test macroF1={pm['macro_f1']:.3f} "
                      f"AUC={pm['roc_auc']:.3f} recallA={pm['recall_aggressive']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return pd.concat(all_f, ignore_index=True), pd.concat(all_p, ignore_index=True)


def summarise(folds: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (w, m, fs), g in preds.groupby(["window_s", "model", "features"], sort=False):
        f = folds[(folds.window_s == w) & (folds.model == m) & (folds.features == fs)]
        pm = pooled(g)
        per = f["test_macro_f1"]
        rows.append(dict(window_s=w, model=m, features=fs, val_macro_f1=f.val_macro_f1.mean(),
                         **{f"test_{k}": v for k, v in pm.items()},
                         test_macro_f1_driver_mean=per.mean(), test_macro_f1_driver_min=per.min(),
                         test_macro_f1_driver_max=per.max()))
    return pd.DataFrame(rows)


def select(summary: pd.DataFrame) -> dict:
    """Highest mean validation macro-F1; ties -> shorter window (finer timeline), simpler model order."""
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    s = summary.assign(_o=summary.model.map(order)).sort_values(
        ["val_macro_f1", "window_s", "_o"], ascending=[False, True, True])
    b = s.iloc[0]
    return dict(window_s=float(b.window_s), model=b.model, features=b.features, val_macro_f1=float(b.val_macro_f1))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    folds, preds = run_grid()
    folds.to_csv(OUT_DIR / "model_results_by_fold.csv", index=False)
    preds.to_parquet(OUT_DIR / "test_predictions.parquet", index=False)
    summary = summarise(folds, preds)
    summary.to_csv(OUT_DIR / "model_results.csv", index=False)
    sel = select(summary)
    (OUT_DIR / "selection.json").write_text(json.dumps(sel, indent=2))
    print("Selected (validation):", sel, f"in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
