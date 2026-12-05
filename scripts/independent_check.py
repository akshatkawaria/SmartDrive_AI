"""Independent check of the v2 headline results, written separately from src/experiment.py and src/analysis_v2.py.

1. Recomputes the held-out metrics from the saved predictions (reports/v2/selected_predictions.parquet) with plain
   scikit-learn and compares them with reports/v2/analysis_results.json.
2. Re-runs a leave-one-driver-out SVM from scratch with the final hyperparameters (C=10, gamma='scale') and asserts
   that no trip appears on both sides of a split. Hyperparameters were tuned on all drivers, so this is a consistency
   check, slightly optimistic, not a replacement for the nested estimate.
3. Trip-label permutation test: whole-trip labels are shuffled across trips (window structure kept) and the same
   leave-one-driver-out run is repeated 20 times; the real score should exceed the null distribution.
4. Confirms that the deployed bundle has no speed/GPS feature.

Needs the licensed UAH-DriveSet copy. Writes reports/v2/independent_check.json.
Usage: python scripts/independent_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, uah_pipeline  # noqa: E402

V2 = ROOT / "reports" / "v2"
N_PERM = 20


def _svm():
    return make_pipeline(StandardScaler(), CalibratedClassifierCV(
        SVC(C=10, gamma="scale", class_weight="balanced", random_state=42), method="sigmoid"))


def _lodo(X, y, drivers, trips):
    prob = np.zeros(len(y))
    for d in sorted(set(drivers)):
        te = drivers == d
        assert not set(trips[te]) & set(trips[~te]), "a trip is on both sides of a split"
        prob[te] = _svm().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return prob


def main() -> None:
    out: dict = {}
    reported = json.loads((V2 / "analysis_results.json").read_text())["test_pooled"]

    s = pd.read_parquet(V2 / "selected_predictions.parquet")
    y, pred, prob = s.label.to_numpy(), s.pred.to_numpy(), s.proba.to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    recomputed = {"macro_f1": f1_score(y, pred, average="macro"), "balanced_accuracy": balanced_accuracy_score(y, pred),
                  "roc_auc": roc_auc_score(y, prob), "recall_aggressive": recall_score(y, pred),
                  "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["recomputed_from_saved_predictions"] = {k: v if isinstance(v, int) else round(float(v), 4)
                                                 for k, v in recomputed.items()}
    out["matches_reported"] = all(abs(recomputed[k] - reported[k]) < 1e-9 for k in recomputed)
    trip = s.groupby("trip_id").agg(y=("label", "first"), p=("proba", "mean"))
    out["trips_correct"] = f"{int(((trip.p >= 0.5).astype(int) == trip.y).sum())}/{len(trip)}"

    X, meta = uah_pipeline.window_dataset(60.0)
    X = np.asarray(X, dtype=float)
    ylab, drivers, trips = meta.label.to_numpy(), meta.driver.to_numpy(), meta.trip_id.to_numpy()
    p = _lodo(X, ylab, drivers, trips)
    out["from_scratch_lodo_fixed_hyperparameters"] = {
        "macro_f1": round(f1_score(ylab, (p >= 0.5).astype(int), average="macro"), 4),
        "roc_auc": round(roc_auc_score(ylab, p), 4),
        "note": "hyperparameters from the final model (tuned on all drivers): consistency check, slightly optimistic"}

    trip_labels = meta.groupby("trip_id").label.first()
    null = []
    for seed in range(N_PERM):
        perm = pd.Series(np.random.default_rng(seed).permutation(trip_labels.to_numpy()), index=trip_labels.index)
        ys = meta.trip_id.map(perm).to_numpy()
        pn = _lodo(X, ys, drivers, trips)
        null.append((f1_score(ys, (pn >= 0.5).astype(int), average="macro"), roc_auc_score(ys, pn)))
    null = np.array(null)
    out["trip_label_permutation_null"] = {
        "n_permutations": N_PERM,
        "macro_f1_mean": round(float(null[:, 0].mean()), 4), "macro_f1_max": round(float(null[:, 0].max()), 4),
        "roc_auc_mean": round(float(null[:, 1].mean()), 4), "roc_auc_max": round(float(null[:, 1].max()), 4),
        "real_exceeds_all": bool(recomputed["macro_f1"] > null[:, 0].max() and recomputed["roc_auc"] > null[:, 1].max()),
        "p_value_bound": round(1 / (N_PERM + 1), 4)}

    bundle = joblib.load(config.MODEL_BUNDLE_PATH)
    out["bundle_speed_or_gps_features"] = [f for f in bundle["feature_names"]
                                           if "speed" in f.lower() or "gps" in f.lower()]
    (V2 / "independent_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
