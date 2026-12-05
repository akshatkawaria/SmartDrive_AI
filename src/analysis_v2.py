"""Validity checks, baselines, ablations, explainability and cross-dataset tests for the
selected pipeline-v2 configuration. Everything here is out-of-fold (leave-one-driver-out)
unless stated. Run after ``python -m src.experiment``:  python -m src.analysis_v2
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import __version__, config, data_loader, motion, preprocessing, uah_pipeline, windowing
from .evaluate import compute_metrics
from .experiment import MAIN_FEATURES, OUT_DIR, _balance, dataset, make_models, nested_lodo, pooled, tune

RNG = np.random.default_rng(config.RANDOM_STATE)
MOVING_MPS = 20 / 3.6       # "clearly moving": every sample of the window above 20 km/h


def _metrics(df: pd.DataFrame) -> dict:
    return compute_metrics(df["label"], df["pred"], df["proba"])


# --------------------------------------------------------------------------- baselines
def baselines(window_s: float, sel_preds: pd.DataFrame) -> dict:
    X, meta = dataset(window_s)
    y = meta.label.to_numpy(int)
    d = meta.driver.to_numpy()
    out = {}
    # majority class of the training drivers
    yp = np.zeros_like(y)
    for dr in np.unique(d):
        tr, te = d != dr, d == dr
        yp[te] = int(y[tr].mean() >= 0.5)
    out["majority_class"] = compute_metrics(y, yp, None)
    # GPS speed only (window mean speed), leave-one-driver-out
    ok = meta.mean_speed.notna().to_numpy()
    pp = np.full(len(y), np.nan)
    for dr in np.unique(d):
        tr, te = (d != dr) & ok, (d == dr) & ok
        c = LogisticRegression(class_weight="balanced").fit(meta.loc[tr, ["mean_speed"]], y[tr])
        pp[te] = c.predict_proba(meta.loc[te, ["mean_speed"]])[:, 1]
    out["gps_speed_only"] = compute_metrics(y[ok], (pp[ok] >= 0.5).astype(int), pp[ok])
    out["gps_speed_only"]["note"] = "reference only; speed is never a model input"
    # simple rule: aggressive if 95th-percentile horizontal acceleration exceeds a threshold
    # learned on the training drivers (maximising balanced accuracy)
    from sklearn.metrics import balanced_accuracy_score
    f = X["a_h__p95"].to_numpy()
    yp = np.zeros_like(y)
    thr_used = {}
    for dr in np.unique(d):
        tr, te = d != dr, d == dr
        cands = np.quantile(f[tr], np.linspace(0.05, 0.95, 91))
        best = max(cands, key=lambda t: balanced_accuracy_score(y[tr], (f[tr] > t).astype(int)))
        thr_used[dr] = float(best)
        yp[te] = (f[te] > best).astype(int)
    out["rule_a_h_p95"] = compute_metrics(y, yp, f)
    out["rule_a_h_p95"]["thresholds_m_s2"] = thr_used
    out["selected_model"] = _metrics(sel_preds)
    return out


# --------------------------------------------------------------------------- confound checks
def moving_only(sel_preds: pd.DataFrame) -> dict:
    m = sel_preds.min_speed > MOVING_MPS
    r = _metrics(sel_preds[m])
    r.update(n=int(m.sum()), share_of_windows=float(m.mean()), definition="every sample > 20 km/h (GPS)")
    return r


def speed_matched(sel_preds: pd.DataFrame, bin_kmh: float = 5.0, reps: int = 20) -> dict:
    """Subsample so both classes have the same speed distribution within each road type and
    5 km/h bin; repeated ``reps`` times. If the model only used speed, AUC here would be ~0.5."""
    df = sel_preds.dropna(subset=["mean_speed"]).copy()
    df["bin"] = (df.mean_speed * 3.6 // bin_kmh).astype(int)
    res = []
    for r in range(reps):
        rng = np.random.default_rng(config.RANDOM_STATE + r)
        parts = []
        for _, g in df.groupby(["road", "bin"]):
            n = min((g.label == 0).sum(), (g.label == 1).sum())
            if n == 0:
                continue
            for k in (0, 1):
                gg = g[g.label == k]
                parts.append(gg.iloc[rng.choice(len(gg), n, replace=False)])
        sub = pd.concat(parts)
        from sklearn.metrics import roc_auc_score
        res.append(_metrics(sub) | {"n": len(sub), "speed_auc": roc_auc_score(sub.label, sub.mean_speed)})
    keys = ["macro_f1", "roc_auc", "balanced_accuracy", "recall_aggressive", "n", "speed_auc"]
    return {k: float(np.mean([x[k] for x in res])) for k in keys} | {
        "macro_f1_sd": float(np.std([x["macro_f1"] for x in res])), "reps": reps, "bin_kmh": bin_kmh,
        "note": "speed_auc = AUC of GPS speed itself in the matched subsets (≈0.5 means speed carries no class information)"}


def per_group(sel_preds: pd.DataFrame) -> dict:
    out = {}
    for col in ("driver", "road"):
        out[col] = {k: {m: v for m, v in _metrics(g).items() if m in ("macro_f1", "roc_auc", "recall_aggressive",
                                                                     "recall_normal", "accuracy")}
                    for k, g in sel_preds.groupby(col)}
    return out


def trip_level(sel_preds: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Trip score = mean window probability; trip predicted Aggressive if ≥ 0.5."""
    t = sel_preds.groupby("trip_id").agg(driver=("driver", "first"), road=("road", "first"),
                                         label=("label", "first"), proba=("proba", "mean"),
                                         share_windows_aggressive=("pred", "mean"), n_windows=("pred", "size"))
    t["pred"] = (t.proba >= 0.5).astype(int)
    return _metrics(t), t.reset_index()


def leaky_split(window_s: float, model: str, best_params: dict) -> dict:
    """WRONG protocol on purpose: random 5-fold CV over windows (same trips on both sides)."""
    X, meta = dataset(window_s)
    y = meta.label.to_numpy(int)
    pipe = _balance(clone(make_models()[model][0]).set_params(**best_params), y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = cross_val_predict(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE),
                              method="predict_proba")[:, 1]
    return compute_metrics(y, (p >= 0.5).astype(int), p)


def ablation(window_s: float, model: str) -> tuple[dict, pd.DataFrame]:
    rows, out = [], {}
    for fs in ("acc", "rot", "fusion_no_vertical", "fusion"):
        f, p = nested_lodo(window_s, model, fs)
        pm = pooled(p)
        out[fs] = dict(n_features=len(motion.FEATURE_GROUPS[fs]), val_macro_f1=float(f.val_macro_f1.mean()),
                       **{k: pm[k] for k in ("macro_f1", "roc_auc", "balanced_accuracy", "recall_aggressive")},
                       macro_f1_per_driver=f.set_index("test_driver")["test_macro_f1"].round(3).to_dict())
        rows.append(f)
    return out, pd.concat(rows, ignore_index=True)


def error_analysis(sel_preds: pd.DataFrame, window_s: float) -> dict:
    X, meta = dataset(window_s)
    df = sel_preds.merge(X.assign(window_id=meta.window_id.values), on="window_id")
    df["outcome"] = np.select([(df.label == 1) & (df.pred == 1), (df.label == 0) & (df.pred == 0),
                               (df.label == 0) & (df.pred == 1)], ["TP", "TN", "FP"], "FN")
    cols = ["a_h__p95", "jerk_h__p95", "yaw_rate__p95abs", "a_v__std", "mean_speed"]
    med = df.groupby("outcome")[cols].median()
    med["mean_speed"] *= 3.6
    return dict(median_by_outcome=med.round(3).rename(columns={"mean_speed": "mean_speed_kmh"}).to_dict(orient="index"),
                outcome_by_road=df.groupby(["road", "outcome"]).size().unstack(fill_value=0).to_dict(orient="index"),
                outcome_by_driver=df.groupby(["driver", "outcome"]).size().unstack(fill_value=0).to_dict(orient="index"))


def drowsy_description(window_s: float, model: str) -> dict:
    """DROWSY trips are not part of the binary task. Each driver's drowsy trips are scored by the
    model trained WITHOUT that driver; we only describe the score distribution."""
    Xa, ma = uah_pipeline.window_dataset(float(window_s), include_drowsy=True)
    Xa = Xa[motion.FEATURE_GROUPS[MAIN_FEATURES]]
    out = {}
    probs = []
    for d in sorted(ma.driver.unique()):
        tr = (ma.driver != d) & ma.label.notna()
        te = (ma.driver == d) & (ma.behaviour == "DROWSY")
        s = tune(model, Xa[tr], ma.label[tr].astype(int).to_numpy(), ma.driver[tr].to_numpy())
        probs.append(pd.DataFrame({"driver": d, "proba": s.predict_proba(Xa[te])[:, 1]}))
    pr = pd.concat(probs)
    out["n_windows"] = int(len(pr))
    out["share_predicted_aggressive"] = float((pr.proba >= 0.5).mean())
    out["median_probability"] = float(pr.proba.median())
    out["per_driver_share_predicted_aggressive"] = pr.groupby("driver").proba.apply(lambda p: float((p >= .5).mean())).round(3).to_dict()
    out["note"] = "Drowsy is not Normal and not Aggressive; no metric is computed. Descriptive only."
    return out


# --------------------------------------------------------------------------- explainability
def importance(window_s: float, model: str) -> tuple[pd.DataFrame, dict]:
    """Permutation importance (macro-F1 drop) on each held-out driver, averaged."""
    X, meta = dataset(window_s)
    y = meta.label.to_numpy(int)
    d = meta.driver.to_numpy()
    rows = []
    for dr in sorted(np.unique(d)):
        tr, te = d != dr, d == dr
        s = tune(model, X[tr], y[tr], d[tr])
        r = permutation_importance(s.best_estimator_, X[te], y[te], scoring="f1_macro", n_repeats=10,
                                   random_state=config.RANDOM_STATE, n_jobs=-1)
        rows.append(pd.DataFrame({"feature": X.columns, "driver": dr, "importance": r.importances_mean}))
    imp = pd.concat(rows).groupby("feature").importance.agg(["mean", "std"]).sort_values("mean", ascending=False)
    # direction: Spearman correlation of each feature with the label (descriptive, not causal)
    direction = X.corrwith(pd.Series(y), method="spearman").round(3).to_dict()
    return imp.reset_index(), direction


def shap_values(model_pipe, X: pd.DataFrame, n: int = 400) -> pd.DataFrame:
    import shap
    sample = X.sample(min(n, len(X)), random_state=config.RANDOM_STATE)
    background = X.sample(min(100, len(X)), random_state=config.RANDOM_STATE + 1)
    f = lambda a: model_pipe.predict_proba(pd.DataFrame(a, columns=X.columns))[:, 1]
    ex = shap.Explainer(f, background, algorithm="permutation", seed=config.RANDOM_STATE)
    sv = ex(sample.to_numpy())
    return pd.DataFrame(sv.values, columns=X.columns, index=sample.index)


# --------------------------------------------------------------------------- Ferreira
def ferreira_signals():
    """Ferreira trips through the SAME upload pipeline as the app (raw accel + gyro)."""
    out = {}
    for trip in data_loader.list_ferreira_trips():
        s, ev = data_loader.load_ferreira_trip(trip)
        frame, _ = preprocessing.prepare_canonical(s)
        out[trip] = (motion.process_raw_frame(frame, accel_includes_gravity=True), ev)
    return out


def _centred_windows(sig: pd.DataFrame, centres: np.ndarray, window_s: float) -> pd.DataFrame:
    fs = config.TARGET_HZ
    n = int(round(window_s * fs))
    rows = []
    t = sig[config.TIME_COL].to_numpy()
    for c in centres:
        r0 = int(np.searchsorted(t, c - window_s / 2))
        r1 = r0 + n
        if r0 < 0 or r1 > len(sig) or sig["segment"].iloc[r0] != sig["segment"].iloc[r1 - 1]:
            rows.append(dict(row_start=-1, row_end=-1))
        else:
            rows.append(dict(row_start=r0, row_end=r1))
    return pd.DataFrame(rows)


def ferreira_cross_dataset(final_pipe, window_s: float, train_X: pd.DataFrame | None = None) -> dict:
    """Apply the UAH-trained model, unchanged, to windows centred on Ferreira's labelled events.
    Label semantics differ (single manoeuvre vs whole-trip style): reported separately and
    never pooled with UAH results."""
    rows = []
    for trip, (sig, ev) in ferreira_signals().items():
        w = _centred_windows(sig, ((ev.t_start + ev.t_end) / 2).to_numpy(), window_s)
        ok = w.row_start >= 0
        X = motion.extract_motion_features(sig, w[ok])[motion.FEATURE_GROUPS[MAIN_FEATURES]]
        e = ev[ok.to_numpy()].copy()
        e["proba"] = final_pipe.predict_proba(X)[:, 1]
        if train_X is not None:
            rng = motion.training_range(train_X[X.columns])
            e["n_features_out_of_range"] = motion.features_outside_range(X, rng).to_numpy()
        # how many OTHER events overlap the window (context contamination)
        half = window_s / 2
        mid = (e.t_start + e.t_end) / 2
        e["other_events_in_window"] = [int(((ev.t_end > m - half) & (ev.t_start < m + half)).sum() - 1) for m in mid]
        rows.append(e)
    df = pd.concat(rows, ignore_index=True)
    df["label"] = df.aggressive
    df["pred"] = (df.proba >= 0.5).astype(int)
    res = _metrics(df)
    clean = df[df.other_events_in_window == 0]
    res_clean = _metrics(clean) if clean.label.nunique() == 2 else {}
    by_type = df.groupby("event_name").proba.agg(["count", "median", lambda p: float((p >= .5).mean())])
    by_type.columns = ["n", "median_proba", "share_predicted_aggressive"]
    ood = {}
    if "n_features_out_of_range" in df:
        ood = dict(share_events_outside_training_range=float((df.n_features_out_of_range > 0).mean()),
                   median_features_out_of_range=float(df.n_features_out_of_range.median()),
                   proba_sd=float(df.proba.std()))
    return dict(all_events=res, events_without_other_events_in_window=dict(n=int(len(clean)), **res_clean),
                out_of_distribution=ood, by_event_type=by_type.round(3).to_dict(orient="index"), window_s=window_s), df


def ferreira_event_study() -> dict:
    """Within-Ferreira study: event-level features over each labelled interval, leave-one-trip-out
    logistic regression (C=1, no tuning: too few events). 69 events, 4 trips."""
    rows = []
    for trip, (sig, ev) in ferreira_signals().items():
        t = sig[config.TIME_COL].to_numpy()
        w = pd.DataFrame({"row_start": np.searchsorted(t, ev.t_start), "row_end": np.searchsorted(t, ev.t_end)})
        X = motion.extract_motion_features(sig, w)
        rows.append(pd.concat([ev.reset_index(drop=True), X], axis=1))
    df = pd.concat(rows, ignore_index=True)
    feats = [f for f in motion.FEATURE_GROUPS["fusion"] if f != "a_h__peaks_per_min"]
    y = df.aggressive.to_numpy()
    p = np.zeros(len(df))
    for trip in df.trip.unique():
        tr, te = df.trip != trip, df.trip == trip
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
        clf.fit(df.loc[tr, feats], y[tr])
        p[te] = clf.predict_proba(df.loc[te, feats])[:, 1]
    res = compute_metrics(y, (p >= 0.5).astype(int), p)
    res.update(n_events=int(len(df)), n_aggressive=int(y.sum()), n_non_aggressive=int((y == 0).sum()),
               protocol="leave-one-trip-out (4 trips), LogisticRegression(C=1, balanced), event-interval features")
    return res


def training_reference(X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Per-class 5th/25th/50th/75th/95th percentiles of each feature: an aggregate summary
    (no raw data) the app uses to show how an upload compares with the training data."""
    rows = []
    for lab, name in config.CLASS_NAMES.items():
        q = X[meta.label.to_numpy() == lab].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        for f in X.columns:
            rows.append({"class": name, "feature": f, **{f"p{int(k * 100)}": q.at[k, f] for k in q.index}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- final model
def fit_final(sel: dict):
    X, meta = dataset(sel["window_s"])
    y = meta.label.to_numpy(int)
    s = tune(sel["model"], X, y, meta.driver.to_numpy())
    return s.best_estimator_, dict(best_params=s.best_params_, cv_macro_f1=float(s.best_score_)), X, meta


def save_bundle(pipe, sel: dict, final_info: dict, metrics: dict, X: pd.DataFrame) -> dict:
    wcfg = windowing.WindowConfig(sel["window_s"])
    bundle = dict(
        model=pipe, pipeline_version=2, model_version=__version__, algorithm=sel["model"],
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        feature_set=f"motion_{sel['features']}", feature_names=motion.FEATURE_GROUPS[sel["features"]],
        class_names=config.CLASS_NAMES, window_config=wcfg.as_dict(),
        preprocessing_config=dict(target_hz=config.TARGET_HZ, max_interp_gap_s=config.MAX_INTERP_GAP_S,
                                  min_segment_s=config.MIN_SEGMENT_S, gravity_cutoff_hz=config.MOTION_GRAVITY_CUTOFF_HZ,
                                  lowpass_cutoff_hz=config.LOWPASS_CUTOFF_HZ, filter_order=config.FILTER_ORDER,
                                  accel_input="raw accelerometer incl. gravity (m/s^2) required; linear-only input is refused",
                                  gyro_input="rad/s"),
        training_config=dict(selection=sel, final_hyperparameters=final_info["best_params"],
                             final_cv_macro_f1=final_info["cv_macro_f1"],
                             protocol="nested leave-one-driver-out (outer, 6 drivers) x leave-one-driver-out GridSearchCV (inner)",
                             random_state=config.RANDOM_STATE),
        dataset=dict(name="UAH-DriveSet", citation="Romera, Bergasa & Arroyo (2016), IEEE ITSC, pp. 387-392",
                     url="http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/",
                     licence="non-commercial research/teaching; no redistribution of data",
                     classes_used="NORMAL vs AGGRESSIVE trips (DROWSY excluded)", drivers=6, trips=28),
        metrics=metrics,
        training_feature_range=motion.training_range(X[motion.FEATURE_GROUPS[sel["features"]]]),
    )
    config.MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODEL_BUNDLE_PATH)
    config.MODEL_CARD_PATH.write_text(json.dumps({k: v for k, v in bundle.items() if k != "model"}, indent=2, default=str))
    return bundle


def main() -> None:
    t0 = time.time()
    sel = json.loads((OUT_DIR / "selection.json").read_text())
    preds = pd.read_parquet(OUT_DIR / "test_predictions.parquet")
    folds = pd.read_csv(OUT_DIR / "model_results_by_fold.csv")
    sp = preds[(preds.window_s == sel["window_s"]) & (preds.model == sel["model"]) & (preds.features == sel["features"])]
    sp.to_parquet(OUT_DIR / "selected_predictions.parquet", index=False)
    res: dict = {"selection": sel}
    res["test_pooled"] = _metrics(sp)
    res["baselines"] = baselines(sel["window_s"], sp)
    res["moving_only"] = moving_only(sp)
    res["speed_matched"] = speed_matched(sp)
    res["per_group"] = per_group(sp)
    res["trip_level"], trips = trip_level(sp)
    trips.to_csv(OUT_DIR / "trip_level_predictions.csv", index=False)
    print("core analyses", f"{time.time()-t0:.0f}s", flush=True)
    sf = folds[(folds.window_s == sel["window_s"]) & (folds.model == sel["model"]) & (folds.features == sel["features"])]
    final_pipe, final_info, X, meta = fit_final(sel)
    training_reference(X, meta).to_csv(OUT_DIR / "training_feature_reference.csv", index=False)
    res["leaky_random_split"] = leaky_split(sel["window_s"], sel["model"], final_info["best_params"])
    res["ablation"], abl_folds = ablation(sel["window_s"], sel["model"])
    abl_folds.to_csv(OUT_DIR / "ablation_by_fold.csv", index=False)
    print("ablation", f"{time.time()-t0:.0f}s", flush=True)
    res["error_analysis"] = error_analysis(sp, sel["window_s"])
    res["drowsy_description"] = drowsy_description(sel["window_s"], sel["model"])
    imp, direction = importance(sel["window_s"], sel["model"])
    imp.to_csv(OUT_DIR / "permutation_importance.csv", index=False)
    res["feature_direction_spearman_with_label"] = direction
    sv = shap_values(final_pipe, X)
    sv.to_parquet(OUT_DIR / "shap_values.parquet")
    X.loc[sv.index].to_parquet(OUT_DIR / "shap_features.parquet")
    res["mean_abs_shap"] = sv.abs().mean().sort_values(ascending=False).round(4).to_dict()
    print("explainability", f"{time.time()-t0:.0f}s", flush=True)
    res["ferreira_cross_dataset"], fer = ferreira_cross_dataset(final_pipe, sel["window_s"], X)
    fer.to_csv(OUT_DIR / "ferreira_cross_dataset_events.csv", index=False)
    res["ferreira_within_dataset"] = ferreira_event_study()
    res["final_model"] = final_info
    res["per_fold_selected"] = sf[["test_driver", "val_macro_f1", "test_macro_f1", "test_roc_auc",
                                   "test_recall_aggressive", "best_params"]].to_dict(orient="records")
    (OUT_DIR / "analysis_results.json").write_text(json.dumps(res, indent=2, default=float))
    save_bundle(final_pipe, sel, final_info, metrics=dict(
        validation_macro_f1=sel["val_macro_f1"],
        test_leave_one_driver_out={k: res["test_pooled"][k] for k in ("accuracy", "balanced_accuracy", "macro_f1",
                                                                     "roc_auc", "recall_aggressive", "precision_aggressive")},
        speed_matched_macro_f1=res["speed_matched"]["macro_f1"],
        trip_level=res["trip_level"],
        note="Window-level test metrics pooled over the 6 held-out drivers."), X=X)
    print("done", f"{time.time()-t0:.0f}s")


def refresh_bundle_and_ferreira() -> None:
    """Refit the final model and recompute only the Ferreira cross-dataset entry, keeping every
    other stored result. Deterministic (random_state fixed); used after adding the training
    feature range to the bundle, so that the 25-minute SHAP step need not be repeated."""
    res = json.loads((OUT_DIR / "analysis_results.json").read_text())
    sel = res["selection"]
    final_pipe, final_info, X, meta = fit_final(sel)
    if final_info["best_params"] != res["final_model"]["best_params"]:
        raise RuntimeError("refit differs from the stored final model")
    res["ferreira_cross_dataset"], fer = ferreira_cross_dataset(final_pipe, sel["window_s"], X)
    fer.to_csv(OUT_DIR / "ferreira_cross_dataset_events.csv", index=False)
    (OUT_DIR / "analysis_results.json").write_text(json.dumps(res, indent=2, default=float))
    save_bundle(final_pipe, sel, final_info, metrics=json.loads(config.MODEL_CARD_PATH.read_text())["metrics"], X=X)
    print(json.dumps(res["ferreira_cross_dataset"]["out_of_distribution"]))


if __name__ == "__main__":
    import sys
    refresh_bundle_and_ferreira() if "--refresh-bundle" in sys.argv else main()
