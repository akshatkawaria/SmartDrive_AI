"""Separate experiment: 7-class driving-event classification (Zenodo Driving Events Dataset).

This is **not** the deployed SmartDrive model and does not touch ``models/smartdrive_model.joblib``.
The task differs from pipeline v2: one annotated manoeuvre -> its event class, vs a 60 s window ->
the trip's instructed behaviour. Results are reported separately and never pooled with UAH.

Protocol
--------
* Unit = one annotated event (its own interval only; events never overlap).
* **Outer leave-one-trip-out** (3 trips). Inside each outer fold, the algorithm and its
  hyper-parameters are chosen by an **inner leave-one-trip-out** over the two training trips
  (macro-F1). The held-out trip is used once, for testing.
* Balanced class weights computed on the training fold only. Fixed ``random_state``.
* Baselines: majority class; a trip-mixed stratified split (shows the optimism of mixing trips);
  a within-trip label-permutation test.

Cross-dataset compatibility with Ferreira et al. (2017) (same 7 classes) is tested before any
joint use, with a criterion fixed **before** looking at the results (:data:`COMPATIBILITY_RULE`).
Run: ``python -m src.event_experiment``  (writes ``reports/zenodo_events/``).
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from . import zenodo_events as ze

OUT = config.EVENTS_REPORTS_DIR
RS = config.RANDOM_STATE

COMPATIBILITY_RULE = (
    "Fixed before the analysis. Zenodo and Ferreira may be used jointly only if ALL hold: "
    "(1) a dataset classifier on the shared features cannot tell them apart well (ROC-AUC <= 0.70, leave-one-trip-out); "
    "(2) a model trained on one dataset and tested on the other reaches at least the target dataset's own "
    "leave-one-trip-out macro-F1 minus 0.05, in both directions; "
    "(3) per-class feature distributions are similar (median |standardised mean difference| <= 0.5 over classes).")


def candidates() -> dict[str, tuple[object, list[dict]]]:
    """Algorithm -> (pipeline, small a-priori grid)."""
    return {
        "LogisticRegression": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
                               [{"logisticregression__C": c} for c in (0.1, 1.0, 10.0)]),
        "SVM-RBF": (make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=RS)),
                    [{"svc__C": c} for c in (1.0, 10.0, 100.0)]),
        "RandomForest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RS, n_jobs=-1),
                         [{"max_depth": d, "min_samples_leaf": m} for d, m in itertools.product((None, 6), (1, 3))]),
        "kNN": (make_pipeline(StandardScaler(), KNeighborsClassifier()),
                [{"kneighborsclassifier__n_neighbors": k} for k in (3, 5, 9)]),
    }


# --------------------------------------------------------------------------- metrics
def metrics(y, p, labels=None) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    labels = sorted(set(y) | set(p)) if labels is None else labels
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    yb, pb = (y != 0).astype(int), (p != 0).astype(int)
    return dict(n=int(len(y)), accuracy=float(accuracy_score(y, p)), balanced_accuracy=float(balanced_accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
                per_class={ze.EVENT_CLASSES[k]: dict(precision=float(a), recall=float(b), f1=float(c), support=int(d))
                           for k, a, b, c, d in zip(labels, pr, rc, f1, sup)},
                confusion=confusion_matrix(y, p, labels=labels).tolist(), labels=[int(k) for k in labels],
                aggregated_aggressive_vs_non=dict(
                    note="7-class predictions collapsed afterwards (class 0 vs any aggressive class); no model was trained on this",
                    recall_aggressive=float((pb[yb == 1] == 1).mean()) if (yb == 1).any() else np.nan,
                    recall_non_aggressive=float((pb[yb == 0] == 0).mean()) if (yb == 0).any() else np.nan,
                    macro_f1=float(f1_score(yb, pb, average="macro", zero_division=0))))


def _fit_predict(est, params, Xtr, ytr, Xte):
    m = clone(est).set_params(**params)
    m.fit(Xtr, ytr)
    return m.predict(Xte), m


def _inner_score(est, params, X, y, groups, splitter) -> float:
    pred = np.full(len(y), -1)
    for tr, te in splitter(groups, y):
        pred[te], _ = _fit_predict(est, params, X[tr], y[tr], X[te])
    return float(f1_score(y, pred, average="macro", zero_division=0))


def logo_splits(groups, y=None):  # noqa: ARG001
    for g in pd.unique(groups):
        yield np.flatnonzero(groups != g), np.flatnonzero(groups == g)


def stratified_splits(groups, y, k: int = 5):
    kk = int(min(k, np.bincount(y).max(), max(2, np.bincount(y)[np.bincount(y) > 0].min())))
    yield from StratifiedKFold(n_splits=max(2, kk), shuffle=True, random_state=RS).split(np.zeros(len(y)), y)


def select(X, y, groups, splitter, algos=None) -> tuple[str, dict, float, list[dict]]:
    """Choose (algorithm, params) by inner cross-validation only."""
    rows = []
    for name, (est, grid) in candidates().items():
        if algos and name not in algos:
            continue
        for params in grid:
            rows.append(dict(model=name, params=params, inner_macro_f1=_inner_score(est, params, X, y, groups, splitter)))
    best = max(rows, key=lambda r: r["inner_macro_f1"])
    return best["model"], best["params"], best["inner_macro_f1"], rows


def nested(feat: pd.DataFrame, cols: list[str], outer=logo_splits, inner=logo_splits, algos=None) -> dict:
    """Nested cross-validation. Returns pooled outer metrics, per-fold results, predictions and,
    for comparison, each algorithm's outer score when only its own grid is tuned."""
    X, y, g = feat[cols].to_numpy(float), feat.target.to_numpy(int), feat.trip.to_numpy()
    pred = np.full(len(y), -1)
    per_algo = {a: np.full(len(y), -1) for a in candidates() if not algos or a in algos}
    folds = []
    for k, (tr, te) in enumerate(outer(g, y)):
        name, params, val, rows = select(X[tr], y[tr], g[tr], inner, algos)
        pred[te], _ = _fit_predict(candidates()[name][0], params, X[tr], y[tr], X[te])
        for a in per_algo:
            ra = max((r for r in rows if r["model"] == a), key=lambda r: r["inner_macro_f1"])
            per_algo[a][te], _ = _fit_predict(candidates()[a][0], ra["params"], X[tr], y[tr], X[te])
        held = ", ".join(sorted(set(g[te]))) if outer is logo_splits else f"fold {k}"
        folds.append(dict(held_out=held, n_test=int(len(te)), selected=name, params=params, inner_macro_f1=val,
                          classes_absent_from_training=[ze.EVENT_CLASSES[c] for c in ze.CLASS_ORDER if c not in set(y[tr])],
                          **{k2: v for k2, v in metrics(y[te], pred[te]).items() if k2 in ("accuracy", "balanced_accuracy", "macro_f1")}))
    return dict(pooled=metrics(y, pred, ze.CLASS_ORDER), folds=folds, predictions=pred,
                per_algorithm={a: metrics(y, p, ze.CLASS_ORDER) for a, p in per_algo.items()})


def majority_baseline(feat: pd.DataFrame) -> dict:
    y, g = feat.target.to_numpy(int), feat.trip.to_numpy()
    pred = np.empty(len(y), int)
    for tr, te in logo_splits(g):
        pred[te] = np.bincount(y[tr]).argmax()
    return metrics(y, pred, ze.CLASS_ORDER)


def permutation_test(feat: pd.DataFrame, cols: list[str], n: int = 200) -> dict:
    """Fixed model (LogisticRegression C=1), leave-one-trip-out, labels shuffled **within each trip**
    (keeps each trip's class mix, destroys the link between signal and label)."""
    est = candidates()["LogisticRegression"][0]
    X, y, g = feat[cols].to_numpy(float), feat.target.to_numpy(int), feat.trip.to_numpy()

    def score(lbl):
        p = np.empty(len(lbl), int)
        for tr, te in logo_splits(g):
            p[te], _ = _fit_predict(est, {"logisticregression__C": 1.0}, X[tr], lbl[tr], X[te])
        return float(f1_score(lbl, p, average="macro", zero_division=0))

    rng = np.random.default_rng(RS)
    real = score(y)
    null = []
    for _ in range(n):
        yp = y.copy()
        for t in np.unique(g):
            m = g == t
            yp[m] = rng.permutation(yp[m])
        null.append(score(yp))
    null = np.array(null)
    return dict(model="LogisticRegression(C=1, balanced)", real_macro_f1=real, n_permutations=n,
                null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)), null_max=float(null.max()),
                p_value=float((1 + (null >= real).sum()) / (n + 1)))


# --------------------------------------------------------------------------- compatibility
def standardised_differences(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for k in ze.CLASS_ORDER:
        A, B = a[a.target == k], b[b.target == k]
        if len(A) < 3 or len(B) < 3:
            continue
        for c in cols:
            sd = np.sqrt((A[c].var() + B[c].var()) / 2)
            rows.append(dict(target=k, class_name=ze.EVENT_CLASSES[k], feature=c, n_zenodo=len(A), n_ferreira=len(B),
                             mean_zenodo=A[c].mean(), mean_ferreira=B[c].mean(),
                             smd=(B[c].mean() - A[c].mean()) / sd if sd > 0 else 0.0, ks_p=ks_2samp(A[c], B[c]).pvalue))
    return pd.DataFrame(rows)


def domain_classifier(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> dict:
    """Can the dataset be predicted from the shared features? Leave-one-trip-out over all 7 trips;
    pooled out-of-fold probabilities -> ROC-AUC, overall and within each class."""
    both = pd.concat([a.assign(domain=0), b.assign(domain=1)], ignore_index=True)
    X, d, g = both[cols].to_numpy(float), both.domain.to_numpy(), both.trip.to_numpy()
    p = np.zeros(len(d))
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RS, n_jobs=-1)
    for tr, te in logo_splits(g):
        p[te] = clone(rf).fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    per = {}
    for k in ze.CLASS_ORDER:
        m = both.target.to_numpy() == k
        if (d[m] == 0).sum() >= 3 and (d[m] == 1).sum() >= 3:
            per[ze.EVENT_CLASSES[k]] = float(roc_auc_score(d[m], p[m]))
    return dict(roc_auc=float(roc_auc_score(d, p)), per_class_roc_auc=per,
                protocol="RandomForest(300, balanced), leave-one-trip-out over 3 Zenodo + 4 Ferreira trips")


def transfer(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> dict:
    """Select on the training dataset only (inner leave-one-trip-out), fit on all of it, test on the other."""
    X, y, g = train[cols].to_numpy(float), train.target.to_numpy(int), train.trip.to_numpy()
    name, params, val, _ = select(X, y, g, logo_splits)
    pred, _ = _fit_predict(candidates()[name][0], params, X, y, test[cols].to_numpy(float))
    rng_lo, rng_hi = train[cols].min(), train[cols].max()
    out_of_range = ((test[cols] < rng_lo) | (test[cols] > rng_hi)).any(axis=1)
    return dict(selected=name, params=params, inner_macro_f1=val, test=metrics(test.target, pred, ze.CLASS_ORDER),
                share_test_events_outside_training_range=float(out_of_range.mean()), predictions=pred)


def compatibility(zf: pd.DataFrame, ff: pd.DataFrame, zen_within_shared: dict) -> dict:
    cols = ze.FEATURE_SETS["shared"]
    smd = standardised_differences(zf, ff, cols)
    per_class = smd.groupby("class_name").smd.apply(lambda s: float(s.abs().median())).to_dict()
    dur = {ze.EVENT_CLASSES[k]: dict(median_zenodo=float(zf.loc[zf.target == k, "duration_s"].median()),
                                     median_ferreira=float(ff.loc[ff.target == k, "duration_s"].median()),
                                     ks_p=float(ks_2samp(zf.loc[zf.target == k, "duration_s"], ff.loc[ff.target == k, "duration_s"]).pvalue))
           for k in ze.CLASS_ORDER if (zf.target == k).sum() >= 3 and (ff.target == k).sum() >= 3}
    fer_within = nested(ff, cols)
    z2f, f2z = transfer(zf, ff, cols), transfer(ff, zf, cols)
    dom = domain_classifier(zf, ff, cols)
    c1 = dom["roc_auc"] <= 0.70
    c2 = (z2f["test"]["macro_f1"] >= fer_within["pooled"]["macro_f1"] - 0.05) and \
         (f2z["test"]["macro_f1"] >= zen_within_shared["pooled"]["macro_f1"] - 0.05)
    c3 = float(np.median(list(per_class.values()))) <= 0.5
    trip_classes = {t: sorted(ze.EVENT_CLASSES[c] for c in set(d.target)) for t, d in ff.groupby("trip")}
    return dict(
        rule=COMPATIBILITY_RULE, feature_set="shared (frame-invariant): " + ", ".join(cols),
        ferreira_events=int(len(ff)), ferreira_class_counts={ze.EVENT_CLASSES[k]: int((ff.target == k).sum()) for k in ze.CLASS_ORDER},
        ferreira_classes_per_trip=trip_classes,
        duration_by_class=dur,
        median_abs_smd_by_class=per_class, share_feature_class_pairs_abs_smd_gt_0_8=float((smd.smd.abs() > 0.8).mean()),
        domain_classifier=dom,
        within={"zenodo_loto_shared": zen_within_shared["pooled"]["macro_f1"], "ferreira_loto_shared": fer_within["pooled"]["macro_f1"],
                "ferreira_folds": fer_within["folds"]},
        zenodo_to_ferreira={k: v for k, v in z2f.items() if k != "predictions"},
        ferreira_to_zenodo={k: v for k, v in f2z.items() if k != "predictions"},
        criteria=dict(domain_auc_le_0_70=bool(c1), transfer_within_0_05_both_ways=bool(c2), median_abs_smd_le_0_5=bool(c3)),
        compatible=bool(c1 and c2 and c3),
        decision=("compatible: joint use permitted" if (c1 and c2 and c3) else
                  "NOT compatible: the datasets are kept separate; no joint training or pooled results"),
    ), smd, z2f["predictions"]


# --------------------------------------------------------------------------- main
def run(n_permutations: int = 200) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    frames, events, info = ze.load_zenodo()
    feat = ze.extract_event_features(frames, events)
    feat = feat.merge(events[["event_id", "t_start", "t_end", "class_name"]], on="event_id")
    res: dict = dict(dataset=dict(
        citation="Escottá, Á. T. & Beccaro, W. (2022). Driving Events Dataset. Zenodo. https://doi.org/10.5281/zenodo.6570972 (CC BY 4.0)",
        md5_verified=ze.verify_checksums(), trips=info.to_dict(orient="records"),
        axes=[dict(trip=k, **ze.identify_axes(f)) for k, f in frames.items()],
        timesync_lag_check={k: dict(best_lag_s=float(s.lag_s[s.mean_w_mag_in_events.idxmax()]),
                                    at_lag_0=float(s.mean_w_mag_in_events[np.isclose(s.lag_s, 0)].iloc[0]),
                                    at_plus_timesync=float(np.interp(info.set_index("trip").timesync[k], s.lag_s, s.mean_w_mag_in_events)),
                                    at_minus_timesync=float(np.interp(-info.set_index("trip").timesync[k], s.lag_s, s.mean_w_mag_in_events)),
                                    trip_mean_w_mag=float(np.linalg.norm(frames[k][config.GYRO_COLS].to_numpy(), axis=1).mean()))
                            for k, s in ((k, ze.alignment_lag_scan(frames[k], events[events.trip == k])) for k in frames)},
        class_counts_by_trip=events.groupby(["class_name", "trip"]).size().unstack(fill_value=0).to_dict(orient="index"),
        class_counts=events.class_name.value_counts().to_dict(),
        names_normalised=events.loc[events.name_was_normalised, ["event_id", "raw_event_name", "target"]].to_dict(orient="records"),
        duration_s_by_class=events.groupby("class_name").duration_s.describe()[["min", "50%", "max"]].round(2).to_dict(orient="index"),
    ))
    plaus = ze.label_plausibility(feat)
    res["label_plausibility"] = plaus.to_dict(orient="records")
    main = nested(feat, ze.FEATURE_SETS["vehicle_frame"])
    res["main"] = {k: v for k, v in main.items() if k != "predictions"}
    res["main"]["protocol"] = ("nested leave-one-trip-out: outer 3 folds (one trip held out), inner leave-one-trip-out "
                               "over the 2 training trips selects algorithm + hyper-parameters on macro-F1")
    res["majority_baseline"] = majority_baseline(feat)
    res["trip_mixed_stratified_5fold"] = {k: v for k, v in nested(feat, ze.FEATURE_SETS["vehicle_frame"], stratified_splits,
                                                                    stratified_splits).items() if k not in ("predictions", "per_algorithm")}
    abl = {}
    for fs_name, cols in ze.FEATURE_SETS.items():
        r = main if fs_name == "vehicle_frame" else nested(feat, cols)
        abl[fs_name] = dict(n_features=len(cols), macro_f1=r["pooled"]["macro_f1"],
                            balanced_accuracy=r["pooled"]["balanced_accuracy"], accuracy=r["pooled"]["accuracy"])
        if fs_name == "shared":
            zen_shared = r
    res["feature_set_ablation"] = abl
    res["permutation_test"] = permutation_test(feat, ze.FEATURE_SETS["vehicle_frame"], n_permutations)

    model_rows = [dict(feature_set="vehicle_frame", model=a, **{k: m[k] for k in ("macro_f1", "balanced_accuracy", "accuracy")})
                  for a, m in main["per_algorithm"].items()]
    model_rows.append(dict(feature_set="vehicle_frame", model="Majority class",
                           **{k: res["majority_baseline"][k] for k in ("macro_f1", "balanced_accuracy", "accuracy")}))
    pd.DataFrame(model_rows).round(4).to_csv(OUT / "model_results.csv", index=False)

    preds = feat[["trip", "event_id", "t_start", "t_end", "target", "class_name"]].copy()
    preds["predicted"] = main["predictions"]
    preds["predicted_name"] = preds.predicted.map(ze.EVENT_CLASSES)
    preds.to_csv(OUT / "loto_predictions.csv", index=False)
    feat.round(5).to_csv(OUT / "zenodo_event_features.csv", index=False)   # CC BY 4.0 derived data, see README
    plaus.to_csv(OUT / "label_plausibility.csv", index=False)

    if ze.ferreira_available():
        fframes, fevents = ze.load_ferreira_events()
        ffeat = ze.extract_event_features(fframes, fevents)
        comp, smd, z2f_pred = compatibility(feat, ffeat, zen_shared)
        res["cross_dataset_ferreira"] = comp
        smd.round(4).to_csv(OUT / "compatibility_smd.csv", index=False)
        fe = fevents[["trip", "event_id", "target", "class_name"]].copy()
        fe["predicted_by_zenodo_model"] = z2f_pred
        fe.to_csv(OUT / "ferreira_transfer_predictions.csv", index=False)
    else:
        res["cross_dataset_ferreira"] = dict(skipped="Ferreira 2017 not downloaded (scripts/download_dataset.py --dataset ferreira)")
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=_json_default))
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    r = run()
    m = r["main"]["pooled"]
    print(f"Zenodo 7-class, nested leave-one-trip-out: macro-F1 {m['macro_f1']:.3f}, balanced acc {m['balanced_accuracy']:.3f}")
    print("folds:", [(f["held_out"], f["selected"], round(f["macro_f1"], 3)) for f in r["main"]["folds"]])
    print("majority:", round(r["majority_baseline"]["macro_f1"], 3), " trip-mixed:", round(r["trip_mixed_stratified_5fold"]["pooled"]["macro_f1"], 3))
    print("ablation:", {k: round(v["macro_f1"], 3) for k, v in r["feature_set_ablation"].items()})
    print("permutation:", r["permutation_test"])
    c = r["cross_dataset_ferreira"]
    if "criteria" in c:
        print("compatibility:", c["criteria"], c["decision"])
        print("  domain AUC", round(c["domain_classifier"]["roc_auc"], 3), " Z->F", round(c["zenodo_to_ferreira"]["test"]["macro_f1"], 3),
              " F->Z", round(c["ferreira_to_zenodo"]["test"]["macro_f1"], 3), " within", c["within"]["zenodo_loto_shared"], c["within"]["ferreira_loto_shared"])
