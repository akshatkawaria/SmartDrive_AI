"""LEGACY pipeline v1 (Nazirkar 2021) evaluation; metric helpers are shared with v2.

Evaluation metrics, result tables, figures and validity analyses.

All numbers come from real held-out predictions written by ``src.train``
(``reports/test_predictions.parquet``). Test metrics are **pooled** over the two
leave-one-trip-out folds (each window is predicted exactly once, by a model that never saw
its trip). Per-fold macro-F1 is also reported, to show the variation between trips.

Terminology (positive class = Aggressive):
TP: an aggressive window predicted aggressive.   FP: a normal window predicted aggressive.
TN: a normal window predicted normal.            FN: an aggressive window predicted normal.
Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R).

Run:  python -m src.evaluate      (after python -m src.train)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from . import config

PALETTE = {"Normal": "#2E9E5B", "Aggressive": "#E8A317"}
MODEL_COLORS = {"LogisticRegression": "#4C72B0", "KNN": "#8172B2", "SVM": "#64B5CD",
                "RandomForest": "#55A868", "XGBoost": "#C44E52"}


# =========================================================================== metrics
def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = dict(accuracy=accuracy_score(y_true, y_pred),
               balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
               macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
               weighted_f1=f1_score(y_true, y_pred, average="weighted", zero_division=0),
               precision_normal=p[0], recall_normal=r[0], f1_normal=f[0], support_normal=int(s[0]),
               precision_aggressive=p[1], recall_aggressive=r[1], f1_aggressive=f[1],
               support_aggressive=int(s[1]))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out.update(tn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), tp=int(cm[1, 1]))
    if y_proba is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_proba)
    else:
        out["roc_auc"] = np.nan
    return out


def report_text(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, labels=[0, 1],
                                 target_names=[config.CLASS_NAMES[0], config.CLASS_NAMES[1]],
                                 zero_division=0, digits=3)


def summarise(folds: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration: validation, training and pooled test metrics, plus
    per-fold test macro-F1 and test metrics on the moving-only subset."""
    keys = ["window_s", "feature_set", "model"]
    rows = []
    for key, g in preds.groupby(keys):
        m = compute_metrics(g.y_true, g.y_pred, g.prob_aggressive)
        per_fold = [f1_score(gg.y_true, gg.y_pred, average="macro", zero_division=0)
                    for _, gg in g.groupby("test_trip")]
        moving = g[g.mean_speed > config.MOVING_SPEED_THRESHOLD]
        mm = compute_metrics(moving.y_true, moving.y_pred, moving.prob_aggressive) if len(moving) else {}
        fr = folds[(folds.window_s == key[0]) & (folds.feature_set == key[1]) & (folds.model == key[2])]
        row = dict(zip(keys, key))
        row.update(val_macro_f1=fr.val_macro_f1.mean(), train_macro_f1=fr.train_macro_f1.mean())
        row.update({f"test_{k}": v for k, v in m.items()})
        row.update(test_macro_f1_fold_mean=np.mean(per_fold), test_macro_f1_fold_std=np.std(per_fold),
                   test_macro_f1_folds=json.dumps([round(x, 4) for x in per_fold]))
        row.update(moving_n=len(moving), moving_share_aggressive=float(moving.y_true.mean()) if len(moving) else np.nan,
                   moving_macro_f1=mm.get("macro_f1", np.nan),
                   moving_balanced_accuracy=mm.get("balanced_accuracy", np.nan),
                   moving_roc_auc=mm.get("roc_auc", np.nan))
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(["LogisticRegression", "KNN", "SVM", "RandomForest", "XGBoost"])}
    out["_o"] = out.model.map(order)
    return out.sort_values(["feature_set", "window_s", "_o"]).drop(columns="_o").reset_index(drop=True)


# =========================================================================== baselines
def speed_baseline(window_s: float) -> dict:
    """Leave-one-trip-out logistic regression on window mean GPS speed only. A reference
    for how much of the task is "is the car moving?"; never part of the deployed model."""
    from sklearn.linear_model import LogisticRegression
    from .train import build_dataset
    _, meta = build_dataset(window_s, "orientation_invariant")
    y = meta.label.to_numpy()
    yp, pp = np.zeros_like(y), np.zeros(len(y))
    for trip in meta.recording_id.unique():
        tr, te = meta.recording_id != trip, meta.recording_id == trip
        clf = LogisticRegression(class_weight="balanced").fit(meta.loc[tr, ["mean_speed"]], y[tr])
        pp[te] = clf.predict_proba(meta.loc[te, ["mean_speed"]])[:, 1]
        yp[te] = (pp[te] >= 0.5).astype(int)
    return compute_metrics(y, yp, pp)


def leaky_random_split(window_s: float, feature_set: str, model: str) -> dict:
    """Deliberately WRONG protocol, for comparison only: random 5-fold CV over windows,
    so overlapping windows of the same segment land in both train and test."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from .train import _with_class_balance, build_dataset, make_models
    from sklearn.base import clone
    X, meta = build_dataset(window_s, feature_set)
    y = meta.label.to_numpy()
    pipe = _with_class_balance(clone(make_models()[model][0]), y)
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return compute_metrics(y, (proba >= 0.5).astype(int), proba)


def moving_only_training(window_s: float = 2.0, models=("LogisticRegression", "RandomForest")) -> dict:
    """Train AND test on moving windows only (mean GPS speed > threshold), leave-one-trip-out.

    Tests whether the labels contain any normal-vs-aggressive signal once the trivial
    "stopped vs moving" difference is removed. 2 s windows are used because longer windows
    leave too few moving 'normal' examples to train on."""
    from .train import build_dataset, tune
    X, meta = build_dataset(window_s, "orientation_invariant")
    mv = (meta.mean_speed > config.MOVING_SPEED_THRESHOLD).to_numpy()
    counts = meta[mv].groupby(["recording_id", "label"]).size().unstack(fill_value=0)
    out = dict(window_s=window_s, moving_windows_per_trip_and_label={
        trip: {config.CLASS_NAMES[int(k)]: int(v) for k, v in row.items()} for trip, row in counts.iterrows()})
    for m in models:
        yt, yp, pp = [], [], []
        for trip in meta.recording_id.unique():
            tr = (meta.recording_id != trip).to_numpy() & mv
            te = (meta.recording_id == trip).to_numpy() & mv
            s = tune(m, X[tr], meta.label.values[tr], meta.segment_uid.values[tr], max_splits=3)
            p = s.predict_proba(X[te])[:, 1]
            yt += list(meta.label.values[te]); pp += list(p); yp += list((p >= 0.5).astype(int))
        out[m] = compute_metrics(yt, yp, pp)
    return out


# =========================================================================== figures
def _save(fig, name: str):
    config.LEGACY_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.LEGACY_FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(summary: pd.DataFrame, window_s: float, feature_set: str,
                          baseline_macro_f1: float | None = None):
    s = summary[(summary.window_s == window_s) & (summary.feature_set == feature_set)].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in [(axes[0], "test_accuracy", "Accuracy"), (axes[1], "test_macro_f1", "Macro-F1")]:
        vals = s[metric]
        bars = ax.bar(vals.index, vals.values, color=[MODEL_COLORS[m] for m in vals.index])
        ax.bar_label(bars, fmt="%.3f", label_type="center", color="white", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(f"Test {title}")
        ax.set_title(f"Test {title}")
        ax.tick_params(axis="x", rotation=20)
        if metric == "test_macro_f1":
            ax.errorbar(range(len(s)), s["test_macro_f1_fold_mean"], yerr=s["test_macro_f1_fold_std"],
                        fmt="none", ecolor="black", capsize=4, label="per-trip mean ± std")
            if baseline_macro_f1 is not None:
                ax.axhline(baseline_macro_f1, color="crimson", ls="--", lw=1.2,
                           label=f"GPS-speed-only baseline ({baseline_macro_f1:.3f})")
            ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Leave-one-trip-out test results ({window_s:g} s windows, {feature_set} features)")
    _save(fig, "model_comparison.png")


def plot_classwise(summary: pd.DataFrame, window_s: float, feature_set: str):
    s = summary[(summary.window_s == window_s) & (summary.feature_set == feature_set)]
    long = []
    for _, r in s.iterrows():
        for cls in ("normal", "aggressive"):
            long += [dict(model=r.model, cls=cls.title(), metric="Precision", value=r[f"test_precision_{cls}"]),
                     dict(model=r.model, cls=cls.title(), metric="Recall", value=r[f"test_recall_{cls}"])]
    d = pd.DataFrame(long)
    g = sns.catplot(data=d, x="model", y="value", hue="cls", col="metric", kind="bar",
                    palette=PALETTE, height=4, aspect=1.4)
    g.set_axis_labels("", "Score (test)")
    g.set_titles("{col_name} by class")
    g.figure.suptitle(f"Class-wise precision and recall ({window_s:g}s windows, {feature_set})", y=1.04)
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, 1.05)
    g.figure.savefig(config.LEGACY_FIGURES_DIR / "classwise_precision_recall.png", dpi=150, bbox_inches="tight")
    plt.close(g.figure)


def plot_confusion_matrices(preds: pd.DataFrame, window_s: float, feature_set: str):
    p = preds[(preds.window_s == window_s) & (preds.feature_set == feature_set)]
    models = ["LogisticRegression", "KNN", "SVM", "RandomForest", "XGBoost"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, m in zip(axes, models):
        g = p[p.model == m]
        cm = confusion_matrix(g.y_true, g.y_pred, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Normal", "Aggressive"], yticklabels=["Normal", "Aggressive"])
        ax.set_title(m)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(f"Confusion matrices, pooled leave-one-trip-out test ({window_s:g}s windows, {feature_set})")
    _save(fig, "confusion_matrices.png")


def plot_roc(preds: pd.DataFrame, window_s: float, feature_set: str):
    p = preds[(preds.window_s == window_s) & (preds.feature_set == feature_set)]
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for m, g in p.groupby("model"):
        fpr, tpr, _ = roc_curve(g.y_true, g.prob_aggressive)
        ax.plot(fpr, tpr, color=MODEL_COLORS[m], label=f"{m} (AUC={roc_auc_score(g.y_true, g.prob_aggressive):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax.set_xlabel("False positive rate (normal windows flagged aggressive)")
    ax.set_ylabel("True positive rate (aggressive recall)")
    ax.set_title(f"ROC curves, test ({window_s:g}s windows, {feature_set})")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "roc_curves.png")


def plot_window_effect(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, fs_name in zip(axes, config.FEATURE_SETS):
        s = summary[summary.feature_set == fs_name]
        for m, g in s.groupby("model"):
            ax.plot(g.window_s, g.test_macro_f1, "o-", color=MODEL_COLORS[m], label=f"{m} test")
            ax.plot(g.window_s, g.val_macro_f1, "x:", color=MODEL_COLORS[m], alpha=0.7)
        ax.set_xlabel("Window length (s)")
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"{fs_name}: test (solid) vs validation (dotted)")
        ax.set_xticks(config.WINDOW_SIZES_S)
    axes[0].legend(fontsize=8)
    _save(fig, "window_size_effect.png")


def plot_confound(meta: pd.DataFrame, preds_sel: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    sns.histplot(data=meta.assign(Label=meta.label.map(config.CLASS_NAMES)), x="mean_speed", hue="Label",
                 palette=PALETTE, bins=30, ax=axes[0], element="step", stat="count")
    axes[0].axvline(config.MOVING_SPEED_THRESHOLD, color="k", ls="--", lw=1)
    axes[0].set_xlabel("Window mean GPS speed (m/s)")
    axes[0].set_ylabel("Number of windows")
    axes[0].set_title("Label vs speed: 'normal' windows are mostly stationary")
    d = preds_sel.assign(Label=preds_sel.y_true.map(config.CLASS_NAMES))
    sns.scatterplot(data=d, x="mean_speed", y="prob_aggressive", hue="Label", palette=PALETTE, s=14,
                    alpha=0.6, ax=axes[1])
    axes[1].axhline(0.5, color="k", ls=":", lw=1)
    axes[1].set_xlabel("Window mean GPS speed (m/s), not a model input")
    axes[1].set_ylabel("Predicted P(aggressive)")
    axes[1].set_title("Selected model: predicted probability vs speed (test)")
    _save(fig, "speed_confound.png")


# =========================================================================== explainability
def explain(selection: dict, summary_dir=config.LEGACY_REPORTS_DIR) -> dict:
    """Impurity and permutation importance (on held-out trips) for tree models at the
    selected window size, and SHAP for the deployed model if it is tree-based."""
    from sklearn.inspection import permutation_importance
    from .train import build_dataset, tune
    w, fs_name = selection["window_s"], selection["feature_set"]
    X, meta = build_dataset(w, fs_name)
    y = meta.label.to_numpy()
    out = {}
    imp_rows = []
    models = sorted({selection["model"], "RandomForest", "XGBoost"})
    for m in models:
        for trip in meta.recording_id.unique():
            tr, te = meta.recording_id != trip, meta.recording_id == trip
            search = tune(m, X[tr], y[tr], meta.loc[tr, "segment_uid"].to_numpy())
            pi = permutation_importance(search.best_estimator_, X[te], y[te], scoring="f1_macro",
                                        n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1)
            clf = search.best_estimator_.named_steps["clf"]
            impurity = getattr(clf, "feature_importances_", np.full(X.shape[1], np.nan))
            for f, pm, ps, ii in zip(X.columns, pi.importances_mean, pi.importances_std, impurity):
                imp_rows.append(dict(model=m, test_trip=trip, feature=f, permutation_mean=pm,
                                     permutation_std=ps, impurity=ii))
    imp = pd.DataFrame(imp_rows)
    agg = imp.groupby(["model", "feature"], as_index=False)[["permutation_mean", "impurity"]].mean()
    agg.to_csv(summary_dir / "feature_importance.csv", index=False)
    out["feature_importance"] = agg

    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 6))
    for ax, m in zip(np.atleast_1d(axes), models):
        a = agg[agg.model == m].sort_values("permutation_mean", ascending=False).head(15)
        ax.barh(a.feature[::-1], a.permutation_mean[::-1], color=MODEL_COLORS[m])
        ax.set_xlabel("Mean drop in test macro-F1 when permuted")
        ax.set_title(f"{m}: permutation importance (held-out trips)")
    _save(fig, "permutation_importance.png")

    trees = agg[agg.model.isin(["RandomForest", "XGBoost"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, m in zip(axes, ["RandomForest", "XGBoost"]):
        a = trees[trees.model == m].sort_values("impurity", ascending=False).head(15)
        ax.barh(a.feature[::-1], a.impurity[::-1], color=MODEL_COLORS[m])
        ax.set_xlabel("Impurity / gain importance (normalised)")
        ax.set_title(f"{m}: built-in feature importance")
    _save(fig, "impurity_importance.png")
    return out


def shap_summary(bundle: dict, X: pd.DataFrame):
    """SHAP beeswarm for the deployed model (TreeExplainer for tree models, otherwise a
    small KernelExplainer sample)."""
    import shap
    model = bundle["model"]
    clf = model.named_steps["clf"]
    Xt = X
    for name, step in model.steps[:-1]:
        Xt = pd.DataFrame(step.transform(Xt), columns=X.columns)
    if hasattr(clf, "coef_"):                       # exact, deterministic for linear models
        sv = shap.LinearExplainer(clf, shap.maskers.Independent(Xt, max_samples=len(Xt))).shap_values(Xt)
    elif hasattr(clf, "feature_importances_"):
        sv = shap.TreeExplainer(clf).shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1]
        if sv.ndim == 3:
            sv = sv[:, :, 1]
    else:
        bg = shap.sample(Xt, 50, random_state=config.RANDOM_STATE)
        ex = shap.KernelExplainer(lambda a: clf.predict_proba(a)[:, 1], bg)
        Xt = shap.sample(Xt, 150, random_state=config.RANDOM_STATE)
        sv = ex.shap_values(Xt, nsamples=200)
    plt.figure()
    shap.summary_plot(sv, Xt, show=False, max_display=15)
    plt.title(f"SHAP values, deployed {bundle['algorithm']} (positive pushes towards Aggressive)")
    fig = plt.gcf()
    _save(fig, "shap_summary.png")
    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=Xt.columns).sort_values(ascending=False)
    mean_abs.rename("mean_abs_shap").to_csv(config.LEGACY_REPORTS_DIR / "shap_importance.csv")
    return mean_abs


# =========================================================================== main
def main() -> None:
    import joblib
    from .train import build_dataset
    folds = pd.read_csv(config.LEGACY_REPORTS_DIR / "model_results_by_fold.csv")
    preds = pd.read_parquet(config.LEGACY_REPORTS_DIR / "test_predictions.parquet")
    summary = pd.read_csv(config.LEGACY_REPORTS_DIR / "model_results.csv")
    bundle = joblib.load(config.LEGACY_MODEL_BUNDLE_PATH)
    sel = bundle["training_config"]["selection"]
    w, fs_name, model = sel["window_s"], sel["feature_set"], sel["model"]

    baseline = speed_baseline(w)
    plot_model_comparison(summary, w, fs_name, baseline["macro_f1"])
    plot_classwise(summary, w, fs_name)
    plot_confusion_matrices(preds, w, fs_name)
    plot_roc(preds, w, fs_name)
    plot_window_effect(summary)

    _, meta = build_dataset(w, fs_name)
    psel = preds[(preds.window_s == w) & (preds.feature_set == fs_name) & (preds.model == model)]
    plot_confound(meta, psel)

    analyses = dict(selection=sel)
    analyses["speed_only_baseline"] = baseline
    analyses["leaky_random_split"] = leaky_random_split(w, fs_name, model)
    analyses["proper_leave_one_trip_out"] = compute_metrics(psel.y_true, psel.y_pred, psel.prob_aggressive)
    moving = psel[psel.mean_speed > config.MOVING_SPEED_THRESHOLD]
    analyses["moving_only"] = dict(n=len(moving), share_aggressive=float(moving.y_true.mean()),
                                   **compute_metrics(moving.y_true, moving.y_pred, moving.prob_aggressive))
    analyses["moving_only_training"] = moving_only_training(2.0)
    analyses["classification_report"] = report_text(psel.y_true, psel.y_pred)
    explain(sel)
    X, _ = build_dataset(w, fs_name)
    analyses["top_shap_features"] = shap_summary(bundle, X).head(10).round(4).to_dict()
    (config.LEGACY_REPORTS_DIR / "analysis_results.json").write_text(json.dumps(analyses, indent=2, default=float))
    print(json.dumps({k: v for k, v in analyses.items() if k != "classification_report"}, indent=2, default=float))
    print(analyses["classification_report"])


if __name__ == "__main__":
    main()
