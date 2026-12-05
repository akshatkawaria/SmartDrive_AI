"""Report figures for pipeline v2 (written to reports/v2/figures/). Run after src.analysis_v2.

Colours: validated categorical palette (Normal = blue, Aggressive = orange, reference = aqua);
models are distinguished by axis labels, not colour.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import config  # noqa: E402

D = config.V2_REPORTS_DIR
F = config.V2_FIGURES_DIR
NORMAL, AGGRESSIVE, REF = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def _save(fig, name):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _hbar(ax, labels, values, highlight=None, color=NORMAL, fmt="{:.3f}"):
    y = np.arange(len(labels))
    cols = [AGGRESSIVE if (highlight is not None and l == highlight) else color for l in labels]
    ax.barh(y, values, color=cols, height=0.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    for yi, v in zip(y, values):
        if np.isfinite(v):
            ax.text(v + 0.01, yi, fmt.format(v), va="center", color=INK, fontsize=9)


def model_comparison(summary, sel):
    t = summary[summary.window_s == sel["window_s"]].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, col, title in zip(axes, ["val_macro_f1", "test_macro_f1"], ["Validation macro-F1 (inner CV)",
                                                                        "Test macro-F1 (held-out drivers)"]):
        _hbar(ax, t.model.tolist(), t[col].to_numpy(), sel["model"])
        ax.set_xlim(0.5, 1.0)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    fig.suptitle(f"Algorithms at the selected window length ({sel['window_s']:g} s); selected model in orange",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    _save(fig, "model_comparison.png")


def window_effect(summary, sel):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for m, g in summary.groupby("model", sort=False):
        g = g.sort_values("window_s")
        is_sel = m == sel["model"]
        ax.plot(g.window_s, g.val_macro_f1, marker="o", lw=2 if is_sel else 1,
                color=AGGRESSIVE if is_sel else "#b3b3b3", zorder=3 if is_sel else 2)
        ax.text(g.window_s.iloc[-1] + 1, g.val_macro_f1.iloc[-1], m, va="center", fontsize=8,
                color=INK if is_sel else MUTED)
    ax.set_xlabel("window length (s)")
    ax.set_ylabel("validation macro-F1")
    ax.set_xticks(sorted(summary.window_s.unique()))
    ax.set_xlim(right=summary.window_s.max() + 18)
    ax.set_title("Window length chosen on validation data (selected algorithm in orange)", loc="left", fontsize=10.5)
    _save(fig, "window_size_effect.png")


def confusion(res):
    m = res["test_pooled"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}\n({frac:.0%})", ha="center", va="center",
                    color="white" if frac > 0.6 else INK, fontsize=11)
    ax.set_xticks([0, 1], ["Normal", "Aggressive"])
    ax.set_yticks([0, 1], ["Normal", "Aggressive"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (trip instruction)")
    ax.grid(False)
    ax.set_title("Selected model, 6 held-out drivers (windows)", loc="left", fontsize=10)
    _save(fig, "confusion_matrix.png")


def roc(sp, res):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    fpr, tpr, _ = roc_curve(sp.label, sp.proba)
    ax.plot(fpr, tpr, color=AGGRESSIVE, lw=2, label=f"inertial model (AUC {res['test_pooled']['roc_auc']:.2f})")
    ok = sp.mean_speed.notna()
    fpr, tpr, _ = roc_curve(sp.label[ok], sp.mean_speed[ok])
    ax.plot(fpr, tpr, color=REF, lw=2, label=f"GPS speed alone (AUC {res['baselines']['gps_speed_only']['roc_auc']:.2f})")
    ax.plot([0, 1], [0, 1], color="#b3b3b3", lw=1, ls="--")
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate (aggressive recall)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("ROC, held-out drivers", loc="left", fontsize=10.5)
    _save(fig, "roc_curves.png")


def validity(res):
    b = res["baselines"]
    rows = [("Majority class", b["majority_class"]["macro_f1"]),
            ("GPS speed only (reference)", b["gps_speed_only"]["macro_f1"]),
            ("Rule: a_h p95 threshold", b["rule_a_h_p95"]["macro_f1"]),
            ("Selected model", res["test_pooled"]["macro_f1"]),
            ("  moving > 20 km/h only", res["moving_only"]["macro_f1"]),
            ("  speed-matched subsets", res["speed_matched"]["macro_f1"]),
            ("  trip level (28 trips)", res["trip_level"]["macro_f1"]),
            ("Leaky random split (wrong)", res["leaky_random_split"]["macro_f1"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    labels, vals = zip(*rows)
    y = np.arange(len(rows))
    cols = [REF if "speed only" in l else ("#b3b3b3" if "Majority" in l or "Leaky" in l else
                                           (AGGRESSIVE if l.startswith("Selected") or l.startswith("  ") else NORMAL))
            for l in labels]
    ax.barh(y, vals, color=cols, height=0.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    for yi, v in zip(y, vals):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("macro-F1, leave-one-driver-out")
    ax.set_title("Baselines and validity checks", loc="left", fontsize=10.5)
    _save(fig, "validity_checks.png")


def per_driver(res):
    pf = pd.DataFrame(res["per_fold_selected"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(pf))
    ax.bar(x - 0.2, pf.test_macro_f1, 0.38, color=NORMAL, label="macro-F1")
    ax.bar(x + 0.2, pf.test_recall_aggressive, 0.38, color=AGGRESSIVE, label="aggressive recall")
    ax.set_xticks(x, pf.test_driver)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("held-out driver")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    ax.set_title("Performance on each unseen driver", loc="left", fontsize=10.5)
    _save(fig, "per_driver.png")


def ablation(res):
    a = res["ablation"]
    names = {"acc": "acceleration only", "rot": "rotation only", "fusion_no_vertical": "fusion, no vertical",
             "fusion": "fusion (all 17)"}
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    keys = list(names)
    _hbar(ax, [f"{names[k]} ({a[k]['n_features']})" for k in keys], [a[k]["macro_f1"] for k in keys])
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("test macro-F1 (leave-one-driver-out)")
    ax.set_title("Sensor ablation: does fusing accelerometer and rotation help?", loc="left", fontsize=10.5)
    _save(fig, "ablation.png")


def importance():
    imp = pd.read_csv(D / "permutation_importance.csv").head(12)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    y = np.arange(len(imp))
    ax.barh(y, imp["mean"], xerr=imp["std"], color=NORMAL, height=0.6, error_kw=dict(ecolor=MUTED, lw=1))
    ax.set_yticks(y, imp.feature)
    ax.invert_yaxis()
    ax.set_xlabel("drop in macro-F1 when shuffled (mean ± sd over held-out drivers)")
    ax.set_title("Permutation importance (association, not causation)", loc="left", fontsize=10.5)
    _save(fig, "permutation_importance.png")


def shap_summary():
    sv = pd.read_parquet(D / "shap_values.parquet")
    X = pd.read_parquet(D / "shap_features.parquet").loc[sv.index]
    order = sv.abs().mean().sort_values(ascending=False).index[:10]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    rng = np.random.default_rng(0)
    for i, f in enumerate(order):
        x = X[f].rank(pct=True).to_numpy()
        ax.scatter(sv[f], i + rng.uniform(-0.25, 0.25, len(sv)), c=x, cmap="coolwarm", s=8, alpha=0.8, vmin=0, vmax=1)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("SHAP value (change in P(aggressive))")
    sm = plt.cm.ScalarMappable(cmap="coolwarm")
    cb = fig.colorbar(sm, ax=ax, pad=0.01)
    cb.set_label("feature value (percentile): low → high")
    ax.set_title("SHAP, final model (400 windows)", loc="left", fontsize=10.5)
    _save(fig, "shap_summary.png")


def speed_vs_proba(sp):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for lab, col, name in [(0, NORMAL, "Normal trips"), (1, AGGRESSIVE, "Aggressive trips")]:
        g = sp[sp.label == lab]
        ax.scatter(g.mean_speed * 3.6, g.proba, s=8, alpha=0.45, color=col, label=name)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.set_xlabel("window mean GPS speed (km/h) — not a model input")
    ax.set_ylabel("P(aggressive), held-out")
    ax.legend(frameon=False, loc="upper left", fontsize=9, markerscale=2)
    ax.set_title("Predictions vs speed: overlap at equal speeds", loc="left", fontsize=10.5)
    _save(fig, "speed_vs_probability.png")


def trips(res):
    t = pd.read_csv(D / "trip_level_predictions.csv").sort_values(["label", "proba"])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(t))
    ax.bar(x, t.proba, color=[AGGRESSIVE if l else NORMAL for l in t.label], width=0.7)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.set_xticks(x, [f"{d}-{r[0]}" for d, r in zip(t.driver, t.road)], rotation=90, fontsize=7)
    ax.set_ylabel("mean P(aggressive)")
    ax.set_title(f"Trip-level scores, held-out drivers (blue = Normal trip, orange = Aggressive); "
                 f"macro-F1 {res['trip_level']['macro_f1']:.2f}", loc="left", fontsize=10)
    _save(fig, "trip_level.png")


def ferreira(res):
    """Each labelled Ferreira manoeuvre: probability from the UAH model, unchanged."""
    ev = pd.read_csv(D / "ferreira_cross_dataset_events.csv")
    cd = res["ferreira_cross_dataset"]
    ood = cd.get("out_of_distribution", {})
    order = sorted(ev.event_name.unique(), key=lambda n: ("non-aggressive" not in n, n))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    rng = np.random.default_rng(0)
    for i, name in enumerate(order):
        p = ev.loc[ev.event_name == name, "proba"].to_numpy()
        ax.scatter(p, i + rng.uniform(-0.18, 0.18, len(p)), s=16,
                   color=NORMAL if "non-aggressive" in name else AGGRESSIVE, alpha=0.85, linewidths=0)
    ax.axvline(0.5, color="#888888", lw=0.8, ls="--")
    ax.set_yticks(range(len(order)), [f"{n} (n={int((ev.event_name == n).sum())})" for n in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(aggressive) from the UAH-trained model")
    sub = (f"macro-F1 {cd['all_events']['macro_f1']:.2f}, ROC-AUC {cd['all_events']['roc_auc']:.2f}; "
           f"{ood.get('share_events_outside_training_range', float('nan')):.0%} of event windows lie outside\n"
           "the training feature range, so the output is almost constant")
    ax.set_title("Cross-dataset: UAH model on Ferreira (2017) manoeuvres does not transfer\n" + sub,
                 loc="left", fontsize=9.5)
    _save(fig, "ferreira_cross_dataset.png")


def main() -> None:
    res = json.loads((D / "analysis_results.json").read_text())
    sel = res["selection"]
    summary = pd.read_csv(D / "model_results.csv")
    sp = pd.read_parquet(D / "selected_predictions.parquet")
    model_comparison(summary, sel)
    window_effect(summary, sel)
    confusion(res)
    roc(sp, res)
    validity(res)
    per_driver(res)
    ablation(res)
    importance()
    shap_summary()
    speed_vs_proba(sp)
    trips(res)
    ferreira(res)
    print("figures written to", F)


if __name__ == "__main__":
    main()
