"""Figures for the separate Zenodo event experiment (reports/zenodo_events/figures/).
Run after ``python -m src.event_experiment``:  ``python -m src.figures_events``.

Palette as in pipeline v2 (validated: blue / orange / aqua; lines are direct-labelled because
orange and aqua are below 3:1 contrast on white). Magnitudes use one sequential blue.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402
from . import zenodo_events as ze  # noqa: E402

D = config.EVENTS_REPORTS_DIR
F = D / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9cc3f0", BLUE, "#0d3f7a"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
NAMES = [ze.EVENT_CLASSES[k] for k in ze.CLASS_ORDER]


def _save(fig, name):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _matrix(ax, z, text, xlabels, ylabels, vmax=None):
    ax.imshow(z, cmap=SEQ, vmin=0, vmax=vmax if vmax is not None else max(float(np.nanmax(z)), 1e-9), aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=35, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            dark = z[i, j] > 0.55 * (vmax or np.nanmax(z))
            ax.text(j, i, text[i][j], ha="center", va="center", fontsize=9, color="white" if dark else INK)


def confusion(r):
    cm = np.array(r["main"]["pooled"]["confusion"], float)
    rown = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    _matrix(ax, rown, [[f"{int(v)}" if v else "" for v in row] for row in cm], NAMES, NAMES, vmax=1)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("annotated class")
    m = r["main"]["pooled"]
    ax.set_title(f"Zenodo events: nested leave-one-trip-out (169 events)\nmacro-F1 {m['macro_f1']:.3f} · balanced accuracy "
                 f"{m['balanced_accuracy']:.3f} · shading = share of the row", fontsize=10, loc="left")
    _save(fig, "confusion_matrix.png")


def validity(r):
    rows = [("Trip-mixed 5-fold (optimistic)", r["trip_mixed_stratified_5fold"]["pooled"]["macro_f1"], MUTED),
            ("Leave-one-trip-out, selected", r["main"]["pooled"]["macro_f1"], BLUE)]
    rows += [(f"  feature set: {k.replace('_', ' ')}", v["macro_f1"], "#9cc3f0") for k, v in r["feature_set_ablation"].items()
             if k != "vehicle_frame"]
    pt = r["permutation_test"]
    rows += [(f"Label permutation within trip (max of {pt['n_permutations']})", pt["null_max"], ORANGE),
             ("Majority class", r["majority_baseline"]["macro_f1"], ORANGE)]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    y = np.arange(len(rows))
    ax.barh(y, [v for _, v, _ in rows], color=[c for *_, c in rows], height=0.62)
    ax.set_yticks(y, [n for n, *_ in rows])
    ax.invert_yaxis()
    for i, (_, v, _) in enumerate(rows):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("macro-F1 (7 classes)")
    ax.set_title("Is the event classifier more than trip context or chance?", fontsize=10, loc="left")
    _save(fig, "validity_checks.png")


def class_by_trip(r):
    counts = pd.DataFrame(r["dataset"]["class_counts_by_trip"]).T.reindex(NAMES).fillna(0)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    z = counts.to_numpy(float)
    _matrix(ax, z, [[str(int(v)) for v in row] for row in z], [c.replace("zenodo_", "trip ") for c in counts.columns], NAMES)
    ax.set_title("Annotated events per class and trip\n(trip 3: no left turns, no braking)", fontsize=10, loc="left")
    _save(fig, "class_by_trip.png")


def lag_scan():
    frames, events, info = ze.load_zenodo()
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for (trip, fr), c in zip(frames.items(), (BLUE, ORANGE, AQUA)):
        s = ze.alignment_lag_scan(fr, events[events.trip == trip])
        ax.plot(s.lag_s, s.mean_w_mag_in_events, color=c, lw=2)
        ts = float(info.set_index("trip").timesync[trip])
        ax.plot([ts, -ts], np.interp([ts, -ts], s.lag_s, s.mean_w_mag_in_events), "o", ms=8, color=c, mec="white", mew=2)
        ax.text(15.3, s.mean_w_mag_in_events.iloc[-1], trip.replace("zenodo_", "trip "), va="center", color=INK, fontsize=9)
    ax.axvline(0, color=MUTED, lw=1, ls=":")
    ax.set_xlabel("shift applied to the annotated intervals (s); dots = ±timesync")
    ax.set_ylabel("mean |ω| inside events (rad/s)")
    ax.set_title("Annotations already lie on the sensor clock: rotation inside events peaks at shift 0", fontsize=10, loc="left")
    _save(fig, "timesync_check.png")


def compatibility(r):
    c = r.get("cross_dataset_ferreira", {})
    if "domain_classifier" not in c:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.1), gridspec_kw=dict(width_ratios=[1.15, 1]), layout="constrained")
    per = c["domain_classifier"]["per_class_roc_auc"]
    names = [n for n in NAMES if n in per]
    y = np.arange(len(names))
    a1.barh(y, [per[n] for n in names], color=BLUE, height=0.6)
    a1.set_yticks(y, names)
    a1.invert_yaxis()
    for i, n in enumerate(names):
        a1.text(per[n] + 0.01, i, f"{per[n]:.2f}", va="center", fontsize=9)
    a1.axvline(0.5, color=MUTED, ls=":", lw=1)
    a1.axvline(0.7, color=ORANGE, ls="--", lw=1)
    a1.text(0.71, len(names) - 0.4, "criterion 0.70", color=INK, fontsize=8)
    a1.set_xlim(0, 1.1)
    a1.set_xlabel("ROC-AUC of a dataset classifier (0.5 = indistinguishable)")
    a1.set_title(f"Can the dataset be told apart within a class? overall AUC {c['domain_classifier']['roc_auc']:.2f}", fontsize=10, loc="left")
    rows = [("Zenodo, leave-one-trip-out", c["within"]["zenodo_loto_shared"], BLUE),
            ("Ferreira → Zenodo", c["ferreira_to_zenodo"]["test"]["macro_f1"], ORANGE),
            ("Ferreira, leave-one-trip-out", c["within"]["ferreira_loto_shared"], BLUE),
            ("Zenodo → Ferreira", c["zenodo_to_ferreira"]["test"]["macro_f1"], ORANGE)]
    y = np.arange(len(rows))
    a2.barh(y, [v for _, v, _ in rows], color=[k for *_, k in rows], height=0.6)
    a2.set_yticks(y, [n for n, *_ in rows])
    a2.invert_yaxis()
    for i, (_, v, _) in enumerate(rows):
        a2.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    a2.set_xlim(0, 1.08)
    a2.set_xlabel("macro-F1, 7 classes, shared frame-invariant features")
    a2.set_title("Within-dataset (blue) vs cross-dataset (orange)", fontsize=10, loc="left")
    fig.suptitle("Zenodo vs Ferreira 2017: not compatible, kept separate", x=0.01, ha="left", fontsize=11)
    _save(fig, "cross_dataset_compatibility.png")


def main():
    r = json.loads((D / "results.json").read_text())
    confusion(r)
    validity(r)
    class_by_trip(r)
    compatibility(r)
    lag_scan()
    print("figures written to", F)


if __name__ == "__main__":
    main()
