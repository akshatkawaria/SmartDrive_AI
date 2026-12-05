"""Root-cause audit of the Nazirkar (2021) labels and of the first SmartDrive model.

Answers, with numbers, the question "why does the model learn moving vs stationary?".
Writes reports/legacy_nazirkar/nazirkar_audit.json. Run: python scripts/audit_nazirkar.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, feature_extraction  # noqa: E402
from src.train import build_dataset, labelled_signals  # noqa: E402

OUT = ROOT / "reports" / "legacy_nazirkar"


def segment_table(sig: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for uid, g in sig.groupby("segment_uid", sort=False):
        sp = g["speed"].to_numpy(float)
        rows.append(dict(segment_uid=uid, recording_id=g["recording_id"].iloc[0],
                         label=int(g["label"].iloc[0]), duration_s=len(g) / config.TARGET_HZ,
                         mean_speed_mps=float(np.nanmean(sp)),
                         share_stationary=float(np.mean(sp < 0.5)),
                         share_moving=float(np.mean(sp > config.MOVING_SPEED_THRESHOLD)),
                         acc_mag_std=float(g["acc_mag"].std()), gyro_mag_mean=float(g["gyro_mag"].mean())))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sig = labelled_signals()
    seg = segment_table(sig)
    labels_in_order = seg.groupby("recording_id")["label"].apply(list).to_dict()
    alternates = all(all(a != b for a, b in zip(v, v[1:])) for v in labels_in_order.values())

    X, meta = build_dataset(10.0, "orientation_invariant")
    y = meta.label.to_numpy()
    moving = meta.mean_speed > config.MOVING_SPEED_THRESHOLD
    res: dict = {}
    res["segments"] = seg.round(3).to_dict(orient="records")
    res["labels_alternate_strictly_within_each_trip"] = bool(alternates)
    res["per_label"] = {
        config.CLASS_NAMES[k]: dict(segments=int((seg.label == k).sum()),
                                    duration_s=float(seg.loc[seg.label == k, "duration_s"].sum()),
                                    max_segment_mean_speed=float(seg.loc[seg.label == k, "mean_speed_mps"].max()),
                                    min_segment_mean_speed=float(seg.loc[seg.label == k, "mean_speed_mps"].min()),
                                    time_share_moving=float(np.mean(sig.loc[sig.label == k, "speed"] > config.MOVING_SPEED_THRESHOLD)),
                                    time_share_stationary=float(np.mean(sig.loc[sig.label == k, "speed"] < 0.5)))
        for k in (0, 1)}
    res["windows_10s"] = {
        "total": int(len(meta)),
        "per_trip_and_label": {f"{r}|{config.CLASS_NAMES[l]}": int(n) for (r, l), n in meta.groupby(["recording_id", "label"]).size().items()},
        "moving_windows_per_label": {config.CLASS_NAMES[k]: int(((y == k) & moving).sum()) for k in (0, 1)},
        "moving_normal_windows_per_segment": meta[moving & (y == 0)].groupby("segment_uid").size().to_dict(),
    }
    # Univariate separability of speed vs inertial features, all windows and moving-only
    feats = ["acc_mag__std", "acc_mag__max", "jerk_mag__rms", "gyro_mag__mean", "gyro_mag__max"]
    def aucs(mask):
        out = {"mean_speed (GPS)": float(roc_auc_score(y[mask], meta.mean_speed[mask]))}
        for f in feats:
            out[f] = float(roc_auc_score(y[mask], X.loc[mask, f]))
        return out
    res["univariate_auc_all_windows"] = aucs(np.ones(len(y), bool))
    res["univariate_auc_moving_windows"] = aucs(moving.to_numpy())
    # How strongly do the inertial features encode speed itself?
    res["spearman_with_speed"] = {f: float(pd.Series(X[f]).corr(meta.mean_speed, method="spearman")) for f in feats}
    res["speed_is_a_model_feature"] = any("speed" in f for f in feature_extraction.feature_names("all"))
    (OUT / "nazirkar_audit.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "segments"}, indent=2, default=float))


if __name__ == "__main__":
    main()
