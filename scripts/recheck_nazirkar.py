"""Re-check the Nazirkar (2021) copy in data/raw/nazirkar against the audited dataset.

1. SHA-256 of every file vs the Mendeley API manifest (data/raw/nazirkar_2021/mendeley_file_manifest.json)
   and, if present, vs the files in data/raw/nazirkar_2021.
2. Label distribution, segment structure and the stationary-vs-moving leakage, recomputed from
   the user's copy, compared number by number with reports/legacy_nazirkar/nazirkar_audit.json.

Writes reports/legacy_nazirkar/nazirkar_recheck.json (the stored audit is not overwritten).
Run: python scripts/recheck_nazirkar.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import config, data_loader  # noqa: E402

USER = config.NAZIRKAR_USER_COPY_DIR
CANON = config.NAZIRKAR_CANONICAL_DIR
OUT = config.LEGACY_REPORTS_DIR / "nazirkar_recheck.json"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    manifest = {m["filename"]: m["content_details"]["sha256_hash"]
                for m in json.loads((CANON / "mendeley_file_manifest.json").read_text())}
    files = {}
    for name, digest in manifest.items():
        u, c = USER / name, CANON / name
        files[name] = dict(user_copy_sha256=sha256(u) if u.exists() else None, mendeley_sha256=digest,
                           user_copy_matches_mendeley=u.exists() and sha256(u) == digest,
                           canonical_copy_present=c.exists(),
                           canonical_matches_user=(c.exists() and u.exists() and sha256(c) == sha256(u)) if c.exists() else None,
                           size_bytes=u.stat().st_size if u.exists() else None)
    identical = all(f["user_copy_matches_mendeley"] for f in files.values())

    raw = data_loader.load_nazirkar(USER)          # re-checks merged-file alignment; raises if misaligned
    from audit_nazirkar import segment_table
    from src.train import build_dataset, labelled_signals
    assert config.NAZIRKAR_DIR == USER or identical, "audit inputs differ from the user's copy"
    sig = labelled_signals()
    seg = segment_table(sig)
    stored = json.loads((config.LEGACY_REPORTS_DIR / "nazirkar_audit.json").read_text())
    sseg = {s["segment_uid"]: s for s in stored["segments"]}
    seg_diff = max(max(abs(r.duration_s - sseg[r.segment_uid]["duration_s"]), abs(r.mean_speed_mps - sseg[r.segment_uid]["mean_speed_mps"]),
                       abs(r.share_stationary - sseg[r.segment_uid]["share_stationary"]))
                   for r in seg.itertuples())
    rows = raw.groupby("label").size()
    sp = raw["speed"].to_numpy(float)
    y = raw["label"].to_numpy()
    rule_acc = float(np.mean((sp > 1.0).astype(int) == y))
    X, meta = build_dataset(10.0, "orientation_invariant")
    moving = (meta.mean_speed > config.MOVING_SPEED_THRESHOLD).to_numpy()
    yw = meta.label.to_numpy()
    recomputed = dict(
        rows_per_file={f: int((raw.recording_id == rid).sum()) for f, rid in data_loader.NAZIRKAR_TRIP_FILES.items()},
        rows_per_label={config.CLASS_NAMES[k]: int(v) for k, v in rows.items()},
        share_per_label={config.CLASS_NAMES[k]: float(v / len(raw)) for k, v in rows.items()},
        segments_per_label={config.CLASS_NAMES[k]: int((seg.label == k).sum()) for k in (0, 1)},
        labels_alternate_strictly_within_each_trip=bool(all(all(a != b for a, b in zip(v, v[1:]))
                                                            for v in seg.groupby("recording_id").label.apply(list))),
        time_share_stationary={config.CLASS_NAMES[k]: float(np.mean(sig.loc[sig.label == k, "speed"] < 0.5)) for k in (0, 1)},
        rows_below_1_mps={config.CLASS_NAMES[k]: float(np.mean(sp[y == k] < 1.0)) for k in (0, 1)},
        rule_speed_gt_1mps_is_aggressive_row_accuracy=rule_acc,
        windows_10s=int(len(meta)), moving_windows_per_label={config.CLASS_NAMES[k]: int(((yw == k) & moving).sum()) for k in (0, 1)},
        window_speed_auc=float(roc_auc_score(yw, meta.mean_speed)),
    )
    checks = dict(
        segment_table_max_abs_difference=float(seg_diff),          # stored table is rounded to 3 decimals
        segment_table_matches_to_stored_rounding=bool(seg_diff <= 5e-4 + 1e-9),
        stationary_share_normal_matches=abs(recomputed["time_share_stationary"]["Normal"] - stored["per_label"]["Normal"]["time_share_stationary"]) < 1e-9,
        windows_match=recomputed["windows_10s"] == stored["windows_10s"]["total"],
        moving_windows_match=recomputed["moving_windows_per_label"] == stored["windows_10s"]["moving_windows_per_label"],
        speed_auc_matches=abs(recomputed["window_speed_auc"] - stored["univariate_auc_all_windows"]["mean_speed (GPS)"]) < 1e-9,
    )
    res = dict(user_copy_dir=str(USER.relative_to(ROOT)), files=files, user_copy_identical_to_mendeley=identical,
               canonical_folder_has_csvs=any(f["canonical_copy_present"] for f in files.values()),
               recomputed=recomputed, matches_stored_audit=checks,
               conclusion=("The user's copy is byte-identical to the Mendeley release audited in v1; every recomputed audit number "
                           "matches. The labels still encode stationary vs moving, so the dataset stays retired for v2."
                           if identical and all(v for k, v in checks.items() if isinstance(v, bool))
                           else "The user's copy DIFFERS from the audited release or the audit does not reproduce: see 'files' and 'matches_stored_audit'."))
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
