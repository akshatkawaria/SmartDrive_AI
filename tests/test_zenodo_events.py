"""Zenodo Driving Events Dataset: loader, synchronisation, features, protocol, and the Nazirkar re-check."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import config, event_experiment as ex, zenodo_events as ze
from src.data_loader import DataFormatError

HAS_ZENODO = ze.available()
needs_zenodo = pytest.mark.skipif(not HAS_ZENODO, reason="Zenodo Driving Events Dataset not downloaded")
RESULTS = config.EVENTS_REPORTS_DIR / "results.json"


# --------------------------------------------------------------------------- synthetic unit tests
def test_resample_uniform_recovers_slow_signal_from_jittered_400hz():
    rng = np.random.default_rng(0)
    t = np.cumsum(np.full(4000, 0.0025) + rng.uniform(-2e-4, 2e-4, 4000))
    x = np.sin(2 * np.pi * 0.3 * t)
    grid = np.arange(1.0, t[-1] - 1.0, 1 / ze.EVENT_FS)
    y = ze.resample_uniform(t, x + 0.05 * rng.standard_normal(len(t)), grid)[:, 0]
    assert np.max(np.abs(y - np.sin(2 * np.pi * 0.3 * grid))) < 0.05


def test_resample_rejects_non_increasing_time():
    with pytest.raises(DataFormatError):
        ze.resample_uniform(np.array([0.0, 0.1, 0.1, 0.2]), np.zeros(4), np.array([0.05]))


def _events_csv(tmp_path, rows):
    p = tmp_path / "Labeled_events_9.csv"
    pd.DataFrame(rows, columns=["start", "end", "event", "target", "timesync", "sample"]).to_csv(p, index=False)
    return p


def test_event_names_are_checked_against_target_codes(tmp_path):
    ok = _events_csv(tmp_path, [[1, 3, "evento não agressivo", 0, 4.9, 0], [5, 7, "aggressive lane change to the right ", 3, 4.9, 1]])
    ev = ze.read_events(ok, 9)
    assert ev.target.tolist() == [0, 3] and ev.name_was_normalised.all()
    bad = _events_csv(tmp_path, [[1, 3, "aggressive braking", 5, 4.9, 0]])
    with pytest.raises(DataFormatError, match="disagree"):
        ze.read_events(bad, 9)


def test_identify_axes_on_synthetic_vehicle_frame():
    fs = ze.EVENT_FS
    t = np.arange(0, 600, 1 / fs)
    rng = np.random.default_rng(1)
    yaw = 0.3 * np.sin(2 * np.pi * t / 40)
    frame = pd.DataFrame({"t": t, "ax": 1.0 * np.sin(2 * np.pi * t / 25), "ay": 8.0 * yaw + 0.1 * rng.standard_normal(len(t)),
                          "az": 0.4 * rng.standard_normal(len(t)), "gx": 0.02 * rng.standard_normal(len(t)),
                          "gy": 0.02 * rng.standard_normal(len(t)), "gz": yaw})
    ax = ze.identify_axes(frame, fs)
    assert (ax["yaw_axis"], ax["vertical_axis"], ax["lateral_axis"], ax["longitudinal_axis"]) == ("z", "z", "y", "x")


def test_event_features_use_only_the_annotated_interval():
    fs = ze.EVENT_FS
    t = np.arange(0, 20, 1 / fs)
    gz = np.where((t >= 5) & (t <= 8), 0.5, 0.0)        # a left turn inside [5, 8] s only
    fr = pd.DataFrame({"t": t, "ax": 0.0, "ay": 0.0, "az": 0.0, "gx": 0.0, "gy": 0.0, "gz": gz})
    ev = pd.DataFrame({"trip": ["s", "s"], "event_id": ["a", "b"], "target": [2, 0], "t_start": [5.0, 12.0], "t_end": [8.0, 15.0]})
    f = ze.extract_event_features({"s": fr}, ev).set_index("event_id")
    assert f.loc["a", "yaw__mean"] == pytest.approx(0.5)
    assert f.loc["a", "yaw__heading_change"] == pytest.approx(0.5 * len(t[(t >= 5) & (t <= 8)]) / fs)
    assert f.loc["b", "w_mag__max"] == 0.0


def test_leave_one_trip_out_splits_are_trip_disjoint_and_cover_everything():
    g = np.array(["a"] * 5 + ["b"] * 4 + ["c"] * 3)
    seen = []
    for tr, te in ex.logo_splits(g):
        assert set(g[tr]).isdisjoint(set(g[te])) and len(set(g[te])) == 1
        seen.extend(te)
    assert sorted(seen) == list(range(len(g)))


def test_label_plausibility_flags_wrong_turn_direction():
    feat = pd.DataFrame({"event_id": ["r1", "r2"], "target": [1, 1], "yaw__heading_change": [-1.0, 1.0],
                         "yaw__first_half_mean": [-0.3, 0.3], "a_lon__mean": [0.0, 0.0]})
    p = ze.label_plausibility(feat).set_index("target")
    assert p.loc[1, "consistent"] == 1 and p.loc[1, "inconsistent_ids"] == "r2"


def test_metrics_aggregate_view_is_derived_not_trained():
    m = ex.metrics([0, 1, 2, 0], [0, 2, 2, 1], ze.CLASS_ORDER)
    assert m["aggregated_aggressive_vs_non"]["recall_aggressive"] == 1.0
    assert m["aggregated_aggressive_vs_non"]["recall_non_aggressive"] == 0.5
    assert len(m["confusion"]) == 7


# --------------------------------------------------------------------------- real data
@needs_zenodo
def test_zenodo_files_match_published_md5():
    assert all(ze.verify_checksums().values())


@needs_zenodo
def test_zenodo_events_counts_and_synchronisation():
    frames, events, info = ze.load_zenodo()
    assert len(events) == 169
    assert events.target.value_counts().sort_index().tolist() == [26, 25, 23, 29, 22, 21, 23]
    assert events.groupby("trip").size().tolist() == [73, 38, 58]
    t3 = set(events.loc[events.trip == "zenodo_3", "target"])
    assert 2 not in t3 and 4 not in t3                      # trip 3: no left turns, no braking
    assert (info.events_overlapping == 0).all() and (info.max_gap_s < 0.05).all()
    for trip, fr in frames.items():
        assert np.allclose(np.diff(fr.t), 1 / ze.EVENT_FS)
        a = ze.identify_axes(fr)
        assert (a["yaw_axis"], a["vertical_axis"], a["lateral_axis"]) == ("z", "z", "y")
        scan = ze.alignment_lag_scan(fr, events[events.trip == trip])
        assert abs(scan.lag_s[scan.mean_w_mag_in_events.idxmax()]) <= 0.5   # timesync already applied


@pytest.mark.skipif(not RESULTS.exists(), reason="run python -m src.event_experiment first")
def test_saved_event_results_are_consistent():
    r = json.loads(RESULTS.read_text())
    m = r["main"]["pooled"]
    assert m["n"] == 169 and np.array(m["confusion"]).sum() == 169
    assert m["macro_f1"] > r["permutation_test"]["null_max"] > r["majority_baseline"]["macro_f1"]
    assert {f["held_out"] for f in r["main"]["folds"]} == {"zenodo_1", "zenodo_2", "zenodo_3"}
    preds = pd.read_csv(config.EVENTS_REPORTS_DIR / "loto_predictions.csv")
    assert (preds.target == preds.predicted).mean() == pytest.approx(m["accuracy"])
    c = r["cross_dataset_ferreira"]
    if "compatible" in c:
        assert c["compatible"] is False and "NOT compatible" in c["decision"]


def test_event_experiment_never_writes_the_deployed_model():
    src = (config.ROOT / "src" / "event_experiment.py").read_text(encoding="utf-8") + \
          (config.ROOT / "src" / "zenodo_events.py").read_text(encoding="utf-8")
    assert "MODEL_BUNDLE_PATH" not in src and "smartdrive_model" not in src.replace("``models/smartdrive_model.joblib``", "")


@pytest.mark.skipif(not (config.NAZIRKAR_USER_COPY_DIR / "3_FinalDatasetCsv.csv").exists(), reason="no user copy of Nazirkar")
def test_nazirkar_user_copy_is_identical_to_mendeley_release():
    manifest = json.loads((config.NAZIRKAR_CANONICAL_DIR / "mendeley_file_manifest.json").read_text())
    for m in manifest:
        p = config.NAZIRKAR_USER_COPY_DIR / m["filename"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == m["content_details"]["sha256_hash"]
