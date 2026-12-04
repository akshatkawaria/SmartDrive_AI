import numpy as np
import pandas as pd
import pytest
from scipy import stats as sstats

from conftest import needs_labelled, synthetic_trip
from src import feature_extraction as fe, signal_processing as sp, windowing as wd


def _signals(duration=60):
    return sp.process_frame(synthetic_trip(duration).assign(segment=0))


def test_window_config_sizes():
    for w, n in [(2, 20), (3, 30), (5, 50), (10, 100)]:
        c = wd.WindowConfig(w)
        assert c.size == n and c.step == n // 2


def test_window_bounds_complete_only():
    assert wd.window_bounds(10, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert wd.window_bounds(3, 4, 2) == []


def test_windows_never_cross_segments_or_labels():
    df = _signals(40)
    df["segment"] = (df.t >= 20).astype(int)
    df["label"] = (df.t >= 13).astype(int)          # label changes inside segment 0
    df["segment_uid"] = df.segment.astype(str) + "_" + df.label.astype(str)
    win = wd.make_windows(df, wd.WindowConfig(2), ["segment", "segment_uid"])
    for _, r in win.iterrows():
        part = df.iloc[r.row_start:r.row_end]
        assert part.segment.nunique() == 1 and part.label.nunique() == 1
        assert r.n_samples == 20
    assert {"t_start", "t_end", "label", "label_provenance"}.issubset(win.columns)


def test_too_short_recording_gives_no_windows():
    win = wd.make_windows(_signals(1.0), wd.WindowConfig(2), ["segment"])
    assert win.empty


def test_feature_values_match_definitions():
    df = _signals(30)
    win = wd.make_windows(df, wd.WindowConfig(5), ["segment"])
    X = fe.extract_features(df, win, "all")
    x = df.acc_mag.to_numpy()[win.row_start[0]:win.row_end[0]]
    r = X.iloc[0]
    assert np.isclose(r["acc_mag__mean"], x.mean())
    assert np.isclose(r["acc_mag__std"], x.std())                      # population std
    assert np.isclose(r["acc_mag__rms"], np.sqrt((x ** 2).mean()))
    assert np.isclose(r["acc_mag__iqr"], np.percentile(x, 75) - np.percentile(x, 25))
    assert np.isclose(r["acc_mag__skew"], sstats.skew(x))
    assert np.isclose(r["acc_mag__kurt"], sstats.kurtosis(x))
    assert np.isclose(r["acc_mag__energy"], r["acc_mag__rms"] ** 2)
    a = df[["ax", "ay", "az"]].to_numpy()[win.row_start[0]:win.row_end[0]]
    assert np.isclose(r["acc__sma"], np.abs(a).sum(axis=1).mean())


def test_feature_order_is_fixed_and_documented():
    names = fe.feature_names("all")
    assert len(names) == 110 and len(set(names)) == 110
    assert fe.feature_names("orientation_invariant") == [n for n in names if n.split("__")[0] in fe.MAGNITUDE_SIGNALS]
    df = _signals(30)
    win = wd.make_windows(df, wd.WindowConfig(3), ["segment"])
    assert list(fe.extract_features(df, win, "orientation_invariant").columns) == fe.feature_names("orientation_invariant")
    doc = fe.feature_documentation()
    assert doc.feature.tolist() == names and doc.formula.notna().all()


def test_constant_window_has_finite_features():
    df = _signals(10)
    for c in ["ax", "ay", "az", "gx", "gy", "gz", "acc_mag", "gyro_mag", "jerk_mag"]:
        df[c] = 0.5
    win = wd.make_windows(df, wd.WindowConfig(2), ["segment"])
    X = fe.extract_features(df, win, "all")
    assert np.isfinite(X.to_numpy()).all()
    assert (X["acc_mag__skew"] == 0).all() and (X["acc_mag__std"] == 0).all()


def test_orientation_invariance_of_magnitude_features():
    df = synthetic_trip(30).assign(segment=0)
    theta = 0.7
    R = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    rot = df.copy()
    rot[["ax", "ay", "az"]] = df[["ax", "ay", "az"]].to_numpy() @ R.T
    rot[["gx", "gy", "gz"]] = df[["gx", "gy", "gz"]].to_numpy() @ R.T
    a, b = sp.process_frame(df), sp.process_frame(rot)
    win = wd.make_windows(a, wd.WindowConfig(5), ["segment"])
    np.testing.assert_allclose(fe.extract_features(a, win, "orientation_invariant"),
                               fe.extract_features(b, win, "orientation_invariant"), atol=1e-8)


def test_non_finite_signal_rejected():
    df = _signals(10)
    df.loc[3, "acc_mag"] = np.nan
    win = wd.make_windows(df, wd.WindowConfig(2), ["segment"])
    with pytest.raises(ValueError, match="non-finite"):
        fe.extract_features(df, win, "orientation_invariant")


@needs_labelled
def test_training_windows_are_group_disjoint_across_trips():
    from src.train import build_dataset
    X, meta = build_dataset(5, "orientation_invariant")
    seg_trips = meta.groupby("segment_uid").recording_id.nunique()
    assert (seg_trips == 1).all()                    # no segment spans the train/test split
    assert len(X) == len(meta) and np.isfinite(X.to_numpy()).all()
