import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_trip
from src import config, preprocessing as pp, signal_processing as sp


def test_clean_removes_exact_repeats_and_averages_duplicate_timestamps():
    raw = pd.DataFrame(dict(t=[0.0, 0.0, 0.0, 0.1, 0.2], x=[1, 1, 3, 4, 5.0], y=0.0, z=0.0))
    clean, rep = pp.clean_sensor_stream(raw)
    assert rep.exact_repeats_removed == 1
    assert rep.duplicate_timestamps_averaged == 1
    assert clean.x.tolist() == [2.0, 4.0, 5.0]


def test_clean_counts_non_numeric():
    raw = pd.DataFrame(dict(t=[0.0, np.nan, 0.2], x=[1, 2, np.nan], y=0.0, z=0.0))
    clean, rep = pp.clean_sensor_stream(raw)
    assert rep.non_numeric_rows == 2 and len(clean) == 1


def test_resample_interpolates_small_gaps_only():
    t = np.r_[np.arange(0, 1.0, 0.1), [1.3], np.arange(3.0, 4.0, 0.1)]   # 0.3 s gap, then 1.7 s gap
    grid_t, v = pp.resample_to_grid(t, t * 2, fs=10, max_gap_s=0.5)
    assert np.isclose(grid_t[1] - grid_t[0], 0.1)
    filled = v[(grid_t > 0.95) & (grid_t < 1.25), 0]
    assert np.isfinite(filled).all()                                   # small gap filled
    assert np.isnan(v[(grid_t > 1.45) & (grid_t < 2.95), 0]).all()      # long gap left missing


def test_resample_bin_average_downsamples_irregular_input():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 10, 2000))
    grid_t, v = pp.resample_to_grid(t, np.ones_like(t), fs=10)
    assert np.allclose(v[np.isfinite(v)], 1.0)
    assert abs(len(grid_t) - 100) <= 1


def test_synchronize_uses_time_not_row_index():
    # gyroscope sampled twice as often as accelerometer: row-index merging would be wrong
    ta, tg = np.arange(0, 20, 0.02), np.arange(0, 20, 0.01)
    acc = pd.DataFrame(dict(t=ta, x=ta, y=0.0, z=9.8, session=0))
    gyr = pd.DataFrame(dict(t=tg, x=tg, y=0.0, z=0.0, session=0))
    out, rep = pp.synchronize_streams(acc, gyr, fs=10)
    np.testing.assert_allclose(out.ax.values, out.gx.values, atol=0.02)   # same time -> same value
    assert rep["valid_fraction"] > 0.99


def test_synchronize_picks_overlapping_sessions():
    rng = np.random.default_rng(0)
    noise = lambda n: 1e-3 * rng.standard_normal(n)       # real sensors are never perfectly constant
    ta, t1, t2 = np.arange(0, 30, 0.02), np.arange(0, 30, 0.02), np.arange(0, 5, 0.02)
    acc = pd.DataFrame(dict(t=ta, x=noise(len(ta)), y=0.0, z=9.8, session=0))
    g1 = pd.DataFrame(dict(t=t1, x=0.1 + noise(len(t1)), y=0.0, z=0.0, session=0))
    g2 = pd.DataFrame(dict(t=t2, x=0.2 + noise(len(t2)), y=0.0, z=0.0, session=1))
    out, rep = pp.synchronize_streams(acc, pd.concat([g1, g2]), fs=10)
    assert rep["sessions_used"]["gyroscope"] == 0
    assert np.allclose(out.gx, 0.1, atol=0.01)


def test_synchronize_no_overlap_raises():
    acc = pd.DataFrame(dict(t=np.arange(0, 5, 0.1), x=0.0, y=0.0, z=0.0))
    gyr = pd.DataFrame(dict(t=np.arange(10, 15, 0.1), x=0.0, y=0.0, z=0.0))
    with pytest.raises(ValueError, match="overlap"):
        pp.synchronize_streams(acc, gyr)


def test_gyro_unit_conversion():
    assert np.isclose(pp.gyro_to_rad_s(np.array([180.0]), "deg/s")[0], np.pi)
    with pytest.raises(ValueError):
        pp.gyro_to_rad_s(np.array([1.0]), "rpm")


def test_gravity_detection():
    assert pp.accel_includes_gravity(synthetic_trip(gravity=True))
    assert not pp.accel_includes_gravity(synthetic_trip(gravity=False))


def test_prepare_canonical_splits_at_long_gaps():
    df = synthetic_trip(60)
    df = df[(df.t < 20) | (df.t > 25)]                # remove 5 s
    out, rep = pp.prepare_canonical(df)
    assert rep["segments"] == 2
    assert out.segment.nunique() == 2


# --------------------------------------------------------------------------- signal processing
def test_lowpass_removes_high_frequency():
    fs = 10.0
    t = np.arange(0, 60, 1 / fs)
    x = np.sin(2 * np.pi * 0.2 * t) + np.sin(2 * np.pi * 4.0 * t)
    y = sp.butter_lowpass(x, 2.0, fs)
    f, pxx = sp.power_spectrum(y, fs)
    assert pxx[np.argmin(abs(f - 4.0))] < 1e-3 * pxx[np.argmin(abs(f - 0.2))]


def test_lowpass_invalid_cutoff():
    with pytest.raises(ValueError):
        sp.butter_lowpass(np.zeros(100), 6.0, 10.0)


def test_remove_gravity_recovers_dynamic_part():
    df = synthetic_trip(120, gravity=True)
    lin, g = sp.remove_gravity(df[config.ACC_COLS].to_numpy(), 10.0)
    assert abs(np.median(g[:, 2]) - 9.81) < 0.05
    assert abs(lin[:, 2].mean()) < 0.05


def test_process_frame_magnitudes_and_jerk():
    df = synthetic_trip(30).assign(segment=0)
    out = sp.process_frame(df, lowpass_cutoff_hz=None)
    np.testing.assert_allclose(out.acc_mag, np.linalg.norm(df[config.ACC_COLS], axis=1))
    np.testing.assert_allclose(out.jx.iloc[5], (df.ax.iloc[5] - df.ax.iloc[4]) * 10.0)


def test_process_frame_constant_signal_is_finite():
    df = pd.DataFrame({c: 1.0 for c in config.SENSOR_COLS}, index=range(100)).assign(t=np.arange(100) / 10, segment=0)
    out = sp.process_frame(df)
    assert np.isfinite(out[["acc_mag", "gyro_mag", "jerk_mag"]].to_numpy()).all()
    assert np.allclose(out.jerk_mag, 0, atol=1e-9)


# --------------------------------------------------------------------------- frozen (stale) values
def test_frozen_mask_flags_long_holds_only():
    t = np.arange(0, 3, 0.01)
    v = np.random.default_rng(0).standard_normal((len(t), 3))
    v[100:200] = v[100]              # 1 s hold -> stale
    v[250:260] = v[250]              # 0.1 s hold -> kept
    m = pp.frozen_mask(t, v, max_frozen_s=0.5)
    assert not m[100] and m[101:200].all()          # first sample of the hold is genuine
    assert not m[250:260].any()
    assert m.sum() == 99


def test_frozen_stretch_becomes_gap_in_canonical_frame():
    df = synthetic_trip(60)
    df.loc[(df.t >= 20) & (df.t < 30), config.SENSOR_COLS] = df.loc[df.t >= 20, config.SENSOR_COLS].iloc[0].values
    out, rep = pp.prepare_canonical(df)
    assert rep["cleaning"]["frozen_rows_removed"] > 90
    assert rep["segments"] == 2
    assert not ((out.t > 21) & (out.t < 29)).any()
