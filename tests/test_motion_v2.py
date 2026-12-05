"""Pipeline v2: physics of the motion signals, orientation invariance, dataset loaders and
leakage guarantees of the UAH window dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from conftest import needs_ferreira, needs_uah, synthetic_trip
from src import config, data_loader, motion, preprocessing, windowing

FS = config.TARGET_HZ


def _features(df: pd.DataFrame, window_s: float = 30.0) -> pd.DataFrame:
    grid, _ = preprocessing.prepare_canonical(df)
    sig = motion.process_raw_frame(grid, accel_includes_gravity=True)
    win = windowing.make_windows(sig, windowing.WindowConfig(window_s), ["segment"])
    return motion.extract_motion_features(sig, win)


def test_features_are_invariant_to_phone_orientation():
    """Rotating the phone (accelerometer and gyroscope together) must not change any feature."""
    df = synthetic_trip(180, seed=4)
    R = Rotation.from_euler("xyz", [35, -60, 120], degrees=True).as_matrix()
    rot = df.copy()
    rot[config.ACC_COLS] = df[config.ACC_COLS].to_numpy() @ R.T
    rot[config.GYRO_COLS] = df[config.GYRO_COLS].to_numpy() @ R.T
    a, b = _features(df), _features(rot)
    np.testing.assert_allclose(a.values, b.values, rtol=1e-6, atol=1e-6)


def test_vertical_vibration_is_not_horizontal_acceleration():
    t = np.arange(0, 120, 1 / FS)
    df = pd.DataFrame(dict(t=t, ax=0.0, ay=0.0, az=9.81 + 1.0 * np.sin(2 * np.pi * 1.5 * t),
                           gx=0.0, gy=0.0, gz=0.0))
    f = _features(df)
    assert f["a_v__std"].min() > 0.4          # the bumps are seen as vertical
    assert f["a_h__p95"].max() < 0.05         # ... and not as braking/cornering


def test_braking_pulse_appears_in_horizontal_acceleration():
    t = np.arange(0, 120, 1 / FS)
    pulse = -4.0 * np.exp(-0.5 * ((t - 60) / 1.0) ** 2)       # ~0.4 g braking, 2-3 s long
    df = pd.DataFrame(dict(t=t, ax=pulse, ay=0.0, az=9.81, gx=0.0, gy=0.0, gz=0.0))
    grid, _ = preprocessing.prepare_canonical(df)
    sig = motion.process_raw_frame(grid, accel_includes_gravity=True)
    peak = sig.loc[(sig.t > 58) & (sig.t < 62), "a_h"].max()
    # The 0.05 Hz gravity estimate keeps ~73 % of a 2-3 s, 4 m/s² pulse (it absorbs part of it).
    # This attenuation is measured, not hidden: see reports/methodology.md, gravity calibration.
    assert 2.6 < peak < 4.5
    assert abs(sig["a_v"]).max() < 0.5


def test_yaw_rate_is_rotation_about_gravity():
    t = np.arange(0, 60, 1 / FS)
    # phone on its side: gravity along +x; turning about the vertical shows up on gx only
    df = pd.DataFrame(dict(t=t, ax=9.81, ay=0.0, az=0.0, gx=0.3, gy=0.0, gz=0.05))
    grid, _ = preprocessing.prepare_canonical(df)
    sig = motion.process_raw_frame(grid, accel_includes_gravity=True)
    assert np.allclose(np.abs(sig.yaw_rate), 0.3, atol=1e-6)
    assert np.allclose(sig.w_mag, np.hypot(0.3, 0.05), atol=1e-6)


def test_feature_groups_partition_fusion():
    g = motion.FEATURE_GROUPS
    assert set(g["acc"]) | set(g["rot"]) == set(g["fusion"]) and not set(g["acc"]) & set(g["rot"])
    assert len(g["fusion"]) == 17 and not any("speed" in f for f in g["fusion"])


def test_uah_canonical_conversion_preserves_attitude_quantities():
    n = 600
    t = np.arange(n) / FS
    roll = -1.57 + 0.02 * np.sin(t)
    pitch = 0.05 * np.cos(0.5 * t)
    yaw = 0.2 * t
    gh = np.c_[np.sin(roll) * np.cos(pitch), -np.sin(pitch), -np.cos(roll) * np.cos(pitch)]
    frame = pd.DataFrame(dict(t=t, ax=0.0, ay=0.0, az=0.0, grav_x=gh[:, 0], grav_y=gh[:, 1], grav_z=gh[:, 2],
                              roll=roll, pitch=pitch, yaw=yaw, speed=20.0))
    c = data_loader.uah_to_canonical(frame)
    raw = c[config.ACC_COLS].to_numpy()
    w = c[config.GYRO_COLS].to_numpy()
    np.testing.assert_allclose(np.linalg.norm(raw, axis=1), data_loader.G0, rtol=1e-9)
    np.testing.assert_allclose(np.sum(w * gh, axis=1), 0.2, atol=1e-6)            # ω·ĝ = dyaw/dt
    rates = np.gradient(np.c_[roll, pitch, yaw], t, axis=0)
    np.testing.assert_allclose(np.linalg.norm(w, axis=1), np.linalg.norm(rates, axis=1), rtol=1e-9)


@needs_ferreira
def test_ferreira_event_counts_match_readme():
    evs = pd.concat([data_loader.load_ferreira_trip(t)[1] for t in data_loader.list_ferreira_trips()])
    assert len(evs) == 69 and evs.aggressive.sum() == 55 and (evs.aggressive == 0).sum() == 14
    assert (evs.t_end > evs.t_start).all()


@needs_uah
def test_uah_inventory_and_labels():
    trips = data_loader.list_uah_trips()
    assert len(trips) == 40 and trips.driver.nunique() == 6
    counts = trips.behaviour.value_counts().to_dict()
    assert counts == {"NORMAL": 17, "DROWSY": 12, "AGGRESSIVE": 11}


@needs_uah
def test_uah_windows_never_mix_trips_and_exclude_drowsy():
    from src import uah_pipeline
    X, meta = uah_pipeline.window_dataset(60.0)
    assert set(meta.behaviour) == {"NORMAL", "AGGRESSIVE"} and set(meta.label) == {0, 1}
    assert not any("speed" in c for c in X.columns)
    sig = uah_pipeline.all_signals()
    sig = sig[sig.behaviour.isin(["NORMAL", "AGGRESSIVE"])].reset_index(drop=True)
    tid = sig.trip_id.to_numpy()
    for r0, r1 in zip(meta.row_start, meta.row_end):
        assert tid[r0] == tid[r1 - 1]
    # each trip belongs to exactly one driver, so leave-one-driver-out keeps every window of a trip together
    assert meta.groupby("trip_id").driver.nunique().max() == 1


@needs_uah
def test_drowsy_windows_are_unlabelled_when_included():
    from src import uah_pipeline
    _, meta = uah_pipeline.window_dataset(60.0, include_drowsy=True)
    assert meta.loc[meta.behaviour == "DROWSY", "label"].isna().all()
