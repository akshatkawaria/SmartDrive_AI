import io

import joblib
import numpy as np
import pandas as pd
import pytest

from conftest import HAS_MODEL, needs_labelled, needs_model, needs_uah, synthetic_trip, to_upload_csv
from src import config, data_loader, predict, risk, validation
from src.predict import ModelLoadError


# --------------------------------------------------------------------------- validation
def test_validation_accepts_good_trip(trip_df):
    rep = validation.validate_trip(trip_df)
    assert rep.ok and rep.stats["estimated_hz"] == pytest.approx(10, rel=0.01)
    assert rep.stats["duration_s"] == pytest.approx(179.9)


def test_validation_too_few_readings():
    rep = validation.validate_trip(synthetic_trip(5))
    assert not rep.ok and any("at least" in e for e in rep.errors)


def test_validation_missing_columns():
    rep = validation.validate_trip(pd.DataFrame({"t": [0, 1]}))
    assert not rep.ok and "Missing required columns" in rep.errors[0]


def test_validation_missing_timestamps():
    df = synthetic_trip(30)
    df["t"] = np.nan
    assert not validation.validate_trip(df).ok


def test_validation_non_numeric_and_partial_missing():
    df = synthetic_trip(30)
    df.loc[5:9, "ax"] = np.nan
    rep = validation.validate_trip(df)
    assert rep.ok and any("missing or non-numeric" in w for w in rep.warnings)


def test_validation_irregular_sampling_and_gaps():
    rng = np.random.default_rng(3)
    df = synthetic_trip(60, fs=50)
    df = df.iloc[np.sort(rng.choice(len(df), 1500, replace=False))]
    df = df[(df.t < 20) | (df.t > 23)]
    rep = validation.validate_trip(df)
    assert rep.ok
    assert any("gaps longer" in w for w in rep.warnings)


def test_validation_low_sampling_rate_is_error():
    rep = validation.validate_trip(synthetic_trip(60, fs=2))
    assert not rep.ok and any("Sampling rate" in e for e in rep.errors)


def test_validation_constant_values_warn():
    df = synthetic_trip(30)
    df[config.SENSOR_COLS] = 1.0
    assert any("constant" in w for w in validation.validate_trip(df).warnings)


def test_require_valid_raises():
    with pytest.raises(validation.TripValidationError):
        validation.require_valid(synthetic_trip(3))


# --------------------------------------------------------------------------- risk index
def _windows(probs, size=20, step=10):
    return pd.DataFrame(dict(row_start=np.arange(len(probs)) * step, row_end=np.arange(len(probs)) * step + size,
                             t_start=np.arange(len(probs)) * step / 10.0, prob_aggressive=probs))


def test_risk_bounds_and_bands():
    assert risk.risk_index(_windows([0.0] * 5))["score"] == 0
    assert risk.risk_index(_windows([1.0] * 5))["score"] == 100
    assert risk.band(10) == "Low" and risk.band(30) == "Moderate" and risk.band(60) == "High"
    assert risk.band(90) == "Very High"


def test_risk_counts_time_not_windows():
    # 3 overlapping windows; only the last is aggressive. Covered time = 4 s; aggressive-only
    # time is the last 1 s (the shared second averages 0.5 -> counted aggressive) -> 2 s / 4 s.
    r = risk.risk_index(_windows([0.0, 0.0, 1.0]))
    assert r["covered_s"] == 4.0
    assert r["score"] == pytest.approx(50.0)
    assert r["naive_window_score"] == pytest.approx(33.3, abs=0.1)


def test_risk_empty():
    assert risk.risk_index(_windows([]))["band"] == "Unavailable"


# --------------------------------------------------------------------------- model loading
def test_missing_model_file(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        predict.load_bundle(tmp_path / "nope.joblib")


def test_corrupted_model_file(tmp_path):
    p = tmp_path / "bad.joblib"
    p.write_bytes(b"this is not a pickle")
    with pytest.raises(ModelLoadError, match="corrupted"):
        predict.load_bundle(p)


def test_wrong_object_in_model_file(tmp_path):
    p = tmp_path / "other.joblib"
    joblib.dump({"hello": 1}, p)
    with pytest.raises(ModelLoadError, match="not a SmartDrive"):
        predict.load_bundle(p)


@needs_model
def test_bundle_contents(bundle):
    for k in ["model_version", "trained_at", "dataset", "training_config", "preprocessing_config",
              "window_config", "metrics", "feature_names"]:
        assert k in bundle
    assert bundle["class_names"] == {0: "Normal", 1: "Aggressive"}


# --------------------------------------------------------------------------- prediction
@needs_model
def test_prediction_output_structure(bundle, trip_df):
    res = predict.predict_trip(trip_df, bundle)
    w = res.windows
    assert {"t_start", "t_end", "prob_aggressive", "predicted_class", "confidence"}.issubset(w.columns)
    assert w.prob_aggressive.between(0, 1).all() and (w.confidence >= 0.5).all()
    assert list(res.features.columns) == bundle["feature_names"]
    assert res.summary["n_windows"] == len(w)
    assert 0 <= res.summary["risk_index"] <= 100


@needs_model
def test_prediction_is_deterministic(bundle, trip_df):
    a = predict.predict_trip(trip_df, bundle).windows.prob_aggressive
    b = predict.predict_trip(trip_df, bundle).windows.prob_aggressive
    np.testing.assert_array_equal(a, b)


@needs_model
def test_gyro_degree_input_matches_radian_input(bundle, trip_df):
    deg = trip_df.copy()
    deg[config.GYRO_COLS] = np.degrees(deg[config.GYRO_COLS])
    a = predict.predict_trip(trip_df, bundle).windows.prob_aggressive
    b = predict.predict_trip(deg, bundle, gyro_unit="deg/s").windows.prob_aggressive
    np.testing.assert_allclose(a, b, atol=1e-9)


@needs_model
def test_too_short_trip_rejected(bundle):
    with pytest.raises(validation.TripValidationError):
        predict.predict_trip(synthetic_trip(5), bundle)


@needs_model
def test_cli_and_gui_paths_agree(bundle, tmp_path, capsys):
    """The CLI reads a file path; the app reads uploaded bytes. Both must give identical output."""
    import json
    p = to_upload_csv(synthetic_trip(90, seed=7), tmp_path / "trip.csv")
    out = tmp_path / "w.csv"
    predict.main([str(p), "--out", str(out)])
    cli_summary = json.loads(capsys.readouterr().out)
    cli_windows = pd.read_csv(out)
    # GUI path: bytes -> text buffer -> read_trip_csv -> predict_trip
    gui = predict.predict_trip(data_loader.read_trip_csv(data_loader.read_text_upload(p.read_bytes())), bundle)
    np.testing.assert_allclose(cli_windows.prob_aggressive, gui.windows.prob_aggressive, rtol=1e-9)
    assert cli_summary["risk_index"] == gui.summary["risk_index"]


@needs_model
@needs_uah
def test_uah_trip_through_upload_path_reproduces_training_features(bundle):
    """A UAH trip analysed like an upload yields exactly the training features (one shared code path)."""
    from src import uah_pipeline
    w = bundle["window_config"]["window_s"]
    X_train, meta = uah_pipeline.window_dataset(w)
    tid = meta.trip_id.iloc[0]
    row = data_loader.list_uah_trips().set_index("trip_id").loc[tid]
    canon = data_loader.uah_to_canonical(data_loader.load_uah_trip(row.path))
    res = predict.predict_trip(canon[[config.TIME_COL, *config.SENSOR_COLS]], bundle, accel="raw", validate=False)
    a = X_train[meta.trip_id == tid][bundle["feature_names"]].reset_index(drop=True)
    b = res.features.reset_index(drop=True)
    assert len(a) == len(b)
    np.testing.assert_allclose(a.values, b.values, rtol=1e-6, atol=1e-9)


@needs_model
def test_linear_only_accelerometer_is_refused_with_explanation(bundle):
    with pytest.raises(validation.TripValidationError, match="gravity"):
        predict.predict_trip(synthetic_trip(gravity=False), bundle)


@needs_model
def test_cli_refuses_invalid_trip_with_message_not_traceback(tmp_path):
    p = to_upload_csv(synthetic_trip(gravity=False), tmp_path / "linear.csv")
    with pytest.raises(SystemExit) as e:
        predict.main([str(p)])
    assert str(e.value).startswith("Trip refused:") and "gravity" in str(e.value)


def test_legacy_bundle_still_loads():
    if not config.LEGACY_MODEL_BUNDLE_PATH.exists():
        pytest.skip("legacy bundle absent")
    b = predict.load_bundle(config.LEGACY_MODEL_BUNDLE_PATH)
    assert b.get("pipeline_version", 1) == 1 and len(b["feature_names"]) == 36


@needs_model
def test_deployed_bundle_is_pipeline_v2(bundle):
    assert bundle["pipeline_version"] == 2
    assert all("speed" not in f for f in bundle["feature_names"])
    assert bundle["dataset"]["name"] == "UAH-DriveSet"


@needs_model
def test_explain_window_returns_ranked_features(bundle, trip_df):
    res = predict.predict_trip(trip_df, bundle)
    top = predict.explain_window(bundle, res.features, 0)
    assert len(top) == 3 and all(n in bundle["feature_names"] for n, _ in top)
    assert abs(top[0][1]) >= abs(top[-1][1])
