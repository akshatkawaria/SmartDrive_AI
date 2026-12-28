"""API integration coverage for the React/FastAPI application boundary."""
from __future__ import annotations

import pytest
import io
import json
import numpy as np
import pandas as pd
from conftest import needs_uah, synthetic_trip
from backend.app import main
from fastapi.testclient import TestClient

from src import config, data_loader, predict
from conftest import needs_model
from backend.app.main import app


def test_public_uah_replays_are_prediction_only():
    from scripts.export_uah_replays import OUTPUT
    from backend.app.replay import intervals

    replays = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert len(replays) == 28
    for r in replays:
        assert set(r) == {"summary", "windows", "intervals", "instruction"}
        assert r["instruction"] in ("Normal", "Aggressive")
        w = pd.DataFrame(r["windows"])
        assert set(w) == {"t_start", "t_end", "predicted_class", "confidence",
                          "prob_aggressive", "in_training_range"}
        assert w.prob_aggressive.between(0, 1).all()
        w["row_start"] = (w.t_start * config.TARGET_HZ).round().astype(int)
        w["row_end"] = (w.t_end * config.TARGET_HZ).round().astype(int)
        assert intervals(w) == r["intervals"]
        s = r["summary"]
        assert set(s) == {"overall_prediction", "mean_prob_aggressive", "n_windows",
                          "window_counts", "trip_duration_s", "analysed_duration_s",
                          "risk_index", "risk_band", "share_windows_outside_training_range", "notes"}
        assert len(w) == s["n_windows"] > 0
        assert s["overall_prediction"] == ("Aggressive" if w.prob_aggressive.mean() >= .5 else "Normal")

client = TestClient(app)


def test_health_reports_model_status():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert "model_available" in response.json()


@needs_model
def test_demo_uses_existing_prediction_pipeline():
    expected = predict.predict_trip(data_loader.read_trip_csv(config.DEMO_DIR / "wawage_driver-1.csv"), predict.load_bundle())
    response = client.post("/api/analyze/demo", params={"name": "Field session Driver-1 (Wawage 2022, unlabelled)"})
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] == expected.summary["overall_prediction"]
    assert result["summary"]["mean_prob_aggressive"] == pytest.approx(expected.summary["mean_prob_aggressive"])
    assert result["summary"]["n_windows"] == expected.summary["n_windows"]
    assert result["provenance"]["gps_used_for_model"] is False
    displayed = pd.DataFrame(result["signals"]).set_index("t")
    axes = [*config.SENSOR_COLS, "a_h", "a_v", "jerk_h", "yaw_rate", "w_mag", "segment"]
    np.testing.assert_allclose(displayed[axes], expected.signals.set_index("t").loc[displayed.index, axes])
    assert result["provenance"]["axes"] == "phone"
    assert result["provenance"]["instructed_behaviour"] is None
    assert result["trip_id"]


@needs_model
def test_invalid_csv_is_rejected():
    response = client.post("/api/analyze/upload", files={"file": ("bad.csv", b"time_s,acc_x\n0,1\n", "text/csv")})
    assert response.status_code == 422


@needs_model
def test_non_csv_upload_is_rejected():
    response = client.post("/api/analyze/upload", files={"file": ("data.txt", b"hello", "text/plain")})
    assert response.status_code == 400


@needs_model
def test_demo_result_can_be_retrieved_for_session():
    result = client.post("/api/analyze/demo", params={"name": "Driver-1"}).json()
    response = client.get(f"/api/results/{result['trip_id']}")
    assert response.status_code == 200
    assert response.json()["trip_id"] == result["trip_id"]


def test_unknown_result_returns_404():
    assert client.get("/api/results/not-a-trip").status_code == 404

DEMO_CSV = config.DEMO_DIR / "wawage_driver-1.csv"


def upload(data):
    return client.post("/api/analyze/upload", files={"file": ("trip.csv", data)})


def test_model_info(bundle):
    info = client.get("/api/model-info").json()
    assert info["version"] == bundle["model_version"]
    assert info["pipeline_version"] == 2
    assert not any("speed" in name for name in bundle["feature_names"])


@pytest.mark.parametrize("data, message", [
    (b"", "empty"), (bytes([255]), "UTF-8"),
    (b"time_s,acc_x,acc_y\n0,1,2\n", "Missing required columns"),
    (synthetic_trip(5).to_csv(index=False), "at least"),
    (synthetic_trip(90).assign(t=np.nan).to_csv(index=False), "timestamp"),
    (synthetic_trip(180,gravity=False).to_csv(index=False), "gravity"),
], ids=["empty", "encoding", "columns", "short", "timestamps", "gravity"])
def test_validation(data, message):
    response = upload(data)
    assert response.status_code in (400,422)
    assert message.lower() in response.json()["detail"].lower()


def test_size_limit(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 8)
    assert upload(b"012345678").status_code == 413


def test_constant_warning():
    df = synthetic_trip(60)
    df[config.SENSOR_COLS] = 0.5
    assert "constant" in upload(df.to_csv(index=False)).text.lower()


def test_irregular_warning():
    df = synthetic_trip(120, fs=50).sample(frac=.6, random_state=0).sort_values("t")
    result = upload(df.to_csv(index=False)).json()
    assert any("irregular" in w.lower() for w in result["warnings"])


def test_gui_upload_matches_cli_exactly(tmp_path, capsys):
    out = tmp_path / "windows.csv"
    predict.main([str(DEMO_CSV), "--out", str(out)])
    cli = json.loads(capsys.readouterr().out)
    result = upload(DEMO_CSV.read_bytes()).json()
    assert cli == result["summary"] == client.post("/api/analyze/demo").json()["summary"]
    np.testing.assert_allclose([w["prob_aggressive"] for w in result["windows"]],
                               pd.read_csv(out).prob_aggressive, rtol=1e-9, atol=1e-12)
    assert "route" not in result
    assert "experimental" in result["risk_note"].lower()
    assert "not an accident probability" in result["risk_note"].lower()
    assert any("outside" in w for w in result["warnings"])
    assert sum(i["end"]-i["start"] for i in result["intervals"]) == pytest.approx(cli["analysed_duration_s"])
    assert {"t","a_h","a_v","jerk_h","yaw_rate","w_mag"} <= result["signals"][0].keys()


@needs_uah
def test_route_and_events_are_derived_from_real_data():
    tid = client.get("/api/uah/trips").json()["trips"][0]["trip_id"]
    result = client.post("/api/analyze/uah/"+tid).json()
    assert result["summary"]["pipeline_version"] == 2
    assert all(0 <= w["prob_aggressive"] <= 1 for w in result["windows"])
    route = pd.DataFrame(result["route"])
    assert result["provenance"]["axes"] == "reconstructed"
    assert result["provenance"]["instructed_behaviour"] in ("Normal", "Aggressive")
    assert len(route)>100 and route.t.min()>-5
    assert abs(route.t.max()-result["summary"]["trip_duration_s"]) < 30
    for e in result["events"]:
        assert e["kind"] in {"Strong horizontal force", "Turn", "Outside training range"}
        assert 0 <= e["t"] <= result["summary"]["trip_duration_s"] + .1


def test_sensor_record_pair_upload():
    rng = np.random.default_rng(3)
    t = np.arange(0, 150, 0.02)          # longer than one 60 s analysis window

    def record(z0):
        rows = ["Timestamp,Milliseconds,X,Y,Z"]
        for k, ti in enumerate(t):
            x, y, z = 0.3 * np.sin(ti) + 0.05 * rng.standard_normal(), 0.05 * rng.standard_normal(), \
                z0 + 0.05 * rng.standard_normal()
            rows.append(f"00:00:{ti:06.3f},{int(ti * 1000)},{x:.5f},{y:.5f},{z:.5f}")
        return "\n".join(rows).encode()


    response = client.post("/api/analyze/sensor-record", files={
        "accelerometer": ("Accelerometer.csv",record(9.81)),
        "gyroscope": ("Gyroscope.csv",record(0.0))})
    assert response.status_code == 200, response.text
    assert response.json()["provenance"]["gravity"] is True
    assert 0 <= response.json()["summary"]["risk_index"] <= 100


def test_text_upload_decoding_handles_bom():
    buf = data_loader.read_text_upload("﻿time_s,acc_x\n".encode("utf-8"))
    assert isinstance(buf, io.StringIO) and buf.read().startswith("time_s")
