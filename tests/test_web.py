"""Website tests: every page and API route answers, uploads are validated, and the website gives
exactly the same result as the command-line tool."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest

from conftest import needs_model, needs_uah, synthetic_trip
from src import config, data_loader, predict

DEMO_CSV = config.DEMO_DIR / "wawage_driver-1.csv"
needs_demo = pytest.mark.skipif(not DEMO_CSV.exists(), reason="demo trips missing")


def _csv_bytes(df) -> bytes:
    out = df.rename(columns={"t": "time_s", "ax": "acc_x", "ay": "acc_y", "az": "acc_z",
                             "gx": "gyro_x", "gy": "gyro_y", "gz": "gyro_z"})
    return out.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def svc():
    from web import service
    return service


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from web.server import app
    return TestClient(app)


# ------------------------------------------------------------------------------ pages and API
@pytest.mark.parametrize("path", ["/", "/analyse", "/evaluation", "/data"])
def test_pages_are_served(client, path):
    r = client.get(path)
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "<title>" in r.text and "/static/site.css" in r.text


def test_static_assets_are_served(client):
    for f in ["site.css", "tokens.css", "base.css", "common.js", "cloud.js", "landing.js", "analyse.js",
              "evaluation.js", "data.js", "favicon.svg"]:
        assert client.get(f"/static/{f}").status_code == 200, f


@needs_model
@needs_demo
@pytest.mark.parametrize("path", ["/api/meta", "/api/landing", "/api/hero-cloud", "/api/evaluation", "/api/data"])
def test_api_routes_answer_with_json(client, path):
    r = client.get(path)
    assert r.status_code == 200, r.text
    json.dumps(r.json(), allow_nan=False)                 # strict JSON: no NaN or inf leaks out


@needs_model
@needs_demo
def test_hero_cloud_is_a_real_trip(client):
    d = client.get("/api/hero-cloud").json()
    assert len(d["points"]) > 5000 and "CC BY 4.0" in d["source"]
    t, f, e, _ = np.array(d["points"]).T
    assert t.min() >= 0 and t.max() <= 1 and f.max() <= 1 and 0 <= e.min() <= e.max() <= 1


@needs_model
@needs_demo
def test_demo_trip_through_api_and_explanation(client):
    meta = client.get("/api/meta").json()
    label = next(d for d in meta["demo_trips"] if "Driver-1" in d)
    r = client.post("/api/analyse", data={"source": "demo", "demo": label})
    assert r.status_code == 200, r.text
    trip = r.json()
    assert trip["error"] is None and trip["result"]["summary"]["n_windows"] >= 1
    assert {"windows", "signals", "events", "episodes", "features_vs_training"} <= set(trip["result"])
    x = client.get(f"/api/trips/{trip['id']}/windows/0/explain")
    assert x.status_code == 200 and len(x.json()["contributions"]) == 6
    assert client.get(f"/api/trips/{trip['id']}/windows/999/explain").status_code == 404
    assert client.get("/api/trips/nope/windows/0/explain").status_code == 404


def test_api_rejects_bad_requests(client):
    assert client.post("/api/analyse", data={"source": "nope"}).status_code == 422
    assert client.post("/api/analyse", data={"source": "demo", "demo": "not a trip"}).status_code == 422
    assert client.post("/api/analyse", data={"source": "csv"}).status_code == 422
    assert client.post("/api/analyse", data={"source": "demo", "gyro_unit": "furlongs"}).status_code == 422


@needs_model
def test_api_upload_error_is_reported_not_raised(client):
    r = client.post("/api/analyse", data={"source": "csv"}, files={"file": ("bad.csv", b"time_s,acc_x,acc_y\n0,1,2\n")})
    assert r.status_code == 200 and r.json()["result"] is None
    assert "missing required columns" in r.json()["error"].lower()


# ------------------------------------------------------------------------------ upload validation
@needs_model
@pytest.mark.parametrize("payload, message", [
    (b"", "empty"),
    (b"time_s,acc_x,acc_y\n0,1,2\n", "Missing required columns"),
    (b"\xff\xfe\x00garbage", "UTF-8"),
])
def test_bad_uploads_are_rejected_with_message(svc, payload, message):
    state = svc.analyse_upload("bad.csv", payload, "rad/s", "auto")
    assert state.result is None
    assert message.lower() in state.error.lower()


@needs_model
def test_too_short_upload_is_rejected(svc):
    state = svc.analyse_upload("short.csv", _csv_bytes(synthetic_trip(5)), "rad/s", "auto")
    assert state.result is None and "at least" in state.error


@needs_model
def test_upload_without_timestamps_is_rejected(svc):
    df = synthetic_trip(30)
    df["t"] = np.nan
    state = svc.analyse_upload("no_time.csv", _csv_bytes(df), "rad/s", "auto")
    assert state.result is None and "timestamp" in state.error.lower()


@needs_model
def test_irregular_upload_warns_but_is_analysed(svc):
    df = synthetic_trip(120, fs=50)
    df = df.sample(frac=0.6, random_state=0).sort_values("t")       # irregular sampling
    state = svc.analyse_upload("irregular.csv", _csv_bytes(df), "rad/s", "auto")
    assert state.error is None and state.result is not None
    assert any("irregular" in w.lower() for w in state.report.warnings)


@needs_model
def test_constant_upload_warns(svc):
    df = synthetic_trip(60)
    for c in config.SENSOR_COLS:
        df[c] = 0.5
    state = svc.analyse_upload("constant.csv", _csv_bytes(df), "rad/s", "auto")
    assert any("constant" in w.lower() for w in state.report.warnings)


# ------------------------------------------------------------------------------ CLI == website
@needs_model
@needs_demo
def test_web_upload_matches_cli_exactly(svc, tmp_path, capsys):
    web = svc.analyse_upload(DEMO_CSV.name, DEMO_CSV.read_bytes(), "rad/s", "auto")
    out = tmp_path / "w.csv"
    predict.main([str(DEMO_CSV), "--out", str(out)])
    cli_summary = json.loads(capsys.readouterr().out)
    assert web.result.summary == cli_summary
    import pandas as pd
    cli_win = pd.read_csv(out)
    np.testing.assert_allclose(web.result.windows.prob_aggressive.to_numpy(), cli_win.prob_aggressive.to_numpy(),
                               rtol=1e-9, atol=1e-12)


@needs_model
@needs_demo
def test_demo_matches_upload_of_same_file(svc):
    label = next(k for k, v in svc.DEMO_TRIPS.items() if v[0] == DEMO_CSV.name)
    demo = svc.analyse_demo(label)
    up = svc.analyse_upload(DEMO_CSV.name, DEMO_CSV.read_bytes(), "rad/s", "auto")
    assert demo.result.summary == up.result.summary


@needs_model
def test_sensor_record_pair_upload(svc, client):
    rng = np.random.default_rng(3)
    t = np.arange(0, 150, 0.02)          # longer than one 60 s analysis window

    def record(z0):
        rows = ["Timestamp,Milliseconds,X,Y,Z"]
        for ti in t:
            x, y, z = 0.3 * np.sin(ti) + 0.05 * rng.standard_normal(), 0.05 * rng.standard_normal(), \
                z0 + 0.05 * rng.standard_normal()
            rows.append(f"00:00:{ti:06.3f},{int(ti * 1000)},{x:.5f},{y:.5f},{z:.5f}")
        return "\n".join(rows).encode()

    acc, gyr = record(9.81), record(0.0)
    state = svc.analyse_sensor_record("pair", acc, gyr, "rad/s", "auto")
    assert state.error is None, state.error
    assert state.result.preprocessing_report["accel_includes_gravity"] is True
    assert 0 <= state.result.summary["risk_index"] <= 100
    r = client.post("/api/analyse", data={"source": "pair"},
                    files={"acc_file": ("Accelerometer.csv", acc), "gyro_file": ("Gyroscope.csv", gyr)})
    assert r.status_code == 200 and r.json()["result"]["summary"] == json.loads(json.dumps(state.result.summary))


def test_text_upload_decoding_handles_bom():
    buf = data_loader.read_text_upload("\ufefftime_s,acc_x\n".encode("utf-8"))
    assert isinstance(buf, io.StringIO) and buf.read().startswith("time_s")


@needs_model
def test_linear_acceleration_upload_is_refused_by_v2_model(svc):
    """Linear (gravity-removed) acceleration cannot give the vertical/yaw signals the v2 model needs."""
    df = synthetic_trip(180, gravity=False)
    state = svc.analyse_upload("linear.csv", _csv_bytes(df), "rad/s", "linear")
    assert state.result is None and "gravity" in state.error.lower()


# ------------------------------------------------------------------------------ licensed UAH copy
@needs_model
@needs_uah
def test_uah_trip_analysis_reports_heldout_result_and_route(svc, client):
    tid = svc.uah_trips().trip_id.iloc[0]
    r = client.post("/api/analyse", data={"source": "uah", "uah": tid}).json()
    assert r["error"] is None and r["result"]["summary"]["pipeline_version"] == 2
    assert r["result"]["heldout"] is not None and r["result"]["route"]
    state = svc.analyse_uah(tid)
    route, sig = svc.trip_route(state), state.result.signals
    assert route is not None and len(route) > 100
    assert route.t.min() > -5 and abs(route.t.max() - sig.t.max()) < 30      # same clock as the signals
