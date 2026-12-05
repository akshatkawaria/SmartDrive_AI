"""GUI tests: every dashboard page renders, uploads are validated, and the GUI gives
exactly the same result as the command-line tool."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest

from conftest import ROOT, needs_model, needs_uah, synthetic_trip
from src import config, data_loader, predict

APP = str(ROOT / "app" / "dashboard.py")
DEMO_CSV = config.DEMO_DIR / "wawage_driver-1.csv"
needs_demo = pytest.mark.skipif(not DEMO_CSV.exists(), reason="demo trips missing")


def _csv_bytes(df) -> bytes:
    out = df.rename(columns={"t": "time_s", "ax": "acc_x", "ay": "acc_y", "az": "acc_z",
                             "gx": "gyro_x", "gy": "gyro_y", "gz": "gyro_z"})
    return out.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def ui():
    from app import components
    return components


# ------------------------------------------------------------------------------ page rendering
@needs_model
@needs_demo
def test_all_pages_render_without_exceptions():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    pages = at.sidebar.radio[0].options
    assert len(pages) == 8
    # analyse a demo trip first so the trip-dependent pages have content
    at.sidebar.radio[0].set_value("Upload Trip").run()
    at.selectbox[0].set_value(next(o for o in at.selectbox[0].options if "Driver-1" in o)).run()
    next(b for b in at.button if b.label == "Analyse demo trip").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["trip"].result is not None, "demo trip should be analysed"
    assert at.session_state["history"][0]["name"].startswith("Field session Driver-1")
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {[e.value for e in at.exception]}"


@needs_model
def test_trip_pages_without_trip_show_guidance():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=300).run()
    for page in ["Trip Replay", "Risk Timeline", "Sensor Lab"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
        assert any("No trip analysed yet" in m.value for m in at.markdown)


# ------------------------------------------------------------------------------ upload validation
@needs_model
@pytest.mark.parametrize("payload, message", [
    (b"", "empty"),
    (b"time_s,acc_x,acc_y\n0,1,2\n", "Missing required columns"),
    (b"\xff\xfe\x00garbage", "UTF-8"),
])
def test_bad_uploads_are_rejected_with_message(ui, payload, message):
    state = ui.analyse_upload("bad.csv", payload, "rad/s", "auto")
    assert state.result is None
    assert message.lower() in state.error.lower()


@needs_model
def test_too_short_upload_is_rejected(ui):
    state = ui.analyse_upload("short.csv", _csv_bytes(synthetic_trip(5)), "rad/s", "auto")
    assert state.result is None and "at least" in state.error


@needs_model
def test_upload_without_timestamps_is_rejected(ui):
    df = synthetic_trip(30)
    df["t"] = np.nan
    state = ui.analyse_upload("no_time.csv", _csv_bytes(df), "rad/s", "auto")
    assert state.result is None and "timestamp" in state.error.lower()


@needs_model
def test_irregular_upload_warns_but_is_analysed(ui):
    df = synthetic_trip(120, fs=50)
    df = df.sample(frac=0.6, random_state=0).sort_values("t")       # irregular sampling
    state = ui.analyse_upload("irregular.csv", _csv_bytes(df), "rad/s", "auto")
    assert state.error is None and state.result is not None
    assert any("irregular" in w.lower() for w in state.report.warnings)


@needs_model
def test_constant_upload_warns(ui):
    df = synthetic_trip(60)
    for c in config.SENSOR_COLS:
        df[c] = 0.5
    state = ui.analyse_upload("constant.csv", _csv_bytes(df), "rad/s", "auto")
    assert any("constant" in w.lower() for w in state.report.warnings)


# ------------------------------------------------------------------------------ CLI == GUI
@needs_model
@needs_demo
def test_gui_upload_matches_cli_exactly(ui, tmp_path, capsys):
    data = DEMO_CSV.read_bytes()
    gui = ui.analyse_upload(DEMO_CSV.name, data, "rad/s", "auto")
    out = tmp_path / "w.csv"
    predict.main([str(DEMO_CSV), "--out", str(out)])
    cli_summary = json.loads(capsys.readouterr().out)
    assert gui.result.summary == cli_summary
    import pandas as pd
    cli_win = pd.read_csv(out)
    np.testing.assert_allclose(gui.result.windows.prob_aggressive.to_numpy(), cli_win.prob_aggressive.to_numpy(),
                               rtol=1e-9, atol=1e-12)


@needs_model
@needs_demo
def test_gui_demo_matches_upload_of_same_file(ui):
    label = next(k for k, v in ui.DEMO_TRIPS.items() if v[0] == DEMO_CSV.name)
    demo = ui.analyse_demo(label)
    up = ui.analyse_upload(DEMO_CSV.name, DEMO_CSV.read_bytes(), "rad/s", "auto")
    assert demo.result.summary == up.result.summary


@needs_model
def test_sensor_record_pair_upload(ui):
    rng = np.random.default_rng(3)
    t = np.arange(0, 150, 0.02)          # longer than one 60 s analysis window

    def record(z0):
        rows = ["Timestamp,Milliseconds,X,Y,Z"]
        for k, ti in enumerate(t):
            x, y, z = 0.3 * np.sin(ti) + 0.05 * rng.standard_normal(), 0.05 * rng.standard_normal(), \
                z0 + 0.05 * rng.standard_normal()
            rows.append(f"00:00:{ti:06.3f},{int(ti * 1000)},{x:.5f},{y:.5f},{z:.5f}")
        return "\n".join(rows).encode()

    state = ui.analyse_sensor_record("pair", record(9.81), record(0.0), "rad/s", "auto")
    assert state.error is None, state.error
    assert state.result.preprocessing_report["accel_includes_gravity"] is True
    assert 0 <= state.result.summary["risk_index"] <= 100


def test_text_upload_decoding_handles_bom():
    buf = data_loader.read_text_upload("﻿time_s,acc_x\n".encode("utf-8"))
    assert isinstance(buf, io.StringIO) and buf.read().startswith("time_s")


@needs_model
def test_linear_acceleration_upload_is_refused_by_v2_model(ui):
    """Linear (gravity-removed) acceleration cannot give the vertical/yaw signals the v2 model needs."""
    df = synthetic_trip(180, gravity=False)
    state = ui.analyse_upload("linear.csv", _csv_bytes(df), "rad/s", "linear")
    assert state.result is None and "gravity" in state.error.lower()


@needs_model
@needs_uah
def test_uah_trip_analysis_in_app_reports_heldout_result(ui):
    trips = ui.uah_trips()
    tid = trips.trip_id.iloc[0]
    state = ui.analyse_uah(tid)
    assert state.error is None, state.error
    assert state.result.summary["pipeline_version"] == 2
    assert 0.0 <= state.result.windows.prob_aggressive.min() <= state.result.windows.prob_aggressive.max() <= 1.0


@needs_model
@needs_uah
def test_uah_trip_renders_every_page_with_route_and_events():
    """UAH trips carry GPS: the replay draws the route; every page renders without exceptions."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.sidebar.radio[0].set_value("Upload Trip").run()
    src = next(r for r in at.main.radio if "UAH-DriveSet trip" in r.options)
    src.set_value("UAH-DriveSet trip").run()
    next(b for b in at.button if b.label == "Analyse UAH trip").click().run()
    assert not at.exception, [e.value for e in at.exception]
    trip = at.session_state["trip"]
    assert trip.kind == "uah" and trip.result is not None
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {[e.value for e in at.exception]}"


@needs_model
@needs_uah
def test_route_and_events_are_derived_from_real_data(ui):
    state = ui.analyse_uah(ui.uah_trips().trip_id.iloc[0])
    route = ui.trip_route(state)
    sig = state.result.signals
    assert route is not None and len(route) > 100
    assert route.t.min() > -5 and abs(route.t.max() - sig.t.max()) < 30      # same clock as the signals
    ev = ui.detect_events(state)
    assert set(ev.kind) <= {"Strong horizontal force", "Turn", "Outside training range"}
    assert ev.t.between(sig.t.min(), sig.t.max()).all()


@needs_model
@needs_demo
def test_uploads_without_gps_have_no_route(ui):
    state = ui.analyse_demo(next(iter(ui.DEMO_TRIPS)))
    assert ui.trip_route(state) is None
