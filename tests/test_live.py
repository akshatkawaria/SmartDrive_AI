"""Test fixtures only. No test data is part of a deployed drive."""
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from backend.app import live
from backend.app.main import app
from conftest import synthetic_trip
from src import predict, preprocessing, risk

URL = "/api/live/trips"
START = 1760000000000


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "DB", tmp_path / "drive.db")
    client = TestClient(app, headers={"X-Drive-Key": "a"*64})
    response = client.post(URL, json={"started_ms": START})
    assert response.status_code == 200
    return client, URL + "/" + response.json()["id"]


def payload(df, seq, elapsed):
    body = dict(seq=seq, elapsed=elapsed)
    for name, cols in (("acc", "ax ay az"), ("gyro", "gx gy gz")):
        stream = df[["t", *cols.split()]].copy()
        stream.columns = ["t", "x", "y", "z"]
        body[name] = stream.to_dict("records")
    return body


def test_rolling_restart_and_final_parity(session, bundle):
    client, path = session
    df = synthetic_trip(120.1)
    for i, (start, stop, count) in enumerate([(0, 30, 0), (30, 60, 1), (60, 90, 2), (90, 120, 3)], 1):
        batch = payload(df[(df.t >= start) & (df.t < stop)], i, stop)
        response = client.post(path+"/batches", json=batch)
        assert response.status_code == 200, response.text[:200]
        data = response.json()
        assert len(data["live"]) == count
        assert client.post(path+"/batches", json=batch).json()["live"] == data["live"]
    issued = data["live"]
    assert [(w["t_start"], w["t_end"]) for w in issued] == [(0,60),(30,90),(60,120)]
    assert all(w["issued_ms"] and 0 <= w["confidence"] <= 1 for w in issued)
    final = client.post(path+"/end",json={"elapsed":120}).json()
    assert final["started_ms"] == START and final["ended_ms"] == START+120000
    assert final["gps"] == [] and final["live"] == issued
    assert final["counts"] == [1200,1200,0]
    assert final["summary"]["analysed_duration_s"] == 120
    assert any("outside" in note for note in final["warnings"])
    streams = payload(df.iloc[:1200],1,120)
    grid, report = preprocessing.synchronize_streams(pd.DataFrame(streams["acc"]),pd.DataFrame(streams["gyro"]))
    signals, _ = predict.process_grid(grid,report)
    windows, _ = predict.predict_signals(signals,bundle)
    assert final["summary"] == predict.summarise_trip(windows,signals,bundle)
    np.testing.assert_allclose([w["prob_aggressive"] for w in final["windows"]],windows.prob_aggressive)
    assert final["summary"]["risk_index"] == risk.risk_index(windows)["score"]
    with TestClient(app,headers=client.headers) as reopened:
        assert reopened.get(path).json() == final
        assert reopened.get(URL).json()[0]["id"] == final["id"]
    assert client.post(path+"/end",json={"elapsed":123}).json() == final
    assert client.post(path+"/batches",json=batch).status_code == 409
    assert client.get(path, headers={"X-Drive-Key":"b"*64}).status_code == 404
    assert client.delete(path).status_code == 200
    assert client.get(path).status_code == 404


def test_clocks_gaps_and_duplicates(session):
    c,path=session
    df=synthetic_trip(90)
    df=df[(df.t>=1.2)&((df.t<10)|(df.t>=15))]
    body=payload(df.iloc[::-1],1,90)
    body["acc"].append(body["acc"][0])
    body["gps"]=[dict(t=18.25,lat=12.1,lon=77.5,accuracy=8)]
    result=c.post(path+"/batches",json=body).json()
    assert result["counts"]==[len(df),len(df),1]
    assert result["live"][0]["t_start"]==15
    report=c.post(path+"/end",json={"elapsed":90}).json()
    assert report["gps"]==body["gps"]
    assert report["windows"][0]["t_start"]==15
    assert report["quality"]["segments"]==2


@pytest.mark.parametrize("bad",[
    {"gps":[dict(t=1,lat=100,lon=0,accuracy=1)]},
    {"acc":[dict(x=None,y=0,z=1,t=1)]},
    {"gyro":[dict(t=-1,x=1,y=2,z=3)]},
    {"acc":[dict(t=15,x=1,y=2,z=3)]},
])
def test_invalid(session,bad):
    c,path=session
    assert c.post(path+"/batches",json=dict(seq=1,elapsed=10,**bad)).status_code==422
    assert c.get(path).json()["seq"]==0


def test_queued_android_clock_recovery(session):
    c, path = session
    df = synthetic_trip(29)
    df.t += 86400
    for seq, part in enumerate([df.iloc[:20], df.iloc[20:]], 1):
        body = payload(part, seq, part.t.max())
        body["gps"] = [dict(t=seq, lat=10, lon=20, accuracy=5)]
        for _ in range(2):
            assert c.post(path+"/batches", json=body).status_code == 200
    report = c.post(path+"/end", json={"elapsed":29}).json()
    assert report["counts"] == [len(df),len(df),2]
    assert report["motion_origin"] == 86400 and report["elapsed"] == 29
    assert report["last"][0] == pytest.approx(df.t.max()-86400)
    assert report["gps"][-1]["t"] == 2
    assert report["summary"] is None and "separate" in report["error"]


def test_phone_validation_message_and_retry(session, caplog):
    c, path = session
    body = dict(seq=1, elapsed=2, gps=[dict(t=1, lat=97.123456, lon=24.654321, accuracy=5)])
    result = c.post(path + "/batches", json=body)
    assert result.status_code == 422
    assert result.json()["detail"].startswith("gps.0.lat:")
    assert "97.123456" not in result.text + caplog.text
    assert "24.654321" not in result.text + caplog.text
    body["gps"][0]["lat"] = 10
    assert c.post(path + "/batches", json=body).json()["counts"] == [0, 0, 1]


@pytest.mark.parametrize("case",["short","missing","linear","slow"])
def test_no_false_verdict(session,case):
    c,path=session
    df=synthetic_trip(5 if case=="short" else 65,fs=5 if case=="slow" else 10,gravity=case!="linear")
    body=payload(df,1,65)
    if case=="missing":
        body["gyro"]=[]
    assert c.post(path+"/batches",json=body).status_code==200
    report=c.post(path+"/end",json={"elapsed":65}).json()
    assert not report["windows"] and not report["summary"]
    assert report["error"] or report["warnings"]
