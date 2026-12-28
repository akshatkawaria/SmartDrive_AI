from __future__ import annotations

import os
from collections import OrderedDict
from threading import Lock
from typing import Literal
import json
import uuid
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
from fastapi.staticfiles import StaticFiles
from .replay import intervals, detect_events
from .live import router as live_router

from src import config, data_loader, predict, validation

app = FastAPI(title="SmartDrive AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://smartdrive-ai-1.onrender.com",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(live_router)
app.mount("/api/figures", StaticFiles(directory=config.V2_FIGURES_DIR), name="figures")
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 25 * 1024 * 1024))
_results = OrderedDict()
_lock = Lock()
Unit = Annotated[Literal["rad/s", "deg/s"], Form()]
_bundle = None


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if not request.url.path.startswith("/api/live/trips"):
        return await request_validation_exception_handler(request, exc)
    # Return a readable error even to already-open phone tabs. Never log readings or keys.
    errors = exc.errors()
    first = errors[0]
    allowed = {
        "acc",
        "gyro",
        "gps",
        "elapsed",
        "seq",
        "started_ms",
        "x",
        "y",
        "z",
        "accuracy",
        "lat",
        "lon",
        "t",
        "header",
        "X-Drive-Key",
    }
    field = ".".join(str(k) for k in first["loc"] if isinstance(k, int) or k in allowed)
    logging.getLogger("uvicorn.error").warning(
        "Live Drive validation: %s %s (%d errors)", field, first["type"], len(errors)
    )
    return JSONResponse(
        status_code=422,
        content={"detail": f"{field or 'Drive request'}: {first['msg']}"},
    )


def _get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = predict.load_bundle()
    return _bundle


def _analyse(result, source: str, name: str, *, instructed=None) -> dict:
    trip_id = str(uuid.uuid4())
    windows = result.windows.copy()
    # Sample each continuous run separately so the display never bridges a gap.
    full = result.signals
    stride = max(1, (len(full) + 1499) // 1500)
    boundaries = full.segment.ne(full.segment.shift()) | full.segment.ne(
        full.segment.shift(-1)
    )
    signals = full.loc[boundaries | (full.index % stride == 0)]
    win_cols = [
        c
        for c in (
            "t_start",
            "t_end",
            "prob_aggressive",
            "predicted_class",
            "n_features_out_of_range",
            "confidence",
            "in_training_range",
        )
        if c in windows
    ]
    signal_cols = [
        c
        for c in (
            config.TIME_COL,
            "segment",
            *config.SENSOR_COLS,
            "a_h",
            "a_v",
            "jerk_h",
            "yaw_rate",
            "w_mag",
        )
        if c in signals
    ]

    def records(frame):
        return [
            {
                k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                for k, v in row.items()
            }
            for row in frame.to_dict("records")
        ]

    payload = {
        "trip_id": trip_id,
        "name": name,
        "prediction": result.summary["overall_prediction"],
        "summary": result.summary,
        "windows": records(windows[win_cols]),
        "intervals": intervals(windows),
        "events": records(detect_events(result)),
        "risk_note": "Experimental risk index · share of analysed time classified aggressive. Not an accident probability.",
        "signals": records(signals[signal_cols]),
        "warnings": (result.validation.warnings if result.validation else [])
        + result.summary.get("notes", []),
        "provenance": {
            "source": source,
            "model": result.summary["model"],
            "model_version": result.summary["model_version"],
            "pipeline_version": result.summary["pipeline_version"],
            "gravity": result.preprocessing_report["accel_includes_gravity"],
            "gps_used_for_model": False,
        },
    }
    payload["provenance"].update(
        instructed_behaviour=instructed,
        axes="reconstructed" if instructed else "phone",
        filtered=True,
    )
    payload["warnings"].append(
        "Urban driving is unvalidated. Training covered motorway and secondary roads only."
    )
    if source.startswith("unlabelled"):
        payload["warnings"].insert(
            0,
            "Unlabelled Wawage demo. This prediction is unreliable and cannot establish how the driver drove.",
        )
    with _lock:
        _results[trip_id] = payload
        if len(_results) > 16:
            _results.popitem(last=False)
    return payload


def _read_upload(file: UploadFile) -> bytes:
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(400, "Upload a CSV file.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413,
            f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    return data


def _failure(exc: Exception):
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, predict.ModelLoadError):
        raise HTTPException(503, "The trained model is unavailable.") from None
    if isinstance(exc, (data_loader.DataFormatError, validation.TripValidationError)):
        if "no gravity component" in str(exc):
            raise HTTPException(
                422,
                "Use raw acceleration including gravity. Linear-only data cannot be classified.",
            ) from None
        raise HTTPException(422, str(exc)) from None
    if isinstance(exc, (ValueError, IndexError, OverflowError, KeyError)):
        raise HTTPException(
            422, "Check CSV columns, numeric readings and timestamp alignment."
        ) from None
    raise HTTPException(
        500, "Trip analysis failed. Check the recording format and try again."
    ) from None


@app.get("/api/health")
def health():
    try:
        bundle = _get_bundle()
        return {
            "status": "ok",
            "model_available": True,
            "model": bundle["algorithm"],
            "model_version": bundle.get("model_version"),
        }
    except predict.ModelLoadError:
        return {"status": "degraded", "model_available": False}


@app.get("/api/model-info")
def model_info():
    try:
        card = (
            json.loads(config.MODEL_CARD_PATH.read_text())
            if config.MODEL_CARD_PATH.exists()
            else {}
        )
        bundle = _get_bundle()
        return {
            "algorithm": bundle["algorithm"],
            "version": bundle.get("model_version"),
            "pipeline_version": bundle.get("pipeline_version"),
            "metrics": card.get("metrics", {}),
        }
    except predict.ModelLoadError as exc:
        raise HTTPException(503, "The trained model is unavailable.") from exc


@app.post("/api/analyze/demo")
def analyze_demo(name: str = "Field session Driver-1 (Wawage 2022, unlabelled)"):
    demos = {
        "Driver-1": "wawage_driver-1.csv",
        "Driver-4": "wawage_driver-4.csv",
        "Driver-6": "wawage_driver-6.csv",
    }
    fname = next(
        (
            v
            for k, v in demos.items()
            if name in (k, f"Field session {k} (Wawage 2022, unlabelled)")
        ),
        None,
    )
    if not fname or not (config.DEMO_DIR / fname).is_file():
        raise HTTPException(
            404, "That demo recording is not available in this installation."
        )
    try:
        df = data_loader.read_trip_csv(config.DEMO_DIR / fname)
        res = predict.predict_trip(df, _get_bundle())
        return _analyse(res, "unlabelled demo recording", name)
    except Exception as exc:
        _failure(exc)


@app.get("/api/uah/trips")
def uah_trips():
    try:
        trips = data_loader.list_uah_trips()
    except (OSError, ValueError):
        return {"available": False, "trips": []}
    if trips.empty:
        return {"available": False, "trips": []}
    rows = trips[trips.behaviour.isin(["NORMAL", "AGGRESSIVE"])][
        ["trip_id", "behaviour", "driver", "road"]
    ]
    return {"available": True, "trips": rows.to_dict("records")}


@app.post("/api/analyze/uah/{trip_id}")
def analyze_uah(trip_id: str):
    try:
        trips = data_loader.list_uah_trips()
        if trips.empty:
            raise HTTPException(404, "No licensed trips installed.")
        match = trips[trips.trip_id == trip_id]
        if match.empty:
            raise HTTPException(
                404, "That licensed UAH-DriveSet trip is not available."
            )
        row = match.iloc[0]
        if row.behaviour not in {"NORMAL", "AGGRESSIVE"}:
            raise HTTPException(
                422, "Only Normal and Aggressive UAH trips are supported by this model."
            )
        raw = data_loader.load_uah_trip(row.path)
        canonical = data_loader.uah_to_canonical(raw)
        res = predict.predict_trip(
            canonical[[config.TIME_COL, *config.SENSOR_COLS]],
            _get_bundle(),
            accel="raw",
        )
        try:
            route = data_loader.load_uah_gps(row.path)
            route["t"] -= float(raw.t.iloc[0])
        except (OSError, ValueError):
            route = pd.DataFrame(columns=["t", "lat", "lon", "speed_kmh"])
        payload = _analyse(
            res,
            "licensed UAH-DriveSet trip",
            f"UAH-DriveSet {trip_id}",
            instructed=row.behaviour.title(),
        )
        payload["route"] = [
            {k: (None if pd.isna(v) else float(v)) for k, v in r.items()}
            for r in route[[config.TIME_COL, "lat", "lon", "speed_kmh"]].to_dict(
                "records"
            )
        ]
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        _failure(exc)


@app.post("/api/analyze/upload")
def analyze_upload(file: Annotated[UploadFile, File()], gyro_unit: Unit = "rad/s"):
    raw = _read_upload(file)
    try:
        df = data_loader.read_trip_csv(data_loader.read_text_upload(raw))
        vrep = validation.require_valid(df)
        try:
            res = predict.predict_trip(
                df, _get_bundle(), gyro_unit=gyro_unit, validate=False
            )
        except validation.TripValidationError as exc:
            if vrep.warnings and "gravity" not in str(exc):
                raise HTTPException(422, " ".join([*vrep.warnings, str(exc)])) from None
            raise
        res.validation = vrep
        return _analyse(res, "single CSV upload", file.filename or "Uploaded trip")
    except Exception as exc:
        _failure(exc)


@app.post("/api/analyze/sensor-record")
def analyze_sensor_record(
    accelerometer: Annotated[UploadFile, File()],
    gyroscope: Annotated[UploadFile, File()],
    gyro_unit: Unit = "rad/s",
):
    acc, gyr = _read_upload(accelerometer), _read_upload(gyroscope)
    try:
        res = predict.predict_sensor_record(
            data_loader.read_text_upload(acc),
            data_loader.read_text_upload(gyr),
            _get_bundle(),
            gyro_unit=gyro_unit,
        )
        return _analyse(
            res, "Sensor Record pair", accelerometer.filename or "Sensor Record trip"
        )
    except Exception as exc:
        _failure(exc)


@app.get("/api/results/{trip_id}")
def get_result(trip_id: str):
    with _lock:
        result = _results.get(trip_id)
    if result is None:
        raise HTTPException(404, "Trip result not found in this application session.")
    return result
