"""SmartDrive AI website: a FastAPI JSON API plus the static pages in web/static.

Run from the project root:   uvicorn web.server:app --port 8000
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.gzip import GZipMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from src import predict  # noqa: E402
from web import service  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 50 * 1024 * 1024
PAGES = {"/": "index.html", "/analyse": "analyse.html", "/evaluation": "evaluation.html", "/data": "data.html"}

app = FastAPI(title="SmartDrive AI", docs_url="/api/docs", redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _page(name: str):
    return lambda: FileResponse(STATIC / name, media_type="text/html")


for route, fname in PAGES.items():
    app.add_api_route(route, _page(fname), methods=["GET"], include_in_schema=False)


@app.exception_handler(predict.ModelLoadError)
async def _model_missing(_, exc):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    return service.meta_payload()


@app.get("/api/landing")
def landing():
    return service.landing_payload()


@app.get("/api/hero-cloud")
def hero_cloud():
    return JSONResponse(service.hero_cloud(), headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/evaluation")
def evaluation():
    return service.evaluation_payload()


@app.get("/api/data")
def data():
    return service.data_payload()


async def _read(f: UploadFile | None) -> bytes | None:
    if f is None:
        return None
    data = await f.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File larger than 50 MB")
    return data


@app.post("/api/analyse")
async def analyse(source: str = Form(...), demo: str | None = Form(None), uah: str | None = Form(None),
                  gyro_unit: str = Form("rad/s"), accel: str = Form("auto"),
                  file: UploadFile | None = File(None), acc_file: UploadFile | None = File(None),
                  gyro_file: UploadFile | None = File(None)):
    if gyro_unit not in ("rad/s", "deg/s") or accel not in ("auto", "raw", "linear"):
        raise HTTPException(422, "Unknown gyroscope unit or accelerometer mode")
    if source == "demo":
        if demo not in service.DEMO_TRIPS:
            raise HTTPException(422, "Unknown demo trip")
        state = service.analyse_demo(demo, gyro_unit, accel)
    elif source == "uah":
        trips = service.uah_trips()
        if not len(trips) or uah not in set(trips.trip_id):
            raise HTTPException(422, "UAH-DriveSet trip not available on this server")
        state = service.analyse_uah(uah)
    elif source == "csv":
        data = await _read(file)
        if data is None:
            raise HTTPException(422, "Choose a CSV file")
        state = service.analyse_upload(file.filename or "upload.csv", data, gyro_unit, accel)
    elif source == "pair":
        acc, gyr = await _read(acc_file), await _read(gyro_file)
        if acc is None or gyr is None:
            raise HTTPException(422, "Choose both Accelerometer.csv and Gyroscope.csv")
        state = service.analyse_sensor_record(f"{acc_file.filename} + {gyro_file.filename}", acc, gyr, gyro_unit, accel)
    else:
        raise HTTPException(422, "Unknown source")
    service.STORE.put(state)
    return service.trip_payload(state)


@app.get("/api/trips/{trip_id}/windows/{i}/explain")
def explain(trip_id: str, i: int):
    trip = service.STORE.get(trip_id)
    if trip is None or trip.result is None:
        raise HTTPException(404, "Trip not found; analyse it again")
    try:
        return service.explain_payload(trip, i)
    except IndexError:
        raise HTTPException(404, "No such window") from None
