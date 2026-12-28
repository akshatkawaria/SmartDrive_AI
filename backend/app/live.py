"""Foreground Live Drive. Synchronous FastAPI handlers run on its worker pool."""
from contextlib import contextmanager, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Annotated
from uuid import uuid4
import zlib

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .live_analysis import analyse, settings

router = APIRouter(prefix="/api/live/trips", tags=["Live Drive"])
DB = Path(os.getenv("LIVE_DB", "data/live/trips.sqlite3"))
Device = Annotated[str, Header(alias="X-Drive-Key", pattern=r"^[a-f0-9]{64}$")]
Seconds = Annotated[float, Field(ge=0, le=3660)]
Axis = Annotated[float, Field(ge=-500, le=500)]


class Input(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="forbid")


class Reading(Input):
    t: float = Field(ge=0, le=10**11)
    x: Axis
    y: Axis
    z: Axis


class Point(Input):
    t: Seconds
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    accuracy: float = Field(ge=0)


class Start(Input):
    started_ms: int = Field(gt=0, lt=10**14)


class End(Input):
    elapsed: Seconds


class Batch(Input):
    elapsed: float = Field(ge=0, le=10**11)
    seq: int = Field(ge=1)
    acc: list[Reading] = Field(default_factory=list, max_length=1000)
    gyro: list[Reading] = Field(default_factory=list, max_length=1000)
    gps: list[Point] = Field(default_factory=list, max_length=100)


def align_batch(body, state):
    """Recover already queued Android batches sent with a shared foreign clock."""
    motion = body.acc + body.gyro
    if body.elapsed <= 3660:
        if "motion_origin" in state and motion:
            raise HTTPException(422, "Motion clock changed during this drive.")
        return
    if (not motion or max(r.t for r in motion) != body.elapsed
            or min(r.t for r in motion) <= 3660):
        raise HTTPException(422, "Invalid batch duration or mixed sensor clocks.")
    if "motion_origin" not in state:
        if state["seq"] or not body.acc or not body.gyro:
            raise HTTPException(422, "Cannot align the phone sensor clocks.")
        # Only the relative timing of the motion streams is known on old clients.
        state["motion_origin"] = min(r.t for r in motion)
        state["error"] = "Saved with separate motion and GPS clocks. No synchronised prediction available."
    for r in motion:
        r.t -= state["motion_origin"]
        if not 0 <= r.t <= 3660:
            raise HTTPException(422, "Motion timestamps exceed the drive duration limit.")
    body.elapsed = max(state["elapsed"], *(r.t for r in motion), *(p.t for p in body.gps))


@contextmanager
def database(write=False):
    DB.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DB, timeout=30)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("""CREATE TABLE IF NOT EXISTS drives(
            id TEXT PRIMARY KEY, owner TEXT, created REAL, state TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS batches(
            trip TEXT REFERENCES drives(id) ON DELETE CASCADE, seq INTEGER,
            content BLOB, PRIMARY KEY(trip,seq))""")
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db


def owner(key):
    return sha256(key.encode()).hexdigest()


def load(db, key, tid):
    row = db.execute("SELECT state FROM drives WHERE id=? AND owner=?", (tid, owner(key))).fetchone()
    if not row:
        raise HTTPException(404, "Drive not found on this device.")
    return json.loads(row[0])


def save(db, state):
    db.execute("UPDATE drives SET state=? WHERE id=?", (json.dumps(state, allow_nan=False), state["id"]))


def unpack(db, tid):
    streams = [[], []]
    for (blob,) in db.execute("SELECT content FROM batches WHERE trip=? ORDER BY seq", (tid,)):
        for rows, samples in zip(streams, json.loads(zlib.decompress(blob))):
            rows.extend(samples)
    return streams


def compute(db, state, final=False):
    try:
        result = analyse(unpack(db, state["id"]), state["live"], final)
    except ValueError as exc:
        state["error"] = str(exc)
        state["next_at"] = state["elapsed"] + 5
        return
    state["error"] = None
    now = int(time.time()*1000)
    for window in result["windows"]:
        window["issued_ms"] = now
    if final:
        state.update(result)
    else:
        state["live"].extend(result["windows"])
        state["quality"] = result["quality"]
        state["signals"] = result["signals"]
        state["next_at"] = max(result["next_at"], state["elapsed"] + 1)


@router.post("")
def start(body: Start, key: Device):
    tid = uuid4().hex
    state = dict(id=tid, started_ms=body.started_ms, ended_ms=None, elapsed=0, seq=0,
                 last=[-1,-1,-1], counts=[0,0,0], live=[], windows=[], signals=[], gps=[],
                 next_at=settings().window_s, summary=None, warnings=[], quality=None, error=None)
    with database(True) as db:
        db.execute("DELETE FROM drives WHERE created < ?", (time.time()-30*86400,))
        db.execute("INSERT INTO drives VALUES (?,?,?,?)", (tid,owner(key),time.time(),json.dumps(state)))
    return state


@router.get("")
def history(key: Device):
    with database() as db:
        rows = db.execute("""SELECT state FROM drives WHERE owner=? ORDER BY created DESC LIMIT 30""",
                          (owner(key),))
        return [{k:s[k] for k in ("id","started_ms","ended_ms","elapsed","summary")}
                for s in (json.loads(row[0]) for row in rows)]


@router.get("/{tid}")
def details(tid: str, key: Device):
    with database() as db:
        return load(db, key, tid)


@router.post("/{tid}/batches")
def ingest(tid: str, body: Batch, key: Device):
    # One transaction orders retries, inference and finalisation, including across workers.
    with database(True) as db:
        s = load(db,key,tid)
        if s["ended_ms"]:
            raise HTTPException(409, "Drive already ended.")
        if body.seq <= s["seq"]:
            return s
        align_batch(body, s)
        if body.seq != s["seq"]+1 or body.elapsed < s["elapsed"]:
            raise HTTPException(409, "Send batches in order.")
        streams = [[], []]
        for i, group in enumerate((body.acc, body.gyro, body.gps)):
            for sample in sorted(group, key=lambda x:x.t):
                if sample.t > body.elapsed + .001:
                    raise HTTPException(422, "Reading is later than the batch timestamp.")
                if sample.t <= s["last"][i]:
                    continue
                if i == 2:
                    s["gps"].append(sample.model_dump())
                else:
                    streams[i].append([sample.t,sample.x,sample.y,sample.z])
                s["last"][i] = sample.t
                s["counts"][i] += 1
        db.execute("INSERT INTO batches VALUES(?,?,?)",
                   (tid,body.seq,zlib.compress(json.dumps(streams).encode())))
        s.update(seq=body.seq,elapsed=body.elapsed)
        due = "motion_origin" not in s and body.elapsed >= s["next_at"]
        if due:
            compute(db,s)
        save(db,s)
        # GPS already lives on the phone. Send charts only after processing.
        return {k:v for k,v in s.items() if k != "gps" and (due or k != "signals")}


@router.post("/{tid}/end")
def end(tid: str, body: End, key: Device):
    with database(True) as db:
        s = load(db,key,tid)
        if not s["ended_ms"]:
            if body.elapsed < s["elapsed"]:
                raise HTTPException(422, "End time precedes saved readings.")
            s.update(elapsed=body.elapsed,ended_ms=s["started_ms"]+round(1000*body.elapsed))
            if "motion_origin" not in s:
                compute(db,s,True)
            save(db,s)
        return s


@router.delete("/{tid}")
def remove(tid: str, key: Device):
    with database(True) as db:
        load(db,key,tid)
        db.execute("DELETE FROM drives WHERE id=?", (tid,))
    return {"deleted": True}
