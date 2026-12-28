"""Prepare a private phone file and a public lookup containing no coordinates."""
import hashlib
import json
from pathlib import Path

from src import data_loader

INDEX = Path(__file__).resolve().parents[1] / "frontend/src/uah-route-index.json"
PRIVATE = data_loader.UAH_DIR.parent / "SmartDrive-UAH.json"


def prepare():
    replays = json.loads(INDEX.with_name("uah-replays.json").read_text(encoding="utf-8"))
    files = []
    index = []
    for row in data_loader.list_uah_trips().itertuples():
        if row.behaviour not in ("NORMAL", "AGGRESSIVE"):
            continue
        gps = data_loader.load_uah_gps(row.path)
        raw = data_loader.load_uah_trip(row.path)
        replay = replays[len(files)]
        if (row.behaviour.title() != replay["instruction"] or
                abs(raw.t.iloc[-1] - raw.t.iloc[0] - replay["summary"]["trip_duration_s"]) > 1):
            raise ValueError("Local recording does not match the saved prediction order.")
        text = (Path(row.path) / "RAW_GPS.txt").read_text(encoding="utf-8-sig").strip()
        files.append(text)
        index.append(dict(
            digest=hashlib.sha256(text.encode()).hexdigest(),
            firstFixSeconds=round(float(gps.t.iloc[0] - raw.t.iloc[0]), 6),
        ))
    if len(files) != len(replays) or len({r["digest"] for r in index}) != 28:
        raise ValueError("Expected all 28 distinct UAH study trips.")
    if INDEX.exists() and json.loads(INDEX.read_text()) != index:
        raise ValueError("These recordings do not match the published replay index.")
    INDEX.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    PRIVATE.write_text(json.dumps({"uahGpsFiles": files}), encoding="utf-8")
    print(f"Private phone file (do not publish): {PRIVATE}")


if __name__ == "__main__":
    prepare()
