"""Exercise deployed Live Drive storage using the included unlabelled recording only."""
import argparse
import csv
from pathlib import Path
import secrets
import time

import httpx


def check(base):
    demo = Path(__file__).resolve().parents[1]/"data/demo/wawage_driver-1.csv"
    with demo.open() as file:
        samples = list(csv.DictReader(file))
    with httpx.Client(base_url=base, headers={"X-Drive-Key": secrets.token_hex(32)}, timeout=40) as api:
        root = "/api/live/trips"
        start = api.post(root, json={"started_ms":int(time.time()*1000)}).raise_for_status().json()
        trip = root+"/"+start["id"]
        try:
            for seq, i in enumerate(range(0,len(samples),500),1):
                chunk = samples[i:i+500]
                elapsed = float(chunk[-1]["time_s"])
                body = dict(seq=seq, elapsed=elapsed)
                for name, prefix in [("acc","acc"), ("gyro","gyro")]:
                    body[name] = [dict(t=float(row["time_s"]),
                                       **{axis:float(row[prefix+"_"+axis]) for axis in "xyz"})
                                  for row in chunk]
                api.post(trip+"/batches",json=body).raise_for_status()
            result = api.post(trip+"/end",json={"elapsed":elapsed}).raise_for_status().json()
            assert api.get(trip).raise_for_status().json() == result
            assert result["live"] and result["windows"] and result["summary"]
            assert not result["gps"]
            print("Saved and retrieved", len(result["live"]), "live and", len(result["windows"]), "final windows")
        finally:
            api.delete(trip).raise_for_status()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    check(parser.parse_args().url)
