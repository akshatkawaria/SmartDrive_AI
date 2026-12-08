"""Download the datasets used by SmartDrive AI.

* uah: UAH-DriveSet v1 (Romera, Bergasa & Arroyo, IEEE ITSC 2016), the training data of pipeline v2.
  http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/ . Its licence allows
  non-commercial research/teaching use, requires citation and FORBIDS redistribution of the data.
  You must read it on that page and pass --accept-uah-licence. 3.5 GB ZIP (videos are not
  extracted). SHA-256 of the file downloaded on 2026-12-04 is checked.
* ferreira: Ferreira Júnior et al. (2017) driver-behaviour event dataset (PLoS ONE), cloned from
  https://github.com/jair-jr/driverBehaviorDataset at a pinned commit (no licence file: analysis only).

* zenodo_events: Escottá, Á. T. & Beccaro, W. (2022), *Driving Events Dataset: a smartphone inertial
  measurement unit for driving events* v1, https://doi.org/10.5281/zenodo.6570972 (CC BY 4.0). One
  driver, three trips, 169 labelled events; saved to data/raw/driving_events_zenodo. The MD5 of every
  file is checked against the values pinned below (as published by Zenodo).
* field (default): Wawage, P. & Deshpande, Y. (2022), *Driver Behavior Detection Using
  Smartphone - Dataset* v2, https://data.mendeley.com/datasets/9vr83n7z5j/2. RAR archives,
  extracted to data/raw/extracted. Needs a RAR tool: `unar` (apt: unar) or `7z` (apt: p7zip-full).
* labelled: Nazirkar, S. (2021), *Phone sensor data while driving a car and normal or aggressive
  driving behaviour classification* v1, https://data.mendeley.com/datasets/5stn873wft/1. Three CSVs,
  saved to data/raw/nazirkar_2021.

Every file is checked against the SHA-256 published by Mendeley's public API. Requires `curl`.

Usage:  python scripts/download_dataset.py [--dataset uah|ferreira|zenodo_events|field|labelled|all] [--accept-uah-licence]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATASETS = {"field": ("9vr83n7z5j", 2), "labelled": ("5stn873wft", 1)}
UAH_URL = "http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/download.php"
UAH_SHA256 = "ebb4b59c2913a6ef62d4f578a2792b310fe970a5d84c489092f06deeb57f3884"
UAH_SIZE = 3_504_996_940
FERREIRA_REPO = "https://github.com/jair-jr/driverBehaviorDataset"
FERREIRA_COMMIT = "b65118d794432a559932a4f58b9b6dd612f0bb22"
ZENODO_RECORD = "6570972"
ZENODO_MD5 = {   # Zenodo record 6570972 (v1, 2022-05-22); the notebook is the authors' extraction example
    "Gyroscope_1.csv": "cb8da9ceb9390a7c1643a64bb33a7dab", "Gyroscope_2.csv": "4d89e89793faa72d9d31533e80ea0200",
    "Gyroscope_3.csv": "8247d49fdde70254a493383861ae2343",
    "Linear_Acceleration_1.csv": "827d8dad5372fb010f021389eca42301",
    "Linear_Acceleration_2.csv": "0da0764a9c515a572bd8862fccc702af",
    "Linear_Acceleration_3.csv": "a9b6e5afeb9e9a5b77c9141a3dd68942",
    "Labeled_events_1.csv": "1eb2f1fc6de961cd366a5470f18ab731", "Labeled_events_2.csv": "234b1209a1e3585bdc2fc9f6935228e0",
    "Labeled_events_3.csv": "19f84699e6690b078a92d49e0899144d",
    "Events_Extract_and_Visualization.ipynb": "d9200fa2fa90a1914a908acea6ecf2da",
}


def files_api(dataset_id: str, version: int) -> str:
    return f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files?folder_id=root&version={version}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    """Download with curl (follows Mendeley's redirect to its file store)."""
    if not shutil.which("curl"):
        sys.exit("curl is required to download the dataset.")
    subprocess.run(["curl", *_progress(), "-SfL", "--retry", "3", "-m", "600", "-o", str(dest), url], check=True)


def _progress() -> list[str]:
    """curl's progress meter (percent done, size, speed, time left) in a terminal; silent otherwise."""
    return [] if sys.stderr.isatty() else ["-s"]


def extract(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("unar"):
        cmd = ["unar", "-q", "-f", "-o", str(out_dir), str(archive)]
    elif shutil.which("7z"):
        cmd = ["7z", "x", "-y", f"-o{out_dir}", str(archive)]
    else:
        sys.exit("No RAR extractor found: install `unar` or `p7zip-full`.")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def download_field(dest: Path) -> None:
    archives, extracted = dest / "archives", dest / "extracted"
    archives.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "mendeley_file_manifest.json"
    fetch(files_api(*DATASETS["field"]), manifest_path)
    manifest = json.loads(manifest_path.read_text())
    for item in manifest:
        name, info = item["filename"], item["content_details"]
        path = archives / name
        if not (path.exists() and sha256(path) == info["sha256_hash"]):
            print(f"downloading {name} ({item['size']:,} bytes)")
            fetch(info["download_url"], path)
        if sha256(path) != info["sha256_hash"]:
            sys.exit(f"SHA-256 mismatch for {name}")
        extract(path, extracted / path.stem)
        print(f"ok  {name}")
    print(f"{len(manifest)} archives verified and extracted to {extracted}")


def download_labelled(dest: Path) -> None:
    out = dest / "nazirkar_2021"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "mendeley_file_manifest.json"
    fetch(files_api(*DATASETS["labelled"]), manifest_path)
    manifest = json.loads(manifest_path.read_text())
    for item in manifest:
        name, info = item["filename"], item["content_details"]
        path = out / name
        if not (path.exists() and sha256(path) == info["sha256_hash"]):
            print(f"downloading {name} ({item['size']:,} bytes)")
            fetch(info["download_url"], path)
        if sha256(path) != info["sha256_hash"]:
            sys.exit(f"SHA-256 mismatch for {name}")
        print(f"ok  {name}")
    print(f"{len(manifest)} files verified in {out}")


def download_uah(dest: Path, accepted: bool) -> None:
    if not accepted:
        sys.exit("UAH-DriveSet: read the licence at http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/ "
                 "(non-commercial use, citation, NO redistribution) and re-run with --accept-uah-licence.")
    out = dest / "uah_driveset"
    out.mkdir(parents=True, exist_ok=True)
    z = out / "UAH-DRIVESET-v1.zip"
    if not (z.exists() and z.stat().st_size == UAH_SIZE and sha256(z) == UAH_SHA256):
        print("downloading UAH-DRIVESET-v1.zip (3.5 GB)")
        subprocess.run(["curl", *_progress(), "-Sf", "--retry", "3", "-X", "POST", "-d", "submit=Download+file",
                        "-o", str(z), UAH_URL], check=True)
    print("verifying checksum (takes a minute for 3.5 GB) ...")
    if sha256(z) != UAH_SHA256:
        sys.exit("SHA-256 mismatch for UAH-DRIVESET-v1.zip (the server copy may have changed)")
    with zipfile.ZipFile(z) as zf:                    # Python's zip support: no `unzip` needed (e.g. on Windows)
        members = [m for m in zf.namelist() if not m.endswith((".mp4", "~"))]
        for i, m in enumerate(members, 1):
            zf.extract(m, out)
            if i % 100 == 0 or i == len(members):
                print(f"\rextracting {i}/{len(members)} files", end="", flush=True)
        print()
    print(f"ok  UAH-DriveSet extracted (without videos) to {out}")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_zenodo_events(dest: Path) -> None:
    out = dest / "driving_events_zenodo"
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in ZENODO_MD5.items():
        path = out / name
        if not (path.exists() and md5(path) == digest):
            print(f"downloading {name}")
            fetch(f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{name}/content", path)
        if md5(path) != digest:
            sys.exit(f"MD5 mismatch for {name}")
        print(f"ok  {name}")
    print(f"{len(ZENODO_MD5)} files verified in {out}")


def download_ferreira(dest: Path) -> None:
    out = dest / "ferreira_2017"
    tmp = dest / "_ferreira_repo"
    if not tmp.exists():
        subprocess.run(["git", "clone", "-q", FERREIRA_REPO, str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "-q", FERREIRA_COMMIT], check=True)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(tmp / "data", out)
    print(f"ok  Ferreira 2017 data (commit {FERREIRA_COMMIT[:8]}) in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["uah", "ferreira", "zenodo_events", "field", "labelled", "all"], default="all")
    ap.add_argument("--dest", default="data/raw", type=Path)
    ap.add_argument("--accept-uah-licence", action="store_true",
                    help="confirm you read and accept the UAH-DriveSet licence")
    args = ap.parse_args()
    if args.dataset in ("uah", "all"):
        download_uah(args.dest, args.accept_uah_licence)
    if args.dataset in ("ferreira", "all"):
        download_ferreira(args.dest)
    if args.dataset in ("zenodo_events", "all"):
        download_zenodo_events(args.dest)
    if args.dataset in ("labelled", "all"):
        download_labelled(args.dest)
    if args.dataset in ("field", "all"):
        download_field(args.dest)


if __name__ == "__main__":
    main()
