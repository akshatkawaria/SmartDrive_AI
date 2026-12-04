"""Download the two Mendeley datasets used by SmartDrive AI (both CC BY 4.0).

* field (default): Wawage, P. & Deshpande, Y. (2022), *Driver Behavior Detection Using
  Smartphone - Dataset* v2, https://data.mendeley.com/datasets/9vr83n7z5j/2. RAR archives,
  extracted to data/raw/extracted. Needs a RAR tool: `unar` (apt: unar) or `7z` (apt: p7zip-full).
* labelled: Nazirkar, S. (2021), *Phone sensor data while driving a car and normal or aggressive
  driving behaviour classification* v1, https://data.mendeley.com/datasets/5stn873wft/1. Three CSVs,
  saved to data/raw/nazirkar_2021.

Every file is checked against the SHA-256 published by Mendeley's public API. Requires `curl`.

Usage:  python scripts/download_dataset.py [--dataset field|labelled|all] [--dest data/raw]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

DATASETS = {"field": ("9vr83n7z5j", 2), "labelled": ("5stn873wft", 1)}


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
    subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "600", "-o", str(dest), url], check=True)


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["field", "labelled", "all"], default="all")
    ap.add_argument("--dest", default="data/raw", type=Path)
    args = ap.parse_args()
    if args.dataset in ("labelled", "all"):
        download_labelled(args.dest)
    if args.dataset in ("field", "all"):
        download_field(args.dest)


if __name__ == "__main__":
    main()
