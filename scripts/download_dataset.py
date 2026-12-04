"""Download and extract the Mendeley 'Driver Behavior Detection Using Smartphone' dataset (v2).

Source : https://data.mendeley.com/datasets/9vr83n7z5j/2  (DOI 10.17632/9vr83n7z5j.2)
Licence: CC BY 4.0 -- Wawage, P. & Deshpande, Y. (2022).

Every archive is checked against the SHA-256 published by Mendeley's public API.
Requires `curl`, and a RAR tool: `unar` (apt: unar) or `7z` (apt: p7zip-full).

Usage:  python scripts/download_dataset.py [--dest data/raw]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

DATASET_ID = "9vr83n7z5j"
VERSION = 2
FILES_API = (f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}/files"
             f"?folder_id=root&version={VERSION}")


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw", type=Path)
    args = ap.parse_args()
    archives, extracted = args.dest / "archives", args.dest / "extracted"
    archives.mkdir(parents=True, exist_ok=True)

    manifest_path = args.dest / "mendeley_file_manifest.json"
    fetch(FILES_API, manifest_path)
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


if __name__ == "__main__":
    main()
