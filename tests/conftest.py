"""Shared fixtures.

Unit tests use small *synthetic* frames built here (test fixtures only, never presented as
driving data). Integration tests use the real downloaded datasets and the trained model
bundle, and are skipped when those files are absent (e.g. on a fresh clone before running
scripts/download_dataset.py and python -m src.train).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

HAS_LABELLED = (config.NAZIRKAR_DIR / "3_FinalDatasetCsv.csv").exists()
HAS_FIELD = (config.WAWAGE_DIR / "Driver-1").exists()
HAS_MODEL = config.MODEL_BUNDLE_PATH.exists()
HAS_UAH = (config.RAW_DIR / "uah_driveset" / "UAH-DRIVESET-v1" / "D1").exists()
HAS_FERREIRA = (config.RAW_DIR / "ferreira_2017" / "16" / "groundTruth.csv").exists()

needs_labelled = pytest.mark.skipif(not HAS_LABELLED, reason="labelled dataset not downloaded")
needs_field = pytest.mark.skipif(not HAS_FIELD, reason="field dataset not downloaded")
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="model bundle not trained")
needs_uah = pytest.mark.skipif(not HAS_UAH, reason="UAH-DriveSet not downloaded (licence required)")
needs_ferreira = pytest.mark.skipif(not HAS_FERREIRA, reason="Ferreira 2017 dataset not downloaded")


def synthetic_trip(duration_s: float = 180.0, fs: float = 10.0, gravity: bool = True, seed: int = 0) -> pd.DataFrame:
    """Canonical trip frame with smooth pseudo-motion plus noise (test fixture).
    ``gravity=True`` (default) mimics a raw accelerometer, which the deployed v2 model requires."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_s, 1 / fs)
    ax = 0.8 * np.sin(2 * np.pi * 0.2 * t) + 0.1 * rng.standard_normal(len(t))
    ay = 0.5 * np.cos(2 * np.pi * 0.1 * t) + 0.1 * rng.standard_normal(len(t))
    az = 0.05 * rng.standard_normal(len(t)) + (9.81 if gravity else 0.0)
    gx, gy = 0.02 * rng.standard_normal((2, len(t)))
    gz = 0.2 * np.sin(2 * np.pi * 0.05 * t) + 0.02 * rng.standard_normal(len(t))
    return pd.DataFrame(dict(t=t, ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz))


def to_upload_csv(df: pd.DataFrame, path: Path) -> Path:
    df.rename(columns={"t": "time_s", "ax": "acc_x", "ay": "acc_y", "az": "acc_z",
                       "gx": "gyro_x", "gy": "gyro_y", "gz": "gyro_z"}).to_csv(path, index=False)
    return path


@pytest.fixture
def trip_df():
    return synthetic_trip()


@pytest.fixture(scope="session")
def bundle():
    if not HAS_MODEL:
        pytest.skip("model bundle not trained")
    from src.predict import load_bundle
    return load_bundle()
