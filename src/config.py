"""Central configuration. Every module imports its constants from here so that
training, evaluation, the CLI and the Streamlit app share one definition."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
# Nazirkar 2021 (v1 only). Canonical download folder first; data/raw/nazirkar is a user-supplied copy,
# verified byte-identical (SHA-256) to the Mendeley files by scripts/recheck_nazirkar.py.
NAZIRKAR_CANONICAL_DIR = RAW_DIR / "nazirkar_2021"
NAZIRKAR_USER_COPY_DIR = RAW_DIR / "nazirkar"
NAZIRKAR_DIR = next((p for p in (NAZIRKAR_CANONICAL_DIR, NAZIRKAR_USER_COPY_DIR) if (p / "3_FinalDatasetCsv.csv").exists()),
                    NAZIRKAR_CANONICAL_DIR)
ZENODO_EVENTS_DIR = RAW_DIR / "driving_events_zenodo"     # Escotta & Beccaro 2022 (separate event experiment)
WAWAGE_DIR = RAW_DIR / "extracted"                # unlabelled field dataset
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
DEMO_DIR = DATA_DIR / "demo"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_BUNDLE_PATH = MODELS_DIR / "smartdrive_model.joblib"      # deployed model (pipeline v2, UAH-DriveSet)
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
V2_REPORTS_DIR = REPORTS_DIR / "v2"                             # pipeline v2 results (UAH-DriveSet)
V2_FIGURES_DIR = V2_REPORTS_DIR / "figures"
EVENTS_REPORTS_DIR = REPORTS_DIR / "zenodo_events"               # separate 7-class event experiment
# Pipeline v1 (Nazirkar 2021): kept to reproduce the audit that motivated v2; not deployed.
LEGACY_REPORTS_DIR = REPORTS_DIR / "legacy_nazirkar"
LEGACY_FIGURES_DIR = LEGACY_REPORTS_DIR / "figures"
LEGACY_MODEL_BUNDLE_PATH = MODELS_DIR / "legacy_nazirkar_model.joblib"
LEGACY_MODEL_CARD_PATH = MODELS_DIR / "legacy_nazirkar_model_card.json"

# --------------------------------------------------------------------------- datasets
LABELLED_DATASET = {
    "name": "Phone sensor data while driving a car and normal or aggressive driving behaviour classification",
    "author": "Shardul Nazirkar",
    "doi": "10.17632/5stn873wft.1",
    "version": 1,
    "licence": "CC BY 4.0",
}
FIELD_DATASET = {
    "name": "Driver Behavior Detection Using Smartphone - Dataset",
    "author": "Pawan Wawage; Yogesh Deshpande",
    "doi": "10.17632/9vr83n7z5j.2",
    "paper_doi": "10.1016/j.dib.2022.107992",
    "version": 2,
    "licence": "CC BY 4.0",
}

# --------------------------------------------------------------------------- classes
CLASS_NAMES = {0: "Normal", 1: "Aggressive"}
POSITIVE_CLASS = 1

# --------------------------------------------------------------------------- canonical schema
TIME_COL = "t"                                   # seconds from recording start
ACC_COLS = ["ax", "ay", "az"]                    # m/s^2
GYRO_COLS = ["gx", "gy", "gz"]                   # rad/s
SENSOR_COLS = ACC_COLS + GYRO_COLS
# Column names accepted in a user's CSV (case-insensitive) -> canonical name
UPLOAD_ALIASES = {
    "time_s": "t", "t": "t", "time": "t", "seconds": "t", "timestamp_s": "t",
    "acc_x": "ax", "acc x": "ax", "ax": "ax", "accel_x": "ax",
    "acc_y": "ay", "acc y": "ay", "ay": "ay", "accel_y": "ay",
    "acc_z": "az", "acc z": "az", "az": "az", "accel_z": "az",
    "gyro_x": "gx", "gx": "gx", "gyr_x": "gx",
    "gyro_y": "gy", "gy": "gy", "gyr_y": "gy",
    "gyro_z": "gz", "gz": "gz", "gyr_z": "gz",
}

# --------------------------------------------------------------------------- preprocessing
TARGET_HZ = 10.0            # common grid = native rate of the labelled dataset
MAX_INTERP_GAP_S = 0.5      # gaps up to this are linearly interpolated; longer gaps split segments
MIN_SEGMENT_S = 2.0         # contiguous segments shorter than this are discarded
MAX_FROZEN_S = 0.5          # identical X/Y/Z held longer than this = logger stall -> treated as missing
GRAVITY_CUTOFF_HZ = 0.3     # legacy (pipeline v1) gravity low-pass for |a| features
MOTION_GRAVITY_CUTOFF_HZ = 0.05  # pipeline v2 gravity low-pass: 20 s time constant keeps 1-10 s manoeuvres in the
                                 # linear acceleration; calibrated against UAH attitude-based gravity (methodology §v2)
LOWPASS_CUTOFF_HZ = 2.0     # noise filter applied to linear accel and gyro (chosen in notebook 04)
FILTER_ORDER = 4
GRAVITY_MAGNITUDE_RANGE = (8.0, 11.8)   # median |a| in this range => accelerometer includes gravity

# --------------------------------------------------------------------------- windowing
WINDOW_SIZES_S = [2, 3, 5, 10]
WINDOW_OVERLAP = 0.5
MIN_TRIP_DURATION_S = 10.0  # uploads shorter than this cannot be analysed

# --------------------------------------------------------------------------- modelling
RANDOM_STATE = 42
FEATURE_SETS = ["all", "orientation_invariant"]
MOVING_SPEED_THRESHOLD = 2.0     # m/s, used only for the confound analysis, never as a feature

# --------------------------------------------------------------------------- risk index (experimental)
RISK_BANDS = [(25, "Low"), (50, "Moderate"), (75, "High"), (100, "Very High")]
