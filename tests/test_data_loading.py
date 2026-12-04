import io

import numpy as np
import pandas as pd
import pytest

from conftest import needs_field, needs_labelled, synthetic_trip, to_upload_csv
from src import config, data_loader
from src.data_loader import DataFormatError


# --------------------------------------------------------------------------- timestamps
def test_time_from_second_resolution_spreads_rows_evenly():
    clock = np.array([100, 100, 100, 100, 101, 101])
    t = data_loader.time_from_second_resolution(clock)
    np.testing.assert_allclose(t, [0, 0.25, 0.5, 0.75, 1.0, 1.5])


def test_time_from_second_resolution_rejects_backwards_clock():
    with pytest.raises(DataFormatError):
        data_loader.time_from_second_resolution(np.array([5, 4]))


def test_hms_parsing_rejects_invalid():
    with pytest.raises(DataFormatError):
        data_loader._seconds_from_hms(pd.Series(["12-00-xx"]))


# --------------------------------------------------------------------------- uploads
def test_read_trip_csv_smartdrive_format(tmp_path):
    p = to_upload_csv(synthetic_trip(20), tmp_path / "trip.csv")
    df = data_loader.read_trip_csv(p)
    assert list(df.columns) == [config.TIME_COL, *config.SENSOR_COLS]
    assert len(df) == 200


def test_read_trip_csv_aliases_are_case_insensitive():
    csv = "TIME_S,Acc_X,ACC_Y,acc_z,Gyro_X,gyro_y,GYRO_Z\n0,1,2,3,4,5,6\n0.1,1,2,3,4,5,6\n"
    df = data_loader.read_trip_csv(io.StringIO(csv))
    assert df.iloc[0].tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_read_trip_csv_empty_file():
    with pytest.raises(DataFormatError, match="empty"):
        data_loader.read_trip_csv(io.StringIO(""))


def test_read_trip_csv_header_only():
    with pytest.raises(DataFormatError):
        data_loader.read_trip_csv(io.StringIO("time_s,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z\n"))


def test_read_trip_csv_missing_columns():
    with pytest.raises(DataFormatError, match="gyro"):
        data_loader.read_trip_csv(io.StringIO("time_s,acc_x,acc_y,acc_z\n0,1,2,3\n"))


def test_read_trip_csv_invalid_csv():
    with pytest.raises(DataFormatError):
        data_loader.read_trip_csv(io.BytesIO(b"\xff\xfe\x00garbage\x00\x01"))


def test_read_trip_csv_non_numeric_becomes_nan():
    csv = "time_s,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z\n0,a,2,3,4,5,6\n0.1,1,2,3,4,5,6\n"
    df = data_loader.read_trip_csv(io.StringIO(csv))
    assert np.isnan(df.loc[0, "ax"]) and df.loc[1, "ax"] == 1


def test_sensor_record_csv_drops_embedded_headers_and_detects_resets():
    csv = ("Timestamp,Milliseconds,X,Y,Z\n"
           "a,1,0,0,9.8\na,11,0,0,9.8\nTimestamp,Milliseconds,X,Y,Z\na,2,0,0,9.8\n")
    df = data_loader.read_sensor_record_csv(io.StringIO(csv))
    assert len(df) == 3
    assert df["session"].tolist() == [0, 0, 1]


# --------------------------------------------------------------------------- real data
@needs_labelled
def test_load_nazirkar_alignment_and_labels():
    df = data_loader.load_nazirkar()
    assert len(df) == 14249
    assert set(df.label.unique()) == {0, 1}
    assert df.label.value_counts().to_dict() == {1: 8444, 0: 5805}
    # every segment lies inside one trip and has one label
    seg = df.groupby("segment_uid").agg(trips=("recording_id", "nunique"), labels=("label", "nunique"))
    assert (seg.trips == 1).all() and (seg.labels == 1).all()
    assert df.segment_uid.nunique() == 17


@needs_field
def test_wawage_listing_and_loading():
    recs = data_loader.list_wawage_recordings()
    assert {"Driver-1", "Day-1S"}.issubset(set(recs.recording_id))
    acc, gyr = data_loader.load_wawage_recording(recs.set_index("recording_id").loc["Driver-1", "folder"])
    assert {"t", "x", "y", "z", "session"} == set(acc.columns)
    assert len(acc) > 50_000 and len(gyr) > 50_000
