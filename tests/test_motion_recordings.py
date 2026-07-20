from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
from motion_fixtures import (
    TEST_CALIBRATION,
    TEST_IMU_PROFILE_ID,
    motion_packets,
    motion_recording,
)

from asl_glove.motion_recordings import (
    MOTION_CSV_FIELDS,
    MOTION_RECORDING_SCHEMA_VERSION,
    MotionRecordingError,
    load_motion_recording,
    save_motion_recording,
)
from asl_glove.protocol import ANGLE_MDEG_LIMIT, GYRO_MDPS_LIMIT, UINT32_MAX

EXPECTED_HEADER = (
    "boot_id,sequence,timestamp_ms,capture_id,thumb,index,middle,ring,pinky,"
    "gyro_x_mdps,gyro_y_mdps,gyro_z_mdps,angle_x_mdeg,angle_y_mdeg,angle_z_mdeg"
)


def test_v2_recording_round_trip_preserves_exact_raw_csv_and_metadata(tmp_path: Path) -> None:
    original = motion_recording()

    saved = save_motion_recording(original, tmp_path)

    loaded = load_motion_recording(saved)
    assert loaded == replace(
        original,
        packets=tuple(replace(packet, accel_mg=None) for packet in original.packets),
    )
    assert all(packet.accel_mg is not None for packet in original.packets)
    assert all(packet.accel_mg is None for packet in loaded.packets)
    assert (saved / "samples.csv").read_text(encoding="utf-8").splitlines()[0] == EXPECTED_HEADER
    assert ",".join(MOTION_CSV_FIELDS) == EXPECTED_HEADER
    with (saved / "samples.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0] == {
        "boot_id": "305419896",
        "sequence": "100",
        "timestamp_ms": "10000",
        "capture_id": "41",
        "thumb": "400",
        "index": "900",
        "middle": "1200",
        "ring": "1700",
        "pinky": "2000",
        "gyro_x_mdps": "-1000",
        "gyro_y_mdps": "2000",
        "gyro_z_mdps": "-3000",
        "angle_x_mdeg": "-10000",
        "angle_y_mdeg": "20000",
        "angle_z_mdeg": "-30000",
    }
    metadata = json.loads((saved / "metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "recording_schema_version": MOTION_RECORDING_SCHEMA_VERSION,
        "wire_schema_version": 2,
        "recording_id": "milk-00",
        "session_id": "session-milk",
        "label": "MILK",
        "calibration_id": TEST_CALIBRATION.calibration_id,
        "imu_profile_id": TEST_IMU_PROFILE_ID,
        "started_at": "2026-07-18T12:00:00+00:00",
        "sample_count": 30,
        "boot_id": 305419896,
        "capture_id": 41,
        "first_sequence": 100,
        "last_sequence": 129,
        "duration_ms": 2900,
        "channels": [
            "thumb",
            "index",
            "middle",
            "ring",
            "pinky",
            "gyro_x_mdps",
            "gyro_y_mdps",
            "gyro_z_mdps",
            "angle_x_mdeg",
            "angle_y_mdeg",
            "angle_z_mdeg",
        ],
    }
    raw_files = (
        (saved / "metadata.json").read_text(encoding="utf-8")
        + (saved / "samples.csv").read_text(encoding="utf-8")
    ).lower()
    assert "accel" not in raw_files


def test_acceleration_never_changes_the_immutable_raw_projection(tmp_path: Path) -> None:
    with_accel = tmp_path / "with"
    without_accel = tmp_path / "without"
    original = motion_recording()

    first = save_motion_recording(original, with_accel)
    second = save_motion_recording(
        replace(
            original,
            packets=tuple(replace(packet, accel_mg=None) for packet in original.packets),
        ),
        without_accel,
    )

    assert (first / "metadata.json").read_bytes() == (second / "metadata.json").read_bytes()
    assert (first / "samples.csv").read_bytes() == (second / "samples.csv").read_bytes()


def test_motion_recordings_are_immutable(tmp_path: Path) -> None:
    original = motion_recording()
    saved = save_motion_recording(original, tmp_path)
    before = (saved / "samples.csv").read_bytes()

    with pytest.raises(FileExistsError):
        save_motion_recording(original, tmp_path)

    assert (saved / "samples.csv").read_bytes() == before


def test_sequence_and_timestamp_rollover_round_trip_with_modular_duration(
    tmp_path: Path,
) -> None:
    original = replace(
        motion_recording(),
        packets=motion_packets(
            sequence_start=UINT32_MAX - 15,
            timestamp_start=UINT32_MAX - 1500,
        ),
    )

    saved = save_motion_recording(original, tmp_path)
    loaded = load_motion_recording(saved)

    assert loaded.packets[15].sequence == UINT32_MAX
    assert loaded.packets[16].sequence == 0
    assert loaded.packets[15].timestamp_ms == UINT32_MAX
    assert loaded.packets[16].timestamp_ms == 99
    assert loaded.packets[17].timestamp_ms == 199
    assert loaded.metadata()["duration_ms"] == 2900


@pytest.mark.parametrize("field", ["sequence", "timestamp_ms"])
@pytest.mark.parametrize("case", ["equal", "backward", "half_range"])
def test_motion_recording_rejects_non_forward_uint32_counters(
    field: str,
    case: str,
) -> None:
    original = motion_recording()
    packets = list(original.packets)
    previous = getattr(packets[0], field)
    current = {
        "equal": previous,
        "backward": (previous - 1) & UINT32_MAX,
        "half_range": (previous + (UINT32_MAX + 1) // 2) & UINT32_MAX,
    }[case]
    packets[1] = replace(packets[1], **{field: current})

    with pytest.raises(MotionRecordingError, match=field):
        replace(original, packets=tuple(packets))


def test_motion_recording_requires_nonzero_capture_id_in_memory() -> None:
    original = motion_recording()

    with pytest.raises(MotionRecordingError, match="capture_id"):
        replace(
            original,
            packets=tuple(replace(packet, capture_id=0) for packet in original.packets),
        )


def test_loaded_motion_recording_rejects_zero_capture_id(tmp_path: Path) -> None:
    saved = save_motion_recording(motion_recording(), tmp_path)
    csv_path = saved / "samples.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["capture_id"] = "0"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MOTION_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(MotionRecordingError, match="capture_id"):
        load_motion_recording(saved)


@pytest.mark.parametrize("field", ["calibration_id", "imu_profile_id"])
@pytest.mark.parametrize("value", ["", "spaces are unsafe", "x" * 65, None])
def test_motion_recording_requires_safe_bounded_profile_ids(
    field: str,
    value: object,
) -> None:
    with pytest.raises(MotionRecordingError, match=field):
        replace(motion_recording(), **{field: value})


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("short", "30"),
        ("boot", "boot_id"),
        ("capture", "capture_id"),
        ("schema", "schema"),
        ("missing_imu", "gyro"),
    ],
)
def test_motion_recording_rejects_mixed_or_incomplete_v2_windows(
    mutation: str,
    message: str,
) -> None:
    original = motion_recording()
    packets = list(original.packets)
    if mutation == "short":
        packets.pop()
    elif mutation == "boot":
        packets[1] = replace(packets[1], boot_id=packets[1].boot_id + 1)
    elif mutation == "capture":
        packets[1] = replace(packets[1], capture_id=42)
    elif mutation == "schema":
        packets[1] = replace(
            packets[1],
            schema_version=1,
            capture_id=None,
            gyro_mdps=None,
            angle_mdeg=None,
        )
    else:
        packets[1] = replace(packets[1], gyro_mdps=None)

    with pytest.raises(MotionRecordingError, match=message):
        replace(original, packets=tuple(packets))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("gyro_mdps", (GYRO_MDPS_LIMIT + 1, 0, 0), "gyro_mdps"),
        ("angle_mdeg", (0, -(ANGLE_MDEG_LIMIT + 1), 0), "angle_mdeg"),
    ],
)
def test_motion_recording_rejects_in_memory_values_outside_the_wire_contract(
    field: str,
    value: tuple[int, int, int],
    message: str,
) -> None:
    original = motion_recording()
    packets = list(original.packets)
    packets[0] = replace(packets[0], **{field: value})

    with pytest.raises(MotionRecordingError, match=message):
        replace(original, packets=tuple(packets))


def test_motion_recording_rejects_out_of_range_csv_before_feature_conversion(
    tmp_path: Path,
) -> None:
    saved = save_motion_recording(motion_recording(), tmp_path)
    csv_path = saved / "samples.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["angle_x_mdeg"] = str(10**400)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MOTION_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(MotionRecordingError, match="angle_mdeg"):
        load_motion_recording(saved)
