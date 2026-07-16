import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from asl_glove.protocol import SensorPacket
from asl_glove.recordings import (
    RECORDING_SCHEMA_VERSION,
    Recording,
    RecordingError,
    load_recording,
    save_recording,
)


def packet(sequence: int, timestamp_ms: int, offset: int = 0, *, boot_id: int = 7) -> SensorPacket:
    return SensorPacket(
        schema_version=1,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=timestamp_ms,
        flex=(100 + offset, 200 + offset, 300 + offset, 400 + offset, 500 + offset),
    )


def recording(recording_id: str = "rec-001") -> Recording:
    return Recording(
        recording_id=recording_id,
        session_id="session-a",
        label="hello",
        calibration_id="calibration-1234",
        started_at=datetime(2026, 7, 16, 20, 0, tzinfo=UTC),
        packets=(packet(10, 100), packet(11, 120, 1), packet(12, 140, 2)),
    )


def test_save_writes_sidecar_metadata_and_unmodified_raw_csv(tmp_path: Path) -> None:
    saved_path = save_recording(recording(), tmp_path)

    metadata = json.loads((saved_path / "metadata.json").read_text(encoding="utf-8"))
    with (saved_path / "samples.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert saved_path == tmp_path / "rec-001"
    assert metadata == {
        "recording_schema_version": RECORDING_SCHEMA_VERSION,
        "recording_id": "rec-001",
        "session_id": "session-a",
        "label": "hello",
        "calibration_id": "calibration-1234",
        "started_at": "2026-07-16T20:00:00+00:00",
        "sample_count": 3,
        "boot_id": 7,
        "first_sequence": 10,
        "last_sequence": 12,
        "duration_ms": 40,
        "channels": ["thumb", "index", "middle", "ring", "pinky"],
    }
    assert rows[0] == {
        "boot_id": "7",
        "sequence": "10",
        "timestamp_ms": "100",
        "thumb": "100",
        "index": "200",
        "middle": "300",
        "ring": "400",
        "pinky": "500",
    }
    assert rows[-1]["pinky"] == "502"


def test_existing_recording_is_never_overwritten(tmp_path: Path) -> None:
    saved_path = save_recording(recording(), tmp_path)
    original = (saved_path / "samples.csv").read_bytes()

    with pytest.raises(FileExistsError):
        save_recording(recording(), tmp_path)

    assert (saved_path / "samples.csv").read_bytes() == original


@pytest.mark.parametrize("recording_id", ["../escape", "two words", "/absolute", ""])
def test_recording_identifier_cannot_escape_its_root(recording_id: str, tmp_path: Path) -> None:
    with pytest.raises(RecordingError, match="recording_id"):
        save_recording(recording(recording_id), tmp_path)


def test_load_round_trip_preserves_recording(tmp_path: Path) -> None:
    path = save_recording(recording(), tmp_path)

    assert load_recording(path) == recording()


def test_recording_requires_nonempty_session_label_and_packets() -> None:
    base = recording()

    with pytest.raises(RecordingError, match="session_id"):
        Recording(
            recording_id=base.recording_id,
            session_id=" ",
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=base.packets,
        )
    with pytest.raises(RecordingError, match="label"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label="",
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=base.packets,
        )
    with pytest.raises(RecordingError, match="at least one packet"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=(),
        )


def test_packets_must_remain_in_capture_order() -> None:
    base = recording()

    with pytest.raises(RecordingError, match="strictly increasing"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=(packet(10, 100), packet(9, 120)),
        )


def test_recording_cannot_span_an_esp32_reboot() -> None:
    base = recording()

    with pytest.raises(RecordingError, match="boot_id"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=(packet(10, 100, boot_id=7), packet(11, 120, boot_id=8)),
        )


def test_load_detects_metadata_sample_count_tampering(tmp_path: Path) -> None:
    path = save_recording(recording(), tmp_path)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["sample_count"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RecordingError, match="sample_count"):
        load_recording(path)
