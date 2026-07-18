"""Immutable recording storage for exact schema-v2 wrist-motion samples."""

from __future__ import annotations

import csv
import errno
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from asl_glove.filesystem import atomic_publish_directory
from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.protocol import (
    ADC_MAX,
    ADC_MIN,
    ANGLE_MDEG_LIMIT,
    FLEX_CHANNELS,
    GYRO_MDPS_LIMIT,
    UINT32_MAX,
    SensorPacket,
)
from asl_glove.recordings import RECORDING_ID_PATTERN

MOTION_RECORDING_SCHEMA_VERSION = 2
MOTION_IMU_CHANNELS = (
    "gyro_x_mdps",
    "gyro_y_mdps",
    "gyro_z_mdps",
    "angle_x_mdeg",
    "angle_y_mdeg",
    "angle_z_mdeg",
)
MOTION_CHANNELS = (*FLEX_CHANNELS, *MOTION_IMU_CHANNELS)
MOTION_CSV_FIELDS = (
    "boot_id",
    "sequence",
    "timestamp_ms",
    "capture_id",
    *MOTION_CHANNELS,
)


class MotionRecordingError(ValueError):
    """Raised when a wrist-motion recording is incomplete or inconsistent."""


def _integer(value: object, field: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MotionRecordingError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise MotionRecordingError(f"{field} must be at least {minimum}")
    return value


def _uint32(value: object, field: str) -> int:
    result = _integer(value, field, minimum=0)
    if result > UINT32_MAX:
        raise MotionRecordingError(f"{field} must be at most {UINT32_MAX}")
    return result


def _motion_vector(
    value: object,
    field: str,
    *,
    limit: int,
) -> tuple[int, int, int]:
    if not isinstance(value, tuple) or len(value) != 3:
        raise MotionRecordingError(f"{field} must contain exactly three integer values")
    values = tuple(_integer(item, f"{field}[{index}]") for index, item in enumerate(value))
    for index, item in enumerate(values):
        if not -limit <= item <= limit:
            raise MotionRecordingError(
                f"{field}[{index}] must be an integer from {-limit} to {limit}"
            )
    return values  # type: ignore[return-value]


def validate_motion_packets(packets: Sequence[SensorPacket]) -> tuple[SensorPacket, ...]:
    """Return one validated, immutable 30-sample schema-v2 capture window."""
    values = tuple(packets)
    if len(values) != MOTION_REQUIRED_SAMPLES:
        raise MotionRecordingError(
            f"Motion recordings require exactly {MOTION_REQUIRED_SAMPLES} samples"
        )

    first = values[0]
    expected_boot_id = _uint32(first.boot_id, "boot_id")
    expected_capture_id = _uint32(first.capture_id, "capture_id")

    for index, packet in enumerate(values):
        if packet.schema_version != 2:
            raise MotionRecordingError("Motion recordings require wire schema version 2")
        if _uint32(packet.boot_id, "boot_id") != expected_boot_id:
            raise MotionRecordingError("A motion recording cannot span more than one boot_id")
        if _uint32(packet.capture_id, "capture_id") != expected_capture_id:
            raise MotionRecordingError("A motion recording cannot span more than one capture_id")
        _uint32(packet.sequence, "sequence")
        _uint32(packet.timestamp_ms, "timestamp_ms")
        if not isinstance(packet.flex, tuple) or len(packet.flex) != len(FLEX_CHANNELS):
            raise MotionRecordingError("flex must contain exactly five ADC readings")
        for channel, raw in zip(FLEX_CHANNELS, packet.flex, strict=True):
            value = _integer(raw, channel)
            if not ADC_MIN <= value <= ADC_MAX:
                raise MotionRecordingError(
                    f"{channel} must be an integer from {ADC_MIN} to {ADC_MAX}"
                )
        _motion_vector(packet.gyro_mdps, "gyro_mdps", limit=GYRO_MDPS_LIMIT)
        _motion_vector(packet.angle_mdeg, "angle_mdeg", limit=ANGLE_MDEG_LIMIT)

        if index:
            previous = values[index - 1]
            if packet.sequence <= previous.sequence:
                raise MotionRecordingError("Packet sequence must be strictly increasing")
            if packet.timestamp_ms < previous.timestamp_ms:
                raise MotionRecordingError("Packet timestamp_ms must be non-decreasing")

    return values


@dataclass(frozen=True, slots=True)
class MotionRecording:
    recording_id: str
    session_id: str
    label: str
    started_at: datetime
    packets: tuple[SensorPacket, ...]

    def __post_init__(self) -> None:
        if not RECORDING_ID_PATTERN.fullmatch(self.recording_id):
            raise MotionRecordingError(
                "recording_id must use 1-64 letters, numbers, underscores, or hyphens"
            )
        if not RECORDING_ID_PATTERN.fullmatch(self.session_id):
            raise MotionRecordingError(
                "session_id must use 1-64 letters, numbers, underscores, or hyphens"
            )
        if self.label not in MOTION_LABELS:
            raise MotionRecordingError(f"label must be one of {', '.join(MOTION_LABELS)}")
        if self.started_at.tzinfo is None or self.started_at.utcoffset() is None:
            raise MotionRecordingError("started_at must include a timezone")
        validate_motion_packets(self.packets)

    def metadata(self) -> dict[str, object]:
        first = self.packets[0]
        return {
            "recording_schema_version": MOTION_RECORDING_SCHEMA_VERSION,
            "wire_schema_version": 2,
            "recording_id": self.recording_id,
            "session_id": self.session_id,
            "label": self.label,
            "started_at": self.started_at.isoformat(),
            "sample_count": len(self.packets),
            "boot_id": first.boot_id,
            "capture_id": first.capture_id,
            "first_sequence": first.sequence,
            "last_sequence": self.packets[-1].sequence,
            "duration_ms": self.packets[-1].timestamp_ms - first.timestamp_ms,
            "channels": list(MOTION_CHANNELS),
        }


def _packet_row(packet: SensorPacket) -> dict[str, int]:
    gyro = _motion_vector(
        packet.gyro_mdps,
        "gyro_mdps",
        limit=GYRO_MDPS_LIMIT,
    )
    angles = _motion_vector(
        packet.angle_mdeg,
        "angle_mdeg",
        limit=ANGLE_MDEG_LIMIT,
    )
    return {
        "boot_id": packet.boot_id,
        "sequence": packet.sequence,
        "timestamp_ms": packet.timestamp_ms,
        "capture_id": _uint32(packet.capture_id, "capture_id"),
        **dict(zip(FLEX_CHANNELS, packet.flex, strict=True)),
        **dict(zip(MOTION_IMU_CHANNELS[:3], gyro, strict=True)),
        **dict(zip(MOTION_IMU_CHANNELS[3:], angles, strict=True)),
    }


def save_motion_recording(recording: MotionRecording, root: str | Path) -> Path:
    """Atomically publish one immutable wrist-motion recording directory."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    destination = root_path / recording.recording_id
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), destination)

    with tempfile.TemporaryDirectory(
        prefix=f".{recording.recording_id}-",
        suffix=".tmp",
        dir=root_path,
        ignore_cleanup_errors=False,
    ) as staging_name:
        staged_recording = Path(staging_name) / recording.recording_id
        staged_recording.mkdir()
        with (staged_recording / "metadata.json").open("x", encoding="utf-8") as handle:
            json.dump(recording.metadata(), handle, indent=2, sort_keys=True)
            handle.write("\n")
        with (staged_recording / "samples.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MOTION_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(_packet_row(packet) for packet in recording.packets)

        if load_motion_recording(staged_recording) != recording:
            raise MotionRecordingError("Staged motion recording does not match capture")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), destination)
        atomic_publish_directory(staged_recording, destination)
    return destination


def _read_metadata(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MotionRecordingError(f"Could not read motion recording metadata: {exc}") from exc
    if not isinstance(payload, dict):
        raise MotionRecordingError("Motion recording metadata must be a JSON object")
    if payload.get("recording_schema_version") != MOTION_RECORDING_SCHEMA_VERSION:
        raise MotionRecordingError(
            f"Unsupported motion recording schema: {payload.get('recording_schema_version')}"
        )
    return payload


def _read_packets(path: Path) -> tuple[SensorPacket, ...]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, strict=True)
            if tuple(reader.fieldnames or ()) != MOTION_CSV_FIELDS:
                raise MotionRecordingError("Motion recording CSV header does not match schema v2")
            packets: list[SensorPacket] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise MotionRecordingError(
                        f"Motion samples row {row_number} has unexpected extra columns"
                    )
                try:
                    packets.append(
                        SensorPacket(
                            schema_version=2,
                            boot_id=int(row["boot_id"]),
                            sequence=int(row["sequence"]),
                            timestamp_ms=int(row["timestamp_ms"]),
                            capture_id=int(row["capture_id"]),
                            flex=tuple(int(row[channel]) for channel in FLEX_CHANNELS),
                            gyro_mdps=tuple(
                                int(row[channel]) for channel in MOTION_IMU_CHANNELS[:3]
                            ),
                            angle_mdeg=tuple(
                                int(row[channel]) for channel in MOTION_IMU_CHANNELS[3:]
                            ),
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise MotionRecordingError(
                        f"Could not read motion samples on row {row_number}: {exc}"
                    ) from exc
    except (OSError, UnicodeError, csv.Error, MotionRecordingError) as exc:
        if isinstance(exc, MotionRecordingError):
            raise
        raise MotionRecordingError(f"Could not read motion recording samples: {exc}") from exc
    return tuple(packets)


def load_motion_recording(path: str | Path) -> MotionRecording:
    """Load and cross-check one exact immutable motion recording."""
    recording_path = Path(path)
    metadata = _read_metadata(recording_path / "metadata.json")
    packets = _read_packets(recording_path / "samples.csv")
    for field in ("recording_id", "session_id", "label", "started_at"):
        if not isinstance(metadata.get(field), str):
            raise MotionRecordingError(f"Motion metadata field {field} must be text")
    try:
        started_at = datetime.fromisoformat(metadata["started_at"])
    except ValueError as exc:
        raise MotionRecordingError("Motion started_at is not a valid ISO timestamp") from exc

    recording = MotionRecording(
        recording_id=metadata["recording_id"],
        session_id=metadata["session_id"],
        label=metadata["label"],
        started_at=started_at,
        packets=packets,
    )
    expected = recording.metadata()
    if metadata != expected:
        differing = next(
            (
                field
                for field in sorted(set(metadata) | set(expected))
                if metadata.get(field) != expected.get(field)
            ),
            "fields",
        )
        raise MotionRecordingError(f"Motion recording metadata {differing} does not match samples")
    if recording_path.name != recording.recording_id:
        raise MotionRecordingError("Motion recording folder name does not match recording_id")
    return recording


__all__ = [
    "MOTION_CSV_FIELDS",
    "MOTION_RECORDING_SCHEMA_VERSION",
    "MotionRecording",
    "MotionRecordingError",
    "load_motion_recording",
    "save_motion_recording",
    "validate_motion_packets",
]
