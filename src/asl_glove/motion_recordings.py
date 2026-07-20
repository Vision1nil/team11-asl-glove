"""Immutable recording storage for exact schema-v2 wrist-motion samples."""

from __future__ import annotations

import csv
import errno
import io
import json
import os
import stat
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
UINT32_MODULUS = UINT32_MAX + 1
UINT32_FORWARD_DELTA_LIMIT = UINT32_MODULUS // 2


class MotionRecordingError(ValueError):
    """Raised when a wrist-motion recording is incomplete or inconsistent."""


class MotionRecordingSymlinkError(MotionRecordingError):
    """Raised when immutable raw storage contains a symlink."""


def _safe_text_id(value: object, field: str) -> str:
    if not isinstance(value, str) or RECORDING_ID_PATTERN.fullmatch(value) is None:
        raise MotionRecordingError(
            f"{field} must use 1-64 letters, numbers, underscores, or hyphens"
        )
    return value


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


def _capture_id(value: object) -> int:
    result = _integer(value, "capture_id", minimum=1)
    if result > UINT32_MAX:
        raise MotionRecordingError(f"capture_id must be at most {UINT32_MAX}")
    return result


def _is_strictly_forward_uint32(previous: int, current: int) -> bool:
    delta = (current - previous) & UINT32_MAX
    return 0 < delta < UINT32_FORWARD_DELTA_LIMIT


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
    expected_capture_id = _capture_id(first.capture_id)

    for index, packet in enumerate(values):
        if packet.schema_version != 2:
            raise MotionRecordingError("Motion recordings require wire schema version 2")
        if _uint32(packet.boot_id, "boot_id") != expected_boot_id:
            raise MotionRecordingError("A motion recording cannot span more than one boot_id")
        if _capture_id(packet.capture_id) != expected_capture_id:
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
            if not _is_strictly_forward_uint32(previous.sequence, packet.sequence):
                raise MotionRecordingError(
                    "Packet sequence must move strictly forward in uint32 order"
                )
            if not _is_strictly_forward_uint32(
                previous.timestamp_ms,
                packet.timestamp_ms,
            ):
                raise MotionRecordingError(
                    "Packet timestamp_ms must move strictly forward in uint32 order"
                )

    return values


@dataclass(frozen=True, slots=True)
class MotionRecording:
    recording_id: str
    session_id: str
    label: str
    calibration_id: str
    imu_profile_id: str
    started_at: datetime
    packets: tuple[SensorPacket, ...]

    def __post_init__(self) -> None:
        _safe_text_id(self.recording_id, "recording_id")
        _safe_text_id(self.session_id, "session_id")
        _safe_text_id(self.calibration_id, "calibration_id")
        _safe_text_id(self.imu_profile_id, "imu_profile_id")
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
            "calibration_id": self.calibration_id,
            "imu_profile_id": self.imu_profile_id,
            "started_at": self.started_at.isoformat(),
            "sample_count": len(self.packets),
            "boot_id": first.boot_id,
            "capture_id": first.capture_id,
            "first_sequence": first.sequence,
            "last_sequence": self.packets[-1].sequence,
            "duration_ms": (self.packets[-1].timestamp_ms - first.timestamp_ms) & UINT32_MAX,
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
        "capture_id": _capture_id(packet.capture_id),
        **dict(zip(FLEX_CHANNELS, packet.flex, strict=True)),
        **dict(zip(MOTION_IMU_CHANNELS[:3], gyro, strict=True)),
        **dict(zip(MOTION_IMU_CHANNELS[3:], angles, strict=True)),
    }


def _canonical_packet(packet: SensorPacket) -> SensorPacket:
    """Select only the eleven immutable model channels from live telemetry."""
    return SensorPacket(
        schema_version=packet.schema_version,
        boot_id=packet.boot_id,
        sequence=packet.sequence,
        timestamp_ms=packet.timestamp_ms,
        flex=packet.flex,
        capture_id=packet.capture_id,
        gyro_mdps=packet.gyro_mdps,
        angle_mdeg=packet.angle_mdeg,
        accel_mg=None,
    )


def save_motion_recording(recording: MotionRecording, root: str | Path) -> Path:
    """Atomically publish one immutable wrist-motion recording directory."""
    canonical = MotionRecording(
        recording_id=recording.recording_id,
        session_id=recording.session_id,
        label=recording.label,
        calibration_id=recording.calibration_id,
        imu_profile_id=recording.imu_profile_id,
        started_at=recording.started_at,
        packets=tuple(_canonical_packet(packet) for packet in recording.packets),
    )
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
            json.dump(canonical.metadata(), handle, indent=2, sort_keys=True)
            handle.write("\n")
        with (staged_recording / "samples.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MOTION_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(_packet_row(packet) for packet in canonical.packets)

        if load_motion_recording(staged_recording) != canonical:
            raise MotionRecordingError("Staged motion recording does not match capture")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), destination)
        atomic_publish_directory(staged_recording, destination)
    return destination


def _regular_file_bytes_at(directory_fd: int, name: str) -> bytes:
    try:
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISLNK(before.st_mode):
            raise MotionRecordingSymlinkError(f"{name} must not be a symlink")
        if not stat.S_ISREG(before.st_mode):
            raise MotionRecordingError(f"{name} must be a regular file")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(name, flags, dir_fd=directory_fd)
    except MotionRecordingError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MotionRecordingSymlinkError(f"{name} must not be a symlink") from exc
        raise MotionRecordingError(f"Could not safely open {name}: {exc}") from exc
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise MotionRecordingError(f"{name} must be a regular file")
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise MotionRecordingError(f"{name} changed while it was being opened")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            return handle.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def read_motion_recording_bytes(recording_fd: int) -> tuple[bytes, bytes]:
    """Read each immutable raw file once relative to one held recording directory."""
    return (
        _regular_file_bytes_at(recording_fd, "metadata.json"),
        _regular_file_bytes_at(recording_fd, "samples.csv"),
    )


def _decode_raw_file(raw: bytes, name: str) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MotionRecordingError(f"{name} must be valid UTF-8") from exc


def _read_metadata(raw: bytes) -> dict[str, object]:
    try:
        payload = json.loads(_decode_raw_file(raw, "metadata.json"))
    except json.JSONDecodeError as exc:
        raise MotionRecordingError(f"Could not read motion recording metadata: {exc}") from exc
    if not isinstance(payload, dict):
        raise MotionRecordingError("Motion recording metadata must be a JSON object")
    if payload.get("recording_schema_version") != MOTION_RECORDING_SCHEMA_VERSION:
        raise MotionRecordingError(
            f"Unsupported motion recording schema: {payload.get('recording_schema_version')}"
        )
    return payload


def _read_packets(raw: bytes) -> tuple[SensorPacket, ...]:
    try:
        with io.StringIO(_decode_raw_file(raw, "samples.csv"), newline="") as handle:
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
    except (csv.Error, MotionRecordingError) as exc:
        if isinstance(exc, MotionRecordingError):
            raise
        raise MotionRecordingError(f"Could not read motion recording samples: {exc}") from exc
    return tuple(packets)


def load_motion_recording_bytes(
    recording_name: str,
    metadata_bytes: bytes,
    samples_bytes: bytes,
) -> MotionRecording:
    """Parse and cross-check one recording from one exact raw byte snapshot."""
    metadata = _read_metadata(metadata_bytes)
    packets = _read_packets(samples_bytes)
    for field in (
        "recording_id",
        "session_id",
        "label",
        "calibration_id",
        "imu_profile_id",
        "started_at",
    ):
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
        calibration_id=metadata["calibration_id"],
        imu_profile_id=metadata["imu_profile_id"],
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
    if recording_name != recording.recording_id:
        raise MotionRecordingError("Motion recording folder name does not match recording_id")
    return recording


def load_motion_recording(path: str | Path) -> MotionRecording:
    """Load one recording through a held no-follow directory descriptor."""
    recording_path = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        before = recording_path.lstat()
        if stat.S_ISLNK(before.st_mode):
            raise MotionRecordingSymlinkError("Motion recording directory must not be a symlink")
        if not stat.S_ISDIR(before.st_mode):
            raise MotionRecordingError("Motion recording path must be a directory")
        if recording_path.name:
            parent_descriptor = os.open(recording_path.parent, flags)
            try:
                descriptor = os.open(
                    recording_path.name,
                    flags,
                    dir_fd=parent_descriptor,
                )
            finally:
                os.close(parent_descriptor)
        else:
            descriptor = os.open(recording_path, flags)
    except MotionRecordingError:
        raise
    except OSError as exc:
        raise MotionRecordingError(
            f"Could not safely open motion recording directory: {exc}"
        ) from exc
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISDIR(opened.st_mode):
            raise MotionRecordingError("Motion recording path must be a directory")
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise MotionRecordingError(
                "Motion recording directory changed while it was being opened"
            )
        metadata_bytes, samples_bytes = read_motion_recording_bytes(descriptor)
    finally:
        os.close(descriptor)
    return load_motion_recording_bytes(
        recording_path.name,
        metadata_bytes,
        samples_bytes,
    )


__all__ = [
    "MOTION_CSV_FIELDS",
    "MOTION_RECORDING_SCHEMA_VERSION",
    "MotionRecording",
    "MotionRecordingError",
    "MotionRecordingSymlinkError",
    "load_motion_recording",
    "load_motion_recording_bytes",
    "read_motion_recording_bytes",
    "save_motion_recording",
    "validate_motion_packets",
]
