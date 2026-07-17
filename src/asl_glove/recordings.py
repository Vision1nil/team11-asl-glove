"""Immutable recording-level storage for raw ESP32 sensor packets."""

from __future__ import annotations

import csv
import ctypes
import errno
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from asl_glove.protocol import FLEX_CHANNELS, SensorPacket, SensorPacketError, parse_sensor_packet

RECORDING_SCHEMA_VERSION = 1
RECORDING_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
CSV_FIELDS = ("boot_id", "sequence", "timestamp_ms", *FLEX_CHANNELS)
AT_FDCWD = -100
RENAME_NOREPLACE = 0x1
RENAME_EXCL = 0x4


class RecordingError(ValueError):
    """Raised when a recording would be unsafe, incomplete, or inconsistent."""


def _atomic_publish_directory(source: Path, destination: Path) -> None:
    """Atomically rename a directory only when the destination does not exist."""
    if sys.platform == "darwin":
        symbol = "renamex_np"
        argument_types = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        arguments: tuple[object, ...] = (
            os.fsencode(source),
            os.fsencode(destination),
            RENAME_EXCL,
        )
    elif sys.platform.startswith("linux"):
        symbol = "renameat2"
        argument_types = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        arguments = (
            AT_FDCWD,
            os.fsencode(source),
            AT_FDCWD,
            os.fsencode(destination),
            RENAME_NOREPLACE,
        )
    else:
        raise OSError(
            errno.ENOSYS,
            "Atomic no-clobber directory publication is unsupported on this platform",
            destination,
        )

    libc = ctypes.CDLL(None, use_errno=True)
    try:
        native_rename = getattr(libc, symbol)
    except AttributeError as exc:
        raise OSError(
            errno.ENOSYS,
            f"Atomic no-clobber directory publication requires libc {symbol}",
            destination,
        ) from exc

    native_rename.argtypes = argument_types
    native_rename.restype = ctypes.c_int
    ctypes.set_errno(0)
    if native_rename(*arguments) != 0:
        error_number = ctypes.get_errno() or errno.EIO
        raise OSError(error_number, os.strerror(error_number), destination)


@dataclass(frozen=True, slots=True)
class Recording:
    recording_id: str
    session_id: str
    label: str
    calibration_id: str
    started_at: datetime
    packets: tuple[SensorPacket, ...]

    def __post_init__(self) -> None:
        if not RECORDING_ID_PATTERN.fullmatch(self.recording_id):
            raise RecordingError(
                "recording_id must use 1-64 letters, numbers, underscores, or hyphens"
            )
        if not RECORDING_ID_PATTERN.fullmatch(self.session_id):
            raise RecordingError(
                "session_id must use 1-64 letters, numbers, underscores, or hyphens"
            )
        if not self.label.strip():
            raise RecordingError("label must not be blank")
        if not self.calibration_id.strip():
            raise RecordingError("calibration_id must not be blank")
        if self.started_at.tzinfo is None or self.started_at.utcoffset() is None:
            raise RecordingError("started_at must include a timezone")
        if not self.packets:
            raise RecordingError("A recording requires at least one packet")

        boot_id = self.packets[0].boot_id
        if any(packet.boot_id != boot_id for packet in self.packets[1:]):
            raise RecordingError("A recording cannot span more than one ESP32 boot_id")

        for previous, current in zip(self.packets, self.packets[1:], strict=False):
            if current.sequence <= previous.sequence:
                raise RecordingError("Packet sequence must be strictly increasing")
            if current.timestamp_ms < previous.timestamp_ms:
                raise RecordingError("Packet timestamp_ms must be non-decreasing")

    def metadata(self) -> dict[str, object]:
        return {
            "recording_schema_version": RECORDING_SCHEMA_VERSION,
            "recording_id": self.recording_id,
            "session_id": self.session_id,
            "label": self.label,
            "calibration_id": self.calibration_id,
            "started_at": self.started_at.isoformat(),
            "sample_count": len(self.packets),
            "boot_id": self.packets[0].boot_id,
            "first_sequence": self.packets[0].sequence,
            "last_sequence": self.packets[-1].sequence,
            "duration_ms": self.packets[-1].timestamp_ms - self.packets[0].timestamp_ms,
            "channels": list(FLEX_CHANNELS),
        }


def save_recording(recording: Recording, root: str | Path) -> Path:
    """Validate and atomically publish one immutable recording directory."""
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
        staging_container = Path(staging_name)
        staged_recording = staging_container / recording.recording_id
        staged_recording.mkdir()

        metadata_path = staged_recording / "metadata.json"
        with metadata_path.open("x", encoding="utf-8") as handle:
            json.dump(recording.metadata(), handle, indent=2, sort_keys=True)
            handle.write("\n")

        samples_path = staged_recording / "samples.csv"
        with samples_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for packet in recording.packets:
                writer.writerow(
                    {
                        "boot_id": packet.boot_id,
                        "sequence": packet.sequence,
                        "timestamp_ms": packet.timestamp_ms,
                        **dict(zip(FLEX_CHANNELS, packet.flex, strict=True)),
                    }
                )

        if load_recording(staged_recording) != recording:
            raise RecordingError("Staged recording does not match the captured recording")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), destination)
        _atomic_publish_directory(staged_recording, destination)
        return destination


def _read_metadata(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RecordingError(f"Could not read recording metadata: {exc}") from exc
    if not isinstance(payload, dict):
        raise RecordingError("Recording metadata must be a JSON object")
    if payload.get("recording_schema_version") != RECORDING_SCHEMA_VERSION:
        raise RecordingError(
            f"Unsupported recording schema: {payload.get('recording_schema_version')}"
        )
    return payload


def _read_packets(path: Path) -> tuple[SensorPacket, ...]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, strict=True)
            if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                raise RecordingError("Recording CSV header does not match the sensor schema")
            packets: list[SensorPacket] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise RecordingError(
                        f"Recording samples row {row_number} has unexpected extra columns"
                    )
                try:
                    payload = {
                        "schema_version": 1,
                        "boot_id": int(row["boot_id"]),
                        "sequence": int(row["sequence"]),
                        "timestamp_ms": int(row["timestamp_ms"]),
                        "flex": [int(row[channel]) for channel in FLEX_CHANNELS],
                    }
                    packets.append(parse_sensor_packet(json.dumps(payload)))
                except (TypeError, ValueError, SensorPacketError) as exc:
                    raise RecordingError(
                        f"Could not read recording samples on row {row_number}: {exc}"
                    ) from exc
    except (OSError, UnicodeError, csv.Error, RecordingError) as exc:
        if isinstance(exc, RecordingError):
            raise
        raise RecordingError(f"Could not read recording samples: {exc}") from exc
    return tuple(packets)


def load_recording(path: str | Path) -> Recording:
    recording_path = Path(path)
    metadata = _read_metadata(recording_path / "metadata.json")
    packets = _read_packets(recording_path / "samples.csv")

    required_text = ("recording_id", "session_id", "label", "calibration_id", "started_at")
    for field in required_text:
        if not isinstance(metadata.get(field), str):
            raise RecordingError(f"Recording metadata field {field} must be text")

    try:
        started_at = datetime.fromisoformat(metadata["started_at"])
    except ValueError as exc:
        raise RecordingError("Recording started_at is not a valid ISO timestamp") from exc

    recording = Recording(
        recording_id=metadata["recording_id"],
        session_id=metadata["session_id"],
        label=metadata["label"],
        calibration_id=metadata["calibration_id"],
        started_at=started_at,
        packets=packets,
    )

    expected = recording.metadata()
    for field, expected_value in expected.items():
        if metadata.get(field) != expected_value:
            raise RecordingError(
                f"Recording metadata {field} does not match samples: "
                f"expected {expected_value!r}, found {metadata.get(field)!r}"
            )
    if recording_path.name != recording.recording_id:
        raise RecordingError("Recording folder name does not match recording_id")
    return recording
