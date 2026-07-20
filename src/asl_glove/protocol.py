"""Versioned wire contract between the ESP32 and the R4."""

from __future__ import annotations

import json
from dataclasses import dataclass

SCHEMA_VERSION = 1
MOTION_SCHEMA_VERSION = 2
ADC_MIN = 0
ADC_MAX = 4095
MAX_WIRE_BYTES = 512
UINT32_MAX = 4_294_967_295
FLEX_CHANNELS = ("thumb", "index", "middle", "ring", "pinky")
REQUIRED_FIELDS = ("schema_version", "boot_id", "sequence", "timestamp_ms", "flex")
V1_FORBIDDEN_FIELDS = ("message_type", "capture_id", "gyro_mdps", "angle_mdeg", "accel_mg")
V2_REQUIRED_FIELDS = ("message_type", "capture_id", "gyro_mdps", "angle_mdeg")
GYRO_MDPS_LIMIT = 500_000
ANGLE_MDEG_LIMIT = 2_000_000
ACCEL_MG_LIMIT = 16_000


class SensorPacketError(ValueError):
    """Raised when one serial line does not satisfy the sensor wire contract."""


@dataclass(frozen=True, slots=True)
class SensorPacket:
    schema_version: int
    boot_id: int
    sequence: int
    timestamp_ms: int
    flex: tuple[int, int, int, int, int]
    capture_id: int | None = None
    gyro_mdps: tuple[int, int, int] | None = None
    angle_mdeg: tuple[int, int, int] | None = None
    accel_mg: tuple[int, int, int] | None = None


def _decode_line(line: str | bytes) -> str:
    if isinstance(line, bytes):
        if len(line) > MAX_WIRE_BYTES:
            raise SensorPacketError(f"Packet exceeds maximum wire length of {MAX_WIRE_BYTES} bytes")
        try:
            return line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SensorPacketError("Packet must be a valid JSON object encoded as UTF-8") from exc

    if len(line.encode("utf-8")) > MAX_WIRE_BYTES:
        raise SensorPacketError(f"Packet exceeds maximum wire length of {MAX_WIRE_BYTES} bytes")
    return line


def _uint32_integer(payload: dict[str, object], field: str) -> int:
    value = payload[field]
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= UINT32_MAX:
        raise SensorPacketError(f"{field} must be an integer from 0 to {UINT32_MAX}")
    return value


def _common_packet_fields(
    payload: dict[str, object],
) -> tuple[int, int, int, tuple[int, int, int, int, int]]:
    boot_id = _uint32_integer(payload, "boot_id")
    sequence = _uint32_integer(payload, "sequence")
    timestamp_ms = _uint32_integer(payload, "timestamp_ms")

    raw_flex = payload["flex"]
    if not isinstance(raw_flex, list) or len(raw_flex) != len(FLEX_CHANNELS):
        raise SensorPacketError("flex must contain exactly five ADC readings")

    flex: list[int] = []
    for index, value in enumerate(raw_flex):
        if isinstance(value, bool) or not isinstance(value, int) or not ADC_MIN <= value <= ADC_MAX:
            raise SensorPacketError(f"flex[{index}] must be an integer from {ADC_MIN} to {ADC_MAX}")
        flex.append(value)

    return (
        boot_id,
        sequence,
        timestamp_ms,
        (flex[0], flex[1], flex[2], flex[3], flex[4]),
    )


def _parse_v1(payload: dict[str, object]) -> SensorPacket:
    for field in V1_FORBIDDEN_FIELDS:
        if field in payload:
            raise SensorPacketError(f"schema_version 1 does not allow field: {field}")

    boot_id, sequence, timestamp_ms, flex = _common_packet_fields(payload)
    return SensorPacket(
        schema_version=SCHEMA_VERSION,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=timestamp_ms,
        flex=flex,
    )


def _signed_vector(
    payload: dict[str, object],
    field: str,
    *,
    limit: int,
) -> tuple[int, int, int]:
    values = payload[field]
    if not isinstance(values, list) or len(values) != 3:
        raise SensorPacketError(f"{field} must contain exactly three integer axes")

    parsed: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int) or not -limit <= value <= limit:
            raise SensorPacketError(f"{field}[{index}] must be an integer from {-limit} to {limit}")
        parsed.append(value)
    return parsed[0], parsed[1], parsed[2]


def _parse_v2(payload: dict[str, object]) -> SensorPacket:
    for field in V2_REQUIRED_FIELDS:
        if field not in payload:
            raise SensorPacketError(f"Missing required field: {field}")
    if payload["message_type"] != "sample":
        raise SensorPacketError("message_type must be exactly 'sample'")

    capture_id = _uint32_integer(payload, "capture_id")
    gyro_mdps = _signed_vector(payload, "gyro_mdps", limit=GYRO_MDPS_LIMIT)
    angle_mdeg = _signed_vector(payload, "angle_mdeg", limit=ANGLE_MDEG_LIMIT)
    accel_mg = (
        _signed_vector(payload, "accel_mg", limit=ACCEL_MG_LIMIT) if "accel_mg" in payload else None
    )
    boot_id, sequence, timestamp_ms, flex = _common_packet_fields(payload)
    return SensorPacket(
        schema_version=MOTION_SCHEMA_VERSION,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=timestamp_ms,
        flex=flex,
        capture_id=capture_id,
        gyro_mdps=gyro_mdps,
        angle_mdeg=angle_mdeg,
        accel_mg=accel_mg,
    )


def parse_sensor_packet(line: str | bytes) -> SensorPacket:
    """Parse and validate one newline-delimited ESP32 sensor packet."""
    text = _decode_line(line)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SensorPacketError("Packet must be a valid JSON object") from exc

    if not isinstance(payload, dict):
        raise SensorPacketError("Packet must be a valid JSON object")

    for field in REQUIRED_FIELDS:
        if field not in payload:
            raise SensorPacketError(f"Missing required field: {field}")

    schema_version = payload["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise SensorPacketError("schema_version must be an integer")
    if schema_version == SCHEMA_VERSION:
        return _parse_v1(payload)
    if schema_version == MOTION_SCHEMA_VERSION:
        return _parse_v2(payload)
    raise SensorPacketError(f"Unsupported schema_version {schema_version}")
