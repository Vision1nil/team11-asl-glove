"""Versioned wire contract between the ESP32 and the R4."""

from __future__ import annotations

import json
from dataclasses import dataclass

SCHEMA_VERSION = 1
ADC_MIN = 0
ADC_MAX = 4095
MAX_WIRE_BYTES = 512
UINT32_MAX = 4_294_967_295
FLEX_CHANNELS = ("thumb", "index", "middle", "ring", "pinky")
REQUIRED_FIELDS = ("schema_version", "boot_id", "sequence", "timestamp_ms", "flex")


class SensorPacketError(ValueError):
    """Raised when one serial line does not satisfy the sensor wire contract."""


@dataclass(frozen=True, slots=True)
class SensorPacket:
    schema_version: int
    boot_id: int
    sequence: int
    timestamp_ms: int
    flex: tuple[int, int, int, int, int]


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
    if schema_version != SCHEMA_VERSION:
        raise SensorPacketError(f"Unsupported schema_version {schema_version}")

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

    return SensorPacket(
        schema_version=schema_version,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=timestamp_ms,
        flex=(flex[0], flex[1], flex[2], flex[3], flex[4]),
    )
