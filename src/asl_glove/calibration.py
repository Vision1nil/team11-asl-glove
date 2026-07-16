"""Direction-safe flex-sensor calibration owned by the R4."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from asl_glove.protocol import ADC_MAX, ADC_MIN, FLEX_CHANNELS, SCHEMA_VERSION, SensorPacket

CALIBRATION_SCHEMA_VERSION = 1
DEFAULT_MINIMUM_SPAN = 50


class CalibrationError(ValueError):
    """Raised when calibration data cannot safely normalize sensor readings."""


def _adc_integer(value: object, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not ADC_MIN <= value <= ADC_MAX:
        raise CalibrationError(f"{description} must be an integer from {ADC_MIN} to {ADC_MAX}")
    return value


@dataclass(frozen=True, slots=True)
class FingerCalibration:
    channel: str
    straight: int
    bent: int
    minimum_span: int = DEFAULT_MINIMUM_SPAN

    def __post_init__(self) -> None:
        if self.channel not in FLEX_CHANNELS:
            raise CalibrationError(f"Unknown flex channel: {self.channel}")
        _adc_integer(self.straight, f"{self.channel} straight")
        _adc_integer(self.bent, f"{self.channel} bent")
        if isinstance(self.minimum_span, bool) or not isinstance(self.minimum_span, int):
            raise CalibrationError("minimum_span must be a positive integer")
        if self.minimum_span <= 0:
            raise CalibrationError("minimum_span must be a positive integer")

        span = abs(self.bent - self.straight)
        if span < self.minimum_span:
            raise CalibrationError(
                f"{self.channel} calibration span {span} is below minimum {self.minimum_span}"
            )

    def normalize(self, reading: int) -> float:
        raw = _adc_integer(reading, f"{self.channel} reading")
        normalized = (raw - self.straight) / (self.bent - self.straight)
        return max(0.0, min(1.0, normalized))


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    sensors: tuple[
        FingerCalibration,
        FingerCalibration,
        FingerCalibration,
        FingerCalibration,
        FingerCalibration,
    ]

    def __post_init__(self) -> None:
        channels = tuple(sensor.channel for sensor in self.sensors)
        if channels != FLEX_CHANNELS:
            raise CalibrationError(
                "Calibration sensors must contain exactly five channels in thumb-to-pinky order"
            )

    @classmethod
    def from_references(
        cls,
        straight: Sequence[object],
        bent: Sequence[object],
        *,
        minimum_span: int = DEFAULT_MINIMUM_SPAN,
    ) -> CalibrationProfile:
        if len(straight) != len(FLEX_CHANNELS) or len(bent) != len(FLEX_CHANNELS):
            raise CalibrationError("Calibration requires exactly five straight and bent values")

        sensors = tuple(
            FingerCalibration(
                channel=channel,
                straight=straight_value,  # type: ignore[arg-type]
                bent=bent_value,  # type: ignore[arg-type]
                minimum_span=minimum_span,
            )
            for channel, straight_value, bent_value in zip(
                FLEX_CHANNELS, straight, bent, strict=True
            )
        )
        return cls(sensors=sensors)  # type: ignore[arg-type]

    @property
    def calibration_id(self) -> str:
        canonical = {
            "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
            "sensors": [
                {
                    "channel": sensor.channel,
                    "straight": sensor.straight,
                    "bent": sensor.bent,
                    "minimum_span": sensor.minimum_span,
                }
                for sensor in self.sensors
            ],
        }
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]

    def normalize(self, readings: Sequence[int]) -> tuple[float, float, float, float, float]:
        if len(readings) != len(FLEX_CHANNELS):
            raise CalibrationError("A sensor sample must contain exactly five readings")
        values = tuple(
            sensor.normalize(reading)
            for sensor, reading in zip(self.sensors, readings, strict=True)
        )
        return values  # type: ignore[return-value]

    def to_json(self) -> str:
        payload = {
            "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
            "calibration_id": self.calibration_id,
            "sensors": [
                {
                    "channel": sensor.channel,
                    "straight": sensor.straight,
                    "bent": sensor.bent,
                    "minimum_span": sensor.minimum_span,
                }
                for sensor in self.sensors
            ],
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, value: str) -> CalibrationProfile:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            raise CalibrationError("Calibration must be a valid JSON object") from exc
        if not isinstance(payload, dict):
            raise CalibrationError("Calibration must be a valid JSON object")

        version = payload.get("calibration_schema_version")
        if version != CALIBRATION_SCHEMA_VERSION:
            raise CalibrationError(f"Unsupported calibration schema: {version}")

        raw_sensors = payload.get("sensors")
        if not isinstance(raw_sensors, list) or len(raw_sensors) != len(FLEX_CHANNELS):
            raise CalibrationError("Calibration must contain exactly five sensor records")

        sensors: list[FingerCalibration] = []
        for raw_sensor in raw_sensors:
            if not isinstance(raw_sensor, dict):
                raise CalibrationError("Each calibration sensor must be a JSON object")
            try:
                sensor = FingerCalibration(
                    channel=raw_sensor["channel"],
                    straight=raw_sensor["straight"],
                    bent=raw_sensor["bent"],
                    minimum_span=raw_sensor["minimum_span"],
                )
            except KeyError as exc:
                raise CalibrationError(f"Missing calibration field: {exc.args[0]}") from exc
            sensors.append(sensor)

        profile = cls(sensors=tuple(sensors))  # type: ignore[arg-type]
        if payload.get("calibration_id") != profile.calibration_id:
            raise CalibrationError("Stored calibration_id does not match calibration contents")
        return profile


@dataclass(frozen=True, slots=True)
class NormalizedSample:
    boot_id: int
    sequence: int
    timestamp_ms: int
    flex: tuple[float, float, float, float, float]
    calibration_id: str


def normalize_packet(packet: SensorPacket, profile: CalibrationProfile) -> NormalizedSample:
    if packet.schema_version != SCHEMA_VERSION:
        raise CalibrationError(f"Cannot normalize sensor schema {packet.schema_version}")
    return NormalizedSample(
        boot_id=packet.boot_id,
        sequence=packet.sequence,
        timestamp_ms=packet.timestamp_ms,
        flex=profile.normalize(packet.flex),
        calibration_id=profile.calibration_id,
    )


def save_calibration(profile: CalibrationProfile, path: str | Path) -> None:
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(profile.to_json())


def load_calibration(path: str | Path) -> CalibrationProfile:
    return CalibrationProfile.from_json(Path(path).read_text(encoding="utf-8"))
