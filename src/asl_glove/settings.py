"""Local configuration with explicit hardware and simulation boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

FLEX_PIN_NAMES = (
    "FLEX_PIN_THUMB",
    "FLEX_PIN_INDEX",
    "FLEX_PIN_MIDDLE",
    "FLEX_PIN_RING",
    "FLEX_PIN_PINKY",
)
SENSOR_SOURCES = frozenset({"serial", "demo"})


class SettingsError(ValueError):
    """Raised when local configuration is incomplete or internally inconsistent."""


def _text(value: object | None) -> str:
    return "" if value is None else str(value).strip()


def _positive_int(name: str, value: object | None, default: int) -> int:
    text = _text(value)
    if not text:
        return default
    try:
        parsed = int(text)
    except ValueError as exc:
        raise SettingsError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise SettingsError(f"{name} must be a positive integer")
    return parsed


def _required_absolute_path(name: str, value: object | None) -> Path:
    text = _text(value)
    if not text:
        raise SettingsError(f"{name} is required and must be an absolute path")

    path = Path(text)
    if not path.is_absolute():
        raise SettingsError(f"{name} must be an absolute path")
    return path


def _parse_flex_pins(values: Mapping[str, object]) -> tuple[int, int, int, int, int] | None:
    raw = tuple(_text(values.get(name)) for name in FLEX_PIN_NAMES)
    configured = tuple(bool(value) for value in raw)

    if not any(configured):
        return None
    if not all(configured):
        raise SettingsError("Configure all five or leave all five blank (FLEX_PIN_* values)")

    try:
        pins = tuple(int(value) for value in raw)
    except ValueError as exc:
        raise SettingsError("Each FLEX_PIN_* value must be a non-negative integer") from exc

    if any(pin < 0 for pin in pins):
        raise SettingsError("Each FLEX_PIN_* value must be a non-negative integer")
    if len(set(pins)) != len(pins):
        raise SettingsError("The five FLEX_PIN_* values must be unique")

    return pins  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated process settings shared by commands and the web service."""

    data_root: Path
    dataset_root: Path
    model_root: Path
    sensor_source: str = "serial"
    serial_port: str | None = None
    serial_baud: int = 115200
    flex_pins: tuple[int, int, int, int, int] | None = None
    web_host: str = "127.0.0.1"
    web_port: int = 8000

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> Settings:
        source = _text(values.get("SENSOR_SOURCE")) or "serial"
        if source not in SENSOR_SOURCES:
            choices = ", ".join(sorted(SENSOR_SOURCES))
            raise SettingsError(f"SENSOR_SOURCE must be one of: {choices}")

        web_port = _positive_int("WEB_PORT", values.get("WEB_PORT"), 8000)
        if web_port > 65535:
            raise SettingsError("WEB_PORT must be between 1 and 65535")

        data_root = _required_absolute_path("DATA_ROOT", values.get("DATA_ROOT"))
        raw_dataset_root = _text(values.get("DATASET_ROOT"))
        dataset_root = (
            _required_absolute_path("DATASET_ROOT", raw_dataset_root)
            if raw_dataset_root
            else data_root.parent / "datasets"
        )

        return cls(
            data_root=data_root,
            dataset_root=dataset_root,
            model_root=_required_absolute_path("MODEL_ROOT", values.get("MODEL_ROOT")),
            sensor_source=source,
            serial_port=_text(values.get("SERIAL_PORT")) or None,
            serial_baud=_positive_int("SERIAL_BAUD", values.get("SERIAL_BAUD"), 115200),
            flex_pins=_parse_flex_pins(values),
            web_host=_text(values.get("WEB_HOST")) or "127.0.0.1",
            web_port=web_port,
        )

    def require_configured_flex_pins(self) -> tuple[int, int, int, int, int]:
        """Return complete configured values; board validation remains a firmware step."""
        if self.flex_pins is None:
            raise SettingsError(
                "Configure all five FLEX_PIN_* values after the ESP32 wiring is verified"
            )
        return self.flex_pins


def load_env_file(path: str | Path) -> dict[str, str]:
    """Read the small KEY=VALUE subset used by the local project `.env` file."""
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SettingsError(f"Invalid .env entry on line {line_number}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise SettingsError(f"Invalid .env entry on line {line_number}: key is blank")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values
