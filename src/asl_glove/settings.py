"""Local configuration with explicit hardware and simulation boundaries."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

FLEX_PIN_NAMES = (
    "FLEX_PIN_THUMB",
    "FLEX_PIN_INDEX",
    "FLEX_PIN_MIDDLE",
    "FLEX_PIN_RING",
    "FLEX_PIN_PINKY",
)
SENSOR_SOURCES = frozenset({"serial", "demo"})
CAPTION_DELAYS = frozenset({"minimal", "low", "medium", "high", "xhigh"})
CAPTION_AUDIO_SAMPLE_RATE = 24_000
CAPTION_PRE_ROLL_MS = 200
CAPTION_ONSET_MS = 80
CAPTION_MIN_SPEECH_MS = 160
CAPTION_SOFT_SILENCE_MS = 200
LCD_ROTATIONS = frozenset({90, 270})
_SYMBOLIC_PIN_PATTERN = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_SAFE_SLUG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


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


def _non_negative_float(name: str, value: object | None, default: float) -> float:
    text = _text(value)
    if not text:
        return default
    try:
        parsed = float(text)
    except ValueError as exc:
        raise SettingsError(f"{name} must be a non-negative number") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise SettingsError(f"{name} must be a non-negative number")
    return parsed


def _boolean(name: str, value: object | None, default: bool) -> bool:
    text = _text(value).lower()
    if not text:
        return default
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise SettingsError(f"{name} must be true or false")


def _symbolic_pin(name: str, value: object | None, default: str) -> str:
    text = _text(value)
    if not text:
        return default
    if _SYMBOLIC_PIN_PATTERN.fullmatch(text) is None:
        raise SettingsError(f"{name} must be a symbolic board pin name such as D25 or CE0")
    return text


def _optional_symbolic_pin(name: str, value: object | None) -> str | None:
    text = _text(value)
    if not text:
        return None
    if _SYMBOLIC_PIN_PATTERN.fullmatch(text) is None:
        raise SettingsError(f"{name} must be a symbolic board pin name such as D25 or CE0")
    return text


def _validate_caption_audio_timings(
    *,
    chunk_ms: int,
    silence_ms: int,
    soft_commit_ms: int,
    max_utterance_ms: int,
) -> None:
    implicit_timings = (
        CAPTION_PRE_ROLL_MS,
        CAPTION_ONSET_MS,
        CAPTION_MIN_SPEECH_MS,
        CAPTION_SOFT_SILENCE_MS,
    )
    if any(timing % chunk_ms for timing in implicit_timings):
        raise SettingsError(
            "AUDIO_CHUNK_MS is incompatible: every caption timing must be a "
            "multiple of AUDIO_CHUNK_MS"
        )

    configured_timings = {
        "AUDIO_SILENCE_MS": silence_ms,
        "AUDIO_SOFT_COMMIT_MS": soft_commit_ms,
        "AUDIO_MAX_UTTERANCE_MS": max_utterance_ms,
    }
    for name, timing in configured_timings.items():
        if timing % chunk_ms:
            raise SettingsError(f"{name} must be a multiple of AUDIO_CHUNK_MS")

    if silence_ms < CAPTION_SOFT_SILENCE_MS:
        raise SettingsError(f"AUDIO_SILENCE_MS must be at least {CAPTION_SOFT_SILENCE_MS}")
    if max_utterance_ms < CAPTION_MIN_SPEECH_MS:
        raise SettingsError(f"AUDIO_MAX_UTTERANCE_MS must be at least {CAPTION_MIN_SPEECH_MS}")
    if soft_commit_ms > max_utterance_ms:
        raise SettingsError("AUDIO_SOFT_COMMIT_MS must not exceed AUDIO_MAX_UTTERANCE_MS")


def _required_absolute_path(name: str, value: object | None) -> Path:
    text = _text(value)
    if not text:
        raise SettingsError(f"{name} is required and must be an absolute path")

    path = Path(text)
    if not path.is_absolute():
        raise SettingsError(f"{name} must be an absolute path")
    return path


def _optional_absolute_path_pair(
    first_name: str,
    first_value: object | None,
    second_name: str,
    second_value: object | None,
) -> tuple[Path | None, Path | None]:
    first_text = _text(first_value)
    second_text = _text(second_value)
    if bool(first_text) != bool(second_text):
        raise SettingsError(f"{first_name} and {second_name} must be configured together")
    if not first_text:
        return None, None
    return (
        _required_absolute_path(first_name, first_text),
        _required_absolute_path(second_name, second_text),
    )


def _paths_overlap(first: Path, second: Path) -> bool:
    try:
        normalized_first = first.resolve(strict=False)
        normalized_second = second.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise SettingsError(f"Could not normalize storage roots: {exc}") from exc
    return (
        normalized_first == normalized_second
        or normalized_first.is_relative_to(normalized_second)
        or normalized_second.is_relative_to(normalized_first)
    )


def _validate_motion_root_isolation(
    *,
    static_roots: tuple[Path, ...],
    motion_data_root: Path | None,
    motion_model_root: Path | None,
) -> None:
    if motion_data_root is None or motion_model_root is None:
        return
    if _paths_overlap(motion_data_root, motion_model_root) or any(
        _paths_overlap(motion_root, static_root)
        for motion_root in (motion_data_root, motion_model_root)
        for static_root in static_roots
    ):
        raise SettingsError(
            "Motion storage roots must not overlap static storage roots or each other"
        )


def _optional_unified_settings(
    values: Mapping[str, object],
) -> tuple[Path | None, Path | None, Path | None, str | None]:
    root_names = (
        "UNIFIED_DATA_ROOT",
        "UNIFIED_DATASET_ROOT",
        "UNIFIED_MODEL_ROOT",
    )
    root_texts = tuple(_text(values.get(name)) for name in root_names)
    raw_imu_profile_id = values.get("IMU_PROFILE_ID")
    imu_profile_id = raw_imu_profile_id.strip() if isinstance(raw_imu_profile_id, str) else ""
    imu_profile_configured = raw_imu_profile_id is not None and (
        not isinstance(raw_imu_profile_id, str) or bool(imu_profile_id)
    )
    configured = (
        *(bool(value) for value in root_texts),
        imu_profile_configured,
    )

    if not any(configured):
        return None, None, None, None
    if not all(configured):
        raise SettingsError(
            "UNIFIED_DATA_ROOT, UNIFIED_DATASET_ROOT, UNIFIED_MODEL_ROOT, and "
            "IMU_PROFILE_ID must be configured together"
        )
    if (
        not isinstance(raw_imu_profile_id, str)
        or raw_imu_profile_id != imu_profile_id
        or (_SAFE_SLUG_PATTERN.fullmatch(imu_profile_id) is None)
    ):
        raise SettingsError(
            "IMU_PROFILE_ID must be a 1-64 character slug using only letters, "
            "numbers, underscores, and hyphens"
        )

    unified_data_root, unified_dataset_root, unified_model_root = tuple(
        _required_absolute_path(name, value)
        for name, value in zip(root_names, root_texts, strict=True)
    )
    return (
        unified_data_root,
        unified_dataset_root,
        unified_model_root,
        imu_profile_id,
    )


def _validate_unified_root_isolation(
    *,
    legacy_roots: tuple[Path, ...],
    unified_roots: tuple[Path | None, Path | None, Path | None],
) -> None:
    if any(root is None for root in unified_roots):
        return

    configured_unified_roots = tuple(root for root in unified_roots if root is not None)
    unified_roots_overlap = any(
        _paths_overlap(root, other_root)
        for index, root in enumerate(configured_unified_roots)
        for other_root in configured_unified_roots[index + 1 :]
    )
    legacy_roots_overlap = any(
        _paths_overlap(unified_root, legacy_root)
        for unified_root in configured_unified_roots
        for legacy_root in legacy_roots
    )
    if unified_roots_overlap or legacy_roots_overlap:
        raise SettingsError(
            "Unified storage roots must not overlap legacy storage roots or each other"
        )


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
    motion_data_root: Path | None = None
    motion_model_root: Path | None = None
    unified_data_root: Path | None = None
    unified_dataset_root: Path | None = None
    unified_model_root: Path | None = None
    imu_profile_id: str | None = None
    sensor_source: str = "serial"
    serial_port: str | None = None
    serial_baud: int = 115200
    flex_pins: tuple[int, int, int, int, int] | None = None
    web_host: str = "127.0.0.1"
    web_port: int = 8000
    caption_service_enabled: bool = False
    openai_api_key: str | None = field(default=None, repr=False)
    caption_model: str = "gpt-realtime-whisper"
    caption_delay: str = "low"
    audio_device: str = "default"
    audio_sample_rate: int = CAPTION_AUDIO_SAMPLE_RATE
    audio_chunk_ms: int = 20
    audio_rms_threshold: float = 500.0
    audio_silence_ms: int = 700
    audio_soft_commit_ms: int = 4_000
    audio_max_utterance_ms: int = 10_000
    lcd_enabled: bool = False
    lcd_cs_pin: str = "CE0"
    lcd_dc_pin: str = "D25"
    lcd_reset_pin: str = "D24"
    lcd_backlight_pin: str | None = None
    lcd_rotation: int = 90
    lcd_baudrate: int = 24_000_000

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
        model_root = _required_absolute_path("MODEL_ROOT", values.get("MODEL_ROOT"))
        motion_data_root, motion_model_root = _optional_absolute_path_pair(
            "MOTION_DATA_ROOT",
            values.get("MOTION_DATA_ROOT"),
            "MOTION_MODEL_ROOT",
            values.get("MOTION_MODEL_ROOT"),
        )
        _validate_motion_root_isolation(
            static_roots=(data_root, dataset_root, model_root),
            motion_data_root=motion_data_root,
            motion_model_root=motion_model_root,
        )
        (
            unified_data_root,
            unified_dataset_root,
            unified_model_root,
            imu_profile_id,
        ) = _optional_unified_settings(values)
        _validate_unified_root_isolation(
            legacy_roots=(
                data_root,
                dataset_root,
                model_root,
                *(root for root in (motion_data_root, motion_model_root) if root is not None),
            ),
            unified_roots=(
                unified_data_root,
                unified_dataset_root,
                unified_model_root,
            ),
        )

        caption_delay = _text(values.get("CAPTION_DELAY")) or "low"
        if caption_delay not in CAPTION_DELAYS:
            choices = ", ".join(sorted(CAPTION_DELAYS))
            raise SettingsError(f"CAPTION_DELAY must be one of: {choices}")

        audio_sample_rate = _positive_int(
            "AUDIO_SAMPLE_RATE",
            values.get("AUDIO_SAMPLE_RATE"),
            CAPTION_AUDIO_SAMPLE_RATE,
        )
        if audio_sample_rate != CAPTION_AUDIO_SAMPLE_RATE:
            raise SettingsError("AUDIO_SAMPLE_RATE is fixed at 24000 Hz")

        audio_chunk_ms = _positive_int(
            "AUDIO_CHUNK_MS",
            values.get("AUDIO_CHUNK_MS"),
            20,
        )
        audio_silence_ms = _positive_int(
            "AUDIO_SILENCE_MS",
            values.get("AUDIO_SILENCE_MS"),
            700,
        )
        audio_soft_commit_ms = _positive_int(
            "AUDIO_SOFT_COMMIT_MS",
            values.get("AUDIO_SOFT_COMMIT_MS"),
            4_000,
        )
        audio_max_utterance_ms = _positive_int(
            "AUDIO_MAX_UTTERANCE_MS",
            values.get("AUDIO_MAX_UTTERANCE_MS"),
            10_000,
        )
        _validate_caption_audio_timings(
            chunk_ms=audio_chunk_ms,
            silence_ms=audio_silence_ms,
            soft_commit_ms=audio_soft_commit_ms,
            max_utterance_ms=audio_max_utterance_ms,
        )

        raw_lcd_rotation = _text(values.get("LCD_ROTATION"))
        try:
            lcd_rotation = int(raw_lcd_rotation) if raw_lcd_rotation else 90
        except ValueError as exc:
            raise SettingsError("LCD_ROTATION must be one of: 90, 270") from exc
        if lcd_rotation not in LCD_ROTATIONS:
            choices = ", ".join(str(rotation) for rotation in sorted(LCD_ROTATIONS))
            raise SettingsError(f"LCD_ROTATION must be one of: {choices}")

        return cls(
            data_root=data_root,
            dataset_root=dataset_root,
            model_root=model_root,
            motion_data_root=motion_data_root,
            motion_model_root=motion_model_root,
            unified_data_root=unified_data_root,
            unified_dataset_root=unified_dataset_root,
            unified_model_root=unified_model_root,
            imu_profile_id=imu_profile_id,
            sensor_source=source,
            serial_port=_text(values.get("SERIAL_PORT")) or None,
            serial_baud=_positive_int("SERIAL_BAUD", values.get("SERIAL_BAUD"), 115200),
            flex_pins=_parse_flex_pins(values),
            web_host=_text(values.get("WEB_HOST")) or "127.0.0.1",
            web_port=web_port,
            caption_service_enabled=_boolean(
                "CAPTION_SERVICE_ENABLED",
                values.get("CAPTION_SERVICE_ENABLED"),
                False,
            ),
            openai_api_key=_text(values.get("OPENAI_API_KEY")) or None,
            caption_model=_text(values.get("CAPTION_MODEL")) or "gpt-realtime-whisper",
            caption_delay=caption_delay,
            audio_device=_text(values.get("AUDIO_DEVICE")) or "default",
            audio_sample_rate=audio_sample_rate,
            audio_chunk_ms=audio_chunk_ms,
            audio_rms_threshold=_non_negative_float(
                "AUDIO_RMS_THRESHOLD",
                values.get("AUDIO_RMS_THRESHOLD"),
                500.0,
            ),
            audio_silence_ms=audio_silence_ms,
            audio_soft_commit_ms=audio_soft_commit_ms,
            audio_max_utterance_ms=audio_max_utterance_ms,
            lcd_enabled=_boolean("LCD_ENABLED", values.get("LCD_ENABLED"), False),
            lcd_cs_pin=_symbolic_pin("LCD_CS_PIN", values.get("LCD_CS_PIN"), "CE0"),
            lcd_dc_pin=_symbolic_pin("LCD_DC_PIN", values.get("LCD_DC_PIN"), "D25"),
            lcd_reset_pin=_symbolic_pin(
                "LCD_RESET_PIN",
                values.get("LCD_RESET_PIN"),
                "D24",
            ),
            lcd_backlight_pin=_optional_symbolic_pin(
                "LCD_BACKLIGHT_PIN",
                values.get("LCD_BACKLIGHT_PIN"),
            ),
            lcd_rotation=lcd_rotation,
            lcd_baudrate=_positive_int(
                "LCD_BAUDRATE",
                values.get("LCD_BAUDRATE"),
                24_000_000,
            ),
        )

    def require_configured_flex_pins(self) -> tuple[int, int, int, int, int]:
        """Return complete configured values; board validation remains a firmware step."""
        if self.flex_pins is None:
            raise SettingsError(
                "Configure all five FLEX_PIN_* values after the ESP32 wiring is verified"
            )
        return self.flex_pins

    def require_caption_api_key(self) -> str:
        """Return the server-side credential only when a listen request needs it."""
        if self.openai_api_key is None:
            raise SettingsError("OPENAI_API_KEY is required to start listening")
        return self.openai_api_key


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
