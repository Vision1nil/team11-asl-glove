from pathlib import Path

import pytest

from asl_glove.settings import Settings, SettingsError, load_env_file

PIN_VALUES = {
    "FLEX_PIN_THUMB": "36",
    "FLEX_PIN_INDEX": "39",
    "FLEX_PIN_MIDDLE": "34",
    "FLEX_PIN_RING": "35",
    "FLEX_PIN_PINKY": "32",
}


def test_serial_is_the_default_sensor_source() -> None:
    settings = Settings.from_mapping({})

    assert settings.sensor_source == "serial"


def test_blank_pin_placeholders_are_allowed_but_not_operational() -> None:
    settings = Settings.from_mapping({name: "" for name in PIN_VALUES})

    assert settings.flex_pins is None
    with pytest.raises(SettingsError, match="five FLEX_PIN"):
        settings.require_configured_flex_pins()


def test_all_five_configured_pin_values_form_an_ordered_unique_tuple() -> None:
    settings = Settings.from_mapping(PIN_VALUES)

    assert settings.require_configured_flex_pins() == (36, 39, 34, 35, 32)


def test_partial_pin_configuration_is_rejected() -> None:
    with pytest.raises(SettingsError, match="all five or leave all five blank"):
        Settings.from_mapping({"FLEX_PIN_THUMB": "36"})


def test_duplicate_pin_configuration_is_rejected() -> None:
    values = PIN_VALUES | {"FLEX_PIN_PINKY": "36"}

    with pytest.raises(SettingsError, match="must be unique"):
        Settings.from_mapping(values)


def test_non_integer_or_negative_pin_is_rejected() -> None:
    with pytest.raises(SettingsError, match="non-negative integer"):
        Settings.from_mapping(PIN_VALUES | {"FLEX_PIN_THUMB": "GPIO36"})

    with pytest.raises(SettingsError, match="non-negative integer"):
        Settings.from_mapping(PIN_VALUES | {"FLEX_PIN_THUMB": "-1"})


def test_demo_source_must_be_explicit_and_unknown_sources_are_rejected() -> None:
    assert Settings.from_mapping({"SENSOR_SOURCE": "demo"}).sensor_source == "demo"

    with pytest.raises(SettingsError, match="SENSOR_SOURCE"):
        Settings.from_mapping({"SENSOR_SOURCE": "automatic"})


def test_env_file_parser_handles_comments_quotes_and_blank_values(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# local hardware\n"
        "SENSOR_SOURCE=serial\n"
        "SERIAL_PORT='/dev/serial/by-id/example'\n"
        "FLEX_PIN_THUMB=\n",
        encoding="utf-8",
    )

    assert load_env_file(env_path) == {
        "SENSOR_SOURCE": "serial",
        "SERIAL_PORT": "/dev/serial/by-id/example",
        "FLEX_PIN_THUMB": "",
    }
