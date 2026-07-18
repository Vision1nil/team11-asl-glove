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
ROOT_VALUES = {
    "DATA_ROOT": "/home/team11/asl-glove-runtime/recordings",
    "MODEL_ROOT": "/home/team11/asl-glove-runtime/models",
}


def test_serial_is_the_default_sensor_source() -> None:
    settings = Settings.from_mapping(ROOT_VALUES)

    assert settings.sensor_source == "serial"


def test_blank_pin_placeholders_are_allowed_but_not_operational() -> None:
    settings = Settings.from_mapping(ROOT_VALUES | {name: "" for name in PIN_VALUES})

    assert settings.flex_pins is None
    with pytest.raises(SettingsError, match="five FLEX_PIN"):
        settings.require_configured_flex_pins()


def test_all_five_configured_pin_values_form_an_ordered_unique_tuple() -> None:
    settings = Settings.from_mapping(ROOT_VALUES | PIN_VALUES)

    assert settings.require_configured_flex_pins() == (36, 39, 34, 35, 32)


def test_partial_pin_configuration_is_rejected() -> None:
    with pytest.raises(SettingsError, match="all five or leave all five blank"):
        Settings.from_mapping(ROOT_VALUES | {"FLEX_PIN_THUMB": "36"})


def test_duplicate_pin_configuration_is_rejected() -> None:
    values = PIN_VALUES | {"FLEX_PIN_PINKY": "36"}

    with pytest.raises(SettingsError, match="must be unique"):
        Settings.from_mapping(ROOT_VALUES | values)


def test_non_integer_or_negative_pin_is_rejected() -> None:
    with pytest.raises(SettingsError, match="non-negative integer"):
        Settings.from_mapping(ROOT_VALUES | PIN_VALUES | {"FLEX_PIN_THUMB": "GPIO36"})

    with pytest.raises(SettingsError, match="non-negative integer"):
        Settings.from_mapping(ROOT_VALUES | PIN_VALUES | {"FLEX_PIN_THUMB": "-1"})


def test_demo_source_must_be_explicit_and_unknown_sources_are_rejected() -> None:
    assert Settings.from_mapping(ROOT_VALUES | {"SENSOR_SOURCE": "demo"}).sensor_source == "demo"

    with pytest.raises(SettingsError, match="SENSOR_SOURCE"):
        Settings.from_mapping(ROOT_VALUES | {"SENSOR_SOURCE": "automatic"})


def test_data_and_model_roots_are_required_absolute_paths() -> None:
    with pytest.raises(SettingsError, match=r"DATA_ROOT.*required"):
        Settings.from_mapping({"MODEL_ROOT": "/var/lib/asl-glove/models"})
    with pytest.raises(SettingsError, match=r"MODEL_ROOT.*required"):
        Settings.from_mapping({"DATA_ROOT": "/var/lib/asl-glove/recordings"})

    for name in ("DATA_ROOT", "MODEL_ROOT"):
        with pytest.raises(SettingsError, match=rf"{name}.*required"):
            Settings.from_mapping(ROOT_VALUES | {name: "  "})
        with pytest.raises(SettingsError, match=rf"{name}.*absolute"):
            Settings.from_mapping(ROOT_VALUES | {name: "runtime/data"})


def test_root_parsing_preserves_absolute_syntax_without_creating_paths(tmp_path: Path) -> None:
    data_root = tmp_path / "missing" / "raw"
    model_root = tmp_path / "missing" / "models"
    dataset_root = tmp_path / "missing" / "datasets"

    settings = Settings.from_mapping(
        {
            "DATA_ROOT": str(data_root),
            "MODEL_ROOT": str(model_root),
            "DATASET_ROOT": str(dataset_root),
        }
    )

    assert settings.data_root == data_root
    assert settings.model_root == model_root
    assert settings.dataset_root == dataset_root
    assert data_root.exists() is False
    assert model_root.exists() is False
    assert dataset_root.exists() is False


def test_dataset_root_defaults_next_to_recordings_for_old_env_files() -> None:
    settings = Settings.from_mapping(ROOT_VALUES)

    assert settings.dataset_root == Path("/home/team11/asl-glove-runtime/datasets")


def test_explicit_dataset_root_must_be_absolute() -> None:
    explicit = Settings.from_mapping(ROOT_VALUES | {"DATASET_ROOT": "/srv/asl-glove/datasets"})
    assert explicit.dataset_root == Path("/srv/asl-glove/datasets")

    with pytest.raises(SettingsError, match=r"DATASET_ROOT.*absolute"):
        Settings.from_mapping(ROOT_VALUES | {"DATASET_ROOT": "runtime/datasets"})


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
