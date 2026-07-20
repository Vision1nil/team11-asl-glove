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
UNIFIED_VALUES = {
    "UNIFIED_DATA_ROOT": "/srv/asl-glove-unified/recordings",
    "UNIFIED_DATASET_ROOT": "/srv/asl-glove-unified/datasets",
    "UNIFIED_MODEL_ROOT": "/srv/asl-glove-unified/models",
    "IMU_PROFILE_ID": "lsm6ds0_0x6a_fs500_map_px_py_pz_mount_r1",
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


def test_motion_roots_are_optional_but_must_be_configured_together_and_absolute() -> None:
    disabled = Settings.from_mapping(ROOT_VALUES)
    assert disabled.motion_data_root is None
    assert disabled.motion_model_root is None

    configured = Settings.from_mapping(
        ROOT_VALUES
        | {
            "MOTION_DATA_ROOT": "/srv/asl-glove/motion/recordings",
            "MOTION_MODEL_ROOT": "/srv/asl-glove/motion/models",
        }
    )
    assert configured.motion_data_root == Path("/srv/asl-glove/motion/recordings")
    assert configured.motion_model_root == Path("/srv/asl-glove/motion/models")

    with pytest.raises(SettingsError, match=r"MOTION_DATA_ROOT.*MOTION_MODEL_ROOT"):
        Settings.from_mapping(
            ROOT_VALUES | {"MOTION_DATA_ROOT": "/srv/asl-glove/motion/recordings"}
        )
    with pytest.raises(SettingsError, match=r"MOTION_DATA_ROOT.*absolute"):
        Settings.from_mapping(
            ROOT_VALUES
            | {
                "MOTION_DATA_ROOT": "motion/recordings",
                "MOTION_MODEL_ROOT": "/srv/asl-glove/motion/models",
            }
        )


@pytest.mark.parametrize(
    ("motion_data_root", "motion_model_root"),
    [
        (
            "/home/team11/asl-glove-runtime/recordings",
            "/home/team11/asl-glove-runtime/motion/models",
        ),
        (
            "/home/team11/asl-glove-runtime/recordings/motion",
            "/home/team11/asl-glove-runtime/motion/models",
        ),
        (
            "/home/team11/asl-glove-runtime/motion/recordings",
            "/home/team11/asl-glove-runtime/models",
        ),
        (
            "/home/team11/asl-glove-runtime/motion",
            "/home/team11/asl-glove-runtime/motion/models",
        ),
        (
            "/home/team11/asl-glove-runtime/motion/../recordings",
            "/home/team11/asl-glove-runtime/motion/models",
        ),
    ],
)
def test_motion_roots_must_not_overlap_static_or_each_other(
    motion_data_root: str,
    motion_model_root: str,
) -> None:
    with pytest.raises(SettingsError, match="must not overlap"):
        Settings.from_mapping(
            ROOT_VALUES
            | {
                "MOTION_DATA_ROOT": motion_data_root,
                "MOTION_MODEL_ROOT": motion_model_root,
            }
        )


def test_old_mapping_keeps_unified_runtime_in_telemetry_only_mode() -> None:
    settings = Settings.from_mapping(ROOT_VALUES)

    assert settings.unified_data_root is None
    assert settings.unified_dataset_root is None
    assert settings.unified_model_root is None
    assert settings.imu_profile_id is None


@pytest.mark.parametrize("configured_mask", range(1, 15))
def test_unified_settings_are_all_or_none(configured_mask: int) -> None:
    names = tuple(UNIFIED_VALUES)
    partial = {
        name: UNIFIED_VALUES[name]
        for index, name in enumerate(names)
        if configured_mask & (1 << index)
    }

    with pytest.raises(SettingsError, match="configured together"):
        Settings.from_mapping(ROOT_VALUES | partial)


def test_complete_unified_settings_are_parsed_without_changing_legacy_roots() -> None:
    settings = Settings.from_mapping(ROOT_VALUES | UNIFIED_VALUES)

    assert settings.data_root == Path(ROOT_VALUES["DATA_ROOT"])
    assert settings.model_root == Path(ROOT_VALUES["MODEL_ROOT"])
    assert settings.unified_data_root == Path(UNIFIED_VALUES["UNIFIED_DATA_ROOT"])
    assert settings.unified_dataset_root == Path(UNIFIED_VALUES["UNIFIED_DATASET_ROOT"])
    assert settings.unified_model_root == Path(UNIFIED_VALUES["UNIFIED_MODEL_ROOT"])
    assert settings.imu_profile_id == UNIFIED_VALUES["IMU_PROFILE_ID"]


@pytest.mark.parametrize(
    "name",
    ["UNIFIED_DATA_ROOT", "UNIFIED_DATASET_ROOT", "UNIFIED_MODEL_ROOT"],
)
def test_unified_roots_must_be_absolute(name: str) -> None:
    with pytest.raises(SettingsError, match=rf"{name}.*absolute"):
        Settings.from_mapping(ROOT_VALUES | UNIFIED_VALUES | {name: "relative/path"})


@pytest.mark.parametrize(
    "imu_profile_id",
    [
        "",
        " ",
        "lsm6ds0 profile",
        "lsm6ds0:0x6a",
        "lsm6ds0/0x6a",
        "x" * 65,
    ],
)
def test_imu_profile_id_must_be_a_bounded_path_safe_slug(imu_profile_id: str) -> None:
    with pytest.raises(SettingsError):
        Settings.from_mapping(ROOT_VALUES | UNIFIED_VALUES | {"IMU_PROFILE_ID": imu_profile_id})


@pytest.mark.parametrize(
    "imu_profile_id",
    [None, 1, True, Path("lsm6ds0"), ["lsm6ds0"], object()],
)
def test_imu_profile_id_must_be_an_actual_string(imu_profile_id: object) -> None:
    with pytest.raises(SettingsError):
        Settings.from_mapping(ROOT_VALUES | UNIFIED_VALUES | {"IMU_PROFILE_ID": imu_profile_id})


@pytest.mark.parametrize(
    ("first_name", "second_name", "first_value", "second_value"),
    [
        (
            "UNIFIED_DATA_ROOT",
            "UNIFIED_DATASET_ROOT",
            "/srv/unified/shared",
            "/srv/unified/shared",
        ),
        (
            "UNIFIED_DATA_ROOT",
            "UNIFIED_DATASET_ROOT",
            "/srv/unified/shared",
            "/srv/unified/shared/child",
        ),
        (
            "UNIFIED_DATA_ROOT",
            "UNIFIED_DATASET_ROOT",
            "/srv/unified/shared/child",
            "/srv/unified/shared",
        ),
        (
            "UNIFIED_DATA_ROOT",
            "UNIFIED_MODEL_ROOT",
            "/srv/unified/shared",
            "/srv/unified/shared",
        ),
        (
            "UNIFIED_DATA_ROOT",
            "UNIFIED_MODEL_ROOT",
            "/srv/unified/shared",
            "/srv/unified/shared/child",
        ),
        (
            "UNIFIED_DATA_ROOT",
            "UNIFIED_MODEL_ROOT",
            "/srv/unified/shared/child",
            "/srv/unified/shared",
        ),
        (
            "UNIFIED_DATASET_ROOT",
            "UNIFIED_MODEL_ROOT",
            "/srv/unified/shared",
            "/srv/unified/shared",
        ),
        (
            "UNIFIED_DATASET_ROOT",
            "UNIFIED_MODEL_ROOT",
            "/srv/unified/shared",
            "/srv/unified/shared/child",
        ),
        (
            "UNIFIED_DATASET_ROOT",
            "UNIFIED_MODEL_ROOT",
            "/srv/unified/shared/child",
            "/srv/unified/shared",
        ),
    ],
)
def test_unified_roots_must_not_equal_or_nest_with_each_other(
    first_name: str,
    second_name: str,
    first_value: str,
    second_value: str,
) -> None:
    with pytest.raises(SettingsError, match="Unified storage roots must not overlap"):
        Settings.from_mapping(
            ROOT_VALUES | UNIFIED_VALUES | {first_name: first_value, second_name: second_value}
        )


@pytest.mark.parametrize(
    "unified_name",
    ["UNIFIED_DATA_ROOT", "UNIFIED_DATASET_ROOT", "UNIFIED_MODEL_ROOT"],
)
@pytest.mark.parametrize(
    "legacy_name",
    [
        "DATA_ROOT",
        "DATASET_ROOT",
        "MODEL_ROOT",
        "MOTION_DATA_ROOT",
        "MOTION_MODEL_ROOT",
    ],
)
def test_each_unified_root_must_not_nest_with_any_legacy_root(
    unified_name: str,
    legacy_name: str,
) -> None:
    legacy_values = ROOT_VALUES | {
        "DATASET_ROOT": "/home/team11/asl-glove-runtime/datasets",
        "MOTION_DATA_ROOT": "/home/team11/asl-glove-motion/recordings",
        "MOTION_MODEL_ROOT": "/home/team11/asl-glove-motion/models",
    }
    overlapping_root = f"{legacy_values[legacy_name]}/unified"

    with pytest.raises(SettingsError, match="Unified storage roots must not overlap"):
        Settings.from_mapping(legacy_values | UNIFIED_VALUES | {unified_name: overlapping_root})


def test_unified_root_symlink_resolving_into_legacy_storage_is_rejected(
    tmp_path: Path,
) -> None:
    legacy_data_root = tmp_path / "legacy" / "recordings"
    legacy_data_root.mkdir(parents=True)
    linked_unified_root = tmp_path / "unified-recordings-link"
    linked_unified_root.symlink_to(legacy_data_root, target_is_directory=True)

    values = {
        "DATA_ROOT": str(legacy_data_root),
        "DATASET_ROOT": str(tmp_path / "legacy" / "datasets"),
        "MODEL_ROOT": str(tmp_path / "legacy" / "models"),
        "UNIFIED_DATA_ROOT": str(linked_unified_root),
        "UNIFIED_DATASET_ROOT": str(tmp_path / "unified" / "datasets"),
        "UNIFIED_MODEL_ROOT": str(tmp_path / "unified" / "models"),
        "IMU_PROFILE_ID": "lsm6dso_mount_r1",
    }

    with pytest.raises(SettingsError, match="Unified storage roots must not overlap"):
        Settings.from_mapping(values)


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


def test_caption_hardware_is_opt_in_with_safe_streaming_defaults() -> None:
    settings = Settings.from_mapping(ROOT_VALUES)

    assert settings.caption_service_enabled is False
    assert settings.openai_api_key is None
    assert settings.caption_model == "gpt-realtime-whisper"
    assert settings.caption_delay == "low"
    assert settings.audio_device == "default"
    assert settings.audio_sample_rate == 24_000
    assert settings.audio_chunk_ms == 20
    assert settings.audio_rms_threshold == 500.0
    assert settings.audio_silence_ms == 700
    assert settings.audio_soft_commit_ms == 4_000
    assert settings.audio_max_utterance_ms == 10_000
    assert settings.lcd_enabled is False
    assert settings.lcd_cs_pin == "CE0"
    assert settings.lcd_dc_pin == "D25"
    assert settings.lcd_reset_pin == "D24"
    assert settings.lcd_backlight_pin is None
    assert settings.lcd_rotation == 90
    assert settings.lcd_baudrate == 24_000_000


def test_api_key_is_optional_at_startup_but_required_when_listening_starts() -> None:
    settings = Settings.from_mapping(ROOT_VALUES | {"OPENAI_API_KEY": ""})

    with pytest.raises(SettingsError, match="OPENAI_API_KEY"):
        settings.require_caption_api_key()

    configured = Settings.from_mapping(ROOT_VALUES | {"OPENAI_API_KEY": "sk-test-do-not-log-this"})

    assert configured.require_caption_api_key() == "sk-test-do-not-log-this"


def test_api_key_is_excluded_from_setting_representations_and_validation_errors() -> None:
    api_key = "sk-test-private-value"
    settings = Settings.from_mapping(ROOT_VALUES | {"OPENAI_API_KEY": api_key})

    assert api_key not in repr(settings)

    with pytest.raises(SettingsError) as captured:
        Settings.from_mapping(ROOT_VALUES | {"OPENAI_API_KEY": api_key, "CAPTION_DELAY": "instant"})

    assert api_key not in str(captured.value)


@pytest.mark.parametrize("delay", ["minimal", "low", "medium", "high", "xhigh"])
def test_supported_caption_delays_are_accepted(delay: str) -> None:
    settings = Settings.from_mapping(ROOT_VALUES | {"CAPTION_DELAY": delay})

    assert settings.caption_delay == delay


def test_unknown_caption_delay_is_rejected() -> None:
    with pytest.raises(SettingsError, match="CAPTION_DELAY"):
        Settings.from_mapping(ROOT_VALUES | {"CAPTION_DELAY": "instant"})


def test_caption_service_and_lcd_boolean_settings_are_parsed() -> None:
    settings = Settings.from_mapping(
        ROOT_VALUES | {"CAPTION_SERVICE_ENABLED": "yes", "LCD_ENABLED": "ON"}
    )

    assert settings.caption_service_enabled is True
    assert settings.lcd_enabled is True

    with pytest.raises(SettingsError, match="CAPTION_SERVICE_ENABLED"):
        Settings.from_mapping(ROOT_VALUES | {"CAPTION_SERVICE_ENABLED": "sometimes"})


def test_caption_model_audio_device_and_fixed_sample_rate_are_parsed() -> None:
    settings = Settings.from_mapping(
        ROOT_VALUES
        | {
            "CAPTION_MODEL": "future-transcription-model",
            "AUDIO_DEVICE": "plughw:CARD=USB,DEV=0",
            "AUDIO_SAMPLE_RATE": "24000",
        }
    )

    assert settings.caption_model == "future-transcription-model"
    assert settings.audio_device == "plughw:CARD=USB,DEV=0"
    assert settings.audio_sample_rate == 24_000

    with pytest.raises(SettingsError, match=r"AUDIO_SAMPLE_RATE.*24000"):
        Settings.from_mapping(ROOT_VALUES | {"AUDIO_SAMPLE_RATE": "48000"})


@pytest.mark.parametrize(
    "name",
    [
        "AUDIO_CHUNK_MS",
        "AUDIO_SILENCE_MS",
        "AUDIO_SOFT_COMMIT_MS",
        "AUDIO_MAX_UTTERANCE_MS",
    ],
)
@pytest.mark.parametrize("value", ["0", "-1", "not-a-number"])
def test_audio_timing_settings_must_be_positive(name: str, value: str) -> None:
    with pytest.raises(SettingsError, match=rf"{name}.*positive integer"):
        Settings.from_mapping(ROOT_VALUES | {name: value})


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf", "not-a-number"])
def test_audio_rms_threshold_must_be_non_negative(value: str) -> None:
    with pytest.raises(SettingsError, match=r"AUDIO_RMS_THRESHOLD.*non-negative"):
        Settings.from_mapping(ROOT_VALUES | {"AUDIO_RMS_THRESHOLD": value})


def test_lcd_symbolic_pins_optional_backlight_rotation_and_baudrate_are_parsed() -> None:
    settings = Settings.from_mapping(
        ROOT_VALUES
        | {
            "LCD_CS_PIN": "CE1",
            "LCD_DC_PIN": "D23",
            "LCD_RESET_PIN": "D22",
            "LCD_BACKLIGHT_PIN": "D18",
            "LCD_ROTATION": "270",
            "LCD_BAUDRATE": "12000000",
        }
    )

    assert settings.lcd_cs_pin == "CE1"
    assert settings.lcd_dc_pin == "D23"
    assert settings.lcd_reset_pin == "D22"
    assert settings.lcd_backlight_pin == "D18"
    assert settings.lcd_rotation == 270
    assert settings.lcd_baudrate == 12_000_000

    blank_backlight = Settings.from_mapping(ROOT_VALUES | {"LCD_BACKLIGHT_PIN": "  "})
    assert blank_backlight.lcd_backlight_pin is None


@pytest.mark.parametrize("rotation", ["90", "270"])
def test_lcd_rotation_accepts_landscape_turns(rotation: str) -> None:
    settings = Settings.from_mapping(ROOT_VALUES | {"LCD_ROTATION": rotation})

    assert settings.lcd_rotation == int(rotation)


@pytest.mark.parametrize("rotation", ["-90", "0", "45", "180", "360"])
def test_lcd_rotation_is_limited_to_landscape_turns(rotation: str) -> None:
    with pytest.raises(SettingsError, match="LCD_ROTATION"):
        Settings.from_mapping(ROOT_VALUES | {"LCD_ROTATION": rotation})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AUDIO_CHUNK_MS", "30"),
        ("AUDIO_SILENCE_MS", "710"),
        ("AUDIO_SOFT_COMMIT_MS", "4010"),
        ("AUDIO_MAX_UTTERANCE_MS", "10010"),
    ],
)
def test_audio_timing_settings_must_align_to_complete_chunks(name: str, value: str) -> None:
    with pytest.raises(SettingsError, match=rf"{name}.*multiple.*AUDIO_CHUNK_MS"):
        Settings.from_mapping(ROOT_VALUES | {name: value})


def test_audio_timing_relationships_are_validated_before_listening() -> None:
    with pytest.raises(SettingsError, match=r"AUDIO_SILENCE_MS.*at least 200"):
        Settings.from_mapping(ROOT_VALUES | {"AUDIO_SILENCE_MS": "160"})

    with pytest.raises(SettingsError, match=r"AUDIO_MAX_UTTERANCE_MS.*at least 160"):
        Settings.from_mapping(ROOT_VALUES | {"AUDIO_MAX_UTTERANCE_MS": "120"})

    with pytest.raises(
        SettingsError,
        match=r"AUDIO_SOFT_COMMIT_MS.*not exceed AUDIO_MAX_UTTERANCE_MS",
    ):
        Settings.from_mapping(
            ROOT_VALUES
            | {
                "AUDIO_SOFT_COMMIT_MS": "5000",
                "AUDIO_MAX_UTTERANCE_MS": "4000",
            }
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LCD_CS_PIN", "8"),
        ("LCD_DC_PIN", "GPIO 25"),
        ("LCD_RESET_PIN", "D-24"),
        ("LCD_BACKLIGHT_PIN", "18"),
    ],
)
def test_lcd_pins_use_board_symbol_names(name: str, value: str) -> None:
    with pytest.raises(SettingsError, match=rf"{name}.*symbolic"):
        Settings.from_mapping(ROOT_VALUES | {name: value})


def test_lcd_baudrate_must_be_positive() -> None:
    with pytest.raises(SettingsError, match=r"LCD_BAUDRATE.*positive integer"):
        Settings.from_mapping(ROOT_VALUES | {"LCD_BAUDRATE": "0"})
