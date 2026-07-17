from pathlib import Path

FIRMWARE_ROOT = Path(__file__).parents[1] / "firmware"
FIXTURES = Path(__file__).parent / "fixtures"
SKETCH = FIRMWARE_ROOT / "flex_reader" / "flex_reader.ino"
CONFIG_EXAMPLE = FIRMWARE_ROOT / "flex_reader" / "config.example.h"
SKETCH_PROFILE = FIRMWARE_ROOT / "flex_reader" / "sketch.yaml"
PIN_PROBE = FIRMWARE_ROOT / "pin_probe" / "pin_probe.ino"
FIRMWARE_README = FIRMWARE_ROOT / "README.md"
GITIGNORE = Path(__file__).parents[1] / ".gitignore"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def assert_in_order(text: str, tokens: tuple[str, ...]) -> None:
    positions = [text.index(token) for token in tokens]
    assert positions == sorted(positions)


def test_firmware_keeps_all_board_specific_pins_unconfigured() -> None:
    config = read(CONFIG_EXAMPLE)

    for name in ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY"):
        assert f"#define FLEX_PIN_{name} -1" in config

    sketch = read(SKETCH)
    assert '#include "config.h"' in sketch
    assert "All five flex sensor pin macros must be defined" in sketch
    assert "Flex sensor pins are not configured" in sketch
    assert "Flex sensor pins must be unique" in sketch
    assert "firmware/**/config.h" in read(GITIGNORE)


def test_firmware_config_exposes_an_opt_in_mpu6050_switch() -> None:
    config = read(CONFIG_EXAMPLE)

    assert ("#ifndef ENABLE_MPU6050\n#define ENABLE_MPU6050 0\n#endif") in config
    assert ("#ifndef MPU6050_I2C_ADDRESS\n#define MPU6050_I2C_ADDRESS 0x68\n#endif") in config


def test_flex_reader_profiles_pin_the_verified_board_and_imu_dependencies() -> None:
    profile = read(SKETCH_PROFILE)
    fqbn = (
        "esp32:esp32:adafruit_feather_esp32s3:"
        "USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled"
    )
    v1_profile = profile[profile.index("  flex_v1:") : profile.index("  flex_imu_v2:")]
    imu_profile = profile[profile.index("  flex_imu_v2:") : profile.index("default_profile:")]

    assert "default_profile: flex_v1" in profile
    assert profile.count(f"fqbn: {fqbn}") == 2
    assert profile.count("platform: esp32:esp32 (3.3.10)") == 2
    assert (
        profile.count(
            "platform_index_url: https://espressif.github.io/arduino-esp32/package_esp32_index.json"
        )
        == 2
    )
    assert "libraries:" not in v1_profile
    assert "libraries:" in imu_profile
    for dependency in (
        "Adafruit MPU6050 (2.2.9)",
        "dependency: Adafruit BusIO (1.17.4)",
        "dependency: Adafruit Unified Sensor (1.1.15)",
        "dependency: Adafruit GFX Library (1.12.6)",
        "dependency: Adafruit SSD1306 (2.5.17)",
    ):
        assert dependency in imu_profile
    assert "/dev/tty" not in profile


def test_firmware_readme_documents_profile_builds_and_live_port_checks() -> None:
    documentation = read(FIRMWARE_README)

    for command in (
        "arduino-cli board list",
        "arduino-cli version",
        "arduino-cli core list",
        'arduino-cli lib install "Adafruit MPU6050@2.2.9"',
        'arduino-cli lib list | grep -E "Adafruit MPU6050|Adafruit BusIO|Adafruit Unified Sensor"',
        "arduino-cli compile --profile flex_v1 firmware/flex_reader",
        "arduino-cli compile --profile flex_imu_v2 firmware/flex_reader",
        'export ESP32_UPLOAD_PORT="/dev/<verified-upload-device>"',
        'export ESP32_RUNTIME_PORT="/dev/<verified-runtime-device>"',
    ):
        assert command in documentation


def test_firmware_emits_the_version_one_wire_contract() -> None:
    sketch = read(SKETCH)
    emitter = sketch[sketch.index("Serial.printf(") : sketch.index("sequence += 1;")]

    assert "Serial.begin(115200)" in sketch
    assert "analogReadResolution(12)" in sketch
    assert "esp_random()" in sketch
    assert "SAMPLE_PERIOD_MS = 20" in sketch
    assert "schema_version" in sketch
    assert "boot_id" in sketch
    assert "sequence" in sketch
    assert "timestamp_ms" in sketch
    assert '"flex"' in sketch
    assert "Serial.printf" in sketch
    assert sketch.count("Serial.printf") == 1
    assert "Serial.println" not in sketch
    assert_in_order(
        emitter,
        ("schema_version", "boot_id", "sequence", "timestamp_ms", "flex"),
    )
    assert_in_order(
        emitter,
        (
            "\n      boot_id,",
            "\n      sequence,",
            "\n      timestamp_ms,",
            "\n      flex[0],",
            "\n      flex[1],",
            "\n      flex[2],",
            "\n      flex[3],",
            "\n      flex[4]",
        ),
    )


def test_firmware_v1_field_order_matches_the_golden_wire_fixture() -> None:
    sketch = read(SKETCH)
    emitter = sketch[sketch.index("Serial.printf(") : sketch.index("sequence += 1;")]
    fixture = (FIXTURES / "v1_sensor_packet.jsonl").read_bytes()
    expected_format = (
        '      "{\\"schema_version\\":1,\\"boot_id\\":%" PRIu32\n'
        '      ",\\"sequence\\":%" PRIu32 ",\\"timestamp_ms\\":%" PRIu32\n'
        '      ",\\"flex\\":[%u,%u,%u,%u,%u]}\\n",'
    )

    assert fixture == (
        b'{"schema_version":1,"boot_id":305419896,"sequence":4382,'
        b'"timestamp_ms":87640,"flex":[432,618,502,711,355]}\n'
    )
    assert expected_format in emitter
    assert emitter.count("\\n") == 1
    assert "\\r" not in emitter
    assert "Serial.println" not in emitter


def test_firmware_is_non_blocking_and_has_fixed_channel_order() -> None:
    sketch = read(SKETCH)

    assert "delay(" not in sketch
    assert "yield();" in sketch
    assert "String" not in sketch
    assert (
        "FLEX_PIN_THUMB, FLEX_PIN_INDEX, FLEX_PIN_MIDDLE, FLEX_PIN_RING, FLEX_PIN_PINKY" in sketch
    )
    assert "static_cast<int32_t>(now - next_sample_ms)" in sketch


def test_pin_probe_reads_every_exposed_analog_header_without_networking() -> None:
    sketch = read(PIN_PROBE)

    assert "PROBE_PERIOD_MS = 100" in sketch
    assert "Serial.begin(115200)" in sketch
    assert "analogReadResolution(12)" in sketch
    assert "delay(" not in sketch
    assert "WiFi" not in sketch
    assert "Bluetooth" not in sketch
    assert "OUTPUT" not in sketch
    assert_in_order(
        sketch,
        (
            '\\"A0\\"',
            '\\"A1\\"',
            '\\"A2\\"',
            '\\"A3\\"',
            '\\"A4\\"',
            '\\"A5\\"',
            '\\"D5\\"',
            '\\"D6\\"',
            '\\"D9\\"',
            '\\"D10\\"',
            '\\"D11\\"',
            '\\"D12\\"',
            '\\"D13\\"',
        ),
    )
