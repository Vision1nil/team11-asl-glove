import re
from pathlib import Path

from asl_glove.protocol import ANGLE_MDEG_LIMIT, GYRO_MDPS_LIMIT

FIRMWARE_ROOT = Path(__file__).parents[1] / "firmware"
FIXTURES = Path(__file__).parent / "fixtures"
SKETCH = FIRMWARE_ROOT / "flex_reader" / "flex_reader.ino"
CONFIG_EXAMPLE = FIRMWARE_ROOT / "flex_reader" / "config.example.h"
SKETCH_PROFILE = FIRMWARE_ROOT / "flex_reader" / "sketch.yaml"
PIN_PROBE = FIRMWARE_ROOT / "pin_probe" / "pin_probe.ino"
IMU_PROBE = FIRMWARE_ROOT / "imu_probe" / "imu_probe.ino"
IMU_PROBE_PROFILE = FIRMWARE_ROOT / "imu_probe" / "sketch.yaml"
FIRMWARE_README = FIRMWARE_ROOT / "README.md"
IMU_CHECKLIST = Path(__file__).parents[1] / "docs" / "hardware" / "first-imu-checklist.md"
GITIGNORE = Path(__file__).parents[1] / ".gitignore"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def assert_in_order(text: str, tokens: tuple[str, ...]) -> None:
    positions = [text.index(token) for token in tokens]
    assert positions == sorted(positions)


def serial_printf_containing(text: str, marker: str) -> str:
    marker_position = text.index(marker)
    start = text.rfind("Serial.printf(", 0, marker_position)
    assert start >= 0
    end = text.index(");", marker_position) + 2
    return text[start:end]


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
    v1_marker = '"{\\"schema_version\\":1'
    emitter = serial_printf_containing(sketch, v1_marker)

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
    assert sketch.count(v1_marker) == 1
    assert emitter.count("Serial.printf") == 1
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
    emitter = serial_printf_containing(sketch, '"{\\"schema_version\\":1')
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


def test_flex_reader_opt_in_mpu_path_uses_checked_sensor_reads() -> None:
    sketch = read(SKETCH)

    assert "#if ENABLE_MPU6050" in sketch
    include_guard_start = sketch.index("#if ENABLE_MPU6050")
    include_guard_end = sketch.index("#endif", include_guard_start)
    guarded_includes = sketch[include_guard_start:include_guard_end]
    for include in (
        "#include <Adafruit_MPU6050.h>",
        "#include <Adafruit_Sensor.h>",
        "#include <Wire.h>",
    ):
        assert include in guarded_includes

    for contract in (
        "WHO_AM_I_REGISTER = 0x75",
        "EXPECTED_WHO_AM_I = 0x68",
        "SENSOR_FRAME_REGISTER = 0x3B",
        "SENSOR_FRAME_BYTES = 14",
        "Wire.setClock(100000)",
        "MPU6050_RANGE_500_DEG",
        "MPU6050_BAND_21_HZ",
        "requestFrom(address, SENSOR_FRAME_BYTES)",
        "received != SENSOR_FRAME_BYTES",
        "Wire.available() < 1",
        "decode_signed_axis(frame, 8)",
        "decode_signed_axis(frame, 10)",
        "decode_signed_axis(frame, 12)",
    ):
        assert contract in sketch
    assert "imu.begin(MPU6050_I2C_ADDRESS, &Wire)" in sketch


def test_flex_reader_uses_fixed_capture_tokens_and_25_sample_bias() -> None:
    sketch = read(SKETCH)
    compact = re.sub(r"\s+", " ", sketch)

    assert '"CAPTURE_START "' in sketch
    assert re.search(
        r"\bchar\s+\w*command\w*\s*\[\s*(?:[1-9]\d*|[A-Z][A-Z0-9_]*)\s*\]",
        sketch,
        re.IGNORECASE,
    )
    assert "Serial.available()" in sketch
    assert "Serial.read()" in sketch
    assert re.search(r"\bstrtoull?\([^;]+,\s*&\w+,\s*10\s*\)", sketch)
    assert "UINT32_MAX" in sketch
    sample_count_match = re.search(
        r"\b(?P<name>(?:GYRO_)?(?:BIAS|CALIBRATION)[A-Z0-9_]*(?:SAMPLE|COUNT)"
        r"[A-Z0-9_]*)\s*=\s*25\b",
        sketch,
    )
    assert sample_count_match
    accumulator_match = re.search(
        r"\b(?:int64_t|float|double)\s+(?P<name>\w*(?:bias|calibration)"
        r"\w*(?:sum|accumulator)\w*)\s*\[\s*3\s*\]",
        sketch,
        re.IGNORECASE,
    )
    assert accumulator_match
    assert re.search(
        rf"gyro_bias_dps\s*\[\s*\w+\s*\]\s*=\s*[^;]*"
        rf"{accumulator_match.group('name')}[^;]*/[^;]*"
        rf"{sample_count_match.group('name')}[^;]*;",
        compact,
    )
    assert "pending_capture_id" in sketch
    assert "active_capture_id" in sketch
    assert "last_completed_capture_id" in sketch
    assert re.search(r"(?:capture_token|token)\s*==\s*active_capture_id", compact)
    assert re.search(r"(?:capture_token|token)\s*==\s*last_completed_capture_id", compact)
    assert_in_order(
        compact,
        (
            "gyro_bias_dps[axis] =",
            "angle_deg[axis] = 0.0f",
            "previous_corrected_gyro_dps[axis] = 0.0f",
            "active_capture_id = pending_capture_id",
        ),
    )


def test_flex_reader_emits_bias_corrected_gyro_and_trapezoidal_angles() -> None:
    sketch = read(SKETCH)
    compact = re.sub(r"\s+", " ", sketch)

    assert "GYRO_LSB_PER_DEGREE_PER_SECOND = 65.5f" in sketch
    assert re.search(
        r"corrected_gyro_dps\s*\[\s*\w+\s*\]\s*="
        r"[^;]+-\s*gyro_bias_dps\s*\[\s*\w+\s*\]",
        compact,
    )
    assert re.search(
        r"angle_deg\s*\[\s*\w+\s*\]\s*\+=\s*0\.5f\s*\*\s*\("
        r"previous_corrected_gyro_dps\s*\[\s*\w+\s*\]\s*\+\s*"
        r"corrected_gyro_dps\s*\[\s*\w+\s*\]\s*\)\s*\*\s*"
        r"SAMPLE_PERIOD_SECONDS",
        compact,
    )
    assert "lroundf(corrected_gyro_dps[axis] * 1000.0f)" in sketch
    assert "lroundf(angle_deg[axis] * 1000.0f)" in sketch

    v2_emitter = serial_printf_containing(sketch, '"{\\"schema_version\\":2')
    assert_in_order(
        v2_emitter,
        (
            "schema_version",
            "message_type",
            "boot_id",
            "sequence",
            "timestamp_ms",
            "capture_id",
            "flex",
            "gyro_mdps",
            "angle_mdeg",
        ),
    )
    assert "accel" not in sketch.lower()
    assert "linear" not in sketch.lower()


def test_flex_reader_keeps_idle_motion_packets_inside_the_v2_parser_contract() -> None:
    sketch = read(SKETCH)
    compact = re.sub(r"\s+", " ", sketch)

    assert f"GYRO_MDPS_WIRE_LIMIT = {GYRO_MDPS_LIMIT}" in sketch
    assert f"ANGLE_MDEG_WIRE_LIMIT = {ANGLE_MDEG_LIMIT}" in sketch
    assert re.search(
        r"if\s*\(\s*active_capture_id\s*!=\s*0\s*&&\s*"
        r"!bias_calibration_active\s*&&\s*!capture_started\s*\)",
        compact,
    )
    assert re.search(
        r"corrected_gyro_dps\s*\[\s*axis\s*\]\s*=\s*"
        r"clamp_symmetric\s*\([^;]+GYRO_DPS_WIRE_LIMIT\s*\)",
        compact,
    )
    assert re.search(
        r"angle_deg\s*\[\s*axis\s*\]\s*=\s*"
        r"clamp_symmetric\s*\([^;]+ANGLE_DEG_WIRE_LIMIT\s*\)",
        compact,
    )


def test_firmware_is_non_blocking_and_has_fixed_channel_order() -> None:
    sketch = read(SKETCH)

    for forbidden in (
        "delay(",
        "String",
        "readStringUntil(",
        "readBytesUntil(",
        "parseInt(",
        "WiFi",
        "Bluetooth",
        "AUTO_RESET",
        "RESET_PERIOD",
    ):
        assert forbidden not in sketch
    assert not re.search(
        r"(?i)(?:reset|zero)[^;\n]{0,80}\b(?:100|3000)(?:U|UL|L)?\b"
        r"|\b(?:100|3000)(?:U|UL|L)?\b[^;\n]{0,80}(?:reset|zero)",
        sketch,
    )
    assert "yield();" in sketch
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


def test_imu_probe_scans_legal_addresses_and_verifies_who_am_i() -> None:
    sketch = read(IMU_PROBE)

    for include in (
        "#include <Adafruit_MPU6050.h>",
        "#include <Adafruit_Sensor.h>",
        "#include <Wire.h>",
        "#include <esp_timer.h>",
    ):
        assert include in sketch
    assert "Wire.begin(SDA, SCL)" in sketch
    assert "Wire.setClock(100000)" in sketch
    assert "MPU6050_ADDRESSES[] = {0x68, 0x69}" in sketch
    assert "WHO_AM_I_REGISTER = 0x75" in sketch
    assert "EXPECTED_WHO_AM_I = 0x68" in sketch
    assert "endTransmission(false)" in sketch
    assert "imu.begin(address, &Wire)" in sketch
    assert_in_order(sketch, ("0x68", "0x69"))


def test_imu_probe_reports_configured_physical_axes_without_production_framing() -> None:
    sketch = read(IMU_PROBE)

    for setting in (
        "MPU6050_RANGE_4_G",
        "MPU6050_RANGE_500_DEG",
        "MPU6050_BAND_21_HZ",
        "setSampleRateDivisor(9)",
    ):
        assert setting in sketch
    for diagnostic in (
        '\\"diagnostic_version\\":1',
        '\\"event\\":\\"ready\\"',
        '\\"event\\":\\"sample\\"',
        '\\"event\\":\\"error\\"',
        '\\"accel_m_s2\\"',
        '\\"gyro_rad_s\\"',
        '\\"timestamp_us\\"',
    ):
        assert diagnostic in sketch
    assert_in_order(
        sketch,
        (
            "accel_x_m_s2",
            "accel_y_m_s2",
            "accel_z_m_s2",
            "gyro_x_rad_s",
            "gyro_y_rad_s",
            "gyro_z_rad_s",
        ),
    )
    assert "Serial.begin(115200)" in sketch
    assert "esp_timer_get_time()" in sketch
    assert "SAMPLE_PERIOD_US = 100000" in sketch
    assert "SENSOR_FRAME_REGISTER = 0x3B" in sketch
    assert "SENSOR_FRAME_BYTES = 14" in sketch
    assert "requestFrom(address, SENSOR_FRAME_BYTES)" in sketch
    assert "if (!read_sensor_frame(active_address, frame))" in sketch
    assert_in_order(
        sketch,
        (
            "decode_signed_axis(frame, 0)",
            "decode_signed_axis(frame, 2)",
            "decode_signed_axis(frame, 4)",
            "decode_signed_axis(frame, 8)",
            "decode_signed_axis(frame, 10)",
            "decode_signed_axis(frame, 12)",
        ),
    )
    assert "ACCEL_LSB_PER_G = 8192.0f" in sketch
    assert "GYRO_LSB_PER_DEGREE_PER_SECOND = 65.5f" in sketch
    assert "SENSORS_GRAVITY_STANDARD" in sketch
    assert "DEG_TO_RAD" in sketch
    for forbidden in (
        "schema_version",
        "message_type",
        '\\"flex\\"',
        "delay(",
        "String",
        "WiFi",
        "Bluetooth",
    ):
        assert forbidden not in sketch


def test_imu_probe_profile_pins_the_verified_toolchain() -> None:
    profile = read(IMU_PROBE_PROFILE)

    assert "imu_probe:" in profile
    assert "default_profile: imu_probe" in profile
    assert (
        "fqbn: esp32:esp32:adafruit_feather_esp32s3:"
        "USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled"
    ) in profile
    assert "platform: esp32:esp32 (3.3.10)" in profile
    for dependency in (
        "Adafruit MPU6050 (2.2.9)",
        "dependency: Adafruit BusIO (1.17.4)",
        "dependency: Adafruit Unified Sensor (1.1.15)",
        "dependency: Adafruit GFX Library (1.12.6)",
        "dependency: Adafruit SSD1306 (2.5.17)",
    ):
        assert dependency in profile
    assert "/dev/tty" not in profile


def test_imu_probe_operator_docs_require_hardware_evidence_and_restoration() -> None:
    checklist = read(IMU_CHECKLIST)
    documentation = read(FIRMWARE_README)
    probe_documentation = documentation[
        documentation.index("## Standalone MPU-6050 probe") : documentation.index("## Wiring probe")
    ]

    for evidence in (
        "Board identification",
        "Carrier identification",
        "Voltage evidence",
        "Wiring",
        "Discovered address",
        "WHO_AM_I",
        "Stationary measurements",
        "Slow rotation checks",
        "Bus errors",
        "Production restoration",
    ):
        assert evidence in checklist
    assert "arduino-cli compile --profile imu_probe firmware/imu_probe" in documentation
    assert "--profile imu_probe" in documentation
    assert "--profile flex_v1" in documentation
    assert "diagnostic_version" in documentation
    assert "not a production sensor stream" in documentation
    assert probe_documentation.count("arduino-cli board list") == 4
    assert (
        probe_documentation.count('export ESP32_UPLOAD_PORT="/dev/<verified-upload-device>"') == 2
    )
    assert (
        probe_documentation.count('export ESP32_RUNTIME_PORT="/dev/<verified-runtime-device>"') == 2
    )
