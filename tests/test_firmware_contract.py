import json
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
LSM6_PROBE = FIRMWARE_ROOT / "lsm6_probe" / "lsm6_probe.ino"
LSM6_PROBE_PROFILE = FIRMWARE_ROOT / "lsm6_probe" / "sketch.yaml"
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


def snprintf_containing(text: str, marker: str) -> str:
    marker_position = text.index(marker)
    start = text.rfind("snprintf(", 0, marker_position)
    assert start >= 0
    end = text.index(");", marker_position) + 2
    return text[start:end]


def function_source(text: str, signature: str) -> str:
    start = text.index(signature)
    opening_brace = text.index("{", start)
    depth = 0
    for position in range(opening_brace, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[start : position + 1]
    raise AssertionError(f"Unterminated function: {signature}")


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


def test_firmware_config_exposes_compile_time_imu_backends_and_bus_pins() -> None:
    config = read(CONFIG_EXAMPLE)

    for definition in (
        "#define IMU_BACKEND_NONE 0",
        "#define IMU_BACKEND_MPU6050 1",
        "#define IMU_BACKEND_LSM6DS0 2",
        "#define IMU_BACKEND_LSM6DSO 3",
        "#define IMU_BACKEND IMU_BACKEND_NONE",
        "#define IMU_SDA_PIN -1",
        "#define IMU_SCL_PIN -1",
        "#define IMU_I2C_ADDRESS 0x6A",
    ):
        assert definition in config

    # Keep checked legacy configurations reversible.
    assert ("#ifndef ENABLE_MPU6050\n#define ENABLE_MPU6050 0\n#endif") in config
    assert ("#ifndef MPU6050_I2C_ADDRESS\n#define MPU6050_I2C_ADDRESS 0x68\n#endif") in config


def test_flex_reader_profiles_pin_each_reversible_backend() -> None:
    profile = read(SKETCH_PROFILE)
    fqbn = (
        "esp32:esp32:adafruit_feather_esp32s3:"
        "USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled"
    )
    v1_profile = profile[profile.index("  flex_v1:") : profile.index("  flex_imu_v2:")]
    mpu_profile = profile[profile.index("  flex_imu_v2:") : profile.index("  flex_lsm6ds0_v2:")]
    ds0_profile = profile[profile.index("  flex_lsm6ds0_v2:") : profile.index("  flex_lsm6dso_v2:")]
    dso_profile = profile[profile.index("  flex_lsm6dso_v2:") : profile.index("default_profile:")]

    assert "default_profile: flex_v1" in profile
    assert profile.count(f"fqbn: {fqbn}") == 4
    assert profile.count("platform: esp32:esp32 (3.3.10)") == 4
    assert (
        profile.count(
            "platform_index_url: https://espressif.github.io/arduino-esp32/package_esp32_index.json"
        )
        == 4
    )
    assert "libraries:" not in v1_profile
    assert "libraries:" in mpu_profile
    for dependency in (
        "Adafruit MPU6050 (2.2.9)",
        "dependency: Adafruit BusIO (1.17.4)",
        "dependency: Adafruit Unified Sensor (1.1.15)",
        "dependency: Adafruit GFX Library (1.12.6)",
        "dependency: Adafruit SSD1306 (2.5.17)",
    ):
        assert dependency in mpu_profile
    assert "IMU_BACKEND_MPU6050" in mpu_profile
    assert "IMU_BACKEND_LSM6DS0" in ds0_profile
    assert "IMU_BACKEND_LSM6DSO" in dso_profile
    assert "libraries:" not in ds0_profile
    assert "libraries:" not in dso_profile
    for section in (v1_profile, mpu_profile, ds0_profile, dso_profile):
        assert "Profile does not select IMU_BACKEND" in section
        assert "config.h must set" in section
    assert "build_properties:" not in profile
    assert "compiler.cpp.extra_flags" not in profile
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
        "arduino-cli compile --profile flex_lsm6ds0_v2 firmware/flex_reader",
        "arduino-cli compile --profile flex_lsm6dso_v2 firmware/flex_reader",
        "arduino-cli compile --profile lsm6_probe firmware/lsm6_probe",
        'export ESP32_UPLOAD_PORT="/dev/<verified-upload-device>"',
        'export ESP32_RUNTIME_PORT="/dev/<verified-runtime-device>"',
    ):
        assert command in documentation
    assert "A profile name does not select `IMU_BACKEND`" in documentation
    for mapping in (
        "`flex_v1` -> `IMU_BACKEND_NONE`",
        "`flex_imu_v2` -> `IMU_BACKEND_MPU6050`",
        "`flex_lsm6ds0_v2` -> `IMU_BACKEND_LSM6DS0`",
        "`flex_lsm6dso_v2` -> `IMU_BACKEND_LSM6DSO`",
    ):
        assert mapping in documentation
    assert "change the ignored `config.h` before each named compile" in documentation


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

    assert "#if IMU_BACKEND == IMU_BACKEND_MPU6050" in sketch
    include_guard_start = sketch.index("#if IMU_BACKEND == IMU_BACKEND_MPU6050")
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
    assert "Wire.begin(SDA, SCL)" in sketch
    assert "imu.begin(MPU6050_I2C_ADDRESS, &Wire)" in sketch


def test_flex_reader_uses_fixed_capture_tokens_and_25_sample_bias() -> None:
    sketch = read(SKETCH)
    compact = re.sub(r"\s+", " ", sketch)
    bias_sample = re.sub(r"\s+", " ", function_source(sketch, "bool collect_bias_sample("))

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
        bias_sample,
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

    v2_emitter = snprintf_containing(sketch, '"{\\"schema_version\\":2')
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
            "accel_mg",
        ),
    )
    assert "lroundf(accel_mg_float[axis])" in sketch
    assert "linear" not in sketch.lower()


def test_lsm6_probe_reads_only_who_am_i_and_refuses_ambiguous_identity() -> None:
    sketch = read(LSM6_PROBE)

    for contract in (
        "LSM6_ADDRESSES[] = {0x6A, 0x6B}",
        "WHO_AM_I_REGISTER = 0x0F",
        "LSM6DS0_WHO_AM_I = 0x68",
        "LSM6DSO_WHO_AM_I = 0x6C",
        "Wire.begin(IMU_SDA_PIN, IMU_SCL_PIN)",
        "read_register(address, WHO_AM_I_REGISTER",
        "match_count == 1",
        "unknown_count == 0",
        '\\"variant\\":\\"lsm6ds0\\"',
        '\\"variant\\":\\"lsm6dso\\"',
        '\\"register\\":\\"0x0F\\"',
        '\\"event\\":\\"multiple_matches\\"',
        '\\"event\\":\\"unknown_identity\\"',
        '\\"event\\":\\"no_match\\"',
    ):
        assert contract in sketch
    assert "schema_version" not in sketch
    assert "message_type" not in sketch
    assert "delay(" not in sketch
    assert "read_register(address, 0x" not in sketch


def test_lsm6_probe_profile_is_dependency_free_and_pins_the_toolchain() -> None:
    profile = read(LSM6_PROBE_PROFILE)

    assert "lsm6_probe:" in profile
    assert "default_profile: lsm6_probe" in profile
    assert (
        "fqbn: esp32:esp32:adafruit_feather_esp32s3:"
        "USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled"
    ) in profile
    assert "platform: esp32:esp32 (3.3.10)" in profile
    assert "libraries:" not in profile
    assert "/dev/tty" not in profile


def test_lsm6_backends_use_verified_registers_and_checked_little_endian_bursts() -> None:
    sketch = read(SKETCH)

    for contract in (
        "LSM6_WHO_AM_I_REGISTER = 0x0F",
        "LSM6DS0_EXPECTED_WHO_AM_I = 0x68",
        "LSM6DS0_CTRL_REG1_G = 0x10",
        "LSM6DS0_CTRL_REG1_G_VALUE = 0x68",
        "LSM6DS0_CTRL_REG6_XL = 0x20",
        "LSM6DS0_CTRL_REG6_XL_VALUE = 0x00",
        "LSM6DS0_CTRL_REG8 = 0x22",
        "LSM6DS0_CTRL_REG8_VALUE = 0x44",
        "LSM6DS0_GYRO_REGISTER = 0x18",
        "LSM6DS0_ACCEL_REGISTER = 0x28",
        "LSM6DSO_EXPECTED_WHO_AM_I = 0x6C",
        "LSM6DSO_CTRL1_XL = 0x10",
        "LSM6DSO_CTRL1_XL_VALUE = 0x40",
        "LSM6DSO_CTRL2_G = 0x11",
        "LSM6DSO_CTRL2_G_VALUE = 0x44",
        "LSM6DSO_CTRL3_C = 0x12",
        "LSM6DSO_CTRL3_C_VALUE = 0x44",
        "LSM6DSO_GYRO_REGISTER = 0x22",
        "LSM6DSO_ACCEL_REGISTER = 0x28",
        "LSM6_BURST_BYTES = 6",
        "requestFrom(address, LSM6_BURST_BYTES)",
        "received != LSM6_BURST_BYTES",
        "decode_little_endian_axis(gyro_frame, 0)",
        "decode_little_endian_axis(gyro_frame, 2)",
        "decode_little_endian_axis(gyro_frame, 4)",
        "decode_little_endian_axis(accel_frame, 0)",
        "decode_little_endian_axis(accel_frame, 2)",
        "decode_little_endian_axis(accel_frame, 4)",
        "LSM6_GYRO_MDPS_PER_LSB = 17.5f",
        "LSM6_ACCEL_MG_PER_LSB = 0.061f",
    ):
        assert contract in sketch
    compact = re.sub(r"\s+", " ", sketch)
    assert re.search(
        r"IMU_BACKEND\s*==\s*IMU_BACKEND_LSM6DS0[^#]+"
        r"IMU_BACKEND\s*==\s*IMU_BACKEND_LSM6DSO[^#]+"
        r"IMU_SDA_PIN\s*<\s*0[^#]+IMU_SCL_PIN\s*<\s*0[^#]+"
        r"IMU_SDA_PIN\s*==\s*IMU_SCL_PIN",
        compact,
    )
    assert "LSM6 SDA and SCL pins must be configured and unique" in sketch
    assert "Wire.begin(IMU_SDA_PIN, IMU_SCL_PIN)" in sketch


def test_lsm6ds0_initialization_writes_shared_gyro_accel_mode_last() -> None:
    sketch = read(SKETCH)
    address = sketch.index("const uint8_t address = IMU_I2C_ADDRESS;")
    ds0_start = sketch.index(
        "#if IMU_BACKEND == IMU_BACKEND_LSM6DS0",
        address,
    )
    ds0_end = sketch.index("#else", ds0_start)
    ds0_initialization = sketch[ds0_start:ds0_end]

    assert_in_order(
        ds0_initialization,
        (
            "write_register(address, LSM6DS0_CTRL_REG6_XL,",
            "write_register(address, LSM6DS0_CTRL_REG8,",
            "write_register(address, LSM6DS0_CTRL_REG1_G,",
        ),
    )
    assert ds0_initialization.rstrip().endswith("LSM6DS0_CTRL_REG1_G_VALUE);")


def test_flex_reader_recovers_without_fabricating_v2_capture_state() -> None:
    sketch = read(SKETCH)
    compact = re.sub(r"\s+", " ", sketch)
    emit_sample = re.sub(r"\s+", " ", function_source(sketch, "void emit_sample("))
    unavailable = re.sub(r"\s+", " ", function_source(sketch, "void mark_imu_unavailable("))
    parser_reset = re.sub(
        r"\s+", " ", function_source(sketch, "void reset_capture_command_parser(")
    )

    assert "IMU_RETRY_PERIOD_MS = 1000" in sketch
    assert "static_cast<int32_t>(now - next_imu_retry_ms)" in sketch
    assert re.search(
        r"void\s+mark_imu_unavailable\s*\([^)]*\)\s*\{[^}]*"
        r"imu_ready\s*=\s*false[^}]*pending_capture_id\s*=\s*0[^}]*"
        r"active_capture_id\s*=\s*0[^}]*last_completed_capture_id\s*=\s*0",
        compact,
    )
    assert_in_order(
        emit_sample,
        (
            "if (!imu_ready) { return; }",
            "if (!read_imu_sample(&imu_sample)) {",
            "mark_imu_unavailable(timestamp_ms);",
        ),
    )
    assert "if (!imu_ready ||" not in emit_sample
    assert unavailable.count("next_imu_retry_ms = now + IMU_RETRY_PERIOD_MS;") == 1
    assert "reset_capture_command_parser();" in unavailable
    assert "capture_command_length = 0;" in parser_reset
    assert "capture_command_overflow = false;" in parser_reset
    assert "memset(capture_command_buffer, 0, sizeof(capture_command_buffer));" in parser_reset
    assert re.search(
        r"if\s*\(\s*initialize_imu\(\)\s*\)\s*\{\s*mark_imu_available\(\)",
        compact,
    )


def test_live_motion_self_calibrates_without_accepting_a_recording_token() -> None:
    sketch = read(SKETCH)
    compact = re.sub(r"\s+", " ", sketch)
    live_bias = re.sub(r"\s+", " ", function_source(sketch, "void start_live_bias_calibration("))
    capture_bias = re.sub(r"\s+", " ", function_source(sketch, "void start_bias_calibration("))
    bias_sample = re.sub(r"\s+", " ", function_source(sketch, "bool collect_bias_sample("))
    available = re.sub(r"\s+", " ", function_source(sketch, "void mark_imu_available("))

    assert "bool gyro_bias_ready = false;" in sketch
    assert "pending_capture_id = 0;" in live_bias
    assert "active_capture_id = 0;" in live_bias
    assert "last_completed_capture_id = 0;" in live_bias
    assert "begin_bias_calibration();" in live_bias
    assert_in_order(
        available,
        (
            "imu_ready = true;",
            "start_live_bias_calibration();",
        ),
    )
    assert "gyro_bias_ready = false;" in capture_bias
    assert_in_order(
        bias_sample,
        (
            "gyro_bias_dps[axis] =",
            "angle_deg[axis] = 0.0f;",
            "previous_corrected_gyro_dps[axis] = 0.0f;",
            "gyro_bias_ready = true;",
            "active_capture_id = pending_capture_id;",
        ),
    )
    assert re.search(
        r"if\s*\(\s*gyro_bias_ready\s*&&\s*!bias_calibration_active\s*&&\s*"
        r"!capture_started\s*\)",
        compact,
    )
    assert "active_capture_id != 0 && !bias_calibration_active" not in compact


def test_new_capture_retires_old_token_and_angle_until_fresh_bias_completes() -> None:
    sketch = read(SKETCH)
    capture_bias = re.sub(r"\s+", " ", function_source(sketch, "void start_bias_calibration("))
    bias_sample = re.sub(r"\s+", " ", function_source(sketch, "bool collect_bias_sample("))

    assert_in_order(
        capture_bias,
        (
            "if (active_capture_id != 0) { last_completed_capture_id = active_capture_id; }",
            "active_capture_id = 0;",
            "pending_capture_id = capture_token;",
            "gyro_bias_ready = false;",
            "angle_deg[axis] = 0.0f;",
            "previous_corrected_gyro_dps[axis] = 0.0f;",
            "begin_bias_calibration();",
        ),
    )
    assert "last_completed_capture_id = active_capture_id;" not in bias_sample
    assert_in_order(
        bias_sample,
        (
            "active_capture_id = pending_capture_id;",
            "pending_capture_id = 0;",
        ),
    )


def test_downtime_serial_is_drained_before_imu_becomes_ready() -> None:
    sketch = read(SKETCH)
    drain = re.sub(r"\s+", " ", function_source(sketch, "void discard_serial_input() {"))
    available = re.sub(r"\s+", " ", function_source(sketch, "void mark_imu_available("))
    loop = re.sub(r"\s+", " ", function_source(sketch, "void loop("))

    assert "while (Serial.available() > 0)" in drain
    assert "Serial.read();" in drain
    assert "reset_capture_command_parser();" in drain
    assert re.search(
        r"discard_serial_input\(\);\s*imu_ready\s*=\s*true;\s*"
        r"discard_serial_input\(\);\s*start_live_bias_calibration\(\);",
        available,
    )
    assert re.search(
        r"if\s*\(\s*imu_ready\s*\)\s*\{\s*process_serial_commands\(\);\s*\}"
        r"\s*else\s*\{\s*discard_serial_input\(\);\s*\}",
        loop,
    )
    assert_in_order(
        loop,
        (
            "discard_serial_input();",
            "service_imu_recovery(now);",
        ),
    )


def test_v2_source_contract_stays_within_serial_frame_budget() -> None:
    sketch = read(SKETCH)
    emitter = snprintf_containing(sketch, '"{\\"schema_version\\":2')
    worst_case_packet = (
        json.dumps(
            {
                "schema_version": 2,
                "message_type": "sample",
                "boot_id": 4_294_967_295,
                "sequence": 4_294_967_295,
                "timestamp_ms": 4_294_967_295,
                "capture_id": 4_294_967_295,
                "flex": [4095] * 5,
                "gyro_mdps": [-GYRO_MDPS_LIMIT] * 3,
                "angle_mdeg": [-ANGLE_MDEG_LIMIT] * 3,
                "accel_mg": [-16000] * 3,
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode()

    assert len(worst_case_packet) == 286
    assert len(worst_case_packet) < 512
    assert "SCHEMA_V2_PACKET_BYTES = 512" in sketch
    assert "snprintf(schema_v2_packet, sizeof(schema_v2_packet)" in emitter
    assert "static_cast<size_t>(packet_bytes) >= sizeof(schema_v2_packet)" in sketch
    assert "Serial.write(" in sketch
    assert "MAX_SCHEMA_V2_PACKET_BYTES" not in sketch


def test_flex_reader_keeps_idle_motion_packets_inside_the_v2_parser_contract() -> None:
    sketch = read(SKETCH)
    compact = re.sub(r"\s+", " ", sketch)

    assert f"GYRO_MDPS_WIRE_LIMIT = {GYRO_MDPS_LIMIT}" in sketch
    assert f"ANGLE_MDEG_WIRE_LIMIT = {ANGLE_MDEG_LIMIT}" in sketch
    assert re.search(
        r"if\s*\(\s*gyro_bias_ready\s*&&\s*"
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
