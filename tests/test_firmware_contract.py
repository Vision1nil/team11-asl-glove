from pathlib import Path

FIRMWARE_ROOT = Path(__file__).parents[1] / "firmware"
FIXTURES = Path(__file__).parent / "fixtures"
SKETCH = FIRMWARE_ROOT / "flex_reader" / "flex_reader.ino"
CONFIG_EXAMPLE = FIRMWARE_ROOT / "flex_reader" / "config.example.h"
PIN_PROBE = FIRMWARE_ROOT / "pin_probe" / "pin_probe.ino"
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
