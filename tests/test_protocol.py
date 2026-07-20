import json
from pathlib import Path

import pytest

import asl_glove.protocol as protocol
from asl_glove.protocol import (
    ADC_MAX,
    FLEX_CHANNELS,
    SCHEMA_VERSION,
    UINT32_MAX,
    SensorPacket,
    SensorPacketError,
    parse_sensor_packet,
)

FIRMWARE_PACKET_LINE = (
    '{"schema_version":1,"boot_id":305419896,"sequence":4382,"timestamp_ms":87640,'
    '"flex":[432,618,502,711,355]}\n'
)
V2_PACKET_LINE = (
    '{"schema_version":2,"message_type":"sample","boot_id":305419896,'
    '"sequence":4382,"timestamp_ms":87640,"capture_id":41,'
    '"flex":[432,618,502,711,355],'
    '"gyro_mdps":[-850,125,3100],"angle_mdeg":[-25,10,84]}\n'
)
V2_PACKET_WITH_ACCEL_LINE = (
    '{"schema_version":2,"message_type":"sample","boot_id":305419896,'
    '"sequence":4382,"timestamp_ms":87640,"capture_id":41,'
    '"flex":[432,618,502,711,355],'
    '"gyro_mdps":[-850,125,3100],"angle_mdeg":[-25,10,84],'
    '"accel_mg":[12,-31,1004]}\n'
)
FIXTURES = Path(__file__).parent / "fixtures"
V1_PACKET_FIXTURE = FIXTURES / "v1_sensor_packet.jsonl"


def test_golden_v1_wire_fixture_freezes_the_existing_packet_contract() -> None:
    packet_bytes = V1_PACKET_FIXTURE.read_bytes()
    line = packet_bytes.decode("utf-8")

    assert packet_bytes == FIRMWARE_PACKET_LINE.encode("utf-8")
    assert packet_bytes.count(b"\n") == 1
    assert b"\r" not in packet_bytes
    assert parse_sensor_packet(line) == SensorPacket(
        schema_version=1,
        boot_id=305419896,
        sequence=4382,
        timestamp_ms=87640,
        flex=(432, 618, 502, 711, 355),
    )


def test_valid_firmware_packet_has_named_five_channel_contract() -> None:
    packet = parse_sensor_packet(FIRMWARE_PACKET_LINE)

    assert packet == SensorPacket(
        schema_version=1,
        boot_id=305419896,
        sequence=4382,
        timestamp_ms=87640,
        flex=(432, 618, 502, 711, 355),
    )
    assert FLEX_CHANNELS == ("thumb", "index", "middle", "ring", "pinky")
    assert SCHEMA_VERSION == 1
    assert ADC_MAX == 4095
    assert UINT32_MAX == 4_294_967_295


def test_valid_v2_packet_parses_additive_motion_fields_within_wire_budget() -> None:
    packet = parse_sensor_packet(V2_PACKET_LINE)

    assert packet == SensorPacket(
        schema_version=2,
        boot_id=305419896,
        sequence=4382,
        timestamp_ms=87640,
        flex=(432, 618, 502, 711, 355),
        capture_id=41,
        gyro_mdps=(-850, 125, 3100),
        angle_mdeg=(-25, 10, 84),
    )
    assert protocol.MOTION_SCHEMA_VERSION == 2
    assert len(V2_PACKET_LINE.encode("utf-8")) < protocol.MAX_WIRE_BYTES


def test_valid_v2_packet_parses_optional_display_only_acceleration() -> None:
    packet = parse_sensor_packet(V2_PACKET_WITH_ACCEL_LINE)

    assert packet.accel_mg == (12, -31, 1004)
    assert len(V2_PACKET_WITH_ACCEL_LINE.encode("utf-8")) < protocol.MAX_WIRE_BYTES


def test_v1_packet_defaults_every_motion_field_to_none() -> None:
    packet = parse_sensor_packet(FIRMWARE_PACKET_LINE)

    assert packet.capture_id is None
    assert packet.gyro_mdps is None
    assert packet.angle_mdeg is None
    assert packet.accel_mg is None


def test_packet_is_immutable() -> None:
    packet = parse_sensor_packet(FIRMWARE_PACKET_LINE)

    with pytest.raises((AttributeError, TypeError)):
        packet.sequence = 7  # type: ignore[misc]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not-json\n", "valid JSON object"),
        ("[]\n", "valid JSON object"),
        ("\n", "valid JSON object"),
    ],
)
def test_invalid_json_or_non_object_is_actionable(line: str, message: str) -> None:
    with pytest.raises(SensorPacketError, match=message):
        parse_sensor_packet(line)


def test_unsupported_schema_version_is_rejected() -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    payload["schema_version"] = 3

    with pytest.raises(SensorPacketError, match="Unsupported schema_version 3"):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize("field", ["message_type", "capture_id", "gyro_mdps", "angle_mdeg"])
def test_v2_names_each_missing_required_field(field: str) -> None:
    payload = json.loads(V2_PACKET_LINE)
    del payload[field]

    with pytest.raises(SensorPacketError, match=field):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gyro_mdps", [-850, 125]),
        ("gyro_mdps", [-850, 125, 3100, 0]),
        ("angle_mdeg", [-25, 10]),
        ("angle_mdeg", [-25, 10, 84, 0]),
    ],
)
def test_v2_motion_vectors_require_exactly_three_axes(field: str, value: object) -> None:
    payload = json.loads(V2_PACKET_LINE)
    payload[field] = value

    with pytest.raises(SensorPacketError, match=rf"{field}.*exactly three"):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize(
    ("field", "axis", "value"),
    [
        ("gyro_mdps", 0, True),
        ("gyro_mdps", 1, 1.5),
        ("gyro_mdps", 2, -500_001),
        ("gyro_mdps", 2, 500_001),
        ("angle_mdeg", 0, False),
        ("angle_mdeg", 1, 2.5),
        ("angle_mdeg", 2, -2_000_001),
        ("angle_mdeg", 2, 2_000_001),
    ],
)
def test_v2_motion_axes_are_bounded_signed_integers(
    field: str,
    axis: int,
    value: object,
) -> None:
    payload = json.loads(V2_PACKET_LINE)
    payload[field][axis] = value

    with pytest.raises(SensorPacketError, match=rf"{field}\[{axis}\].*integer"):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([12, -31], "exactly three"),
        ([12, -31, 1004, 0], "exactly three"),
        ([True, -31, 1004], "accel_mg\\[0\\].*integer"),
        ([12, -31.5, 1004], "accel_mg\\[1\\].*integer"),
        ([-16_001, -31, 1004], "accel_mg\\[0\\].*integer"),
        ([12, -31, 16_001], "accel_mg\\[2\\].*integer"),
    ],
)
def test_v2_acceleration_axes_are_three_bounded_signed_integers(
    value: object, message: str
) -> None:
    payload = json.loads(V2_PACKET_WITH_ACCEL_LINE)
    payload["accel_mg"] = value

    with pytest.raises(SensorPacketError, match=message):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize("value", [-1, UINT32_MAX + 1, 1.5, True])
def test_v2_capture_id_is_an_unsigned_32_bit_integer(value: object) -> None:
    payload = json.loads(V2_PACKET_LINE)
    payload["capture_id"] = value

    with pytest.raises(SensorPacketError, match="capture_id"):
        parse_sensor_packet(json.dumps(payload))


def test_v2_requires_sample_message_type() -> None:
    wrong_type = json.loads(V2_PACKET_LINE)
    wrong_type["message_type"] = "device_error"
    with pytest.raises(SensorPacketError, match="message_type"):
        parse_sensor_packet(json.dumps(wrong_type))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("message_type", "sample"),
        ("capture_id", 41),
        ("gyro_mdps", [0, 0, 0]),
        ("angle_mdeg", [0, 0, 0]),
        ("accel_mg", [0, 0, 0]),
    ],
)
def test_v1_rejects_schema_v2_fields(field: str, value: object) -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    payload[field] = value

    with pytest.raises(SensorPacketError, match=field):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize("flex", [[1, 2, 3, 4], [1, 2, 3, 4, 5, 6], "1,2,3,4,5"])
def test_flex_requires_exactly_five_values(flex: object) -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    payload["flex"] = flex

    with pytest.raises(SensorPacketError, match="flex must contain exactly five"):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize("value", [-1, ADC_MAX + 1, 4.5, True, "42"])
def test_each_adc_reading_must_be_a_12_bit_integer(value: object) -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    payload["flex"][2] = value

    with pytest.raises(SensorPacketError, match=r"flex\[2\].*integer from 0 to 4095"):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize("field", ["schema_version", "boot_id", "sequence", "timestamp_ms", "flex"])
def test_required_field_is_named_when_missing(field: str) -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    del payload[field]

    with pytest.raises(SensorPacketError, match=f"Missing required field: {field}"):
        parse_sensor_packet(json.dumps(payload))


@pytest.mark.parametrize("field", ["boot_id", "sequence", "timestamp_ms"])
@pytest.mark.parametrize("value", [-1, UINT32_MAX + 1, 1.2, True, "10"])
def test_device_counters_are_unsigned_32_bit_integers(field: str, value: object) -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    payload[field] = value

    with pytest.raises(
        SensorPacketError, match=rf"{field} must be an integer from 0 to {UINT32_MAX}"
    ):
        parse_sensor_packet(json.dumps(payload))


def test_unsigned_32_bit_boundary_is_accepted_for_boot_and_counters() -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    payload |= {"boot_id": UINT32_MAX, "sequence": UINT32_MAX, "timestamp_ms": UINT32_MAX}

    packet = parse_sensor_packet(json.dumps(payload))

    assert (packet.boot_id, packet.sequence, packet.timestamp_ms) == (UINT32_MAX,) * 3


def test_unknown_future_fields_are_ignored() -> None:
    payload = json.loads(FIRMWARE_PACKET_LINE)
    payload["device_temperature_c"] = 31.5

    packet = parse_sensor_packet(json.dumps(payload))

    assert packet.sequence == 4382
    assert not hasattr(packet, "device_temperature_c")


def test_unreasonably_large_wire_line_is_rejected_before_json_parsing() -> None:
    with pytest.raises(SensorPacketError, match="maximum wire length"):
        parse_sensor_packet("{" + " " * 1024 + "}")
