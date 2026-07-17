import json
from pathlib import Path

import pytest

from asl_glove.calibration import (
    CALIBRATION_SCHEMA_VERSION,
    CalibrationError,
    CalibrationProfile,
    FingerCalibration,
    load_calibration,
    normalize_packet,
    save_calibration,
)
from asl_glove.protocol import SensorPacket

STRAIGHT = (400, 3000, 800, 2500, 1200)
BENT = (2400, 1000, 2800, 500, 3200)


def make_profile() -> CalibrationProfile:
    return CalibrationProfile.from_references(STRAIGHT, BENT, minimum_span=100)


def make_packet(flex: tuple[int, int, int, int, int]) -> SensorPacket:
    return SensorPacket(schema_version=1, boot_id=7, sequence=9, timestamp_ms=250, flex=flex)


def test_increasing_and_decreasing_sensors_normalize_in_bend_direction() -> None:
    profile = make_profile()

    normalized = profile.normalize((1400, 2000, 1800, 1500, 2200))

    assert normalized == pytest.approx((0.5, 0.5, 0.5, 0.5, 0.5))


def test_normalization_clamps_values_outside_calibrated_range() -> None:
    profile = make_profile()

    assert profile.normalize((0, 4095, 0, 4095, 0)) == pytest.approx((0, 0, 0, 0, 0))
    assert profile.normalize((4095, 0, 4095, 0, 4095)) == pytest.approx((1, 1, 1, 1, 1))


def test_normalized_packet_preserves_transport_identity() -> None:
    packet = make_packet((1400, 2000, 1800, 1500, 2200))

    sample = normalize_packet(packet, make_profile())

    assert sample.boot_id == 7
    assert sample.sequence == 9
    assert sample.timestamp_ms == 250
    assert sample.flex == pytest.approx((0.5, 0.5, 0.5, 0.5, 0.5))
    assert sample.calibration_id == make_profile().calibration_id


def test_reference_count_must_match_all_five_named_channels() -> None:
    with pytest.raises(CalibrationError, match="exactly five"):
        CalibrationProfile.from_references(STRAIGHT[:-1], BENT)


def test_small_span_names_the_sensor_that_needs_recalibration() -> None:
    bent = list(BENT)
    bent[1] = STRAIGHT[1] - 20

    with pytest.raises(CalibrationError, match=r"index.*span 20.*minimum 100"):
        CalibrationProfile.from_references(STRAIGHT, bent, minimum_span=100)


@pytest.mark.parametrize("value", [-1, 4096, 4.2, True])
def test_calibration_references_must_be_12_bit_integers(value: object) -> None:
    straight = list(STRAIGHT)
    straight[0] = value  # type: ignore[assignment]

    with pytest.raises(CalibrationError, match=r"thumb straight.*integer from 0 to 4095"):
        CalibrationProfile.from_references(straight, BENT)


def test_finger_normalization_rejects_non_adc_runtime_values() -> None:
    finger = FingerCalibration(channel="thumb", straight=400, bent=2400, minimum_span=100)

    with pytest.raises(CalibrationError, match="thumb reading"):
        finger.normalize(5000)


def test_calibration_identifier_is_stable_and_data_dependent() -> None:
    first = make_profile()
    second = make_profile()
    changed = CalibrationProfile.from_references(STRAIGHT, (2300, *BENT[1:]), minimum_span=100)

    assert first.calibration_id == second.calibration_id
    assert first.calibration_id != changed.calibration_id
    assert len(first.calibration_id) == 16


def test_json_round_trip_preserves_profile_and_schema() -> None:
    profile = make_profile()

    restored = CalibrationProfile.from_json(profile.to_json())
    payload = json.loads(profile.to_json())

    assert restored == profile
    assert payload["calibration_schema_version"] == CALIBRATION_SCHEMA_VERSION
    assert payload["calibration_id"] == profile.calibration_id


def test_json_rejects_unknown_schema_or_tampered_identifier() -> None:
    payload = json.loads(make_profile().to_json())
    payload["calibration_schema_version"] = 99

    with pytest.raises(CalibrationError, match="Unsupported calibration schema"):
        CalibrationProfile.from_json(json.dumps(payload))

    payload = json.loads(make_profile().to_json())
    payload["calibration_id"] = "not-the-real-id"

    with pytest.raises(CalibrationError, match="calibration_id does not match"):
        CalibrationProfile.from_json(json.dumps(payload))


def test_save_is_create_only_and_load_round_trips(tmp_path: Path) -> None:
    profile = make_profile()
    path = tmp_path / "profile.json"

    save_calibration(profile, path)

    assert load_calibration(path) == profile
    with pytest.raises(FileExistsError):
        save_calibration(profile, path)
