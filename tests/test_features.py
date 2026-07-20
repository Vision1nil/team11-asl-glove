from datetime import UTC, datetime
from pathlib import Path

import pytest

from asl_glove.calibration import CalibrationProfile
from asl_glove.features import (
    FEATURE_NAMES,
    LEAN_FULL_RANGE_ADC_PROFILE,
    FeatureError,
    extract_recording_features,
    extract_window_features,
)
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, load_recording

PROFILE = CalibrationProfile.from_references(
    straight=(0, 4095, 0, 4095, 0),
    bent=(4000, 95, 4000, 95, 4000),
    minimum_span=100,
)
V1_RECORDING_FIXTURE = Path(__file__).parent / "fixtures" / "v1_recording"


def make_recording(
    values: list[tuple[int, int, int, int, int]],
    *,
    calibration_id: str | None = None,
) -> Recording:
    packets = tuple(
        SensorPacket(
            schema_version=1,
            boot_id=7,
            sequence=index,
            timestamp_ms=index * 20,
            flex=value,
        )
        for index, value in enumerate(values)
    )
    return Recording(
        recording_id="rec-feature",
        session_id="session-held-together",
        label="test-sign",
        calibration_id=calibration_id or PROFILE.calibration_id,
        started_at=datetime(2026, 7, 16, 20, 0, tzinfo=UTC),
        packets=packets,
    )


def test_golden_v1_recording_freezes_static_feature_names_and_values() -> None:
    recording = load_recording(V1_RECORDING_FIXTURE)

    result = extract_recording_features(recording, LEAN_FULL_RANGE_ADC_PROFILE)

    assert FEATURE_NAMES == (
        "thumb_median",
        "thumb_std",
        "index_median",
        "index_std",
        "middle_median",
        "middle_std",
        "ring_median",
        "ring_std",
        "pinky_median",
        "pinky_std",
    )
    assert result.feature_schema_version == 1
    assert result.recording_id == "v1_recording"
    assert result.session_id == "session-golden"
    assert result.label == "A"
    assert result.calibration_id == "85500886ceb222ed"
    assert result.sample_count == 20
    assert result.values == (
        0.24774114774114775,
        0.0014081273009366063,
        0.4954822954822955,
        0.0028162546018732125,
        0.729059829059829,
        0.0014081273009366002,
        0.9697191697191697,
        0.0028162546018732004,
        0.13272283272283272,
        0.004224381902809818,
    )


def test_feature_order_is_median_then_standard_deviation_per_finger() -> None:
    values = [(2000, 2095, 1000, 3095, 3000)] * 20

    result = extract_recording_features(make_recording(values), PROFILE, trim_samples=0)

    assert FEATURE_NAMES == (
        "thumb_median",
        "thumb_std",
        "index_median",
        "index_std",
        "middle_median",
        "middle_std",
        "ring_median",
        "ring_std",
        "pinky_median",
        "pinky_std",
    )
    assert result.values == pytest.approx((0.5, 0, 0.5, 0, 0.25, 0, 0.25, 0, 0.75, 0))
    assert result.recording_id == "rec-feature"
    assert result.session_id == "session-held-together"
    assert result.label == "test-sign"


def test_transition_samples_are_trimmed_from_both_edges() -> None:
    start_transition = [(0, 4095, 0, 4095, 0)] * 5
    stable = [(2000, 2095, 2000, 2095, 2000)] * 20
    end_transition = [(4000, 95, 4000, 95, 4000)] * 5

    result = extract_recording_features(
        make_recording(start_transition + stable + end_transition),
        PROFILE,
        trim_samples=5,
        minimum_stable_samples=20,
    )

    assert result.values == pytest.approx((0.5, 0) * 5)
    assert result.sample_count == 20


def test_too_short_stable_window_is_rejected() -> None:
    values = [(2000, 2095, 2000, 2095, 2000)] * 15

    with pytest.raises(FeatureError, match=r"15 stable samples.*minimum is 20"):
        extract_recording_features(
            make_recording(values), PROFILE, trim_samples=0, minimum_stable_samples=20
        )


def test_calibration_identity_must_match_recording_metadata() -> None:
    values = [(2000, 2095, 2000, 2095, 2000)] * 20

    with pytest.raises(FeatureError, match="calibration_id"):
        extract_recording_features(
            make_recording(values, calibration_id="different-calibration"),
            PROFILE,
            trim_samples=0,
        )


def test_trim_cannot_remove_the_entire_recording() -> None:
    values = [(2000, 2095, 2000, 2095, 2000)] * 20

    with pytest.raises(FeatureError, match="trim_samples"):
        extract_recording_features(
            make_recording(values), PROFILE, trim_samples=10, minimum_stable_samples=1
        )


def test_lean_profile_is_explicitly_the_raw_full_adc_range() -> None:
    assert (
        tuple((sensor.straight, sensor.bent) for sensor in LEAN_FULL_RANGE_ADC_PROFILE.sensors)
        == ((0, 4095),) * 5
    )


def test_shared_window_features_trim_a_30_packet_capture_to_20_samples() -> None:
    start_transition = [(0, 0, 0, 0, 0)] * 5
    stable = [(2048, 1024, 3072, 512, 4095)] * 20
    end_transition = [(4095, 4095, 4095, 4095, 4095)] * 5
    recording = make_recording(
        start_transition + stable + end_transition,
        calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
    )

    direct = extract_window_features(recording.packets, LEAN_FULL_RANGE_ADC_PROFILE)
    wrapped = extract_recording_features(recording, LEAN_FULL_RANGE_ADC_PROFILE)

    assert len(direct) == 10
    assert wrapped.sample_count == 20
    assert wrapped.values == direct
    assert direct == pytest.approx(
        (
            2048 / 4095,
            0.0,
            1024 / 4095,
            0.0,
            3072 / 4095,
            0.0,
            512 / 4095,
            0.0,
            1.0,
            0.0,
        ),
        abs=1e-15,
    )


def test_window_feature_custom_keywords_match_the_recording_wrapper() -> None:
    values = [(2048, 1024, 3072, 512, 4095)] * 30
    recording = make_recording(
        values,
        calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
    )

    direct = extract_window_features(
        recording.packets,
        LEAN_FULL_RANGE_ADC_PROFILE,
        trim_samples=0,
        minimum_stable_samples=30,
    )
    wrapped = extract_recording_features(
        recording,
        LEAN_FULL_RANGE_ADC_PROFILE,
        trim_samples=0,
        minimum_stable_samples=30,
    )

    assert wrapped.sample_count == 30
    assert direct == wrapped.values
