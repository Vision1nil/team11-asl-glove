from __future__ import annotations

from dataclasses import replace

import pytest
from motion_fixtures import (
    TEST_CALIBRATION,
    TEST_IMU_PROFILE_ID,
    motion_packets,
    motion_recording,
)

from asl_glove.calibration import CalibrationProfile
from asl_glove.motion import MOTION_FEATURE_COUNT, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_features import (
    MOTION_FEATURE_CHANNELS,
    MOTION_FEATURE_NAMES,
    MOTION_FEATURE_SCHEMA_NAME,
    MOTION_FEATURE_SCHEMA_VERSION,
    MotionFeatureError,
    extract_motion_recording_features,
    extract_motion_window_features,
)

EXPECTED_CHANNELS = (
    "thumb_norm",
    "index_norm",
    "middle_norm",
    "ring_norm",
    "pinky_norm",
    "gyro_x_dps",
    "gyro_y_dps",
    "gyro_z_dps",
    "angle_x_deg",
    "angle_y_deg",
    "angle_z_deg",
)


def test_feature_names_and_values_are_exactly_30_by_11_timestep_major() -> None:
    packets = motion_packets()

    values = extract_motion_window_features(packets, TEST_CALIBRATION)

    expected_names = tuple(
        f"t{timestep:02d}_{channel}"
        for timestep in range(MOTION_REQUIRED_SAMPLES)
        for channel in EXPECTED_CHANNELS
    )
    assert MOTION_FEATURE_CHANNELS == EXPECTED_CHANNELS
    assert expected_names == MOTION_FEATURE_NAMES
    assert len(values) == len(MOTION_FEATURE_NAMES) == MOTION_FEATURE_COUNT == 330
    assert MOTION_FEATURE_SCHEMA_NAME == "unified-window-v2"
    assert MOTION_FEATURE_SCHEMA_VERSION == 2
    assert all("accel" not in name for name in MOTION_FEATURE_NAMES)
    assert values[0:11] == pytest.approx(
        (
            0.1,
            0.1,
            0.1,
            0.1,
            0.1,
            -1.0,
            2.0,
            -3.0,
            -10.0,
            20.0,
            -30.0,
        )
    )
    assert values[11:22] == pytest.approx(
        (
            0.101,
            0.099,
            0.101,
            0.099,
            0.101,
            -0.99,
            2.01,
            -2.99,
            -9.9,
            20.1,
            -29.9,
        )
    )
    assert MOTION_FEATURE_NAMES[:11] == tuple(f"t00_{name}" for name in EXPECTED_CHANNELS)
    assert MOTION_FEATURE_NAMES[-11:] == tuple(f"t29_{name}" for name in EXPECTED_CHANNELS)


def test_recording_feature_wrapper_preserves_example_identity() -> None:
    recording = motion_recording()

    result = extract_motion_recording_features(
        recording,
        TEST_CALIBRATION,
        expected_imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert result.recording_id == recording.recording_id
    assert result.session_id == recording.session_id
    assert result.label == recording.label
    assert result.sample_count == 30
    assert result.calibration_id == TEST_CALIBRATION.calibration_id
    assert result.imu_profile_id == TEST_IMU_PROFILE_ID
    assert result.values == extract_motion_window_features(recording.packets, TEST_CALIBRATION)


def test_window_features_require_exactly_30_complete_v2_samples() -> None:
    with pytest.raises(MotionFeatureError, match="30"):
        extract_motion_window_features(motion_packets()[:-1], TEST_CALIBRATION)


def test_calibration_is_direction_safe_and_clips_each_flex_channel() -> None:
    packets = list(motion_packets())
    packets[0] = replace(packets[0], flex=(50, 1200, 2400, 600, 4000))

    values = extract_motion_window_features(tuple(packets), TEST_CALIBRATION)

    assert values[:5] == (0.0, 0.0, 1.0, 1.0, 1.0)


def test_acceleration_cannot_change_feature_values() -> None:
    with_accel = motion_packets()
    without_accel = tuple(replace(packet, accel_mg=None) for packet in with_accel)

    assert extract_motion_window_features(
        with_accel,
        TEST_CALIBRATION,
    ) == extract_motion_window_features(without_accel, TEST_CALIBRATION)


@pytest.mark.parametrize(
    ("recording_change", "profile", "imu_profile_id", "message"),
    [
        ({"calibration_id": "different"}, TEST_CALIBRATION, TEST_IMU_PROFILE_ID, "calibration"),
        ({}, TEST_CALIBRATION, "different", "IMU"),
    ],
)
def test_recording_features_reject_profile_identity_mismatch(
    recording_change: dict[str, str],
    profile: CalibrationProfile,
    imu_profile_id: str,
    message: str,
) -> None:
    recording = replace(motion_recording(), **recording_change)

    with pytest.raises(MotionFeatureError, match=message):
        extract_motion_recording_features(
            recording,
            profile,
            expected_imu_profile_id=imu_profile_id,
        )
