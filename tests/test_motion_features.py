from __future__ import annotations

import pytest
from motion_fixtures import motion_packets, motion_recording

from asl_glove.motion import MOTION_FEATURE_COUNT, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_features import (
    MOTION_FEATURE_CHANNELS,
    MOTION_FEATURE_NAMES,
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

    values = extract_motion_window_features(packets)

    expected_names = tuple(
        f"t{timestep:02d}_{channel}"
        for timestep in range(MOTION_REQUIRED_SAMPLES)
        for channel in EXPECTED_CHANNELS
    )
    assert MOTION_FEATURE_CHANNELS == EXPECTED_CHANNELS
    assert expected_names == MOTION_FEATURE_NAMES
    assert len(values) == len(MOTION_FEATURE_NAMES) == MOTION_FEATURE_COUNT == 330
    assert values[0:11] == pytest.approx(
        (
            400 / 4095,
            800 / 4095,
            1200 / 4095,
            1600 / 4095,
            2000 / 4095,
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
            401 / 4095,
            801 / 4095,
            1201 / 4095,
            1601 / 4095,
            2001 / 4095,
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

    result = extract_motion_recording_features(recording)

    assert result.recording_id == recording.recording_id
    assert result.session_id == recording.session_id
    assert result.label == recording.label
    assert result.sample_count == 30
    assert result.values == extract_motion_window_features(recording.packets)


def test_window_features_require_exactly_30_complete_v2_samples() -> None:
    with pytest.raises(MotionFeatureError, match="30"):
        extract_motion_window_features(motion_packets()[:-1])
