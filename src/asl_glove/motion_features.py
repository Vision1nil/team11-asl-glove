"""Exact timestep-major features for one wrist-motion capture."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from asl_glove.calibration import CalibrationError, CalibrationProfile
from asl_glove.motion import MOTION_FEATURE_COUNT, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_recordings import (
    MotionRecording,
    MotionRecordingError,
    validate_motion_packets,
)
from asl_glove.protocol import SensorPacket

MOTION_FEATURE_SCHEMA_NAME = "unified-window-v2"
MOTION_FEATURE_SCHEMA_VERSION = 2
MOTION_FEATURE_CHANNELS = (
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
MOTION_FEATURE_NAMES = tuple(
    f"t{timestep:02d}_{channel}"
    for timestep in range(MOTION_REQUIRED_SAMPLES)
    for channel in MOTION_FEATURE_CHANNELS
)


class MotionFeatureError(ValueError):
    """Raised when an exact motion feature vector cannot be derived."""


@dataclass(frozen=True, slots=True)
class MotionRecordingFeatures:
    recording_id: str
    session_id: str
    label: str
    calibration_id: str
    imu_profile_id: str
    sample_count: int
    values: tuple[float, ...]
    feature_schema_version: int = MOTION_FEATURE_SCHEMA_VERSION


def extract_motion_window_features(
    packets: Sequence[SensorPacket],
    profile: CalibrationProfile,
) -> tuple[float, ...]:
    """Calibrate one exact 30-by-11 capture without changing stored integers."""
    try:
        validated = validate_motion_packets(packets)
    except MotionRecordingError as exc:
        raise MotionFeatureError(str(exc)) from exc

    values: list[float] = []
    for packet in validated:
        try:
            values.extend(profile.normalize(packet.flex))
        except CalibrationError as exc:
            raise MotionFeatureError(str(exc)) from exc
        values.extend(float(value) / 1000 for value in packet.gyro_mdps)
        values.extend(float(value) / 1000 for value in packet.angle_mdeg)
    if len(values) != MOTION_FEATURE_COUNT:
        raise MotionFeatureError(f"Motion features require exactly {MOTION_FEATURE_COUNT} values")
    return tuple(values)


def extract_motion_recording_features(
    recording: MotionRecording,
    profile: CalibrationProfile,
    *,
    expected_imu_profile_id: str,
) -> MotionRecordingFeatures:
    if recording.calibration_id != profile.calibration_id:
        raise MotionFeatureError(
            "Motion recording calibration_id does not match the active calibration"
        )
    if recording.imu_profile_id != expected_imu_profile_id:
        raise MotionFeatureError(
            "Motion recording IMU profile does not match the expected IMU profile"
        )
    values = extract_motion_window_features(recording.packets, profile)
    return MotionRecordingFeatures(
        recording_id=recording.recording_id,
        session_id=recording.session_id,
        label=recording.label,
        calibration_id=recording.calibration_id,
        imu_profile_id=recording.imu_profile_id,
        sample_count=len(recording.packets),
        values=values,
    )


__all__ = [
    "MOTION_FEATURE_CHANNELS",
    "MOTION_FEATURE_NAMES",
    "MOTION_FEATURE_SCHEMA_NAME",
    "MOTION_FEATURE_SCHEMA_VERSION",
    "MotionFeatureError",
    "MotionRecordingFeatures",
    "extract_motion_recording_features",
    "extract_motion_window_features",
]
