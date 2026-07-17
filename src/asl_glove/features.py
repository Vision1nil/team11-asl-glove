"""Recording-level feature extraction for static flex-sensor poses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from asl_glove.calibration import CalibrationProfile
from asl_glove.protocol import ADC_MAX, ADC_MIN, FLEX_CHANNELS, SensorPacket
from asl_glove.recordings import Recording

FEATURE_SCHEMA_VERSION = 1
FEATURE_NAMES = tuple(
    feature for channel in FLEX_CHANNELS for feature in (f"{channel}_median", f"{channel}_std")
)
# This is raw full-range scaling for the lean demo, not a physical glove calibration.
LEAN_FULL_RANGE_ADC_PROFILE = CalibrationProfile.from_references(
    straight=(ADC_MIN,) * len(FLEX_CHANNELS),
    bent=(ADC_MAX,) * len(FLEX_CHANNELS),
)

FeatureValues = tuple[float, float, float, float, float, float, float, float, float, float]


class FeatureError(ValueError):
    """Raised when a recording cannot produce a trustworthy feature vector."""


@dataclass(frozen=True, slots=True)
class RecordingFeatures:
    recording_id: str
    session_id: str
    label: str
    calibration_id: str
    sample_count: int
    values: FeatureValues
    feature_schema_version: int = FEATURE_SCHEMA_VERSION


def _stable_packets(
    packets: Sequence[SensorPacket],
    *,
    trim_samples: int,
    minimum_stable_samples: int,
) -> tuple[SensorPacket, ...]:
    if isinstance(trim_samples, bool) or not isinstance(trim_samples, int) or trim_samples < 0:
        raise FeatureError("trim_samples must be a non-negative integer")
    if (
        isinstance(minimum_stable_samples, bool)
        or not isinstance(minimum_stable_samples, int)
        or minimum_stable_samples <= 0
    ):
        raise FeatureError("minimum_stable_samples must be a positive integer")
    if trim_samples * 2 >= len(packets):
        raise FeatureError("trim_samples would remove the entire recording")

    stable = tuple(packets if trim_samples == 0 else packets[trim_samples:-trim_samples])
    if len(stable) < minimum_stable_samples:
        raise FeatureError(
            f"Recording has {len(stable)} stable samples; minimum is {minimum_stable_samples}"
        )
    return stable


def extract_window_features(
    packets: Sequence[SensorPacket],
    profile: CalibrationProfile,
    *,
    trim_samples: int = 5,
    minimum_stable_samples: int = 20,
) -> FeatureValues:
    """Extract the shared ten-value vector from one raw packet window."""
    stable_packets = _stable_packets(
        packets,
        trim_samples=trim_samples,
        minimum_stable_samples=minimum_stable_samples,
    )

    normalized = np.asarray(
        [profile.normalize(packet.flex) for packet in stable_packets], dtype=np.float64
    )
    medians = np.median(normalized, axis=0)
    deviations = np.std(normalized, axis=0, ddof=0)
    values = tuple(
        value
        for median, deviation in zip(medians, deviations, strict=True)
        for value in (float(median), float(deviation))
    )

    return values  # type: ignore[return-value]


def extract_recording_features(
    recording: Recording,
    profile: CalibrationProfile,
    *,
    trim_samples: int = 5,
    minimum_stable_samples: int = 20,
) -> RecordingFeatures:
    if recording.calibration_id != profile.calibration_id:
        raise FeatureError("Recording calibration_id does not match the selected profile")

    values = extract_window_features(
        recording.packets,
        profile,
        trim_samples=trim_samples,
        minimum_stable_samples=minimum_stable_samples,
    )
    stable_sample_count = len(recording.packets) - trim_samples * 2

    return RecordingFeatures(
        recording_id=recording.recording_id,
        session_id=recording.session_id,
        label=recording.label,
        calibration_id=recording.calibration_id,
        sample_count=stable_sample_count,
        values=values,
    )
