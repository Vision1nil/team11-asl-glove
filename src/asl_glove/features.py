"""Recording-level feature extraction for static flex-sensor poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from asl_glove.calibration import CalibrationProfile
from asl_glove.protocol import FLEX_CHANNELS
from asl_glove.recordings import Recording

FEATURE_SCHEMA_VERSION = 1
FEATURE_NAMES = tuple(
    feature for channel in FLEX_CHANNELS for feature in (f"{channel}_median", f"{channel}_std")
)


class FeatureError(ValueError):
    """Raised when a recording cannot produce a trustworthy feature vector."""


@dataclass(frozen=True, slots=True)
class RecordingFeatures:
    recording_id: str
    session_id: str
    label: str
    calibration_id: str
    sample_count: int
    values: tuple[float, float, float, float, float, float, float, float, float, float]
    feature_schema_version: int = FEATURE_SCHEMA_VERSION


def extract_recording_features(
    recording: Recording,
    profile: CalibrationProfile,
    *,
    trim_samples: int = 5,
    minimum_stable_samples: int = 20,
) -> RecordingFeatures:
    if recording.calibration_id != profile.calibration_id:
        raise FeatureError("Recording calibration_id does not match the selected profile")
    if isinstance(trim_samples, bool) or not isinstance(trim_samples, int) or trim_samples < 0:
        raise FeatureError("trim_samples must be a non-negative integer")
    if (
        isinstance(minimum_stable_samples, bool)
        or not isinstance(minimum_stable_samples, int)
        or minimum_stable_samples <= 0
    ):
        raise FeatureError("minimum_stable_samples must be a positive integer")
    if trim_samples * 2 >= len(recording.packets):
        raise FeatureError("trim_samples would remove the entire recording")

    stable_packets = (
        recording.packets if trim_samples == 0 else recording.packets[trim_samples:-trim_samples]
    )
    if len(stable_packets) < minimum_stable_samples:
        raise FeatureError(
            f"Recording has {len(stable_packets)} stable samples; "
            f"minimum is {minimum_stable_samples}"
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

    return RecordingFeatures(
        recording_id=recording.recording_id,
        session_id=recording.session_id,
        label=recording.label,
        calibration_id=recording.calibration_id,
        sample_count=len(stable_packets),
        values=values,  # type: ignore[arg-type]
    )
