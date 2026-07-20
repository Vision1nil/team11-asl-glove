from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from asl_glove.calibration import CalibrationProfile
from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_dataset import MotionDatasetCatalog, scan_motion_dataset
from asl_glove.motion_recordings import MotionRecording, save_motion_recording
from asl_glove.protocol import UINT32_MAX, SensorPacket

TEST_CALIBRATION = CalibrationProfile.from_references(
    straight=(300, 1000, 1100, 1800, 1900),
    bent=(1300, 0, 2100, 800, 2900),
)
TEST_IMU_PROFILE_ID = "lsm6dso-0x6a-500dps-2g"


def motion_packets(
    *,
    boot_id: int = 305_419_896,
    capture_id: int = 41,
    sequence_start: int = 100,
    timestamp_start: int = 10_000,
    flex_offset: int = 0,
    motion_offset: int = 0,
    sample_count: int = MOTION_REQUIRED_SAMPLES,
    include_accel: bool = True,
) -> tuple[SensorPacket, ...]:
    return tuple(
        SensorPacket(
            schema_version=2,
            boot_id=boot_id,
            sequence=(sequence_start + timestep) & UINT32_MAX,
            timestamp_ms=(timestamp_start + timestep * 100) & UINT32_MAX,
            flex=tuple(base + flex_offset + timestep for base in (400, 900, 1200, 1700, 2000)),
            capture_id=capture_id,
            gyro_mdps=(
                -1000 + motion_offset + timestep * 10,
                2000 + motion_offset + timestep * 10,
                -3000 + motion_offset + timestep * 10,
            ),
            angle_mdeg=(
                -10_000 + motion_offset * 2 + timestep * 100,
                20_000 + motion_offset * 2 + timestep * 100,
                -30_000 + motion_offset * 2 + timestep * 100,
            ),
            accel_mg=(100 + timestep, -200 + timestep, 1000 + timestep) if include_accel else None,
        )
        for timestep in range(sample_count)
    )


def motion_recording(
    recording_id: str = "milk-00",
    label: str = "MILK",
    *,
    index: int = 0,
    flex_offset: int = 0,
    motion_offset: int = 0,
    capture_id: int = 41,
) -> MotionRecording:
    return MotionRecording(
        recording_id=recording_id,
        session_id=f"session-{label.lower()}",
        label=label,
        calibration_id=TEST_CALIBRATION.calibration_id,
        imu_profile_id=TEST_IMU_PROFILE_ID,
        started_at=datetime(2026, 7, 18, 12, index, tzinfo=UTC),
        packets=motion_packets(
            capture_id=capture_id,
            sequence_start=100 + index * MOTION_REQUIRED_SAMPLES,
            flex_offset=flex_offset,
            motion_offset=motion_offset,
        ),
    )


def save_motion_classes(
    root: Path,
    counts: dict[str, int] | None = None,
) -> MotionDatasetCatalog:
    requested = counts or {label: 5 for label in MOTION_LABELS}
    for label_index, label in enumerate(MOTION_LABELS):
        flex_offset = label_index * 80
        motion_offset = label_index * 300
        for index in range(requested.get(label, 0)):
            save_motion_recording(
                motion_recording(
                    recording_id=f"{label.lower()}-{index:02d}",
                    label=label,
                    index=index,
                    flex_offset=flex_offset + index * 3,
                    motion_offset=motion_offset + index * 3,
                    capture_id=1000 + label_index * 100 + index,
                ),
                root,
            )
    return scan_motion_dataset(
        root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
