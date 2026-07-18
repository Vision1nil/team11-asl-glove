from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_dataset import MotionDatasetCatalog, scan_motion_dataset
from asl_glove.motion_recordings import MotionRecording, save_motion_recording
from asl_glove.protocol import SensorPacket


def motion_packets(
    *,
    boot_id: int = 305_419_896,
    capture_id: int = 41,
    sequence_start: int = 100,
    flex_offset: int = 0,
    motion_offset: int = 0,
    sample_count: int = MOTION_REQUIRED_SAMPLES,
) -> tuple[SensorPacket, ...]:
    return tuple(
        SensorPacket(
            schema_version=2,
            boot_id=boot_id,
            sequence=sequence_start + timestep,
            timestamp_ms=10_000 + timestep * 100,
            flex=tuple(base + flex_offset + timestep for base in (400, 800, 1200, 1600, 2000)),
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
    offsets = {
        "MILK": (0, 0),
        "NEUTRAL": (700, 700),
        "OTHER": (1400, 1400),
    }
    for label_index, label in enumerate(MOTION_LABELS):
        flex_offset, motion_offset = offsets[label]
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
    return scan_motion_dataset(root)
