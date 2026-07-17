from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest
from legacy_runtime_fixtures import build_legacy_runtime, load_legacy_expectations

from asl_glove.capture import CaptureProgress, CaptureSample, CaptureWindow
from asl_glove.dataset import scan_dataset
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.hub import SensorHub
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, save_recording
from asl_glove.workflows import WorkflowCoordinator, WorkflowError


def packets(offset: int = 0) -> tuple[SensorPacket, ...]:
    return tuple(
        SensorPacket(
            schema_version=1,
            boot_id=11,
            sequence=index,
            timestamp_ms=index * 100,
            flex=tuple(250 + channel * 250 + offset + index for channel in range(5)),
        )
        for index in range(REQUIRED_SAMPLES)
    )


def window(offset: int = 0) -> CaptureWindow:
    samples = tuple(
        CaptureSample(
            deadline_at=index / 10,
            received_at=index / 10,
            packet=packet,
        )
        for index, packet in enumerate(packets(offset), start=1)
    )
    return CaptureWindow(started_at=1.0, samples=samples)


class FakeCapture:
    def __init__(self, offset: int = 0) -> None:
        self.offset = offset

    async def capture_window(self, on_progress=None) -> CaptureWindow:  # type: ignore[no-untyped-def]
        if on_progress is not None:
            await on_progress(CaptureProgress("countdown", 0, REQUIRED_SAMPLES, 500))
            await on_progress(CaptureProgress("recording", 0, REQUIRED_SAMPLES, 3000))
            await on_progress(CaptureProgress("recording", REQUIRED_SAMPLES, REQUIRED_SAMPLES, 0))
        return window(self.offset)


class BlockingCapture(FakeCapture):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def capture_window(self, on_progress=None) -> CaptureWindow:  # type: ignore[no-untyped-def]
        self.started.set()
        await self.release.wait()
        return await super().capture_window(on_progress)


def seed_dataset(root: Path) -> None:
    offsets = {"A": 0, "B": 900, "C": 1800}
    for label in ALLOWED_LABELS:
        for index in range(5):
            save_recording(
                Recording(
                    recording_id=f"{label.lower()}-{index:02d}",
                    session_id=f"session-{label.lower()}",
                    label=label,
                    calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
                    started_at=datetime(2026, 7, 16, 20, index, tzinfo=UTC),
                    packets=packets(offsets[label] + index * 5),
                ),
                root,
            )


@pytest.mark.anyio
async def test_training_capture_saves_one_recording_and_refreshes_dataset(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "recordings"
    coordinator = WorkflowCoordinator(
        hub=SensorHub(),
        capture=FakeCapture(),
        data_root=data_root,
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()
    session_id = await coordinator.create_session()

    operation_id = await coordinator.start_training_capture(session_id, "A")
    await coordinator.wait_until_idle()

    catalog = scan_dataset(data_root)
    _, state = await coordinator.hub.snapshot()
    assert operation_id
    assert catalog.counts == {"A": 1, "B": 0, "C": 0}
    assert state["dataset"]["counts"] == {"A": 1, "B": 0, "C": 0}
    assert state["workflow"]["status"] == "success"
    assert state["workflow"]["operation_id"] == operation_id
    assert state["collection"]["active"] is False


@pytest.mark.anyio
async def test_only_one_capture_or_model_operation_can_run_at_once(tmp_path: Path) -> None:
    capture = BlockingCapture()
    coordinator = WorkflowCoordinator(
        hub=SensorHub(),
        capture=capture,
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()
    session_id = await coordinator.create_session()
    await coordinator.start_training_capture(session_id, "A")
    await capture.started.wait()

    with pytest.raises(WorkflowError) as busy:
        await coordinator.start_prediction()

    assert busy.value.code == "workflow_busy"
    assert busy.value.active_operation_id is not None
    capture.release.set()
    await coordinator.wait_until_idle()


@pytest.mark.anyio
async def test_training_then_prediction_runs_the_complete_model_path(tmp_path: Path) -> None:
    data_root = tmp_path / "recordings"
    model_root = tmp_path / "models"
    seed_dataset(data_root)
    coordinator = WorkflowCoordinator(
        hub=SensorHub(),
        capture=FakeCapture(offset=10),
        data_root=data_root,
        model_root=model_root,
    )
    await coordinator.initialize()

    await coordinator.start_model_training()
    await coordinator.wait_until_idle()

    assert (model_root / "current.json").is_file()
    assert coordinator.model_payload()["status"] == "ready"

    await coordinator.start_prediction()
    await coordinator.wait_until_idle()

    _, state = await coordinator.hub.snapshot()
    assert state["prediction"]["confirmed"] in {*ALLOWED_LABELS, "UNCERTAIN"}
    assert state["prediction"]["score"] is not None
    assert set(state["prediction"]["probabilities"]) == set(ALLOWED_LABELS)
    assert state["workflow"]["status"] == "success"


@pytest.mark.anyio
async def test_model_training_requires_five_clean_recordings_per_class(
    tmp_path: Path,
) -> None:
    coordinator = WorkflowCoordinator(
        hub=SensorHub(),
        capture=FakeCapture(),
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()

    with pytest.raises(WorkflowError) as insufficient:
        await coordinator.start_model_training()

    assert insufficient.value.code == "insufficient_recordings"


@pytest.mark.anyio
async def test_legacy_runtime_preserves_ready_status_and_prediction_payload(
    tmp_path: Path,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy-runtime")
    expected = load_legacy_expectations()
    coordinator = WorkflowCoordinator(
        hub=SensorHub(),
        capture=FakeCapture(offset=expected["prediction"]["capture_offset"]),
        data_root=runtime.recording_root,
        model_root=runtime.model_root,
    )
    await coordinator.initialize()

    model_payload = coordinator.model_payload()
    assert [
        model_payload["status"],
        model_payload["code"],
        model_payload["model_id"],
        model_payload["stale"],
    ] == expected["model"]["ready_status"]

    await coordinator.start_prediction()
    await coordinator.wait_until_idle()

    _, state = await coordinator.hub.snapshot()
    assert state["prediction"]["confirmed"] == expected["prediction"]["label"]
    assert state["prediction"]["candidate"] == expected["prediction"]["best_label"]
    assert state["prediction"]["score"] == pytest.approx(
        expected["prediction"]["confidence"], rel=0, abs=1e-15
    )
    assert state["prediction"]["probabilities"] == pytest.approx(
        expected["prediction"]["probabilities"], rel=0, abs=1e-15
    )
    assert state["workflow"]["status"] == "success"
