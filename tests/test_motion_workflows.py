from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest
from motion_fixtures import motion_packets, save_motion_classes

from asl_glove.capture import CaptureProgress, CaptureSample, CaptureWindow
from asl_glove.hub import SensorHub
from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_dataset import scan_motion_dataset
from asl_glove.motion_workflows import MotionWorkflowCoordinator, MotionWorkflowError


class FakeMotionCapture:
    def __init__(self) -> None:
        self.calls = 0

    async def capture_window(  # type: ignore[no-untyped-def]
        self,
        on_progress=None,
    ) -> CaptureWindow:
        self.calls += 1
        if on_progress is not None:
            await on_progress(CaptureProgress("countdown", 0, MOTION_REQUIRED_SAMPLES, 500))
            await on_progress(CaptureProgress("recording", 0, MOTION_REQUIRED_SAMPLES, 3000))
            await on_progress(
                CaptureProgress(
                    "recording",
                    MOTION_REQUIRED_SAMPLES,
                    MOTION_REQUIRED_SAMPLES,
                    0,
                )
            )
        packets = motion_packets(
            capture_id=100 + self.calls,
            sequence_start=1000 + self.calls * MOTION_REQUIRED_SAMPLES,
            motion_offset=self.calls,
        )
        return CaptureWindow(
            started_at=10.0 + self.calls,
            samples=tuple(
                CaptureSample(
                    deadline_at=10.0 + index * 0.1,
                    received_at=10.0 + index * 0.1,
                    packet=packet,
                )
                for index, packet in enumerate(packets, start=1)
            ),
        )


@pytest.mark.anyio
async def test_motion_training_capture_saves_one_v2_recording_and_updates_state(
    tmp_path: Path,
) -> None:
    capture = FakeMotionCapture()
    hub = SensorHub()
    coordinator = MotionWorkflowCoordinator(
        hub=hub,
        capture=capture,
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()

    session_id = await coordinator.start_session()
    operation_id = await coordinator.start_training_capture(session_id, "MILK")
    await coordinator.wait_until_idle()

    catalog = scan_motion_dataset(tmp_path / "recordings")
    _, state = await hub.snapshot()
    assert operation_id.startswith("motion-op-")
    assert len(catalog.recordings) == 1
    assert catalog.counts == {"MILK": 1, "NEUTRAL": 0, "OTHER": 0}
    assert catalog.recordings[0].recording.session_id == session_id
    assert capture.calls == 1
    assert state["motion"]["dataset"]["counts"] == catalog.counts
    assert state["motion"]["workflow"] == {
        "status": "success",
        "operation": "training_capture",
        "operation_id": operation_id,
        "phase": "complete",
        "sample_count": MOTION_REQUIRED_SAMPLES,
        "required_count": MOTION_REQUIRED_SAMPLES,
        "remaining_ms": 0,
        "message": "Complete",
        "error_code": None,
    }


@pytest.mark.anyio
async def test_motion_workflow_validates_session_and_exact_labels(tmp_path: Path) -> None:
    coordinator = MotionWorkflowCoordinator(
        hub=SensorHub(),
        capture=FakeMotionCapture(),
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()
    session_id = await coordinator.start_session()

    with pytest.raises(MotionWorkflowError) as invalid_label:
        await coordinator.start_training_capture(session_id, "milk")
    with pytest.raises(MotionWorkflowError) as wrong_session:
        await coordinator.start_training_capture("wrong-session", "MILK")

    assert invalid_label.value.code == "invalid_motion_label"
    assert wrong_session.value.code == "motion_session_mismatch"
    assert MOTION_LABELS == ("MILK", "NEUTRAL", "OTHER")


@pytest.mark.anyio
async def test_concurrent_motion_sessions_publish_the_current_session_last(
    tmp_path: Path,
) -> None:
    hub = SensorHub()
    coordinator = MotionWorkflowCoordinator(
        hub=hub,
        capture=FakeMotionCapture(),
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()
    original_patch = coordinator._patch_motion
    second_patch_started = asyncio.Event()
    session_patch_count = 0

    async def delayed_patch(**values: object) -> None:
        nonlocal session_patch_count
        if "session_id" in values:
            session_patch_count += 1
            if session_patch_count == 1:
                with suppress(TimeoutError):
                    await asyncio.wait_for(second_patch_started.wait(), timeout=0.05)
            else:
                second_patch_started.set()
        await original_patch(**values)

    coordinator._patch_motion = delayed_patch  # type: ignore[method-assign]
    first = asyncio.create_task(coordinator.start_session())
    await asyncio.sleep(0)
    second = asyncio.create_task(coordinator.start_session())

    first_id, second_id = await asyncio.gather(first, second)
    _, state = await hub.snapshot()

    assert first_id != second_id
    assert state["motion"]["session_id"] == second_id
    assert coordinator._session_id == second_id


@pytest.mark.anyio
async def test_training_capture_revalidates_session_inside_the_start_transition(
    tmp_path: Path,
) -> None:
    coordinator = MotionWorkflowCoordinator(
        hub=SensorHub(),
        capture=FakeMotionCapture(),
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()
    first_session = await coordinator.start_session()
    original_start = coordinator._start
    start_entered = asyncio.Event()
    allow_start = asyncio.Event()

    async def delayed_start(*args: object, **kwargs: object) -> str:
        start_entered.set()
        await allow_start.wait()
        return await original_start(*args, **kwargs)  # type: ignore[arg-type]

    coordinator._start = delayed_start  # type: ignore[method-assign]
    stale_capture = asyncio.create_task(coordinator.start_training_capture(first_session, "MILK"))
    await start_entered.wait()
    second_session = await coordinator.start_session()
    allow_start.set()

    with pytest.raises(MotionWorkflowError) as caught:
        await stale_capture

    assert second_session != first_session
    assert caught.value.code == "motion_session_mismatch"


@pytest.mark.anyio
async def test_motion_training_then_prediction_uses_the_330_feature_model(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "recordings"
    save_motion_classes(data_root)
    capture = FakeMotionCapture()
    hub = SensorHub()
    coordinator = MotionWorkflowCoordinator(
        hub=hub,
        capture=capture,
        data_root=data_root,
        model_root=tmp_path / "models",
    )
    await coordinator.initialize()

    await coordinator.start_model_training()
    await coordinator.wait_until_idle()
    await coordinator.start_prediction()
    await coordinator.wait_until_idle()

    _, state = await hub.snapshot()
    assert state["motion"]["model"]["status"] == "ready"
    assert state["motion"]["prediction"]["label"] in {*MOTION_LABELS, "UNCERTAIN"}
    assert set(state["motion"]["prediction"]["probabilities"]) == set(MOTION_LABELS)
    assert capture.calls == 1
    assert (tmp_path / "models" / "current.json").is_file()
