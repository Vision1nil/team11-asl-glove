from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest
from motion_fixtures import (
    TEST_CALIBRATION,
    TEST_IMU_PROFILE_ID,
    motion_packets,
    motion_recording,
    save_motion_classes,
)

import asl_glove.workflows as workflows_module
from asl_glove.capture import CaptureProgress, CaptureSample, CaptureWindow
from asl_glove.dataset_registry import (
    DatasetRegistryError,
    activate_dataset,
    append_recording,
    create_dataset,
    list_datasets,
)
from asl_glove.hub import SensorHub
from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_dataset import scan_motion_dataset
from asl_glove.motion_recordings import save_motion_recording
from asl_glove.workflows import WorkflowCoordinator, WorkflowError


def window(offset: int = 0) -> CaptureWindow:
    samples = tuple(
        CaptureSample(
            deadline_at=index / 10,
            received_at=index / 10,
            packet=packet,
        )
        for index, packet in enumerate(
            motion_packets(
                flex_offset=offset,
                motion_offset=offset,
            ),
            start=1,
        )
    )
    return CaptureWindow(started_at=1.0, samples=samples)


class FakeCapture:
    def __init__(self, offset: int = 0) -> None:
        self.offset = offset

    async def capture_window(self, on_progress=None) -> CaptureWindow:  # type: ignore[no-untyped-def]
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


def coordinator_for(
    tmp_path: Path,
    *,
    capture: FakeCapture | None = None,
) -> WorkflowCoordinator:
    return WorkflowCoordinator(
        hub=SensorHub(),
        capture=capture or FakeCapture(),
        data_root=tmp_path / "recordings",
        dataset_root=tmp_path / "datasets",
        model_root=tmp_path / "models",
        profile=TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )


def seed_managed_dataset(tmp_path: Path) -> None:
    data_root = tmp_path / "recordings"
    dataset_root = tmp_path / "datasets"
    metadata = create_dataset(
        dataset_root,
        "Unified training set",
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    activate_dataset(
        dataset_root,
        metadata.dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    catalog = save_motion_classes(data_root)
    for item in catalog.recordings:
        append_recording(
            dataset_root,
            data_root,
            metadata.dataset_id,
            item.recording.recording_id,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )
    activate_dataset(
        dataset_root,
        metadata.dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )


@pytest.mark.anyio
async def test_training_capture_saves_one_schema_v2_recording_and_refreshes_dataset(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)
    await coordinator.initialize()
    session_id = await coordinator.create_session()

    operation_id = await coordinator.start_training_capture(session_id, "MILK")
    await coordinator.wait_until_idle()

    catalog = scan_motion_dataset(
        tmp_path / "recordings",
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    _, state = await coordinator.hub.snapshot()
    assert operation_id
    assert catalog.counts == {
        "A": 0,
        "B": 0,
        "C": 0,
        "MILK": 1,
        "NEUTRAL": 0,
        "OTHER": 0,
    }
    assert len(catalog.recordings[0].features.values) == 330
    assert state["dataset"]["counts"] == catalog.counts
    assert state["workflow"]["status"] == "success"
    assert state["workflow"]["operation_id"] == operation_id
    assert state["collection"]["active"] is False


@pytest.mark.anyio
async def test_only_one_unified_operation_can_run_at_once(tmp_path: Path) -> None:
    capture = BlockingCapture()
    coordinator = coordinator_for(tmp_path, capture=capture)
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
async def test_concurrent_sessions_publish_the_current_session_last(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)
    await coordinator.initialize()
    original_patch = coordinator.hub.patch_sections
    second_patch_started = asyncio.Event()
    session_patch_count = 0

    async def delayed_patch(**sections: object) -> int:
        nonlocal session_patch_count
        collection = sections.get("collection")
        if isinstance(collection, dict) and collection.get("session_id") is not None:
            session_patch_count += 1
            if session_patch_count == 1:
                with suppress(TimeoutError):
                    await asyncio.wait_for(second_patch_started.wait(), timeout=0.05)
            else:
                second_patch_started.set()
        return await original_patch(**sections)  # type: ignore[arg-type]

    coordinator.hub.patch_sections = delayed_patch  # type: ignore[method-assign]
    first = asyncio.create_task(coordinator.create_session())
    await asyncio.sleep(0)
    second = asyncio.create_task(coordinator.create_session())

    first_id, second_id = await asyncio.gather(first, second)
    _, state = await coordinator.hub.snapshot()

    assert first_id != second_id
    assert state["collection"]["session_id"] == second_id
    assert coordinator._session_id == second_id


@pytest.mark.anyio
async def test_training_capture_revalidates_session_inside_start_transition(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)
    await coordinator.initialize()
    first_session = await coordinator.create_session()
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
    second_session = await coordinator.create_session()
    allow_start.set()

    with pytest.raises(WorkflowError) as caught:
        await stale_capture

    assert second_session != first_session
    assert caught.value.code == "session_mismatch"


@pytest.mark.anyio
async def test_training_then_prediction_runs_the_complete_six_class_path(
    tmp_path: Path,
) -> None:
    seed_managed_dataset(tmp_path)
    coordinator = coordinator_for(tmp_path, capture=FakeCapture(offset=10))
    await coordinator.initialize()

    await coordinator.start_model_training()
    await coordinator.wait_until_idle()

    assert (tmp_path / "models" / "current.json").is_file()
    assert coordinator.model_payload()["status"] == "ready"

    await coordinator.start_prediction()
    await coordinator.wait_until_idle()

    _, state = await coordinator.hub.snapshot()
    assert state["prediction"]["confirmed"] in {*MOTION_LABELS, "UNCERTAIN"}
    assert state["prediction"]["score"] is not None
    assert set(state["prediction"]["probabilities"]) == set(MOTION_LABELS)
    assert state["workflow"]["status"] == "success"


@pytest.mark.anyio
async def test_model_training_requires_five_clean_recordings_for_all_six_classes(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)
    await coordinator.initialize()

    with pytest.raises(WorkflowError) as insufficient:
        await coordinator.start_model_training()

    assert insufficient.value.code == "insufficient_recordings"
    assert all(label in str(insufficient.value) for label in MOTION_LABELS)


@pytest.mark.anyio
async def test_empty_runtime_bootstraps_one_identity_bound_unified_dataset(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)

    await coordinator.initialize()

    datasets = coordinator.datasets_payload()
    assert len(datasets["datasets"]) == 1
    assert datasets["datasets"][0]["display_name"] == "Unified flex + gyro"
    assert datasets["datasets"][0]["counts"] == {label: 0 for label in MOTION_LABELS}
    _, state = await coordinator.hub.snapshot()
    assert state["workflow"]["available"] is True
    assert state["calibration"]["calibration_id"] == TEST_CALIBRATION.calibration_id
    assert state["calibration"]["imu_profile_id"] == TEST_IMU_PROFILE_ID


@pytest.mark.anyio
async def test_restart_recovers_one_interrupted_empty_unified_bootstrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = coordinator_for(tmp_path)
    real_activate = workflows_module.activate_dataset

    def interrupt_activation(*args: object, **kwargs: object) -> None:
        raise DatasetRegistryError(
            "simulated_activation_failure",
            "simulated interruption after dataset creation",
        )

    monkeypatch.setattr(workflows_module, "activate_dataset", interrupt_activation)
    with pytest.raises(WorkflowError) as interrupted:
        await coordinator.initialize()
    registry = list_datasets(
        tmp_path / "datasets",
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    assert interrupted.value.code == "simulated_activation_failure"
    assert len(registry.datasets) == 1
    candidate = registry.datasets[0]
    assert candidate.metadata.display_name == "Unified flex + gyro"
    assert candidate.revision.recording_ids == ()
    assert not (tmp_path / "datasets" / "active.json").exists()

    monkeypatch.setattr(workflows_module, "activate_dataset", real_activate)
    restarted = coordinator_for(tmp_path)
    await restarted.initialize()

    datasets = restarted.datasets_payload()
    assert datasets["active_dataset_id"] == candidate.metadata.dataset_id
    assert len(datasets["datasets"]) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "unsafe_state",
    ["ambiguous", "nonempty", "issues", "wrong_name", "unmanaged"],
)
async def test_unsafe_unified_storage_refuses_automatic_bootstrap_with_stable_error(
    tmp_path: Path,
    unsafe_state: str,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    if unsafe_state == "ambiguous":
        for _ in range(2):
            create_dataset(
                dataset_root,
                "Unified flex + gyro",
                TEST_CALIBRATION,
                imu_profile_id=TEST_IMU_PROFILE_ID,
            )
    elif unsafe_state == "nonempty":
        metadata = create_dataset(
            dataset_root,
            "Unified flex + gyro",
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )
        recording = motion_recording()
        save_motion_recording(recording, data_root)
        append_recording(
            dataset_root,
            data_root,
            metadata.dataset_id,
            recording.recording_id,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )
    elif unsafe_state == "issues":
        create_dataset(
            dataset_root,
            "Unified flex + gyro",
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )
        (dataset_root / "unexpected.txt").write_text("unsafe", encoding="utf-8")
    elif unsafe_state == "wrong_name":
        create_dataset(
            dataset_root,
            "Not the bootstrap dataset",
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )
    else:
        save_motion_recording(motion_recording(), data_root)
    coordinator = coordinator_for(tmp_path)

    with pytest.raises(WorkflowError) as unsafe:
        await coordinator.initialize()

    assert unsafe.value.code == "unified_storage_unsafe"
    assert str(unsafe.value) == (
        "Isolated unified storage is ambiguous, non-empty, or invalid; refusing automatic bootstrap"
    )
    assert not (dataset_root / "active.json").exists()


def _assert_collection_cleared(state: dict[str, object]) -> None:
    assert state["collection"] == {
        "active": False,
        "label": None,
        "session_id": None,
        "sample_count": 0,
    }


@pytest.mark.anyio
async def test_creating_dataset_atomically_clears_collection_session(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)
    await coordinator.initialize()
    await coordinator.create_session()
    before_version, _ = await coordinator.hub.snapshot()

    await coordinator.create_named_dataset("Second dataset")

    after_version, state = await coordinator.hub.snapshot()
    assert after_version == before_version + 1
    _assert_collection_cleared(state)


@pytest.mark.anyio
async def test_activating_dataset_atomically_clears_collection_session(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)
    await coordinator.initialize()
    first_id = coordinator.datasets_payload()["active_dataset_id"]
    await coordinator.create_named_dataset("Second dataset")
    await coordinator.create_session()
    before_version, _ = await coordinator.hub.snapshot()

    await coordinator.activate_named_dataset(first_id)

    after_version, state = await coordinator.hub.snapshot()
    assert after_version == before_version + 1
    _assert_collection_cleared(state)


@pytest.mark.anyio
async def test_deleting_dataset_atomically_clears_collection_session(
    tmp_path: Path,
) -> None:
    coordinator = coordinator_for(tmp_path)
    await coordinator.initialize()
    (tmp_path / "recordings").mkdir()
    active = coordinator.datasets_payload()["datasets"][0]
    await coordinator.create_session()
    before_version, _ = await coordinator.hub.snapshot()

    await coordinator.delete_named_dataset(
        active["dataset_id"],
        active["display_name"],
    )

    after_version, state = await coordinator.hub.snapshot()
    assert after_version == before_version + 1
    _assert_collection_cleared(state)
