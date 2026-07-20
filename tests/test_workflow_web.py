from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from motion_fixtures import (
    TEST_CALIBRATION,
    TEST_IMU_PROFILE_ID,
    motion_packets,
    save_motion_classes,
)

from asl_glove.capture import CaptureProgress, CaptureSample, CaptureWindow
from asl_glove.dataset_registry import (
    activate_dataset,
    append_recording,
    create_dataset,
)
from asl_glove.hub import SensorHub
from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.web import create_app
from asl_glove.workflows import WorkflowCoordinator


def capture_window() -> CaptureWindow:
    samples = tuple(
        CaptureSample(
            deadline_at=index / 10,
            received_at=index / 10,
            packet=packet,
        )
        for index, packet in enumerate(motion_packets(), start=1)
    )
    return CaptureWindow(started_at=1.0, samples=samples)


class FakeCapture:
    async def capture_window(self, on_progress=None) -> CaptureWindow:  # type: ignore[no-untyped-def]
        if on_progress is not None:
            await on_progress(CaptureProgress("countdown", 0, MOTION_REQUIRED_SAMPLES, 500))
            await on_progress(
                CaptureProgress(
                    "recording",
                    MOTION_REQUIRED_SAMPLES,
                    MOTION_REQUIRED_SAMPLES,
                    0,
                )
            )
        return capture_window()


def seed_managed_dataset(tmp_path: Path) -> None:
    data_root = tmp_path / "recordings"
    dataset_root = tmp_path / "datasets"
    metadata = create_dataset(
        dataset_root,
        "Unified HTTP training set",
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


def workflow_app(
    tmp_path: Path,
    *,
    seeded: bool = False,
):  # type: ignore[no-untyped-def]
    if seeded:
        seed_managed_dataset(tmp_path)
    hub = SensorHub()
    coordinator = WorkflowCoordinator(
        hub=hub,
        capture=FakeCapture(),
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
        dataset_root=tmp_path / "datasets",
        profile=TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    return create_app(hub=hub, workflow=coordinator), coordinator


def wait_for_workflow(client: TestClient, coordinator: WorkflowCoordinator) -> None:
    assert client.portal is not None
    client.portal.call(coordinator.wait_until_idle)


def train_seeded_model(
    client: TestClient,
    coordinator: WorkflowCoordinator,
) -> str:
    started = client.post(
        "/api/model/train",
        json={"display_name": "Unified baseline"},
    )
    assert started.status_code == 202
    wait_for_workflow(client, coordinator)
    catalog = client.get("/api/models")
    assert catalog.status_code == 200
    model_id = catalog.json()["active_model_id"]
    assert isinstance(model_id, str)
    return model_id


def test_workflow_endpoints_capture_any_unified_label_and_report_six_counts(
    tmp_path: Path,
) -> None:
    app, coordinator = workflow_app(tmp_path)

    with TestClient(app) as client:
        session = client.post("/api/sessions")
        session_id = session.json()["session_id"]
        capture = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "MILK"},
        )
        wait_for_workflow(client, coordinator)
        dataset = client.get("/api/dataset")
        model = client.get("/api/model")
        train = client.post("/api/model/train")
        predict = client.post("/api/captures/prediction")

    assert session.status_code == 201
    assert capture.status_code == 202
    assert capture.json()["operation_id"].startswith("op-")
    assert dataset.status_code == 200
    assert dataset.json()["counts"] == {
        "A": 0,
        "B": 0,
        "C": 0,
        "MILK": 1,
        "NEUTRAL": 0,
        "OTHER": 0,
    }
    assert dataset.json()["ready_for_training"] is False
    assert model.status_code == 200
    assert model.json()["status"] == "missing"
    assert train.status_code == 503
    assert train.json()["detail"]["code"] == "insufficient_recordings"
    assert predict.status_code == 503
    assert predict.json()["detail"]["code"] == "model_missing"


def test_training_request_is_strict_and_pages_remain_separate(tmp_path: Path) -> None:
    app, _ = workflow_app(tmp_path)

    with TestClient(app) as client:
        session_id = client.post("/api/sessions").json()["session_id"]
        lowercase = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "milk"},
        )
        extra = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "MILK", "extra": True},
        )
        train_page = client.get("/train")
        predict_page = client.get("/predict")
        motion_page = client.get("/motion")

    assert lowercase.status_code == 422
    assert extra.status_code == 422
    assert train_page.status_code == 200
    assert predict_page.status_code == 200
    assert motion_page.status_code == 200


def test_workflow_routes_are_explicitly_unavailable_without_configuration() -> None:
    app = create_app()

    with TestClient(app) as client:
        dataset = client.get("/api/dataset")
        session = client.post("/api/sessions")

    assert dataset.status_code == 503
    assert dataset.json()["detail"]["code"] == "workflow_not_configured"
    assert session.status_code == 503


def test_dataset_catalog_create_activate_and_capture_are_server_owned(
    tmp_path: Path,
) -> None:
    app, coordinator = workflow_app(tmp_path)

    with TestClient(app) as client:
        initial = client.get("/api/datasets")
        created = client.post("/api/datasets", json={"display_name": "Second glove run"})
        dataset_id = created.json()["dataset_id"]
        catalog = client.get("/api/datasets")
        session_id = client.post("/api/sessions").json()["session_id"]
        capture = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "OTHER"},
        )
        wait_for_workflow(client, coordinator)
        compact = client.get("/api/dataset")

    assert initial.status_code == 200
    assert initial.json()["datasets"][0]["display_name"] == "Unified flex + gyro"
    assert created.status_code == 201
    assert created.json()["active"] is True
    assert len(catalog.json()["datasets"]) == 2
    assert sum(item["active"] for item in catalog.json()["datasets"]) == 1
    assert capture.status_code == 202
    assert compact.json()["dataset_id"] == dataset_id
    assert compact.json()["counts"]["OTHER"] == 1
    assert set(compact.json()["counts"]) == set(MOTION_LABELS)


def test_dataset_activation_invalidates_old_collection_session(tmp_path: Path) -> None:
    app, _ = workflow_app(tmp_path)

    with TestClient(app) as client:
        first = client.get("/api/datasets").json()["datasets"][0]["dataset_id"]
        session_id = client.post("/api/sessions").json()["session_id"]
        second = client.post("/api/datasets", json={"display_name": "Fresh"}).json()["dataset_id"]
        restored = client.put("/api/datasets/active", json={"dataset_id": first})
        rejected = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "A"},
        )

    assert second != first
    assert restored.status_code == 200
    assert restored.json()["dataset_id"] == first
    assert rejected.status_code == 409
    assert rejected.json()["detail"]["code"] == "session_mismatch"


def test_dataset_requests_are_strict_and_missing_resources_are_404(
    tmp_path: Path,
) -> None:
    app, _ = workflow_app(tmp_path)

    with TestClient(app) as client:
        blank = client.post("/api/datasets", json={"display_name": "  "})
        extra = client.post(
            "/api/datasets",
            json={"display_name": "Valid", "unexpected": True},
        )
        missing_dataset = client.put(
            "/api/datasets/active",
            json={"dataset_id": "dataset-does-not-exist"},
        )
        missing_model = client.put(
            "/api/models/active",
            json={"model_id": "model-does-not-exist"},
        )

    assert blank.status_code == 422
    assert extra.status_code == 422
    assert missing_dataset.status_code == 404
    assert missing_model.status_code == 404


def test_saved_unified_model_predicts_after_dataset_switch(tmp_path: Path) -> None:
    app, coordinator = workflow_app(tmp_path, seeded=True)

    with TestClient(app) as client:
        model_id = train_seeded_model(client, coordinator)
        before = client.get("/api/models")
        fresh = client.post("/api/datasets", json={"display_name": "Fresh training"})
        status = client.get("/api/model")
        activate = client.put("/api/models/active", json={"model_id": model_id})
        prediction = client.post("/api/captures/prediction")
        wait_for_workflow(client, coordinator)
        final_status = client.get("/api/status")

    entry = before.json()["models"][0]
    assert entry["active"] is True
    assert entry["activation_allowed"] is True
    assert entry["counts"] == {label: 5 for label in MOTION_LABELS}
    assert fresh.status_code == 201
    assert status.json()["status"] == "ready"
    assert activate.status_code == 200
    assert prediction.status_code == 202
    assert final_status.json()["workflow"]["status"] == "success"
    assert set(final_status.json()["prediction"]["probabilities"]) == set(MOTION_LABELS)


def test_saved_model_rename_preserves_artifact_and_delete_is_confirmed(
    tmp_path: Path,
) -> None:
    app, coordinator = workflow_app(tmp_path, seeded=True)

    with TestClient(app) as client:
        model_id = train_seeded_model(client, coordinator)
        manifest_path = tmp_path / "models" / model_id / "manifest.json"
        model_path = tmp_path / "models" / model_id / "model.joblib"
        manifest_before = manifest_path.read_bytes()
        model_before = model_path.read_bytes()
        renamed = client.put(
            f"/api/models/{model_id}/name",
            json={"display_name": "Friday unified baseline"},
        )
        manifest_after_rename = manifest_path.read_bytes()
        model_after_rename = model_path.read_bytes()
        rejected = client.request(
            "DELETE",
            f"/api/models/{model_id}",
            json={"confirmation_model_id": "wrong"},
        )
        deleted = client.request(
            "DELETE",
            f"/api/models/{model_id}",
            json={"confirmation_model_id": model_id},
        )
        status = client.get("/api/model")

    assert renamed.status_code == 200
    assert manifest_after_rename == manifest_before
    assert model_after_rename == model_before
    assert manifest_path.exists() is False
    assert model_path.exists() is False
    assert rejected.status_code == 422
    assert deleted.status_code == 200
    assert status.json()["status"] == "missing"


def test_delete_active_dataset_cascades_to_unified_model_and_recordings(
    tmp_path: Path,
) -> None:
    app, coordinator = workflow_app(tmp_path, seeded=True)

    with TestClient(app) as client:
        model_id = train_seeded_model(client, coordinator)
        active = client.get("/api/datasets").json()["datasets"][0]
        rejected = client.request(
            "DELETE",
            f"/api/datasets/{active['dataset_id']}",
            json={"confirmation_display_name": "wrong"},
        )
        deleted = client.request(
            "DELETE",
            f"/api/datasets/{active['dataset_id']}",
            json={"confirmation_display_name": active["display_name"]},
        )
        datasets = client.get("/api/datasets").json()
        model = client.get("/api/model").json()

    assert rejected.status_code == 422
    assert deleted.status_code == 200
    assert deleted.json()["deleted_dataset_id"] == active["dataset_id"]
    assert deleted.json()["deleted_model_count"] == 1
    assert deleted.json()["replacement_dataset_id"] == datasets["active_dataset_id"]
    assert datasets["datasets"][0]["counts"] == {label: 0 for label in MOTION_LABELS}
    assert model["status"] == "missing"
    assert not (tmp_path / "models" / model_id).exists()
    assert not any((tmp_path / "recordings").iterdir())
