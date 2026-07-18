from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from legacy_runtime_fixtures import build_legacy_runtime

from asl_glove.capture import CaptureProgress, CaptureSample, CaptureWindow
from asl_glove.dataset_migration import migrate_legacy_runtime
from asl_glove.hub import SensorHub
from asl_glove.lean import REQUIRED_SAMPLES
from asl_glove.protocol import SensorPacket
from asl_glove.web import create_app
from asl_glove.workflows import WorkflowCoordinator


def capture_window() -> CaptureWindow:
    samples = tuple(
        CaptureSample(
            deadline_at=index / 10,
            received_at=index / 10,
            packet=SensorPacket(
                schema_version=1,
                boot_id=12,
                sequence=index,
                timestamp_ms=index * 100,
                flex=(300 + index, 600 + index, 900 + index, 1200 + index, 1500 + index),
            ),
        )
        for index in range(REQUIRED_SAMPLES)
    )
    return CaptureWindow(started_at=1.0, samples=samples)


class FakeCapture:
    async def capture_window(self, on_progress=None) -> CaptureWindow:  # type: ignore[no-untyped-def]
        if on_progress is not None:
            await on_progress(CaptureProgress("countdown", 0, 30, 500))
            await on_progress(CaptureProgress("recording", 30, 30, 0))
        return capture_window()


def workflow_app(tmp_path: Path, *, managed: bool = False):  # type: ignore[no-untyped-def]
    hub = SensorHub()
    coordinator = WorkflowCoordinator(
        hub=hub,
        capture=FakeCapture(),
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
        dataset_root=tmp_path / "datasets" if managed else None,
    )
    return create_app(hub=hub, workflow=coordinator), coordinator


def test_workflow_endpoints_create_session_capture_and_report_readiness(
    tmp_path: Path,
) -> None:
    app, coordinator = workflow_app(tmp_path)

    with TestClient(app) as client:
        session = client.post("/api/sessions")
        session_id = session.json()["session_id"]
        capture = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "A"},
        )
        assert client.portal is not None
        client.portal.call(coordinator.wait_until_idle)
        dataset = client.get("/api/dataset")
        model = client.get("/api/model")
        train = client.post("/api/model/train")
        predict = client.post("/api/captures/prediction")

    assert session.status_code == 201
    assert capture.status_code == 202
    assert capture.json()["operation_id"].startswith("op-")
    assert dataset.status_code == 200
    assert dataset.json()["counts"] == {"A": 1, "B": 0, "C": 0}
    assert dataset.json()["ready_for_training"] is False
    assert model.status_code == 200
    assert model.json()["status"] == "missing"
    assert train.status_code == 503
    assert train.json()["detail"]["code"] == "insufficient_recordings"
    assert predict.status_code == 503
    assert predict.json()["detail"]["code"] == "model_missing"


def test_training_request_is_strict_and_page_routes_are_separate(tmp_path: Path) -> None:
    app, _ = workflow_app(tmp_path)

    with TestClient(app) as client:
        session_id = client.post("/api/sessions").json()["session_id"]
        lowercase = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "a"},
        )
        extra = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "A", "extra": True},
        )
        train_page = client.get("/train")
        predict_page = client.get("/predict")

    assert lowercase.status_code == 422
    assert extra.status_code == 422
    assert train_page.status_code == 200
    assert "Training" in train_page.text
    assert predict_page.status_code == 200
    assert "Prediction" in predict_page.text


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
    app, coordinator = workflow_app(tmp_path, managed=True)

    with TestClient(app) as client:
        initial = client.get("/api/datasets")
        created = client.post("/api/datasets", json={"display_name": "Second glove run"})
        dataset_id = created.json()["dataset_id"]
        catalog = client.get("/api/datasets")
        session_id = client.post("/api/sessions").json()["session_id"]
        capture = client.post(
            "/api/captures/training",
            json={"session_id": session_id, "label": "A"},
        )
        assert client.portal is not None
        client.portal.call(coordinator.wait_until_idle)
        compact = client.get("/api/dataset")

    assert initial.status_code == 200
    assert len(initial.json()["datasets"]) == 1
    assert created.status_code == 201
    assert created.json()["active"] is True
    assert len(catalog.json()["datasets"]) == 2
    assert sum(item["active"] for item in catalog.json()["datasets"]) == 1
    assert capture.status_code == 202
    assert compact.json()["dataset_id"] == dataset_id
    assert compact.json()["counts"] == {"A": 1, "B": 0, "C": 0}


def test_dataset_activation_invalidates_old_collection_session(tmp_path: Path) -> None:
    app, _ = workflow_app(tmp_path, managed=True)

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


def test_dataset_requests_are_strict_and_missing_activation_is_404(
    tmp_path: Path,
) -> None:
    app, _ = workflow_app(tmp_path, managed=True)

    with TestClient(app) as client:
        blank = client.post("/api/datasets", json={"display_name": "  "})
        extra = client.post(
            "/api/datasets",
            json={"display_name": "Valid", "unexpected": True},
        )
        missing = client.put(
            "/api/datasets/active",
            json={"dataset_id": "dataset-does-not-exist"},
        )

    assert blank.status_code == 422
    assert extra.status_code == 422
    assert missing.status_code == 404


def test_saved_model_catalog_and_prediction_survive_dataset_switch(
    tmp_path: Path,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy")
    dataset_root = runtime.root / "datasets"
    migrate_legacy_runtime(
        data_root=runtime.recording_root,
        dataset_root=dataset_root,
        model_root=runtime.model_root,
        apply=True,
    )
    hub = SensorHub()
    coordinator = WorkflowCoordinator(
        hub=hub,
        capture=FakeCapture(),
        data_root=runtime.recording_root,
        model_root=runtime.model_root,
        dataset_root=dataset_root,
    )
    app = create_app(hub=hub, workflow=coordinator)

    with TestClient(app) as client:
        before = client.get("/api/models")
        model_id = before.json()["models"][0]["model_id"]
        fresh = client.post("/api/datasets", json={"display_name": "Fresh training"})
        status = client.get("/api/model")
        activate = client.put("/api/models/active", json={"model_id": model_id})
        prediction = client.post("/api/captures/prediction")
        assert client.portal is not None
        client.portal.call(coordinator.wait_until_idle)
        final_status = client.get("/api/status")

    assert before.status_code == 200
    assert before.json()["models"][0]["active"] is True
    assert before.json()["models"][0]["activation_allowed"] is True
    assert fresh.status_code == 201
    assert status.json()["status"] == "ready"
    assert activate.status_code == 200
    assert activate.json()["model_id"] == model_id
    assert prediction.status_code == 202
    assert final_status.json()["workflow"]["status"] == "success"


def test_missing_saved_model_activation_is_404(tmp_path: Path) -> None:
    app, _ = workflow_app(tmp_path, managed=True)

    with TestClient(app) as client:
        missing = client.put(
            "/api/models/active",
            json={"model_id": "model-does-not-exist"},
        )

    assert missing.status_code == 404


def test_saved_model_can_be_named_without_rewriting_artifact_bytes(
    tmp_path: Path,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy-model-name")
    dataset_root = runtime.root / "datasets"
    migrate_legacy_runtime(
        data_root=runtime.recording_root,
        dataset_root=dataset_root,
        model_root=runtime.model_root,
        apply=True,
    )
    hub = SensorHub()
    coordinator = WorkflowCoordinator(
        hub=hub,
        capture=FakeCapture(),
        data_root=runtime.recording_root,
        model_root=runtime.model_root,
        dataset_root=dataset_root,
    )
    app = create_app(hub=hub, workflow=coordinator)
    model_id = next(path.name for path in runtime.model_root.iterdir() if path.is_dir())
    manifest_path = runtime.model_root / model_id / "manifest.json"
    model_path = runtime.model_root / model_id / "model.joblib"
    manifest_before = manifest_path.read_bytes()
    model_before = model_path.read_bytes()

    with TestClient(app) as client:
        legacy = client.get("/api/models")
        renamed = client.put(
            f"/api/models/{model_id}/name",
            json={"display_name": "Friday baseline"},
        )
        after = client.get("/api/models")
        blank = client.put(
            f"/api/models/{model_id}/name",
            json={"display_name": "   "},
        )

    legacy_entry = next(item for item in legacy.json()["models"] if item["model_id"] == model_id)
    renamed_entry = next(item for item in after.json()["models"] if item["model_id"] == model_id)
    assert legacy_entry["display_name"] == model_id
    assert renamed.status_code == 200
    assert renamed.json() == {
        "model_id": model_id,
        "display_name": "Friday baseline",
    }
    assert renamed_entry["display_name"] == "Friday baseline"
    assert blank.status_code == 422
    assert manifest_path.read_bytes() == manifest_before
    assert model_path.read_bytes() == model_before


def test_delete_active_model_requires_exact_confirmation_and_clears_pointer(
    tmp_path: Path,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy-delete-model")
    dataset_root = runtime.root / "datasets"
    migrate_legacy_runtime(
        data_root=runtime.recording_root,
        dataset_root=dataset_root,
        model_root=runtime.model_root,
        apply=True,
    )
    hub = SensorHub()
    coordinator = WorkflowCoordinator(
        hub=hub,
        capture=FakeCapture(),
        data_root=runtime.recording_root,
        model_root=runtime.model_root,
        dataset_root=dataset_root,
    )
    app = create_app(hub=hub, workflow=coordinator)

    with TestClient(app) as client:
        model_id = client.get("/api/models").json()["active_model_id"]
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

    assert rejected.status_code == 422
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted_model_id": model_id}
    assert status.json()["status"] == "missing"
    assert not (runtime.model_root / model_id).exists()
    assert not (runtime.model_root / "current.json").exists()


def test_delete_active_dataset_cascades_and_activates_empty_replacement(
    tmp_path: Path,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy-delete-dataset")
    dataset_root = runtime.root / "datasets"
    migrate_legacy_runtime(
        data_root=runtime.recording_root,
        dataset_root=dataset_root,
        model_root=runtime.model_root,
        apply=True,
    )
    hub = SensorHub()
    coordinator = WorkflowCoordinator(
        hub=hub,
        capture=FakeCapture(),
        data_root=runtime.recording_root,
        model_root=runtime.model_root,
        dataset_root=dataset_root,
    )
    app = create_app(hub=hub, workflow=coordinator)

    with TestClient(app) as client:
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
    assert deleted.json()["replacement_dataset_id"] == datasets["active_dataset_id"]
    assert len(datasets["datasets"]) == 1
    assert datasets["datasets"][0]["total"] == 0
    assert model["status"] == "missing"
    assert not (dataset_root / active["dataset_id"]).exists()
    assert not any(runtime.recording_root.iterdir())
