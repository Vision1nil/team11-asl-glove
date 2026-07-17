from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from asl_glove.capture import CaptureProgress, CaptureSample, CaptureWindow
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


def workflow_app(tmp_path: Path):  # type: ignore[no-untyped-def]
    hub = SensorHub()
    coordinator = WorkflowCoordinator(
        hub=hub,
        capture=FakeCapture(),
        data_root=tmp_path / "recordings",
        model_root=tmp_path / "models",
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
