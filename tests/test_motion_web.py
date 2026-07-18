from __future__ import annotations

from fastapi.testclient import TestClient

from asl_glove.hub import SensorHub
from asl_glove.web import create_app


class FakeMotionWorkflow:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.hub = SensorHub()

    async def initialize(self) -> None:
        self.calls.append(("initialize",))

    async def shutdown(self) -> None:
        self.calls.append(("shutdown",))

    async def start_session(self) -> str:
        self.calls.append(("session",))
        return "motion-session-1"

    async def start_training_capture(self, session_id: object, label: object) -> str:
        self.calls.append(("capture", session_id, label))
        return "motion-op-capture"

    async def start_model_training(self) -> str:
        self.calls.append(("train",))
        return "motion-op-train"

    async def start_prediction(self) -> str:
        self.calls.append(("predict",))
        return "motion-op-predict"


def test_motion_page_and_endpoints_route_to_the_isolated_workflow() -> None:
    workflow = FakeMotionWorkflow()
    app = create_app(motion_workflow=workflow)  # type: ignore[arg-type]

    with TestClient(app) as client:
        page = client.get("/motion")
        session = client.post("/api/motion/sessions")
        capture = client.post(
            "/api/motion/captures/training",
            json={"session_id": "motion-session-1", "label": "MILK"},
        )
        train = client.post("/api/motion/model/train")
        prediction = client.post("/api/motion/captures/prediction")

    assert page.status_code == 200
    assert "Wrist motion" in page.text
    assert session.status_code == 201
    assert session.json() == {"session_id": "motion-session-1"}
    assert capture.status_code == 202
    assert capture.json() == {"operation_id": "motion-op-capture"}
    assert train.status_code == 202
    assert prediction.status_code == 202
    assert workflow.calls == [
        ("initialize",),
        ("session",),
        ("capture", "motion-session-1", "MILK"),
        ("train",),
        ("predict",),
        ("shutdown",),
    ]


def test_motion_endpoints_are_unavailable_without_explicit_configuration() -> None:
    app = create_app()

    with TestClient(app) as client:
        response = client.post("/api/motion/sessions")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "motion_not_configured"


def test_motion_workflow_hub_is_adopted_without_an_explicit_app_hub() -> None:
    workflow = FakeMotionWorkflow()

    app = create_app(motion_workflow=workflow)  # type: ignore[arg-type]

    assert app.state.hub is workflow.hub


def test_motion_training_request_rejects_unknown_or_extra_fields() -> None:
    app = create_app(motion_workflow=FakeMotionWorkflow())  # type: ignore[arg-type]

    with TestClient(app) as client:
        wrong_label = client.post(
            "/api/motion/captures/training",
            json={"session_id": "motion-session-1", "label": "A"},
        )
        extra = client.post(
            "/api/motion/captures/training",
            json={"session_id": "motion-session-1", "label": "MILK", "demo": True},
        )

    assert wrong_label.status_code == 422
    assert extra.status_code == 422
