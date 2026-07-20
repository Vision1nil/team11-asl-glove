from __future__ import annotations

from fastapi.testclient import TestClient

from asl_glove.web import create_app


def test_motion_page_remains_and_all_separate_mutation_endpoints_are_removed() -> None:
    app = create_app()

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
    assert session.status_code == 404
    assert capture.status_code == 404
    assert train.status_code == 404
    assert prediction.status_code == 404


def test_openapi_contains_only_the_primary_unified_workflow_routes() -> None:
    app = create_app()

    with TestClient(app) as client:
        paths = client.get("/openapi.json").json()["paths"]

    assert "/api/sessions" in paths
    assert "/api/captures/training" in paths
    assert "/api/model/train" in paths
    assert "/api/captures/prediction" in paths
    assert all(not path.startswith("/api/motion") for path in paths)
