from fastapi.testclient import TestClient

from asl_glove.hub import SensorHub, default_dashboard_state
from asl_glove.sources import DemoSensorSource
from asl_glove.web import create_app


def test_health_and_status_are_separate_from_sensor_connection() -> None:
    app = create_app()

    with TestClient(app) as client:
        health = client.get("/api/health")
        status = client.get("/api/status")

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "service": "team11-asl-glove",
        "sensor_connected": False,
    }
    assert status.status_code == 200
    assert status.json()["source"]["connected"] is False


def test_static_index_is_served_without_external_redirect() -> None:
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/", follow_redirects=False)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Team 11" in response.text


def test_websocket_sends_initial_snapshot_then_live_update() -> None:
    hub = SensorHub()
    app = create_app(hub=hub)

    with TestClient(app) as client, client.websocket_connect("/ws") as websocket:
        initial = websocket.receive_json()
        updated = default_dashboard_state()
        updated["source"] = updated["source"] | {
            "name": "demo",
            "simulated": True,
            "connected": True,
            "stale": False,
            "last_error": None,
        }
        assert client.portal is not None
        client.portal.call(hub.publish, updated)
        live = websocket.receive_json()

    assert initial["source"]["connected"] is False
    assert live["source"]["name"] == "demo"
    assert live["source"]["simulated"] is True


def test_demo_source_lifespan_streams_real_background_updates() -> None:
    app = create_app(source=DemoSensorSource(boot_id=73))

    with TestClient(app) as client, client.websocket_connect("/ws") as websocket:
        states = [websocket.receive_json() for _ in range(3)]

    live = next(state for state in states if state["packet"] is not None)
    assert live["source"]["name"] == "demo"
    assert live["source"]["connected"] is True
    assert live["packet"]["boot_id"] == 73
