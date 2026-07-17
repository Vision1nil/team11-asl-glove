import asyncio

import pytest
from fastapi.testclient import TestClient

from asl_glove.hub import SensorHub, default_dashboard_state
from asl_glove.packet_feed import PacketFeed, PacketFeedClosed
from asl_glove.protocol import SensorPacket
from asl_glove.sources import DemoSensorSource
from asl_glove.web import create_app


class CloseFailingDemoSource(DemoSensorSource):
    def close(self) -> None:
        super().close()
        raise RuntimeError("demo close failed")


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


def test_create_app_stores_the_injected_packet_feed() -> None:
    feed = PacketFeed()

    app = create_app(packet_feed=feed)

    assert app.state.packet_feed is feed


@pytest.mark.anyio
async def test_create_app_owns_and_closes_one_default_feed_without_a_source() -> None:
    app = create_app()
    feed = app.state.packet_feed

    assert isinstance(feed, PacketFeed)
    async with app.router.lifespan_context(app):
        assert app.state.packet_feed is feed

    with pytest.raises(PacketFeedClosed):
        await feed.publish(SensorPacket(1, 1, 1, 1, (1, 2, 3, 4, 5)), 1.0)


@pytest.mark.anyio
async def test_demo_lifespan_publishes_packets_to_the_shared_feed() -> None:
    source = DemoSensorSource(boot_id=74)
    feed = PacketFeed()
    app = create_app(source=source, packet_feed=feed)

    async with app.router.lifespan_context(app):
        envelope = await asyncio.wait_for(
            feed.wait_next(after_cursor=0, not_before=0.0),
            timeout=0.5,
        )

    assert app.state.packet_feed is feed
    assert envelope.packet.boot_id == 74


@pytest.mark.anyio
async def test_lifespan_does_not_leak_source_close_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = CloseFailingDemoSource(boot_id=75)
    feed = PacketFeed()
    app = create_app(source=source, packet_feed=feed)

    with caplog.at_level("ERROR", logger="asl_glove.hub"):
        async with app.router.lifespan_context(app):
            envelope = await asyncio.wait_for(
                feed.wait_next(after_cursor=0, not_before=0.0),
                timeout=0.5,
            )

    assert envelope.packet.boot_id == 75
    with pytest.raises(PacketFeedClosed):
        await feed.mark()
    assert "Failed to close sensor source" in caplog.text
    assert "demo close failed" in caplog.text
