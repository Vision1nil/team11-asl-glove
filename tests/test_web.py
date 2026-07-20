import asyncio

import pytest
from fastapi.testclient import TestClient

from asl_glove.captions import CaptionController
from asl_glove.hub import SensorHub, default_dashboard_state
from asl_glove.openai_transcription import (
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptionEvent,
    TranscriptionItemRegistered,
)
from asl_glove.packet_feed import PacketFeed, PacketFeedClosed
from asl_glove.protocol import SensorPacket
from asl_glove.sources import DemoSensorSource
from asl_glove.web import create_app


class CloseFailingDemoSource(DemoSensorSource):
    def close(self) -> None:
        super().close()
        raise RuntimeError("demo close failed")


class WebWorkflow:
    def __init__(self, hub: SensorHub) -> None:
        self.hub = hub
        self.calls: list[str] = []

    async def initialize(self) -> None:
        self.calls.append("initialize")

    async def shutdown(self) -> None:
        self.calls.append("shutdown")


class WebCaptionSession:
    def __init__(
        self,
        *,
        fail_start: bool = False,
        fail_stop: bool = False,
    ) -> None:
        self.fail_start = fail_start
        self.fail_stop = fail_stop
        self.start_calls = 0
        self.stop_calls = 0
        self.events: asyncio.Queue[TranscriptionEvent | Exception] = asyncio.Queue()

    async def start(self) -> None:
        self.start_calls += 1
        if self.fail_start:
            raise RuntimeError("Authorization: Bearer sk-never-expose")

    async def receive(self) -> TranscriptionEvent:
        event = await self.events.get()
        if isinstance(event, Exception):
            raise event
        return event

    async def stop(self) -> None:
        self.stop_calls += 1
        if self.fail_stop:
            raise RuntimeError("Authorization: Bearer sk-never-expose")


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


def test_static_caption_page_is_served_without_external_redirect() -> None:
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/captions", follow_redirects=False)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Speech captions" in response.text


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


def test_app_adopts_the_primary_workflow_hub_and_owns_its_lifecycle() -> None:
    workflow = WebWorkflow(SensorHub())
    app = create_app(workflow=workflow)  # type: ignore[arg-type]

    assert app.state.hub is workflow.hub
    assert app.state.workflow is workflow

    with TestClient(app):
        assert workflow.calls == ["initialize"]

    assert workflow.calls == ["initialize", "shutdown"]


def test_app_rejects_a_primary_workflow_connected_to_a_different_hub() -> None:
    workflow = WebWorkflow(SensorHub())

    with pytest.raises(ValueError, match="same SensorHub"):
        create_app(hub=SensorHub(), workflow=workflow)  # type: ignore[arg-type]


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


def test_caption_endpoint_is_strict_explicit_and_idempotent() -> None:
    hub = SensorHub()
    sessions: list[WebCaptionSession] = []

    def session_factory() -> WebCaptionSession:
        session = WebCaptionSession()
        sessions.append(session)
        return session

    controller = CaptionController(hub=hub, session_factory=session_factory)
    app = create_app(hub=hub, caption_controller=controller)

    with TestClient(app) as client:
        enabled = client.put("/api/captions/listening", json={"enabled": True})
        repeated = client.put("/api/captions/listening", json={"enabled": True})
        wrong_type = client.put("/api/captions/listening", json={"enabled": 1})
        extra = client.put(
            "/api/captions/listening",
            json={"enabled": False, "toggle": True},
        )
        disabled = client.put("/api/captions/listening", json={"enabled": False})

    assert enabled.status_code == 200
    assert enabled.json()["status"] == "listening"
    assert repeated.status_code == 200
    assert repeated.json() == enabled.json()
    assert len(sessions) == 1
    assert wrong_type.status_code == 422
    assert extra.status_code == 422
    assert disabled.status_code == 200
    assert disabled.json()["status"] == "not_listening"
    assert sessions[0].stop_calls == 1


def test_caption_endpoint_returns_safe_503_without_controller() -> None:
    app = create_app()

    with TestClient(app) as client:
        response = client.put("/api/captions/listening", json={"enabled": True})

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "captions_not_configured",
            "message": "Caption listening is not configured on this R4.",
        }
    }


def test_caption_endpoint_returns_safe_503_when_service_is_unavailable() -> None:
    controller = CaptionController(hub=SensorHub(), session_factory=None)
    app = create_app(hub=controller.hub, caption_controller=controller)

    with TestClient(app) as client:
        response = client.put("/api/captions/listening", json={"enabled": True})

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "code": "captions_unavailable",
        "message": "Caption listening is unavailable on this R4.",
    }


def test_app_adopts_caption_controller_hub_when_hub_is_omitted() -> None:
    hub = SensorHub()
    session = WebCaptionSession()
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    app = create_app(caption_controller=controller)

    assert app.state.hub is hub

    with TestClient(app) as client:
        enabled = client.put("/api/captions/listening", json={"enabled": True})
        status = client.get("/api/status")

    assert enabled.status_code == 200
    assert status.json()["captions"]["status"] == "listening"


def test_app_rejects_a_caption_controller_connected_to_a_different_hub() -> None:
    controller = CaptionController(hub=SensorHub(), session_factory=None)

    with pytest.raises(ValueError, match="same SensorHub"):
        create_app(hub=SensorHub(), caption_controller=controller)


def test_caption_start_failure_returns_safe_503() -> None:
    hub = SensorHub()
    session = WebCaptionSession(fail_start=True)
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    app = create_app(hub=hub, caption_controller=controller)

    with TestClient(app) as client:
        response = client.put("/api/captions/listening", json={"enabled": True})

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "code": "caption_start_failed",
        "message": "Unable to start caption listening.",
    }
    assert "sk-" not in response.text


def test_caption_stop_failure_returns_safe_503_and_never_claims_not_listening() -> None:
    hub = SensorHub()
    session = WebCaptionSession(fail_stop=True)
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    app = create_app(hub=hub, caption_controller=controller)

    with TestClient(app) as client:
        enabled = client.put("/api/captions/listening", json={"enabled": True})
        response = client.put("/api/captions/listening", json={"enabled": False})
        status = client.get("/api/status")

    assert enabled.status_code == 200
    assert response.status_code == 503
    assert response.json()["detail"] == {
        "code": "caption_stop_failed",
        "message": "Unable to stop caption listening.",
    }
    assert "sk-" not in response.text
    assert status.json()["captions"] == {
        "available": False,
        "enabled": False,
        "status": "error",
        "message": "Unable to stop caption listening.",
        "partial": "",
        "finalized": [],
        "last_error": "Unable to stop caption listening.",
        "display_error": None,
    }


def test_two_websocket_clients_receive_caption_transitions_and_text() -> None:
    hub = SensorHub()
    session = WebCaptionSession()
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    app = create_app(hub=hub, caption_controller=controller)

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws") as first,
        client.websocket_connect("/ws") as second,
    ):
        first.receive_json()
        second.receive_json()
        enabled = client.put("/api/captions/listening", json={"enabled": True})
        assert enabled.status_code == 200

        first_update = first.receive_json()
        second_update = second.receive_json()

        assert client.portal is not None
        client.portal.call(
            session.events.put,
            TranscriptionItemRegistered("item-a", 1),
        )
        client.portal.call(
            session.events.put,
            TranscriptDelta("item-a", "hello", 1),
        )
        client.portal.call(
            session.events.put,
            TranscriptCompleted("item-a", "hello world", 1),
        )
        first_text = first.receive_json()
        if first_text["captions"]["finalized"] != ["hello world"]:
            first_text = first.receive_json()
        second_text = second.receive_json()
        if second_text["captions"]["finalized"] != ["hello world"]:
            second_text = second.receive_json()

    assert first_update["captions"]["status"] == "listening"
    assert second_update["captions"]["status"] == "listening"
    assert first_text["captions"]["finalized"] == ["hello world"]
    assert second_text["captions"]["finalized"] == ["hello world"]


@pytest.mark.anyio
async def test_caption_controller_lifespan_shutdown_is_nested_with_existing_cleanup() -> None:
    order: list[str] = []
    hub = SensorHub()

    class OrderedWebSession(WebCaptionSession):
        async def stop(self) -> None:
            order.append("captions.stop")
            await super().stop()

    class OrderedFeed(PacketFeed):
        async def close(self) -> None:
            order.append("feed.close")
            await super().close()

    session = OrderedWebSession()
    feed = OrderedFeed()
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    app = create_app(
        hub=hub,
        packet_feed=feed,
        caption_controller=controller,
    )

    async with app.router.lifespan_context(app):
        await controller.set_listening(True)

    assert order == ["captions.stop", "feed.close"]
    assert app.state.caption_controller is controller


@pytest.mark.anyio
async def test_caption_startup_failure_still_runs_controller_and_feed_cleanup() -> None:
    order: list[str] = []
    hub = SensorHub()

    class StartupFailingController(CaptionController):
        async def startup(self):  # type: ignore[no-untyped-def]
            order.append("captions.startup")
            raise RuntimeError("startup failed")

        async def shutdown(self) -> None:
            order.append("captions.shutdown")

    class OrderedFeed(PacketFeed):
        async def close(self) -> None:
            order.append("feed.close")
            await super().close()

    controller = StartupFailingController(hub=hub, session_factory=None)
    feed = OrderedFeed()
    app = create_app(
        hub=hub,
        packet_feed=feed,
        caption_controller=controller,
    )

    with pytest.raises(RuntimeError, match="startup failed"):
        async with app.router.lifespan_context(app):
            raise AssertionError("lifespan must not yield after startup failure")

    assert order == [
        "captions.startup",
        "captions.shutdown",
        "feed.close",
    ]


@pytest.mark.anyio
async def test_workflow_initialize_failure_closes_preconstructed_resources_once() -> None:
    order: list[str] = []
    hub = SensorHub()

    class FailingWorkflow(WebWorkflow):
        async def initialize(self) -> None:
            order.append("workflow.initialize")
            raise RuntimeError("workflow startup failed")

        async def shutdown(self) -> None:
            order.append("workflow.shutdown")

    class OrderedDisplay:
        async def start(self) -> None:
            order.append("display.start")

        async def submit(self, view: object) -> bool:
            del view
            return True

        async def close(self) -> None:
            order.append("display.close")

    class OrderedFeed(PacketFeed):
        async def close(self) -> None:
            order.append("feed.close")
            await super().close()

    workflow = FailingWorkflow(hub)
    display = OrderedDisplay()
    controller = CaptionController(
        hub=hub,
        session_factory=None,
        display=display,
    )
    feed = OrderedFeed()
    app = create_app(
        hub=hub,
        workflow=workflow,  # type: ignore[arg-type]
        packet_feed=feed,
        caption_controller=controller,
    )

    with pytest.raises(RuntimeError, match="workflow startup failed"):
        async with app.router.lifespan_context(app):
            raise AssertionError("lifespan must not yield after workflow startup failure")

    assert order == [
        "workflow.initialize",
        "display.close",
        "workflow.shutdown",
        "feed.close",
    ]
    with pytest.raises(PacketFeedClosed):
        await feed.mark()
