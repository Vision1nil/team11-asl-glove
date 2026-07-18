import asyncio
from typing import Any

import pytest

from asl_glove.hub import (
    SensorHub,
    default_dashboard_state,
    run_sensor_source,
    source_dashboard_state,
)
from asl_glove.packet_feed import PacketFeed, PacketFeedClosed
from asl_glove.protocol import SensorPacket
from asl_glove.sources import DemoSensorSource, SourceSnapshot, StreamSnapshot


def empty_snapshot() -> SourceSnapshot:
    return SourceSnapshot(
        source_name="serial",
        is_simulated=False,
        connected=False,
        last_error="device absent",
        reconnect_attempts=1,
        stream=StreamSnapshot(
            valid_packets=0,
            malformed_packets=0,
            missing_packets=0,
            duplicate_packets=0,
            out_of_order_packets=0,
            restarts=0,
            last_packet=None,
            last_received_at=None,
            stale=True,
        ),
    )


class EmptySource:
    source_name = "serial"
    is_simulated = False
    sample_interval_s = 0.0
    idle_interval_s = 0.05

    def __init__(self) -> None:
        self.closed = False

    def read_packet(self) -> None:
        return None

    def snapshot(self) -> SourceSnapshot:
        return empty_snapshot()

    def close(self) -> None:
        self.closed = True


class ExplodingSource(EmptySource):
    def read_packet(self) -> None:
        raise RuntimeError("serial worker exploded")


class PacketSource(EmptySource):
    sample_interval_s = 0.01

    def __init__(self, *, close_error: Exception | None = None) -> None:
        super().__init__()
        self.packet = SensorPacket(1, 44, 3, 60, (100, 200, 300, 400, 500))
        self.close_error = close_error
        self.snapshot_calls = 0

    def read_packet(self) -> SensorPacket:
        return self.packet

    def snapshot(self) -> SourceSnapshot:
        self.snapshot_calls += 1
        return SourceSnapshot(
            source_name="serial",
            is_simulated=False,
            connected=True,
            last_error=None,
            reconnect_attempts=0,
            stream=StreamSnapshot(
                valid_packets=1,
                malformed_packets=0,
                missing_packets=0,
                duplicate_packets=0,
                out_of_order_packets=0,
                restarts=0,
                last_packet=self.packet,
                last_received_at=12.3,
                stale=False,
            ),
        )

    def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class OrderedHub(SensorHub):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    async def publish_source(self, snapshot: SourceSnapshot) -> int:
        self.events.append("hub")
        return await super().publish_source(snapshot)


class OrderedFeed(PacketFeed):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events
        self.published: list[tuple[SensorPacket, float]] = []
        self.closed_for_test = False

    async def publish(self, packet: SensorPacket, received_at: float):  # type: ignore[no-untyped-def]
        self.events.append("feed")
        self.published.append((packet, received_at))
        return await super().publish(packet, received_at)

    async def close(self) -> None:
        self.closed_for_test = True
        await super().close()


def test_default_state_is_honestly_disconnected_and_unavailable() -> None:
    state = default_dashboard_state()

    assert state["schema_version"] == 1
    assert state["source"] == {
        "name": "serial",
        "simulated": False,
        "connected": False,
        "stale": True,
        "last_error": "No sensor source has started",
        "reconnect_attempts": 0,
    }
    assert state["packet"] is None
    assert state["calibration"]["status"] == "missing"
    assert state["model"]["status"] == "missing"
    assert state["prediction"]["confirmed"] is None
    assert state["captions"] == {
        "available": False,
        "enabled": False,
        "status": "not_listening",
        "message": "Not listening",
        "partial": "",
        "finalized": [],
        "last_error": None,
        "display_error": None,
    }


def test_source_snapshot_becomes_json_safe_dashboard_state() -> None:
    source = DemoSensorSource(boot_id=88)
    packet = source.read_packet()

    state = source_dashboard_state(source.snapshot())

    assert state["source"]["name"] == "demo"
    assert state["source"]["simulated"] is True
    assert state["source"]["connected"] is True
    assert state["packet"] == {
        "boot_id": 88,
        "sequence": 0,
        "timestamp_ms": 0,
        "flex": list(packet.flex),
    }
    assert state["transport"]["valid_packets"] == 1
    assert state["transport"]["missing_packets"] == 0


def test_v2_source_snapshot_preserves_motion_fields_as_json_arrays() -> None:
    packet = SensorPacket(
        schema_version=2,
        boot_id=88,
        sequence=4,
        timestamp_ms=80,
        flex=(100, 200, 300, 400, 500),
        capture_id=41,
        gyro_mdps=(-850, 125, 3100),
        angle_mdeg=(-25, 10, 84),
    )
    snapshot = SourceSnapshot(
        source_name="serial",
        is_simulated=False,
        connected=True,
        last_error=None,
        reconnect_attempts=1,
        stream=StreamSnapshot(
            valid_packets=1,
            malformed_packets=0,
            missing_packets=0,
            duplicate_packets=0,
            out_of_order_packets=0,
            restarts=0,
            last_packet=packet,
            last_received_at=12.3,
            stale=False,
        ),
    )

    state = source_dashboard_state(snapshot)

    assert state["schema_version"] == 1
    assert state["packet"] == {
        "schema_version": 2,
        "boot_id": 88,
        "sequence": 4,
        "timestamp_ms": 80,
        "capture_id": 41,
        "flex": [100, 200, 300, 400, 500],
        "gyro_mdps": [-850, 125, 3100],
        "angle_mdeg": [-25, 10, 84],
    }


@pytest.mark.anyio
async def test_hub_waits_for_and_returns_next_version() -> None:
    hub = SensorHub()
    version, initial = await hub.snapshot()
    updated = default_dashboard_state()
    updated["source"] = initial["source"] | {"last_error": "test update"}

    await hub.publish(updated)
    next_version, state = await hub.wait_for_update(version)

    assert next_version == version + 1
    assert state["source"]["last_error"] == "test update"


@pytest.mark.anyio
async def test_hub_snapshots_are_copied_not_shared() -> None:
    hub = SensorHub()
    _, first = await hub.snapshot()
    first["source"]["connected"] = True

    _, second = await hub.snapshot()

    assert second["source"]["connected"] is False


@pytest.mark.anyio
async def test_source_update_preserves_operational_subsystems_and_deduplicates() -> None:
    initial = default_dashboard_state()
    initial["calibration"] = {
        "status": "ready",
        "calibration_id": "cal-123",
        "message": "Calibrated",
    }
    initial["collection"] = initial["collection"] | {"active": True, "label": "A"}
    initial["model"] = initial["model"] | {"status": "ready", "model_type": "knn"}
    initial["prediction"] = initial["prediction"] | {"candidate": "A", "stable_count": 2}
    initial["captions"] = initial["captions"] | {
        "available": True,
        "enabled": True,
        "status": "listening",
        "message": "Listening",
        "partial": "hello",
        "finalized": ["already spoken"],
    }
    source = DemoSensorSource(boot_id=91)
    source.read_packet()
    hub = SensorHub(initial)

    first_version = await hub.publish_source(source.snapshot())
    duplicate_version = await hub.publish_source(source.snapshot())
    _, state = await hub.snapshot()

    assert duplicate_version == first_version
    assert state["calibration"]["calibration_id"] == "cal-123"
    assert state["collection"]["label"] == "A"
    assert state["model"]["model_type"] == "knn"
    assert state["prediction"]["candidate"] == "A"
    assert state["captions"] == initial["captions"]


@pytest.mark.anyio
async def test_patch_sections_shallow_merges_operational_state_in_one_version() -> None:
    hub = SensorHub()

    version = await hub.patch_sections(
        calibration={"status": "ready", "calibration_id": "cal-1"},
        collection={"active": True, "label": "A"},
        model={"status": "training"},
        prediction={"candidate": "A", "score": 0.8},
        captions={"available": True, "message": "Caption service ready"},
    )
    snapshot_version, state = await hub.snapshot()

    assert version == snapshot_version == 1
    assert state["calibration"] == {
        "status": "ready",
        "calibration_id": "cal-1",
        "message": "No calibration profile loaded",
    }
    assert state["collection"]["active"] is True
    assert state["collection"]["sample_count"] == 0
    assert state["model"]["status"] == "training"
    assert state["prediction"]["candidate"] == "A"
    assert state["captions"]["available"] is True
    assert state["captions"]["message"] == "Caption service ready"
    assert state["captions"]["finalized"] == []


@pytest.mark.anyio
async def test_caption_patch_is_deep_copied_json_safe_and_deduplicated() -> None:
    hub = SensorHub()
    finalized = ["first"]

    first_version = await hub.patch_sections(
        captions={
            "available": True,
            "enabled": True,
            "status": "listening",
            "message": "Listening",
            "finalized": finalized,
        }
    )
    finalized.append("mutated")
    _, state = await hub.snapshot()
    duplicate_version = await hub.patch_sections(
        captions={
            "available": True,
            "enabled": True,
            "status": "listening",
            "message": "Listening",
            "finalized": ["first"],
        }
    )

    assert state["captions"]["finalized"] == ["first"]
    assert isinstance(state["captions"]["finalized"], list)
    assert duplicate_version == first_version


@pytest.mark.anyio
async def test_patch_sections_preserves_custom_source_transport_and_packet_state() -> None:
    initial = default_dashboard_state()
    initial["source"] = {
        "name": "serial-custom",
        "simulated": False,
        "connected": True,
        "stale": False,
        "last_error": None,
        "reconnect_attempts": 9,
    }
    initial["transport"] = initial["transport"] | {
        "valid_packets": 123,
        "missing_packets": 4,
    }
    initial["packet"] = {
        "boot_id": 55,
        "sequence": 89,
        "timestamp_ms": 1_780,
        "flex": [111, 222, 333, 444, 555],
    }
    hub = SensorHub(initial)

    await hub.patch_sections(model={"status": "ready"})
    _, state = await hub.snapshot()

    assert state["source"] == initial["source"]
    assert state["transport"] == initial["transport"]
    assert state["packet"] == initial["packet"]


@pytest.mark.anyio
async def test_patch_sections_deep_copies_inputs_and_skips_identical_updates() -> None:
    hub = SensorHub()
    patch: dict[str, Any] = {"message": {"detail": ["safe"]}}
    first_version = await hub.patch_sections(model=patch)
    patch["message"]["detail"].append("mutated")

    _, state = await hub.snapshot()
    duplicate_version = await hub.patch_sections(model={"message": {"detail": ["safe"]}})

    assert state["model"]["message"] == {"detail": ["safe"]}
    assert duplicate_version == first_version


@pytest.mark.anyio
async def test_identical_patch_does_not_wake_waiters() -> None:
    hub = SensorHub()
    version, _ = await hub.snapshot()
    waiter = asyncio.create_task(hub.wait_for_update(version))
    await asyncio.sleep(0)

    returned_version = await hub.patch_sections(model={"status": "missing"})
    await asyncio.sleep(0)

    assert returned_version == version
    assert waiter.done() is False
    await hub.patch_sections(model={"status": "ready"})
    await waiter


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["source", "transport", "packet", "schema_version", "unknown"])
async def test_patch_sections_rejects_non_operational_sections(name: str) -> None:
    hub = SensorHub()

    with pytest.raises(ValueError, match="cannot patch section"):
        await hub.patch_sections(**{name: {}})


@pytest.mark.anyio
async def test_patch_sections_requires_mapping_values_and_is_atomic_on_error() -> None:
    hub = SensorHub()
    before = await hub.snapshot()

    with pytest.raises(TypeError, match="mapping"):
        await hub.patch_sections(model=None)  # type: ignore[arg-type]

    assert await hub.snapshot() == before


@pytest.mark.anyio
async def test_motion_patch_preserves_the_complete_nested_state_contract() -> None:
    hub = SensorHub()

    await hub.patch_sections(
        motion={
            "workflow": {
                "status": "running",
                "phase": "countdown",
            }
        }
    )

    _, state = await hub.snapshot()
    assert state["motion"]["workflow"] == {
        "status": "running",
        "operation": None,
        "operation_id": None,
        "phase": "countdown",
        "sample_count": 0,
        "required_count": 30,
        "remaining_ms": 0,
        "message": "Wrist motion is not configured",
        "error_code": None,
    }


@pytest.mark.anyio
async def test_source_runner_pauses_after_an_empty_read(monkeypatch: pytest.MonkeyPatch) -> None:
    source = EmptySource()
    feed = PacketFeed()
    sleep_calls: list[float] = []

    async def cancel_after_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        raise asyncio.CancelledError

    monkeypatch.setattr("asl_glove.hub.asyncio.sleep", cancel_after_sleep)

    with pytest.raises(asyncio.CancelledError):
        await run_sensor_source(source, SensorHub(), feed)

    assert sleep_calls == [source.idle_interval_s]
    assert source.closed is True
    with pytest.raises(PacketFeedClosed):
        await feed.publish(SensorPacket(1, 1, 1, 1, (1, 2, 3, 4, 5)), 1.0)


@pytest.mark.anyio
async def test_source_runner_uses_one_snapshot_and_publishes_hub_before_packet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    source = PacketSource()
    hub = OrderedHub(events)
    feed = OrderedFeed(events)

    async def cancel_after_sleep(_delay: float) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("asl_glove.hub.asyncio.sleep", cancel_after_sleep)

    with pytest.raises(asyncio.CancelledError):
        await run_sensor_source(source, hub, feed)

    assert source.snapshot_calls == 1
    assert events == ["hub", "feed"]
    assert feed.published == [(source.packet, 12.3)]
    assert feed.closed_for_test is True


@pytest.mark.anyio
async def test_source_runner_does_not_publish_a_packet_for_empty_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = EmptySource()
    feed = OrderedFeed([])

    async def cancel_after_sleep(_delay: float) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("asl_glove.hub.asyncio.sleep", cancel_after_sleep)

    with pytest.raises(asyncio.CancelledError):
        await run_sensor_source(source, SensorHub(), feed)

    assert feed.published == []


@pytest.mark.anyio
async def test_source_close_failure_cannot_prevent_feed_close(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = PacketSource(close_error=RuntimeError("close failed"))
    feed = OrderedFeed([])

    async def cancel_after_sleep(_delay: float) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("asl_glove.hub.asyncio.sleep", cancel_after_sleep)

    with (
        caplog.at_level("ERROR", logger="asl_glove.hub"),
        pytest.raises(asyncio.CancelledError),
    ):
        await run_sensor_source(source, SensorHub(), feed)

    assert source.closed is True
    assert feed.closed_for_test is True
    assert "Failed to close sensor source" in caplog.text
    assert "close failed" in caplog.text


@pytest.mark.anyio
async def test_source_runner_publishes_terminal_failure_state() -> None:
    source = ExplodingSource()
    hub = SensorHub()
    feed = OrderedFeed([])

    await run_sensor_source(source, hub, feed)
    _, state = await hub.snapshot()

    assert state["source"]["connected"] is False
    assert state["source"]["stale"] is True
    assert state["source"]["last_error"] == "Sensor source stopped: serial worker exploded"
    assert source.closed is True
    assert feed.closed_for_test is True
