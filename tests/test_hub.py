import asyncio

import pytest

from asl_glove.hub import (
    SensorHub,
    default_dashboard_state,
    run_sensor_source,
    source_dashboard_state,
)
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


@pytest.mark.anyio
async def test_source_runner_pauses_after_an_empty_read(monkeypatch: pytest.MonkeyPatch) -> None:
    source = EmptySource()
    sleep_calls: list[float] = []

    async def cancel_after_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        raise asyncio.CancelledError

    monkeypatch.setattr("asl_glove.hub.asyncio.sleep", cancel_after_sleep)

    with pytest.raises(asyncio.CancelledError):
        await run_sensor_source(source, SensorHub())

    assert sleep_calls == [source.idle_interval_s]
    assert source.closed is True


@pytest.mark.anyio
async def test_source_runner_publishes_terminal_failure_state() -> None:
    source = ExplodingSource()
    hub = SensorHub()

    await run_sensor_source(source, hub)
    _, state = await hub.snapshot()

    assert state["source"]["connected"] is False
    assert state["source"]["stale"] is True
    assert state["source"]["last_error"] == "Sensor source stopped: serial worker exploded"
    assert source.closed is True
