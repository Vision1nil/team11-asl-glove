"""In-process dashboard state and sensor-source broadcast hub."""

from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from typing import Any, Protocol

from asl_glove.protocol import SensorPacket
from asl_glove.sources import SourceSnapshot

DashboardState = dict[str, Any]
LOGGER = logging.getLogger(__name__)
SOURCE_STATE_KEYS = ("source", "transport", "packet")


class DashboardSensorSource(Protocol):
    source_name: str
    is_simulated: bool
    sample_interval_s: float
    idle_interval_s: float

    def read_packet(self) -> SensorPacket | None: ...

    def snapshot(self) -> SourceSnapshot: ...

    def close(self) -> None: ...


def default_dashboard_state() -> DashboardState:
    return {
        "schema_version": 1,
        "source": {
            "name": "serial",
            "simulated": False,
            "connected": False,
            "stale": True,
            "last_error": "No sensor source has started",
            "reconnect_attempts": 0,
        },
        "transport": {
            "valid_packets": 0,
            "malformed_packets": 0,
            "missing_packets": 0,
            "duplicate_packets": 0,
            "out_of_order_packets": 0,
            "restarts": 0,
        },
        "packet": None,
        "calibration": {
            "status": "missing",
            "calibration_id": None,
            "message": "No calibration profile loaded",
        },
        "collection": {
            "active": False,
            "label": None,
            "session_id": None,
            "sample_count": 0,
        },
        "model": {
            "status": "missing",
            "model_type": None,
            "message": "No model loaded",
        },
        "prediction": {
            "candidate": None,
            "score": None,
            "stable_count": 0,
            "required_count": 0,
            "confirmed": None,
            "cooldown": False,
            "neutral_required": False,
        },
    }


def _packet_state(packet: SensorPacket | None) -> dict[str, object] | None:
    if packet is None:
        return None
    return {
        "boot_id": packet.boot_id,
        "sequence": packet.sequence,
        "timestamp_ms": packet.timestamp_ms,
        "flex": list(packet.flex),
    }


def source_dashboard_state(snapshot: SourceSnapshot) -> DashboardState:
    state = default_dashboard_state()
    stream = snapshot.stream
    state["source"] = {
        "name": snapshot.source_name,
        "simulated": snapshot.is_simulated,
        "connected": snapshot.connected,
        "stale": stream.stale,
        "last_error": snapshot.last_error,
        "reconnect_attempts": snapshot.reconnect_attempts,
    }
    state["transport"] = {
        "valid_packets": stream.valid_packets,
        "malformed_packets": stream.malformed_packets,
        "missing_packets": stream.missing_packets,
        "duplicate_packets": stream.duplicate_packets,
        "out_of_order_packets": stream.out_of_order_packets,
        "restarts": stream.restarts,
    }
    state["packet"] = _packet_state(stream.last_packet)
    return state


class SensorHub:
    """Versioned latest-value broadcaster for APIs and WebSocket clients."""

    def __init__(self, initial_state: DashboardState | None = None) -> None:
        self._condition = asyncio.Condition()
        self._version = 0
        self._state = deepcopy(initial_state or default_dashboard_state())

    async def publish(self, state: DashboardState) -> int:
        async with self._condition:
            self._state = deepcopy(state)
            self._version += 1
            self._condition.notify_all()
            return self._version

    async def publish_source(self, snapshot: SourceSnapshot) -> int:
        """Atomically update only source-owned fields and skip identical broadcasts."""
        source_state = source_dashboard_state(snapshot)
        async with self._condition:
            updated = deepcopy(self._state)
            for key in SOURCE_STATE_KEYS:
                updated[key] = deepcopy(source_state[key])
            if updated == self._state:
                return self._version
            self._state = updated
            self._version += 1
            self._condition.notify_all()
            return self._version

    async def publish_source_failure(
        self,
        *,
        source_name: str,
        is_simulated: bool,
        error: Exception,
    ) -> int:
        """Publish a terminal source failure without erasing the last packet or app state."""
        async with self._condition:
            updated = deepcopy(self._state)
            updated["source"] = updated["source"] | {
                "name": source_name,
                "simulated": is_simulated,
                "connected": False,
                "stale": True,
                "last_error": f"Sensor source stopped: {error}",
            }
            if updated == self._state:
                return self._version
            self._state = updated
            self._version += 1
            self._condition.notify_all()
            return self._version

    async def snapshot(self) -> tuple[int, DashboardState]:
        async with self._condition:
            return self._version, deepcopy(self._state)

    async def wait_for_update(self, after_version: int) -> tuple[int, DashboardState]:
        async with self._condition:
            await self._condition.wait_for(lambda: self._version > after_version)
            return self._version, deepcopy(self._state)


async def run_sensor_source(source: DashboardSensorSource, hub: SensorHub) -> None:
    """Read a blocking source off-loop and broadcast its latest honest state."""
    try:
        while True:
            packet = await asyncio.to_thread(source.read_packet)
            await hub.publish_source(source.snapshot())
            delay = source.sample_interval_s if packet is not None else source.idle_interval_s
            await asyncio.sleep(max(0.0, delay))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        LOGGER.exception("Sensor source worker stopped")
        await hub.publish_source_failure(
            source_name=source.source_name,
            is_simulated=source.is_simulated,
            error=exc,
        )
    finally:
        source.close()
