"""In-process dashboard state and sensor-source broadcast hub."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Protocol

from asl_glove.captions import default_caption_dashboard_state
from asl_glove.packet_feed import PacketFeed
from asl_glove.protocol import SensorPacket
from asl_glove.sources import SourceSnapshot

DashboardState = dict[str, Any]
LOGGER = logging.getLogger(__name__)
SOURCE_STATE_KEYS = ("source", "transport", "packet")
OPERATIONAL_STATE_KEYS = frozenset(
    (
        "calibration",
        "captions",
        "collection",
        "dataset",
        "model",
        "motion",
        "prediction",
        "workflow",
    )
)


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
        "dataset": {
            "counts": {"A": 0, "B": 0, "C": 0},
            "total": 0,
            "fingerprint": None,
            "issues": [],
            "minimum_per_class": 5,
            "ready_for_training": False,
        },
        "model": {
            "status": "missing",
            "code": "model_missing",
            "model_id": None,
            "stale": False,
            "model_type": None,
            "message": "No model loaded",
            "metrics": None,
        },
        "prediction": {
            "candidate": None,
            "score": None,
            "stable_count": 0,
            "required_count": 0,
            "confirmed": None,
            "probabilities": {"A": 0.0, "B": 0.0, "C": 0.0},
            "cooldown": False,
            "neutral_required": False,
        },
        "workflow": {
            "status": "idle",
            "operation": None,
            "operation_id": None,
            "phase": None,
            "sample_count": 0,
            "required_count": 30,
            "remaining_ms": 0,
            "message": "Ready",
            "error_code": None,
        },
        "motion": {
            "available": False,
            "session_id": None,
            "dataset": {
                "counts": {"MILK": 0, "NEUTRAL": 0, "OTHER": 0},
                "total": 0,
                "fingerprint": None,
                "issues": [],
                "minimum_per_class": 5,
                "ready_for_training": False,
            },
            "model": {
                "status": "missing",
                "code": "model_missing",
                "model_id": None,
                "message": "No wrist-motion model loaded",
                "metrics": None,
            },
            "prediction": {
                "label": None,
                "best_label": None,
                "confidence": None,
                "probabilities": {"MILK": 0.0, "NEUTRAL": 0.0, "OTHER": 0.0},
            },
            "workflow": {
                "status": "idle",
                "operation": None,
                "operation_id": None,
                "phase": None,
                "sample_count": 0,
                "required_count": 30,
                "remaining_ms": 0,
                "message": "Wrist motion is not configured",
                "error_code": None,
            },
        },
        "captions": default_caption_dashboard_state(),
    }


def _packet_state(packet: SensorPacket | None) -> dict[str, object] | None:
    if packet is None:
        return None
    state: dict[str, object] = {
        "boot_id": packet.boot_id,
        "sequence": packet.sequence,
        "timestamp_ms": packet.timestamp_ms,
        "flex": list(packet.flex),
    }
    if packet.schema_version == 2:
        state |= {
            "schema_version": packet.schema_version,
            "capture_id": packet.capture_id,
            "gyro_mdps": list(packet.gyro_mdps or ()),
            "angle_mdeg": list(packet.angle_mdeg or ()),
        }
    return state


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


def _deep_merge(
    existing: Mapping[str, Any],
    patch: Mapping[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(dict(existing))
    for key, value in patch.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = deepcopy(value)
    return merged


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

    async def patch_sections(self, **sections: Mapping[str, Any]) -> int:
        """Merge selected operational sections in one atomic update."""
        for name, values in sections.items():
            if name not in OPERATIONAL_STATE_KEYS:
                raise ValueError(f"cannot patch section {name!r}")
            if not isinstance(values, Mapping):
                raise TypeError(f"section {name!r} patch must be a mapping")

        patches = {name: deepcopy(dict(values)) for name, values in sections.items()}
        async with self._condition:
            updated = deepcopy(self._state)
            for name, values in patches.items():
                if name == "motion":
                    updated[name] = _deep_merge(updated[name], values)
                else:
                    updated[name] = updated[name] | values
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


async def run_sensor_source(
    source: DashboardSensorSource,
    hub: SensorHub,
    packet_feed: PacketFeed,
) -> None:
    """Read a blocking source off-loop and broadcast its latest honest state."""
    try:
        while True:
            packet = await asyncio.to_thread(source.read_packet)
            snapshot = source.snapshot()
            await hub.publish_source(snapshot)
            if packet is not None:
                received_at = snapshot.stream.last_received_at
                if received_at is None:
                    raise RuntimeError("sensor packet is missing its host receive time")
                await packet_feed.publish(packet, received_at)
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
        try:
            try:
                source.close()
            except Exception:
                LOGGER.exception("Failed to close sensor source")
        finally:
            await packet_feed.close()
