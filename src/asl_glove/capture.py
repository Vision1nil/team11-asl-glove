"""Timed three-second gesture capture shared by training and prediction."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from asl_glove.hub import SensorHub
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES
from asl_glove.packet_feed import (
    PacketEnvelope,
    PacketFeed,
    PacketFeedClosed,
    PacketFeedOverrun,
)
from asl_glove.protocol import (
    MOTION_SCHEMA_VERSION,
    SCHEMA_VERSION,
    UINT32_MAX,
    SensorPacket,
    SensorPacketError,
    parse_sensor_packet,
)
from asl_glove.sources import (
    MotionCapturePreparer,
    SensorSourceError,
    is_strictly_forward_uint32,
)

COUNTDOWN_S = 0.5
CAPTURE_S = 3.0
SAMPLE_INTERVAL_S = 0.1
PACKET_GRACE_S = 0.25
MOTION_PREPARE_TIMEOUT_S = 1.5

ProgressPhase = Literal["countdown", "recording"]
ProgressCallback = Callable[["CaptureProgress"], Awaitable[None]]
Sleep = Callable[[float], Awaitable[None]]
WaitFor = Callable[..., Awaitable[PacketEnvelope]]


class CaptureError(RuntimeError):
    """An actionable capture failure with a stable API-facing code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class CaptureProgress:
    phase: ProgressPhase
    sample_count: int
    required_count: int
    remaining_ms: int


@dataclass(frozen=True, slots=True)
class CaptureSample:
    deadline_at: float
    received_at: float
    packet: SensorPacket


@dataclass(frozen=True, slots=True)
class CaptureWindow:
    started_at: float
    samples: tuple[CaptureSample, ...]

    @property
    def packets(self) -> tuple[SensorPacket, ...]:
        return tuple(sample.packet for sample in self.samples)


@dataclass(frozen=True, slots=True)
class _ReadySnapshot:
    packet: SensorPacket
    malformed_packets: int
    missing_packets: int
    duplicate_packets: int
    out_of_order_packets: int
    restarts: int


def validate_training_label(label: object) -> str:
    """Return an exact lean-prototype class label or raise an actionable error."""
    if not isinstance(label, str) or label not in ALLOWED_LABELS:
        raise ValueError("Training label must be exactly A, B, or C")
    return label


class CaptureController:
    """Select one complete 30-packet window against absolute host deadlines."""

    def __init__(
        self,
        feed: PacketFeed,
        hub: SensorHub,
        *,
        required_schema_version: int = SCHEMA_VERSION,
        motion_preparer: MotionCapturePreparer | None = None,
        capture_lock: asyncio.Lock | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
        wait_for: WaitFor = asyncio.wait_for,
    ) -> None:
        if isinstance(required_schema_version, bool) or required_schema_version not in (
            SCHEMA_VERSION,
            MOTION_SCHEMA_VERSION,
        ):
            raise ValueError("required_schema_version must be 1 or 2")
        self._feed = feed
        self._hub = hub
        self._required_schema_version = required_schema_version
        self._motion_preparer = motion_preparer
        self._capture_lock = capture_lock
        self._monotonic = monotonic
        self._sleep = sleep
        self._wait_for = wait_for

    async def capture_window(
        self,
        on_progress: ProgressCallback | None = None,
    ) -> CaptureWindow:
        if self._capture_lock is None:
            return await self._capture_window(on_progress)
        async with self._capture_lock:
            return await self._capture_window(on_progress)

    async def _capture_window(
        self,
        on_progress: ProgressCallback | None,
    ) -> CaptureWindow:
        ready_before_countdown = await self._ready_snapshot()
        await self._emit(
            on_progress,
            CaptureProgress("countdown", 0, REQUIRED_SAMPLES, int(COUNTDOWN_S * 1000)),
        )

        countdown_started_at = self._monotonic()
        countdown_end = countdown_started_at + COUNTDOWN_S
        expected_capture_id: int | None = None
        acknowledged_packet: SensorPacket | None = None
        preparation_task: asyncio.Task[int] | None = None
        if self._required_schema_version == MOTION_SCHEMA_VERSION:
            if self._motion_preparer is None:
                raise CaptureError(
                    "motion_prepare_failed",
                    "Motion capture preparation is unavailable; use the real serial source.",
                )
            preparation_task = asyncio.create_task(
                asyncio.to_thread(
                    self._motion_preparer.prepare_motion_capture,
                    MOTION_PREPARE_TIMEOUT_S,
                )
            )
        countdown_remaining = countdown_end - self._monotonic()
        if countdown_remaining > 0:
            await self._sleep(countdown_remaining)
        if preparation_task is not None:
            expected_capture_id, acknowledged_packet = await self._prepare_motion_capture(
                preparation_task,
                ready_before_countdown,
                not_before=countdown_started_at,
            )
        ready_after_countdown = await self._ready_snapshot()
        self._raise_if_transport_changed(ready_after_countdown, ready_before_countdown)

        try:
            cursor = await self._feed.mark()
        except PacketFeedClosed as exc:
            raise self._feed_closed_error() from exc

        await self._emit(
            on_progress,
            CaptureProgress("recording", 0, REQUIRED_SAMPLES, int(CAPTURE_S * 1000)),
        )
        baseline = await self._ready_snapshot()
        self._raise_if_transport_changed(baseline, ready_before_countdown)
        capture_start = self._monotonic()

        samples: list[CaptureSample] = []
        previous = acknowledged_packet or baseline.packet
        for index in range(1, REQUIRED_SAMPLES + 1):
            deadline = capture_start + index * SAMPLE_INTERVAL_S
            timeout_at = deadline + PACKET_GRACE_S
            while True:
                remaining = timeout_at - self._monotonic()
                if remaining <= 0:
                    ready = await self._ready_snapshot()
                    self._raise_if_transport_changed(ready, ready_before_countdown)
                    raise self._timeout_error()

                try:
                    envelope = await self._wait_for(
                        self._feed.wait_next(after_cursor=cursor, not_before=deadline),
                        timeout=remaining,
                    )
                except asyncio.CancelledError:
                    raise
                except PacketFeedClosed as exc:
                    raise self._feed_closed_error() from exc
                except PacketFeedOverrun as exc:
                    raise CaptureError(
                        "feed_overrun",
                        "Sensor packets were lost before capture could read them; try again.",
                    ) from exc
                except TimeoutError as exc:
                    ready = await self._ready_snapshot()
                    self._raise_if_transport_changed(ready, ready_before_countdown)
                    raise self._timeout_error() from exc

                ready = await self._ready_snapshot()
                self._raise_if_transport_changed(ready, ready_before_countdown)
                cursor = envelope.cursor
                current = envelope.packet

                if current.schema_version != self._required_schema_version:
                    raise self._schema_mismatch_error()
                current = self._validated_selected_packet(current)
                if current.boot_id != previous.boot_id:
                    raise CaptureError(
                        "esp32_restarted",
                        "The ESP32 restarted during capture; hold the gesture and start again.",
                    )
                if expected_capture_id is not None and current.capture_id != expected_capture_id:
                    raise CaptureError(
                        "capture_token_changed",
                        "The ESP32 capture token changed during capture; start again.",
                    )

                if not is_strictly_forward_uint32(
                    previous.sequence,
                    current.sequence,
                ):
                    raise CaptureError(
                        "sequence_backward",
                        "Sensor packet sequence did not move forward; "
                        "check the USB connection and try again.",
                    )
                if not is_strictly_forward_uint32(
                    previous.timestamp_ms,
                    current.timestamp_ms,
                ):
                    raise CaptureError(
                        "timestamp_backward",
                        "Sensor packet time did not move forward; check the ESP32 and try again.",
                    )

                samples.append(
                    CaptureSample(
                        deadline_at=deadline,
                        received_at=envelope.received_at,
                        packet=current,
                    )
                )
                previous = current
                await self._emit(
                    on_progress,
                    CaptureProgress(
                        "recording",
                        index,
                        REQUIRED_SAMPLES,
                        round((REQUIRED_SAMPLES - index) * SAMPLE_INTERVAL_S * 1000),
                    ),
                )
                break

        final_ready = await self._ready_snapshot()
        self._raise_if_transport_changed(final_ready, ready_before_countdown)
        return CaptureWindow(started_at=capture_start, samples=tuple(samples))

    async def _prepare_motion_capture(
        self,
        preparation_task: asyncio.Task[int],
        baseline: _ReadySnapshot,
        *,
        not_before: float,
    ) -> tuple[int, SensorPacket]:
        try:
            token = await preparation_task
        except asyncio.CancelledError:
            raise
        except SensorSourceError as exc:
            raise CaptureError(
                "motion_prepare_failed",
                "The ESP32 could not reset motion capture; check USB and try again.",
            ) from exc
        if isinstance(token, bool) or not isinstance(token, int) or not 1 <= token <= UINT32_MAX:
            raise CaptureError(
                "motion_prepare_failed",
                "The ESP32 returned an invalid motion capture token.",
            )

        cursor = 0
        timeout_at = self._monotonic() + PACKET_GRACE_S
        while True:
            remaining = timeout_at - self._monotonic()
            if remaining <= 0:
                raise CaptureError(
                    "motion_ack_timeout",
                    "The reset packet did not reach capture in time; try again.",
                )
            try:
                envelope = await self._wait_for(
                    self._feed.wait_next(after_cursor=cursor, not_before=not_before),
                    timeout=remaining,
                )
            except asyncio.CancelledError:
                raise
            except PacketFeedClosed as exc:
                raise self._feed_closed_error() from exc
            except PacketFeedOverrun as exc:
                raise CaptureError(
                    "feed_overrun",
                    "Sensor packets were lost before capture could read them; try again.",
                ) from exc
            except TimeoutError as exc:
                raise CaptureError(
                    "motion_ack_timeout",
                    "The reset packet did not reach capture in time; try again.",
                ) from exc

            cursor = envelope.cursor
            packet = envelope.packet
            if packet.boot_id != baseline.packet.boot_id:
                raise CaptureError(
                    "esp32_restarted",
                    "The ESP32 restarted while resetting motion capture; start again.",
                )
            if packet.schema_version != MOTION_SCHEMA_VERSION:
                raise self._schema_mismatch_error()
            if packet.capture_id == token:
                return token, packet

    async def _ready_snapshot(self) -> _ReadySnapshot:
        _, state = await self._hub.snapshot()
        source = state.get("source")
        if not isinstance(source, Mapping) or source.get("connected") is not True:
            raise CaptureError(
                "sensor_disconnected",
                "Connect the ESP32 over USB before starting a capture.",
            )
        if source.get("simulated") is not False:
            raise CaptureError(
                "sensor_simulated",
                "Use the real ESP32 USB sensor source before starting a capture.",
            )
        if source.get("stale") is not False:
            raise CaptureError(
                "sensor_stale",
                "Wait for fresh ESP32 sensor data, then try the capture again.",
            )

        current = state.get("packet")
        if not isinstance(current, Mapping):
            raise CaptureError(
                "sensor_missing_packet",
                "No current sensor packet is available; check the ESP32 and try again.",
            )
        try:
            flex = current["flex"]
            if not isinstance(flex, (list, tuple)) or len(flex) != 5:
                raise SensorPacketError("flex must contain exactly five ADC readings")
            packet_schema = current.get("schema_version", SCHEMA_VERSION)
            packet_payload = {
                "schema_version": packet_schema,
                "boot_id": current["boot_id"],
                "sequence": current["sequence"],
                "timestamp_ms": current["timestamp_ms"],
                "flex": list(flex),
            }
            if packet_schema == MOTION_SCHEMA_VERSION:
                packet_payload |= {
                    "message_type": "sample",
                    "capture_id": current["capture_id"],
                    "gyro_mdps": current["gyro_mdps"],
                    "angle_mdeg": current["angle_mdeg"],
                }
            packet = parse_sensor_packet(
                json.dumps(
                    packet_payload,
                    separators=(",", ":"),
                )
            )
        except (KeyError, TypeError, ValueError, SensorPacketError) as exc:
            raise CaptureError(
                "sensor_missing_packet",
                "The current sensor packet is invalid; check the ESP32 and try again.",
            ) from exc
        if packet.schema_version != self._required_schema_version:
            raise self._schema_mismatch_error()

        transport = state.get("transport")
        if not isinstance(transport, Mapping):
            raise self._transport_invalid_error()
        counters: dict[str, int] = {}
        for field in (
            "malformed_packets",
            "missing_packets",
            "duplicate_packets",
            "out_of_order_packets",
            "restarts",
        ):
            candidate = transport.get(field)
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 0:
                raise self._transport_invalid_error()
            counters[field] = candidate
        return _ReadySnapshot(
            packet=packet,
            malformed_packets=counters["malformed_packets"],
            missing_packets=counters["missing_packets"],
            duplicate_packets=counters["duplicate_packets"],
            out_of_order_packets=counters["out_of_order_packets"],
            restarts=counters["restarts"],
        )

    @staticmethod
    def _validated_selected_packet(packet: SensorPacket) -> SensorPacket:
        try:
            payload: dict[str, object] = {
                "schema_version": packet.schema_version,
                "boot_id": packet.boot_id,
                "sequence": packet.sequence,
                "timestamp_ms": packet.timestamp_ms,
                "flex": list(packet.flex),
            }
            if packet.schema_version == MOTION_SCHEMA_VERSION:
                payload |= {
                    "message_type": "sample",
                    "capture_id": packet.capture_id,
                    "gyro_mdps": list(packet.gyro_mdps or ()),
                    "angle_mdeg": list(packet.angle_mdeg or ()),
                }
            return parse_sensor_packet(json.dumps(payload, separators=(",", ":")))
        except (TypeError, ValueError, SensorPacketError) as exc:
            raise CaptureError(
                "sensor_packet_invalid",
                "A selected sensor packet was malformed; check the ESP32 and try again.",
            ) from exc

    def _schema_mismatch_error(self) -> CaptureError:
        return CaptureError(
            "sensor_schema_mismatch",
            f"Capture requires sensor schema {self._required_schema_version}; "
            "load the matching ESP32 firmware and try again.",
        )

    @staticmethod
    def _transport_invalid_error() -> CaptureError:
        return CaptureError(
            "sensor_transport_invalid",
            "Sensor transport counters are invalid; restart the R4 service and try again.",
        )

    @staticmethod
    def _raise_if_transport_changed(
        current: _ReadySnapshot,
        baseline: _ReadySnapshot,
    ) -> None:
        counter_errors = (
            (
                "missing_packets",
                "packet_loss",
                "Sensor packets were lost during capture; check USB and start again.",
            ),
            (
                "duplicate_packets",
                "duplicate_packet",
                "A duplicate sensor packet arrived during capture; start again.",
            ),
            (
                "out_of_order_packets",
                "sequence_backward",
                "Sensor packet order moved backward during capture; "
                "check the USB connection and start again.",
            ),
            (
                "malformed_packets",
                "malformed_packet",
                "A malformed sensor packet arrived during capture; "
                "check the ESP32 and start again.",
            ),
            (
                "restarts",
                "esp32_restarted",
                "The ESP32 restarted during capture; hold the gesture and start again.",
            ),
        )
        for field, code, message in counter_errors:
            current_value = getattr(current, field)
            baseline_value = getattr(baseline, field)
            if current_value < baseline_value:
                raise CaptureController._transport_invalid_error()
            if current_value > baseline_value:
                raise CaptureError(code, message)

    @staticmethod
    async def _emit(
        callback: ProgressCallback | None,
        progress: CaptureProgress,
    ) -> None:
        if callback is not None:
            await callback(progress)

    @staticmethod
    def _feed_closed_error() -> CaptureError:
        return CaptureError(
            "feed_closed",
            "The sensor source stopped during capture; reconnect it and try again.",
        )

    @staticmethod
    def _timeout_error() -> CaptureError:
        return CaptureError(
            "packet_timeout",
            "The ESP32 did not provide 30 packets in time; hold the gesture and try again.",
        )
