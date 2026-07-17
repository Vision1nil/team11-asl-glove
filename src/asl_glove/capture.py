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
    FORWARD_DELTA_LIMIT,
    PacketEnvelope,
    PacketFeed,
    PacketFeedClosed,
    PacketFeedOverrun,
)
from asl_glove.protocol import (
    SCHEMA_VERSION,
    UINT32_MAX,
    SensorPacket,
    SensorPacketError,
    parse_sensor_packet,
)

COUNTDOWN_S = 0.5
CAPTURE_S = 3.0
SAMPLE_INTERVAL_S = 0.1
PACKET_GRACE_S = 0.25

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
    out_of_order_packets: int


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
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
        wait_for: WaitFor = asyncio.wait_for,
    ) -> None:
        self._feed = feed
        self._hub = hub
        self._monotonic = monotonic
        self._sleep = sleep
        self._wait_for = wait_for

    async def capture_window(
        self,
        on_progress: ProgressCallback | None = None,
    ) -> CaptureWindow:
        await self._ready_snapshot()
        await self._emit(
            on_progress,
            CaptureProgress("countdown", 0, REQUIRED_SAMPLES, int(COUNTDOWN_S * 1000)),
        )

        countdown_end = self._monotonic() + COUNTDOWN_S
        await self._sleep(max(0.0, countdown_end - self._monotonic()))
        await self._ready_snapshot()

        try:
            cursor = await self._feed.mark()
        except PacketFeedClosed as exc:
            raise self._feed_closed_error() from exc

        await self._emit(
            on_progress,
            CaptureProgress("recording", 0, REQUIRED_SAMPLES, int(CAPTURE_S * 1000)),
        )
        baseline = await self._ready_snapshot()
        capture_start = self._monotonic()

        samples: list[CaptureSample] = []
        previous = baseline.packet
        for index in range(1, REQUIRED_SAMPLES + 1):
            deadline = capture_start + index * SAMPLE_INTERVAL_S
            timeout_at = deadline + PACKET_GRACE_S
            while True:
                remaining = timeout_at - self._monotonic()
                if remaining <= 0:
                    ready = await self._ready_snapshot()
                    self._raise_if_new_out_of_order(ready, baseline)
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
                    self._raise_if_new_out_of_order(ready, baseline)
                    raise self._timeout_error() from exc

                ready = await self._ready_snapshot()
                self._raise_if_new_out_of_order(ready, baseline)
                cursor = envelope.cursor
                current = envelope.packet

                if current.boot_id != previous.boot_id:
                    raise CaptureError(
                        "esp32_restarted",
                        "The ESP32 restarted during capture; hold the gesture and start again.",
                    )

                sequence_delta = (current.sequence - previous.sequence) & UINT32_MAX
                if sequence_delta == 0:
                    continue
                if sequence_delta > FORWARD_DELTA_LIMIT:
                    raise CaptureError(
                        "sequence_backward",
                        "Sensor packet order moved backward; "
                        "check the USB connection and try again.",
                    )
                sequence_rolled_over = current.sequence < previous.sequence
                timestamp_rolled_over = current.timestamp_ms < previous.timestamp_ms
                if sequence_rolled_over or timestamp_rolled_over:
                    raise CaptureError(
                        "counter_rollover",
                        "An ESP32 counter rolled over during capture; start the capture again.",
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

        return CaptureWindow(started_at=capture_start, samples=tuple(samples))

    async def _ready_snapshot(self) -> _ReadySnapshot:
        _, state = await self._hub.snapshot()
        source = state.get("source")
        if not isinstance(source, Mapping) or source.get("connected") is not True:
            raise CaptureError(
                "sensor_disconnected",
                "Connect the ESP32 over USB before starting a capture.",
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
            packet = parse_sensor_packet(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "boot_id": current["boot_id"],
                        "sequence": current["sequence"],
                        "timestamp_ms": current["timestamp_ms"],
                        "flex": list(flex),
                    },
                    separators=(",", ":"),
                )
            )
        except (KeyError, TypeError, SensorPacketError) as exc:
            raise CaptureError(
                "sensor_missing_packet",
                "The current sensor packet is invalid; check the ESP32 and try again.",
            ) from exc

        transport = state.get("transport")
        out_of_order_packets = 0
        if isinstance(transport, Mapping):
            candidate = transport.get("out_of_order_packets")
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 0:
                out_of_order_packets = candidate
        return _ReadySnapshot(
            packet=packet,
            out_of_order_packets=out_of_order_packets,
        )

    @staticmethod
    def _raise_if_new_out_of_order(
        current: _ReadySnapshot,
        baseline: _ReadySnapshot,
    ) -> None:
        if current.out_of_order_packets > baseline.out_of_order_packets:
            raise CaptureError(
                "sequence_backward",
                "Sensor packet order moved backward during capture; "
                "check the USB connection and start again.",
            )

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
