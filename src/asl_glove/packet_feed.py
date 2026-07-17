"""Bounded packet fan-out for timed recording consumers."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import dataclass

from asl_glove.protocol import UINT32_MAX, SensorPacket

UINT32_MODULUS = UINT32_MAX + 1
FORWARD_DELTA_LIMIT = UINT32_MODULUS // 2


class PacketFeedClosed(RuntimeError):
    """Raised when a closed feed is read from or written to."""


class PacketFeedOverrun(RuntimeError):
    """Raised when an eligible packet may already have left the bounded buffer."""


@dataclass(frozen=True, slots=True)
class PacketEnvelope:
    cursor: int
    received_at: float
    packet: SensorPacket

    @property
    def key(self) -> tuple[int, int]:
        return self.packet.boot_id, self.packet.sequence


class PacketFeed:
    """Keep a bounded sequence of packets for independent cursor consumers."""

    def __init__(self, *, capacity: int = 256) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._condition = asyncio.Condition()
        self._buffer: deque[PacketEnvelope] = deque()
        self._buffer_keys: set[tuple[int, int]] = set()
        self._cursor = 0
        self._last_received_at: float | None = None
        self._last_accepted_packet: SensorPacket | None = None
        self._last_dropped: PacketEnvelope | None = None
        self._closed = False

    async def mark(self) -> int:
        """Return the cursor of the most recently published unique packet."""
        async with self._condition:
            if self._closed:
                raise PacketFeedClosed("packet feed is closed")
            return self._cursor

    async def publish(
        self,
        packet: SensorPacket,
        received_at: float,
    ) -> PacketEnvelope | None:
        """Publish forward progress, or reject retained duplicates and backward packets."""
        async with self._condition:
            if self._closed:
                raise PacketFeedClosed("packet feed is closed")

            timestamp = self._validated_time(received_at, field="received_at")
            if self._last_received_at is not None and timestamp < self._last_received_at:
                raise ValueError("received_at must be nondecreasing")
            self._last_received_at = timestamp

            key = (packet.boot_id, packet.sequence)
            if key in self._buffer_keys:
                return None
            previous = self._last_accepted_packet
            if previous is not None and packet.boot_id == previous.boot_id:
                delta = (packet.sequence - previous.sequence) & UINT32_MAX
                if delta == 0 or delta > FORWARD_DELTA_LIMIT:
                    return None

            self._cursor += 1
            envelope = PacketEnvelope(
                cursor=self._cursor,
                received_at=timestamp,
                packet=packet,
            )
            if len(self._buffer) == self._capacity:
                dropped = self._buffer.popleft()
                self._buffer_keys.remove(dropped.key)
                self._last_dropped = dropped
            self._buffer.append(envelope)
            self._buffer_keys.add(key)
            self._last_accepted_packet = packet
            self._condition.notify_all()
            return envelope

    async def wait_next(
        self,
        *,
        after_cursor: int,
        not_before: float,
    ) -> PacketEnvelope:
        """Wait for the earliest retained packet satisfying cursor and time bounds."""
        async with self._condition:
            if self._closed:
                raise PacketFeedClosed("packet feed is closed")
            deadline = self._validated_time(not_before, field="not_before")
            while True:
                if self._closed:
                    raise PacketFeedClosed("packet feed is closed")

                dropped = self._last_dropped
                if (
                    dropped is not None
                    and dropped.cursor > after_cursor
                    and dropped.received_at >= deadline
                ):
                    raise PacketFeedOverrun(
                        f"eligible packet at cursor {dropped.cursor} was dropped"
                    )

                for envelope in self._buffer:
                    if envelope.cursor > after_cursor and envelope.received_at >= deadline:
                        return envelope

                await self._condition.wait()

    async def close(self) -> None:
        """Idempotently close the feed and wake all blocked consumers."""
        async with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()

    @staticmethod
    def _validated_time(value: float, *, field: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{field} must be finite")
        try:
            timestamp = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be finite") from exc
        if not math.isfinite(timestamp):
            raise ValueError(f"{field} must be finite")
        return timestamp
