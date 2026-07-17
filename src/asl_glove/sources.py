"""Real serial and explicitly selected demo sensor sources."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Protocol

import serial

from asl_glove.protocol import UINT32_MAX, SensorPacket, SensorPacketError, parse_sensor_packet
from asl_glove.settings import Settings

UINT32_MODULUS = UINT32_MAX + 1
FORWARD_DELTA_LIMIT = UINT32_MODULUS // 2


class SensorSourceError(RuntimeError):
    """Raised when a sensor source cannot be configured or has been closed."""


class SerialConnection(Protocol):
    def readline(self) -> bytes: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class StreamSnapshot:
    valid_packets: int
    malformed_packets: int
    missing_packets: int
    duplicate_packets: int
    out_of_order_packets: int
    restarts: int
    last_packet: SensorPacket | None
    last_received_at: float | None
    stale: bool


class SensorStreamTracker:
    """Track packet quality using host receive time and unsigned counter arithmetic."""

    def __init__(self, *, stale_after_s: float = 1.0) -> None:
        if stale_after_s <= 0:
            raise ValueError("stale_after_s must be positive")
        self.stale_after_s = stale_after_s
        self.valid_packets = 0
        self.malformed_packets = 0
        self.missing_packets = 0
        self.duplicate_packets = 0
        self.out_of_order_packets = 0
        self.restarts = 0
        self.last_packet: SensorPacket | None = None
        self.last_received_at: float | None = None

    def ingest(self, line: str | bytes, *, received_at: float) -> SensorPacket | None:
        try:
            packet = parse_sensor_packet(line)
        except SensorPacketError:
            self.malformed_packets += 1
            return None
        self.accept(packet, received_at=received_at)
        return packet

    def accept(self, packet: SensorPacket, *, received_at: float) -> None:
        self.valid_packets += 1
        previous = self.last_packet
        update_baseline = True

        if previous is not None:
            if packet.boot_id != previous.boot_id:
                self.restarts += 1
            else:
                delta = (packet.sequence - previous.sequence) & UINT32_MAX
                if delta == 0:
                    self.duplicate_packets += 1
                    update_baseline = False
                elif delta > FORWARD_DELTA_LIMIT:
                    self.out_of_order_packets += 1
                    update_baseline = False
                elif delta > 1:
                    self.missing_packets += delta - 1

        if update_baseline:
            self.last_packet = packet
        self.last_received_at = received_at

    def snapshot(self, *, now: float) -> StreamSnapshot:
        stale = self.last_received_at is None or now - self.last_received_at >= self.stale_after_s
        return StreamSnapshot(
            valid_packets=self.valid_packets,
            malformed_packets=self.malformed_packets,
            missing_packets=self.missing_packets,
            duplicate_packets=self.duplicate_packets,
            out_of_order_packets=self.out_of_order_packets,
            restarts=self.restarts,
            last_packet=self.last_packet,
            last_received_at=self.last_received_at,
            stale=stale,
        )


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    source_name: str
    is_simulated: bool
    connected: bool
    last_error: str | None
    reconnect_attempts: int
    stream: StreamSnapshot


class SerialSensorSource:
    """USB serial source with bounded reconnect backoff and no demo fallback."""

    source_name = "serial"
    is_simulated = False
    sample_interval_s = 0.0
    idle_interval_s = 0.05

    def __init__(
        self,
        *,
        port: str,
        baud: int = 115200,
        timeout_s: float = 0.2,
        stale_after_s: float = 1.0,
        retry_initial_s: float = 0.25,
        retry_max_s: float = 5.0,
        serial_factory: Callable[..., SerialConnection] = serial.Serial,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not port.strip():
            raise SensorSourceError("SERIAL_PORT must not be blank in serial mode")
        if retry_initial_s <= 0 or retry_max_s < retry_initial_s:
            raise SensorSourceError("Serial retry bounds are invalid")
        self.port = port
        self.baud = baud
        self.timeout_s = timeout_s
        self.serial_factory = serial_factory
        self.clock = clock
        self.tracker = SensorStreamTracker(stale_after_s=stale_after_s)
        self.retry_initial_s = retry_initial_s
        self.retry_max_s = retry_max_s
        self._retry_delay_s = retry_initial_s
        self._next_retry_at = 0.0
        self._serial: SerialConnection | None = None
        self._closed = False
        self._last_error: str | None = None
        self._reconnect_attempts = 0

    @property
    def connected(self) -> bool:
        return self._serial is not None

    def _disconnect_and_schedule(self, error: Exception) -> None:
        if self._serial is not None:
            with suppress(OSError, serial.SerialException):
                self._serial.close()
        self._serial = None
        self._last_error = str(error)
        self._next_retry_at = self.clock() + self._retry_delay_s
        self._retry_delay_s = min(self._retry_delay_s * 2, self.retry_max_s)

    def _connect_if_due(self) -> bool:
        if self._serial is not None:
            return True
        now = self.clock()
        if now < self._next_retry_at:
            return False

        self._reconnect_attempts += 1
        try:
            self._serial = self.serial_factory(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout_s,
            )
        except (OSError, serial.SerialException) as exc:
            self._disconnect_and_schedule(exc)
            return False

        self._last_error = None
        self._retry_delay_s = self.retry_initial_s
        return True

    def read_packet(self) -> SensorPacket | None:
        if self._closed:
            raise SensorSourceError("Sensor source is closed")
        if not self._connect_if_due():
            return None

        assert self._serial is not None
        try:
            line = self._serial.readline()
        except (OSError, serial.SerialException) as exc:
            self._disconnect_and_schedule(exc)
            return None
        if not line:
            return None
        return self.tracker.ingest(line, received_at=self.clock())

    def snapshot(self) -> SourceSnapshot:
        return SourceSnapshot(
            source_name=self.source_name,
            is_simulated=self.is_simulated,
            connected=self.connected,
            last_error=self._last_error,
            reconnect_attempts=self._reconnect_attempts,
            stream=self.tracker.snapshot(now=self.clock()),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._serial is not None:
            self._serial.close()
            self._serial = None


class DemoSensorSource:
    """Deterministic development source that must be selected explicitly."""

    source_name = "demo"
    is_simulated = True
    sample_interval_s = 0.02
    idle_interval_s = 0.05

    def __init__(
        self,
        *,
        boot_id: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0 <= boot_id <= UINT32_MAX:
            raise SensorSourceError(f"boot_id must be between 0 and {UINT32_MAX}")
        self.boot_id = boot_id
        self.clock = clock
        self.sequence = 0
        self.tracker = SensorStreamTracker()
        self._closed = False

    def read_packet(self) -> SensorPacket:
        if self._closed:
            raise SensorSourceError("Sensor source is closed")
        phase = self.sequence % 100
        flex = tuple(
            500 + channel * 350 + ((phase + channel * 11) % 50) * 20 for channel in range(5)
        )
        packet = SensorPacket(
            schema_version=1,
            boot_id=self.boot_id,
            sequence=self.sequence,
            timestamp_ms=(self.sequence * 20) & UINT32_MAX,
            flex=flex,  # type: ignore[arg-type]
        )
        self.tracker.accept(packet, received_at=self.clock())
        self.sequence = (self.sequence + 1) & UINT32_MAX
        return packet

    def snapshot(self) -> SourceSnapshot:
        return SourceSnapshot(
            source_name=self.source_name,
            is_simulated=self.is_simulated,
            connected=not self._closed,
            last_error=None,
            reconnect_attempts=0,
            stream=self.tracker.snapshot(now=self.clock()),
        )

    def close(self) -> None:
        self._closed = True


def create_sensor_source(
    settings: Settings,
    *,
    serial_factory: Callable[..., SerialConnection] = serial.Serial,
    clock: Callable[[], float] = time.monotonic,
) -> SerialSensorSource | DemoSensorSource:
    if settings.sensor_source == "demo":
        return DemoSensorSource(clock=clock)
    if not settings.serial_port:
        raise SensorSourceError("SERIAL_PORT is required when SENSOR_SOURCE=serial")
    return SerialSensorSource(
        port=settings.serial_port,
        baud=settings.serial_baud,
        serial_factory=serial_factory,
        clock=clock,
    )
