"""Real serial and explicitly selected demo sensor sources."""

from __future__ import annotations

import math
import secrets
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from threading import Condition, Lock
from typing import Protocol

import serial

from asl_glove.protocol import (
    MOTION_SCHEMA_VERSION,
    UINT32_MAX,
    SensorPacket,
    SensorPacketError,
    parse_sensor_packet,
)
from asl_glove.settings import Settings

UINT32_MODULUS = UINT32_MAX + 1
FORWARD_DELTA_LIMIT = UINT32_MODULUS // 2


def is_strictly_forward_uint32(previous: int, current: int) -> bool:
    """Return whether current is strictly forward in modular uint32 order."""
    delta = (current - previous) & UINT32_MAX
    return 0 < delta < FORWARD_DELTA_LIMIT


def _random_motion_capture_token() -> int:
    return secrets.randbelow(UINT32_MAX) + 1


class SensorSourceError(RuntimeError):
    """Raised when a sensor source cannot be configured or has been closed."""


class SerialConnection(Protocol):
    def readline(self) -> bytes: ...

    def write(self, data: bytes) -> int: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class MotionCapturePreparer(Protocol):
    def prepare_motion_capture(self, timeout_s: float = 1.5) -> int: ...


@dataclass(slots=True)
class _PendingMotionCapture:
    token: int
    boot_id: int
    command: bytes
    write_started: bool = False
    written: bool = False
    acknowledged: bool = False
    error: SensorSourceError | None = None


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
                elif not is_strictly_forward_uint32(
                    previous.sequence,
                    packet.sequence,
                ):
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
        capture_token_factory: Callable[[], int] | None = None,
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
        self._capture_token_factory = capture_token_factory or _random_motion_capture_token
        self.tracker = SensorStreamTracker(stale_after_s=stale_after_s)
        self.retry_initial_s = retry_initial_s
        self.retry_max_s = retry_max_s
        self._retry_delay_s = retry_initial_s
        self._next_retry_at = 0.0
        self._serial: SerialConnection | None = None
        self._closed = False
        self._last_error: str | None = None
        self._reconnect_attempts = 0
        self._condition = Condition()
        self._reader_lock = Lock()
        self._pending_motion_capture: _PendingMotionCapture | None = None
        self._last_motion_token = 0

    @property
    def connected(self) -> bool:
        with self._condition:
            return self._serial is not None

    def _disconnect_and_schedule(self, error: Exception) -> None:
        with self._condition:
            connection = self._serial
            self._serial = None
            self._last_error = str(error)
            self._next_retry_at = self.clock() + self._retry_delay_s
            self._retry_delay_s = min(self._retry_delay_s * 2, self.retry_max_s)
            pending = self._pending_motion_capture
            if pending is not None and pending.error is None:
                pending.error = SensorSourceError(
                    f"Serial connection failed during motion preparation: {error}"
                )
            self._condition.notify_all()
        if connection is not None:
            with suppress(OSError, serial.SerialException):
                connection.close()

    def _connect_if_due(self) -> bool:
        with self._condition:
            if self._serial is not None:
                return True
            now = self.clock()
            if now < self._next_retry_at:
                return False
            self._reconnect_attempts += 1
        try:
            connection = self.serial_factory(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout_s,
            )
        except (OSError, serial.SerialException) as exc:
            self._disconnect_and_schedule(exc)
            return False

        with self._condition:
            if self._closed:
                with suppress(OSError, serial.SerialException):
                    connection.close()
                return False
            self._serial = connection
            self._last_error = None
            self._retry_delay_s = self.retry_initial_s
            self._condition.notify_all()
            return True

    def read_packet(self) -> SensorPacket | None:
        with self._reader_lock:
            with self._condition:
                if self._closed:
                    raise SensorSourceError("Sensor source is closed")
            if not self._connect_if_due():
                return None
            if self._write_pending_motion_command():
                return None

            with self._condition:
                connection = self._serial
            assert connection is not None
            try:
                line = connection.readline()
            except (OSError, serial.SerialException) as exc:
                self._disconnect_and_schedule(exc)
                return None
            if not line:
                return None

            with self._condition:
                packet = self.tracker.ingest(line, received_at=self.clock())
                if packet is not None:
                    pending = self._pending_motion_capture
                    if pending is not None and pending.written and pending.error is None:
                        if packet.boot_id != pending.boot_id:
                            pending.error = SensorSourceError(
                                "The ESP32 restarted during motion preparation"
                            )
                        elif (
                            packet.schema_version == MOTION_SCHEMA_VERSION
                            and packet.capture_id == pending.token
                        ):
                            pending.acknowledged = True
                    self._condition.notify_all()
                return packet

    def _write_pending_motion_command(self) -> bool:
        with self._condition:
            pending = self._pending_motion_capture
            connection = self._serial
            if pending is None or pending.write_started:
                return False
            if connection is None:
                pending.error = SensorSourceError(
                    "Motion capture requires an open serial connection"
                )
                self._condition.notify_all()
                return False
            pending.write_started = True

        try:
            written = connection.write(pending.command)
            if written != len(pending.command):
                raise SensorSourceError(
                    f"Motion capture command was only partially written "
                    f"({written} of {len(pending.command)} bytes)"
                )
            connection.flush()
        except (OSError, serial.SerialException, SensorSourceError) as exc:
            self._disconnect_and_schedule(exc)
            return True

        with self._condition:
            if self._pending_motion_capture is pending and pending.error is None:
                pending.written = True
            self._condition.notify_all()
        return True

    def prepare_motion_capture(self, timeout_s: float = 1.5) -> int:
        """Queue a capture command and wait for its same-boot v2 acknowledgment."""
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise SensorSourceError("Motion preparation timeout must be positive")
        timeout = float(timeout_s)
        if not math.isfinite(timeout) or timeout <= 0:
            raise SensorSourceError("Motion preparation timeout must be positive")
        deadline = time.monotonic() + timeout

        with self._condition:
            if self._closed:
                raise SensorSourceError("Sensor source is closed")
            if self._serial is None:
                raise SensorSourceError(
                    "Motion capture requires an open serial connection; connect first"
                )
            baseline = self.tracker.last_packet
            if baseline is None or baseline.schema_version != MOTION_SCHEMA_VERSION:
                raise SensorSourceError("Motion capture requires a current schema-v2 serial packet")
            if self._pending_motion_capture is not None:
                raise SensorSourceError("A motion capture preparation is already active")

            token = self._next_motion_capture_token(
                excluded_token=baseline.capture_id,
            )
            self._last_motion_token = token
            pending = _PendingMotionCapture(
                token=token,
                boot_id=baseline.boot_id,
                command=f"CAPTURE_START {token}\n".encode("ascii"),
            )
            self._pending_motion_capture = pending
            self._condition.notify_all()

            while True:
                if pending.acknowledged:
                    if self._pending_motion_capture is pending:
                        self._pending_motion_capture = None
                    return token
                if pending.error is not None:
                    if self._pending_motion_capture is pending:
                        self._pending_motion_capture = None
                    raise pending.error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._pending_motion_capture is pending:
                        self._pending_motion_capture = None
                    raise SensorSourceError("Motion capture acknowledgement timed out")
                self._condition.wait(timeout=remaining)

    def _next_motion_capture_token(
        self,
        *,
        excluded_token: int | None,
    ) -> int:
        for _ in range(8):
            token = self._capture_token_factory()
            if (
                isinstance(token, bool)
                or not isinstance(token, int)
                or not 1 <= token <= UINT32_MAX
            ):
                raise SensorSourceError("Motion capture token generator returned an invalid uint32")
            if token not in (self._last_motion_token, excluded_token):
                return token
        raise SensorSourceError("Motion capture token generator did not return a fresh token")

    def snapshot(self) -> SourceSnapshot:
        with self._condition:
            return SourceSnapshot(
                source_name=self.source_name,
                is_simulated=self.is_simulated,
                connected=self._serial is not None,
                last_error=self._last_error,
                reconnect_attempts=self._reconnect_attempts,
                stream=self.tracker.snapshot(now=self.clock()),
            )

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            connection = self._serial
            self._serial = None
            pending = self._pending_motion_capture
            if pending is not None and pending.error is None:
                pending.error = SensorSourceError("Sensor source closed during motion preparation")
            self._condition.notify_all()
        if connection is not None:
            connection.close()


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
