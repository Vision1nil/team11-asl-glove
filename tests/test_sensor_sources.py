import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event

import pytest
import serial

import asl_glove.sources as sources_module
from asl_glove.protocol import UINT32_MAX, SensorPacket
from asl_glove.settings import Settings
from asl_glove.sources import (
    DemoSensorSource,
    SensorSourceError,
    SensorStreamTracker,
    SerialSensorSource,
    create_sensor_source,
)


def wire_line(
    sequence: int,
    *,
    boot_id: int = 7,
    timestamp_ms: int | None = None,
    flex: tuple[int, int, int, int, int] = (100, 200, 300, 400, 500),
) -> bytes:
    timestamp = sequence * 20 if timestamp_ms is None else timestamp_ms
    return (
        f'{{"schema_version":1,"boot_id":{boot_id},"sequence":{sequence},'
        f'"timestamp_ms":{timestamp},"flex":{list(flex)}}}\n'
    ).encode()


def motion_wire_line(
    sequence: int,
    *,
    capture_id: int,
    boot_id: int = 7,
) -> bytes:
    return (
        f'{{"schema_version":2,"message_type":"sample","boot_id":{boot_id},'
        f'"sequence":{sequence},"timestamp_ms":{sequence * 20},'
        f'"capture_id":{capture_id},"flex":[100,200,300,400,500],'
        '"gyro_mdps":[-10,20,30],"angle_mdeg":[-40,50,60]}\n'
    ).encode()


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSerial:
    def __init__(self, lines: list[bytes] | None = None) -> None:
        self.lines = list(lines or [])
        self.closed = False
        self.read_error: Exception | None = None
        self.write_error: Exception | None = None
        self.write_result: int | None = None
        self.writes: list[bytes] = []
        self.flush_calls = 0
        self.on_write: Callable[[bytes], None] | None = None

    def readline(self) -> bytes:
        if self.read_error is not None:
            raise self.read_error
        return self.lines.pop(0) if self.lines else b""

    def write(self, data: bytes) -> int:
        if self.write_error is not None:
            raise self.write_error
        self.writes.append(data)
        if self.on_write is not None:
            self.on_write(data)
        return len(data) if self.write_result is None else self.write_result

    def flush(self) -> None:
        self.flush_calls += 1

    def close(self) -> None:
        self.closed = True


class SerialFactory:
    def __init__(self, outcomes: list[FakeSerial | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> FakeSerial:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def start_motion_preparation(
    source: SerialSensorSource,
    *,
    timeout_s: float = 0.25,
) -> tuple[ThreadPoolExecutor, Future[int]]:
    executor = ThreadPoolExecutor(max_workers=1)
    entered = Event()

    def prepare() -> int:
        entered.set()
        return source.prepare_motion_capture(timeout_s=timeout_s)

    future = executor.submit(prepare)
    assert entered.wait(timeout=0.5)
    return executor, future


def read_until_command(
    source: SerialSensorSource,
    fake_serial: FakeSerial,
    *,
    expected_count: int = 1,
) -> None:
    deadline = time.monotonic() + 0.5
    while len(fake_serial.writes) < expected_count and time.monotonic() < deadline:
        source.read_packet()
        time.sleep(0.001)
    assert len(fake_serial.writes) >= expected_count


def test_tracker_counts_malformed_lines_without_crashing() -> None:
    tracker = SensorStreamTracker(stale_after_s=1.0)

    assert tracker.ingest(b"bad-json\n", received_at=10.0) is None
    packet = tracker.ingest(wire_line(1), received_at=10.1)

    assert packet is not None
    assert tracker.snapshot(now=10.1).malformed_packets == 1
    assert tracker.snapshot(now=10.1).valid_packets == 1


def test_tracker_counts_forward_sequence_gaps() -> None:
    tracker = SensorStreamTracker()

    tracker.ingest(wire_line(10), received_at=1.0)
    tracker.ingest(wire_line(13), received_at=1.1)

    assert tracker.snapshot(now=1.1).missing_packets == 2


def test_uint32_rollover_is_not_counted_as_loss() -> None:
    tracker = SensorStreamTracker()

    tracker.ingest(wire_line(UINT32_MAX, timestamp_ms=UINT32_MAX), received_at=1.0)
    tracker.ingest(wire_line(0, timestamp_ms=0), received_at=1.1)

    snapshot = tracker.snapshot(now=1.1)
    assert snapshot.missing_packets == 0
    assert snapshot.out_of_order_packets == 0


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        (10, 15, True),
        (UINT32_MAX, 0, True),
        (10, 10, False),
        (10, 9, False),
        (0, 2**31, False),
    ],
    ids=["gap", "rollover", "equal", "backward", "ambiguous-half-range"],
)
def test_strict_uint32_forward_order(
    previous: int,
    current: int,
    expected: bool,
) -> None:
    assert sources_module.is_strictly_forward_uint32(previous, current) is expected


def test_changed_boot_id_resets_baselines_and_counts_restart() -> None:
    tracker = SensorStreamTracker()

    tracker.ingest(wire_line(200, boot_id=7), received_at=1.0)
    tracker.ingest(wire_line(0, boot_id=8, timestamp_ms=0), received_at=1.1)

    snapshot = tracker.snapshot(now=1.1)
    assert snapshot.restarts == 1
    assert snapshot.missing_packets == 0
    assert snapshot.last_packet == SensorPacket(
        schema_version=1,
        boot_id=8,
        sequence=0,
        timestamp_ms=0,
        flex=(100, 200, 300, 400, 500),
    )


def test_duplicate_and_backward_packets_are_counted_separately() -> None:
    tracker = SensorStreamTracker()

    tracker.ingest(wire_line(10), received_at=1.0)
    tracker.ingest(wire_line(10), received_at=1.1)
    tracker.ingest(wire_line(9), received_at=1.2)

    snapshot = tracker.snapshot(now=1.2)
    assert snapshot.duplicate_packets == 1
    assert snapshot.out_of_order_packets == 1
    assert snapshot.missing_packets == 0


def test_stale_state_uses_host_receive_time_not_esp32_timestamp() -> None:
    tracker = SensorStreamTracker(stale_after_s=0.5)

    assert tracker.snapshot(now=10.0).stale is True
    tracker.ingest(wire_line(1, timestamp_ms=UINT32_MAX), received_at=10.0)

    assert tracker.snapshot(now=10.49).stale is False
    assert tracker.snapshot(now=10.5).stale is True


def test_serial_source_opens_expected_port_and_reads_real_packet() -> None:
    fake_serial = FakeSerial([wire_line(1)])
    factory = SerialFactory([fake_serial])
    clock = FakeClock(4.0)
    source = SerialSensorSource(
        port="/dev/serial/by-id/esp32",
        baud=115200,
        serial_factory=factory,
        clock=clock,
    )

    packet = source.read_packet()

    assert packet is not None and packet.sequence == 1
    assert factory.calls == [
        {"port": "/dev/serial/by-id/esp32", "baudrate": 115200, "timeout": 0.2}
    ]
    assert source.connected is True
    assert source.is_simulated is False


def test_motion_preparation_queues_exact_commands_on_the_open_serial_reader() -> None:
    fake_serial = FakeSerial([motion_wire_line(1, capture_id=0)])
    factory = SerialFactory([fake_serial])
    source = SerialSensorSource(
        port="/dev/serial/by-id/esp32",
        serial_factory=factory,
    )
    assert source.read_packet() is not None

    def acknowledge(data: bytes) -> None:
        token = int(data.removeprefix(b"CAPTURE_START ").rstrip(b"\n"))
        fake_serial.lines.append(motion_wire_line(len(fake_serial.writes) + 1, capture_id=token))

    fake_serial.on_write = acknowledge
    tokens: list[int] = []
    for _ in range(2):
        executor, future = start_motion_preparation(source)
        try:
            assert len(fake_serial.writes) == len(tokens)
            read_until_command(
                source,
                fake_serial,
                expected_count=len(tokens) + 1,
            )
            packet = source.read_packet()
            token = future.result(timeout=1.0)
        finally:
            executor.shutdown(wait=True)
        assert packet is not None and packet.capture_id == token
        tokens.append(token)

    assert all(token != 0 for token in tokens)
    assert tokens[0] != tokens[1]
    assert fake_serial.writes == [f"CAPTURE_START {token}\n".encode() for token in tokens]
    assert fake_serial.flush_calls == 2
    assert len(factory.calls) == 1


def test_default_motion_token_does_not_restart_at_one_with_the_r4_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated_tokens = iter((1, 9_001, 1, 9_002))
    monkeypatch.setattr(
        sources_module,
        "_random_motion_capture_token",
        lambda: next(generated_tokens),
    )

    observed: list[int] = []
    for _ in range(2):
        fake_serial = FakeSerial([motion_wire_line(1, capture_id=1)])
        source = SerialSensorSource(
            port="/dev/serial/by-id/esp32",
            serial_factory=SerialFactory([fake_serial]),
        )
        assert source.read_packet() is not None

        def acknowledge(
            data: bytes,
            serial_connection: FakeSerial = fake_serial,
        ) -> None:
            token = int(data.removeprefix(b"CAPTURE_START ").rstrip(b"\n"))
            serial_connection.lines.append(motion_wire_line(2, capture_id=token))

        fake_serial.on_write = acknowledge
        executor, future = start_motion_preparation(source)
        try:
            read_until_command(source, fake_serial)
            assert source.read_packet() is not None
            observed.append(future.result(timeout=1.0))
        finally:
            executor.shutdown(wait=True)

    assert observed == [9_001, 9_002]
    assert 1 not in observed


def test_motion_preparation_does_not_accept_an_ack_from_a_new_boot() -> None:
    fake_serial = FakeSerial([motion_wire_line(1, capture_id=0, boot_id=7)])
    source = SerialSensorSource(
        port="/dev/ttyUSB0",
        serial_factory=SerialFactory([fake_serial]),
    )
    assert source.read_packet() is not None

    def acknowledge_from_new_boot(data: bytes) -> None:
        token = int(data.removeprefix(b"CAPTURE_START ").rstrip(b"\n"))
        fake_serial.lines.append(motion_wire_line(2, capture_id=token, boot_id=8))

    fake_serial.on_write = acknowledge_from_new_boot
    executor, future = start_motion_preparation(source, timeout_s=0.03)
    try:
        read_until_command(source, fake_serial)
        source.read_packet()
        with pytest.raises(SensorSourceError):
            future.result(timeout=1.0)
    finally:
        executor.shutdown(wait=True)


@pytest.mark.parametrize("failure", ["short_write", "disconnect", "timeout"])
def test_motion_preparation_reports_write_disconnect_and_timeout_errors(failure: str) -> None:
    fake_serial = FakeSerial([motion_wire_line(1, capture_id=0)])
    source = SerialSensorSource(
        port="/dev/ttyUSB0",
        serial_factory=SerialFactory([fake_serial]),
    )
    assert source.read_packet() is not None
    if failure == "short_write":
        fake_serial.write_result = 1
    elif failure == "disconnect":
        fake_serial.read_error = serial.SerialException("unplugged")

    executor, future = start_motion_preparation(source, timeout_s=0.03)
    try:
        read_until_command(source, fake_serial)
        assert source.read_packet() is None
        with pytest.raises(SensorSourceError):
            future.result(timeout=1.0)
    finally:
        executor.shutdown(wait=True)


def test_motion_preparation_never_opens_a_port_or_falls_back_to_demo() -> None:
    factory = SerialFactory([FakeSerial()])
    source = SerialSensorSource(port="/dev/ttyUSB0", serial_factory=factory)

    with pytest.raises(SensorSourceError, match=r"connect|open"):
        source.prepare_motion_capture(timeout_s=0.01)

    assert factory.calls == []
    assert not hasattr(DemoSensorSource(), "prepare_motion_capture")


def test_serial_open_failure_waits_for_bounded_retry_without_demo_fallback() -> None:
    fake_serial = FakeSerial([wire_line(1)])
    factory = SerialFactory([serial.SerialException("missing"), fake_serial])
    clock = FakeClock(0.0)
    source = SerialSensorSource(
        port="/dev/ttyUSB0",
        serial_factory=factory,
        clock=clock,
        retry_initial_s=0.5,
        retry_max_s=1.0,
    )

    assert source.read_packet() is None
    assert len(factory.calls) == 1
    assert source.connected is False
    assert source.snapshot().last_error == "missing"

    clock.advance(0.49)
    assert source.read_packet() is None
    assert len(factory.calls) == 1

    clock.advance(0.01)
    assert source.read_packet() is not None
    assert len(factory.calls) == 2
    assert source.is_simulated is False


def test_serial_read_failure_closes_port_and_reconnects_later() -> None:
    broken = FakeSerial()
    broken.read_error = serial.SerialException("unplugged")
    recovered = FakeSerial([wire_line(2)])
    factory = SerialFactory([broken, recovered])
    clock = FakeClock(0.0)
    source = SerialSensorSource(
        port="/dev/ttyUSB0",
        serial_factory=factory,
        clock=clock,
        retry_initial_s=0.25,
    )

    assert source.read_packet() is None
    assert broken.closed is True
    assert source.connected is False

    clock.advance(0.25)
    assert source.read_packet() is not None
    assert source.connected is True


def test_close_is_idempotent_and_prevents_reopening() -> None:
    fake_serial = FakeSerial()
    factory = SerialFactory([fake_serial])
    source = SerialSensorSource(port="/dev/ttyUSB0", serial_factory=factory)
    source.read_packet()

    source.close()
    source.close()

    assert fake_serial.closed is True
    with pytest.raises(SensorSourceError, match="closed"):
        source.read_packet()


def test_demo_source_is_deterministic_and_visibly_simulated() -> None:
    first = DemoSensorSource(boot_id=99)
    second = DemoSensorSource(boot_id=99)

    first_packets = [first.read_packet() for _ in range(3)]
    second_packets = [second.read_packet() for _ in range(3)]

    assert first_packets == second_packets
    assert all(packet is not None and packet.boot_id == 99 for packet in first_packets)
    assert first.is_simulated is True
    assert first.source_name == "demo"


def test_source_factory_requires_serial_port_in_real_default_mode() -> None:
    settings = Settings.from_mapping(
        {
            "DATA_ROOT": "/tmp/asl-glove-test/recordings",
            "MODEL_ROOT": "/tmp/asl-glove-test/models",
        }
    )

    with pytest.raises(SensorSourceError, match="SERIAL_PORT"):
        create_sensor_source(settings)


def test_source_factory_creates_demo_only_when_explicitly_configured() -> None:
    settings = Settings.from_mapping(
        {
            "SENSOR_SOURCE": "demo",
            "DATA_ROOT": "/tmp/asl-glove-test/recordings",
            "MODEL_ROOT": "/tmp/asl-glove-test/models",
        }
    )

    source = create_sensor_source(settings)

    assert isinstance(source, DemoSensorSource)
    assert source.is_simulated is True


def test_source_factory_keeps_serial_mode_when_a_factory_is_injected() -> None:
    settings = Settings.from_mapping(
        {
            "SENSOR_SOURCE": "serial",
            "SERIAL_PORT": "/dev/ttyUSB0",
            "DATA_ROOT": "/tmp/asl-glove-test/recordings",
            "MODEL_ROOT": "/tmp/asl-glove-test/models",
        }
    )
    factory: Callable[..., FakeSerial] = SerialFactory([FakeSerial()])

    source = create_sensor_source(settings, serial_factory=factory)

    assert isinstance(source, SerialSensorSource)
    assert source.is_simulated is False
