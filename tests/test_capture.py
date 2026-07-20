import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import FrozenInstanceError
from threading import Event, get_ident

import pytest

from asl_glove.capture import (
    ALLOWED_LABELS,
    CAPTURE_S,
    COUNTDOWN_S,
    PACKET_GRACE_S,
    REQUIRED_SAMPLES,
    SAMPLE_INTERVAL_S,
    CaptureController,
    CaptureError,
    CaptureProgress,
    validate_training_label,
)
from asl_glove.hub import SensorHub, default_dashboard_state
from asl_glove.packet_feed import PacketEnvelope, PacketFeed, PacketFeedClosed, PacketFeedOverrun
from asl_glove.protocol import UINT32_MAX, SensorPacket
from asl_glove.sources import SensorSourceError

CLOCK_START = 100.0
CAPTURE_START = CLOCK_START + COUNTDOWN_S


def packet(
    sequence: int,
    *,
    boot_id: int = 7,
    timestamp_ms: int | None = None,
) -> SensorPacket:
    return SensorPacket(
        schema_version=1,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=sequence * 20 if timestamp_ms is None else timestamp_ms,
        flex=(100, 200, 300, 400, 500),
    )


def motion_packet(
    sequence: int,
    *,
    capture_id: int,
    boot_id: int = 7,
    timestamp_ms: int | None = None,
    flex: tuple[int, ...] = (100, 200, 300, 400, 500),
    gyro_mdps: tuple[int, ...] = (-10, 20, 30),
    angle_mdeg: tuple[int, ...] = (-40, 50, 60),
    accel_mg: tuple[int, ...] | None = None,
) -> SensorPacket:
    return SensorPacket(
        schema_version=2,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=sequence * 20 if timestamp_ms is None else timestamp_ms,
        flex=flex,  # type: ignore[arg-type]
        capture_id=capture_id,
        gyro_mdps=gyro_mdps,  # type: ignore[arg-type]
        angle_mdeg=angle_mdeg,  # type: ignore[arg-type]
        accel_mg=accel_mg,  # type: ignore[arg-type]
    )


def dashboard_state(
    current: SensorPacket | None = None,
    *,
    connected: bool = True,
    stale: bool = False,
    simulated: bool = False,
) -> dict[str, object]:
    state = default_dashboard_state()
    state["source"] = state["source"] | {
        "connected": connected,
        "stale": stale,
        "simulated": simulated,
        "last_error": None,
    }
    current = packet(0) if current is None and connected and not stale else current
    if current is None:
        state["packet"] = None
    elif current.schema_version == 1:
        state["packet"] = {
            "boot_id": current.boot_id,
            "sequence": current.sequence,
            "timestamp_ms": current.timestamp_ms,
            "flex": list(current.flex),
        }
    else:
        state["packet"] = {
            "schema_version": current.schema_version,
            "boot_id": current.boot_id,
            "sequence": current.sequence,
            "timestamp_ms": current.timestamp_ms,
            "capture_id": current.capture_id,
            "flex": list(current.flex),
            "gyro_mdps": list(current.gyro_mdps or ()),
            "angle_mdeg": list(current.angle_mdeg or ()),
        }
    return state


async def change_source(
    hub: SensorHub,
    *,
    connected: bool,
    stale: bool,
) -> None:
    _, state = await hub.snapshot()
    state["source"] = state["source"] | {"connected": connected, "stale": stale}
    await hub.publish(state)


async def increase_transport_counter(hub: SensorHub, counter: str) -> None:
    _, state = await hub.snapshot()
    transport = state["transport"]
    assert isinstance(transport, dict)
    value = transport[counter]
    assert isinstance(value, int)
    transport[counter] = value + 1
    await hub.publish(state)


async def set_transport_counter(
    hub: SensorHub,
    counter: str,
    value: int,
) -> None:
    _, state = await hub.snapshot()
    transport = state["transport"]
    assert isinstance(transport, dict)
    transport[counter] = value
    await hub.publish(state)


class ManualClock:
    def __init__(self, *, sleep_hook: Callable[[], Awaitable[None]] | None = None) -> None:
        self.now = CLOCK_START
        self.sleep_calls: list[float] = []
        self.sleep_hook = sleep_hook

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleep_calls.append(delay)
        self.now += delay
        if self.sleep_hook is not None:
            await self.sleep_hook()


class ScriptedFeed:
    def __init__(
        self,
        events: list[PacketEnvelope | BaseException],
        clock: ManualClock,
        *,
        on_return: dict[int, Callable[[], Awaitable[None]]] | None = None,
        on_empty: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.events = list(events)
        self.clock = clock
        self.mark_times: list[float] = []
        self.wait_calls: list[tuple[int, float]] = []
        self.on_return = on_return or {}
        self.on_empty = on_empty
        self.latest_cursor = 0

    async def mark(self) -> int:
        self.mark_times.append(self.clock())
        return self.latest_cursor

    async def wait_next(self, *, after_cursor: int, not_before: float) -> PacketEnvelope:
        self.wait_calls.append((after_cursor, not_before))
        while self.events:
            event = self.events.pop(0)
            if isinstance(event, BaseException):
                raise event
            if event.cursor <= after_cursor or event.received_at < not_before:
                continue
            hook = self.on_return.get(event.cursor)
            if hook is not None:
                await hook()
            self.latest_cursor = event.cursor
            return event
        if self.on_empty is not None:
            await self.on_empty()
        raise TimeoutError


class ManualWaitFor:
    def __init__(self, clock: ManualClock) -> None:
        self.clock = clock
        self.timeouts: list[float] = []

    async def __call__(
        self,
        awaitable: Awaitable[PacketEnvelope],
        *,
        timeout: float,
    ) -> PacketEnvelope:
        self.timeouts.append(timeout)
        started_at = self.clock()
        try:
            result = await awaitable
        except TimeoutError:
            self.clock.now += timeout
            raise
        elapsed = max(0.0, result.received_at - started_at)
        if elapsed > timeout:
            self.clock.now += timeout
            raise TimeoutError
        self.clock.now = max(self.clock(), result.received_at)
        return result


class BackwardThenForwardWaitFor:
    """Drive a real feed while proving its filtered packet reaches capture via hub state."""

    def __init__(self, feed: PacketFeed, hub: SensorHub, clock: ManualClock) -> None:
        self.feed = feed
        self.hub = hub
        self.clock = clock
        self.call_count = 0
        self.backward_result: PacketEnvelope | None = None

    async def __call__(
        self,
        awaitable: Awaitable[PacketEnvelope],
        *,
        timeout: float,
    ) -> PacketEnvelope:
        del timeout
        self.call_count += 1
        received_at = CAPTURE_START + self.call_count * SAMPLE_INTERVAL_S
        current = packet(10 + self.call_count)

        if self.call_count == 1:
            self.backward_result = await self.feed.publish(packet(9), received_at)

        _, state = await self.hub.snapshot()
        state["transport"] = state["transport"] | {"out_of_order_packets": 6}
        state["packet"] = {
            "boot_id": current.boot_id,
            "sequence": current.sequence,
            "timestamp_ms": current.timestamp_ms,
            "flex": list(current.flex),
        }
        await self.hub.publish(state)
        await self.feed.publish(current, received_at)

        result = await awaitable
        self.clock.now = max(self.clock(), result.received_at)
        return result


class ProgressLog:
    def __init__(self) -> None:
        self.events: list[CaptureProgress] = []

    async def __call__(self, progress: CaptureProgress) -> None:
        self.events.append(progress)


class MotionPreparer:
    def __init__(
        self,
        token: int,
        *,
        order: list[str] | None = None,
        error: SensorSourceError | None = None,
        blocker: Event | None = None,
    ) -> None:
        self.token = token
        self.order = order
        self.error = error
        self.blocker = blocker
        self.calls: list[float] = []
        self.thread_ids: list[int] = []
        self.entered = Event()

    def prepare_motion_capture(self, timeout_s: float) -> int:
        self.calls.append(timeout_s)
        self.thread_ids.append(get_ident())
        self.entered.set()
        if self.order is not None:
            self.order.append("prepare")
        if self.blocker is not None:
            assert self.blocker.wait(timeout=1.0)
        if self.error is not None:
            raise self.error
        return self.token


def envelopes(
    *,
    capture_start: float = CAPTURE_START,
    jitter: Callable[[int], float] | None = None,
    boot_id: int = 7,
) -> list[PacketEnvelope]:
    return [
        PacketEnvelope(
            cursor=index,
            received_at=(
                capture_start + index * SAMPLE_INTERVAL_S + (jitter(index) if jitter else 0)
            ),
            packet=packet(index, boot_id=boot_id),
        )
        for index in range(1, REQUIRED_SAMPLES + 1)
    ]


def motion_envelopes(
    *,
    capture_id: int,
    first_cursor: int = 2,
    capture_start: float = CAPTURE_START,
) -> list[PacketEnvelope]:
    return [
        PacketEnvelope(
            cursor=first_cursor + index - 1,
            received_at=capture_start + index * SAMPLE_INTERVAL_S,
            packet=motion_packet(first_cursor + index - 1, capture_id=capture_id),
        )
        for index in range(1, REQUIRED_SAMPLES + 1)
    ]


def gapped_motion_envelopes(
    *,
    capture_id: int,
    first_cursor: int = 2,
    first_sequence: int = 6,
) -> list[PacketEnvelope]:
    return [
        PacketEnvelope(
            cursor=first_cursor + index,
            received_at=CAPTURE_START + (index + 1) * SAMPLE_INTERVAL_S,
            packet=motion_packet(
                first_sequence + index * 5,
                capture_id=capture_id,
            ),
        )
        for index in range(REQUIRED_SAMPLES)
    ]


def controller_for(
    feed: ScriptedFeed,
    hub: SensorHub,
    clock: ManualClock,
) -> tuple[CaptureController, ManualWaitFor]:
    waiter = ManualWaitFor(clock)
    return (
        CaptureController(
            feed,
            hub,
            monotonic=clock,
            sleep=clock.sleep,
            wait_for=waiter,
        ),
        waiter,
    )


def test_capture_contract_constants_are_fixed_for_the_lean_prototype() -> None:
    assert ALLOWED_LABELS == ("A", "B", "C")
    assert COUNTDOWN_S == 0.5
    assert CAPTURE_S == 3.0
    assert SAMPLE_INTERVAL_S == 0.1
    assert REQUIRED_SAMPLES == 30
    assert PACKET_GRACE_S == 0.25


@pytest.mark.anyio
async def test_v2_capture_resets_before_marking_and_keeps_only_matching_token() -> None:
    token = 41
    order: list[str] = []

    async def note_stale() -> None:
        order.append("stale")

    async def note_ack() -> None:
        order.append("ack")

    async def progress(event: CaptureProgress) -> None:
        if event.phase == "countdown":
            order.append("countdown")
        elif event.sample_count == 0:
            order.append("recording")

    clock = ManualClock()
    feed = ScriptedFeed(
        [
            PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token - 1)),
            PacketEnvelope(2, CAPTURE_START, motion_packet(2, capture_id=token)),
            *motion_envelopes(capture_id=token, first_cursor=3),
        ],
        clock,
        on_return={1: note_stale, 2: note_ack},
    )
    original_mark = feed.mark

    async def ordered_mark() -> int:
        order.append("mark")
        return await original_mark()

    feed.mark = ordered_mark  # type: ignore[method-assign]
    preparer = MotionPreparer(token, order=order)
    capture = CaptureController(
        feed,
        SensorHub(dashboard_state(motion_packet(0, capture_id=0))),
        required_schema_version=2,
        motion_preparer=preparer,
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )
    event_loop_thread = get_ident()

    window = await capture.capture_window(on_progress=progress)

    assert order[:6] == ["countdown", "prepare", "stale", "ack", "mark", "recording"]
    assert preparer.calls == [1.5]
    assert preparer.thread_ids != [event_loop_thread]
    assert feed.mark_times == [CAPTURE_START]
    assert len(window.packets) == REQUIRED_SAMPLES
    assert {item.capture_id for item in window.packets} == {token}
    assert {item.schema_version for item in window.packets} == {2}


@pytest.mark.anyio
async def test_v1_capture_never_invokes_an_available_motion_preparer() -> None:
    clock = ManualClock()
    preparer = MotionPreparer(41)
    capture = CaptureController(
        ScriptedFeed(envelopes(), clock),
        SensorHub(dashboard_state()),
        motion_preparer=preparer,
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    window = await capture.capture_window()

    assert len(window.packets) == REQUIRED_SAMPLES
    assert preparer.calls == []


@pytest.mark.anyio
async def test_v2_capture_rejects_v1_readiness_before_sending_a_command() -> None:
    clock = ManualClock()
    preparer = MotionPreparer(41)
    capture = CaptureController(
        ScriptedFeed([], clock),
        SensorHub(dashboard_state()),
        required_schema_version=2,
        motion_preparer=preparer,
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_schema_mismatch"
    assert preparer.calls == []
    assert clock.sleep_calls == []


@pytest.mark.anyio
async def test_v2_capture_fails_if_the_token_changes_after_acknowledgment() -> None:
    token = 41
    clock = ManualClock()
    feed = ScriptedFeed(
        [
            PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
            PacketEnvelope(
                2,
                CAPTURE_START + SAMPLE_INTERVAL_S,
                motion_packet(2, capture_id=token + 1),
            ),
        ],
        clock,
    )
    capture = CaptureController(
        feed,
        SensorHub(dashboard_state(motion_packet(0, capture_id=0))),
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert "token" in caught.value.code
    assert not hasattr(caught.value, "samples")


@pytest.mark.anyio
async def test_v2_capture_rejects_a_simulated_source_before_countdown() -> None:
    token = 41
    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                *motion_envelopes(capture_id=token),
            ],
            clock,
        ),
        SensorHub(
            dashboard_state(
                motion_packet(0, capture_id=0),
                simulated=True,
            )
        ),
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_simulated"
    assert clock.sleep_calls == []


@pytest.mark.anyio
async def test_v2_capture_accepts_ordinary_50hz_wire_gaps_selected_at_10hz() -> None:
    token = 41
    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                *gapped_motion_envelopes(capture_id=token),
            ],
            clock,
        ),
        SensorHub(dashboard_state(motion_packet(0, capture_id=0))),
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    window = await capture.capture_window()

    assert [item.sequence for item in window.packets] == list(range(6, 152, 5))


@pytest.mark.anyio
async def test_v2_capture_maps_preparation_errors_without_marking_the_feed() -> None:
    clock = ManualClock()
    feed = ScriptedFeed([], clock)
    capture = CaptureController(
        feed,
        SensorHub(dashboard_state(motion_packet(0, capture_id=0))),
        required_schema_version=2,
        motion_preparer=MotionPreparer(
            41,
            error=SensorSourceError("capture acknowledgement timed out"),
        ),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "motion_prepare_failed"
    assert feed.mark_times == []


@pytest.mark.anyio
async def test_capture_waits_for_the_shared_operation_lock() -> None:
    token = 41
    clock = ManualClock()
    preparer = MotionPreparer(token)
    shared_lock = asyncio.Lock()
    await shared_lock.acquire()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                *motion_envelopes(capture_id=token),
            ],
            clock,
        ),
        SensorHub(dashboard_state(motion_packet(0, capture_id=0))),
        required_schema_version=2,
        motion_preparer=preparer,
        capture_lock=shared_lock,
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )
    task = asyncio.create_task(capture.capture_window())
    await asyncio.sleep(0)

    assert preparer.calls == []
    shared_lock.release()
    window = await task

    assert len(window.packets) == REQUIRED_SAMPLES
    assert preparer.calls == [1.5]


@pytest.mark.parametrize("label", ALLOWED_LABELS)
def test_training_labels_accept_only_the_three_exact_letters(label: str) -> None:
    assert validate_training_label(label) == label


@pytest.mark.parametrize(
    "label",
    ["a", " A", "A ", "", "D", None, 1, True],
    ids=[
        "lowercase",
        "leading-space",
        "trailing-space",
        "blank",
        "other",
        "none",
        "number",
        "bool",
    ],
)
def test_training_labels_reject_every_value_outside_the_exact_contract(label: object) -> None:
    with pytest.raises(ValueError, match="A, B, or C"):
        validate_training_label(label)


@pytest.mark.anyio
async def test_countdown_finishes_before_the_feed_cursor_is_marked() -> None:
    clock = ManualClock()
    feed = ScriptedFeed(envelopes(), clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    await capture.capture_window()

    assert clock.sleep_calls == [COUNTDOWN_S]
    assert feed.mark_times == [CAPTURE_START]


@pytest.mark.anyio
async def test_capture_returns_exactly_thirty_packets_on_absolute_deadlines() -> None:
    clock = ManualClock()
    feed = ScriptedFeed(envelopes(), clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    window = await capture.capture_window()

    expected_deadlines = [CAPTURE_START + index * SAMPLE_INTERVAL_S for index in range(1, 31)]
    assert window.started_at == CAPTURE_START
    assert len(window.samples) == REQUIRED_SAMPLES
    assert [sample.deadline_at for sample in window.samples] == pytest.approx(expected_deadlines)
    assert window.packets == tuple(sample.packet for sample in window.samples)
    assert window.samples[-1].deadline_at == pytest.approx(CAPTURE_START + CAPTURE_S)
    assert window.samples[-1].received_at - window.samples[0].received_at == pytest.approx(2.9)
    with pytest.raises(FrozenInstanceError):
        window.started_at = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        window.samples[0].received_at = 0.0  # type: ignore[misc]
    assert not hasattr(window, "__dict__")
    assert not hasattr(window.samples[0], "__dict__")


@pytest.mark.anyio
async def test_capture_chooses_the_earliest_packet_at_or_after_each_deadline() -> None:
    clock = ManualClock()
    events = [
        PacketEnvelope(1, CAPTURE_START + 0.05, packet(1)),
        PacketEnvelope(2, CAPTURE_START + 0.11, packet(2)),
        *[
            PacketEnvelope(index + 1, CAPTURE_START + index * 0.1, packet(index + 1))
            for index in range(2, 31)
        ],
    ]
    feed = ScriptedFeed(events, clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    window = await capture.capture_window()

    assert window.samples[0].packet.sequence == 2
    assert window.samples[0].received_at == pytest.approx(CAPTURE_START + 0.11)


@pytest.mark.anyio
async def test_packet_jitter_does_not_accumulate_into_deadline_drift() -> None:
    clock = ManualClock()
    feed = ScriptedFeed(envelopes(jitter=lambda index: (index % 3) * 0.012), clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    window = await capture.capture_window()

    assert [sample.deadline_at for sample in window.samples] == pytest.approx(
        [CAPTURE_START + index * 0.1 for index in range(1, 31)]
    )
    assert [deadline for _, deadline in feed.wait_calls] == pytest.approx(
        [CAPTURE_START + index * 0.1 for index in range(1, 31)]
    )


@pytest.mark.anyio
async def test_initial_recording_publication_delay_shifts_the_entire_capture_budget() -> None:
    publication_delay = 0.2
    expected_start = CAPTURE_START + publication_delay
    clock = ManualClock()
    feed = ScriptedFeed(envelopes(capture_start=expected_start), clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    async def delayed_progress(progress: CaptureProgress) -> None:
        if progress.phase == "recording" and progress.sample_count == 0:
            clock.now += publication_delay

    window = await capture.capture_window(on_progress=delayed_progress)

    assert window.started_at == pytest.approx(expected_start)
    assert [sample.deadline_at for sample in window.samples] == pytest.approx(
        [expected_start + index * SAMPLE_INTERVAL_S for index in range(1, 31)]
    )


@pytest.mark.anyio
async def test_per_sample_progress_delay_does_not_move_absolute_deadlines() -> None:
    clock = ManualClock()
    feed = ScriptedFeed(envelopes(), clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    async def delayed_progress(progress: CaptureProgress) -> None:
        if progress.phase == "recording" and progress.sample_count > 0:
            clock.now += 0.03

    window = await capture.capture_window(on_progress=delayed_progress)

    assert len(window.samples) == REQUIRED_SAMPLES
    assert [sample.deadline_at for sample in window.samples] == pytest.approx(
        [CAPTURE_START + index * SAMPLE_INTERVAL_S for index in range(1, 31)]
    )


@pytest.mark.anyio
async def test_feed_is_marked_before_recording_publication_and_baseline_follows_it() -> None:
    hub = SensorHub(dashboard_state(packet(0, boot_id=7)))
    clock = ManualClock()
    feed = ScriptedFeed(envelopes(boot_id=8), clock)
    capture, _ = controller_for(feed, hub, clock)

    async def publish_restarted_baseline(progress: CaptureProgress) -> None:
        if progress.phase != "recording" or progress.sample_count != 0:
            return
        assert feed.mark_times == [CAPTURE_START]
        restarted = packet(0, boot_id=8)
        _, state = await hub.snapshot()
        state["packet"] = {
            "boot_id": restarted.boot_id,
            "sequence": restarted.sequence,
            "timestamp_ms": restarted.timestamp_ms,
            "flex": list(restarted.flex),
        }
        await hub.publish(state)

    window = await capture.capture_window(on_progress=publish_restarted_baseline)

    assert len(window.samples) == REQUIRED_SAMPLES
    assert {sample.packet.boot_id for sample in window.samples} == {8}


@pytest.mark.anyio
async def test_capture_emits_one_countdown_one_start_and_thirty_sample_updates() -> None:
    clock = ManualClock()
    feed = ScriptedFeed(envelopes(), clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)
    progress = ProgressLog()

    await capture.capture_window(on_progress=progress)

    assert len(progress.events) == 32
    assert progress.events[0] == CaptureProgress("countdown", 0, 30, 500)
    assert progress.events[1] == CaptureProgress("recording", 0, 30, 3000)
    assert progress.events[-1] == CaptureProgress("recording", 30, 30, 0)
    assert [event.sample_count for event in progress.events[2:]] == list(range(1, 31))
    assert [event.remaining_ms for event in progress.events] == [
        500,
        3000,
        *list(range(2900, -1, -100)),
    ]
    with pytest.raises(FrozenInstanceError):
        progress.events[0].remaining_ms = 0  # type: ignore[misc]
    assert not hasattr(progress.events[0], "__dict__")


@pytest.mark.anyio
async def test_capture_rejects_a_disconnected_source_before_countdown() -> None:
    clock = ManualClock()
    feed = ScriptedFeed([], clock)
    capture, _ = controller_for(
        feed, SensorHub(dashboard_state(connected=False, stale=True)), clock
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_disconnected"
    assert "connect" in str(caught.value).lower()
    assert clock.sleep_calls == []


@pytest.mark.anyio
async def test_capture_rejects_a_stale_source_before_countdown() -> None:
    clock = ManualClock()
    feed = ScriptedFeed([], clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state(stale=True)), clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_stale"
    assert "fresh" in str(caught.value).lower()


@pytest.mark.anyio
async def test_capture_rejects_a_missing_current_packet_before_countdown() -> None:
    clock = ManualClock()
    state = dashboard_state()
    state["packet"] = None
    capture, _ = controller_for(ScriptedFeed([], clock), SensorHub(state), clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_missing_packet"
    assert "packet" in str(caught.value).lower()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("boot_id", True),
        ("boot_id", "7"),
        ("boot_id", -1),
        ("boot_id", UINT32_MAX + 1),
        ("sequence", True),
        ("sequence", "7"),
        ("sequence", -1),
        ("sequence", UINT32_MAX + 1),
        ("timestamp_ms", True),
        ("timestamp_ms", "20"),
        ("timestamp_ms", -1),
        ("timestamp_ms", UINT32_MAX + 1),
        ("flex", True),
        ("flex", "100"),
        ("flex", -1),
        ("flex", 4096),
    ],
)
@pytest.mark.anyio
async def test_malformed_hub_packet_fields_are_rejected_by_the_wire_contract(
    field: str,
    value: object,
) -> None:
    state = dashboard_state()
    current = state["packet"]
    assert isinstance(current, dict)
    if field == "flex":
        flex = list(current["flex"])
        flex[0] = value
        current["flex"] = flex
    else:
        current[field] = value
    clock = ManualClock()
    capture, _ = controller_for(ScriptedFeed([], clock), SensorHub(state), clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_missing_packet"
    assert clock.sleep_calls == []


@pytest.mark.anyio
async def test_capture_rechecks_readiness_after_countdown_before_marking_feed() -> None:
    hub = SensorHub(dashboard_state())

    async def disconnect() -> None:
        await change_source(hub, connected=False, stale=True)

    clock = ManualClock(sleep_hook=disconnect)
    feed = ScriptedFeed(envelopes(), clock)
    capture, _ = controller_for(feed, hub, clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_disconnected"
    assert feed.mark_times == []


@pytest.mark.anyio
async def test_capture_stops_when_source_disconnects_after_an_envelope_arrives() -> None:
    hub = SensorHub(dashboard_state())

    async def disconnect() -> None:
        await change_source(hub, connected=False, stale=True)

    clock = ManualClock()
    feed = ScriptedFeed(envelopes(), clock, on_return={1: disconnect})
    capture, _ = controller_for(feed, hub, clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_disconnected"
    assert not hasattr(caught.value, "samples")


@pytest.mark.anyio
async def test_capture_rejects_an_esp32_boot_change() -> None:
    clock = ManualClock()
    restarted = PacketEnvelope(1, CAPTURE_START + 0.1, packet(1, boot_id=8))
    capture, _ = controller_for(
        ScriptedFeed([restarted], clock), SensorHub(dashboard_state()), clock
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "esp32_restarted"
    assert "restart" in str(caught.value).lower()


@pytest.mark.anyio
async def test_capture_rejects_an_equal_sequence() -> None:
    clock = ManualClock()
    duplicate = PacketEnvelope(1, CAPTURE_START + 0.1, packet(0, timestamp_ms=20))
    feed = ScriptedFeed([duplicate], clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sequence_backward"


@pytest.mark.anyio
async def test_capture_rejects_a_backward_sequence() -> None:
    baseline = packet(10, timestamp_ms=200)
    backward = PacketEnvelope(1, CAPTURE_START + 0.1, packet(9, timestamp_ms=220))
    clock = ManualClock()
    capture, _ = controller_for(
        ScriptedFeed([backward], clock), SensorHub(dashboard_state(baseline)), clock
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sequence_backward"


@pytest.mark.anyio
async def test_capture_detects_a_backward_packet_filtered_by_the_real_feed() -> None:
    baseline = packet(10)
    state = dashboard_state(baseline)
    state["transport"] = state["transport"] | {"out_of_order_packets": 5}
    hub = SensorHub(state)
    feed = PacketFeed()
    await feed.publish(baseline, CLOCK_START)
    clock = ManualClock()
    waiter = BackwardThenForwardWaitFor(feed, hub, clock)
    capture = CaptureController(
        feed,
        hub,
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=waiter,
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sequence_backward"
    assert waiter.backward_result is None
    assert not hasattr(caught.value, "samples")


@pytest.mark.parametrize(
    ("counter", "error_code"),
    [
        ("missing_packets", "packet_loss"),
        ("duplicate_packets", "duplicate_packet"),
        ("out_of_order_packets", "sequence_backward"),
        ("malformed_packets", "malformed_packet"),
        ("restarts", "esp32_restarted"),
    ],
)
@pytest.mark.anyio
async def test_v2_capture_rejects_each_transport_counter_increase(
    counter: str,
    error_code: str,
) -> None:
    token = 41
    hub = SensorHub(dashboard_state(motion_packet(0, capture_id=0)))

    async def increase_counter() -> None:
        await increase_transport_counter(hub, counter)

    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                PacketEnvelope(
                    2,
                    CAPTURE_START + SAMPLE_INTERVAL_S,
                    motion_packet(6, capture_id=token),
                ),
            ],
            clock,
            on_return={2: increase_counter},
        ),
        hub,
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == error_code
    assert not hasattr(caught.value, "samples")


@pytest.mark.anyio
async def test_v2_capture_snapshots_transport_counters_before_countdown() -> None:
    token = 41
    hub = SensorHub(dashboard_state(motion_packet(0, capture_id=0)))

    async def lose_packet_during_countdown() -> None:
        await increase_transport_counter(hub, "missing_packets")

    clock = ManualClock(sleep_hook=lose_packet_during_countdown)
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                PacketEnvelope(
                    2,
                    CAPTURE_START + SAMPLE_INTERVAL_S,
                    motion_packet(6, capture_id=token),
                ),
            ],
            clock,
        ),
        hub,
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "packet_loss"


@pytest.mark.anyio
async def test_v2_capture_rechecks_transport_after_final_progress_callback() -> None:
    token = 41
    hub = SensorHub(dashboard_state(motion_packet(0, capture_id=0)))
    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                *motion_envelopes(capture_id=token),
            ],
            clock,
        ),
        hub,
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    async def corrupt_after_final_sample(progress: CaptureProgress) -> None:
        if progress.phase == "recording" and progress.sample_count == REQUIRED_SAMPLES:
            await increase_transport_counter(hub, "malformed_packets")

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window(on_progress=corrupt_after_final_sample)

    assert caught.value.code == "malformed_packet"


@pytest.mark.parametrize(
    ("final_change", "error_code"),
    [
        ("disconnected", "sensor_disconnected"),
        ("stale", "sensor_stale"),
        ("simulated", "sensor_simulated"),
        ("schema", "sensor_schema_mismatch"),
    ],
)
@pytest.mark.anyio
async def test_v2_capture_rechecks_source_and_schema_after_final_progress_callback(
    final_change: str,
    error_code: str,
) -> None:
    token = 41
    hub = SensorHub(dashboard_state(motion_packet(0, capture_id=0)))
    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                *motion_envelopes(capture_id=token),
            ],
            clock,
        ),
        hub,
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    async def invalidate_after_final_sample(progress: CaptureProgress) -> None:
        if progress.phase != "recording" or progress.sample_count != REQUIRED_SAMPLES:
            return
        _, state = await hub.snapshot()
        source = state["source"]
        current = state["packet"]
        assert isinstance(source, dict)
        assert isinstance(current, dict)
        if final_change == "disconnected":
            source["connected"] = False
        elif final_change == "stale":
            source["stale"] = True
        elif final_change == "simulated":
            source["simulated"] = True
        else:
            current["schema_version"] = 1
        await hub.publish(state)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window(on_progress=invalidate_after_final_sample)

    assert caught.value.code == error_code


@pytest.mark.anyio
async def test_v2_capture_rejects_a_transport_counter_decrease() -> None:
    token = 41
    state = dashboard_state(motion_packet(0, capture_id=0))
    transport = state["transport"]
    assert isinstance(transport, dict)
    transport["malformed_packets"] = 2
    hub = SensorHub(state)

    async def reset_counter() -> None:
        await set_transport_counter(hub, "malformed_packets", 1)

    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                *motion_envelopes(capture_id=token),
            ],
            clock,
            on_return={2: reset_counter},
        ),
        hub,
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_transport_invalid"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("flex", (100, 200, 300, 400)),
        ("flex", None),
        ("gyro_mdps", (-10, 20)),
        ("angle_mdeg", (-40, 50)),
    ],
)
@pytest.mark.anyio
async def test_v2_capture_rejects_malformed_selected_sensor_vectors(
    field: str,
    value: object,
) -> None:
    token = 41
    values = {
        "flex": (100, 200, 300, 400, 500),
        "gyro_mdps": (-10, 20, 30),
        "angle_mdeg": (-40, 50, 60),
    }
    values[field] = value
    malformed = motion_packet(
        2,
        capture_id=token,
        flex=values["flex"],
        gyro_mdps=values["gyro_mdps"],
        angle_mdeg=values["angle_mdeg"],
    )
    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                PacketEnvelope(2, CAPTURE_START + SAMPLE_INTERVAL_S, malformed),
            ],
            clock,
        ),
        SensorHub(dashboard_state(motion_packet(0, capture_id=0))),
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_packet_invalid"
    assert not hasattr(caught.value, "samples")


@pytest.mark.anyio
async def test_v2_capture_ignores_malformed_display_only_acceleration() -> None:
    token = 41
    malformed_acceleration = motion_packet(
        2,
        capture_id=token,
        accel_mg=(1, 2),
    )
    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, motion_packet(1, capture_id=token)),
                PacketEnvelope(
                    2,
                    CAPTURE_START + SAMPLE_INTERVAL_S,
                    malformed_acceleration,
                ),
                *motion_envelopes(capture_id=token, first_cursor=3),
            ],
            clock,
        ),
        SensorHub(dashboard_state(motion_packet(0, capture_id=0))),
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    window = await capture.capture_window()

    assert len(window.packets) == REQUIRED_SAMPLES
    assert window.packets[0].accel_mg is None


@pytest.mark.anyio
async def test_v2_capture_accepts_strictly_forward_uint32_rollover() -> None:
    token = 41
    initial = motion_packet(
        UINT32_MAX - 2,
        capture_id=0,
        timestamp_ms=UINT32_MAX - 2,
    )
    acknowledgement = motion_packet(
        UINT32_MAX - 1,
        capture_id=token,
        timestamp_ms=UINT32_MAX - 1,
    )
    sequences = [UINT32_MAX, *range(REQUIRED_SAMPLES - 1)]
    clock = ManualClock()
    capture = CaptureController(
        ScriptedFeed(
            [
                PacketEnvelope(1, CAPTURE_START, acknowledgement),
                *[
                    PacketEnvelope(
                        index + 2,
                        CAPTURE_START + (index + 1) * SAMPLE_INTERVAL_S,
                        motion_packet(
                            sequence,
                            capture_id=token,
                            timestamp_ms=sequence,
                        ),
                    )
                    for index, sequence in enumerate(sequences)
                ],
            ],
            clock,
        ),
        SensorHub(dashboard_state(initial)),
        required_schema_version=2,
        motion_preparer=MotionPreparer(token),
        monotonic=clock,
        sleep=clock.sleep,
        wait_for=ManualWaitFor(clock),
    )

    window = await capture.capture_window()

    assert [item.sequence for item in window.packets] == sequences
    assert [item.timestamp_ms for item in window.packets] == sequences


@pytest.mark.parametrize(
    ("timestamp_ms", "case"),
    [(20, "equal"), (19, "backward")],
)
@pytest.mark.anyio
async def test_capture_rejects_non_forward_device_timestamps(
    timestamp_ms: int,
    case: str,
) -> None:
    del case
    baseline = packet(0, timestamp_ms=20)
    invalid = PacketEnvelope(1, CAPTURE_START + 0.1, packet(1, timestamp_ms=timestamp_ms))
    clock = ManualClock()
    capture, _ = controller_for(
        ScriptedFeed([invalid], clock), SensorHub(dashboard_state(baseline)), clock
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "timestamp_backward"


@pytest.mark.anyio
async def test_capture_times_out_after_twenty_nine_without_returning_partial_data() -> None:
    clock = ManualClock()
    capture, waiter = controller_for(
        ScriptedFeed(envelopes()[:29], clock), SensorHub(dashboard_state()), clock
    )

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "packet_timeout"
    assert "again" in str(caught.value).lower()
    assert not hasattr(caught.value, "samples")
    assert len(waiter.timeouts) == 30


@pytest.mark.anyio
async def test_timeout_rechecks_source_before_choosing_the_error() -> None:
    hub = SensorHub(dashboard_state())

    async def disconnect() -> None:
        await change_source(hub, connected=False, stale=True)

    clock = ManualClock()
    feed = ScriptedFeed([], clock, on_empty=disconnect)
    capture, _ = controller_for(feed, hub, clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "sensor_disconnected"


@pytest.mark.anyio
async def test_capture_maps_packet_feed_overrun_to_an_actionable_error() -> None:
    clock = ManualClock()
    feed = ScriptedFeed([PacketFeedOverrun("eligible packet dropped")], clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "feed_overrun"
    assert "again" in str(caught.value).lower()


@pytest.mark.anyio
async def test_capture_maps_packet_feed_close_to_an_actionable_error() -> None:
    clock = ManualClock()
    feed = ScriptedFeed([PacketFeedClosed("closed")], clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    with pytest.raises(CaptureError) as caught:
        await capture.capture_window()

    assert caught.value.code == "feed_closed"
    assert "source" in str(caught.value).lower()


@pytest.mark.anyio
async def test_capture_propagates_cancellation_unchanged() -> None:
    clock = ManualClock()
    feed = ScriptedFeed([asyncio.CancelledError()], clock)
    capture, _ = controller_for(feed, SensorHub(dashboard_state()), clock)

    with pytest.raises(asyncio.CancelledError):
        await capture.capture_window()
