import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress

import pytest

from asl_glove.audio import AudioAppend, AudioClear, AudioCommit, MicrophoneError
from asl_glove.caption_runtime import (
    SESSION_CLEANUP_TIMEOUT_S,
    CaptionRuntimeError,
    R4CaptionSession,
)
from asl_glove.captions import CaptionController, CaptionControllerError
from asl_glove.hub import SensorHub
from asl_glove.openai_transcription import TranscriptDelta, TranscriptionEvent


class FakeMicrophone:
    def __init__(
        self,
        events: list[str],
        *,
        start_error: Exception | None = None,
        close_gate: asyncio.Event | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.events = events
        self.start_error = start_error
        self.close_gate = close_gate
        self.close_error = close_error
        self.start_calls = 0
        self.close_calls = 0
        self.frames_entered = asyncio.Event()
        self.close_entered = asyncio.Event()
        self._frames: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()

    async def start(self) -> None:
        self.start_calls += 1
        self.events.append("microphone.start")
        if self.start_error is not None:
            raise self.start_error

    async def frames(self) -> AsyncIterator[bytes]:
        self.frames_entered.set()
        while True:
            item = await self._frames.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("microphone.close")
        self.close_entered.set()
        if self.close_gate is not None:
            await self.close_gate.wait()
        if self.close_error is not None:
            raise self.close_error
        self._frames.put_nowait(None)

    def emit(self, item: bytes | BaseException | None) -> None:
        self._frames.put_nowait(item)


class FakeProvider:
    def __init__(
        self,
        events: list[str],
        *,
        open_gate: asyncio.Event | None = None,
        open_error: Exception | None = None,
        send_gate: asyncio.Event | None = None,
        clear_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.events = events
        self.open_gate = open_gate
        self.open_error = open_error
        self.send_gate = send_gate
        self.clear_error = clear_error
        self.close_error = close_error
        self.open_entered = asyncio.Event()
        self.send_entered = asyncio.Event()
        self.open_calls = 0
        self.close_calls = 0
        self.send_in_flight = 0
        self.max_send_in_flight = 0
        self.send_cancellations = 0
        self.sent: list[object] = []
        self._sent_count_events: dict[int, asyncio.Event] = {}
        self.receive_entered = asyncio.Event()
        self.receive_cancelled = asyncio.Event()
        self._received: asyncio.Queue[TranscriptionEvent] = asyncio.Queue()

    async def open(self) -> None:
        self.open_calls += 1
        self.events.append("provider.open")
        self.open_entered.set()
        if self.open_gate is not None:
            await self.open_gate.wait()
        if self.open_error is not None:
            raise self.open_error

    async def send(self, action: object) -> None:
        self.send_in_flight += 1
        self.max_send_in_flight = max(self.max_send_in_flight, self.send_in_flight)
        self.send_entered.set()
        try:
            self.sent.append(action)
            for count, event in tuple(self._sent_count_events.items()):
                if len(self.sent) >= count:
                    event.set()
            if isinstance(action, AudioClear):
                self.events.append("provider.clear")
                if self.clear_error is not None:
                    raise self.clear_error
            elif isinstance(action, AudioCommit):
                self.events.append("provider.commit")
            else:
                self.events.append("provider.append")
            if self.send_gate is not None and not isinstance(action, AudioClear):
                await self.send_gate.wait()
        except asyncio.CancelledError:
            self.send_cancellations += 1
            self.events.append("provider.send.cancel")
            raise
        finally:
            self.send_in_flight -= 1

    async def receive(self) -> TranscriptionEvent:
        self.receive_entered.set()
        try:
            return await self._received.get()
        except asyncio.CancelledError:
            self.receive_cancelled.set()
            self.events.append("provider.receive.cancel")
            raise

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("provider.close")
        if self.close_error is not None:
            raise self.close_error

    def emit(self, event: TranscriptionEvent) -> None:
        self._received.put_nowait(event)

    async def wait_for_sent_count(self, count: int) -> None:
        if len(self.sent) >= count:
            return
        event = self._sent_count_events.setdefault(count, asyncio.Event())
        await asyncio.wait_for(event.wait(), timeout=0.5)


class CloseOnCancelledSendProvider(FakeProvider):
    """Match the real OpenAI adapter's cancellation-triggered socket close."""

    def __init__(self, events: list[str], *, send_gate: asyncio.Event) -> None:
        super().__init__(events, send_gate=send_gate)
        self.closed = False

    async def send(self, action: object) -> None:
        if isinstance(action, AudioClear) and self.closed:
            self.events.append("provider.clear.after_close")
            raise RuntimeError("provider already closed")
        try:
            await super().send(action)
        except asyncio.CancelledError:
            await self.close()
            raise

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        await super().close()


class FakeSegmenter:
    def __init__(self, actions: list[object] | None = None) -> None:
        self.actions = actions or []
        self.feed_calls: list[bytes] = []
        self.stop_calls = 0

    def feed(self, frame: bytes) -> list[object]:
        self.feed_calls.append(frame)
        return list(self.actions)

    def stop(self) -> list[AudioClear]:
        self.stop_calls += 1
        return [AudioClear()]


def test_default_session_cleanup_bound_covers_ordered_adapter_cleanup() -> None:
    assert SESSION_CLEANUP_TIMEOUT_S == 12.0


@pytest.mark.anyio
async def test_start_opens_provider_before_starting_microphone_and_audio_pump() -> None:
    events: list[str] = []
    gate = asyncio.Event()
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events, open_gate=gate)
    segmenter = FakeSegmenter()
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=segmenter,
    )

    starting = asyncio.create_task(session.start())
    await provider.open_entered.wait()

    assert microphone.start_calls == 0
    gate.set()
    await starting
    await microphone.frames_entered.wait()

    assert events[:2] == ["provider.open", "microphone.start"]
    await session.stop()


@pytest.mark.anyio
async def test_audio_pump_sends_each_segmenter_action_in_order() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events)
    segmenter = FakeSegmenter([AudioAppend(b"pcm"), AudioCommit()])
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=segmenter,
    )
    await session.start()

    microphone.emit(b"frame")
    await provider.wait_for_sent_count(2)

    assert segmenter.feed_calls == [b"frame"]
    assert provider.sent[:2] == [AudioAppend(b"pcm"), AudioCommit()]
    await session.stop()


@pytest.mark.anyio
async def test_audio_pump_applies_provider_backpressure_one_send_at_a_time() -> None:
    events: list[str] = []
    send_gate = asyncio.Event()
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events, send_gate=send_gate)
    segmenter = FakeSegmenter([AudioAppend(b"one"), AudioAppend(b"two"), AudioCommit()])
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=segmenter,
    )
    await session.start()

    microphone.emit(b"frame")
    await provider.send_entered.wait()

    assert provider.max_send_in_flight == 1
    assert provider.sent == [AudioAppend(b"one")]

    send_gate.set()
    await provider.wait_for_sent_count(3)
    assert provider.sent == [
        AudioAppend(b"one"),
        AudioAppend(b"two"),
        AudioCommit(),
    ]
    assert provider.max_send_in_flight == 1
    await session.stop()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "ending",
    [
        None,
        MicrophoneError("USB microphone stopped"),
    ],
)
async def test_receive_surfaces_clean_or_failed_audio_pump_end(
    ending: BaseException | None,
) -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
    )
    await session.start()

    microphone.emit(ending)

    with pytest.raises(CaptionRuntimeError, match="microphone audio stopped unexpectedly"):
        await session.receive()
    await session.stop()


@pytest.mark.anyio
async def test_receive_returns_provider_events_while_audio_pump_is_healthy() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
    )
    await session.start()
    event = TranscriptDelta(item_id="item-1", text="hello", commit_index=0)
    provider.emit(event)

    assert await session.receive() == event
    await session.stop()


@pytest.mark.anyio
async def test_stop_is_idempotent_and_orders_mic_clear_receive_cancel_provider() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events)
    segmenter = FakeSegmenter()
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=segmenter,
    )
    await session.start()
    receiving = asyncio.create_task(session.receive())
    await asyncio.wait_for(provider.receive_entered.wait(), timeout=0.5)

    await asyncio.gather(session.stop(), session.stop())
    with suppress(asyncio.CancelledError):
        await receiving

    assert microphone.close_calls == 1
    assert segmenter.stop_calls == 1
    assert sum(isinstance(action, AudioClear) for action in provider.sent) == 1
    assert provider.close_calls == 1
    assert events.index("microphone.close") < events.index("provider.clear")
    assert events.index("provider.clear") < events.index("provider.receive.cancel")
    assert events.index("provider.receive.cancel") < events.index("provider.close")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "failure_at",
    ["microphone_close", "provider_clear", "provider_close"],
)
async def test_stop_surfaces_sanitized_cleanup_failure_after_attempting_every_resource(
    failure_at: str,
) -> None:
    secret = "sk-private-cleanup-detail"
    events: list[str] = []
    microphone = FakeMicrophone(
        events,
        close_error=RuntimeError(secret) if failure_at == "microphone_close" else None,
    )
    provider = FakeProvider(
        events,
        clear_error=RuntimeError(secret) if failure_at == "provider_clear" else None,
        close_error=RuntimeError(secret) if failure_at == "provider_close" else None,
    )
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
    )
    await session.start()

    with pytest.raises(CaptionRuntimeError) as captured:
        await session.stop()

    assert str(captured.value) == "Unable to fully stop the caption session."
    assert secret not in str(captured.value)
    assert microphone.close_calls == 1
    assert sum(isinstance(action, AudioClear) for action in provider.sent) == 1
    assert provider.close_calls == 1
    assert events.index("microphone.close") < events.index("provider.clear")
    assert events.index("provider.clear") < events.index("provider.close")
    assert session.pending_task_count == 0


@pytest.mark.anyio
async def test_stop_does_not_send_a_queued_commit_after_stop_begins() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events)
    segmenter = FakeSegmenter([AudioAppend(b"pcm"), AudioCommit()])
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=segmenter,
    )
    await session.start()

    microphone.emit(b"frame")
    await session.stop()

    assert sum(isinstance(action, AudioCommit) for action in provider.sent) == 0
    assert sum(isinstance(action, AudioClear) for action in provider.sent) == 1


@pytest.mark.anyio
async def test_stop_drains_one_in_flight_append_before_clear_without_sending_commit() -> None:
    events: list[str] = []
    send_gate = asyncio.Event()
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events, send_gate=send_gate)
    segmenter = FakeSegmenter([AudioAppend(b"pcm"), AudioCommit()])
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=segmenter,
    )
    await session.start()
    microphone.emit(b"frame")
    await provider.send_entered.wait()

    stopping = asyncio.create_task(session.stop())
    await microphone.close_entered.wait()

    assert stopping.done() is False
    assert provider.sent == [AudioAppend(b"pcm")]

    send_gate.set()
    await stopping

    assert provider.sent == [AudioAppend(b"pcm"), AudioClear()]
    assert provider.send_cancellations == 0
    assert events.index("microphone.close") < events.index("provider.clear")
    assert events.index("provider.clear") < events.index("provider.close")


@pytest.mark.anyio
async def test_stop_cancels_a_stuck_send_after_the_bounded_drain_window() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events, send_gate=asyncio.Event())
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter([AudioAppend(b"pcm")]),
        pump_drain_timeout_s=0.001,
    )
    await session.start()
    microphone.emit(b"frame")
    await provider.send_entered.wait()

    await session.stop()

    assert provider.send_cancellations == 1
    assert provider.sent == [AudioAppend(b"pcm"), AudioClear()]
    assert provider.close_calls == 1


@pytest.mark.anyio
async def test_stop_accepts_close_fallback_when_cancelled_send_prevents_clear() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = CloseOnCancelledSendProvider(events, send_gate=asyncio.Event())
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter([AudioAppend(b"pcm")]),
        pump_drain_timeout_s=0.001,
    )
    await session.start()
    microphone.emit(b"frame")
    await provider.send_entered.wait()

    await session.stop()

    assert provider.send_cancellations == 1
    assert provider.close_calls == 1
    assert provider.closed is True
    assert provider.sent == [AudioAppend(b"pcm")]
    assert "provider.clear.after_close" in events
    assert session.pending_task_count == 0


@pytest.mark.anyio
async def test_stop_during_provider_open_interrupts_start_without_starting_mic() -> None:
    events: list[str] = []
    gate = asyncio.Event()
    microphone = FakeMicrophone(events)
    provider = FakeProvider(events, open_gate=gate)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
    )
    starting = asyncio.create_task(session.start())
    await provider.open_entered.wait()

    await session.stop()
    with suppress(asyncio.CancelledError, CaptionRuntimeError):
        await starting

    assert microphone.start_calls == 0
    assert provider.close_calls == 1
    assert events.index("microphone.close") < events.index("provider.clear")
    assert events.index("provider.clear") < events.index("provider.close")


@pytest.mark.anyio
@pytest.mark.parametrize("failure_at", ["provider", "microphone"])
async def test_start_failure_cleans_both_resources_and_redacts_details(
    failure_at: str,
) -> None:
    secret = "sk-never-show-this"
    events: list[str] = []
    microphone = FakeMicrophone(
        events,
        start_error=RuntimeError(secret) if failure_at == "microphone" else None,
    )
    provider = FakeProvider(
        events,
        open_error=RuntimeError(secret) if failure_at == "provider" else None,
    )
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
    )

    with pytest.raises(CaptionRuntimeError) as captured:
        await session.start()

    assert secret not in str(captured.value)
    assert secret not in repr(session)
    assert microphone.close_calls == 1
    assert provider.close_calls == 1
    assert sum(isinstance(action, AudioClear) for action in provider.sent) == 1


@pytest.mark.anyio
async def test_cancelling_stop_waits_for_cleanup_before_propagating_cancellation() -> None:
    events: list[str] = []
    close_gate = asyncio.Event()
    microphone = FakeMicrophone(events, close_gate=close_gate)
    provider = FakeProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
    )
    await session.start()

    stopping = asyncio.create_task(session.stop())
    await microphone.close_entered.wait()
    stopping.cancel()

    close_gate.set()
    with pytest.raises(asyncio.CancelledError):
        await stopping

    assert microphone.close_calls == 1
    assert provider.close_calls == 1
    assert session.pending_task_count == 0


class CancellationResistantMicrophone(FakeMicrophone):
    def __init__(self, events: list[str]) -> None:
        super().__init__(events)
        self.close_cancellations = 0
        self._never = asyncio.Event()

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("microphone.close")
        self.close_entered.set()
        try:
            await self._never.wait()
        except asyncio.CancelledError:
            self.close_cancellations += 1
            if self.close_cancellations == 1:
                await self._never.wait()
            raise


class ShieldedBoundedCloseProvider(FakeProvider):
    def __init__(self, events: list[str], *, child_duration_s: float) -> None:
        super().__init__(events)
        self.child_duration_s = child_duration_s
        self.close_cancellations = 0
        self.close_finished = asyncio.Event()

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("provider.close")
        child = asyncio.create_task(asyncio.sleep(self.child_duration_s))
        while not child.done():
            try:
                await asyncio.shield(child)
            except asyncio.CancelledError:
                self.close_cancellations += 1
        child.result()
        self.close_finished.set()


class CleanupConfirmedAfterCancellationMicrophone(FakeMicrophone):
    """Close finishes real cleanup before preserving caller cancellation."""

    def __init__(self, events: list[str]) -> None:
        super().__init__(events)
        self.cleanup_complete = False
        self.close_cancellations = 0
        self._never = asyncio.Event()

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("microphone.close")
        self.close_entered.set()
        try:
            await self._never.wait()
        except asyncio.CancelledError:
            self.close_cancellations += 1
            self._frames.put_nowait(None)
            self.cleanup_complete = True
            raise


class CleanupConfirmedAfterCancellationProvider(FakeProvider):
    """Close finishes real cleanup before preserving caller cancellation."""

    def __init__(self, events: list[str]) -> None:
        super().__init__(events)
        self.cleanup_complete = False
        self.close_cancellations = 0
        self._never = asyncio.Event()

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("provider.close")
        try:
            await self._never.wait()
        except asyncio.CancelledError:
            self.close_cancellations += 1
            self.cleanup_complete = True
            raise


class CancellationResistantProvider(FakeProvider):
    def __init__(self, events: list[str]) -> None:
        super().__init__(events)
        self.clear_entered = asyncio.Event()
        self.close_entered = asyncio.Event()
        self.receive_entered = asyncio.Event()
        self._never = asyncio.Event()
        self.operation_cancellations: dict[str, int] = {
            "clear": 0,
            "close": 0,
            "receive": 0,
        }

    async def _resist_once(self, operation: str) -> None:
        try:
            await self._never.wait()
        except asyncio.CancelledError:
            self.operation_cancellations[operation] += 1
            if self.operation_cancellations[operation] == 1:
                await self._never.wait()
            raise

    async def send(self, action: object) -> None:
        self.sent.append(action)
        if isinstance(action, AudioClear):
            self.events.append("provider.clear")
            self.clear_entered.set()
            await self._resist_once("clear")

    async def receive(self) -> TranscriptionEvent:
        self.receive_entered.set()
        await self._resist_once("receive")
        raise AssertionError("unreachable")

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("provider.close")
        self.close_entered.set()
        await self._resist_once("close")


@pytest.mark.anyio
async def test_total_cleanup_is_bounded_and_reaps_cooperative_owned_tasks() -> None:
    events: list[str] = []
    microphone = CancellationResistantMicrophone(events)
    provider = CancellationResistantProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
        cleanup_timeout_s=0.2,
        operation_timeout_s=0.02,
        control_operation_timeout_s=0.02,
    )
    await session.start()
    receiving = asyncio.create_task(session.receive())
    await asyncio.wait_for(provider.receive_entered.wait(), timeout=0.5)

    started_at = asyncio.get_running_loop().time()
    with pytest.raises(CaptionRuntimeError, match="Unable to fully stop"):
        await asyncio.wait_for(session.stop(), timeout=0.5)
    cleanup_elapsed = asyncio.get_running_loop().time() - started_at
    with suppress(asyncio.CancelledError):
        await receiving

    assert cleanup_elapsed < 0.35
    assert session.pending_task_count == 0
    assert microphone.close_cancellations >= 1
    assert provider.operation_cancellations == {
        "clear": 1,
        "close": 1,
        "receive": 1,
    }


@pytest.mark.anyio
async def test_cleanup_reaps_adapter_that_shields_its_bounded_child() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = ShieldedBoundedCloseProvider(
        events,
        child_duration_s=0.08,
    )
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
        cleanup_timeout_s=0.2,
        operation_timeout_s=0.02,
        control_operation_timeout_s=0.02,
    )
    await session.start()
    started_at = asyncio.get_running_loop().time()

    try:
        await asyncio.wait_for(session.stop(), timeout=0.4)
        cleanup_elapsed = asyncio.get_running_loop().time() - started_at

        assert cleanup_elapsed >= 0.07
        assert provider.close_cancellations >= 1
        assert provider.close_finished.is_set()
        assert session.pending_task_count == 0
    finally:
        await asyncio.wait_for(provider.close_finished.wait(), timeout=0.5)


@pytest.mark.anyio
async def test_stop_accepts_cancelled_microphone_close_after_confirmed_cleanup() -> None:
    events: list[str] = []
    microphone = CleanupConfirmedAfterCancellationMicrophone(events)
    provider = FakeProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
        cleanup_timeout_s=0.2,
        operation_timeout_s=0.02,
        control_operation_timeout_s=0.02,
    )
    await session.start()

    await session.stop()

    assert microphone.close_cancellations == 1
    assert microphone.cleanup_complete is True
    assert provider.close_calls == 1
    assert session.pending_task_count == 0


@pytest.mark.anyio
async def test_stop_accepts_cancelled_provider_close_after_confirmed_cleanup() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = CleanupConfirmedAfterCancellationProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
        cleanup_timeout_s=0.2,
        operation_timeout_s=0.02,
        control_operation_timeout_s=0.02,
    )
    await session.start()

    await session.stop()

    assert microphone.close_calls == 1
    assert provider.close_cancellations == 1
    assert provider.cleanup_complete is True
    assert session.pending_task_count == 0


@pytest.mark.anyio
async def test_controller_stop_stays_bounded_with_real_session_hung_io() -> None:
    events: list[str] = []
    microphone = CancellationResistantMicrophone(events)
    provider = CancellationResistantProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
        cleanup_timeout_s=0.2,
        operation_timeout_s=0.02,
        control_operation_timeout_s=0.02,
    )
    controller = CaptionController(
        hub=SensorHub(),
        session_factory=lambda: session,
        cleanup_timeout_s=0.8,
    )
    await controller.startup()
    await controller.set_listening(True)
    await asyncio.wait_for(provider.receive_entered.wait(), timeout=0.5)

    with pytest.raises(CaptionControllerError) as captured:
        await asyncio.wait_for(controller.set_listening(False), timeout=1.1)

    snapshot = await controller.current_snapshot()
    assert captured.value.code == "caption_stop_failed"
    assert captured.value.message == "Unable to stop caption listening."
    assert snapshot.status == "error"
    assert snapshot.available is False
    assert snapshot.enabled is False
    assert snapshot.last_error == "Unable to stop caption listening."
    assert controller.worker_running is False
    assert session.pending_task_count == 0
    await controller.shutdown()


class CloseInterruptedOpenProvider(FakeProvider):
    def __init__(self, events: list[str]) -> None:
        super().__init__(events)
        self._close_requested = asyncio.Event()

    async def open(self) -> None:
        self.open_calls += 1
        self.events.append("provider.open")
        self.open_entered.set()
        try:
            await self._close_requested.wait()
        except asyncio.CancelledError:
            await self._close_requested.wait()

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("provider.close")
        self._close_requested.set()


@pytest.mark.anyio
async def test_clear_attempt_precedes_close_that_interrupts_provider_open() -> None:
    events: list[str] = []
    microphone = FakeMicrophone(events)
    provider = CloseInterruptedOpenProvider(events)
    session = R4CaptionSession(
        microphone=microphone,
        provider=provider,
        segmenter=FakeSegmenter(),
    )
    starting = asyncio.create_task(session.start())
    await asyncio.wait_for(provider.open_entered.wait(), timeout=0.5)

    await asyncio.wait_for(session.stop(), timeout=0.5)
    with suppress(asyncio.CancelledError, CaptionRuntimeError):
        await starting

    assert microphone.start_calls == 0
    assert events.index("microphone.close") < events.index("provider.clear")
    assert events.index("provider.clear") < events.index("provider.close")
