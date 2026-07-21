import asyncio
import gc
import json
from typing import Any

import pytest

from asl_glove.audio import AudioAppend, AudioClear, AudioCommit
from asl_glove.openai_transcription import (
    OpenAITranscriptionSession,
    ProviderError,
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptionItemRegistered,
)

API_KEY = "sk-test-super-secret-value"


class FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.sent_event = asyncio.Event()
        self.incoming: asyncio.Queue[str | bytes | BaseException] = asyncio.Queue()
        self.close_calls = 0
        self.closed = False
        self.send_error: BaseException | None = None

    async def send(self, message: str) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(message)
        self.sent_event.set()

    async def recv(self) -> str | bytes:
        message = await self.incoming.get()
        if isinstance(message, BaseException):
            raise message
        return message

    async def close(self) -> None:
        self.close_calls += 1
        self.closed = True

    def feed(self, event: object) -> None:
        self.incoming.put_nowait(json.dumps(event))

    def feed_raw(self, payload: str | bytes) -> None:
        self.incoming.put_nowait(payload)


class FakeConnector:
    def __init__(
        self,
        websocket: FakeWebSocket | None = None,
        *,
        error: BaseException | None = None,
    ) -> None:
        self.websocket = websocket
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, url: str, **kwargs: Any) -> FakeWebSocket:
        self.calls.append((url, kwargs))
        if self.error is not None:
            raise self.error
        assert self.websocket is not None
        return self.websocket


class GatedConnector:
    def __init__(
        self,
        websocket: FakeWebSocket | None = None,
        *,
        suppress_cancellation: bool = False,
    ) -> None:
        self.websocket = websocket
        self.suppress_cancellation = suppress_cancellation
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def __call__(self, url: str, **kwargs: Any) -> FakeWebSocket:
        del url, kwargs
        self.calls += 1
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            if not self.suppress_cancellation:
                raise
            await self.release.wait()
        assert self.websocket is not None
        return self.websocket


class AbortableHangingCloseWebSocket(FakeWebSocket):
    class Transport:
        def __init__(self, release: asyncio.Event) -> None:
            self.release = release
            self.abort_calls = 0

        def abort(self) -> None:
            self.abort_calls += 1
            self.release.set()

    def __init__(self) -> None:
        super().__init__()
        self.close_started = asyncio.Event()
        self.close_cancelled = asyncio.Event()
        self.close_release = asyncio.Event()
        self.transport = self.Transport(self.close_release)

    async def close(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        try:
            await self.close_release.wait()
        except asyncio.CancelledError:
            self.close_cancelled.set()
            raise
        self.closed = True


class CancellableHangingCloseWebSocket(FakeWebSocket):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = asyncio.Event()
        self.close_cancelled = asyncio.Event()
        self.hang_on_close = True

    async def close(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        if not self.hang_on_close:
            self.closed = True
            return
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.close_cancelled.set()
            raise


def session_for(
    connector: Any,
    *,
    api_key: str = API_KEY,
    model: str = "gpt-realtime-whisper",
    delay: str = "low",
    ready_timeout_s: float = 1.0,
    close_timeout_s: float = 1.0,
    item_tracking_limit: int = 256,
) -> OpenAITranscriptionSession:
    return OpenAITranscriptionSession(
        api_key=api_key,
        model=model,
        delay=delay,
        connector=connector,
        ready_timeout_s=ready_timeout_s,
        close_timeout_s=close_timeout_s,
        item_tracking_limit=item_tracking_limit,
    )


async def open_ready(
    session: OpenAITranscriptionSession,
    websocket: FakeWebSocket,
) -> None:
    websocket.feed({"type": "session.updated"})
    await session.open()


@pytest.mark.anyio
async def test_open_sends_exact_server_side_transcription_configuration() -> None:
    websocket = FakeWebSocket()
    connector = FakeConnector(websocket)
    session = session_for(
        connector,
        model="gpt-realtime-whisper",
        delay="minimal",
    )

    await open_ready(session, websocket)

    assert connector.calls == [
        (
            "wss://api.openai.com/v1/realtime?intent=transcription",
            {"additional_headers": {"Authorization": f"Bearer {API_KEY}"}},
        )
    ]
    assert json.loads(websocket.sent[0]) == {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24_000},
                    "transcription": {
                        "model": "gpt-realtime-whisper",
                        "language": "en",
                        "delay": "minimal",
                    },
                    "turn_detection": None,
                }
            },
        },
    }
    assert session.ready is True


@pytest.mark.anyio
async def test_open_keeps_the_model_out_of_the_transcription_connection_query() -> None:
    websocket = FakeWebSocket()
    connector = FakeConnector(websocket)
    session = session_for(connector, model="future model/preview")

    await open_ready(session, websocket)

    assert connector.calls[0][0] == ("wss://api.openai.com/v1/realtime?intent=transcription")


@pytest.mark.anyio
async def test_open_waits_for_session_updated_and_ignores_session_created() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(websocket.sent_event.wait(), timeout=0.2)

    assert open_task.done() is False
    assert session.ready is False

    websocket.feed({"type": "session.created", "session": {"id": "session-1"}})
    await asyncio.sleep(0)
    assert open_task.done() is False

    websocket.feed({"type": "session.updated", "session": {"id": "session-1"}})
    await asyncio.wait_for(open_task, timeout=0.2)
    assert session.ready is True


@pytest.mark.anyio
async def test_send_maps_audio_actions_to_realtime_protocol_messages() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)

    await session.send(AudioAppend(b"\x00\x01\xfe\xff"))
    await session.send(AudioCommit())
    await session.send(AudioClear())

    assert [json.loads(message) for message in websocket.sent[1:]] == [
        {"type": "input_audio_buffer.append", "audio": "AAH+/w=="},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.clear"},
    ]


@pytest.mark.anyio
async def test_receive_registers_committed_item_ids_in_provider_commit_order() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)
    websocket.feed({"type": "input_audio_buffer.committed", "item_id": "item-a"})
    websocket.feed({"type": "input_audio_buffer.committed", "item_id": "item-b"})

    assert await session.receive() == TranscriptionItemRegistered(
        item_id="item-a",
        commit_index=0,
    )
    assert await session.receive() == TranscriptionItemRegistered(
        item_id="item-b",
        commit_index=1,
    )


@pytest.mark.anyio
async def test_receive_preserves_item_correlation_when_transcripts_arrive_out_of_order() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)
    websocket.feed({"type": "input_audio_buffer.committed", "item_id": "item-a"})
    websocket.feed({"type": "input_audio_buffer.committed", "item_id": "item-b"})
    await session.receive()
    await session.receive()
    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": "item-b",
            "delta": "second",
        }
    )
    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item-a",
            "transcript": "first",
        }
    )

    assert await session.receive() == TranscriptDelta(
        item_id="item-b",
        text="second",
        commit_index=1,
    )
    assert await session.receive() == TranscriptCompleted(
        item_id="item-a",
        text="first",
        commit_index=0,
    )


@pytest.mark.anyio
async def test_item_tracking_is_bounded_and_completed_ids_are_released() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket), item_tracking_limit=8)
    await open_ready(session, websocket)

    for index in range(240):
        websocket.feed(
            {
                "type": "input_audio_buffer.committed",
                "item_id": f"item-{index}",
            }
        )
        assert await session.receive() == TranscriptionItemRegistered(
            item_id=f"item-{index}",
            commit_index=index,
        )
        assert session.tracked_item_count <= 8

    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item-239",
            "transcript": "latest",
        }
    )
    assert await session.receive() == TranscriptCompleted(
        item_id="item-239",
        text="latest",
        commit_index=239,
    )
    assert session.tracked_item_count == 7

    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item-238",
            "transcript": "   ",
        }
    )
    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": "item-237",
            "delta": "still tracked",
        }
    )
    assert await session.receive() == TranscriptDelta(
        item_id="item-237",
        text="still tracked",
        commit_index=237,
    )
    assert session.tracked_item_count == 6

    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": "item-0",
            "delta": "evicted",
        }
    )
    assert await session.receive() == TranscriptDelta(
        item_id="item-0",
        text="evicted",
        commit_index=None,
    )


@pytest.mark.anyio
async def test_receive_ignores_unknown_malformed_and_empty_transcript_events() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)
    websocket.feed({"type": "future.safe.event", "secret": API_KEY})
    websocket.feed_raw("{not-json")
    websocket.feed_raw(json.dumps(["not", "an", "event"]))
    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item-blank",
            "transcript": "   ",
        }
    )
    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": "item-live",
            "delta": "hello",
        }
    )

    assert await session.receive() == TranscriptDelta(
        item_id="item-live",
        text="hello",
        commit_index=None,
    )


@pytest.mark.anyio
async def test_receive_redacts_the_api_key_from_public_events() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)
    provider_item_id = f"item-{API_KEY}"
    websocket.feed(
        {
            "type": "input_audio_buffer.committed",
            "item_id": provider_item_id,
        }
    )
    websocket.feed(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": provider_item_id,
            "transcript": f"never expose {API_KEY}",
        }
    )

    registered = await session.receive()
    completed = await session.receive()

    assert API_KEY not in repr(registered)
    assert API_KEY not in repr(completed)
    assert "[redacted]" in repr(registered)
    assert "[redacted]" in repr(completed)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (
            {
                "type": "error",
                "error": {
                    "code": "invalid_api_key",
                    "message": f"Invalid API key: {API_KEY}",
                },
            },
            "authentication",
        ),
        (
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "item_id": "item-a",
                "error": {
                    "code": "insufficient_quota",
                    "message": f"Quota exhausted for bearer {API_KEY}",
                },
            },
            "quota",
        ),
    ],
)
async def test_provider_failure_events_raise_safe_actionable_errors(
    event: dict[str, object],
    expected: str,
) -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)
    websocket.feed(event)

    with pytest.raises(ProviderError) as caught:
        await session.receive()

    rendered = f"{caught.value!r} {caught.value}"
    assert expected in rendered.lower()
    assert API_KEY not in rendered
    assert caught.value.__context__ is None
    assert websocket.closed is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError(f"401 unauthorized key={API_KEY}"), "authentication"),
        (RuntimeError(f"429 insufficient_quota key={API_KEY}"), "quota"),
        (OSError(f"network unreachable token={API_KEY}"), "network"),
    ],
)
async def test_connection_failures_are_sanitized_actionable_and_not_retried(
    error: BaseException,
    expected: str,
) -> None:
    connector = FakeConnector(error=error)
    session = session_for(connector)

    with pytest.raises(ProviderError) as caught:
        await session.open()

    rendered = f"{caught.value!r} {caught.value} {session!r}"
    assert expected in rendered.lower()
    assert API_KEY not in rendered
    assert caught.value.__context__ is None
    assert len(connector.calls) == 1
    assert session.ready is False


@pytest.mark.anyio
async def test_session_confirmation_timeout_closes_the_socket_without_retrying() -> None:
    websocket = FakeWebSocket()
    connector = FakeConnector(websocket)
    session = session_for(connector, ready_timeout_s=0.01)

    with pytest.raises(ProviderError, match="confirm"):
        await session.open()

    assert len(connector.calls) == 1
    assert websocket.closed is True
    assert session.ready is False


@pytest.mark.anyio
async def test_send_failure_is_sanitized_and_closes_the_socket() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)
    websocket.send_error = RuntimeError(f"socket failed with bearer {API_KEY}")

    with pytest.raises(ProviderError) as caught:
        await session.send(AudioCommit())

    rendered = f"{caught.value!r} {caught.value}"
    assert API_KEY not in rendered
    assert caught.value.__context__ is None
    assert websocket.closed is True


@pytest.mark.anyio
async def test_cancelling_open_while_waiting_for_configuration_closes_the_socket() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(websocket.sent_event.wait(), timeout=0.2)

    open_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await open_task

    assert websocket.closed is True
    assert session.ready is False


@pytest.mark.anyio
async def test_cancelling_receive_closes_the_socket_and_preserves_cancellation() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)
    receive_task = asyncio.create_task(session.receive())
    await asyncio.sleep(0)

    receive_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await receive_task

    assert websocket.closed is True
    assert session.ready is False


@pytest.mark.anyio
async def test_cancelled_close_finishes_bounded_abort_cleanup_before_propagating() -> None:
    websocket = AbortableHangingCloseWebSocket()
    session = session_for(
        FakeConnector(websocket),
        close_timeout_s=0.01,
    )
    await open_ready(session, websocket)
    assert session.cleanup_complete is False
    close_task = asyncio.create_task(session.close())
    await asyncio.wait_for(websocket.close_started.wait(), timeout=0.2)

    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(close_task, timeout=0.2)

    assert websocket.transport.abort_calls == 1
    assert websocket.close_cancelled.is_set()
    assert session.ready is False
    assert session._websocket is None
    assert session._closing_task is None
    assert session.cleanup_complete is True


@pytest.mark.anyio
async def test_close_timeout_retains_handle_when_no_abort_fallback_exists() -> None:
    websocket = CancellableHangingCloseWebSocket()
    connector = FakeConnector(websocket)
    session = session_for(
        connector,
        ready_timeout_s=0.01,
        close_timeout_s=0.01,
    )
    await open_ready(session, websocket)

    await asyncio.wait_for(session.close(), timeout=0.2)

    assert websocket.close_calls == 1
    assert websocket.close_cancelled.is_set()
    assert session._websocket is websocket
    assert session._socket_close_task is None
    assert session.cleanup_complete is False
    with pytest.raises(ProviderError, match="cleanup"):
        await session.open()
    assert len(connector.calls) == 1


@pytest.mark.anyio
async def test_close_promptly_cancels_a_hanging_connector() -> None:
    connector = GatedConnector()
    session = session_for(connector, close_timeout_s=0.02)
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(connector.started.wait(), timeout=0.2)

    await asyncio.wait_for(session.close(), timeout=0.2)

    with pytest.raises(asyncio.CancelledError):
        await open_task
    assert connector.cancelled.is_set()
    assert session.ready is False
    assert session._opening_task is None
    assert session._closing_task is None


@pytest.mark.anyio
async def test_close_is_bounded_when_connector_suppresses_cancellation() -> None:
    websocket = FakeWebSocket()
    connector = GatedConnector(websocket, suppress_cancellation=True)
    session = session_for(connector, close_timeout_s=0.01)
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(connector.started.wait(), timeout=0.2)
    close_task = asyncio.create_task(session.close())
    await asyncio.wait_for(connector.cancelled.wait(), timeout=0.2)

    done, _ = await asyncio.wait({close_task}, timeout=0.05)
    close_was_bounded = close_task in done
    opener_remained_tracked = session._opening_task is not None
    connector.release.set()
    await asyncio.wait_for(close_task, timeout=0.2)
    with pytest.raises(ProviderError, match="stopped"):
        await asyncio.wait_for(open_task, timeout=0.2)

    assert close_was_bounded is True
    assert opener_remained_tracked is True
    assert websocket.close_calls == 1
    assert session._opening_task is None
    assert session._closing_task is None
    assert session._websocket is None


@pytest.mark.anyio
async def test_cancelled_public_open_reaps_late_internal_failure() -> None:
    websocket = FakeWebSocket()
    connector = GatedConnector(websocket, suppress_cancellation=True)
    session = session_for(connector, close_timeout_s=0.01)
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    unhandled_contexts: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: unhandled_contexts.append(context))
    open_task = asyncio.create_task(session.open())

    try:
        await asyncio.wait_for(connector.started.wait(), timeout=0.2)
        open_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(open_task, timeout=0.2)
        assert session._opening_task is not None

        connector.release.set()
        for _ in range(100):
            if session._opening_task is None:
                break
            await asyncio.sleep(0)
        assert session._opening_task is None
        gc.collect()
        await asyncio.sleep(0)

        assert unhandled_contexts == []
        assert websocket.close_calls == 1
        assert session._websocket is None
    finally:
        connector.release.set()
        loop.set_exception_handler(previous_handler)


@pytest.mark.anyio
async def test_late_failed_socket_is_retained_until_a_new_close_retries_it() -> None:
    websocket = CancellableHangingCloseWebSocket()
    connector = GatedConnector(websocket, suppress_cancellation=True)
    session = session_for(connector, close_timeout_s=0.01)
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(connector.started.wait(), timeout=0.2)
    close_task = asyncio.create_task(session.close())
    await asyncio.wait_for(connector.cancelled.wait(), timeout=0.2)

    done, _ = await asyncio.wait({close_task}, timeout=0.05)
    close_was_bounded = close_task in done
    connector.release.set()
    with pytest.raises(ProviderError, match="stopped"):
        await asyncio.wait_for(open_task, timeout=0.2)
    await asyncio.wait_for(close_task, timeout=0.2)

    assert close_was_bounded is True
    assert websocket.close_calls == 1
    assert session._websocket is websocket
    with pytest.raises(ProviderError, match="cleanup"):
        await session.open()

    websocket.hang_on_close = False
    await asyncio.wait_for(session.close(), timeout=0.2)

    assert websocket.close_calls == 2
    assert session._websocket is None
    assert session._opening_task is None
    assert session._closing_task is None


@pytest.mark.anyio
async def test_explicit_close_owns_one_configuration_socket_close_attempt() -> None:
    websocket = CancellableHangingCloseWebSocket()
    session = session_for(
        FakeConnector(websocket),
        close_timeout_s=0.01,
    )
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(websocket.sent_event.wait(), timeout=0.2)

    await asyncio.wait_for(session.close(), timeout=0.2)

    with pytest.raises(asyncio.CancelledError):
        await open_task
    assert websocket.close_calls == 1
    assert session._websocket is websocket
    assert session._opening_task is None
    assert session._closing_task is None


@pytest.mark.anyio
async def test_close_during_session_configuration_closes_the_socket_exactly_once() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket), close_timeout_s=0.02)
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(websocket.sent_event.wait(), timeout=0.2)

    await asyncio.wait_for(session.close(), timeout=0.2)

    with pytest.raises(asyncio.CancelledError):
        await open_task
    assert websocket.close_calls == 1
    assert session.ready is False
    assert session._websocket is None
    assert session._opening_task is None
    assert session._closing_task is None


@pytest.mark.anyio
async def test_socket_returned_after_close_race_is_closed_exactly_once() -> None:
    websocket = FakeWebSocket()
    connector = GatedConnector(websocket, suppress_cancellation=True)
    session = session_for(connector, close_timeout_s=0.02)
    open_task = asyncio.create_task(session.open())
    await asyncio.wait_for(connector.started.wait(), timeout=0.2)
    close_task = asyncio.create_task(session.close())
    await asyncio.wait_for(connector.cancelled.wait(), timeout=0.2)

    connector.release.set()
    await asyncio.wait_for(close_task, timeout=0.2)

    with pytest.raises(ProviderError, match="stopped"):
        await open_task
    assert websocket.close_calls == 1
    assert session.ready is False
    assert session._websocket is None
    assert session._opening_task is None
    assert session._closing_task is None


@pytest.mark.anyio
async def test_session_can_reopen_cleanly_after_close() -> None:
    first = FakeWebSocket()
    second = FakeWebSocket()
    sockets = iter((first, second))
    connector_calls = 0

    async def connector(url: str, **kwargs: Any) -> FakeWebSocket:
        nonlocal connector_calls
        del url, kwargs
        connector_calls += 1
        return next(sockets)

    session = session_for(connector)
    first.feed({"type": "session.updated"})
    await session.open()
    await session.close()
    second.feed({"type": "session.updated"})
    await session.open()

    assert connector_calls == 2
    assert first.close_calls == 1
    assert second.close_calls == 0
    assert session.ready is True


@pytest.mark.anyio
async def test_close_is_idempotent() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)

    await session.close()
    await session.close()

    assert websocket.close_calls == 1
    assert session.ready is False
