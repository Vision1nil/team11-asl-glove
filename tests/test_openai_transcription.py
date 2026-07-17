import asyncio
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


def session_for(
    connector: FakeConnector,
    *,
    api_key: str = API_KEY,
    model: str = "gpt-realtime-whisper",
    delay: str = "low",
    ready_timeout_s: float = 1.0,
) -> OpenAITranscriptionSession:
    return OpenAITranscriptionSession(
        api_key=api_key,
        model=model,
        delay=delay,
        connector=connector,
        ready_timeout_s=ready_timeout_s,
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
            "wss://api.openai.com/v1/realtime?model=gpt-realtime-whisper",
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
async def test_open_url_encodes_a_configured_model_name() -> None:
    websocket = FakeWebSocket()
    connector = FakeConnector(websocket)
    session = session_for(connector, model="future model/preview")

    await open_ready(session, websocket)

    assert connector.calls[0][0] == (
        "wss://api.openai.com/v1/realtime?model=future+model%2Fpreview"
    )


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
async def test_close_is_idempotent() -> None:
    websocket = FakeWebSocket()
    session = session_for(FakeConnector(websocket))
    await open_ready(session, websocket)

    await session.close()
    await session.close()

    assert websocket.close_calls == 1
    assert session.ready is False
