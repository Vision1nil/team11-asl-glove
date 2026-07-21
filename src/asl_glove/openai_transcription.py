"""Bounded OpenAI Realtime transcription transport for the R4 caption service.

The controller-facing lifecycle is intentionally small:

1. construct a session with the server-side API key;
2. await :meth:`OpenAITranscriptionSession.open` before opening the microphone;
3. pass ``AudioAppend``, ``AudioCommit``, and ``AudioClear`` actions to
   :meth:`OpenAITranscriptionSession.send`;
4. consume item-keyed semantic events from
   :meth:`OpenAITranscriptionSession.receive`; and
5. always await :meth:`OpenAITranscriptionSession.close`.

No key or raw provider exception is exposed through the public event or error
types. The transport performs one connection attempt and bounds the
configuration handshake instead of silently retrying forever.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import math
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Protocol, TypeAlias
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from websockets.asyncio.client import connect as websocket_connect

from asl_glove.audio import AudioAction, AudioAppend, AudioClear, AudioCommit

DEFAULT_REALTIME_URL = "wss://api.openai.com/v1/realtime"
DEFAULT_MODEL = "gpt-realtime-whisper"
SAMPLE_RATE = 24_000


class ProviderError(RuntimeError):
    """A bounded, credential-safe OpenAI failure suitable for public state."""


@dataclass(frozen=True, slots=True)
class TranscriptionItemRegistered:
    """A provider item ID registered in authoritative audio commit order."""

    item_id: str
    commit_index: int


@dataclass(frozen=True, slots=True)
class TranscriptDelta:
    """One item-keyed incremental transcript fragment."""

    item_id: str
    text: str
    commit_index: int | None


@dataclass(frozen=True, slots=True)
class TranscriptCompleted:
    """One nonblank item-keyed final transcript."""

    item_id: str
    text: str
    commit_index: int | None


TranscriptionEvent: TypeAlias = TranscriptionItemRegistered | TranscriptDelta | TranscriptCompleted


class _WebSocket(Protocol):
    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes: ...

    async def close(self) -> None: ...


Connector: TypeAlias = Callable[..., Awaitable[_WebSocket]]

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(authorization|api[\s_-]?key|access[\s_-]?token|token|password|secret)"
    r"\b\s*[:=]?\s*(?:bearer\s+)?\S+"
)
_OPENAI_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]+\b")
_AUTH_MARKERS = (
    "401",
    "403",
    "auth",
    "invalid_api_key",
    "incorrect_api_key",
    "unauthorized",
)
_QUOTA_MARKERS = (
    "429",
    "quota",
    "rate_limit",
    "rate limit",
    "billing",
)
_NETWORK_MARKERS = (
    "network",
    "connection",
    "connect",
    "dns",
    "socket",
    "unreachable",
)


def _nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be blank")
    if "\x00" in value:
        raise ValueError(f"{name} contains an invalid character")
    return value.strip()


def _transcription_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    query = [
        (name, value) for name, value in parse_qsl(parts.query) if name not in {"intent", "model"}
    ]
    query.append(("intent", "transcription"))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def _safe_diagnostic(value: object, api_key: str, *, limit: int = 240) -> str:
    text = _redact_key(str(value), api_key)
    text = _SECRET_ASSIGNMENT.sub(r"\1=[redacted]", text)
    text = " ".join(text.split())
    if len(text) > limit:
        return f"{text[:limit].rstrip()}..."
    return text


def _redact_key(value: str, api_key: str) -> str:
    return _OPENAI_KEY.sub("[redacted]", value.replace(api_key, "[redacted]"))


def _status_code(exc: Exception) -> int | None:
    direct = getattr(exc, "status_code", None)
    if isinstance(direct, int):
        return direct
    response = getattr(exc, "response", None)
    for name in ("status_code", "status"):
        value = getattr(response, name, None)
        if isinstance(value, int):
            return value
    return None


def _classified_error(
    *,
    descriptor: str,
    api_key: str,
    network_default: bool = False,
) -> ProviderError:
    lowered = descriptor.lower()
    if any(marker in lowered for marker in _AUTH_MARKERS):
        headline = "OpenAI authentication failed. Check OPENAI_API_KEY."
    elif any(marker in lowered for marker in _QUOTA_MARKERS):
        headline = "OpenAI quota or rate limit reached. Check billing or retry shortly."
    elif network_default or any(marker in lowered for marker in _NETWORK_MARKERS):
        headline = "OpenAI network connection failed. Check the R4 Wi-Fi connection."
    else:
        headline = "OpenAI transcription is unavailable."

    detail = _safe_diagnostic(descriptor, api_key)
    if not detail:
        return ProviderError(headline)
    return ProviderError(f"{headline} Provider detail: {detail}")


def _exception_error(exc: Exception, api_key: str) -> ProviderError:
    status = _status_code(exc)
    descriptor = f"{status or ''} {type(exc).__name__}: {exc}".strip()
    return _classified_error(
        descriptor=descriptor,
        api_key=api_key,
        network_default=isinstance(exc, (ConnectionError, OSError, TimeoutError)),
    )


def _provider_event_error(
    event: Mapping[str, object],
    api_key: str,
) -> ProviderError:
    details = event.get("error")
    if isinstance(details, Mapping):
        code = details.get("code") or details.get("type") or ""
        message = details.get("message") or ""
        descriptor = f"{code}: {message}".strip(": ")
    else:
        descriptor = str(details or event.get("type") or "provider failure")
    return _classified_error(descriptor=descriptor, api_key=api_key)


def _decode_event(payload: str | bytes) -> dict[str, object] | None:
    try:
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8")
        event = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        return None
    return event


def _item_id(event: Mapping[str, object]) -> str | None:
    value = event.get("item_id")
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def _reap_task_result(task: asyncio.Task[None]) -> None:
    """Observe a detached task result without logging or changing its outcome."""

    with suppress(asyncio.CancelledError, Exception):
        task.result()


class OpenAITranscriptionSession:
    """One reusable, explicitly managed OpenAI Realtime transcription session."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        language: str = "en",
        delay: str = "low",
        base_url: str = DEFAULT_REALTIME_URL,
        connector: Connector = websocket_connect,
        ready_timeout_s: float = 10.0,
        close_timeout_s: float = 1.0,
        item_tracking_limit: int = 256,
    ) -> None:
        self._api_key = _nonblank("api_key", api_key)
        self._model = _nonblank("model", model)
        self._language = _nonblank("language", language)
        self._delay = _nonblank("delay", delay)
        self._base_url = _nonblank("base_url", base_url)
        if (
            isinstance(ready_timeout_s, bool)
            or not isinstance(ready_timeout_s, (int, float))
            or not math.isfinite(ready_timeout_s)
            or ready_timeout_s <= 0
        ):
            raise ValueError("ready_timeout_s must be positive")
        self._ready_timeout_s = float(ready_timeout_s)
        if (
            isinstance(close_timeout_s, bool)
            or not isinstance(close_timeout_s, (int, float))
            or not math.isfinite(close_timeout_s)
            or close_timeout_s <= 0
        ):
            raise ValueError("close_timeout_s must be positive")
        if (
            isinstance(item_tracking_limit, bool)
            or not isinstance(item_tracking_limit, int)
            or item_tracking_limit <= 0
        ):
            raise ValueError("item_tracking_limit must be positive")
        self._close_timeout_s = float(close_timeout_s)
        self._item_tracking_limit = item_tracking_limit
        self._connector = connector
        self._websocket: _WebSocket | None = None
        self._retained_websockets: list[_WebSocket] = []
        self._ready = False
        self._commit_indexes: OrderedDict[str, int] = OrderedDict()
        self._next_commit_index = 0
        self._lifecycle_lock = asyncio.Lock()
        self._generation = 0
        self._opening_task: asyncio.Task[None] | None = None
        self._opening_generation: int | None = None
        self._closing_task: asyncio.Task[None] | None = None
        self._socket_close_websocket: _WebSocket | None = None
        self._socket_close_task: asyncio.Task[None] | None = None
        self._close_attempts: dict[tuple[int, int], bool | None] = {}

    def __repr__(self) -> str:
        return f"<{type(self).__name__} ready={self._ready}>"

    @property
    def ready(self) -> bool:
        """Whether OpenAI has acknowledged the transcription configuration."""

        return self._ready

    @property
    def tracked_item_count(self) -> int:
        """Number of recent committed item IDs retained for event correlation."""

        return len(self._commit_indexes)

    @property
    def cleanup_complete(self) -> bool:
        """Whether no provider socket or lifecycle operation remains active."""

        return (
            not self._ready
            and self._websocket is None
            and not self._retained_websockets
            and (self._opening_task is None or self._opening_task.done())
            and (self._closing_task is None or self._closing_task.done())
            and (self._socket_close_task is None or self._socket_close_task.done())
        )

    async def open(self) -> None:
        """Open or reuse one session without holding the state lock over I/O.

        The operation does not return until OpenAI sends ``session.updated``.
        A concurrent :meth:`close` cancels this handshake and owns its cleanup.
        After a completed close, the same object can be opened again.
        """

        while True:
            async with self._lifecycle_lock:
                if self._ready:
                    return
                closing_task = self._closing_task
                if closing_task is None:
                    if (
                        self._websocket is not None or self._retained_websockets
                    ) and self._opening_task is None:
                        raise ProviderError(
                            "The previous OpenAI socket cleanup has not completed. "
                            "Call close again before reopening."
                        )
                    opening_task = self._opening_task
                    if opening_task is not None and self._opening_generation != self._generation:
                        raise ProviderError(
                            "The previous OpenAI opening operation is still stopping. "
                            "Wait for its bounded cleanup before reopening."
                        )
                    if opening_task is None:
                        self._close_attempts.clear()
                        opening_task = asyncio.create_task(
                            self._open_once(self._generation),
                            name="openai-transcription-open",
                        )
                        opening_task.add_done_callback(_reap_task_result)
                        self._opening_task = opening_task
                        self._opening_generation = self._generation
                else:
                    opening_task = None

            if closing_task is not None:
                await asyncio.shield(closing_task)
                continue

            assert opening_task is not None
            try:
                await asyncio.shield(opening_task)
                return
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    await self.close()
                raise

    async def send(self, action: AudioAction) -> None:
        """Send one segmentation action after the session is ready."""

        if not self._ready or self._websocket is None:
            raise ProviderError("The OpenAI transcription session is not ready.")

        if isinstance(action, AudioAppend):
            payload = {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(action.data).decode("ascii"),
            }
        elif isinstance(action, AudioCommit):
            payload = {"type": "input_audio_buffer.commit"}
        elif isinstance(action, AudioClear):
            payload = {"type": "input_audio_buffer.clear"}
        else:
            raise TypeError(f"Unsupported audio action: {type(action).__name__}")

        failure: ProviderError | None = None
        cancelled = False
        try:
            await self._send_payload(payload)
        except asyncio.CancelledError:
            cancelled = True
        except ProviderError as exc:
            failure = exc
        if cancelled:
            await self.close()
            raise asyncio.CancelledError
        if failure is not None:
            await self.close()
            raise failure

    async def receive(self) -> TranscriptionEvent:
        """Wait for the next useful item-keyed semantic transcription event."""

        if not self._ready or self._websocket is None:
            raise ProviderError("The OpenAI transcription session is not ready.")

        while True:
            failure: ProviderError | None = None
            cancelled = False
            try:
                payload = await self._receive_payload()
            except asyncio.CancelledError:
                cancelled = True
                payload = None
            except ProviderError as exc:
                failure = exc
                payload = None
            if cancelled:
                await self.close()
                raise asyncio.CancelledError
            if failure is not None:
                await self.close()
                raise failure
            if payload is None:
                continue

            event_type = payload["type"]
            if event_type in {
                "error",
                "conversation.item.input_audio_transcription.failed",
            }:
                failure = _provider_event_error(payload, self._api_key)
                await self.close()
                raise failure

            item_id = _item_id(payload)
            if event_type == "input_audio_buffer.committed" and item_id is not None:
                commit_index = self._commit_indexes.get(item_id)
                if commit_index is None:
                    while len(self._commit_indexes) >= self._item_tracking_limit:
                        self._commit_indexes.popitem(last=False)
                    commit_index = self._next_commit_index
                    self._next_commit_index += 1
                    self._commit_indexes[item_id] = commit_index
                else:
                    self._commit_indexes.move_to_end(item_id)
                return TranscriptionItemRegistered(
                    item_id=_redact_key(item_id, self._api_key),
                    commit_index=commit_index,
                )

            if (
                event_type == "conversation.item.input_audio_transcription.delta"
                and item_id is not None
            ):
                delta = payload.get("delta")
                if isinstance(delta, str) and delta:
                    return TranscriptDelta(
                        item_id=_redact_key(item_id, self._api_key),
                        text=_redact_key(delta, self._api_key),
                        commit_index=self._commit_indexes.get(item_id),
                    )

            if (
                event_type == "conversation.item.input_audio_transcription.completed"
                and item_id is not None
            ):
                commit_index = self._commit_indexes.pop(item_id, None)
                transcript = payload.get("transcript")
                if isinstance(transcript, str) and transcript.strip():
                    return TranscriptCompleted(
                        item_id=_redact_key(item_id, self._api_key),
                        text=_redact_key(transcript, self._api_key).strip(),
                        commit_index=commit_index,
                    )

    async def close(self) -> None:
        """Interrupt opening and finish bounded socket cleanup before returning."""

        async with self._lifecycle_lock:
            closing_task = self._closing_task
            if closing_task is None:
                self._generation += 1
                self._ready = False
                self._commit_indexes.clear()
                self._next_commit_index = 0
                self._close_attempts.clear()
                opening_task = self._opening_task
                close_generation = self._generation
                closing_task = asyncio.create_task(
                    self._close_all(opening_task, close_generation),
                    name="openai-transcription-close",
                )
                self._closing_task = closing_task

        cancelled = False
        try:
            await asyncio.shield(closing_task)
        except asyncio.CancelledError:
            cancelled = True
            await asyncio.shield(closing_task)
        if cancelled:
            raise asyncio.CancelledError

    def _session_update(self) -> dict[str, object]:
        return {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                        "transcription": {
                            "model": self._model,
                            "language": self._language,
                            "delay": self._delay,
                        },
                        "turn_detection": None,
                    }
                },
            },
        }

    async def _wait_for_session_updated(self) -> None:
        while True:
            event = await self._receive_payload()
            if event is None:
                continue
            event_type = event["type"]
            if event_type == "session.updated":
                return
            if event_type in {
                "error",
                "conversation.item.input_audio_transcription.failed",
            }:
                raise _provider_event_error(event, self._api_key)

    async def _open_once(self, generation: int) -> None:
        current_task = asyncio.current_task()
        websocket: _WebSocket | None = None
        failure: ProviderError | None = None
        cancelled = False

        try:
            try:
                websocket = await self._connector(
                    _transcription_url(self._base_url),
                    additional_headers={"Authorization": f"Bearer {self._api_key}"},
                )
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failure = _exception_error(exc, self._api_key)

            if not cancelled and failure is None:
                assert websocket is not None
                async with self._lifecycle_lock:
                    can_activate = (
                        self._websocket is None or self._websocket is websocket
                    ) and not self._retained_websockets
                    accepted = (
                        generation == self._generation
                        and self._closing_task is None
                        and can_activate
                    )
                    self._retain_websocket_locked(websocket)
                if not accepted:
                    failure = ProviderError(
                        "The OpenAI transcription session was stopped before it became ready."
                    )

            if not cancelled and failure is None:
                try:
                    await self._send_payload(self._session_update())
                    async with asyncio.timeout(self._ready_timeout_s):
                        await self._wait_for_session_updated()
                except asyncio.CancelledError:
                    cancelled = True
                except TimeoutError:
                    failure = ProviderError(
                        "OpenAI did not confirm the transcription session in time."
                    )
                except ProviderError as exc:
                    failure = exc

            if not cancelled and failure is None:
                async with self._lifecycle_lock:
                    if generation == self._generation and self._closing_task is None:
                        self._ready = True
                    else:
                        failure = ProviderError(
                            "The OpenAI transcription session was stopped before it became ready."
                        )
        except asyncio.CancelledError:
            cancelled = True

        if (cancelled or failure is not None) and websocket is not None:
            async with self._lifecycle_lock:
                attempt_generation = self._generation
                explicit_close_owns_socket = self._closing_task is not None
                already_attempted = (
                    self._close_attempts.get((id(websocket), attempt_generation)) is not None
                )
            if not explicit_close_owns_socket and not already_attempted:
                await self._close_websocket(websocket, attempt_generation)

        async with self._lifecycle_lock:
            if self._opening_task is current_task:
                self._opening_task = None
                self._opening_generation = None

        if cancelled:
            raise asyncio.CancelledError
        if failure is not None:
            raise failure

    async def _send_payload(self, payload: Mapping[str, object]) -> None:
        websocket = self._websocket
        if websocket is None:
            raise ProviderError("The OpenAI transcription session is not connected.")

        failure: ProviderError | None = None
        try:
            await websocket.send(json.dumps(payload, separators=(",", ":")))
        except Exception as exc:
            failure = _exception_error(exc, self._api_key)
        if failure is not None:
            raise failure

    async def _receive_payload(self) -> dict[str, object] | None:
        websocket = self._websocket
        if websocket is None:
            raise ProviderError("The OpenAI transcription session is not connected.")

        failure: ProviderError | None = None
        try:
            raw_event = await websocket.recv()
        except Exception as exc:
            failure = _exception_error(exc, self._api_key)
        if failure is not None:
            raise failure
        return _decode_event(raw_event)

    async def _close_all(
        self,
        opening_task: asyncio.Task[None] | None,
        close_generation: int,
    ) -> None:
        current_task = asyncio.current_task()
        try:
            if opening_task is not None and not opening_task.done():
                opening_task.cancel()
            if opening_task is not None:
                await asyncio.wait(
                    {opening_task},
                    timeout=self._close_timeout_s,
                )
                if opening_task.done():
                    await asyncio.gather(opening_task, return_exceptions=True)

            async with self._lifecycle_lock:
                if (
                    self._opening_task is opening_task
                    and opening_task is not None
                    and opening_task.done()
                ):
                    self._opening_task = None
                    self._opening_generation = None
                websockets = list(self._retained_websockets)
                if self._websocket is not None:
                    websockets.insert(0, self._websocket)
            for websocket in websockets:
                await self._close_websocket(websocket, close_generation)
        finally:
            async with self._lifecycle_lock:
                if self._closing_task is current_task:
                    self._closing_task = None

    async def _close_websocket(
        self,
        websocket: _WebSocket,
        attempt_generation: int,
    ) -> bool:
        async with self._lifecycle_lock:
            self._retain_websocket_locked(websocket)
            self._ready = False
            attempt_key = (id(websocket), attempt_generation)
            prior_result = self._close_attempts.get(attempt_key)
            if prior_result is not None:
                return prior_result
            self._close_attempts[attempt_key] = None

        closed = await self._bounded_socket_close(websocket)

        async with self._lifecycle_lock:
            self._close_attempts[attempt_key] = closed
            if closed:
                self._release_websocket_locked(websocket)
        return closed

    def _retain_websocket_locked(self, websocket: _WebSocket) -> None:
        if self._websocket is None:
            self._websocket = websocket
            return
        if self._websocket is websocket:
            return
        if not any(retained is websocket for retained in self._retained_websockets):
            self._retained_websockets.append(websocket)

    def _release_websocket_locked(self, websocket: _WebSocket) -> None:
        if self._websocket is websocket:
            if self._retained_websockets:
                self._websocket = self._retained_websockets.pop(0)
            else:
                self._websocket = None
            return
        self._retained_websockets = [
            retained for retained in self._retained_websockets if retained is not websocket
        ]

    async def _bounded_socket_close(self, websocket: _WebSocket) -> bool:
        if (
            self._socket_close_task is None
            or self._socket_close_task.done()
            or self._socket_close_websocket is not websocket
        ):
            close_task = asyncio.create_task(
                websocket.close(),
                name="openai-transcription-websocket-close",
            )
            self._socket_close_websocket = websocket
            self._socket_close_task = close_task
        else:
            close_task = self._socket_close_task

        cancelled = False
        timed_out = False
        abort_succeeded = False
        try:
            await asyncio.wait_for(
                asyncio.shield(close_task),
                timeout=self._close_timeout_s,
            )
        except asyncio.CancelledError:
            cancelled = True
            timed_out = not close_task.done()
        except TimeoutError:
            timed_out = True
        except Exception:
            timed_out = True

        if timed_out:
            abort_succeeded = await self._abort_socket(websocket)
            if not close_task.done():
                close_task.cancel()
            await asyncio.wait({close_task}, timeout=self._close_timeout_s)

        close_succeeded = False
        if close_task.done():
            try:
                close_task.result()
                close_succeeded = True
            except (asyncio.CancelledError, Exception):
                pass
            if self._socket_close_task is close_task:
                self._socket_close_task = None
                self._socket_close_websocket = None

        if cancelled:
            raise asyncio.CancelledError
        return close_succeeded or abort_succeeded

    async def _abort_socket(self, websocket: _WebSocket) -> bool:
        transport = getattr(websocket, "transport", None)
        targets = (
            (transport, ("abort", "close")),
            (websocket, ("abort",)),
        )
        for target, method_names in targets:
            if target is None:
                continue
            for method_name in method_names:
                method = getattr(target, method_name, None)
                if not callable(method):
                    continue
                try:
                    result = method()
                    if inspect.isawaitable(result):
                        abort_task = asyncio.ensure_future(result)
                        await asyncio.wait(
                            {abort_task},
                            timeout=self._close_timeout_s,
                        )
                        if not abort_task.done():
                            abort_task.cancel()
                            await asyncio.wait(
                                {abort_task},
                                timeout=self._close_timeout_s,
                            )
                        if not abort_task.done():
                            return False
                        abort_task.result()
                except Exception:
                    continue
                return True
        return False
