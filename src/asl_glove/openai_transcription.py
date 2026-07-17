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
import json
import math
import re
from collections.abc import Awaitable, Callable, Mapping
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


def _realtime_url(base_url: str, model: str) -> str:
    parts = urlsplit(base_url)
    query = [(name, value) for name, value in parse_qsl(parts.query) if name != "model"]
    query.append(("model", model))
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
        self._connector = connector
        self._websocket: _WebSocket | None = None
        self._ready = False
        self._commit_indexes: dict[str, int] = {}
        self._next_commit_index = 0
        self._lifecycle_lock = asyncio.Lock()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} ready={self._ready}>"

    @property
    def ready(self) -> bool:
        """Whether OpenAI has acknowledged the transcription configuration."""

        return self._ready

    async def open(self) -> None:
        """Connect once, configure transcription, and wait for ``session.updated``."""

        async with self._lifecycle_lock:
            if self._ready:
                return
            if self._websocket is not None:
                raise ProviderError("The OpenAI transcription session is already opening.")

            connection_error: ProviderError | None = None
            try:
                websocket = await self._connector(
                    _realtime_url(self._base_url, self._model),
                    additional_headers={"Authorization": f"Bearer {self._api_key}"},
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                connection_error = _exception_error(exc, self._api_key)
            if connection_error is not None:
                raise connection_error

            self._websocket = websocket
            failure: ProviderError | None = None
            try:
                await self._send_payload(self._session_update())
                async with asyncio.timeout(self._ready_timeout_s):
                    await self._wait_for_session_updated()
            except asyncio.CancelledError:
                await self._close_connection()
                raise
            except TimeoutError:
                failure = ProviderError("OpenAI did not confirm the transcription session in time.")
            except ProviderError as exc:
                failure = exc

            if failure is not None:
                await self._close_connection()
                raise failure

            self._ready = True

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
        await self._send_payload(payload)

    async def receive(self) -> TranscriptionEvent:
        """Wait for the next useful item-keyed semantic transcription event."""

        if not self._ready or self._websocket is None:
            raise ProviderError("The OpenAI transcription session is not ready.")

        while True:
            payload = await self._receive_payload()
            if payload is None:
                continue

            event_type = payload["type"]
            if event_type in {
                "error",
                "conversation.item.input_audio_transcription.failed",
            }:
                failure = _provider_event_error(payload, self._api_key)
                await self._close_connection()
                raise failure

            item_id = _item_id(payload)
            if event_type == "input_audio_buffer.committed" and item_id is not None:
                commit_index = self._commit_indexes.get(item_id)
                if commit_index is None:
                    commit_index = self._next_commit_index
                    self._next_commit_index += 1
                    self._commit_indexes[item_id] = commit_index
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
                transcript = payload.get("transcript")
                if isinstance(transcript, str) and transcript.strip():
                    return TranscriptCompleted(
                        item_id=_redact_key(item_id, self._api_key),
                        text=_redact_key(transcript, self._api_key).strip(),
                        commit_index=self._commit_indexes.get(item_id),
                    )

    async def close(self) -> None:
        """Close the current WebSocket once and mark the session not ready."""

        async with self._lifecycle_lock:
            await self._close_connection()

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

    async def _send_payload(self, payload: Mapping[str, object]) -> None:
        websocket = self._websocket
        if websocket is None:
            raise ProviderError("The OpenAI transcription session is not connected.")

        failure: ProviderError | None = None
        try:
            await websocket.send(json.dumps(payload, separators=(",", ":")))
        except asyncio.CancelledError:
            await self._close_connection()
            raise
        except Exception as exc:
            failure = _exception_error(exc, self._api_key)
        if failure is not None:
            await self._close_connection()
            raise failure

    async def _receive_payload(self) -> dict[str, object] | None:
        websocket = self._websocket
        if websocket is None:
            raise ProviderError("The OpenAI transcription session is not connected.")

        failure: ProviderError | None = None
        try:
            raw_event = await websocket.recv()
        except asyncio.CancelledError:
            await self._close_connection()
            raise
        except Exception as exc:
            failure = _exception_error(exc, self._api_key)
        if failure is not None:
            await self._close_connection()
            raise failure
        return _decode_event(raw_event)

    async def _close_connection(self) -> None:
        websocket = self._websocket
        self._websocket = None
        self._ready = False
        self._commit_indexes.clear()
        self._next_commit_index = 0
        if websocket is None:
            return
        try:
            await websocket.close()
        except asyncio.CancelledError:
            raise
        except Exception:
            return
