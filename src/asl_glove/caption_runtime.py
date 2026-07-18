"""Concrete R4 microphone-to-OpenAI caption session composition.

The controller deliberately sees only the small ``CaptionSession`` protocol.
This module owns the ordering-sensitive resources behind that boundary:
OpenAI is ready before the real microphone starts, audio actions are sent by
one sequential pump, and shutdown closes the microphone before clearing and
closing the provider.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator
from contextlib import suppress
from numbers import Real
from typing import Protocol

from asl_glove.audio import AudioAction, AudioClear
from asl_glove.openai_transcription import TranscriptionEvent

PUMP_DRAIN_TIMEOUT_S = 1.0


class CaptionRuntimeError(RuntimeError):
    """A credential-safe failure exposed to the caption controller."""


class CaptionMicrophone(Protocol):
    """The real fixed-frame microphone surface used by one session."""

    async def start(self) -> None: ...

    def frames(self) -> AsyncIterator[bytes]: ...

    async def close(self) -> None: ...


class CaptionProvider(Protocol):
    """The provider transport surface used by one session."""

    async def open(self) -> None: ...

    async def send(self, action: AudioAction) -> None: ...

    async def receive(self) -> TranscriptionEvent: ...

    async def close(self) -> None: ...


class CaptionSegmenter(Protocol):
    """Pure frame-to-action boundary used by the sequential audio pump."""

    def feed(self, frame: bytes) -> list[AudioAction]: ...

    def stop(self) -> list[AudioAction]: ...


def _consume_task(task: asyncio.Task[object]) -> None:
    with suppress(asyncio.CancelledError, Exception):
        task.result()


class R4CaptionSession:
    """One fresh real-microphone transcription session.

    Instances are single-use. The containing ``CaptionController`` constructs
    a new instance for every ON cycle, which keeps a stopped microphone or
    provider from being accidentally reused.
    """

    def __init__(
        self,
        *,
        microphone: CaptionMicrophone,
        provider: CaptionProvider,
        segmenter: CaptionSegmenter,
        pump_drain_timeout_s: float = PUMP_DRAIN_TIMEOUT_S,
    ) -> None:
        if (
            isinstance(pump_drain_timeout_s, bool)
            or not isinstance(pump_drain_timeout_s, Real)
            or not math.isfinite(pump_drain_timeout_s)
            or pump_drain_timeout_s <= 0
        ):
            raise ValueError("pump_drain_timeout_s must be a finite positive real number")
        self._microphone = microphone
        self._provider = provider
        self._segmenter = segmenter
        self._pump_drain_timeout_s = float(pump_drain_timeout_s)
        self._lock = asyncio.Lock()
        self._start_task: asyncio.Task[None] | None = None
        self._stop_task: asyncio.Task[None] | None = None
        self._pump_task: asyncio.Task[None] | None = None
        self._receive_task: asyncio.Task[TranscriptionEvent] | None = None
        self._started = False
        self._stopping = False
        self._stopped = False
        self._clear_attempted = False

    def __repr__(self) -> str:
        if self._stopped:
            state = "stopped"
        elif self._stopping:
            state = "stopping"
        elif self._started:
            state = "started"
        else:
            state = "new"
        return f"<{type(self).__name__} state={state}>"

    async def start(self) -> None:
        """Open the provider first, then the microphone and one audio pump."""
        async with self._lock:
            if self._stopping or self._stopped:
                raise CaptionRuntimeError("Caption session has already stopped.")
            if self._start_task is None:
                self._start_task = asyncio.create_task(
                    self._start_once(),
                    name="r4-caption-start",
                )
                self._start_task.add_done_callback(_consume_task)
            start_task = self._start_task

        try:
            await asyncio.shield(start_task)
        except asyncio.CancelledError:
            await self.stop()
            raise
        except Exception:
            await self.stop()
            raise CaptionRuntimeError("Unable to start the caption session.") from None

    async def _start_once(self) -> None:
        await self._provider.open()
        await self._raise_if_stopping()
        await self._microphone.start()
        await self._raise_if_stopping()

        async with self._lock:
            if self._stopping:
                raise asyncio.CancelledError
            self._started = True
            self._pump_task = asyncio.create_task(
                self._pump_audio(),
                name="r4-caption-audio-pump",
            )
            self._pump_task.add_done_callback(_consume_task)

    async def _raise_if_stopping(self) -> None:
        async with self._lock:
            if self._stopping:
                raise asyncio.CancelledError

    async def _pump_audio(self) -> None:
        async for frame in self._microphone.frames():
            actions = self._segmenter.feed(frame)
            for action in actions:
                async with self._lock:
                    if self._stopping:
                        return
                await self._provider.send(action)

    async def receive(self) -> TranscriptionEvent:
        """Return a provider event or surface an unhealthy audio pump."""
        async with self._lock:
            pump_task = self._pump_task
            if not self._started or pump_task is None:
                raise CaptionRuntimeError("Caption session is not ready.")
            if self._stopping:
                raise asyncio.CancelledError
            if self._receive_task is not None:
                raise CaptionRuntimeError("Caption receive is already in progress.")
            provider_task = asyncio.create_task(
                self._provider.receive(),
                name="r4-caption-provider-receive",
            )
            provider_task.add_done_callback(_consume_task)
            self._receive_task = provider_task

        try:
            done, _ = await asyncio.wait(
                (provider_task, pump_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if pump_task in done:
                async with self._lock:
                    stopping = self._stopping
                if stopping:
                    raise asyncio.CancelledError
                await self.stop()
                raise CaptionRuntimeError("The microphone audio stopped unexpectedly.")

            try:
                return provider_task.result()
            except asyncio.CancelledError:
                raise
            except Exception:
                raise CaptionRuntimeError("The caption provider stopped unexpectedly.") from None
        except asyncio.CancelledError:
            if not provider_task.done():
                provider_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await provider_task
            raise
        finally:
            async with self._lock:
                if self._receive_task is provider_task:
                    self._receive_task = None

    async def stop(self) -> None:
        """Idempotently discard buffered speech and close both real resources."""
        async with self._lock:
            if self._stop_task is None:
                self._stopping = True
                self._stop_task = asyncio.create_task(
                    self._stop_once(),
                    name="r4-caption-stop",
                )
                self._stop_task.add_done_callback(_consume_task)
            stop_task = self._stop_task

        cancelled = False
        try:
            await asyncio.shield(stop_task)
        except asyncio.CancelledError:
            cancelled = True
            await asyncio.shield(stop_task)
        if cancelled:
            raise asyncio.CancelledError

    async def _stop_once(self) -> None:
        async with self._lock:
            start_task = self._start_task
            pump_task = self._pump_task

        if start_task is not None and not start_task.done():
            start_task.cancel()

        # This is the externally important order: no more microphone bytes can
        # enter the pump before the provider buffer is explicitly discarded.
        with suppress(Exception):
            await self._microphone.close()

        if pump_task is not None:
            if not pump_task.done():
                done, _ = await asyncio.wait(
                    (pump_task,),
                    timeout=self._pump_drain_timeout_s,
                )
                if pump_task not in done:
                    pump_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await pump_task

        provider_closed_while_opening = False
        if start_task is not None and not start_task.done():
            # A connector that does not respond to task cancellation still
            # needs an explicit close to interrupt its handshake.
            with suppress(Exception):
                await self._provider.close()
            provider_closed_while_opening = True
        if start_task is not None and start_task is not asyncio.current_task():
            with suppress(asyncio.CancelledError, Exception):
                await start_task

        with suppress(Exception):
            self._segmenter.stop()
        if not self._clear_attempted:
            self._clear_attempted = True
            with suppress(Exception):
                await self._provider.send(AudioClear())

        async with self._lock:
            receive_task = self._receive_task
        if receive_task is not None and not receive_task.done():
            receive_task.cancel()
        if receive_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await receive_task

        if not provider_closed_while_opening:
            with suppress(Exception):
                await self._provider.close()

        async with self._lock:
            self._started = False
            self._stopped = True
