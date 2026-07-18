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
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import suppress
from numbers import Real
from typing import Any, Protocol, TypeVar, cast

from asl_glove.audio import AudioAction, AudioClear
from asl_glove.openai_transcription import TranscriptionEvent

PUMP_DRAIN_TIMEOUT_S = 1.0
SESSION_CLEANUP_TIMEOUT_S = 6.0
OPERATION_TIMEOUT_S = 1.0

_T = TypeVar("_T")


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
        cleanup_timeout_s: float = SESSION_CLEANUP_TIMEOUT_S,
        operation_timeout_s: float = OPERATION_TIMEOUT_S,
    ) -> None:
        self._validate_timeout("pump_drain_timeout_s", pump_drain_timeout_s)
        self._validate_timeout("cleanup_timeout_s", cleanup_timeout_s)
        self._validate_timeout("operation_timeout_s", operation_timeout_s)
        if cleanup_timeout_s >= 8:
            raise ValueError("cleanup_timeout_s must be shorter than the controller timeout")
        self._microphone = microphone
        self._provider = provider
        self._segmenter = segmenter
        self._pump_drain_timeout_s = float(pump_drain_timeout_s)
        self._cleanup_timeout_s = float(cleanup_timeout_s)
        self._operation_timeout_s = float(operation_timeout_s)
        self._lock = asyncio.Lock()
        self._start_task: asyncio.Task[None] | None = None
        self._stop_task: asyncio.Task[None] | None = None
        self._pump_task: asyncio.Task[None] | None = None
        self._receive_task: asyncio.Task[TranscriptionEvent] | None = None
        self._owned_tasks: set[asyncio.Task[object]] = set()
        self._started = False
        self._stopping = False
        self._stopped = False
        self._clear_attempted = False

    @staticmethod
    def _validate_timeout(name: str, value: float) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive real number")

    @property
    def pending_task_count(self) -> int:
        """Number of session-owned tasks that have not finished."""
        done_tasks = {task for task in self._owned_tasks if task.done()}
        self._owned_tasks.difference_update(done_tasks)
        return len(self._owned_tasks)

    def _spawn(
        self,
        coroutine: Coroutine[Any, Any, _T],
        *,
        name: str,
    ) -> asyncio.Task[_T]:
        task = asyncio.create_task(coroutine, name=name)
        owned_task = cast(asyncio.Task[object], task)
        self._owned_tasks.add(owned_task)

        def finished(completed: asyncio.Task[_T]) -> None:
            self._owned_tasks.discard(cast(asyncio.Task[object], completed))
            _consume_task(cast(asyncio.Task[object], completed))

        task.add_done_callback(finished)
        return task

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
                self._start_task = self._spawn(
                    self._start_once(),
                    name="r4-caption-start",
                )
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
            self._pump_task = self._spawn(
                self._pump_audio(),
                name="r4-caption-audio-pump",
            )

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
            provider_task = self._spawn(
                self._provider.receive(),
                name="r4-caption-provider-receive",
            )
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
            deadline = asyncio.get_running_loop().time() + self._operation_timeout_s
            await self._finish_task(
                cast(asyncio.Task[object], provider_task),
                deadline=deadline,
                wait_before_cancel=False,
            )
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
                self._stop_task = self._spawn(
                    self._stop_once(),
                    name="r4-caption-stop",
                )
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
        deadline = asyncio.get_running_loop().time() + self._cleanup_timeout_s
        async with self._lock:
            start_task = self._start_task
            pump_task = self._pump_task

        # This is the externally important order: no more microphone bytes can
        # enter the pump before the provider buffer is explicitly discarded.
        await self._run_external(
            self._microphone.close,
            name="r4-caption-microphone-close",
            deadline=deadline,
        )

        if pump_task is not None:
            await self._finish_task(
                cast(asyncio.Task[object], pump_task),
                deadline=deadline,
                wait_before_cancel=True,
                timeout_s=self._pump_drain_timeout_s,
            )

        with suppress(Exception):
            self._segmenter.stop()
        if not self._clear_attempted:
            self._clear_attempted = True
            await self._run_external(
                lambda: self._provider.send(AudioClear()),
                name="r4-caption-provider-clear",
                deadline=deadline,
            )

        async with self._lock:
            receive_task = self._receive_task
        if receive_task is not None:
            await self._finish_task(
                cast(asyncio.Task[object], receive_task),
                deadline=deadline,
                wait_before_cancel=False,
            )

        # Closing the provider is what interrupts a handshake that deliberately
        # absorbs task cancellation. The clear attempt above always comes first.
        await self._run_external(
            self._provider.close,
            name="r4-caption-provider-close",
            deadline=deadline,
        )

        if start_task is not None and start_task is not asyncio.current_task():
            await self._finish_task(
                cast(asyncio.Task[object], start_task),
                deadline=deadline,
                wait_before_cancel=False,
            )

        current = asyncio.current_task()
        for task in tuple(self._owned_tasks):
            if task is current or task.done():
                continue
            await self._finish_task(
                task,
                deadline=deadline,
                wait_before_cancel=False,
            )

        async with self._lock:
            self._started = False
            self._stopped = True

    async def _run_external(
        self,
        operation: Callable[[], Awaitable[object]],
        *,
        name: str,
        deadline: float,
    ) -> None:
        async def run() -> object:
            return await operation()

        task = self._spawn(run(), name=name)
        await self._finish_task(
            cast(asyncio.Task[object], task),
            deadline=deadline,
            wait_before_cancel=True,
        )

    async def _finish_task(
        self,
        task: asyncio.Task[object],
        *,
        deadline: float,
        wait_before_cancel: bool,
        timeout_s: float | None = None,
    ) -> bool:
        if task.done():
            return True
        loop = asyncio.get_running_loop()
        available = max(0.0, deadline - loop.time())
        operation_budget = min(
            self._operation_timeout_s if timeout_s is None else timeout_s,
            available,
        )
        operation_deadline = loop.time() + operation_budget

        if (
            wait_before_cancel
            and operation_budget > 0
            and await self._wait_until(task, operation_budget / 2)
        ):
            return True

        if not task.done():
            task.cancel()
        first_reap = max(0.0, (operation_deadline - loop.time()) / 2)
        if first_reap > 0 and await self._wait_until(task, first_reap):
            return True

        if not task.done():
            task.cancel()
        # A second cancellation reaps cooperative operations that intentionally
        # defer the first cancellation. A coroutine that swallows every
        # cancellation cannot be forcibly killed by asyncio; it remains tracked
        # and its result is consumed if it eventually exits.
        final_reap = max(0.0, operation_deadline - loop.time())
        if final_reap > 0:
            return await self._wait_until(task, final_reap)
        return task.done()

    @staticmethod
    async def _wait_until(task: asyncio.Task[object], timeout_s: float) -> bool:
        done, _ = await asyncio.wait((task,), timeout=timeout_s)
        return task in done
