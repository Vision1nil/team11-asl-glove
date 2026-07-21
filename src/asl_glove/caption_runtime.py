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
SESSION_CLEANUP_TIMEOUT_S = 12.0
ADAPTER_OPERATION_TIMEOUT_S = 5.0
CONTROL_OPERATION_TIMEOUT_S = 1.0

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
        operation_timeout_s: float = ADAPTER_OPERATION_TIMEOUT_S,
        control_operation_timeout_s: float = CONTROL_OPERATION_TIMEOUT_S,
    ) -> None:
        self._validate_timeout("pump_drain_timeout_s", pump_drain_timeout_s)
        self._validate_timeout("cleanup_timeout_s", cleanup_timeout_s)
        self._validate_timeout("operation_timeout_s", operation_timeout_s)
        self._validate_timeout(
            "control_operation_timeout_s",
            control_operation_timeout_s,
        )
        self._microphone = microphone
        self._provider = provider
        self._segmenter = segmenter
        self._pump_drain_timeout_s = float(pump_drain_timeout_s)
        self._cleanup_timeout_s = float(cleanup_timeout_s)
        self._operation_timeout_s = float(operation_timeout_s)
        self._control_operation_timeout_s = float(control_operation_timeout_s)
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
            await self._wait_for_cancelled_task(
                cast(asyncio.Task[object], provider_task),
                deadline=deadline,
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
        cleanup_tasks: list[tuple[asyncio.Task[object], object | None]] = []
        async with self._lock:
            start_task = self._start_task
            pump_task = self._pump_task

        # This is the externally important order: no more microphone bytes can
        # enter the pump before the provider buffer is explicitly discarded.
        microphone_task, microphone_closed = await self._run_external(
            self._microphone.close,
            name="r4-caption-microphone-close",
            deadline=deadline,
            timeout_s=self._operation_timeout_s,
        )
        cleanup_tasks.append((microphone_task, self._microphone))

        clear_is_required = True
        if pump_task is not None:
            if microphone_closed:
                clear_is_required = await self._wait_then_cancel(
                    cast(asyncio.Task[object], pump_task),
                    deadline=deadline,
                    timeout_s=self._pump_drain_timeout_s,
                )
            elif not pump_task.done():
                pump_task.cancel()
                clear_is_required = False

        with suppress(Exception):
            self._segmenter.stop()
        if not self._clear_attempted:
            self._clear_attempted = True
            clear_task, _ = await self._run_external(
                lambda: self._provider.send(AudioClear()),
                name="r4-caption-provider-clear",
                deadline=deadline,
                timeout_s=self._control_operation_timeout_s,
            )
            # The real provider closes its socket when a stuck audio send is
            # cancelled. Still attempt the explicit clear, but in that forced
            # path a successful provider close is the safe discard fallback.
            if clear_is_required:
                cleanup_tasks.append((clear_task, None))

        async with self._lock:
            receive_task = self._receive_task
        if receive_task is not None and not receive_task.done():
            receive_task.cancel()

        # Closing the provider is what interrupts a handshake that deliberately
        # absorbs task cancellation. The clear attempt above always comes first.
        provider_close_task, _ = await self._run_external(
            self._provider.close,
            name="r4-caption-provider-close",
            deadline=deadline,
            timeout_s=self._operation_timeout_s,
        )
        cleanup_tasks.append((provider_close_task, self._provider))

        if (
            start_task is not None
            and start_task is not asyncio.current_task()
            and not start_task.done()
        ):
            start_task.cancel()

        # Adapter cleanup can own shielded bounded children. Once each adapter
        # has received its full operation window, cancel every remaining
        # session wrapper together and reap them through the one global
        # deadline. This avoids repeatedly slicing a compatible cleanup window
        # into timeouts too short for Arecord or OpenAI to honor.
        await self._reap_owned_tasks(deadline=deadline)

        async with self._lock:
            self._started = False
            self._stopped = True
        if not all(self._cleanup_task_succeeded(task, adapter) for task, adapter in cleanup_tasks):
            raise CaptionRuntimeError("Unable to fully stop the caption session.")

    async def _run_external(
        self,
        operation: Callable[[], Awaitable[object]],
        *,
        name: str,
        deadline: float,
        timeout_s: float,
    ) -> tuple[asyncio.Task[object], bool]:
        async def run() -> object:
            return await operation()

        task = cast(asyncio.Task[object], self._spawn(run(), name=name))
        succeeded = await self._wait_then_cancel(
            task,
            deadline=deadline,
            timeout_s=timeout_s,
        )
        return task, succeeded

    async def _wait_then_cancel(
        self,
        task: asyncio.Task[object],
        *,
        deadline: float,
        timeout_s: float,
    ) -> bool:
        if task.done():
            return self._task_succeeded(task)
        loop = asyncio.get_running_loop()
        operation_budget = min(timeout_s, max(0.0, deadline - loop.time()))
        if operation_budget > 0 and await self._wait_until(task, operation_budget):
            return self._task_succeeded(task)

        if not task.done():
            task.cancel()
        return self._task_succeeded(task)

    async def _wait_for_cancelled_task(
        self,
        task: asyncio.Task[object],
        *,
        deadline: float,
    ) -> bool:
        if task.done():
            return True
        remaining = max(0.0, deadline - asyncio.get_running_loop().time())
        if remaining > 0:
            return await self._wait_until(task, remaining)
        return task.done()

    async def _reap_owned_tasks(self, *, deadline: float) -> None:
        current = asyncio.current_task()
        pending = {task for task in self._owned_tasks if task is not current and not task.done()}
        if not pending:
            return
        for task in pending:
            if task.cancelling() == 0:
                task.cancel()

        loop = asyncio.get_running_loop()
        remaining = max(0.0, deadline - loop.time())
        final_reap_s = min(self._control_operation_timeout_s, remaining)
        adapter_settle_s = max(0.0, remaining - final_reap_s)
        if adapter_settle_s > 0:
            done, _ = await asyncio.wait(pending, timeout=adapter_settle_s)
            if done:
                await asyncio.gather(*done, return_exceptions=True)

        pending = {task for task in self._owned_tasks if task is not current and not task.done()}
        if not pending:
            return
        for task in pending:
            task.cancel()

        remaining = max(0.0, deadline - loop.time())
        if remaining <= 0:
            return
        done, _ = await asyncio.wait(pending, timeout=remaining)
        if done:
            await asyncio.gather(*done, return_exceptions=True)

    @staticmethod
    async def _wait_until(task: asyncio.Task[object], timeout_s: float) -> bool:
        done, _ = await asyncio.wait((task,), timeout=timeout_s)
        return task in done

    @staticmethod
    def _task_succeeded(task: asyncio.Task[object]) -> bool:
        if not task.done() or task.cancelled():
            return False
        try:
            task.result()
        except (asyncio.CancelledError, Exception):
            return False
        return True

    @classmethod
    def _cleanup_task_succeeded(
        cls,
        task: asyncio.Task[object],
        adapter: object | None,
    ) -> bool:
        if cls._task_succeeded(task):
            return True
        if not task.done() or not task.cancelled() or adapter is None:
            return False
        try:
            return getattr(adapter, "cleanup_complete", False) is True
        except Exception:
            return False
