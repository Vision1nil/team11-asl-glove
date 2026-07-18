"""Pure, in-memory caption state shared by the dashboard and LCD layers.

``CaptionState`` is the small transition API intended for the later controller:
start a clean session, mark it listening, register committed item IDs in order,
apply item-keyed transcript events, then stop or fail it. Every public read
returns an immutable snapshot or a fresh JSON-safe mapping, so callers cannot
mutate the stored session.
"""

from __future__ import annotations

import asyncio
import math
from collections import OrderedDict, deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from numbers import Real
from typing import Literal, Protocol, TypeAlias

from asl_glove.openai_transcription import (
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptionEvent,
    TranscriptionItemRegistered,
)

CaptionStatus: TypeAlias = Literal[
    "not_listening",
    "starting",
    "listening",
    "stopping",
    "error",
]
CaptionDashboardState: TypeAlias = dict[str, object]


@dataclass(frozen=True, slots=True)
class CaptionDisplayView:
    """Immutable semantic fields consumed by the later LCD renderer."""

    status: CaptionStatus
    message: str
    finalized: tuple[str, ...]
    partial: str

    @property
    def body(self) -> str:
        """Provide a simple combined fallback while preserving render regions."""
        if self.status == "not_listening":
            return "NOT LISTENING"
        visible_text = "\n".join((*self.finalized, self.partial)).strip()
        return visible_text or self.message


@dataclass(frozen=True, slots=True)
class CaptionSnapshot:
    """Immutable public view of one caption session state."""

    available: bool
    enabled: bool
    status: CaptionStatus
    message: str
    partial: str
    finalized: tuple[str, ...]
    last_error: str | None
    display_error: str | None

    def dashboard_state(self) -> CaptionDashboardState:
        """Return a detached JSON-safe dashboard representation."""
        return {
            "available": self.available,
            "enabled": self.enabled,
            "status": self.status,
            "message": self.message,
            "partial": self.partial,
            "finalized": list(self.finalized),
            "last_error": self.last_error,
            "display_error": self.display_error,
        }

    def display_view(self) -> CaptionDisplayView:
        """Return structured semantic LCD fields without hardware concerns."""
        return CaptionDisplayView(
            status=self.status,
            message=self.message,
            finalized=self.finalized,
            partial=self.partial,
        )


@dataclass(slots=True)
class _TranscriptItem:
    partial: str = ""
    completed: bool = False
    transcript: str = ""


class TranscriptAssembler:
    """Assemble OpenAI transcript events without mixing item partials.

    ``register_item`` records the authoritative input commit order. Deltas and
    completions are accepted only for registered IDs. Out-of-order completions
    stay buffered until every earlier registered item closes. The visible
    ``partial`` is only the most recently updated unfinished item, never a
    concatenation of concurrent items.

    Open and recently closed IDs are bounded by ``tracking_limit``. If an
    abandoned oldest item exceeds that bound, it is closed and evicted so it
    cannot retain memory or block all later completed text forever.
    """

    def __init__(self, *, history_limit: int, tracking_limit: int = 64) -> None:
        if isinstance(history_limit, bool) or history_limit <= 0:
            raise ValueError("history_limit must be positive")
        if isinstance(tracking_limit, bool) or tracking_limit <= 0:
            raise ValueError("tracking_limit must be positive")
        self._tracking_limit = tracking_limit
        self._items: OrderedDict[str, _TranscriptItem] = OrderedDict()
        self._partial_recency: OrderedDict[str, None] = OrderedDict()
        self._closed_item_ids: set[str] = set()
        self._closed_order: deque[str] = deque()
        self._finalized: deque[str] = deque(maxlen=history_limit)

    @property
    def partial(self) -> str:
        if not self._partial_recency:
            return ""
        item_id = next(reversed(self._partial_recency))
        return self._items[item_id].partial.strip()

    @property
    def finalized(self) -> tuple[str, ...]:
        return tuple(self._finalized)

    @property
    def tracked_item_count(self) -> int:
        """Number of registered items still awaiting ordered release."""
        return len(self._items)

    @property
    def closed_item_count(self) -> int:
        """Number of recent closed IDs retained for duplicate suppression."""
        return len(self._closed_item_ids)

    def partial_for(self, item_id: str) -> str | None:
        item = self._items.get(item_id)
        if item is None or item.completed:
            return None
        return item.partial.strip()

    def register_item(self, item_id: str) -> bool:
        """Register one committed item in authoritative transcription order."""
        if item_id in self._items or item_id in self._closed_item_ids:
            return False

        while len(self._items) >= self._tracking_limit:
            evicted_id, _ = self._items.popitem(last=False)
            self._partial_recency.pop(evicted_id, None)
            self._remember_closed(evicted_id)
            self._flush_completed_prefix()

        self._items[item_id] = _TranscriptItem()
        return True

    def append_delta(self, item_id: str, delta: str) -> bool:
        """Append one delta to its item and make that item the visible partial."""
        item = self._items.get(item_id)
        if item is None or item.completed or not delta:
            return False
        item.partial += delta
        self._partial_recency[item_id] = None
        self._partial_recency.move_to_end(item_id)
        return True

    def complete(self, item_id: str, transcript: str) -> bool:
        """Close one item and release finals in registered commit order."""
        item = self._items.get(item_id)
        if item is None or item.completed:
            return False
        item.completed = True
        item.transcript = transcript.strip()
        self._partial_recency.pop(item_id, None)
        self._flush_completed_prefix()
        return bool(item.transcript)

    def _flush_completed_prefix(self) -> None:
        while self._items:
            item_id, item = next(iter(self._items.items()))
            if not item.completed:
                return
            self._items.popitem(last=False)
            self._partial_recency.pop(item_id, None)
            self._remember_closed(item_id)
            if item.transcript:
                self._finalized.append(item.transcript)

    def _remember_closed(self, item_id: str) -> None:
        if item_id in self._closed_item_ids:
            return
        while len(self._closed_order) >= self._tracking_limit:
            expired_id = self._closed_order.popleft()
            self._closed_item_ids.discard(expired_id)
        self._closed_order.append(item_id)
        self._closed_item_ids.add(item_id)

    def clear(self) -> None:
        """Discard all transcript data and completion IDs for a fresh session."""
        self._items.clear()
        self._partial_recency.clear()
        self._closed_item_ids.clear()
        self._closed_order.clear()
        self._finalized.clear()


class CaptionState:
    """Mutable transition owner with immutable, detached public views."""

    def __init__(
        self,
        *,
        available: bool = False,
        history_limit: int = 8,
        tracking_limit: int = 64,
    ) -> None:
        self._available = available
        self._enabled = False
        self._status: CaptionStatus = "not_listening"
        self._message = "Not listening"
        self._last_error: str | None = None
        self._display_error: str | None = None
        self._transcript = TranscriptAssembler(
            history_limit=history_limit,
            tracking_limit=tracking_limit,
        )

    @property
    def snapshot(self) -> CaptionSnapshot:
        return CaptionSnapshot(
            available=self._available,
            enabled=self._enabled,
            status=self._status,
            message=self._message,
            partial=self._transcript.partial,
            finalized=self._transcript.finalized,
            last_error=self._last_error,
            display_error=self._display_error,
        )

    def dashboard_state(self) -> CaptionDashboardState:
        return self.snapshot.dashboard_state()

    def display_view(self) -> CaptionDisplayView:
        return self.snapshot.display_view()

    def set_available(self, available: bool) -> CaptionSnapshot:
        """Set service availability, stopping and clearing it when unavailable."""
        if not available:
            self.stop()
        self._available = available
        return self.snapshot

    def start(self) -> CaptionSnapshot:
        """Begin a clean enabled session in the starting state."""
        self._transcript.clear()
        self._enabled = True
        self._status = "starting"
        self._message = "Starting listening"
        self._last_error = None
        return self.snapshot

    def mark_listening(self) -> CaptionSnapshot:
        """Mark the started session ready to receive transcript events."""
        if self._status not in {"starting", "listening"} or not self._enabled:
            return self.snapshot
        self._enabled = True
        self._status = "listening"
        self._message = "Listening"
        self._last_error = None
        return self.snapshot

    def mark_stopping(self) -> CaptionSnapshot:
        """Mark the enabled session as closing before resources are released."""
        if self._status not in {"starting", "listening", "stopping"}:
            return self.snapshot
        self._enabled = False
        self._status = "stopping"
        self._message = "Stopping listening"
        return self.snapshot

    def register_item(self, item_id: str) -> CaptionSnapshot:
        """Register an OpenAI item only while this session is listening."""
        if self._accepts_transcript:
            self._transcript.register_item(item_id)
        return self.snapshot

    def append_delta(self, item_id: str, delta: str) -> CaptionSnapshot:
        if self._accepts_transcript:
            self._transcript.append_delta(item_id, delta)
        return self.snapshot

    def complete(self, item_id: str, transcript: str) -> CaptionSnapshot:
        if self._accepts_transcript:
            self._transcript.complete(item_id, transcript)
        return self.snapshot

    @property
    def _accepts_transcript(self) -> bool:
        return self._enabled and self._status == "listening"

    def fail(self, message: str) -> CaptionSnapshot:
        """Clear speech and expose a safe runtime error for controller failures."""
        self._transcript.clear()
        self._enabled = False
        self._status = "error"
        self._message = message
        self._last_error = message
        return self.snapshot

    def set_display_error(self, message: str | None) -> CaptionSnapshot:
        """Record an isolated display failure without changing speech state."""
        self._display_error = message
        return self.snapshot

    def stop(self) -> CaptionSnapshot:
        """Disable listening and discard speech state without hiding LCD faults."""
        self._transcript.clear()
        self._enabled = False
        self._status = "not_listening"
        self._message = "Not listening"
        self._last_error = None
        return self.snapshot


def default_caption_dashboard_state() -> CaptionDashboardState:
    """Build the exact fresh caption section used by the dashboard hub."""
    return CaptionState().dashboard_state()


class CaptionSession(Protocol):
    """One fresh, controller-owned streaming transcription session.

    ``start`` does not return until the provider handshake is complete and the
    session is genuinely ready for microphone audio. ``receive`` yields typed,
    item-keyed transcript events. ``stop`` must be idempotent and interrupt a
    concurrent ``start`` or ``receive`` call so controller cleanup stays
    bounded; it closes the microphone before clearing unfinished provider
    audio and closing the provider connection.
    """

    async def start(self) -> None: ...

    async def receive(self) -> TranscriptionEvent: ...

    async def stop(self) -> None: ...


CaptionSessionFactory: TypeAlias = Callable[[], CaptionSession]


class CaptionDisplayOutput(Protocol):
    """Non-blocking semantic display boundary implemented by the LCD worker."""

    async def start(self) -> None: ...

    async def submit(self, view: CaptionDisplayView) -> bool: ...

    async def close(self) -> None: ...


class CaptionDashboardHub(Protocol):
    """Small hub surface needed by the controller without importing ``hub``."""

    async def patch_sections(self, **sections: dict[str, object]) -> int: ...


class CaptionControllerError(RuntimeError):
    """A stable, credential-safe controller failure suitable for HTTP output."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(slots=True)
class _CaptionRun:
    generation: int
    session: CaptionSession
    ready: asyncio.Future[CaptionSnapshot]
    lifecycle_task: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[None] | None = None
    shutdown_task: asyncio.Task[CaptionSnapshot] | None = None


def _consume_task_result(task: asyncio.Task[object]) -> None:
    with suppress(asyncio.CancelledError, Exception):
        task.result()


def _task_succeeded(task: asyncio.Task[object]) -> bool:
    if not task.done() or task.cancelled():
        return False
    try:
        task.result()
    except (asyncio.CancelledError, Exception):
        return False
    return True


class CaptionController:
    """Race-safe owner of the speech session, dashboard state, and LCD view.

    A controller uses one short lock for desired-state and generation changes;
    provider and display I/O always happens after releasing that lock. Every ON
    cycle constructs exactly one new ``CaptionSession``. Concurrent callers
    share its readiness future, and every OFF request shares one cleanup task.
    """

    def __init__(
        self,
        *,
        hub: CaptionDashboardHub,
        session_factory: CaptionSessionFactory | None,
        state: CaptionState | None = None,
        display: CaptionDisplayOutput | None = None,
        cleanup_timeout_s: float = 1.0,
        unavailable_reason: tuple[str, str] | None = None,
    ) -> None:
        if (
            isinstance(cleanup_timeout_s, bool)
            or not isinstance(cleanup_timeout_s, Real)
            or not math.isfinite(cleanup_timeout_s)
            or cleanup_timeout_s <= 0
        ):
            raise ValueError("cleanup_timeout_s must be a finite positive real number")
        self.hub = hub
        self._session_factory = session_factory
        self._state = state or CaptionState()
        self._display = display
        self._cleanup_timeout_s = float(cleanup_timeout_s)
        self._unavailable_reason = unavailable_reason
        self._lock = asyncio.Lock()
        self._publication_lock = asyncio.Lock()
        self._generation = 0
        self._desired_enabled = False
        self._active: _CaptionRun | None = None
        self._started = False
        self._shutting_down = False
        self._shutdown_complete = False
        self._shutdown_task: asyncio.Task[None] | None = None
        self._display_closed = False
        self._cleanup_failed = False

    @property
    def worker_running(self) -> bool:
        run = self._active
        return bool(
            run is not None and run.lifecycle_task is not None and not run.lifecycle_task.done()
        )

    async def current_snapshot(self) -> CaptionSnapshot:
        """Return one immutable view synchronized with controller transitions."""
        async with self._lock:
            return self._state.snapshot

    async def startup(self) -> CaptionSnapshot:
        """Publish availability and initialize the optional display exactly once."""
        async with self._lock:
            if self._shutdown_complete:
                raise CaptionControllerError(
                    "captions_shutdown",
                    "Caption listening has already shut down.",
                )
            if self._started:
                return self._state.snapshot
            self._started = True
            self._state.stop()
            snapshot = self._state.set_available(self._session_factory is not None)

        if self._display is not None:
            try:
                await self._display.start()
            except asyncio.CancelledError:
                raise
            except Exception:
                await self.report_display_error("LCD display unavailable.")
        await self._publish(snapshot)
        return await self.current_snapshot()

    async def set_listening(self, enabled: bool) -> CaptionSnapshot:
        """Apply an explicit desired listening state; this is never a toggle."""
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean")
        if enabled:
            return await self._enable()
        return await self._disable()

    async def _enable(self) -> CaptionSnapshot:
        while True:
            stale_shutdown: asyncio.Task[CaptionSnapshot] | None = None
            failure_snapshot: CaptionSnapshot | None = None
            failure: CaptionControllerError | None = None
            async with self._lock:
                if not self._started or self._shutting_down or self._shutdown_complete:
                    raise CaptionControllerError(
                        "captions_not_running",
                        "Caption listening is not running on this R4.",
                    )
                if self._cleanup_failed:
                    raise CaptionControllerError(
                        "caption_stop_failed",
                        "Unable to stop caption listening.",
                    )
                if self._session_factory is None or not self._state.snapshot.available:
                    if self._unavailable_reason is not None:
                        code, message = self._unavailable_reason
                        raise CaptionControllerError(code, message)
                    raise CaptionControllerError(
                        "captions_unavailable",
                        "Caption listening is unavailable on this R4.",
                    )

                active = self._active
                if active is not None and self._desired_enabled:
                    ready = active.ready
                    break
                if active is not None:
                    if active.shutdown_task is None:
                        self._generation += 1
                        stopping = self._state.mark_stopping()
                        active.shutdown_task = asyncio.create_task(
                            self._shutdown_run(active, stopping),
                            name=f"caption-stop-{active.generation}",
                        )
                    stale_shutdown = active.shutdown_task
                else:
                    try:
                        session = self._session_factory()
                    except Exception:
                        self._desired_enabled = False
                        failure_snapshot = self._state.fail("Unable to start caption listening.")
                        failure = CaptionControllerError(
                            "caption_start_failed",
                            "Unable to start caption listening.",
                        )
                    else:
                        self._generation += 1
                        self._desired_enabled = True
                        starting = self._state.start()
                        ready = asyncio.get_running_loop().create_future()
                        active = _CaptionRun(
                            generation=self._generation,
                            session=session,
                            ready=ready,
                        )
                        self._active = active
                        active.lifecycle_task = asyncio.create_task(
                            self._run_session(active, starting),
                            name=f"caption-session-{active.generation}",
                        )
                        break

            if failure_snapshot is not None and failure is not None:
                await self._publish(failure_snapshot)
                raise failure
            if stale_shutdown is not None:
                await asyncio.shield(stale_shutdown)
                continue
            await asyncio.sleep(0)

        try:
            await asyncio.shield(ready)
        except CaptionControllerError:
            lifecycle = active.lifecycle_task
            if lifecycle is not None:
                await self._wait_task_bounded(lifecycle)
            raise
        return await self.current_snapshot()

    async def _disable(self) -> CaptionSnapshot:
        shutdown_task: asyncio.Task[CaptionSnapshot] | None = None
        off_snapshot: CaptionSnapshot | None = None
        failure: CaptionControllerError | None = None
        async with self._lock:
            active = self._active
            if active is None:
                self._desired_enabled = False
                self._generation += 1
                if self._cleanup_failed:
                    failure = CaptionControllerError(
                        "caption_stop_failed",
                        "Unable to stop caption listening.",
                    )
                else:
                    off_snapshot = self._state.stop()
            else:
                if active.shutdown_task is None:
                    self._desired_enabled = False
                    self._generation += 1
                    stopping = self._state.mark_stopping()
                    active.shutdown_task = asyncio.create_task(
                        self._shutdown_run(active, stopping),
                        name=f"caption-stop-{active.generation}",
                    )
                shutdown_task = active.shutdown_task

        if failure is not None:
            raise failure
        if off_snapshot is not None:
            await self._publish(off_snapshot)
            return await self.current_snapshot()
        assert shutdown_task is not None
        await asyncio.shield(shutdown_task)
        return await self.current_snapshot()

    async def _run_session(
        self,
        run: _CaptionRun,
        starting: CaptionSnapshot,
    ) -> None:
        failure_snapshot: CaptionSnapshot | None = None
        try:
            if not await self._publish(starting, run=run):
                return
            await run.session.start()

            async with self._lock:
                if not self._run_is_current(run):
                    return
                listening = self._state.mark_listening()
            if not await self._publish(listening, run=run):
                return
            if not run.ready.done():
                run.ready.set_result(listening)

            while True:
                event = await run.session.receive()
                async with self._lock:
                    if not self._run_is_current(run):
                        continue
                    before = self._state.snapshot
                    after = self._apply_event(event)
                if after != before:
                    await self._publish(after, run=run)
        except asyncio.CancelledError:
            if not run.ready.done() and run.shutdown_task is None:
                run.ready.set_result(await self.current_snapshot())
            raise
        except Exception:
            async with self._lock:
                if self._run_is_current(run):
                    before_ready = not run.ready.done()
                    self._desired_enabled = False
                    failure_message = (
                        "Unable to start caption listening."
                        if before_ready
                        else "Caption listening stopped unexpectedly."
                    )
                    failure_snapshot = self._state.fail(failure_message)
                    if before_ready:
                        run.ready.set_exception(
                            CaptionControllerError(
                                "caption_start_failed",
                                "Unable to start caption listening.",
                            )
                        )
            if failure_snapshot is not None:
                await self._publish(failure_snapshot)
        finally:
            cleanup_succeeded = await self._stop_run_once(run)
            cleanup_failure_snapshot: CaptionSnapshot | None = None
            async with self._lock:
                if self._active is run and run.shutdown_task is None:
                    self._active = None
                    if not cleanup_succeeded:
                        self._cleanup_failed = True
                        self._state.set_available(False)
                        cleanup_failure_snapshot = self._state.fail(
                            "Unable to stop caption listening."
                        )
                if not run.ready.done() and run.shutdown_task is None:
                    run.ready.set_result(self._state.snapshot)
            if cleanup_failure_snapshot is not None:
                await self._publish(cleanup_failure_snapshot)

    def _run_is_current(self, run: _CaptionRun) -> bool:
        return (
            self._active is run
            and self._desired_enabled
            and run.generation == self._generation
            and self._state.snapshot.enabled
        )

    def _apply_event(self, event: TranscriptionEvent) -> CaptionSnapshot:
        if isinstance(event, TranscriptionItemRegistered):
            return self._state.register_item(event.item_id)
        if isinstance(event, TranscriptDelta):
            return self._state.append_delta(event.item_id, event.text)
        if isinstance(event, TranscriptCompleted):
            return self._state.complete(event.item_id, event.text)
        raise TypeError("Unsupported transcription event")

    async def _shutdown_run(
        self,
        run: _CaptionRun,
        stopping: CaptionSnapshot,
    ) -> CaptionSnapshot:
        # Explicit OFF owns one cleanup window; lifecycle reaping receives only
        # the time left after the shared session-stop task.
        cleanup_deadline = asyncio.get_running_loop().time() + self._cleanup_timeout_s
        await self._publish(stopping)
        cleanup_succeeded = await self._stop_run_once(run, deadline=cleanup_deadline)
        lifecycle = run.lifecycle_task
        if lifecycle is not None and lifecycle is not asyncio.current_task():
            if not lifecycle.done():
                lifecycle.cancel()
            await self._wait_task_bounded(lifecycle, deadline=cleanup_deadline)

        async with self._lock:
            if self._active is run:
                self._active = None
            if cleanup_succeeded:
                result = self._state.stop()
                if not run.ready.done():
                    run.ready.set_result(result)
            else:
                self._cleanup_failed = True
                self._state.set_available(False)
                result = self._state.fail("Unable to stop caption listening.")
                if not run.ready.done():
                    run.ready.set_exception(
                        CaptionControllerError(
                            "caption_stop_failed",
                            "Unable to stop caption listening.",
                        )
                    )
        await self._publish(result)
        if not cleanup_succeeded:
            raise CaptionControllerError(
                "caption_stop_failed",
                "Unable to stop caption listening.",
            )
        return result

    async def _stop_run_once(
        self,
        run: _CaptionRun,
        *,
        deadline: float | None = None,
    ) -> bool:
        async with self._lock:
            if run.stop_task is None:
                run.stop_task = asyncio.create_task(
                    run.session.stop(),
                    name=f"caption-session-cleanup-{run.generation}",
                )
            stop_task = run.stop_task
        return await self._wait_task_bounded(stop_task, deadline=deadline)

    async def _wait_task_bounded(
        self,
        task: asyncio.Task[object],
        *,
        deadline: float | None = None,
    ) -> bool:
        if task is asyncio.current_task():
            return True
        loop = asyncio.get_running_loop()
        if deadline is None:
            deadline = loop.time() + self._cleanup_timeout_s
        remaining = max(0.0, deadline - loop.time())
        done, _ = await asyncio.wait((task,), timeout=remaining)
        if task not in done:
            task.cancel()
            task.add_done_callback(_consume_task_result)
            return False
        return _task_succeeded(task)

    async def _publish(
        self,
        snapshot: CaptionSnapshot,
        *,
        run: _CaptionRun | None = None,
    ) -> bool:
        async with self._publication_lock:
            async with self._lock:
                if run is not None and not self._run_is_current(run):
                    return False
                snapshot = self._state.snapshot
            await self._publish_dashboard(snapshot)
            display_failed = await self._submit_display(snapshot.display_view())
            if display_failed:
                async with self._lock:
                    before = self._state.snapshot
                    snapshot = self._state.set_display_error("LCD display unavailable.")
                if snapshot != before:
                    await self._publish_dashboard(snapshot)
            return True

    async def _publish_dashboard(self, snapshot: CaptionSnapshot) -> None:
        await self.hub.patch_sections(captions=snapshot.dashboard_state())

    async def _submit_display(self, view: CaptionDisplayView) -> bool:
        if self._display is None or self._display_closed:
            return False
        try:
            await self._display.submit(view)
        except asyncio.CancelledError:
            raise
        except Exception:
            return True
        return False

    async def report_display_error(self, message: str | None) -> CaptionSnapshot:
        """Publish a sanitized LCD failure without changing speech operation."""
        safe_message = None if message is None else "LCD display unavailable."
        async with self._publication_lock:
            async with self._lock:
                before = self._state.snapshot
                snapshot = self._state.set_display_error(safe_message)
            if snapshot != before:
                await self._publish_dashboard(snapshot)
            return snapshot

    async def shutdown(self) -> None:
        """Stop transcription first, then close display output, all idempotently."""
        async with self._lock:
            if self._shutdown_task is None:
                self._shutting_down = True
                self._shutdown_task = asyncio.create_task(
                    self._perform_shutdown(),
                    name="caption-controller-shutdown",
                )
            shutdown_task = self._shutdown_task
        await asyncio.shield(shutdown_task)

    async def _perform_shutdown(self) -> None:
        try:
            try:
                await self._disable()
            except CaptionControllerError as exc:
                if exc.code != "caption_stop_failed":
                    raise
        finally:
            try:
                if self._display is not None and not self._display_closed:
                    close_task = asyncio.create_task(self._display.close())
                    await self._wait_task_bounded(close_task)
                    self._display_closed = True
            finally:
                async with self._lock:
                    self._shutdown_complete = True
