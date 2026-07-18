import asyncio
from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from asl_glove.captions import (
    CaptionController,
    CaptionControllerError,
    CaptionDisplayView,
    CaptionSnapshot,
    CaptionState,
    TranscriptAssembler,
)
from asl_glove.hub import SensorHub
from asl_glove.openai_transcription import (
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptionEvent,
    TranscriptionItemRegistered,
)


class FakeCaptionSession:
    def __init__(
        self,
        *,
        start_gate: asyncio.Event | None = None,
        start_error: Exception | None = None,
    ) -> None:
        self.start_gate = start_gate
        self.start_error = start_error
        self.start_calls = 0
        self.stop_calls = 0
        self.start_entered = asyncio.Event()
        self.stopped = asyncio.Event()
        self.events: asyncio.Queue[TranscriptionEvent | Exception] = asyncio.Queue()

    async def start(self) -> None:
        self.start_calls += 1
        self.start_entered.set()
        if self.start_gate is not None:
            await self.start_gate.wait()
        if self.start_error is not None:
            raise self.start_error

    async def receive(self) -> TranscriptionEvent:
        event = await self.events.get()
        if isinstance(event, Exception):
            raise event
        return event

    async def stop(self) -> None:
        self.stop_calls += 1
        self.stopped.set()
        if self.start_gate is not None:
            self.start_gate.set()


class RecordingDisplay:
    def __init__(self, *, fail_submit: bool = False) -> None:
        self.fail_submit = fail_submit
        self.start_calls = 0
        self.close_calls = 0
        self.views: list[CaptionDisplayView] = []

    async def start(self) -> None:
        self.start_calls += 1

    async def submit(self, view: CaptionDisplayView) -> bool:
        if self.fail_submit:
            raise RuntimeError("private-value sk-should-never-leak")
        self.views.append(view)
        return True

    async def close(self) -> None:
        self.close_calls += 1


class GatedCaptionHub:
    def __init__(self) -> None:
        self.current: dict[str, object] | None = None
        self._armed = False
        self._blocked_once = False
        self.patch_entered = asyncio.Event()
        self.release_patch = asyncio.Event()

    def arm_next_patch(self) -> None:
        self._armed = True
        self._blocked_once = False
        self.patch_entered.clear()
        self.release_patch.clear()

    async def patch_sections(self, **sections: dict[str, object]) -> int:
        captions = sections["captions"]
        if self._armed and not self._blocked_once:
            self._blocked_once = True
            self.patch_entered.set()
            await self.release_patch.wait()
        self.current = captions
        return 1


async def wait_for_caption_status(hub: SensorHub, status: str) -> dict[str, object]:
    version, dashboard = await hub.snapshot()
    for _ in range(10):
        captions = cast(dict[str, object], dashboard["captions"])
        if captions["status"] == status:
            return captions
        version, dashboard = await asyncio.wait_for(
            hub.wait_for_update(version),
            timeout=0.5,
        )
    raise AssertionError(f"caption status never became {status!r}")


def test_default_caption_state_is_unavailable_disabled_and_json_safe() -> None:
    state = CaptionState()

    assert state.snapshot == CaptionSnapshot(
        available=False,
        enabled=False,
        status="not_listening",
        message="Not listening",
        partial="",
        finalized=(),
        last_error=None,
        display_error=None,
    )
    assert state.dashboard_state() == {
        "available": False,
        "enabled": False,
        "status": "not_listening",
        "message": "Not listening",
        "partial": "",
        "finalized": [],
        "last_error": None,
        "display_error": None,
    }
    assert isinstance(state.dashboard_state()["finalized"], list)


def test_caption_snapshot_is_immutable() -> None:
    snapshot = CaptionState().snapshot

    with pytest.raises(FrozenInstanceError):
        snapshot.message = "changed"  # type: ignore[misc]


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), float("-inf")])
def test_controller_cleanup_timeout_must_be_finite(timeout: float) -> None:
    with pytest.raises(ValueError, match="finite positive real number"):
        CaptionController(
            hub=SensorHub(),
            session_factory=None,
            cleanup_timeout_s=timeout,
        )


def test_start_clears_speech_but_preserves_a_persistent_display_error() -> None:
    state = CaptionState(available=True)
    state.start()
    state.mark_listening()
    state.register_item("old-item")
    state.append_delta("old-item", "old partial")
    state.complete("old-item", "old final")
    state.set_display_error("old LCD error")
    state.fail("old speech error")

    snapshot = state.start()

    assert snapshot == CaptionSnapshot(
        available=True,
        enabled=True,
        status="starting",
        message="Starting listening",
        partial="",
        finalized=(),
        last_error=None,
        display_error="old LCD error",
    )


def test_deltas_append_only_to_their_item_and_never_merge_partials() -> None:
    assembler = TranscriptAssembler(history_limit=4)
    assembler.register_item("item-a")
    assembler.register_item("item-b")

    assembler.append_delta("item-a", "hel")
    assembler.append_delta("item-b", "wor")
    assembler.append_delta("item-a", "lo")

    assert assembler.partial_for("item-a") == "hello"
    assert assembler.partial_for("item-b") == "wor"
    assert assembler.partial == "hello"
    assert assembler.partial not in {"hellowor", "worhello"}


def test_completion_replaces_only_its_partial_and_appends_stripped_text_once() -> None:
    assembler = TranscriptAssembler(history_limit=4)
    assembler.register_item("item-a")
    assembler.register_item("item-b")
    assembler.append_delta("item-a", "draft a")
    assembler.append_delta("item-b", "draft b")

    changed = assembler.complete("item-a", "  final a  ")
    duplicate_changed = assembler.complete("item-a", "different duplicate")

    assert changed is True
    assert duplicate_changed is False
    assert assembler.partial_for("item-a") is None
    assert assembler.partial_for("item-b") == "draft b"
    assert assembler.partial == "draft b"
    assert assembler.finalized == ("final a",)


def test_blank_completion_is_ignored_but_closes_its_item() -> None:
    assembler = TranscriptAssembler(history_limit=4)
    assembler.register_item("blank-item")
    assembler.append_delta("blank-item", "temporary words")

    changed = assembler.complete("blank-item", "   ")
    duplicate_changed = assembler.complete("blank-item", "should stay ignored")
    assembler.append_delta("blank-item", "must not return")

    assert changed is False
    assert duplicate_changed is False
    assert assembler.partial_for("blank-item") is None
    assert assembler.partial == ""
    assert assembler.finalized == ()


def test_finalized_history_is_bounded_and_evicts_the_oldest_text() -> None:
    assembler = TranscriptAssembler(history_limit=2)
    assembler.register_item("item-a")
    assembler.register_item("item-b")
    assembler.register_item("item-c")

    assembler.complete("item-a", "first")
    assembler.complete("item-b", "second")
    assembler.complete("item-c", "third")

    assert assembler.finalized == ("second", "third")


def test_history_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="history_limit must be positive"):
        TranscriptAssembler(history_limit=0)


def test_stop_clears_speech_but_preserves_display_error_and_exact_lcd_body() -> None:
    state = CaptionState(available=True, history_limit=4)
    state.start()
    state.mark_listening()
    state.register_item("item-a")
    state.register_item("item-b")
    state.complete("item-a", "spoken words")
    state.append_delta("item-b", "unfinished")
    state.set_display_error("display failed")

    snapshot = state.stop()

    assert snapshot == CaptionSnapshot(
        available=True,
        enabled=False,
        status="not_listening",
        message="Not listening",
        partial="",
        finalized=(),
        last_error=None,
        display_error="display failed",
    )
    assert state.display_view() == CaptionDisplayView(
        status="not_listening",
        message="Not listening",
        finalized=(),
        partial="",
    )
    assert state.display_view().body == "NOT LISTENING"


def test_dashboard_lists_are_detached_from_internal_history() -> None:
    state = CaptionState(available=True)
    state.start()
    state.mark_listening()
    state.register_item("item-a")
    state.complete("item-a", "safe")
    dashboard = state.dashboard_state()

    finalized = dashboard["finalized"]
    assert isinstance(finalized, list)
    finalized.append("mutated")

    assert state.snapshot.finalized == ("safe",)


def test_out_of_order_completions_flush_in_registered_commit_order() -> None:
    assembler = TranscriptAssembler(history_limit=4)
    assembler.register_item("item-a")
    assembler.register_item("item-b")

    assembler.complete("item-b", "second")

    assert assembler.finalized == ()

    assembler.complete("item-a", "first")

    assert assembler.finalized == ("first", "second")


def test_unknown_items_are_not_implicitly_registered_by_late_events() -> None:
    assembler = TranscriptAssembler(history_limit=4)

    assert assembler.append_delta("unknown", "late partial") is False
    assert assembler.complete("unknown", "late final") is False
    assert assembler.partial == ""
    assert assembler.finalized == ()


def test_stopping_disables_immediately_and_late_transcripts_cannot_mutate_state() -> None:
    state = CaptionState(available=True)
    state.start()
    listening = state.mark_listening()
    state.register_item("active-item")
    state.append_delta("active-item", "accepted")

    stopping = state.mark_stopping()
    state.append_delta("active-item", " but late")
    state.complete("active-item", "late final")
    stopped = state.stop()
    state.register_item("after-stop")
    state.append_delta("after-stop", "must not appear")
    state.complete("after-stop", "must not finalize")
    after_late_events = state.snapshot

    assert listening.enabled is True
    assert listening.status == "listening"
    assert stopping.enabled is False
    assert stopping.status == "stopping"
    assert stopping.partial == "accepted"
    assert stopped.status == "not_listening"
    assert after_late_events == stopped


def test_late_ready_transition_cannot_reactivate_a_stopped_session() -> None:
    state = CaptionState(available=True)
    state.start()
    state.stop()

    snapshot = state.mark_listening()

    assert snapshot.enabled is False
    assert snapshot.status == "not_listening"


def test_display_view_preserves_semantic_fields_and_keeps_partial_separate() -> None:
    state = CaptionState(available=True)
    state.start()
    state.mark_listening()
    state.register_item("item-a")
    state.register_item("item-b")
    state.complete("item-a", "final words")
    state.append_delta("item-b", "partial words")

    view = state.display_view()

    assert view == CaptionDisplayView(
        status="listening",
        message="Listening",
        finalized=("final words",),
        partial="partial words",
    )
    assert view.body == "final words\npartial words"


def test_transcript_tracking_and_recent_duplicate_protection_are_bounded() -> None:
    assembler = TranscriptAssembler(history_limit=2, tracking_limit=3)

    for index in range(10):
        item_id = f"item-{index}"
        assert assembler.register_item(item_id) is True
        assembler.append_delta(item_id, f"partial {index}")

    assert assembler.tracked_item_count == 3
    assert assembler.closed_item_count == 3
    assert assembler.partial_for("item-0") is None
    assert assembler.partial_for("item-9") == "partial 9"
    assert assembler.register_item("item-6") is False


def test_completed_id_dedupe_is_bounded_but_protects_recent_items() -> None:
    assembler = TranscriptAssembler(history_limit=2, tracking_limit=3)

    for index in range(10):
        item_id = f"item-{index}"
        assembler.register_item(item_id)
        assembler.complete(item_id, f"final {index}")

    assert assembler.tracked_item_count == 0
    assert assembler.closed_item_count == 3
    assert assembler.register_item("item-9") is False


@pytest.mark.anyio
async def test_controller_startup_publishes_available_off_state_and_lcd_view() -> None:
    hub = SensorHub()
    display = RecordingDisplay()
    session = FakeCaptionSession()
    controller = CaptionController(
        hub=hub,
        session_factory=lambda: session,
        display=display,
    )

    snapshot = await controller.startup()
    _, dashboard = await hub.snapshot()

    assert snapshot.available is True
    assert snapshot.status == "not_listening"
    assert dashboard["captions"] == snapshot.dashboard_state()
    assert display.start_calls == 1
    assert display.views == [snapshot.display_view()]
    assert display.views[0].body == "NOT LISTENING"

    await controller.shutdown()


@pytest.mark.anyio
async def test_concurrent_idempotent_starts_share_one_session_and_readiness() -> None:
    hub = SensorHub()
    display = RecordingDisplay()
    gate = asyncio.Event()
    sessions: list[FakeCaptionSession] = []

    def session_factory() -> FakeCaptionSession:
        session = FakeCaptionSession(start_gate=gate)
        sessions.append(session)
        return session

    controller = CaptionController(
        hub=hub,
        session_factory=session_factory,
        display=display,
    )
    await controller.startup()

    first = asyncio.create_task(controller.set_listening(True))
    await asyncio.wait_for(asyncio.sleep(0), timeout=0.5)
    second = asyncio.create_task(controller.set_listening(True))
    await asyncio.wait_for(sessions[0].start_entered.wait(), timeout=0.5)

    starting = await controller.current_snapshot()
    assert starting.enabled is True
    assert starting.status == "starting"
    assert len(sessions) == 1

    gate.set()
    first_result, second_result = await asyncio.gather(first, second)

    assert first_result.status == "listening"
    assert second_result == first_result
    assert sessions[0].start_calls == 1

    repeated = await controller.set_listening(True)
    assert repeated.status == "listening"
    assert len(sessions) == 1

    await controller.shutdown()


@pytest.mark.anyio
async def test_stop_during_gated_start_interrupts_and_leaves_no_orphan() -> None:
    hub = SensorHub()
    gate = asyncio.Event()
    session = FakeCaptionSession(start_gate=gate)
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    await controller.startup()
    start_task = asyncio.create_task(controller.set_listening(True))
    await asyncio.wait_for(session.start_entered.wait(), timeout=0.5)

    stopping_task = asyncio.create_task(controller.set_listening(False))
    stopped, interrupted_start = await asyncio.gather(stopping_task, start_task)

    assert stopped.status == "not_listening"
    assert interrupted_start == stopped
    assert session.stop_calls == 1
    assert session.stopped.is_set()
    assert controller.worker_running is False
    _, dashboard = await hub.snapshot()
    assert dashboard["captions"] == stopped.dashboard_state()

    await controller.shutdown()


@pytest.mark.anyio
async def test_concurrent_stops_are_idempotent_and_clear_every_visible_field() -> None:
    hub = SensorHub()
    display = RecordingDisplay()
    session = FakeCaptionSession()
    controller = CaptionController(
        hub=hub,
        session_factory=lambda: session,
        display=display,
    )
    await controller.startup()
    await controller.set_listening(True)
    await session.events.put(TranscriptionItemRegistered("item-a", 1))
    await session.events.put(TranscriptDelta("item-a", "unfinished", 1))
    await wait_for_caption_status(hub, "listening")
    await asyncio.sleep(0)

    first, second = await asyncio.gather(
        controller.set_listening(False),
        controller.set_listening(False),
    )

    assert first == second
    assert first == CaptionSnapshot(
        available=True,
        enabled=False,
        status="not_listening",
        message="Not listening",
        partial="",
        finalized=(),
        last_error=None,
        display_error=None,
    )
    assert session.stop_calls == 1
    assert display.views[-1].body == "NOT LISTENING"

    await controller.shutdown()


@pytest.mark.anyio
async def test_explicit_stop_shares_one_cleanup_deadline_across_owned_tasks() -> None:
    cleanup_timeout_s = 0.08
    scheduler_tolerance_s = 0.04
    stop_gate = asyncio.Event()
    stop_cancelled = asyncio.Event()
    receive_gate = asyncio.Event()
    receive_entered = asyncio.Event()
    receive_cancelled = asyncio.Event()

    class CancellationResistantSession(FakeCaptionSession):
        async def receive(self) -> TranscriptionEvent:
            receive_entered.set()
            try:
                await receive_gate.wait()
            except asyncio.CancelledError:
                receive_cancelled.set()
                await receive_gate.wait()
                raise
            raise RuntimeError("test lifecycle released")

        async def stop(self) -> None:
            self.stop_calls += 1
            self.stopped.set()
            try:
                await stop_gate.wait()
            except asyncio.CancelledError:
                stop_cancelled.set()
                await stop_gate.wait()

    session = CancellationResistantSession()
    controller = CaptionController(
        hub=SensorHub(),
        session_factory=lambda: session,
        cleanup_timeout_s=cleanup_timeout_s,
    )
    await controller.startup()
    await controller.set_listening(True)
    await asyncio.wait_for(receive_entered.wait(), timeout=0.5)
    run = controller._active
    assert run is not None
    started_at = asyncio.get_running_loop().time()

    try:
        with pytest.raises(CaptionControllerError) as captured:
            await asyncio.wait_for(
                controller.set_listening(False),
                timeout=0.5,
            )
        cleanup_elapsed = asyncio.get_running_loop().time() - started_at
        await asyncio.wait_for(stop_cancelled.wait(), timeout=0.2)
        await asyncio.wait_for(receive_cancelled.wait(), timeout=0.2)

        snapshot = await controller.current_snapshot()
        assert captured.value.code == "caption_stop_failed"
        assert snapshot.status == "error"
        assert snapshot.available is False
        assert session.stop_calls == 1
        assert cleanup_elapsed <= cleanup_timeout_s + scheduler_tolerance_s
    finally:
        stop_gate.set()
        receive_gate.set()
        owned_tasks = [
            task
            for task in (run.stop_task, run.lifecycle_task, run.shutdown_task)
            if task is not None
        ]
        await asyncio.wait_for(
            asyncio.gather(*owned_tasks, return_exceptions=True),
            timeout=0.5,
        )
        await controller.shutdown()


@pytest.mark.anyio
async def test_controller_applies_item_events_in_registration_order() -> None:
    hub = SensorHub()
    session = FakeCaptionSession()
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    await controller.startup()
    await controller.set_listening(True)

    await session.events.put(TranscriptionItemRegistered("item-a", 1))
    await session.events.put(TranscriptionItemRegistered("item-b", 2))
    await session.events.put(TranscriptDelta("item-b", "second draft", 2))
    await session.events.put(TranscriptCompleted("item-b", "second", 2))
    await session.events.put(TranscriptCompleted("item-a", "first", 1))

    version, dashboard = await hub.snapshot()
    for _ in range(10):
        captions = cast(dict[str, object], dashboard["captions"])
        if captions["finalized"] == ["first", "second"]:
            break
        version, dashboard = await asyncio.wait_for(
            hub.wait_for_update(version),
            timeout=0.5,
        )

    captions = cast(dict[str, object], dashboard["captions"])
    assert captions["finalized"] == ["first", "second"]
    assert captions["partial"] == ""

    await controller.shutdown()


@pytest.mark.anyio
async def test_late_events_after_stop_are_ignored() -> None:
    hub = SensorHub()
    session = FakeCaptionSession()
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    await controller.startup()
    await controller.set_listening(True)
    await controller.set_listening(False)

    await session.events.put(TranscriptionItemRegistered("late", 1))
    await session.events.put(TranscriptDelta("late", "private late words", 1))
    await session.events.put(TranscriptCompleted("late", "late final", 1))
    await asyncio.sleep(0)

    snapshot = await controller.current_snapshot()
    assert snapshot.status == "not_listening"
    assert snapshot.partial == ""
    assert snapshot.finalized == ()

    await controller.shutdown()


@pytest.mark.anyio
async def test_session_failure_before_ready_is_safe_and_reported_to_starters() -> None:
    hub = SensorHub()
    session = FakeCaptionSession(start_error=RuntimeError("Authorization: Bearer sk-private-value"))
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    await controller.startup()

    with pytest.raises(CaptionControllerError) as caught:
        await controller.set_listening(True)

    snapshot = await controller.current_snapshot()
    assert caught.value.code == "caption_start_failed"
    assert "private" not in caught.value.message
    assert "sk-" not in caught.value.message
    assert snapshot.status == "error"
    assert snapshot.enabled is False
    assert snapshot.last_error == "Unable to start caption listening."
    assert session.stop_calls == 1

    await controller.shutdown()


@pytest.mark.anyio
async def test_session_failure_after_ready_turns_listening_off_without_leaking() -> None:
    hub = SensorHub()
    session = FakeCaptionSession()
    controller = CaptionController(hub=hub, session_factory=lambda: session)
    await controller.startup()
    await controller.set_listening(True)

    await session.events.put(RuntimeError("api_key=sk-private-value"))
    captions = await wait_for_caption_status(hub, "error")

    assert captions["enabled"] is False
    assert captions["last_error"] == "Caption listening stopped unexpectedly."
    assert "private" not in str(captions)
    assert "sk-" not in str(captions)
    assert session.stop_calls == 1

    await controller.shutdown()


@pytest.mark.anyio
async def test_display_failures_are_isolated_and_publicly_sanitized() -> None:
    hub = SensorHub()
    session = FakeCaptionSession()
    display = RecordingDisplay(fail_submit=True)
    controller = CaptionController(
        hub=hub,
        session_factory=lambda: session,
        display=display,
    )

    await asyncio.wait_for(controller.startup(), timeout=0.5)
    listening = await asyncio.wait_for(controller.set_listening(True), timeout=0.5)

    assert listening.status == "listening"
    snapshot = await controller.current_snapshot()
    assert snapshot.status == "listening"
    assert snapshot.display_error == "LCD display unavailable."
    assert "private" not in str(snapshot)
    assert "sk-" not in str(snapshot)

    await controller.report_display_error(None)
    assert (await controller.current_snapshot()).display_error is None

    await controller.shutdown()


@pytest.mark.anyio
async def test_display_error_publication_cannot_be_overwritten_by_stale_snapshot() -> None:
    hub = GatedCaptionHub()
    controller = CaptionController(
        hub=hub,
        session_factory=lambda: FakeCaptionSession(),
    )
    await controller.startup()
    stale = await controller.current_snapshot()
    hub.arm_next_patch()

    normal_publication = asyncio.create_task(controller._publish(stale))
    await asyncio.wait_for(hub.patch_entered.wait(), timeout=0.5)
    error_publication = asyncio.create_task(
        controller.report_display_error("driver secret sk-do-not-publish")
    )

    hub.release_patch.set()
    await asyncio.gather(normal_publication, error_publication)

    snapshot = await controller.current_snapshot()
    assert snapshot.display_error == "LCD display unavailable."
    assert hub.current == snapshot.dashboard_state()
    assert "sk-" not in str(hub.current)
    await controller.shutdown()


@pytest.mark.anyio
async def test_shutdown_stops_session_before_closing_display() -> None:
    order: list[str] = []

    class OrderedSession(FakeCaptionSession):
        async def stop(self) -> None:
            order.append("session.stop")
            await super().stop()

    class OrderedDisplay(RecordingDisplay):
        async def close(self) -> None:
            order.append("display.close")
            await super().close()

    session = OrderedSession()
    display = OrderedDisplay()
    controller = CaptionController(
        hub=SensorHub(),
        session_factory=lambda: session,
        display=display,
    )
    await controller.startup()
    await controller.set_listening(True)

    await controller.shutdown()
    await controller.shutdown()

    assert order == ["session.stop", "display.close"]
    assert display.close_calls == 1


@pytest.mark.anyio
async def test_concurrent_shutdown_calls_share_one_display_close() -> None:
    close_entered = asyncio.Event()
    close_gate = asyncio.Event()

    class GatedDisplay(RecordingDisplay):
        async def close(self) -> None:
            self.close_calls += 1
            close_entered.set()
            await close_gate.wait()

    display = GatedDisplay()
    controller = CaptionController(
        hub=SensorHub(),
        session_factory=lambda: FakeCaptionSession(),
        display=display,
    )
    await controller.startup()

    first = asyncio.create_task(controller.shutdown())
    second = asyncio.create_task(controller.shutdown())
    await asyncio.wait_for(close_entered.wait(), timeout=0.5)
    close_gate.set()
    await asyncio.gather(first, second)

    assert display.close_calls == 1
