from dataclasses import FrozenInstanceError

import pytest

from asl_glove.captions import (
    CaptionDisplayView,
    CaptionSnapshot,
    CaptionState,
    TranscriptAssembler,
)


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


def test_start_always_clears_previous_transcript_and_errors() -> None:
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
        display_error=None,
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


def test_stop_clears_session_and_returns_exact_not_listening_lcd_body() -> None:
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
        display_error=None,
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
