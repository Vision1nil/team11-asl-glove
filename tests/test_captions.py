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

    assembler.append_delta("item-a", "hel")
    assembler.append_delta("item-b", "wor")
    assembler.append_delta("item-a", "lo")

    assert assembler.partial_for("item-a") == "hello"
    assert assembler.partial_for("item-b") == "wor"
    assert assembler.partial == "hello"
    assert assembler.partial not in {"hellowor", "worhello"}


def test_completion_replaces_only_its_partial_and_appends_stripped_text_once() -> None:
    assembler = TranscriptAssembler(history_limit=4)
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
    assert state.display_view() == CaptionDisplayView(body="NOT LISTENING")


def test_dashboard_lists_are_detached_from_internal_history() -> None:
    state = CaptionState(available=True)
    state.start()
    state.complete("item-a", "safe")
    dashboard = state.dashboard_state()

    finalized = dashboard["finalized"]
    assert isinstance(finalized, list)
    finalized.append("mutated")

    assert state.snapshot.finalized == ("safe",)
