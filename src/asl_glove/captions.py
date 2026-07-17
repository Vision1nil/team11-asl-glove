"""Pure, in-memory caption state shared by the dashboard and LCD layers.

``CaptionState`` is the small transition API intended for the later controller:
start a clean session, mark it listening, apply item-keyed transcript events,
then stop or fail it. Every public read returns an immutable snapshot or a
fresh JSON-safe mapping, so callers cannot mutate the stored session.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Literal, TypeAlias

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
    """Text body for a semantic LCD render."""

    body: str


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
        """Return the current semantic LCD body without hardware concerns."""
        if self.status == "not_listening":
            return CaptionDisplayView(body="NOT LISTENING")

        visible_text = "\n".join((*self.finalized, self.partial)).strip()
        return CaptionDisplayView(body=visible_text or self.message)


class TranscriptAssembler:
    """Assemble OpenAI transcript events without mixing item partials.

    Deltas are stored by ``item_id``. The public ``partial`` is only the most
    recently updated unfinished item, never a concatenation of concurrent
    items. Completion IDs remain closed for the session so duplicate or late
    events cannot append finalized text twice or resurrect a partial.
    """

    def __init__(self, *, history_limit: int) -> None:
        if isinstance(history_limit, bool) or history_limit <= 0:
            raise ValueError("history_limit must be positive")
        self._partials: OrderedDict[str, str] = OrderedDict()
        self._completed_item_ids: set[str] = set()
        self._finalized: deque[str] = deque(maxlen=history_limit)

    @property
    def partial(self) -> str:
        if not self._partials:
            return ""
        return next(reversed(self._partials.values())).strip()

    @property
    def finalized(self) -> tuple[str, ...]:
        return tuple(self._finalized)

    def partial_for(self, item_id: str) -> str | None:
        partial = self._partials.get(item_id)
        return None if partial is None else partial.strip()

    def append_delta(self, item_id: str, delta: str) -> bool:
        """Append one delta to its item and make that item the visible partial."""
        if item_id in self._completed_item_ids or not delta:
            return False
        self._partials[item_id] = self._partials.get(item_id, "") + delta
        self._partials.move_to_end(item_id)
        return True

    def complete(self, item_id: str, transcript: str) -> bool:
        """Close one item and append its nonblank final transcript exactly once."""
        if item_id in self._completed_item_ids:
            return False
        self._completed_item_ids.add(item_id)
        self._partials.pop(item_id, None)

        finalized = transcript.strip()
        if not finalized:
            return False
        self._finalized.append(finalized)
        return True

    def clear(self) -> None:
        """Discard all transcript data and completion IDs for a fresh session."""
        self._partials.clear()
        self._completed_item_ids.clear()
        self._finalized.clear()


class CaptionState:
    """Mutable transition owner with immutable, detached public views."""

    def __init__(self, *, available: bool = False, history_limit: int = 8) -> None:
        self._available = available
        self._enabled = False
        self._status: CaptionStatus = "not_listening"
        self._message = "Not listening"
        self._last_error: str | None = None
        self._display_error: str | None = None
        self._transcript = TranscriptAssembler(history_limit=history_limit)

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
        self._display_error = None
        return self.snapshot

    def mark_listening(self) -> CaptionSnapshot:
        """Mark the started session ready to receive transcript events."""
        self._enabled = True
        self._status = "listening"
        self._message = "Listening"
        self._last_error = None
        return self.snapshot

    def mark_stopping(self) -> CaptionSnapshot:
        """Mark the enabled session as closing before resources are released."""
        self._status = "stopping"
        self._message = "Stopping listening"
        return self.snapshot

    def append_delta(self, item_id: str, delta: str) -> CaptionSnapshot:
        self._transcript.append_delta(item_id, delta)
        return self.snapshot

    def complete(self, item_id: str, transcript: str) -> CaptionSnapshot:
        self._transcript.complete(item_id, transcript)
        return self.snapshot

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
        """Disable listening and discard every session transcript and error."""
        self._transcript.clear()
        self._enabled = False
        self._status = "not_listening"
        self._message = "Not listening"
        self._last_error = None
        self._display_error = None
        return self.snapshot


def default_caption_dashboard_state() -> CaptionDashboardState:
    """Build the exact fresh caption section used by the dashboard hub."""
    return CaptionState().dashboard_state()
