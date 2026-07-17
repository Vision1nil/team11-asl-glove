"""Pure, in-memory caption state shared by the dashboard and LCD layers.

``CaptionState`` is the small transition API intended for the later controller:
start a clean session, mark it listening, register committed item IDs in order,
apply item-keyed transcript events, then stop or fail it. Every public read
returns an immutable snapshot or a fresh JSON-safe mapping, so callers cannot
mutate the stored session.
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
        self._display_error = None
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
