"""Pixel-safe caption rendering and an optional R4 ST7789 display boundary."""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol

from PIL import Image, ImageDraw, ImageFont

from .captions import CaptionDisplayView

FRAME_WIDTH = 320
FRAME_HEIGHT = 240

PAPER = (247, 244, 236)
INK = (27, 30, 35)
COBALT = (42, 70, 125)
AMBER = (181, 119, 31)
MUTED_INK = (97, 99, 102)
RULE = (205, 199, 187)
PARTIAL_PAPER = (239, 235, 225)

_PIN_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_OFF_VIEW = CaptionDisplayView(
    status="not_listening",
    message="Not listening",
    finalized=(),
    partial="",
)

FontRole = Literal["status", "label", "body", "partial", "error"]
LineRegion = Literal["status", "header", "message", "finalized", "partial"]


class DisplayError(RuntimeError):
    """A safe, user-facing LCD configuration or hardware failure."""


class DisplaySink(Protocol):
    """Blocking frame-output boundary used by the asynchronous worker."""

    def show(self, frame: Image.Image) -> None:
        """Send a complete frame to the display."""

    def close(self) -> None:
        """Release display resources."""


@dataclass(frozen=True, slots=True)
class FrameRegion:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def contains(self, box: tuple[int, int, int, int]) -> bool:
        left, top, right, bottom = box
        return (
            self.left <= left and self.top <= top and right <= self.right and bottom <= self.bottom
        )


@dataclass(frozen=True, slots=True)
class CaptionTextLine:
    text: str
    position: tuple[int, int]
    box: tuple[int, int, int, int]
    region: LineRegion
    font_role: FontRole
    color: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class CaptionFrameLayout:
    mode: str
    heading: str
    heading_lines: tuple[CaptionTextLine, ...] = ()
    message_lines: tuple[CaptionTextLine, ...] = ()
    finalized_lines: tuple[CaptionTextLine, ...] = ()
    partial_lines: tuple[CaptionTextLine, ...] = ()

    @property
    def lines(self) -> tuple[CaptionTextLine, ...]:
        return (
            *self.heading_lines,
            *self.message_lines,
            *self.finalized_lines,
            *self.partial_lines,
        )


class CaptionFrameRenderer:
    """Render structured caption state to a deterministic 320x240 RGB frame."""

    margin = 16
    finalized_region = FrameRegion(16, 48, 304, 160)
    partial_region = FrameRegion(16, 190, 304, 229)
    message_region = FrameRegion(24, 92, 296, 190)

    def __init__(self, *, font_path: str | Path | None = None) -> None:
        self._measurement_frame = Image.new("RGB", (1, 1))
        self._draw = ImageDraw.Draw(self._measurement_frame)
        resolved_font = self._resolve_font(font_path)
        self._fonts = {
            "status": self._load_font(resolved_font, 28),
            "label": self._load_font(resolved_font, 14),
            "body": self._load_font(resolved_font, 21),
            "partial": self._load_font(resolved_font, 18),
            "error": self._load_font(resolved_font, 22),
        }

    def render(self, view: CaptionDisplayView) -> Image.Image:
        """Create one complete RGB frame without touching display hardware."""
        layout = self.layout(view)
        frame = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), PAPER)
        draw = ImageDraw.Draw(frame)

        if layout.mode == "listening":
            draw.line(
                (self.margin, 40, FRAME_WIDTH - self.margin, 40),
                fill=COBALT,
                width=2,
            )
            draw.rectangle(
                (
                    0,
                    self.partial_region.top - 10,
                    FRAME_WIDTH,
                    FRAME_HEIGHT,
                ),
                fill=PARTIAL_PAPER,
            )
            draw.line(
                (
                    self.margin,
                    self.partial_region.top - 10,
                    FRAME_WIDTH - self.margin,
                    self.partial_region.top - 10,
                ),
                fill=RULE,
                width=1,
            )
            current_font = self._fonts["label"]
            draw.text(
                (self.margin, 166),
                "CURRENT",
                font=current_font,
                fill=MUTED_INK,
                anchor="lt",
            )

        for line in layout.lines:
            draw.text(
                line.position,
                line.text,
                font=self._fonts[line.font_role],
                fill=line.color,
                anchor="lt",
            )
        return frame

    def layout(self, view: CaptionDisplayView) -> CaptionFrameLayout:
        """Return testable pixel metadata for one semantic display view."""
        if view.status == "not_listening":
            return self._centered_layout("not_listening", "NOT LISTENING", COBALT)
        if view.status == "starting":
            return self._centered_layout("starting", "STARTING...", AMBER)
        if view.status == "stopping":
            return self._centered_layout("stopping", "STOPPING...", AMBER)
        if view.status == "error":
            return self._error_layout(view.message)
        return self._listening_layout(view)

    def measure_text(self, text: str, *, font_role: FontRole = "body") -> float:
        """Measure text in rendered pixels using Pillow's shaping metrics."""
        return self._draw.textlength(text, font=self._fonts[font_role])

    def wrap_text(
        self,
        text: str,
        *,
        max_width: int | float,
        font_role: FontRole = "body",
    ) -> tuple[str, ...]:
        """Wrap words by measured pixel width, splitting an overlong word."""
        if max_width <= 0:
            raise ValueError("max_width must be positive")

        wrapped: list[str] = []
        paragraphs = text.splitlines() or [text]
        for paragraph in paragraphs:
            words = paragraph.split()
            if not words:
                continue
            current = ""
            for word in words:
                candidate = word if not current else f"{current} {word}"
                if self.measure_text(candidate, font_role=font_role) <= max_width:
                    current = candidate
                    continue
                if current:
                    wrapped.append(current)
                    current = ""
                if self.measure_text(word, font_role=font_role) <= max_width:
                    current = word
                    continue
                pieces = self._split_word(word, max_width=max_width, font_role=font_role)
                wrapped.extend(pieces[:-1])
                current = pieces[-1]
            if current:
                wrapped.append(current)
        return tuple(wrapped)

    def _split_word(
        self,
        word: str,
        *,
        max_width: int | float,
        font_role: FontRole,
    ) -> tuple[str, ...]:
        pieces: list[str] = []
        remainder = word
        while remainder:
            low = 1
            high = len(remainder)
            fitting = 0
            while low <= high:
                midpoint = (low + high) // 2
                if self.measure_text(remainder[:midpoint], font_role=font_role) <= max_width:
                    fitting = midpoint
                    low = midpoint + 1
                else:
                    high = midpoint - 1
            if fitting == 0:
                fitting = 1
            pieces.append(remainder[:fitting])
            remainder = remainder[fitting:]
        return tuple(pieces)

    def _centered_layout(
        self,
        mode: str,
        heading: str,
        color: tuple[int, int, int],
    ) -> CaptionFrameLayout:
        line = self._centered_line(
            heading,
            region="status",
            font_role="status",
            color=color,
        )
        return CaptionFrameLayout(
            mode=mode,
            heading=heading,
            heading_lines=(line,),
        )

    def _error_layout(self, message: str) -> CaptionFrameLayout:
        heading = self._line(
            "ERROR",
            x=self.margin,
            y=31,
            region="header",
            font_role="error",
            color=AMBER,
        )
        safe_message = message.strip() or "Check the dashboard, then try listening again."
        wrapped = self.wrap_text(
            safe_message,
            max_width=self.message_region.width,
            font_role="body",
        )
        lines = self._fit_lines(
            wrapped,
            region=self.message_region,
            font_role="body",
            color=INK,
            newest=False,
        )
        return CaptionFrameLayout(
            mode="error",
            heading="ERROR",
            heading_lines=(heading,),
            message_lines=lines,
        )

    def _listening_layout(self, view: CaptionDisplayView) -> CaptionFrameLayout:
        heading = self._line(
            "LISTENING",
            x=self.margin,
            y=13,
            region="header",
            font_role="label",
            color=COBALT,
        )
        finalized_wrapped: list[str] = []
        for utterance in view.finalized:
            finalized_wrapped.extend(
                self.wrap_text(
                    utterance,
                    max_width=self.finalized_region.width,
                    font_role="body",
                )
            )
        finalized = self._fit_lines(
            tuple(finalized_wrapped),
            region=self.finalized_region,
            font_role="body",
            color=INK,
            newest=True,
            align_bottom=True,
        )
        partial_wrapped = self.wrap_text(
            view.partial,
            max_width=self.partial_region.width,
            font_role="partial",
        )
        partial = self._fit_lines(
            partial_wrapped,
            region=self.partial_region,
            font_role="partial",
            color=COBALT,
            newest=True,
        )
        return CaptionFrameLayout(
            mode="listening",
            heading="LISTENING",
            heading_lines=(heading,),
            finalized_lines=finalized,
            partial_lines=partial,
        )

    def _fit_lines(
        self,
        texts: tuple[str, ...],
        *,
        region: FrameRegion,
        font_role: FontRole,
        color: tuple[int, int, int],
        newest: bool,
        align_bottom: bool = False,
    ) -> tuple[CaptionTextLine, ...]:
        line_height = self._line_height(font_role)
        capacity = max(1, region.height // line_height)
        visible = texts[-capacity:] if newest else texts[:capacity]
        used_height = len(visible) * line_height
        y = region.bottom - used_height if align_bottom else region.top
        lines: list[CaptionTextLine] = []
        line_region: LineRegion = "partial" if font_role == "partial" else "finalized"
        if region == self.message_region:
            line_region = "message"
        for text in visible:
            lines.append(
                self._line(
                    text,
                    x=region.left,
                    y=y,
                    region=line_region,
                    font_role=font_role,
                    color=color,
                )
            )
            y += line_height
        return tuple(lines)

    def _centered_line(
        self,
        text: str,
        *,
        region: LineRegion,
        font_role: FontRole,
        color: tuple[int, int, int],
    ) -> CaptionTextLine:
        font = self._fonts[font_role]
        measured = self._draw.textbbox((0, 0), text, font=font, anchor="lt")
        width = measured[2] - measured[0]
        height = measured[3] - measured[1]
        x = (FRAME_WIDTH - width) // 2
        y = (FRAME_HEIGHT - height) // 2
        return self._line(
            text,
            x=x,
            y=y,
            region=region,
            font_role=font_role,
            color=color,
        )

    def _line(
        self,
        text: str,
        *,
        x: int,
        y: int,
        region: LineRegion,
        font_role: FontRole,
        color: tuple[int, int, int],
    ) -> CaptionTextLine:
        box = self._draw.textbbox(
            (x, y),
            text,
            font=self._fonts[font_role],
            anchor="lt",
        )
        return CaptionTextLine(
            text=text,
            position=(x, y),
            box=box,
            region=region,
            font_role=font_role,
            color=color,
        )

    def _line_height(self, font_role: FontRole) -> int:
        box = self._draw.textbbox(
            (0, 0),
            "Ag",
            font=self._fonts[font_role],
            anchor="lt",
        )
        return box[3] - box[1] + 4

    @staticmethod
    def _resolve_font(font_path: str | Path | None) -> Path | None:
        candidates = []
        if font_path is not None:
            candidates.append(Path(font_path).expanduser())
        candidates.extend(
            (
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
                Path("/usr/local/share/fonts/DejaVuSans.ttf"),
                Path("/Library/Fonts/DejaVuSans.ttf"),
            )
        )
        return next((candidate for candidate in candidates if candidate.is_file()), None)

    @staticmethod
    def _load_font(font_path: Path | None, size: int) -> ImageFont.ImageFont:
        if font_path is not None:
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                pass
        return ImageFont.load_default()


class NoopDisplaySink:
    """Explicitly disabled LCD output."""

    def show(self, frame: Image.Image) -> None:
        del frame

    def close(self) -> None:
        return


class ST7789DisplaySink:
    """Blocking adapter around the Adafruit ST7789 driver's ``image`` call."""

    def __init__(
        self,
        driver: object,
        gpio: tuple[object, ...],
        *,
        backlight: object | None,
    ) -> None:
        self._driver = driver
        self._gpio = gpio
        self._backlight = backlight
        self._closed = False

    def show(self, frame: Image.Image) -> None:
        if self._closed:
            raise DisplayError("LCD is already closed.")
        try:
            self._driver.image(frame)  # type: ignore[attr-defined]
        except DisplayError:
            raise
        except Exception as exc:
            raise DisplayError(_safe_failure("LCD update failed", exc)) from None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        failed = False
        if self._backlight is not None:
            try:
                self._backlight.value = False  # type: ignore[attr-defined]
            except Exception:
                failed = True
        for gpio in reversed(self._gpio):
            try:
                gpio.deinit()  # type: ignore[attr-defined]
            except Exception:
                failed = True
        if failed:
            raise DisplayError("LCD shutdown failed (hardware cleanup error).")


def create_display_sink(
    *,
    enabled: bool,
    chip_select: str = "CE0",
    data_command: str = "D25",
    reset: str = "D24",
    backlight: str | None = None,
    rotation: int = 90,
    baudrate: int = 24_000_000,
    module_importer: Callable[[str], object] = import_module,
) -> DisplaySink:
    """Build disabled output or explicitly initialize the real R4 LCD."""
    if not enabled:
        return NoopDisplaySink()
    if isinstance(rotation, bool) or rotation not in {0, 90, 180, 270}:
        raise DisplayError("LCD rotation must be one of 0, 90, 180, or 270.")
    if isinstance(baudrate, bool) or baudrate <= 0:
        raise DisplayError("LCD baudrate must be positive.")

    pin_names = (chip_select, data_command, reset)
    if backlight is not None:
        pin_names = (*pin_names, backlight)
    for pin_name in pin_names:
        if not isinstance(pin_name, str) or not _PIN_NAME.fullmatch(pin_name):
            raise DisplayError("LCD pin names must use board symbols such as CE0 or D25.")

    try:
        board = module_importer("board")
        digitalio = module_importer("digitalio")
        st7789 = module_importer("adafruit_rgb_display.st7789")
    except Exception:
        raise DisplayError(
            "LCD support is unavailable; install the R4 display dependencies."
        ) from None

    resolved: list[object] = []
    for pin_name in pin_names:
        try:
            resolved.append(getattr(board, pin_name))
        except (AttributeError, TypeError):
            raise DisplayError(f"LCD pin {pin_name} is not available on this R4.") from None

    gpio: list[object] = []
    backlight_gpio: object | None = None
    try:
        for pin in resolved[:3]:
            gpio.append(digitalio.DigitalInOut(pin))  # type: ignore[attr-defined]
        if backlight is not None:
            backlight_gpio = digitalio.DigitalInOut(resolved[3])  # type: ignore[attr-defined]
            gpio.append(backlight_gpio)
            backlight_gpio.direction = digitalio.Direction.OUTPUT  # type: ignore[attr-defined]
            backlight_gpio.value = True  # type: ignore[attr-defined]
        spi = board.SPI()  # type: ignore[attr-defined]
        driver = st7789.ST7789(  # type: ignore[attr-defined]
            spi,
            cs=gpio[0],
            dc=gpio[1],
            rst=gpio[2],
            width=240,
            height=320,
            rotation=rotation,
            baudrate=baudrate,
        )
    except Exception:
        if backlight_gpio is not None:
            with suppress(Exception):
                backlight_gpio.value = False  # type: ignore[attr-defined]
        _close_gpio(gpio)
        raise DisplayError("LCD initialization failed; check its wiring and settings.") from None

    return ST7789DisplaySink(driver, tuple(gpio), backlight=backlight_gpio)


ToThread = Callable[..., Awaitable[object]]
ErrorCallback = Callable[[str | None], object]
Sleep = Callable[[float], Awaitable[None]]


class CaptionDisplayWorker:
    """Coalesce caption frames and keep blocking SPI work off the event loop."""

    _STOP = object()

    def __init__(
        self,
        sink: DisplaySink,
        *,
        renderer: CaptionFrameRenderer | object | None = None,
        on_display_error: ErrorCallback | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
        to_thread: ToThread = asyncio.to_thread,
        partial_redraw_interval: float = 0.25,
    ) -> None:
        if partial_redraw_interval < 0:
            raise ValueError("partial_redraw_interval cannot be negative")
        self._sink = sink
        self._renderer = renderer or CaptionFrameRenderer()
        self._on_display_error = on_display_error
        self._monotonic = monotonic
        self._sleep = sleep
        self._to_thread = to_thread
        self._partial_redraw_interval = partial_redraw_interval
        self._queue: asyncio.Queue[CaptionDisplayView | object] = asyncio.Queue(maxsize=1)
        self._task: asyncio.Task[None] | None = None
        self._last_submitted: CaptionDisplayView | None = None
        self._last_rendered: CaptionDisplayView | None = None
        self._last_render_at: float | None = None
        self._active_error: str | None = None
        self._closing = False
        self._closed = False
        self._closed_event = asyncio.Event()

    async def start(self) -> None:
        if self._closed:
            return
        self._ensure_task()

    async def submit(self, view: CaptionDisplayView) -> bool:
        """Offer one semantic view, replacing an older queued value."""
        if self._closing or self._closed or view == self._last_submitted:
            return False
        self._ensure_task()
        self._last_submitted = view
        self._replace_queued(view)
        return True

    async def wait_idle(self) -> None:
        """Wait until every currently queued or rendering frame finishes."""
        await self._queue.join()

    async def close(self) -> None:
        """Best-effort one final off frame, then release the sink exactly once."""
        if self._closed:
            return
        if self._closing:
            await self._closed_event.wait()
            return
        self._closing = True
        self._ensure_task()
        self._replace_queued(self._STOP)
        await self._closed_event.wait()

    def _ensure_task(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    def _replace_queued(self, item: CaptionDisplayView | object) -> None:
        try:
            self._queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        else:
            self._queue.task_done()
        self._queue.put_nowait(item)

    async def _run(self) -> None:
        try:
            while True:
                item = await self._queue.get()
                drained = 0
                try:
                    candidate = item
                    candidate, additional = self._drain_latest(candidate)
                    drained += additional
                    if candidate is self._STOP:
                        await self._show_view(_OFF_VIEW, force=True)
                        return
                    assert isinstance(candidate, CaptionDisplayView)
                    delay = self._partial_delay(candidate)
                    if delay > 0:
                        await self._sleep(delay)
                        candidate, additional = self._drain_latest(candidate)
                        drained += additional
                        if candidate is self._STOP:
                            await self._show_view(_OFF_VIEW, force=True)
                            return
                        assert isinstance(candidate, CaptionDisplayView)
                    await self._show_view(candidate)
                finally:
                    self._queue.task_done()
                    for _ in range(drained):
                        self._queue.task_done()
        finally:
            await self._close_sink()
            self._closed = True
            self._closed_event.set()

    def _drain_latest(
        self,
        candidate: CaptionDisplayView | object,
    ) -> tuple[CaptionDisplayView | object, int]:
        drained = 0
        while True:
            try:
                candidate = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return candidate, drained
            drained += 1

    def _partial_delay(self, candidate: CaptionDisplayView) -> float:
        if (
            self._last_rendered is None
            or self._last_render_at is None
            or not _only_partial_changed(self._last_rendered, candidate)
        ):
            return 0.0
        elapsed = self._monotonic() - self._last_render_at
        return max(0.0, self._partial_redraw_interval - elapsed)

    async def _show_view(
        self,
        view: CaptionDisplayView,
        *,
        force: bool = False,
    ) -> None:
        if not force and view == self._last_rendered:
            return
        try:
            frame = self._renderer.render(view)  # type: ignore[attr-defined]
            await self._to_thread(self._sink.show, frame)
        except Exception as exc:
            await self._set_error(_safe_failure("LCD update failed", exc))
        else:
            if self._active_error is not None:
                await self._set_error(None)
        self._last_rendered = view
        self._last_render_at = self._monotonic()

    async def _close_sink(self) -> None:
        try:
            await self._to_thread(self._sink.close)
        except Exception as exc:
            await self._set_error(_safe_failure("LCD shutdown failed", exc))

    async def _set_error(self, message: str | None) -> None:
        if message == self._active_error:
            return
        self._active_error = message
        callback = self._on_display_error
        if callback is None:
            return
        try:
            result = callback(message)
            if inspect.isawaitable(result):
                await result
        except Exception:
            return


def _only_partial_changed(
    previous: CaptionDisplayView,
    current: CaptionDisplayView,
) -> bool:
    return (
        previous.status == "listening"
        and current.status == "listening"
        and previous.message == current.message
        and previous.finalized == current.finalized
        and previous.partial != current.partial
    )


def _close_gpio(gpio: list[object]) -> None:
    for resource in reversed(gpio):
        with suppress(Exception):
            resource.deinit()  # type: ignore[attr-defined]


def _safe_failure(action: str, error: BaseException) -> str:
    return f"{action} ({type(error).__name__})."
