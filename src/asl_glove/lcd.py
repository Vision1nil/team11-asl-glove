"""Pixel-safe caption rendering and an optional R4 ST7789 display boundary."""

from __future__ import annotations

import asyncio
import inspect
import math
import re
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from pathlib import Path
from typing import Literal, Protocol

from PIL import Image, ImageDraw, ImageFont

from .captions import CaptionDisplayView

FRAME_WIDTH = 320
FRAME_HEIGHT = 240

# Provider strings are tailed before any shaping work. This is far beyond the
# text visible on a 320x240 frame while bounding CPU and memory for bad input.
MAX_RENDER_TEXT_CHARS = 4_096
# Prefix searches never shape an unbounded substring, keeping long-word work
# linear in input length with a small constant upper bound.
MAX_WORD_FRAGMENT_CHARS = 128
LANDSCAPE_ROTATIONS = frozenset({90, 270})
HARDWARE_SPI_CHIP_SELECT = "CE0"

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
            "error": self._load_font(resolved_font, 24),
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
        box = self._draw.textbbox(
            (0, 0),
            text,
            font=self._fonts[font_role],
            anchor="lt",
        )
        return float(box[2] - box[0])

    def wrap_text(
        self,
        text: str,
        *,
        max_width: int | float,
        font_role: FontRole = "body",
    ) -> tuple[str, ...]:
        """Wrap a bounded newest text tail by measured rendered pixel width."""
        if max_width <= 0:
            raise ValueError("max_width must be positive")

        text = _newest_text_tail(text)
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
        current: list[str] = []
        current_width = 0.0
        for character in word:
            character_width = self.measure_text(character, font_role=font_role)
            if current and (
                current_width + character_width > max_width
                or len(current) >= MAX_WORD_FRAGMENT_CHARS
            ):
                pieces.extend(
                    self._verify_word_fragment(
                        "".join(current),
                        max_width=max_width,
                        font_role=font_role,
                    )
                )
                current = []
                current_width = 0.0
            current.append(character)
            current_width += character_width
        if current:
            pieces.extend(
                self._verify_word_fragment(
                    "".join(current),
                    max_width=max_width,
                    font_role=font_role,
                )
            )
        return tuple(pieces)

    def _verify_word_fragment(
        self,
        fragment: str,
        *,
        max_width: int | float,
        font_role: FontRole,
    ) -> tuple[str, ...]:
        if self.measure_text(fragment, font_role=font_role) <= max_width:
            return (fragment,)
        if len(fragment) == 1:
            return (fragment,)
        midpoint = max(1, len(fragment) // 2)
        return (
            *self._verify_word_fragment(
                fragment[:midpoint],
                max_width=max_width,
                font_role=font_role,
            ),
            *self._verify_word_fragment(
                fragment[midpoint:],
                max_width=max_width,
                font_role=font_role,
            ),
        )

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
        for utterance in _newest_utterance_tail(view.finalized):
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
        font = self._fonts[font_role]
        relative_box = self._draw.textbbox(
            (0, 0),
            text,
            font=font,
            anchor="lt",
        )
        draw_x = x - relative_box[0]
        draw_y = y - relative_box[1]
        box = self._draw.textbbox(
            (draw_x, draw_y),
            text,
            font=font,
            anchor="lt",
        )
        return CaptionTextLine(
            text=text,
            position=(draw_x, draw_y),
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
        return ImageFont.load_default(size=size)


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
        rotation: int,
    ) -> None:
        _validate_caption_rotation(rotation)
        self._driver = driver
        self._gpio = gpio
        self._backlight = backlight
        self._closed = False

    def show(self, frame: Image.Image) -> None:
        if self._closed:
            raise DisplayError("LCD is already closed.")
        if frame.mode != "RGB" or frame.size != (FRAME_WIDTH, FRAME_HEIGHT):
            raise DisplayError("LCD frames must be RGB images sized 320x240.")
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
    _validate_caption_rotation(rotation)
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
        chip_select_gpio: object | None = None
        if chip_select != HARDWARE_SPI_CHIP_SELECT:
            chip_select_gpio = digitalio.DigitalInOut(resolved[0])  # type: ignore[attr-defined]
            gpio.append(chip_select_gpio)
        data_command_gpio = digitalio.DigitalInOut(resolved[1])  # type: ignore[attr-defined]
        gpio.append(data_command_gpio)
        reset_gpio = digitalio.DigitalInOut(resolved[2])  # type: ignore[attr-defined]
        gpio.append(reset_gpio)
        if backlight is not None:
            backlight_gpio = digitalio.DigitalInOut(resolved[3])  # type: ignore[attr-defined]
            gpio.append(backlight_gpio)
            backlight_gpio.direction = digitalio.Direction.OUTPUT  # type: ignore[attr-defined]
            backlight_gpio.value = True  # type: ignore[attr-defined]
        spi = board.SPI()  # type: ignore[attr-defined]
        driver = st7789.ST7789(  # type: ignore[attr-defined]
            spi,
            cs=chip_select_gpio,
            dc=data_command_gpio,
            rst=reset_gpio,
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

    return ST7789DisplaySink(
        driver,
        tuple(gpio),
        backlight=backlight_gpio,
        rotation=rotation,
    )


ToThread = Callable[..., Awaitable[object]]
ErrorCallback = Callable[[str | None], object]
Sleep = Callable[[float], Awaitable[None]]


class _DisplayIOTimeout(TimeoutError):
    pass


async def daemon_to_thread(
    function: Callable[..., object],
    *args: object,
) -> object:
    """Run one blocking operation in a daemon thread.

    Unlike the default asyncio executor, a permanently blocked hardware call
    here cannot keep the Python process alive during service shutdown.
    """
    loop = asyncio.get_running_loop()
    result: asyncio.Future[object] = loop.create_future()

    def run() -> None:
        try:
            value = function(*args)
        except BaseException as error:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_finish_future_error, result, error)
        else:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_finish_future_value, result, value)

    threading.Thread(
        target=run,
        name="asl-glove-lcd-io",
        daemon=True,
    ).start()
    try:
        return await result
    except asyncio.CancelledError:
        result.cancel()
        raise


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
        to_thread: ToThread = daemon_to_thread,
        partial_redraw_interval: float = 0.25,
        io_timeout_s: float = 1.0,
    ) -> None:
        if (
            isinstance(partial_redraw_interval, bool)
            or not isinstance(partial_redraw_interval, Real)
            or not math.isfinite(partial_redraw_interval)
            or partial_redraw_interval < 0
        ):
            raise ValueError("partial_redraw_interval must be a finite non-negative real number")
        if (
            isinstance(io_timeout_s, bool)
            or not isinstance(io_timeout_s, Real)
            or not math.isfinite(io_timeout_s)
            or io_timeout_s <= 0
        ):
            raise ValueError("io_timeout_s must be positive and finite")
        self._sink = sink
        self._renderer = renderer or CaptionFrameRenderer()
        self._on_display_error = on_display_error
        self._monotonic = monotonic
        self._sleep = sleep
        self._to_thread = to_thread
        self._partial_redraw_interval = float(partial_redraw_interval)
        self._io_timeout_s = float(io_timeout_s)
        self._queue: asyncio.Queue[CaptionDisplayView | object] = asyncio.Queue(maxsize=1)
        self._queue_changed = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_submitted: CaptionDisplayView | None = None
        self._last_rendered: CaptionDisplayView | None = None
        self._last_render_at: float | None = None
        self._active_error: str | None = None
        self._sink_io_abandoned = False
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
        self._queue_changed.set()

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
                    while (delay := self._partial_delay(candidate)) > 0:
                        if not await self._wait_for_delay_or_update(delay):
                            break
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
            try:
                await self._close_sink()
            finally:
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
                self._queue_changed.clear()
                return candidate, drained
            drained += 1

    async def _wait_for_delay_or_update(self, delay: float) -> bool:
        sleeper = asyncio.create_task(self._sleep(delay))
        updated = asyncio.create_task(self._queue_changed.wait())
        tasks = (sleeper, updated)
        try:
            done, pending = await asyncio.wait(
                tasks,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
                task.add_done_callback(_consume_task_result)
            raise
        for task in pending:
            task.cancel()
            task.add_done_callback(_consume_task_result)
        for task in done:
            _consume_task_result(task)
        return updated in done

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
        if self._sink_io_abandoned:
            return
        try:
            await self._bounded_offload(self._render_and_show, view)
        except _DisplayIOTimeout:
            self._sink_io_abandoned = True
            await self._set_error("LCD update timed out.")
        except Exception as exc:
            await self._set_error(_safe_failure("LCD update failed", exc))
        else:
            if self._active_error is not None:
                await self._set_error(None)
        self._last_rendered = view
        self._last_render_at = self._monotonic()

    async def _close_sink(self) -> None:
        if self._sink_io_abandoned:
            return
        try:
            await self._bounded_offload(self._sink.close)
        except _DisplayIOTimeout:
            self._sink_io_abandoned = True
            await self._set_error("LCD shutdown timed out.")
        except Exception as exc:
            await self._set_error(_safe_failure("LCD shutdown failed", exc))

    def _render_and_show(self, view: CaptionDisplayView) -> None:
        frame = self._renderer.render(view)  # type: ignore[attr-defined]
        self._sink.show(frame)

    async def _bounded_offload(
        self,
        function: Callable[..., object],
        *args: object,
    ) -> object:
        task = asyncio.ensure_future(self._to_thread(function, *args))
        try:
            done, _ = await asyncio.wait((task,), timeout=self._io_timeout_s)
        except asyncio.CancelledError:
            task.cancel()
            task.add_done_callback(_consume_task_result)
            raise
        if task not in done:
            task.cancel()
            task.add_done_callback(_consume_task_result)
            raise _DisplayIOTimeout
        if task.cancelled():
            raise DisplayError("LCD operation was cancelled.")
        return task.result()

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
                task = asyncio.ensure_future(result)
                done, _ = await asyncio.wait((task,), timeout=self._io_timeout_s)
                if task not in done:
                    task.cancel()
                    task.add_done_callback(_consume_task_result)
                elif not task.cancelled():
                    task.result()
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


def _newest_text_tail(text: str) -> str:
    if len(text) <= MAX_RENDER_TEXT_CHARS:
        return text
    return text[-MAX_RENDER_TEXT_CHARS:]


def _newest_utterance_tail(utterances: tuple[str, ...]) -> tuple[str, ...]:
    remaining = MAX_RENDER_TEXT_CHARS
    newest_first: list[str] = []
    for utterance in reversed(utterances):
        if remaining <= 0:
            break
        retained = utterance[-remaining:]
        if retained:
            newest_first.append(retained)
            remaining -= len(retained)
    newest_first.reverse()
    return tuple(newest_first)


def _validate_caption_rotation(rotation: int) -> None:
    if isinstance(rotation, bool) or rotation not in LANDSCAPE_ROTATIONS:
        raise DisplayError("Caption LCD requires landscape rotation 90 or 270.")


def _close_gpio(gpio: list[object]) -> None:
    for resource in reversed(gpio):
        with suppress(Exception):
            resource.deinit()  # type: ignore[attr-defined]


def _safe_failure(action: str, error: BaseException) -> str:
    return f"{action} ({type(error).__name__})."


def _finish_future_value(future: asyncio.Future[object], value: object) -> None:
    if not future.done():
        future.set_result(value)


def _finish_future_error(
    future: asyncio.Future[object],
    error: BaseException,
) -> None:
    if not future.done():
        future.set_exception(error)


def _consume_task_result(task: asyncio.Future[object]) -> None:
    with suppress(asyncio.CancelledError, Exception):
        task.result()
