from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageChops

from asl_glove.captions import CaptionDisplayView
from asl_glove.lcd import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MAX_RENDER_TEXT_CHARS,
    MAX_WORD_FRAGMENT_CHARS,
    CaptionDisplayWorker,
    CaptionFrameRenderer,
    DisplayError,
    NoopDisplaySink,
    ST7789DisplaySink,
    create_display_sink,
)


def view(
    status: str,
    *,
    message: str = "",
    finalized: tuple[str, ...] = (),
    partial: str = "",
) -> CaptionDisplayView:
    return CaptionDisplayView(
        status=status,  # type: ignore[arg-type]
        message=message,
        finalized=finalized,
        partial=partial,
    )


@pytest.mark.parametrize(
    ("caption_view", "heading"),
    [
        (view("not_listening"), "NOT LISTENING"),
        (view("starting"), "STARTING..."),
        (view("stopping"), "STOPPING..."),
        (view("error", message="Check the microphone connection."), "ERROR"),
        (view("listening", partial="hello"), "LISTENING"),
    ],
)
def test_renderer_produces_rgb_320_by_240_frames_with_state_semantics(
    caption_view: CaptionDisplayView,
    heading: str,
) -> None:
    renderer = CaptionFrameRenderer()

    frame = renderer.render(caption_view)
    layout = renderer.layout(caption_view)

    assert frame.mode == "RGB"
    assert frame.size == (320, 240)
    assert (FRAME_WIDTH, FRAME_HEIGHT) == (320, 240)
    assert layout.heading == heading
    assert all(
        0 <= line.box[0] <= line.box[2] <= FRAME_WIDTH
        and 0 <= line.box[1] <= line.box[3] <= FRAME_HEIGHT
        for line in layout.lines
    )


def test_not_listening_heading_is_centered_on_the_frame() -> None:
    renderer = CaptionFrameRenderer()

    layout = renderer.layout(view("not_listening"))
    line = layout.lines[0]

    assert line.text == "NOT LISTENING"
    assert abs(((line.box[0] + line.box[2]) / 2) - (FRAME_WIDTH / 2)) <= 1
    assert abs(((line.box[1] + line.box[3]) / 2) - (FRAME_HEIGHT / 2)) <= 1


def test_error_layout_keeps_an_actionable_message_inside_the_frame() -> None:
    renderer = CaptionFrameRenderer()
    message = "Reconnect the USB microphone, then use the dashboard switch to try listening again."

    layout = renderer.layout(view("error", message=message))

    assert layout.heading == "ERROR"
    assert layout.message_lines
    assert "Reconnect" in " ".join(line.text for line in layout.message_lines)
    assert all(line.region == "message" for line in layout.message_lines)
    assert all(line.box[2] <= FRAME_WIDTH - renderer.margin for line in layout.message_lines)


def test_wrap_uses_measured_pixels_and_splits_a_single_overlong_word() -> None:
    renderer = CaptionFrameRenderer()
    narrow_width = renderer.measure_text("iiiiii") + 1

    assert renderer.measure_text("WWWWWW") > narrow_width
    assert renderer.wrap_text("iiiiii", max_width=narrow_width) == ("iiiiii",)

    pieces = renderer.wrap_text("WWWWWW", max_width=narrow_width)

    assert "".join(pieces) == "WWWWWW"
    assert len(pieces) > 1
    assert all(renderer.measure_text(piece) <= narrow_width for piece in pieces)


def test_listening_layout_discards_oldest_complete_lines_and_keeps_newest() -> None:
    renderer = CaptionFrameRenderer()
    finalized = tuple(f"utterance {index:02d}" for index in range(40))

    layout = renderer.layout(view("listening", finalized=finalized))
    visible = " ".join(line.text for line in layout.finalized_lines)

    assert "utterance 39" in visible
    assert "utterance 00" not in visible
    assert len(layout.finalized_lines) < len(finalized)
    assert all(line.region == "finalized" for line in layout.finalized_lines)
    assert all(renderer.finalized_region.contains(line.box) for line in layout.finalized_lines)


def test_listening_layout_reserves_a_visually_separate_partial_region() -> None:
    renderer = CaptionFrameRenderer()

    layout = renderer.layout(
        view(
            "listening",
            finalized=("This is finalized speech shown above.",),
            partial="and this fragment is still changing",
        )
    )

    assert layout.finalized_lines
    assert layout.partial_lines
    assert renderer.finalized_region.bottom < renderer.partial_region.top
    assert all(renderer.finalized_region.contains(line.box) for line in layout.finalized_lines)
    assert all(renderer.partial_region.contains(line.box) for line in layout.partial_lines)
    assert all(line.region == "partial" for line in layout.partial_lines)


def test_negative_font_bearings_do_not_escape_reserved_caption_regions() -> None:
    renderer = CaptionFrameRenderer()

    layout = renderer.layout(
        view(
            "listening",
            finalized=("jazz",),
            partial="jazz",
        )
    )

    assert layout.finalized_lines
    assert layout.partial_lines
    assert all(renderer.finalized_region.contains(line.box) for line in layout.finalized_lines)
    assert all(renderer.partial_region.contains(line.box) for line in layout.partial_lines)


def test_long_final_and_partial_text_never_overflows_any_frame_edge() -> None:
    renderer = CaptionFrameRenderer()
    long_word = "supercalifragilisticexpialidocious" * 20

    layout = renderer.layout(
        view(
            "listening",
            finalized=(long_word, long_word),
            partial=long_word,
        )
    )

    assert layout.finalized_lines
    assert layout.partial_lines
    assert all(
        0 <= left <= right <= FRAME_WIDTH and 0 <= top <= bottom <= FRAME_HEIGHT
        for left, top, right, bottom in (line.box for line in layout.lines)
    )


class CountingRenderer(CaptionFrameRenderer):
    def __init__(self) -> None:
        super().__init__()
        self.measured_characters = 0
        self.largest_measurement = 0

    def measure_text(self, text: str, *, font_role: str = "body") -> float:
        self.measured_characters += len(text)
        self.largest_measurement = max(self.largest_measurement, len(text))
        return super().measure_text(text, font_role=font_role)  # type: ignore[arg-type]


@pytest.mark.parametrize("provider_size", [10_000, 20_000])
def test_pathological_provider_word_has_bounded_linear_render_work(
    provider_size: int,
) -> None:
    renderer = CountingRenderer()
    provider_text = ("W" * provider_size) + "NEWEST"

    wrapped = renderer.wrap_text(
        provider_text,
        max_width=renderer.finalized_region.width,
    )
    retained = "".join(wrapped)

    assert retained.endswith("NEWEST")
    assert len(retained) == MAX_RENDER_TEXT_CHARS
    assert renderer.largest_measurement <= MAX_RENDER_TEXT_CHARS
    assert renderer.measured_characters <= MAX_RENDER_TEXT_CHARS * 12
    assert all(len(piece) <= MAX_WORD_FRAGMENT_CHARS for piece in wrapped)


def test_pathological_caption_history_retains_newest_content_with_bounded_work() -> None:
    renderer = CountingRenderer()
    finalized = tuple(f"{index:04d}-" + ("old " * 200) for index in range(25))
    finalized = (*finalized, "NEWEST FINAL")
    partial = ("changing " * 2_000) + "NEWEST PARTIAL"

    layout = renderer.layout(
        view(
            "listening",
            finalized=finalized,
            partial=partial,
        )
    )
    visible_final = " ".join(line.text for line in layout.finalized_lines)
    visible_partial = " ".join(line.text for line in layout.partial_lines)

    assert "NEWEST FINAL" in visible_final
    assert "NEWEST PARTIAL" in visible_partial
    assert "0000-" not in visible_final
    assert renderer.measured_characters <= MAX_RENDER_TEXT_CHARS * 30


def test_pillow_fallback_font_preserves_readable_role_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        CaptionFrameRenderer,
        "_resolve_font",
        staticmethod(lambda font_path: None),
    )

    renderer = CaptionFrameRenderer(font_path="/missing/DejaVuSans.ttf")
    widths = {
        role: renderer.measure_text("MMMM", font_role=role)
        for role in ("label", "partial", "body", "error", "status")
    }

    assert widths["status"] > widths["error"] > widths["body"] > widths["partial"] > widths["label"]


class ForbiddenImporter:
    def __call__(self, name: str) -> Any:
        raise AssertionError(f"hardware import attempted while disabled: {name}")


def test_disabled_sink_does_not_import_hardware_modules() -> None:
    sink = create_display_sink(enabled=False, module_importer=ForbiddenImporter())

    assert isinstance(sink, NoopDisplaySink)
    sink.show(Image.new("RGB", (320, 240)))
    sink.close()


@dataclass
class FakeGPIO:
    pin: object
    direction: object | None = None
    value: bool = False
    deinit_calls: int = 0

    def deinit(self) -> None:
        self.deinit_calls += 1


class FakeDigitalIO:
    class Direction:
        OUTPUT = object()

    def __init__(self) -> None:
        self.created: list[FakeGPIO] = []
        self.failure_at: int | None = None

    def DigitalInOut(self, pin: object) -> FakeGPIO:
        if self.failure_at is not None and len(self.created) == self.failure_at:
            raise RuntimeError("gpio-secret")
        gpio = FakeGPIO(pin)
        self.created.append(gpio)
        return gpio


class FakeSPI:
    pass


class FakeDriver:
    def __init__(self, spi: object, **kwargs: object) -> None:
        self.spi = spi
        self.kwargs = kwargs
        self.inputs: list[Image.Image] = []
        self.images: list[Image.Image] = []

    def image(self, frame: Image.Image) -> None:
        rotation = self.kwargs["rotation"]
        physical = frame.rotate(rotation, expand=True) if rotation else frame
        panel_size = (self.kwargs["width"], self.kwargs["height"])
        if physical.width > panel_size[0] or physical.height > panel_size[1]:
            raise ValueError(f"image {physical.size} exceeds panel {panel_size}")
        self.inputs.append(frame)
        self.images.append(physical)


class FakeST7789Module:
    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure
        self.instances: list[FakeDriver] = []

    def ST7789(self, spi: object, **kwargs: object) -> FakeDriver:
        if self.failure is not None:
            raise self.failure
        driver = FakeDriver(spi, **kwargs)
        self.instances.append(driver)
        return driver


def fake_hardware_modules(
    *,
    driver_failure: BaseException | None = None,
) -> tuple[Callable[[str], object], SimpleNamespace, FakeDigitalIO, FakeST7789Module]:
    spi = FakeSPI()
    board = SimpleNamespace(
        CE0=object(),
        D5=object(),
        D25=object(),
        D24=object(),
        D18=object(),
        SPI=lambda: spi,
    )
    digitalio = FakeDigitalIO()
    st7789 = FakeST7789Module(driver_failure)
    modules = {
        "board": board,
        "digitalio": digitalio,
        "adafruit_rgb_display.st7789": st7789,
    }
    return modules.__getitem__, board, digitalio, st7789


def test_enabled_factory_configures_real_native_panel_and_symbolic_gpio() -> None:
    importer, board, digitalio, st7789 = fake_hardware_modules()

    sink = create_display_sink(
        enabled=True,
        chip_select="CE0",
        data_command="D25",
        reset="D24",
        backlight="D18",
        rotation=90,
        baudrate=24_000_000,
        module_importer=importer,
    )
    frame = Image.new("RGB", (320, 240))
    sink.show(frame)
    sink.close()

    assert isinstance(sink, ST7789DisplaySink)
    assert len(st7789.instances) == 1
    driver = st7789.instances[0]
    assert driver.spi is board.SPI()
    assert driver.kwargs == {
        "cs": None,
        "dc": digitalio.created[0],
        "rst": digitalio.created[1],
        "width": 240,
        "height": 320,
        "rotation": 90,
        "baudrate": 24_000_000,
    }
    assert driver.inputs == [frame]
    assert driver.images[0].size == (240, 320)
    assert digitalio.created[2].direction is digitalio.Direction.OUTPUT
    assert digitalio.created[2].value is False
    assert all(gpio.deinit_calls == 1 for gpio in digitalio.created)


def test_non_ce0_chip_select_remains_an_explicit_gpio() -> None:
    importer, board, digitalio, st7789 = fake_hardware_modules()

    sink = create_display_sink(
        enabled=True,
        chip_select="D5",
        data_command="D25",
        reset="D24",
        module_importer=importer,
    )
    sink.close()

    driver = st7789.instances[0]
    assert [gpio.pin for gpio in digitalio.created] == [board.D5, board.D25, board.D24]
    assert driver.kwargs["cs"] is digitalio.created[0]
    assert driver.kwargs["dc"] is digitalio.created[1]
    assert driver.kwargs["rst"] is digitalio.created[2]
    assert all(gpio.deinit_calls == 1 for gpio in digitalio.created)


def test_landscape_rotations_produce_opposite_asymmetric_physical_buffers() -> None:
    frame = Image.new("RGB", (320, 240), (0, 0, 0))
    frame.paste((255, 0, 0), (0, 0, 24, 24))
    frame.paste((0, 255, 0), (296, 0, 320, 24))
    frame.paste((0, 0, 255), (296, 216, 320, 240))
    frame.paste((255, 200, 0), (0, 216, 24, 240))
    physical: dict[int, Image.Image] = {}

    for rotation in (90, 270):
        importer, _, _, st7789 = fake_hardware_modules()
        sink = create_display_sink(
            enabled=True,
            rotation=rotation,
            module_importer=importer,
        )
        sink.show(frame)
        sink.close()
        driver = st7789.instances[0]
        assert driver.inputs == [frame]
        physical[rotation] = driver.images[0]

    assert physical[90].size == physical[270].size == (240, 320)
    assert ImageChops.difference(physical[90], frame.rotate(90, expand=True)).getbbox() is None
    assert ImageChops.difference(physical[270], frame.rotate(270, expand=True)).getbbox() is None
    assert ImageChops.difference(physical[90], physical[270]).getbbox() is not None


@pytest.mark.parametrize("rotation", [0, 180])
def test_factory_rejects_portrait_rotation_before_hardware_import(rotation: int) -> None:
    imports: list[str] = []

    def importer(name: str) -> object:
        imports.append(name)
        raise AssertionError("hardware must not be imported")

    with pytest.raises(DisplayError, match=r"landscape.*90.*270"):
        create_display_sink(
            enabled=True,
            rotation=rotation,
            module_importer=importer,
        )

    assert imports == []


@pytest.mark.parametrize("rotation", [0, 180])
def test_real_sink_rejects_portrait_rotation(rotation: int) -> None:
    driver = FakeDriver(FakeSPI(), width=240, height=320, rotation=rotation)

    with pytest.raises(DisplayError, match=r"landscape.*90.*270"):
        ST7789DisplaySink(driver, (), backlight=None, rotation=rotation)


@pytest.mark.parametrize("rotation", [-90, 45, 360, True])
def test_enabled_factory_rejects_invalid_rotation_without_hardware_import(
    rotation: int,
) -> None:
    with pytest.raises(DisplayError, match="rotation"):
        create_display_sink(
            enabled=True,
            rotation=rotation,
            module_importer=ForbiddenImporter(),
        )


def test_enabled_factory_does_not_silently_replace_a_missing_pin() -> None:
    importer, _, digitalio, _ = fake_hardware_modules()

    with pytest.raises(DisplayError, match="UNKNOWN"):
        create_display_sink(
            enabled=True,
            chip_select="UNKNOWN",
            module_importer=importer,
        )

    assert digitalio.created == []


def test_enabled_factory_sanitizes_import_failures() -> None:
    def unavailable(name: str) -> object:
        raise ImportError(f"{name}: /private/path/secret")

    with pytest.raises(DisplayError) as caught:
        create_display_sink(enabled=True, module_importer=unavailable)

    assert "R4 display dependencies" in str(caught.value)
    assert "secret" not in str(caught.value)
    assert "/private" not in str(caught.value)


def test_enabled_factory_sanitizes_unexpected_module_loader_failures() -> None:
    def broken_loader(name: str) -> object:
        raise RuntimeError(f"{name}: token=private-value")

    with pytest.raises(DisplayError) as caught:
        create_display_sink(enabled=True, module_importer=broken_loader)

    assert "R4 display dependencies" in str(caught.value)
    assert "private-value" not in str(caught.value)


def test_enabled_factory_cleans_partial_gpio_after_sanitized_init_failure() -> None:
    importer, _, digitalio, _ = fake_hardware_modules(
        driver_failure=RuntimeError("token=private-value")
    )

    with pytest.raises(DisplayError) as caught:
        create_display_sink(enabled=True, module_importer=importer)

    assert "initialization failed" in str(caught.value)
    assert "private-value" not in str(caught.value)
    assert len(digitalio.created) == 2
    assert all(gpio.deinit_calls == 1 for gpio in digitalio.created)


def test_native_ce0_factory_releases_data_command_when_reset_open_fails() -> None:
    importer, _, digitalio, _ = fake_hardware_modules()
    digitalio.failure_at = 1

    with pytest.raises(DisplayError) as caught:
        create_display_sink(enabled=True, module_importer=importer)

    assert "initialization failed" in str(caught.value)
    assert "gpio-secret" not in str(caught.value)
    assert len(digitalio.created) == 1
    assert digitalio.created[0].deinit_calls == 1


class LabelRenderer:
    def render(self, caption_view: CaptionDisplayView) -> Image.Image:
        frame = Image.new("RGB", (320, 240))
        frame.info["label"] = (
            caption_view.status,
            caption_view.message,
            caption_view.finalized,
            caption_view.partial,
        )
        return frame


class BlockingRenderer(LabelRenderer):
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.render_thread: threading.Thread | None = None

    def render(self, caption_view: CaptionDisplayView) -> Image.Image:
        self.render_thread = threading.current_thread()
        self.started.set()
        self.release.wait()
        return super().render(caption_view)


class RecordingSink:
    def __init__(self, *, show_failures: int = 0, close_failure: bool = False) -> None:
        self.frames: list[Image.Image] = []
        self.show_failures = show_failures
        self.close_failure = close_failure
        self.close_calls = 0

    def show(self, frame: Image.Image) -> None:
        if self.show_failures:
            self.show_failures -= 1
            raise RuntimeError("lcd-secret=/dev/private")
        self.frames.append(frame)

    def close(self) -> None:
        self.close_calls += 1
        if self.close_failure:
            raise RuntimeError("gpio-secret")


class BlockingShowSink(RecordingSink):
    def __init__(self) -> None:
        super().__init__()
        self.show_started = threading.Event()
        self.show_release = threading.Event()
        self.show_thread_was_daemon: bool | None = None

    def show(self, frame: Image.Image) -> None:
        self.show_thread_was_daemon = threading.current_thread().daemon
        self.show_started.set()
        self.show_release.wait()
        super().show(frame)


class BlockingCloseSink(RecordingSink):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = threading.Event()
        self.close_release = threading.Event()
        self.close_thread_was_daemon: bool | None = None

    def close(self) -> None:
        self.close_calls += 1
        self.close_thread_was_daemon = threading.current_thread().daemon
        self.close_started.set()
        self.close_release.wait()


class UnsafeDisplayErrorSink(RecordingSink):
    def show(self, frame: Image.Image) -> None:
        del frame
        raise DisplayError("api-key=private-value")


async def immediate_to_thread(function: Callable[..., object], *args: object) -> object:
    return function(*args)


async def wait_for_thread_event(event: threading.Event) -> None:
    while not event.is_set():
        await asyncio.sleep(0)


@pytest.mark.parametrize(
    "io_timeout_s",
    [0.0, -1.0, math.inf, math.nan, True, None, "1"],
)
def test_worker_requires_a_positive_finite_io_timeout(io_timeout_s: object) -> None:
    with pytest.raises(ValueError, match="io_timeout_s"):
        CaptionDisplayWorker(RecordingSink(), io_timeout_s=io_timeout_s)


@pytest.mark.parametrize(
    "partial_redraw_interval",
    [-1.0, math.inf, math.nan, True, None, "0.25"],
)
def test_worker_requires_a_finite_nonnegative_partial_interval(
    partial_redraw_interval: object,
) -> None:
    with pytest.raises(ValueError, match="partial_redraw_interval"):
        CaptionDisplayWorker(
            RecordingSink(),
            partial_redraw_interval=partial_redraw_interval,
        )


@pytest.mark.anyio
async def test_worker_accepts_zero_partial_interval_and_closes() -> None:
    sink = RecordingSink()
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        to_thread=immediate_to_thread,
        partial_redraw_interval=0.0,
    )
    await worker.start()
    await worker.submit(view("listening", partial="first"))
    await worker.wait_idle()
    await worker.submit(view("listening", partial="second"))
    await worker.wait_idle()

    await asyncio.wait_for(worker.close(), timeout=0.5)

    assert [frame.info["label"][3] for frame in sink.frames[:2]] == ["first", "second"]
    assert sink.close_calls == 1


class BlockingThrottleSleep:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        self.started.set()
        await self.release.wait()


@pytest.mark.anyio
async def test_close_interrupts_a_long_but_finite_partial_throttle() -> None:
    throttle_sleep = BlockingThrottleSleep()
    worker = CaptionDisplayWorker(
        RecordingSink(),
        renderer=LabelRenderer(),
        sleep=throttle_sleep,
        to_thread=immediate_to_thread,
        partial_redraw_interval=10_000.0,
    )
    await worker.start()
    await worker.submit(view("listening", partial="first"))
    await worker.wait_idle()
    await worker.submit(view("listening", partial="second"))
    await throttle_sleep.started.wait()

    try:
        await asyncio.wait_for(worker.close(), timeout=0.5)
    finally:
        throttle_sleep.release.set()
        await asyncio.wait_for(worker.close(), timeout=0.5)

    assert throttle_sleep.delays == [pytest.approx(10_000.0)]


@pytest.mark.anyio
async def test_stuck_show_times_out_without_blocking_close_or_process_exit() -> None:
    sink = BlockingShowSink()
    display_errors: list[str | None] = []
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        on_display_error=display_errors.append,
        io_timeout_s=0.02,
    )
    await worker.start()
    try:
        await worker.submit(view("listening", partial="blocked"))
        await wait_for_thread_event(sink.show_started)
        await asyncio.wait_for(worker.wait_idle(), timeout=0.5)
        await asyncio.wait_for(worker.close(), timeout=0.5)
    finally:
        sink.show_release.set()

    assert sink.show_thread_was_daemon is True
    assert sink.close_calls == 0
    assert any("timed out" in (message or "") for message in display_errors)


@pytest.mark.anyio
async def test_blocking_renderer_runs_off_loop_and_heartbeat_keeps_moving() -> None:
    renderer = BlockingRenderer()
    worker = CaptionDisplayWorker(
        RecordingSink(),
        renderer=renderer,
        io_timeout_s=0.5,
    )
    main_thread = threading.current_thread()
    await worker.start()
    try:
        await worker.submit(view("listening", partial="render off loop"))
        await wait_for_thread_event(renderer.started)
        heartbeat = asyncio.create_task(asyncio.sleep(0, result="alive"))

        assert await asyncio.wait_for(heartbeat, timeout=1.0) == "alive"
        assert renderer.render_thread is not main_thread
    finally:
        renderer.release.set()
    await worker.wait_idle()
    await worker.close()


@pytest.mark.anyio
async def test_stuck_sink_close_times_out_and_still_completes_worker_close() -> None:
    sink = BlockingCloseSink()
    display_errors: list[str | None] = []
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        on_display_error=display_errors.append,
        io_timeout_s=0.02,
    )
    await worker.start()
    await worker.submit(view("listening", partial="rendered"))
    await worker.wait_idle()
    try:
        await asyncio.wait_for(worker.close(), timeout=0.5)
    finally:
        sink.close_release.set()

    assert sink.close_started.is_set()
    assert sink.close_thread_was_daemon is True
    assert sink.close_calls == 1
    assert "shutdown timed out" in (display_errors[-1] or "")


class CancellationSuppressingOffloader:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[asyncio.Task[object] | None] = []

    async def __call__(self, function: Callable[..., object], *args: object) -> object:
        self.calls.append(asyncio.current_task())
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            await self.release.wait()
        return function(*args)


async def self_cancelling_offloader(
    function: Callable[..., object],
    *args: object,
) -> object:
    del function, args
    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    await asyncio.sleep(0)
    raise AssertionError("cancelled offloader unexpectedly resumed")


@pytest.mark.anyio
async def test_cancellation_suppressing_offload_is_detached_after_timeout() -> None:
    sink = RecordingSink(show_failures=1)
    offloader = CancellationSuppressingOffloader()
    display_errors: list[str | None] = []
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        on_display_error=display_errors.append,
        to_thread=offloader,
        io_timeout_s=0.02,
    )
    await worker.start()
    await worker.submit(view("listening", partial="blocked"))
    await offloader.started.wait()

    await asyncio.wait_for(worker.wait_idle(), timeout=0.5)
    await asyncio.wait_for(worker.close(), timeout=0.5)

    assert offloader.cancelled.is_set()
    assert sink.close_calls == 0
    assert "update timed out" in (display_errors[-1] or "")
    offloader.release.set()
    for _ in range(10):
        if all(task is not None and task.done() for task in offloader.calls):
            break
        await asyncio.sleep(0)
    assert all(task is not None and task.done() for task in offloader.calls)


@pytest.mark.anyio
async def test_self_cancelled_offload_cannot_strand_worker_close() -> None:
    display_errors: list[str | None] = []
    worker = CaptionDisplayWorker(
        RecordingSink(),
        renderer=LabelRenderer(),
        on_display_error=display_errors.append,
        to_thread=self_cancelling_offloader,
        io_timeout_s=0.02,
    )
    await worker.start()
    await worker.submit(view("listening", partial="cancelled child"))
    await worker.wait_idle()

    await asyncio.wait_for(worker.close(), timeout=0.5)

    assert display_errors
    assert all("private" not in (message or "") for message in display_errors)


@pytest.mark.anyio
async def test_awaitable_display_error_callback_cannot_block_worker_close() -> None:
    callback_started = asyncio.Event()
    callback_release = asyncio.Event()

    async def blocking_callback(message: str | None) -> None:
        del message
        callback_started.set()
        await callback_release.wait()

    worker = CaptionDisplayWorker(
        RecordingSink(show_failures=1),
        renderer=LabelRenderer(),
        on_display_error=blocking_callback,
        to_thread=immediate_to_thread,
        io_timeout_s=0.02,
    )
    await worker.start()
    await worker.submit(view("listening", partial="callback blocks"))
    await callback_started.wait()

    await asyncio.wait_for(worker.wait_idle(), timeout=0.5)
    await asyncio.wait_for(worker.close(), timeout=0.5)
    callback_release.set()


@pytest.mark.anyio
async def test_worker_semantically_deduplicates_identical_views() -> None:
    sink = RecordingSink()
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        to_thread=immediate_to_thread,
    )
    caption_view = view("listening", partial="same")
    await worker.start()

    await worker.submit(caption_view)
    await worker.wait_idle()
    await worker.submit(caption_view)
    await worker.wait_idle()

    assert [frame.info["label"] for frame in sink.frames] == [("listening", "", (), "same")]
    await worker.close()


class GatedFirstThreadCall:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def __call__(self, function: Callable[..., object], *args: object) -> object:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await self.release.wait()
        return function(*args)


@pytest.mark.anyio
async def test_worker_queue_of_one_coalesces_rapid_updates_to_the_latest_value() -> None:
    sink = RecordingSink()
    gate = GatedFirstThreadCall()
    worker = CaptionDisplayWorker(sink, renderer=LabelRenderer(), to_thread=gate)
    await worker.start()

    await worker.submit(view("listening", partial="one"))
    await gate.started.wait()
    await worker.submit(view("listening", partial="two"))
    await worker.submit(view("listening", partial="three"))
    gate.release.set()
    await worker.wait_idle()

    assert [frame.info["label"][3] for frame in sink.frames] == ["one", "three"]
    await worker.close()


class ManualClock:
    def __init__(self) -> None:
        self.now = 10.0
        self.sleep_calls: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleep_calls.append(delay)
        self.now += delay
        await asyncio.sleep(0)


@pytest.mark.anyio
async def test_worker_caps_partial_only_redraws_at_four_hertz() -> None:
    sink = RecordingSink()
    clock = ManualClock()
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        monotonic=clock,
        sleep=clock.sleep,
        to_thread=immediate_to_thread,
        partial_redraw_interval=0.25,
    )
    await worker.start()
    await worker.submit(view("listening", partial="first"))
    await worker.wait_idle()

    await worker.submit(view("listening", partial="second"))
    await worker.wait_idle()

    assert clock.sleep_calls == [pytest.approx(0.25)]
    assert [frame.info["label"][3] for frame in sink.frames] == ["first", "second"]
    await worker.close()


@pytest.mark.anyio
async def test_worker_does_not_throttle_a_status_or_finalized_text_change() -> None:
    sink = RecordingSink()
    clock = ManualClock()
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        monotonic=clock,
        sleep=clock.sleep,
        to_thread=immediate_to_thread,
    )
    await worker.start()
    await worker.submit(view("starting"))
    await worker.wait_idle()
    await worker.submit(view("listening", finalized=("ready",)))
    await worker.wait_idle()

    assert clock.sleep_calls == []
    await worker.close()


@pytest.mark.anyio
async def test_worker_isolates_and_sanitizes_sink_failures_via_callback() -> None:
    sink = RecordingSink(show_failures=1)
    display_errors: list[str | None] = []
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        on_display_error=display_errors.append,
        to_thread=immediate_to_thread,
    )
    await worker.start()

    await worker.submit(view("listening", partial="still transcribing"))
    await worker.wait_idle()

    assert len(display_errors) == 1
    assert display_errors[0] is not None
    assert "LCD update failed" in display_errors[0]
    assert "private" not in display_errors[0]

    await worker.submit(view("listening", partial="recovered"))
    await worker.wait_idle()
    assert display_errors[-1] is None
    await worker.close()


@pytest.mark.anyio
async def test_worker_does_not_trust_exception_text_from_a_display_sink() -> None:
    display_errors: list[str | None] = []
    worker = CaptionDisplayWorker(
        UnsafeDisplayErrorSink(),
        renderer=LabelRenderer(),
        on_display_error=display_errors.append,
        to_thread=immediate_to_thread,
    )
    await worker.start()

    await worker.submit(view("listening", partial="still safe"))
    await worker.wait_idle()

    assert display_errors
    assert "LCD update failed" in (display_errors[-1] or "")
    assert "private-value" not in (display_errors[-1] or "")
    await worker.close()


@pytest.mark.anyio
async def test_worker_close_is_idempotent_and_ends_with_exact_off_frame() -> None:
    sink = RecordingSink()
    renderer = CaptionFrameRenderer()
    worker = CaptionDisplayWorker(
        sink,
        renderer=renderer,
        to_thread=immediate_to_thread,
    )
    await worker.start()
    await worker.submit(view("listening", partial="temporary speech"))
    await worker.wait_idle()

    await worker.close()
    await worker.close()

    expected = renderer.render(view("not_listening", message="Not listening"))
    assert len(sink.frames) == 2
    assert ImageChops.difference(sink.frames[-1], expected).getbbox() is None
    assert renderer.layout(view("not_listening")).heading == "NOT LISTENING"
    assert sink.close_calls == 1


@pytest.mark.anyio
async def test_worker_close_failure_is_sanitized_and_never_raised() -> None:
    sink = RecordingSink(close_failure=True)
    display_errors: list[str | None] = []
    worker = CaptionDisplayWorker(
        sink,
        renderer=LabelRenderer(),
        on_display_error=display_errors.append,
        to_thread=immediate_to_thread,
    )

    await worker.close()

    assert sink.close_calls == 1
    assert display_errors
    assert "LCD shutdown failed" in (display_errors[-1] or "")
    assert "gpio-secret" not in (display_errors[-1] or "")
