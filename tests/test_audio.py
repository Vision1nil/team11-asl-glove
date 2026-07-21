import asyncio
import math
import struct
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from asl_glove.audio import (
    ArecordMicrophone,
    AudioAppend,
    AudioClear,
    AudioCommit,
    MicrophoneError,
    PcmUtteranceSegmenter,
    pcm16_rms,
)

SAMPLES_PER_FRAME = 480
BYTES_PER_FRAME = SAMPLES_PER_FRAME * 2


class FakeProcess:
    def __init__(
        self,
        *,
        stdout: asyncio.StreamReader | None = None,
        stderr: asyncio.StreamReader | None = None,
        returncode: int | None = None,
        terminate_exits: bool = True,
    ) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.terminate_exits = terminate_exits
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0
        self._exited = asyncio.Event()
        if returncode is not None:
            self._exited.set()

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self.terminate_exits:
            self._exit(-15)

    def kill(self) -> None:
        self.kill_calls += 1
        self._exit(-9)

    def _exit(self, returncode: int) -> None:
        self.returncode = returncode
        for stream in (self.stdout, self.stderr):
            if isinstance(stream, asyncio.StreamReader) and not stream._eof:
                stream.feed_eof()
        self._exited.set()

    async def wait(self) -> int:
        self.wait_calls += 1
        await self._exited.wait()
        assert self.returncode is not None
        return self.returncode


class BackpressuredStdout:
    def __init__(self, total_bytes: int) -> None:
        self.total_bytes = total_bytes
        self.remaining_bytes = total_bytes
        self.bytes_read = 0
        self.read_calls = 0
        self.drained = asyncio.Event()

    async def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        await asyncio.sleep(0)
        if self.remaining_bytes == 0:
            self.drained.set()
            return b""
        read_size = self.remaining_bytes if size < 0 else min(size, self.remaining_bytes)
        self.remaining_bytes -= read_size
        self.bytes_read += read_size
        if self.remaining_bytes == 0:
            self.drained.set()
        return b"\x05" * read_size

    async def readexactly(self, size: int) -> bytes:
        data = await self.read(size)
        if len(data) != size:
            raise asyncio.IncompleteReadError(data, size)
        return data


class BackpressuredProcess(FakeProcess):
    def __init__(self, *, total_stdout_bytes: int) -> None:
        super().__init__(
            stdout=None,
            stderr=reader_with(),
            terminate_exits=False,
        )
        self.stdout = BackpressuredStdout(total_stdout_bytes)
        self._exit_requested = asyncio.Event()
        self._forced_exit = False

    def terminate(self) -> None:
        self.terminate_calls += 1
        self._exit_requested.set()

    def kill(self) -> None:
        self.kill_calls += 1
        self._forced_exit = True
        self._exit_requested.set()

    async def wait(self) -> int:
        self.wait_calls += 1
        await self._exit_requested.wait()
        if not self._forced_exit:
            await self.stdout.drained.wait()
        self.returncode = -9 if self._forced_exit else -15
        self._exited.set()
        return self.returncode


class ProcessFactory:
    def __init__(
        self,
        process: FakeProcess | None = None,
        *,
        error: OSError | None = None,
    ) -> None:
        self.process = process
        self.error = error
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    async def __call__(self, *argv: object, **kwargs: object) -> FakeProcess:
        self.calls.append((argv, kwargs))
        if self.error is not None:
            raise self.error
        assert self.process is not None
        return self.process


class GatedProcessFactory:
    def __init__(self, *processes: FakeProcess) -> None:
        self.processes = processes
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    async def __call__(self, *argv: object, **kwargs: object) -> FakeProcess:
        call_index = len(self.calls)
        self.calls.append((argv, kwargs))
        self.entered.set()
        await self.release.wait()
        return self.processes[call_index]


def reader_with(data: bytes = b"", *, eof: bool = True) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    if data:
        reader.feed_data(data)
    if eof:
        reader.feed_eof()
    return reader


@pytest.mark.anyio
async def test_arecord_uses_exact_shell_free_command_and_preserves_device_argument() -> None:
    device = "plughw:CARD=USB Audio,DEV=0"
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    factory = ProcessFactory(process)
    microphone = ArecordMicrophone(device=device, process_factory=factory)

    await microphone.start()

    assert factory.calls == [
        (
            (
                "arecord",
                "--quiet",
                "--device",
                device,
                "--format",
                "S16_LE",
                "--channels",
                "1",
                "--rate",
                "24000",
                "--file-type",
                "raw",
                "--period-size",
                "480",
            ),
            {
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
            },
        )
    ]
    assert factory.calls[0][0][3] == device

    await microphone.close()


@pytest.mark.anyio
async def test_arecord_derives_period_and_exact_frame_size_from_rate_and_duration() -> None:
    frame = b"\x01\x02" * 320
    process = FakeProcess(
        stdout=reader_with(frame, eof=False),
        stderr=reader_with(),
    )
    factory = ProcessFactory(process)
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        sample_rate=16_000,
        frame_ms=20,
        process_factory=factory,
    )

    async with microphone:
        assert await anext(microphone.frames()) == frame

    assert microphone.frame_samples == 320
    assert microphone.frame_bytes == 640
    assert factory.calls[0][0][-1] == "320"


@pytest.mark.anyio
async def test_arecord_yields_only_immutable_exact_stdout_frames_in_order() -> None:
    first = bytes([17]) * BYTES_PER_FRAME
    second = bytes([23]) * BYTES_PER_FRAME
    process = FakeProcess(
        stdout=reader_with(first + second, eof=False),
        stderr=reader_with(b"this must never become audio"),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )

    async with microphone:
        frames = microphone.frames()
        received = [await anext(frames), await anext(frames)]

    assert received == [first, second]
    assert all(type(frame) is bytes for frame in received)


@pytest.mark.anyio
async def test_external_close_ends_a_blocked_frame_iterator_without_exit_error() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )
    await microphone.start()
    frames = microphone.frames()
    blocked_frame = asyncio.create_task(anext(frames))
    await asyncio.sleep(0)

    await microphone.close()

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(blocked_frame, timeout=0.2)
    assert process.returncode == -15
    assert process.wait_calls == 1


@pytest.mark.anyio
async def test_external_close_ends_an_iterator_suspended_after_a_frame() -> None:
    frame = b"\x11" * BYTES_PER_FRAME
    process = FakeProcess(
        stdout=reader_with(frame, eof=False),
        stderr=reader_with(),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )
    await microphone.start()
    frames = microphone.frames()
    assert await anext(frames) == frame

    await microphone.close()

    with pytest.raises(StopAsyncIteration):
        await anext(frames)
    assert process.returncode == -15


@pytest.mark.anyio
async def test_external_close_ends_a_lazy_iterator_that_was_never_advanced() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )
    await microphone.start()
    frames = microphone.frames()

    await microphone.close()

    with pytest.raises(StopAsyncIteration):
        await anext(frames)
    assert process.returncode == -15
    assert process.wait_calls == 1


@pytest.mark.anyio
async def test_lazy_iterator_still_rejects_a_microphone_that_was_never_started() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    factory = ProcessFactory(process)
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=factory,
    )
    frames = microphone.frames()

    with pytest.raises(MicrophoneError, match="Start the R4 microphone"):
        await anext(frames)
    assert factory.calls == []
    assert process.terminate_calls == 0


@pytest.mark.anyio
async def test_only_one_frame_iterator_can_own_stdout_at_a_time() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )
    await microphone.start()
    first_frames = microphone.frames()
    first_read = asyncio.create_task(anext(first_frames))
    await asyncio.sleep(0)
    second_frames = microphone.frames()

    try:
        with pytest.raises(MicrophoneError, match="already has an active frame iterator"):
            await anext(second_frames)
        assert first_read.done() is False
    finally:
        await microphone.close()
        await asyncio.gather(first_read, return_exceptions=True)


@pytest.mark.anyio
async def test_arecord_reports_bounded_sanitized_stderr_on_early_nonzero_exit() -> None:
    secret = "sk-test-secret-that-must-not-escape"
    stderr = (
        b"ALSA lib pcm.c: Unknown PCM USB\n"
        + f"Authorization: Bearer {secret}\n".encode()
        + b"x" * 10_000
    )
    process = FakeProcess(
        stdout=reader_with(),
        stderr=reader_with(stderr),
        returncode=1,
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Missing,DEV=0",
        process_factory=ProcessFactory(process),
    )

    async with microphone:
        with pytest.raises(MicrophoneError) as raised:
            await anext(microphone.frames())

    message = str(raised.value)
    assert "plughw:CARD=Missing,DEV=0" in message
    assert "Unknown PCM USB" in message
    assert "exit code 1" in message
    assert secret not in message
    assert "Bearer" not in message
    assert len(message) < 1_000


@pytest.mark.anyio
async def test_arecord_rejects_short_eof_without_padding_or_simulated_audio() -> None:
    partial = b"\x07" * 100
    process = FakeProcess(
        stdout=reader_with(partial),
        stderr=reader_with(),
        returncode=0,
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )

    async with microphone:
        with pytest.raises(MicrophoneError, match="100 of 960 bytes"):
            await anext(microphone.frames())


@pytest.mark.anyio
async def test_missing_arecord_is_actionable_sanitized_and_has_no_fallback() -> None:
    secret = "sk-local-path-secret"
    factory = ProcessFactory(
        error=FileNotFoundError(2, f"missing executable beside {secret}", "arecord")
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=factory,
    )

    with pytest.raises(MicrophoneError) as raised:
        await microphone.start()

    message = str(raised.value)
    assert "arecord" in message
    assert "alsa-utils" in message
    assert "plughw:CARD=Mic,DEV=0" in message
    assert secret not in message
    assert len(factory.calls) == 1
    assert raised.value.__suppress_context__ is True
    assert raised.value.__cause__ is None


@pytest.mark.anyio
async def test_arecord_close_is_idempotent_and_terminates_and_waits_once() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )
    assert microphone.cleanup_complete is False
    await microphone.start()
    assert microphone.cleanup_complete is False

    await microphone.close()
    await microphone.close()

    assert microphone.cleanup_complete is True
    assert process.terminate_calls == 1
    assert process.kill_calls == 0
    assert process.wait_calls == 1


@pytest.mark.anyio
async def test_close_drains_backpressured_stdout_before_reaping_process() -> None:
    process = BackpressuredProcess(total_stdout_bytes=256 * 1_024)
    wait_timeouts: list[float] = []

    async def cooperative_wait_for(awaitable: Any, timeout: float) -> Any:
        wait_timeouts.append(timeout)
        task = asyncio.create_task(awaitable)
        for _ in range(32):
            await asyncio.sleep(0)
            if task.done():
                return task.result()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        raise TimeoutError

    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
        wait_for=cooperative_wait_for,
        close_timeout_s=0.25,
    )
    await microphone.start()

    await microphone.close()

    assert process.stdout.drained.is_set()
    assert process.stdout.bytes_read == process.stdout.total_bytes
    assert process.stdout.read_calls >= 2
    assert process.terminate_calls == 1
    assert process.kill_calls == 0
    assert wait_timeouts == [0.25]


@pytest.mark.anyio
async def test_two_concurrent_starts_create_and_share_exactly_one_child() -> None:
    first_process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    second_process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    factory = GatedProcessFactory(first_process, second_process)
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=factory,
    )

    first_start = asyncio.create_task(microphone.start())
    await factory.entered.wait()
    second_start = asyncio.create_task(microphone.start())
    await asyncio.sleep(0)
    factory.release.set()
    await asyncio.gather(first_start, second_start)
    await microphone.close()

    try:
        assert len(factory.calls) == 1
        assert first_process.terminate_calls == 1
        assert first_process.wait_calls == 1
        assert second_process.terminate_calls == 0
        assert second_process.wait_calls == 0
    finally:
        for process in (first_process, second_process):
            if process.returncode is None:
                process.terminate()
                await process.wait()


@pytest.mark.anyio
async def test_close_racing_gated_start_waits_then_reaps_created_child() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    factory = GatedProcessFactory(process)
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=factory,
    )

    start_task = asyncio.create_task(microphone.start())
    await factory.entered.wait()
    close_task = asyncio.create_task(microphone.close())
    await asyncio.sleep(0)

    try:
        assert close_task.done() is False
        factory.release.set()
        await asyncio.gather(start_task, close_task)

        assert process.terminate_calls == 1
        assert process.wait_calls == 1
        assert microphone._process is None
        with pytest.raises(MicrophoneError, match="already been closed"):
            await microphone.start()
        assert len(factory.calls) == 1
    finally:
        factory.release.set()
        await asyncio.gather(start_task, close_task, return_exceptions=True)
        await microphone.close()


@pytest.mark.anyio
async def test_start_after_completed_close_rejects_without_invoking_factory() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    factory = ProcessFactory(process)
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=factory,
    )

    await microphone.close()

    with pytest.raises(MicrophoneError, match="already been closed"):
        await microphone.start()
    assert factory.calls == []
    assert process.terminate_calls == 0


@pytest.mark.anyio
async def test_arecord_close_escalates_to_kill_and_await_after_timeout() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
        terminate_exits=False,
    )
    wait_timeouts: list[float] = []

    async def deterministic_wait_for(awaitable: Any, timeout: float) -> Any:
        wait_timeouts.append(timeout)
        if len(wait_timeouts) == 1:
            task = asyncio.create_task(awaitable)
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            raise TimeoutError
        return await awaitable

    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
        wait_for=deterministic_wait_for,
        close_timeout_s=0.25,
    )
    await microphone.start()

    await microphone.close()

    assert wait_timeouts == [0.25, 0.25]
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process.wait_calls == 2


@pytest.mark.anyio
async def test_cancelling_close_waits_for_kill_and_reap_before_propagating() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
        terminate_exits=False,
    )
    first_wait_started = asyncio.Event()
    release_first_timeout = asyncio.Event()
    wait_calls = 0

    async def controlled_wait_for(awaitable: Any, timeout: float) -> Any:
        nonlocal wait_calls
        wait_calls += 1
        task = asyncio.create_task(awaitable)
        if wait_calls == 1:
            first_wait_started.set()
            try:
                await release_first_timeout.wait()
            except asyncio.CancelledError:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                raise
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            raise TimeoutError
        return await task

    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
        wait_for=controlled_wait_for,
        close_timeout_s=0.25,
    )
    await microphone.start()
    close_task = asyncio.create_task(microphone.close())
    await first_wait_started.wait()

    close_task.cancel()
    await asyncio.sleep(0)
    assert close_task.done() is False
    release_first_timeout.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(close_task, timeout=0.2)
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process.wait_calls == 2
    assert process.returncode == -9
    assert microphone._process is None
    assert microphone.cleanup_complete is True


@pytest.mark.anyio
async def test_cancelling_a_blocked_frame_read_closes_and_reaps_arecord() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )
    await microphone.start()
    blocked_read = asyncio.create_task(anext(microphone.frames()))
    await asyncio.sleep(0)

    blocked_read.cancel()
    with pytest.raises(asyncio.CancelledError):
        await blocked_read

    assert process.terminate_calls == 1
    assert process.wait_calls == 1


@pytest.mark.anyio
async def test_arecord_context_exit_always_closes_child_after_body_error() -> None:
    process = FakeProcess(
        stdout=reader_with(eof=False),
        stderr=reader_with(),
    )
    microphone = ArecordMicrophone(
        device="plughw:CARD=Mic,DEV=0",
        process_factory=ProcessFactory(process),
    )

    with pytest.raises(RuntimeError, match="body failed"):
        async with microphone:
            raise RuntimeError("body failed")

    assert process.terminate_calls == 1
    assert process.wait_calls == 1


def pcm_frame(sample: int) -> bytes:
    return struct.pack("<h", sample) * SAMPLES_PER_FRAME


def feed_all(
    segmenter: PcmUtteranceSegmenter,
    frames: list[bytes],
) -> list[AudioAppend | AudioCommit | AudioClear]:
    return [action for frame in frames for action in segmenter.feed(frame)]


def small_segmenter(**overrides: object) -> PcmUtteranceSegmenter:
    options: dict[str, object] = {
        "rms_threshold": 100.0,
        "pre_roll_ms": 0,
        "onset_ms": 40,
        "min_speech_ms": 80,
        "silence_ms": 60,
        "soft_commit_ms": 1_000,
        "soft_silence_ms": 40,
        "max_utterance_ms": 2_000,
    }
    options.update(overrides)
    return PcmUtteranceSegmenter(**options)


def test_pcm16_rms_defines_empty_silence_and_signed_little_endian_values() -> None:
    assert pcm16_rms(b"") == 0.0
    assert pcm16_rms(pcm_frame(0)) == 0.0

    waveform = struct.pack("<hhhh", -1_000, 1_000, -1_000, 1_000)
    assert pcm16_rms(waveform) == 1_000.0

    asymmetric_waveform = struct.pack("<hh", -2_000, 1_000)
    assert pcm16_rms(asymmetric_waveform) == pytest.approx(math.sqrt(2_500_000))


def test_pcm16_rms_rejects_an_incomplete_sample() -> None:
    with pytest.raises(ValueError, match="even number of bytes"):
        pcm16_rms(b"\x00")


def test_audio_actions_are_value_objects_and_frozen() -> None:
    append = AudioAppend(b"pcm")

    assert append == AudioAppend(b"pcm")
    assert AudioCommit() == AudioCommit()
    assert AudioClear() == AudioClear()
    with pytest.raises(FrozenInstanceError):
        append.data = b"changed"  # type: ignore[misc]


def test_default_contract_is_24_khz_with_exact_20_ms_frames() -> None:
    segmenter = PcmUtteranceSegmenter()

    assert segmenter.sample_rate == 24_000
    assert segmenter.frame_ms == 20
    assert segmenter.frame_samples == 480
    assert segmenter.frame_bytes == 960

    with pytest.raises(ValueError, match="exactly 960 bytes"):
        segmenter.feed(b"\x00" * 958)
    with pytest.raises(ValueError, match="exactly 960 bytes"):
        segmenter.feed(b"\x00" * 962)


def test_idle_silence_never_reaches_the_provider() -> None:
    segmenter = PcmUtteranceSegmenter(rms_threshold=100.0)

    actions = feed_all(segmenter, [pcm_frame(0)] * 100)

    assert actions == []
    assert segmenter.stop() == []


def test_sustained_onset_emits_full_preroll_and_onset_once_in_order() -> None:
    segmenter = PcmUtteranceSegmenter(rms_threshold=100.0)
    quiet_frames = [pcm_frame(value) for value in range(1, 13)]
    onset_frames = [pcm_frame(value) for value in range(1_001, 1_005)]

    assert feed_all(segmenter, quiet_frames) == []
    assert feed_all(segmenter, onset_frames[:3]) == []

    actions = segmenter.feed(onset_frames[3])

    assert actions == [
        *(AudioAppend(frame) for frame in quiet_frames[-10:]),
        *(AudioAppend(frame) for frame in onset_frames),
    ]

    next_frame = pcm_frame(1_005)
    assert segmenter.feed(next_frame) == [AudioAppend(next_frame)]


def test_active_audio_and_trailing_silence_are_appended_in_exact_order_then_committed() -> None:
    segmenter = small_segmenter()
    frames = [
        pcm_frame(1_001),
        pcm_frame(1_002),
        pcm_frame(1_003),
        pcm_frame(1_004),
        pcm_frame(3),
        pcm_frame(2),
        pcm_frame(1),
    ]

    actions = feed_all(segmenter, frames)

    assert actions == [
        *(AudioAppend(frame) for frame in frames),
        AudioCommit(),
    ]
    assert sum(isinstance(action, AudioCommit) for action in actions) == 1


def test_short_false_onset_is_cleared_once_and_never_committed() -> None:
    segmenter = small_segmenter()
    frames = [
        pcm_frame(1_001),
        pcm_frame(1_002),
        pcm_frame(3),
        pcm_frame(2),
        pcm_frame(1),
    ]

    actions = feed_all(segmenter, frames)

    assert actions == [
        *(AudioAppend(frame) for frame in frames),
        AudioClear(),
    ]
    assert not any(isinstance(action, AudioCommit) for action in actions)
    assert segmenter.stop() == []


def test_soft_limit_commits_at_first_configured_silence_dip() -> None:
    segmenter = small_segmenter(
        soft_commit_ms=80,
        soft_silence_ms=40,
        silence_ms=200,
        max_utterance_ms=1_000,
    )
    speech = [pcm_frame(value) for value in range(1_001, 1_005)]
    first_quiet = pcm_frame(2)
    second_quiet = pcm_frame(1)

    assert feed_all(segmenter, speech) == [
        *(AudioAppend(frame) for frame in speech),
    ]
    assert segmenter.feed(first_quiet) == [AudioAppend(first_quiet)]
    assert segmenter.feed(second_quiet) == [
        AudioAppend(second_quiet),
        AudioCommit(),
    ]


def test_hard_max_forces_one_commit_in_continuous_noise_and_resets_cleanly() -> None:
    segmenter = small_segmenter(
        min_speech_ms=40,
        soft_commit_ms=80,
        max_utterance_ms=100,
    )
    first_utterance = [pcm_frame(value) for value in range(1_001, 1_006)]

    actions = feed_all(segmenter, first_utterance)

    assert actions == [
        *(AudioAppend(frame) for frame in first_utterance),
        AudioCommit(),
    ]
    assert sum(isinstance(action, AudioCommit) for action in actions) == 1

    next_onset = [pcm_frame(2_001), pcm_frame(2_002)]
    assert segmenter.feed(next_onset[0]) == []
    assert segmenter.feed(next_onset[1]) == [
        AudioAppend(next_onset[0]),
        AudioAppend(next_onset[1]),
    ]


def test_hard_max_clears_when_audio_never_reaches_minimum_real_speech() -> None:
    segmenter = PcmUtteranceSegmenter(
        rms_threshold=100.0,
        pre_roll_ms=0,
        onset_ms=80,
        min_speech_ms=160,
        silence_ms=700,
        soft_commit_ms=160,
        soft_silence_ms=200,
        max_utterance_ms=160,
    )
    onset = [pcm_frame(value) for value in range(1_001, 1_005)]
    trailing_silence = [pcm_frame(0)] * 4

    actions = feed_all(segmenter, [*onset, *trailing_silence])

    assert actions == [
        *(AudioAppend(frame) for frame in onset),
        *(AudioAppend(frame) for frame in trailing_silence),
        AudioClear(),
    ]
    assert not any(isinstance(action, AudioCommit) for action in actions)


def test_mutating_a_bytearray_after_feed_cannot_change_buffered_audio() -> None:
    segmenter = small_segmenter()
    mutable_onset = bytearray(pcm_frame(1_001))
    original_onset = bytes(mutable_onset)
    second_onset = pcm_frame(1_002)

    assert segmenter.feed(mutable_onset) == []
    mutable_onset[:] = pcm_frame(2_001)

    actions = segmenter.feed(second_onset)

    assert actions == [
        AudioAppend(original_onset),
        AudioAppend(second_onset),
    ]
    assert all(type(action.data) is bytes for action in actions)


def test_stop_clears_only_audio_already_sent_for_an_unfinished_utterance() -> None:
    segmenter = small_segmenter()
    onset = [pcm_frame(1_001), pcm_frame(1_002)]

    assert feed_all(segmenter, onset) == [
        AudioAppend(onset[0]),
        AudioAppend(onset[1]),
    ]
    assert segmenter.stop() == [AudioClear()]
    assert segmenter.stop() == []

    assert segmenter.feed(pcm_frame(2_001)) == []
    assert segmenter.clear() == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sample_rate": 0}, "sample_rate must be positive"),
        ({"frame_ms": 0}, "frame_ms must be positive"),
        ({"sample_rate": 11_025}, "whole number of samples"),
        ({"rms_threshold": -1}, "rms_threshold must be non-negative"),
        ({"pre_roll_ms": -20}, "pre_roll_ms must be non-negative"),
        ({"onset_ms": 0}, "onset_ms must be positive"),
        ({"min_speech_ms": 0}, "min_speech_ms must be positive"),
        ({"silence_ms": 0}, "silence_ms must be positive"),
        ({"soft_commit_ms": 0}, "soft_commit_ms must be positive"),
        ({"soft_silence_ms": 0}, "soft_silence_ms must be positive"),
        ({"max_utterance_ms": 0}, "max_utterance_ms must be positive"),
        ({"pre_roll_ms": 15}, "pre_roll_ms must be a multiple"),
        ({"min_speech_ms": 40}, "min_speech_ms must be at least onset_ms"),
        (
            {"soft_commit_ms": 12_000},
            "soft_commit_ms must not exceed max_utterance_ms",
        ),
        ({"soft_silence_ms": 800}, "soft_silence_ms must not exceed silence_ms"),
    ],
)
def test_segmenter_rejects_invalid_configuration(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        PcmUtteranceSegmenter(**overrides)
