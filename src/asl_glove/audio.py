"""R4 microphone capture, pure PCM helpers, and utterance segmentation.

The real microphone adapter shells out to ALSA's ``arecord`` without invoking
a command shell. The segmentation helpers remain deterministic: callers feed
one exact PCM frame at a time and execute returned provider actions in order.
"""

from __future__ import annotations

import asyncio
import math
import re
import struct
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias


@dataclass(frozen=True, slots=True)
class AudioAppend:
    """Append one PCM frame to the provider's current input buffer."""

    data: bytes


@dataclass(frozen=True, slots=True)
class AudioCommit:
    """Commit the provider's current input buffer for transcription."""


@dataclass(frozen=True, slots=True)
class AudioClear:
    """Discard the provider's current input buffer without transcription."""


AudioAction: TypeAlias = AudioAppend | AudioCommit | AudioClear


def pcm16_rms(data: bytes) -> float:
    """Return RMS energy for signed little-endian mono PCM16 bytes.

    Empty audio has zero energy. A trailing half-sample is rejected instead of
    being silently truncated.
    """

    if len(data) % 2:
        raise ValueError("PCM16 data must contain an even number of bytes")
    if not data:
        return 0.0

    square_sum = sum(sample * sample for (sample,) in struct.iter_unpack("<h", data))
    return math.sqrt(square_sum / (len(data) // 2))


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _non_negative_number(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be non-negative")
    return float(value)


class MicrophoneError(RuntimeError):
    """A bounded, safe-to-display R4 microphone failure."""


class _ProcessByteStream(Protocol):
    async def read(self, size: int = -1) -> bytes: ...

    async def readexactly(self, size: int) -> bytes: ...


class _ArecordProcess(Protocol):
    stdout: _ProcessByteStream | None
    stderr: _ProcessByteStream | None
    returncode: int | None

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    async def wait(self) -> int: ...


ProcessFactory: TypeAlias = Callable[..., Awaitable[_ArecordProcess]]
WaitFor: TypeAlias = Callable[..., Awaitable[Any]]

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(authorization|api[\s_-]?key|access[\s_-]?token|token|password|secret)"
    r"\b\s*[:=]?\s*(?:bearer\s+)?\S+"
)
_OPENAI_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]+\b")


def _safe_diagnostic(value: str | bytes, *, limit: int = 512) -> str:
    """Return compact bounded diagnostics with common credential forms redacted."""

    data = value.encode("utf-8", errors="replace") if isinstance(value, str) else value
    clipped = data[:limit]
    text = clipped.decode("utf-8", errors="replace")
    text = _SECRET_ASSIGNMENT.sub(r"\1=[redacted]", text)
    text = _OPENAI_KEY.sub("[redacted]", text)
    text = " ".join(text.split())
    if len(data) > limit:
        text = f"{text}..."
    return text


class ArecordMicrophone:
    """Capture exact PCM16 frames from a real ALSA input with no fake fallback."""

    def __init__(
        self,
        *,
        device: str,
        sample_rate: int = 24_000,
        frame_ms: int = 20,
        arecord_executable: str = "arecord",
        process_factory: ProcessFactory = asyncio.create_subprocess_exec,
        wait_for: WaitFor = asyncio.wait_for,
        close_timeout_s: float = 1.0,
        stderr_limit: int = 512,
    ) -> None:
        if not isinstance(device, str) or not device.strip():
            raise MicrophoneError("The ALSA microphone device must not be blank.")
        if "\x00" in device:
            raise MicrophoneError("The ALSA microphone device contains an invalid character.")
        if not isinstance(arecord_executable, str) or not arecord_executable.strip():
            raise MicrophoneError("The arecord executable must not be blank.")
        if "\x00" in arecord_executable:
            raise MicrophoneError("The arecord executable contains an invalid character.")

        self.sample_rate = _positive_int("sample_rate", sample_rate)
        self.frame_ms = _positive_int("frame_ms", frame_ms)
        samples_numerator = self.sample_rate * self.frame_ms
        if samples_numerator % 1_000:
            raise ValueError("sample_rate and frame_ms must produce a whole number of samples")
        self.frame_samples = samples_numerator // 1_000
        self.frame_bytes = self.frame_samples * 2

        if (
            isinstance(close_timeout_s, bool)
            or not isinstance(close_timeout_s, (int, float))
            or not math.isfinite(close_timeout_s)
            or close_timeout_s <= 0
        ):
            raise ValueError("close_timeout_s must be positive")
        self.close_timeout_s = float(close_timeout_s)
        self.stderr_limit = _positive_int("stderr_limit", stderr_limit)

        self.device = device
        self.arecord_executable = arecord_executable
        self._process_factory = process_factory
        self._wait_for = wait_for
        self._process: _ArecordProcess | None = None
        self._stderr_task: asyncio.Task[bytes] | None = None
        self._stderr_bytes = b""
        self._lifecycle_lock = asyncio.Lock()
        self._closed = False

    @property
    def command(self) -> tuple[str, ...]:
        """Return the direct argv used to launch the ALSA recorder."""

        return (
            self.arecord_executable,
            "--quiet",
            "--device",
            self.device,
            "--format",
            "S16_LE",
            "--channels",
            "1",
            "--rate",
            str(self.sample_rate),
            "--type",
            "raw",
            "--period-size",
            str(self.frame_samples),
        )

    async def start(self) -> None:
        """Start the real recorder once, raising instead of substituting fake audio."""

        async with self._lifecycle_lock:
            await self._start_locked()

    async def _start_locked(self) -> None:
        if self._closed:
            raise MicrophoneError("The R4 microphone source has already been closed.")
        if self._process is not None:
            return

        try:
            process = await self._process_factory(
                *self.command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            executable = _safe_diagnostic(self.arecord_executable, limit=80)
            device = _safe_diagnostic(self.device, limit=160)
            raise MicrophoneError(
                f"Cannot start {executable} for microphone device '{device}': "
                "the executable was not found. Install the alsa-utils package on the R4."
            ) from None
        except OSError as exc:
            executable = _safe_diagnostic(self.arecord_executable, limit=80)
            device = _safe_diagnostic(self.device, limit=160)
            cause = _safe_diagnostic(str(exc))
            suffix = f" Cause: {cause}" if cause else ""
            raise MicrophoneError(
                f"Cannot start {executable} for microphone device '{device}'.{suffix}"
            ) from None

        if process.stdout is None or process.stderr is None:
            with suppress(ProcessLookupError):
                if process.returncode is None:
                    process.kill()
            with suppress(Exception):
                await process.wait()
            raise MicrophoneError("arecord did not provide the required audio and error pipes.")

        self._process = process
        self._stderr_task = asyncio.create_task(self._drain_stderr(process.stderr))

    async def __aenter__(self) -> ArecordMicrophone:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: Any,
    ) -> None:
        await self.close()

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.frames()

    async def frames(self) -> AsyncIterator[bytes]:
        """Yield immutable complete PCM frames in stdout order until stopped."""

        async with self._lifecycle_lock:
            if self._process is None or self._process.stdout is None:
                raise MicrophoneError("Start the R4 microphone before reading audio frames.")
            stream = self._process.stdout

        try:
            while True:
                try:
                    frame = await stream.readexactly(self.frame_bytes)
                except asyncio.IncompleteReadError as exc:
                    await self._raise_unexpected_end(len(exc.partial))
                yield bytes(frame)
        finally:
            await self.close()

    async def close(self) -> None:
        """Idempotently stop and reap the recorder, escalating to kill on timeout."""

        async with self._lifecycle_lock:
            await self._close_locked()

    async def _close_locked(self) -> None:
        process = self._process
        if process is None:
            self._closed = True
            return
        self._closed = True

        try:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await self._wait_for(process.wait(), self.close_timeout_s)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        if process.returncode is None:
                            process.kill()
                    try:
                        await self._wait_for(process.wait(), self.close_timeout_s)
                    except TimeoutError:
                        await process.wait()
            else:
                await process.wait()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                if process.returncode is None:
                    process.kill()
            await process.wait()
            raise
        finally:
            try:
                await self._finish_stderr()
            finally:
                self._process = None

    async def _drain_stderr(self, stream: _ProcessByteStream) -> bytes:
        kept = bytearray()
        while True:
            chunk = await stream.read(1_024)
            if not chunk:
                break
            remaining = self.stderr_limit - len(kept)
            if remaining > 0:
                kept.extend(chunk[:remaining])
        return bytes(kept)

    async def _finish_stderr(self) -> None:
        task = self._stderr_task
        self._stderr_task = None
        if task is None:
            return
        try:
            self._stderr_bytes = await task
        except asyncio.CancelledError:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            raise

    async def _raise_unexpected_end(self, partial_bytes: int) -> None:
        process = self._process
        if process is None:
            raise MicrophoneError("The R4 microphone stopped before a complete frame was read.")

        await self.close()

        returncode = process.returncode
        code_text = "unknown" if returncode is None else str(returncode)
        device = _safe_diagnostic(self.device, limit=160)
        stderr = _safe_diagnostic(self._stderr_bytes, limit=self.stderr_limit)
        partial = (
            f" Only {partial_bytes} of {self.frame_bytes} bytes were received for the next frame."
            if partial_bytes
            else ""
        )
        cause = f" ALSA reported: {stderr}" if stderr else ""
        raise MicrophoneError(
            f"arecord stopped unexpectedly for microphone device '{device}' "
            f"(exit code {code_text}).{partial}{cause}"
        )


class PcmUtteranceSegmenter:
    """Convert fixed-duration PCM16 frames into ordered provider actions."""

    def __init__(
        self,
        *,
        sample_rate: int = 24_000,
        frame_ms: int = 20,
        rms_threshold: float = 500.0,
        pre_roll_ms: int = 200,
        onset_ms: int = 80,
        min_speech_ms: int = 160,
        silence_ms: int = 700,
        soft_commit_ms: int = 4_000,
        soft_silence_ms: int = 200,
        max_utterance_ms: int = 10_000,
    ) -> None:
        self.sample_rate = _positive_int("sample_rate", sample_rate)
        self.frame_ms = _positive_int("frame_ms", frame_ms)
        samples_numerator = self.sample_rate * self.frame_ms
        if samples_numerator % 1_000:
            raise ValueError("sample_rate and frame_ms must produce a whole number of samples")
        self.frame_samples = samples_numerator // 1_000
        self.frame_bytes = self.frame_samples * 2
        self.rms_threshold = _non_negative_number("rms_threshold", rms_threshold)

        pre_roll_ms = _non_negative_int("pre_roll_ms", pre_roll_ms)
        onset_ms = _positive_int("onset_ms", onset_ms)
        min_speech_ms = _positive_int("min_speech_ms", min_speech_ms)
        silence_ms = _positive_int("silence_ms", silence_ms)
        soft_commit_ms = _positive_int("soft_commit_ms", soft_commit_ms)
        soft_silence_ms = _positive_int("soft_silence_ms", soft_silence_ms)
        max_utterance_ms = _positive_int("max_utterance_ms", max_utterance_ms)

        timing_values = {
            "pre_roll_ms": pre_roll_ms,
            "onset_ms": onset_ms,
            "min_speech_ms": min_speech_ms,
            "silence_ms": silence_ms,
            "soft_commit_ms": soft_commit_ms,
            "soft_silence_ms": soft_silence_ms,
            "max_utterance_ms": max_utterance_ms,
        }
        for name, value in timing_values.items():
            if value % self.frame_ms:
                raise ValueError(f"{name} must be a multiple of frame_ms")

        if min_speech_ms < onset_ms:
            raise ValueError("min_speech_ms must be at least onset_ms")
        if max_utterance_ms < min_speech_ms:
            raise ValueError("max_utterance_ms must be at least min_speech_ms")
        if soft_commit_ms > max_utterance_ms:
            raise ValueError("soft_commit_ms must not exceed max_utterance_ms")
        if soft_silence_ms > silence_ms:
            raise ValueError("soft_silence_ms must not exceed silence_ms")

        self._pre_roll_frames = pre_roll_ms // self.frame_ms
        self._onset_frames = onset_ms // self.frame_ms
        self._min_speech_frames = min_speech_ms // self.frame_ms
        self._silence_frames = silence_ms // self.frame_ms
        self._soft_commit_frames = soft_commit_ms // self.frame_ms
        self._soft_silence_frames = soft_silence_ms // self.frame_ms
        self._max_utterance_frames = max_utterance_ms // self.frame_ms

        self._pre_roll: deque[bytes] = deque(maxlen=self._pre_roll_frames)
        self._onset: list[bytes] = []
        self._active = False
        self._provider_has_audio = False
        self._active_frame_count = 0
        self._speech_frame_count = 0
        self._trailing_silence_frames = 0

    def feed(self, frame: bytes | bytearray | memoryview) -> list[AudioAction]:
        """Consume one complete frame and return provider actions in wire order."""

        if not isinstance(frame, (bytes, bytearray, memoryview)):
            raise TypeError("PCM frame must be bytes-like")
        frame = bytes(frame)
        if len(frame) != self.frame_bytes:
            raise ValueError(f"PCM frame must contain exactly {self.frame_bytes} bytes")

        is_speech = pcm16_rms(frame) > self.rms_threshold
        if self._active:
            return self._feed_active(frame, is_speech=is_speech)
        return self._feed_idle(frame, is_speech=is_speech)

    def _feed_idle(self, frame: bytes, *, is_speech: bool) -> list[AudioAction]:
        if not is_speech:
            self._pre_roll.extend(self._onset)
            self._onset.clear()
            self._pre_roll.append(frame)
            return []

        self._onset.append(frame)
        if len(self._onset) < self._onset_frames:
            return []

        buffered_frames = [*self._pre_roll, *self._onset]
        actions: list[AudioAction] = [AudioAppend(data) for data in buffered_frames]
        self._pre_roll.clear()
        self._onset.clear()
        self._active = True
        self._provider_has_audio = True
        self._active_frame_count = self._onset_frames
        self._speech_frame_count = self._onset_frames
        self._trailing_silence_frames = 0

        if self._active_frame_count >= self._max_utterance_frames:
            actions.append(AudioCommit())
            self._reset()
        return actions

    def _feed_active(self, frame: bytes, *, is_speech: bool) -> list[AudioAction]:
        actions: list[AudioAction] = [AudioAppend(frame)]
        self._active_frame_count += 1
        if is_speech:
            self._speech_frame_count += 1
            self._trailing_silence_frames = 0
        else:
            self._trailing_silence_frames += 1

        boundary = self._boundary_action()
        if boundary is not None:
            actions.append(boundary)
            self._reset()
        return actions

    def _boundary_action(self) -> AudioCommit | AudioClear | None:
        if self._active_frame_count >= self._max_utterance_frames:
            if self._speech_frame_count < self._min_speech_frames:
                return AudioClear()
            return AudioCommit()

        if self._trailing_silence_frames >= self._silence_frames:
            if self._speech_frame_count < self._min_speech_frames:
                return AudioClear()
            return AudioCommit()

        reached_soft_dip = (
            self._active_frame_count >= self._soft_commit_frames
            and self._trailing_silence_frames >= self._soft_silence_frames
        )
        if reached_soft_dip and self._speech_frame_count >= self._min_speech_frames:
            return AudioCommit()
        return None

    def clear(self) -> list[AudioAction]:
        """Discard local state and clear only unfinished provider-side audio."""

        actions: list[AudioAction] = [AudioClear()] if self._provider_has_audio else []
        self._reset()
        return actions

    def stop(self) -> list[AudioAction]:
        """Stop segmentation without committing a partial phrase."""

        return self.clear()

    def _reset(self) -> None:
        self._pre_roll.clear()
        self._onset.clear()
        self._active = False
        self._provider_has_audio = False
        self._active_frame_count = 0
        self._speech_frame_count = 0
        self._trailing_silence_frames = 0
