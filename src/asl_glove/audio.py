"""Pure PCM helpers and deterministic utterance segmentation.

This module deliberately has no microphone, network, persistence, or timing
side effects. Callers feed one exact PCM frame at a time and execute the
returned provider actions in order.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from dataclasses import dataclass
from typing import TypeAlias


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
