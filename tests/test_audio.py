import math
import struct
from dataclasses import FrozenInstanceError

import pytest

from asl_glove.audio import (
    AudioAppend,
    AudioClear,
    AudioCommit,
    PcmUtteranceSegmenter,
    pcm16_rms,
)

SAMPLES_PER_FRAME = 480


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
