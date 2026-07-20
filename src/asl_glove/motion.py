"""Shared constants for the unified flex-and-motion path."""

from __future__ import annotations

MOTION_LABELS = ("A", "B", "C", "MILK", "NEUTRAL", "OTHER")
MOTION_REQUIRED_SAMPLES = 30
MOTION_CHANNEL_COUNT = 11
MOTION_FEATURE_COUNT = MOTION_REQUIRED_SAMPLES * MOTION_CHANNEL_COUNT

__all__ = [
    "MOTION_FEATURE_COUNT",
    "MOTION_LABELS",
    "MOTION_REQUIRED_SAMPLES",
]
