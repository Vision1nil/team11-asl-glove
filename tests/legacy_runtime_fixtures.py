"""Synthetic legacy-runtime recipe shared by compatibility tests.

Every value is fabricated for tests. This module must never read the live R4
recording or model roots.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from asl_glove.dataset import scan_dataset
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES
from asl_glove.model_artifacts import publish_model
from asl_glove.modeling import train_model
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, save_recording

ACTIVE_MODEL_ID = "legacy-model-active"
MUTATED_RECORDING_ID = "legacy-a-00"
REMOVED_RECORDING_ID = "legacy-c-04"
PREDICTION_CAPTURE_OFFSET = 10
EXPECTED_PATH = Path(__file__).parent / "fixtures" / "legacy_runtime" / "expected.json"


@dataclass(frozen=True, slots=True)
class LegacyRuntime:
    root: Path
    recording_root: Path
    model_root: Path
    prediction_packets: tuple[SensorPacket, ...]


def _packets(offset: int) -> tuple[SensorPacket, ...]:
    return tuple(
        SensorPacket(
            schema_version=1,
            boot_id=91,
            sequence=index,
            timestamp_ms=index * 100,
            flex=tuple(250 + channel * 250 + offset + index for channel in range(5)),
        )
        for index in range(REQUIRED_SAMPLES)
    )


def build_legacy_runtime(root: Path) -> LegacyRuntime:
    """Create synthetic recordings plus one active schema-v1 model artifact."""
    recording_root = root / "recordings"
    model_root = root / "models"
    offsets = {"A": 0, "B": 900, "C": 1800}

    for label in ALLOWED_LABELS:
        for index in range(5):
            save_recording(
                Recording(
                    recording_id=f"legacy-{label.lower()}-{index:02d}",
                    session_id=f"legacy-session-{label.lower()}",
                    label=label,
                    calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
                    started_at=datetime(2026, 7, 17, 12, index, tzinfo=UTC),
                    packets=_packets(offsets[label] + index * 5),
                ),
                recording_root,
            )

    catalog = scan_dataset(recording_root).require_clean()
    result = train_model(catalog)
    publish_model(
        result,
        model_root,
        model_id=ACTIVE_MODEL_ID,
        created_at=datetime(2026, 7, 17, 13, 0, tzinfo=UTC),
    )
    return LegacyRuntime(
        root=root,
        recording_root=recording_root,
        model_root=model_root,
        prediction_packets=_packets(PREDICTION_CAPTURE_OFFSET),
    )


def load_legacy_expectations() -> dict[str, Any]:
    """Read reviewed literal values; never derive expectations in assertions."""
    value = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError("legacy runtime expectations must be a JSON object")
    return value


def mutate_referenced_recording(runtime: LegacyRuntime) -> None:
    """Apply one valid raw-value change to a referenced synthetic recording."""
    samples_path = runtime.recording_root / MUTATED_RECORDING_ID / "samples.csv"
    with samples_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        rows = list(reader)
    rows[0]["thumb"] = str(int(rows[0]["thumb"]) + 1)
    with samples_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def remove_referenced_recording(runtime: LegacyRuntime) -> None:
    """Remove one referenced synthetic directory to model a missing recording."""
    shutil.rmtree(runtime.recording_root / REMOVED_RECORDING_ID)
