"""Validated, immutable model artifacts owned by the local R4 runtime."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from asl_glove.calibration import CalibrationProfile
from asl_glove.dataset_registry import (
    DATASET_ID_PATTERN,
    REVISION_ID_PATTERN,
    DatasetRegistryError,
    LoadedDataset,
    load_dataset_revision,
)
from asl_glove.filesystem import atomic_publish_directory
from asl_glove.motion import MOTION_LABELS
from asl_glove.motion_dataset import (
    MotionDatasetCatalog as DatasetCatalog,
)
from asl_glove.motion_dataset import (
    scan_motion_recording_ids,
)
from asl_glove.motion_features import (
    MOTION_FEATURE_NAMES as FEATURE_NAMES,
)
from asl_glove.motion_features import (
    MOTION_FEATURE_SCHEMA_NAME as FEATURE_SCHEMA_NAME,
)
from asl_glove.motion_features import (
    MOTION_FEATURE_SCHEMA_VERSION as FEATURE_SCHEMA_VERSION,
)
from asl_glove.motion_modeling import (
    HOLDOUT_PER_CLASS,
    MIN_RECORDINGS_PER_CLASS,
    PREDICTION_CONFIDENCE_THRESHOLD,
)
from asl_glove.motion_modeling import (
    MotionClassMetrics as ClassMetrics,
)
from asl_glove.motion_modeling import (
    MotionEvaluationMetrics as EvaluationMetrics,
)
from asl_glove.motion_modeling import (
    MotionModelError as ModelError,
)
from asl_glove.motion_modeling import (
    MotionTrainingResult as TrainingResult,
)
from asl_glove.motion_modeling import (
    split_motion_dataset as split_dataset,
)
from asl_glove.motion_modeling import (
    validate_motion_estimator as validate_estimator,
)
from asl_glove.recordings import RECORDING_ID_PATTERN

MODEL_ARTIFACT_SCHEMA_VERSION = 2
MODEL_METRICS_SCHEMA_VERSION = 2
MODEL_DISPLAY_SCHEMA_VERSION = 2
MODEL_DISPLAY_NAME_MAX_LENGTH = 80
MODEL_TYPE = "sklearn.ensemble.RandomForestClassifier"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ModelArtifactError(ValueError):
    """Raised when a model artifact cannot be safely published or loaded."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class ModelActivationGate:
    """Make cancellation and current-pointer activation a single atomic decision."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._activated = False

    def cancel(self) -> bool:
        """Cancel before activation, returning False when activation already won."""
        with self._lock:
            if self._activated:
                return False
            self._cancelled = True
            return True

    def activate(self, action: Callable[[], None]) -> bool:
        """Run pointer activation while cancellation is excluded."""
        with self._lock:
            if self._cancelled:
                return False
            action()
            self._activated = True
            return True

    @property
    def activated(self) -> bool:
        with self._lock:
            return self._activated


@dataclass(frozen=True, slots=True)
class RuntimeContract:
    python: str
    numpy: str
    scikit_learn: str
    joblib: str


@dataclass(frozen=True, slots=True)
class ModelManifest:
    model_id: str
    created_at: str
    calibration_id: str
    imu_profile_id: str
    dataset_id: str
    dataset_revision_id: str
    dataset_fingerprint: str
    dataset_recording_ids: tuple[str, ...]
    dataset_counts: tuple[int, ...]
    train_ids: tuple[str, ...]
    holdout_ids: tuple[str, ...]
    metrics: EvaluationMetrics
    runtime: RuntimeContract
    model_sha256: str

    @property
    def count_map(self) -> dict[str, int]:
        return dict(zip(MOTION_LABELS, self.dataset_counts, strict=True))


@dataclass(frozen=True, slots=True)
class LoadedModel:
    model: RandomForestClassifier
    manifest: ModelManifest


@dataclass(frozen=True, slots=True)
class ModelStatus:
    status: str
    code: str
    message: str
    model_id: str | None
    stale: bool
    metrics: EvaluationMetrics | None


@dataclass(frozen=True, slots=True)
class ModelCatalogEntry:
    model_id: str
    display_name: str
    created_at: str | None
    active: bool
    status: str
    code: str
    message: str
    activation_allowed: bool
    dataset_id: str | None
    dataset_revision_id: str | None
    dataset_counts: tuple[int, ...] | None
    recording_ids: tuple[str, ...] | None
    metrics: EvaluationMetrics | None


@dataclass(frozen=True, slots=True)
class ModelCatalog:
    models: tuple[ModelCatalogEntry, ...]


def _runtime_contract() -> RuntimeContract:
    return RuntimeContract(
        python=f"{sys.version_info.major}.{sys.version_info.minor}",
        numpy=np.__version__,
        scikit_learn=sklearn.__version__,
        joblib=joblib.__version__,
    )


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def _validate_model_id(model_id: object) -> str:
    if not isinstance(model_id, str) or not RECORDING_ID_PATTERN.fullmatch(model_id):
        raise ModelArtifactError(
            "invalid_model_id",
            "model_id must use 1-64 letters, numbers, underscores, or hyphens",
        )
    return model_id


def _validate_dataset_identity(
    dataset_id: object,
    dataset_revision_id: object,
) -> tuple[str, str]:
    if (
        not isinstance(dataset_id, str)
        or DATASET_ID_PATTERN.fullmatch(dataset_id) is None
        or not isinstance(dataset_revision_id, str)
        or REVISION_ID_PATTERN.fullmatch(dataset_revision_id) is None
    ):
        raise ModelArtifactError(
            "model_incompatible",
            "Dataset and revision IDs do not match the unified registry contract",
        )
    return dataset_id, dataset_revision_id


def validate_model_display_name(display_name: object) -> str:
    if not isinstance(display_name, str):
        raise ModelArtifactError("invalid_model_name", "Model name must be text")
    normalized = display_name.strip()
    if not normalized:
        raise ModelArtifactError("invalid_model_name", "Model name cannot be blank")
    if len(normalized) > MODEL_DISPLAY_NAME_MAX_LENGTH:
        raise ModelArtifactError(
            "invalid_model_name",
            f"Model name must be {MODEL_DISPLAY_NAME_MAX_LENGTH} characters or fewer",
        )
    if any(ord(character) < 32 or ord(character) == 127 for character in normalized):
        raise ModelArtifactError(
            "invalid_model_name",
            "Model name cannot contain control characters",
        )
    return normalized


def _reject_unsafe_root_components(path: Path) -> None:
    if ".." in path.parts:
        raise ModelArtifactError(
            "invalid_model_root",
            "MODEL_ROOT cannot contain parent-directory traversal",
        )

    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ModelArtifactError(
                "invalid_model_root",
                f"Could not inspect MODEL_ROOT component {current}: {exc}",
            ) from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise ModelArtifactError(
                "invalid_model_root",
                f"MODEL_ROOT cannot pass through symlink {current}",
            )


def _model_root(root: str | Path, *, create: bool) -> Path:
    path = Path(root)
    if not path.is_absolute():
        raise ModelArtifactError("invalid_model_root", "MODEL_ROOT must be an absolute path")
    _reject_unsafe_root_components(path)
    try:
        if path.is_symlink():
            raise ModelArtifactError("invalid_model_root", "MODEL_ROOT cannot be a symlink")
        if path.exists() and not path.is_dir():
            raise ModelArtifactError("invalid_model_root", "MODEL_ROOT must be a directory")
        if create:
            path.mkdir(parents=True, exist_ok=True)
            _reject_unsafe_root_components(path)
            if path.is_symlink() or not path.is_dir():
                raise ModelArtifactError(
                    "invalid_model_root", "MODEL_ROOT must be a real directory"
                )
    except OSError as exc:
        raise ModelArtifactError(
            "invalid_model_root", f"Could not access MODEL_ROOT: {exc}"
        ) from exc
    return path


def _read_regular_file(path: Path, description: str) -> bytes:
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ModelArtifactError(
            "model_incompatible",
            f"Could not safely read {description}: {exc}",
        ) from exc
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ModelArtifactError(
                "model_incompatible",
                f"{description} must be a regular file",
            )
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            return handle.read()
    except OSError as exc:
        raise ModelArtifactError(
            "model_incompatible",
            f"Could not read {description}: {exc}",
        ) from exc
    finally:
        os.close(descriptor)


def _json_object(value: bytes, description: str) -> dict[str, object]:
    try:
        payload = json.loads(value.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ModelArtifactError(
            "model_incompatible",
            f"{description} must be a valid UTF-8 JSON object",
        ) from exc
    if not isinstance(payload, dict):
        raise ModelArtifactError(
            "model_incompatible",
            f"{description} must be a JSON object",
        )
    return payload


def _exact_keys(payload: dict[str, object], expected: set[str], description: str) -> None:
    if set(payload) != expected:
        raise ModelArtifactError(
            "model_incompatible",
            f"{description} fields do not match artifact schema",
        )


def _text_list(value: object, description: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ModelArtifactError("model_incompatible", f"{description} must be a text list")
    return tuple(value)


def _fraction(value: object, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ModelArtifactError("model_incompatible", f"{description} must be numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ModelArtifactError("model_incompatible", f"{description} is too large") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ModelArtifactError("model_incompatible", f"{description} must be from 0 to 1")
    return result


def _parse_metrics(value: object) -> EvaluationMetrics:
    if not isinstance(value, dict):
        raise ModelArtifactError("model_incompatible", "metrics must be an object")
    _exact_keys(
        value,
        {
            "accuracy",
            "confusion_matrix",
            "labels",
            "macro_f1",
            "metrics_schema_version",
            "per_class",
        },
        "metrics",
    )
    if (
        type(value["metrics_schema_version"]) is not int
        or value["metrics_schema_version"] != MODEL_METRICS_SCHEMA_VERSION
    ):
        raise ModelArtifactError("model_incompatible", "Unsupported metrics schema")
    metric_labels = tuple(value["labels"]) if isinstance(value["labels"], list) else ()
    if metric_labels != MOTION_LABELS:
        raise ModelArtifactError(
            "model_incompatible",
            f"Metric labels must be exactly {', '.join(MOTION_LABELS)}",
        )

    raw_per_class = value["per_class"]
    if not isinstance(raw_per_class, list) or len(raw_per_class) != len(MOTION_LABELS):
        raise ModelArtifactError("model_incompatible", "Metrics require one entry per class")
    per_class: list[ClassMetrics] = []
    for expected_label, raw in zip(MOTION_LABELS, raw_per_class, strict=True):
        if not isinstance(raw, dict):
            raise ModelArtifactError("model_incompatible", "Class metrics must be objects")
        _exact_keys(raw, {"f1", "label", "precision", "recall", "support"}, "class metrics")
        support = raw["support"]
        if isinstance(support, bool) or not isinstance(support, int) or support < 0:
            raise ModelArtifactError("model_incompatible", "Metric support must be non-negative")
        if raw["label"] != expected_label:
            raise ModelArtifactError("model_incompatible", "Class metric labels are out of order")
        per_class.append(
            ClassMetrics(
                label=expected_label,
                precision=_fraction(raw["precision"], "precision"),
                recall=_fraction(raw["recall"], "recall"),
                f1=_fraction(raw["f1"], "f1"),
                support=support,
            )
        )

    raw_matrix = value["confusion_matrix"]
    if (
        not isinstance(raw_matrix, list)
        or len(raw_matrix) != len(MOTION_LABELS)
        or any(not isinstance(row, list) or len(row) != len(MOTION_LABELS) for row in raw_matrix)
    ):
        raise ModelArtifactError(
            "model_incompatible",
            f"Confusion matrix must be {len(MOTION_LABELS)} by {len(MOTION_LABELS)}",
        )
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for row in raw_matrix
        for item in row
    ):
        raise ModelArtifactError("model_incompatible", "Confusion matrix values must be integers")
    matrix = tuple(tuple(int(item) for item in row) for row in raw_matrix)

    return EvaluationMetrics(
        labels=MOTION_LABELS,
        accuracy=_fraction(value["accuracy"], "accuracy"),
        macro_f1=_fraction(value["macro_f1"], "macro_f1"),
        per_class=tuple(per_class),  # type: ignore[arg-type]
        confusion_matrix=matrix,  # type: ignore[arg-type]
    )


def _metrics_payload(metrics: EvaluationMetrics) -> dict[str, object]:
    return {
        "metrics_schema_version": MODEL_METRICS_SCHEMA_VERSION,
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "labels": list(metrics.labels),
        "per_class": [
            {
                "label": item.label,
                "precision": item.precision,
                "recall": item.recall,
                "f1": item.f1,
                "support": item.support,
            }
            for item in metrics.per_class
        ],
        "confusion_matrix": [list(row) for row in metrics.confusion_matrix],
    }


def _manifest_payload(manifest: ModelManifest) -> dict[str, object]:
    return {
        "artifact_schema_version": MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_id": manifest.model_id,
        "created_at": manifest.created_at,
        "model_type": MODEL_TYPE,
        "labels": list(MOTION_LABELS),
        "feature_schema_name": FEATURE_SCHEMA_NAME,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "calibration_id": manifest.calibration_id,
        "imu_profile_id": manifest.imu_profile_id,
        "prediction_confidence_threshold": PREDICTION_CONFIDENCE_THRESHOLD,
        "dataset": {
            "dataset_id": manifest.dataset_id,
            "revision_id": manifest.dataset_revision_id,
            "fingerprint": manifest.dataset_fingerprint,
            "recording_ids": list(manifest.dataset_recording_ids),
            "counts": manifest.count_map,
        },
        "split": {
            "train_ids": list(manifest.train_ids),
            "holdout_ids": list(manifest.holdout_ids),
        },
        "metrics": _metrics_payload(manifest.metrics),
        "runtime": {
            "python": manifest.runtime.python,
            "numpy": manifest.runtime.numpy,
            "scikit_learn": manifest.runtime.scikit_learn,
            "joblib": manifest.runtime.joblib,
        },
        "model_sha256": manifest.model_sha256,
    }


def _json_bytes(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def _model_display_payload(model_id: str, display_name: str) -> dict[str, object]:
    return {
        "model_display_schema_version": MODEL_DISPLAY_SCHEMA_VERSION,
        "model_id": model_id,
        "display_name": display_name,
    }


def read_model_display_name(model_path: Path) -> str:
    safe_id = _validate_model_id(model_path.name)
    display_path = model_path / "display.json"
    if not display_path.exists() and not display_path.is_symlink():
        return safe_id
    payload = _json_object(_read_regular_file(display_path, "display.json"), "display.json")
    _exact_keys(
        payload,
        {"model_display_schema_version", "model_id", "display_name"},
        "display.json",
    )
    if payload["model_display_schema_version"] != MODEL_DISPLAY_SCHEMA_VERSION:
        raise ModelArtifactError(
            "model_incompatible",
            "display.json uses an unsupported schema version",
        )
    if payload["model_id"] != safe_id:
        raise ModelArtifactError(
            "model_incompatible",
            "display.json model_id does not match its directory",
        )
    try:
        return validate_model_display_name(payload["display_name"])
    except ModelArtifactError as exc:
        raise ModelArtifactError("model_incompatible", str(exc)) from exc


def _atomic_write_file(directory: Path, filename: str, value: bytes) -> None:
    destination = directory / filename
    if destination.is_symlink():
        raise ModelArtifactError("model_incompatible", f"{filename} cannot be a symlink")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{filename}-",
        suffix=".tmp",
        dir=directory,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(directory)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def set_model_display_name(
    root: str | Path,
    model_id: str,
    display_name: object,
) -> str:
    root_path = _model_root(root, create=False)
    safe_id = _validate_model_id(model_id)
    normalized = validate_model_display_name(display_name)
    directory = root_path / safe_id
    if directory.is_symlink() or not directory.is_dir():
        raise ModelArtifactError("model_missing", f"Unknown model: {safe_id}")
    _atomic_write_file(
        directory,
        "display.json",
        _json_bytes(_model_display_payload(safe_id, normalized)),
    )
    return normalized


def _parse_manifest(
    value: bytes,
    expected_model_id: str,
    expected_calibration_id: str,
    expected_imu_profile_id: str,
) -> ModelManifest:
    payload = _json_object(value, "manifest.json")
    expected_fields = {
        "artifact_schema_version",
        "calibration_id",
        "created_at",
        "dataset",
        "feature_names",
        "feature_schema_name",
        "feature_schema_version",
        "imu_profile_id",
        "labels",
        "metrics",
        "model_id",
        "model_sha256",
        "model_type",
        "prediction_confidence_threshold",
        "runtime",
        "split",
    }
    _exact_keys(payload, expected_fields, "Manifest")
    if (
        type(payload["artifact_schema_version"]) is not int
        or payload["artifact_schema_version"] != MODEL_ARTIFACT_SCHEMA_VERSION
    ):
        raise ModelArtifactError("model_incompatible", "Unsupported model artifact schema")
    if payload["model_id"] != expected_model_id:
        raise ModelArtifactError("model_incompatible", "Manifest model_id does not match pointer")
    if payload["model_type"] != MODEL_TYPE:
        raise ModelArtifactError("model_incompatible", "Unsupported model type")
    if _text_list(payload["labels"], "labels") != MOTION_LABELS:
        raise ModelArtifactError(
            "model_incompatible",
            f"Model labels must be exactly {', '.join(MOTION_LABELS)}",
        )
    if payload["feature_schema_name"] != FEATURE_SCHEMA_NAME:
        raise ModelArtifactError("model_incompatible", "Feature schema does not match runtime")
    if (
        type(payload["feature_schema_version"]) is not int
        or payload["feature_schema_version"] != FEATURE_SCHEMA_VERSION
    ):
        raise ModelArtifactError("model_incompatible", "Feature schema does not match runtime")
    if _text_list(payload["feature_names"], "feature_names") != FEATURE_NAMES:
        raise ModelArtifactError("model_incompatible", "Feature order does not match runtime")
    if payload["calibration_id"] != expected_calibration_id:
        raise ModelArtifactError("model_incompatible", "Calibration does not match runtime")
    if payload["imu_profile_id"] != expected_imu_profile_id:
        raise ModelArtifactError("model_incompatible", "IMU profile does not match runtime")
    if payload["prediction_confidence_threshold"] != PREDICTION_CONFIDENCE_THRESHOLD:
        raise ModelArtifactError(
            "model_incompatible", "Prediction threshold does not match runtime"
        )
    if not _valid_sha256(payload["model_sha256"]):
        raise ModelArtifactError("model_incompatible", "model_sha256 is invalid")

    created_at = payload["created_at"]
    if not isinstance(created_at, str):
        raise ModelArtifactError("model_incompatible", "created_at must be a timestamp")
    try:
        parsed_created_at = datetime.fromisoformat(created_at)
    except ValueError as exc:
        raise ModelArtifactError("model_incompatible", "created_at must be a timestamp") from exc
    if parsed_created_at.tzinfo is None or parsed_created_at.utcoffset() is None:
        raise ModelArtifactError("model_incompatible", "created_at must include a timezone")

    dataset = payload["dataset"]
    if not isinstance(dataset, dict):
        raise ModelArtifactError("model_incompatible", "dataset must be an object")
    _exact_keys(
        dataset,
        {"counts", "dataset_id", "fingerprint", "recording_ids", "revision_id"},
        "dataset",
    )
    dataset_id, dataset_revision_id = _validate_dataset_identity(
        dataset["dataset_id"],
        dataset["revision_id"],
    )
    fingerprint = dataset["fingerprint"]
    if not _valid_sha256(fingerprint):
        raise ModelArtifactError("model_incompatible", "Dataset fingerprint is invalid")
    recording_ids = _text_list(dataset["recording_ids"], "recording_ids")
    if (
        tuple(sorted(recording_ids)) != recording_ids
        or len(set(recording_ids)) != len(recording_ids)
        or any(RECORDING_ID_PATTERN.fullmatch(item) is None for item in recording_ids)
    ):
        raise ModelArtifactError("model_incompatible", "Dataset recording_ids are invalid")
    counts = dataset["counts"]
    if not isinstance(counts, dict) or set(counts) != set(MOTION_LABELS):
        raise ModelArtifactError(
            "model_incompatible",
            f"Dataset counts must contain {', '.join(MOTION_LABELS)}",
        )
    count_values: list[int] = []
    for label in MOTION_LABELS:
        count = counts[label]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ModelArtifactError("model_incompatible", "Dataset counts must be non-negative")
        count_values.append(count)
    if sum(count_values) != len(recording_ids):
        raise ModelArtifactError("model_incompatible", "Dataset counts do not match recording_ids")

    split = payload["split"]
    if not isinstance(split, dict):
        raise ModelArtifactError("model_incompatible", "split must be an object")
    _exact_keys(split, {"holdout_ids", "train_ids"}, "split")
    train_ids = _text_list(split["train_ids"], "train_ids")
    holdout_ids = _text_list(split["holdout_ids"], "holdout_ids")
    if (
        tuple(sorted(train_ids)) != train_ids
        or tuple(sorted(holdout_ids)) != holdout_ids
        or set(train_ids).intersection(holdout_ids)
        or tuple(sorted((*train_ids, *holdout_ids))) != recording_ids
        or len(holdout_ids) != HOLDOUT_PER_CLASS * len(MOTION_LABELS)
    ):
        raise ModelArtifactError("model_incompatible", "Evaluation split is invalid")

    runtime = payload["runtime"]
    if not isinstance(runtime, dict):
        raise ModelArtifactError("model_incompatible", "runtime must be an object")
    _exact_keys(runtime, {"joblib", "numpy", "python", "scikit_learn"}, "runtime")
    if any(not isinstance(runtime[name], str) for name in runtime):
        raise ModelArtifactError("model_incompatible", "Runtime versions must be text")
    parsed_runtime = RuntimeContract(
        python=runtime["python"],
        numpy=runtime["numpy"],
        scikit_learn=runtime["scikit_learn"],
        joblib=runtime["joblib"],
    )
    if parsed_runtime != _runtime_contract():
        raise ModelArtifactError("model_incompatible", "Artifact runtime versions do not match")

    return ModelManifest(
        model_id=expected_model_id,
        created_at=created_at,
        calibration_id=expected_calibration_id,
        imu_profile_id=expected_imu_profile_id,
        dataset_id=dataset_id,
        dataset_revision_id=dataset_revision_id,
        dataset_fingerprint=fingerprint,
        dataset_recording_ids=recording_ids,
        dataset_counts=tuple(count_values),  # type: ignore[arg-type]
        train_ids=train_ids,
        holdout_ids=holdout_ids,
        metrics=_parse_metrics(payload["metrics"]),
        runtime=parsed_runtime,
        model_sha256=payload["model_sha256"],
    )


def _read_current_manifest(
    root: Path,
    profile: CalibrationProfile,
    imu_profile_id: str,
) -> ModelManifest:
    pointer_path = root / "current.json"
    if not pointer_path.exists() and not pointer_path.is_symlink():
        raise ModelArtifactError("model_missing", "No trained model is active")
    pointer = _json_object(_read_regular_file(pointer_path, "current.json"), "current.json")
    _exact_keys(
        pointer,
        {"artifact_schema_version", "manifest_sha256", "model_id"},
        "current.json",
    )
    if (
        type(pointer["artifact_schema_version"]) is not int
        or pointer["artifact_schema_version"] != MODEL_ARTIFACT_SCHEMA_VERSION
    ):
        raise ModelArtifactError("model_incompatible", "Unsupported current pointer schema")
    try:
        model_id = _validate_model_id(pointer["model_id"])
    except ModelArtifactError as exc:
        raise ModelArtifactError(
            "model_incompatible",
            "current.json contains an invalid model_id",
        ) from exc
    expected_manifest_hash = pointer["manifest_sha256"]
    if not _valid_sha256(expected_manifest_hash):
        raise ModelArtifactError("model_incompatible", "Manifest hash in current.json is invalid")

    model_directory = root / model_id
    try:
        if model_directory.is_symlink() or not model_directory.is_dir():
            raise ModelArtifactError("model_incompatible", "Active model directory is invalid")
    except OSError as exc:
        raise ModelArtifactError(
            "model_incompatible", f"Could not inspect model directory: {exc}"
        ) from exc
    manifest_bytes = _read_regular_file(model_directory / "manifest.json", "manifest.json")
    if _sha256(manifest_bytes) != expected_manifest_hash:
        raise ModelArtifactError("model_incompatible", "Manifest hash does not match current.json")
    return _parse_manifest(
        manifest_bytes,
        model_id,
        profile.calibration_id,
        imu_profile_id,
    )


def _validate_dataset(
    manifest: ModelManifest,
    catalog: DatasetCatalog,
    *,
    dataset_id: str,
    dataset_revision_id: str,
) -> None:
    if catalog.issues:
        raise ModelArtifactError(
            "dataset_issues",
            "Dataset contains invalid recordings; prediction is blocked",
        )
    if manifest.dataset_id != dataset_id or manifest.dataset_revision_id != dataset_revision_id:
        raise ModelArtifactError(
            "model_incompatible",
            "Model dataset identity does not match the selected dataset revision",
        )
    recording_ids = tuple(sorted(item.recording.recording_id for item in catalog.recordings))
    if (
        catalog.calibration_id != manifest.calibration_id
        or catalog.imu_profile_id != manifest.imu_profile_id
        or catalog.fingerprint != manifest.dataset_fingerprint
        or recording_ids != manifest.dataset_recording_ids
        or catalog.counts != manifest.count_map
    ):
        raise ModelArtifactError(
            "model_stale",
            "The dataset changed after this model was trained",
        )
    try:
        expected_split = split_dataset(catalog)
    except ModelError as exc:
        raise ModelArtifactError(exc.code, str(exc)) from exc
    if (
        manifest.train_ids != expected_split.train_ids
        or manifest.holdout_ids != expected_split.holdout_ids
    ):
        raise ModelArtifactError(
            "model_incompatible",
            "Stored evaluation split does not match the deterministic dataset split",
        )


def _validate_registry_revision(
    manifest: ModelManifest,
    loaded: LoadedDataset,
) -> None:
    metadata = loaded.metadata
    revision = loaded.revision
    if (
        metadata.dataset_id != manifest.dataset_id
        or revision.dataset_id != manifest.dataset_id
        or revision.revision_id != manifest.dataset_revision_id
        or metadata.labels != MOTION_LABELS
        or metadata.calibration_id != manifest.calibration_id
        or metadata.imu_profile_id != manifest.imu_profile_id
        or metadata.feature_schema_name != FEATURE_SCHEMA_NAME
        or metadata.feature_schema_version != FEATURE_SCHEMA_VERSION
    ):
        raise ModelArtifactError(
            "model_incompatible",
            "Model identity does not match the selected unified dataset revision",
        )
    if (
        revision.recording_ids != manifest.dataset_recording_ids
        or revision.counts != manifest.dataset_counts
        or revision.data_fingerprint != manifest.dataset_fingerprint
    ):
        raise ModelArtifactError(
            "model_stale",
            "The selected dataset revision no longer matches model provenance",
        )


def _read_model_bytes(root: Path, manifest: ModelManifest) -> bytes:
    model_bytes = _read_regular_file(
        root / manifest.model_id / "model.joblib",
        "model.joblib",
    )
    if _sha256(model_bytes) != manifest.model_sha256:
        raise ModelArtifactError("model_incompatible", "Model hash does not match manifest")
    return model_bytes


def _validate_loaded_estimator(value: object) -> RandomForestClassifier:
    try:
        return validate_estimator(value)
    except ModelError as exc:
        raise ModelArtifactError("model_incompatible", str(exc)) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "model_incompatible",
            f"Could not validate model estimator: {exc}",
        ) from exc


def load_current_model(
    root: str | Path,
    catalog: DatasetCatalog,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
    dataset_id: str,
    dataset_revision_id: str,
) -> LoadedModel:
    """Validate trust, compatibility, and staleness before deserializing model bytes."""
    root_path = _model_root(root, create=False)
    manifest = _read_current_manifest(root_path, profile, imu_profile_id)
    _validate_dataset(
        manifest,
        catalog,
        dataset_id=dataset_id,
        dataset_revision_id=dataset_revision_id,
    )
    model_bytes = _read_model_bytes(root_path, manifest)
    try:
        candidate = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise ModelArtifactError(
            "model_incompatible", f"Could not load model artifact: {exc}"
        ) from exc
    return LoadedModel(model=_validate_loaded_estimator(candidate), manifest=manifest)


def inspect_current_model(
    root: str | Path,
    catalog: DatasetCatalog,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
    dataset_id: str,
    dataset_revision_id: str,
) -> ModelStatus:
    """Return model metadata and staleness without ever unpickling estimator bytes."""
    manifest: ModelManifest | None = None
    try:
        root_path = _model_root(root, create=False)
        manifest = _read_current_manifest(root_path, profile, imu_profile_id)
        _validate_dataset(
            manifest,
            catalog,
            dataset_id=dataset_id,
            dataset_revision_id=dataset_revision_id,
        )
        _read_model_bytes(root_path, manifest)
    except ModelArtifactError as exc:
        if exc.code == "model_missing":
            return ModelStatus("missing", exc.code, str(exc), None, False, None)
        if exc.code in {"model_stale", "dataset_issues"}:
            return ModelStatus(
                "stale",
                exc.code,
                str(exc),
                manifest.model_id if manifest else None,
                True,
                manifest.metrics if manifest else None,
            )
        return ModelStatus(
            "incompatible",
            "model_incompatible",
            str(exc),
            manifest.model_id if manifest else None,
            False,
            manifest.metrics if manifest else None,
        )
    return ModelStatus(
        "ready",
        "model_ready",
        "Model is ready for prediction",
        manifest.model_id,
        False,
        manifest.metrics,
    )


def _active_model_id(
    root: Path,
    profile: CalibrationProfile,
    imu_profile_id: str,
) -> str | None:
    try:
        return _read_current_manifest(root, profile, imu_profile_id).model_id
    except ModelArtifactError as exc:
        if exc.code == "model_missing":
            return None
        raise


def inspect_model(
    root: str | Path,
    model_id: str,
    dataset_root: Path,
    data_root: Path,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
    active_model_id: str | None = None,
) -> ModelCatalogEntry:
    root_path = _model_root(root, create=False)
    safe_id = _validate_model_id(model_id)
    directory = root_path / safe_id
    if directory.is_symlink() or not directory.is_dir():
        raise ModelArtifactError("model_missing", f"Unknown model: {safe_id}")
    active = safe_id == active_model_id
    display_name = safe_id
    try:
        children = {child.name for child in directory.iterdir()}
        required_children = {"manifest.json", "model.joblib"}
        if not required_children.issubset(children) or not children.issubset(
            required_children | {"display.json"}
        ):
            raise ModelArtifactError(
                "model_incompatible",
                "Model directory has unexpected or missing files",
            )
        display_name = read_model_display_name(directory)
        manifest_bytes = _read_regular_file(directory / "manifest.json", "manifest.json")
        manifest = _parse_manifest(
            manifest_bytes,
            safe_id,
            profile.calibration_id,
            imu_profile_id,
        )
        revision = load_dataset_revision(
            dataset_root,
            manifest.dataset_id,
            manifest.dataset_revision_id,
            profile,
            imu_profile_id=imu_profile_id,
        )
        _validate_registry_revision(manifest, revision)
        catalog = scan_motion_recording_ids(
            data_root,
            revision.revision.recording_ids,
            profile,
            imu_profile_id=imu_profile_id,
        )
        _validate_dataset(
            manifest,
            catalog,
            dataset_id=revision.metadata.dataset_id,
            dataset_revision_id=revision.revision.revision_id,
        )
        _read_model_bytes(root_path, manifest)
    except (OSError, ModelArtifactError, DatasetRegistryError) as exc:
        code = getattr(exc, "code", "model_incompatible")
        return ModelCatalogEntry(
            model_id=safe_id,
            display_name=display_name,
            created_at=None,
            active=active,
            status="incompatible",
            code=str(code),
            message=str(exc),
            activation_allowed=False,
            dataset_id=None,
            dataset_revision_id=None,
            dataset_counts=None,
            recording_ids=None,
            metrics=None,
        )
    return ModelCatalogEntry(
        model_id=safe_id,
        display_name=display_name,
        created_at=manifest.created_at,
        active=active,
        status="ready",
        code="model_ready",
        message="Model is ready for prediction",
        activation_allowed=True,
        dataset_id=revision.metadata.dataset_id,
        dataset_revision_id=revision.revision.revision_id,
        dataset_counts=manifest.dataset_counts,
        recording_ids=manifest.dataset_recording_ids,
        metrics=manifest.metrics,
    )


def list_models(
    root: str | Path,
    dataset_root: Path,
    data_root: Path,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
) -> ModelCatalog:
    root_path = _model_root(root, create=False)
    if not root_path.exists():
        return ModelCatalog(models=())
    try:
        active_id = _active_model_id(root_path, profile, imu_profile_id)
    except ModelArtifactError:
        active_id = None
    models: list[ModelCatalogEntry] = []
    for path in sorted(root_path.iterdir(), key=lambda item: item.name):
        if path.name == "current.json" or path.name.startswith("."):
            continue
        if path.is_symlink() or not path.is_dir():
            continue
        try:
            models.append(
                inspect_model(
                    root_path,
                    path.name,
                    dataset_root,
                    data_root,
                    profile,
                    imu_profile_id=imu_profile_id,
                    active_model_id=active_id,
                )
            )
        except ModelArtifactError:
            continue
    return ModelCatalog(
        models=tuple(
            sorted(
                models,
                key=lambda item: (item.created_at or "", item.model_id),
                reverse=True,
            )
        )
    )


def load_current_registry_model(
    root: str | Path,
    dataset_root: Path,
    data_root: Path,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
) -> LoadedModel:
    root_path = _model_root(root, create=False)
    manifest = _read_current_manifest(root_path, profile, imu_profile_id)
    try:
        revision = load_dataset_revision(
            dataset_root,
            manifest.dataset_id,
            manifest.dataset_revision_id,
            profile,
            imu_profile_id=imu_profile_id,
        )
    except DatasetRegistryError as exc:
        raise ModelArtifactError("model_stale", str(exc)) from exc
    _validate_registry_revision(manifest, revision)
    catalog = scan_motion_recording_ids(
        data_root,
        revision.revision.recording_ids,
        profile,
        imu_profile_id=imu_profile_id,
    )
    return load_current_model(
        root_path,
        catalog,
        profile,
        imu_profile_id=imu_profile_id,
        dataset_id=revision.metadata.dataset_id,
        dataset_revision_id=revision.revision.revision_id,
    )


def activate_model(
    root: str | Path,
    model_id: str,
    dataset_root: Path,
    data_root: Path,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
) -> ModelCatalogEntry:
    root_path = _model_root(root, create=False)
    entry = inspect_model(
        root_path,
        model_id,
        dataset_root,
        data_root,
        profile,
        imu_profile_id=imu_profile_id,
    )
    if not entry.activation_allowed or entry.recording_ids is None:
        raise ModelArtifactError(entry.code, entry.message)
    manifest_bytes = _read_regular_file(
        root_path / entry.model_id / "manifest.json",
        "manifest.json",
    )
    manifest = _parse_manifest(
        manifest_bytes,
        entry.model_id,
        profile.calibration_id,
        imu_profile_id,
    )
    try:
        revision = load_dataset_revision(
            dataset_root,
            manifest.dataset_id,
            manifest.dataset_revision_id,
            profile,
            imu_profile_id=imu_profile_id,
        )
    except DatasetRegistryError as exc:
        raise ModelArtifactError("model_stale", str(exc)) from exc
    _validate_registry_revision(manifest, revision)
    catalog = scan_motion_recording_ids(
        data_root,
        revision.revision.recording_ids,
        profile,
        imu_profile_id=imu_profile_id,
    )
    _validate_dataset(
        manifest,
        catalog,
        dataset_id=manifest.dataset_id,
        dataset_revision_id=manifest.dataset_revision_id,
    )
    model_bytes = _read_model_bytes(root_path, manifest)
    try:
        candidate = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise ModelArtifactError(
            "model_incompatible",
            f"Could not load model artifact: {exc}",
        ) from exc
    _validate_loaded_estimator(candidate)
    pointer = {
        "artifact_schema_version": MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_id": entry.model_id,
        "manifest_sha256": _sha256(manifest_bytes),
    }
    _atomic_replace_pointer(root_path, _json_bytes(pointer))
    return inspect_model(
        root_path,
        entry.model_id,
        dataset_root,
        data_root,
        profile,
        imu_profile_id=imu_profile_id,
        active_model_id=entry.model_id,
    )


def delete_model_artifact(
    root: str | Path,
    model_id: str,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
) -> bool:
    root_path = _model_root(root, create=False)
    safe_id = _validate_model_id(model_id)
    directory = root_path / safe_id
    if directory.is_symlink() or not directory.is_dir():
        raise ModelArtifactError("model_missing", f"Unknown model: {safe_id}")
    active_id = _active_model_id(root_path, profile, imu_profile_id)
    was_active = active_id == safe_id
    staged = root_path / f".deleting-{safe_id}-{uuid.uuid4().hex}"
    os.replace(directory, staged)
    try:
        if was_active:
            pointer = root_path / "current.json"
            if pointer.is_symlink() or not pointer.is_file():
                raise ModelArtifactError(
                    "model_incompatible",
                    "Active model pointer is unsafe",
                )
            pointer.unlink()
            _fsync_directory(root_path)
        shutil.rmtree(staged)
        _fsync_directory(root_path)
    except Exception:
        if staged.exists() and not directory.exists():
            os.replace(staged, directory)
            _fsync_directory(root_path)
        raise
    return was_active


def _validate_training_result(result: TrainingResult) -> None:
    _validate_loaded_estimator(result.model)
    all_items = (*result.split.train, *result.split.holdout)
    ids = tuple(sorted(item.recording.recording_id for item in all_items))
    if ids != result.all_recording_ids or len(set(ids)) != len(ids):
        raise ModelArtifactError("model_incompatible", "Training result recording IDs are invalid")
    calibration_ids = {item.recording.calibration_id for item in all_items}
    if calibration_ids != {result.calibration_id}:
        raise ModelArtifactError(
            "model_incompatible", "Training result calibration is inconsistent"
        )
    imu_profile_ids = {item.recording.imu_profile_id for item in all_items}
    if imu_profile_ids != {result.imu_profile_id}:
        raise ModelArtifactError(
            "model_incompatible",
            "Training result IMU profile is inconsistent",
        )
    labels = {item.recording.label for item in all_items}
    if labels != set(MOTION_LABELS):
        raise ModelArtifactError(
            "model_incompatible",
            f"Training labels must be exactly {', '.join(MOTION_LABELS)}",
        )
    for label in MOTION_LABELS:
        total = sum(item.recording.label == label for item in all_items)
        held_out = sum(item.recording.label == label for item in result.split.holdout)
        if total < MIN_RECORDINGS_PER_CLASS or held_out != HOLDOUT_PER_CLASS:
            raise ModelArtifactError(
                "model_incompatible",
                "Training result does not satisfy the recording-level split contract",
            )


def _build_manifest(
    result: TrainingResult,
    model_id: str,
    created_at: datetime,
    model_sha256: str,
    dataset_id: str,
    dataset_revision_id: str,
) -> ModelManifest:
    all_items = (*result.split.train, *result.split.holdout)
    counts = tuple(
        sum(item.recording.label == label for item in all_items) for label in MOTION_LABELS
    )
    return ModelManifest(
        model_id=model_id,
        created_at=created_at.isoformat(),
        calibration_id=result.calibration_id,
        imu_profile_id=result.imu_profile_id,
        dataset_id=dataset_id,
        dataset_revision_id=dataset_revision_id,
        dataset_fingerprint=result.dataset_fingerprint,
        dataset_recording_ids=result.all_recording_ids,
        dataset_counts=counts,  # type: ignore[arg-type]
        train_ids=tuple(sorted(result.split.train_ids)),
        holdout_ids=tuple(sorted(result.split.holdout_ids)),
        metrics=result.metrics,
        runtime=_runtime_contract(),
        model_sha256=model_sha256,
    )


def _atomic_replace_pointer(root: Path, pointer_bytes: bytes) -> None:
    _atomic_write_file(root, "current.json", pointer_bytes)


def publish_model(
    result: TrainingResult,
    root: str | Path,
    *,
    dataset_id: str,
    dataset_revision_id: str,
    model_id: str | None = None,
    created_at: datetime | None = None,
    activation_gate: ModelActivationGate | None = None,
    display_name: str | None = None,
) -> ModelManifest:
    """Publish one immutable artifact, then atomically make it current."""
    _validate_training_result(result)
    safe_dataset_id, safe_dataset_revision_id = _validate_dataset_identity(
        dataset_id,
        dataset_revision_id,
    )
    timestamp = created_at or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ModelArtifactError("model_incompatible", "created_at must include a timezone")
    chosen_id = _validate_model_id(
        model_id or f"model-{timestamp.astimezone(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:12]}"
    )
    normalized_display_name = (
        validate_model_display_name(display_name) if display_name is not None else None
    )
    root_path = _model_root(root, create=True)
    destination = root_path / chosen_id
    if destination.exists() or destination.is_symlink():
        raise ModelArtifactError("model_exists", f"Model artifact {chosen_id} already exists")

    model_buffer = io.BytesIO()
    joblib.dump(result.model, model_buffer)
    model_bytes = model_buffer.getvalue()
    manifest = _build_manifest(
        result,
        chosen_id,
        timestamp,
        _sha256(model_bytes),
        safe_dataset_id,
        safe_dataset_revision_id,
    )
    manifest_bytes = _json_bytes(_manifest_payload(manifest))

    with tempfile.TemporaryDirectory(
        prefix=f".{chosen_id}-",
        suffix=".tmp",
        dir=root_path,
        ignore_cleanup_errors=False,
    ) as staging_name:
        staged_model = Path(staging_name) / chosen_id
        staged_model.mkdir()
        (staged_model / "model.joblib").write_bytes(model_bytes)
        (staged_model / "manifest.json").write_bytes(manifest_bytes)
        if normalized_display_name is not None:
            (staged_model / "display.json").write_bytes(
                _json_bytes(_model_display_payload(chosen_id, normalized_display_name))
            )

        manifest_bytes = _read_regular_file(staged_model / "manifest.json", "staged manifest")
        staged_model_bytes = _read_regular_file(staged_model / "model.joblib", "staged model")
        if _sha256(staged_model_bytes) != manifest.model_sha256:
            raise ModelArtifactError("model_incompatible", "Staged model hash failed validation")
        parsed = _parse_manifest(
            manifest_bytes,
            chosen_id,
            result.calibration_id,
            result.imu_profile_id,
        )
        if parsed != manifest:
            raise ModelArtifactError("model_incompatible", "Staged manifest failed validation")
        try:
            staged_candidate = joblib.load(io.BytesIO(staged_model_bytes))
        except Exception as exc:
            raise ModelArtifactError(
                "model_incompatible", f"Staged model failed validation: {exc}"
            ) from exc
        _validate_loaded_estimator(staged_candidate)
        try:
            atomic_publish_directory(staged_model, destination)
        except FileExistsError as exc:
            raise ModelArtifactError(
                "model_exists", f"Model artifact {chosen_id} already exists"
            ) from exc

    gate = activation_gate or ModelActivationGate()
    pointer = {
        "artifact_schema_version": MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_id": chosen_id,
        "manifest_sha256": _sha256(manifest_bytes),
    }
    if not gate.activate(lambda: _atomic_replace_pointer(root_path, _json_bytes(pointer))):
        raise ModelArtifactError(
            "model_activation_cancelled",
            "Model was saved but not activated because the operation was cancelled",
        )
    return manifest


__all__ = [
    "MODEL_ARTIFACT_SCHEMA_VERSION",
    "MODEL_DISPLAY_NAME_MAX_LENGTH",
    "MODEL_DISPLAY_SCHEMA_VERSION",
    "MODEL_METRICS_SCHEMA_VERSION",
    "LoadedModel",
    "ModelActivationGate",
    "ModelArtifactError",
    "ModelCatalog",
    "ModelCatalogEntry",
    "ModelManifest",
    "ModelStatus",
    "activate_model",
    "delete_model_artifact",
    "inspect_current_model",
    "inspect_model",
    "list_models",
    "load_current_model",
    "load_current_registry_model",
    "publish_model",
    "read_model_display_name",
    "set_model_display_name",
    "validate_model_display_name",
]
