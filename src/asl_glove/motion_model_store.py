"""Hash-bound immutable storage for the separate wrist-motion model."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from asl_glove.filesystem import atomic_publish_directory
from asl_glove.motion import MOTION_LABELS
from asl_glove.motion_dataset import MotionDatasetCatalog
from asl_glove.motion_features import (
    MOTION_FEATURE_NAMES,
    MOTION_FEATURE_SCHEMA_VERSION,
)
from asl_glove.motion_modeling import (
    HOLDOUT_PER_CLASS,
    MIN_RECORDINGS_PER_CLASS,
    PREDICTION_CONFIDENCE_THRESHOLD,
    MotionClassMetrics,
    MotionEvaluationMetrics,
    MotionModelError,
    MotionTrainingResult,
    split_motion_dataset,
    validate_motion_estimator,
)
from asl_glove.recordings import RECORDING_ID_PATTERN

MOTION_MODEL_ARTIFACT_SCHEMA_VERSION = 1
MOTION_MODEL_TYPE = "sklearn.ensemble.RandomForestClassifier"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class MotionModelStoreError(ValueError):
    """Raised when a motion model artifact is unsafe or incompatible."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class MotionRuntimeContract:
    python: str
    numpy: str
    scikit_learn: str
    joblib: str


@dataclass(frozen=True, slots=True)
class MotionModelManifest:
    model_id: str
    created_at: str
    dataset_fingerprint: str
    dataset_recording_ids: tuple[str, ...]
    dataset_counts: tuple[int, int, int]
    train_ids: tuple[str, ...]
    holdout_ids: tuple[str, ...]
    metrics: MotionEvaluationMetrics
    runtime: MotionRuntimeContract
    model_sha256: str

    @property
    def count_map(self) -> dict[str, int]:
        return dict(zip(MOTION_LABELS, self.dataset_counts, strict=True))


@dataclass(frozen=True, slots=True)
class LoadedMotionModel:
    model: RandomForestClassifier
    manifest: MotionModelManifest


def _runtime_contract() -> MotionRuntimeContract:
    return MotionRuntimeContract(
        python=f"{sys.version_info.major}.{sys.version_info.minor}",
        numpy=np.__version__,
        scikit_learn=sklearn.__version__,
        joblib=joblib.__version__,
    )


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def _model_id(value: object) -> str:
    if not isinstance(value, str) or RECORDING_ID_PATTERN.fullmatch(value) is None:
        raise MotionModelStoreError(
            "invalid_model_id",
            "model_id must use 1-64 letters, numbers, underscores, or hyphens",
        )
    return value


def _metrics_payload(metrics: MotionEvaluationMetrics) -> dict[str, object]:
    return {
        "labels": list(metrics.labels),
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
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


def _manifest_payload(manifest: MotionModelManifest) -> dict[str, object]:
    return {
        "artifact_schema_version": MOTION_MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_id": manifest.model_id,
        "created_at": manifest.created_at,
        "model_type": MOTION_MODEL_TYPE,
        "labels": list(MOTION_LABELS),
        "feature_schema_version": MOTION_FEATURE_SCHEMA_VERSION,
        "feature_names": list(MOTION_FEATURE_NAMES),
        "prediction_confidence_threshold": PREDICTION_CONFIDENCE_THRESHOLD,
        "dataset": {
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


def _build_manifest(
    result: MotionTrainingResult,
    model_id: str,
    created_at: datetime,
    model_sha256: str,
) -> MotionModelManifest:
    all_items = (*result.split.train, *result.split.holdout)
    counts = tuple(
        sum(item.recording.label == label for item in all_items) for label in MOTION_LABELS
    )
    return MotionModelManifest(
        model_id=model_id,
        created_at=created_at.isoformat(),
        dataset_fingerprint=result.dataset_fingerprint,
        dataset_recording_ids=result.all_recording_ids,
        dataset_counts=counts,  # type: ignore[arg-type]
        train_ids=tuple(sorted(result.split.train_ids)),
        holdout_ids=tuple(sorted(result.split.holdout_ids)),
        metrics=result.metrics,
        runtime=_runtime_contract(),
        model_sha256=model_sha256,
    )


def _validate_training_result(result: MotionTrainingResult) -> None:
    try:
        validate_motion_estimator(result.model)
    except MotionModelError as exc:
        raise MotionModelStoreError("model_incompatible", str(exc)) from exc
    if not _valid_sha256(result.dataset_fingerprint):
        raise MotionModelStoreError(
            "model_incompatible",
            "Training result dataset fingerprint is invalid",
        )
    combined = (*result.split.train, *result.split.holdout)
    recording_ids = tuple(sorted(item.recording.recording_id for item in combined))
    if (
        result.all_recording_ids != recording_ids
        or len(set(recording_ids)) != len(recording_ids)
        or set(result.split.train_ids).intersection(result.split.holdout_ids)
    ):
        raise MotionModelStoreError(
            "model_incompatible",
            "Training result recording split is inconsistent",
        )
    for label in MOTION_LABELS:
        total = sum(item.recording.label == label for item in combined)
        held_out = sum(item.recording.label == label for item in result.split.holdout)
        if total < MIN_RECORDINGS_PER_CLASS or held_out != HOLDOUT_PER_CLASS:
            raise MotionModelStoreError(
                "model_incompatible",
                "Training result does not satisfy the motion split contract",
            )


def _atomic_pointer(root: Path, value: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".current.json-",
        suffix=".tmp",
        dir=root,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, root / "current.json")
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def publish_motion_model(
    result: MotionTrainingResult,
    root: str | Path,
    *,
    model_id: str | None = None,
    created_at: datetime | None = None,
) -> MotionModelManifest:
    """Publish an immutable artifact, then atomically make it current."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    _validate_training_result(result)
    timestamp = created_at or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise MotionModelStoreError(
            "model_incompatible",
            "created_at must include a timezone",
        )
    chosen_id = _model_id(
        model_id
        or f"motion-model-{timestamp.astimezone(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:12]}"
    )
    destination = root_path / chosen_id
    if destination.exists() or destination.is_symlink():
        raise MotionModelStoreError(
            "model_exists",
            f"Motion model artifact {chosen_id} already exists",
        )

    model_buffer = io.BytesIO()
    joblib.dump(result.model, model_buffer)
    model_bytes = model_buffer.getvalue()
    manifest = _build_manifest(result, chosen_id, timestamp, _sha256(model_bytes))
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
        try:
            atomic_publish_directory(staged_model, destination)
        except FileExistsError as exc:
            raise MotionModelStoreError(
                "model_exists",
                f"Motion model artifact {chosen_id} already exists",
            ) from exc

    pointer = {
        "artifact_schema_version": MOTION_MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_id": chosen_id,
        "manifest_sha256": _sha256(manifest_bytes),
    }
    _atomic_pointer(root_path, _json_bytes(pointer))
    return manifest


def _json_object(value: bytes, description: str) -> dict[str, object]:
    try:
        payload = json.loads(value.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise MotionModelStoreError(
            "model_incompatible",
            f"{description} must be a valid UTF-8 JSON object",
        ) from exc
    if not isinstance(payload, dict):
        raise MotionModelStoreError(
            "model_incompatible",
            f"{description} must be a JSON object",
        )
    return payload


def _exact_keys(
    payload: dict[str, object],
    expected: set[str],
    description: str,
) -> None:
    if set(payload) != expected:
        raise MotionModelStoreError(
            "model_incompatible",
            f"{description} fields do not match the motion artifact schema",
        )


def _text_tuple(value: object, description: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise MotionModelStoreError(
            "model_incompatible",
            f"{description} must be a text list",
        )
    return tuple(value)


def _number(value: object, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MotionModelStoreError(
            "model_incompatible",
            f"{description} must be numeric",
        )
    result = float(value)
    if not np.isfinite(result) or not 0 <= result <= 1:
        raise MotionModelStoreError(
            "model_incompatible",
            f"{description} must be from 0 to 1",
        )
    return result


def _parse_metrics(value: object) -> MotionEvaluationMetrics:
    if not isinstance(value, dict):
        raise MotionModelStoreError("model_incompatible", "metrics must be an object")
    _exact_keys(
        value,
        {"accuracy", "confusion_matrix", "labels", "macro_f1", "per_class"},
        "metrics",
    )
    if _text_tuple(value["labels"], "metric labels") != MOTION_LABELS:
        raise MotionModelStoreError(
            "model_incompatible",
            "Metric labels do not match motion labels",
        )
    raw_classes = value["per_class"]
    if not isinstance(raw_classes, list) or len(raw_classes) != len(MOTION_LABELS):
        raise MotionModelStoreError(
            "model_incompatible",
            "Metrics require one entry per motion class",
        )
    classes: list[MotionClassMetrics] = []
    for label, raw in zip(MOTION_LABELS, raw_classes, strict=True):
        if not isinstance(raw, dict):
            raise MotionModelStoreError(
                "model_incompatible",
                "Class metrics must be objects",
            )
        _exact_keys(raw, {"f1", "label", "precision", "recall", "support"}, "class metrics")
        support = raw["support"]
        if (
            raw["label"] != label
            or isinstance(support, bool)
            or not isinstance(support, int)
            or support < 0
        ):
            raise MotionModelStoreError(
                "model_incompatible",
                "Class metrics are invalid",
            )
        classes.append(
            MotionClassMetrics(
                label=label,
                precision=_number(raw["precision"], "precision"),
                recall=_number(raw["recall"], "recall"),
                f1=_number(raw["f1"], "f1"),
                support=support,
            )
        )
    raw_matrix = value["confusion_matrix"]
    if (
        not isinstance(raw_matrix, list)
        or len(raw_matrix) != len(MOTION_LABELS)
        or any(not isinstance(row, list) or len(row) != len(MOTION_LABELS) for row in raw_matrix)
    ):
        raise MotionModelStoreError(
            "model_incompatible",
            "Confusion matrix has the wrong shape",
        )
    matrix: list[tuple[int, int, int]] = []
    for row in raw_matrix:
        if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in row):
            raise MotionModelStoreError(
                "model_incompatible",
                "Confusion matrix values must be non-negative integers",
            )
        matrix.append(tuple(row))  # type: ignore[arg-type]
    return MotionEvaluationMetrics(
        labels=MOTION_LABELS,
        accuracy=_number(value["accuracy"], "accuracy"),
        macro_f1=_number(value["macro_f1"], "macro_f1"),
        per_class=tuple(classes),  # type: ignore[arg-type]
        confusion_matrix=tuple(matrix),  # type: ignore[arg-type]
    )


def _parse_manifest(value: bytes, expected_model_id: str) -> MotionModelManifest:
    payload = _json_object(value, "manifest.json")
    _exact_keys(
        payload,
        {
            "artifact_schema_version",
            "created_at",
            "dataset",
            "feature_names",
            "feature_schema_version",
            "labels",
            "metrics",
            "model_id",
            "model_sha256",
            "model_type",
            "prediction_confidence_threshold",
            "runtime",
            "split",
        },
        "Manifest",
    )
    if payload["artifact_schema_version"] != MOTION_MODEL_ARTIFACT_SCHEMA_VERSION:
        raise MotionModelStoreError(
            "model_incompatible",
            "Unsupported motion model artifact schema",
        )
    if payload["model_id"] != expected_model_id:
        raise MotionModelStoreError(
            "model_incompatible",
            "Manifest model_id does not match current pointer",
        )
    if payload["model_type"] != MOTION_MODEL_TYPE:
        raise MotionModelStoreError("model_incompatible", "Unsupported motion model type")
    if _text_tuple(payload["labels"], "labels") != MOTION_LABELS:
        raise MotionModelStoreError(
            "model_incompatible",
            "Motion model labels do not match runtime",
        )
    if (
        payload["feature_schema_version"] != MOTION_FEATURE_SCHEMA_VERSION
        or _text_tuple(payload["feature_names"], "feature_names") != MOTION_FEATURE_NAMES
    ):
        raise MotionModelStoreError(
            "model_incompatible",
            "Motion feature order does not match runtime",
        )
    if payload["prediction_confidence_threshold"] != PREDICTION_CONFIDENCE_THRESHOLD:
        raise MotionModelStoreError(
            "model_incompatible",
            "Motion prediction threshold does not match runtime",
        )
    if not _valid_sha256(payload["model_sha256"]):
        raise MotionModelStoreError("model_incompatible", "model_sha256 is invalid")

    created_at = payload["created_at"]
    if not isinstance(created_at, str):
        raise MotionModelStoreError("model_incompatible", "created_at must be a timestamp")
    try:
        timestamp = datetime.fromisoformat(created_at)
    except ValueError as exc:
        raise MotionModelStoreError(
            "model_incompatible",
            "created_at must be a timestamp",
        ) from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise MotionModelStoreError(
            "model_incompatible",
            "created_at must include a timezone",
        )

    dataset = payload["dataset"]
    if not isinstance(dataset, dict):
        raise MotionModelStoreError("model_incompatible", "dataset must be an object")
    _exact_keys(dataset, {"counts", "fingerprint", "recording_ids"}, "dataset")
    fingerprint = dataset["fingerprint"]
    if not _valid_sha256(fingerprint):
        raise MotionModelStoreError(
            "model_incompatible",
            "Dataset fingerprint is invalid",
        )
    recording_ids = _text_tuple(dataset["recording_ids"], "recording_ids")
    if (
        tuple(sorted(recording_ids)) != recording_ids
        or len(set(recording_ids)) != len(recording_ids)
        or any(RECORDING_ID_PATTERN.fullmatch(item) is None for item in recording_ids)
    ):
        raise MotionModelStoreError(
            "model_incompatible",
            "Dataset recording IDs are invalid",
        )
    counts = dataset["counts"]
    if not isinstance(counts, dict) or set(counts) != set(MOTION_LABELS):
        raise MotionModelStoreError(
            "model_incompatible",
            "Dataset counts do not match motion labels",
        )
    count_values: list[int] = []
    for label in MOTION_LABELS:
        count = counts[label]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise MotionModelStoreError(
                "model_incompatible",
                "Dataset counts must be non-negative integers",
            )
        count_values.append(count)
    if sum(count_values) != len(recording_ids):
        raise MotionModelStoreError(
            "model_incompatible",
            "Dataset counts do not match recording IDs",
        )

    split = payload["split"]
    if not isinstance(split, dict):
        raise MotionModelStoreError("model_incompatible", "split must be an object")
    _exact_keys(split, {"holdout_ids", "train_ids"}, "split")
    train_ids = _text_tuple(split["train_ids"], "train_ids")
    holdout_ids = _text_tuple(split["holdout_ids"], "holdout_ids")
    if (
        tuple(sorted(train_ids)) != train_ids
        or tuple(sorted(holdout_ids)) != holdout_ids
        or set(train_ids).intersection(holdout_ids)
        or tuple(sorted((*train_ids, *holdout_ids))) != recording_ids
        or len(holdout_ids) != HOLDOUT_PER_CLASS * len(MOTION_LABELS)
    ):
        raise MotionModelStoreError(
            "model_incompatible",
            "Stored motion split is invalid",
        )

    runtime = payload["runtime"]
    if not isinstance(runtime, dict):
        raise MotionModelStoreError("model_incompatible", "runtime must be an object")
    _exact_keys(runtime, {"joblib", "numpy", "python", "scikit_learn"}, "runtime")
    if any(not isinstance(runtime[name], str) for name in runtime):
        raise MotionModelStoreError(
            "model_incompatible",
            "Runtime versions must be text",
        )
    parsed_runtime = MotionRuntimeContract(
        python=runtime["python"],
        numpy=runtime["numpy"],
        scikit_learn=runtime["scikit_learn"],
        joblib=runtime["joblib"],
    )
    if parsed_runtime != _runtime_contract():
        raise MotionModelStoreError(
            "model_incompatible",
            "Artifact runtime versions do not match",
        )
    return MotionModelManifest(
        model_id=expected_model_id,
        created_at=created_at,
        dataset_fingerprint=fingerprint,
        dataset_recording_ids=recording_ids,
        dataset_counts=tuple(count_values),  # type: ignore[arg-type]
        train_ids=train_ids,
        holdout_ids=holdout_ids,
        metrics=_parse_metrics(payload["metrics"]),
        runtime=parsed_runtime,
        model_sha256=payload["model_sha256"],
    )


def _read_current_manifest(root: Path) -> MotionModelManifest:
    try:
        pointer_bytes = (root / "current.json").read_bytes()
    except OSError as exc:
        raise MotionModelStoreError(
            "model_missing",
            "No wrist-motion model is active",
        ) from exc
    pointer = _json_object(pointer_bytes, "current.json")
    _exact_keys(
        pointer,
        {"artifact_schema_version", "manifest_sha256", "model_id"},
        "current.json",
    )
    if pointer["artifact_schema_version"] != MOTION_MODEL_ARTIFACT_SCHEMA_VERSION:
        raise MotionModelStoreError(
            "model_incompatible",
            "Unsupported current motion pointer schema",
        )
    try:
        model_id = _model_id(pointer["model_id"])
    except MotionModelStoreError as exc:
        raise MotionModelStoreError(
            "model_incompatible",
            "current.json contains an invalid model_id",
        ) from exc
    expected_hash = pointer["manifest_sha256"]
    if not _valid_sha256(expected_hash):
        raise MotionModelStoreError(
            "model_incompatible",
            "Manifest hash in current.json is invalid",
        )
    try:
        manifest_bytes = (root / model_id / "manifest.json").read_bytes()
    except OSError as exc:
        raise MotionModelStoreError(
            "model_incompatible",
            "Could not read active motion manifest",
        ) from exc
    if _sha256(manifest_bytes) != expected_hash:
        raise MotionModelStoreError(
            "model_incompatible",
            "Motion manifest hash does not match current.json",
        )
    return _parse_manifest(manifest_bytes, model_id)


def _validate_dataset(
    manifest: MotionModelManifest,
    catalog: MotionDatasetCatalog,
) -> None:
    if catalog.issues:
        raise MotionModelStoreError(
            "dataset_issues",
            "Motion dataset contains invalid recordings",
        )
    recording_ids = tuple(sorted(item.recording.recording_id for item in catalog.recordings))
    if (
        catalog.fingerprint != manifest.dataset_fingerprint
        or recording_ids != manifest.dataset_recording_ids
        or catalog.counts != manifest.count_map
    ):
        raise MotionModelStoreError(
            "model_stale",
            "Motion dataset changed after this model was trained",
        )
    try:
        split = split_motion_dataset(catalog)
    except MotionModelError as exc:
        raise MotionModelStoreError(exc.code, str(exc)) from exc
    if split.train_ids != manifest.train_ids or split.holdout_ids != manifest.holdout_ids:
        raise MotionModelStoreError(
            "model_incompatible",
            "Stored motion split does not match deterministic split",
        )


def load_current_motion_model(
    root: str | Path,
    catalog: MotionDatasetCatalog,
) -> LoadedMotionModel:
    """Validate hashes, contract, and dataset before unpickling a motion model."""
    root_path = Path(root)
    manifest = _read_current_manifest(root_path)
    _validate_dataset(manifest, catalog)
    try:
        model_bytes = (root_path / manifest.model_id / "model.joblib").read_bytes()
    except OSError as exc:
        raise MotionModelStoreError(
            "model_incompatible",
            "Could not read active motion model",
        ) from exc
    if _sha256(model_bytes) != manifest.model_sha256:
        raise MotionModelStoreError(
            "model_incompatible",
            "Motion model hash does not match manifest",
        )
    try:
        candidate = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise MotionModelStoreError(
            "model_incompatible",
            f"Could not load motion model artifact: {exc}",
        ) from exc
    try:
        model = validate_motion_estimator(candidate)
    except MotionModelError as exc:
        raise MotionModelStoreError("model_incompatible", str(exc)) from exc
    return LoadedMotionModel(model=model, manifest=manifest)


__all__ = [
    "MOTION_MODEL_ARTIFACT_SCHEMA_VERSION",
    "LoadedMotionModel",
    "MotionModelManifest",
    "MotionModelStoreError",
    "load_current_motion_model",
    "publish_motion_model",
]
