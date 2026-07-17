"""Recording-level Random Forest training and static-pose prediction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from asl_glove.calibration import CalibrationProfile
from asl_glove.dataset import DatasetCatalog, DatasetCatalogError, DatasetRecording
from asl_glove.features import FEATURE_NAMES, extract_window_features
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES
from asl_glove.protocol import SensorPacket

MIN_RECORDINGS_PER_CLASS = 5
HOLDOUT_PER_CLASS = 2
RANDOM_SEED = 11
PREDICTION_CONFIDENCE_THRESHOLD = 0.60


class ModelError(ValueError):
    """Raised when training or prediction cannot safely proceed."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    train: tuple[DatasetRecording, ...]
    holdout: tuple[DatasetRecording, ...]

    @property
    def train_ids(self) -> tuple[str, ...]:
        return tuple(item.recording.recording_id for item in self.train)

    @property
    def holdout_ids(self) -> tuple[str, ...]:
        return tuple(item.recording.recording_id for item in self.holdout)


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    labels: tuple[str, str, str]
    accuracy: float
    macro_f1: float
    per_class: tuple[ClassMetrics, ClassMetrics, ClassMetrics]
    confusion_matrix: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
    ]


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: RandomForestClassifier
    split: DatasetSplit
    metrics: EvaluationMetrics
    all_recording_ids: tuple[str, ...]
    dataset_fingerprint: str
    calibration_id: str


@dataclass(frozen=True, slots=True)
class PredictionResult:
    label: str
    best_label: str
    confidence: float
    probabilities: tuple[tuple[str, float], tuple[str, float], tuple[str, float]]

    @property
    def probability_map(self) -> dict[str, float]:
        return dict(self.probabilities)


def _rank(item: DatasetRecording) -> tuple[str, str]:
    recording = item.recording
    payload = f"{RANDOM_SEED}:{recording.label}:{recording.recording_id}".encode()
    return hashlib.sha256(payload).hexdigest(), recording.recording_id


def split_dataset(catalog: DatasetCatalog) -> DatasetSplit:
    """Choose an order-independent, recording-level holdout for each class."""
    try:
        catalog.require_clean()
    except DatasetCatalogError as exc:
        raise ModelError("dataset_issues", str(exc)) from exc

    labels = {item.recording.label for item in catalog.recordings}
    if not labels.issubset(ALLOWED_LABELS):
        raise ModelError("dataset_issues", "Training labels must be exactly A, B, or C")

    counts = catalog.counts
    missing = [
        f"{label} has {counts[label]}"
        for label in ALLOWED_LABELS
        if counts[label] < MIN_RECORDINGS_PER_CLASS
    ]
    if missing:
        details = ", ".join(missing)
        raise ModelError(
            "insufficient_recordings",
            f"Need at least {MIN_RECORDINGS_PER_CLASS} recordings per class; {details}",
        )

    train: list[DatasetRecording] = []
    holdout: list[DatasetRecording] = []
    for label in ALLOWED_LABELS:
        ranked = sorted(
            (item for item in catalog.recordings if item.recording.label == label),
            key=_rank,
        )
        holdout.extend(ranked[:HOLDOUT_PER_CLASS])
        train.extend(ranked[HOLDOUT_PER_CLASS:])

    def by_id(item: DatasetRecording) -> str:
        return item.recording.recording_id

    return DatasetSplit(
        train=tuple(sorted(train, key=by_id)),
        holdout=tuple(sorted(holdout, key=by_id)),
    )


def _matrix(
    recordings: tuple[DatasetRecording, ...],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray([item.features.values for item in recordings], dtype=np.float64)
    labels = np.asarray([item.recording.label for item in recordings])
    return values, labels


def _new_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        n_jobs=1,
        class_weight="balanced",
    )


def _evaluate(expected: np.ndarray, predicted: np.ndarray) -> EvaluationMetrics:
    precision, recall, f1_values, support = precision_recall_fscore_support(
        expected,
        predicted,
        labels=ALLOWED_LABELS,
        zero_division=0,
    )
    per_class = tuple(
        ClassMetrics(
            label=label,
            precision=float(precision[index]),
            recall=float(recall[index]),
            f1=float(f1_values[index]),
            support=int(support[index]),
        )
        for index, label in enumerate(ALLOWED_LABELS)
    )
    raw_matrix = confusion_matrix(expected, predicted, labels=ALLOWED_LABELS)
    fixed_matrix = tuple(tuple(int(value) for value in row) for row in raw_matrix.tolist())
    return EvaluationMetrics(
        labels=ALLOWED_LABELS,
        accuracy=float(accuracy_score(expected, predicted)),
        macro_f1=float(
            f1_score(expected, predicted, labels=ALLOWED_LABELS, average="macro", zero_division=0)
        ),
        per_class=per_class,  # type: ignore[arg-type]
        confusion_matrix=fixed_matrix,  # type: ignore[arg-type]
    )


def train_model(catalog: DatasetCatalog) -> TrainingResult:
    """Evaluate one forest, then fit a fresh runtime forest on every recording."""
    split = split_dataset(catalog)
    train_values, train_labels = _matrix(split.train)
    holdout_values, holdout_labels = _matrix(split.holdout)

    evaluation_model = _new_forest()
    evaluation_model.fit(train_values, train_labels)
    metrics = _evaluate(holdout_labels, evaluation_model.predict(holdout_values))

    all_recordings = tuple(sorted(catalog.recordings, key=lambda item: item.recording.recording_id))
    all_values, all_labels = _matrix(all_recordings)
    final_model = _new_forest()
    final_model.fit(all_values, all_labels)

    calibration_ids = {item.recording.calibration_id for item in all_recordings}
    if len(calibration_ids) != 1:
        raise ModelError(
            "dataset_issues",
            "Training recordings must use one shared calibration profile",
        )

    return TrainingResult(
        model=final_model,
        split=split,
        metrics=metrics,
        all_recording_ids=tuple(item.recording.recording_id for item in all_recordings),
        dataset_fingerprint=catalog.fingerprint,
        calibration_id=next(iter(calibration_ids)),
    )


def validate_estimator(estimator: object) -> RandomForestClassifier:
    """Validate deserialized estimator internals before any prediction call."""
    if type(estimator) is not RandomForestClassifier:
        raise ModelError("model_incompatible", "Model must be a RandomForestClassifier")

    model = estimator
    raw_classes = getattr(model, "classes_", None)
    classes_array = np.asarray(raw_classes)
    if classes_array.shape != (len(ALLOWED_LABELS),):
        raise ModelError("model_incompatible", "Model classes must be exactly A, B, C")
    classes = tuple(str(value) for value in classes_array.tolist())
    if classes != ALLOWED_LABELS:
        raise ModelError("model_incompatible", "Model classes must be exactly A, B, C")
    if getattr(model, "n_features_in_", None) != len(FEATURE_NAMES):
        raise ModelError(
            "model_incompatible",
            f"Model must accept exactly {len(FEATURE_NAMES)} features",
        )
    return model


def _probabilities(model: RandomForestClassifier, values: np.ndarray) -> np.ndarray:
    try:
        probabilities = np.asarray(model.predict_proba(values), dtype=np.float64)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ModelError("invalid_probabilities", "Model returned invalid probabilities") from exc

    if probabilities.shape != (1, len(ALLOWED_LABELS)):
        raise ModelError("invalid_probabilities", "Model returned the wrong probability shape")
    row = probabilities[0]
    if (
        not np.all(np.isfinite(row))
        or np.any(row < 0.0)
        or np.any(row > 1.0)
        or not np.isclose(float(np.sum(row)), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise ModelError("invalid_probabilities", "Model returned invalid probability values")
    return row


def predict_window(
    estimator: object,
    packets: tuple[SensorPacket, ...],
    profile: CalibrationProfile,
) -> PredictionResult:
    """Classify one exact three-second static-pose window."""
    if len(packets) != REQUIRED_SAMPLES:
        raise ModelError(
            "invalid_window",
            f"Prediction requires exactly {REQUIRED_SAMPLES} sensor samples",
        )
    model = validate_estimator(estimator)
    features = extract_window_features(packets, profile)
    values = np.asarray([features], dtype=np.float64)
    probabilities = _probabilities(model, values)
    classes = tuple(str(value) for value in np.asarray(model.classes_).tolist())
    best_index = int(np.argmax(probabilities))
    best_label = classes[best_index]
    confidence = float(probabilities[best_index])
    label = best_label if confidence >= PREDICTION_CONFIDENCE_THRESHOLD else "UNCERTAIN"
    pairs = tuple(
        (class_label, float(probabilities[index])) for index, class_label in enumerate(classes)
    )
    return PredictionResult(
        label=label,
        best_label=best_label,
        confidence=confidence,
        probabilities=pairs,  # type: ignore[arg-type]
    )


__all__ = [
    "ALLOWED_LABELS",
    "HOLDOUT_PER_CLASS",
    "MIN_RECORDINGS_PER_CLASS",
    "PREDICTION_CONFIDENCE_THRESHOLD",
    "RANDOM_SEED",
    "DatasetSplit",
    "EvaluationMetrics",
    "ModelError",
    "PredictionResult",
    "TrainingResult",
    "predict_window",
    "split_dataset",
    "train_model",
    "validate_estimator",
]
