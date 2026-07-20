"""Recording-level Random Forest training and wrist-motion prediction."""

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
from asl_glove.motion import MOTION_FEATURE_COUNT, MOTION_LABELS
from asl_glove.motion_dataset import (
    MotionDatasetCatalog,
    MotionDatasetError,
    MotionDatasetRecording,
)
from asl_glove.motion_features import MotionFeatureError, extract_motion_window_features
from asl_glove.protocol import SensorPacket

MIN_RECORDINGS_PER_CLASS = 5
HOLDOUT_PER_CLASS = 2
RANDOM_SEED = 11
PREDICTION_CONFIDENCE_THRESHOLD = 0.60


class MotionModelError(ValueError):
    """Raised when motion training or prediction cannot safely proceed."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class MotionDatasetSplit:
    train: tuple[MotionDatasetRecording, ...]
    holdout: tuple[MotionDatasetRecording, ...]

    @property
    def train_ids(self) -> tuple[str, ...]:
        return tuple(item.recording.recording_id for item in self.train)

    @property
    def holdout_ids(self) -> tuple[str, ...]:
        return tuple(item.recording.recording_id for item in self.holdout)


@dataclass(frozen=True, slots=True)
class MotionClassMetrics:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class MotionEvaluationMetrics:
    labels: tuple[str, ...]
    accuracy: float
    macro_f1: float
    per_class: tuple[MotionClassMetrics, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class MotionTrainingResult:
    model: RandomForestClassifier
    split: MotionDatasetSplit
    metrics: MotionEvaluationMetrics
    all_recording_ids: tuple[str, ...]
    dataset_fingerprint: str
    calibration_id: str
    imu_profile_id: str


@dataclass(frozen=True, slots=True)
class MotionPredictionResult:
    label: str
    best_label: str
    confidence: float
    probabilities: tuple[tuple[str, float], ...]

    @property
    def probability_map(self) -> dict[str, float]:
        return dict(self.probabilities)


def _rank(item: MotionDatasetRecording) -> tuple[str, str]:
    recording = item.recording
    payload = f"{RANDOM_SEED}:{recording.label}:{recording.recording_id}".encode()
    return hashlib.sha256(payload).hexdigest(), recording.recording_id


def split_motion_dataset(catalog: MotionDatasetCatalog) -> MotionDatasetSplit:
    """Select two whole recordings per class with a deterministic ID hash."""
    try:
        catalog.require_clean()
    except MotionDatasetError as exc:
        raise MotionModelError("dataset_issues", str(exc)) from exc

    if any(
        item.recording.calibration_id != catalog.calibration_id
        or item.features.calibration_id != catalog.calibration_id
        or item.recording.imu_profile_id != catalog.imu_profile_id
        or item.features.imu_profile_id != catalog.imu_profile_id
        for item in catalog.recordings
    ):
        raise MotionModelError(
            "dataset_issues",
            "Motion dataset recordings and features must match the catalog profiles",
        )

    labels = {item.recording.label for item in catalog.recordings}
    if not labels.issubset(MOTION_LABELS):
        raise MotionModelError(
            "dataset_issues",
            f"Motion labels must be exactly {', '.join(MOTION_LABELS)}",
        )
    counts = catalog.counts
    missing = [
        f"{label} has {counts[label]}"
        for label in MOTION_LABELS
        if counts[label] < MIN_RECORDINGS_PER_CLASS
    ]
    if missing:
        raise MotionModelError(
            "insufficient_recordings",
            f"Need at least {MIN_RECORDINGS_PER_CLASS} recordings per class; " + ", ".join(missing),
        )

    train: list[MotionDatasetRecording] = []
    holdout: list[MotionDatasetRecording] = []
    for label in MOTION_LABELS:
        ranked = sorted(
            (item for item in catalog.recordings if item.recording.label == label),
            key=_rank,
        )
        holdout.extend(ranked[:HOLDOUT_PER_CLASS])
        train.extend(ranked[HOLDOUT_PER_CLASS:])

    def by_id(item: MotionDatasetRecording) -> str:
        return item.recording.recording_id

    return MotionDatasetSplit(
        train=tuple(sorted(train, key=by_id)),
        holdout=tuple(sorted(holdout, key=by_id)),
    )


def _matrix(
    recordings: tuple[MotionDatasetRecording, ...],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray([item.features.values for item in recordings], dtype=np.float64)
    labels = np.asarray([item.recording.label for item in recordings])
    if values.shape != (len(recordings), MOTION_FEATURE_COUNT):
        raise MotionModelError(
            "dataset_issues",
            f"Each motion recording must contain exactly {MOTION_FEATURE_COUNT} features",
        )
    return values, labels


def _new_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        n_jobs=1,
        class_weight="balanced",
    )


def _evaluate(expected: np.ndarray, predicted: np.ndarray) -> MotionEvaluationMetrics:
    precision, recall, f1_values, support = precision_recall_fscore_support(
        expected,
        predicted,
        labels=MOTION_LABELS,
        zero_division=0,
    )
    per_class = tuple(
        MotionClassMetrics(
            label=label,
            precision=float(precision[index]),
            recall=float(recall[index]),
            f1=float(f1_values[index]),
            support=int(support[index]),
        )
        for index, label in enumerate(MOTION_LABELS)
    )
    raw_matrix = confusion_matrix(expected, predicted, labels=MOTION_LABELS)
    matrix = tuple(tuple(int(value) for value in row) for row in raw_matrix.tolist())
    return MotionEvaluationMetrics(
        labels=MOTION_LABELS,
        accuracy=float(accuracy_score(expected, predicted)),
        macro_f1=float(
            f1_score(
                expected,
                predicted,
                labels=MOTION_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        per_class=per_class,  # type: ignore[arg-type]
        confusion_matrix=matrix,  # type: ignore[arg-type]
    )


def train_motion_model(catalog: MotionDatasetCatalog) -> MotionTrainingResult:
    """Evaluate one forest, then fit a fresh runtime forest on all recordings."""
    split = split_motion_dataset(catalog)
    train_values, train_labels = _matrix(split.train)
    holdout_values, holdout_labels = _matrix(split.holdout)

    evaluation_model = _new_forest()
    evaluation_model.fit(train_values, train_labels)
    metrics = _evaluate(holdout_labels, evaluation_model.predict(holdout_values))

    all_recordings = tuple(sorted(catalog.recordings, key=lambda item: item.recording.recording_id))
    all_values, all_labels = _matrix(all_recordings)
    final_model = _new_forest()
    final_model.fit(all_values, all_labels)
    return MotionTrainingResult(
        model=final_model,
        split=split,
        metrics=metrics,
        all_recording_ids=tuple(item.recording.recording_id for item in all_recordings),
        dataset_fingerprint=catalog.fingerprint,
        calibration_id=catalog.calibration_id,
        imu_profile_id=catalog.imu_profile_id,
    )


def validate_motion_estimator(estimator: object) -> RandomForestClassifier:
    """Validate deserialized estimator shape and label order."""
    if type(estimator) is not RandomForestClassifier:
        raise MotionModelError(
            "model_incompatible",
            "Motion model must be a RandomForestClassifier",
        )
    model = estimator
    classes_array = np.asarray(getattr(model, "classes_", None))
    classes = tuple(str(value) for value in classes_array.tolist())
    if classes_array.shape != (len(MOTION_LABELS),) or classes != MOTION_LABELS:
        raise MotionModelError(
            "model_incompatible",
            f"Motion model classes must be exactly {', '.join(MOTION_LABELS)}",
        )
    if getattr(model, "n_features_in_", None) != MOTION_FEATURE_COUNT:
        raise MotionModelError(
            "model_incompatible",
            f"Motion model must accept exactly {MOTION_FEATURE_COUNT} features",
        )
    return model


def _probabilities(
    model: RandomForestClassifier,
    values: np.ndarray,
) -> np.ndarray:
    try:
        probabilities = np.asarray(model.predict_proba(values), dtype=np.float64)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise MotionModelError(
            "invalid_probabilities",
            "Motion model returned invalid probabilities",
        ) from exc
    if probabilities.shape != (1, len(MOTION_LABELS)):
        raise MotionModelError(
            "invalid_probabilities",
            "Motion model returned the wrong probability shape",
        )
    row = probabilities[0]
    if (
        not np.all(np.isfinite(row))
        or np.any(row < 0)
        or np.any(row > 1)
        or not np.isclose(float(np.sum(row)), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise MotionModelError(
            "invalid_probabilities",
            "Motion model returned invalid probability values",
        )
    return row


def predict_motion_window(
    estimator: object,
    packets: tuple[SensorPacket, ...],
    profile: CalibrationProfile,
) -> MotionPredictionResult:
    """Classify one exact reset-bound 30-sample wrist-motion window."""
    model = validate_motion_estimator(estimator)
    try:
        features = extract_motion_window_features(packets, profile)
    except MotionFeatureError as exc:
        raise MotionModelError("invalid_window", str(exc)) from exc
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
    return MotionPredictionResult(
        label=label,
        best_label=best_label,
        confidence=confidence,
        probabilities=pairs,
    )


__all__ = [
    "HOLDOUT_PER_CLASS",
    "MIN_RECORDINGS_PER_CLASS",
    "PREDICTION_CONFIDENCE_THRESHOLD",
    "RANDOM_SEED",
    "MotionDatasetSplit",
    "MotionEvaluationMetrics",
    "MotionModelError",
    "MotionPredictionResult",
    "MotionTrainingResult",
    "predict_motion_window",
    "split_motion_dataset",
    "train_motion_model",
    "validate_motion_estimator",
]
