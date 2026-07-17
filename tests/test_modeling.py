from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

import asl_glove.modeling as modeling_module
from asl_glove.dataset import DatasetCatalog, DatasetIssue, scan_dataset
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES
from asl_glove.modeling import (
    HOLDOUT_PER_CLASS,
    MIN_RECORDINGS_PER_CLASS,
    PREDICTION_CONFIDENCE_THRESHOLD,
    RANDOM_SEED,
    ModelError,
    predict_window,
    split_dataset,
    train_model,
    validate_estimator,
)
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, save_recording


def packets(offset: int = 0) -> tuple[SensorPacket, ...]:
    return tuple(
        SensorPacket(
            schema_version=1,
            boot_id=7,
            sequence=index,
            timestamp_ms=index * 100,
            flex=tuple(250 + channel * 250 + offset + index for channel in range(5)),
        )
        for index in range(REQUIRED_SAMPLES)
    )


def save_class_recordings(root: Path, counts: dict[str, int] | None = None) -> DatasetCatalog:
    requested = counts or {label: MIN_RECORDINGS_PER_CLASS for label in ALLOWED_LABELS}
    label_offsets = {"A": 0, "B": 900, "C": 1800}
    for label in ALLOWED_LABELS:
        for index in range(requested.get(label, 0)):
            recording = Recording(
                recording_id=f"{label.lower()}-{index:02d}",
                session_id=f"session-{label.lower()}",
                label=label,
                calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
                started_at=datetime(2026, 7, 16, 20, index, tzinfo=UTC),
                packets=packets(label_offsets[label] + index * 5),
            )
            save_recording(recording, root)
    return scan_dataset(root)


def fitted_estimator() -> RandomForestClassifier:
    estimator = RandomForestClassifier(n_estimators=1, random_state=RANDOM_SEED)
    estimator.fit(
        np.asarray(
            [
                [0.0] * 10,
                [0.5] * 10,
                [1.0] * 10,
            ],
            dtype=np.float64,
        ),
        np.asarray(ALLOWED_LABELS),
    )
    return estimator


def test_model_constants_lock_the_lean_prototype_contract() -> None:
    assert MIN_RECORDINGS_PER_CLASS == 5
    assert HOLDOUT_PER_CLASS == 2
    assert RANDOM_SEED == 11
    assert PREDICTION_CONFIDENCE_THRESHOLD == 0.60


def test_split_is_recording_level_deterministic_and_order_independent(tmp_path: Path) -> None:
    catalog = save_class_recordings(tmp_path)
    reversed_catalog = DatasetCatalog(
        recordings=tuple(reversed(catalog.recordings)),
        issues=catalog.issues,
        fingerprint=catalog.fingerprint,
    )

    first = split_dataset(catalog)
    second = split_dataset(reversed_catalog)

    assert first.train_ids == second.train_ids
    assert first.holdout_ids == second.holdout_ids
    assert len(first.train) == 9
    assert len(first.holdout) == 6
    assert set(first.train_ids).isdisjoint(first.holdout_ids)
    for label in ALLOWED_LABELS:
        assert sum(item.recording.label == label for item in first.holdout) == 2
        assert sum(item.recording.label == label for item in first.train) == 3


def test_split_rejects_dirty_and_underfilled_catalogs(tmp_path: Path) -> None:
    catalog = save_class_recordings(tmp_path, {"A": 5, "B": 5, "C": 4})

    with pytest.raises(ModelError) as underfilled:
        split_dataset(catalog)
    assert underfilled.value.code == "insufficient_recordings"

    dirty = DatasetCatalog(
        recordings=catalog.recordings,
        issues=(DatasetIssue("bad", "invalid_recording", "broken"),),
        fingerprint=catalog.fingerprint,
    )
    with pytest.raises(ModelError) as invalid:
        split_dataset(dirty)
    assert invalid.value.code == "dataset_issues"

    first = catalog.recordings[0]
    unknown_label = DatasetCatalog(
        recordings=(
            replace(
                first,
                recording=replace(first.recording, label="D"),
                features=replace(first.features, label="D"),
            ),
            *catalog.recordings[1:],
        ),
        issues=(),
        fingerprint=catalog.fingerprint,
    )
    with pytest.raises(ModelError) as unknown:
        split_dataset(unknown_label)
    assert unknown.value.code == "dataset_issues"


def test_training_uses_two_fresh_forests_and_recording_level_shapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = save_class_recordings(tmp_path)
    instances: list[FakeForest] = []

    class FakeForest:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.fit_shapes: list[tuple[int, int]] = []
            instances.append(self)

        def fit(self, values: np.ndarray, labels: np.ndarray) -> FakeForest:
            self.fit_shapes.append(values.shape)
            self.classes_ = np.asarray(ALLOWED_LABELS)
            self.n_features_in_ = values.shape[1]
            return self

        def predict(self, values: np.ndarray) -> np.ndarray:
            return np.resize(np.asarray(ALLOWED_LABELS), len(values))

    monkeypatch.setattr(modeling_module, "RandomForestClassifier", FakeForest)

    result = train_model(catalog)

    assert len(instances) == 2
    assert instances[0] is not instances[1]
    for instance in instances:
        assert instance.kwargs == {
            "n_estimators": 200,
            "random_state": 11,
            "n_jobs": 1,
            "class_weight": "balanced",
        }
    assert instances[0].fit_shapes == [(9, 10)]
    assert instances[1].fit_shapes == [(15, 10)]
    assert result.model is instances[1]
    assert result.all_recording_ids == tuple(
        sorted(item.recording.recording_id for item in catalog.recordings)
    )
    assert result.metrics.labels == ALLOWED_LABELS
    assert len(result.metrics.per_class) == 3
    assert tuple(item.label for item in result.metrics.per_class) == ALLOWED_LABELS
    assert len(result.metrics.confusion_matrix) == 3
    assert all(len(row) == 3 for row in result.metrics.confusion_matrix)


def test_real_training_returns_a_usable_forest_and_json_native_metrics(tmp_path: Path) -> None:
    catalog = save_class_recordings(tmp_path)

    result = train_model(catalog)

    assert type(result.model) is RandomForestClassifier
    assert tuple(result.model.classes_.tolist()) == ALLOWED_LABELS
    assert result.model.n_features_in_ == 10
    assert isinstance(result.metrics.accuracy, float)
    assert isinstance(result.metrics.macro_f1, float)
    assert all(isinstance(value, int) for row in result.metrics.confusion_matrix for value in row)


def test_evaluation_metrics_keep_fixed_label_order_and_exact_values() -> None:
    metrics = modeling_module._evaluate(
        np.asarray(("A", "A", "B", "B", "C", "C")),
        np.asarray(("A", "B", "B", "C", "C", "C")),
    )

    assert metrics.accuracy == pytest.approx(4 / 6)
    assert metrics.macro_f1 == pytest.approx(((2 / 3) + 0.5 + 0.8) / 3)
    assert metrics.confusion_matrix == ((1, 1, 0), (0, 1, 1), (0, 0, 2))
    assert tuple(item.label for item in metrics.per_class) == ALLOWED_LABELS
    assert tuple(item.support for item in metrics.per_class) == (2, 2, 2)
    assert tuple(
        value for item in metrics.per_class for value in (item.precision, item.recall, item.f1)
    ) == pytest.approx((1.0, 0.5, 2 / 3, 0.5, 0.5, 0.5, 2 / 3, 1.0, 0.8))


@pytest.mark.parametrize(
    ("probabilities", "expected_label"),
    [
        ((0.5999, 0.3001, 0.1), "UNCERTAIN"),
        ((0.60, 0.30, 0.10), "A"),
    ],
)
def test_prediction_threshold_is_inclusive_and_keeps_probability_details(
    probabilities: tuple[float, float, float],
    expected_label: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimator = fitted_estimator()
    monkeypatch.setattr(
        estimator,
        "predict_proba",
        lambda values: np.asarray([probabilities], dtype=np.float64),
    )

    result = predict_window(estimator, packets(), LEAN_FULL_RANGE_ADC_PROFILE)

    assert result.label == expected_label
    assert result.best_label == "A"
    assert result.confidence == pytest.approx(probabilities[0])
    assert result.probability_map == dict(zip(ALLOWED_LABELS, probabilities, strict=True))


def test_prediction_uses_the_shared_window_feature_function_bit_identically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimator = fitted_estimator()
    captured = packets(50)
    expected = tuple(index / 10 for index in range(10))
    calls: list[tuple[object, object]] = []

    def extract(
        received_packets: object,
        received_profile: object,
    ) -> tuple[float, ...]:
        calls.append((received_packets, received_profile))
        return expected

    monkeypatch.setattr(modeling_module, "extract_window_features", extract)
    monkeypatch.setattr(
        estimator,
        "predict_proba",
        lambda values: np.asarray([[0.1, 0.2, 0.7]], dtype=np.float64),
    )

    result = predict_window(estimator, captured, LEAN_FULL_RANGE_ADC_PROFILE)

    assert calls == [(captured, LEAN_FULL_RANGE_ADC_PROFILE)]
    assert result.label == "C"


@pytest.mark.parametrize(
    ("values", "code"),
    [
        (np.asarray([[0.5, 0.5]]), "invalid_probabilities"),
        (np.asarray([[np.nan, 0.0, 1.0]]), "invalid_probabilities"),
        (np.asarray([[-0.1, 0.5, 0.6]]), "invalid_probabilities"),
        (np.asarray([[0.2, 0.2, 0.2]]), "invalid_probabilities"),
    ],
)
def test_prediction_rejects_invalid_probability_outputs(
    values: np.ndarray,
    code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimator = fitted_estimator()
    monkeypatch.setattr(estimator, "predict_proba", lambda features: values)

    with pytest.raises(ModelError) as invalid:
        predict_window(estimator, packets(), LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == code


def test_prediction_rejects_wrong_window_estimator_classes_and_feature_count() -> None:
    estimator = fitted_estimator()

    with pytest.raises(ModelError) as wrong_window:
        predict_window(estimator, packets()[:-1], LEAN_FULL_RANGE_ADC_PROFILE)
    assert wrong_window.value.code == "invalid_window"

    estimator.classes_ = np.asarray(("C", "B", "A"))
    with pytest.raises(ModelError) as wrong_classes:
        validate_estimator(estimator)
    assert wrong_classes.value.code == "model_incompatible"

    estimator.classes_ = np.asarray(ALLOWED_LABELS)
    estimator.n_features_in_ = 9
    with pytest.raises(ModelError) as wrong_features:
        validate_estimator(estimator)
    assert wrong_features.value.code == "model_incompatible"

    with pytest.raises(ModelError) as wrong_type:
        validate_estimator(object())
    assert wrong_type.value.code == "model_incompatible"

    with pytest.raises(ModelError) as unfitted:
        validate_estimator(RandomForestClassifier())
    assert unfitted.value.code == "model_incompatible"


def test_prediction_wraps_malformed_estimator_probability_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimator = fitted_estimator()

    def fail_probabilities(values: np.ndarray) -> np.ndarray:
        raise IndexError("corrupt estimator internals")

    monkeypatch.setattr(estimator, "predict_proba", fail_probabilities)

    with pytest.raises(ModelError) as invalid:
        predict_window(estimator, packets(), LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "invalid_probabilities"
