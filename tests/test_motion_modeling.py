from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from motion_fixtures import TEST_CALIBRATION, motion_packets, save_motion_classes
from sklearn.ensemble import RandomForestClassifier

import asl_glove.motion_modeling as modeling_module
from asl_glove.motion import MOTION_FEATURE_COUNT, MOTION_LABELS
from asl_glove.motion_modeling import (
    HOLDOUT_PER_CLASS,
    MIN_RECORDINGS_PER_CLASS,
    PREDICTION_CONFIDENCE_THRESHOLD,
    RANDOM_SEED,
    MotionModelError,
    predict_motion_window,
    split_motion_dataset,
    train_motion_model,
)


def test_split_is_a_deterministic_recording_id_hash_with_no_row_leakage(
    tmp_path: Path,
) -> None:
    catalog = save_motion_classes(tmp_path)
    reversed_catalog = replace(catalog, recordings=tuple(reversed(catalog.recordings)))

    split = split_motion_dataset(catalog)
    reversed_split = split_motion_dataset(reversed_catalog)

    assert MIN_RECORDINGS_PER_CLASS == 5
    assert HOLDOUT_PER_CLASS == 2
    assert split.train_ids == reversed_split.train_ids
    assert split.holdout_ids == reversed_split.holdout_ids
    assert set(split.train_ids).isdisjoint(split.holdout_ids)
    all_ids = {item.recording.recording_id for item in catalog.recordings}
    assert set(split.train_ids) | set(split.holdout_ids) == all_ids
    for label in MOTION_LABELS:
        ranked = sorted(
            (
                item.recording.recording_id
                for item in catalog.recordings
                if item.recording.label == label
            ),
            key=lambda recording_id: (
                hashlib.sha256(f"{RANDOM_SEED}:{label}:{recording_id}".encode()).hexdigest(),
                recording_id,
            ),
        )
        assert set(split.holdout_ids).issuperset(ranked[:HOLDOUT_PER_CLASS])


def test_training_fits_random_forests_with_one_330_value_row_per_recording(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = save_motion_classes(tmp_path)
    instances: list[FakeForest] = []

    class FakeForest:
        def __init__(self, **kwargs: object) -> None:
            self.fit_shapes: list[tuple[int, int]] = []
            self.predict_shapes: list[tuple[int, int]] = []
            instances.append(self)

        def fit(self, values: np.ndarray, labels: np.ndarray) -> FakeForest:
            self.fit_shapes.append(values.shape)
            self.classes_ = np.asarray(MOTION_LABELS)
            self.n_features_in_ = values.shape[1]
            return self

        def predict(self, values: np.ndarray) -> np.ndarray:
            self.predict_shapes.append(values.shape)
            return np.resize(np.asarray(MOTION_LABELS), len(values))

    monkeypatch.setattr(modeling_module, "RandomForestClassifier", FakeForest)

    result = train_motion_model(catalog)

    assert len(instances) == 2
    assert instances[0].fit_shapes == [(18, MOTION_FEATURE_COUNT)]
    assert instances[0].predict_shapes == [(12, MOTION_FEATURE_COUNT)]
    assert instances[1].fit_shapes == [(30, MOTION_FEATURE_COUNT)]
    assert result.model is instances[1]
    assert result.calibration_id == catalog.calibration_id
    assert result.imu_profile_id == catalog.imu_profile_id
    assert result.metrics.labels == MOTION_LABELS == ("A", "B", "C", "MILK", "NEUTRAL", "OTHER")
    assert len(result.metrics.per_class) == 6
    assert tuple(len(row) for row in result.metrics.confusion_matrix) == (6, 6, 6, 6, 6, 6)


@pytest.mark.parametrize(
    ("probabilities", "expected_label"),
    [
        ((0.5999, 0.1001, 0.1, 0.1, 0.05, 0.05), "UNCERTAIN"),
        ((0.60, 0.10, 0.10, 0.10, 0.05, 0.05), "A"),
    ],
)
def test_prediction_uses_the_exact_330_shape_and_inclusive_confidence_threshold(
    probabilities: tuple[float, ...],
    expected_label: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimator = RandomForestClassifier(n_estimators=1, random_state=RANDOM_SEED)
    estimator.fit(
        np.asarray(
            [
                [0.0] * MOTION_FEATURE_COUNT,
                [0.2] * MOTION_FEATURE_COUNT,
                [0.4] * MOTION_FEATURE_COUNT,
                [0.6] * MOTION_FEATURE_COUNT,
                [0.8] * MOTION_FEATURE_COUNT,
                [1.0] * MOTION_FEATURE_COUNT,
            ]
        ),
        np.asarray(MOTION_LABELS),
    )
    received_shapes: list[tuple[int, int]] = []

    def probabilities_for(values: np.ndarray) -> np.ndarray:
        received_shapes.append(values.shape)
        return np.asarray([probabilities])

    monkeypatch.setattr(estimator, "predict_proba", probabilities_for)

    result = predict_motion_window(estimator, motion_packets(), TEST_CALIBRATION)

    assert PREDICTION_CONFIDENCE_THRESHOLD == 0.60
    assert received_shapes == [(1, MOTION_FEATURE_COUNT)]
    assert result.label == expected_label
    assert result.best_label == "A"
    assert result.confidence == pytest.approx(probabilities[0])


def test_training_requires_five_whole_recordings_per_class(tmp_path: Path) -> None:
    catalog = save_motion_classes(
        tmp_path,
        {"A": 5, "B": 5, "C": 5, "MILK": 5, "NEUTRAL": 5, "OTHER": 4},
    )

    with pytest.raises(MotionModelError) as insufficient:
        split_motion_dataset(catalog)

    assert insufficient.value.code == "insufficient_recordings"


def test_training_rejects_catalog_identity_that_does_not_bind_features(tmp_path: Path) -> None:
    catalog = save_motion_classes(tmp_path)

    with pytest.raises(MotionModelError) as mismatch:
        split_motion_dataset(replace(catalog, calibration_id="different"))

    assert mismatch.value.code == "dataset_issues"
