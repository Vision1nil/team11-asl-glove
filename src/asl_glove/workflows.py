"""Lean A/B/C capture, training, and prediction workflow coordinator."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from asl_glove.capture import (
    CaptureController,
    CaptureProgress,
    CaptureWindow,
    validate_training_label,
)
from asl_glove.dataset import DatasetCatalog, scan_dataset, scan_recording_ids
from asl_glove.dataset_registry import (
    DatasetMetadata,
    DatasetRegistryError,
    LoadedDataset,
    activate_dataset,
    append_recording,
    create_dataset,
    list_datasets,
    load_active_dataset,
)
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.hub import SensorHub
from asl_glove.lean import ALLOWED_LABELS
from asl_glove.model_artifacts import (
    ModelActivationGate,
    ModelArtifactError,
    ModelStatus,
    inspect_current_model,
    load_current_model,
    publish_model,
)
from asl_glove.modeling import (
    MIN_RECORDINGS_PER_CLASS,
    predict_window,
    train_model,
)
from asl_glove.recordings import Recording, save_recording


class WindowCapture(Protocol):
    async def capture_window(
        self,
        on_progress: Callable[[CaptureProgress], Awaitable[None]] | None = None,
    ) -> CaptureWindow: ...


class WorkflowError(RuntimeError):
    """Stable API-facing workflow failure."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        active_operation_id: str | None = None,
    ) -> None:
        self.code = code
        self.active_operation_id = active_operation_id
        super().__init__(message)


def _token() -> str:
    return uuid.uuid4().hex[:12]


def _metrics_payload(status: ModelStatus) -> dict[str, object] | None:
    metrics = status.metrics
    if metrics is None:
        return None
    return {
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


class WorkflowCoordinator:
    """Own one operation at a time and publish progress through the shared hub."""

    def __init__(
        self,
        *,
        hub: SensorHub,
        capture: WindowCapture | CaptureController,
        data_root: str | Path,
        model_root: str | Path,
        dataset_root: str | Path | None = None,
    ) -> None:
        self.hub = hub
        self._capture = capture
        self._data_root = Path(data_root)
        self._model_root = Path(model_root)
        self._dataset_root = Path(dataset_root) if dataset_root is not None else None
        self._active_dataset: LoadedDataset | None = None
        self._guard = asyncio.Lock()
        self._active_task: asyncio.Task[None] | None = None
        self._active_operation_id: str | None = None
        self._closed = False
        self._session_id: str | None = None
        self._session_dataset_id: str | None = None
        self._catalog = scan_dataset(self._data_root)
        self._model_status = inspect_current_model(
            self._model_root,
            self._catalog,
            LEAN_FULL_RANGE_ADC_PROFILE,
        )

    async def initialize(self) -> None:
        if self._dataset_root is not None:
            await self._initialize_dataset_registry()
        await self._refresh_catalog()
        await self.hub.patch_sections(
            calibration={
                "status": "ready",
                "calibration_id": LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
                "message": "Lean full-range ADC scaling is active",
            },
            workflow={
                "status": "idle",
                "operation": None,
                "operation_id": None,
                "phase": None,
                "sample_count": 0,
                "required_count": 30,
                "remaining_ms": 0,
                "message": "Ready",
                "error_code": None,
            },
        )

    def dataset_payload(self) -> dict[str, object]:
        counts = self._catalog.counts
        ready = not self._catalog.issues and all(
            counts[label] >= MIN_RECORDINGS_PER_CLASS for label in ALLOWED_LABELS
        )
        payload: dict[str, object] = {
            "counts": counts,
            "total": sum(counts.values()),
            "fingerprint": self._catalog.fingerprint,
            "issues": [
                {"path": issue.path, "code": issue.code, "message": issue.message}
                for issue in self._catalog.issues
            ],
            "minimum_per_class": MIN_RECORDINGS_PER_CLASS,
            "ready_for_training": ready,
        }
        if self._active_dataset is not None:
            payload.update(
                {
                    "dataset_id": self._active_dataset.metadata.dataset_id,
                    "display_name": self._active_dataset.metadata.display_name,
                    "revision_id": self._active_dataset.revision.revision_id,
                }
            )
        return payload

    def datasets_payload(self) -> dict[str, object]:
        if self._dataset_root is None or self._active_dataset is None:
            raise WorkflowError(
                "dataset_registry_unavailable",
                "Named datasets are not configured",
            )
        catalog = list_datasets(self._dataset_root)
        try:
            catalog.require_clean()
        except DatasetRegistryError as exc:
            raise WorkflowError(exc.code, str(exc)) from exc
        active_id = self._active_dataset.metadata.dataset_id
        items = sorted(
            catalog.datasets,
            key=lambda item: (
                item.metadata.created_at,
                item.metadata.dataset_id,
            ),
            reverse=True,
        )
        return {
            "active_dataset_id": active_id,
            "datasets": [
                {
                    "dataset_id": item.metadata.dataset_id,
                    "display_name": item.metadata.display_name,
                    "created_at": item.metadata.created_at.isoformat(),
                    "revision_id": item.revision.revision_id,
                    "counts": dict(zip(ALLOWED_LABELS, item.revision.counts, strict=True)),
                    "total": len(item.revision.recording_ids),
                    "active": item.metadata.dataset_id == active_id,
                }
                for item in items
            ],
        }

    async def create_named_dataset(self, display_name: object) -> dict[str, object]:
        if not isinstance(display_name, str):
            raise WorkflowError("invalid_display_name", "Dataset name must be text")
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            if self._dataset_root is None:
                raise WorkflowError(
                    "dataset_registry_unavailable",
                    "Named datasets are not configured",
                )
            try:
                metadata = await asyncio.to_thread(
                    create_dataset,
                    self._dataset_root,
                    display_name,
                )
                active = await asyncio.to_thread(
                    activate_dataset,
                    self._dataset_root,
                    metadata.dataset_id,
                )
            except DatasetRegistryError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
            self._active_dataset = active
            self._session_id = None
            self._session_dataset_id = None
            await self._refresh_catalog_locked()
            return self._dataset_summary(active)

    async def activate_named_dataset(self, dataset_id: object) -> dict[str, object]:
        if not isinstance(dataset_id, str):
            raise WorkflowError("invalid_dataset_id", "Dataset ID must be text")
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            if self._dataset_root is None:
                raise WorkflowError(
                    "dataset_registry_unavailable",
                    "Named datasets are not configured",
                )
            try:
                active = await asyncio.to_thread(
                    activate_dataset,
                    self._dataset_root,
                    dataset_id,
                )
            except DatasetRegistryError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
            self._active_dataset = active
            self._session_id = None
            self._session_dataset_id = None
            await self._refresh_catalog_locked()
            return self._dataset_summary(active)

    def _dataset_summary(self, dataset: LoadedDataset) -> dict[str, object]:
        return {
            "dataset_id": dataset.metadata.dataset_id,
            "display_name": dataset.metadata.display_name,
            "revision_id": dataset.revision.revision_id,
            "counts": dict(zip(ALLOWED_LABELS, dataset.revision.counts, strict=True)),
            "active": (
                self._active_dataset is not None
                and self._active_dataset.metadata.dataset_id == dataset.metadata.dataset_id
            ),
        }

    def model_payload(self) -> dict[str, object]:
        status = self._model_status
        return {
            "status": status.status,
            "code": status.code,
            "model_id": status.model_id,
            "stale": status.stale,
            "message": status.message,
            "metrics": _metrics_payload(status),
        }

    async def create_session(self) -> str:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            self._session_id = f"session-{_token()}"
            self._session_dataset_id = (
                self._active_dataset.metadata.dataset_id
                if self._active_dataset is not None
                else None
            )
            session_id = self._session_id
        await self.hub.patch_sections(
            collection={
                "active": False,
                "label": None,
                "session_id": session_id,
                "sample_count": 0,
            }
        )
        return session_id

    async def start_training_capture(self, session_id: object, label: object) -> str:
        try:
            valid_label = validate_training_label(label)
        except ValueError as exc:
            raise WorkflowError("invalid_label", str(exc)) from exc
        if (
            not isinstance(session_id, str)
            or session_id != self._session_id
            or (
                self._active_dataset is not None
                and self._session_dataset_id != self._active_dataset.metadata.dataset_id
            )
        ):
            raise WorkflowError("session_mismatch", "Create or select the current session first")
        return await self._start(
            "training_capture",
            lambda operation_id: self._run_training_capture(
                operation_id,
                session_id,
                valid_label,
            ),
        )

    async def start_model_training(self) -> str:
        await self._ensure_not_busy()
        if self._catalog.issues:
            raise WorkflowError(
                "dataset_issues",
                "Fix invalid recordings before training the model",
            )
        counts = self._catalog.counts
        if any(counts[label] < MIN_RECORDINGS_PER_CLASS for label in ALLOWED_LABELS):
            raise WorkflowError(
                "insufficient_recordings",
                f"Record at least {MIN_RECORDINGS_PER_CLASS} examples of A, B, and C",
            )
        catalog = self._catalog
        return await self._start(
            "model_training",
            lambda operation_id: self._run_model_training(operation_id, catalog),
        )

    async def start_prediction(self) -> str:
        await self._ensure_not_busy()
        if self._model_status.status != "ready":
            raise WorkflowError(self._model_status.code, self._model_status.message)
        catalog = self._catalog
        return await self._start(
            "prediction",
            lambda operation_id: self._run_prediction(operation_id, catalog),
        )

    async def _start(
        self,
        operation: str,
        runner: Callable[[str], Awaitable[None]],
    ) -> str:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            operation_id = f"op-{_token()}"
            self._active_operation_id = operation_id
            await self.hub.patch_sections(
                workflow={
                    "status": "running",
                    "operation": operation,
                    "operation_id": operation_id,
                    "phase": "starting",
                    "sample_count": 0,
                    "required_count": 30,
                    "remaining_ms": 0,
                    "message": "Starting",
                    "error_code": None,
                }
            )
            task = asyncio.create_task(
                self._execute(operation_id, runner),
                name=f"asl-glove-{operation}",
            )
            self._active_task = task
            return operation_id

    async def _execute(
        self,
        operation_id: str,
        runner: Callable[[str], Awaitable[None]],
    ) -> None:
        try:
            await runner(operation_id)
        except asyncio.CancelledError:
            await self.hub.patch_sections(
                collection={"active": False},
                workflow={
                    "status": "cancelled",
                    "phase": None,
                    "message": "Operation cancelled",
                    "error_code": "operation_cancelled",
                },
            )
            raise
        except Exception as exc:
            code = getattr(exc, "code", "workflow_failed")
            await self.hub.patch_sections(
                collection={"active": False},
                workflow={
                    "status": "error",
                    "phase": None,
                    "message": str(exc),
                    "error_code": code,
                },
            )
        else:
            await self.hub.patch_sections(
                collection={"active": False},
                workflow={
                    "status": "success",
                    "phase": "complete",
                    "remaining_ms": 0,
                    "message": "Complete",
                    "error_code": None,
                },
            )
        finally:
            async with self._guard:
                if self._active_operation_id == operation_id:
                    self._active_task = None
                    self._active_operation_id = None

    async def _run_training_capture(
        self,
        operation_id: str,
        session_id: str,
        label: str,
    ) -> None:
        started_at = datetime.now(UTC)

        async def progress(update: CaptureProgress) -> None:
            await self.hub.patch_sections(
                collection={
                    "active": True,
                    "label": label,
                    "session_id": session_id,
                    "sample_count": update.sample_count,
                },
                workflow={
                    "operation_id": operation_id,
                    "phase": update.phase,
                    "sample_count": update.sample_count,
                    "required_count": update.required_count,
                    "remaining_ms": update.remaining_ms,
                    "message": "Hold the selected hand shape",
                },
            )

        captured = await self._capture.capture_window(progress)
        recording = Recording(
            recording_id=f"rec-{started_at.astimezone(UTC):%Y%m%dT%H%M%S}-{_token()[:8]}",
            session_id=session_id,
            label=label,
            calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
            started_at=started_at,
            packets=captured.packets,
        )
        await self.hub.patch_sections(workflow={"phase": "saving", "message": "Saving recording"})
        await asyncio.to_thread(save_recording, recording, self._data_root)
        if self._dataset_root is not None and self._active_dataset is not None:
            revision = await asyncio.to_thread(
                append_recording,
                self._dataset_root,
                self._data_root,
                self._active_dataset.metadata.dataset_id,
                recording.recording_id,
                LEAN_FULL_RANGE_ADC_PROFILE,
            )
            self._active_dataset = LoadedDataset(
                metadata=self._active_dataset.metadata,
                revision=revision,
            )
        await self._refresh_catalog()

    async def _run_model_training(
        self,
        operation_id: str,
        catalog: DatasetCatalog,
    ) -> None:
        await self.hub.patch_sections(
            model={"status": "training", "message": "Training Random Forest"},
            workflow={
                "operation_id": operation_id,
                "phase": "training",
                "message": "Training model",
            },
        )
        activation_gate = ModelActivationGate()

        def train_and_publish() -> object:
            result = train_model(catalog)
            return publish_model(
                result,
                self._model_root,
                activation_gate=activation_gate,
            )

        worker = asyncio.create_task(asyncio.to_thread(train_and_publish))
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancellation_won = activation_gate.cancel()
            try:
                await asyncio.shield(worker)
            except ModelArtifactError as exc:
                if exc.code != "model_activation_cancelled":
                    raise
            if cancellation_won:
                raise
        self._model_status = await asyncio.to_thread(
            inspect_current_model,
            self._model_root,
            self._catalog,
            LEAN_FULL_RANGE_ADC_PROFILE,
        )
        await self.hub.patch_sections(model=self.model_payload())

    async def _run_prediction(
        self,
        operation_id: str,
        catalog: DatasetCatalog,
    ) -> None:
        async def progress(update: CaptureProgress) -> None:
            await self.hub.patch_sections(
                workflow={
                    "operation_id": operation_id,
                    "phase": update.phase,
                    "sample_count": update.sample_count,
                    "required_count": update.required_count,
                    "remaining_ms": update.remaining_ms,
                    "message": "Hold one hand shape",
                }
            )

        captured = await self._capture.capture_window(progress)
        await self.hub.patch_sections(
            workflow={"phase": "classifying", "message": "Classifying gesture"}
        )
        loaded = await asyncio.to_thread(
            load_current_model,
            self._model_root,
            catalog,
            LEAN_FULL_RANGE_ADC_PROFILE,
        )
        prediction = await asyncio.to_thread(
            predict_window,
            loaded.model,
            captured.packets,
            LEAN_FULL_RANGE_ADC_PROFILE,
        )
        await self.hub.patch_sections(
            prediction={
                "candidate": prediction.best_label,
                "score": prediction.confidence,
                "confirmed": prediction.label,
                "probabilities": prediction.probability_map,
                "stable_count": 30,
                "required_count": 30,
            }
        )

    async def _refresh_catalog(self) -> None:
        async with self._guard:
            await self._refresh_catalog_locked()

    async def _refresh_catalog_locked(self) -> None:
        if self._active_dataset is None:
            self._catalog = await asyncio.to_thread(scan_dataset, self._data_root)
        else:
            self._catalog = await asyncio.to_thread(
                scan_recording_ids,
                self._data_root,
                self._active_dataset.revision.recording_ids,
                LEAN_FULL_RANGE_ADC_PROFILE,
            )
        self._model_status = await asyncio.to_thread(
            inspect_current_model,
            self._model_root,
            self._catalog,
            LEAN_FULL_RANGE_ADC_PROFILE,
        )
        await self.hub.patch_sections(
            dataset=self.dataset_payload(),
            model=self.model_payload(),
        )

    async def _initialize_dataset_registry(self) -> None:
        assert self._dataset_root is not None
        try:
            self._active_dataset = await asyncio.to_thread(
                load_active_dataset,
                self._dataset_root,
            )
            return
        except DatasetRegistryError as exc:
            if exc.code not in {"active_dataset_missing", "invalid_dataset_root"}:
                raise WorkflowError(exc.code, str(exc)) from exc
        legacy = await asyncio.to_thread(scan_dataset, self._data_root)
        if legacy.recordings or legacy.issues:
            raise WorkflowError(
                "dataset_migration_required",
                "Existing recordings require the explicit dataset migration",
            )
        try:
            metadata: DatasetMetadata = await asyncio.to_thread(
                create_dataset,
                self._dataset_root,
                "First dataset",
            )
            self._active_dataset = await asyncio.to_thread(
                activate_dataset,
                self._dataset_root,
                metadata.dataset_id,
            )
        except DatasetRegistryError as exc:
            raise WorkflowError(exc.code, str(exc)) from exc

    async def wait_until_idle(self) -> None:
        while True:
            async with self._guard:
                task = self._active_task
            if task is None:
                return
            with suppress(asyncio.CancelledError):
                await asyncio.shield(task)

    async def shutdown(self) -> None:
        async with self._guard:
            self._closed = True
            task = self._active_task
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    def _busy_error(self) -> WorkflowError:
        return WorkflowError(
            "workflow_busy",
            "Another glove operation is already running",
            active_operation_id=self._active_operation_id,
        )

    async def _ensure_not_busy(self) -> None:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()

    def _ensure_open(self) -> None:
        if self._closed:
            raise WorkflowError("workflow_closed", "The dashboard is shutting down")


__all__ = ["WorkflowCoordinator", "WorkflowError"]
