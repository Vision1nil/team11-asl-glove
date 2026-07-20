"""Retired standalone wrist-motion workflow compatibility surface."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from asl_glove.capture import CaptureProgress, CaptureWindow
from asl_glove.hub import SensorHub
from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_dataset import MotionDatasetCatalog, scan_motion_dataset
from asl_glove.motion_model_store import (
    LoadedMotionModel,
    MotionModelManifest,
    MotionModelStoreError,
    load_current_motion_model,
    publish_motion_model,
)
from asl_glove.motion_modeling import (
    MIN_RECORDINGS_PER_CLASS,
    predict_motion_window,
    train_motion_model,
)
from asl_glove.motion_recordings import MotionRecording, save_motion_recording


class MotionWindowCapture(Protocol):
    async def capture_window(
        self,
        on_progress: Callable[[CaptureProgress], Awaitable[None]] | None = None,
    ) -> CaptureWindow: ...


class MotionWorkflowError(RuntimeError):
    """Stable API-facing wrist-motion workflow failure."""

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


def _metrics_payload(manifest: MotionModelManifest) -> dict[str, object]:
    metrics = manifest.metrics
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


class MotionWorkflowCoordinator:
    """Reject construction of the retired standalone motion workflow."""

    def __init__(
        self,
        *,
        hub: SensorHub,
        capture: MotionWindowCapture,
        data_root: str | Path,
        model_root: str | Path,
    ) -> None:
        raise MotionWorkflowError(
            "motion_workflow_retired",
            "The standalone motion workflow is retired; use the unified primary workflow",
        )
        self.hub = hub
        self._capture = capture
        self._data_root = Path(data_root)
        self._model_root = Path(model_root)
        self._guard = asyncio.Lock()
        self._active_task: asyncio.Task[None] | None = None
        self._active_operation_id: str | None = None
        self._closed = False
        self._session_id: str | None = None
        self._catalog = scan_motion_dataset(self._data_root)
        self._model_state = self._missing_model_state()

    async def initialize(self) -> None:
        await self._refresh_catalog()
        await self._patch_motion(
            available=True,
            session_id=self._session_id,
            workflow={
                "status": "idle",
                "operation": None,
                "operation_id": None,
                "phase": None,
                "sample_count": 0,
                "required_count": MOTION_REQUIRED_SAMPLES,
                "remaining_ms": 0,
                "message": "Ready for a wrist-motion session",
                "error_code": None,
            },
            prediction={
                "label": None,
                "best_label": None,
                "confidence": None,
                "probabilities": {label: 0.0 for label in MOTION_LABELS},
            },
        )

    async def start_session(self) -> str:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            self._session_id = f"motion-session-{_token()}"
            session_id = self._session_id
            await self._patch_motion(session_id=session_id)
            return session_id

    async def start_training_capture(self, session_id: object, label: object) -> str:
        if not isinstance(label, str) or label not in MOTION_LABELS:
            raise MotionWorkflowError(
                "invalid_motion_label",
                "Motion label must be exactly MILK, NEUTRAL, or OTHER",
            )
        if not isinstance(session_id, str) or session_id != self._session_id:
            raise MotionWorkflowError(
                "motion_session_mismatch",
                "Create the current wrist-motion session first",
            )
        return await self._start(
            "training_capture",
            lambda operation_id: self._run_training_capture(
                operation_id,
                session_id,
                label,
            ),
            required_session_id=session_id,
        )

    async def start_model_training(self) -> str:
        await self._ensure_not_busy()
        if self._catalog.issues:
            raise MotionWorkflowError(
                "motion_dataset_issues",
                "Fix invalid wrist-motion recordings before training",
            )
        counts = self._catalog.counts
        if any(counts[label] < MIN_RECORDINGS_PER_CLASS for label in MOTION_LABELS):
            raise MotionWorkflowError(
                "insufficient_motion_recordings",
                "Record at least five examples of MILK, NEUTRAL, and OTHER",
            )
        catalog = self._catalog
        return await self._start(
            "model_training",
            lambda operation_id: self._run_model_training(operation_id, catalog),
        )

    async def start_prediction(self) -> str:
        await self._ensure_not_busy()
        if self._model_state["status"] != "ready":
            raise MotionWorkflowError(
                str(self._model_state["code"]),
                str(self._model_state["message"]),
            )
        catalog = self._catalog
        return await self._start(
            "prediction",
            lambda operation_id: self._run_prediction(operation_id, catalog),
        )

    async def _start(
        self,
        operation: str,
        runner: Callable[[str], Awaitable[None]],
        *,
        required_session_id: str | None = None,
    ) -> str:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            if required_session_id is not None and required_session_id != self._session_id:
                raise MotionWorkflowError(
                    "motion_session_mismatch",
                    "Create the current wrist-motion session first",
                )
            operation_id = f"motion-op-{_token()}"
            self._active_operation_id = operation_id
            await self._patch_motion(
                workflow={
                    "status": "running",
                    "operation": operation,
                    "operation_id": operation_id,
                    "phase": "starting",
                    "sample_count": 0,
                    "required_count": MOTION_REQUIRED_SAMPLES,
                    "remaining_ms": 0,
                    "message": "Starting",
                    "error_code": None,
                }
            )
            self._active_task = asyncio.create_task(
                self._execute(operation_id, runner),
                name=f"asl-glove-motion-{operation}",
            )
            return operation_id

    async def _execute(
        self,
        operation_id: str,
        runner: Callable[[str], Awaitable[None]],
    ) -> None:
        try:
            await runner(operation_id)
        except asyncio.CancelledError:
            await self._patch_motion(
                workflow={
                    "status": "cancelled",
                    "phase": None,
                    "message": "Motion operation cancelled",
                    "error_code": "motion_operation_cancelled",
                }
            )
            raise
        except Exception as exc:
            await self._patch_motion(
                workflow={
                    "status": "error",
                    "phase": None,
                    "message": str(exc),
                    "error_code": getattr(exc, "code", "motion_workflow_failed"),
                }
            )
        else:
            await self._patch_motion(
                workflow={
                    "status": "success",
                    "phase": "complete",
                    "remaining_ms": 0,
                    "message": "Complete",
                    "error_code": None,
                }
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
            message = (
                "Keep the wrist neutral while the gyro resets"
                if update.phase == "countdown"
                else f"Perform {label} now"
            )
            await self._patch_motion(
                workflow={
                    "operation_id": operation_id,
                    "phase": update.phase,
                    "sample_count": update.sample_count,
                    "required_count": update.required_count,
                    "remaining_ms": update.remaining_ms,
                    "message": message,
                }
            )

        captured = await self._capture.capture_window(progress)
        recording = MotionRecording(
            recording_id=(f"motion-rec-{started_at.astimezone(UTC):%Y%m%dT%H%M%S}-{_token()}"),
            session_id=session_id,
            label=label,
            started_at=started_at,
            packets=captured.packets,
        )
        await self._patch_motion(workflow={"phase": "saving", "message": "Saving motion recording"})
        await asyncio.to_thread(save_motion_recording, recording, self._data_root)
        await self._refresh_catalog()

    async def _run_model_training(
        self,
        operation_id: str,
        catalog: MotionDatasetCatalog,
    ) -> None:
        self._model_state = {
            **self._model_state,
            "status": "training",
            "code": None,
            "message": "Training 330-feature wrist-motion Random Forest",
        }
        await self._patch_motion(
            model=self._model_state,
            workflow={
                "operation_id": operation_id,
                "phase": "training",
                "message": "Training wrist-motion model",
            },
        )

        def train_and_publish() -> MotionModelManifest:
            return publish_motion_model(
                train_motion_model(catalog),
                self._model_root,
            )

        worker = asyncio.create_task(asyncio.to_thread(train_and_publish))
        try:
            manifest = await asyncio.shield(worker)
        except asyncio.CancelledError:
            await asyncio.shield(worker)
            raise
        except Exception as exc:
            self._model_state = {
                "status": "error",
                "code": getattr(exc, "code", "motion_model_training_failed"),
                "model_id": None,
                "message": str(exc),
                "metrics": None,
            }
            await self._patch_motion(model=self._model_state)
            raise
        self._model_state = self._ready_model_state(manifest)
        await self._patch_motion(model=self._model_state)

    async def _run_prediction(
        self,
        operation_id: str,
        catalog: MotionDatasetCatalog,
    ) -> None:
        async def progress(update: CaptureProgress) -> None:
            message = (
                "Keep the wrist neutral while the gyro resets"
                if update.phase == "countdown"
                else "Perform one wrist motion now"
            )
            await self._patch_motion(
                workflow={
                    "operation_id": operation_id,
                    "phase": update.phase,
                    "sample_count": update.sample_count,
                    "required_count": update.required_count,
                    "remaining_ms": update.remaining_ms,
                    "message": message,
                }
            )

        captured = await self._capture.capture_window(progress)
        await self._patch_motion(
            workflow={"phase": "classifying", "message": "Classifying wrist motion"}
        )
        loaded = await asyncio.to_thread(
            load_current_motion_model,
            self._model_root,
            catalog,
        )
        prediction = await asyncio.to_thread(
            predict_motion_window,
            loaded.model,
            captured.packets,
        )
        await self._patch_motion(
            prediction={
                "label": prediction.label,
                "best_label": prediction.best_label,
                "confidence": prediction.confidence,
                "probabilities": prediction.probability_map,
            }
        )

    async def _refresh_catalog(self) -> None:
        async with self._guard:
            self._catalog = await asyncio.to_thread(
                scan_motion_dataset,
                self._data_root,
            )
            self._model_state = await asyncio.to_thread(self._inspect_model)
            await self._patch_motion(
                dataset=self._dataset_payload(),
                model=self._model_state,
            )

    def _inspect_model(self) -> dict[str, object]:
        try:
            loaded = load_current_motion_model(self._model_root, self._catalog)
        except MotionModelStoreError as exc:
            return {
                "status": "missing" if exc.code == "model_missing" else "unavailable",
                "code": exc.code,
                "model_id": None,
                "message": str(exc),
                "metrics": None,
            }
        return self._ready_model_state(loaded)

    @staticmethod
    def _ready_model_state(
        loaded: LoadedMotionModel | MotionModelManifest,
    ) -> dict[str, object]:
        manifest = loaded.manifest if isinstance(loaded, LoadedMotionModel) else loaded
        return {
            "status": "ready",
            "code": "model_ready",
            "model_id": manifest.model_id,
            "message": "Wrist-motion model ready",
            "metrics": _metrics_payload(manifest),
        }

    @staticmethod
    def _missing_model_state() -> dict[str, object]:
        return {
            "status": "missing",
            "code": "model_missing",
            "model_id": None,
            "message": "No wrist-motion model loaded",
            "metrics": None,
        }

    def _dataset_payload(self) -> dict[str, object]:
        counts = self._catalog.counts
        return {
            "counts": counts,
            "total": sum(counts.values()),
            "fingerprint": self._catalog.fingerprint,
            "issues": [
                {"path": issue.path, "code": issue.code, "message": issue.message}
                for issue in self._catalog.issues
            ],
            "minimum_per_class": MIN_RECORDINGS_PER_CLASS,
            "ready_for_training": not self._catalog.issues
            and all(counts[label] >= MIN_RECORDINGS_PER_CLASS for label in MOTION_LABELS),
        }

    async def _patch_motion(self, **values: object) -> None:
        await self.hub.patch_sections(motion=values)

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

    def _busy_error(self) -> MotionWorkflowError:
        return MotionWorkflowError(
            "motion_workflow_busy",
            "Another wrist-motion operation is already running",
            active_operation_id=self._active_operation_id,
        )

    async def _ensure_not_busy(self) -> None:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()

    def _ensure_open(self) -> None:
        if self._closed:
            raise MotionWorkflowError(
                "motion_workflow_closed",
                "The wrist-motion dashboard is shutting down",
            )


__all__ = ["MotionWorkflowCoordinator", "MotionWorkflowError"]
