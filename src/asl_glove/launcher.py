"""Repeatable local and R4 dashboard launcher."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from asl_glove.audio import ArecordMicrophone, PcmUtteranceSegmenter
from asl_glove.caption_runtime import (
    ADAPTER_OPERATION_TIMEOUT_S,
    CONTROL_OPERATION_TIMEOUT_S,
    SESSION_CLEANUP_TIMEOUT_S,
    CaptionMicrophone,
    CaptionProvider,
    CaptionSegmenter,
    R4CaptionSession,
)
from asl_glove.captions import (
    CaptionController,
    CaptionDisplayOutput,
    CaptionSession,
)
from asl_glove.capture import CaptureController
from asl_glove.hub import SensorHub
from asl_glove.lcd import CaptionDisplayWorker, DisplaySink, create_display_sink
from asl_glove.motion_workflows import MotionWorkflowCoordinator
from asl_glove.openai_transcription import OpenAITranscriptionSession
from asl_glove.packet_feed import PacketFeed
from asl_glove.protocol import MOTION_SCHEMA_VERSION
from asl_glove.settings import Settings, load_env_file
from asl_glove.sources import SerialSensorSource, create_sensor_source
from asl_glove.web import create_app
from asl_glove.workflows import WorkflowCoordinator


@dataclass(frozen=True, slots=True)
class CaptionFactories:
    """Immutable composition seams for real R4 services and unit tests."""

    microphone_factory: Callable[..., CaptionMicrophone] = ArecordMicrophone
    provider_factory: Callable[..., CaptionProvider] = OpenAITranscriptionSession
    segmenter_factory: Callable[..., CaptionSegmenter] = PcmUtteranceSegmenter
    session_factory: Callable[..., CaptionSession] = R4CaptionSession
    display_sink_factory: Callable[..., DisplaySink] = create_display_sink
    display_worker_factory: Callable[..., CaptionDisplayOutput] = CaptionDisplayWorker


DEFAULT_CAPTION_FACTORIES = CaptionFactories()


@dataclass(frozen=True, slots=True)
class CaptionCleanupBudgets:
    """Outer cleanup windows sized for the real R4 audio adapters.

    Arecord can use four one-second windows to terminate, kill, and drain both
    pipes. OpenAI can use up to five one-second opening, socket-close, abort,
    and reap windows. The session covers those ordered adapters plus its local
    pump/control work; the controller remains a larger outer bound.
    """

    session_timeout_s: float = SESSION_CLEANUP_TIMEOUT_S
    adapter_operation_timeout_s: float = ADAPTER_OPERATION_TIMEOUT_S
    control_operation_timeout_s: float = CONTROL_OPERATION_TIMEOUT_S
    controller_timeout_s: float = 14.0

    def __post_init__(self) -> None:
        for name in (
            "session_timeout_s",
            "adapter_operation_timeout_s",
            "control_operation_timeout_s",
            "controller_timeout_s",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive real number")
            object.__setattr__(self, name, float(value))
        if self.controller_timeout_s <= self.session_timeout_s:
            raise ValueError("controller_timeout_s must exceed session_timeout_s")


DEFAULT_CAPTION_CLEANUP_BUDGETS = CaptionCleanupBudgets()


class _UnavailableCaptionDisplay:
    """Safe display boundary used after synchronous LCD initialization fails."""

    async def start(self) -> None:
        raise RuntimeError("LCD display unavailable.")

    async def submit(self, view: object) -> bool:
        del view
        raise RuntimeError("LCD display unavailable.")

    async def close(self) -> None:
        return


def load_settings(
    *,
    env_path: str | Path = ".env",
    environ: Mapping[str, str] | None = None,
    demo: bool = False,
) -> Settings:
    path = Path(env_path)
    values: dict[str, object] = load_env_file(path) if path.exists() else {}
    values.update(dict(os.environ if environ is None else environ))
    if demo:
        values["SENSOR_SOURCE"] = "demo"
    return Settings.from_mapping(values)


def build_caption_controller(
    *,
    settings: Settings,
    hub: SensorHub,
    factories: CaptionFactories = DEFAULT_CAPTION_FACTORIES,
    cleanup_budgets: CaptionCleanupBudgets = DEFAULT_CAPTION_CLEANUP_BUDGETS,
) -> CaptionController | None:
    """Compose the optional caption service without opening audio hardware."""
    if not settings.caption_service_enabled:
        return None

    controller_holder: list[CaptionController] = []

    async def report_display_error(message: str | None) -> None:
        if controller_holder:
            await controller_holder[0].report_display_error(message)

    display: CaptionDisplayOutput | None = None
    if settings.lcd_enabled:
        sink: DisplaySink | None = None
        try:
            sink = factories.display_sink_factory(
                enabled=True,
                chip_select=settings.lcd_cs_pin,
                data_command=settings.lcd_dc_pin,
                reset=settings.lcd_reset_pin,
                backlight=settings.lcd_backlight_pin,
                rotation=settings.lcd_rotation,
                baudrate=settings.lcd_baudrate,
            )
            display = factories.display_worker_factory(
                sink,
                on_display_error=report_display_error,
            )
        except Exception:
            if sink is not None:
                with suppress(Exception):
                    sink.close()
            display = _UnavailableCaptionDisplay()

    session_factory = None
    unavailable_reason: tuple[str, str] | None = None
    api_key = settings.openai_api_key
    if api_key is not None:

        def create_caption_session() -> CaptionSession:
            microphone = factories.microphone_factory(
                device=settings.audio_device,
                sample_rate=settings.audio_sample_rate,
                frame_ms=settings.audio_chunk_ms,
            )
            provider = factories.provider_factory(
                api_key=api_key,
                model=settings.caption_model,
                delay=settings.caption_delay,
            )
            segmenter = factories.segmenter_factory(
                sample_rate=settings.audio_sample_rate,
                frame_ms=settings.audio_chunk_ms,
                rms_threshold=settings.audio_rms_threshold,
                silence_ms=settings.audio_silence_ms,
                soft_commit_ms=settings.audio_soft_commit_ms,
                max_utterance_ms=settings.audio_max_utterance_ms,
            )
            return factories.session_factory(
                microphone=microphone,
                provider=provider,
                segmenter=segmenter,
                cleanup_timeout_s=cleanup_budgets.session_timeout_s,
                operation_timeout_s=cleanup_budgets.adapter_operation_timeout_s,
                control_operation_timeout_s=cleanup_budgets.control_operation_timeout_s,
            )

        session_factory = create_caption_session
    else:
        unavailable_reason = (
            "caption_api_key_missing",
            "OPENAI_API_KEY is required to start caption listening on this R4.",
        )

    controller = CaptionController(
        hub=hub,
        session_factory=session_factory,
        display=display,
        cleanup_timeout_s=cleanup_budgets.controller_timeout_s,
        unavailable_reason=unavailable_reason,
    )
    controller_holder.append(controller)
    return controller


def build_application(
    *,
    env_path: str | Path = ".env",
    environ: Mapping[str, str] | None = None,
    demo: bool = False,
    caption_factories: CaptionFactories = DEFAULT_CAPTION_FACTORIES,
    caption_cleanup_budgets: CaptionCleanupBudgets = DEFAULT_CAPTION_CLEANUP_BUDGETS,
) -> FastAPI:
    settings = load_settings(env_path=env_path, environ=environ, demo=demo)
    source = create_sensor_source(settings)
    hub = SensorHub()
    caption_controller = build_caption_controller(
        settings=settings,
        hub=hub,
        factories=caption_factories,
        cleanup_budgets=caption_cleanup_budgets,
    )
    packet_feed: PacketFeed | None = None
    workflow: WorkflowCoordinator | None = None
    motion_workflow: MotionWorkflowCoordinator | None = None
    if (
        isinstance(source, SerialSensorSource)
        and settings.motion_data_root is not None
        and settings.motion_model_root is not None
    ):
        packet_feed = PacketFeed()
        capture_lock = asyncio.Lock()
        workflow = WorkflowCoordinator(
            hub=hub,
            capture=CaptureController(
                packet_feed,
                hub,
                capture_lock=capture_lock,
            ),
            data_root=settings.data_root,
            model_root=settings.model_root,
            dataset_root=settings.dataset_root,
        )
        motion_workflow = MotionWorkflowCoordinator(
            hub=hub,
            capture=CaptureController(
                packet_feed,
                hub,
                required_schema_version=MOTION_SCHEMA_VERSION,
                motion_preparer=source,
                capture_lock=capture_lock,
            ),
            data_root=settings.motion_data_root,
            model_root=settings.motion_model_root,
        )
    app = create_app(
        hub=hub,
        source=source,
        packet_feed=packet_feed,
        workflow=workflow,
        motion_workflow=motion_workflow,
        caption_controller=caption_controller,
        data_root=settings.data_root,
        model_root=settings.model_root,
        dataset_root=settings.dataset_root,
    )
    app.state.settings = settings
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Team 11 R4 sensor dashboard")
    parser.add_argument("--env", default=".env", help="local environment file")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="use generated development data instead of real serial hardware",
    )
    parser.add_argument("--host", help="bind host; defaults to WEB_HOST")
    parser.add_argument("--port", type=int, help="bind port; defaults to WEB_PORT")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    app = build_application(env_path=args.env, demo=args.demo)
    settings: Settings = app.state.settings
    if args.demo:
        print("DEMO MODE: generated sensor data; no ESP32 is connected", flush=True)
    uvicorn.run(
        app,
        host=args.host or settings.web_host,
        port=args.port or settings.web_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
