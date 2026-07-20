import tomllib
from dataclasses import FrozenInstanceError
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

from asl_glove.audio import AudioClear
from asl_glove.captions import CaptionControllerError
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.hub import SensorHub
from asl_glove.launcher import (
    CaptionCleanupBudgets,
    CaptionFactories,
    build_application,
    build_caption_controller,
    load_settings,
)
from asl_glove.packet_feed import PacketFeed
from asl_glove.settings import Settings
from asl_glove.sources import DemoSensorSource, SensorSourceError, SerialSensorSource


def write_env(path: Path, source: str = "serial", port: str = "") -> None:
    path.write_text(
        f"SENSOR_SOURCE={source}\n"
        f"SERIAL_PORT={port}\n"
        "SERIAL_BAUD=115200\n"
        f"DATA_ROOT={path.parent / 'runtime' / 'recordings'}\n"
        f"MODEL_ROOT={path.parent / 'runtime' / 'models'}\n",
        encoding="utf-8",
    )


class LauncherMicrophone:
    def __init__(self, calls: list[tuple[str, dict[str, object]]]) -> None:
        self.calls = calls
        self.closed = False

    async def start(self) -> None:
        self.calls.append(("microphone.start", {}))

    async def frames(self) -> Any:
        while not self.closed:
            await __import__("asyncio").sleep(0)
        if False:
            yield b""

    async def close(self) -> None:
        self.closed = True
        self.calls.append(("microphone.close", {}))


class LauncherProvider:
    def __init__(self, calls: list[tuple[str, dict[str, object]]]) -> None:
        self.calls = calls

    async def open(self) -> None:
        self.calls.append(("provider.open", {}))

    async def send(self, action: object) -> None:
        self.calls.append((f"provider.send.{type(action).__name__}", {}))

    async def receive(self) -> Any:
        await __import__("asyncio").Event().wait()

    async def close(self) -> None:
        self.calls.append(("provider.close", {}))


class LauncherSegmenter:
    def feed(self, frame: bytes) -> list[object]:
        del frame
        return []

    def stop(self) -> list[AudioClear]:
        return [AudioClear()]


class LauncherDisplay:
    def __init__(self) -> None:
        self.started = 0
        self.closed = 0
        self.views: list[object] = []

    async def start(self) -> None:
        self.started += 1

    async def submit(self, view: object) -> bool:
        self.views.append(view)
        return True

    async def close(self) -> None:
        self.closed += 1


class LauncherDisplaySink:
    def __init__(self) -> None:
        self.close_calls = 0

    def show(self, frame: object) -> None:
        del frame

    def close(self) -> None:
        self.close_calls += 1


class FactoryRecorder:
    def __init__(
        self,
        *,
        sink_error: Exception | None = None,
        worker_error: Exception | None = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.sink_error = sink_error
        self.worker_error = worker_error
        self.sink = LauncherDisplaySink()
        self.display = LauncherDisplay()
        self.display_error_callback: Any = None

    def microphone(self, **kwargs: object) -> LauncherMicrophone:
        self.calls.append(("microphone.factory", kwargs))
        return LauncherMicrophone(self.calls)

    def provider(self, **kwargs: object) -> LauncherProvider:
        self.calls.append(("provider.factory", kwargs))
        return LauncherProvider(self.calls)

    def segmenter(self, **kwargs: object) -> LauncherSegmenter:
        self.calls.append(("segmenter.factory", kwargs))
        return LauncherSegmenter()

    def session(self, **kwargs: object) -> object:
        self.calls.append(("session.factory", kwargs))
        from asl_glove.caption_runtime import R4CaptionSession

        return R4CaptionSession(**kwargs)  # type: ignore[arg-type]

    def display_sink(self, **kwargs: object) -> LauncherDisplaySink:
        self.calls.append(("display_sink.factory", kwargs))
        if self.sink_error is not None:
            raise self.sink_error
        return self.sink

    def display_worker(
        self,
        sink: object,
        *,
        on_display_error: object,
    ) -> LauncherDisplay:
        del sink
        self.calls.append(("display_worker.factory", {}))
        if self.worker_error is not None:
            raise self.worker_error
        self.display_error_callback = on_display_error
        return self.display

    def factories(self) -> CaptionFactories:
        return CaptionFactories(
            microphone_factory=self.microphone,
            provider_factory=self.provider,
            segmenter_factory=self.segmenter,
            session_factory=self.session,
            display_sink_factory=self.display_sink,
            display_worker_factory=self.display_worker,
        )


def caption_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "DATA_ROOT": "/tmp/asl-glove-caption-tests/recordings",
        "MODEL_ROOT": "/tmp/asl-glove-caption-tests/models",
        "CAPTION_SERVICE_ENABLED": "true",
        "OPENAI_API_KEY": "sk-private-test-value",
    }
    values.update(overrides)
    return Settings.from_mapping(values)


def test_environment_values_override_env_file(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    write_env(env_path, source="serial", port="/dev/from-file")

    settings = load_settings(
        env_path=env_path,
        environ={"SERIAL_PORT": "/dev/from-process"},
    )

    assert settings.serial_port == "/dev/from-process"


def test_demo_flag_is_explicit_and_builds_simulated_application(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    write_env(env_path, source="serial", port="")

    app = build_application(env_path=env_path, demo=True, environ={})

    assert isinstance(app.state.source, DemoSensorSource)
    assert app.state.source.is_simulated is True
    assert isinstance(app.state.packet_feed, PacketFeed)
    assert app.state.workflow is None


def test_default_application_refuses_blank_real_serial_port(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    write_env(env_path, source="serial", port="")

    with pytest.raises(SensorSourceError, match="SERIAL_PORT"):
        build_application(env_path=env_path, demo=False, environ={})


def test_real_application_remains_serial_when_port_is_configured(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    write_env(env_path, source="serial", port="/dev/ttyUSB0")

    app = build_application(env_path=env_path, demo=False, environ={})

    assert isinstance(app.state.source, SerialSensorSource)
    assert app.state.source.is_simulated is False
    assert isinstance(app.state.packet_feed, PacketFeed)
    assert app.state.workflow is None


def test_unified_workflow_is_opt_in_schema_v2_and_requires_real_serial(
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    write_env(env_path, source="serial", port="/dev/ttyUSB0")
    unified_values = {
        "UNIFIED_DATA_ROOT": str(tmp_path / "unified" / "recordings"),
        "UNIFIED_DATASET_ROOT": str(tmp_path / "unified" / "datasets"),
        "UNIFIED_MODEL_ROOT": str(tmp_path / "unified" / "models"),
        "IMU_PROFILE_ID": "lsm6ds0_0x6a_fs500_map_px_py_pz_mount_r1",
    }

    real_app = build_application(
        env_path=env_path,
        demo=False,
        environ=unified_values,
    )
    demo_app = build_application(
        env_path=env_path,
        demo=True,
        environ=unified_values,
    )

    assert real_app.state.workflow is not None
    assert real_app.state.workflow._data_root == tmp_path / "unified" / "recordings"
    assert real_app.state.workflow._dataset_root == tmp_path / "unified" / "datasets"
    assert real_app.state.workflow._model_root == tmp_path / "unified" / "models"
    assert real_app.state.workflow._profile == LEAN_FULL_RANGE_ADC_PROFILE
    assert real_app.state.workflow._imu_profile_id == "lsm6ds0_0x6a_fs500_map_px_py_pz_mount_r1"
    assert real_app.state.workflow._capture._required_schema_version == 2
    assert real_app.state.workflow._capture._motion_preparer is real_app.state.source
    assert demo_app.state.workflow is None


def test_runtime_dependencies_include_websocket_server() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    dependencies = project["project"]["dependencies"]

    assert any(dependency.startswith("websockets") for dependency in dependencies)


def test_model_dependencies_match_reproducible_r4_constraints() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    dependencies = set(project["project"]["dependencies"])
    constraints = {
        line
        for line in Path("constraints.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    }
    expected_pins = {
        "joblib==1.4.2",
        "numpy==1.26.4",
        "scikit-learn==1.5.2",
    }

    assert expected_pins <= dependencies
    assert constraints == expected_pins
    assert {
        f"joblib=={version('joblib')}",
        f"numpy=={version('numpy')}",
        f"scikit-learn=={version('scikit-learn')}",
    } == expected_pins


def test_uvicorn_selects_a_real_websocket_protocol(tmp_path: Path) -> None:
    config = uvicorn.Config(
        build_application(
            env_path=tmp_path / ".env",
            demo=True,
            environ={
                "DATA_ROOT": "/tmp/asl-glove-test/recordings",
                "MODEL_ROOT": "/tmp/asl-glove-test/models",
            },
        ),
        ws="auto",
    )

    config.load()

    assert config.ws_protocol_class is not None


def test_caption_factories_are_immutable() -> None:
    recorder = FactoryRecorder()
    factories = recorder.factories()

    with pytest.raises(FrozenInstanceError):
        factories.microphone_factory = recorder.microphone  # type: ignore[misc]


def test_caption_cleanup_budgets_cover_adapters_and_controller_exceeds_session() -> None:
    budgets = CaptionCleanupBudgets()

    assert budgets.session_timeout_s == 12.0
    assert budgets.adapter_operation_timeout_s == 5.0
    assert budgets.control_operation_timeout_s == 1.0
    assert budgets.controller_timeout_s == 14.0
    assert budgets.controller_timeout_s > budgets.session_timeout_s

    with pytest.raises(ValueError, match=r"controller_timeout_s.*session_timeout_s"):
        CaptionCleanupBudgets(
            session_timeout_s=2.0,
            adapter_operation_timeout_s=1.0,
            control_operation_timeout_s=0.5,
            controller_timeout_s=2.0,
        )


def test_disabled_caption_service_constructs_no_caption_or_lcd_component() -> None:
    recorder = FactoryRecorder()
    settings = caption_settings(CAPTION_SERVICE_ENABLED="false", LCD_ENABLED="true")

    controller = build_caption_controller(
        settings=settings,
        hub=SensorHub(),
        factories=recorder.factories(),
    )

    assert controller is None
    assert recorder.calls == []


@pytest.mark.anyio
async def test_blank_key_keeps_dashboard_and_optional_lcd_available_without_audio() -> None:
    recorder = FactoryRecorder()
    controller = build_caption_controller(
        settings=caption_settings(OPENAI_API_KEY="", LCD_ENABLED="true"),
        hub=SensorHub(),
        factories=recorder.factories(),
    )
    assert controller is not None

    snapshot = await controller.startup()

    assert snapshot.available is False
    assert snapshot.status == "not_listening"
    assert recorder.display.started == 1
    assert [name for name, _ in recorder.calls] == [
        "display_sink.factory",
        "display_worker.factory",
    ]

    with pytest.raises(CaptionControllerError) as captured:
        await controller.set_listening(True)

    assert captured.value.code == "caption_api_key_missing"
    assert captured.value.message == (
        "OPENAI_API_KEY is required to start caption listening on this R4."
    )
    rejected = await controller.current_snapshot()
    assert rejected.available is False
    assert rejected.status == "not_listening"
    assert rejected.enabled is False
    await controller.shutdown()


@pytest.mark.anyio
async def test_configured_audio_factories_remain_lazy_until_listening_is_enabled() -> None:
    recorder = FactoryRecorder()
    cleanup_budgets = CaptionCleanupBudgets(
        session_timeout_s=0.3,
        adapter_operation_timeout_s=0.08,
        control_operation_timeout_s=0.03,
        controller_timeout_s=0.4,
    )
    controller = build_caption_controller(
        settings=caption_settings(
            AUDIO_DEVICE="plughw:CARD=Device,DEV=0",
            CAPTION_MODEL="gpt-realtime-whisper",
            CAPTION_DELAY="minimal",
        ),
        hub=SensorHub(),
        factories=recorder.factories(),
        cleanup_budgets=cleanup_budgets,
    )
    assert controller is not None
    assert recorder.calls == []

    await controller.startup()
    assert recorder.calls == []
    snapshot = await controller.set_listening(True)

    assert snapshot.status == "listening"
    microphone_kwargs = next(
        kwargs for name, kwargs in recorder.calls if name == "microphone.factory"
    )
    provider_kwargs = next(kwargs for name, kwargs in recorder.calls if name == "provider.factory")
    session_kwargs = next(kwargs for name, kwargs in recorder.calls if name == "session.factory")
    assert microphone_kwargs == {
        "device": "plughw:CARD=Device,DEV=0",
        "sample_rate": 24_000,
        "frame_ms": 20,
    }
    assert provider_kwargs["model"] == "gpt-realtime-whisper"
    assert provider_kwargs["delay"] == "minimal"
    assert provider_kwargs["api_key"] == "sk-private-test-value"
    assert session_kwargs["cleanup_timeout_s"] == 0.3
    assert session_kwargs["operation_timeout_s"] == 0.08
    assert session_kwargs["control_operation_timeout_s"] == 0.03
    assert controller._cleanup_timeout_s == 0.4
    await controller.set_listening(False)
    await controller.shutdown()


def test_lcd_disabled_never_calls_the_display_sink_factory() -> None:
    recorder = FactoryRecorder()

    controller = build_caption_controller(
        settings=caption_settings(LCD_ENABLED="false"),
        hub=SensorHub(),
        factories=recorder.factories(),
    )

    assert controller is not None
    assert "display_sink.factory" not in [name for name, _ in recorder.calls]


@pytest.mark.anyio
async def test_lcd_initialization_failure_is_generic_and_does_not_disable_listening() -> None:
    secret = "sk-display-driver-secret"
    recorder = FactoryRecorder(sink_error=RuntimeError(secret))
    controller = build_caption_controller(
        settings=caption_settings(LCD_ENABLED="true"),
        hub=SensorHub(),
        factories=recorder.factories(),
    )
    assert controller is not None

    started = await controller.startup()
    listening = await controller.set_listening(True)

    assert started.display_error == "LCD display unavailable."
    assert secret not in repr(started)
    assert listening.status == "listening"
    assert listening.display_error == "LCD display unavailable."
    await controller.shutdown()


@pytest.mark.anyio
async def test_lcd_worker_factory_failure_closes_sink_and_keeps_listening_available() -> None:
    secret = "sk-worker-construction-secret"
    recorder = FactoryRecorder(worker_error=RuntimeError(secret))
    controller = build_caption_controller(
        settings=caption_settings(LCD_ENABLED="true"),
        hub=SensorHub(),
        factories=recorder.factories(),
    )
    assert controller is not None

    assert recorder.sink.close_calls == 1
    started = await controller.startup()
    listening = await controller.set_listening(True)

    assert started.display_error == "LCD display unavailable."
    assert listening.status == "listening"
    assert listening.display_error == "LCD display unavailable."
    assert secret not in repr(listening)
    assert recorder.sink.close_calls == 1
    await controller.shutdown()
    assert recorder.sink.close_calls == 1


@pytest.mark.anyio
async def test_display_worker_callback_reports_only_a_generic_safe_error() -> None:
    recorder = FactoryRecorder()
    controller = build_caption_controller(
        settings=caption_settings(LCD_ENABLED="true"),
        hub=SensorHub(),
        factories=recorder.factories(),
    )
    assert controller is not None
    await controller.startup()

    await recorder.display_error_callback("driver leaked sk-callback-secret")
    failed = await controller.current_snapshot()
    await recorder.display_error_callback(None)
    recovered = await controller.current_snapshot()

    assert failed.display_error == "LCD display unavailable."
    assert "sk-callback-secret" not in repr(failed)
    assert recovered.display_error is None
    await controller.shutdown()


def test_build_application_shares_one_explicit_hub_with_caption_controller(
    tmp_path: Path,
) -> None:
    recorder = FactoryRecorder()

    app = build_application(
        env_path=tmp_path / ".env",
        demo=True,
        environ={
            "DATA_ROOT": "/tmp/asl-glove-test/recordings",
            "MODEL_ROOT": "/tmp/asl-glove-test/models",
            "CAPTION_SERVICE_ENABLED": "true",
            "OPENAI_API_KEY": "sk-private-test-value",
        },
        caption_factories=recorder.factories(),
    )

    assert app.state.caption_controller is not None
    assert app.state.caption_controller.hub is app.state.hub
    assert app.state.caption_controller._cleanup_timeout_s == 14.0
    assert (
        app.state.caption_controller._cleanup_timeout_s > CaptionCleanupBudgets().session_timeout_s
    )


def test_demo_changes_only_sensor_source_and_keeps_real_audio_configuration_lazy(
    tmp_path: Path,
) -> None:
    recorder = FactoryRecorder()

    app = build_application(
        env_path=tmp_path / ".env",
        demo=True,
        environ={
            "DATA_ROOT": "/tmp/asl-glove-test/recordings",
            "MODEL_ROOT": "/tmp/asl-glove-test/models",
            "CAPTION_SERVICE_ENABLED": "true",
            "OPENAI_API_KEY": "sk-private-test-value",
            "AUDIO_DEVICE": "plughw:CARD=Device,DEV=0",
        },
        caption_factories=recorder.factories(),
    )

    assert isinstance(app.state.source, DemoSensorSource)
    assert app.state.settings.audio_device == "plughw:CARD=Device,DEV=0"
    assert recorder.calls == []


def test_disabled_application_has_no_caption_controller_even_when_lcd_is_enabled(
    tmp_path: Path,
) -> None:
    recorder = FactoryRecorder()

    app = build_application(
        env_path=tmp_path / ".env",
        demo=True,
        environ={
            "DATA_ROOT": "/tmp/asl-glove-test/recordings",
            "MODEL_ROOT": "/tmp/asl-glove-test/models",
            "CAPTION_SERVICE_ENABLED": "false",
            "LCD_ENABLED": "true",
        },
        caption_factories=recorder.factories(),
    )

    assert app.state.caption_controller is None
    assert recorder.calls == []


def test_blank_key_application_returns_safe_structured_configuration_error(
    tmp_path: Path,
) -> None:
    app = build_application(
        env_path=tmp_path / ".env",
        demo=True,
        environ={
            "DATA_ROOT": str(tmp_path / "recordings"),
            "MODEL_ROOT": str(tmp_path / "models"),
            "CAPTION_SERVICE_ENABLED": "true",
            "OPENAI_API_KEY": "",
        },
    )

    with TestClient(app) as client:
        response = client.put("/api/captions/listening", json={"enabled": True})

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "caption_api_key_missing",
            "message": "OPENAI_API_KEY is required to start caption listening on this R4.",
        }
    }
    assert "sk-" not in response.text
