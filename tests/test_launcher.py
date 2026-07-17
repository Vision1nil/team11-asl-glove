import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
import uvicorn

from asl_glove.launcher import build_application, load_settings
from asl_glove.packet_feed import PacketFeed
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
    assert app.state.workflow is not None
    assert app.state.workflow._data_root == tmp_path / "runtime" / "recordings"
    assert app.state.workflow._model_root == tmp_path / "runtime" / "models"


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


def test_uvicorn_selects_a_real_websocket_protocol() -> None:
    config = uvicorn.Config(
        build_application(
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
