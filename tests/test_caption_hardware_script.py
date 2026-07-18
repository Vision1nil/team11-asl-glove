from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from asl_glove.captions import CaptionDisplayView
from asl_glove.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_caption_hardware.py"
SECRET = "sk-test-this-must-never-be-printed"
BASE_VALUES = {
    "DATA_ROOT": "/home/team11/asl-glove-runtime/recordings",
    "MODEL_ROOT": "/home/team11/asl-glove-runtime/models",
    "SENSOR_SOURCE": "serial",
    "SERIAL_PORT": ("/dev/serial/by-id/usb-Adafruit_Feather_ESP32-S3_70:04:1d:ce:00:1c-if00"),
    "CAPTION_SERVICE_ENABLED": "true",
    "OPENAI_API_KEY": SECRET,
    "AUDIO_DEVICE": "plughw:CARD=Device,DEV=0",
    "LCD_ENABLED": "true",
    "LCD_CS_PIN": "CE0",
    "LCD_DC_PIN": "D25",
    "LCD_RESET_PIN": "D24",
    "LCD_BACKLIGHT_PIN": "",
    "LCD_ROTATION": "90",
    "LCD_BAUDRATE": "24000000",
}


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_caption_hardware", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def settings(**overrides: str) -> Settings:
    return Settings.from_mapping(BASE_VALUES | overrides)


def gpio_preflight_result(
    module: ModuleType,
    *,
    classic_version: str | None,
    compatibility_version: str | None,
    module_origin: str | None,
    blinka_requirements: tuple[str, ...] | None = ("Adafruit-PlatformDetect>=3.70.1",),
) -> object:
    versions = {
        "RPi.GPIO": classic_version,
        "rpi-lgpio": compatibility_version,
    }

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="plughw:CARD=Device,DEV=0\n",
            stderr="",
        )

    results = module.check_preflight(
        settings(),
        command_runner=runner,
        executable_finder=lambda _name: "/usr/bin/arecord",
        path_exists=lambda _path: True,
        distribution_lookup=versions.get,
        module_origin_lookup=lambda _name: module_origin,
        requirements_lookup=lambda _name: blinka_requirements,
    )
    return next(result for result in results if result.name == "GPIO compatibility")


def blinka_preflight_result(
    module: ModuleType,
    requirements: tuple[str, ...] | None,
) -> object:
    versions = {
        "RPi.GPIO": None,
        "rpi-lgpio": "0.6",
    }

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="plughw:CARD=Device,DEV=0\n",
            stderr="",
        )

    results = module.check_preflight(
        settings(),
        command_runner=runner,
        executable_finder=lambda _name: "/usr/bin/arecord",
        path_exists=lambda _path: True,
        distribution_lookup=versions.get,
        module_origin_lookup=lambda _name: "/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py",
        requirements_lookup=lambda _name: requirements,
    )
    return next(result for result in results if result.name == "Blinka metadata")


def test_help_exposes_only_bounded_real_hardware_checks() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "--env" in completed.stdout
    assert "--check {preflight,audio,lcd,all}" in completed.stdout
    assert "--capture-seconds" in completed.stdout
    assert "--lcd-hold-seconds" in completed.stdout
    assert "simulate" not in completed.stdout.lower()
    assert "demo" not in completed.stdout.lower()


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--capture-seconds", "0"),
        ("--capture-seconds", "10.1"),
        ("--lcd-hold-seconds", "-0.1"),
        ("--lcd-hold-seconds", "30.1"),
        ("--capture-seconds", "nan"),
    ],
)
def test_hardware_check_durations_are_finite_and_bounded(
    option: str,
    value: str,
) -> None:
    module = load_script()

    with pytest.raises(SystemExit):
        module.build_parser().parse_args([option, value])


def test_off_r4_is_an_honest_skip_with_exit_two_and_no_checks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_script()
    called = False

    def settings_loader(_path: Path) -> Settings:
        nonlocal called
        called = True
        return settings()

    def unexpected_gpio_probe(_name: str) -> str | None:
        raise AssertionError("GPIO metadata or modules must not be probed off the R4")

    exit_code = module.run(
        module.build_parser().parse_args(["--check", "all"]),
        model_reader=lambda: "MacBook Pro",
        settings_loader=settings_loader,
        distribution_lookup=unexpected_gpio_probe,
        module_origin_lookup=unexpected_gpio_probe,
        requirements_lookup=unexpected_gpio_probe,
    )

    output = capsys.readouterr().out
    assert exit_code == 2
    assert "SKIP" in output
    assert "R4" in output
    assert "real hardware checks were not run" in output
    assert "PASS" not in output
    assert SECRET not in output
    assert called is False


def test_preflight_lists_and_checks_the_configured_alsa_device_without_recording(
    tmp_path: Path,
) -> None:
    module = load_script()
    commands: list[list[str]] = []

    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        assert kwargs["shell"] is False
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                "default\n"
                "    Default PCM\n"
                "plughw:CARD=Device,DEV=0\n"
                "    USB PnP Sound Device, USB Audio\n"
            ),
            stderr="",
        )

    results = module.check_preflight(
        settings(),
        command_runner=runner,
        executable_finder=lambda _name: "/usr/bin/arecord",
        path_exists=lambda path: (
            path
            in {
                Path("/dev/spidev0.0"),
                Path(BASE_VALUES["SERIAL_PORT"]),
            }
        ),
    )

    assert commands == [["/usr/bin/arecord", "-L"]]
    assert all("--file-type" not in command for command in commands)
    assert any(
        result.status == "PASS"
        and result.name == "audio device"
        and "plughw:CARD=Device,DEV=0" in result.detail
        for result in results
    )
    assert SECRET not in "\n".join(result.detail for result in results)
    assert tmp_path.exists()


def test_preflight_passes_safe_bookworm_rpi_lgpio_module() -> None:
    module = load_script()

    result = gpio_preflight_result(
        module,
        classic_version=None,
        compatibility_version="0.6",
        module_origin="/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py",
    )

    assert result.status == "PASS"
    assert "rpi-lgpio 0.6" in result.detail
    assert "/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py" in result.detail


def test_preflight_fails_when_classic_rpi_gpio_distribution_shadows_bookworm() -> None:
    module = load_script()

    result = gpio_preflight_result(
        module,
        classic_version="0.7.1",
        compatibility_version="0.6",
        module_origin="/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py",
    )

    assert result.status == "FAIL"
    assert "classic RPi.GPIO 0.7.1" in result.detail
    assert "fresh official-PyPI venv" in result.detail


def test_preflight_fails_when_lcd_enabled_without_rpi_lgpio() -> None:
    module = load_script()

    result = gpio_preflight_result(
        module,
        classic_version=None,
        compatibility_version=None,
        module_origin=None,
    )

    assert result.status == "FAIL"
    assert "rpi-lgpio is missing" in result.detail


@pytest.mark.parametrize(
    "requirement",
    [
        "RPi.GPIO",
        "rpi_gpio>=0.7.2; platform_machine == 'aarch64'",
        " RPI-GPIO[extra] @ https://example.invalid/classic.whl ",
    ],
)
def test_requirement_name_parser_canonicalizes_rpi_gpio_without_packaging(
    requirement: str,
) -> None:
    module = load_script()

    assert module._canonical_requirement_name(requirement) == "rpi-gpio"


def test_preflight_passes_official_blinka_requirements() -> None:
    module = load_script()

    result = blinka_preflight_result(
        module,
        (
            "Adafruit-PlatformDetect>=3.70.1",
            "Adafruit-PureIO>=1.1.7",
            'sysv_ipc>=1.1.0; sys_platform == "linux"',
        ),
    )

    assert result.status == "PASS"
    assert "official-compatible" in result.detail


def test_preflight_fails_piwheels_blinka_even_after_classic_gpio_was_removed() -> None:
    module = load_script()

    result = blinka_preflight_result(
        module,
        (
            "Adafruit-PlatformDetect>=3.70.1",
            'RPi.GPIO>=0.7.1; platform_machine == "aarch64"',
            "rpi_ws281x>=5.0.0",
        ),
    )

    assert result.status == "FAIL"
    assert "requires RPi.GPIO" in result.detail
    assert "piwheels rebuild" in result.detail
    assert "fresh official-PyPI venv" in result.detail


def test_preflight_fails_sensibly_when_blinka_is_missing_for_enabled_lcd() -> None:
    module = load_script()

    result = blinka_preflight_result(module, None)

    assert result.status == "FAIL"
    assert "Adafruit-Blinka is missing" in result.detail
    assert "LCD_ENABLED is true" in result.detail


def test_audio_check_captures_raw_pcm_to_memory_and_reports_rms_without_secret(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_script()
    command_seen: list[str] = []
    pcm = (1000).to_bytes(2, byteorder="little", signed=True) * 2_400

    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        command_seen.extend(command)
        assert kwargs["shell"] is False
        assert kwargs["stdout"] is subprocess.PIPE
        assert kwargs["stderr"] is subprocess.PIPE
        assert kwargs["check"] is False
        assert kwargs["timeout"] == pytest.approx(5.1)
        return subprocess.CompletedProcess(command, 0, stdout=pcm, stderr=b"")

    result = module.check_audio(
        settings(),
        capture_seconds=0.1,
        command_runner=runner,
        executable_finder=lambda _name: "/usr/bin/arecord",
    )
    module.print_result(result)

    output = capsys.readouterr().out
    assert result.status == "PASS"
    assert command_seen == [
        "/usr/bin/arecord",
        "--quiet",
        "--device",
        "plughw:CARD=Device,DEV=0",
        "--format",
        "S16_LE",
        "--channels",
        "1",
        "--rate",
        "24000",
        "--file-type",
        "raw",
        "--samples",
        "2400",
        "-",
    ]
    assert "plughw:CARD=Device,DEV=0" in output
    assert "RMS 1000.0" in output
    assert SECRET not in output
    assert all(not argument.endswith((".raw", ".wav")) for argument in command_seen)


def test_failed_audio_capture_is_not_reported_as_success() -> None:
    module = load_script()

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            command,
            1,
            stdout=b"",
            stderr=b"device unavailable",
        )

    result = module.check_audio(
        settings(),
        capture_seconds=0.1,
        command_runner=runner,
        executable_finder=lambda _name: "/usr/bin/arecord",
    )

    assert result.status == "FAIL"
    assert "RMS" not in result.detail
    assert "device unavailable" not in result.detail


def test_truncated_audio_capture_is_a_failure_without_rms_success() -> None:
    module = load_script()
    one_nonzero_sample = (1000).to_bytes(2, byteorder="little", signed=True)

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 0, stdout=one_nonzero_sample, stderr=b"")

    result = module.check_audio(
        settings(),
        capture_seconds=3,
        command_runner=runner,
        executable_finder=lambda _name: "/usr/bin/arecord",
    )

    assert result.status == "FAIL"
    assert "1 of 72000 samples" in result.detail
    assert "RMS" not in result.detail


def test_lcd_check_warns_that_spi_writes_need_visual_confirmation() -> None:
    module = load_script()
    events: list[object] = []

    class FakeSink:
        def show(self, frame: object) -> None:
            events.append(("show", frame))

        def close(self) -> None:
            events.append("close")

    class FakeRenderer:
        def render(self, view: CaptionDisplayView) -> object:
            events.append(("render", view))
            return view.body

    def sink_factory(**kwargs: object) -> FakeSink:
        events.append(("open", kwargs))
        return FakeSink()

    result = module.check_lcd(
        settings(),
        hold_seconds=0.25,
        sink_factory=sink_factory,
        renderer_factory=FakeRenderer,
        sleeper=lambda seconds: events.append(("sleep", seconds)),
    )

    assert result.status == "WARN"
    assert result.detail == (
        "SPI writes completed; visually confirm LCD STATIC TEST then NOT LISTENING"
    )
    rendered = [event[1] for event in events if isinstance(event, tuple) and event[0] == "render"]
    assert rendered[0].status == "listening"
    assert rendered[0].finalized == ("LCD STATIC TEST",)
    assert rendered[-1].status == "not_listening"
    assert rendered[-1].body == "NOT LISTENING"
    assert events[-1] == "close"
    opened = events[0]
    assert isinstance(opened, tuple)
    assert opened[1] == {
        "enabled": True,
        "chip_select": "CE0",
        "data_command": "D25",
        "reset": "D24",
        "backlight": None,
        "rotation": 90,
        "baudrate": 24_000_000,
    }


def test_lcd_failure_attempts_not_listening_cleanup_and_never_passes() -> None:
    module = load_script()
    shown: list[str] = []

    class FailingSink:
        def show(self, frame: str) -> None:
            shown.append(frame)
            if frame != "NOT LISTENING":
                raise RuntimeError(SECRET)

        def close(self) -> None:
            return

    class FakeRenderer:
        def render(self, view: CaptionDisplayView) -> str:
            return view.body

    result = module.check_lcd(
        settings(),
        hold_seconds=0,
        sink_factory=lambda **_kwargs: FailingSink(),
        renderer_factory=FakeRenderer,
        sleeper=lambda _seconds: None,
    )

    assert result.status == "FAIL"
    assert shown == ["LCD STATIC TEST", "NOT LISTENING"]
    assert SECRET not in result.detail


def test_documentation_preserves_friday_serial_path_and_exact_r4_setup() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "r4-speech-captions.md").read_text(encoding="utf-8")

    assert "optional" in readme.lower()
    assert "outside Friday" in readme
    assert "docs/r4-speech-captions.md" in readme
    assert "flex sensors -> ESP32 -> USB serial -> R4" in guide
    assert "--system-site-packages" in guide
    for package in (
        "alsa-utils",
        "fonts-dejavu-core",
        "python3-venv",
        "python3-lgpio",
        "python3-rpi-lgpio",
        "python3-spidev",
    ):
        assert package in guide
    assert (
        "PIP_CONFIG_FILE=/dev/null .venv/bin/python -m pip install "
        "--index-url https://pypi.org/simple -e '.[dev,r4]'"
    ) in guide
    assert "OPENAI_API_KEY=" in guide
    assert "OPENAI_API_KEY=sk-" not in guide
    assert "raspi-config nonint do_spi 0" in guide
    assert "/dev/spidev0.0" in guide
    assert "native hardware chip-select" in guide
    assert "does not claim GPIO8 a second time" in guide
    assert "plughw:CARD=Device,DEV=0" in guide
    assert "--file-type raw" in guide
    assert "--type raw" not in guide
    assert ("/dev/serial/by-id/usb-Adafruit_Feather_ESP32-S3_70:04:1d:ce:00:1c-if00") in guide
    for connection in (
        "VIN",
        "3.3V",
        "GPIO11",
        "GPIO10",
        "GPIO8",
        "GPIO25",
        "GPIO24",
        "BL",
    ):
        assert connection in guide
    assert "NOT LISTENING" in guide
    assert "8001" in guide
    assert "rollback" in guide.lower()


def test_guide_distinguishes_local_non_persistence_from_openai_data_controls() -> None:
    guide = (ROOT / "docs" / "r4-speech-captions.md").read_text(encoding="utf-8")
    prose = " ".join(guide.split())

    assert "does not persist audio or transcripts locally" in prose
    assert "audio is sent to OpenAI" in prose
    assert "`/v1/realtime`" in prose
    assert "no application-state retention" in prose
    assert "abuse-monitoring logs" in prose
    assert "up to 30 days" in prose
    assert "not used to train OpenAI models by default" in prose
    assert "approved" in prose
    assert "Zero Data Retention" in prose
    assert (
        "https://developers.openai.com/api/docs/guides/your-data#default-usage-policies-by-endpoint"
    ) in guide


def test_blank_key_guide_uses_disabled_ui_and_direct_localhost_put() -> None:
    guide = (ROOT / "docs" / "r4-speech-captions.md").read_text(encoding="utf-8")

    assert "control is disabled" in guide
    assert "Caption listening is unavailable on this R4." in guide
    assert "curl" in guide
    assert "-X PUT" in guide
    assert "http://127.0.0.1:8001/api/captions/listening" in guide
    assert """-d '{"enabled":true}'""" in guide
    assert "HTTP 503" in guide
    assert "OPENAI_API_KEY" in guide
    assert "Turning listening on is rejected" not in guide


def test_r4_extra_pins_the_verified_official_blinka_version() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert "Adafruit-Blinka==9.1.0" in project["project"]["optional-dependencies"]["r4"]


def test_guide_installs_official_blinka_in_a_fresh_verified_environment() -> None:
    guide = (ROOT / "docs" / "r4-speech-captions.md").read_text(encoding="utf-8")
    prose = " ".join(guide.split())
    freshness_guard = "if test -e .venv; then"
    venv_creation = "python3 -m venv --system-site-packages .venv"
    install = (
        "PIP_CONFIG_FILE=/dev/null .venv/bin/python -m pip install "
        "--index-url https://pypi.org/simple -e '.[dev,r4]'"
    )
    gpio_import = "import RPi.GPIO as GPIO"

    assert freshness_guard in guide
    assert 'echo "FAIL: .venv already exists; use a fresh candidate checkout"' in guide
    assert guide.index(freshness_guard) < guide.index("exit 1") < guide.index(venv_creation)
    assert install in guide
    assert guide.index(install) < guide.index(gpio_import)
    assert "fresh" in guide
    assert "/etc/pip.conf" in guide
    assert "piwheels" in guide
    assert "official PyPI" in guide
    assert "Adafruit-Blinka==9.1.0" in guide
    assert ".venv/bin/python -m pip show rpi-lgpio" in guide
    assert ".venv/bin/python -m pip show RPi.GPIO" in guide
    assert "/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py" in guide
    assert 'GPIO.VERSION == "0.7.2"' in guide
    assert ".venv/bin/python -m pip check" not in guide
    assert "Send2Trash 1.8.1b0" in guide
    assert 'sys-platform (=="darwin")' in guide
    assert "inherited from Bookworm" in guide
    assert "Do not downgrade pip" in guide
    assert "Do not install another Send2Trash" in guide
    assert "targeted checks above" in guide
    assert "`pip check` verification" not in guide
    assert "targeted preflight verification" in guide
    assert "pip uninstall -y RPi.GPIO" not in guide
    assert "resolver metadata mismatch" not in guide
    assert "observes SPI and stable serial paths" in prose
    assert "reports only whether an OpenAI credential is configured" in prose
