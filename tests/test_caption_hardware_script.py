from __future__ import annotations

import importlib.util
import subprocess
import sys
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

    exit_code = module.run(
        module.build_parser().parse_args(["--check", "all"]),
        model_reader=lambda: "MacBook Pro",
        settings_loader=settings_loader,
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
    assert "pip install -e '.[r4]'" in guide
    assert "OPENAI_API_KEY=" in guide
    assert "OPENAI_API_KEY=sk-" not in guide
    assert "raspi-config nonint do_spi 0" in guide
    assert "/dev/spidev0.0" in guide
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
