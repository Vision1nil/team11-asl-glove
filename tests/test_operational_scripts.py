import os
import stat
import subprocess
from pathlib import Path
from shutil import copyfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVICE_UNIT = PROJECT_ROOT / "deploy/systemd/asl-glove-dashboard.service"
INSTALLER = PROJECT_ROOT / "scripts/install_dashboard_service.sh"
README = PROJECT_ROOT / "README.md"

EXPECTED_SERVICE_UNIT = """[Unit]
Description=Team 11 ASL glove dashboard

[Service]
Type=simple
WorkingDirectory=/home/team11/asl-glove
ExecStart=/home/team11/asl-glove/.venv/bin/python /home/team11/asl-glove/scripts/run_dashboard.py
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
"""


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _copy_installer_fixture(tmp_path: Path) -> Path:
    source_root = tmp_path / "installer-source"
    isolated_installer = source_root / "scripts/install_dashboard_service.sh"
    isolated_unit = source_root / "deploy/systemd/asl-glove-dashboard.service"
    isolated_installer.parent.mkdir(parents=True, exist_ok=True)
    isolated_unit.parent.mkdir(parents=True, exist_ok=True)
    copyfile(INSTALLER, isolated_installer)
    copyfile(SERVICE_UNIT, isolated_unit)
    isolated_installer.chmod(0o755)
    return isolated_installer


def _fake_install_root(
    tmp_path: Path,
    *,
    include_repo: bool = True,
    include_venv: bool = True,
) -> tuple[Path, Path | None]:
    install_root = tmp_path / "install-root"
    if not include_repo:
        return install_root, None

    repo = install_root / "home/team11/asl-glove"
    (repo / ".git").mkdir(parents=True)
    if include_venv:
        python = repo / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        _write_executable(python, "#!/usr/bin/env sh\nexit 0\n")
    return install_root, repo


def _fake_commands(tmp_path: Path, *, user: str) -> tuple[Path, Path]:
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir(exist_ok=True)
    systemctl_log = tmp_path / "systemctl.log"
    _write_executable(
        fake_bin / "id",
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "-un" ]]; then
  printf '%s\\n' "{user}"
  exit 0
fi
exit 2
""",
    )
    _write_executable(
        fake_bin / "systemctl",
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${SYSTEMCTL_LOG:?}"
if [[ "$*" == "--user is-active --quiet asl-glove-dashboard.service" ]]; then
  exit "${SYSTEMCTL_ACTIVE_EXIT:-1}"
fi
exit 0
""",
    )
    return fake_bin, systemctl_log


def _run_installer(
    tmp_path: Path,
    *,
    install_root: Path,
    user: str = "team11",
    active_exit: int = 1,
    dry_run: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    assert INSTALLER.is_file()
    isolated_installer = _copy_installer_fixture(tmp_path)
    fake_bin, systemctl_log = _fake_commands(tmp_path, user=user)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "ASL_GLOVE_INSTALL_TEST_ROOT": str(install_root),
            "HOME": str(home),
            "PATH": f"{fake_bin}{os.pathsep}{env['PATH']}",
            "SYSTEMCTL_ACTIVE_EXIT": str(active_exit),
            "SYSTEMCTL_LOG": str(systemctl_log),
        }
    )
    command = [str(isolated_installer)]
    if dry_run:
        command.append("--dry-run")
    result = subprocess.run(
        command,
        cwd=isolated_installer.parents[1],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, home, systemctl_log


def test_installer_fixture_uses_noncanonical_source_tree(tmp_path: Path) -> None:
    isolated_installer = _copy_installer_fixture(tmp_path)
    isolated_root = isolated_installer.parents[1]
    isolated_unit = isolated_root / "deploy/systemd/asl-glove-dashboard.service"

    assert isolated_installer.resolve() != INSTALLER.resolve()
    assert isolated_installer.parent != Path("/home/team11/asl-glove/scripts")
    assert isolated_installer.read_bytes() == INSTALLER.read_bytes()
    assert isolated_unit.read_bytes() == SERVICE_UNIT.read_bytes()


def test_dashboard_user_unit_matches_real_loopback_contract() -> None:
    assert SERVICE_UNIT.read_text(encoding="utf-8") == EXPECTED_SERVICE_UNIT

    unit = SERVICE_UNIT.read_text(encoding="utf-8")
    for prohibited in ("0.0.0.0", "--demo", "/etc/systemd", "sudo"):
        assert prohibited not in unit


def test_installer_is_executable_and_has_no_system_or_env_shortcuts() -> None:
    assert INSTALLER.is_file()
    assert stat.S_IMODE(INSTALLER.stat().st_mode) & stat.S_IXUSR

    installer = INSTALLER.read_text(encoding="utf-8")
    assert "/home/team11/asl-glove" in installer
    assert "${HOME}/.config/systemd/user" in installer
    assert "systemctl --user" in installer
    for prohibited in (".env", "/etc/systemd", "sudo", "0.0.0.0", "--demo"):
        assert prohibited not in installer


def test_installer_copies_unit_and_starts_inactive_user_service(tmp_path: Path) -> None:
    install_root, repo = _fake_install_root(tmp_path)
    assert repo is not None
    env_file = repo / ".env"
    env_file.write_text("SERIAL_PORT=/dev/serial/by-id/test-device\n", encoding="utf-8")

    result, home, systemctl_log = _run_installer(
        tmp_path,
        install_root=install_root,
        active_exit=1,
    )

    assert result.returncode == 0, result.stderr
    installed_unit = home / ".config/systemd/user/asl-glove-dashboard.service"
    assert installed_unit.read_text(encoding="utf-8") == EXPECTED_SERVICE_UNIT
    assert stat.S_IMODE(installed_unit.stat().st_mode) == 0o644
    assert systemctl_log.read_text(encoding="utf-8").splitlines() == [
        "--user daemon-reload",
        "--user enable asl-glove-dashboard.service",
        "--user is-active --quiet asl-glove-dashboard.service",
        "--user start asl-glove-dashboard.service",
    ]
    assert env_file.read_text(encoding="utf-8") == ("SERIAL_PORT=/dev/serial/by-id/test-device\n")
    assert "systemctl --user status asl-glove-dashboard.service" in result.stdout
    assert "journalctl --user-unit asl-glove-dashboard.service" in result.stdout


def test_installer_is_idempotent_and_restarts_an_active_service(tmp_path: Path) -> None:
    install_root, _ = _fake_install_root(tmp_path)
    first, home, systemctl_log = _run_installer(
        tmp_path,
        install_root=install_root,
        active_exit=1,
    )
    assert first.returncode == 0, first.stderr
    installed_unit = home / ".config/systemd/user/asl-glove-dashboard.service"
    first_mtime = installed_unit.stat().st_mtime_ns
    systemctl_log.write_text("", encoding="utf-8")

    second, second_home, second_systemctl_log = _run_installer(
        tmp_path,
        install_root=install_root,
        active_exit=0,
    )

    assert second.returncode == 0, second.stderr
    assert second_home == home
    assert second_systemctl_log == systemctl_log
    assert installed_unit.stat().st_mtime_ns == first_mtime
    assert "already up to date" in second.stdout
    assert systemctl_log.read_text(encoding="utf-8").splitlines() == [
        "--user daemon-reload",
        "--user enable asl-glove-dashboard.service",
        "--user is-active --quiet asl-glove-dashboard.service",
        "--user restart asl-glove-dashboard.service",
    ]


def test_dry_run_reports_actions_without_writes_or_systemctl_calls(tmp_path: Path) -> None:
    install_root, repo = _fake_install_root(tmp_path)
    assert repo is not None
    env_file = repo / ".env"
    env_file.write_text("KEEP=this-value\n", encoding="utf-8")

    result, home, systemctl_log = _run_installer(
        tmp_path,
        install_root=install_root,
        dry_run=True,
    )

    assert result.returncode == 0, result.stderr
    assert list(home.iterdir()) == []
    assert not systemctl_log.exists()
    assert env_file.read_text(encoding="utf-8") == "KEEP=this-value\n"
    assert "DRY RUN" in result.stdout
    assert "Would create directory" in result.stdout
    assert "Would install" in result.stdout
    assert "systemctl --user daemon-reload" in result.stdout
    assert "systemctl --user enable asl-glove-dashboard.service" in result.stdout
    assert "start or restart asl-glove-dashboard.service" in result.stdout


def test_installer_rejects_a_user_other_than_team11(tmp_path: Path) -> None:
    install_root, _ = _fake_install_root(tmp_path)

    result, home, systemctl_log = _run_installer(
        tmp_path,
        install_root=install_root,
        user="not-team11",
    )

    assert result.returncode != 0
    assert "must be run as team11" in result.stderr
    assert list(home.iterdir()) == []
    assert not systemctl_log.exists()


def test_installer_rejects_a_missing_canonical_repository(tmp_path: Path) -> None:
    install_root, _ = _fake_install_root(tmp_path, include_repo=False)

    result, home, systemctl_log = _run_installer(
        tmp_path,
        install_root=install_root,
    )

    assert result.returncode != 0
    assert "canonical repository is missing: /home/team11/asl-glove" in result.stderr
    assert list(home.iterdir()) == []
    assert not systemctl_log.exists()


def test_installer_rejects_a_missing_canonical_virtual_environment(tmp_path: Path) -> None:
    install_root, _ = _fake_install_root(tmp_path, include_venv=False)

    result, home, systemctl_log = _run_installer(
        tmp_path,
        install_root=install_root,
    )

    assert result.returncode != 0
    assert "virtual environment is missing" in result.stderr
    assert "/home/team11/asl-glove/.venv/bin/python" in result.stderr
    assert list(home.iterdir()) == []
    assert not systemctl_log.exists()


def test_readme_documents_checked_in_service_without_claiming_rollout() -> None:
    readme = README.read_text(encoding="utf-8")

    assert "scripts/install_dashboard_service.sh --dry-run" in readme
    assert "scripts/install_dashboard_service.sh" in readme
    assert ".venv/bin/python scripts/run_dashboard.py" in readme
    assert "is not installed or started automatically" in readme
