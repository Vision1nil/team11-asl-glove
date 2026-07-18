import os
import stat
import subprocess
from pathlib import Path
from shutil import copyfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVICE_UNIT = PROJECT_ROOT / "deploy/systemd/asl-glove-dashboard.service"
INSTALLER = PROJECT_ROOT / "scripts/install_dashboard_service.sh"
README = PROJECT_ROOT / "README.md"
SITE_HELPER = PROJECT_ROOT / "scripts/asl-glove-site"
MAC_CONNECTION_DOC = PROJECT_ROOT / "docs/mac-dashboard-connection.md"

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


def _read_log(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _fake_site_commands(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    fake_bin = tmp_path / "site-fake-bin"
    fake_bin.mkdir()
    logs = {name: tmp_path / f"{name}.log" for name in ("ssh", "curl", "open", "lsof", "sleep")}
    _write_executable(
        fake_bin / "ssh",
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${SSH_LOG:?}"
if [[ "$*" == *" -O check asl-r4" ]]; then
  exit "${SSH_MASTER_EXIT:?}"
fi
if [[ "$*" == *" -O exit asl-r4" ]]; then
  exit "${SSH_EXIT_EXIT:-0}"
fi
if [[ "$*" == *" systemctl --user start asl-glove-dashboard.service" ]]; then
  exit "${SSH_SYSTEMCTL_EXIT:-0}"
fi
if [[ "$*" == "-M "* ]]; then
  exit "${SSH_TUNNEL_EXIT:-0}"
fi
exit 97
""",
    )
    _write_executable(
        fake_bin / "curl",
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${CURL_LOG:?}"
case "${CURL_MODE:-real}" in
  real)
    printf '%s\\n' '{"source":{"simulated":false}}'
    ;;
  simulated)
    printf '%s\\n' '{"source":{"simulated":true}}'
    ;;
  timeout)
    exit 28
    ;;
  *)
    exit 96
    ;;
esac
""",
    )
    _write_executable(
        fake_bin / "open",
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${OPEN_LOG:?}"
""",
    )
    _write_executable(
        fake_bin / "lsof",
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${LSOF_LOG:?}"
exit "${LSOF_EXIT:?}"
""",
    )
    _write_executable(
        fake_bin / "sleep",
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${SLEEP_LOG:?}"
""",
    )
    return fake_bin, logs


def _run_site_helper(
    tmp_path: Path,
    *arguments: str,
    master_exit: int = 1,
    lsof_exit: int = 1,
    curl_mode: str = "real",
    systemctl_exit: int = 0,
    stale_socket: bool = False,
    health_attempts: str = "2",
    python3_command: str | None = None,
    ssh_dir_mode: int = 0o755,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Path], Path]:
    assert SITE_HELPER.is_file(), f"missing helper: {SITE_HELPER}"
    fake_bin, logs = _fake_site_commands(tmp_path)
    home = tmp_path / "home"
    ssh_dir = home / ".ssh"
    ssh_dir.mkdir(parents=True)
    ssh_dir.chmod(ssh_dir_mode)
    control_socket = ssh_dir / "asl-glove-dashboard.sock"
    if stale_socket:
        control_socket.touch()

    env = os.environ.copy()
    env.update(
        {
            "CURL_LOG": str(logs["curl"]),
            "CURL_MODE": curl_mode,
            "HOME": str(home),
            "LSOF_EXIT": str(lsof_exit),
            "LSOF_LOG": str(logs["lsof"]),
            "OPEN_LOG": str(logs["open"]),
            "PATH": f"{fake_bin}{os.pathsep}{env['PATH']}",
            "SLEEP_LOG": str(logs["sleep"]),
            "SSH_LOG": str(logs["ssh"]),
            "SSH_MASTER_EXIT": str(master_exit),
            "SSH_SYSTEMCTL_EXIT": str(systemctl_exit),
            "ASL_GLOVE_SITE_HEALTH_ATTEMPTS": health_attempts,
        }
    )
    if python3_command is not None:
        env["ASL_GLOVE_SITE_PYTHON3"] = python3_command
    result = subprocess.run(
        [str(SITE_HELPER), *arguments],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, logs, control_socket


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


def test_site_helper_is_executable_and_has_the_safe_tunnel_contract() -> None:
    assert SITE_HELPER.is_file()
    assert stat.S_IMODE(SITE_HELPER.stat().st_mode) == 0o755

    helper = SITE_HELPER.read_text(encoding="utf-8")
    for required in (
        'SSH_HOST="asl-r4"',
        'CONTROL_SOCKET="${HOME}/.ssh/asl-glove-dashboard.sock"',
        'ssh -S "$CONTROL_SOCKET" -O check "$SSH_HOST"',
        "-o ExitOnForwardFailure=yes",
        "-o ServerAliveInterval=30",
        "-o ServerAliveCountMax=3",
        "-L 127.0.0.1:8000:127.0.0.1:8000",
        "systemctl --user start asl-glove-dashboard.service",
        "http://127.0.0.1:8000/api/status",
        "json.load",
        'ssh -S "$CONTROL_SOCKET" -O exit "$SSH_HOST"',
    ):
        assert required in helper
    for prohibited in ("StrictHostKeyChecking=no", "grep", "--demo"):
        assert prohibited not in helper


def test_site_start_reuses_a_healthy_master_and_opens_dashboard(tmp_path: Path) -> None:
    result, logs, _ = _run_site_helper(tmp_path, "start", master_exit=0)

    assert result.returncode == 0, result.stderr
    ssh_calls = _read_log(logs["ssh"])
    assert ssh_calls[0].endswith("-O check asl-r4")
    assert not any(call.startswith("-M ") for call in ssh_calls)
    assert any(
        call.endswith("asl-r4 systemctl --user start asl-glove-dashboard.service")
        for call in ssh_calls
    )
    assert _read_log(logs["lsof"]) == []
    assert _read_log(logs["curl"]) == [
        "--fail --silent --show-error --max-time 2 http://127.0.0.1:8000/api/status"
    ]
    assert _read_log(logs["open"]) == ["http://127.0.0.1:8000/predict"]
    assert "Reusing the active dashboard tunnel." in result.stdout


def test_site_start_removes_a_proven_stale_socket_before_new_tunnel(
    tmp_path: Path,
) -> None:
    result, logs, control_socket = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
        stale_socket=True,
    )

    assert result.returncode == 0, result.stderr
    assert not control_socket.exists()
    assert _read_log(logs["lsof"]) == ["-nP -iTCP:8000 -sTCP:LISTEN -t"]
    assert any(call.startswith("-M ") for call in _read_log(logs["ssh"]))
    assert "Removed a stale dashboard control socket." in result.stdout


def test_site_start_rejects_an_unrelated_local_port_conflict(tmp_path: Path) -> None:
    result, logs, _ = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
        lsof_exit=0,
    )

    assert result.returncode != 0
    assert "Local port 8000 is already in use by an unrelated process." in result.stderr
    assert len(_read_log(logs["ssh"])) == 1
    assert not any(call.startswith("-M ") for call in _read_log(logs["ssh"]))
    assert _read_log(logs["curl"]) == []
    assert _read_log(logs["open"]) == []


def test_site_start_uses_exact_forwarding_and_liveness_options(tmp_path: Path) -> None:
    result, logs, control_socket = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
    )

    assert result.returncode == 0, result.stderr
    assert (
        f"-M -S {control_socket} -fN -o ExitOnForwardFailure=yes "
        "-o ServerAliveInterval=30 -o ServerAliveCountMax=3 "
        "-L 127.0.0.1:8000:127.0.0.1:8000 asl-r4"
    ) in _read_log(logs["ssh"])


def test_site_start_closes_only_a_new_tunnel_after_health_timeout(
    tmp_path: Path,
) -> None:
    result, logs, control_socket = _run_site_helper(
        tmp_path,
        "start",
        curl_mode="timeout",
    )

    assert result.returncode != 0
    assert "Dashboard health check timed out." in result.stderr
    assert len(_read_log(logs["curl"])) == 2
    assert _read_log(logs["sleep"]) == ["1"]
    assert (f"-S {control_socket} -O exit asl-r4") in _read_log(logs["ssh"])
    assert _read_log(logs["open"]) == []


def test_site_start_closes_new_tunnel_when_remote_service_start_fails(
    tmp_path: Path,
) -> None:
    result, logs, control_socket = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
        systemctl_exit=1,
    )

    assert result.returncode == 1
    assert "Could not start asl-glove-dashboard.service on the R4." in result.stderr
    assert (f"-S {control_socket} -O exit asl-r4") in _read_log(logs["ssh"])
    assert _read_log(logs["curl"]) == []
    assert _read_log(logs["open"]) == []


def test_site_start_preserves_reused_tunnel_when_remote_service_start_fails(
    tmp_path: Path,
) -> None:
    result, logs, _ = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
        master_exit=0,
        systemctl_exit=1,
    )

    assert result.returncode == 1
    assert "Could not start asl-glove-dashboard.service on the R4." in result.stderr
    assert not any(" -O exit " in call for call in _read_log(logs["ssh"]))
    assert _read_log(logs["curl"]) == []
    assert _read_log(logs["open"]) == []


def test_site_start_requires_python3_before_any_ssh_or_health_work(
    tmp_path: Path,
) -> None:
    result, logs, _ = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
        python3_command="definitely-missing-asl-glove-python3",
    )

    assert result.returncode == 1
    assert "python3 is required" in result.stderr
    for command in ("ssh", "curl", "open", "lsof", "sleep"):
        assert _read_log(logs[command]) == []


def test_site_start_rejects_invalid_health_attempts_with_exit_two(
    tmp_path: Path,
) -> None:
    result, logs, _ = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
        health_attempts="0",
    )

    assert result.returncode == 2
    assert "must be an integer from 1 to 30" in result.stderr
    assert _read_log(logs["ssh"]) == []


def test_site_start_enforces_private_ssh_directory_permissions(tmp_path: Path) -> None:
    result, _, control_socket = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
        ssh_dir_mode=0o777,
    )

    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(control_socket.parent.stat().st_mode) == 0o700


def test_site_start_rejects_simulated_source_and_closes_new_tunnel(
    tmp_path: Path,
) -> None:
    result, logs, control_socket = _run_site_helper(
        tmp_path,
        "start",
        curl_mode="simulated",
    )

    assert result.returncode != 0
    assert "simulated source" in result.stderr
    assert len(_read_log(logs["curl"])) == 1
    assert _read_log(logs["sleep"]) == []
    assert (f"-S {control_socket} -O exit asl-r4") in _read_log(logs["ssh"])
    assert _read_log(logs["open"]) == []


def test_site_start_no_open_skips_browser_launch(tmp_path: Path) -> None:
    result, logs, _ = _run_site_helper(
        tmp_path,
        "start",
        "--no-open",
    )

    assert result.returncode == 0, result.stderr
    assert _read_log(logs["open"]) == []
    assert "http://127.0.0.1:8000/predict" in result.stdout


def test_site_stop_exits_the_controlled_master(tmp_path: Path) -> None:
    result, logs, control_socket = _run_site_helper(
        tmp_path,
        "stop",
        master_exit=0,
    )

    assert result.returncode == 0, result.stderr
    assert _read_log(logs["ssh"]) == [
        f"-S {control_socket} -O check asl-r4",
        f"-S {control_socket} -O exit asl-r4",
    ]
    assert _read_log(logs["curl"]) == []
    assert _read_log(logs["lsof"]) == []
    assert "Dashboard tunnel stopped." in result.stdout


def test_site_status_reports_active_tunnel_and_real_health(tmp_path: Path) -> None:
    result, logs, _ = _run_site_helper(
        tmp_path,
        "status",
        master_exit=0,
    )

    assert result.returncode == 0, result.stderr
    assert "Tunnel: active" in result.stdout
    assert "Dashboard: healthy (real sensor source)" in result.stdout
    assert len(_read_log(logs["curl"])) == 1
    assert _read_log(logs["open"]) == []


def test_mac_connection_guide_pins_verified_host_identity_and_installation() -> None:
    assert MAC_CONNECTION_DOC.is_file()
    guide = MAC_CONNECTION_DOC.read_text(encoding="utf-8")
    expected_config = """Host asl-r4
  HostName team11.local
  User team11
  IdentityFile ~/.ssh/id_ed25519_codex_pi
  IdentitiesOnly yes
  StrictHostKeyChecking yes
  BatchMode yes
  PasswordAuthentication no
  ConnectTimeout 8
"""
    assert expected_config in guide
    for required in (
        "ssh-keyscan -T 5 -t ed25519 team11.local",
        "ssh-keygen -lf",
        "-E sha256",
        "SHA256:VyLZT5k9etfoUrKN6nVDaPYzildRhZhg7ln9aSEgPr8",
        "exactly one non-comment unique key",
        "ssh-keygen -F team11.local",
        'chmod 0700 "$HOME/.ssh"',
        'chmod 0600 "$HOME/.ssh/known_hosts" "$HOME/.ssh/config"',
        "ssh asl-r4 'hostname'",
        "team11",
        'mkdir -p "$HOME/.local/bin"',
        "scp asl-r4:/home/team11/asl-glove/scripts/asl-glove-site "
        '"$HOME/.local/bin/asl-glove-site"',
        'chmod 0755 "$HOME/.local/bin/asl-glove-site"',
        "asl-glove-site status",
    ):
        assert required in guide
    assert "model-dataset-management/scripts/asl-glove-site" not in guide
    assert "StrictHostKeyChecking=no" not in guide


def test_mac_connection_guide_counts_all_existing_key_types_before_trust() -> None:
    guide = MAC_CONNECTION_DOC.read_text(encoding="utf-8")

    assert guide.count("awk 'NF && $1 !~ /^#/ { print }'") >= 2
    assert '$2 == "ssh-ed25519" { print }' not in guide
    assert 'existing_key_type="$(awk' in guide
    assert '"$existing_key_type" != "ssh-ed25519"' in guide
    assert 'scan_key_type="$(awk' in guide
    assert '"$scan_key_type" != "ssh-ed25519"' in guide


def test_mac_connection_guide_checks_python3_dependency() -> None:
    guide = MAC_CONNECTION_DOC.read_text(encoding="utf-8")

    assert "command -v python3 >/dev/null 2>&1" in guide
    assert "python3 is required" in guide


def test_readme_links_mac_connection_guide_without_claiming_installation() -> None:
    readme = README.read_text(encoding="utf-8")

    assert "[Mac dashboard connection](docs/mac-dashboard-connection.md)" in readme
    assert "asl-glove-site start" in readme
    assert "asl-glove-site start --no-open" in readme
    assert "asl-glove-site stop" in readme
    assert "helper is not installed automatically" in readme
