#!/usr/bin/env bash
set -euo pipefail

readonly UNIT_NAME="asl-glove-dashboard.service"
readonly CANONICAL_REPO="/home/team11/asl-glove"
readonly CANONICAL_PYTHON="${CANONICAL_REPO}/.venv/bin/python"
readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly SOURCE_UNIT="${SCRIPT_DIR}/../deploy/systemd/${UNIT_NAME}"
readonly USER_UNIT_DIR="${HOME}/.config/systemd/user"
readonly DESTINATION_UNIT="${USER_UNIT_DIR}/${UNIT_NAME}"

check_root=""
if [[ "${SCRIPT_DIR}" != "${CANONICAL_REPO}/scripts" ]]; then
  check_root="${ASL_GLOVE_INSTALL_TEST_ROOT:-}"
fi
readonly CHECK_REPO="${check_root}${CANONICAL_REPO}"
readonly CHECK_PYTHON="${check_root}${CANONICAL_PYTHON}"

usage() {
  printf 'Usage: %s [--dry-run]\n' "${0##*/}"
}

fail() {
  printf 'Error: %s\n' "$1" >&2
  exit 1
}

dry_run=false
case "$#" in
  0)
    ;;
  1)
    case "$1" in
      --dry-run)
        dry_run=true
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      *)
        usage >&2
        exit 2
        ;;
    esac
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

current_user="$(id -un)"
if [[ "${current_user}" != "team11" ]]; then
  fail "this installer must be run as team11 (current user: ${current_user})"
fi

if [[ ! -d "${CHECK_REPO}" || ! -e "${CHECK_REPO}/.git" ]]; then
  fail "canonical repository is missing: ${CANONICAL_REPO}"
fi

if [[ ! -x "${CHECK_PYTHON}" ]]; then
  fail "canonical virtual environment is missing: ${CANONICAL_PYTHON}"
fi

if [[ ! -f "${SOURCE_UNIT}" ]]; then
  fail "checked-in service unit is missing: ${SOURCE_UNIT}"
fi

print_inspection_commands() {
  printf '\nInspect the service:\n'
  printf '  systemctl --user status %s --no-pager\n' "${UNIT_NAME}"
  printf '  journalctl --user-unit %s --follow\n' "${UNIT_NAME}"
}

if [[ "${dry_run}" == true ]]; then
  printf 'DRY RUN: no files or services will be changed.\n'
  if [[ ! -d "${USER_UNIT_DIR}" ]]; then
    printf 'Would create directory: %s\n' "${USER_UNIT_DIR}"
  fi
  if cmp -s "${SOURCE_UNIT}" "${DESTINATION_UNIT}" 2>/dev/null; then
    printf 'Service unit is already up to date: %s\n' "${DESTINATION_UNIT}"
  else
    printf 'Would install: %s -> %s\n' "${SOURCE_UNIT}" "${DESTINATION_UNIT}"
  fi
  printf 'Would run: systemctl --user daemon-reload\n'
  printf 'Would run: systemctl --user enable %s\n' "${UNIT_NAME}"
  printf 'Would run: systemctl --user start or restart %s based on current state\n' \
    "${UNIT_NAME}"
  print_inspection_commands
  exit 0
fi

mkdir -p "${USER_UNIT_DIR}"
if cmp -s "${SOURCE_UNIT}" "${DESTINATION_UNIT}" 2>/dev/null; then
  printf 'Service unit is already up to date: %s\n' "${DESTINATION_UNIT}"
else
  install -m 0644 "${SOURCE_UNIT}" "${DESTINATION_UNIT}"
  printf 'Installed service unit: %s\n' "${DESTINATION_UNIT}"
fi

systemctl --user daemon-reload
systemctl --user enable "${UNIT_NAME}"
if systemctl --user is-active --quiet "${UNIT_NAME}"; then
  systemctl --user restart "${UNIT_NAME}"
  printf 'Restarted active user service: %s\n' "${UNIT_NAME}"
else
  systemctl --user start "${UNIT_NAME}"
  printf 'Started user service: %s\n' "${UNIT_NAME}"
fi

print_inspection_commands
