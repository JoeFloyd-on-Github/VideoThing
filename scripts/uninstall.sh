#!/usr/bin/env bash
# VidClean Systemd Service Uninstaller
# Cleanly stops, disables, and removes the systemd boot service and /usr/local/bin/vidclean-ctl.
# Preserves your repository, SQLite database, cutsheets, and media files.
#
# Usage:
#   sudo ./scripts/uninstall.sh [--purge-config]

set -euo pipefail

SERVICE_NAME="vidclean.service"
UNIT_DEST="/etc/systemd/system/${SERVICE_NAME}"
ENV_DIR="/etc/vidclean"
CTL_LINK="/usr/local/bin/vidclean-ctl"
PURGE_CONFIG=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --purge-config) PURGE_CONFIG=1; shift ;;
        -h|--help)
            sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ $EUID -ne 0 ]]; then
    echo "ERROR: Please run with sudo: sudo $0 $*" >&2
    exit 1
fi

echo "=== VidClean Service Uninstaller ==="

if systemctl list-unit-files "${SERVICE_NAME}" >/dev/null 2>&1; then
    echo "[1/3] Stopping and disabling ${SERVICE_NAME}..."
    systemctl disable --now "${SERVICE_NAME}" 2>/dev/null || true
else
    echo "[1/3] ${SERVICE_NAME} is not registered."
fi

echo "[2/3] Removing unit file and CLI symlink..."
rm -f "${UNIT_DEST}" "${CTL_LINK}"
systemctl daemon-reload
systemctl reset-failed "${SERVICE_NAME}" 2>/dev/null || true

if [[ ${PURGE_CONFIG} -eq 1 ]]; then
    echo "[3/3] Purging ${ENV_DIR} (--purge-config)..."
    rm -rf "${ENV_DIR}"
else
    echo "[3/3] Preserving ${ENV_DIR} (pass --purge-config to remove it)."
fi

echo "DONE: VidClean boot service uninstalled. Your repository, database, and video files were left untouched."
