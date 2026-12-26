#!/usr/bin/env bash
# VidClean In-Place Service Upgrader
# Cleanly stops the running service, pulls latest code, rebuilds C++/CUDA core + GPU plugins + frontends,
# updates the systemd unit if changed, restarts the service, and verifies health.
#
# Usage:
#   sudo ./scripts/upgrade.sh [--no-pull] [--skip-cpp] [--skip-frontend] [--branch main]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVICE_NAME="vidclean.service"
UNIT_TEMPLATE="${REPO_DIR}/deploy/systemd/vidclean.service.in"
UNIT_DEST="/etc/systemd/system/${SERVICE_NAME}"
ENV_FILE="/etc/vidclean/vidclean.env"

DO_PULL=1
DO_CPP=1
DO_FRONTEND=1
BRANCH="main"
RUN_USER="$(stat -c '%U' "${REPO_DIR}")"
RUN_GROUP="$(id -gn "${RUN_USER}")"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-pull)       DO_PULL=0; shift ;;
        --skip-cpp)      DO_CPP=0; shift ;;
        --skip-frontend) DO_FRONTEND=0; shift ;;
        --branch)        BRANCH="$2"; shift 2 ;;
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

run_as_owner() {
    sudo -u "${RUN_USER}" -H bash -lc "$1"
}

PORT="8787"
if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}" || true
    PORT="${VIDCLEAN_PORT:-8787}"
fi

echo "=== VidClean Upgrade ==="
echo "  Repo Dir : ${REPO_DIR} (owner: ${RUN_USER}:${RUN_GROUP})"
echo "  Branch   : ${BRANCH} (pull=${DO_PULL}, cpp=${DO_CPP}, frontend=${DO_FRONTEND})"
echo ""

WAS_ACTIVE=0
if systemctl is-active --quiet "${SERVICE_NAME}"; then
    WAS_ACTIVE=1
    echo "[1/6] Stopping ${SERVICE_NAME}..."
    systemctl stop "${SERVICE_NAME}"
else
    echo "[1/6] ${SERVICE_NAME} is not currently running."
fi

if [[ ${DO_PULL} -eq 1 ]]; then
    echo "[2/6] Pulling latest commits from origin/${BRANCH} as ${RUN_USER}..."
    OLD_REV="$(run_as_owner "cd '${REPO_DIR}' && git rev-parse --short HEAD")"
    run_as_owner "cd '${REPO_DIR}' && git fetch origin '${BRANCH}' && git pull --ff-only origin '${BRANCH}'"
    NEW_REV="$(run_as_owner "cd '${REPO_DIR}' && git rev-parse --short HEAD")"
    echo "      Revision: ${OLD_REV} -> ${NEW_REV}"
else
    echo "[2/6] Skipping git pull (--no-pull)."
fi

if [[ ${DO_CPP} -eq 1 ]]; then
    echo "[3/6] Rebuilding C++/CUDA core & all GPU processor plugins as ${RUN_USER}..."
    run_as_owner "cd '${REPO_DIR}' && cmake -S core-cpp -B core-cpp/build -DVIDCLEAN_ENABLE_CUDA=ON && cmake --build core-cpp/build -j\"\$(nproc)\""
else
    echo "[3/6] Skipping C++/CUDA build (--skip-cpp)."
fi

if [[ ${DO_FRONTEND} -eq 1 ]]; then
    echo "[4/6] Rebuilding Production Console & Engineering Lab frontends as ${RUN_USER}..."
    run_as_owner "cd '${REPO_DIR}/frontend' && (test -d node_modules || npm ci) && npm run build"
    run_as_owner "cd '${REPO_DIR}/frontend-lab' && (test -d node_modules || npm ci) && npm run build"
else
    echo "[4/6] Skipping frontend builds (--skip-frontend)."
fi

echo "[5/6] Refreshing systemd unit ${UNIT_DEST}..."
if [[ -f "${UNIT_DEST}" ]]; then
    sed \
        -e "s|__USER__|${RUN_USER}|g" \
        -e "s|__GROUP__|${RUN_GROUP}|g" \
        -e "s|__REPO_DIR__|${REPO_DIR}|g" \
        "${UNIT_TEMPLATE}" > "${UNIT_DEST}"
    chmod 644 "${UNIT_DEST}"
    systemctl daemon-reload
fi

echo "[6/6] Starting ${SERVICE_NAME}..."
if [[ -f "${UNIT_DEST}" ]]; then
    systemctl start "${SERVICE_NAME}"
    echo -n "Waiting for VidClean API on http://127.0.0.1:${PORT}..."
    READY=0
    for _ in $(seq 1 30); do
        if curl -fsS "http://127.0.0.1:${PORT}/api/lab/plugins" >/dev/null 2>&1; then
            READY=1
            break
        fi
        sleep 0.5
        echo -n "."
    done
    echo ""
    if [[ ${READY} -eq 1 ]]; then
        PLUGINS=$(curl -fsS "http://127.0.0.1:${PORT}/api/lab/plugins" | "${REPO_DIR}/.venv/bin/python" -c '
import sys, json
d = json.load(sys.stdin)
print(", ".join(p["id"] + "@" + p["version"] for p in d.get("plugins", [])))
')
        echo "SUCCESS: VidClean upgraded and healthy!"
        echo "  Loaded GPU Plugins: ${PLUGINS}"
    else
        echo "ERROR: Service failed to respond after upgrade. Check: journalctl -u ${SERVICE_NAME} -n 50" >&2
        exit 1
    fi
else
    echo "NOTE: ${SERVICE_NAME} is not installed yet. Run: sudo ./scripts/install.sh"
fi
