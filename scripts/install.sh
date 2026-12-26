#!/usr/bin/env bash
# VidClean Systemd Boot Service Installer
# Installs and enables vidclean.service so VidClean starts automatically on boot.
#
# Usage:
#   sudo ./scripts/install.sh [--build] [--port 8787] [--host 0.0.0.0] [--user <user>] [--stop-dev]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVICE_NAME="vidclean.service"
UNIT_TEMPLATE="${REPO_DIR}/deploy/systemd/vidclean.service.in"
ENV_EXAMPLE="${REPO_DIR}/deploy/systemd/vidclean.env.example"
UNIT_DEST="/etc/systemd/system/${SERVICE_NAME}"
ENV_DIR="/etc/vidclean"
ENV_FILE="${ENV_DIR}/vidclean.env"
CTL_LINK="/usr/local/bin/vidclean-ctl"

FORCE_BUILD=0
STOP_DEV=0
PORT="8787"
HOST="0.0.0.0"
RUN_USER="${SUDO_USER:-$(stat -c '%U' "${REPO_DIR}")}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)      FORCE_BUILD=1; shift ;;
        --stop-dev)   STOP_DEV=1; shift ;;
        --port)       PORT="$2"; shift 2 ;;
        --host)       HOST="$2"; shift 2 ;;
        --user)       RUN_USER="$2"; shift 2 ;;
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

if [[ -z "${RUN_USER}" || "${RUN_USER}" == "root" ]]; then
    RUN_USER="$(stat -c '%U' "${REPO_DIR}")"
fi
RUN_GROUP="$(id -gn "${RUN_USER}")"

run_as_owner() {
    sudo -u "${RUN_USER}" -H bash -lc "$1"
}

echo "=== VidClean Service Installer ==="
echo "  Repo Dir : ${REPO_DIR}"
echo "  Run User : ${RUN_USER}:${RUN_GROUP}"
echo "  Endpoint : http://${HOST}:${PORT}/ (Lab: /lab/)"
echo ""

# 1. Verify Python virtualenv
if [[ ! -x "${REPO_DIR}/.venv/bin/uvicorn" ]]; then
    echo "ERROR: Python virtualenv not found at ${REPO_DIR}/.venv/bin/uvicorn" >&2
    echo "       Run deploy/ubuntu2604/setup_p40_vm.sh first to create the .venv." >&2
    exit 1
fi

# 2. Build C++/CUDA core + plugins if missing or --build requested
if [[ ${FORCE_BUILD} -eq 1 || ! -f "${REPO_DIR}/core-cpp/build/libvidclean_core.so" ]]; then
    echo "[1/5] Building C++/CUDA core library & GPU processor plugins as ${RUN_USER}..."
    run_as_owner "cd '${REPO_DIR}' && cmake -S core-cpp -B core-cpp/build -DVIDCLEAN_ENABLE_CUDA=ON && cmake --build core-cpp/build -j\"\$(nproc)\""
else
    echo "[1/5] C++/CUDA core & plugins already built (pass --build to rebuild)."
fi

# 3. Build Production Console & Engineering Lab frontends if missing or --build requested
if [[ ${FORCE_BUILD} -eq 1 || ! -f "${REPO_DIR}/frontend/dist/index.html" ]]; then
    echo "[2/5] Building Production Console (frontend/) as ${RUN_USER}..."
    run_as_owner "cd '${REPO_DIR}/frontend' && (test -d node_modules || npm ci) && npm run build"
else
    echo "[2/5] Production Console already built."
fi

if [[ ${FORCE_BUILD} -eq 1 || ! -f "${REPO_DIR}/frontend-lab/dist/index.html" ]]; then
    echo "[2/5] Building Engineering Lab (frontend-lab/) as ${RUN_USER}..."
    run_as_owner "cd '${REPO_DIR}/frontend-lab' && (test -d node_modules || npm ci) && npm run build"
else
    echo "[2/5] Engineering Lab already built."
fi

# 4. Install /etc/vidclean/vidclean.env (never clobber existing user customizations)
echo "[3/5] Configuring ${ENV_FILE}..."
mkdir -p "${ENV_DIR}"
if [[ ! -f "${ENV_FILE}" ]]; then
    cp "${ENV_EXAMPLE}" "${ENV_FILE}"
    sed -i "s/^VIDCLEAN_HOST=.*/VIDCLEAN_HOST=${HOST}/" "${ENV_FILE}"
    sed -i "s/^VIDCLEAN_PORT=.*/VIDCLEAN_PORT=${PORT}/" "${ENV_FILE}"
    chmod 644 "${ENV_FILE}"
    echo "      Created ${ENV_FILE}."
else
    echo "      Preserved existing ${ENV_FILE}."
fi

# 5. Render & install systemd unit + vidclean-ctl symlink
echo "[4/5] Installing ${UNIT_DEST} and ${CTL_LINK}..."
sed \
    -e "s|__USER__|${RUN_USER}|g" \
    -e "s|__GROUP__|${RUN_GROUP}|g" \
    -e "s|__REPO_DIR__|${REPO_DIR}|g" \
    "${UNIT_TEMPLATE}" > "${UNIT_DEST}"
chmod 644 "${UNIT_DEST}"
chmod +x "${REPO_DIR}/scripts/"*.sh
ln -sf "${REPO_DIR}/scripts/vidclean-ctl.sh" "${CTL_LINK}"

# Stop any conflicting manually-started dev uvicorn on the same port if requested
if [[ ${STOP_DEV} -eq 1 ]]; then
    pkill -f "uvicorn vidclean_api.app:app" 2>/dev/null || true
    sleep 1
elif ss -tlnp 2>/dev/null | grep -q ":${PORT} " && ! systemctl is-active --quiet "${SERVICE_NAME}"; then
    echo "WARNING: Port ${PORT} is currently in use by another process (likely a dev uvicorn)."
    echo "         Re-run with --stop-dev to stop it automatically, or stop it manually."
fi

echo "[5/5] Enabling and starting ${SERVICE_NAME}..."
systemctl daemon-reload
systemctl enable "${SERVICE_NAME}"
systemctl restart "${SERVICE_NAME}"

# Wait up to 15s for HTTP readiness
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
    echo "SUCCESS: VidClean is installed, enabled on boot, and running!"
    echo "  Production Console : http://localhost:${PORT}/"
    echo "  Engineering Lab    : http://localhost:${PORT}/lab/"
    echo "  Loaded GPU Plugins : ${PLUGINS}"
    echo "  Manage Service     : vidclean-ctl status | logs | restart | upgrade | uninstall"
else
    echo "WARNING: Service started but did not respond within 15s. Check logs:" >&2
    echo "  journalctl -u ${SERVICE_NAME} -n 50 --no-pager" >&2
    exit 1
fi
