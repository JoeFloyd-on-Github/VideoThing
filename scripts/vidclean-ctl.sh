#!/usr/bin/env bash
# VidClean Service Control CLI (installed as /usr/local/bin/vidclean-ctl)
#
# Usage:
#   vidclean-ctl <command> [args...]
#
# Commands:
#   status       Show systemd service status & recent logs
#   start        Start VidClean service (sudo)
#   stop         Stop VidClean service (sudo)
#   restart      Restart VidClean service (sudo)
#   logs         Follow live journald logs (Ctrl+C to exit)
#   health       Check live HTTP API & list loaded GPU plugins
#   upgrade      Pull, rebuild C++/CUDA + frontends & restart (sudo)
#   uninstall    Disable & remove boot service (sudo)

set -euo pipefail

# Resolve symlink to locate repo scripts
SELF_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SELF_PATH}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVICE_NAME="vidclean.service"
ENV_FILE="/etc/vidclean/vidclean.env"

PORT="8787"
if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}" || true
    PORT="${VIDCLEAN_PORT:-8787}"
fi

CMD="${1:-help}"
shift || true

case "${CMD}" in
    status)
        systemctl status "${SERVICE_NAME}" --no-pager
        ;;
    start|stop|restart)
        sudo systemctl "${CMD}" "${SERVICE_NAME}"
        systemctl status "${SERVICE_NAME}" --no-pager -n 10
        ;;
    logs)
        journalctl -u "${SERVICE_NAME}" -f -n 100 "$@"
        ;;
    health)
        echo "Checking http://127.0.0.1:${PORT}/api/lab/plugins ..."
        curl -fsS "http://127.0.0.1:${PORT}/api/lab/plugins" | "${REPO_DIR}/.venv/bin/python" -c '
import sys, json
d = json.load(sys.stdin)
plugins = d.get("plugins", [])
print(f"OK — {len(plugins)} GPU plugins loaded:")
for p in plugins:
    pid, ver, cat = p["id"], p["version"], p["category"]
    lb, la, name = p["lookback_frames"], p["lookahead_frames"], p["display_name"]
    print(f"  - {pid}@{ver} ({cat}, -{lb}f/+{la}f): {name}")
'
        ;;
    upgrade)
        exec sudo "${SCRIPT_DIR}/upgrade.sh" "$@"
        ;;
    uninstall)
        exec sudo "${SCRIPT_DIR}/uninstall.sh" "$@"
        ;;
    -h|--help|help)
        sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
        ;;
    *)
        echo "Unknown command: ${CMD}" >&2
        sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2
        exit 1
        ;;
esac
