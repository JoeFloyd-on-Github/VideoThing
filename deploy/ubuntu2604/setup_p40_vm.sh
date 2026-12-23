#!/usr/bin/env bash
# ==============================================================================
# VidClean Provisioning Script for Dedicated Ubuntu 26.04 + Dual Tesla P40 VM
# ==============================================================================
# Hardware & OS constraints enforced automatically:
#   - Ubuntu 26.04 (resolute):
#       * VapourSynth is no longer an APT package; R80+ installs cleanly via
#         PyPI binary wheels (`pip install vapoursynth`) inside the project venv.
#       * Ubuntu 26.04 defaults to GCC 15 + glibc 2.43 + Python 3.14.
#         - CUDA 12.8 compiles cleanly with g++-14 + core-cpp/cuda/compat shim
#           while retaining full Pascal (sm_61) support (CUDA 13.x dropped sm_61).
#         - Official PyTorch 2.7+ (cu128) dropped Pascal (sm_61) kernels;
#           PyTorch 2.6.0+cu124 on Python 3.12 is the final official build with
#           native sm_60/sm_61 support and runs cleanly on the R580 driver
#           alongside CUDA 12.8. This script automatically provisions Python 3.12
#           via `uv` if `python3.12` is not present on the host.
#   - Tesla P40 is Pascal (GP102, sm_61):
#       * Requires CLOSED NVIDIA driver branch R580 (`nvidia-driver-580` or
#         `nvidia-driver-580-server`) — NEVER `-open` kernel modules (Turing+ only).
#       * PyTorch / VapourSynth neural models configured for FP32 / INT8 (never
#         FP16, since GP102 has 1:64 crippled FP16 throughput).
# ==============================================================================
set -euo pipefail

CUDA_VER="12-8"
CUDA_HOME="/usr/local/cuda-12.8"
export PATH="${CUDA_HOME}/bin:${PATH}"

echo "[1/7] Installing system build tools, GCC 14 (for CUDA 12.8), and FFmpeg/libav dev headers..."
sudo apt-get update
sudo apt-get install -y \
    build-essential gcc-14 g++-14 cmake pkg-config git curl wget jq \
    ffmpeg libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev \
    nlohmann-json3-dev python3-venv python3-dev nodejs npm
# Optional broadcast commercial detector (install if available in Ubuntu 26.04 repos)
sudo apt-get install -y comskip || echo ">>> Note: 'comskip' apt package not found; VidClean's built-in C++/VLM detector works standalone."

echo "[2/7] Checking NVIDIA Driver (R580 closed kernel module) & CUDA 12.8 for Pascal sm_61..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo ">>> NVIDIA driver not detected. Looking for R580 closed kernel driver (NOT -open)..."
    DRIVER_PKG=""
    for cand in nvidia-driver-580 nvidia-driver-580-server; do
        if apt-cache show "${cand}" >/dev/null 2>&1; then
            DRIVER_PKG="${cand}"
            break
        fi
    done

    if [ -n "${DRIVER_PKG}" ]; then
        echo ">>> Installing ${DRIVER_PKG} (closed proprietary kernel module for Pascal Tesla P40)..."
        sudo apt-get install -y "${DRIVER_PKG}"
        echo ">>> Holding ${DRIVER_PKG} so unattended-upgrades won't replace it with a Turing+ -open driver."
        sudo apt-mark hold "${DRIVER_PKG}" || true
        echo ">>> REBOOT REQUIRED after driver installation, then re-run this script!"
        exit 0
    else
        echo "ERROR: Neither 'nvidia-driver-580' nor 'nvidia-driver-580-server' was found in APT."
        echo "       Make sure Ubuntu's 'restricted' repository is enabled:"
        echo "         sudo add-apt-repository -y restricted && sudo apt-get update"
        echo "       IMPORTANT: Do NOT install 'nvidia-driver-*-open' — Pascal (Tesla P40) requires the closed R580 driver."
        exit 1
    fi
fi

nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
    echo ">>> Installing CUDA Toolkit 12.8 from NVIDIA Ubuntu 24.04 repo (Pascal sm_61 + glibc 2.43 compatible)..."
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
    sudo dpkg -i /tmp/cuda-keyring.deb
    rm -f /tmp/cuda-keyring.deb
    sudo apt-get update
    # Install ONLY the toolkit (not cuda-drivers) so the closed R580 driver stays untouched
    sudo apt-get install -y "cuda-toolkit-${CUDA_VER}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
    grep -q "${CUDA_HOME}/bin" ~/.bashrc || echo "export PATH=\"${CUDA_HOME}/bin:\$PATH\"" >> ~/.bashrc
fi

"${CUDA_HOME}/bin/nvcc" --version

# Detect repository directory (works when run inside repo OR pass REPO_DIR=/path/to/VideoThing)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${SCRIPT_DIR}/../../core-cpp/CMakeLists.txt" ]; then
    REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
elif [ -n "${REPO_DIR:-}" ] && [ -f "${REPO_DIR}/core-cpp/CMakeLists.txt" ]; then
    REPO_DIR="$(cd "${REPO_DIR}" && pwd)"
else
    echo "=============================================================================="
    echo "Ubuntu 26.04 system deps, R580 driver, GCC 14, & CUDA 12.8 are ready!"
    echo "Clone or unpack VideoThing/VidClean, then re-run:"
    echo "  REPO_DIR=/path/to/VideoThing ./setup_p40_vm.sh"
    echo "=============================================================================="
    exit 0
fi

echo "[3/7] Building C++20 + CUDA sm_61 vidclean-core engine in ${REPO_DIR}..."
cmake -S "${REPO_DIR}/core-cpp" -B "${REPO_DIR}/core-cpp/build" \
    -DVIDCLEAN_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-14 \
    -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build "${REPO_DIR}/core-cpp/build" -j"$(nproc)"

echo "[4/7] Setting up Python 3.12 AI Worker venv (VapourSynth R80+ + PyTorch 2.6.0+cu124 sm_61 + FastAPI)..."
# Tesla P40 (Pascal sm_61) requires PyTorch 2.6.0+cu124 (PyTorch 2.7+/cu128 dropped sm_61).
# PyTorch 2.6.0 wheels target Python <= 3.12, whereas Ubuntu 26.04 ships Python 3.14.
# Use system python3.12 if present; otherwise provision standalone Python 3.12 via uv.
export PATH="${HOME}/.local/bin:${PATH}"
if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.12)"
    echo ">>> Using system Python 3.12: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"
    "${PYTHON_BIN}" -m venv "${REPO_DIR}/.venv"
    "${REPO_DIR}/.venv/bin/pip" install --no-cache-dir --upgrade pip
    PIP_INSTALL=("${REPO_DIR}/.venv/bin/pip" install --no-cache-dir)
else
    if ! command -v uv >/dev/null 2>&1; then
        echo ">>> python3.12 not found; installing uv to provision standalone Python 3.12..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    echo ">>> Provisioning standalone Python 3.12 via uv..."
    uv python install 3.12
    uv venv --python 3.12 --seed "${REPO_DIR}/.venv"
    PIP_INSTALL=(uv pip install --python "${REPO_DIR}/.venv/bin/python" --no-cache)
fi

echo ">>> Active venv Python: $("${REPO_DIR}/.venv/bin/python" --version)"

"${PIP_INSTALL[@]}" \
    fastapi "uvicorn[standard]" numpy scipy pillow httpx pytest python-multipart \
    opencv-python-headless faster-whisper

# Install VapourSynth via PyPI binary wheel (replaces legacy apt vapoursynth packages)
if "${PIP_INSTALL[@]}" vapoursynth; then
    "${REPO_DIR}/.venv/bin/vapoursynth" config || true
else
    echo ">>> Warning: VapourSynth PyPI wheel failed to install; Stage 5 FFmpeg restoration still works standalone."
fi

# Pin PyTorch 2.6.0+cu124 for native Pascal sm_61 support (works on R580 driver alongside CUDA 12.8)
echo ">>> Installing PyTorch 2.6.0+cu124 (Pascal sm_61 FP32/INT8)..."
"${PIP_INSTALL[@]}" \
    --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0

"${REPO_DIR}/.venv/bin/python" -c "import torch; print('>>> PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

echo "[5/7] Building React Web Mastering Console..."
cd "${REPO_DIR}/frontend"
npm ci || npm install
npm run build

echo "[6/7] Checking Ollama Vision Models (set OLLAMA_HOST if running on separate LAN box)..."
OLLAMA_URL="${OLLAMA_HOST:-http://127.0.0.1:11434}"
if curl -sf "${OLLAMA_URL}/api/tags" >/dev/null; then
    echo ">>> Ollama reachable at ${OLLAMA_URL}."
    echo ">>> Recommended models for Dual Tesla P40 (2x24GB):"
    echo "      ollama pull qwen3.5:9b      # Fast structured vision pass (~7 GB VRAM)"
    echo "      ollama pull qwen3-vl:32b    # Heavy difficult-judgment judge (~21 GB VRAM)"
else
    echo ">>> Note: Ollama not reachable at ${OLLAMA_URL}. Set OLLAMA_HOST=http://<lan-ip>:11434 in /etc/systemd/system/vidclean.service"
fi

echo "[7/7] Writing systemd unit (/etc/systemd/system/vidclean.service)..."
cat <<EOF | sudo tee /etc/systemd/system/vidclean.service >/dev/null
[Unit]
Description=VidClean Broadcast Commercial Removal & AI Restoration Console
After=network-online.target

[Service]
Type=simple
User=${USER}
WorkingDirectory=${REPO_DIR}
Environment="VIDCLEAN_ROOT=${REPO_DIR}"
Environment="PYTHONPATH=${REPO_DIR}/backend:${REPO_DIR}/ai-workers"
Environment="PATH=${CUDA_HOME}/bin:${REPO_DIR}/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
Environment="OLLAMA_HOST=${OLLAMA_URL}"
Environment="VIDCLEAN_VLM_FAST=qwen3.5:9b"
Environment="VIDCLEAN_VLM_HEAVY=qwen3-vl:32b"
Environment="VIDCLEAN_VLM_NUM_CTX=8192"
Environment="CUDA_VISIBLE_DEVICES=0,1"
ExecStart=${REPO_DIR}/.venv/bin/uvicorn vidclean_api.app:app --host 0.0.0.0 --port 8787
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF

echo "=============================================================================="
echo "VidClean Ubuntu 26.04 Dual-P40 setup complete!"
echo "Start service:  sudo systemctl daemon-reload && sudo systemctl enable --now vidclean"
echo "Web Console:    http://<ubuntu-vm-ip>:8787"
echo "=============================================================================="

