# Deploying VidClean on a Dedicated Ubuntu 26.04 + Dual Tesla P40 VM

## 1. VM & GPU Passthrough Checklist
- Pass through both **NVIDIA Tesla P40** cards (24 GB VRAM each = 48 GB total) with `Above 4G Decoding` enabled in BIOS/UEFI and VM PCIe BAR sizing configured for 64-bit MMIO.
- Allocate at least 32 GB RAM and fast NVMe scratch space for temporary MPEG-TS smart-cut chunks and VapourSynth buffers.

## 2. Driver, CUDA & Python Version Pinning (Critical for Pascal `sm_61`)
CUDA 13 and PyTorch 2.7+ (`cu128`) dropped build support for Pascal GPUs. `setup_p40_vm.sh` automatically enforces:
- **NVIDIA Driver:** Branch **R580 closed kernel module** (`nvidia-driver-580`, **not** `-open`).
- **CUDA Toolkit:** **12.8** (`cuda-toolkit-12-8`) compiled with `g++-14`, `-DCMAKE_CUDA_ARCHITECTURES=61`, and the `core-cpp/cuda/compat` glibc 2.43 shim.
- **Python & PyTorch:** **Python 3.12** (auto-provisioned via `uv` since Ubuntu 26.04 ships Python 3.14) with **PyTorch `2.6.0+cu124`** (native `sm_60`/`sm_61` kernels, compatible with the R580 driver alongside CUDA 12.8).
- **Precision Mode:** Strictly **FP32 / INT8** for CUDA kernels, PyTorch SyncNet, DOVER/FAST-VQA, and VapourSynth `vs-mlrt` (never `fp16` on GP102).

## 3. Running Setup
```bash
./deploy/ubuntu2604/setup_p40_vm.sh
sudo systemctl enable --now vidclean
```

## 4. Pointing to Your Home Network Ollama Server
If Ollama + OpenWebUI run on a separate machine on your LAN, edit `/etc/systemd/system/vidclean.service`:
```ini
Environment="OLLAMA_HOST=http://<ollama-lan-ip>:11434"
Environment="VIDCLEAN_VLM_FAST=qwen3.5:9b"
Environment="VIDCLEAN_VLM_HEAVY=qwen3-vl:32b"
```
Then reload:
```bash
sudo systemctl daemon-reload && sudo systemctl restart vidclean
```
