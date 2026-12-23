# CLAUDE.md — VidClean (VideoThing) Project Guide

This file is the primary engineering reference for working on **VidClean** (`/home/jfloyd/GitHub/VideoThing`), a local AI-assisted broadcast commercial removal, multi-version rescue splicing, lip-sync verification, and 1080i/1080p restoration console.

---

## 1. Hardware & Local Environment Constraints (Critical)

This project runs locally on **Ubuntu 26.04 LTS (Resolute)** with **2× NVIDIA Tesla P40 (Pascal GP102, `sm_61`, 24 GB VRAM each = 48 GB total)**.

- **NVIDIA Driver:** Closed proprietary R580 branch (`nvidia-driver-580`, **never** `-open`, which is Turing+ only).
- **CUDA Toolkit:** **CUDA 12.8** (`/usr/local/cuda-12.8`) with `g++-14` and `-DCMAKE_CUDA_ARCHITECTURES=61`.
  - CUDA 13.x dropped Pascal (`sm_61`).
  - Ubuntu 26.04 ships glibc 2.43 (C23 `cospi`/`sinpi`/`rsqrt` `noexcept(true)` declarations collide with CUDA 12.8's `crt/math_functions.h`). This is resolved non-invasively via `core-cpp/cuda/compat/bits/libc-header-start.h`, automatically included by `core-cpp/CMakeLists.txt`.
- **Precision Mode:** Strictly **FP32 / INT8 (`dp4a`)** on GP102 — **never FP16** (1:64 throughput on Pascal) and **never BF16** (unsupported on Pascal).
- **Python & PyTorch:** **Python 3.12** (provisioned via `uv` in `.venv`, since Ubuntu 26.04's system Python is 3.14) with **`torch==2.6.0+cu124`**, `torchvision==0.21.0+cu124`, `torchaudio==2.6.0+cu124`, and **VapourSynth R82**.
  - PyTorch 2.7+ (`cu128`) dropped `sm_61` kernels; `2.6.0+cu124` retains native `sm_60`/`sm_61` support and runs cleanly on the R580 driver alongside CUDA 12.8.
- **Local Ollama VLM:** Installed in user space (`~/.local/bin/ollama`, systemd user service `~/.config/systemd/user/ollama.service`) at `http://127.0.0.1:11434`.
  - Fast VLM: **`qwen3.5:9b`** (`Q4_K_M` 4-bit K-quant — uses Pascal INT8 `dp4a` + FP32, **no BF16**; ~309 tok/s prompt, ~34 tok/s gen, 5.8 GB VRAM at `num_ctx=8192`).
  - Context length is pinned to **`8192`** (`OLLAMA_CONTEXT_LENGTH=8192` + `VIDCLEAN_VLM_NUM_CTX=8192` in `ollama_judge.py`) — >10× headroom over the ~630-token 2×2 contact sheet requests while saving >10 GB VRAM vs. the 262k default.

---

## 2. Repository Architecture

- `core-cpp/` — C++20 + CUDA `sm_61` engine (`vidclean-core`):
  - `cuda/defect_kernels.cu`: 64-frame double-buffered GPU ring buffer (`CudaBatchPipeline`), pinned host staging (`cudaHostAlloc`), 2 async CUDA streams, and 3D-grid warp-shuffle + shared-memory block reduction kernels for luma/black, combing, 8×8 blocking, lower-third banner energy, and planar YUV420P / native NV12 chroma dropout detection.
  - `cuda/commercial_kernels.cu` & `src/comdetect.cpp`: Zero-Copy NVDEC (`AV_HWDEVICE_TYPE_CUDA`, shared primary CUDA context) → CUDA `sm_61` FP32 audio+video signal-processing commercial break detector (`vidclean-core comdetect`). Decoded Y-planes stay in GPU VRAM (zero host↔GPU frame copies), computes GPU temporal diffs (`compute_temporal_diffs_kernel` in VRAM), 4-corner Sobel BUG NCC + transient `top_left` TV-G/TV-PG rating-box detection, 10 Hz GPU audio loudness/crest/deep-silence (`<-52 dBFS`), GPU bidirectional Forward/Reverse timeline scoring (`bidirectional_timeline_kernel`), adaptive per-video brightness troughs (`LumaStats`) with mandatory multi-metric corroboration, and automatic 20 fps no-fade-in deeper inspection (`59.4s` on 2-hour 1080p60, `0.313s` overall 16-edge MAE).
  - `cuda/tiered_memory.cu` & `src/c_api.cpp` (`libvidclean_core.so`): In-process shared library implementing the 3-tier GPU-First memory hierarchy (`Tier 1: GPU VRAM` → `Tier 2: Host RAM` → `Tier 3: Disk`) with custom FFmpeg `AVIOContext` streaming so each source file is read from disk once and kept resident across commercial detection, cutting, artifact repair, remastering, and lip-sync estimation.
  - `src/analyzer.cpp`: Multithreaded `libavformat`/`libavcodec` GOP/keyframe & pixel-domain scanner (opt-in CUVID hardware decode via `VIDCLEAN_ENABLE_NVDEC=1`; default 20-thread CPU decode + batched CUDA `sm_61`).
  - `src/smartcutter.cpp`: Optional zero-re-encode stream copy + boundary-only smart-cut engine.
- `ai-workers/vidclean_ai/` — Python workers & SQLite WAL state machine:
  - `db.py`: Single-file SQLite WAL database (`data/vidclean.db`) with crash/interruption recovery and per-version fingerprint checkpointing.
  - `version_aligner.py`:
    - `validate_recording_set`: Parallel hybrid **Shazam-style 4 kHz audio constellation fingerprinter** (PyTorch CUDA FP32 STFT + offset-histogram voting across arbitrary commercial breaks & 5.1/2.0 downmixes) + **sliding-window visual dHash/RGB subsequence matcher** (for short/silent clips). Preserves **partial recordings** (`partial_match`) at arbitrary timeline offsets while catching unrelated videos (`mismatch`).
    - `align_versions` & `plan_best_master_splice`: Full-timeline coarse-to-fine subsequence aligner, anti-BUG cross-version rescue splice planner, `mismatched_versions` tracking, and explicit `single_file_mode`.
  - `commercial_detector.py` & `ollama_judge.py`: Pre-roll/post-roll trimmer, multi-signal commercial detector, 2×2 contact-sheet Ollama VLM judge, and Difficult Judgments triage queue.
  - `pipeline.py`: End-to-end orchestrator with `h264_nvenc` Direct EDL render (automatic `libx264` fallback), smart `4.0 fps` auto-sampling for >5 min recordings, dual-P40 GPU assignment (`VIDCLEAN_CUDA_DEVICE`), automatic Stage 5 restoration & post-restore lip-sync in single-file mode, and thread-safe per-group subprocess tracking & cancellation (`cancel_group_processing`).
  - `restorer.py`: Zero-copy GPU-resident Stage 5 deinterlacing (`-hwaccel cuda -hwaccel_output_format cuda` → `bwdif_cuda` → `h264_nvenc`, with `libx264` fallback) + Dual-P40 FP32 VapourSynth `.vpy` generator.
  - `lipsync_verifier.py`: Face + speech neural lip-sync proof using **OpenCV YuNet** (`face_detection_yunet_2023mar.onnx`) active-speaker face tracking + **Oxford VGG SyncNet v2** (`syncnet_v2.model`, PyTorch CUDA FP32 on Tesla P40) + speech-modulation checkpoint discovery (with automatic synthetic-clip fallback, playable 4.5s clips, and lossless `-itsoffset` sync correction helper `apply_lipsync_correction`).
- `backend/vidclean_api/app.py` — FastAPI backend serving the React console, `/api/fs/browse`, `/api/groups/validate`, `POST /api/groups`, `POST /api/groups/{id}/cancel`, `/resume`, `/judgments`, `/restore`, `/signoff`, and media streams.
- `frontend/` — React + TypeScript + Vite Web Mastering Console (`App.tsx`, `AddGroupModal.tsx`, `types.ts`, `index.css`).
- `deploy/ubuntu2604/` — Reproducible Ubuntu 26.04 + Dual Tesla P40 provisioning script (`setup_p40_vm.sh`).
- `tests/` — Synthetic corpus generators (`generate_samples.py`, `generate_1080p_benchmark.py`) and pytest verification suites.

---

## 3. Core Engineering Requirements & Invariants

1. **Zero-Deletion Hard Safety Gate:** Source recordings are strictly read-only and never modified or quarantined until all Difficult Judgments are resolved, Lip-Sync Proof passes (`±25 ms`), and the user explicitly checks the Sign-Off confirmation. Files flagged as `mismatched_versions` are **never** quarantined.
2. **Set Coherence & Partial Recording Preservation:**
   - Non-matching videos must be detected and excluded (`HTTP 422` on `POST /api/groups` unless overridden; surfaced as `NOT IN SET` in the UI).
   - Partial recordings (e.g., DVR started late and only captured Act 2–3 at a different timeline offset) must **not** be discarded — they are classified as `partial_match` and kept as rescue donors.
3. **Single-File Mode Scope:** When only 1 file is provided, multi-version alignment and cross-version rescue splicing are skipped; processing is limited to **commercial detection & removal**, **lip-sync verification**, **compression artifact removal**, and **interlacing artifact removal**. Users can also check **Bypass commercial & defect detection** (`bypass_commercial_defect_detection=True`) to proceed directly to GPU interlacing/compression artifact repair + Lip-Sync Proof.
4. **Per-Group Process Cancellation & Stage-Level Resume:** Any running scan/AI/render process started for a group can be stopped on demand via `POST /api/groups/{group_id}/cancel` and the GUI **Stop Processing** button. Stage 1 checkpoints immediately (`stage1_done`) so stopping during Stage 2 allows resuming directly at Stage 2 via **Resume from Checkpoint** without recomputing Stage 1.
5. **Unbiased Multi-Pass VLM Consensus:** Difficult or low-confidence VLM calls in `ollama_judge.py` automatically run 3 passes (`VIDCLEAN_VLM_JITTER_PASSES=3`) with pseudo-random uniform frame-offset jitter and consensus voting.
6. **Source-Authentic Cadence & Frame-Rate Preservation (Preserve Original Look):**
   - **Film (`23.976p` / `24p`, including 3:2 telecine in `1080i`/`1080p` or 3:2 frame-repeated `720p60`):** Strictly preserve native film cadence (`23.976p`/`24p`, or `25p` for PAL film). **Never** interpolate film to HFR/60fps ("soap opera effect"); only remove combing, tearing, field-blending, 3:2 duplicates, and genuinely dropped frames.
   - **Native `720p60` (including `720p60 → 1080i60 → 1080p` round-tripped broadcasts):** Identify as **60 Hz (`59.94p`)** sources and restore full `59.94p` progressive output, eliminating interline twitter, bob aliasing, and baked combing without crushing motion to `29.97p`.
   - **Native `1080i` (`59.94` fields/sec true interlaced video):** Per EBU Tech 3285/R 103, SMPTE, and QTGMC archival consensus, native `1080i` is a **60 Hz (`59.94` instants/sec)** source — deinterlace at **double-rate (`1080p59.94`)** via motion-compensated field reconstruction to preserve all 59.94 real camera instants (never drop half the temporal resolution to `29.97p`).
   - **Native `29.97p` / `30p` (PsF):** Pass through / weave at native `29.97p` untouched.
7. **GPU-VRAM-First 3-Tier Memory Hierarchy (`GPU VRAM → Host RAM → Disk`) & Single-Source-Read Rule:**
   - **Tier 1 (GPU VRAM, 48 GB across dual Tesla P40):** Hold compressed source bitstreams (or single-pass intra-friendly mezzanine) in GPU VRAM (`cudaMalloc`, reserving `>= 4 GB` compute headroom) and perform commercial detection, cutting, artifact repair, remastering, and lip-sync estimation in GPU memory with zero host↔GPU frame round-trips.
   - **Tier 2 (Host RAM, 30 GB):** Spill automatically to Host RAM (`memfd` / pinned memory / `/dev/shm/vidclean`) only if GPU VRAM is exhausted.
   - **Tier 3 (Disk, last resort):** Fall back to disk only if both GPU VRAM and Host RAM are exhausted.
   - Read each source file from disk **once**; persist only lightweight metadata (JSON/SQLite) mid-pipeline and write the single final verified & resynced output MP4 to disk once at the end.

---

## 4. Common Commands

### Build C++20 + CUDA `sm_61` Core
```bash
cmake -S core-cpp -B core-cpp/build \
  -DVIDCLEAN_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build core-cpp/build -j"$(nproc)"
```

### Build React Frontend
```bash
cd frontend && npm install && npm run build
```

### Run Local Dev Server (FastAPI + Web Console)
```bash
VIDCLEAN_ROOT="$PWD" \
PYTHONPATH="$PWD/backend:$PWD/ai-workers" \
OLLAMA_HOST="http://127.0.0.1:11434" \
CUDA_VISIBLE_DEVICES=0,1 \
.venv/bin/uvicorn vidclean_api.app:app --host 0.0.0.0 --port 8787 --reload
```

### Generate Test Samples & Run Verification Suites
```bash
.venv/bin/python tests/generate_samples.py
.venv/bin/python tests/generate_1080p_benchmark.py
VIDCLEAN_ROOT="$PWD" PYTHONPATH="$PWD/backend:$PWD/ai-workers" \
  .venv/bin/pytest -s -v tests/test_set_validation.py tests/test_db_crash_recovery.py tests/test_end_to_end.py tests/test_4version_1080p_benchmark.py tests/test_api_safety_gate.py
```
