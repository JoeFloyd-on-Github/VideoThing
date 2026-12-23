# PLAN_SINGLE_FILE_V2.md — VidClean v2 Streamlined Single-File Redesign Plan

**Created:** 2026-12-23
**Baseline Tag:** `v1.0-pre-singlefile-redesign` (`8db2cd9`)
**Hardware Target:** Ubuntu 26.04 LTS · 20 CPU threads · 2× NVIDIA Tesla P40 (48 GB VRAM, Pascal `sm_61`, CUDA 12.8)

---

## 1. Why We Are Pivoting (Evidence from Real 2-Hour Run)

In the first full 2-hour 1080p60 run on *Jingle Around The Clock 2018.mp4* (`5.05 GB` → `4.27 GB` commercial-free 85.3-minute master):
- **What worked brilliantly:**
  - Stage 1 Fast GPU Seek Probe: **`9.2s`**
  - Stage 2 Zero-Copy NVDEC + CUDA Bidirectional Commercial Detector: **`127.7s`** (8/8 breaks, **`0.313s` overall 16-edge MAE**)
  - Stage 4 Fused GPU VRAM Remaster (NVDEC → CUDA ELA Decomb + 8×8 Deblock → `h264_nvenc`): **`998.4s` (`16.6m`, `307.7 fps`, 5.1× real-time)**
  - Stage 4b VRAM-Resident Lip-Sync Proof: **`139.6s`** (13 checkpoints, mean `+7.76 ms`)
- **What made the user experience painful:**
  1. **96.4-minute redundant CPU Stage 5 pass (`5,782s`):** After our `307.7 fps` GPU remaster already finished, `pipeline.py` ran a redundant 8-minute `inspect_recording` scan AND a 96-minute CPU `hqdn3d`/`gradfun` `ffmpeg` pass.
  2. **Multi-file merge/set-validation UI clutter:** Added complexity, extra tabs, and failure modes when the primary goal is making the **single best version of one file** first.
  3. **Sluggish Commercial Cut Editor:** Every nudge click spawned a cold `ffmpeg` subprocess reading from disk instead of decoding frames directly from our GPU VRAM-resident `TieredMemoryBuffer`.
  4. **Opaque processing & broken A/B comparison:**
     - The C++ GPU remasterer had no live progress callback, making the GUI look frozen for 16 minutes.
     - The A/B slider compared timestamp `T` in the uncut video against timestamp `T` in the commercial-cut video — showing **two completely different scenes**.
  5. **Lip-Sync UX:** Required a manual approval gate instead of running automatically as the final stage with a clear **Pre-Resync vs. Post-Resync** report.

---

## 2. VidClean v2 Product Direction: Streamlined 4-Stage Single-File Console

Focus 100% on **one video file at a time**, keeping all bitstreams and processing in our **3-Tier GPU-VRAM-First Memory Hierarchy (`GPU VRAM → Host RAM → Disk`)**:

### Persistent Always-Visible Live Processing Monitor (Top Bar / Live Window)
Whenever any stage is running, the UI continuously displays:
- **Active Stage & Action** (e.g., `Stage 3: GPU Remaster (CUDA ELA + Deblock)`)
- **Real-Time FPS** (`e.g. 307.7 fps`), **Frames Processed / Total**, **Elapsed & ETA**
- **Live Stream Position Bar + Live Frame Preview Window** showing the exact timestamp and frame where the GPU is currently working its way through the video stream (driven by C-API progress callbacks from `comdetect.cpp` and `gpu_remaster.cpp` + live VRAM frame grabs).

### Stage 1 — Commercial Detection & Instant Mouse-Driven Cut Editor
- **Auto-Detect:** Single-read ingest into **GPU #1 VRAM** → Zero-Copy NVDEC + CUDA Bidirectional `comdetect` with live stream-position progress.
- **Interactive Mouse Timeline:**
  - Full-width timeline showing kept show acts and highlighted commercial blocks.
  - **Click any commercial block** to focus it; **drag Start/End handles with the mouse** directly on the timeline OR use crisp keyboard/GUI nudge controls (`-1s`, `-0.2s`, `+0.2s`, `+1s`, `MM:SS` jump) + Add/Remove Break.
- **Instant VRAM Frame Previews (`~15 ms`):**
  - Replace slow `ffmpeg` subprocesses in `/api/groups/{id}/frame-at` with direct in-process NVDEC + CUDA decode from our **VRAM-resident `TieredMemoryBuffer`** (`libvidclean_core.so`) so scrubbing and mouse-dragging feel instantaneous.

### Stage 2 — Plain-English Source Diagnostics & Same-Frame Processing Comparison Lab
- **Clear Source Diagnosis Card:** Explains in plain language what was seen in the source material:
  - Container cadence & scan type (e.g., native progressive vs. native 1080i 60 Hz vs. poorly deinterlaced progressive with baked combing vs. 3:2 telecine film).
  - Measured combing, blocking, noise, and bitrate — with explicit source-authentic cadence guidance (preserving 23.976p film look without HFR/soap-opera effect, preserving 60 Hz for 720p60/1080i).
- **Representative Clip Lab (Exact Same-Frame A/B Slider):**
  - Automatically selects a representative ~5-second high-motion/high-artifact section directly from the **source video** (or user-picked timestamp).
  - Runs each appropriate processing option on that **exact same 5-second source clip**:
    1. `Original (Pass-Through)` — zero video filtering, stream-copy / clean encode only
    2. `GPU Motion-Adaptive ELA Decomb + 8×8 Deblock` (custom CUDA `sm_61` kernel in VRAM)
    3. `GPU bwdif_cuda Deinterlace` (field-rate / frame-rate GPU deinterlacing)
    4. `Film IVTC (23.976p Cadence Recovery)` (shown when 3:2 telecine is detected)
  - Displays an **exact same-frame Original vs. Processed A/B slider** (frame `N` original vs. frame `N` processed!) alongside side-by-side combing/blocking reduction metrics so the user clearly picks the winning method before full render.

### Stage 3 — Single-Pass GPU Remaster (In VRAM)
- Executes **once** in GPU VRAM: NVDEC (kept show segments from Stage 1) → user's chosen Stage 2 GPU processing method → `h264_nvenc` (source-matched bitrate) → 64-bit chunked output in **Tier 1 GPU VRAM**.
- **Eliminates** both the redundant 8-minute post-assemble `inspect_recording` re-scan AND the redundant 96-minute CPU Stage 5 `ffmpeg` pass.
- Streams real-time **FPS, frame count, ETA, and current video timestamp/preview** continuously to the Live Processing Monitor.

### Stage 4 — Automatic Lip-Sync Verification & Resync (Final Stage, Zero Manual Gate)
- Runs automatically on the **VRAM-resident remastered output (`vram://<out_handle>`)** via YuNet + PyTorch CUDA SyncNet v2 (zero `ffmpeg` subprocesses).
- If `|mean_offset_ms| >= 15 ms`, automatically applies lossless audio-packet timestamp shift in memory and re-verifies.
- Flushes the **single final `+faststart` MP4 to disk once** and releases GPU VRAM.
- Displays a clean **Pre-Resync vs. Post-Resync Lip-Sync Report** (Pre offset, Applied correction, Post offset, talking-face checkpoints) — **no manual approval step required**!

---

## 3. Implementation Milestones

| Milestone | Scope | Key Files |
|---|---|---|
| **M1 — Backend Speed & Live C++ Telemetry** | Remove redundant CPU Stage 5 & post-assemble re-scan; add C-API progress callback (`frames`, `fps`, `current_pts_sec`) to `comdetect.cpp` & `gpu_remaster.cpp`; add instant VRAM `/frame-at` & `/live-frame` endpoint via `libvidclean_core.so`. | `core-cpp/include/vidclean/c_api.h`, `core-cpp/src/c_api.cpp`, `core-cpp/src/comdetect.cpp`, `core-cpp/src/gpu_remaster.cpp`, `ai-workers/vidclean_ai/gpu_store.py`, `ai-workers/vidclean_ai/pipeline.py`, `backend/vidclean_api/app.py` |
| **M2 — Same-Frame Processing Comparison Lab** | Add `/api/groups/{id}/compare-methods` endpoint: picks a representative high-motion/combed 5s source window, runs all appropriate candidate methods on that exact clip, extracts **identical frame index** Before/After JPEGs + metrics, and stores user's chosen processing method. | `ai-workers/vidclean_ai/processing_lab.py`, `backend/vidclean_api/app.py` |
| **M3 — Automated Final Lip-Sync Pre/Post Report** | Record explicit `pre_resync` and `post_resync` metrics in `lipsync_proof` when auto-resync runs in VRAM; remove manual lip-sync approval gate so completion goes straight to `COMPLETED`. | `ai-workers/vidclean_ai/pipeline.py`, `backend/vidclean_api/app.py` |
| **M4 — Streamlined Single-File JavaScript/React UI** | Rebuild `frontend/src/App.tsx` into the clean 4-stage single-file console: Always-visible Live Processing + Stream Position Window, interactive mouse-draggable Commercial Timeline + instant VRAM frame previews, plain-English Source Diagnostics + Same-Frame A/B Processing Lab, and Automated Pre/Post Lip-Sync Report. | `frontend/src/App.tsx`, `frontend/src/AddGroupModal.tsx`, `frontend/src/types.ts`, `frontend/src/index.css` |
