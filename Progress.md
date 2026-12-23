# Progress.md — VidClean Local Migration, AI Setup & GPU Acceleration Tracker

**Last Updated:** 2026-12-23
**Target Host:** Ubuntu 26.04 LTS · 20 CPU threads · 2× NVIDIA Tesla P40 (48 GB VRAM, Pascal `sm_61`, R580 closed driver, CUDA 12.8)

---

## 1. Key Requirements & Architectural Decisions

| Area | Requirement / Constraint | Decision & Rationale |
|---|---|---|
| **CUDA 12.8 + glibc 2.43** | Ubuntu 26.04 glibc 2.43 C23 math headers collide with CUDA 12.8 `crt/math_functions.h` | Added non-invasive repo-local shim `core-cpp/cuda/compat/bits/libc-header-start.h` wired into `core-cpp/CMakeLists.txt` (zero system header edits). |
| **Python & PyTorch on Pascal `sm_61`** | Ubuntu 26.04 ships Python 3.14; PyTorch 2.7+/cu128 dropped `sm_61` | Provision standalone **Python 3.12** via `uv` and pin **`torch==2.6.0+cu124`** (native `sm_60`/`sm_61` support, compatible with R580 + CUDA 12.8) + **VapourSynth R82**. Updated `deploy/ubuntu2604/setup_p40_vm.sh` for reproducibility. |
| **Local VLM on Tesla P40** | Must avoid BF16/FP16 bottlenecks on GP102 and fit comfortably in VRAM | Installed Ollama (`0.40.25`) as a user systemd service with **`qwen3.5:9b` (`Q4_K_M`)** (uses INT8 `dp4a` + FP32, no BF16). Pinned **`num_ctx=8192`** (measured 629 tokens per 2×2 contact sheet; cuts VRAM from 16 GB → 5.8 GB with zero quality loss). |
| **Set-Coherence & Partial Recordings** | Catch non-matching videos without discarding partial recordings at arbitrary timeline offsets; must work on real 90-min vs. 120-min commercial broadcasts | Built a parallel **Hybrid Audio Constellation (4 kHz PyTorch CUDA STFT + offset-histogram voting) + Sliding-Window Visual Subsequence (dHash + RGB)** validator and upgraded `align_versions` to full-timeline coarse-to-fine alignment. |
| **Single-File Mode** | When 1 file is provided, skip multi-version splicing and focus on commercial removal, lip-sync, compression & interlacing removal | Added explicit `single_file_mode` in `version_aligner.py`, automatic Stage 5 restoration + post-restore lip-sync in `pipeline.py`, and dedicated Single-File UI in `AddGroupModal.tsx` & `App.tsx`. |
| **GPU-Resident Pipelining** | Maximize P40 VRAM & throughput without repeated CPU↔GPU round-trips | Implemented 64-frame double-buffered GPU ring buffer (`CudaBatchPipeline`) in `core-cpp/`, zero-copy `bwdif_cuda` → `h264_nvenc` in Stage 5 (`restorer.py`), and `h264_nvenc` in Stage 4 (`pipeline.py`). |
| **Job Control** | Must be able to stop any running process started for a group from the GUI | Added thread-safe subprocess registry + `POST /api/groups/{id}/cancel` + red **Stop Processing** button in the GUI topbar and in-progress card. |

---

## 2. Completed Achievements

### Phase A — Cloud-to-Local Migration & Reproducible Environment
- [x] Migrated repository from cloud sandbox to `/home/jfloyd/GitHub/VideoThing` and updated ground-truth sample paths (`86e1ecd`).
- [x] Resolved Ubuntu 26.04 glibc 2.43 / CUDA 12.8 build conflict via `core-cpp/cuda/compat/bits/libc-header-start.h`.
- [x] Built C++20 + CUDA `sm_61` `vidclean-core` and React `frontend/dist/`.
- [x] Replaced Python 3.14 `.venv` (7.4 GB) with standalone **Python 3.12.16 + PyTorch `2.6.0+cu124` + VapourSynth R82** (5.6 GB), verified FP32 CUDA matmul on **both** Tesla P40 GPUs with zero warnings.
- [x] Installed local **Ollama `0.40.25`** (`~/.config/systemd/user/ollama.service`), pulled `qwen3.5:9b` (`Q4_K_M`), benchmarked **308.6 tok/s prompt / 33.7 tok/s gen** at 100% GPU, and pinned `num_ctx=8192` (`eefa8b9`).
- [x] Updated `deploy/ubuntu2604/setup_p40_vm.sh` and `deploy/ubuntu2604/README.md` so the Python 3.12 + PyTorch `cu124` + CUDA 12.8 setup is fully reproducible.

### Phase B — GUI Media Group Ingestion, Set-Mismatch Detection & Single-File Mode
- [x] Added `/api/fs/browse` (with quick bookmarks for `Samples`, `RAID2`, `RAID`, `Home`), `/api/groups/validate`, and background `POST /api/groups` (`d97a126`).
- [x] Built centered dark-theme **Add Media Group** modal (`AddGroupModal.tsx`) with live **`Match`**, **`Partial Match`**, and red **`NOT IN SET`** badges plus one-click **`Remove Mismatched`**.
- [x] Updated `tests/generate_samples.py` to generate both a mid-show partial recording (`Starlight_S01E01_AiringD_PartialAct2Act3.mp4`) and an unrelated show (`Unrelated_GalacticChef_S04E09.mp4`) (`af50c42`).
- [x] Verified hybrid audio constellation matcher on real full-length broadcast movies:
  - *Jingle Around the Clock* 2018 (90 min, 5.1 AC3) vs. 2020 (120 min, 2.0 AC3): **`21,239` landmark hits (`732.4×` SNR) across 8 aligned act offsets → `99.9%` Match**.
  - Mixed with `Unrelated_GalacticChef_S04E09.mp4`: unrelated file cleanly caught as **`mismatch` (28.0%, 7 noise hits)**.
- [x] Implemented **Single-File Mode** with automatic Stage 5 restoration & post-restore lip-sync proof (`-95.9%` combing, `±4.0 ms` lip-sync).

### Phase C — GPU-Resident Pipelining, Live Telemetry & Group Lifecycle Controls
- [x] Rewrote `defect_kernels.cu` with warp-shuffle + shared-memory block reductions and a **64-frame double-buffered GPU ring buffer** (`CudaBatchPipeline`) with write-combined pinned host staging and 2 async CUDA streams.
- [x] Eliminated redundant CPU pixel loops in `analyzer.cpp`, enabled **automatic NVDEC (`*_cuvid`)** for full-length movies (>3 min, benchmarked **`430–500+ fps`** on 90-min 1080p *Jingle 2018* with near-zero CPU), added `AVDISCARD_NONREF` B-frame skipping for sampled short clips, and moved audio RMS binning to pre-allocated 4 kHz.
- [x] Enabled **zero-copy `bwdif_cuda` → `h264_nvenc`** in Stage 5 (`restorer.py`) and **`h264_nvenc`** in Stage 4 (`pipeline.py`), cutting single-file end-to-end test runtime from 68.3s → 52.4s.
- [x] Added thread-safe subprocess tracking + orphaned-process `work_dir` sweep, `POST /api/groups/{group_id}/cancel`, and the red **Stop Processing** button in the GUI.
- [x] Added **real-time FPS, frame count, stage progress %, elapsed time, and ETA** telemetry (`VIDCLEAN_PROGRESS` in `analyzer.cpp`, `ffmpeg -progress` in Stage 4, live polling banner & KPI cards in `App.tsx`).
- [x] Added **Archive (`.tar.gz`)** (`POST /api/groups/{group_id}/archive`) and **Remove** (`DELETE /api/groups/{group_id}`) controls in the sidebar and topbar modal with strict path guards ensuring original source input files are never modified or deleted.
- [x] Implemented unbiased **3-pass jittered VLM consensus voting** in `ollama_judge.py` (`VIDCLEAN_VLM_JITTER_PASSES=3`) for difficult/uncertain commercial boundaries and defect checks (eliminating single-frame selection bias).
- [x] Added immediate **`stage1_done` SQLite checkpointing** (`save_version_stage1`), live per-VLM-call Stage 2 FPS/ETA telemetry, top-12 severity defect VLM prioritization, async `POST /api/groups/{id}/resume`, and **Resume from Checkpoint** GUI button (so stopping during Stage 2 resumes directly at Stage 2 with zero Stage 1 recomputation).
- [x] Fixed sidebar lip-sync badge to show neutral **`Sync Pending`** until Stage 4b runs instead of `Sync Fail`.
- [x] Added single-file **Direct Artifact Repair** bypass option (`bypass_commercial_defect_detection`) in `AddGroupModal.tsx`, `app.py`, `pipeline.py`, and `restorer.py` — skips commercial/defect detection and goes straight to zero-copy `bwdif_cuda` → `h264_nvenc` (with live FPS/ETA) + Lip-Sync Proof (`-94.5%` combing, `±14.0 ms` lip-sync in 17.8s; verified on real 90-min 1080p *Jingle Around the Clock* at **274.9 fps**, raising `deinterlace_score` **5.0 → 98.3** and `overall_score` **57.0 → 84.6**).
- [x] Fixed Direct Artifact Repair React render crash on missing `vfull.stream.avg_gop_sec` (`App.tsx`) and upgraded `restorer.py` + `pipeline.py` to stream live FPS/ETA telemetry during post-repair verification scans & Lip-Sync Proof and reuse cached Stage 1 `before` metrics when available.
- [x] Upgraded `lipsync_verifier.py` to a true **Face + Speech Neural Lip-Sync Engine**: speech-modulation checkpoint discovery + **OpenCV YuNet** face tracking + **Oxford VGG SyncNet v2 (PyTorch CUDA FP32)** on Tesla P40 + lossless `-itsoffset` correction helper (`apply_lipsync_correction`), automatically falling back to synthetic mouth-ROI correlation for synthetic test fixtures. Verified on real 90-min *Jingle Around the Clock* (`6/6` talking-face checkpoints locked, `mean -18.8 ms`, `max 44.3 ms`).
- [x] Fixed NVENC bitrate inflation (`probe_nvenc_rate_args`: source-matched `-cq 22 -b:v <src> -maxrate 1.25x`), fused single-file commercial-skip + GPU `bwdif_cuda` into a single GPU-VRAM pass (zero redundant intermediate MP4 on disk), added automatic lossless lip-sync resync after master creation, fixed GUI Stop Processing / active-group Delete (async `/restore`, Stage 5 proc registration, safe `/proc` worker sweep, `live_telemetry`-aware `isProcessing`), upgraded `ollama_judge.py` to a **13-step outside-in jittered bisecting search** (`refine_cut_point_bisect`), and rebuilt the Difficult Judgments UI with live post-nudge 3-frame strip (`/frame-at`) and playable 4-second transition video preview (`/nudge-clip`, zero disk writes).
- [x] Implemented **RAM-First Zero-Intermediate-Disk-I/O Staging** (`ai-workers/vidclean_ai/ram_staging.py` with `RamFdBuffer` via Linux `os.memfd_create` + `mmap` and `RamWorkspace` via `/dev/shm/vidclean` tmpfs): converted VLM 2×2 contact sheets (`ollama_judge.py`) to 100% in-RAM decoding/tiling (zero temp JPEGs), and staged Stage 4 → Master Inspect → Face+Speech Lip-Sync Proof → Auto-Resync → Stage 5 entirely in RAM so only the single final output MP4 is written to disk once.
- [x] Replaced heuristic commercial detection on real broadcasts with **AI-First Recursive Bisection** (`OllamaJudge.bisect_video_commercials` + `OLLAMA_NUM_PARALLEL=4` + thread-local persistent `cv2.VideoCapture` + `POINT_SCHEMA_FAST` + confidence gate `≥ 0.55` + pre-refinement break confirmation) and added `-hwaccel cuda` to Stage 4's `ffmpeg` inputs. Live benchmark on 2-hour *Jingle Around The Clock 2018*: **`0.62 probes/s` (`422.8s`)**, discovering **9 commercial breaks totaling `36.78 min`** (zero micro-blips, zero merged show acts).
- [x] Replaced full sequential Stage 1 decode on single-file movies with **`fast_seek_probe_recording`** (24 spread-out GPU-evaluated windows in RAM via PyTorch CUDA FP32), cutting Stage 1 on 2-hour 1080p60 *Jingle Around The Clock 2018* from **`15m 30s` → `9.02s`** (**103× faster**).
- [x] Built custom **CUDA `sm_61` Audio+Video Signal Processing & Logically Consistent DP Commercial Break Detector** (`core-cpp/cuda/commercial_kernels.cu`, `core-cpp/src/comdetect.cpp`, `vidclean-core comdetect`), wired as the primary Stage 2 engine for real broadcasts (`commercial_detector.py`): auto-learns 4-corner network BUG Sobel templates on GPU, extracts batched video BUG-NCC/black/scene-cut/letterbox + 10 Hz GPU audio loudness/crest-compression/silence/flux, solves globally optimal asymmetric Start/End breaks with soft sub-30s alignment, and snaps every edge to exact black/silence frames. Live benchmark on 2-hour *Jingle Around The Clock 2018*: auto-discovered `bottom_right` (`"Family."`) BUG (`strength 1,265`), hit **all 8 real commercial breaks (`19.16m`, `28.21m`, `39.75m`, `53.94m`, `66.29m`, `77.66m`, `91.04m`, `106.34m` = `41.4 min`)** with zero false 13m breaks in `218s`.
- [x] Completed full **Commercial Cut Inspector UI** (`App.tsx`, `app.py`, `db.py`): surfaces BOTH Start and End cuts for every break, sticky cut-time saving, direct `MM:SS` Jump input, manual **Add Commercial Break** (`POST /commercials`), and **Remove Entire Break** (`DELETE /commercials/{ad_id}`).
- [x] **Zero-Copy NVDEC → CUDA VRAM Commercial Detector (`comdetect.cpp`, `commercial_kernels.cu`, `tests/ground_truth_jingle_2018.json`):** Extracted all 8 human-verified breaks from `jingle_around_the_clock_2018`, replaced hard black thresholds with adaptive per-video brightness troughs (`LumaStats`) + mandatory multi-metric corroboration, added GPU `is_deep_silence` (`<-52 dBFS`), bidirectional time-symmetric Forward/Reverse scoring (`bidirectional_timeline_kernel` on GPU), automatic 20 fps no-fade-in deeper inspection, transient `top_left` TV-G/TV-PG rating-BUG END trigger, GPU temporal diffs (`compute_temporal_diffs_kernel` in VRAM, zero thumbnail D2H copies), and **NVDEC `AV_HWDEVICE_TYPE_CUDA` shared-primary-context zero-copy VRAM→VRAM staging**. Re-benchmark on 2-hour 1080p60 *Jingle Around The Clock 2018*: **`59.4s`** (**3.3× faster**, >120× real-time, down from `196s`), **8/8 breaks**, END MAE **`40.48s → 0.171s`**, START MAE **`0.456s`**, overall 16-edge MAE **`0.313s`**.

### Phase D — SOTA Multi-Frame GPU Restoration Research (`research/`)
- [x] Conducted full state-of-the-art survey of open-source, academic, and broadcast-archival multi-frame video restoration techniques tailored to Dual Tesla P40 (`sm_61`, 48 GB VRAM, FP32 / INT8 `dp4a`) and authored 6 engineering blueprints in `research/`:
  - `research/README.md` (phased 4-step CUDA implementation roadmap + shared optical flow architecture)
  - `research/01_deinterlacing_and_combing.md` (QTGMC, NNEDI3, `vs_deepdeinterlace`, custom 5-frame MC-CUDA decomber, `720p60 → 1080i60 → 1080p` round-trip handling)
  - `research/02_judder_and_cadence_recovery.md` (Source-Authentic Frame-Rate Decision Matrix: native `23.976p` film with no HFR/soap-opera effect, `720p60` / `720p60→1080i→1080p` as 60 Hz, native `1080i` → `1080p59.94` double-rate MC deinterlace per EBU/SMPTE/QTGMC consensus, native `29.97p` PsF passthrough, NeuFlow v2 / RIFE / surgical flow warper)
  - `research/03_compression_artifact_removal.md` (MFQE 2.0, STDF, BasicVSR++, RVRT, keyframe-anchored CUDA V-BM3D + ordered debanding)
  - `research/04_bug_removal_and_inpainting.md` (Multi-frame inverse alpha matting, 64-frame ROI flow pixel harvester, ProPainter FP32)
  - `research/05_cuda_sm61_gpu_pipeline_architecture.md` (Zero-copy `AV_PIX_FMT_CUDA` NVDEC → 64-frame VRAM ring buffer → NVENC architecture & 48 GB VRAM budget)

---

## 3. Verified Test Suite Status

| Test Suite | Status | Key Verified Metrics |
|---|---|---|
| `tests/test_set_validation.py` | **PASSED (2/2)** | Partial Act 2–3 kept (`94.7%`), unrelated show rejected (`HTTP 422`), single-file auto-restore (`-95.9%` combing, `±4.0 ms` lip-sync) |
| `tests/test_db_crash_recovery.py` | **PASSED** | SQLite WAL checkpoint resume verified with live `qwen3.5:9b` Ollama VLM |
| `tests/test_4version_1080p_benchmark.py` | **PASSED** | 1080p spliced master score `99.8`, `0` defects/BUGs, lip-sync `-12.22 ms`, decomb `-88.9%` |
| `tests/test_end_to_end.py` | **PASSED** | Spliced master score `96.1`, lip-sync `-5.75 ms`, decomb `-93.8%` |
| `tests/test_api_safety_gate.py` | **PASSED** | Dual Tesla P40 telemetry verified; Sign-Off Gate blocks until judgments & lip-sync pass |

---

## 4. Planned Next Steps / Active Implementation Plan

### GPU-VRAM-First Single-Process Architecture (`libvidclean_core.so` + 3-Tier Store)
1. **Phase 1 (COMPLETED):** `TieredMemoryBuffer` (`GPU VRAM → Host RAM → Disk`) + `libvidclean_core.so` + VRAM-Backed `comdetect`:
   - Implemented `TieredMemoryBuffer`, `TieredAvFormat` (custom FFmpeg `AVIOContext`), and `TieredVideoStore` (`core-cpp/include/vidclean/tiered_memory.hpp`, `core-cpp/cuda/tiered_memory.cu`), allocating source bitstreams into **Tier 1 GPU VRAM** (auto-selecting P40 with most free VRAM, keeping `>= 4 GiB` headroom), spilling to **Tier 2 Host RAM**, and falling back to **Tier 3 Disk** only as last resort.
   - Built `libvidclean_core.so` C ABI (`core-cpp/include/vidclean/c_api.h`, `core-cpp/src/c_api.cpp`) + Python `ctypes` bridge (`ai-workers/vidclean_ai/gpu_store.py`) and wired Stage 2 `commercial_detector.py` to decode directly from the VRAM-resident bitstream.
   - **Verified on 2-hour 1080p60 *Jingle Around The Clock 2018* (`5.05 GB`):** ingested from disk once into **GPU #1 VRAM (`tier=gpu_vram`) in `3.5s`** (`19.5 GB` free on GPU #1, `23.4 GB` free on GPU #0), ran `nvdec_zerocopy_cuda_sm61_fp32` `comdetect` directly from GPU #1 VRAM (`8/8` breaks, `0.456s` Start MAE, `0.171s` End MAE, `0.313s` overall 16-edge MAE), and cleanly released VRAM (`4,974 MiB → 156 MiB`).
2. **Phase 2 (COMPLETED): Fused GPU Cut + Artifact Repair + NVENC Remaster in VRAM:**
   - Extended `TieredMemoryBuffer` / `TieredVideoStore` with `ingest_from_memory` (Tier 1 GPU VRAM → Tier 2 Host RAM → Tier 3 Disk spill) and `flush_to_file`.
   - Built custom Pascal `sm_61` FP32 NV12 artifact-repair kernel (`core-cpp/cuda/remaster_kernels.cu`: Motion-Adaptive Edge-Directed Decombing `ELA` + Adaptive 8×8 MPEG/H.264 Block-Boundary Deblocking) running directly on NVDEC → NVENC VRAM surfaces with zero host pixel copies.
   - Built fused in-process remasterer (`core-cpp/src/gpu_remaster.cpp`) + lossless in-memory audio-offset resync (`flush_tiered_with_resync`), exposed via `libvidclean_core.so` (`vidclean_remaster_handle`, `vidclean_flush_buffer_to_file`), `gpu_store.py`, and wired into `pipeline.py` Stage 4.
   - **Verified on real 1080p60 *Jingle Around The Clock 2018* (2 show acts spanning `ad_1`, 5,907 frames):** **`289.7 fps`** (`20.4s`, **4.8× real-time**), source-matched `6.77 Mbps`, both source (`5.05 GB` GPU #1) and remastered output (`83.2 MB` GPU #0) resident in GPU VRAM simultaneously, lossless `+25ms` resync flush verified via `ffprobe`.
3. **Phase 3 (COMPLETED): GPU-Resident Lip-Sync & In-Memory Final Resync:**
   - Added GPU `nv12_to_bgr24_resize_kernel` (`core-cpp/cuda/remaster_kernels.cu`) and zero-subprocess VRAM extractors (`extract_audio_f32_tiered`, `extract_video_bgr24_tiered` in `core-cpp/src/gpu_remaster.cpp`, exposed via `libvidclean_core.so` & `gpu_store.py`).
   - Added `vram://<handle>` support across `lipsync_verifier.py` (`_extract_audio_16k`, `_extract_bgr_frames_25fps`, `_extract_av_window`, `verify_lipsync`) and wired `pipeline.py` Stage 4 → Stage 4b → single final resynced write (`flush_handle_to_file`) directly from GPU VRAM.
   - **Verified end-to-end on real 1080p60 *Jingle Around The Clock 2018*:** single-read ingest into GPU #1 VRAM (`2.54s`), fused GPU cut + ELA/Deblock + NVENC remaster at **`292.6 fps`** into GPU #0 VRAM, 7-checkpoint YuNet + SyncNet v2 Lip-Sync Proof directly on `vram://2` (`21.4s`, `mean_offset = -11.1 ms`, zero `ffmpeg` subprocesses), and single final disk flush (`83.2 MB`).
4. **Backlog:** Parallel dual-P40 Stage 1 scanning for multi-version groups, optional `qwen3-vl:32b` escalation model, one-click Resume button on Overview tab, and production `vidclean.service`.
