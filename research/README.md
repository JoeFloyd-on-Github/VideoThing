# VidClean Research — State-of-the-Art Multi-Frame GPU Video Restoration

This directory documents our state-of-the-art (SOTA) research survey and custom CUDA `sm_61` engineering blueprints for advancing **VidClean** beyond single-frame FFmpeg filters into a **multi-frame, GPU-resident video restoration engine** tailored specifically for **Dual NVIDIA Tesla P40 (Pascal GP102, 48 GB VRAM, FP32 / INT8 `dp4a`, CUDA 12.8)**.

---

## Research Index

| Document | Focus Area | Key SOTA Methods & Custom CUDA Targets |
|---|---|---|
| [01_deinterlacing_and_combing.md](./01_deinterlacing_and_combing.md) | Bad Deinterlacing, Baked Combing & Field Blending | QTGMC, NNEDI3/EEDI3, `vs_deepdeinterlace` (`DDD`, `DfConvEkSA`), `bwdif_cuda` → **Custom 5–7 Frame Motion-Compensated CUDA Decomber** |
| [02_judder_and_cadence_recovery.md](./02_judder_and_cadence_recovery.md) | Judder, Broken 3:2 Pulldown & Dropped Frames | VIVTC/TFM, **NeuFlow v2**, GMFlow, RAFT, RIFE, IFRNet → **30-Frame CUDA Cadence Analyzer + Surgical Bidirectional Flow Warper** |
| [03_compression_artifact_removal.md](./03_compression_artifact_removal.md) | MPEG-2/H.264 Blocking, Ringing & Banding | **MFQE 2.0**, **STDF**, **BasicVSR++**, RVRT, PnP-VCVE, V-BM3D → **Keyframe-Anchored CUDA V-BM3D / Multi-Frame Patch Fusion + Fused Debanding** |
| [04_bug_removal_and_inpainting.md](./04_bug_removal_and_inpainting.md) | Network BUGs & Animated Promo Banners | **Multi-Frame Inverse Alpha Matting** (Dekel et al.), **ProPainter**, E²FGVI, DiffuEraser → **CUDA Alpha Solver + 64-Frame ROI Flow Pixel Harvester + Targeted ProPainter ROI** |
| [05_cuda_sm61_gpu_pipeline_architecture.md](./05_cuda_sm61_gpu_pipeline_architecture.md) | Dual Tesla P40 (`sm_61`) Systems Design | Zero-copy `AV_PIX_FMT_CUDA` (NVDEC → 64-Frame VRAM Ring Buffer → Shared Optical Flow → NVENC), FP32/INT8 `dp4a` rules, 48 GB VRAM budget |

---

## Core Architectural Insight: Compute Optical Flow Once, Reuse Everywhere

> **Archival Cadence Principle (Preserve the Original Source Look):** VidClean classifies the true underlying source before repairing:
> - **Film (`23.976p`/`24p`)** → strictly preserve native `23.976p`/`24p` film cadence (never HFR / soap-opera interpolation).
> - **Native `720p60` (incl. `720p60 → 1080i60 → 1080p` round-trips)** → classify as **60 Hz (`59.94p`)** and restore full `59.94p` fluidity without bob twitter or baked combing.
> - **Native `1080i` (`59.94` fields/sec video)** → per EBU/SMPTE/QTGMC archival standards, deinterlace at **double-rate (`1080p59.94`)** via motion-compensated field reconstruction to preserve all 59.94 real camera instants (never crush to `29.97p`).
> - **Native `29.97p` PsF** → weave / passthrough untouched at `29.97p`.

Every single advanced multi-frame repair domain — motion-compensated decombing, surgical dropped-frame/cadence repair, keyframe-anchored MFQE/V-BM3D deblocking, and opaque BUG pixel harvesting — depends on the **same underlying primitive**: dense bidirectional optical flow + forward-backward occlusion confidence across a sliding window of frames.

By upgrading `core-cpp/` from 1-frame / batch-only transfers to a **Zero-Copy `AV_PIX_FMT_CUDA` 64-Frame VRAM Sliding Window** (~2–4 GB VRAM out of 48 GB total):
1. Frames decode via **NVDEC** directly into VRAM (`CUdeviceptr`) and encode via **NVENC** straight from VRAM — **zero PCIe round-trips**.
2. Optical flow is computed **once** per frame step and shared across all active repair kernels.
3. Clean progressive / non-defective pixels are passed through **bit-exact untouched** via per-pixel comb, cadence, block, and BUG masks.

---

## Recommended Phased Implementation Roadmap

### Phase 1 — Zero-Copy `AV_PIX_FMT_CUDA` Sliding-Window Harness (`core-cpp/`)
- Implement `vidclean-core repair` with `AV_HWDEVICE_TYPE_CUDA` NVDEC → 64-frame FP32 VRAM ring buffer → NVENC zero-copy passthrough.
- Benchmark pure zero-copy decode→encode throughput on a 90-minute 1080p movie (target: **300–500+ fps**).

### Phase 2 — Shared Multi-Scale Optical Flow & Occlusion Masking
- Implement a fast **FP32 Coarse-to-Fine Pyramidal Lucas-Kanade / TV-L1 CUDA kernel** (or TensorRT/PyTorch **NeuFlow v2 FP32** bridge) producing forward/backward flow + forward-backward consistency occlusion masks in VRAM.

### Phase 3 — Custom Multi-Frame Repair Kernels (Ordered by ROI)
1. **Kernel A — Multi-Frame Inverse Alpha-Matting + 64-Frame Flow BUG Removal (`cuda/bug_remover_kernel.cu`):**
   - Solves exact `α(x,y)` and `W(x,y)` for semi-transparent BUGs across 300 frames in <0.5s, harvests real background pixels via 64-frame bidirectional flow for opaque BUGs, and optionally hands truly static occluded ROI pixels to **ProPainter FP32**.
2. **Kernel B — 5-Frame Motion-Compensated Edge-Directed Decomber (`cuda/decomb_mc_kernel.cu`):**
   - Replaces generic `bwdif_cuda` when high-accuracy archival deinterlacing is requested; comb-masked so progressive scenes stay bit-exact.
3. **Kernel C — Keyframe-Anchored Multi-Frame V-BM3D / MFQE Deblocker + Ordered Debanding (`cuda/mfqe_bm3d_kernel.cu`):**
   - Uses Stage 1's GOP keyframe map + `__dp4a` INT8/FP32 3D patch matching to eliminate MPEG-2/H.264 blocking and mosquito ringing without neural over-smoothing.
4. **Kernel D — 30-Frame Surgical Cadence & Judder Repair (`cuda/cadence_repair_kernel.cu`):**
   - Losslessly decimates clean 3:2 pulldown to 23.976p and synthesizes occlusion-aware flow-warped replacements *only* on detected dropped/duplicated stutter frames.

### Phase 4 — Quantitative Benchmark Harness
- Compare every custom CUDA kernel against FFmpeg baselines (`bwdif_cuda`, `hqdn3d`, `delogo`) on both synthetic ground-truth corpora (`samples/`, `samples/movie_1080p/`) and real broadcast captures using **PSNR, SSIM, VMAF, combing reduction %, blocking reduction %, and lip-sync drift (ms)**.
