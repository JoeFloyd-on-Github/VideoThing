# VidClean Advanced Restoration & CUDA Test Bench — Development & Test Plan

**Hardware Target:** Dual NVIDIA Tesla P40 (`sm_61`, Pascal, 2× 24 GB = **48 GB VRAM**, FP32 + INT8 `dp4a`, zero FP16/BF16)  
**Builds On:** [research/README.md](file:///home/jfloyd/GitHub/VideoThing/research/README.md) (`01`–`05`), GPU-VRAM-First 3-Tier Memory Store (`Tier 1 VRAM → Tier 2 Host RAM → Tier 3 Disk`), and the `--dump-features` / `--eval-features` Commercial Regression Suite.

---

## 1. Problem Diagnosis: Why v1 CUDA Repair Softens & Introduces Artificial Combing

Visual inspection on real broadcast captures revealed two structural flaws in our v1 single-frame Pascal kernel (`core-cpp/cuda/remaster_kernels.cu`):

1. **Unconditional Spatial Deblocking Causes Softness:**  
   The v1 8×8 deblocking filter lacks local texture-variance protection and macroblock QP awareness. It attenuates legitimate high-frequency detail (hair, fabric weave, foliage, brick) near 8×8 grid lines, visibly softening the picture.
2. **Naive Single-Frame ELA Decombing Creates Artificial Interlacing on Progressive Content:**  
   Because the v1 ELA kernel runs on a single frame without multi-frame temporal field verification, fine horizontal high-contrast textures on *progressive* frames (window blinds, pinstripes, eyelashes) trigger false comb detections — interpolating scanlines that were never interlaced and introducing *artificial* combing/shimmer.

**Core Engineering Rule Going Forward:**  
> **Never destroy real scene information to hide an artifact.** Every new CUDA restoration algorithm must run against a **Challenge-Clip Regression Test Bench** that enforces **Sharpness Retention (`≥ 0.95`)** and **Clean-Region Fidelity** alongside artifact reduction.

---

## 2. Automated Challenge-Clip Test Bench & AI-Iterable Optimization Harness

### 2.1 Multi-File Challenge-Clip Mining (`ai-workers/vidclean_ai/testbench_miner.py`)
Given one or more user-supplied broadcast recordings, the miner scans on GPU and automatically extracts short, self-contained **Challenge Clips** (4–6 seconds each, stored losslessly or near-losslessly in `research/testbench/clips/`) targeting the **worst failure modes** across 7 categories:

| Category ID | What the Miner Hunts For | Exposed Algorithm Weakness |
|---|---|---|
| `combing_interlacing` | Peak vertical field-comb energy (`comb_score`), torn fields, progressive horizontal fine detail (false-positive trap!) | Deinterlacing / decombing accuracy & false-comb suppression |
| `judder_cadence` | Broken 3:2 pulldown cycles, irregular frame-duplicate intervals, 720p60→1080i→1080p conversions | Cadence recovery / IVTC without soap-opera HFR |
| `compression_artifacts` | Peak 8×8 blockiness (`block_score`), mosquito ringing around text/edges, 8-bit sky/wall banding | Detail-preserving deblocking & de-banding (anti-softening) |
| `bug_overlay` | Persistent & semi-transparent network BUGs, dual corner banners, **panning/tilting camera shots moving past a BUG** | 3D-aware multi-frame BUG removal & AI inpainting |
| `video_audio_dropouts` | Bitstream decode errors, macroblock slice corruption, freeze frames, dropped AC3 frames / channel switches | Bitstream corruption mitigation & video/audio gap synthesis |
| `commercial_edge_cases` | Delayed BUG returns, commercial-free act breaks, dual-BUGs, mid-stream AC3 5.1↔2.0 | Commercial detection (`--dump-features` / `--eval-features`) |
| `lipsync_faces` | Dialogue close-ups, profile/occluded faces, music-heavy speech | Face + speech lip-sync estimator |

Every mined clip is indexed in `research/testbench/manifest.json` with:
- Source stream metadata (codec, resolution, fps, field order, bitrate, audio codec/channels)
- Category tags & mining reason (e.g., `"Peak comb=0.142 at 1842.0s"`)
- Baseline physical & perceptual scores (computed on Original)
- Optional human notes / ground-truth labels (e.g., `"progressive fine texture — MUST NOT decomb"`).

### 2.2 Perceptual & Physical Regression Metric Suite (`VidClean-PQ`)
Because human vision is perceptual, a single PSNR number is misleading (blurring often *improves* PSNR while ruining visual quality). Every candidate CUDA kernel is scored on **both** artifact removal and perceptual information preservation:

| Dimension | Metrics Computed | Pass / Regression Gate |
|---|---|---|
| **Combing & Tearing** | `comb_energy` (vertical field-difference ratio), `false_comb_on_progressive` (comb delta on known-progressive trap clips) | `comb_energy` reduced ≥ 70% on interlaced clips; **≤ +2% change on progressive trap clips** |
| **Compression & Banding** | `block_ratio` (8×8 boundary vs. interior gradient ratio), `banding_flatness` (low-gradient step histogram) | `block_ratio` reduced toward `1.00` without smoothing non-boundary gradients |
| **Sharpness & Detail Preservation** | **Laplacian High-Frequency Variance Retention (`sharpness_retention = var(Lap(out)) / var(Lap(in))`)**, Sobel edge-energy retention, **Amplified Pixel Diff Heatmap (`|out − in| × 6`)** | **`sharpness_retention ≥ 0.94`** on clean/progressive regions (hard anti-softening gate!) |
| **Perceptual Similarity** | **SSIM**, **MS-SSIM**, **PSNR**, **VMAF** (when available), and **LPIPS / DISTS** (PyTorch on P40 FP32) | Zero regression vs. previous accepted kernel |
| **Temporal Stability & Cadence** | Optical-flow-warped temporal MSE (`t → t+1`), frame-interval cadence regularity (exact 23.976 fps film cadence preserved) | No temporal shimmer, judder, or HFR soap-opera distortion |
| **Throughput & VRAM** | GPU FPS (`nvdec → cuda → nvenc`), peak VRAM MB | Real-time or faster (`≥ 60 fps` for 1080p on P40) |

### 2.3 Closed-Loop AI Kernel-Iteration Workflow
```text
1. User adds 1+ problem videos -> Miner extracts Challenge Clips into research/testbench/
2. AI proposes CUDA kernel / parameter / architecture change in core-cpp/cuda/
3. Automated harness builds core-cpp and runs candidate across ALL Challenge Clips on GPU 0/1
4. Harness computes VidClean-PQ scorecard (Artifact Reduction + Sharpness Retention + SSIM + Temporal MSE)
5. Pareto Gate: Accept ONLY if target artifact improves AND no other category or sharpness gate regresses!
6. Visual Human Verification in the Engineering Lab UI (Same-Frame A/B Slider + 6x Pixel Diff Heatmap)
```

---

## 3. Research & Implementation Roadmap (Prioritized)

### Phase 1 (TOP PRIORITY): Deep Multi-Frame CUDA Deinterlacing, Judder, Tearing & Anti-Softening Deblocking
We have **48 GB of VRAM** across two Tesla P40s — we do **not** need to restrict ourselves to single-frame filters. A 1080p NV12 frame is only ~3.1 MB (`~12 MB` in FP32 YUV); holding a **32-frame bidirectional sliding window (`t-16 .. t+16`)** in VRAM consumes **< 400 MB**!

1. **1A. Multi-Frame Source Cadence & Field Classifier (CUDA):**
   - Analyze 15-frame windows (`t-7..t+7`) to classify every scene block as:
     - `NATIVE_24P_PROGRESSIVE` (do **not** deinterlace!)
     - `TELECINED_3_2_FILM` (exact 5-frame field-matching IVTC → recover true 23.976 fps progressive frames with **zero interpolation blur**)
     - `720P60_UPSCALED_1080I` (recover true 60 Hz progressive cadence)
     - `NATIVE_1080I_VIDEO` (motion-compensated multi-frame deinterlacing)
     - `BAD_DEINTERLACE_BAKED` (baked-in comb/tear repair using temporal neighbors)
2. **1B. Motion-Compensated Multi-Frame Deinterlacing (CUDA QTGMC / Bidirectional Optical Flow):**
   - Compute dense FP32 bidirectional optical flow (`t-2, t-1 ↔ t ↔ t+1, t+2`) directly in VRAM.
   - For verified interlaced regions, warp missing scanlines from neighboring opposite-parity fields *along the motion trajectory* (with occlusion/confidence weighting and directional NNEDI3-style spatial fallback only where flow is occluded).
   - **Strict Progressive Protection Mask:** Pixels with high spatial frequency but zero inter-field temporal comb signature are passed through **bit-exact** (eliminates artificial combing and vertical softness!).
3. **1C. Judder & Field-Tearing Repair:**
   - Detect repeated/dropped cadence frames and mid-frame horizontal field tears using row-wise temporal correlation across `t-4..t+4`.
   - Reconstruct torn slices from clean adjacent fields while preserving authentic **23.976 fps film cadence** (never converting film into 60 fps soap-opera motion).
4. **1D. Detail-Preserving QP-Aware Deblocking & Blue-Noise De-banding (CUDA):**
   - Replace unconditional 8×8 smoothing with a **texture-variance-gated directional 4-tap deblocker**: smooth across an 8×8 boundary *only* when the boundary step significantly exceeds the interior variance on both sides (leaves textured/sharp edges untouched!).
   - Add gradient-aware **de-banding + triangular blue-noise dithering** for 8-bit flat-sky/wall posterization.

### Phase 2: 3D-Aware Multi-Frame BUG Removal & Hybrid AI Inpainting (Research → Prototype)
Simple 2D painting/blurring over a BUG leaves an obvious smudge. Our two-tier research architecture:
1. **Stage 2A — Camera-Motion / 3D Parallax Pixel Harvesting (`t-60..t+60` in VRAM):**
   - Track dense optical flow & planar/depth-layer homographies across the shot.
   - As the camera pans, tilts, or dollies, background geometry that passes *out from behind* (or *into*) the BUG mask is warped onto the scene's 3D/depth plane (using monocular depth estimation such as Depth Anything V2 on P40 FP32 + optical flow) and composited into the BUG region with photometric exposure matching!
2. **Stage 2B — Flow-Guided AI Video Inpainting Fallback:**
   - For static-camera shots where occluded pixels are never revealed, run a temporally consistent flow-guided video inpainting network (e.g., **ProPainter** / **E2FGVI** in PyTorch FP32 on Tesla P40) constrained by the surrounding shot's optical flow so textures stay locked to 3D surfaces with zero boiling/flicker.

### Phase 3: Compressed Bitstream Corruption & Video/Audio Dropout Reconstruction (Research → Prototype)
1. **Bitstream Hint Extraction (Before Decoding):**
   - Inspect H.264/MPEG-2 slice headers, macroblock error flags (`AVFrame.decode_error_flags`), neighboring clean motion vectors, and P/B-frame reference residuals to localize exact corrupted macroblocks rather than discarding whole frames.
2. **Video Dropout Reconstruction:**
   - Replace corrupt macroblocks/dropped frames using **bidirectional optical-flow synthesis** (e.g., CUDA flow warping + RIFE / neural frame interpolation in FP32) seeded by clean `t-k` and `t+k` frames, preserving exact audio-video sync.
3. **Audio Dropout Reconstruction:**
   - Replace corrupt/missing AC3 packets (instead of harsh digital silence) with **short-gap LPC / spectral-envelope interpolation** (< 80 ms) and **neural audio inpainting** (e.g., diffusion/codec-based gap synthesis) for longer broadcast dropouts, verified by PESQ / perceptual spectral continuity.

---

## 4. Engineering Lab Frontend (`frontend-lab/`)

To drive this R&D workflow without cluttering the streamlined consumer console (`/`), we provide a dedicated **VidClean Engineering Lab** web application mounted at **`http://localhost:8787/lab/`** (and runnable standalone in dev mode).

### Key Capabilities (All Parameters Exposed, Sensible Defaults Provided)
1. **Challenge-Clip Test Bench & Multi-File Miner:**
   - Select 1 or more video files from disk, configure clip duration (`5.0s`), clips-per-category (`2`), and mining thresholds, and extract challenge clips into `research/testbench/`.
   - Browse all mined clips and commercial truth fixtures; run `pytest tests/test_comdetect_regression.py` live from the UI with pass/fail output.
2. **CUDA Kernel Parameter Workbench & Perceptual Evaluator:**
   - Exposes all processing parameters with safe defaults: method, sample timestamp, clip duration, `enable_decomb`, `enable_deblock`, `bitrate_kbps`, `gpu_id`, and future kernel flags.
   - Displays full **Perceptual & Artifact Scorecard** (`Comb Before/After`, `Block Before/After`, `Sharpness Retention %` with red/green anti-softening gate, `SSIM`, `PSNR dB`, `GPU FPS`).
   - Interactive **Exact Same-Frame A/B Slider** + **6× Amplified Pixel Difference Heatmap** (`|Processed − Original| × 6`) so any unintended softening or artificial combing is immediately visible!
3. **Stream & Commercial Feature-Trace Inspector:**
   - Full raw metadata, VRAM tier telemetry, break-by-break signal diagnostics, and one-click `Save Regression Fixture` (`POST /api/groups/{id}/save-regression-fixture`).
