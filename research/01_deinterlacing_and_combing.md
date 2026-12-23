# 01 — Multi-Frame Deinterlacing, Baked-In Combing & Field-Blending Reversal

## 1. Problem Taxonomy in Broadcast Recordings

Broadcast captures (ATSC MPEG-2, cable H.264, DVR transcodes) exhibit four distinct interlacing failure modes that single-frame filters (`yadif`, `bwdif`) handle unevenly:

1. **True Native 1080i / 480i Interlaced Video (`59.94` fields/sec):** Even and odd scanlines come from two distinct temporal instants (`t` and `t + 1/59.94s`). Per **EBU Tech 3285 / R 103**, **SMPTE**, and **QTGMC** archival standards, native `1080i` is a **60 Hz temporal source** and must be deinterlaced at **double-rate (`1080p59.94`)** to preserve all 59.94 real camera instants — never halved to `29.97p` (which discards 50% of temporal resolution and adds artificial judder).
2. **`720p60 → 1080i60 → 1080p` Round-Trip Transcode:** A native `720p59.94` progressive broadcast (e.g., ABC/FOX/ESPN) was upscaled and field-split to `1080i60` by a headend, then bob-deinterlaced to `1080p59.94` (leaving vertical resolution pulsing, interline twitter, and diagonal aliasing) or progressive-encoded to `1080p29.97` with baked combing. Must be identified as a **60 Hz (`59.94p`)** source (unless carrying 3:2 film repeats) and restored at `59.94p` with motion-compensated anti-aliased field reconstruction.
3. **Baked-In Combing (Progressive-Encoded Interlaced / Telecine):** A downstream transcode or DVR encoded interlaced fields as progressive 29.97p H.264 without deinterlacing/IVTC first, baking sawtooth edges into 4:2:0 chroma and macroblocks. (If the underlying cadence is 3:2 film, restore to **`23.976p`**; if native 60i/720p60, restore to **`59.94p`**.)
4. **Field-Blended Standards Conversions (PAL 25i ↔ NTSC 29.97i):** Weighted linear blends of adjacent temporal fields (`F_out = w · F_a + (1 - w) · F_b`), causing persistent double-image ghosting that normal deinterlacers cannot remove.
5. **Crude Bob / Linear-Deinterlace Aliasing:** Prior single-field bobbing or discard-field scaling left stair-stepped diagonals ("jaggies") and vertical line shimmer.

---

## 2. State of the Art (Open Source & Academic Literature)

### A. Archival Gold Standard: Motion-Compensated Temporal Deinterlacing
- **QTGMC** (*Quick Temporal Gaussian Motion Compensated*, AviSynth/VapourSynth): Still the preservation benchmark for difficult interlaced broadcast and analog sources. Chains:
  1. Initial edge-directed spatial interpolation (**NNEDI3** or **EEDI3**) to reconstruct missing scanlines without stair-stepping.
  2. Multi-frame motion estimation (**MVTools** / `mv.Super` + `mv.Analyse`) across a temporal radius of `±2` to `±3` frames.
  3. Motion-compensated temporal binomial/Gaussian smoothing to cancel vertical line shimmer ("bob flicker") and restore vertical resolution from neighboring fields.
  4. Source-matching & sharpness recovery back against the original uninterpolated field lines.
- **NNEDI3 / NNEDI3CL:** Uses a compact, pre-trained local predictor network (not a deep CNN) over an `8×6` or `16×6` pixel neighborhood to predict missing scanlines along arbitrary diagonal edge angles. `NNEDI3CL` runs on GPU via OpenCL/CUDA at very high throughput.
- **sRestore / ExBlend:** Specialized temporal unblending filters that detect field-blend cycles and algebraically drop or unblend ghosted fields back to the original 23.976p or 25p cadence.

### B. Deep Learning Multi-Frame Deinterlacers (PyTorch / CUDA)
- **`vs_deepdeinterlace` (VapourSynth / PyTorch):** Packages multiple temporally aware neural deinterlacers with native luma/chroma separation:
  - **DDD (Deep Video Deinterlacing):** Lightweight multi-frame CNN (~50 fps on modern GPUs; very fast in FP32 on Tesla P40).
  - **DeF:** Mid-tier model using positional encodings for field parity awareness.
  - **DfConvEkSA:** High-accuracy multi-frame spatial-temporal attention model (offline restoration speed, ~5 fps, strongest texture recovery on fine patterns).
- **VINet / Deep Video Deinterlacing (Zhu et al., Disney Research adaptations):** Exploits odd/even field temporal consistency across 3–5 adjacent fields using residual temporal feature fusion.

### C. Hardware-Native Baseline
- **`bwdif_cuda` (FFmpeg):** Bob Weaver Deinterlacing Filter running directly on `AV_PIX_FMT_CUDA` surfaces. Fast (~300+ fps on Tesla P40), zero-copy, and already integrated in VidClean Stage 5, **but** uses only a 3-field local stencil without motion compensation or edge-directed neural prediction — meaning it can still leave mild shimmer on fine horizontal details and cannot reverse field-blending.

---

## 3. Custom Multi-Frame CUDA `sm_61` Kernel Design for VidClean

Because our **Dual Tesla P40 (48 GB VRAM)** can hold a **32–64 frame sliding window** in VRAM alongside a **shared optical flow field** (computed once per window and reused across all repair stages), we can build a custom **Fused Multi-Frame Motion-Compensated Decomber (`cuda/decomb_mc_kernel.cu`)** that bridges QTGMC quality with native CUDA speed:

### Algorithm Pipeline (5-Frame Sliding Window `[t-2, t-1, t, t+1, t+2]` in VRAM)
1. **Per-Pixel Comb & Motion Mask (`comb_mask(x, y)`):**
   - Computes alternating vertical field-parity energy `(Y(y) - Y(y-1)) * (Y(y) - Y(y+1))` normalized by horizontal gradient.
   - **Crucial accuracy property:** Pixels below the comb threshold are passed through **100% bit-exact untouched** (zero softening of clean progressive scenes!).
2. **Temporal Field Alignment via Shared Optical Flow:**
   - Warps opposite-parity scanlines from `t-1` and `t+1` (and `t-2`/`t+2` when occlusion-checked) into frame `t`'s coordinates using bicubic Catmull-Rom interpolation in FP32.
   - Validates forward-backward flow consistency (`|F_{t->t+1}(p) + F_{t+1->t}(p + F_{t->t+1}(p))| < 1.5 px`) to mask out occluded regions.
3. **Edge-Directed Spatial Fallback (CUDA NEDI / Directional Cubic):**
   - For occluded pixels where temporal warping fails, evaluates 7 directional edge angles (`-63°` to `+63°`) in shared memory (`__shared__ float tile[20][36]`) and interpolates along the minimum-variance edge direction (eliminating diagonal stair-stepping).
4. **Adaptive Temporal Shimmer Suppression:**
   - Applies a gentle motion-compensated 3-tap temporal Gaussian filter strictly on combed/interpolated rows to eliminate vertical line twitter without blurring moving objects.

### Expected Performance on Tesla P40 (`sm_61`, FP32)
- Memory footprint for 7-frame 1080p FP32 luma+chroma window: **~88 MB VRAM**.
- Expected throughput: **60–120 fps at 1080p** in pure FP32 CUDA (10×–20× faster than CPU QTGMC while matching its temporal stability on broadcast material).
