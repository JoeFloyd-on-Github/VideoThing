# VidClean CUDA GPU Processor Plugins — Complete Implementation Template, Research History & Benchmark Guide

> [!NOTE]
> **Purpose of This Document:** This is a self-contained **engineering specification and implementation template** for the latest version of every VidClean GPU processor plugin. Any engineer or AI should be able to re-implement, verify, or extend any plugin from scratch using the ABI definitions, mathematical equations, CUDA kernel architectures, memory layouts, exact threshold constants, and trial-and-error lessons documented here.
>
> **Hardware & Test Harness:** Dual NVIDIA Tesla P40 (`sm_61`, 2× 24 GB VRAM), Zero-MP4 Raw VRAM Evaluation (`eval_raw_vram_clip` — 0-frame temporal alignment offset, zero H.264 re-encode noise). All metrics and Before / After / 6× Diff Heatmap composites were captured live on 2026-12-30.

---

## 0. Common Plugin ABI & Zero-Copy VRAM Execution Template

Every processor is compiled as an independent versioned shared library (`core-cpp/build/plugins/libvc_<id>_v<major>.so`) exporting 5 C symbols defined in [plugin_abi.h](file:///home/jfloyd/GitHub/VideoThing/core-cpp/include/vidclean/plugin_abi.h):

```c
// Zero-copy NV12 frame resident in GPU VRAM
typedef struct VcGpuFrameView {
    uint8_t* d_y;        // 8-bit luma plane (width x height, pitch = y_stride)
    int y_stride;
    uint8_t* d_uv;       // Interleaved 8-bit UV plane (width x height/2, pitch = uv_stride)
    int uv_stride;
    int width, height;
    double pts_sec;
    int64_t frame_index;
} VcGpuFrameView;

typedef struct VcProcessRequest {
    const VcGpuFrameView* window; // Ring window [center - lookback .. center + lookahead]
    int window_len;
    int center_idx;
    VcGpuFrameView output;        // Pre-allocated NV12 destination in GPU VRAM
    void* cuda_stream;            // cudaStream_t
    int device_id;
} VcProcessRequest;

// Required exports:
const VcPluginDescriptor* vidclean_plugin_describe(void);
void* vidclean_plugin_create(int device_id, const char* params_json);
void  vidclean_plugin_reset(void* instance);
int   vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out);
void  vidclean_plugin_destroy(void* instance);
```

### Canonical Pipeline Execution Order (`stage_order`)
```mermaid
flowchart LR
    A["NVDEC VRAM Ring Buffer<br/>(NV12 Frames)"] --> B["Stage 100<br/>deinterlace@7.0.0<br/>(-4..+4f)"]
    B --> C["Stage 300<br/>deblock@1.0.0<br/>(1f)"]
    C --> D["Stage 600 (Choose One)<br/>color_contrast@1.0.0 /<br/>nonlinear_color_expand@1.0.0 /<br/>local_spatiotemporal_tone@1.0.0 (-3..+3f)"]
    D --> E["Stage 650<br/>bug_removal@3.0.0<br/>(-24..+24f)"]
    E --> F["NVENC / Raw VRAM Frame Server"]
```

**Design Invariant:** Every plugin MUST:
1. Run 100% in GPU VRAM with zero per-frame full-image host transfers (only tiny scalar/histogram reductions `< 4 KB` may cross PCIe).
2. Self-calibrate its parameters internally; optional user parameters must have safe defaults (`1.0` or `0.0`).
3. Report exact `pixels_modified` (`0` = bit-exact passthrough) and a human-readable `notes` telemetry string.
4. Keep `bug_removal` at `stage_order = 650` (**after** color/contrast) so contrast expansion never amplifies faint post-removal residuals.

---

## Executive Benchmark Matrix (Live Tesla P40 Measurements)

| Plugin (Latest) | Stage | VRAM Window | Problematic Source | Throughput | Sharpness Retention | Primary Metric Before → After | SSIM / PSNR |
|---|---:|---|---|---:|---:|---|---:|
| **`deinterlace@7.0.0`** | 100 | 9f (`-4..+4`) | *The Christmas Blessing* @ 1430s (baked combing) | **155.6 fps** | **103.1%** | Bad Edges **22.52% → 0.02%** · Comb `0.620 → 0.215` | `0.9184` / `69.0 dB` |
| **`deinterlace@7.0.0`** | 100 | 9f (`-4..+4`) | *Silver Bells* (TiVo) @ 305s (progressive-encoded comb) | **127.0 fps** | **100.04%** | Bad Edges **0.124% → 0.052%** | `0.9995` / `96.8 dB` |
| **`deinterlace@7.0.0`** | 100 | 9f (`-4..+4`) | *Merry Christmas Ted Cooper* @ 480s (clean progressive) | **125.2 fps** | **100.00%** | **0 pixels modified** (bit-exact do-no-harm) | `1.0000` / `99.0 dB` |
| **`deblock@1.0.0`** | 300 | 1f (`0`) | *Silver Bells* (TiVo) @ 1805s (8×8 macroblocks) | **196.3 fps** | **99.89%** | 8×8 Block Ratio **1.460 → 1.436** (`0.24%` seam px) | `0.9999` / `64.8 dB` |
| **`color_contrast@1.0.0`** | 600 | 1f + EMA | *A Boyfriend for Christmas* @ 605s (washed-out) | **159.9 fps** | **125.31%** | Auto gain `1.28×`, vib `1.09×` | `0.9720` / `22.1 dB` |
| **`nonlinear_color_expand@1.0.0`** | 600 | 1f + EMA | *A Boyfriend for Christmas* @ 605s (washed-out) | **164.7 fps** | **139.62%** | Filmic S `1.30`, toe `1.10`, `colGam=0.81` | `0.9361` / `21.0 dB` |
| **`local_spatiotemporal_tone@1.0.0`** | 600 | 7f (`-3..+3`) | *Silver Bells* (TiVo) @ 305s (flat indoor/outdoor) | **121.9 fps** | **138.15%** | 8×6 tile tone, Block `1.258 → 1.132` | `0.9746` / `25.5 dB` |
| **`bug_removal@2.0.0`** | 650 | 49f (`-24..+24`) | *A Boyfriend for Christmas* @ 605s (opaque multi-color) | **41.2 fps** | **82.32%** | Anisotropic diffusion (blurs red gift box) | `0.9786` / `26.3 dB` |
| **`bug_removal@3.0.0`** | 650 | 49f (`-24..+24`) | *A Boyfriend for Christmas* @ 605s (opaque multi-color) | **36.6 fps** | **83.07%** | **Direct Clone-Stamp + X-Y Blend** (real wood over gift box) | `0.9768` / `26.1 dB` |
| **`bug_removal@2.0.0`** | 650 | 49f (`-24..+24`) | *A Keller Christmas Vacation* @ 700s (swapped promo) | **56.8 fps** | **75.16%** | *When Calls the Heart* promo **100% removed** | `0.9850` / `28.7 dB` |

---

## 1. `deinterlace@7.0.0` — 9-Frame VRAM MC Restoration + IVTC + Single-Field EDI

- **Source:** [deinterlace_v7.cu](file:///home/jfloyd/GitHub/VideoThing/core-cpp/plugins/deinterlace_v7.cu) · **Stage:** `100` · **Window:** `lookback=4, lookahead=4` (9 frames) · **Params:** None (100% self-calibrating)

### 1.1 Requirements & Acceptance Gates
1. **Bit-Exact Progressive Preservation:** On clean progressive video, `pixels_modified == 0`, `sharpness_retention == 100.0%`, `SSIM == 1.0000`.
2. **Lossless IVTC Recovery:** On 3:2 telecined or field-shifted frames, reconstruct original progressive frames by field weaving without spatial interpolation.
3. **Baked/Degraded Combing Elimination:** On progressive-encoded streams with baked bad deinterlacing (e.g., *The Christmas Blessing* @ 1430s), reduce `bad_edge_pct` from `>20%` down to `< 0.1%` while keeping `sharpness_retention >= 98%`.

### 1.2 Research & Trial-and-Error Evolution (`v1` → `v7`)
- **`v1.0` (Single-frame ELA):** Softened progressive frames (`~55%` sharpness) because horizontal fine texture (blinds, brick, hair) triggered vertical oscillation detectors.
- **`v2.0` (4-Gate Progressive-Safe):** Cut false positives, still lost sharpness on high-frequency edges and left ghosting on telecined motion.
- **`v3.0` (3-Frame IVTC):** Recovered standard 3:2 cadence, failed on non-standard edit points and baked combing.
- **`v4.0` (5-Frame IVTC + Vinverse + 9-Angle EDI):** Good decombing, but Vinverse's vertical blur softened progressive detail (`<94%` sharpness gate failed).
- **`v5.0` (Same-Field-Gated IVTC + 9-Angle EDI):** **Key breakthrough**—requiring cross-field oscillation to exceed *same-field* vertical gradient achieved `100.0%` progressive preservation. Still had chroma bleed and soft edges on heavy motion.
- **`v6.0` (MC Pristine Chroma + Ghost-Free Single-Field EDI):** Eliminated double-vision ghosting by interpolating strictly from one clean field and warping chroma from a clean neighbor, but `±2` frames wasn't always wide enough to bracket a 3-frame combed run.
- **`v7.0` (9-Frame Bidirectional MC Restoration):** Expanded window to `[-4..+4]`, added a vertical-blurred comb-free guide for accurate 8×8 MV estimation on combed frames, 3×3 median MV smoothing, bicubic MC luma + chroma synthesis from bracketing clean neighbors, and single-field 9-angle EDI fallback.

### 1.3 Mathematical & CUDA Implementation Template

#### Step 1: Same-Field-Gated True Comb Detector (`true_comb_strength`)
For pixel $(x, y)$ with vertical stencil $y_{-2}, y_{-1}, y_0, y_{+1}, y_{+2}$:
1. **Strict sign alternation:** Require $(y_0 - y_{-1})(y_{+1} - y_0) < 0$ (otherwise return `0`).
2. **Cross-field oscillation:** $C = |y_0 - \tfrac{1}{2}(y_{-1} + y_{+1})|$. Require $C > C_{\min}$ (`15.0` at center, `10.0` at horizontal neighbors $x \pm 1$).
3. **Same-field smoothness gate (prevents false triggers on sharp progressive edges!):**
   $$S = \tfrac{1}{2}\big(|y_0 - y_{-2}| + |y_0 - y_{+2}|\big), \quad \text{require } C > 1.8\,S + 8.0$$
4. **Horizontal confirmation:** At least one horizontal neighbor $(x-1, y)$ or $(x+1, y)$ must also pass with $(C_{\min}=10.0, r=1.4, b=5.0)$.

#### Step 2: 13-Candidate Window Scoring (`score_one_candidate_v7_kernel`)
- **Launch:** `grid((W/2+15)/16, (H/2+15)/16)`, `block(16, 16)`, shared-memory `atomicAdd` reduction into `d_scores[0..12]`.
- Scores all 9 window frames `[f-4 .. f+4]` plus 4 immediate weaves of `cur`: `(prev_even+cur_odd)`, `(cur_even+prev_odd)`, `(next_even+cur_odd)`, `(cur_even+next_odd)`.
- **Decision Tree:**
  - If `score(cur) / (W*H/4) < 0.0012`: **Bit-Exact Progressive Fast Path** (`cudaMemcpy2DAsync` Y & UV, `pixels_modified = 0`).
  - Else if best immediate weave beats `cur` by `> 45%` and has low residual comb: **Lossless IVTC Weave** (`weave_fields_y_v7_kernel`).
  - Else: **9-Frame Bidirectional MC Restoration** below.

#### Step 3: Comb-Free Guide & 8×8 Tile Motion Estimation
1. **`make_comb_free_guide_kernel`:** Applies a `[1, 2, 1] / 4` vertical filter to `cur` so comb teeth vanish before block matching.
2. **Select nearest clean references** $L \in [f-4..f-1]$ and $R \in [f+1..f+4]$ with lowest `d_scores`.
3. **`estimate_mv_tile_v7_kernel`:** 1 thread block per `8×8` tile; searches `[-16..+16]` coarse (stride 2) + `[-2..+2]` fine refinement minimizing SAD against the comb-free guide.
4. **`median_smooth_mv_v7_kernel`:** 3×3 spatial median filter over tile MVs to eliminate outlier vectors.

#### Step 4: Bicubic MC Synthesis (`mc_luma_v7_kernel`, `mc_chroma_v7_kernel`) + Single-Field 9-Angle EDI Fallback (`single_field_edi9_v7_kernel`)
- For each combed pixel, warp clean luma & chroma from $L$ and $R$ using Catmull-Rom bicubic sampling. Where warped $L$ and $R$ agree (`|Y_L - Y_R| < 18`) and match the clean field of `cur`, fuse them cleanly.
- Where occluded or unmatched, reconstruct missing scanlines **strictly from the single cleaner parity field** by evaluating 9 directional slopes $\Delta x \in \{-4, -3, -2, -1, 0, +1, +2, +3, +4\}$ across rows $y-1$ and $y+1$, picking the minimum directional gradient angle.

### 1.4 Live Test Bench Examples
**Worst-case baked bad deinterlace — *The Christmas Blessing* @ 1430s (`badEdge: 22.52% → 0.02%`, `sharp: 103.1%`, `155.6 fps`):**
![deinterlace@7.0.0 on The Christmas Blessing @ 1430s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/deinterlace_v7_christmas_blessing_1430s.jpg)

**Progressive-encoded TiVo mild combing — *Silver Bells* @ 305s (`badEdge: 0.124% → 0.052%`, `sharp: 100.04%`, `SSIM 0.9995`, `127.0 fps`):**
![deinterlace@7.0.0 on Silver Bells @ 305s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/deinterlace_v7_silver_bells_300s.jpg)

**Clean progressive "do-no-harm" reference — *Merry Christmas Ted Cooper* @ 480s (`0` pixels modified, `SSIM 1.0000`, `125.2 fps`):**
![deinterlace@7.0.0 on Merry Christmas Ted Cooper @ 480s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/deinterlace_v7_ted_cooper_progressive_480s.jpg)

### 1.5 Limitations & Next-Version (`v8.0`) Template
- **Field-blended standards conversions (PAL→NTSC):** Linearly blended fields have no alternating scanline sign flips; `v8.0` should add a temporal unblending solver $I_t = w I_{t-1} + (1-w) I_{t+1}$ detected via 3-frame residual minimization.
- **4×4 half-pel MV refinement:** Splitting 8×8 tiles with high SAD variance into 4×4 sub-tiles will sharpen small fast-moving hands/branches.

---

## 2. `deblock@1.0.0` — Adaptive 8×8 Macroblock Deblocker

- **Source:** [deblock_v1.cu](file:///home/jfloyd/GitHub/VideoThing/core-cpp/plugins/deblock_v1.cu) · **Stage:** `300` · **Window:** `1f` · **Params:** None (self-calibrating)

### 2.1 Requirements & Implementation Template
- **Goal:** Smooth 8×8 MPEG-2 / H.264 macroblock seams on flat/dark broadcast regions while preserving `>= 99.5%` interior sharpness.
- **Single-Pass Kernel (`deblock_v1_kernel`):** `grid((W+15)/16, (H+15)/16)`, `block(16, 16)`.
- Inspects **only** 8×8 grid boundary pixels (`(x & 7) ∈ {0, 7}` horizontally, `(y & 7) ∈ {0, 7}` vertically).
- Let $q_0$ be the current pixel, $q_1$ its interior neighbor, $p_0$ the adjacent pixel across the 8×8 seam, and $p_1$ the next pixel beyond $p_0$:
  $$\text{seam} = |q_0 - p_0|, \quad \text{inner} = \tfrac{1}{2}\big(|q_1 - q_0| + |p_1 - p_0|\big)$$
  $$\text{if } 4.0 < \text{seam} < 22.0 \;\land\; \text{seam} > 2.2\,\text{inner} + 2.5:\quad w = \min\!\left(0.35,\;\frac{\text{seam} - 2.2\,\text{inner}}{36.0}\right),\quad q_0' = q_0 + w(p_0 - q_0)$$
- UV chroma is copied losslessly (`cudaMemcpy2DAsync`).

### 2.2 Live Test Bench Example
**TiVo dark indoor compression — *Silver Bells* @ 1805s (`block: 1.460 → 1.436`, `sharp: 99.89%`, `SSIM 0.99994`, `196.3 fps`):**
![deblock@1.0.0 on Silver Bells @ 1805s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/deblock_v1_silver_bells_1800s.jpg)

### 2.3 Limitations & Next-Version (`v2.0`) Template
- **Fixed `x & 7` phase:** Fails on rescaled (720p→1080p) or cropped broadcasts where block seams shifted off mod-8 coordinates.
- **`v2.0` template:** Add a 0.1 ms 1D autocorrelation/FFT pass over horizontal & vertical gradient energy to auto-detect dominant block stride & phase `(period_x, phase_x, period_y, phase_y)`, apply 2-tap + 4-tap H.264-style loop filtering on both Y and UV, and add a temporal-variance-gated DCT mosquito-noise deringer.

---

## 3. `color_contrast@1.0.0` — Temporal-Adaptive Contrast & Color Restorer

- **Source:** [color_contrast_v1.cu](file:///home/jfloyd/GitHub/VideoThing/core-cpp/plugins/color_contrast_v1.cu) · **Stage:** `600` · **Window:** `1f` + stateful scene-cut-aware EMA · **Params:** `contrast_strength`, `color_strength`, `wb_strength` (`0..2`, default `1.0`)

### 3.1 CUDA Implementation Template
1. **Stats Reduction (`collect_color_stats_kernel`, `<0.1 ms`):** 2×2 subsampled 256-bin shared-memory Y histogram + neutral gray-world UV sums gated to `45 <= Y <= 220` and `|U-128| + |V-128| <= 26` (so saturated colored walls/sunsets never bias white balance).
2. **Scene-Cut-Aware Temporal EMA (Host, `<0.02 ms`):**
   - Extract exact percentiles $p_{02}, p_{50}, p_{98}$ from the 256-bin histogram.
   - Compute 32-bin coarse histogram L1 distance $d_{\text{cut}} = \sum_{b=0}^{31} |H_t(b) - H_{t-1}(b)|$. If $d_{\text{cut}} > 0.35$, snap EMA instantly (hard cut); otherwise smooth with $\alpha_{\text{ema}} = 0.08$ (eliminates flicker/pumping!).
3. **Luma Contrast + Bayer Dither (`apply_luma_contrast_kernel`):**
   - Soft-knee linear expansion mapping $[p_{02}, p_{98}] \to [16, 235]$ (capped gain) + gentle symmetric S-curve:
     $$y_{\text{norm}} = \text{clamp}\!\left(\frac{Y - b_{\text{eff}}}{w_{\text{eff}} - b_{\text{eff}}}, 0, 1\right), \quad y' = y_{\text{norm}} + S \cdot y_{\text{norm}}(1 - y_{\text{norm}})(2 y_{\text{norm}} - 1)$$
   - Add 4×4 ordered Bayer matrix dithering (`±0.45` LSB) before `lrintf` quantization to prevent 8-bit sky/wall banding.
4. **Skin-Safe Chroma Vibrance (`apply_chroma_vibrance_kernel`):**
   - Subtract clamped neutral cast `(ema_u_bias, ema_v_bias)` scaled by `wb_strength`.
   - Compute skin-tone mask in UV space (`du < 0, dv > 0`, warm flesh quadrant) and attenuate saturation boost by up to 65% on skin tones so faces stay natural.

### 3.2 Live Test Bench Example
**Washed-out winter scene — *A Boyfriend for Christmas* @ 605s (`gain=1.28×`, `sharp: 125.31%`, `SSIM 0.9720`, `159.9 fps`):**
![color_contrast@1.0.0 on A Boyfriend for Christmas @ 605s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/color_contrast_v1_boyfriend_600s.jpg)

---

## 4. `nonlinear_color_expand@1.0.0` — Non-Linear Perceptual Color & Contrast Expander

- **Source:** [nonlinear_color_expand_v1.cu](file:///home/jfloyd/GitHub/VideoThing/core-cpp/plugins/nonlinear_color_expand_v1.cu) · **Stage:** `600` · **Window:** `1f` + EMA · **Params:** `contrast_extra`, `color_expand`, `wb_strength`, `shadow_depth` (`0..2`, default `1.0`)

### 4.1 CUDA Implementation Template
1. **3-Zone Stats (`collect_nl_color_stats_kernel`):** Collects 5 luma percentiles (`p01, p10, p50, p90, p99`), **3 separate neutral WB accumulators** (`zone 0`: shadows `Y < 75`, `zone 1`: midtones `75..175`, `zone 2`: highlights `Y > 175`), and mean radial chroma $r = \sqrt{(U-128)^2 + (V-128)^2}$.
2. **Non-Linear Filmic Luma (`apply_nl_luma_kernel`):**
   - Power-law shadow toe recovery $y_{\text{toe}} = y^{\gamma_{\text{toe}}}$ (`toe` self-calibrated from `p01` / `p10` milky haze).
   - Asymmetric filmic S-curve protecting highlights (`p90..p99` shoulder rolloff) while expanding midtone contrast.
   - Subtle 3×3 unsharp local clarity (`clar ~ 0.15..0.30`) + 4×4 Bayer dithering.
3. **Non-Linear Radial Chroma Expansion (`apply_nl_chroma_kernel`):**
   - Smoothly interpolates the 3-zone white balance `(u_bias(Y), v_bias(Y))` by pixel luma $Y$ (fixes mixed blue-shadow / warm-highlight lighting!).
   - Applies concave perceptual gamma expansion to normalized chroma radius $\hat{r} = r / 112$:
     $$\hat{r}' = \hat{r}^{\gamma_{\text{col}}} \cdot (1 + \text{boost} \cdot (1 - \hat{r})) \quad (\gamma_{\text{col}} \in [0.75, 0.95])$$
     Muted colors ($\hat{r} \ll 1$) expand strongly while already-vivid primaries roll off smoothly inside Rec.709 gamut bounds, with skin-quadrant damping.

### 4.2 Live Test Bench Example
**Washed-out winter scene — *A Boyfriend for Christmas* @ 605s (`NL[toe=1.10, S=1.30, colGam=0.81, boost=0.58]`, `sharp: 139.62%`, `SSIM 0.9361`, `164.7 fps`):**
![nonlinear_color_expand@1.0.0 on A Boyfriend for Christmas @ 605s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/nonlinear_color_expand_v1_boyfriend_600s.jpg)

---

## 5. `local_spatiotemporal_tone@1.0.0` — Bidirectional Local Detail Tone & Color Expander

- **Source:** [local_spatiotemporal_tone_v1.cu](file:///home/jfloyd/GitHub/VideoThing/core-cpp/plugins/local_spatiotemporal_tone_v1.cu) · **Stage:** `600` · **Window:** `lookback=3, lookahead=3` (**7 bidirectional frames** `[-3..+3]`) · **Params:** `local_contrast`, `shadow_preserve`, `highlight_preserve`, `muted_color_boost`, `wb_strength`

### 5.1 Why Global Curves Fail & How Bidirectional Tile Fields Fix It
Global tone curves cannot simultaneously lift a dark backlit actor and preserve snowy highlight detail—and unidirectional EMAs always lag behind transitions. `local_spatiotemporal_tone@1.0.0` solves both using a **48-tile (8×6) bidirectional spatiotemporal control field**.

### 5.2 CUDA Implementation Template
1. **Per-Frame 8×6 Tile Histograms (`collect_tile_stats_kernel`, `<0.08 ms/frame`):**
   - Subsamples 4×4 (`~2,700` samples/tile at 1080p) for each of the 7 frames in `[-3..+3]`, accumulating `tile_hist[48][16]`, local neutral `(u_sum, v_sum, n_cnt)`, and local chroma dullness.
2. **Bidirectional Temporal + Spatial Field Solver (Host, `<0.1 ms`):**
   - For each neighbor $k \in \{-3,-2,-1,+1,+2,+3\}$, computes normalized histogram similarity $w_k = \exp(-4.5 \cdot d_{\text{hist}}(t, t+k)) \cdot \exp(-0.25|k|)$ (automatically drops to `0` across scene cuts in *either* forward or reverse time!).
   - Temporally blends each tile's `(p05, p50, p95, wb_u, wb_v, dullness)` across all matching past and future frames.
   - Applies 3×3 spatial smoothing across the 8×6 grid and blends `65% local + 35% global` so adjacent regions stay cohesive without blotches.
3. **Bilinear Per-Pixel Tone & Chroma (`apply_local_st_luma_kernel`, `apply_local_st_chroma_kernel`):**
   - Bilinearly interpolates the 4 surrounding tile centers for every pixel $(x, y)$, applies local shadow-toe lift + highlight-shoulder compression + edge-aware local micro-contrast + spatially varying muted-color boost + 4×4 Bayer dithering.

### 5.3 Live Test Bench Example
**Flat TiVo indoor/outdoor scene — *Silver Bells* @ 305s (`LocalST[4f/4f p02=17 p98=135 dull=1.00]`, `sharp: 138.15%`, `block: 1.258 → 1.132`, `SSIM 0.9746`, `121.9 fps`):**
![local_spatiotemporal_tone@1.0.0 on Silver Bells @ 305s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/local_spatiotemporal_tone_v1_silver_bells_300s.jpg)

### 5.4 Next-Version (`v2.0`) Template
- Gate dark-tile shadow lift by local tile variance so low-bitrate MPEG-2 shadow noise isn't amplified.
- Replace 8×6 bilinear interpolation with a fast GPU box-guided filter ($r = 32$) to eliminate faint halos on dark-object-against-bright-snow silhouettes.

---

## 6. `bug_removal@3.0.0` — Spatiotemporal + Direct Clone-Stamp X-Y Blend + Inverse-Alpha Multi-BUG Remover

- **Source:** [bug_removal_v3.cu](file:///home/jfloyd/GitHub/VideoThing/core-cpp/plugins/bug_removal_v3.cu) + [diagnostics.py](file:///home/jfloyd/GitHub/VideoThing/ai-workers/vidclean_ai/diagnostics.py) (`v11`) · **Stage:** `650` (after color!) · **Window:** `lookback=24, lookahead=24` (**49 frames**) · **Params:** `strength`, `auto_discover` (def `0.0`), `temporal_weight`, `deblend_detail`, `clone_stamp` (def `1.0`), `self_check`

### 6.1 Research & Trial-and-Error Evolution (`v1.0` → `v1.1` → `v2.0` → `v3.0`)
1. **`v1.0` → `v1.1` (Per-Hint Buffers & Heatmap Self-Check):** Fixed top-corner false removals and bleed above *Countdown to Christmas* by adding a `>=15` distinct-scene gate, independent per-hint VRAM buffers (`d_mask`, `d_gx`, `d_gy`), and an in-VRAM post-removal diff-heatmap verifier (`verify_heatmap_roi_kernel` + `restore_roi_pixels_kernel`).
2. **`v1.1` → `v2.0` (Inverse-Alpha De-Blending & Stage Reordering):** Semi-transparent logos like *Hallmark* obey $I(x,y) = (1-\alpha)B + \alpha L$. Inverting the alpha blend directly recovers crisp underlying texture; moving `stage_order` to `650` prevented color expansion from amplifying residuals.
3. **`diagnostics.py` `v7` → `v11` (Cosine-Cluster Multi-Overlay Peeling):** When Hallmark swapped bottom-left promos (*Countdown to Christmas* vs. *"4 Days Until WHEN CALLS the HEART"*), Pass 0's `corr >= 0.28` swallowed the promo frames. Clustering by pairwise Sobel-gradient cosine similarity (`sim >= 0.42`, peel `corr >= 0.58`) cleanly isolates up to **3 independent overlays per corner**.
4. **`v2.0` → `v3.0` (Direct Exemplar Clone-Stamp + X-Y Edge Blend — New!):** On opaque multi-color BUGs with a static camera (like *A Boyfriend for Christmas* @ 605s), 49-frame temporal propagation has no unoccluded background samples and anisotropic PDE diffusion produces a flat, blurry smudge (and chroma bleed on red ornaments). `v3.0` replaces flat diffusion with a **GPU Exemplar Clone-Stamp + X-Y Edge Blend**.

### 6.2 Complete CUDA Implementation Template (`v3.0.0`)

#### Stage A: Multi-Overlay Hint Extraction (`diagnostics.py` `v11`)
- Sample 64 native-res VRAM frames via 4-way parallel NVDEC.
- For each approved corner ROI, iteratively cluster remaining frames by pairwise Sobel-gradient cosine similarity (`sim >= 0.42`, up to 3 overlays/corner).
- Compute median signed gradients $(m_{gx}, m_{gy})$, consistency $\text{cons} = \frac{\|\mathbf{m}\|}{\text{med}(\|\mathbf{g}\|) + 6}$, morphological close (`9×9`) + dilate (`7×7`) + hole-fill (`< 140 px`).
- Fit per-pixel linear transmission $s_y(x,y) = 1 - \alpha(x,y)$ and $C_y(x,y) = \alpha L_y$ against Telea-inpainted surround anchors across all ON-frames (`deblendable = 1` if `p95_alpha <= 0.68`).

#### Stage B: Per-Frame Presence Gate + 49-Frame MC Temporal Propagation
- `hint_presence_corr_kernel`: Signed-gradient cosine correlation against each hint's independent VRAM template (`r.gate = smoothstep(0.16, 0.34, corr)`). Absent BUGs modify `0` pixels.
- `estimate_tile_mv_kernel` + `gather_temporal_clean_kernel`: 32×32 tile motion estimation across 8 bracketing frames in `[-24..+24]`, accumulating clean unmasked background pixels with time decay $1 / (1 + 0.035|\Delta t|)$.

#### Stage C: Harmonic Illumination Guide → GPU Direct Clone-Stamp + X-Y Edge Blend (`v3.0.0` New Kernels)
1. **Boundary-Anchored Guide:** 32 harmonic relaxation + 28 anisotropic edge-directed iterations produce smooth illumination guide $G(x,y)$ in `work_y0`.
2. **Coherent 4×4-Tile Clean Patch Search (`clone_stamp_search_kernel`):**
   - For each `4×4` tile touching `active_mask > 0.03`, searches a `±68 px` ring (coarse stride 4 px + fine `±2 px`) strictly over **guaranteed-clean 9×9 patches** (`active_mask <= 0.02` at center and all 4 corners).
   - Minimizes:
     $$\text{Cost}(dx, dy) = \sum_{(p_x, p_y) \in 3\times 3} \big|Y_{\text{cur}}(x+dx+p_x, y+dy+p_y) - G(x+p_x, y+p_y)\big| + 0.18\sqrt{dx^2 + dy^2}$$
3. **Coherence Enforcement (`clone_stamp_median_smooth_kernel`):** 3×3 vector median over `(dx, dy)` so neighboring 4×4 tiles stamp **contiguous, unbroken background texture** (like a real Photoshop Clone Stamp stroke).
4. **Direct Full-Pixel Clone-Stamp + Hermite X-Y Edge Blend (`clone_stamp_xy_blend_y_kernel`, `clone_stamp_xy_blend_uv_kernel`):**
   - Computes smooth Hermite border feather $e(m) = 3t^2 - 2t^3$ for $t = \text{clamp}((m - 0.03)/0.40, 0, 1)$ and blends directly onto real cloned clean pixels $(Y_{\text{src}}, U_{\text{src}}, V_{\text{src}})$:
     $$Y'(x, y) = (1 - w_d)\,G(x, y) + w_d\,Y_{\text{cur}}(x+dx, y+dy), \quad w_d = \min(0.92,\; 0.80 \cdot s_{\text{clone}} \cdot e(m))$$
   - Identical X-Y feathered direct UV stamp prevents red/green chroma bleed from opaque multi-color ornaments.

#### Stage D: Dual-Mode Final Fusion & Heatmap Self-Check
- **Semi-transparent (`has_deblend_maps`):** Per-frame Rec.709 gamma calibration (`fit_deblend_beta_kernel`) + inverse-alpha recovery $B = (I - \beta C_y) / s_y$ (`apply_inverse_alpha_y_kernel`).
- **Opaque (`!has_deblend_maps`):** Fuses 49-frame temporal clean samples (where `temp_w > 0`) with the `v3.0.0` Direct Clone-Stamp + X-Y Edge Blend (`fuse_and_write_y_kernel` / `uv_kernel`).
- **Self-Check (`verify_heatmap_roi_kernel` + `restore_roi_pixels_kernel`):** Verifies post-removal diff compactness on unhinted ROIs and restores pre-modified pixels on failure.

### 6.3 Live Test Bench Examples

**Opaque multi-color BUG + Static Camera — *A Boyfriend for Christmas* @ 605s (`v2.0.0` Diffusion vs. `v3.0.0` Direct Clone-Stamp + X-Y Blend, `36.6 fps`, `sharp: 82.32% → 83.07%`):**
![bug_removal v2 vs v3 on A Boyfriend for Christmas @ 605s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/bug_removal_v2_vs_v3_boyfriend_605s.jpg)

**Swapped transient promo BUG (*"4 Days Until WHEN CALLS the HEART"*) — *A Keller Christmas Vacation* @ 700s (`active_hints=2/2`, `56.8 fps`, `SSIM 0.9850`):**
![bug_removal on A Keller Christmas Vacation @ 700s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/bug_removal_v2_keller_700s.jpg)

**Dual semi-transparent corner BUGs — *Merry Christmas Ted Cooper* @ 480s (`active_hints=2/3`, `65.0 fps`, `SSIM 0.9894`):**
![bug_removal on Merry Christmas Ted Cooper @ 480s](/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/bug_removal_v2_ted_cooper_480s.jpg)

### 6.4 Key Visual Diagnosis from `v3.0.0` & Concrete Blueprint for `v3.1`
Look closely at the *A Boyfriend for Christmas* @ 605s comparison above:
- **What `v3.0.0` improved immediately:** On the right side, the bright red gift box (which `v2.0.0` turned into a blurry red blob) was replaced with **real brown wood pixels** cloned from the adjacent wood box!
- **Two exact remaining failure modes exposed by that frame (blueprint for `v3.1`):**
  1. **Soft white drop-shadow glow halo around opaque logos:** Because the soft white glow behind `"Hallmark CHANNEL"` has *no sharp Sobel edges*, the Sobel-based mask stops at the red letters and leaves the white glow outside `active_mask`—causing the Clone-Stamp search to sample *inside* the white glow right next to the letters. **Fix for `v3.1`:** Expand the opaque BUG mask using a **temporal-median luma-excess halo detector** (`med_Y(x,y) - surrounding_wood_Y > 18` within `±36 px` of detected strokes) so the entire white glow is enclosed inside `active_mask` and Clone-Stamp pulls 100% clean wood from *above* the glow!
  2. **Bottom-border 4 px broadcast VBI/overscan garbage row:** Notice the tiny green/red pixels along the very bottom edge (`y = 1076..1079`) in `v3.0.0` where `clone_stamp_search_kernel` sampled near `h - 5`. **Fix for `v3.1`:** Restrict Clone-Stamp source coordinates to `sy ∈ [12, h - 16]` and `sx ∈ [12, w - 12]` so VBI/overscan edge noise is never cloned.

---

## 7. Expanded Regression Testbench Collection (23 Clips)

All 7 newly added challenge clips are persisted in [research/testbench/clips/](file:///home/jfloyd/GitHub/VideoThing/research/testbench/clips) and indexed in [manifest.json](file:///home/jfloyd/GitHub/VideoThing/research/testbench/manifest.json) (23 clips total):
- `silver_bells_2016_bad_deinterlace_washed_300s` & `silver_bells_2016_compression_blocks_1800s` (*Silver Bells* TiVo 2016)
- `boyfriend_for_christmas_2019_washed_snow_600s` & `boyfriend_for_christmas_2019_motion_deinterlace_2400s` (*A Boyfriend for Christmas* 2019)
- `christmas_blessing_2015_worst_deinterlace_1430s` (*The Christmas Blessing* 2015)
- `ted_cooper_2025_clean_progressive_dual_bug_480s` (*Merry Christmas Ted Cooper* 2025)
- `keller_vacation_2025_swapped_promo_bug_700s` (*A Keller Christmas Vacation* 2025)
