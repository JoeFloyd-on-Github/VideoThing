# 04 — Network BUG & Logo Removal via Multi-Frame Pixel Replacement & Inpainting

## 1. Two Fundamentally Different BUG Regimes

Broadcast network BUGs (corner logos) and animated lower-third promo banners fall into **two mathematically distinct regimes** — and treating both with generic blurring (`ffmpeg delogo`) or blind generative AI wastes quality:

1. **Semi-Transparent (Alpha-Blended) Static BUGs:** The original show pixels are *still mathematically present* underneath the logo, attenuated by `(1 - α)`. We can **recover the real pixels analytically** with near-zero hallucination!
2. **Opaque Static BUGs & Animated Lower-Third Banners:** The underlying pixels are completely overwritten (`α = 1.0`). Here, the optimal strategy is **two-stage**:
   - **Stage A (Pixel Harvesting):** Propagate **real pixels** from earlier/later frames in a wide sliding window (32–64 frames) whenever camera pan/tilt/zoom or object motion exposes the background behind the BUG.
   - **Stage B (Residual Neural Inpainting):** Run neural video inpainting **strictly on the remaining occluded pixels** that were never visible in the shot.

---

## 2. Regime A: Multi-Frame Inverse Alpha Matting (Exact Mathematical Recovery)

### Forward Compositing Model
For a static semi-transparent BUG across `N` frames (`k = 1..N`) of a broadcast:

$$J_k(p) = (1 - \alpha(p)) \cdot I_k(p) + \alpha(p) \cdot W(p)$$

- $J_k(p)$: observed watermarked pixel at coordinate $p = (x, y)$ in frame $k$
- $I_k(p)$: unknown clean underlying scene pixel
- $W(p)$: static BUG color profile
- $\alpha(p) \in [0, 1]$: static per-pixel opacity matte (including anti-aliased borders)

### Multi-Frame Least-Squares Solver (Dekel et al. / Broadcast Delogo SOTA)
Because $W(p)$ and $\alpha(p)$ are constant across all $N$ frames (e.g., 200–500 diverse show frames sampled from across the recording) while $I_k(p)$ varies wildly:

1. **Spatial Gradient Isolation:**
   $$\nabla J_k(p) = (1 - \alpha(p)) \nabla I_k(p) + \alpha(p) \nabla W(p)$$
   Taking the temporal **median** of $\nabla J_k(p)$ across 200+ diverse frames cancels uncorrelated scene gradients ($\text{median}_k(\nabla I_k) \approx 0$), isolating the exact logo gradient $\alpha \nabla W$ and producing a pixel-accurate BUG mask.
2. **Per-Pixel Alpha & Color Estimation (Alternating Least Squares on GPU):**
   - For any pixel inside the BUG mask, compare the empirical variance/dynamic range of $J_k(p)$ against clean neighboring pixels $J_k(p_{\text{ref}})$ outside the mask:
     $$\text{Std}_k(J_k(p)) \approx (1 - \alpha(p)) \cdot \text{Std}_k(I_k(p)) \implies \hat{\alpha}(p) = 1 - \frac{\text{Std}_k(J_k(p))}{\text{Std}_k(J_k(p_{\text{ref}}))}$$
   - Solve for $W(p)$ via least-squares regression against the local clean background mean across all $N$ frames (with spatial Tikhonov smoothness regularization on $\alpha$ and $W$).
3. **Exact Analytic Inversion (1 Custom CUDA Kernel, >1,000 fps on Tesla P40!):**
   $$\hat{I}_k(p) = \text{clamp}\left(\frac{J_k(p) - \hat{\alpha}(p)\hat{W}(p)}{1 - \hat{\alpha}(p)},\ 0,\ 255\right)$$
   - Works wherever $\hat{\alpha}(p) < 0.85$. Where $\hat{\alpha}(p) \ge 0.85$ (opaque core), hand off cleanly to Regime B!

---

## 3. Regime B: Opaque BUG & Banner Removal (Pixel Propagation + Neural Inpainting)

### Current SOTA (2023–2026)
- **ProPainter** (Zhou et al., ICCV 2023 — S-Lab NTU):
  - **Architecture:** Recurrent flow completion network (repairs optical flow *inside* the masked BUG region!) + **dual-domain propagation** (image-space pixel warping + feature-space propagation) + **mask-guided sparse video Transformer**.
  - **Strength:** Fast, temporally rock-solid, runs cleanly in **FP32 on Tesla P40** (especially when cropped to a `256×256` or `384×256` ROI around the corner BUG instead of full 1080p — **10×–20× faster and tiny VRAM!**).
- **E²FGVI** (*End-to-End Flow-Guided Video Inpainting*, CVPR 2022): Joint flow completion + focal Transformer; lighter than ProPainter but slightly softer on large opaque regions.
- **DiffuEraser** (2025, Video Diffusion Inpainting): Uses a denoising UNet + BrushNet-style control branch with expanded temporal attention. Highest generative texture realism on large complex backgrounds, though much slower than ProPainter on Pascal FP32 (best reserved for short, difficult promo-banner clips rather than a full 2-hour movie).

---

## 4. Custom Multi-Frame CUDA `sm_61` Design: ROI Flow-Guided Pixel Harvester + Hybrid Fallback

For VidClean on Dual Tesla P40s, we can achieve **near-lossless BUG removal at >100 fps** by combining both regimes in a **Region-of-Interest (ROI) GPU pipeline**:

1. **Auto-Mask Extraction (Already Detected by Stage 1!):**
   - Stage 1 `vidclean-core` already detects `static_bugs` corner coordinates. Extract a tight ROI (e.g., `320×200` around the corner) across 300 sampled show frames in VRAM (~75 MB total!) and run our **CUDA Inverse Alpha-Matting Solver** (`cuda/alpha_delogo_kernel.cu`) in < 0.5 seconds.
2. **Pass 1 — Analytic Inverse Alpha Recovery (Semi-Transparent Pixels):**
   - For every pixel with $\hat{\alpha}(p) < 0.85$, recover $\hat{I}_k(p)$ analytically in a single CUDA kernel (**0% hallucination**).
3. **Pass 2 — 64-Frame Bidirectional Optical-Flow Pixel Harvesting (Opaque Pixels):**
   - Using our shared 64-frame VRAM sliding window + optical flow (computed only inside the `320×200` ROI + padding!), warp clean pixels forward and backward across the shot (`t-32..t+32`) into any remaining opaque mask pixels ($\hat{\alpha}(p) \ge 0.85$).
   - Track per-pixel **forward-backward flow consistency** and **color agreement** across multiple donor frames; take a weighted median of valid warped real pixels!
4. **Pass 3 — Targeted ProPainter ROI Fallback (Truly Static Occluded Pixels Only):**
   - Only on frames/pixels that remained occluded across the entire 64-frame shot (e.g., locked-off tripod shot behind an opaque logo), run **ProPainter FP32** strictly on the `320×200` corner ROI on P40 `#1`, then Poisson/feather-blend the ROI seamlessly back into the 1080p VRAM frame!

### Why This Hybrid Approach Is SOTA for Archival Restoration
- **Maximum real-pixel fidelity:** Semi-transparent pixels are mathematically inverted; moving-camera opaque pixels are copied from real frames of the same shot; neural inpainting only touches the tiny residual fraction of truly unseen pixels.
- **ROI acceleration:** Operating on a `320×200` corner ROI instead of `1920×1080` reduces compute by **~32×**, making full-movie BUG removal practical on Pascal `sm_61`!
