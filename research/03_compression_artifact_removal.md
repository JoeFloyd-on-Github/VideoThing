# 03 — Multi-Frame Compression Artifact Removal (Deblocking, Deringing & Debanding)

## 1. The Physics of Broadcast Double-Compression Artifacts

Over-the-air ATSC (MPEG-2 1080i) and cable/DVR H.264 re-encodes introduce four distinct compression degradations:
1. **8×8 / 16×16 DCT Block-Boundary Discontinuities:** Quantization of DCT coefficients creates visible grid steps at macroblock boundaries.
2. **Mosquito Noise (High-Frequency Ringing):** Gibbs oscillations around sharp edges (text, subtitles, hair, silhouettes) caused by truncated high-frequency DCT terms.
3. **P/B-Frame Quality Fluctuation ("GOP Breathing"):** I-frames (keyframes) receive 3×–6× more bits than trailing P/B-frames, causing texture detail to visibly pulse and degrade between keyframes.
4. **8-bit Banding & Chroma Smearing:** Flat gradients (skies, dark rooms, studio walls) collapse into stair-stepped contour bands.

Single-frame spatial deblockers (`deblock`, `hqdn3d`, `nlmeans`) blur fine detail because they cannot distinguish true texture from quantization noise. **Multi-frame temporal fusion** solves this by aggregating independent quantization errors across aligned neighboring frames and anchoring on high-bitrate I-frames.

---

## 2. State of the Art (Academic Research & Open Source, 2019–2026)

### A. Keyframe-Anchored & Deformable Multi-Frame Networks
- **MFQE 1.0 / MFQE 2.0** (*Multi-Frame Quality Enhancement for Compressed Video*, Guan et al., IEEE TPAMI):
  - **Core Breakthrough:** Detects **Peak Quality Frames (PQFs)** (typically I-frames or high-bitrate P-frames) and warps the nearest preceding and succeeding PQFs (`t_prev_pqf`, `t_next_pqf`) onto degraded intermediate frames to restore lost high-frequency detail.
  - **Direct Relevance to VidClean:** `vidclean-core` *already* indexes every IDR keyframe (`keyframe_pts`) and `pict_type` (`I`, `P`, `B`) during Stage 1!
- **STDF** (*Spatio-Temporal Deformable Fusion*, Deng et al., AAAI 2020):
  - Replaces brittle explicit pixel warping with **spatio-temporal deformable convolutions** across a 7-frame window (`[t-3..t+3]`), aligning misaligned blocks and suppressing 8×8 blocking simultaneously.
  - Very compact and fast in FP32 on Pascal `sm_61`.
- **BasicVSR++** (Chan et al., CVPR 2022):
  - Combines **second-order grid propagation** with **flow-guided deformable alignment** in a bidirectional recurrent network. Swept NTIRE Compressed Video Enhancement challenges and remains one of the strongest general-purpose restoration backbones.
- **RVRT** (*Recurrent Video Restoration Transformer*, Liang et al., NeurIPS 2022):
  - Processes temporal clips via recurrent shifted-window cross-frame attention. Exceptional fine-texture recovery, though heavier in compute/VRAM (requires tiling on 1080p in FP32).

### B. 2024–2026 SOTA Trends
- **Codec-Aware / Plug-and-Play Versatile CVE (PnP-VCVE, 2025):** Feeds actual bitstream metadata (frame QP, macroblock partition sizes, `I/P/B` type, motion vectors) directly into the restoration network so a single model adapts dynamically to light vs. heavy compression without over-smoothing clean scenes.
- **Fast-MFQE & ESTA-Net (2024–2025):** Lightweight grouped-convolution & bi-scale attention architectures achieving **25+ fps at 1080p** while approaching BasicVSR++ PSNR/SSIM.
- **Perceptual / Hybrid Debanding:** Pair multi-frame deblocking with **neo_f3kdb** (or a custom CUDA ordered-dither debanding kernel) to eliminate 8-bit gradient banding without blurring edges.

### C. Classical Non-Hallucinating SOTA: Spatiotemporal 3D Block Matching (V-BM3D / CUDA)
- **V-BM3D** (*Video Block-Matching and 3D Filtering*, Dabov et al.):
  - Groups similar `8×8` patches across both space and time (`±4..±7` frames along motion trajectories), applies a 3D DCT/Walsh-Hadamard transform, shrinks noise/ringing coefficients via Wiener filtering, and aggregates back.
  - **Archival Advantage:** Zero neural hallucination, preserves authentic film grain, and is **100% deterministic and mathematically transparent** — ideal as a custom CUDA `sm_61` kernel!

---

## 3. Custom Multi-Frame CUDA `sm_61` Kernel Design for VidClean

### Kernel 1: Keyframe-Anchored Multi-Frame Temporal Patch Fusion (`cuda/mfqe_bm3d_kernel.cu`)
Operating over a **9–15 frame FP32 sliding window** in VRAM (reusing the shared optical flow field):
1. **Per-Frame Quality Weighting (`w_q(k)`):**
   - Uses `pict_type` (`I` > `P` > `B`) and our measured `block_score` from Stage 1 to assign higher fusion weight to Peak Quality Frames (I-frames) and lower weight to heavily quantized B-frames.
2. **Flow-Guided 3D Patch Matching in Shared Memory:**
   - For each `8×8` block in frame `t`, gathers candidate `8×8` patches from frames `t-4..t+4` along the shared optical-flow trajectory (plus a small `±2 px` local refinement search in shared memory to survive flow error).
   - Computes patch distance `d_k = ||P_t - P_k||_2^2`; rejects dissimilar patches (occlusion/scene-change protection).
3. **Adaptive 8×8 Boundary-Aware Wiener Fusion:**
   - Strongly fuses matching temporal patches along `x % 8 == 0` and `y % 8 == 0` block boundaries (erasing DCT blocking) and high-gradient edge halos (erasing mosquito ringing), while preserving fine interior texture.
4. **Fused CUDA Edge-Preserving Debanding (Ordered Dither):**
   - In the final write-out pass (while pixels are still in registers!), detects low-gradient flat regions (`|∇Y| < 3.0`) and applies a 16-bit internal → 8-bit triangular-dithered debanding pass (equivalent to `neo_f3kdb` at **zero extra memory bandwidth**!).

### Optional Neural Tier (Dual P40 #1 — PyTorch FP32)
- For severely double-compressed SD/1080i captures where classical 3D patch fusion isn't enough, run **STDF** or **BasicVSR++ (FP32 tiled)** on P40 `#1` using PyTorch `2.6.0+cu124` (`sm_61`).
