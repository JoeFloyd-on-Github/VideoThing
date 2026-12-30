# VidClean GPU Processor Plugins — Research, Architecture & Regression Benchmark Report

*(Repository mirror of the full 2026-12-30 engineering report; see the interactive artifact for embedded Before/After/6×-Heatmap visuals, and `research/testbench/manifest.json` for the 23-clip regression suite.)*

## Live Tesla P40 Benchmark Matrix (Zero-MP4 Raw VRAM Evaluation)

| Plugin (Latest) | Stage | VRAM Window | Target Test Source | Throughput (P40) | Sharpness Retention | Primary Metric Before → After | SSIM / PSNR |
|---|---:|---|---|---:|---:|---|---:|
| `deinterlace@7.0.0` | 100 | 9f (`-4..+4`) | *The Christmas Blessing* @ 1430s | 155.6 fps | 103.1% | Bad Edges `22.52% → 0.02%`, Comb `0.620 → 0.215` | 0.9184 / 69.0 dB |
| `deinterlace@7.0.0` | 100 | 9f (`-4..+4`) | *Silver Bells* (TiVo) @ 305s | 127.0 fps | 100.04% | Bad Edges `0.124% → 0.052%` | 0.9995 / 96.8 dB |
| `deinterlace@7.0.0` | 100 | 9f (`-4..+4`) | *Merry Christmas Ted Cooper* @ 480s | 125.2 fps | 100.00% | 0 pixels modified (bit-exact progressive) | 1.0000 / 99.0 dB |
| `deblock@1.0.0` | 300 | 1f | *Silver Bells* (TiVo) @ 1805s | 196.3 fps | 99.89% | 8×8 Block Ratio `1.460 → 1.436` | 0.9999 / 64.8 dB |
| `color_contrast@1.0.0` | 600 | 1f + EMA | *A Boyfriend for Christmas* @ 605s | 159.9 fps | 125.31% | Auto gain `1.28×`, vib `1.09×` | 0.9720 / 22.1 dB |
| `nonlinear_color_expand@1.0.0` | 600 | 1f + EMA | *A Boyfriend for Christmas* @ 605s | 164.7 fps | 139.62% | Filmic S `1.30`, toe `1.10`, `colGam=0.81` | 0.9361 / 21.0 dB |
| `local_spatiotemporal_tone@1.0.0` | 600 | 7f (`-3..+3`) | *Silver Bells* (TiVo) @ 305s | 121.9 fps | 138.15% | 8×6 tile local tone, Block `1.258 → 1.132` | 0.9746 / 25.5 dB |
| `bug_removal@2.0.0` | 650 | 49f (`-24..+24`) | *Merry Christmas Ted Cooper* @ 480s | 65.0 fps | 91.79% | 2/3 hints active, `0` restored | 0.9894 / 31.4 dB |
| `bug_removal@2.0.0` | 650 | 49f (`-24..+24`) | *A Keller Christmas Vacation* @ 700s | 56.8 fps | 75.16% | 2/2 hints active, swapped promo 100% removed | 0.9850 / 28.7 dB |

## Key Engineering Takeaways for Next Versions
- **`deinterlace@8.0`**: Add half-pel / 4×4 optical flow refinement for thin rotating objects and explicit field-blend (PAL→NTSC) unblending.
- **`deblock@2.0`**: Auto-detect rescaled/cropped block phase `(px, py)` via 1D FFT, add UV chroma deblocking, and add temporal-gated DCT deringing.
- **`color_contrast@2.0` / `nonlinear_color_expand@2.0`**: Auto-damp aggressiveness when `(p99 - p01) > 205` and `ema_chroma_r > 24` so modern well-graded sources aren't over-pushed.
- **`local_spatiotemporal_tone@2.0`**: Gate dark-tile shadow lift by local noise variance and upgrade bilinear 8×6 tile interpolation to a fast GPU guided filter.
- **`bug_removal@3.0`**: Add a lightweight neural video-inpainting fallback strictly inside the verified `active_mask` ROI for opaque static-camera shots where 49-frame temporal propagation has no unoccluded background samples.
