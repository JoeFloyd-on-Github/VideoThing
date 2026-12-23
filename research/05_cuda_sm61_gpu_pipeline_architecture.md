# 05 — Dual Tesla P40 (`sm_61`) Zero-Copy Multi-Frame GPU Pipeline Architecture

## 1. Pascal GP102 (`sm_61`) Hardware Profile & Design Rules

Your workstation has **2× NVIDIA Tesla P40** (`24 GB GDDR5X` each = **48 GB total VRAM**, `346 GB/s` memory bandwidth per card, `3,840` CUDA cores per card, `~12 TFLOPS FP32`, `~47 TOPS INT8`):

| Capability | Tesla P40 (`sm_61`) | Kernel Design Rule |
|---|---|---|
| **FP32** | **12 TFLOPS** (full rate) | Default precision for all custom CUDA image/video kernels, optical flow, and PyTorch models. |
| **INT8 (`__dp4a`)** | **47 TOPS** (4× FP32!) | Ideal for block-matching SAD/SSD patch search, dHash/feature matching, and quantized neural layers (`Q4_K_M` in Ollama). |
| **FP16** | **0.18 TFLOPS** (1:64 crippled) | **NEVER use FP16** on GP102 — it is 64× slower than FP32. |
| **BF16** | Unsupported (`sm_80+`) | **NEVER use BF16** — use FP32 or INT8/Q4_K_M. |
| **VRAM** | **24 GB per GPU (48 GB total)** | Massive advantage! Keep 32–64 full-HD frames + optical flow + scratch buffers resident in VRAM. |
| **NVDEC / NVENC** | Hardware H.264/HEVC/MPEG-2 | Use `AV_PIX_FMT_CUDA` zero-copy interop so frames never touch host RAM during repair! |

---

## 2. True Zero-Copy `AV_PIX_FMT_CUDA` Pipeline (NVDEC → Custom CUDA → NVENC)

Today, Stage 1 copies frames from CPU to GPU via pinned host memory (`CudaBatchPipeline`), and Stage 5 uses FFmpeg's `bwdif_cuda` → `h264_nvenc`. For our custom multi-frame repair engine (`vidclean-core repair`), we can eliminate **100% of host RAM / PCIe transfers** using `libavcodec`'s native `AV_PIX_FMT_CUDA` interop:

```text
[Compressed MP4 / TS]
        │
        ▼ (bitstream packets only, ~1–5 MB/s)
┌───────────────────────────────────────────────────────────────────────┐
│                    TESLA P40 GPU VRAM (24 GB)                         │
│                                                                       │
│  1. NVDEC (h264_cuvid / mpeg2_cuvid / hevc_cuvid)                     │
│     -> Outputs AV_PIX_FMT_CUDA (NV12 CUdeviceptr directly in VRAM)    │
│                                                                       │
│  2. Sliding Temporal Ring Buffer (64 frames @ 1080p FP32 YUV = ~1.5GB)│
│     -> Circular slot index [t - 32 .. t + 31]                         │
│     -> Populated via lightweight NV12 -> FP32 planar CUDA kernel      │
│                                                                       │
│  3. Shared Optical Flow Engine (computed ONCE per frame step!)        │
│     -> Forward & Backward dense flow F_{t->t+1}, F_{t+1->t} (~32 MB)  │
│     -> Forward-backward occlusion confidence map (~8 MB)              │
│                                                                       │
│  4. Modular Multi-Frame Repair Kernels (all reading same VRAM window):│
│     ├─ [A] Motion-Compensated Decomber (5-frame window, comb-masked)  │
│     ├─ [B] Cadence & Judder Repair (30-frame window, surgical warp)   │
│     ├─ [C] Keyframe-Anchored V-BM3D / MFQE Deblock + Ordered Deband   │
│     └─ [D] Inverse Alpha-Matting + 64-Frame Flow BUG Pixel Harvester  │
│            └─ (optional residual ProPainter ROI on P40 #1)            │
│                                                                       │
│  5. FP32 -> NV12 CUDA kernel -> AV_PIX_FMT_CUDA output AVFrame        │
│        │                                                              │
│        ▼ (CUdeviceptr handoff — ZERO PCIe copy!)                      │
│  6. NVENC (h264_nvenc / hevc_nvenc, -preset p5 -rc vbr -cq 18)        │
└───────────────────────────────────────────────────────────────────────┘
        │
        ▼ (compressed H.264/HEVC bitstream packets + untouched Track 1 audio)
[Repaired Archival MP4]
```

---

## 3. VRAM Budget for a 64-Frame 1080p Multi-Frame Repair Window

| Buffer in VRAM (1920×1080) | Per-Frame Size | 64-Frame Ring Buffer |
|---|---|---|
| Raw NV12 input surfaces (`AV_PIX_FMT_CUDA`) | 3.1 MB | ~200 MB |
| Unpacked FP32 Y + U + V planar working window | 12.4 MB (Y=8.3 MB, U/V=4.1 MB) | ~795 MB |
| Shared Bidirectional Optical Flow (`float2` fwd + bwd at 1/2 or full res) | 8.3–33.2 MB | ~530 MB – 2.1 GB |
| Occlusion / Comb / BUG masks (`uint8` / `float`) | 2.1–8.3 MB | ~135–530 MB |
| V-BM3D / Patch-Matching workspace & output staging | — | ~250 MB |
| **Total Custom Multi-Frame Repair Engine** | — | **~2.0 – 3.9 GB** |

Out of **24 GB per Tesla P40**, an entire 64-frame 1080p multi-frame repair pipeline uses **< 4 GB VRAM** (~16% of one card!), leaving **20+ GB** free on P40 `#0` and **24 GB** free on P40 `#1`!

---

## 4. Dual-GPU Partitioning Strategy (48 GB Total)

| GPU | Primary Workload | Peak VRAM |
|---|---|---|
| **Tesla P40 #0 (24 GB)** | `vidclean-core` NVDEC + 64-Frame VRAM Ring Buffer + Custom Multi-Frame CUDA Kernels (Decomb, Judder, MFQE/V-BM3D Deblock, Alpha/Flow BUG Removal) + NVENC | ~3–5 GB |
| **Tesla P40 #1 (24 GB)** | Local Ollama VLM (`qwen3.5:9b`, `5.8 GB` @ `num_ctx=8192`) + Optional PyTorch FP32 Neural Specialists (**NeuFlow v2** / **ProPainter ROI** / **STDF** / **SyncNet**) | ~6–14 GB |

Or, when batch-processing **2 independent recordings**, run two full `vidclean-core` zero-copy repair pipelines in parallel — one pinned to `VIDCLEAN_CUDA_DEVICE=0` and one to `VIDCLEAN_CUDA_DEVICE=1` — doubling throughput linearly!

---

## 5. Key CUDA `sm_61` Engineering Best Practices

1. **Always tile spatial neighborhoods in `__shared__` memory:** For `8×8` patch matching, `7`-angle directional decombing, and `3×3`/`5×5` gradients, load a `(blockDim.x + 2*pad) × (blockDim.y + 2*pad)` tile once from GDDR5X into shared memory (48 KB/SM on GP102).
2. **Use warp-shuffle reductions (`__shfl_down_sync`) before shared/global atomics:** Proven in our Stage 1 rewrite (`defect_kernels.cu`) — cuts global atomic contention by 256×.
3. **Exploit `__dp4a` (4× INT8 dot-product) for patch matching:** For `8×8` block matching in V-BM3D and coarse optical flow, packing 4 `uint8`/`int8` pixels per 32-bit word gives **4× higher instruction throughput** on Pascal GP102.
4. **Fuse memory-bound passes:** Combining NV12→FP32, comb-mask evaluation, and ordered-dither debanding into producer/consumer kernels avoids writing intermediate 1080p frames back to GDDR5X.
5. **Respect FFmpeg's `AVCUDADeviceContext` stream:** Push `device_hwctx->cuda_ctx` and launch kernels on `device_hwctx->stream` (or synchronize via `cudaEventRecord`/`cudaStreamWaitEvent`) before handing `AV_PIX_FMT_CUDA` frames to `h264_nvenc`.
