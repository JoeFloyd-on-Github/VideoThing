#include "vidclean/gpu_remaster.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace vidclean {

namespace {

// Custom Pascal sm_61 FP32 NV12 Artifact-Repair Kernel:
// Runs directly on NVDEC -> NVENC GPU VRAM surfaces (zero host pixel copies!).
//   1) Motion-Adaptive Edge-Directed Decombing (ELA): detects true vertical interlacing comb teeth
//      using local vertical contrast + temporal motion vs `prev_y`. Static combed pixels blend with
//      `prev_y` (preserving full vertical resolution); moving combed pixels use 3-direction ELA
//      interpolation; clean progressive pixels pass through 100% untouched (preserving film grain!).
//   2) Adaptive 8x8 MPEG/H.264 Block-Boundary Deblocking: smooths true macroblock seam steps
//      without blurring real object edges.
__global__ void remaster_nv12_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ prev_y, int prev_stride,
    uint8_t* __restrict__ out_y, int out_stride,
    int w, int h,
    int has_prev,
    int enable_decomb,
    int enable_deblock
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float c = (float)cur_y[y * cur_stride + x];
    float val = c;

    // --- 1. Motion-Adaptive Edge-Directed Decombing (interior rows) ---
    if (enable_decomb && y >= 1 && y < h - 1 && x >= 1 && x < w - 1) {
        float t0 = (float)cur_y[(y - 1) * cur_stride + x];
        float b0 = (float)cur_y[(y + 1) * cur_stride + x];
        float v_avg = 0.5f * (t0 + b0);
        float v_diff = fabsf(t0 - b0);
        // Classic vertical comb energy: pixel sticks out sharply from both its vertical neighbors
        float comb = fabsf(c - v_avg) - 0.5f * v_diff;

        if (comb > 7.5f) {
            // Check 3-direction Edge-Directed Line Averaging (ELA) for smooth diagonal reconstruction
            float tl = (float)cur_y[(y - 1) * cur_stride + (x - 1)];
            float tr = (float)cur_y[(y - 1) * cur_stride + (x + 1)];
            float bl = (float)cur_y[(y + 1) * cur_stride + (x - 1)];
            float br = (float)cur_y[(y + 1) * cur_stride + (x + 1)];

            float d_vert = v_diff;
            float d_diag1 = fabsf(tl - br);
            float d_diag2 = fabsf(tr - bl);

            float ela = v_avg;
            if (d_diag1 + 4.0f < d_vert && d_diag1 <= d_diag2) {
                ela = 0.5f * (tl + br);
            } else if (d_diag2 + 4.0f < d_vert && d_diag2 < d_diag1) {
                ela = 0.5f * (tr + bl);
            }

            // Smooth blend weight proportional to comb strength (avoids hard binary switching artifacts)
            float alpha = fminf(1.0f, (comb - 7.5f) / 14.0f);

            if (has_prev) {
                float p = (float)prev_y[y * prev_stride + x];
                float motion = fabsf(c - p);
                if (motion < 10.0f) {
                    // Static/low-motion region: temporal stabilization preserves fine vertical detail
                    float temp_blend = 0.5f * (c + p);
                    val = c + alpha * (0.65f * temp_blend + 0.35f * ela - c);
                } else {
                    // Moving region: pure ELA spatial reconstruction eliminates comb teeth cleanly
                    val = c + alpha * (ela - c);
                }
            } else {
                val = c + alpha * (ela - c);
            }
        }
    }

    // --- 2. Adaptive 8x8 Block-Boundary Deblocking ---
    if (enable_deblock && x >= 2 && x < w - 2 && y >= 2 && y < h - 2) {
        // Horizontal 8x8 block seam (pixel sits on left/right side of x % 8 == 0)
        int mx = x & 7;
        if (mx == 0 || mx == 7) {
            int dir = (mx == 0) ? -1 : 1; // step across the 8x8 seam
            float q0 = val;
            float q1 = (float)cur_y[y * cur_stride + (x - dir)];
            float p0 = (float)cur_y[y * cur_stride + (x + dir)];
            float p1 = (float)cur_y[y * cur_stride + (x + 2 * dir)];
            float seam = fabsf(q0 - p0);
            float inner = 0.5f * (fabsf(q1 - q0) + fabsf(p1 - p0));
            // Only filter true compression block edges (moderate seam step >> smooth block interior)
            if (seam > 4.0f && seam < 22.0f && seam > inner * 2.2f + 2.5f) {
                float w_db = fminf(0.35f, (seam - inner * 2.2f) / 36.0f);
                val = val + w_db * (p0 - val);
            }
        }
        // Vertical 8x8 block seam (pixel sits on top/bottom side of y % 8 == 0)
        int my = y & 7;
        if (my == 0 || my == 7) {
            int dir = (my == 0) ? -1 : 1;
            float q0 = val;
            float q1 = (float)cur_y[(y - dir) * cur_stride + x];
            float p0 = (float)cur_y[(y + dir) * cur_stride + x];
            float p1 = (float)cur_y[(y + 2 * dir) * cur_stride + x];
            float seam = fabsf(q0 - p0);
            float inner = 0.5f * (fabsf(q1 - q0) + fabsf(p1 - p0));
            if (seam > 4.0f && seam < 22.0f && seam > inner * 2.2f + 2.5f) {
                float w_db = fminf(0.35f, (seam - inner * 2.2f) / 36.0f);
                val = val + w_db * (p0 - val);
            }
        }
    }

    int iv = (int)lrintf(val);
    out_y[y * out_stride + x] = (uint8_t)max(0, min(255, iv));
}

} // namespace

CudaNv12RepairEngine::CudaNv12RepairEngine(int device_id) : device_id_(device_id) {}

CudaNv12RepairEngine::~CudaNv12RepairEngine() {
    if (d_prev_y_) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(device_id_);
        cudaFree(d_prev_y_);
        cudaSetDevice(prev_dev);
        d_prev_y_ = nullptr;
    }
}

void CudaNv12RepairEngine::reset_temporal() {
    has_prev_ = false;
}

bool CudaNv12RepairEngine::process_nv12_vram(
    const uint8_t* src_y, int src_y_stride,
    const uint8_t* src_uv, int src_uv_stride,
    uint8_t* dst_y, int dst_y_stride,
    uint8_t* dst_uv, int dst_uv_stride,
    int width, int height,
    bool enable_decomb,
    bool enable_deblock
) {
    if (!src_y || !dst_y || width <= 0 || height <= 0) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != device_id_) cudaSetDevice(device_id_);

    size_t y_bytes = (size_t)width * (size_t)height;
    if (y_bytes > d_prev_y_cap_) {
        if (d_prev_y_) cudaFree(d_prev_y_);
        if (cudaMalloc(&d_prev_y_, y_bytes) != cudaSuccess) {
            if (prev_dev != device_id_) cudaSetDevice(prev_dev);
            return false;
        }
        d_prev_y_cap_ = y_bytes;
        has_prev_ = false;
    }

    if (!enable_decomb && !enable_deblock) {
        cudaMemcpy2DAsync(dst_y, dst_y_stride, src_y, src_y_stride, width, height, cudaMemcpyDeviceToDevice, 0);
    } else {
        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);
        remaster_nv12_y_kernel<<<grid, block, 0, 0>>>(
            src_y, src_y_stride,
            d_prev_y_, width,
            dst_y, dst_y_stride,
            width, height,
            has_prev_ ? 1 : 0,
            enable_decomb ? 1 : 0,
            enable_deblock ? 1 : 0
        );
    }

    // Copy NV12 UV chroma plane purely VRAM -> VRAM
    if (src_uv && dst_uv) {
        cudaMemcpy2DAsync(dst_uv, dst_uv_stride, src_uv, src_uv_stride, width, height / 2, cudaMemcpyDeviceToDevice, 0);
    }

    // Update temporal reference plane purely VRAM -> VRAM
    cudaMemcpy2DAsync(d_prev_y_, width, src_y, src_y_stride, width, height, cudaMemcpyDeviceToDevice, 0);
    has_prev_ = true;

    cudaStreamSynchronize(0);
    if (prev_dev != device_id_) cudaSetDevice(prev_dev);
    return true;
}

namespace {

// BT.709 limited-range NV12 (VRAM) -> resized BGR24 (VRAM) kernel for zero-subprocess Lip-Sync / VLM extraction
__global__ void nv12_to_bgr24_resize_kernel(
    const uint8_t* __restrict__ src_y, int y_stride,
    const uint8_t* __restrict__ src_uv, int uv_stride,
    int src_w, int src_h,
    uint8_t* __restrict__ dst_bgr,
    int dst_w, int dst_h
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_w || dy >= dst_h) return;

    int sx = min(src_w - 1, (int)(((float)dx + 0.5f) * ((float)src_w / (float)dst_w)));
    int sy = min(src_h - 1, (int)(((float)dy + 0.5f) * ((float)src_h / (float)dst_h)));

    float y = (float)src_y[sy * y_stride + sx];
    int uv_x = (sx & ~1);
    int uv_y = (sy >> 1);
    float u = (float)src_uv[uv_y * uv_stride + uv_x] - 128.0f;
    float v = (float)src_uv[uv_y * uv_stride + uv_x + 1] - 128.0f;

    float c = 1.164383f * (y - 16.0f);
    int r = (int)lrintf(c + 1.792741f * v);
    int g = (int)lrintf(c - 0.213249f * u - 0.532909f * v);
    int b = (int)lrintf(c + 2.112402f * u);

    int off = (dy * dst_w + dx) * 3;
    dst_bgr[off + 0] = (uint8_t)max(0, min(255, b));
    dst_bgr[off + 1] = (uint8_t)max(0, min(255, g));
    dst_bgr[off + 2] = (uint8_t)max(0, min(255, r));
}

} // namespace

bool nv12_vram_to_bgr24_resize(
    const uint8_t* d_y, int y_stride,
    const uint8_t* d_uv, int uv_stride,
    int src_w, int src_h,
    uint8_t* h_bgr_dst,
    int dst_w, int dst_h,
    int device_id
) {
    if (!d_y || !d_uv || !h_bgr_dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return false;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != device_id) cudaSetDevice(device_id);

    size_t out_bytes = (size_t)dst_w * (size_t)dst_h * 3;
    uint8_t* d_bgr = nullptr;
    if (cudaMalloc(&d_bgr, out_bytes) != cudaSuccess) {
        if (prev_dev != device_id) cudaSetDevice(prev_dev);
        return false;
    }

    dim3 block(16, 16);
    dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
    nv12_to_bgr24_resize_kernel<<<grid, block, 0, 0>>>(
        d_y, y_stride, d_uv, uv_stride, src_w, src_h, d_bgr, dst_w, dst_h
    );
    cudaError_t err = cudaMemcpy(h_bgr_dst, d_bgr, out_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_bgr);
    if (prev_dev != device_id) cudaSetDevice(prev_dev);
    return (err == cudaSuccess);
}

} // namespace vidclean
