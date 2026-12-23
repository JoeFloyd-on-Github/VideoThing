#include "vidclean/types.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace vidclean {

namespace {

// Tesla P40 (Pascal sm_61) FP32-optimized kernel with shared-memory block reductions
// (256x fewer global atomics than per-thread global atomicAdd).
// Computes:
//  - Luma mean, variance, and BT.709 studio-black score
//  - Combing energy (alternating vertical field-parity sawtooth)
//  - 8x8 MPEG-2 / H.264 block-boundary discontinuity
//  - Lower-third transient banner horizontal edge energy
__global__ void luma_metrics_kernel(
    const uint8_t* __restrict__ y,
    int stride,
    int width,
    int height,
    float* __restrict__ accum // [0..9]: comb_sum, comb_cnt, b_edge, b_edge_cnt, b_in, b_in_cnt, banner_sum, banner_cnt, luma_sum, luma_sq
) {
    __shared__ float s_acc[10];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 10) s_acc[tid] = 0.0f;
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    float comb = 0.0f, comb_c = 0.0f;
    float be = 0.0f, be_c = 0.0f, bi = 0.0f, bi_c = 0.0f;
    float ban = 0.0f, ban_c = 0.0f;
    float lsum = 0.0f, lsq = 0.0f;

    if (x >= 2 && x < width - 2 && row >= 2 && row < height - 2) {
        float yc = static_cast<float>(y[row * stride + x]);
        float yu = static_cast<float>(y[(row - 1) * stride + x]);
        float yd = static_cast<float>(y[(row + 1) * stride + x]);
        float yl = static_cast<float>(y[row * stride + (x - 1)]);
        float yr = static_cast<float>(y[row * stride + (x + 1)]);

        lsum = yc;
        lsq = yc * yc;

        // 1) Baked-in combing energy
        float d_up = yc - yu;
        float d_dn = yc - yd;
        float prod = d_up * d_dn;
        if (prod > 160.0f) {
            float h_grad = fabsf(yr - yl) + 4.0f;
            comb = fminf(sqrtf(prod) / h_grad, 4.0f);
        }
        comb_c = 1.0f;

        // 2) 8x8 DCT blocking artifact ratio
        float dx = fabsf(yc - yl);
        float dy = fabsf(yc - yu);
        if ((x & 7) == 0 || (row & 7) == 0) {
            be = dx + dy;
            be_c = 2.0f;
        } else {
            bi = dx + dy;
            bi_c = 2.0f;
        }

        // 3) Lower-third banner/crawl zone (bottom 18% of frame)
        if (row >= static_cast<int>(height * 0.80f) && row < static_cast<int>(height * 0.96f)) {
            ban = fabsf(yr - yl) + fabsf(yd - yu);
            ban_c = 1.0f;
        }
    }

    // Fast warp-level shuffle reduction -> shared memory -> 1 global atomic per block!
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        comb   += __shfl_down_sync(mask, comb, offset);
        comb_c += __shfl_down_sync(mask, comb_c, offset);
        be     += __shfl_down_sync(mask, be, offset);
        be_c   += __shfl_down_sync(mask, be_c, offset);
        bi     += __shfl_down_sync(mask, bi, offset);
        bi_c   += __shfl_down_sync(mask, bi_c, offset);
        ban    += __shfl_down_sync(mask, ban, offset);
        ban_c  += __shfl_down_sync(mask, ban_c, offset);
        lsum   += __shfl_down_sync(mask, lsum, offset);
        lsq    += __shfl_down_sync(mask, lsq, offset);
    }

    if ((tid & 31) == 0) {
        atomicAdd(&s_acc[0], comb);
        atomicAdd(&s_acc[1], comb_c);
        atomicAdd(&s_acc[2], be);
        atomicAdd(&s_acc[3], be_c);
        atomicAdd(&s_acc[4], bi);
        atomicAdd(&s_acc[5], bi_c);
        atomicAdd(&s_acc[6], ban);
        atomicAdd(&s_acc[7], ban_c);
        atomicAdd(&s_acc[8], lsum);
        atomicAdd(&s_acc[9], lsq);
    }
    __syncthreads();

    if (tid < 10 && s_acc[tid] != 0.0f) {
        atomicAdd(&accum[tid], s_acc[tid]);
    }
}

// Detects baked-in MPEG-2 green/magenta macroblock corruption bursts in planar YUV420P chroma
__global__ void chroma_dropout_yuv420_kernel(
    const uint8_t* __restrict__ u, int u_stride,
    const uint8_t* __restrict__ v, int v_stride,
    int cw, int ch,
    float* __restrict__ accum // [0]=extreme_chroma_cnt, [1]=chroma_block_jump, [2]=total_cnt
) {
    __shared__ float s_acc[3];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 3) s_acc[tid] = 0.0f;
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float neon = 0.0f, jump = 0.0f, tot = 0.0f;
    if (x >= 1 && x < cw - 1 && y >= 1 && y < ch - 1) {
        float uc = static_cast<float>(u[y * u_stride + x]) - 128.0f;
        float vc = static_cast<float>(v[y * v_stride + x]) - 128.0f;
        if ((uc < -42.0f && vc < -42.0f) || (uc > 42.0f && vc > 42.0f)) {
            neon = 1.0f;
        }
        if ((x & 7) == 0 || (y & 7) == 0) {
            float du = fabsf(uc - (static_cast<float>(u[y * u_stride + (x - 1)]) - 128.0f));
            float dv = fabsf(vc - (static_cast<float>(v[y * v_stride + (x - 1)]) - 128.0f));
            if (du + dv > 35.0f) jump = 1.0f;
        }
        tot = 1.0f;
    }

    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        neon += __shfl_down_sync(mask, neon, offset);
        jump += __shfl_down_sync(mask, jump, offset);
        tot  += __shfl_down_sync(mask, tot, offset);
    }
    if ((tid & 31) == 0) {
        atomicAdd(&s_acc[0], neon);
        atomicAdd(&s_acc[1], jump);
        atomicAdd(&s_acc[2], tot);
    }
    __syncthreads();
    if (tid < 3 && s_acc[tid] != 0.0f) {
        atomicAdd(&accum[tid], s_acc[tid]);
    }
}

// Direct NV12 interleaved UV chroma dropout detector (zero sws_scale for CUVID hardware decoding!)
__global__ void chroma_dropout_nv12_kernel(
    const uint8_t* __restrict__ uv, int uv_stride,
    int cw, int ch,
    float* __restrict__ accum
) {
    __shared__ float s_acc[3];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 3) s_acc[tid] = 0.0f;
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float neon = 0.0f, jump = 0.0f, tot = 0.0f;
    if (x >= 1 && x < cw - 1 && y >= 1 && y < ch - 1) {
        int off = y * uv_stride + 2 * x;
        float uc = static_cast<float>(uv[off]) - 128.0f;
        float vc = static_cast<float>(uv[off + 1]) - 128.0f;
        if ((uc < -42.0f && vc < -42.0f) || (uc > 42.0f && vc > 42.0f)) {
            neon = 1.0f;
        }
        if ((x & 7) == 0 || (y & 7) == 0) {
            float ul = static_cast<float>(uv[off - 2]) - 128.0f;
            float vl = static_cast<float>(uv[off - 1]) - 128.0f;
            if (fabsf(uc - ul) + fabsf(vc - vl) > 35.0f) jump = 1.0f;
        }
        tot = 1.0f;
    }

    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        neon += __shfl_down_sync(mask, neon, offset);
        jump += __shfl_down_sync(mask, jump, offset);
        tot  += __shfl_down_sync(mask, tot, offset);
    }
    if ((tid & 31) == 0) {
        atomicAdd(&s_acc[0], neon);
        atomicAdd(&s_acc[1], jump);
        atomicAdd(&s_acc[2], tot);
    }
    __syncthreads();
    if (tid < 3 && s_acc[tid] != 0.0f) {
        atomicAdd(&accum[tid], s_acc[tid]);
    }
}

// Persistent GPU workspace reused across all frames (eliminates per-frame cudaMalloc/cudaFree!)
struct CudaWorkspace {
    bool initialized = false;
    bool ok = false;
    cudaStream_t stream = nullptr;
    uint8_t* d_y = nullptr;
    uint8_t* d_u = nullptr;
    uint8_t* d_v = nullptr;
    float* d_luma_acc = nullptr;
    float* d_chr_acc = nullptr;
    size_t y_cap = 0;
    size_t u_cap = 0;
    size_t v_cap = 0;

    bool ensure(size_t y_bytes, size_t u_bytes, size_t v_bytes) {
        if (!initialized) {
            initialized = true;
            const char* dev_env = std::getenv("VIDCLEAN_CUDA_DEVICE");
            int dev_id = dev_env ? std::atoi(dev_env) : 0;
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
                ok = false;
                return false;
            }
            if (dev_id < 0 || dev_id >= count) dev_id = 0;
            if (cudaSetDevice(dev_id) != cudaSuccess) {
                ok = false;
                return false;
            }
            if (cudaStreamCreate(&stream) != cudaSuccess) {
                ok = false;
                return false;
            }
            if (cudaMalloc(&d_luma_acc, 10 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_chr_acc, 3 * sizeof(float)) != cudaSuccess) {
                ok = false;
                return false;
            }
            ok = true;
        }
        if (!ok) return false;

        if (y_bytes > y_cap) {
            if (d_y) cudaFree(d_y);
            if (cudaMalloc(&d_y, y_bytes) != cudaSuccess) { d_y = nullptr; y_cap = 0; return false; }
            y_cap = y_bytes;
        }
        if (u_bytes > u_cap) {
            if (d_u) cudaFree(d_u);
            if (cudaMalloc(&d_u, u_bytes) != cudaSuccess) { d_u = nullptr; u_cap = 0; return false; }
            u_cap = u_bytes;
        }
        if (v_bytes > v_cap) {
            if (d_v) cudaFree(d_v);
            if (cudaMalloc(&d_v, v_bytes) != cudaSuccess) { d_v = nullptr; v_cap = 0; return false; }
            v_cap = v_bytes;
        }
        return true;
    }

    ~CudaWorkspace() {
        if (d_y) cudaFree(d_y);
        if (d_u) cudaFree(d_u);
        if (d_v) cudaFree(d_v);
        if (d_luma_acc) cudaFree(d_luma_acc);
        if (d_chr_acc) cudaFree(d_chr_acc);
        if (stream) cudaStreamDestroy(stream);
    }
};

CudaWorkspace& get_workspace() {
    static CudaWorkspace ws;
    return ws;
}

} // namespace

bool cuda_compute_frame_metrics(
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int width, int height,
    CudaFrameMetrics& out_metrics,
    bool is_nv12
) {
    int cw = width / 2;
    int ch = height / 2;
    size_t y_bytes = static_cast<size_t>(y_stride) * height;
    size_t u_bytes = static_cast<size_t>(u_stride) * ch;
    size_t v_bytes = is_nv12 ? 0 : static_cast<size_t>(v_stride) * ch;

    auto& ws = get_workspace();
    if (!ws.ensure(y_bytes, u_bytes, v_bytes)) return false;

    cudaMemcpyAsync(ws.d_y, y_plane, y_bytes, cudaMemcpyHostToDevice, ws.stream);
    cudaMemcpyAsync(ws.d_u, u_plane, u_bytes, cudaMemcpyHostToDevice, ws.stream);
    if (!is_nv12 && v_plane) {
        cudaMemcpyAsync(ws.d_v, v_plane, v_bytes, cudaMemcpyHostToDevice, ws.stream);
    }
    cudaMemsetAsync(ws.d_luma_acc, 0, 10 * sizeof(float), ws.stream);
    cudaMemsetAsync(ws.d_chr_acc, 0, 3 * sizeof(float), ws.stream);

    dim3 block(16, 16);
    dim3 grid_y((width + 15) / 16, (height + 15) / 16);
    dim3 grid_c((cw + 15) / 16, (ch + 15) / 16);

    luma_metrics_kernel<<<grid_y, block, 0, ws.stream>>>(ws.d_y, y_stride, width, height, ws.d_luma_acc);
    if (is_nv12) {
        chroma_dropout_nv12_kernel<<<grid_c, block, 0, ws.stream>>>(ws.d_u, u_stride, cw, ch, ws.d_chr_acc);
    } else {
        chroma_dropout_yuv420_kernel<<<grid_c, block, 0, ws.stream>>>(ws.d_u, u_stride, ws.d_v, v_stride, cw, ch, ws.d_chr_acc);
    }

    float h_luma[10] = {0};
    float h_chr[3] = {0};
    cudaMemcpyAsync(h_luma, ws.d_luma_acc, sizeof(h_luma), cudaMemcpyDeviceToHost, ws.stream);
    cudaMemcpyAsync(h_chr, ws.d_chr_acc, sizeof(h_chr), cudaMemcpyDeviceToHost, ws.stream);
    if (cudaStreamSynchronize(ws.stream) != cudaSuccess) return false;

    float lcnt = std::max(1.0f, h_luma[1]);
    float mean = h_luma[8] / lcnt;
    float var = std::max(0.0f, (h_luma[9] / lcnt) - mean * mean);
    float lstd = std::sqrt(var);
    out_metrics.luma_mean = mean;
    out_metrics.luma_std = lstd;
    out_metrics.black_score = (mean <= 28.0f && lstd < 12.0f)
        ? std::clamp((28.0f - mean) / 10.0f, 0.0f, 1.0f)
        : 0.0f;

    out_metrics.comb_score = h_luma[0] / lcnt;
    float edge_mean = (h_luma[3] > 0.0f) ? (h_luma[2] / h_luma[3]) : 0.0f;
    float in_mean   = (h_luma[5] > 0.0f) ? (h_luma[4] / h_luma[5]) : 1.0f;
    out_metrics.block_score = std::max(0.0f, (edge_mean / (in_mean + 0.6f)) - 1.0f);
    out_metrics.banner_energy = (h_luma[7] > 0.0f) ? (h_luma[6] / h_luma[7]) : 0.0f;

    float c_tot = std::max(1.0f, h_chr[2]);
    float neon_r = h_chr[0] / c_tot;
    float jump_r = h_chr[1] / c_tot;
    out_metrics.chroma_anomaly = (neon_r > 0.015f && jump_r > 0.002f) ? (neon_r * 8.0f + jump_r * 25.0f) : 0.0f;
    return true;
}

} // namespace vidclean


namespace vidclean {
namespace {

// 3D-grid batched luma metrics kernel: blockIdx.z selects frame [0..batch_count-1]
__global__ void luma_metrics_batch_kernel(
    const uint8_t* __restrict__ y_batch,
    size_t y_frame_bytes,
    int width,
    int height,
    float* __restrict__ accum_batch // [batch_count * 10]
) {
    __shared__ float s_acc[10];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 10) s_acc[tid] = 0.0f;
    __syncthreads();

    int f = blockIdx.z;
    const uint8_t* y = y_batch + static_cast<size_t>(f) * y_frame_bytes;
    float* accum = accum_batch + static_cast<size_t>(f) * 10;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    float comb = 0.0f, comb_c = 0.0f;
    float be = 0.0f, be_c = 0.0f, bi = 0.0f, bi_c = 0.0f;
    float ban = 0.0f, ban_c = 0.0f;
    float lsum = 0.0f, lsq = 0.0f;

    if (x >= 2 && x < width - 2 && row >= 2 && row < height - 2) {
        float yc = static_cast<float>(y[row * width + x]);
        float yu = static_cast<float>(y[(row - 1) * width + x]);
        float yd = static_cast<float>(y[(row + 1) * width + x]);
        float yl = static_cast<float>(y[row * width + (x - 1)]);
        float yr = static_cast<float>(y[row * width + (x + 1)]);

        lsum = yc;
        lsq = yc * yc;

        float d_up = yc - yu;
        float d_dn = yc - yd;
        float prod = d_up * d_dn;
        if (prod > 160.0f) {
            float h_grad = fabsf(yr - yl) + 4.0f;
            comb = fminf(sqrtf(prod) / h_grad, 4.0f);
        }
        comb_c = 1.0f;

        float dx = fabsf(yc - yl);
        float dy = fabsf(yc - yu);
        if ((x & 7) == 0 || (row & 7) == 0) {
            be = dx + dy;
            be_c = 2.0f;
        } else {
            bi = dx + dy;
            bi_c = 2.0f;
        }

        if (row >= static_cast<int>(height * 0.80f) && row < static_cast<int>(height * 0.96f)) {
            ban = fabsf(yr - yl) + fabsf(yd - yu);
            ban_c = 1.0f;
        }
    }

    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        comb   += __shfl_down_sync(mask, comb, offset);
        comb_c += __shfl_down_sync(mask, comb_c, offset);
        be     += __shfl_down_sync(mask, be, offset);
        be_c   += __shfl_down_sync(mask, be_c, offset);
        bi     += __shfl_down_sync(mask, bi, offset);
        bi_c   += __shfl_down_sync(mask, bi_c, offset);
        ban    += __shfl_down_sync(mask, ban, offset);
        ban_c  += __shfl_down_sync(mask, ban_c, offset);
        lsum   += __shfl_down_sync(mask, lsum, offset);
        lsq    += __shfl_down_sync(mask, lsq, offset);
    }

    if ((tid & 31) == 0) {
        atomicAdd(&s_acc[0], comb);
        atomicAdd(&s_acc[1], comb_c);
        atomicAdd(&s_acc[2], be);
        atomicAdd(&s_acc[3], be_c);
        atomicAdd(&s_acc[4], bi);
        atomicAdd(&s_acc[5], bi_c);
        atomicAdd(&s_acc[6], ban);
        atomicAdd(&s_acc[7], ban_c);
        atomicAdd(&s_acc[8], lsum);
        atomicAdd(&s_acc[9], lsq);
    }
    __syncthreads();

    if (tid < 10 && s_acc[tid] != 0.0f) {
        atomicAdd(&accum[tid], s_acc[tid]);
    }
}

__global__ void chroma_dropout_batch_yuv420_kernel(
    const uint8_t* __restrict__ u_batch,
    const uint8_t* __restrict__ v_batch,
    size_t c_frame_bytes,
    int cw, int ch,
    float* __restrict__ accum_batch // [batch_count * 3]
) {
    __shared__ float s_acc[3];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 3) s_acc[tid] = 0.0f;
    __syncthreads();

    int f = blockIdx.z;
    const uint8_t* u = u_batch + static_cast<size_t>(f) * c_frame_bytes;
    const uint8_t* v = v_batch + static_cast<size_t>(f) * c_frame_bytes;
    float* accum = accum_batch + static_cast<size_t>(f) * 3;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float neon = 0.0f, jump = 0.0f, tot = 0.0f;
    if (x >= 1 && x < cw - 1 && y >= 1 && y < ch - 1) {
        float uc = static_cast<float>(u[y * cw + x]) - 128.0f;
        float vc = static_cast<float>(v[y * cw + x]) - 128.0f;
        if ((uc < -42.0f && vc < -42.0f) || (uc > 42.0f && vc > 42.0f)) neon = 1.0f;
        if ((x & 7) == 0 || (y & 7) == 0) {
            float du = fabsf(uc - (static_cast<float>(u[y * cw + (x - 1)]) - 128.0f));
            float dv = fabsf(vc - (static_cast<float>(v[y * cw + (x - 1)]) - 128.0f));
            if (du + dv > 35.0f) jump = 1.0f;
        }
        tot = 1.0f;
    }

    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        neon += __shfl_down_sync(mask, neon, offset);
        jump += __shfl_down_sync(mask, jump, offset);
        tot  += __shfl_down_sync(mask, tot, offset);
    }
    if ((tid & 31) == 0) {
        atomicAdd(&s_acc[0], neon);
        atomicAdd(&s_acc[1], jump);
        atomicAdd(&s_acc[2], tot);
    }
    __syncthreads();
    if (tid < 3 && s_acc[tid] != 0.0f) {
        atomicAdd(&accum[tid], s_acc[tid]);
    }
}

__global__ void chroma_dropout_batch_nv12_kernel(
    const uint8_t* __restrict__ uv_batch,
    size_t uv_frame_bytes,
    int cw, int ch,
    float* __restrict__ accum_batch
) {
    __shared__ float s_acc[3];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 3) s_acc[tid] = 0.0f;
    __syncthreads();

    int f = blockIdx.z;
    const uint8_t* uv = uv_batch + static_cast<size_t>(f) * uv_frame_bytes;
    float* accum = accum_batch + static_cast<size_t>(f) * 3;
    int uv_stride = cw * 2;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float neon = 0.0f, jump = 0.0f, tot = 0.0f;
    if (x >= 1 && x < cw - 1 && y >= 1 && y < ch - 1) {
        int off = y * uv_stride + 2 * x;
        float uc = static_cast<float>(uv[off]) - 128.0f;
        float vc = static_cast<float>(uv[off + 1]) - 128.0f;
        if ((uc < -42.0f && vc < -42.0f) || (uc > 42.0f && vc > 42.0f)) neon = 1.0f;
        if ((x & 7) == 0 || (y & 7) == 0) {
            float ul = static_cast<float>(uv[off - 2]) - 128.0f;
            float vl = static_cast<float>(uv[off - 1]) - 128.0f;
            if (fabsf(uc - ul) + fabsf(vc - vl) > 35.0f) jump = 1.0f;
        }
        tot = 1.0f;
    }

    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        neon += __shfl_down_sync(mask, neon, offset);
        jump += __shfl_down_sync(mask, jump, offset);
        tot  += __shfl_down_sync(mask, tot, offset);
    }
    if ((tid & 31) == 0) {
        atomicAdd(&s_acc[0], neon);
        atomicAdd(&s_acc[1], jump);
        atomicAdd(&s_acc[2], tot);
    }
    __syncthreads();
    if (tid < 3 && s_acc[tid] != 0.0f) {
        atomicAdd(&accum[tid], s_acc[tid]);
    }
}

void copy_plane_tight(uint8_t* dst, const uint8_t* src, int row_bytes, int stride, int rows) {
    if (stride == row_bytes) {
        std::memcpy(dst, src, static_cast<size_t>(row_bytes) * rows);
    } else {
        for (int r = 0; r < rows; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * row_bytes, src + static_cast<size_t>(r) * stride, row_bytes);
        }
    }
}

} // namespace

struct CudaBatchPipeline::Impl {
    static constexpr int NUM_SLOTS = 2;
    int batch_size = 64;
    bool initialized = false;
    bool ok = false;
    int width = 0;
    int height = 0;
    bool is_nv12 = false;
    size_t y_frame_bytes = 0;
    size_t u_frame_bytes = 0;
    size_t v_frame_bytes = 0;

    struct Slot {
        cudaStream_t stream = nullptr;
        uint8_t* h_y = nullptr;
        uint8_t* h_u = nullptr;
        uint8_t* h_v = nullptr;
        float* h_luma_acc = nullptr;
        float* h_chr_acc = nullptr;
        uint8_t* d_y = nullptr;
        uint8_t* d_u = nullptr;
        uint8_t* d_v = nullptr;
        float* d_luma_acc = nullptr;
        float* d_chr_acc = nullptr;
        std::vector<size_t> timeline_idxs;
        bool in_flight = false;
    } slots[NUM_SLOTS];

    int cur_slot = 0;

    bool init_for_geometry(int w, int h, bool nv12) {
        if (initialized && width == w && height == h && is_nv12 == nv12) return ok;
        free_slots();
        initialized = true;
        width = w;
        height = h;
        is_nv12 = nv12;

        const char* dev_env = std::getenv("VIDCLEAN_CUDA_DEVICE");
        int dev_id = dev_env ? std::atoi(dev_env) : 0;
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) { ok = false; return false; }
        if (dev_id < 0 || dev_id >= count) dev_id = 0;
        if (cudaSetDevice(dev_id) != cudaSuccess) { ok = false; return false; }

        int cw = w / 2, ch = h / 2;
        y_frame_bytes = static_cast<size_t>(w) * h;
        u_frame_bytes = nv12 ? static_cast<size_t>(cw * 2) * ch : static_cast<size_t>(cw) * ch;
        v_frame_bytes = nv12 ? 0 : static_cast<size_t>(cw) * ch;

        size_t y_tot = y_frame_bytes * batch_size;
        size_t u_tot = u_frame_bytes * batch_size;
        size_t v_tot = v_frame_bytes * batch_size;

        for (int s = 0; s < NUM_SLOTS; ++s) {
            auto& sl = slots[s];
            if (cudaStreamCreate(&sl.stream) != cudaSuccess) { free_slots(); ok = false; return false; }
            if (cudaHostAlloc(&sl.h_y, y_tot, cudaHostAllocWriteCombined) != cudaSuccess ||
                cudaHostAlloc(&sl.h_u, u_tot, cudaHostAllocWriteCombined) != cudaSuccess ||
                (v_tot > 0 && cudaHostAlloc(&sl.h_v, v_tot, cudaHostAllocWriteCombined) != cudaSuccess) ||
                cudaHostAlloc(&sl.h_luma_acc, batch_size * 10 * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&sl.h_chr_acc, batch_size * 3 * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&sl.d_y, y_tot) != cudaSuccess ||
                cudaMalloc(&sl.d_u, u_tot) != cudaSuccess ||
                (v_tot > 0 && cudaMalloc(&sl.d_v, v_tot) != cudaSuccess) ||
                cudaMalloc(&sl.d_luma_acc, batch_size * 10 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&sl.d_chr_acc, batch_size * 3 * sizeof(float)) != cudaSuccess) {
                free_slots();
                ok = false;
                return false;
            }
            sl.timeline_idxs.reserve(batch_size);
        }
        ok = true;
        return true;
    }

    void harvest_slot(int s, std::vector<FrameTelemetry>& timeline) {
        auto& sl = slots[s];
        if (!sl.in_flight) return;
        cudaStreamSynchronize(sl.stream);
        int cnt = static_cast<int>(sl.timeline_idxs.size());
        for (int i = 0; i < cnt; ++i) {
            size_t tidx = sl.timeline_idxs[i];
            if (tidx >= timeline.size()) continue;
            auto& ft = timeline[tidx];
            const float* hl = sl.h_luma_acc + i * 10;
            const float* hc = sl.h_chr_acc + i * 3;

            float lcnt = std::max(1.0f, hl[1]);
            float mean = hl[8] / lcnt;
            float var = std::max(0.0f, (hl[9] / lcnt) - mean * mean);
            float lstd = std::sqrt(var);
            ft.luma_mean = mean;
            ft.luma_std = lstd;
            ft.black_score = (mean <= 28.0f && lstd < 12.0f)
                ? std::clamp((28.0f - mean) / 10.0f, 0.0f, 1.0f)
                : 0.0f;
            ft.comb_score = hl[0] / lcnt;
            float edge_mean = (hl[3] > 0.0f) ? (hl[2] / hl[3]) : 0.0f;
            float in_mean   = (hl[5] > 0.0f) ? (hl[4] / hl[5]) : 1.0f;
            ft.block_score = std::max(0.0f, (edge_mean / (in_mean + 0.6f)) - 1.0f);
            ft.banner_energy = (hl[7] > 0.0f) ? (hl[6] / hl[7]) : 0.0f;

            float c_tot = std::max(1.0f, hc[2]);
            float neon_r = hc[0] / c_tot;
            float jump_r = hc[1] / c_tot;
            ft.chroma_anomaly = (neon_r > 0.015f && jump_r > 0.002f) ? (neon_r * 8.0f + jump_r * 25.0f) : 0.0f;
        }
        sl.timeline_idxs.clear();
        sl.in_flight = false;
    }

    void launch_slot(int s) {
        auto& sl = slots[s];
        int cnt = static_cast<int>(sl.timeline_idxs.size());
        if (cnt <= 0) return;

        cudaMemcpyAsync(sl.d_y, sl.h_y, y_frame_bytes * cnt, cudaMemcpyHostToDevice, sl.stream);
        cudaMemcpyAsync(sl.d_u, sl.h_u, u_frame_bytes * cnt, cudaMemcpyHostToDevice, sl.stream);
        if (!is_nv12 && v_frame_bytes > 0) {
            cudaMemcpyAsync(sl.d_v, sl.h_v, v_frame_bytes * cnt, cudaMemcpyHostToDevice, sl.stream);
        }
        cudaMemsetAsync(sl.d_luma_acc, 0, cnt * 10 * sizeof(float), sl.stream);
        cudaMemsetAsync(sl.d_chr_acc, 0, cnt * 3 * sizeof(float), sl.stream);

        int cw = width / 2, ch = height / 2;
        dim3 block(16, 16);
        dim3 grid_y((width + 15) / 16, (height + 15) / 16, cnt);
        dim3 grid_c((cw + 15) / 16, (ch + 15) / 16, cnt);

        luma_metrics_batch_kernel<<<grid_y, block, 0, sl.stream>>>(
            sl.d_y, y_frame_bytes, width, height, sl.d_luma_acc
        );
        if (is_nv12) {
            chroma_dropout_batch_nv12_kernel<<<grid_c, block, 0, sl.stream>>>(
                sl.d_u, u_frame_bytes, cw, ch, sl.d_chr_acc
            );
        } else {
            chroma_dropout_batch_yuv420_kernel<<<grid_c, block, 0, sl.stream>>>(
                sl.d_u, sl.d_v, u_frame_bytes, cw, ch, sl.d_chr_acc
            );
        }

        cudaMemcpyAsync(sl.h_luma_acc, sl.d_luma_acc, cnt * 10 * sizeof(float), cudaMemcpyDeviceToHost, sl.stream);
        cudaMemcpyAsync(sl.h_chr_acc, sl.d_chr_acc, cnt * 3 * sizeof(float), cudaMemcpyDeviceToHost, sl.stream);
        sl.in_flight = true;
    }

    void free_slots() {
        for (int s = 0; s < NUM_SLOTS; ++s) {
            auto& sl = slots[s];
            if (sl.stream) { cudaStreamSynchronize(sl.stream); cudaStreamDestroy(sl.stream); sl.stream = nullptr; }
            if (sl.h_y) { cudaFreeHost(sl.h_y); sl.h_y = nullptr; }
            if (sl.h_u) { cudaFreeHost(sl.h_u); sl.h_u = nullptr; }
            if (sl.h_v) { cudaFreeHost(sl.h_v); sl.h_v = nullptr; }
            if (sl.h_luma_acc) { cudaFreeHost(sl.h_luma_acc); sl.h_luma_acc = nullptr; }
            if (sl.h_chr_acc) { cudaFreeHost(sl.h_chr_acc); sl.h_chr_acc = nullptr; }
            if (sl.d_y) { cudaFree(sl.d_y); sl.d_y = nullptr; }
            if (sl.d_u) { cudaFree(sl.d_u); sl.d_u = nullptr; }
            if (sl.d_v) { cudaFree(sl.d_v); sl.d_v = nullptr; }
            if (sl.d_luma_acc) { cudaFree(sl.d_luma_acc); sl.d_luma_acc = nullptr; }
            if (sl.d_chr_acc) { cudaFree(sl.d_chr_acc); sl.d_chr_acc = nullptr; }
            sl.timeline_idxs.clear();
            sl.in_flight = false;
        }
    }

    ~Impl() { free_slots(); }
};

CudaBatchPipeline::CudaBatchPipeline(int batch_size) : impl_(new Impl()) {
    impl_->batch_size = std::max(1, batch_size);
}

CudaBatchPipeline::~CudaBatchPipeline() {
    delete impl_;
}

bool CudaBatchPipeline::enqueue(
    size_t timeline_idx,
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int width, int height,
    bool is_nv12,
    std::vector<FrameTelemetry>& timeline
) {
    if (impl_->initialized && (impl_->width != width || impl_->height != height || impl_->is_nv12 != is_nv12)) {
        flush(timeline);
    }
    if (!impl_->init_for_geometry(width, height, is_nv12)) return false;

    auto& sl = impl_->slots[impl_->cur_slot];
    if (sl.in_flight) {
        impl_->harvest_slot(impl_->cur_slot, timeline);
    }

    int pos = static_cast<int>(sl.timeline_idxs.size());
    int cw = width / 2, ch = height / 2;
    copy_plane_tight(sl.h_y + pos * impl_->y_frame_bytes, y_plane, width, y_stride, height);
    copy_plane_tight(sl.h_u + pos * impl_->u_frame_bytes, u_plane, is_nv12 ? cw * 2 : cw, u_stride, ch);
    if (!is_nv12 && v_plane) {
        copy_plane_tight(sl.h_v + pos * impl_->v_frame_bytes, v_plane, cw, v_stride, ch);
    }
    sl.timeline_idxs.push_back(timeline_idx);

    if (static_cast<int>(sl.timeline_idxs.size()) >= impl_->batch_size) {
        impl_->launch_slot(impl_->cur_slot);
        impl_->cur_slot ^= 1;
        if (impl_->slots[impl_->cur_slot].in_flight) {
            impl_->harvest_slot(impl_->cur_slot, timeline);
        }
    }
    return true;
}

void CudaBatchPipeline::flush(std::vector<FrameTelemetry>& timeline) {
    if (!impl_->ok) return;
    // Launch any partial batch in cur_slot
    if (!impl_->slots[impl_->cur_slot].in_flight && !impl_->slots[impl_->cur_slot].timeline_idxs.empty()) {
        impl_->launch_slot(impl_->cur_slot);
    }
    // Harvest both slots
    for (int s = 0; s < Impl::NUM_SLOTS; ++s) {
        impl_->harvest_slot(s, timeline);
    }
}

} // namespace vidclean
