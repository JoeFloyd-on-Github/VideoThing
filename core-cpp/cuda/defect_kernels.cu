#include "vidclean/types.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace vidclean {

namespace {

// Tesla P40 (Pascal sm_61) FP32-optimized kernel computing:
//  - Combing energy (alternating vertical field-parity sawtooth)
//  - 8x8 MPEG-2 / H.264 block-boundary discontinuity
//  - Lower-third transient banner horizontal edge energy
__global__ void luma_metrics_kernel(
    const uint8_t* __restrict__ y,
    int stride,
    int width,
    int height,
    float* __restrict__ accum // [0]=comb_sum, [1]=comb_cnt, [2]=b_edge, [3]=b_edge_cnt, [4]=b_in, [5]=b_in_cnt, [6]=banner_sum, [7]=banner_cnt
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 2 || x >= width - 2 || row < 2 || row >= height - 2) return;

    float yc = static_cast<float>(y[row * stride + x]);
    float yu = static_cast<float>(y[(row - 1) * stride + x]);
    float yd = static_cast<float>(y[(row + 1) * stride + x]);
    float yl = static_cast<float>(y[row * stride + (x - 1)]);
    float yr = static_cast<float>(y[row * stride + (x + 1)]);

    // 1) Baked-in combing energy: alternating row sign change (y - yu) * (y - yd) > 0
    float d_up = yc - yu;
    float d_dn = yc - yd;
    float prod = d_up * d_dn;
    float comb = 0.0f;
    if (prod > 160.0f) {
        float h_grad = fabsf(yr - yl) + 4.0f;
        comb = fminf(sqrtf(prod) / h_grad, 4.0f);
    }
    atomicAdd(&accum[0], comb);
    atomicAdd(&accum[1], 1.0f);

    // 2) 8x8 DCT blocking artifact ratio (boundary vs interior gradients)
    float dx = fabsf(yc - yl);
    float dy = fabsf(yc - yu);
    if ((x & 7) == 0 || (row & 7) == 0) {
        atomicAdd(&accum[2], dx + dy);
        atomicAdd(&accum[3], 2.0f);
    } else {
        atomicAdd(&accum[4], dx + dy);
        atomicAdd(&accum[5], 2.0f);
    }

    // 3) Lower-third banner/crawl zone (bottom 18% of frame)
    if (row >= static_cast<int>(height * 0.80f) && row < static_cast<int>(height * 0.96f)) {
        float gx = fabsf(yr - yl);
        float gy = fabsf(yd - yu);
        atomicAdd(&accum[6], gx + gy);
        atomicAdd(&accum[7], 1.0f);
    }
}

// Detects baked-in MPEG-2 green/magenta macroblock corruption bursts in chroma planes
__global__ void chroma_dropout_kernel(
    const uint8_t* __restrict__ u, int u_stride,
    const uint8_t* __restrict__ v, int v_stride,
    int cw, int ch,
    float* __restrict__ accum // [0]=extreme_chroma_cnt, [1]=chroma_block_jump, [2]=total_cnt
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || x >= cw - 1 || y < 1 || y >= ch - 1) return;

    float uc = static_cast<float>(u[y * u_stride + x]) - 128.0f;
    float vc = static_cast<float>(v[y * v_stride + x]) - 128.0f;

    // Classic MPEG-2 dropout signature: neon green (U low, V low) or neon magenta (U high, V high)
    bool neon_glitch = ((uc < -42.0f && vc < -42.0f) || (uc > 42.0f && vc > 42.0f));
    if (neon_glitch) {
        atomicAdd(&accum[0], 1.0f);
    }
    if ((x & 7) == 0 || (y & 7) == 0) {
        float du = fabsf(uc - (static_cast<float>(u[y * u_stride + (x - 1)]) - 128.0f));
        float dv = fabsf(vc - (static_cast<float>(v[y * v_stride + (x - 1)]) - 128.0f));
        if (du + dv > 35.0f) {
            atomicAdd(&accum[1], 1.0f);
        }
    }
    atomicAdd(&accum[2], 1.0f);
}

} // namespace

bool cuda_compute_frame_metrics(
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int width, int height,
    CudaFrameMetrics& out_metrics
) {
    int cw = width / 2;
    int ch = height / 2;
    size_t y_bytes = static_cast<size_t>(y_stride) * height;
    size_t c_bytes = static_cast<size_t>(u_stride) * ch;

    uint8_t *d_y = nullptr, *d_u = nullptr, *d_v = nullptr;
    float *d_luma_acc = nullptr, *d_chr_acc = nullptr;

    if (cudaMalloc(&d_y, y_bytes) != cudaSuccess) return false;
    cudaMalloc(&d_u, c_bytes);
    cudaMalloc(&d_v, c_bytes);
    cudaMalloc(&d_luma_acc, 8 * sizeof(float));
    cudaMalloc(&d_chr_acc, 3 * sizeof(float));

    cudaMemcpy(d_y, y_plane, y_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, u_plane, c_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v_plane, c_bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_luma_acc, 0, 8 * sizeof(float));
    cudaMemset(d_chr_acc, 0, 3 * sizeof(float));

    dim3 block(16, 16);
    dim3 grid_y((width + 15) / 16, (height + 15) / 16);
    dim3 grid_c((cw + 15) / 16, (ch + 15) / 16);

    luma_metrics_kernel<<<grid_y, block>>>(d_y, y_stride, width, height, d_luma_acc);
    chroma_dropout_kernel<<<grid_c, block>>>(d_u, u_stride, d_v, v_stride, cw, ch, d_chr_acc);
    cudaDeviceSynchronize();

    float h_luma[8] = {0};
    float h_chr[3] = {0};
    cudaMemcpy(h_luma, d_luma_acc, sizeof(h_luma), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_chr, d_chr_acc, sizeof(h_chr), cudaMemcpyDeviceToHost);

    cudaFree(d_y);
    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_luma_acc);
    cudaFree(d_chr_acc);

    out_metrics.comb_score = (h_luma[1] > 0.0f) ? (h_luma[0] / h_luma[1]) : 0.0f;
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
