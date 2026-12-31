#pragma once
// Logo detection shared by the logo removal plugin and the commercial scan.
// Templates are learnt by ai-workers/vidclean_ai/logo_detect.py; this is the per-frame match against them.
// Both users run exactly this code and keep their own rules for what to do with the result:
// removal repaints where a logo is, the commercial scan looks for when it is missing.

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace vidclean::logo {

constexpr const char* kLibVersion = "1.1.0";
constexpr int kLibVersionMajor = 1;
constexpr int kLibVersionMinor = 1;
constexpr int kLibVersionPatch = 0;

constexpr float kAbsent = 0.16f;       // cold match at or below this: not there
constexpr float kRamp = 0.18f;         // fully there from kAbsent + kRamp (0.34) up
constexpr float kKnownAbsent = 0.08f;  // higher sensitivity for an already-locked known static BUG (e.g. over bright white jacket)
constexpr float kKnownRamp = 0.14f;    // fully locked from 0.22 up when recently confirmed in the stream

namespace {  // internal linkage: the plugin library and the core library each get their own copy

__device__ __forceinline__ void sobel3x3(
    const uint8_t* __restrict__ y_plane, int stride, int w, int h, int x, int y,
    float& gx, float& gy
) {
    int xm = max(0, x - 1), xp = min(w - 1, x + 1);
    int ym = max(0, y - 1), yp = min(h - 1, y + 1);
    float tl = (float)y_plane[ym * stride + xm];
    float tc = (float)y_plane[ym * stride + x];
    float tr = (float)y_plane[ym * stride + xp];
    float ml = (float)y_plane[y  * stride + xm];
    float mr = (float)y_plane[y  * stride + xp];
    float bl = (float)y_plane[yp * stride + xm];
    float bc = (float)y_plane[yp * stride + x];
    float br = (float)y_plane[yp * stride + xp];
    gx = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
    gy = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);
}

// Measure per-frame signed-gradient correlation inside a hinted BUG/banner ROI
// Supports (slide_dx, slide_dy) offsets for animated/sliding banners!
__global__ void hint_presence_corr_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ hint_mask,
    const float* __restrict__ hint_gx,
    const float* __restrict__ hint_gy,
    int hx, int hy, int hw, int hh,
    int slide_dx, int slide_dy,
    int w, int h,
    float* __restrict__ acc // [0]=dot, [1]=cur_sq, [2]=ref_sq, [3]=cnt
) {
    int rx = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    if (rx >= hw || ry >= hh) return;

    int x = hx + slide_dx + rx;
    int y = hy + slide_dy + ry;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;

    int ridx = ry * hw + rx;
    if (hint_mask[ridx] < 180) return;

    float rgx = hint_gx[ridx];
    float rgy = hint_gy[ridx];
    float rsq = rgx * rgx + rgy * rgy;
    if (rsq < 25.0f) return;

    float cgx = 0.0f, cgy = 0.0f;
    sobel3x3(cur_y, cur_stride, w, h, x, y, cgx, cgy);

    atomicAdd(&acc[0], cgx * rgx + cgy * rgy);
    atomicAdd(&acc[1], cgx * cgx + cgy * cgy);
    atomicAdd(&acc[2], rsq);
    atomicAdd(&acc[3], 1.0f);
}

// One learnt template: where it sits in the frame, and its stroke mask and gradients in device memory.
struct Template {
    const uint8_t* d_mask;
    const float* d_gx;
    const float* d_gy;
    int x, y, w, h;
};

struct Location {
    float corr;  // signed-gradient correlation, about 0 for unrelated picture and near 1 for a clean match
    int dx, dy;  // offset from the template's home position
};

// Correlation of one template with one luma frame at an offset. d_acc is scratch: 4 floats of device memory.
inline float match(const uint8_t* d_y, int stride, int w, int h, const Template& t, int dx, int dy,
                   float* d_acc, cudaStream_t stream) {
    const dim3 blk(16, 16);
    const dim3 grid((t.w + 15) / 16, (t.h + 15) / 16);
    cudaMemsetAsync(d_acc, 0, 4 * sizeof(float), stream);
    hint_presence_corr_kernel<<<grid, blk, 0, stream>>>(
        d_y, stride, t.d_mask, t.d_gx, t.d_gy, t.x, t.y, t.w, t.h, dx, dy, w, h, d_acc);
    float acc[4] = {0, 0, 0, 0};
    cudaMemcpyAsync(acc, d_acc, 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const float denom = sqrtf(std::max(1e-5f, acc[1] * acc[2]));
    return (acc[3] > 20.0f) ? (acc[0] / denom) : 0.0f;
}

// Match at home; wide banners (30% of the frame or more) that do not match there are also looked for
// along their slide-in and slide-out paths.
inline Location locate(const uint8_t* d_y, int stride, int w, int h, const Template& t,
                       float* d_acc, cudaStream_t stream) {
    Location best{match(d_y, stride, w, h, t, 0, 0, d_acc, stream), 0, 0};
    if (t.w >= (int)(w * 0.30f) && best.corr < 0.38f) {
        const int cand_dy[5] = {16, 32, 56, 88, 128};
        const int cand_dx[4] = {-48, 48, -96, 96};
        for (int dy : cand_dy) {
            const float c = match(d_y, stride, w, h, t, 0, dy, d_acc, stream);
            if (c > best.corr) best = {c, 0, dy};
        }
        if (best.corr < 0.38f) {
            for (int dx : cand_dx) {
                const float c = match(d_y, stride, w, h, t, dx, 0, d_acc, stream);
                if (c > best.corr) best = {c, dx, 0};
            }
        }
    }
    return best;
}

// 0 below kAbsent, 1 from kAbsent + kRamp, smooth between (the removal plugin's blend gate).
inline float strength(float corr) {
    const float t = std::max(0.0f, std::min(1.0f, (corr - kAbsent) / kRamp));
    return t * t * (3.0f - 2.0f * t);
}

// Higher-sensitivity hysteresis gate for an already-confirmed static BUG from the stream's Known-BUG table:
// keeps lock when a matching-color background (white jacket, snow) briefly lowers single-frame contrast.
inline float strength_known(float corr, bool recently_locked) {
    if (!recently_locked) return strength(corr);
    const float t = std::max(0.0f, std::min(1.0f, (corr - kKnownAbsent) / kKnownRamp));
    return t * t * (3.0f - 2.0f * t);
}

}  // namespace
}  // namespace vidclean::logo
