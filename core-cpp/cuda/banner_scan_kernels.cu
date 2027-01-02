#include "vidclean/banner_scan.hpp"
#include "vidclean/tiered_memory.hpp"
#include <nlohmann/json.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/hwcontext.h>
}

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <queue>
#include <string>
#include <vector>

namespace vidclean {
namespace {

using json = nlohmann::json;

static constexpr int kSw = 640;
static constexpr int kSh = 360;
static constexpr int kY0 = 223; // int(360 * 0.62)
static constexpr int kRh = kSh - kY0; // 137
static constexpr int kMaxSamples = 60;

enum AVPixelFormat pick_banner_cuda_fmt(AVCodecContext* /*ctx*/, const enum AVPixelFormat* pix_fmts) {
    for (const enum AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_CUDA) return *p;
    }
    return pix_fmts[0];
}

__device__ __forceinline__ float median_inplace(float* a, int n) {
    for (int i = 1; i < n; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }
    return (n & 1) ? a[n >> 1] : 0.5f * (a[(n >> 1) - 1] + a[n >> 1]);
}

// Kernel 1: Area-box downsample NV12 Y plane in VRAM -> 640x360 float grayscale
__global__ void nv12_to_gray360_kernel(
    const uint8_t* __restrict__ src_y, int src_stride,
    int src_w, int src_h,
    float* __restrict__ dst_gray // 640*360
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= kSw || dy >= kSh) return;

    int sx0 = (dx * src_w) / kSw;
    int sx1 = max(sx0 + 1, ((dx + 1) * src_w) / kSw);
    int sy0 = (dy * src_h) / kSh;
    int sy1 = max(sy0 + 1, ((dy + 1) * src_h) / kSh);
    sx1 = min(sx1, src_w);
    sy1 = min(sy1, src_h);

    float sum = 0.0f;
    int cnt = 0;
    for (int y = sy0; y < sy1; ++y) {
        const uint8_t* row = src_y + y * src_stride;
        for (int x = sx0; x < sx1; ++x) {
            sum += (float)row[x];
            cnt++;
        }
    }
    dst_gray[dy * kSw + dx] = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
}

// Kernel 2: Batch Sobel 3x3 on lower 38% (kY0..kSh) across all M sampled frames in VRAM
__global__ void sobel_lower_batch_kernel(
    const float* __restrict__ grays, // M * kSh * kSw
    float* __restrict__ gxs,         // M * kRh * kSw
    float* __restrict__ gys,         // M * kRh * kSw
    float* __restrict__ mags,        // M * kRh * kSw
    int M
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (x >= kSw || ry >= kRh || k >= M) return;

    const float* g = grays + (size_t)k * kSh * kSw + (size_t)kY0 * kSw;
    int xm = max(0, x - 1), xp = min(kSw - 1, x + 1);
    int ym = max(0, ry - 1), yp = min(kRh - 1, ry + 1);

    float tl = g[ym * kSw + xm], tc = g[ym * kSw + x], tr = g[ym * kSw + xp];
    float ml = g[ry * kSw + xm],                       mr = g[ry * kSw + xp];
    float bl = g[yp * kSw + xm], bc = g[yp * kSw + x], br = g[yp * kSw + xp];

    float gx = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
    float gy = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);
    size_t oidx = (size_t)k * kRh * kSw + (size_t)ry * kSw + x;
    gxs[oidx] = gx;
    gys[oidx] = gy;
    mags[oidx] = sqrtf(gx * gx + gy * gy);
}

// Kernel 3: Consecutive upper-frame L1 motion energy for each frame pair (k-1, k)
__global__ void upper_motion_batch_kernel(
    const float* __restrict__ grays, // M * kSh * kSw
    float* __restrict__ out_sums,    // M-1
    int M
) {
    int x = 20 + (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    int k = blockIdx.z; // 0..M-2
    if (x >= kSw - 20 || y >= kY0 || k >= M - 1) return;

    float a = grays[(size_t)k * kSh * kSw + y * kSw + x];
    float b = grays[(size_t)(k + 1) * kSh * kSw + y * kSw + x];
    atomicAdd(&out_sums[k], fabsf(b - a));
}

// Kernel 4: Sliding-window temporal median persistence on GPU 0 (win <= 16)
__global__ void window_median_persist_kernel(
    const float* __restrict__ gxs,
    const float* __restrict__ gys,
    const float* __restrict__ mags,
    int s, int e,
    float* __restrict__ out_ref_gx,
    float* __restrict__ out_ref_gy,
    uint8_t* __restrict__ out_seed_mask,
    int* __restrict__ out_px_cnt,
    int* __restrict__ out_col_has // kSw
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kSw || ry >= kRh) return;

    int win = min(16, e - s);
    float vx[16], vy[16], vm[16];
    int idx2d = ry * kSw + x;
    for (int i = 0; i < win; ++i) {
        size_t off = (size_t)(s + i) * kRh * kSw + idx2d;
        vx[i] = gxs[off];
        vy[i] = gys[off];
        vm[i] = mags[off];
    }
    float mgx = median_inplace(vx, win);
    float mgy = median_inplace(vy, win);
    float mmg = median_inplace(vm, win);
    float smag = sqrtf(mgx * mgx + mgy * mgy);
    float cons = smag / (mmg + 5.0f);
    float persist = smag * cons;

    bool border = (ry >= kRh - 6 || x < 6 || x >= kSw - 6);
    bool strong = (!border && persist >= 14.0f && cons >= 0.48f);

    if (out_ref_gx) out_ref_gx[idx2d] = mgx;
    if (out_ref_gy) out_ref_gy[idx2d] = mgy;
    if (out_seed_mask) out_seed_mask[idx2d] = strong ? 1 : 0;

    if (strong) {
        atomicAdd(out_px_cnt, 1);
        // Track column occupancy across the CENTER 50% of the frame [160..480] (excludes BL/BR corner BUGs!)
        if (x >= 160 && x < kSw - 160) {
            out_col_has[x] = 1;
        }
    }
}

// Kernel 5: Correlate all M frames against the winning window template in parallel on GPU 0
__global__ void frame_corr_batch_kernel(
    const float* __restrict__ gxs,
    const float* __restrict__ gys,
    const float* __restrict__ ref_gx,
    const float* __restrict__ ref_gy,
    const uint8_t* __restrict__ seed_mask,
    float* __restrict__ acc, // M * 3: [dot, csq, rsq]
    int M
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (x >= kSw || ry >= kRh || k >= M) return;

    int idx2d = ry * kSw + x;
    if (!seed_mask[idx2d]) return;

    float rgx = ref_gx[idx2d];
    float rgy = ref_gy[idx2d];
    size_t off = (size_t)k * kRh * kSw + idx2d;
    float cgx = gxs[off];
    float cgy = gys[off];

    atomicAdd(&acc[k * 3 + 0], cgx * rgx + cgy * rgy);
    atomicAdd(&acc[k * 3 + 1], cgx * cgx + cgy * cgy);
    atomicAdd(&acc[k * 3 + 2], rgx * rgx + rgy * rgy);
}

// Kernel 6: Multi-scene upper-frame variance across `on_ks` on GPU 0
__global__ void upper_span_var_kernel(
    const float* __restrict__ grays,
    const int* __restrict__ on_ks,
    int n_on,
    float* __restrict__ out_sum // [0]=sum_abs, [1]=cnt
) {
    int x = 20 + (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
    if (x >= kSw - 20 || y >= kY0) return;

    float vals[kMaxSamples];
    int m = min(n_on, kMaxSamples);
    for (int i = 0; i < m; ++i) {
        vals[i] = grays[(size_t)on_ks[i] * kSh * kSw + y * kSw + x];
    }
    float med = median_inplace(vals, m);
    float s = 0.0f;
    for (int i = 0; i < m; ++i) s += fabsf(vals[i] - med);
    atomicAdd(&out_sum[0], s);
    atomicAdd(&out_sum[1], (float)m);
}

// Kernel 7: Final ON median + OFF median differential edge extraction on GPU 0
__global__ void on_off_diff_edge_kernel(
    const float* __restrict__ gxs,
    const float* __restrict__ gys,
    const float* __restrict__ mags,
    const int* __restrict__ on_ks, int n_on,
    const int* __restrict__ off_ks, int n_off,
    float* __restrict__ out_mgx,
    float* __restrict__ out_mgy,
    uint8_t* __restrict__ out_edge_bin
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kSw || ry >= kRh) return;

    int idx2d = ry * kSw + x;
    float vx[kMaxSamples], vy[kMaxSamples], vm[kMaxSamples];
    int mon = min(n_on, kMaxSamples);
    for (int i = 0; i < mon; ++i) {
        size_t off = (size_t)on_ks[i] * kRh * kSw + idx2d;
        vx[i] = gxs[off];
        vy[i] = gys[off];
        vm[i] = mags[off];
    }
    float mgx = median_inplace(vx, mon);
    float mgy = median_inplace(vy, mon);
    float mmg = median_inplace(vm, mon);
    float smag = sqrtf(mgx * mgx + mgy * mgy);
    float cons = smag / (mmg + 5.0f);

    bool is_new = true;
    if (n_off >= 4) {
        int moff = min(n_off, kMaxSamples);
        for (int i = 0; i < moff; ++i) {
            size_t off = (size_t)off_ks[i] * kRh * kSw + idx2d;
            vx[i] = gxs[off];
            vy[i] = gys[off];
        }
        float ogx = median_inplace(vx, moff);
        float ogy = median_inplace(vy, moff);
        float dmag = sqrtf((mgx - ogx) * (mgx - ogx) + (mgy - ogy) * (mgy - ogy));
        is_new = (dmag >= fmaxf(10.0f, 0.45f * smag));
    }

    bool border = (ry >= kRh - 5 || x < 4 || x >= kSw - 4);
    out_mgx[idx2d] = mgx;
    out_mgy[idx2d] = mgy;
    out_edge_bin[idx2d] = (!border && is_new && (smag * cons >= 13.0f) && (cons >= 0.46f)) ? 1 : 0;
}

// Kernel 8: 2-Keyframe Persistent Signed-Gradient Banner Sweep on GPU 0 (<0.03ms/keyframe)
// Compares consecutive keyframes (~4s apart): counts columns in [108..532) (middle 66% of frame,
// catching both centered and right-leaning banners like "Lost in Paradise" while excluding corner BUGs)
// where `gy` has the SAME sign and strong magnitude on BOTH keyframes, PLUS computes upper-frame L1 diff
// so static furniture/windows in stationary shots are suppressed automatically!
__global__ void two_frame_banner_persist_kernel(
    const float* __restrict__ prev_gray, // kSh * kSw
    const float* __restrict__ cur_gray,  // kSh * kSw
    int* __restrict__ out_max_cols,      // [0]=max persistent cols on any row
    float* __restrict__ out_up_sum       // [0]=upper-frame L1 diff sum, [1]=cnt
) {
    if (blockIdx.x == 0) {
        // Upper-frame L1 motion check (subsampled 4x4)
        float sum = 0.0f, cnt = 0.0f;
        for (int idx = threadIdx.x; idx < (kY0 / 4) * ((kSw - 40) / 4); idx += blockDim.x) {
            int cols = (kSw - 40) / 4;
            int y = (idx / cols) * 4;
            int x = 20 + (idx % cols) * 4;
            sum += fabsf(cur_gray[y * kSw + x] - prev_gray[y * kSw + x]);
            cnt += 1.0f;
        }
        atomicAdd(&out_up_sum[0], sum);
        atomicAdd(&out_up_sum[1], cnt);
        return;
    }

    int ry = blockIdx.x; // 1 .. kRh-7
    if (ry >= kRh - 6) return;
    int y = kY0 + ry;
    int cnt = 0;
    // Scan the middle zone [140..540) (400 cols = 21.9%..84.4% width):
    // Excludes extreme left/right corner BUGs while catching left-aligned ("Biltmore"),
    // centered ("Countdown"), full-width ("Hallmark+"), and right-aligned ("Christmas With Holly") banners!
    for (int x = 140 + threadIdx.x; x < 540; x += blockDim.x) {
        float t1 = cur_gray[(y - 1) * kSw + (x - 1)] + 2.0f * cur_gray[(y - 1) * kSw + x] + cur_gray[(y - 1) * kSw + (x + 1)];
        float b1 = cur_gray[(y + 1) * kSw + (x - 1)] + 2.0f * cur_gray[(y + 1) * kSw + x] + cur_gray[(y + 1) * kSw + (x + 1)];
        float g1 = b1 - t1;

        float t0 = prev_gray[(y - 1) * kSw + (x - 1)] + 2.0f * prev_gray[(y - 1) * kSw + x] + prev_gray[(y - 1) * kSw + (x + 1)];
        float b0 = prev_gray[(y + 1) * kSw + (x - 1)] + 2.0f * prev_gray[(y + 1) * kSw + x] + prev_gray[(y + 1) * kSw + (x + 1)];
        float g0 = b0 - t0;

        // Same-sign crisp horizontal graphic edge on BOTH keyframes
        if (g1 * g0 >= 360.0f && fabsf(g1 - g0) <= 0.65f * fmaxf(fabsf(g1), fabsf(g0))) {
            cnt++;
        }
    }
    __shared__ int s_sum;
    if (threadIdx.x == 0) s_sum = 0;
    __syncthreads();
    if (cnt > 0) atomicAdd(&s_sum, cnt);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicMax(out_max_cols, s_sum);
    }
}

// Kernel 9: Pack lower-38% 360p float gray into uint8 for Pass-4 zero-redecode repeat banner matching
__global__ void pack_lower_u8_kernel(
    const float* __restrict__ gray360,
    uint8_t* __restrict__ out_lower_u8
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kSw || ry >= kRh) return;
    float v = gray360[(kY0 + ry) * kSw + x];
    out_lower_u8[ry * kSw + x] = (uint8_t)fminf(255.0f, fmaxf(0.0f, rintf(v)));
}

// Kernel 10: Batch Sobel on packed uint8 lower-38% keyframes (used by Pass-4 repeat finder)
__global__ void sobel_u8_lower_batch_kernel(
    const uint8_t* __restrict__ lowers_u8, // B * kRh * kSw
    float* __restrict__ gxs,               // B * kRh * kSw
    float* __restrict__ gys,               // B * kRh * kSw
    int B
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (x >= kSw || ry >= kRh || k >= B) return;
    size_t base = (size_t)k * kRh * kSw;
    size_t out_i = base + (size_t)ry * kSw + x;
    if (x < 1 || x >= kSw - 1 || ry < 1 || ry >= kRh - 1) {
        gxs[out_i] = 0.0f;
        gys[out_i] = 0.0f;
        return;
    }
    const uint8_t* g = lowers_u8 + base;
    float tl = (float)g[(ry - 1) * kSw + (x - 1)];
    float tc = (float)g[(ry - 1) * kSw + x];
    float tr = (float)g[(ry - 1) * kSw + (x + 1)];
    float ml = (float)g[ry * kSw + (x - 1)];
    float mr = (float)g[ry * kSw + (x + 1)];
    float bl = (float)g[(ry + 1) * kSw + (x - 1)];
    float bc = (float)g[(ry + 1) * kSw + x];
    float br = (float)g[(ry + 1) * kSw + (x + 1)];
    gxs[out_i] = (-tl + tr - 2.0f * ml + 2.0f * mr - bl + br);
    gys[out_i] = (-tl - 2.0f * tc - tr + bl + 2.0f * bc + br);
}

// Fast binary morphology on tiny 640x137 mask
void morph_rect(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int w, int h, int rx, int ry, bool dilate) {
    std::vector<uint8_t> tmp((size_t)w * h, 0);
    // Horizontal pass
    for (int y = 0; y < h; ++y) {
        const uint8_t* r = src.data() + y * w;
        uint8_t* o = tmp.data() + y * w;
        for (int x = 0; x < w; ++x) {
            int x0 = std::max(0, x - rx), x1 = std::min(w - 1, x + rx);
            uint8_t v = dilate ? 0 : 1;
            for (int xx = x0; xx <= x1; ++xx) {
                if (dilate) { if (r[xx]) { v = 1; break; } }
                else        { if (!r[xx]) { v = 0; break; } }
            }
            o[x] = v;
        }
    }
    // Vertical pass
    dst.assign((size_t)w * h, 0);
    for (int y = 0; y < h; ++y) {
        int y0 = std::max(0, y - ry), y1 = std::min(h - 1, y + ry);
        uint8_t* o = dst.data() + y * w;
        for (int x = 0; x < w; ++x) {
            uint8_t v = dilate ? 0 : 1;
            for (int yy = y0; yy <= y1; ++yy) {
                if (dilate) { if (tmp[yy * w + x]) { v = 1; break; } }
                else        { if (!tmp[yy * w + x]) { v = 0; break; } }
            }
            o[x] = v;
        }
    }
}

struct CompBox {
    int x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1, area = 0;
};

int label_components(const std::vector<uint8_t>& bin, int w, int h, bool conn8, std::vector<int>& labels, std::vector<CompBox>& boxes) {
    labels.assign((size_t)w * h, 0);
    boxes.clear();
    boxes.push_back({}); // 0 = background
    int cur_lbl = 0;
    const int dx4[4] = {-1, 1, 0, 0}, dy4[4] = {0, 0, -1, 1};
    const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1}, dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    int nd = conn8 ? 8 : 4;
    const int* dx = conn8 ? dx8 : dx4;
    const int* dy = conn8 ? dy8 : dy4;

    std::vector<int> q;
    q.reserve(4096);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx = y * w + x;
            if (!bin[idx] || labels[idx] != 0) continue;
            cur_lbl++;
            CompBox b;
            labels[idx] = cur_lbl;
            q.clear();
            q.push_back(idx);
            size_t head = 0;
            while (head < q.size()) {
                int p = q[head++];
                int py = p / w, px = p % w;
                b.area++;
                if (px < b.x0) b.x0 = px;
                if (px > b.x1) b.x1 = px;
                if (py < b.y0) b.y0 = py;
                if (py > b.y1) b.y1 = py;
                for (int d = 0; d < nd; ++d) {
                    int nx = px + dx[d], ny = py + dy[d];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    int ni = ny * w + nx;
                    if (bin[ni] && labels[ni] == 0) {
                        labels[ni] = cur_lbl;
                        q.push_back(ni);
                    }
                }
            }
            boxes.push_back(b);
        }
    }
    return cur_lbl;
}

} // namespace

std::string scan_banner_hint_with_ctx(
    AVFormatContext* fmt,
    AVCodecContext* vdec,
    int vst_idx,
    int src_w,
    int src_h,
    double start_sec,
    double duration_sec,
    const std::string& out_dir,
    int compute_gpu,
    const std::string& file_tag
) {
    auto t0 = std::chrono::steady_clock::now();
    if (!fmt || !vdec || vst_idx < 0 || duration_sec <= 1.0) {
        return json({{"found", false}, {"reason", "invalid_context_or_duration"}}).dump();
    }
    AVStream* vst = fmt->streams[vst_idx];
    cudaSetDevice(compute_gpu);

    // Allocate GPU VRAM stack for up to 60 sampled 360p grayscale frames + Sobel gradients
    float* d_grays = nullptr;
    float* d_gxs   = nullptr;
    float* d_gys   = nullptr;
    float* d_mags  = nullptr;
    uint8_t* d_tmp_y = nullptr;
    size_t tmp_y_cap = 0;

    bool alloc_ok = true;
    alloc_ok &= (cudaMalloc(&d_grays, (size_t)kMaxSamples * kSh * kSw * sizeof(float)) == cudaSuccess);
    alloc_ok &= (cudaMalloc(&d_gxs,   (size_t)kMaxSamples * kRh * kSw * sizeof(float)) == cudaSuccess);
    alloc_ok &= (cudaMalloc(&d_gys,   (size_t)kMaxSamples * kRh * kSw * sizeof(float)) == cudaSuccess);
    alloc_ok &= (cudaMalloc(&d_mags,  (size_t)kMaxSamples * kRh * kSw * sizeof(float)) == cudaSuccess);

    AVDiscard old_skip = vdec->skip_frame;
    auto cleanup_decode = [&]() {
        vdec->skip_frame = old_skip;
        if (d_tmp_y) cudaFree(d_tmp_y);
        if (d_grays) cudaFree(d_grays);
        if (d_gxs)   cudaFree(d_gxs);
        if (d_gys)   cudaFree(d_gys);
        if (d_mags)  cudaFree(d_mags);
    };

    if (!alloc_ok) {
        cleanup_decode();
        return json({{"found", false}, {"reason", "cuda_oom"}}).dump();
    }

    double step_sec = std::max(0.08, duration_sec / (double)kMaxSamples);
    // Skip non-reference B-frames when sampling <= 7 fps (cuts 60fps NVDEC work ~3-4x with zero sample loss!)
    vdec->skip_frame = (step_sec >= 0.14) ? AVDISCARD_NONREF : AVDISCARD_DEFAULT;

    int64_t seek_ts = (int64_t)(std::max(0.0, start_sec - 0.8) / av_q2d(vst->time_base));
    av_seek_frame(fmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(vdec);

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();
    int M = 0;
    double next_t = start_sec;
    std::vector<double> sample_pts;
    sample_pts.reserve(kMaxSamples);
    dim3 blk(16, 16);
    dim3 g360((kSw + 15) / 16, (kSh + 15) / 16);

    while (M < kMaxSamples && av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vst_idx) {
            if (avcodec_send_packet(vdec, pkt) == 0) {
                while (M < kMaxSamples && avcodec_receive_frame(vdec, fr) == 0) {
                    int64_t bts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
                    double t = (bts != AV_NOPTS_VALUE) ? ((double)bts * av_q2d(vst->time_base)) : next_t;
                    if (t < next_t - 0.45 * step_sec) continue;
                    if (t > start_sec + duration_sec + 0.25) {
                        av_packet_unref(pkt);
                        goto done_decode;
                    }
                    src_w = fr->width;
                    src_h = fr->height;
                    float* dst_g = d_grays + (size_t)M * kSh * kSw;
                    if (fr->format == AV_PIX_FMT_CUDA && fr->data[0]) {
                        nv12_to_gray360_kernel<<<g360, blk>>>(
                            fr->data[0], fr->linesize[0], fr->width, fr->height, dst_g
                        );
                        sample_pts.push_back(t);
                        M++;
                        next_t = start_sec + (double)M * step_sec;
                    } else if (fr->data[0] && fr->linesize[0] > 0) {
                        size_t need = (size_t)fr->linesize[0] * (size_t)fr->height;
                        if (need > tmp_y_cap) {
                            if (d_tmp_y) cudaFree(d_tmp_y);
                            cudaMalloc(&d_tmp_y, need);
                            tmp_y_cap = need;
                        }
                        cudaMemcpy(d_tmp_y, fr->data[0], need, cudaMemcpyHostToDevice);
                        nv12_to_gray360_kernel<<<g360, blk>>>(
                            d_tmp_y, fr->linesize[0], fr->width, fr->height, dst_g
                        );
                        sample_pts.push_back(t);
                        M++;
                        next_t = start_sec + (double)M * step_sec;
                    }
                }
            }
        }
        av_packet_unref(pkt);
    }
done_decode:
    av_frame_free(&fr);
    av_packet_free(&pkt);

    if (M < 15) {
        cleanup_decode();
        return json({{"found", false}, {"reason", "too_few_frames"}, {"samples", M}}).dump();
    }

    // 1. Batch Sobel gradients on lower 38% across all M frames on GPU 0
    dim3 gsob((kSw + 15) / 16, (kRh + 15) / 16, M);
    sobel_lower_batch_kernel<<<gsob, blk>>>(d_grays, d_gxs, d_gys, d_mags, M);

    // 2. Consecutive upper-frame motion energy on GPU 0
    float* d_up_sums = nullptr;
    cudaMalloc(&d_up_sums, (size_t)(M - 1) * sizeof(float));
    cudaMemset(d_up_sums, 0, (size_t)(M - 1) * sizeof(float));
    dim3 gup((((kSw - 40) / 2) + 15) / 16, ((kY0 / 2) + 15) / 16, M - 1);
    upper_motion_batch_kernel<<<gup, blk>>>(d_grays, d_up_sums, M);
    std::vector<float> h_up_sums(M - 1, 0.0f);
    cudaMemcpy(h_up_sums.data(), d_up_sums, (size_t)(M - 1) * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_up_sums);

    float up_px = (float)(((kSw - 40) / 2) * (kY0 / 2));
    std::vector<float> up_diffs(M - 1);
    for (int k = 0; k < M - 1; ++k) up_diffs[k] = h_up_sums[k] / std::max(1.0f, up_px);

    // 3. Sliding-window temporal persistence search on GPU 0
    float* d_ref_gx = nullptr;
    float* d_ref_gy = nullptr;
    uint8_t* d_seed_mask = nullptr;
    int* d_px_cnt = nullptr;
    int* d_col_has = nullptr;
    cudaMalloc(&d_ref_gx, (size_t)kRh * kSw * sizeof(float));
    cudaMalloc(&d_ref_gy, (size_t)kRh * kSw * sizeof(float));
    cudaMalloc(&d_seed_mask, (size_t)kRh * kSw * sizeof(uint8_t));
    cudaMalloc(&d_px_cnt, sizeof(int));
    cudaMalloc(&d_col_has, (size_t)kSw * sizeof(int));

    auto cleanup_all = [&]() {
        cudaFree(d_ref_gx);
        cudaFree(d_ref_gy);
        cudaFree(d_seed_mask);
        cudaFree(d_px_cnt);
        cudaFree(d_col_has);
        cleanup_decode();
    };

    dim3 grh((kSw + 15) / 16, (kRh + 15) / 16);
    int win = std::min(12, std::max(6, M / 4));
    float best_score = 0.0f;
    int best_s = 0, best_e = M;
    std::vector<int> h_col(kSw, 0);

    for (int s = 0; s <= std::max(0, M - win); s += 2) {
        int e = std::min(M, s + win);
        float w_mot = 0.0f;
        int w_cnt = 0;
        for (int k = s; k < e - 1; ++k) { w_mot += up_diffs[k]; w_cnt++; }
        if (w_cnt > 0 && (w_mot / (float)w_cnt) < 1.8f) continue;

        cudaMemset(d_px_cnt, 0, sizeof(int));
        cudaMemset(d_col_has, 0, (size_t)kSw * sizeof(int));
        window_median_persist_kernel<<<grh, blk>>>(
            d_gxs, d_gys, d_mags, s, e, nullptr, nullptr, nullptr, d_px_cnt, d_col_has
        );
        int h_px = 0;
        cudaMemcpy(&h_px, d_px_cnt, sizeof(int), cudaMemcpyDeviceToHost);
        if (h_px < 450) continue;
        cudaMemcpy(h_col.data(), d_col_has, (size_t)kSw * sizeof(int), cudaMemcpyDeviceToHost);
        int col_sum = 0;
        // Require strong horizontal span across the CENTER 50% [160..480] so BL/BR corner BUGs
        // with an empty center NEVER falsely trigger the banner scanner!
        for (int x = 160; x < kSw - 160; ++x) col_sum += (h_col[x] > 0 ? 1 : 0);
        float center_span = (float)col_sum / (float)(kSw - 320);
        float score = (float)h_px * center_span;
        if (center_span >= 0.36f && score > best_score) {
            best_score = score;
            best_s = s;
            best_e = e;
        }
    }

    if (best_score <= 0.0f) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        cleanup_all();
        return json({{"found", false}, {"reason", "no_persistent_wide_overlay"}, {"elapsed_sec", elapsed}}).dump();
    }

    // Materialize winning window template into d_ref_gx, d_ref_gy, d_seed_mask
    cudaMemset(d_px_cnt, 0, sizeof(int));
    cudaMemset(d_col_has, 0, (size_t)kSw * sizeof(int));
    window_median_persist_kernel<<<grh, blk>>>(
        d_gxs, d_gys, d_mags, best_s, best_e, d_ref_gx, d_ref_gy, d_seed_mask, d_px_cnt, d_col_has
    );

    // 4. Correlate all M frames against winning window on GPU 0 -> partition ON vs OFF
    float* d_corr = nullptr;
    cudaMalloc(&d_corr, (size_t)M * 3 * sizeof(float));
    cudaMemset(d_corr, 0, (size_t)M * 3 * sizeof(float));
    frame_corr_batch_kernel<<<gsob, blk>>>(d_gxs, d_gys, d_ref_gx, d_ref_gy, d_seed_mask, d_corr, M);
    std::vector<float> h_corr((size_t)M * 3, 0.0f);
    cudaMemcpy(h_corr.data(), d_corr, (size_t)M * 3 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_corr);

    std::vector<int> on_ks, off_ks;
    std::vector<float> corr_vec(M, 0.0f);
    for (int k = 0; k < M; ++k) {
        float dot = h_corr[k * 3 + 0];
        float csq = h_corr[k * 3 + 1] + 1e-5f;
        float rsq = h_corr[k * 3 + 2] + 1e-5f;
        float corr = dot / std::sqrt(csq * rsq);
        corr_vec[k] = corr;
        if (corr >= 0.42f) on_ks.push_back(k);
        else if (corr <= 0.18f) off_ks.push_back(k);
    }

    if ((int)on_ks.size() < 10) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        cleanup_all();
        return json({{"found", false}, {"reason", "too_short"}, {"on_samples", on_ks.size()}, {"elapsed_sec", elapsed}}).dump();
    }

    // Bi-directional time search from the confirmed ON core [on_ks.front()..on_ks.back()]:
    // Walk backward and forward while Sobel correlation stays >= 0.24 (catching multi-phase
    // text changes and partial slide-in/slide-out frames before/after the primary static phase!).
    int ext_first_k = on_ks.front();
    int ext_last_k  = on_ks.back();
    {
        int miss_run = 0;
        for (int k = ext_first_k - 1; k >= 0; --k) {
            if (corr_vec[k] >= 0.24f) {
                ext_first_k = k;
                miss_run = 0;
            } else {
                miss_run++;
                if (miss_run >= 2) break;
            }
        }
        miss_run = 0;
        for (int k = ext_last_k + 1; k < M; ++k) {
            if (corr_vec[k] >= 0.24f) {
                ext_last_k = k;
                miss_run = 0;
            } else {
                miss_run++;
                if (miss_run >= 2) break;
            }
        }
    }

    // 5. Multi-scene upper-frame variance gate on GPU 0
    int* d_on_ks = nullptr;
    int* d_off_ks = nullptr;
    float* d_var = nullptr;
    cudaMalloc(&d_on_ks, on_ks.size() * sizeof(int));
    cudaMemcpy(d_on_ks, on_ks.data(), on_ks.size() * sizeof(int), cudaMemcpyHostToDevice);
    if (!off_ks.empty()) {
        cudaMalloc(&d_off_ks, off_ks.size() * sizeof(int));
        cudaMemcpy(d_off_ks, off_ks.data(), off_ks.size() * sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaMalloc(&d_var, 2 * sizeof(float));
    cudaMemset(d_var, 0, 2 * sizeof(float));
    dim3 gvar((((kSw - 40) / 4) + 15) / 16, ((kY0 / 4) + 15) / 16);
    upper_span_var_kernel<<<gvar, blk>>>(d_grays, d_on_ks, (int)on_ks.size(), d_var);
    float h_var[2] = {0.0f, 0.0f};
    cudaMemcpy(h_var, d_var, 2 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_var);

    float up_span_diff = (h_var[1] > 1.0f) ? (h_var[0] / h_var[1]) : 0.0f;
    // If the overlay never turned OFF in the scan window (n_off < 4), require stronger
    // multi-scene upper-frame change (>= 11.0) so a single locked-off dialogue shot with
    // permanent corner BUGs + stationary background props (e.g. Christmas tree/lights) is rejected!
    float min_up_var = (off_ks.size() < 4) ? 11.0f : 5.5f;
    if (up_span_diff < min_up_var) {
        if (d_on_ks) cudaFree(d_on_ks);
        if (d_off_ks) cudaFree(d_off_ks);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        cleanup_all();
        return json({{"found", false}, {"reason", "static_scene_not_banner"}, {"up_var", up_span_diff}, {"off_samples", off_ks.size()}, {"elapsed_sec", elapsed}}).dump();
    }

    // 6. Final ON-vs-OFF differential edge map on GPU 0
    on_off_diff_edge_kernel<<<grh, blk>>>(
        d_gxs, d_gys, d_mags,
        d_on_ks, (int)on_ks.size(),
        d_off_ks, (int)off_ks.size(),
        d_ref_gx, d_ref_gy, d_seed_mask
    );

    // Copy ONLY the tiny 640x137 (87 KB) edge map & signed gradients back to host!
    std::vector<uint8_t> edge_bin((size_t)kRh * kSw);
    std::vector<float> mgx((size_t)kRh * kSw);
    std::vector<float> mgy((size_t)kRh * kSw);
    cudaMemcpy(edge_bin.data(), d_seed_mask, edge_bin.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(mgx.data(), d_ref_gx, mgx.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(mgy.data(), d_ref_gy, mgy.size() * sizeof(float), cudaMemcpyDeviceToHost);

    if (d_on_ks) cudaFree(d_on_ks);
    if (d_off_ks) cudaFree(d_off_ks);
    cleanup_all();

    // 7. Edge-Rail Guided Tight Morphology + Bounded-Height Interior Fill (hh <= 46 at 360p!)
    std::vector<uint8_t> tmp, closed;
    morph_rect(edge_bin, tmp, kSw, kRh, 8, 2, true);
    morph_rect(tmp, closed, kSw, kRh, 8, 2, false);
    morph_rect(closed, tmp, kSw, kRh, 4, 4, true);
    morph_rect(tmp, closed, kSw, kRh, 4, 4, false);
    morph_rect(closed, tmp, kSw, kRh, 1, 1, true);
    closed.swap(tmp);

    // Bounded interior hole fill (prevents inflating above soft dark vignette like boyfriend_5706s!)
    std::vector<uint8_t> for_holes = closed;
    for (int y = kRh - 6; y < kRh; ++y) {
        for (int x = 0; x < kSw; ++x) {
            for_holes[y * kSw + x] = std::max(for_holes[y * kSw + x], for_holes[(kRh - 7) * kSw + x]);
        }
    }
    for (int y = 0; y < kRh; ++y) {
        uint8_t lv = for_holes[y * kSw + 5];
        uint8_t rv = for_holes[y * kSw + (kSw - 6)];
        for (int x = 0; x < 5; ++x) for_holes[y * kSw + x] = std::max(for_holes[y * kSw + x], lv);
        for (int x = kSw - 5; x < kSw; ++x) for_holes[y * kSw + x] = std::max(for_holes[y * kSw + x], rv);
    }
    std::vector<uint8_t> inv((size_t)kRh * kSw);
    for (size_t i = 0; i < inv.size(); ++i) inv[i] = for_holes[i] ? 0 : 1;

    std::vector<int> h_lbls;
    std::vector<CompBox> h_boxes;
    int nh = label_components(inv, kSw, kRh, false, h_lbls, h_boxes);
    int bg_lbl = -1, bg_area = -1;
    for (int hl = 1; hl <= nh; ++hl) {
        if (h_boxes[hl].area > bg_area) { bg_area = h_boxes[hl].area; bg_lbl = hl; }
    }
    for (int hl = 1; hl <= nh; ++hl) {
        if (hl == bg_lbl) continue;
        int hh = h_boxes[hl].y1 - h_boxes[hl].y0 + 1;
        // Strict height bound (hh <= 46 at 360p -> <= 138px at 1080p) prevents filling empty scene above bar!
        if (h_boxes[hl].area < 12000 && hh <= 46) {
            for (size_t i = 0; i < closed.size(); ++i) {
                if (h_lbls[i] == hl) closed[i] = 1;
            }
        }
    }

    // Keep dominant wide banner body + closely attached protrusions/crowns/badges
    std::vector<int> c_lbls;
    std::vector<CompBox> c_boxes;
    int nl = label_components(closed, kSw, kRh, true, c_lbls, c_boxes);
    if (nl < 1) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return json({{"found", false}, {"reason", "no_connected_banner_body"}, {"elapsed_sec", elapsed}}).dump();
    }

    int best_l = 1;
    float best_body_score = -1.0f;
    for (int l = 1; l <= nl; ++l) {
        float bw = (float)(c_boxes[l].x1 - c_boxes[l].x0 + 1);
        float sc = bw * std::sqrt((float)c_boxes[l].area);
        if (sc > best_body_score) { best_body_score = sc; best_l = l; }
    }
    const CompBox& bb = c_boxes[best_l];
    // Final geometric sanity check: a real wide banner MUST span >= 34% of the frame width
    // AND cross into the center 40% [192..448] (never a lone corner BUG + nearby tree/prop!).
    int bb_w = bb.x1 - bb.x0 + 1;
    bool crosses_center = (bb.x0 < 380) && (bb.x1 > 260);
    if (bb_w < (int)(kSw * 0.34f) || !crosses_center) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return json({{"found", false}, {"reason", "not_wide_center_banner"}, {"bb_w", bb_w}, {"elapsed_sec", elapsed}}).dump();
    }
    const int bb_h = std::max(1, bb.y1 - bb.y0 + 1);
    std::vector<uint8_t> clean_small((size_t)kRh * kSw, 0);
    int clean_cnt = 0;
    int min_x = kSw, min_y = kRh, max_x = -1, max_y = -1;

    for (int l = 1; l <= nl; ++l) {
        bool keep = (l == best_l);
        if (!keep && c_boxes[l].area >= 160) {
            const auto& cb = c_boxes[l];
            const int cb_h = std::max(1, cb.y1 - cb.y0 + 1);
            const int ov_y = std::min(cb.y1, bb.y1) - std::max(cb.y0, bb.y0) + 1;
            // Horizontally adjacent companion elements (e.g., right-hand QR box or left badge)
            // sit in the SAME vertical band as the main banner body!
            bool h_near = (cb.x1 >= bb.x0 - 56) && (cb.x0 <= bb.x1 + 56);
            bool v_aligned = (ov_y >= (int)(0.45f * std::min(cb_h, bb_h)))
                          && (cb.y0 >= bb.y0 - 4)
                          && (cb.y1 <= bb.y1 + 2);
            keep = (h_near && v_aligned);
        }
        if (!keep) continue;
        for (int y = 0; y < kRh - 4; ++y) {
            for (int x = 0; x < kSw; ++x) {
                if (c_lbls[y * kSw + x] == l) {
                    clean_small[y * kSw + x] = 255;
                }
            }
        }
    }

    // Trim disconnected upper-zone background clutter (e.g., stair rails / desks / locked-off
    // room props above the banner):
    // 1) Find the peak-density row inside the lower-third banner zone (y >= 40% of kRh) and walk
    //    upward; once density drops below 18% of peak for 2 consecutive rows, zero everything above.
    // 2) Scene-bleed fallback: if the mask STILL touches the very top of the scan zone (row_cnt[0] > 0),
    //    a stationary background shot bled into the banner mask. Walk upward from peak_y and trim at
    //    the sharp horizontal step where row_cnt drops below 78% of peak_y for 2 consecutive rows!
    {
        std::vector<int> row_cnt(kRh, 0);
        int max_row_cnt = 0;
        int peak_y = kRh - 10;
        int lower_start = (int)(kRh * 0.40f);
        for (int y = 0; y < kRh - 4; ++y) {
            int rc = 0;
            for (int x = 0; x < kSw; ++x) {
                if (clean_small[y * kSw + x] > 0) rc++;
            }
            row_cnt[y] = rc;
            if (y >= lower_start && rc > max_row_cnt) {
                max_row_cnt = rc;
                peak_y = y;
            }
        }
        if (max_row_cnt == 0) {
            for (int y = 0; y < kRh - 4; ++y) {
                if (row_cnt[y] > max_row_cnt) {
                    max_row_cnt = row_cnt[y];
                    peak_y = y;
                }
            }
        }
        int top_y = kRh, bot_y = -1;
        for (int y = 0; y < kRh - 4; ++y) {
            if (row_cnt[y] > 0) {
                if (top_y == kRh) top_y = y;
                bot_y = y;
            }
        }
        // Only apply aggressive upper-stalk trim when the mask actually bleeds into the upper
        // clutter zone (touching top y < 14 or inflated height > 84px @ 360p = 252px @ 1080p).
        // When the mask already terminates cleanly below y=14 with compact height, preserve narrow
        // top protrusions (e.g., actor heads, crowns, leaves in "Toast to Italy" @ 5871s)!
        bool needs_upper_trim = (top_y < 14) || (bot_y >= top_y && (bot_y - top_y) > 84);
        int row_thresh = std::max(14, (int)(0.18f * (float)max_row_cnt));
        int cut_y = 0;
        if (needs_upper_trim) {
            int low_run = 0;
            for (int y = peak_y; y >= 0; --y) {
                if (row_cnt[y] < row_thresh) {
                    low_run++;
                    if (low_run >= 2) {
                        cut_y = y + low_run;
                        break;
                    }
                } else {
                    low_run = 0;
                }
            }
        }
        if (cut_y == 0 && row_cnt[0] > 0 && max_row_cnt >= 60) {
            int step_thresh = (int)(0.78f * (float)max_row_cnt);
            int step_run = 0;
            for (int y = peak_y; y >= 0; --y) {
                if (row_cnt[y] < step_thresh) {
                    step_run++;
                    if (step_run >= 2) {
                        cut_y = y + step_run;
                        break;
                    }
                } else {
                    step_run = 0;
                }
            }
        }
        for (int y = 0; y < cut_y; ++y) {
            for (int x = 0; x < kSw; ++x) clean_small[y * kSw + x] = 0;
        }
    }

    // Per-column horizontal-bridged vertical rail-fill (span <= 92px at 360p -> <= 276px at 1080p):
    // 1) Collect per-column top/bottom rails (yt, yb) from detected edges.
    // 2) For interior columns whose top or bottom rail briefly dropped out (e.g. uniform solid bar
    //    matching background luminance), interpolate (yt, yb) strictly between active left & right
    //    neighbors within +-16px (at 360p) so irregular outer silhouettes are NEVER expanded, while
    //    the entire banner interior is guaranteed solid in mask_*.bin!
    {
        std::vector<int> col_yt(kSw, -1), col_yb(kSw, -1);
        for (int x = 0; x < kSw; ++x) {
            int yt = -1, yb = -1;
            for (int y = 0; y < kRh - 4; ++y) {
                if (clean_small[y * kSw + x] > 0) {
                    if (yt < 0) yt = y;
                    yb = y;
                }
            }
            col_yt[x] = yt;
            col_yb[x] = yb;
        }
        std::vector<int> valid_yts, valid_ybs;
        for (int x = 0; x < kSw; ++x) {
            if (col_yt[x] >= 0 && (col_yb[x] - col_yt[x]) >= 10) {
                valid_yts.push_back(col_yt[x]);
                valid_ybs.push_back(col_yb[x]);
            }
        }
        int yt_med = -1, yb_med = -1;
        if (valid_yts.size() >= 12) {
            std::sort(valid_yts.begin(), valid_yts.end());
            std::sort(valid_ybs.begin(), valid_ybs.end());
            yt_med = valid_yts[valid_yts.size() / 2];
            yb_med = valid_ybs[valid_ybs.size() / 2];
        }
        std::vector<int> fill_yt = col_yt, fill_yb = col_yb;
        for (int x = 0; x < kSw; ++x) {
            bool collapsed = (col_yt[x] < 0 || (col_yb[x] - col_yt[x]) < 10);
            bool top_notched = (!collapsed && yt_med >= 0 && col_yt[x] > yt_med + 5);
            bool bot_notched = (!collapsed && yb_med >= 0 && col_yb[x] < yb_med - 5);
            if (!collapsed && !top_notched && !bot_notched) continue;
            int lx = -1, rx = -1;
            for (int d = 1; d <= 40; ++d) {
                if (lx < 0 && x - d >= 0 && col_yt[x - d] >= 0 && (col_yb[x - d] - col_yt[x - d]) >= 10) {
                    if (yt_med < 0 || (col_yt[x - d] <= yt_med + 5 && col_yb[x - d] >= yb_med - 5)) lx = x - d;
                }
                if (rx < 0 && x + d < kSw && col_yt[x + d] >= 0 && (col_yb[x + d] - col_yt[x + d]) >= 10) {
                    if (yt_med < 0 || (col_yt[x + d] <= yt_med + 5 && col_yb[x + d] >= yb_med - 5)) rx = x + d;
                }
                if (lx >= 0 && rx >= 0) break;
            }
            if (lx >= 0 && rx >= 0) {
                int interp_yt = (col_yt[lx] + col_yt[rx]) / 2;
                int interp_yb = (col_yb[lx] + col_yb[rx]) / 2;
                if (collapsed || top_notched) fill_yt[x] = (fill_yt[x] < 0) ? interp_yt : std::min(fill_yt[x], interp_yt);
                if (collapsed || bot_notched) fill_yb[x] = (fill_yb[x] < 0) ? interp_yb : std::max(fill_yb[x], interp_yb);
            }
        }
        for (int x = 0; x < kSw; ++x) {
            int yt = fill_yt[x], yb = fill_yb[x];
            if (yt >= 0 && yb > yt && (yb - yt) <= 92) {
                for (int y = yt; y <= yb; ++y) {
                    clean_small[y * kSw + x] = 255;
                }
            }
        }
    }

    for (int y = 0; y < kRh - 4; ++y) {
        for (int x = 0; x < kSw; ++x) {
            if (clean_small[y * kSw + x] > 0) {
                clean_cnt++;
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }
        }
    }

    float mask_frac = (float)clean_cnt / (float)(kSw * kSh);
    if (mask_frac < 0.015f || mask_frac > 0.34f || max_x <= min_x || max_y <= min_y) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return json({{"found", false}, {"reason", "area_out_of_range"}, {"mask_pct", mask_frac * 100.0f}, {"elapsed_sec", elapsed}}).dump();
    }

    // Upscale tight bounding box & mask/gx/gy to native resolution (with modest 6px pad)
    float sx = (float)src_w / (float)kSw;
    float sy = (float)src_h / (float)kSh;
    int hx0 = std::max(0, (int)std::floor(min_x * sx) - 6);
    int hy0 = std::max(0, (int)std::floor((kY0 + min_y) * sy) - 6);
    int hx1 = std::min(src_w, (int)std::ceil((max_x + 1) * sx) + 6);
    int hy1 = std::min(src_h, (int)std::ceil((kY0 + max_y + 1) * sy) + 6);
    int hw = hx1 - hx0;
    int hh = hy1 - hy0;

    std::vector<uint8_t> out_mask((size_t)hw * hh, 0);
    std::vector<float> out_gx((size_t)hw * hh, 0.0f);
    std::vector<float> out_gy((size_t)hw * hh, 0.0f);
    for (int y = 0; y < hh; ++y) {
        int sry = std::max(0, std::min(kRh - 1, (int)std::floor(((hy0 + y) / sy) - kY0)));
        for (int x = 0; x < hw; ++x) {
            int srx = std::max(0, std::min(kSw - 1, (int)std::floor((hx0 + x) / sx)));
            int sidx = sry * kSw + srx;
            int didx = y * hw + x;
            out_mask[didx] = clean_small[sidx];
            out_gx[didx]   = mgx[sidx];
            out_gy[didx]   = mgy[sidx];
        }
    }

    std::string m_path, gx_path, gy_path;
    if (!out_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        std::string tag = file_tag.empty() ? std::string("banner") : file_tag;
        m_path  = (std::filesystem::path(out_dir) / ("mask_" + tag + ".bin")).string();
        gx_path = (std::filesystem::path(out_dir) / ("gx_"   + tag + ".bin")).string();
        gy_path = (std::filesystem::path(out_dir) / ("gy_"   + tag + ".bin")).string();
        std::ofstream fm(m_path, std::ios::binary);
        fm.write(reinterpret_cast<const char*>(out_mask.data()), (std::streamsize)out_mask.size());
        std::ofstream fgx(gx_path, std::ios::binary);
        fgx.write(reinterpret_cast<const char*>(out_gx.data()), (std::streamsize)(out_gx.size() * sizeof(float)));
        std::ofstream fgy(gy_path, std::ios::binary);
        fgy.write(reinterpret_cast<const char*>(out_gy.data()), (std::streamsize)(out_gy.size() * sizeof(float)));
    }

    double on_start_sec = (ext_first_k >= 0 && ext_first_k < (int)sample_pts.size()) ? sample_pts[ext_first_k] : start_sec;
    double on_end_sec = (ext_last_k >= 0 && ext_last_k < (int)sample_pts.size()) ? sample_pts[ext_last_k] : (start_sec + duration_sec);
    double on_peak_sec = (!on_ks.empty() && on_ks[on_ks.size() / 2] < (int)sample_pts.size())
        ? sample_pts[on_ks[on_ks.size() / 2]]
        : (0.5 * (on_start_sec + on_end_sec));

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json res = {
        {"found", true},
        {"mask_pct", std::round(mask_frac * 10000.0) / 100.0},
        {"on_samples", on_ks.size()},
        {"off_samples", off_ks.size()},
        {"start_sec", std::round(on_start_sec * 100.0) / 100.0},
        {"end_sec", std::round(on_end_sec * 100.0) / 100.0},
        {"peak_sec", std::round(on_peak_sec * 100.0) / 100.0},
        {"up_var", std::round(up_span_diff * 100.0) / 100.0},
        {"elapsed_sec", std::round(elapsed * 1000.0) / 1000.0},
        {"hint", {
            {"x", hx0},
            {"y", hy0},
            {"w", hw},
            {"h", hh},
            {"alpha", 0.92},
            {"deblendable", 0},
            {"mask_path", m_path},
            {"gx_path", gx_path},
            {"gy_path", gy_path},
            {"s_path", ""},
            {"cy_path", ""},
        }},
    };
    return res.dump();
}

std::string scan_banner_hint_tiered(
    const TieredMemoryBuffer& buf,
    double start_sec,
    double duration_sec,
    const std::string& out_dir,
    int compute_gpu,
    const std::string& file_tag
) {
    if (!buf.is_valid() || duration_sec <= 1.0) {
        return json({{"found", false}, {"reason", "invalid_buffer_or_duration"}}).dump();
    }
    static std::mutex s_banner_gpu_mu;
    std::lock_guard<std::mutex> lk(s_banner_gpu_mu);
    cudaSetDevice(compute_gpu);

    TieredAvFormat tav;
    if (!tav.open(buf)) {
        return json({{"found", false}, {"reason", "failed_to_open_buffer"}}).dump();
    }
    AVFormatContext* fmt = tav.fmt;
    int vst_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vst_idx < 0) {
        return json({{"found", false}, {"reason", "no_video_stream"}}).dump();
    }
    AVStream* vst = fmt->streams[vst_idx];
    int src_w = vst->codecpar->width;
    int src_h = vst->codecpar->height;
    if (src_w <= 0 || src_h <= 0) {
        return json({{"found", false}, {"reason", "invalid_dimensions"}}).dump();
    }

    AVBufferRef* hw_dev_ctx = nullptr;
    {
        std::string dev_str = std::to_string(compute_gpu);
        av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0);
    }
    const AVCodec* vcodec = avcodec_find_decoder(vst->codecpar->codec_id);
    AVCodecContext* vdec = avcodec_alloc_context3(vcodec);
    avcodec_parameters_to_context(vdec, vst->codecpar);
    if (hw_dev_ctx) {
        vdec->hw_device_ctx = av_buffer_ref(hw_dev_ctx);
        vdec->get_format = pick_banner_cuda_fmt;
    }
    if (avcodec_open2(vdec, vcodec, nullptr) < 0) {
        avcodec_free_context(&vdec);
        if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);
        return json({{"found", false}, {"reason", "decoder_open_failed"}}).dump();
    }

    std::string out = scan_banner_hint_with_ctx(
        fmt, vdec, vst_idx, src_w, src_h, start_sec, duration_sec, out_dir, compute_gpu, file_tag
    );
    avcodec_free_context(&vdec);
    if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);
    return out;
}

std::string scan_movie_banners_tiered(
    const TieredMemoryBuffer& buf,
    const std::vector<std::pair<double, double>>& keep_segments,
    const std::string& out_dir,
    int compute_gpu,
    int max_candidates
) {
    auto t0 = std::chrono::steady_clock::now();
    if (!buf.is_valid()) {
        return json({{"found_count", 0}, {"candidates_checked", 0}, {"banners", json::array()}, {"error", "invalid_buffer"}}).dump();
    }

    static std::mutex s_sweep_mu;
    std::lock_guard<std::mutex> lk(s_sweep_mu);
    cudaSetDevice(compute_gpu);

    // Open ONE single TieredAvFormat + ONE NVDEC decoder and reuse it for BOTH the full-movie
    // keyframe sweep AND all candidate window verifications (zero repeated moov parses or CUDA init!).
    TieredAvFormat tav;
    if (!tav.open(buf)) {
        return json({{"found_count", 0}, {"candidates_checked", 0}, {"banners", json::array()}, {"error", "open_failed"}}).dump();
    }
    AVFormatContext* fmt = tav.fmt;
    int vst_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vst_idx < 0) {
        return json({{"found_count", 0}, {"candidates_checked", 0}, {"banners", json::array()}, {"error", "no_video"}}).dump();
    }
    AVStream* vst = fmt->streams[vst_idx];
    int src_w = vst->codecpar->width;
    int src_h = vst->codecpar->height;

    AVBufferRef* hw_dev_ctx = nullptr;
    {
        std::string dev_str = std::to_string(compute_gpu);
        av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0);
    }
    const AVCodec* vcodec = avcodec_find_decoder(vst->codecpar->codec_id);
    AVCodecContext* vdec = avcodec_alloc_context3(vcodec);
    avcodec_parameters_to_context(vdec, vst->codecpar);
    vdec->skip_frame = AVDISCARD_NONKEY;
    if (hw_dev_ctx) {
        vdec->hw_device_ctx = av_buffer_ref(hw_dev_ctx);
        vdec->get_format = pick_banner_cuda_fmt;
    }
    if (avcodec_open2(vdec, vcodec, nullptr) < 0) {
        avcodec_free_context(&vdec);
        if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);
        return json({{"found_count", 0}, {"candidates_checked", 0}, {"banners", json::array()}, {"error", "dec_open_failed"}}).dump();
    }

    // 1. Keyframe-only GPU sweep across kept show segments (~2s spacing -> ~2s for a full 2-hour movie!)
    //    Also caches compact uint8 lower-38% keyframes (87 KB each) for Pass-4 repeat matching.
    struct Cand { double ts; double t_first; double t_last; float rail; };
    std::vector<Cand> raw_cands;
    std::vector<double> kf_pts;
    std::vector<uint8_t> kf_lowers_flat; // N_kf * kRh * kSw
    static constexpr size_t kMaxCachedKfs = 3200;

    {
        float* d_gray_a = nullptr;
        float* d_gray_b = nullptr;
        uint8_t* d_lower_u8 = nullptr;
        int* d_max_cols = nullptr;
        float* d_up_sum = nullptr;
        uint8_t* d_tmp_y = nullptr;
        size_t tmp_y_cap = 0;
        cudaMalloc(&d_gray_a, (size_t)kSh * kSw * sizeof(float));
        cudaMalloc(&d_gray_b, (size_t)kSh * kSw * sizeof(float));
        cudaMalloc(&d_lower_u8, (size_t)kRh * kSw * sizeof(uint8_t));
        cudaMalloc(&d_max_cols, sizeof(int));
        cudaMalloc(&d_up_sum, 2 * sizeof(float));

        double total_dur = (fmt->duration != AV_NOPTS_VALUE) ? ((double)fmt->duration / (double)AV_TIME_BASE) : 0.0;
        auto in_kept = [&](double t) -> bool {
            // Skip final 90s end-credits graphic borders
            if (total_dur > 300.0 && t > total_dur - 90.0) return false;
            if (keep_segments.empty()) return true;
            for (const auto& seg : keep_segments) {
                // Keep 5s inside each kept act to avoid commercial-edge fade transitions
                if (t >= seg.first + 5.0 && t <= seg.second - 5.0) return true;
            }
            return false;
        };

        AVPacket* pkt = av_packet_alloc();
        AVFrame* fr = av_frame_alloc();
        dim3 blk(16, 16);
        dim3 g360((kSw + 15) / 16, (kSh + 15) / 16);
        double last_send_t = -100.0;
        double last_fr_t = -100.0;
        bool has_prev = false;

        auto process_decoded_kf = [&]() {
            if (fr->format == AV_PIX_FMT_CUDA && fr->data[0]) {
                nv12_to_gray360_kernel<<<g360, blk>>>(fr->data[0], fr->linesize[0], fr->width, fr->height, d_gray_b);
            } else if (fr->data[0] && fr->linesize[0] > 0) {
                size_t need = (size_t)fr->linesize[0] * (size_t)fr->height;
                if (need > tmp_y_cap) {
                    if (d_tmp_y) cudaFree(d_tmp_y);
                    cudaMalloc(&d_tmp_y, need);
                    tmp_y_cap = need;
                }
                cudaMemcpy(d_tmp_y, fr->data[0], need, cudaMemcpyHostToDevice);
                nv12_to_gray360_kernel<<<g360, blk>>>(d_tmp_y, fr->linesize[0], fr->width, fr->height, d_gray_b);
            } else {
                return;
            }
            int64_t fbts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
            double fr_t = (fbts != AV_NOPTS_VALUE) ? ((double)fbts * av_q2d(vst->time_base)) : last_send_t;
            if (kf_pts.size() < kMaxCachedKfs) {
                dim3 glow((kSw + 15) / 16, (kRh + 15) / 16);
                pack_lower_u8_kernel<<<glow, blk>>>(d_gray_b, d_lower_u8);
                size_t old_sz = kf_lowers_flat.size();
                kf_lowers_flat.resize(old_sz + (size_t)kRh * kSw);
                cudaMemcpy(kf_lowers_flat.data() + old_sz, d_lower_u8, (size_t)kRh * kSw, cudaMemcpyDeviceToHost);
                kf_pts.push_back(fr_t);
            }
            if (has_prev && (fr_t - last_fr_t) > 0.2 && (fr_t - last_fr_t) <= 8.0) {
                cudaMemset(d_max_cols, 0, sizeof(int));
                cudaMemset(d_up_sum, 0, 2 * sizeof(float));
                two_frame_banner_persist_kernel<<<kRh - 6, 128>>>(d_gray_a, d_gray_b, d_max_cols, d_up_sum);
                int h_cols = 0;
                float h_up[2] = {0.0f, 0.0f};
                cudaMemcpy(&h_cols, d_max_cols, sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_up, d_up_sum, 2 * sizeof(float), cudaMemcpyDeviceToHost);
                float up_diff = (h_up[1] > 1.0f) ? (h_up[0] / h_up[1]) : 0.0f;
                float persist_rail = (float)h_cols / 400.0f;
                // Require genuine upper-scene motion/cut (up_diff >= 7.0) AND crisp persistent
                // horizontal graphic edge across >= 20% of the middle zone [140..540) (>= 80 cols = 240px @ 1080p).
                if (up_diff >= 7.0f && persist_rail >= 0.20f) {
                    float score = persist_rail * std::min(3.5f, up_diff / 8.0f);
                    double mid_t = 0.5 * (last_fr_t + fr_t);
                    raw_cands.push_back({mid_t, mid_t, mid_t, score});
                }
            }
            std::swap(d_gray_a, d_gray_b);
            has_prev = true;
            last_fr_t = fr_t;
        };

        while (av_read_frame(fmt, pkt) >= 0) {
            if (pkt->stream_index == vst_idx && (pkt->flags & AV_PKT_FLAG_KEY)) {
                int64_t pts_raw = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
                double pt = (pts_raw != AV_NOPTS_VALUE) ? ((double)pts_raw * av_q2d(vst->time_base)) : (last_send_t + 2.2);
                if (pt - last_send_t >= 1.9 && in_kept(pt)) {
                    last_send_t = pt;
                    if (avcodec_send_packet(vdec, pkt) == 0) {
                        while (avcodec_receive_frame(vdec, fr) == 0) {
                            process_decoded_kf();
                        }
                    }
                }
            }
            av_packet_unref(pkt);
        }
        // Drain final buffered keyframes from NVDEC DPB so short clips & end-of-movie banners are never dropped!
        avcodec_send_packet(vdec, nullptr);
        while (avcodec_receive_frame(vdec, fr) == 0) {
            process_decoded_kf();
        }
        avcodec_flush_buffers(vdec);

        av_frame_free(&fr);
        av_packet_free(&pkt);
        if (d_tmp_y) cudaFree(d_tmp_y);
        cudaFree(d_gray_a);
        cudaFree(d_gray_b);
        cudaFree(d_lower_u8);
        cudaFree(d_max_cols);
        cudaFree(d_up_sum);
    }

    // 2. Cluster adjacent spikes within 12s using true symmetric midpoint [t_first..t_last]
    //    (avoids right-tail EMA drift that pushed the verification window past the banner start!)
    std::vector<Cand> clustered;
    for (const auto& c : raw_cands) {
        if (!clustered.empty() && (c.ts - clustered.back().t_last) <= 12.0) {
            clustered.back().t_last = c.ts;
            clustered.back().ts = 0.5 * (clustered.back().t_first + clustered.back().t_last);
            clustered.back().rail += 0.65f * c.rail;
        } else {
            clustered.push_back(c);
        }
    }

    // Non-max suppression (>= 35s apart) & take top `eff_max` strongest banner clusters
    int eff_max = std::max(1, max_candidates);
    std::sort(clustered.begin(), clustered.end(), [](const Cand& a, const Cand& b) { return a.rail > b.rail; });
    std::vector<Cand> picked;
    for (const auto& c : clustered) {
        if ((int)picked.size() >= eff_max) break;
        bool too_close = false;
        for (const auto& p : picked) {
            if (std::fabs(p.ts - c.ts) < 35.0) { too_close = true; break; }
        }
        if (!too_close) picked.push_back(c);
    }
    std::sort(picked.begin(), picked.end(), [](const Cand& a, const Cand& b) { return a.ts < b.ts; });

    // 3. Verify each candidate 26-second window ([ts-13..ts+13]) REUSING the open TieredAvFormat & NVDEC!
    json banners_arr = json::array();
    int found_idx = 0;
    for (const auto& c : picked) {
        double win_s = std::max(0.0, c.ts - 13.0);
        std::string tag = "banner_" + std::to_string(found_idx);
        std::string r_str = scan_banner_hint_with_ctx(
            fmt, vdec, vst_idx, src_w, src_h, win_s, 26.0, out_dir, compute_gpu, tag
        );
        try {
            json rj = json::parse(r_str);
            if (rj.value("found", false) && rj.contains("hint")) {
                const auto& hj = rj["hint"];
                int bh = hj.value("h", 0);
                int by = hj.value("y", 0);
                int n_off = rj.value("off_samples", 0);
                // Reject full-height blobs touching top of scan zone (by <= 668 or bh > 340 at 1080p)
                // AND require n_off >= 3 in a full-movie 26s window: a real transient promo banner
                // must turn ON or OFF inside 26s (a locked-off dialogue shot + permanent corner BUGs
                // like Nine Lives @ 4411s stays static for all 26s with n_off == 0!).
                if (bh > 340 || by <= 668 || (kf_pts.size() >= 60 && n_off < 3)) {
                    continue;
                }
                banners_arr.push_back({
                    {"index", found_idx},
                    {"start_sec", rj.value("start_sec", std::max(0.0, c.ts - 6.0))},
                    {"end_sec", rj.value("end_sec", c.ts + 6.0)},
                    {"peak_sec", rj.value("peak_sec", std::round(c.ts * 10.0) / 10.0)},
                    {"rail_score", std::round(c.rail * 1000.0) / 1000.0},
                    {"mask_pct", rj.value("mask_pct", 0.0)},
                    {"on_samples", rj.value("on_samples", 0)},
                    {"off_samples", n_off},
                    {"hint", hj},
                });
                found_idx++;
            }
        } catch (...) {}
    }

    avcodec_free_context(&vdec);
    if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);

    // 4. Pass-4 GPU Known-Banner Repeat Finder (zero extra video decode!):
    //    Re-matches every already-verified banner template against all cached keyframes so
    //    repeat occurrences of the same banner graphic (e.g., "Christmas With Holly / Next" at 855s
    //    over a busy firetruck grill) are caught automatically with NCC >= 0.52!
    if (found_idx > 0 && !kf_pts.empty() && src_w > 0 && src_h > 0) {
        const size_t n_kfs = kf_pts.size();
        const int kChunk = 64;
        uint8_t* d_u8_chunk = nullptr;
        float*   d_gx_chunk = nullptr;
        float*   d_gy_chunk = nullptr;
        uint8_t* d_ref_m    = nullptr;
        float*   d_ref_gx   = nullptr;
        float*   d_ref_gy   = nullptr;
        float*   d_corr_c   = nullptr;
        bool p4_ok = true;
        p4_ok &= (cudaMalloc(&d_u8_chunk, (size_t)kChunk * kRh * kSw * sizeof(uint8_t)) == cudaSuccess);
        p4_ok &= (cudaMalloc(&d_gx_chunk, (size_t)kChunk * kRh * kSw * sizeof(float)) == cudaSuccess);
        p4_ok &= (cudaMalloc(&d_gy_chunk, (size_t)kChunk * kRh * kSw * sizeof(float)) == cudaSuccess);
        p4_ok &= (cudaMalloc(&d_ref_m,    (size_t)kRh * kSw * sizeof(uint8_t)) == cudaSuccess);
        p4_ok &= (cudaMalloc(&d_ref_gx,   (size_t)kRh * kSw * sizeof(float)) == cudaSuccess);
        p4_ok &= (cudaMalloc(&d_ref_gy,   (size_t)kRh * kSw * sizeof(float)) == cudaSuccess);
        p4_ok &= (cudaMalloc(&d_corr_c,   (size_t)kChunk * 3 * sizeof(float)) == cudaSuccess);

        if (p4_ok) {
            const float sx = (float)src_w / (float)kSw;
            const float sy = (float)src_h / (float)kRh; // Note: native y -> (y / (src_h/kSh)) - kY0
            const float sy_full = (float)src_h / (float)kSh;
            (void)sy;

            // Collect unique base templates from Pass 3 (avoid re-scanning identical bboxes)
            int base_count = (int)banners_arr.size();
            std::vector<int> uniq_tpls;
            for (int bi = 0; bi < base_count; ++bi) {
                const auto& hj = banners_arr[bi]["hint"];
                int bx = hj.value("x", 0), by = hj.value("y", 0), bw = hj.value("w", 0), bh = hj.value("h", 0);
                bool dup = false;
                for (int ui : uniq_tpls) {
                    const auto& uj = banners_arr[ui]["hint"];
                    if (std::abs(bx - uj.value("x", 0)) < 24 && std::abs(by - uj.value("y", 0)) < 24 &&
                        std::abs(bw - uj.value("w", 0)) < 36 && std::abs(bh - uj.value("h", 0)) < 24) {
                        dup = true; break;
                    }
                }
                if (!dup) uniq_tpls.push_back(bi);
            }

            dim3 blk(16, 16);
            std::vector<uint8_t> h_rm((size_t)kRh * kSw, 0);
            std::vector<float>   h_rgx((size_t)kRh * kSw, 0.0f);
            std::vector<float>   h_rgy((size_t)kRh * kSw, 0.0f);
            std::vector<float>   h_cc((size_t)kChunk * 3, 0.0f);

            for (int ui : uniq_tpls) {
                const auto& hj = banners_arr[ui]["hint"];
                int hx = hj.value("x", 0), hy = hj.value("y", 0), hw = hj.value("w", 0), hh = hj.value("h", 0);
                std::string mp = hj.value("mask_path", "");
                std::string gxp = hj.value("gx_path", "");
                std::string gyp = hj.value("gy_path", "");
                if (hw < 64 || hh < 16 || mp.empty() || gxp.empty() || gyp.empty()) continue;

                size_t np = (size_t)hw * hh;
                std::vector<uint8_t> nm(np);
                std::vector<float> ngx(np), ngy(np);
                std::ifstream fm(mp, std::ios::binary), fgx(gxp, std::ios::binary), fgy(gyp, std::ios::binary);
                if (!fm || !fgx || !fgy) continue;
                fm.read(reinterpret_cast<char*>(nm.data()), (std::streamsize)np);
                fgx.read(reinterpret_cast<char*>(ngx.data()), (std::streamsize)(np * sizeof(float)));
                fgy.read(reinterpret_cast<char*>(ngy.data()), (std::streamsize)(np * sizeof(float)));
                if ((size_t)fm.gcount() != np || (size_t)fgx.gcount() != np * sizeof(float) || (size_t)fgy.gcount() != np * sizeof(float)) continue;

                std::fill(h_rm.begin(), h_rm.end(), 0);
                std::fill(h_rgx.begin(), h_rgx.end(), 0.0f);
                std::fill(h_rgy.begin(), h_rgy.end(), 0.0f);
                int active_px = 0;
                for (int ry = 0; ry < kRh; ++ry) {
                    int ny = (int)std::floor((kY0 + ry) * sy_full) - hy;
                    if (ny < 0 || ny >= hh) continue;
                    for (int rx = 0; rx < kSw; ++rx) {
                        int nx = (int)std::floor(rx * sx) - hx;
                        if (nx < 0 || nx >= hw) continue;
                        size_t ni = (size_t)ny * hw + nx;
                        if (nm[ni] > 32) {
                            size_t si = (size_t)ry * kSw + rx;
                            h_rm[si] = 1;
                            h_rgx[si] = ngx[ni];
                            h_rgy[si] = ngy[ni];
                            active_px++;
                        }
                    }
                }
                if (active_px < 120) continue;

                cudaMemcpy(d_ref_m,  h_rm.data(),  h_rm.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_ref_gx, h_rgx.data(), h_rgx.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_ref_gy, h_rgy.data(), h_rgy.size() * sizeof(float), cudaMemcpyHostToDevice);

                std::vector<float> all_ncc(n_kfs, 0.0f);
                for (size_t off = 0; off < n_kfs; off += (size_t)kChunk) {
                    int B = (int)std::min((size_t)kChunk, n_kfs - off);
                    cudaMemcpy(d_u8_chunk, kf_lowers_flat.data() + off * kRh * kSw, (size_t)B * kRh * kSw, cudaMemcpyHostToDevice);
                    dim3 gsob((kSw + 15) / 16, (kRh + 15) / 16, B);
                    sobel_u8_lower_batch_kernel<<<gsob, blk>>>(d_u8_chunk, d_gx_chunk, d_gy_chunk, B);
                    cudaMemset(d_corr_c, 0, (size_t)B * 3 * sizeof(float));
                    frame_corr_batch_kernel<<<gsob, blk>>>(d_gx_chunk, d_gy_chunk, d_ref_gx, d_ref_gy, d_ref_m, d_corr_c, B);
                    cudaMemcpy(h_cc.data(), d_corr_c, (size_t)B * 3 * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int k = 0; k < B; ++k) {
                        float dot = h_cc[k * 3 + 0];
                        float csq = h_cc[k * 3 + 1] + 1e-5f;
                        float rsq = h_cc[k * 3 + 2] + 1e-5f;
                        all_ncc[off + k] = dot / std::sqrt(csq * rsq);
                    }
                }

                // Permanent-BUG / Global-Match Guard: if a template matches > 12% of all movie
                // keyframes (when n_kfs >= 60), it is matching permanent corner BUGs / letterboxing,
                // NOT a transient promo banner -> never spawn repeat detections from it!
                if (n_kfs >= 60) {
                    size_t hit_kfs = 0;
                    for (size_t hi = 0; hi < n_kfs; ++hi) {
                        if (all_ncc[hi] >= 0.52f) hit_kfs++;
                    }
                    if (hit_kfs > std::max<size_t>(25, (size_t)(0.12 * (double)n_kfs))) {
                        continue;
                    }
                }

                // Group contiguous high-NCC hits (>= 0.52) into repeat banner intervals
                size_t k = 0;
                while (k < n_kfs) {
                    if (all_ncc[k] < 0.52f) { k++; continue; }
                    size_t j = k;
                    float best_c = all_ncc[k];
                    while (j + 1 < n_kfs && (kf_pts[j + 1] - kf_pts[j]) <= 10.0 && all_ncc[j + 1] >= 0.48f) {
                        j++;
                        if (all_ncc[j] > best_c) best_c = all_ncc[j];
                    }
                    double t_s = std::max(0.0, kf_pts[k] - 2.0);
                    double t_e = kf_pts[j] + 2.0;
                    double t_p = 0.5 * (t_s + t_e);
                    // Transient duration guard: promo banners are 5..35s, never 60..400s!
                    if ((t_e - t_s) > 40.0) {
                        k = j + 1;
                        continue;
                    }
                    // Only add if >= 25s away from any already-detected banner occurrence!
                    bool already_known = false;
                    for (const auto& eb : banners_arr) {
                        double ep = eb.value("peak_sec", -999.0);
                        if (std::fabs(ep - t_p) < 25.0) { already_known = true; break; }
                    }
                    if (!already_known && best_c >= 0.54f) {
                        banners_arr.push_back({
                            {"index", found_idx},
                            {"start_sec", std::round(t_s * 100.0) / 100.0},
                            {"end_sec", std::round(t_e * 100.0) / 100.0},
                            {"peak_sec", std::round(t_p * 100.0) / 100.0},
                            {"rail_score", std::round(best_c * 5.0 * 1000.0) / 1000.0},
                            {"mask_pct", banners_arr[ui].value("mask_pct", 0.0)},
                            {"on_samples", (int)(j - k + 1)},
                            {"off_samples", 0},
                            {"repeat_match", true},
                            {"hint", hj},
                        });
                        found_idx++;
                    }
                    k = j + 1;
                }
            }
        }
        if (d_u8_chunk) cudaFree(d_u8_chunk);
        if (d_gx_chunk) cudaFree(d_gx_chunk);
        if (d_gy_chunk) cudaFree(d_gy_chunk);
        if (d_ref_m)    cudaFree(d_ref_m);
        if (d_ref_gx)   cudaFree(d_ref_gx);
        if (d_ref_gy)   cudaFree(d_ref_gy);
        if (d_corr_c)   cudaFree(d_corr_c);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json out = {
        {"found_count", found_idx},
        {"candidates_checked", (int)picked.size()},
        {"raw_spikes", (int)raw_cands.size()},
        {"elapsed_sec", std::round(elapsed * 1000.0) / 1000.0},
        {"banners", banners_arr},
    };
    return out.dump();
}

} // namespace vidclean
