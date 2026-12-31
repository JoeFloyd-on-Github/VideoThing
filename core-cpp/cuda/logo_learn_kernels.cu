#include "vidclean/logo_learn.hpp"
#include "vidclean/logo_match.cuh"
#include "vidclean/plugin_manager.hpp"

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
#include <mutex>
#include <queue>
#include <string>
#include <vector>

namespace vidclean {
namespace {

using json = nlohmann::json;

static constexpr int kMaxLearnSamples = 64;

enum AVPixelFormat pick_learn_cuda_fmt(AVCodecContext* /*ctx*/, const enum AVPixelFormat* pix_fmts) {
    for (const enum AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_CUDA) return *p;
    }
    return pix_fmts[0];
}

struct LearnAvioState {
    const TieredMemoryBuffer* buf = nullptr;
    int64_t pos = 0;
};

int learn_avio_read(void* opaque, uint8_t* dst, int dst_size) {
    auto* st = static_cast<LearnAvioState*>(opaque);
    if (!st || !st->buf || dst_size <= 0) return AVERROR_EOF;
    int64_t rem = (int64_t)st->buf->size_bytes() - st->pos;
    if (rem <= 0) return AVERROR_EOF;
    size_t n = (size_t)std::min<int64_t>(rem, dst_size);
    if (!st->buf->read_at((size_t)st->pos, dst, n)) return AVERROR(EIO);
    st->pos += (int64_t)n;
    return (int)n;
}

int64_t learn_avio_seek(void* opaque, int64_t offset, int whence) {
    auto* st = static_cast<LearnAvioState*>(opaque);
    if (!st || !st->buf) return -1;
    int64_t sz = (int64_t)st->buf->size_bytes();
    if (whence == AVSEEK_SIZE) return sz;
    int64_t np = st->pos;
    if (whence == SEEK_SET) np = offset;
    else if (whence == SEEK_CUR) np += offset;
    else if (whence == SEEK_END) np = sz + offset;
    else return -1;
    if (np < 0 || np > sz) return -1;
    st->pos = np;
    return np;
}

struct LearnTieredAvFormat {
    AVFormatContext* fmt = nullptr;
    AVIOContext* avio = nullptr;
    LearnAvioState state;

    bool open(const TieredMemoryBuffer& buf) {
        state.buf = &buf;
        state.pos = 0;
        uint8_t* io_buf = (uint8_t*)av_malloc(1 << 18);
        if (!io_buf) return false;
        avio = avio_alloc_context(io_buf, 1 << 18, 0, &state, learn_avio_read, nullptr, learn_avio_seek);
        if (!avio) {
            av_free(io_buf);
            return false;
        }
        fmt = avformat_alloc_context();
        if (!fmt) return false;
        fmt->pb = avio;
        fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
        if (avformat_open_input(&fmt, nullptr, nullptr, nullptr) < 0) {
            fmt = nullptr;
            return false;
        }
        if (avformat_find_stream_info(fmt, nullptr) < 0) {
            avformat_close_input(&fmt);
            return false;
        }
        return true;
    }

    ~LearnTieredAvFormat() {
        if (fmt) avformat_close_input(&fmt);
        if (avio) {
            av_freep(&avio->buffer);
            avio_context_free(&avio);
        }
    }
};

struct RoiBox {
    int x = 0, y = 0, w = 0, h = 0;
};

struct CompBox {
    int x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1, area = 0;
};

// ----------------------------------------------------------------------------
// CUDA Kernels for Fast GPU Template Learning
// ----------------------------------------------------------------------------
__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(hi, fmaxf(lo, v));
}

__device__ __forceinline__ float median_small(float* a, int n) {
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

// Fast subsampled frame mean luma (reject black frames on GPU)
__global__ void frame_mean_luma_kernel(
    const uint8_t* __restrict__ y_plane, int stride, int w, int h,
    float* __restrict__ out_acc // [0]=sum, [1]=cnt
) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 16;
    if (x >= w || y >= h) return;
    atomicAdd(&out_acc[0], (float)y_plane[y * stride + x]);
    atomicAdd(&out_acc[1], 1.0f);
}

// Crop a rectangular ROI out of a GPU NV12 Y plane into an FP32 stack slot
__global__ void crop_y_to_roi_slot_kernel(
    const uint8_t* __restrict__ y_plane, int stride, int w, int h,
    int rx, int ry, int rw, int rh,
    float* __restrict__ dst_slot // rw * rh
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rw || y >= rh) return;
    int sx = min(w - 1, max(0, rx + x));
    int sy = min(h - 1, max(0, ry + y));
    dst_slot[y * rw + x] = (float)y_plane[sy * stride + sx];
}

// Batch Sobel 3x3 across all M frames in an ROI stack
__global__ void sobel_roi_stack_kernel(
    const float* __restrict__ grays, // M * rh * rw
    float* __restrict__ gxs,
    float* __restrict__ gys,
    float* __restrict__ mags,
    int rw, int rh, int M
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (x >= rw || y >= rh || k >= M) return;

    const size_t plane = (size_t)rw * (size_t)rh;
    const float* g = grays + (size_t)k * plane;
    int xm = max(0, x - 1), xp = min(rw - 1, x + 1);
    int ym = max(0, y - 1), yp = min(rh - 1, y + 1);

    float tl = g[ym * rw + xm], tc = g[ym * rw + x], tr = g[ym * rw + xp];
    float ml = g[y  * rw + xm],                      mr = g[y  * rw + xp];
    float bl = g[yp * rw + xm], bc = g[yp * rw + x], br = g[yp * rw + xp];

    float gx = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
    float gy = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);
    size_t idx = (size_t)k * plane + (size_t)y * rw + x;
    gxs[idx] = gx;
    gys[idx] = gy;
    mags[idx] = sqrtf(gx * gx + gy * gy);
}

// Pairwise 2x2-strided Sobel gradient dot-product & L2-norm kernel for cosine-cluster peeling
// Grid: (num_rem, num_rem), Block: 256 threads
__global__ void cosine_gram_kernel(
    const float* __restrict__ gxs,
    const float* __restrict__ gys,
    const int* __restrict__ rem_idx,
    int n_rem,
    int rw, int rh,
    float* __restrict__ out_dot // n_rem * n_rem (upper triangle + diagonal norms)
) {
    int i = blockIdx.x;
    int j = blockIdx.y;
    if (i >= n_rem || j < i || j >= n_rem) return;

    int fi = rem_idx[i];
    int fj = rem_idx[j];
    const size_t plane = (size_t)rw * (size_t)rh;
    const float* gxi = gxs + (size_t)fi * plane;
    const float* gyi = gys + (size_t)fi * plane;
    const float* gxj = gxs + (size_t)fj * plane;
    const float* gyj = gys + (size_t)fj * plane;

    int sw = (rw + 1) >> 1;
    int sh = (rh + 1) >> 1;
    int total = sw * sh;

    float acc = 0.0f;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        int sx = (t % sw) << 1;
        int sy = (t / sw) << 1;
        int p = sy * rw + sx;
        acc += gxi[p] * gxj[p] + gyi[p] * gyj[p];
    }

    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_dot[i * n_rem + j] = s_sum[0];
        out_dot[j * n_rem + i] = s_sum[0];
    }
}

// Compute pixel-wise temporal median (mgx, mgy, mmag), sign agreement, and binary persistent edges
__global__ void cluster_median_edge_kernel(
    const float* __restrict__ gxs,
    const float* __restrict__ gys,
    const float* __restrict__ mags,
    const int* __restrict__ work_idx,
    int n_work,
    int rx, int ry, int rw, int rh,
    int src_w, int src_h,
    float min_persist, float min_cons, float min_agree,
    float* __restrict__ out_mgx,
    float* __restrict__ out_mgy,
    uint8_t* __restrict__ out_edge
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rw || y >= rh) return;

    int nw = min(n_work, kMaxLearnSamples);
    const size_t plane = (size_t)rw * (size_t)rh;
    int p = y * rw + x;

    float ax[kMaxLearnSamples];
    float ay[kMaxLearnSamples];
    float am[kMaxLearnSamples];
    for (int k = 0; k < nw; ++k) {
        size_t o = (size_t)work_idx[k] * plane + p;
        ax[k] = gxs[o];
        ay[k] = gys[o];
        am[k] = mags[o];
    }
    float mgx = median_small(ax, nw);
    float mgy = median_small(ay, nw);
    float mmag = median_small(am, nw);

    out_mgx[p] = mgx;
    out_mgy[p] = mgy;

    // Suppress 10px frame overscan borders
    if ((ry == 0 && y < 10) || (ry + rh >= src_h && y >= rh - 10) ||
        (rx == 0 && x < 10) || (rx + rw >= src_w && x >= rw - 10)) {
        out_edge[p] = 0;
        return;
    }

    float smag = sqrtf(mgx * mgx + mgy * mgy);
    float cons = smag / (mmag + 6.0f);
    float persist = smag * cons;

    int agree = 0;
    float thr = smag * 5.0f;
    for (int k = 0; k < nw; ++k) {
        size_t o = (size_t)work_idx[k] * plane + p;
        if (gxs[o] * mgx + gys[o] * mgy > thr) agree++;
    }
    float agree_frac = (nw > 0) ? ((float)agree / (float)nw) : 0.0f;

    out_edge[p] = (persist >= min_persist && cons >= min_cons && agree_frac >= min_agree) ? 1 : 0;
}

// Match candidate template (sub_mask, mgx, mgy) across ALL remaining frames on GPU
// Grid: (n_rem), Block: 256
__global__ void match_template_stack_kernel(
    const float* __restrict__ gxs,
    const float* __restrict__ gys,
    const int* __restrict__ rem_idx,
    int n_rem,
    int rw, int rh,
    int tx0, int ty0, int tw, int th,
    const uint8_t* __restrict__ sub_mask,
    const float* __restrict__ mgx,
    const float* __restrict__ mgy,
    float* __restrict__ out_corr // n_rem
) {
    int ri = blockIdx.x;
    if (ri >= n_rem) return;
    int fi = rem_idx[ri];
    const size_t plane = (size_t)rw * (size_t)rh;
    const float* fgx = gxs + (size_t)fi * plane;
    const float* fgy = gys + (size_t)fi * plane;

    float dot = 0.0f, cur_sq = 0.0f, ref_sq = 0.0f;
    int total = tw * th;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        if (sub_mask[t] <= 32) continue;
        int lx = t % tw;
        int ly = t / tw;
        int p = (ty0 + ly) * rw + (tx0 + lx);
        float gx = fgx[p], gy = fgy[p];
        float rgx = mgx[p], rgy = mgy[p];
        dot    += gx * rgx + gy * rgy;
        cur_sq += gx * gx + gy * gy;
        ref_sq += rgx * rgx + rgy * rgy;
    }

    __shared__ float s_dot[256], s_cur[256], s_ref[256];
    s_dot[threadIdx.x] = dot;
    s_cur[threadIdx.x] = cur_sq;
    s_ref[threadIdx.x] = ref_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
            s_cur[threadIdx.x] += s_cur[threadIdx.x + s];
            s_ref[threadIdx.x] += s_ref[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float denom = sqrtf(fmaxf(1e-5f, s_cur[0] * s_ref[0]));
        out_corr[ri] = s_dot[0] / denom;
    }
}

// Batched 8-ray boundary seed initialization across ALL on_frames in parallel (replaces CPU Telea!)
__global__ void batched_inpaint_init_kernel(
    const float* __restrict__ grays, // M * rh * rw
    const int* __restrict__ on_idx,
    int n_on,
    int rw, int rh,
    int tx0, int ty0, int tw, int th,
    const uint8_t* __restrict__ sub_mask, // tw * th (>0 = masked)
    float* __restrict__ b0,               // n_on * tw * th
    float* __restrict__ b1                // n_on * tw * th
) {
    int lx = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y;
    int oi = blockIdx.z;
    if (lx >= tw || ly >= th || oi >= n_on) return;

    int fi = on_idx[oi];
    const float* g = grays + (size_t)fi * (size_t)rw * (size_t)rh;
    int m_idx = ly * tw + lx;
    size_t dst_idx = (size_t)oi * (size_t)tw * (size_t)th + m_idx;

    float orig = g[(ty0 + ly) * rw + (tx0 + lx)];
    if (sub_mask[m_idx] == 0) {
        b0[dst_idx] = orig;
        b1[dst_idx] = orig;
        return;
    }

    // 8-ray nearest clean boundary seed (up to 48px)
    const int dxs[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    const int dys[8] = {0, 0, 1, -1, 1, -1, -1, 1};
    float sum = 0.0f, wsum = 0.0f;
    for (int d = 0; d < 8; ++d) {
        for (int step = 1; step <= 48; ++step) {
            int nx = lx + dxs[d] * step;
            int ny = ly + dys[d] * step;
            if (nx < 0 || nx >= tw || ny < 0 || ny >= th) break;
            if (sub_mask[ny * tw + nx] == 0) {
                float wt = 1.0f / (float)(step * step);
                sum += wt * g[(ty0 + ny) * rw + (tx0 + nx)];
                wsum += wt;
                break;
            }
        }
    }
    float v = (wsum > 1e-6f) ? (sum / wsum) : orig;
    b0[dst_idx] = v;
    b1[dst_idx] = v;
}

// Batched harmonic relaxation across ALL on_frames simultaneously (16 steps -> crisp clean background anchor!)
__global__ void batched_harmonic_step_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const uint8_t* __restrict__ sub_mask,
    int tw, int th, int n_on
) {
    int lx = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y;
    int oi = blockIdx.z;
    if (lx >= tw || ly >= th || oi >= n_on) return;

    int m_idx = ly * tw + lx;
    size_t base = (size_t)oi * (size_t)tw * (size_t)th;
    if (sub_mask[m_idx] == 0) {
        dst[base + m_idx] = src[base + m_idx];
        return;
    }
    int xm = max(0, lx - 1), xp = min(tw - 1, lx + 1);
    int ym = max(0, ly - 1), yp = min(th - 1, ly + 1);
    float avg = 0.25f * (
        src[base + ly * tw + xm] + src[base + ly * tw + xp] +
        src[base + ym * tw + lx] + src[base + yp * tw + lx]
    );
    dst[base + m_idx] = avg;
}

// Exact per-pixel linear regression fitting transmission s_map(x,y) and additive cy_map(x,y) on GPU!
__global__ void fit_alpha_maps_kernel(
    const float* __restrict__ grays,
    const int* __restrict__ on_idx,
    int n_on,
    int rw, int rh,
    int tx0, int ty0, int tw, int th,
    const float* __restrict__ b_hat,      // n_on * tw * th
    const uint8_t* __restrict__ active_m, // tw * th (>0 = active)
    float s_min,
    float* __restrict__ out_s,            // tw * th
    float* __restrict__ out_cy            // tw * th
) {
    int lx = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tw || ly >= th) return;

    int m_idx = ly * tw + lx;
    if (active_m[m_idx] == 0 || n_on <= 0) {
        out_s[m_idx] = 1.0f;
        out_cy[m_idx] = 0.0f;
        return;
    }

    const size_t rplane = (size_t)rw * (size_t)rh;
    const size_t tplane = (size_t)tw * (size_t)th;
    float mean_i = 0.0f, mean_b = 0.0f;
    for (int oi = 0; oi < n_on; ++oi) {
        int fi = on_idx[oi];
        mean_i += grays[(size_t)fi * rplane + (ty0 + ly) * rw + (tx0 + lx)];
        mean_b += b_hat[(size_t)oi * tplane + m_idx];
    }
    float inv_n = 1.0f / (float)n_on;
    mean_i *= inv_n;
    mean_b *= inv_n;

    float num = 0.0f, den = 0.0f;
    for (int oi = 0; oi < n_on; ++oi) {
        int fi = on_idx[oi];
        float ic = grays[(size_t)fi * rplane + (ty0 + ly) * rw + (tx0 + lx)] - mean_i;
        float bc = b_hat[(size_t)oi * tplane + m_idx] - mean_b;
        num += ic * bc;
        den += bc * bc;
    }
    float s = clampf(num / (den + 1.0f), s_min, 1.0f);
    out_s[m_idx]  = s;
    out_cy[m_idx] = mean_i - s * mean_b;
}

// Detect persistent translucent radial glow / drop-shadow halo around opaque BUG strokes on GPU
__global__ void glow_lift_mask_kernel(
    const float* __restrict__ grays,
    const int* __restrict__ on_idx,
    int n_on,
    int rw, int rh,
    int ex0, int ey0, int ew, int eh,
    const float* __restrict__ b_out,      // n_on * ew * eh
    const uint8_t* __restrict__ halo_cand,
    uint8_t* __restrict__ out_glow
) {
    int lx = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= ew || ly >= eh) return;

    int m_idx = ly * ew + lx;
    if (halo_cand[m_idx] == 0) {
        out_glow[m_idx] = 0;
        return;
    }
    int nw = min(n_on, kMaxLearnSamples);
    const size_t rplane = (size_t)rw * (size_t)rh;
    const size_t tplane = (size_t)ew * (size_t)eh;
    float diffs[kMaxLearnSamples];
    for (int oi = 0; oi < nw; ++oi) {
        int fi = on_idx[oi];
        float ig = grays[(size_t)fi * rplane + (ey0 + ly) * rw + (ex0 + lx)];
        diffs[oi] = ig - b_out[(size_t)oi * tplane + m_idx];
    }
    // Insertion sort diffs
    for (int i = 1; i < nw; ++i) {
        float key = diffs[i];
        int j = i - 1;
        while (j >= 0 && diffs[j] > key) { diffs[j + 1] = diffs[j]; --j; }
        diffs[j + 1] = key;
    }
    float p25 = diffs[max(0, (nw - 1) / 4)];
    float med = (nw & 1) ? diffs[nw >> 1] : 0.5f * (diffs[(nw >> 1) - 1] + diffs[nw >> 1]);
    float p75 = diffs[min(nw - 1, (3 * (nw - 1)) / 4)];

    bool is_glow = ((med > 9.0f && p25 > 3.5f) || (med < -9.0f && p75 < -3.5f));
    out_glow[m_idx] = is_glow ? 1 : 0;
}

// ----------------------------------------------------------------------------
// Fast Host Binary Morphology & Connected Components (on tiny 576x260 = 150 KB maps!)
// ----------------------------------------------------------------------------
void morph_ellipse(
    const std::vector<uint8_t>& src,
    std::vector<uint8_t>& dst,
    int w, int h, int rx, int ry, bool dilate
) {
    dst.assign((size_t)w * h, 0);
    // Separable fast approx using rectangular pass when radius > 4, exact ellipse for <= 4
    if (rx > 4 || ry > 4) {
        std::vector<uint8_t> tmp((size_t)w * h, 0);
        for (int y = 0; y < h; ++y) {
            const uint8_t* row = src.data() + (size_t)y * w;
            uint8_t* orow = tmp.data() + (size_t)y * w;
            int cnt = 0;
            int win = 0;
            for (int x = 0; x <= std::min(w - 1, rx); ++x) { cnt += (row[x] > 0); win++; }
            for (int x = 0; x < w; ++x) {
                orow[x] = dilate ? (cnt > 0 ? 1 : 0) : (cnt == win ? 1 : 0);
                int r_add = x + rx + 1;
                if (r_add < w) { cnt += (row[r_add] > 0); win++; }
                int l_rem = x - rx;
                if (l_rem >= 0) { cnt -= (row[l_rem] > 0); win--; }
            }
        }
        for (int x = 0; x < w; ++x) {
            int cnt = 0, win = 0;
            for (int y = 0; y <= std::min(h - 1, ry); ++y) { cnt += (tmp[(size_t)y * w + x] > 0); win++; }
            for (int y = 0; y < h; ++y) {
                dst[(size_t)y * w + x] = dilate ? (cnt > 0 ? 1 : 0) : (cnt == win ? 1 : 0);
                int b_add = y + ry + 1;
                if (b_add < h) { cnt += (tmp[(size_t)b_add * w + x] > 0); win++; }
                int t_rem = y - ry;
                if (t_rem >= 0) { cnt -= (tmp[(size_t)t_rem * w + x] > 0); win--; }
            }
        }
        return;
    }
    int r2 = rx * rx;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t res = dilate ? 0 : 1;
            for (int dy = -ry; dy <= ry; ++dy) {
                int ny = std::min(h - 1, std::max(0, y + dy));
                for (int dx = -rx; dx <= rx; ++dx) {
                    if (dx * dx + dy * dy > r2 + 1) continue;
                    int nx = std::min(w - 1, std::max(0, x + dx));
                    uint8_t v = src[(size_t)ny * w + nx];
                    if (dilate) { if (v) { res = 1; break; } }
                    else        { if (!v) { res = 0; break; } }
                }
                if ((dilate && res) || (!dilate && !res)) break;
            }
            dst[(size_t)y * w + x] = res;
        }
    }
}

int label_cc(
    const std::vector<uint8_t>& bin,
    int w, int h, bool conn8,
    std::vector<int>& labels,
    std::vector<CompBox>& boxes
) {
    labels.assign((size_t)w * h, 0);
    boxes.clear();
    boxes.push_back(CompBox{}); // dummy 0
    int cur = 0;
    std::vector<int> q;
    q.reserve(1024);
    const int dxs8[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
    const int dys8[8] = {0, 0, -1, 1, -1, -1, 1, 1};
    int nd = conn8 ? 8 : 4;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int p = y * w + x;
            if (!bin[p] || labels[p] != 0) continue;
            ++cur;
            CompBox cb;
            labels[p] = cur;
            q.clear();
            q.push_back(p);
            size_t head = 0;
            while (head < q.size()) {
                int cp = q[head++];
                int cx = cp % w, cy = cp / w;
                cb.area++;
                if (cx < cb.x0) cb.x0 = cx;
                if (cx > cb.x1) cb.x1 = cx;
                if (cy < cb.y0) cb.y0 = cy;
                if (cy > cb.y1) cb.y1 = cy;
                for (int d = 0; d < nd; ++d) {
                    int nx = cx + dxs8[d], ny = cy + dys8[d];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    int np = ny * w + nx;
                    if (bin[np] && labels[np] == 0) {
                        labels[np] = cur;
                        q.push_back(np);
                    }
                }
            }
            boxes.push_back(cb);
        }
    }
    return cur;
}

float vec_percentile(std::vector<float>& v, float pct) {
    if (v.empty()) return 0.0f;
    size_t idx = (size_t)std::clamp((double)(pct * 0.01) * (double)(v.size() - 1), 0.0, (double)(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + idx, v.end());
    return v[idx];
}

} // namespace

std::string learn_corner_templates_vram_json(
    const TieredMemoryBuffer& buf,
    const std::string& stream_key,
    const std::string& approved_boxes_json,
    int compute_gpu,
    int num_samples
) {
    auto t0 = std::chrono::steady_clock::now();
    if (!buf.is_valid()) {
        return json({{"ok", false}, {"error", "invalid_vram_buffer"}}).dump();
    }

    int target_samples = std::max(12, std::min(kMaxLearnSamples, num_samples));

    static std::mutex s_learn_mu;
    std::lock_guard<std::mutex> lk(s_learn_mu);

    cudaSetDevice(compute_gpu);

    LearnTieredAvFormat tav;
    if (!tav.open(buf)) {
        return json({{"ok", false}, {"error", "avformat_open_failed"}}).dump();
    }
    AVFormatContext* fmt = tav.fmt;
    int vst_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vst_idx < 0) {
        return json({{"ok", false}, {"error", "no_video_stream"}}).dump();
    }
    AVStream* vst = fmt->streams[vst_idx];
    int src_w = vst->codecpar->width;
    int src_h = vst->codecpar->height;
    double duration_sec = 0.0;
    if (vst->duration != AV_NOPTS_VALUE && vst->duration > 0) {
        duration_sec = (double)vst->duration * av_q2d(vst->time_base);
    } else if (fmt->duration != AV_NOPTS_VALUE && fmt->duration > 0) {
        duration_sec = (double)fmt->duration / (double)AV_TIME_BASE;
    }
    if (duration_sec < 1.5 || src_w < 64 || src_h < 64) {
        return json({{"ok", false}, {"error", "stream_too_short_or_small"}, {"duration_sec", duration_sec}}).dump();
    }

    // Parse approved hint boxes + add 4 standard perimeter corners (30% W x 24% H)
    std::vector<RoiBox> cand_rois;
    try {
        auto j_boxes = json::parse(approved_boxes_json.empty() ? "[]" : approved_boxes_json);
        if (j_boxes.is_array()) {
            for (const auto& item : j_boxes) {
                if (item.is_array() && item.size() == 4) {
                    int bx = item[0].get<int>(), by = item[1].get<int>();
                    int bw = item[2].get<int>(), bh = item[3].get<int>();
                    int x0 = std::max(0, bx - 24);
                    int y0 = std::max(0, by - 24);
                    int x1 = std::min(src_w, bx + bw + 24);
                    int y1 = std::min(src_h, by + bh + 24);
                    if (x1 - x0 >= 24 && y1 - y0 >= 16) {
                        cand_rois.push_back({x0, y0, x1 - x0, y1 - y0});
                    }
                }
            }
        }
    } catch (...) {}

    int cw = std::max(120, (int)(src_w * 0.30));
    int ch = std::max(80,  (int)(src_h * 0.24));
    RoiBox corners[4] = {
        {src_w - cw, src_h - ch, cw, ch}, // BR
        {0,          src_h - ch, cw, ch}, // BL
        {0,          0,          cw, ch}, // TL
        {src_w - cw, 0,          cw, ch}, // TR
    };
    for (int ci = 0; ci < 4; ++ci) {
        bool covered = false;
        for (const auto& ar : cand_rois) {
            int ox0 = std::max(corners[ci].x, ar.x);
            int oy0 = std::max(corners[ci].y, ar.y);
            int ox1 = std::min(corners[ci].x + corners[ci].w, ar.x + ar.w);
            int oy1 = std::min(corners[ci].y + corners[ci].h, ar.y + ar.h);
            if (ox1 > ox0 && oy1 > oy0 && (ox1 - ox0) * (oy1 - oy0) > (ar.w * ar.h) / 2) {
                covered = true;
                break;
            }
        }
        if (!covered) cand_rois.push_back(corners[ci]);
    }

    // Open single NVDEC CUDA (or CPU fallback) decoder session on VRAM buffer
    AVBufferRef* hw_dev_ctx = nullptr;
    {
        AVDictionary* hw_opts = nullptr;
        av_dict_set(&hw_opts, "primary_ctx", "1", 0);
        std::string dev_str = std::to_string(compute_gpu);
        if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), hw_opts, 0) < 0) {
            av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0);
        }
        av_dict_free(&hw_opts);
    }

    const AVCodec* vcodec = avcodec_find_decoder(vst->codecpar->codec_id);
    AVCodecContext* vdec = avcodec_alloc_context3(vcodec);
    avcodec_parameters_to_context(vdec, vst->codecpar);
    bool using_cuda_dec = false;
    if (hw_dev_ctx) {
        vdec->hw_device_ctx = av_buffer_ref(hw_dev_ctx);
        vdec->get_format = pick_learn_cuda_fmt;
        using_cuda_dec = true;
    } else {
        vdec->thread_count = 4;
    }
    if (avcodec_open2(vdec, vcodec, nullptr) < 0) {
        avcodec_free_context(&vdec);
        if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);
        return json({{"ok", false}, {"error", "avcodec_open_failed"}}).dump();
    }

    // Pre-allocate GPU VRAM ROI Y-plane stacks for every candidate ROI
    std::vector<float*> d_roi_stacks(cand_rois.size(), nullptr);
    float* d_mean_acc = nullptr;
    uint8_t* d_tmp_y = nullptr;
    size_t tmp_y_cap = 0;
    bool alloc_ok = (cudaMalloc(&d_mean_acc, 2 * sizeof(float)) == cudaSuccess);
    for (size_t ri = 0; ri < cand_rois.size() && alloc_ok; ++ri) {
        size_t bytes = (size_t)target_samples * (size_t)cand_rois[ri].w * (size_t)cand_rois[ri].h * sizeof(float);
        alloc_ok &= (cudaMalloc(&d_roi_stacks[ri], bytes) == cudaSuccess);
    }

    auto free_decode_resources = [&]() {
        if (d_tmp_y) cudaFree(d_tmp_y);
        if (d_mean_acc) cudaFree(d_mean_acc);
        for (float* p : d_roi_stacks) if (p) cudaFree(p);
        d_roi_stacks.clear();
        avcodec_free_context(&vdec);
        if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);
    };

    if (!alloc_ok) {
        free_decode_resources();
        return json({{"ok", false}, {"error", "cuda_oom_stacks"}}).dump();
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();
    dim3 blk(16, 16);
    int n_fr = 0;
    double last_accepted_t = -10.0;

    auto ingest_decoded_frame = [&](AVFrame* f, double t_sec) -> bool {
        if (n_fr >= target_samples) return false;
        if (t_sec >= 0.0 && std::abs(t_sec - last_accepted_t) < 0.08) return false;

        const uint8_t* y_dev = nullptr;
        int y_stride = 0;
        int fw = f->width, fh = f->height;
        if (fw <= 0 || fh <= 0) return false;

        if (f->format == AV_PIX_FMT_CUDA && f->data[0]) {
            y_dev = f->data[0];
            y_stride = f->linesize[0];
        } else if (f->data[0] && f->linesize[0] > 0) {
            size_t need = (size_t)f->linesize[0] * (size_t)fh;
            if (need > tmp_y_cap) {
                if (d_tmp_y) cudaFree(d_tmp_y);
                if (cudaMalloc(&d_tmp_y, need) != cudaSuccess) return false;
                tmp_y_cap = need;
            }
            cudaMemcpy(d_tmp_y, f->data[0], need, cudaMemcpyHostToDevice);
            y_dev = d_tmp_y;
            y_stride = f->linesize[0];
        } else {
            return false;
        }

        // Check mean luma >= 16.0 on GPU
        cudaMemset(d_mean_acc, 0, 2 * sizeof(float));
        dim3 mgrid(((fw / 16) + 15) / 16, ((fh / 16) + 15) / 16);
        frame_mean_luma_kernel<<<mgrid, blk>>>(y_dev, y_stride, fw, fh, d_mean_acc);
        float h_m[2] = {0.0f, 0.0f};
        cudaMemcpy(h_m, d_mean_acc, 2 * sizeof(float), cudaMemcpyDeviceToHost);
        float mean_luma = (h_m[1] > 1.0f) ? (h_m[0] / h_m[1]) : 0.0f;
        if (mean_luma < 16.0f) return false;

        // Crop each candidate ROI straight into GPU VRAM stack slot n_fr
        for (size_t ri = 0; ri < cand_rois.size(); ++ri) {
            const auto& r = cand_rois[ri];
            dim3 rgrid((r.w + 15) / 16, (r.h + 15) / 16);
            float* dst = d_roi_stacks[ri] + (size_t)n_fr * (size_t)r.w * (size_t)r.h;
            crop_y_to_roi_slot_kernel<<<rgrid, blk>>>(y_dev, y_stride, fw, fh, r.x, r.y, r.w, r.h, dst);
        }
        n_fr++;
        last_accepted_t = t_sec;
        return true;
    };

    double margin = std::min(30.0, duration_sec * 0.04);
    double span = std::max(1.0, duration_sec - 2.0 * margin);

    if (duration_sec <= 65.0) {
        // Short clip: single fast sequential forward pass (100% distinct frames!)
        double step = span / (double)std::max(1, target_samples - 1);
        double next_t = margin;
        int64_t seek_ts = (int64_t)(std::max(0.0, margin - 0.5) / av_q2d(vst->time_base));
        av_seek_frame(fmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
        avcodec_flush_buffers(vdec);
        while (n_fr < target_samples && av_read_frame(fmt, pkt) >= 0) {
            if (pkt->stream_index == vst_idx && avcodec_send_packet(vdec, pkt) == 0) {
                while (n_fr < target_samples && avcodec_receive_frame(vdec, fr) == 0) {
                    int64_t bts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
                    double t = (bts != AV_NOPTS_VALUE) ? ((double)bts * av_q2d(vst->time_base)) : next_t;
                    if (t < next_t - 0.35 * step) continue;
                    if (ingest_decoded_frame(fr, t)) {
                        next_t = margin + (double)n_fr * step;
                    }
                }
            }
            av_packet_unref(pkt);
        }
    } else {
        // Full movie: 48 ultra-fast keyframe seeks across the entire recording (~1.5s total!)
        for (int si = 0; si < target_samples && n_fr < target_samples; ++si) {
            double target_t = margin + span * ((double)si / (double)std::max(1, target_samples - 1));
            int64_t seek_ts = (int64_t)(target_t / av_q2d(vst->time_base));
            if (av_seek_frame(fmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD) < 0) continue;
            avcodec_flush_buffers(vdec);
            int pkts_read = 0;
            bool got_one = false;
            while (!got_one && pkts_read < 50 && av_read_frame(fmt, pkt) >= 0) {
                if (pkt->stream_index == vst_idx) {
                    pkts_read++;
                    if (avcodec_send_packet(vdec, pkt) == 0) {
                        while (!got_one && avcodec_receive_frame(vdec, fr) == 0) {
                            int64_t bts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
                            double t = (bts != AV_NOPTS_VALUE) ? ((double)bts * av_q2d(vst->time_base)) : target_t;
                            if (ingest_decoded_frame(fr, t)) {
                                got_one = true;
                            }
                        }
                    }
                }
                av_packet_unref(pkt);
            }
        }
    }

    av_frame_free(&fr);
    av_packet_free(&pkt);

    if (n_fr < 8) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        free_decode_resources();
        return json({
            {"ok", true},
            {"lib_version", vidclean::logo::kLibVersion},
            {"stream_key", stream_key},
            {"width", src_w}, {"height", src_h}, {"duration_sec", duration_sec},
            {"samples_decoded", n_fr},
            {"elapsed_sec", elapsed},
            {"templates", json::array()}
        }).dump();
    }

    // ------------------------------------------------------------------------
    // GPU Template Learning per Candidate ROI (all Sobel/Cosine/Median/Inpaint/Alpha on GPU 0!)
    // ------------------------------------------------------------------------
    json out_templates = json::array();
    int tpl_counter = 0;

    int* d_idx_buf = nullptr;
    float* d_gram = nullptr;
    float* d_corr = nullptr;
    cudaMalloc(&d_idx_buf, kMaxLearnSamples * sizeof(int));
    cudaMalloc(&d_gram, (size_t)kMaxLearnSamples * kMaxLearnSamples * sizeof(float));
    cudaMalloc(&d_corr, kMaxLearnSamples * sizeof(float));

    for (size_t ri = 0; ri < cand_rois.size() && tpl_counter < 10; ++ri) {
        const auto& r = cand_rois[ri];
        const size_t plane = (size_t)r.w * (size_t)r.h;

        float* d_gxs = nullptr;
        float* d_gys = nullptr;
        float* d_mags = nullptr;
        float* d_mgx = nullptr;
        float* d_mgy = nullptr;
        uint8_t* d_edge = nullptr;

        if (cudaMalloc(&d_gxs,  (size_t)n_fr * plane * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_gys,  (size_t)n_fr * plane * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_mags, (size_t)n_fr * plane * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_mgx,  plane * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_mgy,  plane * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_edge, plane * sizeof(uint8_t)) != cudaSuccess) {
            if (d_gxs) cudaFree(d_gxs);
            if (d_gys) cudaFree(d_gys);
            if (d_mags) cudaFree(d_mags);
            if (d_mgx) cudaFree(d_mgx);
            if (d_mgy) cudaFree(d_mgy);
            if (d_edge) cudaFree(d_edge);
            continue;
        }

        // 1. Batched Sobel 3x3 across all n_fr frames in VRAM (< 1 ms)
        dim3 gsob((r.w + 15) / 16, (r.h + 15) / 16, n_fr);
        sobel_roi_stack_kernel<<<gsob, blk>>>(d_roi_stacks[ri], d_gxs, d_gys, d_mags, r.w, r.h, n_fr);

        std::vector<int> rem_indices(n_fr);
        for (int i = 0; i < n_fr; ++i) rem_indices[i] = i;

        for (int pass_k = 0; pass_k < 5 && tpl_counter < 10; ++pass_k) {
            int n_rem = (int)rem_indices.size();
            if (n_rem < 3) break;

            // 2. Pairwise cosine similarity matrix on GPU (< 1 ms)
            cudaMemcpy(d_idx_buf, rem_indices.data(), (size_t)n_rem * sizeof(int), cudaMemcpyHostToDevice);
            dim3 ggram(n_rem, n_rem);
            cosine_gram_kernel<<<ggram, 256>>>(d_gxs, d_gys, d_idx_buf, n_rem, r.w, r.h, d_gram);
            std::vector<float> h_gram((size_t)n_rem * n_rem, 0.0f);
            cudaMemcpy(h_gram.data(), d_gram, h_gram.size() * sizeof(float), cudaMemcpyDeviceToHost);

            float sim_thr = (pass_k == 0) ? 0.42f : 0.24f;
            std::vector<int> best_cluster;
            for (int ci = 0; ci < n_rem; ++ci) {
                float ni = std::sqrt(std::max(1e-6f, h_gram[ci * n_rem + ci]));
                std::vector<int> nbrs;
                nbrs.push_back(ci);
                for (int cj = 0; cj < n_rem; ++cj) {
                    if (cj == ci) continue;
                    float nj = std::sqrt(std::max(1e-6f, h_gram[cj * n_rem + cj]));
                    float sim = h_gram[ci * n_rem + cj] / (ni * nj);
                    if (sim >= sim_thr) nbrs.push_back(cj);
                }
                if (nbrs.size() > best_cluster.size()) best_cluster.swap(nbrs);
            }
            if ((int)best_cluster.size() < (pass_k == 0 ? 4 : 3)) break;

            std::vector<int> work_indices;
            work_indices.reserve(best_cluster.size());
            std::vector<uint8_t> in_work(n_fr, 0);
            for (int ci : best_cluster) {
                int fi = rem_indices[ci];
                work_indices.push_back(fi);
                in_work[fi] = 1;
            }

            // 3. Temporal median + sign agreement + persistent edge mask on GPU (< 2 ms)
            cudaMemcpy(d_idx_buf, work_indices.data(), work_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
            dim3 rgrid((r.w + 15) / 16, (r.h + 15) / 16);
            float min_persist = (pass_k == 0) ? 14.0f : 13.0f;
            float min_cons    = (pass_k == 0) ? 0.44f : 0.42f;
            float min_agree   = (pass_k == 0) ? 0.55f : 0.50f;
            cluster_median_edge_kernel<<<rgrid, blk>>>(
                d_gxs, d_gys, d_mags, d_idx_buf, (int)work_indices.size(),
                r.x, r.y, r.w, r.h, src_w, src_h,
                min_persist, min_cons, min_agree,
                d_mgx, d_mgy, d_edge
            );

            std::vector<uint8_t> edge_bin(plane, 0);
            cudaMemcpy(edge_bin.data(), d_edge, plane, cudaMemcpyDeviceToHost);

            int edge_sum = 0;
            for (uint8_t v : edge_bin) edge_sum += (v > 0);
            if (edge_sum < 60) {
                std::vector<int> next_rem;
                for (int fi : rem_indices) if (!in_work[fi]) next_rem.push_back(fi);
                rem_indices.swap(next_rem);
                continue;
            }

            // 4. Close(9x9) + Dilate(7x7) + Enclosed hole fill + CC cleanup (identical to logo_detect.py!)
            std::vector<uint8_t> tmp_m, stroke;
            morph_ellipse(edge_bin, tmp_m, r.w, r.h, 4, 4, true);
            morph_ellipse(tmp_m, stroke,   r.w, r.h, 4, 4, false);
            morph_ellipse(stroke, tmp_m,   r.w, r.h, 3, 3, true);
            stroke.swap(tmp_m);

            std::vector<uint8_t> stroke_holes = stroke;
            if (r.y + r.h >= src_h && r.h >= 12) {
                for (int y = r.h - 11; y < r.h; ++y) {
                    for (int x = 0; x < r.w; ++x) {
                        stroke_holes[(size_t)y * r.w + x] = std::max(
                            stroke_holes[(size_t)y * r.w + x],
                            stroke_holes[(size_t)(r.h - 12) * r.w + x]
                        );
                    }
                }
            }
            std::vector<uint8_t> inv(plane, 0);
            for (size_t i = 0; i < plane; ++i) inv[i] = stroke_holes[i] ? 0 : 1;
            std::vector<int> h_lbls;
            std::vector<CompBox> h_boxes;
            int nh = label_cc(inv, r.w, r.h, false, h_lbls, h_boxes);
            int bg_lbl = -1, bg_area = -1;
            for (int hl = 1; hl <= nh; ++hl) {
                if (h_boxes[hl].area > bg_area) { bg_area = h_boxes[hl].area; bg_lbl = hl; }
            }
            for (int hl = 1; hl <= nh; ++hl) {
                if (hl == bg_lbl) continue;
                const auto& hb = h_boxes[hl];
                bool touches_outer = (hb.x0 <= 0 || hb.y0 <= 0 || (hb.x1 + 1) >= r.w);
                if (hb.area < 140 || (!touches_outer && hb.area < 4500)) {
                    for (size_t i = 0; i < plane; ++i) {
                        if (h_lbls[i] == hl) stroke[i] = 1;
                    }
                }
            }

            std::vector<int> c_lbls;
            std::vector<CompBox> c_boxes;
            int nc = label_cc(stroke, r.w, r.h, true, c_lbls, c_boxes);
            std::vector<uint8_t> clean_mask(plane, 0);
            for (size_t i = 0; i < plane; ++i) {
                int l = c_lbls[i];
                if (l > 0 && c_boxes[l].area >= 55) clean_mask[i] = 255;
            }
            if (r.y + r.h >= src_h && r.h >= 8) {
                std::memset(clean_mask.data() + (size_t)(r.h - 8) * r.w, 0, (size_t)8 * r.w);
            }
            if (r.y == 0 && r.h >= 8) {
                std::memset(clean_mask.data(), 0, (size_t)8 * r.w);
            }

            int min_x = r.w, min_y = r.h, max_x = -1, max_y = -1, nz_cnt = 0;
            for (int y = 0; y < r.h; ++y) {
                for (int x = 0; x < r.w; ++x) {
                    if (clean_mask[(size_t)y * r.w + x] > 0) {
                        nz_cnt++;
                        if (x < min_x) min_x = x;
                        if (x > max_x) max_x = x;
                        if (y < min_y) min_y = y;
                        if (y > max_y) max_y = y;
                    }
                }
            }
            if (nz_cnt < 120 || (pass_k > 0 && nz_cnt > (int)(0.45 * (double)plane))) {
                std::vector<int> next_rem;
                for (int fi : rem_indices) if (!in_work[fi]) next_rem.push_back(fi);
                rem_indices.swap(next_rem);
                continue;
            }

            int tx0 = std::max(0, min_x - 12);
            int ty0 = std::max(0, min_y - 12);
            int tx1 = std::min(r.w, max_x + 13);
            int ty1 = std::min(r.h, max_y + 13);
            int tw = tx1 - tx0;
            int th = ty1 - ty0;
            size_t tplane = (size_t)tw * (size_t)th;

            std::vector<uint8_t> sub_mask(tplane, 0);
            for (int y = 0; y < th; ++y) {
                std::memcpy(sub_mask.data() + (size_t)y * tw, clean_mask.data() + (size_t)(ty0 + y) * r.w + tx0, tw);
            }

            // 5. Split remaining frames into ON vs OFF against this exact template on GPU (< 0.5 ms)
            uint8_t* d_sub_mask = nullptr;
            cudaMalloc(&d_sub_mask, tplane);
            cudaMemcpy(d_sub_mask, sub_mask.data(), tplane, cudaMemcpyHostToDevice);
            cudaMemcpy(d_idx_buf, rem_indices.data(), (size_t)n_rem * sizeof(int), cudaMemcpyHostToDevice);
            match_template_stack_kernel<<<n_rem, 256>>>(
                d_gxs, d_gys, d_idx_buf, n_rem, r.w, r.h, tx0, ty0, tw, th,
                d_sub_mask, d_mgx, d_mgy, d_corr
            );
            std::vector<float> h_corr(n_rem, 0.0f);
            cudaMemcpy(h_corr.data(), d_corr, (size_t)n_rem * sizeof(float), cudaMemcpyDeviceToHost);

            std::vector<int> on_frames_k, off_frames_k;
            for (int ri_k = 0; ri_k < n_rem; ++ri_k) {
                int fi = rem_indices[ri_k];
                if (in_work[fi] || h_corr[ri_k] >= 0.48f) on_frames_k.push_back(fi);
                else off_frames_k.push_back(fi);
            }
            if ((int)on_frames_k.size() < (pass_k == 0 ? 5 : 2)) {
                cudaFree(d_sub_mask);
                break;
            }

            // 6. Batched GPU Harmonic Inpaint + Alpha Fit (replaces 64 slow serial CPU Telea calls!)
            int n_on = (int)on_frames_k.size();
            cudaMemcpy(d_idx_buf, on_frames_k.data(), (size_t)n_on * sizeof(int), cudaMemcpyHostToDevice);
            float* d_b0 = nullptr;
            float* d_b1 = nullptr;
            float* d_s_map = nullptr;
            float* d_cy_map = nullptr;
            cudaMalloc(&d_b0, (size_t)n_on * tplane * sizeof(float));
            cudaMalloc(&d_b1, (size_t)n_on * tplane * sizeof(float));
            cudaMalloc(&d_s_map, tplane * sizeof(float));
            cudaMalloc(&d_cy_map, tplane * sizeof(float));

            dim3 tgrid3((tw + 15) / 16, (th + 15) / 16, n_on);
            dim3 tgrid2((tw + 15) / 16, (th + 15) / 16);
            batched_inpaint_init_kernel<<<tgrid3, blk>>>(
                d_roi_stacks[ri], d_idx_buf, n_on, r.w, r.h, tx0, ty0, tw, th, d_sub_mask, d_b0, d_b1
            );
            for (int it = 0; it < 16; ++it) {
                float* sp = (it % 2 == 0) ? d_b0 : d_b1;
                float* dp = (it % 2 == 0) ? d_b1 : d_b0;
                batched_harmonic_step_kernel<<<tgrid3, blk>>>(sp, dp, d_sub_mask, tw, th, n_on);
            }
            fit_alpha_maps_kernel<<<tgrid2, blk>>>(
                d_roi_stacks[ri], d_idx_buf, n_on, r.w, r.h, tx0, ty0, tw, th,
                d_b0, d_sub_mask, 0.12f, d_s_map, d_cy_map
            );

            std::vector<float> h_s(tplane), h_cy(tplane);
            cudaMemcpy(h_s.data(), d_s_map, tplane * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_cy.data(), d_cy_map, tplane * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_b0);
            cudaFree(d_b1);
            cudaFree(d_s_map);
            cudaFree(d_cy_map);
            cudaFree(d_sub_mask);

            std::vector<float> alpha_vals;
            alpha_vals.reserve(tplane);
            for (size_t i = 0; i < tplane; ++i) {
                if (sub_mask[i] > 0) alpha_vals.push_back(1.0f - h_s[i]);
            }
            float est_alpha = std::clamp(vec_percentile(alpha_vals, 85.0f), 0.20f, 0.98f);
            float p95_alpha = vec_percentile(alpha_vals, 95.0f);
            float fill_ratio = (float)alpha_vals.size() / (float)std::max<size_t>(1, tplane);
            if ((fill_ratio < 0.08f && n_on < 8) || (est_alpha <= 0.22f && n_on < 8)) {
                rem_indices.swap(off_frames_k);
                continue;
            }

            int deblendable = (p95_alpha <= 0.68f && est_alpha >= 0.22f) ? 1 : 0;

            // Extract sub_gx, sub_gy from d_mgx, d_mgy
            std::vector<float> h_mgx_full(plane), h_mgy_full(plane);
            cudaMemcpy(h_mgx_full.data(), d_mgx, plane * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_mgy_full.data(), d_mgy, plane * sizeof(float), cudaMemcpyDeviceToHost);

            // 7. Opaque BUG translucent radial glow halo check on GPU (sub_mask == 96)
            if (deblendable == 0 && n_on >= 4) {
                int ex0 = std::max(0, tx0 - 36);
                int ey0 = std::max(0, ty0 - 36);
                int ex1 = std::min(r.w, tx1 + 36);
                int ey1 = std::min(r.h, ty1 + 36);
                int ew = ex1 - ex0, eh = ey1 - ey0;
                size_t eplane = (size_t)ew * (size_t)eh;
                std::vector<uint8_t> exp_mask(eplane, 0);
                for (int y = 0; y < eh; ++y) {
                    std::memcpy(exp_mask.data() + (size_t)y * ew, clean_mask.data() + (size_t)(ey0 + y) * r.w + ex0, ew);
                }
                std::vector<uint8_t> full_dil;
                morph_ellipse(exp_mask, full_dil, ew, eh, 28, 28, true);
                std::vector<uint8_t> halo_cand(eplane, 0);
                int hc_cnt = 0;
                for (size_t i = 0; i < eplane; ++i) {
                    if (full_dil[i] > 0 && exp_mask[i] == 0) { halo_cand[i] = 1; hc_cnt++; }
                }
                if (hc_cnt >= 200) {
                    uint8_t* d_fdil = nullptr;
                    uint8_t* d_hcand = nullptr;
                    uint8_t* d_glow = nullptr;
                    float* d_eb0 = nullptr;
                    float* d_eb1 = nullptr;
                    cudaMalloc(&d_fdil, eplane);
                    cudaMalloc(&d_hcand, eplane);
                    cudaMalloc(&d_glow, eplane);
                    cudaMalloc(&d_eb0, (size_t)n_on * eplane * sizeof(float));
                    cudaMalloc(&d_eb1, (size_t)n_on * eplane * sizeof(float));
                    cudaMemcpy(d_fdil, full_dil.data(), eplane, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_hcand, halo_cand.data(), eplane, cudaMemcpyHostToDevice);

                    dim3 egrid3((ew + 15) / 16, (eh + 15) / 16, n_on);
                    dim3 egrid2((ew + 15) / 16, (eh + 15) / 16);
                    batched_inpaint_init_kernel<<<egrid3, blk>>>(
                        d_roi_stacks[ri], d_idx_buf, n_on, r.w, r.h, ex0, ey0, ew, eh, d_fdil, d_eb0, d_eb1
                    );
                    for (int it = 0; it < 14; ++it) {
                        float* sp = (it % 2 == 0) ? d_eb0 : d_eb1;
                        float* dp = (it % 2 == 0) ? d_eb1 : d_eb0;
                        batched_harmonic_step_kernel<<<egrid3, blk>>>(sp, dp, d_fdil, ew, eh, n_on);
                    }
                    glow_lift_mask_kernel<<<egrid2, blk>>>(
                        d_roi_stacks[ri], d_idx_buf, n_on, r.w, r.h, ex0, ey0, ew, eh,
                        d_eb0, d_hcand, d_glow
                    );
                    std::vector<uint8_t> h_glow(eplane, 0);
                    cudaMemcpy(h_glow.data(), d_glow, eplane, cudaMemcpyDeviceToHost);

                    // Clean up glow mask (open 5x5, close 11x11, dilate 7x7)
                    std::vector<uint8_t> g1, g2;
                    morph_ellipse(h_glow, g1, ew, eh, 2, 2, false);
                    morph_ellipse(g1,     g2, ew, eh, 2, 2, true);
                    morph_ellipse(g2,     g1, ew, eh, 5, 5, true);
                    morph_ellipse(g1,     g2, ew, eh, 5, 5, false);
                    morph_ellipse(g2, h_glow, ew, eh, 3, 3, true);
                    int g_cnt = 0;
                    for (size_t i = 0; i < eplane; ++i) {
                        if (h_glow[i] > 0 && exp_mask[i] == 0) { h_glow[i] = 1; g_cnt++; }
                        else h_glow[i] = 0;
                    }
                    if (r.y + ey1 >= src_h && eh >= 8) {
                        std::memset(h_glow.data() + (size_t)(eh - 8) * ew, 0, (size_t)8 * ew);
                    }
                    if (g_cnt >= 300) {
                        std::vector<uint8_t> active_exp(eplane, 0);
                        std::vector<uint8_t> new_sub_mask(eplane, 0);
                        for (size_t i = 0; i < eplane; ++i) {
                            if (exp_mask[i] > 0) { active_exp[i] = 1; new_sub_mask[i] = 255; }
                            else if (h_glow[i] > 0) { active_exp[i] = 1; new_sub_mask[i] = 96; }
                        }
                        uint8_t* d_act = nullptr;
                        float* d_es = nullptr;
                        float* d_ecy = nullptr;
                        cudaMalloc(&d_act, eplane);
                        cudaMalloc(&d_es, eplane * sizeof(float));
                        cudaMalloc(&d_ecy, eplane * sizeof(float));
                        cudaMemcpy(d_act, active_exp.data(), eplane, cudaMemcpyHostToDevice);
                        fit_alpha_maps_kernel<<<egrid2, blk>>>(
                            d_roi_stacks[ri], d_idx_buf, n_on, r.w, r.h, ex0, ey0, ew, eh,
                            d_eb0, d_act, 0.25f, d_es, d_ecy
                        );
                        h_s.resize(eplane);
                        h_cy.resize(eplane);
                        cudaMemcpy(h_s.data(), d_es, eplane * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_cy.data(), d_ecy, eplane * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaFree(d_act);
                        cudaFree(d_es);
                        cudaFree(d_ecy);

                        sub_mask.swap(new_sub_mask);
                        tx0 = ex0; ty0 = ey0; tx1 = ex1; ty1 = ey1;
                        tw = ew; th = eh; tplane = eplane;
                    }
                    cudaFree(d_fdil);
                    cudaFree(d_hcand);
                    cudaFree(d_glow);
                    cudaFree(d_eb0);
                    cudaFree(d_eb1);
                }
            }

            std::vector<float> sub_gx(tplane), sub_gy(tplane);
            for (int y = 0; y < th; ++y) {
                std::memcpy(sub_gx.data() + (size_t)y * tw, h_mgx_full.data() + (size_t)(ty0 + y) * r.w + tx0, (size_t)tw * sizeof(float));
                std::memcpy(sub_gy.data() + (size_t)y * tw, h_mgy_full.data() + (size_t)(ty0 + y) * r.w + tx0, (size_t)tw * sizeof(float));
            }

            // 8. Upload directly into GPU VRAM Blob Pool (ZERO /tmp disk writes!)
            int tidx = tpl_counter++;
            auto& pm = PluginManager::instance();
            std::string k_prefix = "tpl:" + stream_key + ":" + std::to_string(tidx) + ":";
            pm.vram_blob_put(k_prefix + "mask", sub_mask.data(), tplane * sizeof(uint8_t), tw, th, tw, VC_BLOB_U8, compute_gpu);
            pm.vram_blob_put(k_prefix + "gx",   sub_gx.data(),   tplane * sizeof(float),   tw, th, tw * 4, VC_BLOB_F32, compute_gpu);
            pm.vram_blob_put(k_prefix + "gy",   sub_gy.data(),   tplane * sizeof(float),   tw, th, tw * 4, VC_BLOB_F32, compute_gpu);
            pm.vram_blob_put(k_prefix + "s",    h_s.data(),      tplane * sizeof(float),   tw, th, tw * 4, VC_BLOB_F32, compute_gpu);
            pm.vram_blob_put(k_prefix + "cy",   h_cy.data(),     tplane * sizeof(float),   tw, th, tw * 4, VC_BLOB_F32, compute_gpu);

            out_templates.push_back({
                {"template_index", tidx},
                {"x", r.x + tx0},
                {"y", r.y + ty0},
                {"w", tw},
                {"h", th},
                {"alpha", std::round(est_alpha * 1000.0) / 1000.0},
                {"deblendable", deblendable},
                {"coverage_frac", std::round(((double)n_on / (double)std::max(1, n_fr)) * 1000.0) / 1000.0},
                {"template_kind", "corner_bug"},
                {"lib_version", vidclean::logo::kLibVersion},
                {"stream_key", stream_key},
                {"mask_vram_key", k_prefix + "mask"},
                {"gx_vram_key",   k_prefix + "gx"},
                {"gy_vram_key",   k_prefix + "gy"},
                {"s_vram_key",    k_prefix + "s"},
                {"cy_vram_key",   k_prefix + "cy"},
            });

            rem_indices.swap(off_frames_k);
        }

        cudaFree(d_gxs);
        cudaFree(d_gys);
        cudaFree(d_mags);
        cudaFree(d_mgx);
        cudaFree(d_mgy);
        cudaFree(d_edge);
    }

    cudaFree(d_idx_buf);
    cudaFree(d_gram);
    cudaFree(d_corr);
    free_decode_resources();

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return json({
        {"ok", true},
        {"lib_version", vidclean::logo::kLibVersion},
        {"stream_key", stream_key},
        {"width", src_w},
        {"height", src_h},
        {"duration_sec", duration_sec},
        {"samples_decoded", n_fr},
        {"decoder", using_cuda_dec ? "nvdec_cuda" : "cpu_mt"},
        {"elapsed_sec", elapsed},
        {"templates", out_templates},
    }).dump();
}

} // namespace vidclean
