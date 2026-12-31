#include "vidclean/commercial_kernels.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include "vidclean/logo_match.cuh"

namespace vidclean {

namespace {

constexpr int kCornerW = 128;
constexpr int kCornerH = 96;
constexpr int kCornerPixels = kCornerW * kCornerH;
constexpr int kThumbW = 64;
constexpr int kThumbH = 36;
constexpr int kThumbPixels = kThumbW * kThumbH;
constexpr int kMaxBatch = 64;
constexpr int kMetricStride = 11; // 0=blk, 1=luma, 2=lbox, 3..6=bug_corr[4], 7=tl_edge, 8=scene_diff, 9=hist_diff, 10=tl_static

// Compute Sobel gradient magnitude in a 128x96 corner ROI (20% width x 16% height of frame)
__device__ __forceinline__ float corner_sobel_mag(
    const uint8_t* __restrict__ frame,
    int w, int h, int corner_idx, int cx, int cy
) {
    // Corner box: 20% width, 16% height (inset 1% from border to avoid overscan edge noise)
    int roi_w = max(32, (int)(w * 0.20f));
    int roi_h = max(24, (int)(h * 0.16f));
    int ox = (corner_idx == 1 || corner_idx == 3) ? (w - roi_w - max(2, w / 100)) : max(2, w / 100);
    int oy = (corner_idx == 2 || corner_idx == 3) ? (h - roi_h - max(2, h / 100)) : max(2, h / 100);

    float fx = ox + (cx + 0.5f) * ((float)roi_w / (float)kCornerW);
    float fy = oy + (cy + 0.5f) * ((float)roi_h / (float)kCornerH);
    int x = max(1, min(w - 2, (int)fx));
    int y = max(1, min(h - 2, (int)fy));

    float tl = frame[(y - 1) * w + (x - 1)];
    float tc = frame[(y - 1) * w + x];
    float tr = frame[(y - 1) * w + (x + 1)];
    float ml = frame[y * w + (x - 1)];
    float mr = frame[y * w + (x + 1)];
    float bl = frame[(y + 1) * w + (x - 1)];
    float bc = frame[(y + 1) * w + x];
    float br = frame[(y + 1) * w + (x + 1)];

    float gx = -tl + tr - 2.0f * ml + 2.0f * mr - bl + br;
    float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
    return sqrtf(gx * gx + gy * gy) * 0.25f;
}

// Kernel 1: Learn persistent network BUG Sobel edge template across N spread-out frames
__global__ void learn_bug_templates_kernel(
    const uint8_t* __restrict__ frames_y,
    int n_frames,
    int w,
    int h,
    float* __restrict__ templates_out // [4, kCornerPixels]
) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int corner = blockIdx.y;
    if (p_idx >= kCornerPixels || corner >= 4) return;

    int cx = p_idx % kCornerW;
    int cy = p_idx / kCornerW;
    size_t frame_sz = (size_t)w * (size_t)h;

    int hits = 0;
    float mag_sum = 0.0f;
    for (int f = 0; f < n_frames; ++f) {
        const uint8_t* fy = frames_y + (size_t)f * frame_sz;
        float m = corner_sobel_mag(fy, w, h, corner, cx, cy);
        if (m > 18.0f) {
            hits++;
            mag_sum += m;
        }
    }
    float persist = (float)hits / (float)max(1, n_frames);
    // Keep only edges present in >= 42% of spread-out frames (filters out moving movie scenes,
    // isolates persistent corner network watermarks like "Family." or "Hallmark"!)
    float val = (persist >= 0.42f) ? (persist * (mag_sum / (float)max(1, hits))) : 0.0f;
    templates_out[corner * kCornerPixels + p_idx] = val;
}

// Kernel 2: Compute 4-corner BUG template L2 norm & active pixel count
__global__ void bug_template_stats_kernel(
    const float* __restrict__ templates_in,
    float* __restrict__ norms_out,       // [4]
    float* __restrict__ active_frac_out  // [4]
) {
    int corner = blockIdx.x;
    if (corner >= 4) return;
    __shared__ float s_norm[256];
    __shared__ float s_act[256];

    float loc_n = 0.0f;
    float loc_a = 0.0f;
    const float* tpl = templates_in + corner * kCornerPixels;
    for (int i = threadIdx.x; i < kCornerPixels; i += blockDim.x) {
        float v = tpl[i];
        loc_n += v * v;
        if (v > 1.0f) loc_a += 1.0f;
    }
    s_norm[threadIdx.x] = loc_n;
    s_act[threadIdx.x] = loc_a;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_norm[threadIdx.x] += s_norm[threadIdx.x + s];
            s_act[threadIdx.x] += s_act[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        norms_out[corner] = sqrtf(s_norm[0]);
        active_frac_out[corner] = s_act[0] / (float)kCornerPixels;
    }
}

// Kernel 3: Batched GPU video commercial signal extractor (1 block per frame per corner/global)
// Computes black_score, luma_mean, letterbox_score, 16-bin luma histogram, and 64x36 thumbnail
__global__ void extract_video_global_kernel(
    const uint8_t* __restrict__ batch_y,
    int n_frames,
    int w,
    int h,
    float* __restrict__ metrics_out,  // [n_frames, 8]: 0=black, 1=luma, 2=letterbox, 3..6=bug_corr[4]
    uint8_t* __restrict__ thumbs_out, // [n_frames, 64*36]
    float* __restrict__ hists_out     // [n_frames, 16]
) {
    int f = blockIdx.x;
    if (f >= n_frames) return;
    const uint8_t* fy = batch_y + (size_t)f * (size_t)w * (size_t)h;

    __shared__ float s_black[256];
    __shared__ float s_luma[256];
    __shared__ float s_bar[256];
    __shared__ float s_mid[256];
    __shared__ unsigned int s_hist[16];

    if (threadIdx.x < 16) s_hist[threadIdx.x] = 0;
    __syncthreads();

    // Stride-4 sampling over 1080p gives ~130k pixels/frame -> ultra-fast + exact statistics
    int step = 4;
    int gw = w / step;
    int gh = h / step;
    int total_pts = gw * gh;

    float loc_blk = 0.0f;
    float loc_lum = 0.0f;
    float loc_bar = 0.0f;
    float loc_mid = 0.0f;
    int top_bar_y = (int)(gh * 0.11f);
    int bot_bar_y = (int)(gh * 0.89f);

    for (int idx = threadIdx.x; idx < total_pts; idx += blockDim.x) {
        int gx = idx % gw;
        int gy = idx / gw;
        uint8_t v = fy[(gy * step) * w + (gx * step)];
        loc_lum += (float)v;
        if (v < 24) loc_blk += 1.0f;
        if (gy < top_bar_y || gy >= bot_bar_y) {
            if (v < 24) loc_bar += 1.0f;
        } else {
            if (v >= 28) loc_mid += 1.0f;
        }
        atomicAdd(&s_hist[v >> 4], 1u);
    }

    s_black[threadIdx.x] = loc_blk;
    s_luma[threadIdx.x] = loc_lum;
    s_bar[threadIdx.x] = loc_bar;
    s_mid[threadIdx.x] = loc_mid;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_black[threadIdx.x] += s_black[threadIdx.x + s];
            s_luma[threadIdx.x] += s_luma[threadIdx.x + s];
            s_bar[threadIdx.x] += s_bar[threadIdx.x + s];
            s_mid[threadIdx.x] += s_mid[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float inv_n = 1.0f / (float)max(1, total_pts);
        float bar_pts = (float)max(1, (top_bar_y + (gh - bot_bar_y)) * gw);
        float mid_pts = (float)max(1, total_pts - (int)bar_pts);
        float bar_black_frac = s_bar[0] / bar_pts;
        float mid_lit_frac = s_mid[0] / mid_pts;
        metrics_out[f * kMetricStride + 0] = s_black[0] * inv_n;
        metrics_out[f * kMetricStride + 1] = s_luma[0] * inv_n;
        metrics_out[f * kMetricStride + 2] = (bar_black_frac > 0.85f && mid_lit_frac > 0.25f) ? bar_black_frac : 0.0f;
    }

    if (threadIdx.x < 16) {
        hists_out[f * 16 + threadIdx.x] = (float)s_hist[threadIdx.x] / (float)max(1, total_pts);
    }

    // Also generate 64x36 downsampled luma thumbnail for instant scene-cut detection
    uint8_t* th_dst = thumbs_out + f * kThumbPixels;
    for (int ti = threadIdx.x; ti < kThumbPixels; ti += blockDim.x) {
        int tx = ti % kThumbW;
        int ty = ti / kThumbW;
        int sx = (int)((tx + 0.5f) * ((float)w / (float)kThumbW));
        int sy = (int)((ty + 0.5f) * ((float)h / (float)kThumbH));
        th_dst[ti] = fy[min(h - 1, sy) * w + min(w - 1, sx)];
    }
}

// Kernel 4: Batched 4-corner Sobel BUG Normalized Cross-Correlation (NCC) + top_left rating-box edge density on GPU
__global__ void extract_bug_ncc_kernel(
    const uint8_t* __restrict__ batch_y,
    int n_frames,
    int w,
    int h,
    const float* __restrict__ templates_in, // [4, kCornerPixels]
    const float* __restrict__ tpl_norms,    // [4]
    float* __restrict__ metrics_out         // [n_frames, 8], writes slots 3..6 (+ slot 7 = top_left_edge_density)
) {
    int f = blockIdx.x;
    int corner = blockIdx.y;
    if (f >= n_frames || corner >= 4) return;

    float t_norm = tpl_norms[corner];
    const uint8_t* fy = batch_y + (size_t)f * (size_t)w * (size_t)h;
    const float* tpl = templates_in + corner * kCornerPixels;

    __shared__ float s_dot[256];
    __shared__ float s_en[256];
    __shared__ float s_tl_hi[256];

    float loc_dot = 0.0f;
    float loc_en = 0.0f;
    float loc_tl_hi = 0.0f;

    if (t_norm < 1e-3f && corner != 0) {
        if (threadIdx.x == 0) metrics_out[f * kMetricStride + 3 + corner] = 0.0f;
        return;
    }

    for (int i = threadIdx.x; i < kCornerPixels; i += blockDim.x) {
        float tv = (t_norm >= 1e-3f) ? tpl[i] : 0.0f;
        if (tv <= 0.0f && corner != 0) continue; // Sparse masked correlation for non-TL corners
        int cx = i % kCornerW;
        int cy = i / kCornerW;
        float fm = corner_sobel_mag(fy, w, h, corner, cx, cy);
        if (corner == 0 && fm > 28.0f) {
            loc_tl_hi += 1.0f; // Crisp high-contrast edge pixel (TV-G / TV-PG / TV-14 rating box)
        }
        if (tv > 0.0f) {
            loc_dot += fm * tv;
            loc_en += fm * fm;
        }
    }
    s_dot[threadIdx.x] = loc_dot;
    s_en[threadIdx.x] = loc_en;
    s_tl_hi[threadIdx.x] = loc_tl_hi;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
            s_en[threadIdx.x] += s_en[threadIdx.x + s];
            s_tl_hi[threadIdx.x] += s_tl_hi[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (t_norm >= 1e-3f) {
            float denom = sqrtf(s_en[0]) * t_norm + 1e-6f;
            float ncc = s_dot[0] / denom;
            float mag_ratio = fminf(1.0f, sqrtf(s_en[0]) / (t_norm * 0.65f + 1e-6f));
            metrics_out[f * kMetricStride + 3 + corner] = fmaxf(0.0f, fminf(1.0f, ncc * mag_ratio));
        } else {
            metrics_out[f * kMetricStride + 3 + corner] = 0.0f;
        }
        if (corner == 0) {
            metrics_out[f * kMetricStride + 7] = s_tl_hi[0] / (float)kCornerPixels;
        }
    }
}

// Kernel 4b: GPU Temporal Diffs (scene_diff, hist_diff, top_left_static) entirely in VRAM — zero D2H thumbnail copies!
__global__ void compute_temporal_diffs_kernel(
    const uint8_t* __restrict__ thumbs,     // [n_frames, kThumbPixels]
    const float* __restrict__ hists,        // [n_frames, 16]
    const uint8_t* __restrict__ prev_thumb, // [kThumbPixels]
    const float* __restrict__ prev_hist,    // [16]
    int n_frames,
    int has_prev,
    float* __restrict__ metrics_out         // [n_frames, kMetricStride], writes slots 8, 9, 10
) {
    int f = blockIdx.x;
    if (f >= n_frames) return;

    if (f == 0 && !has_prev) {
        if (threadIdx.x == 0) {
            metrics_out[f * kMetricStride + 8] = 0.0f;
            metrics_out[f * kMetricStride + 9] = 0.0f;
            metrics_out[f * kMetricStride + 10] = 0.0f;
        }
        return;
    }

    const uint8_t* cur_th = thumbs + f * kThumbPixels;
    const uint8_t* pre_th = (f == 0) ? prev_thumb : (thumbs + (f - 1) * kThumbPixels);
    const float* cur_hi = hists + f * 16;
    const float* pre_hi = (f == 0) ? prev_hist : (hists + (f - 1) * 16);

    __shared__ float s_l1[256];
    __shared__ float s_tl_l1[256];
    __shared__ float s_hl1[16];

    float loc_l1 = 0.0f;
    float loc_tl = 0.0f;
    for (int p = threadIdx.x; p < kThumbPixels; p += blockDim.x) {
        float d = fabsf((float)cur_th[p] - (float)pre_th[p]);
        loc_l1 += d;
        int tx = p % kThumbW;
        int ty = p / kThumbW;
        if (tx < 13 && ty < 7) loc_tl += d;
    }
    s_l1[threadIdx.x] = loc_l1;
    s_tl_l1[threadIdx.x] = loc_tl;
    if (threadIdx.x < 16) {
        s_hl1[threadIdx.x] = fabsf(cur_hi[threadIdx.x] - pre_hi[threadIdx.x]);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_l1[threadIdx.x] += s_l1[threadIdx.x + s];
            s_tl_l1[threadIdx.x] += s_tl_l1[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float hsum = 0.0f;
        for (int b = 0; b < 16; ++b) hsum += s_hl1[b];
        float main_mean = s_l1[0] / (float)kThumbPixels;
        float tl_mean = s_tl_l1[0] / 91.0f; // 13 * 7
        metrics_out[f * kMetricStride + 8] = s_l1[0] / (255.0f * (float)kThumbPixels);
        metrics_out[f * kMetricStride + 9] = hsum * 0.5f;
        metrics_out[f * kMetricStride + 10] = (main_mean > 4.0f)
            ? fmaxf(0.0f, fminf(1.0f, 1.0f - tl_mean / fmaxf(8.0f, main_mean)))
            : 0.0f;
    }
}

// Kernel 6: GPU Bidirectional Time-Symmetric 1s Timeline Scorer (R_int, Forward S_start, Time-Reversed S_end)
__global__ void bidirectional_timeline_kernel(
    int T,
    int has_strong_bug,
    float med_rms,
    float med_crest,
    float med_cut,
    const float* __restrict__ s_bug,
    const float* __restrict__ g_blk,
    const float* __restrict__ g_sil,
    const float* __restrict__ g_deep_sil,
    const float* __restrict__ g_rms,
    const float* __restrict__ g_crest,
    const float* __restrict__ g_cut,
    const float* __restrict__ g_flux,
    const float* __restrict__ g_lbox,
    float* __restrict__ out_R_int,
    float* __restrict__ out_S_start,
    float* __restrict__ out_S_end
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    // 1. Interior commercial score R_int[t] (time-reversal invariant)
    float r = 0.0f;
    if (has_strong_bug) {
        float b_norm = s_bug[t];
        if (b_norm < 0.45f) r += 1.15f * (1.0f - b_norm / 0.45f);
        else if (b_norm > 0.65f) r -= 1.35f * fminf(1.0f, (b_norm - 0.65f) / 0.35f);
    }
    float loud_delta = fmaxf(-1.0f, fminf(1.5f, (g_rms[t] - med_rms) / 6.0f));
    float comp_delta = fmaxf(-1.0f, fminf(1.5f, (med_crest - g_crest[t]) / 4.0f));
    float cut_delta = fmaxf(-0.5f, fminf(1.5f, (g_cut[t] - med_cut) / fmaxf(0.08f, med_cut)));
    float w_aux = has_strong_bug ? 0.22f : 0.75f;
    r += w_aux * (0.45f * loud_delta + 0.35f * comp_delta + 0.35f * cut_delta);
    if (!has_strong_bug) r -= 0.18f;
    out_R_int[t] = r;

    auto mean_w = [&](const float* arr, int a, int b) -> float {
        a = max(0, a); b = min(T, b);
        if (a >= b) return 0.0f;
        float s = 0.0f;
        for (int i = a; i < b; ++i) s += arr[i];
        return s / (float)(b - a);
    };
    auto max_w = [&](const float* arr, int a, int b) -> float {
        a = max(0, a); b = min(T, b);
        float m = 0.0f;
        for (int i = a; i < b; ++i) m = fmaxf(m, arr[i]);
        return m;
    };

    float sil_near = max_w(g_sil, t - 2, t + 3);
    float dark_near = max_w(g_blk, t - 2, t + 3);
    float deep_gate = max_w(g_deep_sil, t - 2, t + 3);
    float flux_near = max_w(g_flux, t - 1, t + 2);
    float lbox_jump = fabsf(mean_w(g_lbox, t - 6, t) - mean_w(g_lbox, t, t + 6));

    float bug_pre = mean_w(s_bug, t - 12, t - 1);
    float bug_post = mean_w(s_bug, t + 1, t + 12);
    float rms_pre = mean_w(g_rms, t - 12, t - 1);
    float rms_post = mean_w(g_rms, t + 1, t + 12);
    float cr_pre = mean_w(g_crest, t - 12, t - 1);
    float cr_post = mean_w(g_crest, t + 1, t + 12);
    float cut_pre = mean_w(g_cut, t - 12, t - 1);
    float cut_post = mean_w(g_cut, t + 1, t + 12);

    // 2. Forward pass (0 -> T): Show -> Commercial START score
    {
        float bug_drop = has_strong_bug ? fmaxf(0.0f, bug_pre - bug_post) : 0.0f;
        float rms_jump = fmaxf(0.0f, (rms_post - rms_pre) / 5.0f);
        float cr_drop = fmaxf(0.0f, (cr_pre - cr_post) / 4.0f);
        float cut_jump = fmaxf(0.0f, cut_post - cut_pre);
        float other_ev = fmaxf(0.0f, fminf(1.0f, sil_near + deep_gate + bug_drop + 0.5f * rms_jump + 0.5f * cut_jump + 0.4f * flux_near));
        out_S_start[t] = 14.5f * bug_drop + 3.5f * sil_near + 3.5f * (dark_near * other_ev)
                       + 3.5f * deep_gate + 2.6f * rms_jump + 1.8f * cr_drop
                       + 2.2f * cut_jump + 2.0f * flux_near + 3.0f * lbox_jump;
    }

    // 3. Exact Time-Reversed pass (T -> 0): Commercial -> Show END score (pre <-> post swapped!)
    {
        float bug_drop_rev = has_strong_bug ? fmaxf(0.0f, bug_post - bug_pre) : 0.0f;
        float rms_jump_rev = fmaxf(0.0f, (rms_pre - rms_post) / 5.0f);
        float cr_drop_rev = fmaxf(0.0f, (cr_post - cr_pre) / 4.0f);
        float cut_jump_rev = fmaxf(0.0f, cut_pre - cut_post);
        float other_ev_rev = fmaxf(0.0f, fminf(1.0f, sil_near + deep_gate + bug_drop_rev + 0.5f * rms_jump_rev + 0.5f * cut_jump_rev + 0.4f * flux_near));
        out_S_end[t] = 14.5f * bug_drop_rev + 3.5f * sil_near + 3.5f * (dark_near * other_ev_rev)
                     + 3.5f * deep_gate + 2.6f * rms_jump_rev + 1.8f * cr_drop_rev
                     + 2.2f * cut_jump_rev + 2.0f * flux_near + 3.0f * lbox_jump;
    }
}

// Kernel 5: GPU 10 Hz Audio Signal Extractor (RMS dB, Peak dB, Crest Compression, High-Band Ratio)
__global__ void extract_audio_bins_kernel(
    const float* __restrict__ pcm,
    int n_samples,
    int bin_samples,
    int n_bins,
    float* __restrict__ bins_out // [n_bins, 4]: 0=rms_db, 1=peak_db, 2=crest_db, 3=high_ratio
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_bins) return;

    int i0 = b * bin_samples;
    int i1 = min(n_samples, i0 + bin_samples);
    int cnt = max(1, i1 - i0);

    float sum_sq = 0.0f;
    float peak = 0.0f;
    float diff_sq = 0.0f; // First-difference energy ~ high-frequency content (1k-2kHz at 4kHz sr)
    float prev = pcm[i0];
    for (int i = i0; i < i1; ++i) {
        float v = pcm[i];
        float av = fabsf(v);
        sum_sq += v * v;
        if (av > peak) peak = av;
        float d = v - prev;
        diff_sq += d * d;
        prev = v;
    }
    float rms = sqrtf(sum_sq / (float)cnt);
    float rms_db = 20.0f * log10f(rms + 1e-6f);
    float peak_db = 20.0f * log10f(peak + 1e-6f);
    float crest_db = fmaxf(0.0f, peak_db - rms_db);
    float high_ratio = diff_sq / (4.0f * sum_sq + 1e-9f);

    bins_out[b * 4 + 0] = rms_db;
    bins_out[b * 4 + 1] = peak_db;
    bins_out[b * 4 + 2] = crest_db;
    bins_out[b * 4 + 3] = fminf(1.0f, high_ratio);
}

} // namespace

CudaCommercialEngine::CudaCommercialEngine(int device_id) : device_id_(device_id) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        ready_ = false;
        return;
    }
    device_id_ = std::max(0, std::min(device_id, count - 1));
    if (cudaSetDevice(device_id_) != cudaSuccess) {
        ready_ = false;
        return;
    }
    cudaMalloc(&d_bug_templates_, 4 * kCornerPixels * sizeof(float));
    cudaMalloc(&d_bug_norms_, 4 * sizeof(float));
    cudaMalloc(&d_out_metrics_, kMaxBatch * kMetricStride * sizeof(float));
    cudaMalloc(&d_out_thumbs_, kMaxBatch * kThumbPixels * sizeof(uint8_t));
    cudaMalloc(&d_out_hists_, kMaxBatch * 16 * sizeof(float));
    cudaMalloc(&d_prev_thumb_, kThumbPixels * sizeof(uint8_t));
    cudaMalloc(&d_prev_hist_, 16 * sizeof(float));
    cudaMemset(d_bug_templates_, 0, 4 * kCornerPixels * sizeof(float));
    cudaMemset(d_bug_norms_, 0, 4 * sizeof(float));
    ready_ = true;
}

CudaCommercialEngine::~CudaCommercialEngine() {
    if (d_batch_y_) cudaFree(d_batch_y_);
    if (d_bug_templates_) cudaFree(d_bug_templates_);
    if (d_bug_norms_) cudaFree(d_bug_norms_);
    if (d_out_metrics_) cudaFree(d_out_metrics_);
    if (d_out_thumbs_) cudaFree(d_out_thumbs_);
    if (d_out_hists_) cudaFree(d_out_hists_);
    if (d_prev_thumb_) cudaFree(d_prev_thumb_);
    if (d_prev_hist_) cudaFree(d_prev_hist_);
    if (d_audio_pcm_) cudaFree(d_audio_pcm_);
    if (d_audio_bins_) cudaFree(d_audio_bins_);
    for (auto& l : logos_) {
        cudaFree(l.d_mask);
        cudaFree(l.d_gx);
        cudaFree(l.d_gy);
    }
    if (d_logo_acc_) cudaFree(d_logo_acc_);
}

int CudaCommercialEngine::load_logo_templates(const std::vector<CommLogoTemplate>& list) {
    if (!ready_) return 0;
    cudaSetDevice(device_id_);
    for (const auto& t : list) {
        if ((int)logos_.size() >= kMaxLogoTemplates) break;
        if (t.w < 12 || t.h < 8) continue;
        const size_t n = (size_t)t.w * (size_t)t.h;
        std::vector<uint8_t> mask(n);
        std::vector<float> gx(n), gy(n);
        auto read = [](const std::string& path, void* dst, size_t bytes) {
            std::ifstream in(path, std::ios::binary);
            return in && in.read(static_cast<char*>(dst), (std::streamsize)bytes);
        };
        if (!read(t.mask_path, mask.data(), n) || !read(t.gx_path, gx.data(), n * sizeof(float)) ||
            !read(t.gy_path, gy.data(), n * sizeof(float))) {
            continue;
        }
        Logo l;
        l.x = t.x;
        l.y = t.y;
        l.w = t.w;
        l.h = t.h;
        if (cudaMalloc(&l.d_mask, n) != cudaSuccess || cudaMalloc(&l.d_gx, n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&l.d_gy, n * sizeof(float)) != cudaSuccess) {
            break;
        }
        cudaMemcpy(l.d_mask, mask.data(), n, cudaMemcpyHostToDevice);
        cudaMemcpy(l.d_gx, gx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(l.d_gy, gy.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        logos_.push_back(l);
    }
    if (!logos_.empty() && !d_logo_acc_) cudaMalloc(&d_logo_acc_, 4 * sizeof(float));
    return (int)logos_.size();
}

// The commercial scan's use of the matches: per corner, the best of the chosen templates in it
// (a channel may alternate logos in one place).
void CudaCommercialEngine::compose_logo_signal(CommVideoSample& s) const {
    float best[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < (int)logos_.size(); ++k) {
        if (!(logo_mask_ & (1u << k))) continue;
        const Logo& l = logos_[k];
        const int corner = (2 * l.x + l.w > staged_w_ ? 1 : 0) + (2 * l.y + l.h > staged_h_ ? 2 : 0);
        best[corner] = std::max(best[corner], std::clamp(s.logo[k], 0.0f, 1.0f));
    }
    for (int c = 0; c < 4; ++c) s.bug_corr[c] = best[c];
}

void CudaCommercialEngine::reset_temporal_state() {
    has_prev_temporal_ = false;
}

void CudaCommercialEngine::clear_staged() {
    staged_pts_.clear();
}

bool CudaCommercialEngine::stage_y_plane(
    const uint8_t* y_ptr,
    int stride,
    int width,
    int height,
    double pts_sec,
    bool is_device_ptr
) {
    if (!ready_ || !y_ptr || width <= 0 || height <= 0) return false;
    if ((int)staged_pts_.size() >= kMaxBatch) return false;
    cudaSetDevice(device_id_);

    if (staged_pts_.empty()) {
        staged_w_ = width;
        staged_h_ = height;
    } else if (width != staged_w_ || height != staged_h_) {
        return false;
    }

    size_t frame_sz = (size_t)width * (size_t)height;
    size_t needed_cap = (size_t)kMaxBatch * frame_sz;
    if (needed_cap > d_batch_y_cap_) {
        if (d_batch_y_) cudaFree(d_batch_y_);
        cudaMalloc(&d_batch_y_, needed_cap);
        d_batch_y_cap_ = needed_cap;
    }

    int idx = (int)staged_pts_.size();
    uint8_t* dst = d_batch_y_ + (size_t)idx * frame_sz;
    cudaMemcpyKind kind = is_device_ptr ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    if (stride == width) {
        cudaMemcpyAsync(dst, y_ptr, frame_sz, kind, 0);
    } else {
        cudaMemcpy2DAsync(dst, width, y_ptr, stride, width, height, kind, 0);
    }
    staged_pts_.push_back(pts_sec);
    return true;
}

bool CudaCommercialEngine::learn_bug_templates_from_staged() {
    if (!ready_ || staged_pts_.empty() || staged_w_ <= 0 || staged_h_ <= 0) return false;
    cudaSetDevice(device_id_);

    int n = (int)staged_pts_.size();
    dim3 grid((kCornerPixels + 255) / 256, 4);
    learn_bug_templates_kernel<<<grid, 256>>>(d_batch_y_, n, staged_w_, staged_h_, d_bug_templates_);

    float* d_act = nullptr;
    cudaMalloc(&d_act, 4 * sizeof(float));
    bug_template_stats_kernel<<<4, 256>>>(d_bug_templates_, d_bug_norms_, d_act);
    cudaDeviceSynchronize();

    float h_norms[4] = {0}, h_act[4] = {0};
    cudaMemcpy(h_norms, d_bug_norms_, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_act, d_act, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_act);
    staged_pts_.clear();

    // Pick corner with strongest compact persistent watermark (active edge pixels 0.8%..35% of corner ROI)
    dominant_corner_ = -1;
    bug_strength_ = 0.0;
    for (int c = 0; c < 4; ++c) {
        if (h_act[c] >= 0.008f && h_act[c] <= 0.35f && h_norms[c] > 250.0f) {
            double score = (double)h_norms[c];
            if (score > bug_strength_) {
                bug_strength_ = score;
                dominant_corner_ = c;
            }
        }
    }
    return true;
}

bool CudaCommercialEngine::flush_video_batch(std::vector<CommVideoSample>& out_samples) {
    if (!ready_ || staged_pts_.empty()) return false;
    cudaSetDevice(device_id_);

    int n = (int)staged_pts_.size();
    extract_video_global_kernel<<<n, 256>>>(d_batch_y_, n, staged_w_, staged_h_, d_out_metrics_, d_out_thumbs_, d_out_hists_);
    dim3 bug_grid(n, 4);
    extract_bug_ncc_kernel<<<bug_grid, 256>>>(d_batch_y_, n, staged_w_, staged_h_, d_bug_templates_, d_bug_norms_, d_out_metrics_);
    compute_temporal_diffs_kernel<<<n, 256>>>(
        d_out_thumbs_, d_out_hists_, d_prev_thumb_, d_prev_hist_,
        n, has_prev_temporal_ ? 1 : 0, d_out_metrics_
    );
    // Keep last frame's thumb & histogram resident in VRAM for the next batch (zero D2H copy!)
    cudaMemcpyAsync(d_prev_thumb_, d_out_thumbs_ + (size_t)(n - 1) * kThumbPixels, kThumbPixels * sizeof(uint8_t), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(d_prev_hist_, d_out_hists_ + (size_t)(n - 1) * 16, 16 * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    has_prev_temporal_ = true;

    std::vector<float> h_metrics((size_t)n * kMetricStride);
    cudaMemcpy(h_metrics.data(), d_out_metrics_, h_metrics.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; ++i) {
        CommVideoSample s;
        s.pts_sec = staged_pts_[i];
        s.black_score = h_metrics[i * kMetricStride + 0];
        s.luma_mean = h_metrics[i * kMetricStride + 1];
        s.letterbox_score = h_metrics[i * kMetricStride + 2];
        for (int c = 0; c < 4; ++c) s.bug_corr[c] = h_metrics[i * kMetricStride + 3 + c];
        s.top_left_edge_density = h_metrics[i * kMetricStride + 7];
        s.scene_diff = h_metrics[i * kMetricStride + 8];
        s.hist_diff = h_metrics[i * kMetricStride + 9];
        s.top_left_static = h_metrics[i * kMetricStride + 10];
        const uint8_t* d_frame = d_batch_y_ + (size_t)i * (size_t)staged_w_ * (size_t)staged_h_;
        for (int k = 0; k < (int)logos_.size(); ++k) {
            const Logo& l = logos_[k];
            const logo::Template tpl{l.d_mask, l.d_gx, l.d_gy, l.x, l.y, l.w, l.h};
            s.logo[k] = logo::locate(d_frame, staged_w_, staged_w_, staged_h_, tpl, d_logo_acc_, 0).corr;
        }
        if (logo_mask_) compose_logo_signal(s);
        out_samples.push_back(s);
    }
    staged_pts_.clear();
    return true;
}

bool CudaCommercialEngine::compute_bidirectional_timeline_gpu(
    int T,
    bool has_strong_bug,
    float med_rms,
    float med_crest,
    float med_cut,
    const std::vector<float>& s_bug,
    const std::vector<float>& g_blk,
    const std::vector<float>& g_sil,
    const std::vector<float>& g_deep_sil,
    const std::vector<float>& g_rms,
    const std::vector<float>& g_crest,
    const std::vector<float>& g_cut,
    const std::vector<float>& g_flux,
    const std::vector<float>& g_lbox,
    std::vector<float>& out_R_int,
    std::vector<float>& out_S_start,
    std::vector<float>& out_S_end
) {
    if (!ready_ || T <= 0) return false;
    cudaSetDevice(device_id_);

    // Single contiguous VRAM allocation for 9 input arrays + 3 output arrays = 12 * T floats
    size_t bytes = (size_t)T * sizeof(float);
    float* d_buf = nullptr;
    if (cudaMalloc(&d_buf, 12 * bytes) != cudaSuccess) return false;

    float* d_bug = d_buf + 0 * T;
    float* d_blk = d_buf + 1 * T;
    float* d_sil = d_buf + 2 * T;
    float* d_dsil = d_buf + 3 * T;
    float* d_rms = d_buf + 4 * T;
    float* d_cr = d_buf + 5 * T;
    float* d_cut = d_buf + 6 * T;
    float* d_flx = d_buf + 7 * T;
    float* d_lbx = d_buf + 8 * T;
    float* d_R = d_buf + 9 * T;
    float* d_Ss = d_buf + 10 * T;
    float* d_Se = d_buf + 11 * T;

    cudaMemcpyAsync(d_bug, s_bug.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_blk, g_blk.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_sil, g_sil.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_dsil, g_deep_sil.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_rms, g_rms.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_cr, g_crest.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_cut, g_cut.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_flx, g_flux.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_lbx, g_lbox.data(), bytes, cudaMemcpyHostToDevice, 0);

    int threads = 256;
    int blocks = (T + threads - 1) / threads;
    bidirectional_timeline_kernel<<<blocks, threads>>>(
        T, has_strong_bug ? 1 : 0, med_rms, med_crest, med_cut,
        d_bug, d_blk, d_sil, d_dsil, d_rms, d_cr, d_cut, d_flx, d_lbx,
        d_R, d_Ss, d_Se
    );

    out_R_int.resize(T);
    out_S_start.resize(T);
    out_S_end.resize(T);
    cudaMemcpyAsync(out_R_int.data(), d_R, bytes, cudaMemcpyDeviceToHost, 0);
    cudaMemcpyAsync(out_S_start.data(), d_Ss, bytes, cudaMemcpyDeviceToHost, 0);
    cudaMemcpyAsync(out_S_end.data(), d_Se, bytes, cudaMemcpyDeviceToHost, 0);
    cudaDeviceSynchronize();
    cudaFree(d_buf);
    return true;
}

bool CudaCommercialEngine::process_audio_bins(
    const std::vector<float>& pcm_4khz,
    int sample_rate,
    std::vector<CommAudioBin>& out_bins
) {
    if (!ready_ || pcm_4khz.empty() || sample_rate <= 0) return false;
    cudaSetDevice(device_id_);

    int bin_samples = std::max(1, sample_rate / 10); // 10 Hz (0.1s bins)
    int n_bins = (int)(pcm_4khz.size() / (size_t)bin_samples);
    if (n_bins <= 0) return false;

    size_t pcm_bytes = pcm_4khz.size() * sizeof(float);
    if (pcm_bytes > d_audio_pcm_cap_) {
        if (d_audio_pcm_) cudaFree(d_audio_pcm_);
        cudaMalloc(&d_audio_pcm_, pcm_bytes);
        d_audio_pcm_cap_ = pcm_bytes;
    }
    size_t bin_bytes = (size_t)n_bins * 4 * sizeof(float);
    if (bin_bytes > d_audio_bins_cap_) {
        if (d_audio_bins_) cudaFree(d_audio_bins_);
        cudaMalloc(&d_audio_bins_, bin_bytes);
        d_audio_bins_cap_ = bin_bytes;
    }

    cudaMemcpy(d_audio_pcm_, pcm_4khz.data(), pcm_bytes, cudaMemcpyHostToDevice);
    int blocks = (n_bins + 255) / 256;
    extract_audio_bins_kernel<<<blocks, 256>>>(d_audio_pcm_, (int)pcm_4khz.size(), bin_samples, n_bins, d_audio_bins_);
    cudaDeviceSynchronize();

    std::vector<float> h_bins((size_t)n_bins * 4);
    cudaMemcpy(h_bins.data(), d_audio_bins_, bin_bytes, cudaMemcpyDeviceToHost);

    // Compute median non-silent loudness to calibrate adaptive silence threshold
    std::vector<float> loud_vals;
    loud_vals.reserve(n_bins);
    for (int i = 0; i < n_bins; ++i) {
        float db = h_bins[i * 4 + 0];
        if (db > -55.0f) loud_vals.push_back(db);
    }
    float med_db = -24.0f;
    if (!loud_vals.empty()) {
        std::nth_element(loud_vals.begin(), loud_vals.begin() + loud_vals.size() / 2, loud_vals.end());
        med_db = loud_vals[loud_vals.size() / 2];
    }
    float sil_thresh = std::min(-38.0f, med_db - 16.0f);
    float deep_sil_thresh = std::min(-52.0f, med_db - 26.0f);

    out_bins.resize(n_bins);
    for (int i = 0; i < n_bins; ++i) {
        CommAudioBin& ab = out_bins[i];
        ab.t_sec = (i + 0.5) * 0.1;
        ab.rms_db = h_bins[i * 4 + 0];
        ab.peak_db = h_bins[i * 4 + 1];
        ab.crest_db = h_bins[i * 4 + 2];
        ab.high_ratio = h_bins[i * 4 + 3];
        ab.is_silence = (ab.rms_db < sil_thresh);
        ab.is_deep_silence = (ab.rms_db < deep_sil_thresh);
        if (i > 0) {
            ab.flux = std::abs(ab.rms_db - out_bins[i - 1].rms_db) * 0.08f +
                      std::abs(ab.high_ratio - out_bins[i - 1].high_ratio) * 2.0f;
        }
    }
    return true;
}

} // namespace vidclean
