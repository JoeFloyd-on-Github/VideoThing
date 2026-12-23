#include "vidclean/commercial_kernels.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace vidclean {

namespace {

constexpr int kCornerW = 128;
constexpr int kCornerH = 96;
constexpr int kCornerPixels = kCornerW * kCornerH;
constexpr int kThumbW = 64;
constexpr int kThumbH = 36;
constexpr int kThumbPixels = kThumbW * kThumbH;
constexpr int kMaxBatch = 64;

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
        metrics_out[f * 8 + 0] = s_black[0] * inv_n;
        metrics_out[f * 8 + 1] = s_luma[0] * inv_n;
        metrics_out[f * 8 + 2] = (bar_black_frac > 0.85f && mid_lit_frac > 0.25f) ? bar_black_frac : 0.0f;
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
        if (threadIdx.x == 0) metrics_out[f * 8 + 3 + corner] = 0.0f;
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
            metrics_out[f * 8 + 3 + corner] = fmaxf(0.0f, fminf(1.0f, ncc * mag_ratio));
        } else {
            metrics_out[f * 8 + 3 + corner] = 0.0f;
        }
        if (corner == 0) {
            metrics_out[f * 8 + 7] = s_tl_hi[0] / (float)kCornerPixels;
        }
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
    cudaMalloc(&d_out_metrics_, kMaxBatch * 8 * sizeof(float));
    cudaMalloc(&d_out_thumbs_, kMaxBatch * kThumbPixels * sizeof(uint8_t));
    cudaMalloc(&d_out_hists_, kMaxBatch * 16 * sizeof(float));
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
    if (d_audio_pcm_) cudaFree(d_audio_pcm_);
    if (d_audio_bins_) cudaFree(d_audio_bins_);
}

bool CudaCommercialEngine::learn_bug_templates(
    const std::vector<std::vector<uint8_t>>& luma_frames,
    int width,
    int height
) {
    if (!ready_ || luma_frames.empty() || width <= 0 || height <= 0) return false;
    cudaSetDevice(device_id_);

    int n = std::min((int)luma_frames.size(), kMaxBatch);
    size_t frame_sz = (size_t)width * (size_t)height;
    size_t total_sz = (size_t)n * frame_sz;
    if (total_sz > d_batch_y_cap_) {
        if (d_batch_y_) cudaFree(d_batch_y_);
        cudaMalloc(&d_batch_y_, total_sz);
        d_batch_y_cap_ = total_sz;
    }

    for (int i = 0; i < n; ++i) {
        cudaMemcpy(d_batch_y_ + (size_t)i * frame_sz, luma_frames[i].data(), frame_sz, cudaMemcpyHostToDevice);
    }

    dim3 grid((kCornerPixels + 255) / 256, 4);
    learn_bug_templates_kernel<<<grid, 256>>>(d_batch_y_, n, width, height, d_bug_templates_);

    float* d_act = nullptr;
    cudaMalloc(&d_act, 4 * sizeof(float));
    bug_template_stats_kernel<<<4, 256>>>(d_bug_templates_, d_bug_norms_, d_act);
    cudaDeviceSynchronize();

    float h_norms[4] = {0}, h_act[4] = {0};
    cudaMemcpy(h_norms, d_bug_norms_, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_act, d_act, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_act);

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

bool CudaCommercialEngine::process_video_batch(
    const std::vector<const uint8_t*>& luma_ptrs,
    const std::vector<int>& strides,
    const std::vector<double>& pts_secs,
    int width,
    int height,
    std::vector<CommVideoSample>& out_samples,
    std::vector<uint8_t>& prev_thumb_64x36,
    std::vector<float>& prev_hist_16
) {
    if (!ready_ || luma_ptrs.empty()) return false;
    cudaSetDevice(device_id_);

    int n = std::min((int)luma_ptrs.size(), kMaxBatch);
    size_t frame_sz = (size_t)width * (size_t)height;
    size_t total_sz = (size_t)n * frame_sz;
    if (total_sz > d_batch_y_cap_) {
        if (d_batch_y_) cudaFree(d_batch_y_);
        cudaMalloc(&d_batch_y_, total_sz);
        d_batch_y_cap_ = total_sz;
    }

    for (int i = 0; i < n; ++i) {
        if (strides[i] == width) {
            cudaMemcpy(d_batch_y_ + (size_t)i * frame_sz, luma_ptrs[i], frame_sz, cudaMemcpyHostToDevice);
        } else {
            cudaMemcpy2D(
                d_batch_y_ + (size_t)i * frame_sz, width,
                luma_ptrs[i], strides[i],
                width, height, cudaMemcpyHostToDevice
            );
        }
    }

    extract_video_global_kernel<<<n, 256>>>(d_batch_y_, n, width, height, d_out_metrics_, d_out_thumbs_, d_out_hists_);
    dim3 bug_grid(n, 4);
    extract_bug_ncc_kernel<<<bug_grid, 256>>>(d_batch_y_, n, width, height, d_bug_templates_, d_bug_norms_, d_out_metrics_);
    cudaDeviceSynchronize();

    std::vector<float> h_metrics((size_t)n * 8);
    std::vector<uint8_t> h_thumbs((size_t)n * kThumbPixels);
    std::vector<float> h_hists((size_t)n * 16);
    cudaMemcpy(h_metrics.data(), d_out_metrics_, h_metrics.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_thumbs.data(), d_out_thumbs_, h_thumbs.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hists.data(), d_out_hists_, h_hists.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; ++i) {
        CommVideoSample s;
        s.pts_sec = pts_secs[i];
        s.black_score = h_metrics[i * 8 + 0];
        s.luma_mean = h_metrics[i * 8 + 1];
        s.letterbox_score = h_metrics[i * 8 + 2];
        for (int c = 0; c < 4; ++c) s.bug_corr[c] = h_metrics[i * 8 + 3 + c];
        s.top_left_edge_density = h_metrics[i * 8 + 7];

        const uint8_t* cur_th = h_thumbs.data() + i * kThumbPixels;
        const float* cur_hi = h_hists.data() + i * 16;

        if (prev_thumb_64x36.size() == (size_t)kThumbPixels) {
            double l1 = 0.0;
            double tl_l1 = 0.0;
            int tl_cnt = 0;
            for (int p = 0; p < kThumbPixels; ++p) {
                int diff = std::abs((int)cur_th[p] - (int)prev_thumb_64x36[p]);
                l1 += diff;
                int tx = p % kThumbW;
                int ty = p / kThumbW;
                if (tx < 13 && ty < 7) {
                    tl_l1 += diff;
                    tl_cnt++;
                }
            }
            s.scene_diff = (float)(l1 / (255.0 * kThumbPixels));
            double main_mean = l1 / (double)kThumbPixels;
            double tl_mean = tl_l1 / (double)std::max(1, tl_cnt);
            // High when top_left stays static while the main picture is moving (typical TV-G / TV-PG rating box)
            s.top_left_static = (main_mean > 4.0)
                ? (float)std::clamp(1.0 - tl_mean / std::max(8.0, main_mean), 0.0, 1.0)
                : 0.0f;
        }
        if (prev_hist_16.size() == 16) {
            double hl1 = 0.0;
            for (int b = 0; b < 16; ++b) hl1 += std::abs(cur_hi[b] - prev_hist_16[b]);
            s.hist_diff = (float)(hl1 * 0.5);
        }
        prev_thumb_64x36.assign(cur_th, cur_th + kThumbPixels);
        prev_hist_16.assign(cur_hi, cur_hi + 16);
        out_samples.push_back(s);
    }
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
