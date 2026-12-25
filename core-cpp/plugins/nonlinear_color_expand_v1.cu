#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

// Per-frame GPU stats collected in a single fast pass (<0.15ms on Tesla P40):
//   - Exact 256-bin luma histogram (for multi-percentile non-linear tone curve & scene-cut detection)
//   - 3-zone (Shadow / Midtone / Highlight) near-neutral UV sums for non-linear white balance
//   - Perceptual chroma radius sum + low/mid saturation counts for non-linear color space expansion
struct NonLinearColorStats {
    unsigned int hist[256];

    // 3-zone neutral white balance accumulators: 0=shadows, 1=midtones, 2=highlights
    unsigned long long u_sum[3];
    unsigned long long v_sum[3];
    unsigned long long n_cnt[3];

    // Chroma distribution accumulators
    unsigned long long chroma_r_sum; // sum of radial chroma * 16 (fixed point)
    unsigned long long uv_cnt;
};

struct NonLinearColorExpandState {
    int device_id = 0;
    NonLinearColorStats* d_stats = nullptr;
    unsigned long long* d_mod_count = nullptr;

    // Optional user-adjustable controls (all self-calibrated at 1.0 default)
    float contrast_extra = 1.0f; // 0.0..2.0: non-linear filmic tone curve + local micro-contrast
    float color_expand   = 1.0f; // 0.0..2.0: non-linear perceptual color space expansion
    float wb_strength    = 1.0f; // 0.0..2.0: 3-zone non-linear white balance
    float shadow_depth   = 1.0f; // 0.0..2.0: non-linear shadow toe / black-floor recovery

    // Scene-cut-aware temporally smoothed scene measurements (eliminates flicker/pumping)
    bool has_temporal = false;
    float ema_p01 = 16.0f;
    float ema_p10 = 36.0f;
    float ema_p50 = 115.0f;
    float ema_p90 = 205.0f;
    float ema_p99 = 235.0f;
    float ema_u_bias[3] = {0.0f, 0.0f, 0.0f};
    float ema_v_bias[3] = {0.0f, 0.0f, 0.0f};
    float ema_chroma_r  = 16.0f;
    float prev_hist_norm[32] = {0.0f};
};

// Lightweight JSON float extractor for optional plugin parameters
float parse_json_float(const char* json_str, const char* key, float fallback) {
    if (!json_str || !key) return fallback;
    char pat[96];
    std::snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = std::strstr(json_str, pat);
    if (!p) return fallback;
    p = std::strchr(p + std::strlen(pat), ':');
    if (!p) return fallback;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    char* endp = nullptr;
    float val = std::strtof(p, &endp);
    return (endp && endp != p && std::isfinite(val)) ? val : fallback;
}

// Pass 1: Collect exact 256-bin Y histogram, 3-zone neutral WB stats, and perceptual chroma radius.
__global__ void collect_nl_color_stats_kernel(
    const uint8_t* __restrict__ y_plane, int y_stride,
    const uint8_t* __restrict__ uv_plane, int uv_stride,
    int w, int h,
    NonLinearColorStats* __restrict__ stats
) {
    __shared__ unsigned int s_hist[256];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 256) s_hist[tid] = 0;
    __syncthreads();

    // Subsample 2x2 (1/4 of frame -> ~518k samples at 1080p, exact percentiles in <0.1ms)
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x < w && y < h) {
        uint8_t yv = y_plane[y * y_stride + x];
        atomicAdd(&s_hist[yv], 1u);

        if (uv_plane) {
            int uv_y = y >> 1;
            int uv_x = x & ~1;
            uint8_t u = uv_plane[uv_y * uv_stride + uv_x];
            uint8_t v = uv_plane[uv_y * uv_stride + uv_x + 1];
            float du = (float)u - 128.0f;
            float dv = (float)v - 128.0f;
            float r  = sqrtf(du * du + dv * dv);

            atomicAdd(&stats->chroma_r_sum, (unsigned long long)(r * 16.0f + 0.5f));
            atomicAdd(&stats->uv_cnt, 1ULL);

            // Only sample near-neutral pixels (low radial chroma) per luminance zone
            // so brightly colored objects never skew white balance.
            if (r <= 22.0f) {
                int zone = -1;
                if (yv >= 24 && yv < 85) {
                    zone = 0; // Shadows
                } else if (yv >= 85 && yv < 175) {
                    zone = 1; // Midtones
                } else if (yv >= 175 && yv <= 232) {
                    zone = 2; // Highlights
                }
                if (zone >= 0) {
                    atomicAdd(&stats->u_sum[zone], (unsigned long long)u);
                    atomicAdd(&stats->v_sum[zone], (unsigned long long)v);
                    atomicAdd(&stats->n_cnt[zone], 1ULL);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 256 && s_hist[tid] > 0) {
        atomicAdd(&stats->hist[tid], s_hist[tid]);
    }
}

// 4x4 Bayer ordered dither in [-0.5, +0.5] to completely eliminate 8-bit quantization banding
__device__ __forceinline__ float bayer_dither(int x, int y) {
    const int b4[16] = {
         0,  8,  2, 10,
        12,  4, 14,  6,
         3, 11,  1,  9,
        15,  7, 13,  5
    };
    return ((float)b4[((y & 3) << 2) | (x & 3)] + 0.5f) * (1.0f / 16.0f) - 0.5f;
}

// Smoothstep helper [0..1]
__device__ __forceinline__ float smoothstep01(float e0, float e1, float x) {
    float t = fminf(1.0f, fmaxf(0.0f, (x - e0) / fmaxf(1e-5f, e1 - e0)));
    return t * t * (3.0f - 2.0f * t);
}

// Non-linear filmic tone mapping function mapping raw Y [0..255] -> normalized t_out [0..1]
// Combines:
//   1. Soft-knee normalization against smoothed [black_in, white_in] (never hard-clips)
//   2. Non-linear Shadow Toe power curve (deepens milky lifted blacks without crushing detail)
//   3. Asymmetric Pivoted Filmic S-Curve centered on scene median `pivot` (boosts midtone pop)
//   4. Smooth Filmic Highlight Shoulder rolloff (protects bright sky/faces/snow)
__device__ __forceinline__ float eval_nonlinear_tone(
    float yf,
    float black_in,
    float white_in,
    float toe_gamma,      // >= 1.0: non-linear shadow depth pull (1.0 = off, up to 1.45)
    float pivot,          // normalized scene median [0.28 .. 0.68]
    float mid_contrast,   // non-linear S-curve steepness [1.0 .. 1.65]
    float shoulder_soft   // highlight rolloff compression [0.0 .. 0.30]
) {
    float inv_span = 1.0f / fmaxf(32.0f, white_in - black_in);
    float t = (yf - black_in) * inv_span;

    // Soft-knee extension below 0 and above 1 so out-of-range detail rolls smoothly
    if (t < 0.0f) {
        t = 0.045f * tanhf(t * 2.5f);
    } else if (t > 1.0f) {
        t = 1.0f + 0.045f * tanhf((t - 1.0f) * 2.5f);
    }
    float tc = fminf(1.0f, fmaxf(0.0f, t));

    // 1. Non-linear shadow toe: smoothly pulls lifted milky shadows deeper while leaving upper tones intact
    if (toe_gamma > 1.001f && tc > 0.0f) {
        float w_toe = 1.0f - smoothstep01(0.0f, 0.55f, tc);
        float pulled = powf(tc, toe_gamma);
        tc = tc + w_toe * (pulled - tc);
    }

    // 2. Asymmetric pivoted power S-curve (C1-continuous at `pivot`)
    //    Below pivot: y = pivot * (x / pivot)^k
    //    Above pivot: y = 1 - (1 - pivot) * ((1 - x) / (1 - pivot))^k
    if (mid_contrast > 1.001f) {
        if (tc <= pivot) {
            float u = tc / fmaxf(1e-4f, pivot);
            tc = pivot * powf(u, mid_contrast);
        } else {
            float u = (1.0f - tc) / fmaxf(1e-4f, 1.0f - pivot);
            tc = 1.0f - (1.0f - pivot) * powf(u, mid_contrast);
        }
    }

    // 3. Filmic highlight shoulder: gently compresses top 18% to preserve specular texture
    if (shoulder_soft > 0.001f && tc > 0.78f) {
        float excess = (tc - 0.78f) / 0.22f; // [0..1]
        float rolled = tanhf(excess * (1.0f + shoulder_soft * 1.4f)) / tanhf(1.0f + shoulder_soft * 1.4f);
        tc = 0.78f + 0.22f * rolled;
    }

    // Re-attach soft-knee tails smoothly
    if (t < 0.0f) return t;
    if (t > 1.0f) return 1.0f + (t - 1.0f);
    return tc;
}

// Pass 2a: Non-linear Filmic Tone Mapping + Edge-Aware Local Micro-Contrast ("Contrast Extra")
// Uses a 16x16 + 4px halo shared-memory tile for fast 9x9 edge-preserving bilateral local mean
// purely in GPU VRAM (zero extra passes, zero host transfers!).
__global__ void apply_nl_luma_kernel(
    const uint8_t* __restrict__ src_y, int src_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    int w, int h,
    float black_in,
    float white_in,
    float toe_gamma,
    float pivot,
    float mid_contrast,
    float shoulder_soft,
    float clarity_amt, // local non-linear micro-contrast [0.0 .. 0.45]
    unsigned long long* __restrict__ d_mod_count
) {
    // 16x16 tile with 4-pixel border = 24x24 shared tile
    __shared__ float s_tile[24][24];

    int bx = blockIdx.x * 16;
    int by = blockIdx.y * 16;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Cooperative load of 24x24 tile into shared memory (each 16x16 block has 256 threads, 576 cells)
    int tid = ty * 16 + tx;
    for (int idx = tid; idx < 24 * 24; idx += 256) {
        int sy = idx / 24;
        int sx = idx % 24;
        int gx = min(w - 1, max(0, bx + sx - 4));
        int gy = min(h - 1, max(0, by + sy - 4));
        s_tile[sy][sx] = (float)src_y[gy * src_stride + gx];
    }
    __syncthreads();

    int x = bx + tx;
    int y = by + ty;
    if (x >= w || y >= h) return;

    float orig_f = s_tile[ty + 4][tx + 4];
    uint8_t orig = (uint8_t)orig_f;

    // Global non-linear filmic tone curve
    float tc = eval_nonlinear_tone(orig_f, black_in, white_in, toe_gamma, pivot, mid_contrast, shoulder_soft);
    float y_mapped = 16.0f + tc * (235.0f - 16.0f);

    // Non-linear edge-preserving local micro-contrast ("Contrast Extra" / Clarity):
    // Compute sparse 9x9 bilateral-weighted local mean (step 2 -> 25 taps, fast & halo-free!)
    if (clarity_amt > 0.005f) {
        float w_sum = 0.0f;
        float v_sum = 0.0f;
        // Range sigma prevents blurring across strong edges -> zero white/black halos!
        const float inv_2sigma_r2 = 1.0f / (2.0f * 24.0f * 24.0f);
        #pragma unroll
        for (int dy = -4; dy <= 4; dy += 2) {
            #pragma unroll
            for (int dx = -4; dx <= 4; dx += 2) {
                float nb = s_tile[ty + 4 + dy][tx + 4 + dx];
                float diff = nb - orig_f;
                float wr = __expf(-(diff * diff) * inv_2sigma_r2);
                float ws = (dx == 0 && dy == 0) ? 1.5f : ((abs(dx) <= 2 && abs(dy) <= 2) ? 1.0f : 0.6f);
                float wt = wr * ws;
                w_sum += wt;
                v_sum += wt * nb;
            }
        }
        float local_mean = v_sum / fmaxf(1e-5f, w_sum);
        float detail = orig_f - local_mean;

        // Soft-clamp local detail with tanh so fine texture pops without exaggerating noise or ringing
        float nl_detail = 18.0f * tanhf(detail / 18.0f);

        // Weight micro-contrast strongest in midtones; taper smoothly in deep shadows & specular highlights
        // so dark shadow noise is NEVER amplified!
        float mid_weight = smoothstep01(0.08f, 0.28f, tc) * (1.0f - smoothstep01(0.75f, 0.96f, tc));
        y_mapped += clarity_amt * mid_weight * nl_detail;
    }

    // 4x4 Bayer ordered dithering + broadcast-legal clamping
    float yd = y_mapped + bayer_dither(x, y);
    int yi = __float2int_rn(yd);
    yi = max(16, min(235, yi));
    uint8_t out_y = (uint8_t)yi;
    dst_y[y * dst_stride + x] = out_y;

    if (out_y != orig) {
        atomicAdd(d_mod_count, 1ULL);
    }
}

// Pass 2b: Non-Linear 3-Zone White Balance + Non-Linear Perceptual Color Space Expansion
// - Applies smooth luminance-blended 3-zone white balance (Shadows / Midtones / Highlights)
// - Expands muted/washed-out chroma non-linearly: power/rational curve boosts dull pastels strongly
//   while rolling off vivid colors smoothly with a soft gamut ceiling (no neon clipping!)
// - Smooth hue-selective skin-tone protection keeps faces natural even at high aggressiveness
// - Tapers chroma cleanly in deep shadows & extreme highlights (zero shadow color noise)
__global__ void apply_nl_chroma_kernel(
    const uint8_t* __restrict__ src_y, int y_stride,
    const uint8_t* __restrict__ src_uv, int src_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    int w, int uv_h,
    float u_shift_shad, float v_shift_shad,
    float u_shift_mid,  float v_shift_mid,
    float u_shift_high, float v_shift_high,
    float nl_color_boost,  // non-linear chroma expansion strength [0.0 .. 1.35]
    float chroma_gamma,    // power-law exponent (< 1.0 expands muted colors non-linearly, e.g. 0.78)
    float luma_gain_hint   // contrast expansion factor for subtle Hunt-effect coupling
) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x; // chroma pixel index (0 .. w/2 - 1)
    int cy = blockIdx.y * blockDim.y + threadIdx.y; // chroma row (0 .. h/2 - 1)
    if (cx * 2 + 1 >= w || cy >= uv_h) return;

    int uv_off = cy * src_uv_stride + cx * 2;
    uint8_t u_in = src_uv[uv_off];
    uint8_t v_in = src_uv[uv_off + 1];

    // Average 2x2 luma block corresponding to this NV12 chroma sample
    int y0 = cy * 2;
    int x0 = cx * 2;
    float y_avg = 0.25f * (
        (float)src_y[y0 * y_stride + x0] +
        (float)src_y[y0 * y_stride + x0 + 1] +
        (float)src_y[(y0 + 1) * y_stride + x0] +
        (float)src_y[(y0 + 1) * y_stride + x0 + 1]
    );
    float yn = fminf(1.0f, fmaxf(0.0f, (y_avg - 16.0f) / (235.0f - 16.0f)));

    float u = (float)u_in - 128.0f;
    float v = (float)v_in - 128.0f;
    float r_in = sqrtf(u * u + v * v);

    // 1. Non-linear 3-zone white balance:
    //    Smooth partition of unity across shadows (yn~0.15), midtones (yn~0.50), highlights (yn~0.85)
    float w_shad = 1.0f - smoothstep01(0.18f, 0.52f, yn);
    float w_high = smoothstep01(0.48f, 0.85f, yn);
    float w_mid  = fmaxf(0.0f, 1.0f - w_shad - w_high);

    float u_wb = w_shad * u_shift_shad + w_mid * u_shift_mid + w_high * u_shift_high;
    float v_wb = w_shad * v_shift_shad + w_mid * v_shift_mid + w_high * v_shift_high;

    // Fade WB out cleanly in pitch-black shadows (yn < 0.05) and very saturated hues (r > 38)
    float wb_luma_mask = smoothstep01(0.03f, 0.14f, yn);
    float wb_sat_mask  = 1.0f - 0.55f * smoothstep01(20.0f, 55.0f, r_in);
    u += u_wb * wb_luma_mask * wb_sat_mask;
    v += v_wb * wb_luma_mask * wb_sat_mask;

    // 2. Non-linear perceptual color space expansion:
    float r = sqrtf(u * u + v * v);
    if (r > 0.5f && nl_color_boost > 0.005f) {
        // Normalize radial chroma against typical Rec.709 gamut radius (~96 in 8-bit Cb/Cr)
        float r_norm = fminf(1.0f, r / 96.0f);

        // Non-linear power-law expansion: muted washed-out colors (small r_norm) expand much more
        // than already vivid colors (large r_norm), creating rich natural depth without neon clipping!
        float r_pow = powf(fmaxf(1e-4f, r_norm), chroma_gamma);
        float nl_target_r = r_norm + nl_color_boost * (r_pow - r_norm) + (0.14f * nl_color_boost) * r_norm * (1.0f - r_norm);

        // Subtle Hunt-effect coupling: when contrast expands, boost mid-chroma gently to match perceived colorfulness
        float hunt_gain = 1.0f + 0.12f * fminf(0.6f, fmaxf(0.0f, luma_gain_hint - 1.0f)) * nl_color_boost;
        nl_target_r *= hunt_gain;

        // Soft-roll gamut ceiling via tanh so extreme colors never hard-clip into flat blocks
        if (nl_target_r > 0.72f) {
            nl_target_r = 0.72f + 0.28f * tanhf((nl_target_r - 0.72f) / 0.28f);
        }

        float raw_gain = (nl_target_r * 96.0f) / r;

        // Hue-selective skin-tone protection:
        // In Rec.709 Cb/Cr, human skin sits around angle ~2.15 rad (U < 0, V > 0, ~123 deg)
        float skin_w = 0.0f;
        if (u < 6.0f && v > 2.0f) {
            float angle = atan2f(v, u); // skin ~ 2.15 rad (123 deg)
            float d_ang = angle - 2.15f;
            skin_w = __expf(-(d_ang * d_ang) / (2.0f * 0.34f * 0.34f));
        }

        // Luma-dependent chroma protection: taper expansion in deep shadows & near-white highlights
        // so shadows stay clean neutral black and highlights stay crisp white!
        float luma_chroma_mask = smoothstep01(0.05f, 0.22f, yn) * (1.0f - 0.75f * smoothstep01(0.82f, 0.98f, yn));

        // Blend gain with skin protection (keep ~42% of expansion on skin tones so faces warm naturally, never orange)
        float eff_gain = 1.0f + (raw_gain - 1.0f) * luma_chroma_mask * (1.0f - 0.58f * skin_w);
        eff_gain = fminf(1.85f, fmaxf(0.85f, eff_gain));

        u *= eff_gain;
        v *= eff_gain;
    }

    // 4x4 Bayer dithering on UV + broadcast-legal chroma clamping [16..240]
    float d = bayer_dither(cx, cy) * 0.65f;
    int ui = max(16, min(240, __float2int_rn(128.0f + u + d)));
    int vi = max(16, min(240, __float2int_rn(128.0f + v - d)));

    int dst_off = cy * dst_uv_stride + cx * 2;
    dst_uv[dst_off]     = (uint8_t)ui;
    dst_uv[dst_off + 1] = (uint8_t)vi;
}

const VcPluginDescriptor kDesc = {
    VIDCLEAN_PLUGIN_ABI_VERSION,
    "nonlinear_color_expand",
    "1.0.0",
    "Non-Linear Perceptual Color & Contrast Expander",
    "color",
    600,
    "Non-linear filmic rescue for washed-out video. Uses a 3-zone shadow-toe/pivoted-S/highlight-shoulder tone curve, edge-preserving local micro-contrast (Contrast Extra), 3-zone shadow/midtone/highlight white balance, and power-law perceptual color space expansion with skin-tone protection and gamut soft-roll.",
    0,
    0,
    1,
    R"([{"name":"contrast_extra","label":"Non-Linear Contrast Extra","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = off, 1.0 = balanced filmic S-curve + local micro-contrast, 2.0 = dramatic depth"},{"name":"color_expand","label":"Non-Linear Color Space Expansion","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = off, 1.0 = natural power-law pastel rescue (skin-safe), 2.0 = rich wide-gamut pop"},{"name":"wb_strength","label":"3-Zone White Balance","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = preserve original tint, 1.0 = independent shadow/midtone/highlight neutralization, 2.0 = strong"},{"name":"shadow_depth","label":"Shadow Toe / Black Depth","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = untouched shadows, 1.0 = natural milky-black recovery, 2.0 = deep rich blacks"}])",
    R"({"exclusive_category":true,"conflicts_with":[],"must_precede_categories":["sharpen"],"must_follow_categories":["deinterlace","deblock"],"formats":["NV12_GPU"]})"
};

float hist_percentile(const unsigned int hist[256], unsigned long long total, double q) {
    if (total == 0) return 128.0f;
    unsigned long long target = (unsigned long long)(q * (double)total);
    unsigned long long acc = 0;
    for (int i = 0; i < 256; ++i) {
        acc += hist[i];
        if (acc >= target) return (float)i;
    }
    return 235.0f;
}

} // namespace

extern "C" {

const VcPluginDescriptor* vidclean_plugin_describe(void) {
    return &kDesc;
}

void* vidclean_plugin_create(int device_id, const char* params_json) {
    auto* st = new NonLinearColorExpandState();
    st->device_id = device_id;
    st->contrast_extra = std::clamp(parse_json_float(params_json, "contrast_extra", 1.0f), 0.0f, 2.0f);
    st->color_expand   = std::clamp(parse_json_float(params_json, "color_expand",   1.0f), 0.0f, 2.0f);
    st->wb_strength    = std::clamp(parse_json_float(params_json, "wb_strength",    1.0f), 0.0f, 2.0f);
    st->shadow_depth   = std::clamp(parse_json_float(params_json, "shadow_depth",   1.0f), 0.0f, 2.0f);
    cudaSetDevice(device_id);
    cudaMalloc(&st->d_stats, sizeof(NonLinearColorStats));
    cudaMalloc(&st->d_mod_count, sizeof(unsigned long long));
    return st;
}

void vidclean_plugin_reset(void* instance) {
    auto* st = static_cast<NonLinearColorExpandState*>(instance);
    if (!st) return;
    st->has_temporal = false;
}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<NonLinearColorExpandState*>(instance);
    if (!st || !req || !req->window || req->center_idx < 0 || req->center_idx >= req->window_len) return -1;

    const VcGpuFrameView& cur = req->window[req->center_idx];
    cudaStream_t stream = static_cast<cudaStream_t>(req->cuda_stream);

    // Pass 1: Collect luma histogram + 3-zone neutral WB + radial chroma stats in GPU VRAM
    cudaMemsetAsync(st->d_stats, 0, sizeof(NonLinearColorStats), stream);
    dim3 sblock(16, 16);
    dim3 sgrid(((cur.width / 2) + 15) / 16, ((cur.height / 2) + 15) / 16);
    collect_nl_color_stats_kernel<<<sgrid, sblock, 0, stream>>>(
        cur.d_y, cur.y_stride,
        cur.d_uv, cur.uv_stride,
        cur.width, cur.height,
        st->d_stats
    );

    NonLinearColorStats h_stats{};
    cudaMemcpyAsync(&h_stats, st->d_stats, sizeof(NonLinearColorStats), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    unsigned long long total_y = 0;
    for (int i = 0; i < 256; ++i) total_y += h_stats.hist[i];
    if (total_y < 100) {
        cudaMemcpy2DAsync(req->output.d_y, req->output.y_stride, cur.d_y, cur.y_stride, cur.width, cur.height, cudaMemcpyDeviceToDevice, stream);
        if (cur.d_uv && req->output.d_uv) {
            cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        return 0;
    }

    float p01 = hist_percentile(h_stats.hist, total_y, 0.01);
    float p10 = hist_percentile(h_stats.hist, total_y, 0.10);
    float p50 = hist_percentile(h_stats.hist, total_y, 0.50);
    float p90 = hist_percentile(h_stats.hist, total_y, 0.90);
    float p99 = hist_percentile(h_stats.hist, total_y, 0.99);

    // Coarse 32-bin normalized histogram for instant scene-cut detection
    float cur_hist32[32];
    float l1_diff = 0.0f;
    for (int b = 0; b < 32; ++b) {
        unsigned int s = 0;
        for (int j = 0; j < 8; ++j) s += h_stats.hist[b * 8 + j];
        cur_hist32[b] = (float)s / (float)total_y;
        l1_diff += fabsf(cur_hist32[b] - st->prev_hist_norm[b]);
    }
    bool scene_cut = (!st->has_temporal) || (l1_diff > 0.35f);

    // Measure 3-zone neutral color casts (only trust a zone if enough neutral samples exist)
    float u_bias_cur[3] = {0.0f, 0.0f, 0.0f};
    float v_bias_cur[3] = {0.0f, 0.0f, 0.0f};
    for (int z = 0; z < 3; ++z) {
        if (h_stats.n_cnt[z] >= 250) {
            u_bias_cur[z] = (float)((double)h_stats.u_sum[z] / (double)h_stats.n_cnt[z]) - 128.0f;
            v_bias_cur[z] = (float)((double)h_stats.v_sum[z] / (double)h_stats.n_cnt[z]) - 128.0f;
        }
    }
    // If shadows or highlights lacked neutral samples, gently borrow 50% of midtone cast
    if (h_stats.n_cnt[0] < 250 && h_stats.n_cnt[1] >= 250) {
        u_bias_cur[0] = 0.5f * u_bias_cur[1];
        v_bias_cur[0] = 0.5f * v_bias_cur[1];
    }
    if (h_stats.n_cnt[2] < 250 && h_stats.n_cnt[1] >= 250) {
        u_bias_cur[2] = 0.5f * u_bias_cur[1];
        v_bias_cur[2] = 0.5f * v_bias_cur[1];
    }

    float chroma_r_cur = (h_stats.uv_cnt > 0)
        ? (float)((double)h_stats.chroma_r_sum / ((double)h_stats.uv_cnt * 16.0))
        : 16.0f;

    // Temporal EMA smoothing (alpha=0.07 -> ~14-frame time constant; instant reset on scene cuts)
    const float alpha = scene_cut ? 1.0f : 0.07f;
    st->ema_p01 = st->has_temporal ? (st->ema_p01 * (1.0f - alpha) + p01 * alpha) : p01;
    st->ema_p10 = st->has_temporal ? (st->ema_p10 * (1.0f - alpha) + p10 * alpha) : p10;
    st->ema_p50 = st->has_temporal ? (st->ema_p50 * (1.0f - alpha) + p50 * alpha) : p50;
    st->ema_p90 = st->has_temporal ? (st->ema_p90 * (1.0f - alpha) + p90 * alpha) : p90;
    st->ema_p99 = st->has_temporal ? (st->ema_p99 * (1.0f - alpha) + p99 * alpha) : p99;
    for (int z = 0; z < 3; ++z) {
        st->ema_u_bias[z] = st->has_temporal ? (st->ema_u_bias[z] * (1.0f - alpha) + u_bias_cur[z] * alpha) : u_bias_cur[z];
        st->ema_v_bias[z] = st->has_temporal ? (st->ema_v_bias[z] * (1.0f - alpha) + v_bias_cur[z] * alpha) : v_bias_cur[z];
    }
    st->ema_chroma_r = st->has_temporal ? (st->ema_chroma_r * (1.0f - alpha) + chroma_r_cur * alpha) : chroma_r_cur;
    std::memcpy(st->prev_hist_norm, cur_hist32, sizeof(cur_hist32));
    st->has_temporal = true;

    // Protect near-black fade-outs / title cards from amplifying darkness into gray noise
    float span = st->ema_p99 - st->ema_p01;
    bool is_dark_fade = (st->ema_p99 < 42.0f) || (span < 22.0f);

    const float c_str  = st->contrast_extra;
    const float col_str = st->color_expand;
    const float wb_str = st->wb_strength;
    const float sh_str = st->shadow_depth;

    float black_in      = 16.0f;
    float white_in      = 235.0f;
    float toe_gamma     = 1.0f;
    float pivot         = 0.48f;
    float mid_contrast  = 1.0f;
    float shoulder_soft = 0.0f;
    float clarity_amt   = 0.0f;

    float u_shift[3]    = {0.0f, 0.0f, 0.0f};
    float v_shift[3]    = {0.0f, 0.0f, 0.0f};
    float nl_color_boost = 0.0f;
    float chroma_gamma   = 1.0f;
    float luma_gain_hint = 1.0f;

    if (!is_dark_fade) {
        // 1. Self-calibrating black/white input anchors
        float lift_black = std::max(0.0f, st->ema_p01 - 16.0f);
        float drop_white = std::max(0.0f, 235.0f - st->ema_p99);

        float pull_black = std::min(lift_black * std::min(0.95f, 0.65f * std::max(c_str, sh_str)), 48.0f);
        float pull_white = std::min(drop_white * std::min(0.90f, 0.60f * c_str), 48.0f);

        black_in = 16.0f + pull_black;
        white_in = 235.0f - pull_white;

        // Guard overall effective gain so we never blow up noise on flat scenes
        float max_gain = 1.0f + 0.55f * c_str;
        float eff_span = std::max(64.0f, white_in - black_in);
        if ((219.0f / eff_span) > max_gain) {
            float target_span = 219.0f / max_gain;
            float mid = 0.5f * (black_in + white_in);
            black_in = std::max(16.0f, mid - 0.5f * target_span);
            white_in = std::min(235.0f, mid + 0.5f * target_span);
        }
        luma_gain_hint = 219.0f / std::max(32.0f, white_in - black_in);

        // 2. Non-linear Shadow Toe (stronger when p01/p10 are milky/lifted)
        if (sh_str > 0.001f) {
            float shadow_milky = std::clamp((st->ema_p10 - 28.0f) / 40.0f, 0.0f, 1.0f);
            toe_gamma = 1.0f + sh_str * (0.10f + 0.22f * shadow_milky);
            toe_gamma = std::clamp(toe_gamma, 1.0f, 1.55f);
        }

        // 3. Asymmetric Pivoted Filmic S-Curve + Local Micro-Contrast ("Contrast Extra")
        if (c_str > 0.001f) {
            float norm_med = (st->ema_p50 - black_in) / std::max(32.0f, white_in - black_in);
            pivot = std::clamp(norm_med, 0.30f, 0.66f);

            // Measure midtone compression (narrow p90-p10 => flat washed-out midtones)
            float mid_span = st->ema_p90 - st->ema_p10;
            float flatness = std::clamp((175.0f - mid_span) / 100.0f, 0.0f, 1.0f);

            mid_contrast  = 1.0f + c_str * (0.12f + 0.22f * flatness);
            mid_contrast  = std::clamp(mid_contrast, 1.0f, 1.65f);
            shoulder_soft = std::clamp(0.10f * c_str, 0.0f, 0.28f);

            // Edge-preserving local micro-contrast ("Contrast Extra")
            clarity_amt = std::clamp(c_str * (0.14f + 0.14f * flatness), 0.0f, 0.45f);
        }

        // 4. 3-Zone Non-Linear White Balance (independent Shadow / Midtone / Highlight neutralization)
        if (wb_str > 0.001f) {
            const float zone_gain[3] = {0.42f, 0.55f, 0.48f};
            const float zone_cap[3]  = {7.0f * wb_str, 9.5f * wb_str, 8.0f * wb_str};
            for (int z = 0; z < 3; ++z) {
                float du = (fabsf(st->ema_u_bias[z]) > 0.8f) ? (-st->ema_u_bias[z] * zone_gain[z] * wb_str) : 0.0f;
                float dv = (fabsf(st->ema_v_bias[z]) > 0.8f) ? (-st->ema_v_bias[z] * zone_gain[z] * wb_str) : 0.0f;
                u_shift[z] = std::clamp(du, -zone_cap[z], zone_cap[z]);
                v_shift[z] = std::clamp(dv, -zone_cap[z], zone_cap[z]);
            }
        }

        // 5. Non-Linear Perceptual Color Space Expansion:
        //    Stronger power-law expansion when measured radial chroma is dull/washed-out (< 20),
        //    automatically gentler on already vibrant footage.
        if (col_str > 0.001f) {
            float dullness = std::clamp((22.0f - st->ema_chroma_r) / 16.0f, 0.0f, 1.0f);
            nl_color_boost = std::clamp(col_str * (0.38f + 0.45f * dullness), 0.0f, 1.35f);
            // Power exponent < 1.0 lifts muted pastels non-linearly while rolling off vivid hues
            chroma_gamma = std::clamp(1.0f - (0.14f + 0.12f * dullness) * std::min(1.5f, col_str), 0.62f, 0.98f);
        }
    }

    // Zero-harm passthrough if all sliders are 0 or frame is a dark fade
    bool near_identity = (black_in <= 16.5f && white_in >= 234.5f &&
                          toe_gamma <= 1.002f && mid_contrast <= 1.002f && clarity_amt <= 0.005f &&
                          nl_color_boost <= 0.005f &&
                          fabsf(u_shift[0]) < 0.3f && fabsf(v_shift[0]) < 0.3f &&
                          fabsf(u_shift[1]) < 0.3f && fabsf(v_shift[1]) < 0.3f &&
                          fabsf(u_shift[2]) < 0.3f && fabsf(v_shift[2]) < 0.3f);
    if (near_identity) {
        cudaMemcpy2DAsync(req->output.d_y, req->output.y_stride, cur.d_y, cur.y_stride, cur.width, cur.height, cudaMemcpyDeviceToDevice, stream);
        if (cur.d_uv && req->output.d_uv) {
            cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = span;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                          "passthrough (p01=%.0f p99=%.0f span=%.0f)", st->ema_p01, st->ema_p99, span);
        }
        return 0;
    }

    // Pass 2: Execute non-linear luma + 3-zone WB & non-linear chroma expansion purely in GPU VRAM
    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    dim3 block(16, 16);
    dim3 grid((cur.width + 15) / 16, (cur.height + 15) / 16);
    apply_nl_luma_kernel<<<grid, block, 0, stream>>>(
        cur.d_y, cur.y_stride,
        req->output.d_y, req->output.y_stride,
        cur.width, cur.height,
        black_in, white_in,
        toe_gamma, pivot, mid_contrast, shoulder_soft, clarity_amt,
        st->d_mod_count
    );

    if (cur.d_uv && req->output.d_uv) {
        dim3 uv_grid(((cur.width / 2) + 15) / 16, ((cur.height / 2) + 15) / 16);
        apply_nl_chroma_kernel<<<uv_grid, block, 0, stream>>>(
            cur.d_y, cur.y_stride,
            cur.d_uv, cur.uv_stride,
            req->output.d_uv, req->output.uv_stride,
            cur.width, cur.height / 2,
            u_shift[0], v_shift[0],
            u_shift[1], v_shift[1],
            u_shift[2], v_shift[2],
            nl_color_boost,
            chroma_gamma,
            luma_gain_hint
        );
    }

    unsigned long long mod_px = 0;
    cudaMemcpyAsync(&mod_px, st->d_mod_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (out_telemetry) {
        out_telemetry->pixels_modified = (uint64_t)mod_px;
        out_telemetry->primary_metric = mid_contrast;
        std::snprintf(
            out_telemetry->notes, sizeof(out_telemetry->notes),
            "NL[p01=%.0f p99=%.0f toe=%.2f S=%.2f clar=%.2f colGam=%.2f boost=%.2f wbM=(%+.1f,%+.1f)]",
            st->ema_p01, st->ema_p99, toe_gamma, mid_contrast, clarity_amt,
            chroma_gamma, nl_color_boost, -u_shift[1], -v_shift[1]
        );
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<NonLinearColorExpandState*>(instance);
    if (!st) return;
    if (st->d_stats) cudaFree(st->d_stats);
    if (st->d_mod_count) cudaFree(st->d_mod_count);
    delete st;
}

} // extern "C"
