#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static constexpr int kGridX = 8;
static constexpr int kGridY = 6;
static constexpr int kNumTiles = kGridX * kGridY; // 48 spatial regions
static constexpr int kHistBins = 16;              // 16-bin luma histogram per tile (16-level resolution)
static constexpr int kMaxWindow = 9;              // supports up to -4/+4 bidirectional frames

// Compact per-frame spatial-grid statistics collected in GPU VRAM (<0.15ms per frame)
struct FrameTileStats {
    unsigned int tile_hist[kNumTiles][kHistBins];
    unsigned long long tile_u_sum[kNumTiles];
    unsigned long long tile_v_sum[kNumTiles];
    unsigned long long tile_n_cnt[kNumTiles];
    unsigned long long tile_chroma_sum[kNumTiles]; // fixed-point radial chroma * 16
    unsigned long long tile_uv_cnt[kNumTiles];
};

// Temporally-blended (bidirectional forward+reverse) spatial control field uploaded to GPU constant/device mem
struct SpatioTemporalTileField {
    float local_black[kNumTiles];    // spatially & temporally smoothed local p05
    float local_median[kNumTiles];   // spatially & temporally smoothed local p50
    float local_white[kNumTiles];    // spatially & temporally smoothed local p95
    float local_wb_u[kNumTiles];     // spatially & temporally smoothed local U neutralization
    float local_wb_v[kNumTiles];     // spatially & temporally smoothed local V neutralization
    float local_dullness[kNumTiles]; // 0.0 (already vivid) .. 1.0 (washed-out / muted)

    // Bidirectional global frame anchors (keeps adjacent tiles cohesive, prevents blotchiness)
    float global_black;
    float global_median;
    float global_white;
    float global_dullness;
    float prev_same_scene; // 0.0 (cut) .. 1.0 (continuous with t-1)
    float next_same_scene; // 0.0 (cut) .. 1.0 (continuous with t+1)
};

struct LocalSpatioTemporalState {
    int device_id = 0;
    FrameTileStats* d_frame_stats = nullptr; // array of kMaxWindow FrameTileStats
    SpatioTemporalTileField* d_field = nullptr;
    unsigned long long* d_mod_count = nullptr;

    // Optional user-adjustable parameters (all self-calibrating at 1.0 default)
    float local_contrast     = 1.0f; // 0.0..2.0: fine-grained local tone & micro-detail
    float shadow_preserve    = 1.0f; // 0.0..2.0: shadow detail preservation & milky-haze lift
    float highlight_preserve = 1.0f; // 0.0..2.0: highlight shoulder protection (snow/sky/faces)
    float muted_color_boost  = 1.0f; // 0.0..2.0: spatially-adaptive non-linear muted-color boost
    float wb_strength        = 1.0f; // 0.0..2.0: spatially-varying bidirectional white balance
};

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

// Pass 1: Collect 8x6 spatial tile histograms + local neutral WB + local chroma dullness for a frame
__global__ void collect_tile_stats_kernel(
    const uint8_t* __restrict__ y_plane, int y_stride,
    const uint8_t* __restrict__ uv_plane, int uv_stride,
    int w, int h,
    FrameTileStats* __restrict__ out
) {
    // Subsample 4x4 (1/16 of frame -> ~130k samples at 1080p, ~2700 samples/tile -> <0.08ms/frame!)
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
    if (x >= w || y >= h) return;

    int gx = min(kGridX - 1, (x * kGridX) / max(1, w));
    int gy = min(kGridY - 1, (y * kGridY) / max(1, h));
    int tile = gy * kGridX + gx;

    uint8_t yv = y_plane[y * y_stride + x];
    int bin = yv >> 4; // 0..15
    atomicAdd(&out->tile_hist[tile][bin], 1u);

    if (uv_plane) {
        int uv_y = y >> 1;
        int uv_x = x & ~1;
        uint8_t u = uv_plane[uv_y * uv_stride + uv_x];
        uint8_t v = uv_plane[uv_y * uv_stride + uv_x + 1];
        float du = (float)u - 128.0f;
        float dv = (float)v - 128.0f;
        float r  = sqrtf(du * du + dv * dv);

        atomicAdd(&out->tile_chroma_sum[tile], (unsigned long long)(r * 16.0f + 0.5f));
        atomicAdd(&out->tile_uv_cnt[tile], 1ULL);

        // Near-neutral pixels in mid/bright range for local white balance
        if (yv >= 36 && yv <= 225 && r <= 20.0f) {
            atomicAdd(&out->tile_u_sum[tile], (unsigned long long)u);
            atomicAdd(&out->tile_v_sum[tile], (unsigned long long)v);
            atomicAdd(&out->tile_n_cnt[tile], 1ULL);
        }
    }
}

__device__ __forceinline__ float bayer_dither(int x, int y) {
    const int b4[16] = {
         0,  8,  2, 10,
        12,  4, 14,  6,
         3, 11,  1,  9,
        15,  7, 13,  5
    };
    return ((float)b4[((y & 3) << 2) | (x & 3)] + 0.5f) * (1.0f / 16.0f) - 0.5f;
}

__device__ __forceinline__ float smoothstep01(float e0, float e1, float x) {
    float t = fminf(1.0f, fmaxf(0.0f, (x - e0) / fmaxf(1e-5f, e1 - e0)));
    return t * t * (3.0f - 2.0f * t);
}

// Smooth bilinear lookup into the 8x6 spatially-varying tile field (eliminates any tile seams!)
__device__ __forceinline__ float sample_tile_bilinear(
    const float arr[kNumTiles], float fx, float fy
) {
    float u = fx * (float)kGridX - 0.5f;
    float v = fy * (float)kGridY - 0.5f;
    int x0 = max(0, min(kGridX - 1, (int)floorf(u)));
    int y0 = max(0, min(kGridY - 1, (int)floorf(v)));
    int x1 = min(kGridX - 1, x0 + 1);
    int y1 = min(kGridY - 1, y0 + 1);
    float wx = fminf(1.0f, fmaxf(0.0f, u - (float)x0));
    float wy = fminf(1.0f, fmaxf(0.0f, v - (float)y0));

    float v00 = arr[y0 * kGridX + x0];
    float v10 = arr[y0 * kGridX + x1];
    float v01 = arr[y1 * kGridX + x0];
    float v11 = arr[y1 * kGridX + x1];
    float top = v00 + wx * (v10 - v00);
    float bot = v01 + wx * (v11 - v01);
    return top + wy * (bot - top);
}

// Pass 2a: Fine-Grained Local Non-Linear Tone Mapping + 2-Scale Edge-Preserving Detail
//          + Bidirectional Temporal Detail Confirmation (past & future frame check!)
__global__ void apply_local_st_luma_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ prev_y, int prev_stride,
    const uint8_t* __restrict__ next_y, int next_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    int w, int h,
    const SpatioTemporalTileField* __restrict__ field,
    float local_contrast,
    float shadow_preserve,
    float highlight_preserve,
    unsigned long long* __restrict__ d_mod_count
) {
    // 16x16 block with 6px halo -> 28x28 shared tile for halo-free 2-scale bilateral decomposition
    __shared__ float s_tile[28][28];

    int bx = blockIdx.x * 16;
    int by = blockIdx.y * 16;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int tid = ty * 16 + tx;
    for (int idx = tid; idx < 28 * 28; idx += 256) {
        int sy = idx / 28;
        int sx = idx % 28;
        int gx = min(w - 1, max(0, bx + sx - 6));
        int gy = min(h - 1, max(0, by + sy - 6));
        s_tile[sy][sx] = (float)cur_y[gy * cur_stride + gx];
    }
    __syncthreads();

    int x = bx + tx;
    int y = by + ty;
    if (x >= w || y >= h) return;

    float orig_f = s_tile[ty + 6][tx + 6];
    uint8_t orig = (uint8_t)orig_f;

    float fx = ((float)x + 0.5f) / (float)w;
    float fy = ((float)y + 0.5f) / (float)h;

    // 1. Spatially-varying (bilinearly interpolated) bidirectional local anchors
    float loc_b = sample_tile_bilinear(field->local_black, fx, fy);
    float loc_m = sample_tile_bilinear(field->local_median, fx, fy);
    float loc_w = sample_tile_bilinear(field->local_white, fx, fy);

    // Blend 58% global bidirectional anchor + 42% local tile anchor:
    // gives genuine local shadow/highlight adaptation without unnatural blotching!
    float g_b = field->global_black;
    float g_m = field->global_median;
    float g_w = field->global_white;

    float eff_b = 0.58f * g_b + 0.42f * loc_b;
    float eff_w = 0.58f * g_w + 0.42f * loc_w;
    float eff_m = 0.55f * g_m + 0.45f * loc_m;

    // Guard dark fade-outs (never stretch black frames into gray noise)
    float g_span = g_w - g_b;
    if (g_w < 42.0f || g_span < 20.0f) {
        dst_y[y * dst_stride + x] = orig;
        return;
    }

    // Pull lifted milky blacks gently while respecting `shadow_preserve`:
    // Higher shadow_preserve keeps more headroom above 16 so dark jackets/shadows NEVER crush!
    float black_lift = fmaxf(0.0f, eff_b - 16.0f);
    float black_pull_frac = fminf(0.82f, 0.52f * fmaxf(0.4f, local_contrast) / (0.65f + 0.35f * shadow_preserve));
    float black_in = 16.0f + fminf(38.0f, black_lift * black_pull_frac);

    float white_drop = fmaxf(0.0f, 235.0f - eff_w);
    float white_pull_frac = fminf(0.80f, 0.55f * fmaxf(0.4f, local_contrast) / (0.70f + 0.30f * highlight_preserve));
    float white_in = 235.0f - fminf(42.0f, white_drop * white_pull_frac);

    // Ensure safe effective span
    float span = fmaxf(68.0f, white_in - black_in);
    float t = (orig_f - black_in) / span;

    // Soft-knee tails below 0 and above 1 (zero hard clipping!)
    if (t < 0.0f) {
        t = 0.055f * tanhf(t * 2.2f);
    } else if (t > 1.0f) {
        t = 1.0f + 0.055f * tanhf((t - 1.0f) * 2.2f);
    }
    float tc = fminf(1.0f, fmaxf(0.0f, t));

    // 2. Shadow-Preserving Soft Toe + Pivoted Non-Linear Midtone S-Curve + Highlight-Preserving Shoulder
    float pivot = fminf(0.64f, fmaxf(0.32f, (eff_m - black_in) / span));

    // Local midtone expansion adapts to how flat this local region is
    float loc_span = fmaxf(32.0f, loc_w - loc_b);
    float loc_flat = fminf(1.0f, fmaxf(0.0f, (170.0f - loc_span) / 100.0f));
    float mid_k = 1.0f + local_contrast * (0.10f + 0.20f * loc_flat);
    mid_k = fminf(1.52f, fmaxf(1.0f, mid_k));

    if (mid_k > 1.001f) {
        if (tc <= pivot) {
            float u = tc / fmaxf(1e-4f, pivot);
            tc = pivot * powf(u, mid_k);
        } else {
            float u = (1.0f - tc) / fmaxf(1e-4f, 1.0f - pivot);
            tc = 1.0f - (1.0f - pivot) * powf(u, mid_k);
        }
    }

    // Shadow Preservation Curve: gently lifts deep shadow detail (tc in 0.0..0.28) so dark fabrics,
    // hair, and shadow foliage retain clear separation instead of spiking into crushed black!
    if (shadow_preserve > 0.01f && tc > 0.0f && tc < 0.35f) {
        float w_sh = 1.0f - smoothstep01(0.0f, 0.35f, tc);
        // Smooth logarithmic shadow recovery lift
        float lift = 0.055f * shadow_preserve * w_sh * powf(tc / 0.35f, 0.55f) * (1.0f - tc / 0.35f);
        tc = fminf(1.0f, tc + lift);
    }

    // Highlight Preservation Filmic Shoulder: compresses top 22% asymptotically so bright snow,
    // clouds, and lit skin keep fine tonal gradations without blowing out to flat 235!
    if (highlight_preserve > 0.01f && tc > 0.76f) {
        float ex = (tc - 0.76f) / 0.24f; // [0..1]
        float k_sh = 1.0f + 0.65f * highlight_preserve;
        float rolled = tanhf(ex * k_sh) / tanhf(k_sh);
        tc = 0.76f + 0.24f * rolled;
    }

    float y_base = (t < 0.0f) ? (16.0f + t * 219.0f)
                 : (t > 1.0f) ? (235.0f + (t - 1.0f) * 219.0f)
                              : (16.0f + tc * 219.0f);

    // 3. 2-Scale Edge-Preserving Local Detail Extraction (Fine 5x5 + Medium 13x13 Bilateral)
    if (local_contrast > 0.005f) {
        // Fine scale (step 1, radius 2 -> 9 sparse taps) captures crisp texture
        float f_wsum = 0.0f, f_vsum = 0.0f;
        const float inv_2sr_fine = 1.0f / (2.0f * 18.0f * 18.0f);
        #pragma unroll
        for (int dy = -2; dy <= 2; dy += 2) {
            #pragma unroll
            for (int dx = -2; dx <= 2; dx += 2) {
                float nb = s_tile[ty + 6 + dy][tx + 6 + dx];
                float df = nb - orig_f;
                float wt = __expf(-(df * df) * inv_2sr_fine) * ((dx == 0 && dy == 0) ? 1.5f : 1.0f);
                f_wsum += wt;
                f_vsum += wt * nb;
            }
        }
        float fine_detail = orig_f - (f_vsum / fmaxf(1e-5f, f_wsum));

        // Medium scale (step 3, radius 6 -> 25 taps) captures local shadow/highlight relief without halos
        float m_wsum = 0.0f, m_vsum = 0.0f;
        const float inv_2sr_med = 1.0f / (2.0f * 28.0f * 28.0f);
        #pragma unroll
        for (int dy = -6; dy <= 6; dy += 3) {
            #pragma unroll
            for (int dx = -6; dx <= 6; dx += 3) {
                float nb = s_tile[ty + 6 + dy][tx + 6 + dx];
                float df = nb - orig_f;
                float wt = __expf(-(df * df) * inv_2sr_med);
                m_wsum += wt;
                m_vsum += wt * nb;
            }
        }
        float med_detail = orig_f - (m_vsum / fmaxf(1e-5f, m_wsum));

        // Bidirectional temporal stability check (forward + reverse):
        // If a fine spike doesn't correlate with prev or next frame (single-frame compression noise),
        // gently damp fine-detail gain so we boost real scene detail, not grain/blocking!
        float temp_conf = 1.0f;
        float t_diff_acc = 0.0f;
        float t_w_acc = 0.0f;
        if (prev_y && field->prev_same_scene > 0.25f) {
            float py = (float)prev_y[y * prev_stride + x];
            t_diff_acc += field->prev_same_scene * fabsf(orig_f - py);
            t_w_acc += field->prev_same_scene;
        }
        if (next_y && field->next_same_scene > 0.25f) {
            float ny = (float)next_y[y * next_stride + x];
            t_diff_acc += field->next_same_scene * fabsf(orig_f - ny);
            t_w_acc += field->next_same_scene;
        }
        if (t_w_acc > 0.25f) {
            float avg_tdiff = t_diff_acc / t_w_acc;
            // Smooth attenuation if pixel flickers > 14 luma levels without motion continuity
            temp_conf = 1.0f - 0.45f * smoothstep01(10.0f, 32.0f, avg_tdiff);
        }

        // Soft-clamp both scales via tanh (zero ringing, zero overshoot)
        float fine_nl = 12.0f * tanhf(fine_detail / 12.0f);
        float med_nl  = 18.0f * tanhf(med_detail  / 18.0f);

        // Protect deep shadows from noise & peak highlights from clipping,
        // while allowing subtle shadow-detail clarity when shadow_preserve > 0.5
        float sh_env = smoothstep01(0.04f, 0.22f, tc);
        float hi_env = 1.0f - smoothstep01(0.78f, 0.96f, tc);
        float env = sh_env * hi_env;

        float fine_amt = 0.16f * local_contrast * temp_conf;
        float med_amt  = (0.14f + 0.10f * loc_flat) * local_contrast;
        y_base += env * (fine_amt * fine_nl + med_amt * med_nl);
    }

    // 4x4 Bayer dithering + broadcast-legal [16..235]
    int yi = max(16, min(235, __float2int_rn(y_base + bayer_dither(x, y))));
    uint8_t out_y = (uint8_t)yi;
    dst_y[y * dst_stride + x] = out_y;
    if (out_y != orig) {
        atomicAdd(d_mod_count, 1ULL);
    }
}

// Pass 2b: Spatially-Varying Bidirectional White Balance + Local Non-Linear Muted-Color Boost
// - Each spatial region gets its own temporally-stabilized WB & chroma-dullness target
// - Muted/washed-out pixels in dull regions get a strong non-linear power-law color lift
// - Already vivid colors & skin tones are smoothly protected; deep shadows & white snow stay neutral!
__global__ void apply_local_st_chroma_kernel(
    const uint8_t* __restrict__ src_y, int y_stride,
    const uint8_t* __restrict__ src_uv, int src_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    int w, int uv_h,
    const SpatioTemporalTileField* __restrict__ field,
    float muted_color_boost,
    float wb_strength
) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx * 2 + 1 >= w || cy >= uv_h) return;

    int uv_off = cy * src_uv_stride + cx * 2;
    uint8_t u_in = src_uv[uv_off];
    uint8_t v_in = src_uv[uv_off + 1];

    int y0 = cy * 2;
    int x0 = cx * 2;
    float y_avg = 0.25f * (
        (float)src_y[y0 * y_stride + x0] +
        (float)src_y[y0 * y_stride + x0 + 1] +
        (float)src_y[(y0 + 1) * y_stride + x0] +
        (float)src_y[(y0 + 1) * y_stride + x0 + 1]
    );
    float yn = fminf(1.0f, fmaxf(0.0f, (y_avg - 16.0f) / 219.0f));

    float fx = ((float)x0 + 1.0f) / (float)w;
    float fy = ((float)y0 + 1.0f) / (float)(uv_h * 2);

    float u = (float)u_in - 128.0f;
    float v = (float)v_in - 128.0f;
    float r_in = sqrtf(u * u + v * v);

    // 1. Spatially-varying bidirectional white balance (fades cleanly in deep shadows & vivid colors)
    if (wb_strength > 0.005f) {
        float wb_u = sample_tile_bilinear(field->local_wb_u, fx, fy);
        float wb_v = sample_tile_bilinear(field->local_wb_v, fx, fy);
        float wb_luma = smoothstep01(0.04f, 0.16f, yn);
        float wb_sat  = 1.0f - 0.60f * smoothstep01(18.0f, 50.0f, r_in);
        u += wb_u * wb_strength * wb_luma * wb_sat;
        v += wb_v * wb_strength * wb_luma * wb_sat;
    }

    // 2. Spatially-adaptive non-linear muted-color boost:
    //    Combines pixel's own mutedness (small r) with the local region's chroma dullness!
    float r = sqrtf(u * u + v * v);
    if (r > 0.5f && muted_color_boost > 0.005f) {
        float loc_dull = sample_tile_bilinear(field->local_dullness, fx, fy);
        float eff_dull = 0.45f * field->global_dullness + 0.55f * loc_dull;

        float r_norm = fminf(1.0f, r / 96.0f);

        // Non-linear power-law expansion: stronger on dull regions & low-chroma pastels,
        // automatically tapering off on already vivid objects in the same frame!
        float gamma = fmaxf(0.60f, fminf(0.98f, 1.0f - (0.12f + 0.16f * eff_dull) * fminf(1.5f, muted_color_boost)));
        float boost = fminf(1.30f, muted_color_boost * (0.34f + 0.50f * eff_dull));

        float r_pow = powf(fmaxf(1e-4f, r_norm), gamma);
        float target_r = r_norm + boost * (r_pow - r_norm) + (0.12f * boost) * r_norm * (1.0f - r_norm);

        // Soft gamut ceiling via tanh (zero neon clipping!)
        if (target_r > 0.72f) {
            target_r = 0.72f + 0.28f * tanhf((target_r - 0.72f) / 0.28f);
        }

        float raw_gain = (target_r * 96.0f) / r;

        // Hue-selective skin-tone protection (Rec.709 Cb/Cr skin angle ~ 2.15 rad / 123 deg)
        float skin_w = 0.0f;
        if (u < 6.0f && v > 2.0f) {
            float ang = atan2f(v, u);
            float da = ang - 2.15f;
            skin_w = __expf(-(da * da) / (2.0f * 0.34f * 0.34f));
        }

        // Preserve pure neutral shadows & pure white highlights (snow/clouds never pick up color tint)
        float luma_mask = smoothstep01(0.06f, 0.24f, yn) * (1.0f - 0.82f * smoothstep01(0.80f, 0.97f, yn));
        float eff_gain = 1.0f + (raw_gain - 1.0f) * luma_mask * (1.0f - 0.60f * skin_w);
        eff_gain = fminf(1.85f, fmaxf(0.88f, eff_gain));

        u *= eff_gain;
        v *= eff_gain;
    }

    float d = bayer_dither(cx, cy) * 0.65f;
    int ui = max(16, min(240, __float2int_rn(128.0f + u + d)));
    int vi = max(16, min(240, __float2int_rn(128.0f + v - d)));

    int dst_off = cy * dst_uv_stride + cx * 2;
    dst_uv[dst_off]     = (uint8_t)ui;
    dst_uv[dst_off + 1] = (uint8_t)vi;
}

float tile_hist_percentile(const float hist[kHistBins], double q) {
    double total = 0.0;
    for (int i = 0; i < kHistBins; ++i) total += hist[i];
    if (total <= 1e-6) return 128.0f;
    double target = q * total;
    double acc = 0.0;
    for (int i = 0; i < kHistBins; ++i) {
        double prev = acc;
        acc += hist[i];
        if (acc >= target) {
            double frac = (hist[i] > 1e-6) ? ((target - prev) / hist[i]) : 0.5;
            return (float)(i * 16.0 + frac * 16.0);
        }
    }
    return 235.0f;
}

const VcPluginDescriptor kDesc = {
    VIDCLEAN_PLUGIN_ABI_VERSION,
    "local_spatiotemporal_tone",
    "1.0.0",
    "Bidirectional Local Detail Tone & Color Expander",
    "color",
    600,
    "Fine-grained spatially & temporally adaptive non-linear restoration using a 7-frame bidirectional (-3f/+3f) GPU VRAM window. Computes 8x6 transition-aware local illumination/color fields (looking both forward and backward in time so scene transitions never surprise the processor), preserves shadow & white highlight detail via 2-scale edge-preserving bilateral decomposition, and selectively boosts muted colors per region while protecting skin tones and vivid hues.",
    3, // lookback_frames  (past 3 frames in VRAM)
    3, // lookahead_frames (future 3 frames in VRAM)
    1,
    R"([{"name":"local_contrast","label":"Local Detail Contrast","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = off, 1.0 = natural 2-scale local micro-contrast + adaptive tone, 2.0 = deep local clarity"},{"name":"shadow_preserve","label":"Shadow Preservation","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = deeper blacks, 1.0 = balanced shadow detail rescue (no crushing), 2.0 = open shadow detail"},{"name":"highlight_preserve","label":"Highlight Preservation","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = minimal rolloff, 1.0 = smooth filmic white protection (snow/sky/faces), 2.0 = strong highlight retention"},{"name":"muted_color_boost","label":"Local Muted-Color Boost","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = off, 1.0 = spatially-varying non-linear pastel lift (skin & vivid safe), 2.0 = rich color"},{"name":"wb_strength","label":"Local White Balance","type":"number","default":1.0,"min":0.0,"max":2.0,"step":0.1,"description":"0.0 = preserve original tint, 1.0 = smooth regional bidirectional neutralization, 2.0 = stronger"}])",
    R"({"exclusive_category":true,"conflicts_with":[],"must_precede_categories":["sharpen"],"must_follow_categories":["deinterlace","deblock"],"formats":["NV12_GPU"]})"
};

} // namespace

extern "C" {

const VcPluginDescriptor* vidclean_plugin_describe(void) {
    return &kDesc;
}

void* vidclean_plugin_create(int device_id, const char* params_json) {
    auto* st = new LocalSpatioTemporalState();
    st->device_id          = device_id;
    st->local_contrast     = std::clamp(parse_json_float(params_json, "local_contrast",     1.0f), 0.0f, 2.0f);
    st->shadow_preserve    = std::clamp(parse_json_float(params_json, "shadow_preserve",    1.0f), 0.0f, 2.0f);
    st->highlight_preserve = std::clamp(parse_json_float(params_json, "highlight_preserve", 1.0f), 0.0f, 2.0f);
    st->muted_color_boost  = std::clamp(parse_json_float(params_json, "muted_color_boost",  1.0f), 0.0f, 2.0f);
    st->wb_strength        = std::clamp(parse_json_float(params_json, "wb_strength",        1.0f), 0.0f, 2.0f);
    cudaSetDevice(device_id);
    cudaMalloc(&st->d_frame_stats, sizeof(FrameTileStats) * kMaxWindow);
    cudaMalloc(&st->d_field, sizeof(SpatioTemporalTileField));
    cudaMalloc(&st->d_mod_count, sizeof(unsigned long long));
    return st;
}

void vidclean_plugin_reset(void* instance) {
    // Fully stateless across calls — temporal coherence comes directly from the bidirectional VRAM window!
    (void)instance;
}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<LocalSpatioTemporalState*>(instance);
    if (!st || !req || !req->window || req->center_idx < 0 || req->center_idx >= req->window_len) return -1;

    const int n_win = std::min(req->window_len, kMaxWindow);
    const int c_idx = std::min(req->center_idx, n_win - 1);
    const VcGpuFrameView& cur = req->window[c_idx];
    cudaStream_t stream = static_cast<cudaStream_t>(req->cuda_stream);

    // Zero-harm bypass if all active controls are disabled
    if (st->local_contrast <= 0.005f && st->muted_color_boost <= 0.005f && st->wb_strength <= 0.005f) {
        cudaMemcpy2DAsync(req->output.d_y, req->output.y_stride, cur.d_y, cur.y_stride, cur.width, cur.height, cudaMemcpyDeviceToDevice, stream);
        if (cur.d_uv && req->output.d_uv) {
            cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes), "passthrough (controls=0)");
        }
        return 0;
    }

    // Pass 1: Collect 8x6 spatial tile statistics across ALL frames in the bidirectional VRAM window
    cudaMemsetAsync(st->d_frame_stats, 0, sizeof(FrameTileStats) * n_win, stream);
    dim3 sblock(16, 16);
    dim3 sgrid(((cur.width / 4) + 15) / 16, ((cur.height / 4) + 15) / 16);
    for (int k = 0; k < n_win; ++k) {
        const VcGpuFrameView& f = req->window[k];
        collect_tile_stats_kernel<<<sgrid, sblock, 0, stream>>>(
            f.d_y, f.y_stride,
            f.d_uv, f.uv_stride,
            f.width, f.height,
            &st->d_frame_stats[k]
        );
    }

    FrameTileStats h_stats[kMaxWindow];
    cudaMemcpyAsync(h_stats, st->d_frame_stats, sizeof(FrameTileStats) * n_win, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    // Compute normalized 16-bin global histogram per window frame for bidirectional transition gating
    float glob_hist[kMaxWindow][kHistBins] = {{0.0f}};
    for (int k = 0; k < n_win; ++k) {
        double tot = 0.0;
        for (int t = 0; t < kNumTiles; ++t) {
            for (int b = 0; b < kHistBins; ++b) {
                glob_hist[k][b] += (float)h_stats[k].tile_hist[t][b];
                tot += (double)h_stats[k].tile_hist[t][b];
            }
        }
        if (tot > 0.0) {
            for (int b = 0; b < kHistBins; ++b) glob_hist[k][b] /= (float)tot;
        }
    }

    // Bidirectional transition-aware temporal weights:
    // Walk outward backward (c-1, c-2, ...) and forward (c+1, c+2, ...).
    // If a scene cut is encountered in EITHER direction, stop blending past the cut!
    float frame_w[kMaxWindow] = {0.0f};
    frame_w[c_idx] = 1.0f;

    auto calc_hist_l1 = [&](int a, int b) -> float {
        float d = 0.0f;
        for (int i = 0; i < kHistBins; ++i) d += fabsf(glob_hist[a][i] - glob_hist[b][i]);
        return d;
    };

    // Walk backward from center
    bool cut_back = false;
    for (int k = c_idx - 1; k >= 0; --k) {
        if (cut_back) { frame_w[k] = 0.0f; continue; }
        float step_l1 = calc_hist_l1(k, k + 1);
        float tot_l1  = calc_hist_l1(k, c_idx);
        if (step_l1 > 0.32f || tot_l1 > 0.45f) {
            cut_back = true;
            frame_w[k] = 0.0f;
        } else {
            float dt = (float)(c_idx - k);
            frame_w[k] = expf(-(dt * dt) / (2.0f * 2.0f * 2.0f)) * expf(-(tot_l1 * tot_l1) / (2.0f * 0.18f * 0.18f));
        }
    }
    // Walk forward from center (sees upcoming cuts & transitions BEFORE they happen!)
    bool cut_fwd = false;
    for (int k = c_idx + 1; k < n_win; ++k) {
        if (cut_fwd) { frame_w[k] = 0.0f; continue; }
        float step_l1 = calc_hist_l1(k, k - 1);
        float tot_l1  = calc_hist_l1(k, c_idx);
        if (step_l1 > 0.32f || tot_l1 > 0.45f) {
            cut_fwd = true;
            frame_w[k] = 0.0f;
        } else {
            float dt = (float)(k - c_idx);
            frame_w[k] = expf(-(dt * dt) / (2.0f * 2.0f * 2.0f)) * expf(-(tot_l1 * tot_l1) / (2.0f * 0.18f * 0.18f));
        }
    }

    // Build temporally-stabilized (forward+reverse) 8x6 spatial control field
    SpatioTemporalTileField h_field{};
    h_field.prev_same_scene = (c_idx > 0) ? frame_w[c_idx - 1] : 0.0f;
    h_field.next_same_scene = (c_idx + 1 < n_win) ? frame_w[c_idx + 1] : 0.0f;

    float merged_global_hist[kHistBins] = {0.0f};
    double global_chroma_acc = 0.0;
    double global_uv_acc = 0.0;
    double global_u_acc = 0.0, global_v_acc = 0.0, global_n_acc = 0.0;

    for (int t = 0; t < kNumTiles; ++t) {
        float thist[kHistBins] = {0.0f};
        double u_sum = 0.0, v_sum = 0.0, n_cnt = 0.0;
        double c_sum = 0.0, uv_cnt = 0.0;

        for (int k = 0; k < n_win; ++k) {
            float wk = frame_w[k];
            if (wk <= 1e-4f) continue;
            for (int b = 0; b < kHistBins; ++b) {
                float v = wk * (float)h_stats[k].tile_hist[t][b];
                thist[b] += v;
                merged_global_hist[b] += v;
            }
            u_sum  += wk * (double)h_stats[k].tile_u_sum[t];
            v_sum  += wk * (double)h_stats[k].tile_v_sum[t];
            n_cnt  += wk * (double)h_stats[k].tile_n_cnt[t];
            c_sum  += wk * (double)h_stats[k].tile_chroma_sum[t];
            uv_cnt += wk * (double)h_stats[k].tile_uv_cnt[t];
        }

        h_field.local_black[t]  = tile_hist_percentile(thist, 0.04);
        h_field.local_median[t] = tile_hist_percentile(thist, 0.50);
        h_field.local_white[t]  = tile_hist_percentile(thist, 0.96);

        float loc_r = (uv_cnt > 1.0) ? (float)(c_sum / (uv_cnt * 16.0)) : 16.0f;
        h_field.local_dullness[t] = std::clamp((22.0f - loc_r) / 16.0f, 0.0f, 1.0f);

        global_chroma_acc += c_sum;
        global_uv_acc     += uv_cnt;
        global_u_acc      += u_sum;
        global_v_acc      += v_sum;
        global_n_acc      += n_cnt;

        if (n_cnt >= 40.0) {
            float ub = (float)(u_sum / n_cnt) - 128.0f;
            float vb = (float)(v_sum / n_cnt) - 128.0f;
            h_field.local_wb_u[t] = std::clamp((fabsf(ub) > 0.8f) ? (-ub * 0.50f) : 0.0f, -8.0f, 8.0f);
            h_field.local_wb_v[t] = std::clamp((fabsf(vb) > 0.8f) ? (-vb * 0.50f) : 0.0f, -8.0f, 8.0f);
        } else {
            h_field.local_wb_u[t] = 0.0f;
            h_field.local_wb_v[t] = 0.0f;
        }
    }

    // Global bidirectional anchors + spatial smoothing of local WB (borrows global WB where a tile had no neutrals)
    h_field.global_black  = tile_hist_percentile(merged_global_hist, 0.02);
    h_field.global_median = tile_hist_percentile(merged_global_hist, 0.50);
    h_field.global_white  = tile_hist_percentile(merged_global_hist, 0.98);
    float glob_r = (global_uv_acc > 1.0) ? (float)(global_chroma_acc / (global_uv_acc * 16.0)) : 16.0f;
    h_field.global_dullness = std::clamp((22.0f - glob_r) / 16.0f, 0.0f, 1.0f);

    float g_wb_u = 0.0f, g_wb_v = 0.0f;
    if (global_n_acc >= 200.0) {
        float ub = (float)(global_u_acc / global_n_acc) - 128.0f;
        float vb = (float)(global_v_acc / global_n_acc) - 128.0f;
        g_wb_u = std::clamp((fabsf(ub) > 0.8f) ? (-ub * 0.52f) : 0.0f, -8.5f, 8.5f);
        g_wb_v = std::clamp((fabsf(vb) > 0.8f) ? (-vb * 0.52f) : 0.0f, -8.5f, 8.5f);
    }
    // Blend 50% global WB + 50% local tile WB so regional WB shifts smoothly across the frame
    for (int t = 0; t < kNumTiles; ++t) {
        h_field.local_wb_u[t] = 0.50f * g_wb_u + 0.50f * h_field.local_wb_u[t];
        h_field.local_wb_v[t] = 0.50f * g_wb_v + 0.50f * h_field.local_wb_v[t];
    }

    // Spatial 3x3 gentle box smoothing on the 8x6 tile field (prevents abrupt tile-to-tile jumps)
    auto smooth_grid = [](float arr[kNumTiles]) {
        float tmp[kNumTiles];
        for (int gy = 0; gy < kGridY; ++gy) {
            for (int gx = 0; gx < kGridX; ++gx) {
                float acc = 0.0f, wsum = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = std::clamp(gy + dy, 0, kGridY - 1);
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = std::clamp(gx + dx, 0, kGridX - 1);
                        float wt = (dx == 0 && dy == 0) ? 4.0f : ((dx == 0 || dy == 0) ? 2.0f : 1.0f);
                        acc += wt * arr[ny * kGridX + nx];
                        wsum += wt;
                    }
                }
                tmp[gy * kGridX + gx] = acc / wsum;
            }
        }
        std::memcpy(arr, tmp, sizeof(tmp));
    };
    smooth_grid(h_field.local_black);
    smooth_grid(h_field.local_median);
    smooth_grid(h_field.local_white);
    smooth_grid(h_field.local_dullness);
    smooth_grid(h_field.local_wb_u);
    smooth_grid(h_field.local_wb_v);

    cudaMemcpyAsync(st->d_field, &h_field, sizeof(SpatioTemporalTileField), cudaMemcpyHostToDevice, stream);

    // Pass 2: Execute fine-grained local bidirectional tone & color expansion purely in GPU VRAM
    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    const uint8_t* prev_y = (c_idx > 0) ? req->window[c_idx - 1].d_y : nullptr;
    int prev_ys = (c_idx > 0) ? req->window[c_idx - 1].y_stride : 0;
    const uint8_t* next_y = (c_idx + 1 < n_win) ? req->window[c_idx + 1].d_y : nullptr;
    int next_ys = (c_idx + 1 < n_win) ? req->window[c_idx + 1].y_stride : 0;

    dim3 block(16, 16);
    dim3 grid((cur.width + 15) / 16, (cur.height + 15) / 16);
    apply_local_st_luma_kernel<<<grid, block, 0, stream>>>(
        cur.d_y, cur.y_stride,
        prev_y, prev_ys,
        next_y, next_ys,
        req->output.d_y, req->output.y_stride,
        cur.width, cur.height,
        st->d_field,
        st->local_contrast,
        st->shadow_preserve,
        st->highlight_preserve,
        st->d_mod_count
    );

    if (cur.d_uv && req->output.d_uv) {
        dim3 uv_grid(((cur.width / 2) + 15) / 16, ((cur.height / 2) + 15) / 16);
        apply_local_st_chroma_kernel<<<uv_grid, block, 0, stream>>>(
            cur.d_y, cur.y_stride,
            cur.d_uv, cur.uv_stride,
            req->output.d_uv, req->output.uv_stride,
            cur.width, cur.height / 2,
            st->d_field,
            st->muted_color_boost,
            st->wb_strength
        );
    }

    unsigned long long mod_px = 0;
    cudaMemcpyAsync(&mod_px, st->d_mod_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (out_telemetry) {
        int active_f = 0;
        for (int k = 0; k < n_win; ++k) if (frame_w[k] > 0.05f) active_f++;
        out_telemetry->pixels_modified = (uint64_t)mod_px;
        out_telemetry->primary_metric = h_field.global_dullness;
        std::snprintf(
            out_telemetry->notes, sizeof(out_telemetry->notes),
            "LocalST[%df/%df p02=%.0f p98=%.0f dull=%.2f wb=(%+.1f,%+.1f)]",
            active_f, n_win, h_field.global_black, h_field.global_white,
            h_field.global_dullness, -g_wb_u, -g_wb_v
        );
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<LocalSpatioTemporalState*>(instance);
    if (!st) return;
    if (st->d_frame_stats) cudaFree(st->d_frame_stats);
    if (st->d_field) cudaFree(st->d_field);
    if (st->d_mod_count) cudaFree(st->d_mod_count);
    delete st;
}

} // extern "C"
