#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

static constexpr int kMaxHints = 8;
static constexpr int kMaxRois  = 8;
static constexpr int kTileSize = 32;

struct BugHint {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    float est_alpha = 0.65f;
    int deblendable = 0;
    std::string mask_path;
    std::string gx_path;
    std::string gy_path;
    std::string s_path;
    std::string cy_path;
    bool mask_loaded = false;
    bool has_grad_prior = false;
    bool has_deblend_maps = false;
    // Per-hint independent GPU VRAM buffers (w*h) so overlapping corner BUGs/promos NEVER collide!
    uint8_t* d_mask   = nullptr;
    float*   d_gx     = nullptr;
    float*   d_gy     = nullptr;
    float*   d_s_map  = nullptr; // 1 - alpha(x,y)
    float*   d_cy_map = nullptr; // alpha(x,y) * L_y(x,y)
};

struct ActiveRoi {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;
    float est_alpha = 0.65f;
    float gate = 1.0f;
    int hint_idx = -1; // index into st->hints (-1 for unhinted auto_discover corner)
    int slide_dx = 0;  // v4.2.0: per-frame horizontal slide offset for animated banners
    int slide_dy = 0;  // v4.2.0: per-frame vertical slide offset for animated banners
};

struct BugRemovalState {
    int device_id = 0;
    int width = 0;
    int height = 0;
    int frames_seen = 0;
    int distinct_scenes_seen = 0;
    int last_scene_frame = -1000;

    // User-tunable parameters (self-calibrating defaults — composable technique switches!)
    float strength        = 1.0f; // 0.0..1.5
    float auto_discover   = 0.0f; // 0.0..1.0 (off by default: VRAM multi-scene hint probe already scans all 4 corners!)
    float temporal_weight = 1.0f; // 0.0..2.0 (Stage 1: 49-frame bidirectional motion-compensated propagation)
    float spatial_inpaint = 1.0f; // 0.0..1.0 (Stage 2: harmonic + structure-tensor anisotropic diffusion)
    float deblend_detail  = 1.0f; // 0.0..1.5 (Stage 0/1: exact inverse-alpha de-blending for translucent BUGs)
    float clone_stamp     = 1.0f; // 0.0..1.5 (Stage 2b: adjacent exemplar patch-clone + X-Y edge blend)
    float seam_align      = 1.0f; // 0.0..1.0 (Stage 2c: v4.2.0 per-column vertical Y/U/V boundary seam alignment)
    float ai_touchup      = 0.0f; // 0.0..1.0 (Stage 3: seam-gated keyframe-sparse local-crop AI touch-up via Host)
    int   max_ai_keyframes = 15;  // Hard per-movie AI keyframe budget cap (prevents multi-hour renders!)
    float self_check      = 1.0f; // 0.0..1.0 (post-removal heatmap verifier + pre-modified pixel restoration)

    int   ai_calls_used   = 0;
    int   ai_kf_reuses    = 0;
    float last_ai_quality = 0.0f;
    float last_seam_err   = 0.0f;

    struct AiKeyframeSlot {
        bool valid = false;
        int crop_x0 = 0, crop_y0 = 0, crop_w = 0, crop_h = 0;
        int kf_frame = -10000;
        float quality = 0.0f;
        uint8_t* d_kf_y = nullptr;
        uint8_t* d_kf_uv = nullptr;
        uint8_t* d_kf_ref_y = nullptr;
    };
    AiKeyframeSlot ai_kfs[kMaxRois];

    std::vector<BugHint> hints;

    // Persistent GPU VRAM buffers
    uint8_t* d_hint_mask   = nullptr; // W*H: 0..255 prior stroke mask from BUG blueprint
    float*   d_hint_gx     = nullptr; // W*H: expected signed Sobel X prior
    float*   d_hint_gy     = nullptr; // W*H: expected signed Sobel Y prior
    float*   d_hint_alpha  = nullptr; // W*H: per-pixel estimated alpha 0..1

    uint8_t* d_last_scene_y = nullptr; // W*H: last distinct scene Y snapshot (for multi-scene cut gating!)
    uint8_t* d_deglow_y    = nullptr; // W*H: de-glowed Y scratch for opaque BUGs with translucent radial glow halo
    uint8_t* d_deglow_uv   = nullptr; // W*(H/2): de-glowed UV scratch for opaque BUGs with translucent radial glow halo
    float*   d_ema_gx      = nullptr; // W*H: online running signed Sobel X (updated ONLY on distinct scene cuts!)
    float*   d_ema_gy      = nullptr; // W*H: online running signed Sobel Y
    float*   d_ema_mag     = nullptr; // W*H: online running gradient magnitude

    uint8_t* d_bin_a       = nullptr; // W*H: morphology scratch A
    uint8_t* d_bin_b       = nullptr; // W*H: morphology scratch B
    float*   d_active_mask = nullptr; // W*H: final per-frame soft mask 0..1

    float*   d_work_y0     = nullptr; // W*H: ping-pong luma solver A
    float*   d_work_y1     = nullptr; // W*H: ping-pong luma solver B
    float*   d_work_u0     = nullptr; // (W/2)*(H/2): chroma U solver A
    float*   d_work_u1     = nullptr; // (W/2)*(H/2): chroma U solver B
    float*   d_work_v0     = nullptr; // (W/2)*(H/2): chroma V solver A
    float*   d_work_v1     = nullptr; // (W/2)*(H/2): chroma V solver B

    float*   d_tx          = nullptr; // W*H: structure tensor tangent X
    float*   d_ty          = nullptr; // W*H: structure tensor tangent Y
    float*   d_coh         = nullptr; // W*H: structure tensor coherence 0..1

    float*   d_temp_y      = nullptr; // W*H: temporal clean Y accumulator
    float*   d_temp_u      = nullptr; // (W/2)*(H/2): temporal clean U accumulator
    float*   d_temp_v      = nullptr; // (W/2)*(H/2): temporal clean V accumulator
    float*   d_temp_w      = nullptr; // W*H: temporal clean confidence weight
    float*   d_temp_w_uv   = nullptr; // (W/2)*(H/2): temporal clean UV weight

    // Per-tile motion vectors for current ROI (max 64x64 tiles = 4096)
    float*   d_mv_x        = nullptr;
    float*   d_mv_y        = nullptr;
    float*   d_mv_sad      = nullptr;
    float*   d_mv_dc       = nullptr;

    // 4x4-tile Exemplar Clone-Stamp offset field (max 32768 tiles = 1024x512 ROI)
    int16_t* d_clone_dx    = nullptr;
    int16_t* d_clone_dy    = nullptr;
    int16_t* d_clone_dx_s  = nullptr;
    int16_t* d_clone_dy_s  = nullptr;

    // Presence correlation scratch (4 floats) + post-removal heatmap self-check stats (8 floats)
    float*   d_corr_acc    = nullptr; // 8 floats
    unsigned long long* d_mod_count = nullptr;
};

// ----------------------------------------------------------------------------
// Lightweight JSON helpers (no external JSON dependency in .cu plugin)
// ----------------------------------------------------------------------------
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

std::string parse_json_string(const char* obj_start, const char* obj_end, const char* key) {
    if (!obj_start || !obj_end || !key) return "";
    char pat[96];
    std::snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = std::strstr(obj_start, pat);
    if (!p || p >= obj_end) return "";
    p = std::strchr(p + std::strlen(pat), ':');
    if (!p || p >= obj_end) return "";
    p++;
    while (p < obj_end && (*p == ' ' || *p == '\t')) p++;
    if (p >= obj_end || *p != '"') return "";
    p++;
    std::string out;
    while (p < obj_end && *p != '"') {
        if (*p == '\\' && (p + 1) < obj_end) {
            p++;
        }
        out.push_back(*p++);
    }
    return out;
}

int parse_json_int_range(const char* obj_start, const char* obj_end, const char* key, int fallback) {
    if (!obj_start || !obj_end || !key) return fallback;
    char pat[96];
    std::snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = std::strstr(obj_start, pat);
    if (!p || p >= obj_end) return fallback;
    p = std::strchr(p + std::strlen(pat), ':');
    if (!p || p >= obj_end) return fallback;
    p++;
    while (p < obj_end && (*p == ' ' || *p == '\t')) p++;
    char* endp = nullptr;
    long v = std::strtol(p, &endp, 10);
    return (endp && endp != p) ? (int)v : fallback;
}

float parse_json_float_range(const char* obj_start, const char* obj_end, const char* key, float fallback) {
    if (!obj_start || !obj_end || !key) return fallback;
    char pat[96];
    std::snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = std::strstr(obj_start, pat);
    if (!p || p >= obj_end) return fallback;
    p = std::strchr(p + std::strlen(pat), ':');
    if (!p || p >= obj_end) return fallback;
    p++;
    while (p < obj_end && (*p == ' ' || *p == '\t')) p++;
    char* endp = nullptr;
    float v = std::strtof(p, &endp);
    return (endp && endp != p && std::isfinite(v)) ? v : fallback;
}

void parse_bug_hints(const char* json_str, std::vector<BugHint>& out) {
    out.clear();
    if (!json_str) return;
    const char* p = std::strstr(json_str, "\"bug_hints\"");
    if (!p) return;
    p = std::strchr(p, '[');
    if (!p) return;
    p++;
    while (*p && out.size() < kMaxHints) {
        const char* obj_s = std::strchr(p, '{');
        const char* arr_e = std::strchr(p, ']');
        if (!obj_s || (arr_e && arr_e < obj_s)) break;
        const char* obj_e = std::strchr(obj_s, '}');
        if (!obj_e) break;

        BugHint h;
        h.x = parse_json_int_range(obj_s, obj_e, "x", 0);
        h.y = parse_json_int_range(obj_s, obj_e, "y", 0);
        h.w = parse_json_int_range(obj_s, obj_e, "w", 0);
        h.h = parse_json_int_range(obj_s, obj_e, "h", 0);
        h.est_alpha = parse_json_float_range(obj_s, obj_e, "alpha", 0.65f);
        h.deblendable = parse_json_int_range(obj_s, obj_e, "deblendable", 0);
        h.mask_path = parse_json_string(obj_s, obj_e, "mask_path");
        h.gx_path   = parse_json_string(obj_s, obj_e, "gx_path");
        h.gy_path   = parse_json_string(obj_s, obj_e, "gy_path");
        h.s_path    = parse_json_string(obj_s, obj_e, "s_path");
        h.cy_path   = parse_json_string(obj_s, obj_e, "cy_path");
        if (h.w >= 12 && h.h >= 8) {
            out.push_back(std::move(h));
        }
        p = obj_e + 1;
    }
}

// ----------------------------------------------------------------------------
// CUDA Device Helpers & Kernels
// ----------------------------------------------------------------------------
__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(hi, fmaxf(lo, v));
}

__device__ __forceinline__ float sample_y_bilinear(
    const uint8_t* __restrict__ y_plane, int stride, int w, int h, float fx, float fy
) {
    fx = clampf(fx, 0.0f, (float)(w - 1));
    fy = clampf(fy, 0.0f, (float)(h - 1));
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    int x1 = min(w - 1, x0 + 1);
    int y1 = min(h - 1, y0 + 1);
    float wx = fx - (float)x0;
    float wy = fy - (float)y0;
    float v00 = (float)y_plane[y0 * stride + x0];
    float v10 = (float)y_plane[y0 * stride + x1];
    float v01 = (float)y_plane[y1 * stride + x0];
    float v11 = (float)y_plane[y1 * stride + x1];
    return (v00 + wx * (v10 - v00)) * (1.0f - wy) + (v01 + wx * (v11 - v01)) * wy;
}

__device__ __forceinline__ float sample_f_bilinear(
    const float* __restrict__ buf, int w, int h, float fx, float fy
) {
    fx = clampf(fx, 0.0f, (float)(w - 1));
    fy = clampf(fy, 0.0f, (float)(h - 1));
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    int x1 = min(w - 1, x0 + 1);
    int y1 = min(h - 1, y0 + 1);
    float wx = fx - (float)x0;
    float wy = fy - (float)y0;
    float v00 = buf[y0 * w + x0];
    float v10 = buf[y0 * w + x1];
    float v01 = buf[y1 * w + x0];
    float v11 = buf[y1 * w + x1];
    return (v00 + wx * (v10 - v00)) * (1.0f - wy) + (v01 + wx * (v11 - v01)) * wy;
}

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

// Kernel 1a: Fast subsampled scene-change detector (16x16 stride -> <0.02ms)
__global__ void scene_diff_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ ref_y, int w, int h,
    float* __restrict__ out_acc // [0]=sad_sum, [1]=cnt
) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 16;
    if (x >= w || y >= h) return;
    float d = fabsf((float)cur_y[y * cur_stride + x] - (float)ref_y[y * w + x]);
    atomicAdd(&out_acc[0], d);
    atomicAdd(&out_acc[1], 1.0f);
}

// Kernel 1b: Update online perimeter signed-gradient EMA ONLY on distinct scene cuts + detect active static strokes
__global__ void update_ema_and_discover_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ hint_mask,
    float* __restrict__ ema_gx,
    float* __restrict__ ema_gy,
    float* __restrict__ ema_mag,
    uint8_t* __restrict__ out_bin,
    int w, int h,
    int distinct_scenes_seen,
    int is_new_scene,
    float auto_discover
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;

    // Restrict online self-discovery strictly to perimeter zones (outer 22% top/bottom, 26% left/right)
    // and ignore 6px outer overscan border (pillarbox/letterbox seams)
    bool in_border = (x < 6 || x >= w - 6 || y < 6 || y >= h - 6);
    int bh = (int)(h * 0.22f);
    int bw = (int)(w * 0.26f);
    bool in_perim = !in_border && (y < bh || y >= h - bh || x < bw || x >= w - bw);

    if (!in_perim) {
        out_bin[idx] = 0;
        return;
    }

    float gx = 0.0f, gy = 0.0f;
    sobel3x3(cur_y, cur_stride, w, h, x, y, gx, gy);
    float mag = sqrtf(gx * gx + gy * gy);

    float egx = ema_gx[idx];
    float egy = ema_gy[idx];
    float emg = ema_mag[idx];

    // Update EMA STRICTLY when a genuinely new scene cut occurs (so static trees/houses NEVER accumulate!)
    if (is_new_scene) {
        float decay = (distinct_scenes_seen <= 10) ? (1.0f / (float)max(1, distinct_scenes_seen)) : 0.10f;
        egx = egx + decay * (gx  - egx);
        egy = egy + decay * (gy  - egy);
        emg = emg + decay * (mag - emg);
        ema_gx[idx]  = egx;
        ema_gy[idx]  = egy;
        ema_mag[idx] = emg;
    }

    uint8_t disc = 0;
    // Require >= 15 genuinely DISTINCT scenes spaced >= 450 frames apart (immune to shot-reverse-shot conversations!)
    if (auto_discover > 0.05f && distinct_scenes_seen >= 15) {
        float smag = sqrtf(egx * egx + egy * egy);
        float cons = smag / (emg + 8.0f);
        float persist = smag * cons;
        // Require BOTH strong multi-scene persistence AND current-frame signed-gradient agreement!
        float dot = gx * egx + gy * egy;
        float cur_agree = dot / (mag * smag + 25.0f);
        if (persist >= (38.0f / fmaxf(0.4f, auto_discover)) && cons >= 0.62f && cur_agree >= 0.45f) {
            disc = 1;
        }
    }
    out_bin[idx] = disc;
}

// Kernel 2: Measure per-frame signed-gradient correlation inside a hinted BUG/banner ROI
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

// Kernel 2b: Stamp a verified per-hint mask/grad into the active W*H scratch planes (supports slide_dx/dy!)
__global__ void stamp_hint_into_scratch_kernel(
    const uint8_t* __restrict__ h_mask,
    const float* __restrict__ h_gx,
    const float* __restrict__ h_gy,
    int hx, int hy, int hw, int hh,
    int slide_dx, int slide_dy,
    uint8_t* __restrict__ dst_mask,
    float* __restrict__ dst_gx,
    float* __restrict__ dst_gy,
    int x0, int y0, int x1, int y1,
    int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    int idx = y * w + x;
    int rx = x - (hx + slide_dx);
    int ry = y - (hy + slide_dy);
    if (h_mask && rx >= 0 && rx < hw && ry >= 0 && ry < hh) {
        int ridx = ry * hw + rx;
        dst_mask[idx] = h_mask[ridx];
        dst_gx[idx]   = h_gx ? h_gx[ridx] : 0.0f;
        dst_gy[idx]   = h_gy ? h_gy[ridx] : 0.0f;
    } else {
        dst_mask[idx] = 0;
        dst_gx[idx]   = 0.0f;
        dst_gy[idx]   = 0.0f;
    }
}

// Kernel 3: Fast binary dilation/erosion inside ROI (radius r)
__global__ void morph_roi_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int x0, int y0, int x1, int y1,
    int w, int h,
    int rad,
    int is_dilate
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    uint8_t res = is_dilate ? 0 : 1;
    for (int dy = -rad; dy <= rad; ++dy) {
        int ny = min(h - 1, max(0, y + dy));
        for (int dx = -rad; dx <= rad; ++dx) {
            if (dx * dx + dy * dy > rad * rad + 1) continue;
            int nx = min(w - 1, max(0, x + dx));
            uint8_t v = src[ny * w + nx];
            if (is_dilate) {
                if (v) { res = 1; break; }
            } else {
                if (!v) { res = 0; break; }
            }
        }
        if ((is_dilate && res) || (!is_dilate && !res)) break;
    }
    dst[y * w + x] = res;
}

// Kernel 4: Combine locally-verified hint mask + online discovered mask into soft feathered active_mask
__global__ void compose_active_mask_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ hint_mask,
    const float* __restrict__ hint_gx,
    const float* __restrict__ hint_gy,
    const uint8_t* __restrict__ disc_mask,
    const float* __restrict__ h_s_map,
    const float* __restrict__ h_cy_map,
    int hx, int hy, int hw, int hh,
    int promote_heavy_glow,
    int is_wide_banner,
    float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1,
    int w, int h,
    float hint_gate
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    // Local 15x15 signed-gradient check: suppress sub-regions with ZERO/negative match,
    // while keeping full strength when ROI is confirmed active (and NEVER suppressing
    // flat solid-color interiors of verified wide banners where local interior edges are 0!).
    float local_gate = hint_gate;
    if (!is_wide_banner && hint_gate > 0.02f && hint_gate < 0.70f && hint_mask[y * w + x] >= 180) {
        float dot = 0.0f, cur_sq = 0.0f, ref_sq = 0.0f;
        for (int dy = -8; dy <= 8; dy += 2) {
            int ny = min(h - 2, max(1, y + dy));
            for (int dx = -8; dx <= 8; dx += 2) {
                int nx = min(w - 2, max(1, x + dx));
                int nidx = ny * w + nx;
                if (hint_mask[nidx] < 180) continue;
                float rgx = hint_gx[nidx];
                float rgy = hint_gy[nidx];
                float r2 = rgx * rgx + rgy * rgy;
                if (r2 < 20.0f) continue;
                float cgx = 0.0f, cgy = 0.0f;
                sobel3x3(cur_y, cur_stride, w, h, nx, ny, cgx, cgy);
                dot    += cgx * rgx + cgy * rgy;
                cur_sq += cgx * cgx + cgy * cgy;
                ref_sq += r2;
            }
        }
        if (ref_sq > 80.0f) {
            float lcorr = dot / sqrtf(fmaxf(1e-4f, cur_sq * ref_sq));
            float t = clampf((lcorr - 0.04f) / 0.14f, 0.0f, 1.0f);
            local_gate *= (t * t * (3.0f - 2.0f * t));
        }
    }

    // 3x3 soft feathering for seamless edges:
    //  - Hard strokes (hint_mask >= 180): full active_mask
    //  - Heavy opaque glow core trapped between letters (hint_mask 48..179 with |cy|>28 or s<0.62):
    //    promoted into active_mask so Clone-Stamp replaces it with clean wood instead of leaking white!
    //  - Outer soft translucent glow ring: stays 0 in active_mask (handled by YUV inverse-alpha de-glow).
    float sum = 0.0f;
    float wsum = 0.0f;
    float center_core = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = min(h - 1, max(0, y + dy));
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = min(w - 1, max(0, x + dx));
            int nidx = ny * w + nx;
            uint8_t hmv = hint_mask[nidx];
            float hm = 0.0f;
            if (hmv >= 180) {
                hm = ((float)hmv * (1.0f / 255.0f)) * local_gate;
            } else if (promote_heavy_glow && hmv >= 48 && h_s_map && h_cy_map) {
                int rx = nx - hx;
                int ry = ny - hy;
                if (rx >= 0 && rx < hw && ry >= 0 && ry < hh) {
                    int ridx = ry * hw + rx;
                    if (fabsf(h_cy_map[ridx]) > 28.0f || h_s_map[ridx] < 0.62f) {
                        hm = local_gate;
                    }
                }
            }
            float dm = (disc_mask[nidx] > 0) ? 1.0f : 0.0f;
            float m = fmaxf(hm, dm);
            float wt = (dx == 0 && dy == 0) ? 4.0f : ((dx == 0 || dy == 0) ? 2.0f : 1.0f);
            sum += wt * m;
            wsum += wt;
            if (dx == 0 && dy == 0) center_core = m;
        }
    }
    float soft = fmaxf(center_core, sum / wsum);
    active_mask[y * w + x] = clampf(soft, 0.0f, 1.0f);
}

// Kernel 5: Masked Coarse-to-Fine Block-Matching Motion Estimation (1 block per 32x32 tile!)
// Evaluates SAD STRICTLY on CLEAN (unmasked) pixels so the static BUG NEVER drags MV to (0,0)!
__global__ void estimate_tile_mv_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ nb_y,  int nb_stride,
    const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1,
    int tiles_x, int tiles_y,
    int w, int h,
    float* __restrict__ mv_x,
    float* __restrict__ mv_y,
    float* __restrict__ mv_sad,
    float* __restrict__ mv_dc
) {
    int tx_i = blockIdx.x;
    int ty_i = blockIdx.y;
    if (tx_i >= tiles_x || ty_i >= tiles_y) return;

    int tid = threadIdx.x; // 0..127
    int bx = x0 + tx_i * kTileSize;
    int by = y0 + ty_i * kTileSize;

    // Coarse search: dx, dy in [-18..+18] step 3 -> 13x13 = 169 candidates (strided over 128 threads)
    __shared__ float s_best_sad[128];
    __shared__ int   s_best_dx[128];
    __shared__ int   s_best_dy[128];

    float my_best = 1e9f;
    int my_dx = 0, my_dy = 0;

    for (int cand = tid; cand < 169; cand += 128) {
        int cdx = (cand % 13 - 6) * 3;
        int cdy = (cand / 13 - 6) * 3;
        float sad = 0.0f;
        int cnt = 0;
        // Sample every 2nd pixel across expanded 40x40 clean neighborhood around tile
        for (int py = -4; py < kTileSize + 4; py += 2) {
            int gy = by + py;
            int ny = gy + cdy;
            if (gy < 0 || gy >= h || ny < 0 || ny >= h) continue;
            for (int px = -4; px < kTileSize + 4; px += 2) {
                int gx = bx + px;
                int nx = gx + cdx;
                if (gx < 0 || gx >= w || nx < 0 || nx >= w) continue;
                if (active_mask[gy * w + gx] > 0.08f) continue;
                if (active_mask[ny * w + nx] > 0.08f) continue;
                float d = fabsf((float)cur_y[gy * cur_stride + gx] - (float)nb_y[ny * nb_stride + nx]);
                sad += d;
                cnt++;
            }
        }
        if (cnt >= 48) {
            float avg = sad / (float)cnt;
            if (avg < my_best) {
                my_best = avg;
                my_dx = cdx;
                my_dy = cdy;
            }
        }
    }

    s_best_sad[tid] = my_best;
    s_best_dx[tid]  = my_dx;
    s_best_dy[tid]  = my_dy;
    __syncthreads();

    // Parallel reduction to find coarse best
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && s_best_sad[tid + s] < s_best_sad[tid]) {
            s_best_sad[tid] = s_best_sad[tid + s];
            s_best_dx[tid]  = s_best_dx[tid + s];
            s_best_dy[tid]  = s_best_dy[tid + s];
        }
        __syncthreads();
    }

    int base_dx = s_best_dx[0];
    int base_dy = s_best_dy[0];

    // Fine search: [-2..+2] x [-2..+2] = 25 candidates around coarse best
    float fine_best = 1e9f;
    int fine_dx = base_dx, fine_dy = base_dy;
    float fine_dc = 0.0f;

    if (tid < 25) {
        int fdx = base_dx + (tid % 5) - 2;
        int fdy = base_dy + (tid / 5) - 2;
        float sad = 0.0f;
        float dc_sum = 0.0f;
        int cnt = 0;
        for (int py = -4; py < kTileSize + 4; py += 2) {
            int gy = by + py;
            int ny = gy + fdy;
            if (gy < 0 || gy >= h || ny < 0 || ny >= h) continue;
            for (int px = -4; px < kTileSize + 4; px += 2) {
                int gx = bx + px;
                int nx = gx + fdx;
                if (gx < 0 || gx >= w || nx < 0 || nx >= w) continue;
                if (active_mask[gy * w + gx] > 0.08f) continue;
                if (active_mask[ny * w + nx] > 0.08f) continue;
                float cval = (float)cur_y[gy * cur_stride + gx];
                float nval = (float)nb_y[ny * nb_stride + nx];
                sad += fabsf(cval - nval);
                dc_sum += (cval - nval);
                cnt++;
            }
        }
        if (cnt >= 48) {
            fine_best = sad / (float)cnt;
            fine_dx = fdx;
            fine_dy = fdy;
            fine_dc = clampf(dc_sum / (float)cnt, -14.0f, 14.0f);
        }
    }

    __shared__ float s_dc[25];
    if (tid < 25) {
        s_best_sad[tid] = fine_best;
        s_best_dx[tid]  = fine_dx;
        s_best_dy[tid]  = fine_dy;
        s_dc[tid]       = fine_dc;
    }
    __syncthreads();

    if (tid == 0) {
        float best = 1e9f;
        int bdx = 0, bdy = 0;
        float bdc = 0.0f;
        for (int i = 0; i < 25; ++i) {
            if (s_best_sad[i] < best) {
                best = s_best_sad[i];
                bdx = s_best_dx[i];
                bdy = s_best_dy[i];
                bdc = s_dc[i];
            }
        }
        int out_i = ty_i * tiles_x + tx_i;
        mv_x[out_i]   = (float)bdx;
        mv_y[out_i]   = (float)bdy;
        mv_sad[out_i] = best;
        mv_dc[out_i]  = bdc;
    }
}

// Kernel 6: Accumulate Motion-Compensated Clean Temporal Samples into (d_temp_y, d_temp_u, d_temp_v)
__global__ void gather_temporal_clean_kernel(
    const uint8_t* __restrict__ nb_y,  int nb_y_stride,
    const uint8_t* __restrict__ nb_uv, int nb_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ mv_x,
    const float* __restrict__ mv_y,
    const float* __restrict__ mv_sad,
    const float* __restrict__ mv_dc,
    int x0, int y0, int x1, int y1,
    int tiles_x, int tiles_y,
    int w, int h,
    float time_decay,
    float* __restrict__ temp_y,
    float* __restrict__ temp_w,
    float* __restrict__ temp_u,
    float* __restrict__ temp_v,
    float* __restrict__ temp_w_uv
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    int idx = y * w + x;
    if (active_mask[idx] < 0.03f) return;

    int tx_i = min(tiles_x - 1, max(0, (x - x0) / kTileSize));
    int ty_i = min(tiles_y - 1, max(0, (y - y0) / kTileSize));
    int ti = ty_i * tiles_x + tx_i;

    float sad = mv_sad[ti];
    if (sad > 8.5f) return; // strict photometric gate: reject scene cuts, bokeh blur shifts, or parallax errors!

    float dx = mv_x[ti];
    float dy = mv_y[ti];
    if (fabsf(dx) < 1.5f && fabsf(dy) < 1.5f) return; // static camera, cannot uncover stroke

    float nx = (float)x + dx;
    float ny = (float)y + dy;
    if (nx < 1.0f || nx >= (float)(w - 2) || ny < 1.0f || ny >= (float)(h - 2)) return;

    // Verify that the warped coordinate (and its immediate 3px neighborhood) lands cleanly OUTSIDE the mask!
    float nb_m = sample_f_bilinear(active_mask, w, h, nx, ny);
    if (nb_m > 0.02f) return;

    float conf = expf(-sad * 0.28f) * time_decay;
    float py = clampf(sample_y_bilinear(nb_y, nb_y_stride, w, h, nx, ny) + mv_dc[ti], 16.0f, 235.0f);
    temp_y[idx] += py * conf;
    temp_w[idx] += conf;

    // Also gather UV on even pixels
    if (nb_uv && ((x & 1) == 0) && ((y & 1) == 0)) {
        int uw = w >> 1;
        int uh = h >> 1;
        int ux = x >> 1;
        int uy = y >> 1;
        int nux = min(uw - 1, max(0, (int)lrintf(nx * 0.5f)));
        int nuy = min(uh - 1, max(0, (int)lrintf(ny * 0.5f)));
        float pu = (float)nb_uv[nuy * nb_uv_stride + (nux << 1)];
        float pv = (float)nb_uv[nuy * nb_uv_stride + (nux << 1) + 1];
        int uidx = uy * uw + ux;
        temp_u[uidx]    += pu * conf;
        temp_v[uidx]    += pv * conf;
        temp_w_uv[uidx] += conf;
    }
}

// Kernel 7: Initialize FP32 work buffers inside ROI from cur NV12 (clean pixels fixed; masked seeded with local clean mean)
__global__ void init_spatial_roi_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ temp_y,
    const float* __restrict__ temp_w,
    int x0, int y0, int x1, int y1,
    int w, int h,
    float* __restrict__ work_y0,
    float* __restrict__ work_y1
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    int idx = y * w + x;
    float orig = (float)cur_y[y * cur_stride + x];
    if (active_mask[idx] < 0.03f) {
        work_y0[idx] = orig;
        work_y1[idx] = orig;
        return;
    }

    // If we already have a strong temporal clean sample, seed with it!
    if (temp_w[idx] > 0.25f) {
        float tv = temp_y[idx] / temp_w[idx];
        work_y0[idx] = tv;
        work_y1[idx] = tv;
        return;
    }

    // Otherwise seed with nearest clean pixels along 8 compass rays (up to 72px so wide letter clusters NEVER keep logo pixels!)
    float sum = 0.0f;
    float wsum = 0.0f;
    const int dxs[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    const int dys[8] = {0, 0, 1, -1, 1, -1, -1, 1};
    for (int d = 0; d < 8; ++d) {
        for (int step = 1; step <= 72; ++step) {
            int nx = x + dxs[d] * step;
            int ny = y + dys[d] * step;
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) break;
            if (active_mask[ny * w + nx] < 0.05f) {
                float wt = 1.0f / (float)(step * step);
                sum += wt * (float)cur_y[ny * cur_stride + nx];
                wsum += wt;
                break;
            }
        }
    }
    float init_v = (wsum > 1e-6f) ? (sum / wsum) : orig;
    work_y0[idx] = init_v;
    work_y1[idx] = init_v;
}

__global__ void init_spatial_roi_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ temp_u,
    const float* __restrict__ temp_v,
    const float* __restrict__ temp_w_uv,
    int ux0, int uy0, int ux1, int uy1,
    int uw, int uh, int w, int h,
    float* __restrict__ work_u0, float* __restrict__ work_u1,
    float* __restrict__ work_v0, float* __restrict__ work_v1
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux >= uw || uy >= uh) return;

    int uidx = uy * uw + ux;
    float ou = (float)cur_uv[uy * cur_uv_stride + (ux << 1)];
    float ov = (float)cur_uv[uy * cur_uv_stride + (ux << 1) + 1];
    // Sample max mask over the 2x2 luma block + 1px UV halo so 4:2:0 chroma bleed never leaves a colored rim!
    int lx = ux << 1, ly = uy << 1;
    float m = 0.0f;
    for (int dy = -1; dy <= 2; ++dy) {
        int ny = min(h - 1, max(0, ly + dy));
        for (int dx = -1; dx <= 2; ++dx) {
            int nx = min(w - 1, max(0, lx + dx));
            m = fmaxf(m, active_mask[ny * w + nx]);
        }
    }
    if (m < 0.03f) {
        work_u0[uidx] = ou; work_u1[uidx] = ou;
        work_v0[uidx] = ov; work_v1[uidx] = ov;
        return;
    }
    if (temp_w_uv[uidx] > 0.25f) {
        float tu = temp_u[uidx] / temp_w_uv[uidx];
        float tv = temp_v[uidx] / temp_w_uv[uidx];
        work_u0[uidx] = tu; work_u1[uidx] = tu;
        work_v0[uidx] = tv; work_v1[uidx] = tv;
        return;
    }
    float su = 0.0f, sv = 0.0f, ws = 0.0f;
    const int dxs[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    const int dys[8] = {0, 0, 1, -1, 1, -1, -1, 1};
    for (int d = 0; d < 8; ++d) {
        for (int step = 1; step <= 40; ++step) {
            int nx = ux + dxs[d] * step;
            int ny = uy + dys[d] * step;
            if (nx < 0 || nx >= uw || ny < 0 || ny >= uh) break;
            if (active_mask[(ny << 1) * w + (nx << 1)] < 0.05f) {
                float wt = 1.0f / (float)(step * step);
                su += wt * (float)cur_uv[ny * cur_uv_stride + (nx << 1)];
                sv += wt * (float)cur_uv[ny * cur_uv_stride + (nx << 1) + 1];
                ws += wt;
                break;
            }
        }
    }
    float iu = (ws > 1e-6f) ? (su / ws) : ou;
    float iv = (ws > 1e-6f) ? (sv / ws) : ov;
    work_u0[uidx] = iu; work_u1[uidx] = iu;
    work_v0[uidx] = iv; work_v1[uidx] = iv;
}

// Kernel 8: Isotropic Harmonic Diffusion step (fast boundary relaxation)
__global__ void harmonic_step_y_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1,
    int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;

    int idx = y * w + x;
    if (active_mask[idx] < 0.03f) {
        dst[idx] = src[idx];
        return;
    }
    float avg = 0.25f * (src[idx - 1] + src[idx + 1] + src[idx - w] + src[idx + w]);
    dst[idx] = avg;
}

__global__ void harmonic_step_uv_kernel(
    const float* __restrict__ src_u, const float* __restrict__ src_v,
    float* __restrict__ dst_u, float* __restrict__ dst_v,
    const float* __restrict__ active_mask,
    int ux0, int uy0, int ux1, int uy1,
    int uw, int uh, int w
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux < 1 || uy < 1 || ux >= uw - 1 || uy >= uh - 1) return;

    int uidx = uy * uw + ux;
    int lx = ux << 1, ly = uy << 1;
    float m = fmaxf(
        fmaxf(active_mask[ly * w + lx], active_mask[ly * w + min(w - 1, lx + 1)]),
        fmaxf(active_mask[min(uh * 2 - 1, ly + 1) * w + lx], active_mask[min(uh * 2 - 1, ly + 1) * w + min(w - 1, lx + 1)])
    );
    if (m < 0.03f) {
        dst_u[uidx] = src_u[uidx];
        dst_v[uidx] = src_v[uidx];
        return;
    }
    dst_u[uidx] = 0.25f * (src_u[uidx - 1] + src_u[uidx + 1] + src_u[uidx - uw] + src_u[uidx + uw]);
    dst_v[uidx] = 0.25f * (src_v[uidx - 1] + src_v[uidx + 1] + src_v[uidx - uw] + src_v[uidx + uw]);
}

// Kernel 9: Compute Smoothed Structure Tensor -> Dominant Edge Tangent (tx, ty) & Coherence
__global__ void structure_tensor_roi_kernel(
    const float* __restrict__ work_y,
    float* __restrict__ out_tx,
    float* __restrict__ out_ty,
    float* __restrict__ out_coh,
    int x0, int y0, int x1, int y1,
    int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 3 || y < 3 || x >= w - 3 || y >= h - 3) return;

    float jxx = 0.0f, jxy = 0.0f, jyy = 0.0f;
    // 5x5 Gaussian-weighted structure tensor
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = x + dx;
            int ny = y + dy;
            int nidx = ny * w + nx;
            float gx = 0.5f * (work_y[nidx + 1] - work_y[nidx - 1]);
            float gy = 0.5f * (work_y[nidx + w] - work_y[nidx - w]);
            float wt = expf(-0.18f * (float)(dx * dx + dy * dy));
            jxx += wt * gx * gx;
            jxy += wt * gx * gy;
            jyy += wt * gy * gy;
        }
    }
    float tr = jxx + jyy;
    float diff = jxx - jyy;
    float disc = sqrtf(diff * diff + 4.0f * jxy * jxy);
    float l1 = 0.5f * (tr + disc);
    float l2 = 0.5f * (tr - disc);
    float coh = (l1 > 4.0f) ? clampf((l1 - l2) / (l1 + l2 + 1e-4f), 0.0f, 1.0f) : 0.0f;

    // Eigenvector for smaller eigenvalue l2 = ISOPHOTE TANGENT (parallel to edge!)
    float ang = 0.5f * atan2f(2.0f * jxy, diff) + 1.5707963f;
    int idx = y * w + x;
    out_tx[idx]  = cosf(ang);
    out_ty[idx]  = sinf(ang);
    out_coh[idx] = coh;
}

// Kernel 10: Anisotropic Edge-Directed Diffusion Step (propagates crisp straight edges along isophote tangent!)
__global__ void anisotropic_step_y_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ active_mask,
    const float* __restrict__ tx_buf,
    const float* __restrict__ ty_buf,
    const float* __restrict__ coh_buf,
    int x0, int y0, int x1, int y1,
    int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;

    int idx = y * w + x;
    if (active_mask[idx] < 0.03f) {
        dst[idx] = src[idx];
        return;
    }

    float tx = tx_buf[idx];
    float ty = ty_buf[idx];
    float coh = coh_buf[idx];

    // Directional 3x3 diffusion: high weight along (tx, ty), low weight across (tx, ty)
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float inv_len = (dx != 0 && dy != 0) ? 0.70710678f : 1.0f;
            float align = fabsf((float)dx * tx + (float)dy * ty) * inv_len; // 0..1
            float wt = (1.0f - 0.80f * coh) + (5.5f * coh) * (align * align);
            // Slightly prefer already-clean neighbors so boundary anchors pull cleanly
            if (active_mask[(y + dy) * w + (x + dx)] < 0.05f) wt *= 1.35f;
            sum += wt * src[(y + dy) * w + (x + dx)];
            wsum += wt;
        }
    }
    dst[idx] = sum / fmaxf(wsum, 1e-5f);
}

// Kernel 11: Final Unified 3-Signal Fusion + Transparent Detail Recovery + Matched Micro-Grain + Feathered Write
__global__ void fuse_and_write_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ spatial_y,
    const float* __restrict__ temp_y,
    const float* __restrict__ temp_w,
    const float* __restrict__ hint_gx,
    const float* __restrict__ hint_gy,
    const float* __restrict__ ema_gx,
    const float* __restrict__ ema_gy,
    int x0, int y0, int x1, int y1,
    int w, int h,
    int frame_idx,
    float est_alpha,
    float strength,
    float temporal_weight,
    float deblend_detail,
    unsigned long long* __restrict__ mod_count
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;

    int idx = y * w + x;
    float m = active_mask[idx];
    if (m < 0.02f) return;

    float orig = (float)cur_y[y * cur_stride + x];
    float b_sp = spatial_y[idx];

    // 1. Fuse Motion-Compensated Temporal Clean Sample + Edge-Directed Spatial Reconstruction
    float wt = clampf(temp_w[idx] * 2.2f, 0.0f, 1.0f) * temporal_weight;
    float b_pred = b_sp;
    if (wt > 0.01f && temp_w[idx] > 1e-4f) {
        float b_tmp = temp_y[idx] / temp_w[idx];
        float w_use = wt / (wt + 0.25f);
        b_pred = b_sp * (1.0f - w_use) + b_tmp * w_use;
    }

    // 2. Ghost-Free Transparent Watermark Fine-Detail Recovery (for genuinely semi-transparent BUGs only!)
    //    Skip whenever |orig - b_sp| > 26 (opaque logo pixels would otherwise emboss a faint ghost!)
    if (deblend_detail > 0.05f && est_alpha < 0.65f && wt < 0.5f && fabsf(orig - b_sp) < 26.0f) {
        float avg3 = 0.25f * (
            (float)cur_y[y * cur_stride + x - 1] + (float)cur_y[y * cur_stride + x + 1] +
            (float)cur_y[(y - 1) * cur_stride + x] + (float)cur_y[(y + 1) * cur_stride + x]
        );
        float hp_obs = orig - avg3;
        // Estimate logo edge direction from hint_gx/gy or ema_gx/gy
        float lgx = (fabsf(hint_gx[idx]) + fabsf(hint_gy[idx]) > 5.0f) ? hint_gx[idx] : ema_gx[idx];
        float lgy = (fabsf(hint_gx[idx]) + fabsf(hint_gy[idx]) > 5.0f) ? hint_gy[idx] : ema_gy[idx];
        float lmag = sqrtf(lgx * lgx + lgy * lgy);
        // Suppress detail right on strong logo stroke borders (zero logo outline ghosting!)
        float edge_suppress = expf(-lmag * 0.045f);
        float trans = clampf(1.0f - est_alpha, 0.25f, 0.90f);
        float detail_add = clampf((hp_obs / trans) * 0.30f * deblend_detail * edge_suppress, -6.0f, 6.0f);
        b_pred += detail_add;
    }

    // 3. Matched Local Micro-Grain (prevents static spatial-reconstructed strokes from looking plasticky)
    if (wt < 0.45f) {
        // Deterministic spatial-temporal hash in [-1, +1]
        unsigned int hsh = (unsigned int)(x * 374761393u + y * 668265263u + frame_idx * 2246822519u);
        hsh = (hsh ^ (hsh >> 13)) * 1274126177u;
        float rnd = ((float)((hsh >> 16) & 0xFFFF) * (1.0f / 32767.5f)) - 1.0f;
        // Subtle film grain (~1.1 luma units)
        b_pred += rnd * 1.05f * (1.0f - wt);
    }

    float blend = clampf(m * strength, 0.0f, 1.0f);
    float out_f = orig * (1.0f - blend) + clampf(b_pred, 16.0f, 235.0f) * blend;
    uint8_t out_u8 = (uint8_t)clampf(lrintf(out_f), 0.0f, 255.0f);
    dst_y[y * dst_stride + x] = out_u8;
    if (out_u8 != (uint8_t)orig) {
        atomicAdd(mod_count, 1ULL);
    }
}

// Kernel 11b: Per-frame Rec.709 gamma-fit beta solver for exact inverse-alpha de-blending
__global__ void fit_deblend_beta_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const float* __restrict__ spatial_y,
    const float* __restrict__ h_s_map,
    const float* __restrict__ h_cy_map,
    int hx, int hy, int hw, int hh,
    int w, int h,
    float* __restrict__ acc // [0]=num, [1]=den
) {
    int rx = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    if (rx >= hw || ry >= hh) return;
    int x = hx + rx, y = hy + ry;
    if (x < 0 || y < 0 || x >= w || y >= h) return;

    int ridx = ry * hw + rx;
    float s = h_s_map[ridx];
    float alpha = 1.0f - s;
    if (alpha < 0.16f || alpha > 0.72f) return;

    float cy = h_cy_map[ridx];
    float iy = (float)cur_y[y * cur_stride + x];
    float by_ref = spatial_y[y * w + x];
    atomicAdd(&acc[0], (iy - s * by_ref) * cy);
    atomicAdd(&acc[1], cy * cy);
}

// Kernel 11c: Exact Pixel-Wise Inverse-Alpha De-blending for Semi-Transparent BUGs (recovers sharp underlying detail!)
__global__ void apply_inverse_alpha_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ spatial_y,
    const float* __restrict__ temp_y,
    const float* __restrict__ temp_w,
    const float* __restrict__ h_s_map,
    const float* __restrict__ h_cy_map,
    int hx, int hy, int hw, int hh,
    int w, int h,
    float beta,
    float strength,
    float temporal_weight,
    float deblend_detail,
    unsigned long long* __restrict__ mod_count
) {
    int rx = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    if (rx >= hw || ry >= hh) return;
    int x = hx + rx, y = hy + ry;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;

    int idx = y * w + x;
    float m = active_mask[idx];
    if (m < 0.02f) return;

    int ridx = ry * hw + rx;
    float s = h_s_map[ridx];
    float alpha = clampf(1.0f - s, 0.0f, 1.0f);
    float cy = h_cy_map[ridx];
    float orig = (float)cur_y[y * cur_stride + x];

    // Base fallback (temporal + edge-directed spatial)
    float b_base = spatial_y[idx];
    float wt = clampf(temp_w[idx] * 2.2f, 0.0f, 1.0f) * temporal_weight;
    if (wt > 0.01f && temp_w[idx] > 1e-4f) {
        float w_use = wt / (wt + 0.25f);
        b_base = b_base * (1.0f - w_use) + (temp_y[idx] / temp_w[idx]) * w_use;
    }

    // Exact inverse-alpha recovery: B_inv = (I - beta * C_y) / max(s, 0.28)
    float s_safe = fmaxf(s, 0.28f);
    float b_inv = clampf((orig - beta * cy) / s_safe, 16.0f, 235.0f);

    // Weight inverse-alpha strongly wherever pixel is genuinely transparent (alpha <= 0.65),
    // smoothly handing off to temporal/spatial inpainting if any core pixel is opaque (alpha > 0.72)!
    float w_inv = clampf((0.76f - alpha) / 0.18f, 0.0f, 1.0f) * clampf(deblend_detail, 0.0f, 1.0f);
    // On the 1px anti-aliased halo rim (0.02 < alpha < 0.18), gently blend 65% b_inv + 35% b_base to erase H.264 ringing
    if (alpha > 0.02f && alpha < 0.18f) {
        w_inv *= 0.72f;
    }
    float b_pred = b_base * (1.0f - w_inv) + b_inv * w_inv;

    float blend = clampf(m * strength, 0.0f, 1.0f);
    float out_f = orig * (1.0f - blend) + clampf(b_pred, 16.0f, 235.0f) * blend;
    uint8_t out_u8 = (uint8_t)clampf(lrintf(out_f), 0.0f, 255.0f);
    dst_y[y * dst_stride + x] = out_u8;
    if (out_u8 != (uint8_t)orig) {
        atomicAdd(mod_count, 1ULL);
    }
}

__global__ void fuse_and_write_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ spatial_u,
    const float* __restrict__ spatial_v,
    const float* __restrict__ temp_u,
    const float* __restrict__ temp_v,
    const float* __restrict__ temp_w_uv,
    int ux0, int uy0, int ux1, int uy1,
    int uw, int uh, int w,
    float strength,
    float temporal_weight
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux >= uw || uy >= uh) return;

    int lx = ux << 1, ly = uy << 1;
    float m = fmaxf(
        fmaxf(active_mask[ly * w + lx], active_mask[ly * w + min(w - 1, lx + 1)]),
        fmaxf(active_mask[min(uh * 2 - 1, ly + 1) * w + lx], active_mask[min(uh * 2 - 1, ly + 1) * w + min(w - 1, lx + 1)])
    );
    if (m < 0.02f) return;

    int uidx = uy * uw + ux;
    float ou = (float)cur_uv[uy * cur_uv_stride + (ux << 1)];
    float ov = (float)cur_uv[uy * cur_uv_stride + (ux << 1) + 1];
    float pu = spatial_u[uidx];
    float pv = spatial_v[uidx];

    float wt = clampf(temp_w_uv[uidx] * 2.2f, 0.0f, 1.0f) * temporal_weight;
    if (wt > 0.01f && temp_w_uv[uidx] > 1e-4f) {
        float w_use = wt / (wt + 0.25f);
        pu = pu * (1.0f - w_use) + (temp_u[uidx] / temp_w_uv[uidx]) * w_use;
        pv = pv * (1.0f - w_use) + (temp_v[uidx] / temp_w_uv[uidx]) * w_use;
    }

    float blend = clampf(m * strength, 0.0f, 1.0f);
    dst_uv[uy * dst_uv_stride + (ux << 1)]     = (uint8_t)clampf(lrintf(ou * (1.0f - blend) + pu * blend), 16.0f, 240.0f);
    dst_uv[uy * dst_uv_stride + (ux << 1) + 1] = (uint8_t)clampf(lrintf(ov * (1.0f - blend) + pv * blend), 16.0f, 240.0f);
}

// Kernel 12a: Prune isolated diffuse speckles from the post-removal diff heatmap (restores stray pixels to Orig!)
__global__ void prune_diffuse_speckles_kernel(
    const uint8_t* __restrict__ cur_y, int cur_y_stride,
    uint8_t* __restrict__ dst_y, int dst_y_stride,
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    int x0, int y0, int x1, int y1,
    int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;

    int diff = abs((int)dst_y[y * dst_y_stride + x] - (int)cur_y[y * cur_y_stride + x]);
    if (diff < 4) return;

    int nb_changed = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int d = abs((int)dst_y[(y + dy) * dst_y_stride + (x + dx)] - (int)cur_y[(y + dy) * cur_y_stride + (x + dx)]);
            if (d >= 4) nb_changed++;
        }
    }
    // Isolated diffuse pixel (not part of a compact logo/banner stroke) -> restore exact original pixel!
    if (nb_changed < 3) {
        dst_y[y * dst_y_stride + x] = cur_y[y * cur_y_stride + x];
        if (cur_uv && dst_uv && ((x & 1) == 0) && ((y & 1) == 0)) {
            int uy = y >> 1;
            int ux = x;
            dst_uv[uy * dst_uv_stride + ux]     = cur_uv[uy * cur_uv_stride + ux];
            dst_uv[uy * dst_uv_stride + ux + 1] = cur_uv[uy * cur_uv_stride + ux + 1];
        }
    }
}

// Kernel 12b: Self-Check Post-Removal Diff Heatmap (verifies changed pixels look like a compact logo/banner, not diffuse scene)
__global__ void verify_heatmap_roi_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ dst_y, int dst_stride,
    int x0, int y0, int x1, int y1,
    int w, int h,
    float* __restrict__ stats // [0]=changed, [1]=pos, [2]=neg, [3]=diffuse, [4]=orig_grad, [5]=out_grad
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;

    float o = (float)cur_y[y * cur_stride + x];
    float p = (float)dst_y[y * dst_stride + x];
    float d = o - p; // >0 means bright overlay removed; <0 means dark overlay removed
    float ad = fabsf(d);
    if (ad < 4.0f) return;

    atomicAdd(&stats[0], 1.0f);
    if (d > 0.0f) atomicAdd(&stats[1], 1.0f);
    else          atomicAdd(&stats[2], 1.0f);

    // Measure local compactness of the diff heatmap (diffuse scatter vs compact logo strokes)
    int nb_chg = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float nd = fabsf((float)cur_y[(y + dy) * cur_stride + (x + dx)] - (float)dst_y[(y + dy) * dst_stride + (x + dx)]);
            if (nd >= 4.0f) nb_chg++;
        }
    }
    if (nb_chg < 4) {
        atomicAdd(&stats[3], 1.0f);
    }

    // Compare local edge energy before vs after removal
    float ogx = 0.0f, ogy = 0.0f, pgx = 0.0f, pgy = 0.0f;
    sobel3x3(cur_y, cur_stride, w, h, x, y, ogx, ogy);
    sobel3x3(dst_y, dst_stride, w, h, x, y, pgx, pgy);
    atomicAdd(&stats[4], sqrtf(ogx * ogx + ogy * ogy));
    atomicAdd(&stats[5], sqrtf(pgx * pgx + pgy * pgy));
}

// Kernel 12c: Restore pre-modified original pixels for an ROI that failed the heatmap self-check + damp EMA feedback
__global__ void restore_roi_pixels_kernel(
    const uint8_t* __restrict__ cur_y, int cur_y_stride,
    uint8_t* __restrict__ dst_y, int dst_y_stride,
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    float* __restrict__ ema_gx,
    float* __restrict__ ema_gy,
    int x0, int y0, int x1, int y1,
    int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    dst_y[y * dst_y_stride + x] = cur_y[y * cur_y_stride + x];
    if (cur_uv && dst_uv && ((x & 1) == 0) && ((y & 1) == 0)) {
        int uy = y >> 1;
        dst_uv[uy * dst_uv_stride + x]     = cur_uv[uy * cur_uv_stride + x];
        dst_uv[uy * dst_uv_stride + x + 1] = cur_uv[uy * cur_uv_stride + x + 1];
    }
    // Feedback into online BUG detector: damp rejected false-positive gradients so it stops re-proposing this region!
    int idx = y * w + x;
    ema_gx[idx] *= 0.5f;
    ema_gy[idx] *= 0.5f;
}

// ----------------------------------------------------------------------------
// v3.1.0 Kernels:
//  (A) Inverse-Alpha De-Glow for translucent radial glow halos around opaque BUGs
//      (recovers real underlying wood grain/texture before Clone-Stamp runs!)
//  (B) Multi-Scale (±128px) VBI-Clamped GPU Exemplar Clone-Stamp + Overlapping
//      4-Tile Bilinear Blend + X-Y Illumination Seam Alignment
// ----------------------------------------------------------------------------
__global__ void apply_deglow_halo_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ deglow_y, int deglow_stride,
    uint8_t* __restrict__ out_y, int out_stride,
    const uint8_t* __restrict__ h_mask,
    const float* __restrict__ s_map,
    const float* __restrict__ cy_map,
    int hx, int hy, int hw, int hh,
    int w, int h,
    float gate,
    float strength,
    unsigned long long* __restrict__ mod_count
) {
    int rx = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    if (rx >= hw || ry >= hh) return;

    int x = hx + rx;
    int y = hy + ry;
    if (x < 0 || y < 0 || x >= w || y >= h) return;

    int ridx = ry * hw + rx;
    uint8_t hm = h_mask[ridx];
    // Only process soft translucent glow halo pixels (48..179); hard strokes (>=180) use Clone-Stamp!
    if (hm < 48 || hm >= 180) return;

    // 7x7 soft spatial feathering at outer edge of glow halo so there is zero hard contour
    float gw = 0.0f;
    float wsum = 0.0f;
    for (int dy = -3; dy <= 3; ++dy) {
        int nry = min(hh - 1, max(0, ry + dy));
        for (int dx = -3; dx <= 3; ++dx) {
            int nrx = min(hw - 1, max(0, rx + dx));
            uint8_t nhm = h_mask[nry * hw + nrx];
            float v = (nhm >= 48) ? 1.0f : 0.0f;
            float wt = (dx == 0 && dy == 0) ? 4.0f : 1.0f;
            gw += wt * v;
            wsum += wt;
        }
    }
    float eff = clampf((gw / wsum) * gate * strength, 0.0f, 1.0f);
    if (eff < 0.02f) return;

    float s  = clampf(s_map[ridx], 0.35f, 1.0f);
    float cy = cy_map[ridx];
    float orig = (float)cur_y[y * cur_stride + x];
    float b_val = clampf((orig - cy * gate) / s, 16.0f, 235.0f);
    float blended = clampf(orig * (1.0f - eff) + b_val * eff, 16.0f, 235.0f);
    uint8_t u8 = (uint8_t)lrintf(blended);
    deglow_y[y * deglow_stride + x] = u8;
    out_y[y * out_stride + x] = u8;
    if (fabsf(blended - orig) >= 1.5f) {
        atomicAdd(mod_count, 1ULL);
    }
}

__global__ void apply_deglow_halo_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ deglow_uv, int deglow_uv_stride,
    uint8_t* __restrict__ out_uv, int out_uv_stride,
    const uint8_t* __restrict__ h_mask,
    const float* __restrict__ s_map,
    int hx, int hy, int hw, int hh,
    int w, int h,
    float gate,
    float strength
) {
    int urx = blockIdx.x * blockDim.x + threadIdx.x;
    int ury = blockIdx.y * blockDim.y + threadIdx.y;
    int rx = urx * 2;
    int ry = ury * 2;
    if (rx >= hw || ry >= hh) return;

    int x = hx + rx;
    int y = hy + ry;
    int ux = x >> 1;
    int uy = y >> 1;
    int uw = w >> 1;
    int uh = h >> 1;
    if (ux < 0 || uy < 0 || ux >= uw || uy >= uh) return;

    int ridx = ry * hw + rx;
    uint8_t hm = h_mask[ridx];
    if (hm < 48 || hm >= 180) return;

    float gw = 0.0f, wsum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int nry = min(hh - 1, max(0, ry + dy * 2));
        for (int dx = -2; dx <= 2; ++dx) {
            int nrx = min(hw - 1, max(0, rx + dx * 2));
            float v = (h_mask[nry * hw + nrx] >= 48) ? 1.0f : 0.0f;
            float wt = (dx == 0 && dy == 0) ? 4.0f : 1.0f;
            gw += wt * v;
            wsum += wt;
        }
    }
    float eff = clampf((gw / wsum) * gate * strength, 0.0f, 1.0f);
    if (eff < 0.02f) return;

    // A white/neutral radial glow desaturates chroma toward 128 by factor `s`:
    //   UV_obs = s * UV_bg + (1 - s) * 128  =>  UV_bg = 128 + (UV_obs - 128) / s
    float s = clampf(s_map[ridx], 0.42f, 1.0f);
    float ou = (float)cur_uv[uy * cur_uv_stride + ux * 2];
    float ov = (float)cur_uv[uy * cur_uv_stride + ux * 2 + 1];
    float bu = clampf(128.0f + (ou - 128.0f) / s, 16.0f, 240.0f);
    float bv = clampf(128.0f + (ov - 128.0f) / s, 16.0f, 240.0f);
    uint8_t nu = (uint8_t)lrintf(ou * (1.0f - eff) + bu * eff);
    uint8_t nv = (uint8_t)lrintf(ov * (1.0f - eff) + bv * eff);
    deglow_uv[uy * deglow_uv_stride + ux * 2]     = nu;
    deglow_uv[uy * deglow_uv_stride + ux * 2 + 1] = nv;
    out_uv[uy * out_uv_stride + ux * 2]           = nu;
    out_uv[uy * out_uv_stride + ux * 2 + 1]       = nv;
}

static constexpr int kCloneTile = 8;

__global__ void clone_stamp_search_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ guide_y,
    const float* __restrict__ guide_u,
    const float* __restrict__ guide_v,
    const float* __restrict__ active_mask,
    const uint8_t* __restrict__ hint_mask,
    const float* __restrict__ temp_w,
    int x0, int y0, int x1, int y1,
    int c_tx, int c_ty, int w, int h,
    int16_t* __restrict__ out_dx,
    int16_t* __restrict__ out_dy
) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= c_tx || ty >= c_ty) return;

    int cx = x0 + tx * kCloneTile + (kCloneTile / 2);
    int cy = y0 + ty * kCloneTile + (kCloneTile / 2);
    int tidx = ty * c_tx + tx;
    out_dx[tidx] = 0;
    out_dy[tidx] = 0;
    if (cx >= x1 || cy >= y1 || cx < 4 || cy < 4 || cx >= w - 4 || cy >= h - 4) return;

    // Strategy Mixer Gate (v3.4.0):
    //  1) Skip tiles that don't touch active_mask
    //  2) Skip tiles already recovered by 49-frame temporal motion propagation (temp_w >= 0.55)
    //  3) Skip thin isolated strokes (< 4 of 8 surrounding ±5px probes masked) where V2 anisotropic diffusion is already seamless!
    float max_m = 0.0f;
    float tw_sum = 0.0f;
    int tw_cnt = 0;
    for (int py = -4; py <= 3; py += 2) {
        int ny = min(h - 1, max(0, cy + py));
        for (int px = -4; px <= 3; px += 2) {
            int nx = min(w - 1, max(0, cx + px));
            int nidx = ny * w + nx;
            max_m = fmaxf(max_m, active_mask[nidx]);
            if (temp_w) { tw_sum += temp_w[nidx]; tw_cnt++; }
        }
    }
    if (max_m < 0.03f) return;
    if (tw_cnt > 0 && (tw_sum / (float)tw_cnt) >= 0.55f) return;

    int thick_hits = 0;
    const int pdx[8] = {-5, 5, 0, 0, -5, 5, -5, 5};
    const int pdy[8] = {0, 0, -5, 5, -5, -5, 5, 5};
    for (int i = 0; i < 8; ++i) {
        int nx = min(w - 1, max(0, cx + pdx[i]));
        int ny = min(h - 1, max(0, cy + pdy[i]));
        if (active_mask[ny * w + nx] > 0.25f) thick_hits++;
    }
    if (thick_hits < 4) return; // Thin stroke -> let V2 anisotropic diffusion handle cleanly at full speed!

    // Sample 3x3 luma guide signature + center chroma guide around (cx, cy)
    float g_sig[9];
    int k = 0;
    for (int dy = -4; dy <= 4; dy += 4) {
        int ny = min(h - 1, max(0, cy + dy));
        for (int dx = -4; dx <= 4; dx += 4) {
            int nx = min(w - 1, max(0, cx + dx));
            g_sig[k++] = guide_y[ny * w + nx];
        }
    }
    int uw = w >> 1, uh = h >> 1;
    int cux = min(uw - 1, max(0, cx >> 1));
    int cuy = min(uh - 1, max(0, cy >> 1));
    float gu = guide_u ? guide_u[cuy * uw + cux] : 128.0f;
    float gv = guide_v ? guide_v[cuy * uw + cux] : 128.0f;

    // Strict VBI / broadcast overscan safe bounds: never sample bottom 16px or outer 12px border!
    const int min_sx = 12, max_sx = w - 13;
    const int min_sy = 12, max_sy = h - 17;

    float best_cost = 1e9f;
    int best_dx = 0, best_dy = 0;

    // Stage 1: Wide coarse search over ±128 px (stride 8 px) matching BOTH luma AND chroma!
    for (int sdy = -128; sdy <= 128; sdy += 8) {
        int sy = cy + sdy;
        if (sy < min_sy || sy > max_sy) continue;
        for (int sdx = -128; sdx <= 128; sdx += 8) {
            int sx = cx + sdx;
            if (sx < min_sx || sx > max_sx) continue;
            if (active_mask[sy * w + sx] > 0.02f ||
                active_mask[(sy - 4) * w + (sx - 4)] > 0.02f ||
                active_mask[(sy - 4) * w + (sx + 4)] > 0.02f ||
                active_mask[(sy + 4) * w + (sx - 4)] > 0.02f ||
                active_mask[(sy + 4) * w + (sx + 4)] > 0.02f ||
                (hint_mask && (hint_mask[sy * w + sx] > 16 ||
                               hint_mask[(sy - 4) * w + (sx - 4)] > 16 ||
                               hint_mask[(sy + 4) * w + (sx + 4)] > 16))) {
                continue;
            }
            float sad = 0.0f;
            int idx_g = 0;
            for (int py = -4; py <= 4; py += 4) {
                const uint8_t* row = cur_y + (sy + py) * cur_stride;
                for (int px = -4; px <= 4; px += 4) {
                    sad += fabsf((float)row[sx + px] - g_sig[idx_g++]);
                }
            }
            // Chroma similarity gate: prevents stamping gray wall onto warm wood or red sweater onto white chair!
            float csad = 0.0f;
            if (cur_uv) {
                int sux = min(uw - 1, max(0, sx >> 1));
                int suy = min(uh - 1, max(0, sy >> 1));
                float su = (float)cur_uv[suy * cur_uv_stride + sux * 2];
                float sv = (float)cur_uv[suy * cur_uv_stride + sux * 2 + 1];
                csad = 14.0f * (fabsf(su - gu) + fabsf(sv - gv));
            }
            float dist = sqrtf((float)(sdx * sdx + sdy * sdy));
            float cost = sad + csad + 0.35f * dist;
            if (cost < best_cost) {
                best_cost = cost;
                best_dx = sdx;
                best_dy = sdy;
            }
        }
    }

    // Stage 2: Fine ±6 px (step 2) refinement around coarse best
    if (best_cost < 1e8f) {
        int cdx = best_dx, cdy = best_dy;
        for (int rdy = -6; rdy <= 6; rdy += 2) {
            int sdy = cdy + rdy;
            int sy = cy + sdy;
            if (sy < min_sy || sy > max_sy) continue;
            for (int rdx = -6; rdx <= 6; rdx += 2) {
                int sdx = cdx + rdx;
                int sx = cx + sdx;
                if (sx < min_sx || sx > max_sx) continue;
                if (active_mask[sy * w + sx] > 0.02f ||
                    active_mask[(sy - 4) * w + (sx - 4)] > 0.02f ||
                    active_mask[(sy - 4) * w + (sx + 4)] > 0.02f ||
                    active_mask[(sy + 4) * w + (sx - 4)] > 0.02f ||
                    active_mask[(sy + 4) * w + (sx + 4)] > 0.02f) {
                    continue;
                }
                float sad = 0.0f;
                int idx_g = 0;
                for (int py = -4; py <= 4; py += 4) {
                    const uint8_t* row = cur_y + (sy + py) * cur_stride;
                    for (int px = -4; px <= 4; px += 4) {
                        sad += fabsf((float)row[sx + px] - g_sig[idx_g++]);
                    }
                }
                float csad = 0.0f;
                if (cur_uv) {
                    int sux = min(uw - 1, max(0, sx >> 1));
                    int suy = min(uh - 1, max(0, sy >> 1));
                    float su = (float)cur_uv[suy * cur_uv_stride + sux * 2];
                    float sv = (float)cur_uv[suy * cur_uv_stride + sux * 2 + 1];
                    csad = 14.0f * (fabsf(su - gu) + fabsf(sv - gv));
                }
                float dist = sqrtf((float)(sdx * sdx + sdy * sdy));
                float cost = sad + csad + 0.35f * dist;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_dx = sdx;
                    best_dy = sdy;
                }
            }
        }
    }
    out_dx[tidx] = (int16_t)best_dx;
    out_dy[tidx] = (int16_t)best_dy;
}

__global__ void clone_stamp_median_smooth_kernel(
    const int16_t* __restrict__ in_dx,
    const int16_t* __restrict__ in_dy,
    int16_t* __restrict__ out_dx,
    int16_t* __restrict__ out_dy,
    int c_tx, int c_ty
) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= c_tx || ty >= c_ty) return;

    int16_t vx[9], vy[9];
    int cnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = min(c_ty - 1, max(0, ty + dy));
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = min(c_tx - 1, max(0, tx + dx));
            int16_t ddx = in_dx[ny * c_tx + nx];
            int16_t ddy = in_dy[ny * c_tx + nx];
            if (ddx != 0 || ddy != 0) {
                vx[cnt] = ddx;
                vy[cnt] = ddy;
                cnt++;
            }
        }
    }
    int tidx = ty * c_tx + tx;
    if (cnt == 0) {
        out_dx[tidx] = in_dx[tidx];
        out_dy[tidx] = in_dy[tidx];
        return;
    }
    for (int i = 1; i < cnt; ++i) {
        int16_t kx = vx[i], ky = vy[i];
        int j = i - 1;
        while (j >= 0 && vx[j] > kx) { vx[j + 1] = vx[j]; j--; }
        vx[j + 1] = kx;
        j = i - 1;
        while (j >= 0 && vy[j] > ky) { vy[j + 1] = vy[j]; j--; }
        vy[j + 1] = ky;
    }
    out_dx[tidx] = vx[cnt / 2];
    out_dy[tidx] = vy[cnt / 2];
}

__global__ void clone_stamp_xy_blend_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ temp_w,
    const int16_t* __restrict__ clone_dx,
    const int16_t* __restrict__ clone_dy,
    float* __restrict__ work_y,
    int x0, int y0, int x1, int y1,
    int c_tx, int c_ty, int w, int h,
    float clone_strength
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 4 || y < 4 || x >= w - 4 || y >= h - 4) return;

    float m = active_mask[y * w + x];
    if (m < 0.03f) return;

    // Adaptive Strategy Mixer Weight:
    //  - Temporal deficit: never overwrite real 49-frame temporal pixels (temp_w > 0.6)
    //  - Mask thickness: smoothly ramp touch-up from 0 on thin strokes to 1.0 on thick static opaque blobs!
    float tw = temp_w ? temp_w[y * w + x] : 0.0f;
    float temp_deficit = clampf(1.0f - tw * 1.6f, 0.0f, 1.0f);
    if (temp_deficit < 0.05f) return;

    int thick_hits = 0;
    const int pdx[8] = {-5, 5, 0, 0, -5, 5, -5, 5};
    const int pdy[8] = {0, 0, -5, 5, -5, -5, 5, 5};
    for (int i = 0; i < 8; ++i) {
        int nx = min(w - 1, max(0, x + pdx[i]));
        int ny = min(h - 1, max(0, y + pdy[i]));
        if (active_mask[ny * w + nx] > 0.25f) thick_hits++;
    }
    float thick_w = clampf(((float)thick_hits - 3.0f) / 4.0f, 0.0f, 1.0f);
    if (thick_w < 0.05f) return;

    // Seamless overlapping 4-tile bilinear clone-stamp blend (8x8 coherent tiles -> zero confetti!)
    float fx = ((float)(x - x0) / (float)kCloneTile) - 0.5f;
    float fy = ((float)(y - y0) / (float)kCloneTile) - 0.5f;
    int tx0 = min(c_tx - 1, max(0, (int)floorf(fx)));
    int ty0 = min(c_ty - 1, max(0, (int)floorf(fy)));
    int tx1 = min(c_tx - 1, tx0 + 1);
    int ty1 = min(c_ty - 1, ty0 + 1);
    float wx = clampf(fx - (float)tx0, 0.0f, 1.0f);
    float wy = clampf(fy - (float)ty0, 0.0f, 1.0f);

    const int txs[4] = {tx0, tx1, tx0, tx1};
    const int tys[4] = {ty0, ty0, ty1, ty1};
    const float wts[4] = {(1.0f - wx) * (1.0f - wy), wx * (1.0f - wy), (1.0f - wx) * wy, wx * wy};

    float y_sum = 0.0f;
    float y_avg_sum = 0.0f;
    float w_sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int tidx = tys[i] * c_tx + txs[i];
        int dx = (int)clone_dx[tidx];
        int dy = (int)clone_dy[tidx];
        if (dx == 0 && dy == 0) continue;
        int sx = min(w - 13, max(12, x + dx));
        int sy = min(h - 17, max(12, y + dy));
        if (active_mask[sy * w + sx] > 0.05f) continue;

        float ys = (float)cur_y[sy * cur_stride + sx];
        // Local 9x9 illumination mean around source pixel (separates real grain/texture from DC lighting!)
        float lavg = (
            ys +
            (float)cur_y[(sy - 4) * cur_stride + sx] +
            (float)cur_y[(sy + 4) * cur_stride + sx] +
            (float)cur_y[sy * cur_stride + (sx - 4)] +
            (float)cur_y[sy * cur_stride + (sx + 4)] +
            (float)cur_y[(sy - 2) * cur_stride + (sx - 2)] +
            (float)cur_y[(sy - 2) * cur_stride + (sx + 2)] +
            (float)cur_y[(sy + 2) * cur_stride + (sx - 2)] +
            (float)cur_y[(sy + 2) * cur_stride + (sx + 2)]
        ) * (1.0f / 9.0f);
        float wt = wts[i];
        y_sum     += wt * ys;
        y_avg_sum += wt * lavg;
        w_sum     += wt;
    }
    if (w_sum < 1e-4f) return;

    float y_clone = y_sum / w_sum;
    float y_clone_avg = y_avg_sum / w_sum;
    float g = work_y[y * w + x];
    // Poisson-like X-Y illumination-anchored texture stamp:
    //   Keep seamless X-Y lighting `g` + real high-frequency background texture + 45% clean DC pull!
    float hf_tex = clampf(y_clone - y_clone_avg, -28.0f, 28.0f);
    float y_aligned = clampf(g + 0.85f * hf_tex + 0.45f * (y_clone_avg - g), 16.0f, 235.0f);

    float edge_w = clampf((m - 0.03f) / 0.35f, 0.0f, 1.0f);
    edge_w = edge_w * edge_w * (3.0f - 2.0f * edge_w);
    float direct_w = clampf(0.90f * clone_strength * edge_w * thick_w * temp_deficit, 0.0f, 0.96f);
    work_y[y * w + x] = clampf(g * (1.0f - direct_w) + y_aligned * direct_w, 16.0f, 235.0f);
}

__global__ void clone_stamp_xy_blend_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ temp_w_uv,
    const int16_t* __restrict__ clone_dx,
    const int16_t* __restrict__ clone_dy,
    float* __restrict__ work_u,
    float* __restrict__ work_v,
    int x0, int y0, int ux0, int uy0, int ux1, int uy1,
    int c_tx, int c_ty, int uw, int uh, int w, int h,
    float clone_strength
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux < 2 || uy < 2 || ux >= uw - 2 || uy >= uh - 2) return;

    int lx = min(w - 1, ux * 2);
    int ly = min(h - 1, uy * 2);
    float m = active_mask[ly * w + lx];
    if (m < 0.05f) return;

    float tw = temp_w_uv ? temp_w_uv[uy * uw + ux] : 0.0f;
    float temp_deficit = clampf(1.0f - tw * 1.6f, 0.0f, 1.0f);
    if (temp_deficit < 0.05f) return;

    float fx = ((float)(lx - x0) / (float)kCloneTile) - 0.5f;
    float fy = ((float)(ly - y0) / (float)kCloneTile) - 0.5f;
    int tx0 = min(c_tx - 1, max(0, (int)floorf(fx)));
    int ty0 = min(c_ty - 1, max(0, (int)floorf(fy)));
    int tx1 = min(c_tx - 1, tx0 + 1);
    int ty1 = min(c_ty - 1, ty0 + 1);
    float wx = clampf(fx - (float)tx0, 0.0f, 1.0f);
    float wy = clampf(fy - (float)ty0, 0.0f, 1.0f);

    const int txs[4] = {tx0, tx1, tx0, tx1};
    const int tys[4] = {ty0, ty0, ty1, ty1};
    const float wts[4] = {(1.0f - wx) * (1.0f - wy), wx * (1.0f - wy), (1.0f - wx) * wy, wx * wy};

    float u_sum = 0.0f, v_sum = 0.0f, w_sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int tidx = tys[i] * c_tx + txs[i];
        int dx = (int)clone_dx[tidx];
        int dy = (int)clone_dy[tidx];
        if (dx == 0 && dy == 0) continue;
        int sux = min(uw - 7, max(6, ux + (dx / 2)));
        int suy = min(uh - 9, max(6, uy + (dy / 2)));
        if (active_mask[min(h - 1, suy * 2) * w + min(w - 1, sux * 2)] > 0.05f) continue;

        float wt = wts[i];
        u_sum += wt * (float)cur_uv[suy * cur_uv_stride + sux * 2];
        v_sum += wt * (float)cur_uv[suy * cur_uv_stride + sux * 2 + 1];
        w_sum += wt;
    }
    if (w_sum < 1e-4f) return;

    float u_src = u_sum / w_sum;
    float v_src = v_sum / w_sum;
    // Gentle 35% chroma pull toward matched clean patch (zero harsh color jumps across boundaries!)
    float edge_w = clampf((m - 0.05f) / 0.35f, 0.0f, 1.0f);
    edge_w = edge_w * edge_w * (3.0f - 2.0f * edge_w);
    float direct_w = clampf(0.35f * clone_strength * edge_w * temp_deficit, 0.0f, 0.45f);
    int uidx = uy * uw + ux;
    work_u[uidx] = clampf(work_u[uidx] * (1.0f - direct_w) + u_src * direct_w, 16.0f, 240.0f);
    work_v[uidx] = clampf(work_v[uidx] * (1.0f - direct_w) + v_src * direct_w, 16.0f, 240.0f);
}

// ----------------------------------------------------------------------------
// v4.0.0 Kernels: Keyframe-Sparse AI Touch-Up Tracking & Hermite X-Y Blending
// Tracks clean surrounding pixels around a cached AI-painted keyframe crop and
// warps+blends the cached AI patch across subsequent frames at >100 fps!
// ----------------------------------------------------------------------------
__global__ void ai_kf_track_sad_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ kf_ref_y,
    const float* __restrict__ active_mask,
    const uint8_t* __restrict__ hint_mask,
    int cx0, int cy0, int cw, int ch,
    int w, int h,
    int mdx, int mdy,
    float* __restrict__ acc // [0]=sad_sum, [1]=cnt
) {
    int lx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int ly = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (lx >= cw || ly >= ch) return;

    int fx = cx0 + lx;
    int fy = cy0 + ly;
    int rx = lx - mdx;
    int ry = ly - mdy;
    if (fx < 0 || fx >= w || fy < 0 || fy >= h) return;
    if (rx < 0 || rx >= cw || ry < 0 || ry >= ch) return;

    int fidx = fy * w + fx;
    if (active_mask[fidx] > 0.05f || (hint_mask && hint_mask[fidx] >= 48)) return;

    float d = fabsf((float)cur_y[fy * cur_stride + fx] - (float)kf_ref_y[ry * cw + rx]);
    atomicAdd(&acc[0], d);
    atomicAdd(&acc[1], 1.0f);
}

__global__ void ai_kf_blend_y_kernel(
    const uint8_t* __restrict__ kf_y,
    const float* __restrict__ active_mask,
    const uint8_t* __restrict__ hint_mask,
    uint8_t* __restrict__ out_y, int out_stride,
    int cx0, int cy0, int cw, int ch,
    int w, int h,
    int mdx, int mdy,
    float blend_strength,
    unsigned long long* __restrict__ mod_count
) {
    int lx = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= cw || ly >= ch) return;

    int fx = cx0 + lx;
    int fy = cy0 + ly;
    if (fx < 0 || fx >= w || fy < 0 || fy >= h) return;

    int fidx = fy * w + fx;
    float m = active_mask[fidx];
    if (hint_mask && hint_mask[fidx] >= 48) {
        m = fmaxf(m, (hint_mask[fidx] >= 180) ? 1.0f : 0.75f);
    }
    if (m < 0.04f) return;

    int sx = min(cw - 1, max(0, lx - mdx));
    int sy = min(ch - 1, max(0, ly - mdy));
    float kf_v = (float)kf_y[sy * cw + sx];
    float cur_v = (float)out_y[fy * out_stride + fx];

    float t = clampf((m - 0.04f) / 0.45f, 0.0f, 1.0f);
    float eff = (t * t * (3.0f - 2.0f * t)) * clampf(blend_strength, 0.0f, 1.0f);
    float nv = clampf(cur_v * (1.0f - eff) + kf_v * eff, 16.0f, 235.0f);
    out_y[fy * out_stride + fx] = (uint8_t)lrintf(nv);
    if (fabsf(nv - cur_v) >= 1.5f) atomicAdd(mod_count, 1ULL);
}

__global__ void ai_kf_blend_uv_kernel(
    const uint8_t* __restrict__ kf_uv,
    const float* __restrict__ active_mask,
    const uint8_t* __restrict__ hint_mask,
    uint8_t* __restrict__ out_uv, int out_uv_stride,
    int cx0, int cy0, int cw, int ch,
    int w, int h,
    int mdx, int mdy,
    float blend_strength
) {
    int ulx = blockIdx.x * blockDim.x + threadIdx.x;
    int uly = blockIdx.y * blockDim.y + threadIdx.y;
    int uc_w = cw >> 1, uc_h = ch >> 1;
    if (ulx >= uc_w || uly >= uc_h) return;

    int fx = cx0 + (ulx << 1);
    int fy = cy0 + (uly << 1);
    int ux = fx >> 1, uy = fy >> 1;
    int uw = w >> 1, uh = h >> 1;
    if (ux < 0 || ux >= uw || uy < 0 || uy >= uh) return;

    int fidx = min(h - 1, fy) * w + min(w - 1, fx);
    float m = active_mask[fidx];
    if (hint_mask && hint_mask[fidx] >= 48) {
        m = fmaxf(m, (hint_mask[fidx] >= 180) ? 1.0f : 0.75f);
    }
    if (m < 0.05f) return;

    int sux = min(uc_w - 1, max(0, ulx - (mdx / 2)));
    int suy = min(uc_h - 1, max(0, uly - (mdy / 2)));
    float ku = (float)kf_uv[suy * cw + (sux << 1)];
    float kv = (float)kf_uv[suy * cw + (sux << 1) + 1];
    float cu = (float)out_uv[uy * out_uv_stride + (ux << 1)];
    float cv = (float)out_uv[uy * out_uv_stride + (ux << 1) + 1];

    float t = clampf((m - 0.05f) / 0.45f, 0.0f, 1.0f);
    float eff = (t * t * (3.0f - 2.0f * t)) * clampf(blend_strength, 0.0f, 1.0f);
    out_uv[uy * out_uv_stride + (ux << 1)]     = (uint8_t)lrintf(clampf(cu * (1.0f - eff) + ku * eff, 16.0f, 240.0f));
    out_uv[uy * out_uv_stride + (ux << 1) + 1] = (uint8_t)lrintf(clampf(cv * (1.0f - eff) + kv * eff, 16.0f, 240.0f));
}

// ----------------------------------------------------------------------------
// v4.2.0 Kernels: GPU-Native Per-Column Vertical Seam Alignment + Boundary Seam Detector
// Runs 100% in GPU 0 VRAM (1 thread per column, <0.05 ms/frame):
//   1. `columnwise_seam_align_y_kernel` / `_uv_kernel`: removes horizontal top/bottom
//      luma & chroma bands across replaced BUG/banner regions by interpolating the
//      exact per-column vertical boundary offset between top and bottom clean anchors.
//   2. `measure_boundary_seam_kernel`: computes mean_abs & signed top/bottom seam
//      discontinuity in VRAM to gate AI keyframe escalation & cache invalidation!
// ----------------------------------------------------------------------------
__global__ void columnwise_seam_align_y_kernel(
    uint8_t* __restrict__ out_y, int out_stride,
    const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1,
    int w, int h,
    float seam_strength
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= x1 || x < 2 || x >= w - 2) return;

    // Find top-most and bottom-most masked row in this column
    int yt = -1, yb = -1;
    for (int y = max(2, y0); y < min(h - 2, y1); ++y) {
        if (active_mask[y * w + x] >= 0.25f) {
            if (yt < 0) yt = y;
            yb = y;
        }
    }
    if (yt < 0 || (yb - yt) < 6) return;

    // Sample 5px clean anchor above yt and 5px replaced band inside yt
    float top_out = 0.0f, top_out_c = 0.0f;
    float top_in  = 0.0f, top_in_c  = 0.0f;
    for (int k = 1; k <= 5; ++k) {
        int yo = yt - k - 1;
        if (yo >= 2 && active_mask[yo * w + x] < 0.05f) {
            top_out += (float)out_y[yo * out_stride + x];
            top_out_c += 1.0f;
        }
        int yi = yt + k;
        if (yi <= yb && active_mask[yi * w + x] >= 0.25f) {
            top_in += (float)out_y[yi * out_stride + x];
            top_in_c += 1.0f;
        }
    }
    bool has_top = (top_out_c >= 2.0f && top_in_c >= 2.0f);
    float d_top = has_top ? clampf((top_out / top_out_c) - (top_in / top_in_c), -18.0f, 18.0f) : 0.0f;

    // Sample 5px clean anchor below yb and 5px replaced band inside yb
    float bot_out = 0.0f, bot_out_c = 0.0f;
    float bot_in  = 0.0f, bot_in_c  = 0.0f;
    for (int k = 1; k <= 5; ++k) {
        int yo = yb + k + 1;
        if (yo < h - 4 && active_mask[yo * w + x] < 0.05f) {
            bot_out += (float)out_y[yo * out_stride + x];
            bot_out_c += 1.0f;
        }
        int yi = yb - k;
        if (yi >= yt && active_mask[yi * w + x] >= 0.25f) {
            bot_in += (float)out_y[yi * out_stride + x];
            bot_in_c += 1.0f;
        }
    }
    bool has_bot = (bot_out_c >= 2.0f && bot_in_c >= 2.0f);
    float d_bot = has_bot ? clampf((bot_out / bot_out_c) - (bot_in / bot_in_c), -18.0f, 18.0f) : d_top;
    if (!has_top && !has_bot) return;
    if (!has_top) d_top = d_bot;

    float gain = 0.72f * clampf(seam_strength, 0.0f, 1.0f);
    float inv_span = 1.0f / (float)max(1, yb - yt);
    for (int y = yt; y <= yb; ++y) {
        float m = active_mask[y * w + x];
        if (m < 0.08f) continue;
        float frac = (float)(y - yt) * inv_span;
        float delta = (d_top * (1.0f - frac) + d_bot * frac) * gain * clampf(m, 0.0f, 1.0f);
        float v = (float)out_y[y * out_stride + x] + delta;
        out_y[y * out_stride + x] = (uint8_t)lrintf(clampf(v, 16.0f, 235.0f));
    }
}

__global__ void columnwise_seam_align_uv_kernel(
    uint8_t* __restrict__ out_uv, int out_uv_stride,
    const float* __restrict__ active_mask,
    int ux0, int uy0, int ux1, int uy1,
    int uw, int uh, int w, int h,
    float seam_strength
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (ux >= ux1 || ux < 1 || ux >= uw - 1) return;
    int lx = min(w - 1, ux << 1);

    int uyt = -1, uyb = -1;
    for (int uy = max(1, uy0); uy < min(uh - 1, uy1); ++uy) {
        int ly = min(h - 1, uy << 1);
        if (active_mask[ly * w + lx] >= 0.25f) {
            if (uyt < 0) uyt = uy;
            uyb = uy;
        }
    }
    if (uyt < 0 || (uyb - uyt) < 3) return;

    float tu_o = 0.0f, tv_o = 0.0f, tc_o = 0.0f;
    float tu_i = 0.0f, tv_i = 0.0f, tc_i = 0.0f;
    for (int k = 1; k <= 3; ++k) {
        int uyo = uyt - k - 1;
        if (uyo >= 1 && active_mask[min(h - 1, uyo << 1) * w + lx] < 0.05f) {
            tu_o += (float)out_uv[uyo * out_uv_stride + (ux << 1)];
            tv_o += (float)out_uv[uyo * out_uv_stride + (ux << 1) + 1];
            tc_o += 1.0f;
        }
        int uyi = uyt + k;
        if (uyi <= uyb && active_mask[min(h - 1, uyi << 1) * w + lx] >= 0.25f) {
            tu_i += (float)out_uv[uyi * out_uv_stride + (ux << 1)];
            tv_i += (float)out_uv[uyi * out_uv_stride + (ux << 1) + 1];
            tc_i += 1.0f;
        }
    }
    bool has_top = (tc_o >= 1.5f && tc_i >= 1.5f);
    float du_t = has_top ? clampf((tu_o / tc_o) - (tu_i / tc_i), -10.0f, 10.0f) : 0.0f;
    float dv_t = has_top ? clampf((tv_o / tc_o) - (tv_i / tc_i), -10.0f, 10.0f) : 0.0f;

    float bu_o = 0.0f, bv_o = 0.0f, bc_o = 0.0f;
    float bu_i = 0.0f, bv_i = 0.0f, bc_i = 0.0f;
    for (int k = 1; k <= 3; ++k) {
        int uyo = uyb + k + 1;
        if (uyo < uh - 2 && active_mask[min(h - 1, uyo << 1) * w + lx] < 0.05f) {
            bu_o += (float)out_uv[uyo * out_uv_stride + (ux << 1)];
            bv_o += (float)out_uv[uyo * out_uv_stride + (ux << 1) + 1];
            bc_o += 1.0f;
        }
        int uyi = uyb - k;
        if (uyi >= uyt && active_mask[min(h - 1, uyi << 1) * w + lx] >= 0.25f) {
            bu_i += (float)out_uv[uyi * out_uv_stride + (ux << 1)];
            bv_i += (float)out_uv[uyi * out_uv_stride + (ux << 1) + 1];
            bc_i += 1.0f;
        }
    }
    bool has_bot = (bc_o >= 1.5f && bc_i >= 1.5f);
    float du_b = has_bot ? clampf((bu_o / bc_o) - (bu_i / bc_i), -10.0f, 10.0f) : du_t;
    float dv_b = has_bot ? clampf((bv_o / bc_o) - (bv_i / bc_i), -10.0f, 10.0f) : dv_t;
    if (!has_top && !has_bot) return;
    if (!has_top) { du_t = du_b; dv_t = dv_b; }

    float gain = 0.68f * clampf(seam_strength, 0.0f, 1.0f);
    float inv_span = 1.0f / (float)max(1, uyb - uyt);
    for (int uy = uyt; uy <= uyb; ++uy) {
        float m = active_mask[min(h - 1, uy << 1) * w + lx];
        if (m < 0.08f) continue;
        float frac = (float)(uy - uyt) * inv_span;
        float du = (du_t * (1.0f - frac) + du_b * frac) * gain * clampf(m, 0.0f, 1.0f);
        float dv = (dv_t * (1.0f - frac) + dv_b * frac) * gain * clampf(m, 0.0f, 1.0f);
        float u = (float)out_uv[uy * out_uv_stride + (ux << 1)] + du;
        float v = (float)out_uv[uy * out_uv_stride + (ux << 1) + 1] + dv;
        out_uv[uy * out_uv_stride + (ux << 1)]     = (uint8_t)lrintf(clampf(u, 16.0f, 240.0f));
        out_uv[uy * out_uv_stride + (ux << 1) + 1] = (uint8_t)lrintf(clampf(v, 16.0f, 240.0f));
    }
}

__global__ void measure_boundary_seam_kernel(
    const uint8_t* __restrict__ out_y, int out_stride,
    const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1,
    int w, int h,
    float* __restrict__ acc // [0]=abs_sum, [1]=signed_sum, [2]=cnt
) {
    int x = x0 + (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (x >= x1 || x < 2 || x >= w - 2) return;

    int yt = -1, yb = -1;
    for (int y = max(2, y0); y < min(h - 2, y1); ++y) {
        if (active_mask[y * w + x] >= 0.25f) {
            if (yt < 0) yt = y;
            yb = y;
        }
    }
    if (yt < 0 || (yb - yt) < 6) return;

    // Top edge jump
    if (yt >= 6 && active_mask[(yt - 3) * w + x] < 0.05f && active_mask[(yt + 3) * w + x] >= 0.25f) {
        float vo = 0.5f * ((float)out_y[(yt - 2) * out_stride + x] + (float)out_y[(yt - 4) * out_stride + x]);
        float vi = 0.5f * ((float)out_y[(yt + 2) * out_stride + x] + (float)out_y[(yt + 4) * out_stride + x]);
        float d = vo - vi;
        atomicAdd(&acc[0], fabsf(d));
        atomicAdd(&acc[1], d);
        atomicAdd(&acc[2], 1.0f);
    }
    // Bottom edge jump
    if (yb < h - 8 && active_mask[(yb + 3) * w + x] < 0.05f && active_mask[(yb - 3) * w + x] >= 0.25f) {
        float vo = 0.5f * ((float)out_y[(yb + 2) * out_stride + x] + (float)out_y[(yb + 4) * out_stride + x]);
        float vi = 0.5f * ((float)out_y[(yb - 2) * out_stride + x] + (float)out_y[(yb - 4) * out_stride + x]);
        float d = vo - vi;
        atomicAdd(&acc[0], fabsf(d));
        atomicAdd(&acc[1], d);
        atomicAdd(&acc[2], 1.0f);
    }
}

// Host-side BT.709 NV12 <-> BGR24 local-crop helpers (only called on sparse AI keyframes!)
static void nv12_crop_to_bgr24(
    const std::vector<uint8_t>& y_buf,
    const std::vector<uint8_t>& uv_buf,
    int cw, int ch,
    std::vector<uint8_t>& out_bgr
) {
    out_bgr.resize((size_t)cw * (size_t)ch * 3);
    for (int y = 0; y < ch; ++y) {
        const uint8_t* yr = y_buf.data() + (size_t)y * cw;
        const uint8_t* uvr = uv_buf.data() + (size_t)(y >> 1) * cw;
        uint8_t* bgr = out_bgr.data() + (size_t)y * cw * 3;
        for (int x = 0; x < cw; ++x) {
            float Y = 1.164383f * ((float)yr[x] - 16.0f);
            float U = (float)uvr[(x & ~1)]     - 128.0f;
            float V = (float)uvr[(x & ~1) + 1] - 128.0f;
            float R = Y + 1.792741f * V;
            float G = Y - 0.213249f * U - 0.532909f * V;
            float B = Y + 2.112402f * U;
            bgr[x * 3 + 0] = (uint8_t)std::max(0, std::min(255, (int)std::lrintf(B)));
            bgr[x * 3 + 1] = (uint8_t)std::max(0, std::min(255, (int)std::lrintf(G)));
            bgr[x * 3 + 2] = (uint8_t)std::max(0, std::min(255, (int)std::lrintf(R)));
        }
    }
}

static void bgr24_to_nv12_crop(
    const std::vector<uint8_t>& bgr_buf,
    int cw, int ch,
    std::vector<uint8_t>& out_y,
    std::vector<uint8_t>& out_uv
) {
    out_y.resize((size_t)cw * (size_t)ch);
    out_uv.resize((size_t)cw * (size_t)(ch / 2));
    for (int y = 0; y < ch; ++y) {
        const uint8_t* bgr = bgr_buf.data() + (size_t)y * cw * 3;
        uint8_t* yr = out_y.data() + (size_t)y * cw;
        for (int x = 0; x < cw; ++x) {
            float B = (float)bgr[x * 3 + 0];
            float G = (float)bgr[x * 3 + 1];
            float R = (float)bgr[x * 3 + 2];
            float Y = 16.0f + 0.182586f * R + 0.614231f * G + 0.062007f * B;
            yr[x] = (uint8_t)std::max(16, std::min(235, (int)std::lrintf(Y)));
        }
    }
    for (int uy = 0; uy < ch / 2; ++uy) {
        const uint8_t* r0 = bgr_buf.data() + (size_t)(uy * 2) * cw * 3;
        const uint8_t* r1 = bgr_buf.data() + (size_t)(uy * 2 + 1) * cw * 3;
        uint8_t* uvr = out_uv.data() + (size_t)uy * cw;
        for (int ux = 0; ux < cw / 2; ++ux) {
            int x0 = ux * 2 * 3, x1 = (ux * 2 + 1) * 3;
            float B = 0.25f * (r0[x0] + r0[x1] + r1[x0] + r1[x1]);
            float G = 0.25f * (r0[x0 + 1] + r0[x1 + 1] + r1[x0 + 1] + r1[x1 + 1]);
            float R = 0.25f * (r0[x0 + 2] + r0[x1 + 2] + r1[x0 + 2] + r1[x1 + 2]);
            float U = 128.0f - 0.100644f * R - 0.338572f * G + 0.439216f * B;
            float V = 128.0f + 0.439216f * R - 0.398942f * G - 0.040274f * B;
            uvr[ux * 2 + 0] = (uint8_t)std::max(16, std::min(240, (int)std::lrintf(U)));
            uvr[ux * 2 + 1] = (uint8_t)std::max(16, std::min(240, (int)std::lrintf(V)));
        }
    }
}

// ----------------------------------------------------------------------------
// Memory Management & Hint Mask Loader
// ----------------------------------------------------------------------------
void free_state_buffers(BugRemovalState* st) {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(st->d_hint_mask); cf(st->d_hint_gx); cf(st->d_hint_gy); cf(st->d_hint_alpha);
    cf(st->d_last_scene_y); cf(st->d_deglow_y); cf(st->d_deglow_uv);
    cf(st->d_ema_gx); cf(st->d_ema_gy); cf(st->d_ema_mag);
    cf(st->d_bin_a); cf(st->d_bin_b); cf(st->d_active_mask);
    cf(st->d_work_y0); cf(st->d_work_y1);
    cf(st->d_work_u0); cf(st->d_work_u1);
    cf(st->d_work_v0); cf(st->d_work_v1);
    cf(st->d_tx); cf(st->d_ty); cf(st->d_coh);
    cf(st->d_temp_y); cf(st->d_temp_u); cf(st->d_temp_v);
    cf(st->d_temp_w); cf(st->d_temp_w_uv);
    cf(st->d_mv_x); cf(st->d_mv_y); cf(st->d_mv_sad); cf(st->d_mv_dc);
    cf(st->d_clone_dx); cf(st->d_clone_dy); cf(st->d_clone_dx_s); cf(st->d_clone_dy_s);
    cf(st->d_corr_acc); cf(st->d_mod_count);
    for (auto& hint : st->hints) {
        cf(hint.d_mask); cf(hint.d_gx); cf(hint.d_gy); cf(hint.d_s_map); cf(hint.d_cy_map);
        hint.mask_loaded = false;
        hint.has_grad_prior = false;
        hint.has_deblend_maps = false;
    }
    for (int k = 0; k < kMaxRois; ++k) {
        cf(st->ai_kfs[k].d_kf_y);
        cf(st->ai_kfs[k].d_kf_uv);
        cf(st->ai_kfs[k].d_kf_ref_y);
        st->ai_kfs[k].valid = false;
    }
    st->width = 0;
    st->height = 0;
}

bool ensure_state_buffers(BugRemovalState* st, int w, int h) {
    if (st->width == w && st->height == h && st->d_active_mask != nullptr) return true;
    free_state_buffers(st);

    size_t np = (size_t)w * (size_t)h;
    size_t nuv = (size_t)(w / 2) * (size_t)(h / 2);
    size_t ntiles = 4096;

    bool ok = true;
    ok &= (cudaMalloc(&st->d_hint_mask,   np * sizeof(uint8_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_hint_gx,     np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_hint_gy,     np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_hint_alpha,  np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_last_scene_y, np * sizeof(uint8_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_deglow_y,     np * sizeof(uint8_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_deglow_uv,    (size_t)w * (size_t)(h / 2) * sizeof(uint8_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_ema_gx,      np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_ema_gy,      np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_ema_mag,     np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_bin_a,       np * sizeof(uint8_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_bin_b,       np * sizeof(uint8_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_active_mask, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_y0,     np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_y1,     np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_u0,     nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_u1,     nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_v0,     nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_v1,     nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_tx,          np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_ty,          np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_coh,         np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_y,      np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_u,      nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_v,      nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_w,      np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_w_uv,   nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_x,        ntiles * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_y,        ntiles * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_sad,      ntiles * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_dc,       ntiles * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dx,    32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dy,    32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dx_s,  32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dy_s,  32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_corr_acc,    8 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mod_count,   sizeof(unsigned long long)) == cudaSuccess);

    if (!ok) {
        free_state_buffers(st);
        return false;
    }

    cudaMemset(st->d_hint_mask,   0, np * sizeof(uint8_t));
    cudaMemset(st->d_hint_gx,     0, np * sizeof(float));
    cudaMemset(st->d_hint_gy,     0, np * sizeof(float));
    cudaMemset(st->d_hint_alpha,  0, np * sizeof(float));
    cudaMemset(st->d_last_scene_y, 0, np * sizeof(uint8_t));
    cudaMemset(st->d_ema_gx,      0, np * sizeof(float));
    cudaMemset(st->d_ema_gy,      0, np * sizeof(float));
    cudaMemset(st->d_ema_mag,     0, np * sizeof(float));
    cudaMemset(st->d_bin_a,       0, np * sizeof(uint8_t));
    cudaMemset(st->d_bin_b,       0, np * sizeof(uint8_t));
    cudaMemset(st->d_active_mask, 0, np * sizeof(float));

    st->width = w;
    st->height = h;
    st->frames_seen = 0;
    st->distinct_scenes_seen = 0;
    st->last_scene_frame = -1000;
    st->ai_calls_used = 0;
    st->ai_kf_reuses = 0;
    for (int k = 0; k < kMaxRois; ++k) st->ai_kfs[k].valid = false;

    // Upload each hint's independent compact (w*h) mask & gradient prior into its own VRAM buffer
    for (auto& hint : st->hints) {
        if (hint.mask_path.empty() || hint.w <= 0 || hint.h <= 0) continue;
        std::ifstream fm(hint.mask_path, std::ios::binary);
        if (!fm) continue;
        size_t expected = (size_t)hint.w * (size_t)hint.h;
        std::vector<uint8_t> roi_m(expected);
        fm.read(reinterpret_cast<char*>(roi_m.data()), (std::streamsize)expected);
        if ((size_t)fm.gcount() != expected) continue;

        if (cudaMalloc(&hint.d_mask, expected * sizeof(uint8_t)) != cudaSuccess) continue;
        cudaMemcpy(hint.d_mask, roi_m.data(), expected * sizeof(uint8_t), cudaMemcpyHostToDevice);
        hint.mask_loaded = true;

        if (!hint.gx_path.empty() && !hint.gy_path.empty()) {
            std::ifstream fgx(hint.gx_path, std::ios::binary);
            std::ifstream fgy(hint.gy_path, std::ios::binary);
            if (fgx && fgy) {
                std::vector<float> roi_gx(expected), roi_gy(expected);
                fgx.read(reinterpret_cast<char*>(roi_gx.data()), (std::streamsize)(expected * sizeof(float)));
                fgy.read(reinterpret_cast<char*>(roi_gy.data()), (std::streamsize)(expected * sizeof(float)));
                if ((size_t)fgx.gcount() == expected * sizeof(float) &&
                    (size_t)fgy.gcount() == expected * sizeof(float)) {
                    if (cudaMalloc(&hint.d_gx, expected * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&hint.d_gy, expected * sizeof(float)) == cudaSuccess) {
                        cudaMemcpy(hint.d_gx, roi_gx.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(hint.d_gy, roi_gy.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        hint.has_grad_prior = true;
                    }
                }
            }
        }

        if (!hint.s_path.empty() && !hint.cy_path.empty()) {
            std::ifstream fs(hint.s_path, std::ios::binary);
            std::ifstream fcy(hint.cy_path, std::ios::binary);
            if (fs && fcy) {
                std::vector<float> roi_s(expected), roi_cy(expected);
                fs.read(reinterpret_cast<char*>(roi_s.data()), (std::streamsize)(expected * sizeof(float)));
                fcy.read(reinterpret_cast<char*>(roi_cy.data()), (std::streamsize)(expected * sizeof(float)));
                if ((size_t)fs.gcount() == expected * sizeof(float) &&
                    (size_t)fcy.gcount() == expected * sizeof(float)) {
                    if (cudaMalloc(&hint.d_s_map, expected * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&hint.d_cy_map, expected * sizeof(float)) == cudaSuccess) {
                        cudaMemcpy(hint.d_s_map, roi_s.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(hint.d_cy_map, roi_cy.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        hint.has_deblend_maps = true;
                    }
                }
            }
        }
    }
    return true;
}

static const char* kParamsSchemaJson = R"JSON([
  {"name":"strength","label":"BUG Removal Blend Strength","type":"float","min":0.0,"max":1.5,"step":0.05,"default":1.0,"description":"Overall blend strength of reconstructed pixels across detected BUG strokes"},
  {"name":"auto_discover","label":"Online Self-Discovery (Unhinted BUGs)","type":"float","min":0.0,"max":1.0,"step":0.1,"default":0.0,"description":"Optional real-time perimeter discovery across >=15 distinct scenes (off by default; full-movie VRAM hint probe already scans all 4 corners)"},
  {"name":"temporal_weight","label":"Temporal Motion Propagation","type":"float","min":0.0,"max":2.0,"step":0.1,"default":1.0,"description":"Stage 1: Weight of 49-frame bidirectional motion-compensated clean background pixels"},
  {"name":"spatial_inpaint","label":"Anisotropic Spatial Inpainting","type":"float","min":0.0,"max":1.0,"step":0.1,"default":1.0,"description":"Stage 2: Edge-directed harmonic + structure-tensor diffusion inside occluded regions"},
  {"name":"deblend_detail","label":"Transparent Detail Recovery","type":"float","min":0.0,"max":1.5,"step":0.1,"default":1.0,"description":"Recover underlying orthogonal fine texture through semi-transparent watermarks"},
  {"name":"clone_stamp","label":"Adjacent Clone-Stamp + X-Y Blend","type":"float","min":0.0,"max":1.5,"step":0.1,"default":1.0,"description":"Stage 2b: Clone coherent real texture from adjacent clean pixels onto opaque/static-camera BUGs"},
  {"name":"seam_align","label":"Per-Column Vertical Seam Alignment","type":"float","min":0.0,"max":1.0,"step":0.1,"default":1.0,"description":"Stage 2c: GPU per-column Y/U/V top-and-bottom edge alignment eliminating horizontal replacement bands"},
  {"name":"detect_banners","label":"GPU Edge-Rail Banner Detection","type":"float","min":0.0,"max":1.0,"step":1.0,"default":1.0,"description":"Run GPU-VRAM Edge-Rail Banner Scanner on clip windows to automatically detect & remove lower-third/1/3-screen banners"},
  {"name":"ai_touchup","label":"Seam-Gated Sparse AI Touch-Up","type":"float","min":0.0,"max":1.0,"step":1.0,"default":0.0,"description":"Stage 3: Call Host AI inpainting on sparse keyframes only when boundary seam error exceeds threshold"},
  {"name":"max_ai_keyframes","label":"AI Keyframe Budget Cap","type":"float","min":0.0,"max":60.0,"step":1.0,"default":15.0,"description":"Hard per-movie limit on AI keyframe calls (prevents multi-hour renders)"},
  {"name":"self_check","label":"Post-Removal Heatmap Self-Check","type":"float","min":0.0,"max":1.0,"step":1.0,"default":1.0,"description":"Inspect post-removal diff heatmap and automatically restore original pixels for diffuse/non-BUG false positives"}
])JSON";

static const char* kCompatJson = R"JSON({
  "exclusive_category": true,
  "conflicts_with": [],
  "must_precede_categories": ["sharpen"],
  "must_follow_categories": ["deinterlace"],
  "formats": ["NV12"]
})JSON";

static const VcPluginDescriptor kDescriptor = {
    VIDCLEAN_PLUGIN_ABI_VERSION,
    "bug_removal",
    "4.2.0",
    "Composable Multi-Stage + GPU Seam-Aligned & Seam-Gated AI BUG/Banner Remover (v4.2)",
    "bug_removal",
    650,
    "Composable GPU BUG & banner remover: (1) inverse-alpha de-blending for translucent logos, (2) 49-frame bidirectional motion-compensated temporal propagation, (3) edge-directed spatial + coherent Clone-Stamp, (4) GPU per-column Y/U/V boundary seam alignment + slide-offset tracking, and (5) seam-gated keyframe-sparse wide-context AI touch-up.",
    24,
    24,
    1,
    kParamsSchemaJson,
    kCompatJson
};

} // namespace

extern "C" {

const VcPluginDescriptor* vidclean_plugin_describe(void) {
    return &kDescriptor;
}

void* vidclean_plugin_create(int device_id, const char* params_json) {
    auto* st = new BugRemovalState();
    st->device_id       = device_id;
    st->strength        = std::max(0.0f, std::min(1.5f, parse_json_float(params_json, "strength", 1.0f)));
    st->auto_discover   = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "auto_discover", 0.0f)));
    st->temporal_weight = std::max(0.0f, std::min(2.0f, parse_json_float(params_json, "temporal_weight", 1.0f)));
    st->spatial_inpaint = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "spatial_inpaint", 1.0f)));
    st->deblend_detail  = std::max(0.0f, std::min(1.5f, parse_json_float(params_json, "deblend_detail", 1.0f)));
    st->clone_stamp      = std::max(0.0f, std::min(1.5f, parse_json_float(params_json, "clone_stamp", 1.0f)));
    st->seam_align       = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "seam_align", 1.0f)));
    st->ai_touchup       = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "ai_touchup", 0.0f)));
    st->max_ai_keyframes = std::max(0, std::min(60, (int)std::lrintf(parse_json_float(params_json, "max_ai_keyframes", 15.0f))));
    st->self_check       = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "self_check", 1.0f)));
    parse_bug_hints(params_json, st->hints);
    return st;
}

void vidclean_plugin_reset(void* instance) {
    auto* st = static_cast<BugRemovalState*>(instance);
    if (!st) return;
    st->frames_seen = 0;
    st->distinct_scenes_seen = 0;
    st->last_scene_frame = -1000;
    st->ai_calls_used = 0;
    st->ai_kf_reuses = 0;
    for (int k = 0; k < kMaxRois; ++k) st->ai_kfs[k].valid = false;
    if (st->width > 0 && st->height > 0) {
        size_t np = (size_t)st->width * (size_t)st->height;
        cudaSetDevice(st->device_id);
        if (st->d_ema_gx)  cudaMemset(st->d_ema_gx,  0, np * sizeof(float));
        if (st->d_ema_gy)  cudaMemset(st->d_ema_gy,  0, np * sizeof(float));
        if (st->d_ema_mag) cudaMemset(st->d_ema_mag, 0, np * sizeof(float));
    }
}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<BugRemovalState*>(instance);
    if (!st || !req || !req->window || req->window_len <= 0) return -1;

    int c_idx = std::max(0, std::min(req->window_len - 1, req->center_idx));
    const VcGpuFrameView& cur = req->window[c_idx];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(req->cuda_stream);
    cudaSetDevice(req->device_id);

    int w = cur.width;
    int h = cur.height;
    if (w <= 0 || h <= 0) return -1;

    if (!ensure_state_buffers(st, w, h)) return -2;

    // 1. Bit-exact passthrough copy (every pixel outside active BUG strokes is 100% untouched!)
    cudaMemcpy2DAsync(req->output.d_y, req->output.y_stride, cur.d_y, cur.y_stride, w, h, cudaMemcpyDeviceToDevice, stream);
    if (cur.d_uv && req->output.d_uv) {
        cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, w, h / 2, cudaMemcpyDeviceToDevice, stream);
    }

    if (st->strength <= 0.01f) {
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes), "BugRemoval[bypass]");
        }
        return 0;
    }

    dim3 blk(16, 16);
    dim3 full_grid((w + 15) / 16, (h + 15) / 16);

    // 2. Multi-Scene Cut Gate: ONLY update online discovery EMA when a genuinely new scene cut occurs (SAD >= 24, >=450f apart)!
    int is_new_scene = 0;
    if (st->auto_discover > 0.05f) {
        if (st->distinct_scenes_seen == 0) {
            is_new_scene = 1;
            st->distinct_scenes_seen = 1;
            st->last_scene_frame = st->frames_seen;
            cudaMemcpy2DAsync(st->d_last_scene_y, w, cur.d_y, cur.y_stride, w, h, cudaMemcpyDeviceToDevice, stream);
        } else if ((st->frames_seen - st->last_scene_frame) >= 450 && (st->frames_seen % 15) == 0) {
            cudaMemsetAsync(st->d_corr_acc, 0, 2 * sizeof(float), stream);
            dim3 sgrid(((w / 16) + 15) / 16, ((h / 16) + 15) / 16);
            scene_diff_kernel<<<sgrid, blk, 0, stream>>>(
                cur.d_y, cur.y_stride, st->d_last_scene_y, w, h, st->d_corr_acc
            );
            float h_sd[2] = {0, 0};
            cudaMemcpyAsync(h_sd, st->d_corr_acc, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            float mean_sad = (h_sd[1] > 10.0f) ? (h_sd[0] / h_sd[1]) : 0.0f;
            if (mean_sad >= 24.0f) {
                is_new_scene = 1;
                st->distinct_scenes_seen++;
                st->last_scene_frame = st->frames_seen;
                cudaMemcpy2DAsync(st->d_last_scene_y, w, cur.d_y, cur.y_stride, w, h, cudaMemcpyDeviceToDevice, stream);
            }
        }
    }

    // Update online perimeter persistence EMA (only on distinct scenes) + discover unhinted BUG strokes (requires >= 15 scenes!)
    if (st->auto_discover > 0.05f && (is_new_scene || st->distinct_scenes_seen >= 15)) {
        update_ema_and_discover_kernel<<<full_grid, blk, 0, stream>>>(
            cur.d_y, cur.y_stride,
            st->d_hint_mask,
            st->d_ema_gx, st->d_ema_gy, st->d_ema_mag,
            st->d_bin_a,
            w, h,
            st->distinct_scenes_seen,
            is_new_scene,
            st->auto_discover
        );
    }
    st->frames_seen++;

    // Build list of active ROIs: all hinted ROIs + (if auto_discover enabled & warmed up) 4 corner zones
    std::vector<ActiveRoi> rois;
    int active_hints = 0;

    for (int hi = 0; hi < (int)st->hints.size(); ++hi) {
        const auto& hint = st->hints[hi];
        if (!hint.mask_loaded || !hint.d_mask) continue;
        ActiveRoi r;
        r.x0 = std::max(0, hint.x - 12);
        r.y0 = std::max(0, hint.y - 12);
        r.x1 = std::min(w, hint.x + hint.w + 12);
        r.y1 = std::min(h, hint.y + hint.h + 12);
        r.est_alpha = hint.est_alpha;
        r.gate = 1.0f;
        r.hint_idx = hi;

        // Per-frame signed-gradient presence verification using this hint's own independent VRAM template!
        // For wide banner hints (w >= 30% frame width), also probes GPU slide-in/slide-out offsets!
        if (hint.has_grad_prior && hint.d_gx && hint.d_gy) {
            dim3 hgrid((hint.w + 15) / 16, (hint.h + 15) / 16);
            auto eval_slide = [&](int sdx, int sdy) -> float {
                cudaMemsetAsync(st->d_corr_acc, 0, 4 * sizeof(float), stream);
                hint_presence_corr_kernel<<<hgrid, blk, 0, stream>>>(
                    cur.d_y, cur.y_stride,
                    hint.d_mask, hint.d_gx, hint.d_gy,
                    hint.x, hint.y, hint.w, hint.h,
                    sdx, sdy, w, h,
                    st->d_corr_acc
                );
                float h_acc[4] = {0, 0, 0, 0};
                cudaMemcpyAsync(h_acc, st->d_corr_acc, 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                float denom = sqrtf(std::max(1e-5f, h_acc[1] * h_acc[2]));
                return (h_acc[3] > 20.0f) ? (h_acc[0] / denom) : 0.0f;
            };

            float best_corr = eval_slide(0, 0);
            int best_sdx = 0, best_sdy = 0;
            if (hint.w >= (int)(w * 0.30f) && best_corr < 0.38f) {
                const int cand_dy[5] = {16, 32, 56, 88, 128};
                const int cand_dx[4] = {-48, 48, -96, 96};
                for (int dy : cand_dy) {
                    float c = eval_slide(0, dy);
                    if (c > best_corr) { best_corr = c; best_sdx = 0; best_sdy = dy; }
                }
                if (best_corr < 0.38f) {
                    for (int dx : cand_dx) {
                        float c = eval_slide(dx, 0);
                        if (c > best_corr) { best_corr = c; best_sdx = dx; best_sdy = 0; }
                    }
                }
            }
            r.slide_dx = best_sdx;
            r.slide_dy = best_sdy;
            if (best_sdx != 0 || best_sdy != 0) {
                r.x0 = std::max(0, hint.x + best_sdx - 12);
                r.y0 = std::max(0, hint.y + best_sdy - 12);
                r.x1 = std::min(w, hint.x + best_sdx + hint.w + 12);
                r.y1 = std::min(h, hint.y + best_sdy + hint.h + 12);
            }
            float t = std::max(0.0f, std::min(1.0f, (best_corr - 0.16f) / 0.18f));
            r.gate = t * t * (3.0f - 2.0f * t);
        }
        if (r.gate > 0.02f) {
            active_hints++;
            rois.push_back(r);
        }
    }

    // If online self-discovery is enabled and has observed >= 15 genuinely distinct scenes, check unhinted perimeter corners
    if (st->auto_discover > 0.05f && st->distinct_scenes_seen >= 15 && rois.size() < kMaxRois) {
        int cw = (int)(w * 0.26f);
        int ch = (int)(h * 0.22f);
        ActiveRoi corners[4] = {
            {0,      h - ch, cw,     h,  0.65f, 0.0f}, // BL
            {w - cw, h - ch, w,      h,  0.65f, 0.0f}, // BR
            {0,      0,      cw,     ch, 0.65f, 0.0f}, // TL
            {w - cw, 0,      w,      ch, 0.65f, 0.0f}, // TR
        };
        for (int c = 0; c < 4 && rois.size() < kMaxRois; ++c) {
            // Skip corner if already substantially covered by a hint ROI
            bool covered = false;
            for (const auto& hr : rois) {
                int ox0 = std::max(hr.x0, corners[c].x0);
                int oy0 = std::max(hr.y0, corners[c].y0);
                int ox1 = std::min(hr.x1, corners[c].x1);
                int oy1 = std::min(hr.y1, corners[c].y1);
                if (ox1 > ox0 && oy1 > oy0) {
                    int inter = (ox1 - ox0) * (oy1 - oy0);
                    int area = (hr.x1 - hr.x0) * (hr.y1 - hr.y0);
                    if (inter > area / 2) { covered = true; break; }
                }
            }
            if (!covered) rois.push_back(corners[c]);
        }
    }

    if (rois.empty()) {
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                          "BugRemoval[passthrough hints=%zu active=0]", st->hints.size());
        }
        return 0;
    }

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    cudaMemsetAsync(st->d_active_mask, 0, (size_t)w * (size_t)h * sizeof(float), stream);

    const int offsets[8] = {-24, -18, -12, -6, 6, 12, 18, 24};
    int reverted_rois = 0;

    // Process each active ROI independently (fast! ~10% of frame area!)
    for (const auto& r : rois) {
        int rw = r.x1 - r.x0;
        int rh = r.y1 - r.y0;
        if (rw < 8 || rh < 8) continue;

        dim3 rgrid((rw + 15) / 16, (rh + 15) / 16);

        // 3a. Stamp this ROI's own independent per-hint mask/grad into scratch (supports slide_dx/dy!)
        if (r.hint_idx >= 0 && r.hint_idx < (int)st->hints.size()) {
            const auto& h_ref = st->hints[r.hint_idx];
            stamp_hint_into_scratch_kernel<<<rgrid, blk, 0, stream>>>(
                h_ref.d_mask, h_ref.d_gx, h_ref.d_gy,
                h_ref.x, h_ref.y, h_ref.w, h_ref.h,
                r.slide_dx, r.slide_dy,
                st->d_hint_mask, st->d_hint_gx, st->d_hint_gy,
                r.x0, r.y0, r.x1, r.y1, w, h
            );
        } else {
            stamp_hint_into_scratch_kernel<<<rgrid, blk, 0, stream>>>(
                nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0,
                st->d_hint_mask, st->d_hint_gx, st->d_hint_gy,
                r.x0, r.y0, r.x1, r.y1, w, h
            );
        }

        // 3b. Morphological close + dilate on online discovered strokes inside ROI (only for unhinted discovery passes after >= 15 scenes)
        if (st->auto_discover > 0.05f && st->distinct_scenes_seen >= 15 && r.gate <= 0.02f) {
            morph_roi_kernel<<<rgrid, blk, 0, stream>>>(st->d_bin_a, st->d_bin_b, r.x0, r.y0, r.x1, r.y1, w, h, 3, 1);
            morph_roi_kernel<<<rgrid, blk, 0, stream>>>(st->d_bin_b, st->d_bin_a, r.x0, r.y0, r.x1, r.y1, w, h, 2, 0);
            morph_roi_kernel<<<rgrid, blk, 0, stream>>>(st->d_bin_a, st->d_bin_b, r.x0, r.y0, r.x1, r.y1, w, h, 2, 1);
        } else {
            cudaMemsetAsync(st->d_bin_b, 0, (size_t)w * (size_t)h * sizeof(uint8_t), stream);
        }

        // 3b. Compose final per-frame soft stroke mask (promoting heavy trapped opaque glow into active_mask!)
        bool will_use_inv_alpha = (
            st->deblend_detail > 0.05f &&
            r.hint_idx >= 0 && r.hint_idx < (int)st->hints.size() &&
            st->hints[r.hint_idx].deblendable &&
            st->hints[r.hint_idx].has_deblend_maps &&
            st->hints[r.hint_idx].d_s_map && st->hints[r.hint_idx].d_cy_map
        );
        const float* comp_s_map = nullptr;
        const float* comp_cy_map = nullptr;
        int comp_hx = 0, comp_hy = 0, comp_hw = 0, comp_hh = 0;
        int promote_heavy_glow = 0;
        if (!will_use_inv_alpha && r.hint_idx >= 0 && r.hint_idx < (int)st->hints.size()) {
            const auto& h_ref = st->hints[r.hint_idx];
            if (h_ref.has_deblend_maps && h_ref.d_s_map && h_ref.d_cy_map) {
                comp_s_map = h_ref.d_s_map;
                comp_cy_map = h_ref.d_cy_map;
                comp_hx = h_ref.x; comp_hy = h_ref.y; comp_hw = h_ref.w; comp_hh = h_ref.h;
                promote_heavy_glow = 1;
            }
        }
        int is_wide_banner = (r.hint_idx >= 0 && r.hint_idx < (int)st->hints.size() &&
                              st->hints[r.hint_idx].w >= (int)(w * 0.30f)) ? 1 : 0;
        compose_active_mask_kernel<<<rgrid, blk, 0, stream>>>(
            cur.d_y, cur.y_stride,
            st->d_hint_mask, st->d_hint_gx, st->d_hint_gy, st->d_bin_b,
            comp_s_map, comp_cy_map, comp_hx, comp_hy, comp_hw, comp_hh, promote_heavy_glow,
            is_wide_banner,
            st->d_active_mask,
            r.x0, r.y0, r.x1, r.y1, w, h, r.gate
        );

        // 3c (v3.3.0): For opaque BUGs with a soft translucent radial glow halo (hint_mask == 96),
        // inverse-alpha de-glow the outer soft halo FIRST onto d_deglow_y/uv & output so real underlying
        // texture is preserved AND Clone-Stamp samples clean un-glowed background pixels!
        const uint8_t* src_y_ptr = cur.d_y;
        int src_y_stride = cur.y_stride;
        const uint8_t* src_uv_ptr = cur.d_uv;
        int src_uv_stride = cur.uv_stride;
        if (!will_use_inv_alpha && r.hint_idx >= 0 && r.hint_idx < (int)st->hints.size()) {
            const auto& h_ref = st->hints[r.hint_idx];
            if (h_ref.has_deblend_maps && h_ref.d_mask && h_ref.d_s_map && h_ref.d_cy_map) {
                cudaMemcpy2DAsync(st->d_deglow_y, w, cur.d_y, cur.y_stride, w, h, cudaMemcpyDeviceToDevice, stream);
                dim3 dgrid((h_ref.w + 15) / 16, (h_ref.h + 15) / 16);
                apply_deglow_halo_kernel<<<dgrid, blk, 0, stream>>>(
                    cur.d_y, cur.y_stride,
                    st->d_deglow_y, w,
                    req->output.d_y, req->output.y_stride,
                    h_ref.d_mask, h_ref.d_s_map, h_ref.d_cy_map,
                    h_ref.x, h_ref.y, h_ref.w, h_ref.h, w, h,
                    r.gate, st->strength, st->d_mod_count
                );
                src_y_ptr = st->d_deglow_y;
                src_y_stride = w;
                if (cur.d_uv && req->output.d_uv && st->d_deglow_uv) {
                    cudaMemcpy2DAsync(st->d_deglow_uv, w, cur.d_uv, cur.uv_stride, w, h / 2, cudaMemcpyDeviceToDevice, stream);
                    dim3 dugrid(((h_ref.w / 2) + 15) / 16, ((h_ref.h / 2) + 15) / 16);
                    apply_deglow_halo_uv_kernel<<<dugrid, blk, 0, stream>>>(
                        cur.d_uv, cur.uv_stride,
                        st->d_deglow_uv, w,
                        req->output.d_uv, req->output.uv_stride,
                        h_ref.d_mask, h_ref.d_s_map,
                        h_ref.x, h_ref.y, h_ref.w, h_ref.h, w, h,
                        r.gate, st->strength
                    );
                    src_uv_ptr = st->d_deglow_uv;
                    src_uv_stride = w;
                }
            }
        }

        // 4. Signal 1: Bidirectional Multi-Frame Motion-Compensated Temporal Propagation (-24f..+24f)
        int uw = w >> 1;
        int uh = h >> 1;
        int ux0 = r.x0 >> 1, uy0 = r.y0 >> 1;
        int ux1 = std::min(uw, (r.x1 + 1) >> 1);
        int uy1 = std::min(uh, (r.y1 + 1) >> 1);

        // Zero temporal accumulators for this ROI
        for (int row = r.y0; row < r.y1; ++row) {
            cudaMemsetAsync(st->d_temp_y + (size_t)row * w + r.x0, 0, (size_t)rw * sizeof(float), stream);
            cudaMemsetAsync(st->d_temp_w + (size_t)row * w + r.x0, 0, (size_t)rw * sizeof(float), stream);
        }
        int urw = ux1 - ux0;
        for (int urow = uy0; urow < uy1; ++urow) {
            cudaMemsetAsync(st->d_temp_u    + (size_t)urow * uw + ux0, 0, (size_t)urw * sizeof(float), stream);
            cudaMemsetAsync(st->d_temp_v    + (size_t)urow * uw + ux0, 0, (size_t)urw * sizeof(float), stream);
            cudaMemsetAsync(st->d_temp_w_uv + (size_t)urow * uw + ux0, 0, (size_t)urw * sizeof(float), stream);
        }

        if (st->temporal_weight > 0.05f && req->window_len > 1) {
            int tiles_x = std::max(1, (rw + kTileSize - 1) / kTileSize);
            int tiles_y = std::max(1, (rh + kTileSize - 1) / kTileSize);
            if (tiles_x * tiles_y <= 4096) {
                dim3 tgrid(tiles_x, tiles_y);
                for (int oi = 0; oi < 8; ++oi) {
                    int nb_idx = c_idx + offsets[oi];
                    if (nb_idx < 0 || nb_idx >= req->window_len || nb_idx == c_idx) continue;
                    const VcGpuFrameView& nb = req->window[nb_idx];
                    if (!nb.d_y) continue;

                    estimate_tile_mv_kernel<<<tgrid, 128, 0, stream>>>(
                        cur.d_y, cur.y_stride,
                        nb.d_y, nb.y_stride,
                        st->d_active_mask,
                        r.x0, r.y0, r.x1, r.y1,
                        tiles_x, tiles_y, w, h,
                        st->d_mv_x, st->d_mv_y, st->d_mv_sad, st->d_mv_dc
                    );

                    float time_decay = 1.0f / (1.0f + 0.035f * (float)std::abs(offsets[oi]));
                    gather_temporal_clean_kernel<<<rgrid, blk, 0, stream>>>(
                        nb.d_y, nb.y_stride, nb.d_uv, nb.uv_stride,
                        st->d_active_mask,
                        st->d_mv_x, st->d_mv_y, st->d_mv_sad, st->d_mv_dc,
                        r.x0, r.y0, r.x1, r.y1,
                        tiles_x, tiles_y, w, h,
                        time_decay,
                        st->d_temp_y, st->d_temp_w,
                        st->d_temp_u, st->d_temp_v, st->d_temp_w_uv
                    );
                }
            }
        }

        // 5. Signal 2: Edge-Directed Structure-Tensor Anisotropic Spatial Reconstruction
        // Initialize with a +4px halo around the ROI so 3x3 & 5x5 stencils NEVER read uninitialized border pixels!
        int hx0 = std::max(0, r.x0 - 4), hy0 = std::max(0, r.y0 - 4);
        int hx1 = std::min(w, r.x1 + 4), hy1 = std::min(h, r.y1 + 4);
        dim3 hgrid(((hx1 - hx0) + 15) / 16, ((hy1 - hy0) + 15) / 16);
        init_spatial_roi_y_kernel<<<hgrid, blk, 0, stream>>>(
            src_y_ptr, src_y_stride, st->d_active_mask,
            st->d_temp_y, st->d_temp_w,
            hx0, hy0, hx1, hy1, w, h,
            st->d_work_y0, st->d_work_y1
        );

        if (st->spatial_inpaint > 0.05f) {
            // 32 harmonic relaxation iterations for smooth boundary anchoring
            for (int it = 0; it < 32; ++it) {
                float* s_ptr = (it % 2 == 0) ? st->d_work_y0 : st->d_work_y1;
                float* d_ptr = (it % 2 == 0) ? st->d_work_y1 : st->d_work_y0;
                harmonic_step_y_kernel<<<rgrid, blk, 0, stream>>>(
                    s_ptr, d_ptr, st->d_active_mask, r.x0, r.y0, r.x1, r.y1, w, h
                );
            }

            // Structure tensor orientation field
            structure_tensor_roi_kernel<<<rgrid, blk, 0, stream>>>(
                st->d_work_y0, st->d_tx, st->d_ty, st->d_coh,
                r.x0, r.y0, r.x1, r.y1, w, h
            );

            // 28 anisotropic edge-directed iterations along isophotes -> smooth X-Y boundary-anchored illumination guide
            for (int it = 0; it < 28; ++it) {
                float* s_ptr = (it % 2 == 0) ? st->d_work_y0 : st->d_work_y1;
                float* d_ptr = (it % 2 == 0) ? st->d_work_y1 : st->d_work_y0;
                anisotropic_step_y_kernel<<<rgrid, blk, 0, stream>>>(
                    s_ptr, d_ptr, st->d_active_mask,
                    st->d_tx, st->d_ty, st->d_coh,
                    r.x0, r.y0, r.x1, r.y1, w, h
                );
            }
        }

        // 5b. Pre-solve Chroma UV Harmonic Guide BEFORE Clone-Stamp so Clone-Stamp matches BOTH Luma AND Chroma!
        bool has_uv_guide = false;
        if (src_uv_ptr && req->output.d_uv && urw >= 4 && (uy1 - uy0) >= 4) {
            int uhx0 = std::max(0, ux0 - 2), uhy0 = std::max(0, uy0 - 2);
            int uhx1 = std::min(uw, ux1 + 2), uhy1 = std::min(uh, uy1 + 2);
            dim3 uhgrid(((uhx1 - uhx0) + 15) / 16, ((uhy1 - uhy0) + 15) / 16);
            dim3 ugrid((urw + 15) / 16, ((uy1 - uy0) + 15) / 16);
            init_spatial_roi_uv_kernel<<<uhgrid, blk, 0, stream>>>(
                src_uv_ptr, src_uv_stride, st->d_active_mask,
                st->d_temp_u, st->d_temp_v, st->d_temp_w_uv,
                uhx0, uhy0, uhx1, uhy1, uw, uh, w, h,
                st->d_work_u0, st->d_work_u1, st->d_work_v0, st->d_work_v1
            );
            for (int it = 0; it < 24; ++it) {
                float* su = (it % 2 == 0) ? st->d_work_u0 : st->d_work_u1;
                float* du = (it % 2 == 0) ? st->d_work_u1 : st->d_work_u0;
                float* sv = (it % 2 == 0) ? st->d_work_v0 : st->d_work_v1;
                float* dv = (it % 2 == 0) ? st->d_work_v1 : st->d_work_v0;
                harmonic_step_uv_kernel<<<ugrid, blk, 0, stream>>>(
                    su, sv, du, dv, st->d_active_mask,
                    ux0, uy0, ux1, uy1, uw, uh, w
                );
            }
            has_uv_guide = true;
        }

        // 5c. Signal 3 (v3.2.0): Chroma-Guided Coherent 8x8 Clone-Stamp + Poisson X-Y Texture Blend
        //     Only runs for opaque/non-deblendable BUGs so translucent deblendable BUGs stay 100% bit-exact to v2.0.0!
        int c_tx = std::max(1, (rw + kCloneTile - 1) / kCloneTile);
        int c_ty = std::max(1, (rh + kCloneTile - 1) / kCloneTile);
        bool ran_clone_stamp = false;
        if (!will_use_inv_alpha && st->clone_stamp > 0.05f && (c_tx * c_ty) <= 32768) {
            dim3 cgrid((c_tx + 15) / 16, (c_ty + 15) / 16);
            clone_stamp_search_kernel<<<cgrid, blk, 0, stream>>>(
                src_y_ptr, src_y_stride,
                has_uv_guide ? src_uv_ptr : nullptr, src_uv_stride,
                st->d_work_y0,
                has_uv_guide ? st->d_work_u0 : nullptr,
                has_uv_guide ? st->d_work_v0 : nullptr,
                st->d_active_mask,
                st->d_hint_mask,
                st->d_temp_w,
                r.x0, r.y0, r.x1, r.y1, c_tx, c_ty, w, h,
                st->d_clone_dx, st->d_clone_dy
            );
            // 2 passes of 3x3 median smoothing for rock-solid coherent regions (zero confetti!)
            clone_stamp_median_smooth_kernel<<<cgrid, blk, 0, stream>>>(
                st->d_clone_dx, st->d_clone_dy,
                st->d_clone_dx_s, st->d_clone_dy_s,
                c_tx, c_ty
            );
            clone_stamp_median_smooth_kernel<<<cgrid, blk, 0, stream>>>(
                st->d_clone_dx_s, st->d_clone_dy_s,
                st->d_clone_dx, st->d_clone_dy,
                c_tx, c_ty
            );
            clone_stamp_xy_blend_y_kernel<<<rgrid, blk, 0, stream>>>(
                src_y_ptr, src_y_stride, st->d_active_mask, st->d_temp_w,
                st->d_clone_dx, st->d_clone_dy,
                st->d_work_y0,
                r.x0, r.y0, r.x1, r.y1, c_tx, c_ty, w, h,
                st->clone_stamp
            );
            ran_clone_stamp = true;
        }

        // 6. Final Unified Y Write:
        //    - Semi-transparent BUGs (`will_use_inv_alpha`): True Per-Pixel Inverse-Alpha De-blending!
        //    - Opaque BUGs: Temporal Motion Propagation + Edge-Directed Anisotropic + Clone-Stamp X-Y Blend!
        bool used_inv_alpha = false;
        if (will_use_inv_alpha) {
            const auto& h_ref = st->hints[r.hint_idx];
            if (h_ref.has_deblend_maps && h_ref.d_s_map && h_ref.d_cy_map) {
                cudaMemsetAsync(st->d_corr_acc, 0, 2 * sizeof(float), stream);
                dim3 hgrid((h_ref.w + 15) / 16, (h_ref.h + 15) / 16);
                fit_deblend_beta_kernel<<<hgrid, blk, 0, stream>>>(
                    cur.d_y, cur.y_stride,
                    st->d_work_y0,
                    h_ref.d_s_map, h_ref.d_cy_map,
                    h_ref.x, h_ref.y, h_ref.w, h_ref.h, w, h,
                    st->d_corr_acc
                );
                float h_ab[2] = {0.0f, 0.0f};
                cudaMemcpyAsync(h_ab, st->d_corr_acc, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                float beta = (h_ab[1] > 10.0f) ? std::max(0.70f, std::min(1.15f, h_ab[0] / h_ab[1])) : 1.0f;

                apply_inverse_alpha_y_kernel<<<hgrid, blk, 0, stream>>>(
                    cur.d_y, cur.y_stride,
                    req->output.d_y, req->output.y_stride,
                    st->d_active_mask,
                    st->d_work_y0,
                    st->d_temp_y, st->d_temp_w,
                    h_ref.d_s_map, h_ref.d_cy_map,
                    h_ref.x, h_ref.y, h_ref.w, h_ref.h, w, h,
                    beta,
                    st->strength,
                    st->temporal_weight,
                    st->deblend_detail,
                    st->d_mod_count
                );
                used_inv_alpha = true;
            }
        }
        if (!used_inv_alpha) {
            fuse_and_write_y_kernel<<<rgrid, blk, 0, stream>>>(
                src_y_ptr, src_y_stride,
                req->output.d_y, req->output.y_stride,
                st->d_active_mask,
                st->d_work_y0,
                st->d_temp_y, st->d_temp_w,
                st->d_hint_gx, st->d_hint_gy,
                st->d_ema_gx, st->d_ema_gy,
                r.x0, r.y0, r.x1, r.y1, w, h,
                (int)cur.frame_index,
                r.est_alpha,
                st->strength,
                st->temporal_weight,
                st->deblend_detail,
                st->d_mod_count
            );
        }

        // 7. Chroma UV Clone-Stamp Blend + Temporal Fusion + Write (harmonic guide already solved in 5b!)
        if (has_uv_guide) {
            dim3 ugrid((urw + 15) / 16, ((uy1 - uy0) + 15) / 16);
            if (ran_clone_stamp) {
                clone_stamp_xy_blend_uv_kernel<<<ugrid, blk, 0, stream>>>(
                    src_uv_ptr, src_uv_stride, st->d_active_mask, st->d_temp_w_uv,
                    st->d_clone_dx, st->d_clone_dy,
                    st->d_work_u0, st->d_work_v0,
                    r.x0, r.y0, ux0, uy0, ux1, uy1, c_tx, c_ty, uw, uh, w, h,
                    st->clone_stamp
                );
            }
            fuse_and_write_uv_kernel<<<ugrid, blk, 0, stream>>>(
                src_uv_ptr, src_uv_stride,
                req->output.d_uv, req->output.uv_stride,
                st->d_active_mask,
                st->d_work_u0, st->d_work_v0,
                st->d_temp_u, st->d_temp_v, st->d_temp_w_uv,
                ux0, uy0, ux1, uy1, uw, uh, w,
                st->strength, st->temporal_weight
            );
        }

        // 7a (v4.2.0): GPU Per-Column Vertical Y/U/V Seam Alignment (for opaque BUGs & wide banners!)
        //     Eliminates horizontal dark/bright/color banding across top & bottom borders in <0.05ms in VRAM.
        auto run_gpu_seam_align = [&]() {
            if (will_use_inv_alpha || st->seam_align <= 0.05f) return;
            int col_blocks = (rw + 127) / 128;
            columnwise_seam_align_y_kernel<<<col_blocks, 128, 0, stream>>>(
                req->output.d_y, req->output.y_stride,
                st->d_active_mask,
                r.x0, r.y0, r.x1, r.y1, w, h,
                st->seam_align
            );
            if (req->output.d_uv && urw >= 4) {
                int ucol_blocks = (urw + 127) / 128;
                columnwise_seam_align_uv_kernel<<<ucol_blocks, 128, 0, stream>>>(
                    req->output.d_uv, req->output.uv_stride,
                    st->d_active_mask,
                    ux0, uy0, ux1, uy1, uw, uh, w, h,
                    st->seam_align
                );
            }
        };
        auto measure_gpu_seam = [&](float& out_abs, float& out_signed) {
            cudaMemsetAsync(st->d_corr_acc, 0, 3 * sizeof(float), stream);
            int mblocks = ((rw / 2) + 127) / 128;
            measure_boundary_seam_kernel<<<std::max(1, mblocks), 128, 0, stream>>>(
                req->output.d_y, req->output.y_stride,
                st->d_active_mask,
                r.x0, r.y0, r.x1, r.y1, w, h,
                st->d_corr_acc
            );
            float h_sm[3] = {0, 0, 0};
            cudaMemcpyAsync(h_sm, st->d_corr_acc, 3 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            if (h_sm[2] >= 4.0f) {
                out_abs = h_sm[0] / h_sm[2];
                out_signed = h_sm[1] / h_sm[2];
            } else {
                out_abs = 0.0f;
                out_signed = 0.0f;
            }
        };

        run_gpu_seam_align();
        float base_seam_abs = 0.0f, base_seam_signed = 0.0f;
        if (!will_use_inv_alpha) {
            measure_gpu_seam(base_seam_abs, base_seam_signed);
            st->last_seam_err = base_seam_abs;
        }

        // 7b (v4.0.0 -> v4.2.0): Seam-Gated Keyframe-Sparse Local-Crop AI Touch-Up + GPU Motion-Tracked Propagation
        //     Only escalates to Host AI when cheaper GPU stages leave a visible seam or large opaque gap!
        int roi_slot = (r.hint_idx >= 0 && r.hint_idx < kMaxRois) ? r.hint_idx : 0;
        bool need_ai_escalation = (base_seam_abs >= 4.5f || std::fabs(base_seam_signed) >= 2.5f || (rw * rh) >= 40000);
        if (!will_use_inv_alpha && st->ai_touchup > 0.5f && need_ai_escalation &&
            req->host_services && req->host_services->ai_inpaint) {
            auto& kf = st->ai_kfs[roi_slot];
            bool reused_kf = false;
            int best_mdx = 0, best_mdy = 0;

            if (kf.valid && kf.d_kf_y && kf.d_kf_ref_y && (st->frames_seen - kf.kf_frame) < 90) {
                float best_sad = 1e9f;
                dim3 tgrid(((kf.crop_w / 2) + 15) / 16, ((kf.crop_h / 2) + 15) / 16);
                const int shifts[9][2] = {{0, 0}, {-2, 0}, {2, 0}, {0, -2}, {0, 2}, {-4, 0}, {4, 0}, {0, -4}, {0, 4}};
                for (int si = 0; si < 9; ++si) {
                    cudaMemsetAsync(st->d_corr_acc, 0, 2 * sizeof(float), stream);
                    ai_kf_track_sad_kernel<<<tgrid, blk, 0, stream>>>(
                        cur.d_y, cur.y_stride, kf.d_kf_ref_y,
                        st->d_active_mask, st->d_hint_mask,
                        kf.crop_x0, kf.crop_y0, kf.crop_w, kf.crop_h, w, h,
                        shifts[si][0], shifts[si][1], st->d_corr_acc
                    );
                    float h_tr[2] = {0, 0};
                    cudaMemcpyAsync(h_tr, st->d_corr_acc, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    float msad = (h_tr[1] > 100.0f) ? (h_tr[0] / h_tr[1]) : 999.0f;
                    if (msad < best_sad) {
                        best_sad = msad;
                        best_mdx = shifts[si][0];
                        best_mdy = shifts[si][1];
                    }
                    if (best_sad < 3.5f) break;
                }
                // Strict motion/appearance drift gate: only reuse cached AI keyframe when background
                // is genuinely stable (sad < 7.0 and shift <= 4px); otherwise trigger a fresh AI keyframe!
                if (best_sad < 7.0f && std::abs(best_mdx) <= 4 && std::abs(best_mdy) <= 4) {
                    reused_kf = true;
                    st->ai_kf_reuses++;
                }
            }

            if (!reused_kf && st->ai_calls_used < st->max_ai_keyframes) {
                // Wide local context crop (ROI + 220px padding on each side, even-aligned) from the
                // ALREADY v3.4-cleaned output so ZERO original multi-color BUG is exposed as context!
                int cx0 = std::max(0, (r.x0 - 220) & ~1);
                int cy0 = std::max(0, (r.y0 - 220) & ~1);
                int cx1 = std::min(w & ~1, ((r.x1 + 220) + 1) & ~1);
                int cy1 = std::min(h & ~1, ((r.y1 + 220) + 1) & ~1);
                int cw = cx1 - cx0;
                int ch = cy1 - cy0;
                if (cw >= 64 && ch >= 64) {
                    std::vector<uint8_t> h_y((size_t)cw * ch);
                    std::vector<uint8_t> h_uv((size_t)cw * (ch / 2));
                    std::vector<float>   h_am((size_t)cw * ch);
                    std::vector<uint8_t> h_hm((size_t)cw * ch);

                    cudaMemcpy2DAsync(h_y.data(), cw, req->output.d_y + (size_t)cy0 * req->output.y_stride + cx0, req->output.y_stride, cw, ch, cudaMemcpyDeviceToHost, stream);
                    cudaMemcpy2DAsync(h_uv.data(), cw, req->output.d_uv + (size_t)(cy0 / 2) * req->output.uv_stride + cx0, req->output.uv_stride, cw, ch / 2, cudaMemcpyDeviceToHost, stream);
                    std::vector<uint8_t> h_ref_y((size_t)cw * ch);
                    cudaMemcpy2DAsync(h_ref_y.data(), cw, cur.d_y + (size_t)cy0 * cur.y_stride + cx0, cur.y_stride, cw, ch, cudaMemcpyDeviceToHost, stream);
                    cudaMemcpy2DAsync(h_am.data(), cw * sizeof(float), st->d_active_mask + (size_t)cy0 * w + cx0, w * sizeof(float), cw * sizeof(float), ch, cudaMemcpyDeviceToHost, stream);
                    cudaMemcpy2DAsync(h_hm.data(), cw, st->d_hint_mask + (size_t)cy0 * w + cx0, w, cw, ch, cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);

                    std::vector<uint8_t> h_bgr, h_mask((size_t)cw * ch, 0), h_out_bgr((size_t)cw * ch * 3, 0);
                    nv12_crop_to_bgr24(h_y, h_uv, cw, ch, h_bgr);
                    for (size_t pi = 0; pi < (size_t)cw * ch; ++pi) {
                        if (h_am[pi] > 0.10f || h_hm[pi] >= 48) h_mask[pi] = 255;
                    }

                    VcAiInpaintRequest ai_req{};
                    ai_req.crop_bgr24 = h_bgr.data();
                    ai_req.mask_u8 = h_mask.data();
                    ai_req.crop_w = cw;
                    ai_req.crop_h = ch;
                    ai_req.frame_x0 = cx0;
                    ai_req.frame_y0 = cy0;
                    ai_req.frame_index = cur.frame_index;
                    ai_req.pts_sec = cur.pts_sec;
                    ai_req.residual_score = 1.0f;
                    ai_req.prompt_hint = "A clean, seamless continuation of the exact surrounding background surface, matching its soft out-of-focus depth of field, muted color, smooth lighting gradient, and subtle film grain, with no sharp new textures, no text, no logos, and no objects.";
                    ai_req.negative_hint = "sharp texture, high contrast, plywood, text, letters, logo, watermark, crown, stocking, gift box, glow, halo, seam, cutout";
                    ai_req.max_attempts = 2;

                    VcAiInpaintResponse ai_resp{};
                    ai_resp.out_bgr24 = h_out_bgr.data();

                    req->host_services->ai_inpaint(req->host_services->user_data, &ai_req, &ai_resp);
                    st->ai_calls_used++;

                    if (ai_resp.accepted == 1) {
                        std::vector<uint8_t> kf_y, kf_uv;
                        bgr24_to_nv12_crop(h_out_bgr, cw, ch, kf_y, kf_uv);
                        if (kf.crop_w != cw || kf.crop_h != ch || !kf.d_kf_y) {
                            if (kf.d_kf_y) cudaFree(kf.d_kf_y);
                            if (kf.d_kf_uv) cudaFree(kf.d_kf_uv);
                            if (kf.d_kf_ref_y) cudaFree(kf.d_kf_ref_y);
                            cudaMalloc(&kf.d_kf_y, (size_t)cw * ch);
                            cudaMalloc(&kf.d_kf_uv, (size_t)cw * (ch / 2));
                            cudaMalloc(&kf.d_kf_ref_y, (size_t)cw * ch);
                        }
                        cudaMemcpyAsync(kf.d_kf_y, kf_y.data(), (size_t)cw * ch, cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(kf.d_kf_uv, kf_uv.data(), (size_t)cw * (ch / 2), cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(kf.d_kf_ref_y, h_ref_y.data(), (size_t)cw * ch, cudaMemcpyHostToDevice, stream);
                        kf.crop_x0 = cx0; kf.crop_y0 = cy0; kf.crop_w = cw; kf.crop_h = ch;
                        kf.kf_frame = st->frames_seen;
                        kf.quality = ai_resp.quality_score;
                        kf.valid = true;
                        st->last_ai_quality = ai_resp.quality_score;
                        reused_kf = true;
                        best_mdx = 0; best_mdy = 0;
                    }
                }
            }

            if (reused_kf && kf.valid && kf.d_kf_y && kf.d_kf_uv) {
                dim3 kgrid((kf.crop_w + 15) / 16, (kf.crop_h + 15) / 16);
                dim3 kugrid(((kf.crop_w / 2) + 15) / 16, ((kf.crop_h / 2) + 15) / 16);
                ai_kf_blend_y_kernel<<<kgrid, blk, 0, stream>>>(
                    kf.d_kf_y, st->d_active_mask, st->d_hint_mask,
                    req->output.d_y, req->output.y_stride,
                    kf.crop_x0, kf.crop_y0, kf.crop_w, kf.crop_h, w, h,
                    best_mdx, best_mdy, st->ai_touchup, st->d_mod_count
                );
                if (req->output.d_uv) {
                    ai_kf_blend_uv_kernel<<<kugrid, blk, 0, stream>>>(
                        kf.d_kf_uv, st->d_active_mask, st->d_hint_mask,
                        req->output.d_uv, req->output.uv_stride,
                        kf.crop_x0, kf.crop_y0, kf.crop_w, kf.crop_h, w, h,
                        best_mdx, best_mdy, st->ai_touchup
                    );
                }
                // Re-run GPU per-column seam alignment after AI patch blend so AI patch matches frame lighting!
                run_gpu_seam_align();
                float post_ai_abs = 0.0f, post_ai_signed = 0.0f;
                measure_gpu_seam(post_ai_abs, post_ai_signed);
                st->last_seam_err = post_ai_abs;
                // If a reused cached AI keyframe shows a consistent top/bottom seam mismatch, invalidate it
                // so the next frame triggers a fresh AI keyframe!
                if (reused_kf && kf.kf_frame < st->frames_seen - 1 &&
                    (post_ai_abs > 9.0f || std::fabs(post_ai_signed) > 5.5f)) {
                    kf.valid = false;
                }
            }
        }

        // 8. Post-Removal Diff-Heatmap Self-Check & Pre-Modified Pixel Restoration (GPU Immune System!)
        if (st->self_check > 0.5f) {
            // 8a. Prune isolated diffuse speckles back to exact original pixels
            prune_diffuse_speckles_kernel<<<rgrid, blk, 0, stream>>>(
                cur.d_y, cur.y_stride,
                req->output.d_y, req->output.y_stride,
                cur.d_uv, cur.uv_stride,
                req->output.d_uv, req->output.uv_stride,
                r.x0, r.y0, r.x1, r.y1, w, h
            );

            // 8b. Measure BUG-signature metrics on the post-removal diff heatmap (Orig - Out)
            cudaMemsetAsync(st->d_corr_acc, 0, 6 * sizeof(float), stream);
            verify_heatmap_roi_kernel<<<rgrid, blk, 0, stream>>>(
                cur.d_y, cur.y_stride,
                req->output.d_y, req->output.y_stride,
                r.x0, r.y0, r.x1, r.y1, w, h,
                st->d_corr_acc
            );
            float h_vs[6] = {0, 0, 0, 0, 0, 0};
            cudaMemcpyAsync(h_vs, st->d_corr_acc, 6 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            float chg = h_vs[0];
            if (chg >= 24.0f) {
                float polarity = std::max(h_vs[1], h_vs[2]) / chg; // consistent bright/dark BUG vs random 50/50 scene
                float diffuse_ratio = h_vs[3] / chg;               // isolated scatter vs compact graphic strokes
                float fill_ratio = chg / std::max(1.0f, (float)(rw * rh));
                float orig_g = h_vs[4];
                float out_g  = h_vs[5];
                bool is_unhinted = (r.hint_idx < 0);
                // Multi-color opaque logos (e.g. green wreath + white circle + red bow) naturally have mixed +/- polarity,
                // so only enforce strict polarity & fill checks on unhinted auto_discover ROIs!
                bool bad_removal = is_unhinted
                    ? ((polarity < 0.62f) || (diffuse_ratio > 0.30f) || (fill_ratio > 0.72f) || (orig_g > 100.0f && out_g > orig_g * 1.10f))
                    : ((diffuse_ratio > 0.40f) || (orig_g > 100.0f && out_g > orig_g * 1.25f));
                if (bad_removal) {
                    // Restore every pixel in this ROI back to exact pre-modified original pixels + damp EMA feedback!
                    restore_roi_pixels_kernel<<<rgrid, blk, 0, stream>>>(
                        cur.d_y, cur.y_stride,
                        req->output.d_y, req->output.y_stride,
                        cur.d_uv, cur.uv_stride,
                        req->output.d_uv, req->output.uv_stride,
                        st->d_ema_gx, st->d_ema_gy,
                        r.x0, r.y0, r.x1, r.y1, w, h
                    );
                    reverted_rois++;
                }
            }
        }
    }

    unsigned long long mod_px = 0;
    cudaMemcpyAsync(&mod_px, st->d_mod_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (out_telemetry) {
        out_telemetry->pixels_modified = (uint64_t)mod_px;
        out_telemetry->primary_metric = (float)active_hints;
        std::snprintf(
            out_telemetry->notes, sizeof(out_telemetry->notes),
            "BugRemoval[rois=%zu active_hints=%d/%zu restored=%d seam=%.1f ai_kf=%d/%d reused=%d q=%.2f win=%df]",
            rois.size(), active_hints, st->hints.size(), reverted_rois,
            st->last_seam_err,
            st->ai_calls_used, st->max_ai_keyframes, st->ai_kf_reuses, st->last_ai_quality, req->window_len
        );
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<BugRemovalState*>(instance);
    if (!st) return;
    cudaSetDevice(st->device_id);
    free_state_buffers(st);
    delete st;
}

} // extern "C"
