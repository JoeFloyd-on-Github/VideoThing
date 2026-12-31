#include "vidclean/plugin_abi.h"
#include "vidclean/logo_match.cuh"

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

using vidclean::logo::sobel3x3;

static constexpr int kMaxHints = 16;
static constexpr int kTileSize = 32;
static constexpr int kCloneTile = 8;

struct GpuHintMeta {
    const uint8_t* d_mask;
    const float*   d_gx;
    const float*   d_gy;
    int x;
    int y;
    int w;
    int h;
};

struct BugHint {
    int x = 0, y = 0, w = 0, h = 0;
    float est_alpha = 0.65f;
    int deblendable = 0;
    std::string role;
    std::string template_kind;
    std::string mask_vram_key, gx_vram_key, gy_vram_key, s_vram_key, cy_vram_key;
    std::string mask_path, gx_path, gy_path, s_path, cy_path;

    bool is_banner = false;
    bool mask_loaded = false;
    bool has_grad_prior = false;
    bool has_deblend_maps = false;
    int  last_strong_frame = -10000;

    // Zero-copy VRAM blob pointers (owned by Host VramBlobPool when owns_* == false)
    const uint8_t* d_mask   = nullptr;
    const float*   d_gx     = nullptr;
    const float*   d_gy     = nullptr;
    const float*   d_s_map  = nullptr;
    const float*   d_cy_map = nullptr;
    bool owns_mask = false;
    bool owns_grad = false;
    bool owns_deblend = false;
};

struct ActiveRoi {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    float est_alpha = 0.65f;
    float gate = 1.0f;
    int hint_idx = -1;
};

struct BugRemovalV5State {
    int device_id = 0;
    int width = 0;
    int height = 0;
    int frames_seen = 0;
    bool hints_bound = false;
    int vram_zero_copy_count = 0;

    // Composable technique parameters (strictly corner/perimeter static & swapped BUGs;
    // experimental lower-third/1/3-screen banners live in standalone `banner_removal@0.1.0`)
    float strength        = 1.0f; // 0.0..1.5
    float temporal_weight = 1.0f; // 0.0..2.0
    float spatial_inpaint = 1.0f; // 0.0..1.0
    float deblend_detail  = 1.0f; // 0.0..1.5
    float clone_stamp     = 1.0f; // 0.0..1.5
    float seam_align      = 1.0f; // 0.0..1.0
    float self_check      = 1.0f; // 0.0..1.0 (async speckle pruning)

    std::vector<BugHint> hints;
    std::vector<int>     corner_hint_indices;
    int                  max_hint_w = 0;
    int                  max_hint_h = 0;

    // Device hint table for SINGLE batched correlation launch across ALL hints
    GpuHintMeta* d_hint_metas = nullptr;
    float*       d_batch_corr = nullptr; // kMaxHints * 4 floats
    float*       h_batch_corr = nullptr; // Pinned host memory (fast async D2H!)
    float*       d_beta_acc   = nullptr; // 2 floats (read purely on device, ZERO host sync!)

    // Per-frame ROI scratch (only touched inside active ROI — zero full-frame memsets!)
    uint8_t* d_hint_mask   = nullptr;
    float*   d_hint_gx     = nullptr;
    float*   d_hint_gy     = nullptr;
    uint8_t* d_deglow_y    = nullptr;
    uint8_t* d_deglow_uv   = nullptr;
    float*   d_active_mask = nullptr;

    float*   d_work_y0     = nullptr;
    float*   d_work_y1     = nullptr;
    float*   d_work_u0     = nullptr;
    float*   d_work_v0     = nullptr;
    float*   d_tx          = nullptr;
    float*   d_ty          = nullptr;
    float*   d_coh         = nullptr;

    float*   d_temp_y      = nullptr;
    float*   d_temp_u      = nullptr;
    float*   d_temp_v      = nullptr;
    float*   d_temp_w      = nullptr;
    float*   d_temp_w_uv   = nullptr;

    float*   d_mv_x        = nullptr;
    float*   d_mv_y        = nullptr;
    float*   d_mv_sad      = nullptr;
    float*   d_mv_dc       = nullptr;

    int16_t* d_clone_dx    = nullptr;
    int16_t* d_clone_dy    = nullptr;
    int16_t* d_clone_dx_s  = nullptr;
    int16_t* d_clone_dy_s  = nullptr;

    unsigned long long* d_mod_count = nullptr;
    unsigned long long* h_mod_count = nullptr; // Pinned host memory
};

// ----------------------------------------------------------------------------
// Lightweight JSON helpers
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
        if (*p == '\\' && (p + 1) < obj_end) p++;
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
        h.est_alpha   = parse_json_float_range(obj_s, obj_e, "alpha", 0.65f);
        h.deblendable = parse_json_int_range(obj_s, obj_e, "deblendable", 0);
        h.role          = parse_json_string(obj_s, obj_e, "role");
        h.template_kind = parse_json_string(obj_s, obj_e, "template_kind");
        h.mask_vram_key = parse_json_string(obj_s, obj_e, "mask_vram_key");
        h.gx_vram_key   = parse_json_string(obj_s, obj_e, "gx_vram_key");
        h.gy_vram_key   = parse_json_string(obj_s, obj_e, "gy_vram_key");
        h.s_vram_key    = parse_json_string(obj_s, obj_e, "s_vram_key");
        h.cy_vram_key   = parse_json_string(obj_s, obj_e, "cy_vram_key");
        h.mask_path     = parse_json_string(obj_s, obj_e, "mask_path");
        h.gx_path       = parse_json_string(obj_s, obj_e, "gx_path");
        h.gy_path       = parse_json_string(obj_s, obj_e, "gy_path");
        h.s_path        = parse_json_string(obj_s, obj_e, "s_path");
        h.cy_path       = parse_json_string(obj_s, obj_e, "cy_path");
        if (h.w >= 12 && h.h >= 8) {
            out.push_back(std::move(h));
        }
        p = obj_e + 1;
    }
}

// ----------------------------------------------------------------------------
// High-Speed CUDA Kernels (Zero mid-loop stalls, Red-Black SOR, On-Device Beta)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(hi, fmaxf(lo, v));
}

__device__ __forceinline__ float sample_y_bilinear(
    const uint8_t* __restrict__ y_plane, int stride, int w, int h, float fx, float fy
) {
    fx = clampf(fx, 0.0f, (float)(w - 1));
    fy = clampf(fy, 0.0f, (float)(h - 1));
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    int x1 = min(w - 1, x0 + 1), y1 = min(h - 1, y0 + 1);
    float wx = fx - (float)x0, wy = fy - (float)y0;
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
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    int x1 = min(w - 1, x0 + 1), y1 = min(h - 1, y0 + 1);
    float wx = fx - (float)x0, wy = fy - (float)y0;
    float v00 = buf[y0 * w + x0], v10 = buf[y0 * w + x1];
    float v01 = buf[y1 * w + x0], v11 = buf[y1 * w + x1];
    return (v00 + wx * (v10 - v00)) * (1.0f - wy) + (v01 + wx * (v11 - v01)) * wy;
}

// Kernel 1: SINGLE Batched Presence Correlation across ALL corner hints simultaneously!
// Uses block-level shared-memory reduction -> 256x fewer global atomics, < 0.04ms total!
__global__ void batch_hint_presence_corr_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const GpuHintMeta* __restrict__ metas,
    int num_hints,
    int w, int h,
    float* __restrict__ out_acc // num_hints * 4: [dot, cur_sq, ref_sq, cnt]
) {
    int hi = blockIdx.z;
    if (hi >= num_hints) return;

    const GpuHintMeta m = metas[hi];
    int rx = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;

    float l_dot = 0.0f, l_csq = 0.0f, l_rsq = 0.0f, l_cnt = 0.0f;
    if (rx < m.w && ry < m.h && m.d_mask && m.d_gx && m.d_gy) {
        int x = m.x + rx;
        int y = m.y + ry;
        if (x >= 1 && y >= 1 && x < w - 1 && y < h - 1) {
            int ridx = ry * m.w + rx;
            if (m.d_mask[ridx] >= 180) {
                float rgx = m.d_gx[ridx];
                float rgy = m.d_gy[ridx];
                float rsq = rgx * rgx + rgy * rgy;
                if (rsq >= 25.0f) {
                    float cgx = 0.0f, cgy = 0.0f;
                    sobel3x3(cur_y, cur_stride, w, h, x, y, cgx, cgy);
                    l_dot = cgx * rgx + cgy * rgy;
                    l_csq = cgx * cgx + cgy * cgy;
                    l_rsq = rsq;
                    l_cnt = 1.0f;
                }
            }
        }
    }

    int tid = threadIdx.y * blockDim.x + threadIdx.x; // 0..255
    __shared__ float s_dot[256], s_csq[256], s_rsq[256], s_cnt[256];
    s_dot[tid] = l_dot;
    s_csq[tid] = l_csq;
    s_rsq[tid] = l_rsq;
    s_cnt[tid] = l_cnt;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_dot[tid] += s_dot[tid + s];
            s_csq[tid] += s_csq[tid + s];
            s_rsq[tid] += s_rsq[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0 && s_cnt[0] > 0.0f) {
        float* dst = out_acc + hi * 4;
        atomicAdd(&dst[0], s_dot[0]);
        atomicAdd(&dst[1], s_csq[0]);
        atomicAdd(&dst[2], s_rsq[0]);
        atomicAdd(&dst[3], s_cnt[0]);
    }
}

// Kernel 2: Fast 2D ROI-only scratch zero + hint stamping (replaces ~900 per-row cudaMemsetAsync calls!)
__global__ void prepare_roi_and_stamp_kernel(
    const uint8_t* __restrict__ h_mask,
    const float* __restrict__ h_gx,
    const float* __restrict__ h_gy,
    int hx, int hy, int hw, int hh,
    uint8_t* __restrict__ dst_mask,
    float* __restrict__ dst_gx,
    float* __restrict__ dst_gy,
    float* __restrict__ active_mask,
    float* __restrict__ temp_y,
    float* __restrict__ temp_w,
    float* __restrict__ temp_u,
    float* __restrict__ temp_v,
    float* __restrict__ temp_w_uv,
    int x0, int y0, int x1, int y1,
    int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    int idx = y * w + x;
    int rx = x - hx;
    int ry = y - hy;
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
    active_mask[idx] = 0.0f;
    temp_y[idx] = 0.0f;
    temp_w[idx] = 0.0f;
    if (((x & 1) == 0) && ((y & 1) == 0)) {
        int uw = w >> 1;
        int uidx = (y >> 1) * uw + (x >> 1);
        temp_u[uidx] = 0.0f;
        temp_v[uidx] = 0.0f;
        temp_w_uv[uidx] = 0.0f;
    }
}

// Kernel 3: Compose feathered active_mask strictly inside ROI
__global__ void compose_active_mask_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ hint_mask,
    const float* __restrict__ hint_gx,
    const float* __restrict__ hint_gy,
    const float* __restrict__ h_s_map,
    const float* __restrict__ h_cy_map,
    int hx, int hy, int hw, int hh,
    int promote_heavy_glow,
    float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1,
    int w, int h,
    float hint_gate
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    float local_gate = hint_gate;
    if (hint_gate > 0.02f && hint_gate < 0.70f && hint_mask[y * w + x] >= 180) {
        float dot = 0.0f, cur_sq = 0.0f, ref_sq = 0.0f;
        for (int dy = -8; dy <= 8; dy += 2) {
            int ny = min(h - 2, max(1, y + dy));
            for (int dx = -8; dx <= 8; dx += 2) {
                int nx = min(w - 2, max(1, x + dx));
                int nidx = ny * w + nx;
                if (hint_mask[nidx] < 180) continue;
                float rgx = hint_gx[nidx], rgy = hint_gy[nidx];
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

    float sum = 0.0f, wsum = 0.0f, center_core = 0.0f;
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
                int rx = nx - hx, ry = ny - hy;
                if (rx >= 0 && rx < hw && ry >= 0 && ry < hh) {
                    int ridx = ry * hw + rx;
                    if (fabsf(h_cy_map[ridx]) > 28.0f || h_s_map[ridx] < 0.62f) hm = local_gate;
                }
            }
            float wt = (dx == 0 && dy == 0) ? 4.0f : ((dx == 0 || dy == 0) ? 2.0f : 1.0f);
            sum += wt * hm;
            wsum += wt;
            if (dx == 0 && dy == 0) center_core = hm;
        }
    }
    active_mask[y * w + x] = clampf(fmaxf(center_core, sum / wsum), 0.0f, 1.0f);
}

// Kernel 4: ROI-only Deglow Halo copy + apply (NEVER copies full 1080p frame!)
__global__ void deglow_halo_roi_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ deglow_y, int deglow_stride,
    uint8_t* __restrict__ out_y, int out_stride,
    const uint8_t* __restrict__ h_mask,
    const float* __restrict__ s_map,
    const float* __restrict__ cy_map,
    int hx, int hy, int hw, int hh,
    int cx0, int cy0, int cx1, int cy1,
    int w, int h,
    float gate, float strength,
    unsigned long long* __restrict__ mod_count
) {
    int x = cx0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = cy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cx1 || y >= cy1 || x < 0 || y < 0 || x >= w || y >= h) return;

    uint8_t orig_u8 = cur_y[y * cur_stride + x];
    int rx = x - hx, ry = y - hy;
    if (rx < 0 || rx >= hw || ry < 0 || ry >= hh) {
        deglow_y[y * deglow_stride + x] = orig_u8;
        return;
    }
    int ridx = ry * hw + rx;
    uint8_t hm = h_mask[ridx];
    if (hm < 48 || hm >= 180) {
        deglow_y[y * deglow_stride + x] = orig_u8;
        return;
    }

    float gw = 0.0f, wsum = 0.0f;
    for (int dy = -3; dy <= 3; ++dy) {
        int nry = min(hh - 1, max(0, ry + dy));
        for (int dx = -3; dx <= 3; ++dx) {
            int nrx = min(hw - 1, max(0, rx + dx));
            float v = (h_mask[nry * hw + nrx] >= 48) ? 1.0f : 0.0f;
            float wt = (dx == 0 && dy == 0) ? 4.0f : 1.0f;
            gw += wt * v;
            wsum += wt;
        }
    }
    float eff = clampf((gw / wsum) * gate * strength, 0.0f, 1.0f);
    if (eff < 0.02f) {
        deglow_y[y * deglow_stride + x] = orig_u8;
        return;
    }

    float s  = clampf(s_map[ridx], 0.35f, 1.0f);
    float cy = cy_map[ridx];
    float orig = (float)orig_u8;
    float b_val = clampf((orig - cy * gate) / s, 16.0f, 235.0f);
    float blended = clampf(orig * (1.0f - eff) + b_val * eff, 16.0f, 235.0f);
    uint8_t u8 = (uint8_t)lrintf(blended);
    deglow_y[y * deglow_stride + x] = u8;
    out_y[y * out_stride + x] = u8;
    if (fabsf(blended - orig) >= 1.5f) atomicAdd(mod_count, 1ULL);
}

__global__ void deglow_halo_roi_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ deglow_uv, int deglow_uv_stride,
    uint8_t* __restrict__ out_uv, int out_uv_stride,
    const uint8_t* __restrict__ h_mask,
    const float* __restrict__ s_map,
    int hx, int hy, int hw, int hh,
    int ucx0, int ucy0, int ucx1, int ucy1,
    int uw, int uh,
    float gate, float strength
) {
    int ux = ucx0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = ucy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ucx1 || uy >= ucy1 || ux < 0 || uy < 0 || ux >= uw || uy >= uh) return;

    uint8_t ou8 = cur_uv[uy * cur_uv_stride + (ux << 1)];
    uint8_t ov8 = cur_uv[uy * cur_uv_stride + (ux << 1) + 1];
    int rx = (ux << 1) - hx, ry = (uy << 1) - hy;
    if (rx < 0 || rx >= hw || ry < 0 || ry >= hh) {
        deglow_uv[uy * deglow_uv_stride + (ux << 1)]     = ou8;
        deglow_uv[uy * deglow_uv_stride + (ux << 1) + 1] = ov8;
        return;
    }
    int ridx = ry * hw + rx;
    uint8_t hm = h_mask[ridx];
    if (hm < 48 || hm >= 180) {
        deglow_uv[uy * deglow_uv_stride + (ux << 1)]     = ou8;
        deglow_uv[uy * deglow_uv_stride + (ux << 1) + 1] = ov8;
        return;
    }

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
    if (eff < 0.02f) {
        deglow_uv[uy * deglow_uv_stride + (ux << 1)]     = ou8;
        deglow_uv[uy * deglow_uv_stride + (ux << 1) + 1] = ov8;
        return;
    }
    float s = clampf(s_map[ridx], 0.42f, 1.0f);
    float ou = (float)ou8, ov = (float)ov8;
    float bu = clampf(128.0f + (ou - 128.0f) / s, 16.0f, 240.0f);
    float bv = clampf(128.0f + (ov - 128.0f) / s, 16.0f, 240.0f);
    uint8_t nu = (uint8_t)lrintf(ou * (1.0f - eff) + bu * eff);
    uint8_t nv = (uint8_t)lrintf(ov * (1.0f - eff) + bv * eff);
    deglow_uv[uy * deglow_uv_stride + (ux << 1)]     = nu;
    deglow_uv[uy * deglow_uv_stride + (ux << 1) + 1] = nv;
    out_uv[uy * out_uv_stride + (ux << 1)]           = nu;
    out_uv[uy * out_uv_stride + (ux << 1) + 1]       = nv;
}

// Kernel 5: Fast Masked Coarse-to-Fine Motion Estimation (32x32 tiles)
__global__ void estimate_tile_mv_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ nb_y,  int nb_stride,
    const float* __restrict__ active_mask,
    int x0, int y0, int tiles_x, int tiles_y,
    int w, int h,
    float* __restrict__ mv_x, float* __restrict__ mv_y,
    float* __restrict__ mv_sad, float* __restrict__ mv_dc
) {
    int tx_i = blockIdx.x, ty_i = blockIdx.y;
    if (tx_i >= tiles_x || ty_i >= tiles_y) return;

    int tid = threadIdx.x; // 0..127
    int bx = x0 + tx_i * kTileSize;
    int by = y0 + ty_i * kTileSize;

    __shared__ float s_sad[128];
    __shared__ int   s_dx[128], s_dy[128];

    float my_best = 1e9f;
    int my_dx = 0, my_dy = 0;

    for (int cand = tid; cand < 81; cand += 128) {
        int cdx = (cand % 9 - 4) * 4;
        int cdy = (cand / 9 - 4) * 4;
        float sad = 0.0f;
        int cnt = 0;
        for (int py = -4; py < kTileSize + 4; py += 2) {
            int gy = by + py, ny = gy + cdy;
            if (gy < 0 || gy >= h || ny < 0 || ny >= h) continue;
            for (int px = -4; px < kTileSize + 4; px += 2) {
                int gx = bx + px, nx = gx + cdx;
                if (gx < 0 || gx >= w || nx < 0 || nx >= w) continue;
                if (active_mask[gy * w + gx] > 0.08f || active_mask[ny * w + nx] > 0.08f) continue;
                sad += fabsf((float)cur_y[gy * cur_stride + gx] - (float)nb_y[ny * nb_stride + nx]);
                cnt++;
            }
        }
        if (cnt >= 48) {
            float avg = sad / (float)cnt;
            if (avg < my_best) { my_best = avg; my_dx = cdx; my_dy = cdy; }
        }
    }
    s_sad[tid] = my_best; s_dx[tid] = my_dx; s_dy[tid] = my_dy;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && s_sad[tid + s] < s_sad[tid]) {
            s_sad[tid] = s_sad[tid + s]; s_dx[tid] = s_dx[tid + s]; s_dy[tid] = s_dy[tid + s];
        }
        __syncthreads();
    }
    int base_dx = s_dx[0], base_dy = s_dy[0];

    float fine_best = 1e9f, fine_dc = 0.0f;
    int fine_dx = base_dx, fine_dy = base_dy;
    if (tid < 25) {
        int fdx = base_dx + (tid % 5) - 2;
        int fdy = base_dy + (tid / 5) - 2;
        float sad = 0.0f, dc_sum = 0.0f;
        int cnt = 0;
        for (int py = -4; py < kTileSize + 4; py += 2) {
            int gy = by + py, ny = gy + fdy;
            if (gy < 0 || gy >= h || ny < 0 || ny >= h) continue;
            for (int px = -4; px < kTileSize + 4; px += 2) {
                int gx = bx + px, nx = gx + fdx;
                if (gx < 0 || gx >= w || nx < 0 || nx >= w) continue;
                if (active_mask[gy * w + gx] > 0.08f || active_mask[ny * w + nx] > 0.08f) continue;
                float cv = (float)cur_y[gy * cur_stride + gx];
                float nv = (float)nb_y[ny * nb_stride + nx];
                sad += fabsf(cv - nv);
                dc_sum += (cv - nv);
                cnt++;
            }
        }
        if (cnt >= 48) {
            fine_best = sad / (float)cnt;
            fine_dx = fdx; fine_dy = fdy;
            fine_dc = clampf(dc_sum / (float)cnt, -14.0f, 14.0f);
        }
    }
    __shared__ float s_dc[25];
    if (tid < 25) { s_sad[tid] = fine_best; s_dx[tid] = fine_dx; s_dy[tid] = fine_dy; s_dc[tid] = fine_dc; }
    __syncthreads();
    if (tid == 0) {
        float best = 1e9f, bdc = 0.0f;
        int bdx = 0, bdy = 0;
        for (int i = 0; i < 25; ++i) {
            if (s_sad[i] < best) { best = s_sad[i]; bdx = s_dx[i]; bdy = s_dy[i]; bdc = s_dc[i]; }
        }
        int out_i = ty_i * tiles_x + tx_i;
        mv_x[out_i] = (float)bdx; mv_y[out_i] = (float)bdy; mv_sad[out_i] = best; mv_dc[out_i] = bdc;
    }
}

__global__ void gather_temporal_clean_v5_kernel(
    const uint8_t* __restrict__ nb_y,  int nb_y_stride,
    const uint8_t* __restrict__ nb_uv, int nb_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ mv_x, const float* __restrict__ mv_y,
    const float* __restrict__ mv_sad, const float* __restrict__ mv_dc,
    int x0, int y0, int x1, int y1,
    int tiles_x, int tiles_y, int w, int h,
    float time_decay,
    float* __restrict__ temp_y, float* __restrict__ temp_w,
    float* __restrict__ temp_u, float* __restrict__ temp_v, float* __restrict__ temp_w_uv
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
    if (sad > 8.5f) return;
    float dx = mv_x[ti], dy = mv_y[ti];
    if (fabsf(dx) < 1.5f && fabsf(dy) < 1.5f) return;

    float nx = (float)x + dx, ny = (float)y + dy;
    if (nx < 1.0f || nx >= (float)(w - 2) || ny < 1.0f || ny >= (float)(h - 2)) return;
    if (sample_f_bilinear(active_mask, w, h, nx, ny) > 0.02f) return;

    float conf = expf(-sad * 0.28f) * time_decay;
    float py = clampf(sample_y_bilinear(nb_y, nb_y_stride, w, h, nx, ny) + mv_dc[ti], 16.0f, 235.0f);
    temp_y[idx] += py * conf;
    temp_w[idx] += conf;

    if (nb_uv && ((x & 1) == 0) && ((y & 1) == 0)) {
        int uw = w >> 1, uh = h >> 1;
        int nux = min(uw - 1, max(0, (int)lrintf(nx * 0.5f)));
        int nuy = min(uh - 1, max(0, (int)lrintf(ny * 0.5f)));
        int uidx = (y >> 1) * uw + (x >> 1);
        temp_u[uidx]    += (float)nb_uv[nuy * nb_uv_stride + (nux << 1)] * conf;
        temp_v[uidx]    += (float)nb_uv[nuy * nb_uv_stride + (nux << 1) + 1] * conf;
        temp_w_uv[uidx] += conf;
    }
}

// Kernel 6: Initialize FP32 spatial solver + Red-Black SOR (omega = 1.60 -> 2.5x faster convergence!)
__global__ void init_spatial_roi_y_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ temp_y, const float* __restrict__ temp_w,
    int x0, int y0, int x1, int y1, int w, int h,
    float* __restrict__ work_y0, float* __restrict__ work_y1
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    int idx = y * w + x;
    float orig = (float)cur_y[y * cur_stride + x];
    if (active_mask[idx] < 0.03f) {
        work_y0[idx] = orig; work_y1[idx] = orig;
        return;
    }
    if (temp_w[idx] > 0.25f) {
        float tv = temp_y[idx] / temp_w[idx];
        work_y0[idx] = tv; work_y1[idx] = tv;
        return;
    }
    float sum = 0.0f, wsum = 0.0f;
    const int dxs[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    const int dys[8] = {0, 0, 1, -1, 1, -1, -1, 1};
    for (int d = 0; d < 8; ++d) {
        for (int step = 1; step <= 64; ++step) {
            int nx = x + dxs[d] * step, ny = y + dys[d] * step;
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) break;
            if (active_mask[ny * w + nx] < 0.05f) {
                float wt = 1.0f / (float)(step * step);
                sum += wt * (float)cur_y[ny * cur_stride + nx];
                wsum += wt;
                break;
            }
        }
    }
    float iv = (wsum > 1e-6f) ? (sum / wsum) : orig;
    work_y0[idx] = iv; work_y1[idx] = iv;
}

__global__ void init_spatial_roi_uv_v5_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ temp_u, const float* __restrict__ temp_v, const float* __restrict__ temp_w_uv,
    int ux0, int uy0, int ux1, int uy1, int uw, int uh, int w, int h,
    float* __restrict__ work_u0, float* __restrict__ work_v0
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux >= uw || uy >= uh) return;

    int uidx = uy * uw + ux;
    float ou = (float)cur_uv[uy * cur_uv_stride + (ux << 1)];
    float ov = (float)cur_uv[uy * cur_uv_stride + (ux << 1) + 1];
    int lx = ux << 1, ly = uy << 1;
    float m = 0.0f;
    for (int dy = -1; dy <= 2; ++dy) {
        int ny = min(h - 1, max(0, ly + dy));
        for (int dx = -1; dx <= 2; ++dx) {
            int nx = min(w - 1, max(0, lx + dx));
            m = fmaxf(m, active_mask[ny * w + nx]);
        }
    }
    if (m < 0.03f) { work_u0[uidx] = ou; work_v0[uidx] = ov; return; }
    if (temp_w_uv[uidx] > 0.25f) {
        work_u0[uidx] = temp_u[uidx] / temp_w_uv[uidx];
        work_v0[uidx] = temp_v[uidx] / temp_w_uv[uidx];
        return;
    }
    float su = 0.0f, sv = 0.0f, ws = 0.0f;
    const int dxs[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    const int dys[8] = {0, 0, 1, -1, 1, -1, -1, 1};
    for (int d = 0; d < 8; ++d) {
        for (int step = 1; step <= 36; ++step) {
            int nx = ux + dxs[d] * step, ny = uy + dys[d] * step;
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
    work_u0[uidx] = (ws > 1e-6f) ? (su / ws) : ou;
    work_v0[uidx] = (ws > 1e-6f) ? (sv / ws) : ov;
}

// Race-free in-place Red-Black SOR harmonic solver (omega=1.55 -> converges 2.5x faster than Jacobi!)
__global__ void rb_sor_y_kernel(
    float* __restrict__ buf,
    const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1,
    int w, int h, int parity, float omega
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;
    if (((x + y) & 1) != parity) return;
    int idx = y * w + x;
    if (active_mask[idx] < 0.03f) return;
    float avg = 0.25f * (buf[idx - 1] + buf[idx + 1] + buf[idx - w] + buf[idx + w]);
    buf[idx] = clampf(buf[idx] + omega * (avg - buf[idx]), 16.0f, 235.0f);
}

__global__ void rb_sor_uv_kernel(
    float* __restrict__ buf_u, float* __restrict__ buf_v,
    const float* __restrict__ active_mask,
    int ux0, int uy0, int ux1, int uy1,
    int uw, int uh, int w, int parity, float omega
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux < 1 || uy < 1 || ux >= uw - 1 || uy >= uh - 1) return;
    if (((ux + uy) & 1) != parity) return;
    int uidx = uy * uw + ux;
    int lx = ux << 1, ly = uy << 1;
    float m = fmaxf(
        fmaxf(active_mask[ly * w + lx], active_mask[ly * w + min(w - 1, lx + 1)]),
        fmaxf(active_mask[min(uh * 2 - 1, ly + 1) * w + lx], active_mask[min(uh * 2 - 1, ly + 1) * w + min(w - 1, lx + 1)])
    );
    if (m < 0.03f) return;
    float avgu = 0.25f * (buf_u[uidx - 1] + buf_u[uidx + 1] + buf_u[uidx - uw] + buf_u[uidx + uw]);
    float avgv = 0.25f * (buf_v[uidx - 1] + buf_v[uidx + 1] + buf_v[uidx - uw] + buf_v[uidx + uw]);
    buf_u[uidx] = clampf(buf_u[uidx] + omega * (avgu - buf_u[uidx]), 16.0f, 240.0f);
    buf_v[uidx] = clampf(buf_v[uidx] + omega * (avgv - buf_v[uidx]), 16.0f, 240.0f);
}

__global__ void structure_tensor_roi_v5_kernel(
    const float* __restrict__ work_y,
    float* __restrict__ out_tx, float* __restrict__ out_ty, float* __restrict__ out_coh,
    int x0, int y0, int x1, int y1, int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 3 || y < 3 || x >= w - 3 || y >= h - 3) return;
    float jxx = 0.0f, jxy = 0.0f, jyy = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int nidx = (y + dy) * w + (x + dx);
            float gx = 0.5f * (work_y[nidx + 1] - work_y[nidx - 1]);
            float gy = 0.5f * (work_y[nidx + w] - work_y[nidx - w]);
            float wt = expf(-0.18f * (float)(dx * dx + dy * dy));
            jxx += wt * gx * gx; jxy += wt * gx * gy; jyy += wt * gy * gy;
        }
    }
    float tr = jxx + jyy, diff = jxx - jyy;
    float disc = sqrtf(diff * diff + 4.0f * jxy * jxy);
    float l1 = 0.5f * (tr + disc), l2 = 0.5f * (tr - disc);
    float coh = (l1 > 4.0f) ? clampf((l1 - l2) / (l1 + l2 + 1e-4f), 0.0f, 1.0f) : 0.0f;
    float ang = 0.5f * atan2f(2.0f * jxy, diff) + 1.5707963f;
    int idx = y * w + x;
    out_tx[idx] = cosf(ang); out_ty[idx] = sinf(ang); out_coh[idx] = coh;
}

__global__ void anisotropic_step_y_v5_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    const float* __restrict__ active_mask,
    const float* __restrict__ tx_buf, const float* __restrict__ ty_buf, const float* __restrict__ coh_buf,
    int x0, int y0, int x1, int y1, int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;
    int idx = y * w + x;
    if (active_mask[idx] < 0.03f) { dst[idx] = src[idx]; return; }
    float tx = tx_buf[idx], ty = ty_buf[idx], coh = coh_buf[idx];
    float sum = 0.0f, wsum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float inv_len = (dx != 0 && dy != 0) ? 0.70710678f : 1.0f;
            float align = fabsf((float)dx * tx + (float)dy * ty) * inv_len;
            float wt = (1.0f - 0.80f * coh) + (5.5f * coh) * (align * align);
            if (active_mask[(y + dy) * w + (x + dx)] < 0.05f) wt *= 1.35f;
            sum += wt * src[(y + dy) * w + (x + dx)];
            wsum += wt;
        }
    }
    dst[idx] = sum / fmaxf(wsum, 1e-5f);
}

// Kernel 7: On-Device Beta Fitting + Inverse-Alpha Recovery (ZERO host sync!)
__global__ void fit_deblend_beta_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const float* __restrict__ spatial_y,
    const float* __restrict__ h_s_map, const float* __restrict__ h_cy_map,
    int hx, int hy, int hw, int hh, int w, int h,
    float* __restrict__ acc // [0]=num, [1]=den
) {
    int rx = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    float l_num = 0.0f, l_den = 0.0f;
    if (rx < hw && ry < hh) {
        int x = hx + rx, y = hy + ry;
        if (x >= 0 && y >= 0 && x < w && y < h) {
            int ridx = ry * hw + rx;
            float s = h_s_map[ridx];
            float alpha = 1.0f - s;
            if (alpha >= 0.16f && alpha <= 0.72f) {
                float cy = h_cy_map[ridx];
                float iy = (float)cur_y[y * cur_stride + x];
                float by_ref = spatial_y[y * w + x];
                l_num = (iy - s * by_ref) * cy;
                l_den = cy * cy;
            }
        }
    }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ float s_num[256], s_den[256];
    s_num[tid] = l_num; s_den[tid] = l_den;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_num[tid] += s_num[tid + s]; s_den[tid] += s_den[tid + s]; }
        __syncthreads();
    }
    if (tid == 0 && s_den[0] > 0.0f) {
        atomicAdd(&acc[0], s_num[0]);
        atomicAdd(&acc[1], s_den[0]);
    }
}

__global__ void apply_inverse_alpha_y_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ spatial_y,
    const float* __restrict__ temp_y, const float* __restrict__ temp_w,
    const float* __restrict__ h_s_map, const float* __restrict__ h_cy_map,
    const float* __restrict__ beta_acc, // Device memory [num, den] -> ZERO host sync!
    int hx, int hy, int hw, int hh, int w, int h,
    float strength, float temporal_weight, float deblend_detail,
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

    float den = beta_acc[1];
    float beta = (den > 10.0f) ? clampf(beta_acc[0] / den, 0.70f, 1.15f) : 1.0f;

    int ridx = ry * hw + rx;
    float s = h_s_map[ridx];
    float alpha = clampf(1.0f - s, 0.0f, 1.0f);
    float cy = h_cy_map[ridx];
    float orig = (float)cur_y[y * cur_stride + x];

    float b_base = spatial_y[idx];
    float wt = clampf(temp_w[idx] * 2.2f, 0.0f, 1.0f) * temporal_weight;
    if (wt > 0.01f && temp_w[idx] > 1e-4f) {
        float w_use = wt / (wt + 0.25f);
        b_base = b_base * (1.0f - w_use) + (temp_y[idx] / temp_w[idx]) * w_use;
    }

    float s_safe = fmaxf(s, 0.28f);
    float b_inv = clampf((orig - beta * cy) / s_safe, 16.0f, 235.0f);
    float w_inv = clampf((0.76f - alpha) / 0.18f, 0.0f, 1.0f) * clampf(deblend_detail, 0.0f, 1.0f);
    if (alpha > 0.02f && alpha < 0.18f) w_inv *= 0.72f;
    float b_pred = b_base * (1.0f - w_inv) + b_inv * w_inv;

    float blend = clampf(m * strength, 0.0f, 1.0f);
    uint8_t out_u8 = (uint8_t)clampf(lrintf(orig * (1.0f - blend) + clampf(b_pred, 16.0f, 235.0f) * blend), 0.0f, 255.0f);
    dst_y[y * dst_stride + x] = out_u8;
    if (out_u8 != (uint8_t)orig) atomicAdd(mod_count, 1ULL);
}

// Kernel 8: Coherent 8x8 Clone-Stamp + X-Y Blend (for opaque corner BUGs only)
__global__ void clone_stamp_search_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ guide_y, const float* __restrict__ guide_u, const float* __restrict__ guide_v,
    const float* __restrict__ active_mask, const uint8_t* __restrict__ hint_mask, const float* __restrict__ temp_w,
    int x0, int y0, int x1, int y1, int c_tx, int c_ty, int w, int h,
    int16_t* __restrict__ out_dx, int16_t* __restrict__ out_dy
) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= c_tx || ty >= c_ty) return;

    int cx = x0 + tx * kCloneTile + (kCloneTile / 2);
    int cy = y0 + ty * kCloneTile + (kCloneTile / 2);
    int tidx = ty * c_tx + tx;
    out_dx[tidx] = 0; out_dy[tidx] = 0;
    if (cx >= x1 || cy >= y1 || cx < 4 || cy < 4 || cx >= w - 4 || cy >= h - 4) return;

    float max_m = 0.0f, tw_sum = 0.0f;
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
        if (active_mask[min(h - 1, max(0, cy + pdy[i])) * w + min(w - 1, max(0, cx + pdx[i]))] > 0.25f) thick_hits++;
    }
    if (thick_hits < 4) return;

    float g_sig[9];
    int k = 0;
    for (int dy = -4; dy <= 4; dy += 4) {
        int ny = min(h - 1, max(0, cy + dy));
        for (int dx = -4; dx <= 4; dx += 4) {
            g_sig[k++] = guide_y[ny * w + min(w - 1, max(0, cx + dx))];
        }
    }
    int uw = w >> 1, uh = h >> 1;
    int cux = min(uw - 1, max(0, cx >> 1)), cuy = min(uh - 1, max(0, cy >> 1));
    float gu = guide_u ? guide_u[cuy * uw + cux] : 128.0f;
    float gv = guide_v ? guide_v[cuy * uw + cux] : 128.0f;

    const int min_sx = 12, max_sx = w - 13, min_sy = 12, max_sy = h - 17;
    float best_cost = 1e9f;
    int best_dx = 0, best_dy = 0;

    // Fast coarse search over ±84px stride 12 (225 candidates -> 2.8x faster than ±96/8!)
    for (int sdy = -84; sdy <= 84; sdy += 12) {
        int sy = cy + sdy;
        if (sy < min_sy || sy > max_sy) continue;
        for (int sdx = -84; sdx <= 84; sdx += 12) {
            int sx = cx + sdx;
            if (sx < min_sx || sx > max_sx) continue;
            if (active_mask[sy * w + sx] > 0.02f ||
                active_mask[(sy - 4) * w + (sx - 4)] > 0.02f ||
                active_mask[(sy + 4) * w + (sx + 4)] > 0.02f ||
                (hint_mask && (hint_mask[sy * w + sx] > 16 || hint_mask[(sy - 4) * w + (sx - 4)] > 16))) continue;
            float sad = 0.0f;
            int idx_g = 0;
            for (int py = -4; py <= 4; py += 4) {
                const uint8_t* row = cur_y + (sy + py) * cur_stride;
                for (int px = -4; px <= 4; px += 4) sad += fabsf((float)row[sx + px] - g_sig[idx_g++]);
            }
            float csad = 0.0f;
            if (cur_uv) {
                int sux = min(uw - 1, max(0, sx >> 1)), suy = min(uh - 1, max(0, sy >> 1));
                csad = 14.0f * (fabsf((float)cur_uv[suy * cur_uv_stride + (sux << 1)] - gu) +
                                fabsf((float)cur_uv[suy * cur_uv_stride + (sux << 1) + 1] - gv));
            }
            float cost = sad + csad + 0.35f * sqrtf((float)(sdx * sdx + sdy * sdy));
            if (cost < best_cost) { best_cost = cost; best_dx = sdx; best_dy = sdy; }
        }
    }
    if (best_cost < 1e8f) {
        int cdx = best_dx, cdy = best_dy;
        for (int rdy = -6; rdy <= 6; rdy += 3) {
            int sdy = cdy + rdy, sy = cy + sdy;
            if (sy < min_sy || sy > max_sy) continue;
            for (int rdx = -6; rdx <= 6; rdx += 3) {
                int sdx = cdx + rdx, sx = cx + sdx;
                if (sx < min_sx || sx > max_sx) continue;
                if (active_mask[sy * w + sx] > 0.02f ||
                    active_mask[(sy - 4) * w + (sx - 4)] > 0.02f ||
                    active_mask[(sy + 4) * w + (sx + 4)] > 0.02f) continue;
                float sad = 0.0f;
                int idx_g = 0;
                for (int py = -4; py <= 4; py += 4) {
                    const uint8_t* row = cur_y + (sy + py) * cur_stride;
                    for (int px = -4; px <= 4; px += 4) sad += fabsf((float)row[sx + px] - g_sig[idx_g++]);
                }
                float csad = 0.0f;
                if (cur_uv) {
                    int sux = min(uw - 1, max(0, sx >> 1)), suy = min(uh - 1, max(0, sy >> 1));
                    csad = 14.0f * (fabsf((float)cur_uv[suy * cur_uv_stride + (sux << 1)] - gu) +
                                    fabsf((float)cur_uv[suy * cur_uv_stride + (sux << 1) + 1] - gv));
                }
                float cost = sad + csad + 0.35f * sqrtf((float)(sdx * sdx + sdy * sdy));
                if (cost < best_cost) { best_cost = cost; best_dx = sdx; best_dy = sdy; }
            }
        }
    }
    out_dx[tidx] = (int16_t)best_dx;
    out_dy[tidx] = (int16_t)best_dy;
}

__global__ void clone_stamp_median_v5_kernel(
    const int16_t* __restrict__ in_dx, const int16_t* __restrict__ in_dy,
    int16_t* __restrict__ out_dx, int16_t* __restrict__ out_dy,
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
            int16_t ddx = in_dx[ny * c_tx + nx], ddy = in_dy[ny * c_tx + nx];
            if (ddx != 0 || ddy != 0) { vx[cnt] = ddx; vy[cnt] = ddy; cnt++; }
        }
    }
    int tidx = ty * c_tx + tx;
    if (cnt == 0) { out_dx[tidx] = in_dx[tidx]; out_dy[tidx] = in_dy[tidx]; return; }
    for (int i = 1; i < cnt; ++i) {
        int16_t kx = vx[i], ky = vy[i];
        int j = i - 1;
        while (j >= 0 && vx[j] > kx) { vx[j + 1] = vx[j]; j--; }
        vx[j + 1] = kx;
        j = i - 1;
        while (j >= 0 && vy[j] > ky) { vy[j + 1] = vy[j]; j--; }
        vy[j + 1] = ky;
    }
    out_dx[tidx] = vx[cnt / 2]; out_dy[tidx] = vy[cnt / 2];
}

__global__ void clone_stamp_xy_blend_y_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const float* __restrict__ active_mask, const float* __restrict__ temp_w,
    const int16_t* __restrict__ clone_dx, const int16_t* __restrict__ clone_dy,
    float* __restrict__ work_y,
    int x0, int y0, int x1, int y1, int c_tx, int c_ty, int w, int h, float clone_strength
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x < 4 || y < 4 || x >= w - 4 || y >= h - 4) return;
    float m = active_mask[y * w + x];
    if (m < 0.03f) return;
    float tw = temp_w ? temp_w[y * w + x] : 0.0f;
    float temp_deficit = clampf(1.0f - tw * 1.6f, 0.0f, 1.0f);
    if (temp_deficit < 0.05f) return;

    int thick_hits = 0;
    const int pdx[8] = {-5, 5, 0, 0, -5, 5, -5, 5};
    const int pdy[8] = {0, 0, -5, 5, -5, -5, 5, 5};
    for (int i = 0; i < 8; ++i) {
        if (active_mask[min(h - 1, max(0, y + pdy[i])) * w + min(w - 1, max(0, x + pdx[i]))] > 0.25f) thick_hits++;
    }
    float thick_w = clampf(((float)thick_hits - 3.0f) / 4.0f, 0.0f, 1.0f);
    if (thick_w < 0.05f) return;

    float fx = ((float)(x - x0) / (float)kCloneTile) - 0.5f;
    float fy = ((float)(y - y0) / (float)kCloneTile) - 0.5f;
    int tx0 = min(c_tx - 1, max(0, (int)floorf(fx))), ty0 = min(c_ty - 1, max(0, (int)floorf(fy)));
    int tx1 = min(c_tx - 1, tx0 + 1), ty1 = min(c_ty - 1, ty0 + 1);
    float wx = clampf(fx - (float)tx0, 0.0f, 1.0f), wy = clampf(fy - (float)ty0, 0.0f, 1.0f);

    const int txs[4] = {tx0, tx1, tx0, tx1}, tys[4] = {ty0, ty0, ty1, ty1};
    const float wts[4] = {(1.0f - wx) * (1.0f - wy), wx * (1.0f - wy), (1.0f - wx) * wy, wx * wy};
    float y_sum = 0.0f, y_avg_sum = 0.0f, w_sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int tidx = tys[i] * c_tx + txs[i];
        int dx = (int)clone_dx[tidx], dy = (int)clone_dy[tidx];
        if (dx == 0 && dy == 0) continue;
        int sx = min(w - 13, max(12, x + dx)), sy = min(h - 17, max(12, y + dy));
        if (active_mask[sy * w + sx] > 0.05f) continue;
        float ys = (float)cur_y[sy * cur_stride + sx];
        float lavg = (ys +
            (float)cur_y[(sy - 4) * cur_stride + sx] + (float)cur_y[(sy + 4) * cur_stride + sx] +
            (float)cur_y[sy * cur_stride + (sx - 4)] + (float)cur_y[sy * cur_stride + (sx + 4)] +
            (float)cur_y[(sy - 2) * cur_stride + (sx - 2)] + (float)cur_y[(sy - 2) * cur_stride + (sx + 2)] +
            (float)cur_y[(sy + 2) * cur_stride + (sx - 2)] + (float)cur_y[(sy + 2) * cur_stride + (sx + 2)]) * (1.0f / 9.0f);
        y_sum += wts[i] * ys; y_avg_sum += wts[i] * lavg; w_sum += wts[i];
    }
    if (w_sum < 1e-4f) return;
    float g = work_y[y * w + x];
    float hf_tex = clampf((y_sum / w_sum) - (y_avg_sum / w_sum), -28.0f, 28.0f);
    float y_aligned = clampf(g + 0.85f * hf_tex + 0.45f * ((y_avg_sum / w_sum) - g), 16.0f, 235.0f);
    float edge_w = clampf((m - 0.03f) / 0.35f, 0.0f, 1.0f);
    edge_w = edge_w * edge_w * (3.0f - 2.0f * edge_w);
    float direct_w = clampf(0.90f * clone_strength * edge_w * thick_w * temp_deficit, 0.0f, 0.96f);
    work_y[y * w + x] = clampf(g * (1.0f - direct_w) + y_aligned * direct_w, 16.0f, 235.0f);
}

__global__ void clone_stamp_xy_blend_uv_v5_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ active_mask, const float* __restrict__ temp_w_uv,
    const int16_t* __restrict__ clone_dx, const int16_t* __restrict__ clone_dy,
    float* __restrict__ work_u, float* __restrict__ work_v,
    int x0, int y0, int ux0, int uy0, int ux1, int uy1, int c_tx, int c_ty, int uw, int uh, int w, int h, float clone_strength
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux < 2 || uy < 2 || ux >= uw - 2 || uy >= uh - 2) return;
    int lx = min(w - 1, ux << 1), ly = min(h - 1, uy << 1);
    float m = active_mask[ly * w + lx];
    if (m < 0.05f) return;
    float tw = temp_w_uv ? temp_w_uv[uy * uw + ux] : 0.0f;
    float temp_deficit = clampf(1.0f - tw * 1.6f, 0.0f, 1.0f);
    if (temp_deficit < 0.05f) return;

    float fx = ((float)(lx - x0) / (float)kCloneTile) - 0.5f;
    float fy = ((float)(ly - y0) / (float)kCloneTile) - 0.5f;
    int tx0 = min(c_tx - 1, max(0, (int)floorf(fx))), ty0 = min(c_ty - 1, max(0, (int)floorf(fy)));
    int tx1 = min(c_tx - 1, tx0 + 1), ty1 = min(c_ty - 1, ty0 + 1);
    float wx = clampf(fx - (float)tx0, 0.0f, 1.0f), wy = clampf(fy - (float)ty0, 0.0f, 1.0f);
    const int txs[4] = {tx0, tx1, tx0, tx1}, tys[4] = {ty0, ty0, ty1, ty1};
    const float wts[4] = {(1.0f - wx) * (1.0f - wy), wx * (1.0f - wy), (1.0f - wx) * wy, wx * wy};
    float u_sum = 0.0f, v_sum = 0.0f, w_sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int tidx = tys[i] * c_tx + txs[i];
        int dx = (int)clone_dx[tidx], dy = (int)clone_dy[tidx];
        if (dx == 0 && dy == 0) continue;
        int sux = min(uw - 7, max(6, ux + (dx / 2))), suy = min(uh - 9, max(6, uy + (dy / 2)));
        if (active_mask[min(h - 1, suy << 1) * w + min(w - 1, sux << 1)] > 0.05f) continue;
        u_sum += wts[i] * (float)cur_uv[suy * cur_uv_stride + (sux << 1)];
        v_sum += wts[i] * (float)cur_uv[suy * cur_uv_stride + (sux << 1) + 1];
        w_sum += wts[i];
    }
    if (w_sum < 1e-4f) return;
    float edge_w = clampf((m - 0.05f) / 0.35f, 0.0f, 1.0f);
    edge_w = edge_w * edge_w * (3.0f - 2.0f * edge_w);
    float direct_w = clampf(0.35f * clone_strength * edge_w * temp_deficit, 0.0f, 0.45f);
    int uidx = uy * uw + ux;
    work_u[uidx] = clampf(work_u[uidx] * (1.0f - direct_w) + (u_sum / w_sum) * direct_w, 16.0f, 240.0f);
    work_v[uidx] = clampf(work_v[uidx] * (1.0f - direct_w) + (v_sum / w_sum) * direct_w, 16.0f, 240.0f);
}

__global__ void fuse_and_write_y_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ spatial_y,
    const float* __restrict__ temp_y, const float* __restrict__ temp_w,
    const float* __restrict__ hint_gx, const float* __restrict__ hint_gy,
    int x0, int y0, int x1, int y1, int w, int h, int frame_idx,
    float est_alpha, float strength, float temporal_weight, float deblend_detail,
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
    float wt = clampf(temp_w[idx] * 2.2f, 0.0f, 1.0f) * temporal_weight;
    float b_pred = b_sp;
    if (wt > 0.01f && temp_w[idx] > 1e-4f) {
        float w_use = wt / (wt + 0.25f);
        b_pred = b_sp * (1.0f - w_use) + (temp_y[idx] / temp_w[idx]) * w_use;
    }
    if (deblend_detail > 0.05f && est_alpha < 0.65f && wt < 0.5f && fabsf(orig - b_sp) < 26.0f) {
        float avg3 = 0.25f * (
            (float)cur_y[y * cur_stride + x - 1] + (float)cur_y[y * cur_stride + x + 1] +
            (float)cur_y[(y - 1) * cur_stride + x] + (float)cur_y[(y + 1) * cur_stride + x]
        );
        float lmag = sqrtf(hint_gx[idx] * hint_gx[idx] + hint_gy[idx] * hint_gy[idx]);
        float trans = clampf(1.0f - est_alpha, 0.25f, 0.90f);
        b_pred += clampf(((orig - avg3) / trans) * 0.30f * deblend_detail * expf(-lmag * 0.045f), -6.0f, 6.0f);
    }
    if (wt < 0.45f) {
        unsigned int hsh = (unsigned int)(x * 374761393u + y * 668265263u + frame_idx * 2246822519u);
        hsh = (hsh ^ (hsh >> 13)) * 1274126177u;
        float rnd = ((float)((hsh >> 16) & 0xFFFF) * (1.0f / 32767.5f)) - 1.0f;
        b_pred += rnd * 1.05f * (1.0f - wt);
    }
    float blend = clampf(m * strength, 0.0f, 1.0f);
    uint8_t out_u8 = (uint8_t)clampf(lrintf(orig * (1.0f - blend) + clampf(b_pred, 16.0f, 235.0f) * blend), 0.0f, 255.0f);
    dst_y[y * dst_stride + x] = out_u8;
    if (out_u8 != (uint8_t)orig) atomicAdd(mod_count, 1ULL);
}

__global__ void fuse_and_write_uv_v5_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ spatial_u, const float* __restrict__ spatial_v,
    const float* __restrict__ temp_u, const float* __restrict__ temp_v, const float* __restrict__ temp_w_uv,
    int ux0, int uy0, int ux1, int uy1, int uw, int uh, int w,
    float strength, float temporal_weight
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
    float pu = spatial_u[uidx], pv = spatial_v[uidx];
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

__global__ void columnwise_seam_align_y_v5_kernel(
    uint8_t* __restrict__ out_y, int out_stride, const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1, int w, int h, float seam_strength
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= x1 || x < 2 || x >= w - 2) return;
    int yt = -1, yb = -1;
    for (int y = max(2, y0); y < min(h - 2, y1); ++y) {
        if (active_mask[y * w + x] >= 0.25f) { if (yt < 0) yt = y; yb = y; }
    }
    if (yt < 0 || (yb - yt) < 6) return;
    float top_out = 0.0f, top_out_c = 0.0f, top_in = 0.0f, top_in_c = 0.0f;
    for (int k = 1; k <= 5; ++k) {
        int yo = yt - k - 1;
        if (yo >= 2 && active_mask[yo * w + x] < 0.05f) { top_out += (float)out_y[yo * out_stride + x]; top_out_c += 1.0f; }
        int yi = yt + k;
        if (yi <= yb && active_mask[yi * w + x] >= 0.25f) { top_in += (float)out_y[yi * out_stride + x]; top_in_c += 1.0f; }
    }
    bool has_top = (top_out_c >= 2.0f && top_in_c >= 2.0f);
    float d_top = has_top ? clampf((top_out / top_out_c) - (top_in / top_in_c), -18.0f, 18.0f) : 0.0f;
    float bot_out = 0.0f, bot_out_c = 0.0f, bot_in = 0.0f, bot_in_c = 0.0f;
    for (int k = 1; k <= 5; ++k) {
        int yo = yb + k + 1;
        if (yo < h - 4 && active_mask[yo * w + x] < 0.05f) { bot_out += (float)out_y[yo * out_stride + x]; bot_out_c += 1.0f; }
        int yi = yb - k;
        if (yi >= yt && active_mask[yi * w + x] >= 0.25f) { bot_in += (float)out_y[yi * out_stride + x]; bot_in_c += 1.0f; }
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
        out_y[y * out_stride + x] = (uint8_t)lrintf(clampf((float)out_y[y * out_stride + x] + delta, 16.0f, 235.0f));
    }
}

__global__ void prune_diffuse_speckles_v5_kernel(
    const uint8_t* __restrict__ cur_y, int cur_y_stride,
    uint8_t* __restrict__ dst_y, int dst_y_stride,
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    int x0, int y0, int x1, int y1, int w, int h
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
            if (abs((int)dst_y[(y + dy) * dst_y_stride + (x + dx)] - (int)cur_y[(y + dy) * cur_y_stride + (x + dx)]) >= 4) nb_changed++;
        }
    }
    if (nb_changed < 3) {
        dst_y[y * dst_y_stride + x] = cur_y[y * cur_y_stride + x];
        if (cur_uv && dst_uv && ((x & 1) == 0) && ((y & 1) == 0)) {
            int uy = y >> 1;
            dst_uv[uy * dst_uv_stride + x]     = cur_uv[uy * cur_uv_stride + x];
            dst_uv[uy * dst_uv_stride + x + 1] = cur_uv[uy * cur_uv_stride + x + 1];
        }
    }
}

// ----------------------------------------------------------------------------
// Buffer Management & Zero-Copy VRAM Blob Binding (ABI v2)
// ----------------------------------------------------------------------------
void free_hint_device_mem(BugHint& h) {
    if (h.owns_mask && h.d_mask) cudaFree(const_cast<uint8_t*>(h.d_mask));
    if (h.owns_grad && h.d_gx)   cudaFree(const_cast<float*>(h.d_gx));
    if (h.owns_grad && h.d_gy)   cudaFree(const_cast<float*>(h.d_gy));
    if (h.owns_deblend && h.d_s_map)  cudaFree(const_cast<float*>(h.d_s_map));
    if (h.owns_deblend && h.d_cy_map) cudaFree(const_cast<float*>(h.d_cy_map));
    h.d_mask = nullptr; h.d_gx = nullptr; h.d_gy = nullptr; h.d_s_map = nullptr; h.d_cy_map = nullptr;
    h.owns_mask = h.owns_grad = h.owns_deblend = false;
}

void free_state_buffers(BugRemovalV5State* st) {
    if (!st) return;
    cudaSetDevice(st->device_id);
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(st->d_hint_metas); cf(st->d_batch_corr); cf(st->d_beta_acc);
    cf(st->d_hint_mask); cf(st->d_hint_gx); cf(st->d_hint_gy);
    cf(st->d_deglow_y); cf(st->d_deglow_uv); cf(st->d_active_mask);
    cf(st->d_work_y0); cf(st->d_work_y1); cf(st->d_work_u0); cf(st->d_work_v0);
    cf(st->d_tx); cf(st->d_ty); cf(st->d_coh);
    cf(st->d_temp_y); cf(st->d_temp_u); cf(st->d_temp_v); cf(st->d_temp_w); cf(st->d_temp_w_uv);
    cf(st->d_mv_x); cf(st->d_mv_y); cf(st->d_mv_sad); cf(st->d_mv_dc);
    cf(st->d_clone_dx); cf(st->d_clone_dy); cf(st->d_clone_dx_s); cf(st->d_clone_dy_s);
    cf(st->d_mod_count);
    if (st->h_batch_corr) { cudaFreeHost(st->h_batch_corr); st->h_batch_corr = nullptr; }
    if (st->h_mod_count)  { cudaFreeHost(st->h_mod_count);  st->h_mod_count = nullptr; }
    for (auto& h : st->hints) free_hint_device_mem(h);
    st->width = 0; st->height = 0; st->hints_bound = false;
}

void bind_hints_zero_copy(BugRemovalV5State* st, int w, int h, const VcHostServicesV2* host_v2) {
    if (st->hints_bound) return;
    st->corner_hint_indices.clear();
    st->max_hint_w = 0;
    st->max_hint_h = 0;
    st->vram_zero_copy_count = 0;

    std::vector<GpuHintMeta> metas;
    for (int hi = 0; hi < (int)st->hints.size(); ++hi) {
        auto& hint = st->hints[hi];
        // Decouple wide banners cleanly to `banner_removal@0.1.0`!
        hint.is_banner = (hint.role == "banner" ||
                          hint.template_kind == "banner_experimental" ||
                          hint.w >= (int)(w * 0.30f));
        if (hint.is_banner) continue;

        size_t expected = (size_t)hint.w * (size_t)hint.h;
        if (expected == 0) continue;

        // 1. Try ABI v2 ZERO-COPY GPU VRAM Blob Pool FIRST (zero disk I/O, zero cudaMalloc, zero H2D copy!)
        auto try_blob = [&](const std::string& key, size_t req_bytes) -> const void* {
            if (!host_v2 || !host_v2->get_vram_blob || key.empty()) return nullptr;
            VcGpuBlobView bv{};
            if (host_v2->get_vram_blob(host_v2->blob_ctx, key.c_str(), st->device_id, &bv) &&
                bv.d_ptr && bv.byte_size >= req_bytes) {
                return bv.d_ptr;
            }
            return nullptr;
        };

        if (const void* dp = try_blob(hint.mask_vram_key, expected)) {
            hint.d_mask = static_cast<const uint8_t*>(dp);
            hint.owns_mask = false;
            hint.mask_loaded = true;
            st->vram_zero_copy_count++;
        } else if (!hint.mask_path.empty()) {
            std::ifstream fm(hint.mask_path, std::ios::binary);
            if (fm) {
                std::vector<uint8_t> buf(expected);
                fm.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)expected);
                if ((size_t)fm.gcount() == expected) {
                    uint8_t* dm = nullptr;
                    if (cudaMalloc(&dm, expected) == cudaSuccess) {
                        cudaMemcpy(dm, buf.data(), expected, cudaMemcpyHostToDevice);
                        hint.d_mask = dm; hint.owns_mask = true; hint.mask_loaded = true;
                    }
                }
            }
        }
        if (!hint.mask_loaded) continue;

        const void* dgx = try_blob(hint.gx_vram_key, expected * sizeof(float));
        const void* dgy = try_blob(hint.gy_vram_key, expected * sizeof(float));
        if (dgx && dgy) {
            hint.d_gx = static_cast<const float*>(dgx);
            hint.d_gy = static_cast<const float*>(dgy);
            hint.owns_grad = false;
            hint.has_grad_prior = true;
        } else if (!hint.gx_path.empty() && !hint.gy_path.empty()) {
            std::ifstream fgx(hint.gx_path, std::ios::binary), fgy(hint.gy_path, std::ios::binary);
            if (fgx && fgy) {
                std::vector<float> rgx(expected), rgy(expected);
                fgx.read(reinterpret_cast<char*>(rgx.data()), (std::streamsize)(expected * sizeof(float)));
                fgy.read(reinterpret_cast<char*>(rgy.data()), (std::streamsize)(expected * sizeof(float)));
                if ((size_t)fgx.gcount() == expected * sizeof(float) && (size_t)fgy.gcount() == expected * sizeof(float)) {
                    float *px = nullptr, *py = nullptr;
                    if (cudaMalloc(&px, expected * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&py, expected * sizeof(float)) == cudaSuccess) {
                        cudaMemcpy(px, rgx.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(py, rgy.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        hint.d_gx = px; hint.d_gy = py; hint.owns_grad = true; hint.has_grad_prior = true;
                    }
                }
            }
        }

        const void* ds  = try_blob(hint.s_vram_key,  expected * sizeof(float));
        const void* dcy = try_blob(hint.cy_vram_key, expected * sizeof(float));
        if (ds && dcy) {
            hint.d_s_map  = static_cast<const float*>(ds);
            hint.d_cy_map = static_cast<const float*>(dcy);
            hint.owns_deblend = false;
            hint.has_deblend_maps = true;
        } else if (!hint.s_path.empty() && !hint.cy_path.empty()) {
            std::ifstream fs(hint.s_path, std::ios::binary), fcy(hint.cy_path, std::ios::binary);
            if (fs && fcy) {
                std::vector<float> rs(expected), rcy(expected);
                fs.read(reinterpret_cast<char*>(rs.data()), (std::streamsize)(expected * sizeof(float)));
                fcy.read(reinterpret_cast<char*>(rcy.data()), (std::streamsize)(expected * sizeof(float)));
                if ((size_t)fs.gcount() == expected * sizeof(float) && (size_t)fcy.gcount() == expected * sizeof(float)) {
                    float *ps = nullptr, *pcy = nullptr;
                    if (cudaMalloc(&ps, expected * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&pcy, expected * sizeof(float)) == cudaSuccess) {
                        cudaMemcpy(ps, rs.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(pcy, rcy.data(), expected * sizeof(float), cudaMemcpyHostToDevice);
                        hint.d_s_map = ps; hint.d_cy_map = pcy; hint.owns_deblend = true; hint.has_deblend_maps = true;
                    }
                }
            }
        }

        st->corner_hint_indices.push_back(hi);
        st->max_hint_w = std::max(st->max_hint_w, hint.w);
        st->max_hint_h = std::max(st->max_hint_h, hint.h);
        metas.push_back({hint.d_mask, hint.d_gx, hint.d_gy, hint.x, hint.y, hint.w, hint.h});
    }

    if (!metas.empty() && st->d_hint_metas) {
        cudaMemcpy(st->d_hint_metas, metas.data(), metas.size() * sizeof(GpuHintMeta), cudaMemcpyHostToDevice);
    }
    st->hints_bound = true;
}

bool ensure_state_buffers(BugRemovalV5State* st, int w, int h, const VcHostServicesV2* host_v2) {
    if (st->width == w && st->height == h && st->d_work_y0) {
        bind_hints_zero_copy(st, w, h, host_v2);
        return true;
    }
    free_state_buffers(st);
    cudaSetDevice(st->device_id);

    size_t np = (size_t)w * (size_t)h;
    size_t nuv = (size_t)(w >> 1) * (size_t)(h >> 1);
    bool ok = true;
    ok &= (cudaMalloc(&st->d_hint_metas, kMaxHints * sizeof(GpuHintMeta)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_batch_corr, kMaxHints * 4 * sizeof(float)) == cudaSuccess);
    ok &= (cudaHostAlloc(&st->h_batch_corr, kMaxHints * 4 * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_beta_acc, 2 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_hint_mask, np) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_hint_gx, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_hint_gy, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_deglow_y, np) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_deglow_uv, (size_t)w * (size_t)(h >> 1)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_active_mask, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_y0, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_y1, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_u0, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_v0, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_tx, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_ty, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_coh, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_y, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_u, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_v, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_w, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_temp_w_uv, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_x, 4096 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_y, 4096 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_sad, 4096 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mv_dc, 4096 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dx, 32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dy, 32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dx_s, 32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_clone_dy_s, 32768 * sizeof(int16_t)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mod_count, sizeof(unsigned long long)) == cudaSuccess);
    ok &= (cudaHostAlloc(&st->h_mod_count, sizeof(unsigned long long), cudaHostAllocDefault) == cudaSuccess);
    if (!ok) { free_state_buffers(st); return false; }

    cudaMemset(st->d_active_mask, 0, np * sizeof(float));
    st->width = w;
    st->height = h;
    bind_hints_zero_copy(st, w, h, host_v2);
    return true;
}

int process_core_v5(
    BugRemovalV5State* st,
    const VcGpuFrameView* window, int window_len, int center_idx,
    const VcGpuFrameView& output,
    cudaStream_t stream, int device_id,
    const VcHostServicesV2* host_v2,
    VcProcessTelemetry* out_telemetry
) {
    if (!st || !window || window_len <= 0) return -1;
    int c_idx = std::max(0, std::min(window_len - 1, center_idx));
    const VcGpuFrameView& cur = window[c_idx];
    cudaSetDevice(device_id);

    int w = cur.width, h = cur.height;
    if (w <= 0 || h <= 0) return -1;
    if (!ensure_state_buffers(st, w, h, host_v2)) return -2;

    // 1. Bit-exact passthrough copy (every pixel outside active BUG strokes is 100% untouched!)
    cudaMemcpy2DAsync(output.d_y, output.y_stride, cur.d_y, cur.y_stride, w, h, cudaMemcpyDeviceToDevice, stream);
    if (cur.d_uv && output.d_uv) {
        cudaMemcpy2DAsync(output.d_uv, output.uv_stride, cur.d_uv, cur.uv_stride, w, h / 2, cudaMemcpyDeviceToDevice, stream);
    }
    st->frames_seen++;

    int num_c = (int)st->corner_hint_indices.size();
    if (st->strength <= 0.01f || num_c == 0) {
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                          "BugRemovalV5[passthrough corner_hints=%d vram_zc=%d]", num_c, st->vram_zero_copy_count);
        }
        return 0;
    }

    dim3 blk(16, 16);

    // 2. SINGLE Batched Presence Correlation across ALL corner hints (replaces N serial syncs!)
    cudaMemsetAsync(st->d_batch_corr, 0, (size_t)num_c * 4 * sizeof(float), stream);
    dim3 bgrid((st->max_hint_w + 15) / 16, (st->max_hint_h + 15) / 16, num_c);
    batch_hint_presence_corr_kernel<<<bgrid, blk, 0, stream>>>(
        cur.d_y, cur.y_stride, st->d_hint_metas, num_c, w, h, st->d_batch_corr
    );
    cudaMemcpyAsync(st->h_batch_corr, st->d_batch_corr, (size_t)num_c * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    // Check if any recently-locked corner hint momentarily dropped contrast (e.g. white snow/jacket)
    bool need_nb_check = false;
    float cur_corrs[kMaxHints];
    for (int ci = 0; ci < num_c; ++ci) {
        const float* acc = st->h_batch_corr + ci * 4;
        float denom = std::sqrt(std::max(1e-5f, acc[1] * acc[2]));
        float corr = (acc[3] > 20.0f) ? (acc[0] / denom) : 0.0f;
        cur_corrs[ci] = corr;
        int hi = st->corner_hint_indices[ci];
        if (corr >= 0.30f) st->hints[hi].last_strong_frame = st->frames_seen;
        if (corr < 0.24f && (st->frames_seen - st->hints[hi].last_strong_frame) <= 60 && window_len > 1) {
            need_nb_check = true;
        }
    }

    if (need_nb_check) {
        const int nb_offs[2] = {-12, 12};
        for (int noff : nb_offs) {
            int nbi = c_idx + noff;
            if (nbi < 0 || nbi >= window_len || !window[nbi].d_y) continue;
            cudaMemsetAsync(st->d_batch_corr, 0, (size_t)num_c * 4 * sizeof(float), stream);
            batch_hint_presence_corr_kernel<<<bgrid, blk, 0, stream>>>(
                window[nbi].d_y, window[nbi].y_stride, st->d_hint_metas, num_c, w, h, st->d_batch_corr
            );
            cudaMemcpyAsync(st->h_batch_corr, st->d_batch_corr, (size_t)num_c * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (int ci = 0; ci < num_c; ++ci) {
                const float* acc = st->h_batch_corr + ci * 4;
                float denom = std::sqrt(std::max(1e-5f, acc[1] * acc[2]));
                float nc = (acc[3] > 20.0f) ? (acc[0] / denom) : 0.0f;
                int hi = st->corner_hint_indices[ci];
                if (nc >= 0.28f) st->hints[hi].last_strong_frame = st->frames_seen;
                cur_corrs[ci] = std::max(cur_corrs[ci], 0.80f * nc);
            }
        }
    }

    std::vector<ActiveRoi> rois;
    for (int ci = 0; ci < num_c; ++ci) {
        int hi = st->corner_hint_indices[ci];
        auto& hint = st->hints[hi];
        bool recently_locked = (st->frames_seen - hint.last_strong_frame) <= 60;
        float gate = hint.has_grad_prior
            ? vidclean::logo::strength_known(cur_corrs[ci], recently_locked)
            : 1.0f;
        if (gate > 0.02f) {
            ActiveRoi r;
            r.x0 = std::max(0, hint.x - 12);
            r.y0 = std::max(0, hint.y - 12);
            r.x1 = std::min(w, hint.x + hint.w + 12);
            r.y1 = std::min(h, hint.y + hint.h + 12);
            r.est_alpha = hint.est_alpha;
            r.gate = gate;
            r.hint_idx = hi;
            rois.push_back(r);
        }
    }

    if (rois.empty()) {
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                          "BugRemovalV5[passthrough active=0/%d vram_zc=%d]", num_c, st->vram_zero_copy_count);
        }
        return 0;
    }

    // 3. ZERO mid-loop cudaStreamSynchronize()! Every ROI runs 100% asynchronously on GPU stream!
    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    const int offsets[4] = {-18, -9, 9, 18};
    int uw = w >> 1, uh = h >> 1;

    for (const auto& r : rois) {
        const auto& h_ref = st->hints[r.hint_idx];
        int rw = r.x1 - r.x0, rh = r.y1 - r.y0;
        if (rw < 8 || rh < 8) continue;

        dim3 rgrid((rw + 15) / 16, (rh + 15) / 16);
        int ux0 = r.x0 >> 1, uy0 = r.y0 >> 1;
        int ux1 = std::min(uw, (r.x1 + 1) >> 1), uy1 = std::min(uh, (r.y1 + 1) >> 1);
        int urw = ux1 - ux0;

        // 3a. Single fused ROI zero + hint stamp (zero full-frame memset, zero row-by-row memsets!)
        int px0 = std::max(0, r.x0 - 8), py0 = std::max(0, r.y0 - 8);
        int px1 = std::min(w, r.x1 + 8), py1 = std::min(h, r.y1 + 8);
        dim3 pgrid(((px1 - px0) + 15) / 16, ((py1 - py0) + 15) / 16);
        prepare_roi_and_stamp_kernel<<<pgrid, blk, 0, stream>>>(
            h_ref.d_mask, h_ref.d_gx, h_ref.d_gy,
            h_ref.x, h_ref.y, h_ref.w, h_ref.h,
            st->d_hint_mask, st->d_hint_gx, st->d_hint_gy,
            st->d_active_mask, st->d_temp_y, st->d_temp_w,
            st->d_temp_u, st->d_temp_v, st->d_temp_w_uv,
            px0, py0, px1, py1, w, h
        );

        bool will_use_inv_alpha = (
            st->deblend_detail > 0.05f &&
            h_ref.deblendable &&
            h_ref.has_deblend_maps && h_ref.d_s_map && h_ref.d_cy_map
        );
        int promote_heavy_glow = (!will_use_inv_alpha && h_ref.has_deblend_maps) ? 1 : 0;

        compose_active_mask_v5_kernel<<<rgrid, blk, 0, stream>>>(
            cur.d_y, cur.y_stride,
            st->d_hint_mask, st->d_hint_gx, st->d_hint_gy,
            h_ref.d_s_map, h_ref.d_cy_map, h_ref.x, h_ref.y, h_ref.w, h_ref.h,
            promote_heavy_glow, st->d_active_mask,
            r.x0, r.y0, r.x1, r.y1, w, h, r.gate
        );

        // 3b. ROI-only Deglow Halo for opaque BUGs (copies ONLY ROI+104px, never full 1080p!)
        const uint8_t* src_y_ptr = cur.d_y;
        int src_y_stride = cur.y_stride;
        const uint8_t* src_uv_ptr = cur.d_uv;
        int src_uv_stride = cur.uv_stride;
        if (!will_use_inv_alpha && h_ref.has_deblend_maps && h_ref.d_mask && h_ref.d_s_map && h_ref.d_cy_map) {
            int cx0 = std::max(0, r.x0 - 104), cy0 = std::max(0, r.y0 - 104);
            int cx1 = std::min(w, r.x1 + 104), cy1 = std::min(h, r.y1 + 104);
            dim3 dgrid(((cx1 - cx0) + 15) / 16, ((cy1 - cy0) + 15) / 16);
            deglow_halo_roi_y_kernel<<<dgrid, blk, 0, stream>>>(
                cur.d_y, cur.y_stride, st->d_deglow_y, w, output.d_y, output.y_stride,
                h_ref.d_mask, h_ref.d_s_map, h_ref.d_cy_map,
                h_ref.x, h_ref.y, h_ref.w, h_ref.h,
                cx0, cy0, cx1, cy1, w, h, r.gate, st->strength, st->d_mod_count
            );
            src_y_ptr = st->d_deglow_y;
            src_y_stride = w;
            if (cur.d_uv && output.d_uv) {
                int ucx0 = cx0 >> 1, ucy0 = cy0 >> 1;
                int ucx1 = std::min(uw, (cx1 + 1) >> 1), ucy1 = std::min(uh, (cy1 + 1) >> 1);
                dim3 dugrid(((ucx1 - ucx0) + 15) / 16, ((ucy1 - ucy0) + 15) / 16);
                deglow_halo_roi_uv_kernel<<<dugrid, blk, 0, stream>>>(
                    cur.d_uv, cur.uv_stride, st->d_deglow_uv, w, output.d_uv, output.uv_stride,
                    h_ref.d_mask, h_ref.d_s_map, h_ref.x, h_ref.y, h_ref.w, h_ref.h,
                    ucx0, ucy0, ucx1, ucy1, uw, uh, r.gate, st->strength
                );
                src_uv_ptr = st->d_deglow_uv;
                src_uv_stride = w;
            }
        }

        // 3c. Bidirectional Motion-Compensated Temporal Propagation (skipped for pure transparent deblend -> 3x faster!)
        if (!will_use_inv_alpha && st->temporal_weight > 0.05f && window_len > 1) {
            int tiles_x = std::max(1, (rw + kTileSize - 1) / kTileSize);
            int tiles_y = std::max(1, (rh + kTileSize - 1) / kTileSize);
            if (tiles_x * tiles_y <= 4096) {
                dim3 tgrid(tiles_x, tiles_y);
                for (int oi = 0; oi < 4; ++oi) {
                    int nb_idx = c_idx + offsets[oi];
                    if (nb_idx < 0 || nb_idx >= window_len || nb_idx == c_idx) continue;
                    const VcGpuFrameView& nb = window[nb_idx];
                    if (!nb.d_y) continue;
                    estimate_tile_mv_v5_kernel<<<tgrid, 128, 0, stream>>>(
                        cur.d_y, cur.y_stride, nb.d_y, nb.y_stride, st->d_active_mask,
                        r.x0, r.y0, tiles_x, tiles_y, w, h,
                        st->d_mv_x, st->d_mv_y, st->d_mv_sad, st->d_mv_dc
                    );
                    float time_decay = 1.0f / (1.0f + 0.035f * (float)std::abs(offsets[oi]));
                    gather_temporal_clean_v5_kernel<<<rgrid, blk, 0, stream>>>(
                        nb.d_y, nb.y_stride, nb.d_uv, nb.uv_stride, st->d_active_mask,
                        st->d_mv_x, st->d_mv_y, st->d_mv_sad, st->d_mv_dc,
                        r.x0, r.y0, r.x1, r.y1, tiles_x, tiles_y, w, h, time_decay,
                        st->d_temp_y, st->d_temp_w, st->d_temp_u, st->d_temp_v, st->d_temp_w_uv
                    );
                }
            }
        }

        // 3d. Fast Red-Black SOR Spatial Guide (+ Anisotropic Edge Diffusion for opaque BUGs)
        int hx0 = std::max(0, r.x0 - 4), hy0 = std::max(0, r.y0 - 4);
        int hx1 = std::min(w, r.x1 + 4), hy1 = std::min(h, r.y1 + 4);
        dim3 hgrid(((hx1 - hx0) + 15) / 16, ((hy1 - hy0) + 15) / 16);
        init_spatial_roi_y_v5_kernel<<<hgrid, blk, 0, stream>>>(
            src_y_ptr, src_y_stride, st->d_active_mask, st->d_temp_y, st->d_temp_w,
            hx0, hy0, hx1, hy1, w, h, st->d_work_y0, st->d_work_y1
        );

        if (st->spatial_inpaint > 0.05f) {
            int sor_iters = will_use_inv_alpha ? 5 : 10;
            for (int it = 0; it < sor_iters; ++it) {
                rb_sor_y_kernel<<<rgrid, blk, 0, stream>>>(st->d_work_y0, st->d_active_mask, r.x0, r.y0, r.x1, r.y1, w, h, 0, 1.58f);
                rb_sor_y_kernel<<<rgrid, blk, 0, stream>>>(st->d_work_y0, st->d_active_mask, r.x0, r.y0, r.x1, r.y1, w, h, 1, 1.58f);
            }
            if (!will_use_inv_alpha) {
                structure_tensor_roi_v5_kernel<<<rgrid, blk, 0, stream>>>(
                    st->d_work_y0, st->d_tx, st->d_ty, st->d_coh, r.x0, r.y0, r.x1, r.y1, w, h
                );
                for (int it = 0; it < 8; ++it) {
                    float* sp = (it % 2 == 0) ? st->d_work_y0 : st->d_work_y1;
                    float* dp = (it % 2 == 0) ? st->d_work_y1 : st->d_work_y0;
                    anisotropic_step_y_v5_kernel<<<rgrid, blk, 0, stream>>>(
                        sp, dp, st->d_active_mask, st->d_tx, st->d_ty, st->d_coh, r.x0, r.y0, r.x1, r.y1, w, h
                    );
                }
            }
        }

        // 3e. Fast Chroma UV Red-Black SOR Guide
        bool has_uv = (src_uv_ptr && output.d_uv && urw >= 4 && (uy1 - uy0) >= 4);
        if (has_uv) {
            int uhx0 = std::max(0, ux0 - 2), uhy0 = std::max(0, uy0 - 2);
            int uhx1 = std::min(uw, ux1 + 2), uhy1 = std::min(uh, uy1 + 2);
            dim3 uhgrid(((uhx1 - uhx0) + 15) / 16, ((uhy1 - uhy0) + 15) / 16);
            dim3 ugrid((urw + 15) / 16, ((uy1 - uy0) + 15) / 16);
            init_spatial_roi_uv_v5_kernel<<<uhgrid, blk, 0, stream>>>(
                src_uv_ptr, src_uv_stride, st->d_active_mask,
                st->d_temp_u, st->d_temp_v, st->d_temp_w_uv,
                uhx0, uhy0, uhx1, uhy1, uw, uh, w, h, st->d_work_u0, st->d_work_v0
            );
            int uv_iters = will_use_inv_alpha ? 5 : 10;
            for (int it = 0; it < uv_iters; ++it) {
                rb_sor_uv_kernel<<<ugrid, blk, 0, stream>>>(st->d_work_u0, st->d_work_v0, st->d_active_mask, ux0, uy0, ux1, uy1, uw, uh, w, 0, 1.50f);
                rb_sor_uv_kernel<<<ugrid, blk, 0, stream>>>(st->d_work_u0, st->d_work_v0, st->d_active_mask, ux0, uy0, ux1, uy1, uw, uh, w, 1, 1.50f);
            }
        }

        // 3f. Coherent Clone-Stamp (opaque corner BUGs only)
        int c_tx = std::max(1, (rw + kCloneTile - 1) / kCloneTile);
        int c_ty = std::max(1, (rh + kCloneTile - 1) / kCloneTile);
        bool ran_clone = false;
        if (!will_use_inv_alpha && st->clone_stamp > 0.05f && (c_tx * c_ty) <= 32768) {
            dim3 cgrid((c_tx + 15) / 16, (c_ty + 15) / 16);
            clone_stamp_search_v5_kernel<<<cgrid, blk, 0, stream>>>(
                src_y_ptr, src_y_stride, has_uv ? src_uv_ptr : nullptr, src_uv_stride,
                st->d_work_y0, has_uv ? st->d_work_u0 : nullptr, has_uv ? st->d_work_v0 : nullptr,
                st->d_active_mask, st->d_hint_mask, st->d_temp_w,
                r.x0, r.y0, r.x1, r.y1, c_tx, c_ty, w, h, st->d_clone_dx, st->d_clone_dy
            );
            clone_stamp_median_v5_kernel<<<cgrid, blk, 0, stream>>>(st->d_clone_dx, st->d_clone_dy, st->d_clone_dx_s, st->d_clone_dy_s, c_tx, c_ty);
            clone_stamp_median_v5_kernel<<<cgrid, blk, 0, stream>>>(st->d_clone_dx_s, st->d_clone_dy_s, st->d_clone_dx, st->d_clone_dy, c_tx, c_ty);
            clone_stamp_xy_blend_y_v5_kernel<<<rgrid, blk, 0, stream>>>(
                src_y_ptr, src_y_stride, st->d_active_mask, st->d_temp_w,
                st->d_clone_dx, st->d_clone_dy, st->d_work_y0,
                r.x0, r.y0, r.x1, r.y1, c_tx, c_ty, w, h, st->clone_stamp
            );
            ran_clone = true;
        }

        // 3g. Final Y Write (On-Device Beta Inverse-Alpha OR Temporal+Spatial+Clone Fusion — ZERO host sync!)
        if (will_use_inv_alpha) {
            cudaMemsetAsync(st->d_beta_acc, 0, 2 * sizeof(float), stream);
            dim3 igrid((h_ref.w + 15) / 16, (h_ref.h + 15) / 16);
            fit_deblend_beta_v5_kernel<<<igrid, blk, 0, stream>>>(
                cur.d_y, cur.y_stride, st->d_work_y0, h_ref.d_s_map, h_ref.d_cy_map,
                h_ref.x, h_ref.y, h_ref.w, h_ref.h, w, h, st->d_beta_acc
            );
            apply_inverse_alpha_y_v5_kernel<<<igrid, blk, 0, stream>>>(
                cur.d_y, cur.y_stride, output.d_y, output.y_stride,
                st->d_active_mask, st->d_work_y0, st->d_temp_y, st->d_temp_w,
                h_ref.d_s_map, h_ref.d_cy_map, st->d_beta_acc,
                h_ref.x, h_ref.y, h_ref.w, h_ref.h, w, h,
                st->strength, st->temporal_weight, st->deblend_detail, st->d_mod_count
            );
        } else {
            fuse_and_write_y_v5_kernel<<<rgrid, blk, 0, stream>>>(
                src_y_ptr, src_y_stride, output.d_y, output.y_stride,
                st->d_active_mask, st->d_work_y0, st->d_temp_y, st->d_temp_w,
                st->d_hint_gx, st->d_hint_gy, r.x0, r.y0, r.x1, r.y1, w, h,
                (int)cur.frame_index, r.est_alpha, st->strength, st->temporal_weight, st->deblend_detail,
                st->d_mod_count
            );
        }

        // 3h. Chroma UV Write + Seam Align + Async Speckle Pruning
        if (has_uv) {
            dim3 ugrid((urw + 15) / 16, ((uy1 - uy0) + 15) / 16);
            if (ran_clone) {
                clone_stamp_xy_blend_uv_v5_kernel<<<ugrid, blk, 0, stream>>>(
                    src_uv_ptr, src_uv_stride, st->d_active_mask, st->d_temp_w_uv,
                    st->d_clone_dx, st->d_clone_dy, st->d_work_u0, st->d_work_v0,
                    r.x0, r.y0, ux0, uy0, ux1, uy1, c_tx, c_ty, uw, uh, w, h, st->clone_stamp
                );
            }
            fuse_and_write_uv_v5_kernel<<<ugrid, blk, 0, stream>>>(
                src_uv_ptr, src_uv_stride, output.d_uv, output.uv_stride,
                st->d_active_mask, st->d_work_u0, st->d_work_v0,
                st->d_temp_u, st->d_temp_v, st->d_temp_w_uv,
                ux0, uy0, ux1, uy1, uw, uh, w, st->strength, st->temporal_weight
            );
        }
        if (!will_use_inv_alpha && st->seam_align > 0.05f) {
            columnwise_seam_align_y_v5_kernel<<<(rw + 127) / 128, 128, 0, stream>>>(
                output.d_y, output.y_stride, st->d_active_mask, r.x0, r.y0, r.x1, r.y1, w, h, st->seam_align
            );
        }
        if (st->self_check > 0.5f) {
            prune_diffuse_speckles_v5_kernel<<<rgrid, blk, 0, stream>>>(
                cur.d_y, cur.y_stride, output.d_y, output.y_stride,
                cur.d_uv, cur.uv_stride, output.d_uv, output.uv_stride,
                r.x0, r.y0, r.x1, r.y1, w, h
            );
        }
    }

    if (out_telemetry) {
        cudaMemcpyAsync(st->h_mod_count, st->d_mod_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        out_telemetry->pixels_modified = *st->h_mod_count;
        out_telemetry->primary_metric = (float)rois.size();
        std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                      "BugRemovalV5[active=%zu/%d vram_zc=%d]", rois.size(), num_c, st->vram_zero_copy_count);
    }
    return 0;
}

static const char* kParamsSchemaJson = R"JSON([
  {"name":"strength","label":"BUG Removal Blend Strength","type":"float","min":0.0,"max":1.5,"step":0.05,"default":1.0,"description":"Overall blend strength across detected corner BUG strokes"},
  {"name":"temporal_weight","label":"Temporal Motion Propagation","type":"float","min":0.0,"max":2.0,"step":0.1,"default":1.0,"description":"Weight of bidirectional motion-compensated clean background pixels"},
  {"name":"spatial_inpaint","label":"Red-Black SOR + Anisotropic Inpaint","type":"float","min":0.0,"max":1.0,"step":0.1,"default":1.0,"description":"Fast Red-Black SOR harmonic + structure-tensor edge-directed inpainting"},
  {"name":"deblend_detail","label":"Inverse-Alpha Detail Recovery","type":"float","min":0.0,"max":1.5,"step":0.1,"default":1.0,"description":"On-device inverse-alpha de-blending for semi-transparent network BUGs"},
  {"name":"clone_stamp","label":"Adjacent Clone-Stamp + X-Y Blend","type":"float","min":0.0,"max":1.5,"step":0.1,"default":1.0,"description":"Coherent exemplar texture cloning for opaque multi-color corner BUGs"},
  {"name":"seam_align","label":"Per-Column Vertical Seam Alignment","type":"float","min":0.0,"max":1.0,"step":0.1,"default":1.0,"description":"GPU per-column boundary luminance alignment for opaque corner BUGs"},
  {"name":"self_check","label":"Async Speckle Self-Check","type":"float","min":0.0,"max":1.0,"step":1.0,"default":1.0,"description":"On-device isolated speckle pruning preserving exact background pixels"}
])JSON";

static const char* kCompatJson = R"JSON({
  "exclusive_category": true,
  "conflicts_with": [],
  "must_precede_categories": ["sharpen"],
  "must_follow_categories": ["deinterlace"],
  "formats": ["NV12"]
})JSON";

static const VcPluginDescriptor kDescriptor = {
    VIDCLEAN_PLUGIN_ABI_VERSION_2,
    "bug_removal",
    "5.0.0",
    "High-Speed Async Batched ABI v2 Corner BUG Remover (v5.0)",
    "bug_removal",
    650,
    "ABI v2 zero-copy GPU VRAM corner BUG remover: batched multi-hint correlation, on-device inverse-alpha beta solving, Red-Black SOR harmonic + anisotropic diffusion, coherent clone-stamp, and zero mid-loop host stalls (>= 150 fps at 1080p). Banners are cleanly decoupled to banner_removal@0.1.0.",
    18,
    18,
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
    auto* st = new BugRemovalV5State();
    st->device_id       = device_id;
    st->strength        = std::max(0.0f, std::min(1.5f, parse_json_float(params_json, "strength", 1.0f)));
    st->temporal_weight = std::max(0.0f, std::min(2.0f, parse_json_float(params_json, "temporal_weight", 1.0f)));
    st->spatial_inpaint = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "spatial_inpaint", 1.0f)));
    st->deblend_detail  = std::max(0.0f, std::min(1.5f, parse_json_float(params_json, "deblend_detail", 1.0f)));
    st->clone_stamp     = std::max(0.0f, std::min(1.5f, parse_json_float(params_json, "clone_stamp", 1.0f)));
    st->seam_align      = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "seam_align", 1.0f)));
    st->self_check      = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "self_check", 1.0f)));
    parse_bug_hints(params_json, st->hints);
    return st;
}

void vidclean_plugin_reset(void* instance) {
    auto* st = static_cast<BugRemovalV5State*>(instance);
    if (!st) return;
    st->frames_seen = 0;
    for (auto& h : st->hints) h.last_strong_frame = -10000;
}

int vidclean_plugin_process_v2(void* instance, const VcProcessRequestV2* req, VcProcessTelemetry* out_telemetry) {
    if (!req) return -1;
    return process_core_v5(
        static_cast<BugRemovalV5State*>(instance),
        req->video_window, req->video_window_len, req->video_center_idx,
        req->video_output,
        reinterpret_cast<cudaStream_t>(req->cuda_stream),
        req->device_id,
        req->host_services,
        out_telemetry
    );
}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    if (!req) return -1;
    return process_core_v5(
        static_cast<BugRemovalV5State*>(instance),
        req->window, req->window_len, req->center_idx,
        req->output,
        reinterpret_cast<cudaStream_t>(req->cuda_stream),
        req->device_id,
        nullptr,
        out_telemetry
    );
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<BugRemovalV5State*>(instance);
    if (!st) return;
    free_state_buffers(st);
    delete st;
}

} // extern "C"
