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

static constexpr int kMaxBanners = 64;

struct BannerHint {
    int x = 0, y = 0, w = 0, h = 0;
    double start_sec = -1.0;
    double end_sec   = -1.0;
    double peak_sec  = -1.0;
    std::string role;
    std::string template_kind;
    std::string mask_vram_key, gx_vram_key, gy_vram_key;
    std::string mask_path, gx_path, gy_path;
    bool mask_loaded = false;
    bool has_grad_prior = false;
    const uint8_t* d_mask = nullptr;
    const float*   d_gx   = nullptr;
    const float*   d_gy   = nullptr;
    bool owns_mask = false;
    bool owns_grad = false;
};

struct BannerRemovalState {
    int device_id = 0;
    int width = 0, height = 0;
    int frames_seen = 0;
    bool hints_bound = false;

    float strength     = 1.0f;
    float seam_align   = 1.0f;
    float slide_track  = 1.0f;
    float time_pad_sec = 6.0f;

    std::vector<BannerHint> hints;
    std::vector<int> banner_indices;

    float*   d_corr_acc    = nullptr;
    float*   d_active_mask = nullptr;
    float*   d_mask_tmp    = nullptr;
    float*   d_work_y      = nullptr;
    float*   d_work_u      = nullptr;
    float*   d_work_v      = nullptr;
    int*     d_col_ymin    = nullptr;
    int*     d_col_ymax    = nullptr;
    unsigned int* d_surround_uv_hist = nullptr;  // 32x32 UV gamut histogram of clean surround
    unsigned int* d_surround_y_stats = nullptr;  // [0]=sum_y, [1]=count_y
    unsigned int* d_excl_stats       = nullptr;  // [0]=banner_excl_cnt, [1]=total_cnt (for multi-phase banners)
    unsigned int* d_row_excl         = nullptr;  // [h] per-row banner-exclusive chroma counts (for bottom slide tracking)
    unsigned long long* d_mod_count = nullptr;
    unsigned long long* h_mod_count = nullptr;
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

double parse_json_double_range(const char* obj_start, const char* obj_end, const char* key, double fallback) {
    if (!obj_start || !obj_end || !key) return fallback;
    char pat[96];
    std::snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = std::strstr(obj_start, pat);
    if (!p || p >= obj_end) return fallback;
    p = std::strchr(p + std::strlen(pat), ':');
    if (!p || p >= obj_end) return fallback;
    p++;
    while (p < obj_end && (*p == ' ' || *p == '\t')) p++;
    if (p >= obj_end || *p == 'n') return fallback;  // null
    char* endp = nullptr;
    double v = std::strtod(p, &endp);
    return (endp && endp != p && std::isfinite(v)) ? v : fallback;
}

void parse_banner_hints(const char* json_str, std::vector<BannerHint>& out) {
    out.clear();
    if (!json_str) return;
    const char* p = std::strstr(json_str, "\"banner_hints\"");
    if (!p) p = std::strstr(json_str, "\"bug_hints\"");
    if (!p) return;
    p = std::strchr(p, '[');
    if (!p) return;
    p++;
    while (*p && out.size() < kMaxBanners) {
        const char* obj_s = std::strchr(p, '{');
        const char* arr_e = std::strchr(p, ']');
        if (!obj_s || (arr_e && arr_e < obj_s)) break;
        const char* obj_e = std::strchr(obj_s, '}');
        if (!obj_e) break;

        BannerHint h;
        h.x = parse_json_int_range(obj_s, obj_e, "x", 0);
        h.y = parse_json_int_range(obj_s, obj_e, "y", 0);
        h.w = parse_json_int_range(obj_s, obj_e, "w", 0);
        h.h = parse_json_int_range(obj_s, obj_e, "h", 0);
        h.start_sec     = parse_json_double_range(obj_s, obj_e, "start_sec", -1.0);
        h.end_sec       = parse_json_double_range(obj_s, obj_e, "end_sec",   -1.0);
        h.peak_sec      = parse_json_double_range(obj_s, obj_e, "peak_sec",  -1.0);
        h.role          = parse_json_string(obj_s, obj_e, "role");
        h.template_kind = parse_json_string(obj_s, obj_e, "template_kind");
        h.mask_vram_key = parse_json_string(obj_s, obj_e, "mask_vram_key");
        h.gx_vram_key   = parse_json_string(obj_s, obj_e, "gx_vram_key");
        h.gy_vram_key   = parse_json_string(obj_s, obj_e, "gy_vram_key");
        h.mask_path     = parse_json_string(obj_s, obj_e, "mask_path");
        h.gx_path       = parse_json_string(obj_s, obj_e, "gx_path");
        h.gy_path       = parse_json_string(obj_s, obj_e, "gy_path");
        if (h.w >= 64 && h.h >= 16) out.push_back(std::move(h));
        p = obj_e + 1;
    }
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(hi, fmaxf(lo, v));
}

__device__ __forceinline__ bool is_banner_exclusive_uv(
    uint8_t u, uint8_t v, const unsigned int* __restrict__ surround_uv_hist
) {
    float du = (float)u - 128.0f;
    float dv = (float)v - 128.0f;
    // Neutral gray/black/white pixels are checked separately via luma; only exclude chromatic banner colors here
    if (du * du + dv * dv < 15.0f * 15.0f) return false;
    int bu = ((int)u) >> 3;
    int bv = ((int)v) >> 3;
    unsigned int acc = 0;
    // Check 3x3 neighborhood in 32x32 UV bin space for tolerance to compression/lighting shifts
    for (int dv_b = -1; dv_b <= 1; ++dv_b) {
        int nbv = bv + dv_b;
        if (nbv < 0 || nbv >= 32) continue;
        for (int du_b = -1; du_b <= 1; ++du_b) {
            int nbu = bu + du_b;
            if (nbu < 0 || nbu >= 32) continue;
            acc += surround_uv_hist[nbv * 32 + nbu];
        }
    }
    return acc < 6u;
}

// 1. Sample clean surround ring strictly OUTSIDE the banner box into 32x32 UV histogram + Y mean
__global__ void build_surround_gamut_kernel(
    const uint8_t* __restrict__ cur_y, int y_stride,
    const uint8_t* __restrict__ cur_uv, int uv_stride,
    int bx0, int by0, int bx1, int by1, int w, int h,
    unsigned int* __restrict__ surround_uv_hist,
    unsigned int* __restrict__ surround_y_stats
) {
    int rx0 = max(0, bx0 - 28), ry0 = max(0, by0 - 28);
    int rx1 = min(w, bx1 + 28), ry1 = min(h, by1 + 28);
    int x = rx0 + (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int y = ry0 + (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= rx1 || y >= ry1) return;
    // Exclude banner interior + 4px safety margin around banner edges
    if (x >= bx0 - 4 && x < bx1 + 4 && y >= by0 - 4 && y < by1 + 4) return;
    uint8_t yv = cur_y[y * y_stride + x];
    atomicAdd(&surround_y_stats[0], (unsigned int)yv);
    atomicAdd(&surround_y_stats[1], 1u);
    if (cur_uv) {
        int ux = x >> 1, uy = y >> 1;
        uint8_t u = cur_uv[uy * uv_stride + (ux << 1)];
        uint8_t v = cur_uv[uy * uv_stride + (ux << 1) + 1];
        int bu = ((int)u) >> 3;
        int bv = ((int)v) >> 3;
        atomicAdd(&surround_uv_hist[bv * 32 + bu], 1u);
    }
}

// 1b. Count banner-exclusive UV pixels inside [bx0..bx1, by0..h] to detect BOTH:
//     (a) multi-phase/animated banner morphs at home [by0..by1] when Sobel NCC temporarily drops, AND
//     (b) rigid bottom slide-in / slide-out frames (dy > 0) via per-row banner-exclusive chroma projection!
__global__ void count_banner_excl_kernel(
    const uint8_t* __restrict__ cur_uv, int uv_stride,
    int bx0, int by0, int bx1, int by1, int w, int h,
    const unsigned int* __restrict__ surround_uv_hist,
    unsigned int* __restrict__ excl_stats,
    unsigned int* __restrict__ row_excl
) {
    int x = bx0 + (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int y = by0 + (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= bx1 || y >= h || x >= w) return;
    bool in_home = (y < by1);
    if (in_home) atomicAdd(&excl_stats[1], 1u);
    if (cur_uv) {
        int ux = x >> 1, uy = y >> 1;
        uint8_t u = cur_uv[uy * uv_stride + (ux << 1)];
        uint8_t v = cur_uv[uy * uv_stride + (ux << 1) + 1];
        if (is_banner_exclusive_uv(u, v, surround_uv_hist)) {
            if (in_home) atomicAdd(&excl_stats[0], 1u);
            if (row_excl) atomicAdd(&row_excl[y], 1u);
        }
    }
}

// 2. Per-column vertical span of the learned gradient mask so solid bar interiors are enclosed!
__global__ void banner_col_minmax_kernel(
    const uint8_t* __restrict__ h_mask,
    int hx, int hy, int hw, int hh, int slide_dx, int slide_dy,
    int x0, int x1, int h,
    int* __restrict__ col_ymin, int* __restrict__ col_ymax
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= x1) return;
    int rx = x - (hx + slide_dx);
    int ymin = h, ymax = -1;
    if (h_mask && rx >= 0 && rx < hw) {
        for (int ry = 0; ry < hh; ++ry) {
            if (h_mask[ry * hw + rx] > 24) {
                int fy = hy + slide_dy + ry;
                if (fy >= 0 && fy < h) {
                    if (fy < ymin) ymin = fy;
                    if (fy > ymax) ymax = fy;
                }
            }
        }
    }
    col_ymin[x] = ymin;
    col_ymax[x] = ymax;
}

// 3. Complete banner mask: gradient template + vertical rail enclosure + banner-exclusive color expansion!
__global__ void complete_banner_mask_kernel(
    const uint8_t* __restrict__ h_mask,
    int hx, int hy, int hw, int hh,
    int slide_dx, int slide_dy,
    float gate,
    const uint8_t* __restrict__ cur_y, int y_stride,
    const uint8_t* __restrict__ cur_uv, int uv_stride,
    const int* __restrict__ col_ymin, const int* __restrict__ col_ymax,
    const unsigned int* __restrict__ surround_uv_hist,
    const unsigned int* __restrict__ surround_y_stats,
    float* __restrict__ mask_out,
    int bx0, int by0, int bx1, int by1,
    int x0, int y0, int x1, int y1, int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    float m = 0.0f;
    int rx = x - (hx + slide_dx), ry = y - (hy + slide_dy);
    if (h_mask && rx >= 0 && rx < hw && ry >= 0 && ry < hh) {
        m = ((float)h_mask[ry * hw + rx] * (1.0f / 255.0f)) * gate;
    }

    // Inside the shifted banner bounding box (plus +-24px horizontal color-margin for edge slivers):
    if (x >= bx0 - 24 && x < bx1 + 24 && y >= by0 && y < by1) {
        // Horizontal bridge (±24px) over sparse text/QR gaps to get continuous vertical rail bounds
        int ymin_l = h, ymax_l = -1;
        int xs0 = max(bx0, x - 24), xs1 = min(bx1 - 1, x + 24);
        for (int xx = xs0; xx <= xs1; ++xx) {
            int cy0 = col_ymin[xx], cy1 = col_ymax[xx];
            if (cy0 <= cy1) {
                if (cy0 < ymin_l) ymin_l = cy0;
                if (cy1 > ymax_l) ymax_l = cy1;
            }
        }
        if (x >= bx0 && x < bx1 && ymin_l <= ymax_l && y >= ymin_l - 2 && y <= ymax_l + 2) {
            m = fmaxf(m, gate);
        }
        // User's color-exclusion rule: any chromatic pixel inside the banner's vertical rail band
        // (including +-24px past bx0/bx1 and +-18px vertically within [by0..by1] to catch notched
        // gradient rails like 3909s purple Devoted!) whose UV color is NOT present in the
        // surrounding video is strictly banner ink -> mask it!
        if (cur_uv && m < gate && ymin_l <= ymax_l && y >= ymin_l - 18 && y <= ymax_l + 18) {
            int ux = x >> 1, uy = y >> 1;
            uint8_t u = cur_uv[uy * uv_stride + (ux << 1)];
            uint8_t v = cur_uv[uy * uv_stride + (ux << 1) + 1];
            if (is_banner_exclusive_uv(u, v, surround_uv_hist)) {
                m = gate;
            } else {
                // Stark-white QR box outlier over darker surround
                unsigned int cnt = surround_y_stats[1];
                float mean_sy = (cnt > 0) ? ((float)surround_y_stats[0] / (float)cnt) : 128.0f;
                float du = (float)u - 128.0f, dv = (float)v - 128.0f;
                uint8_t yv = cur_y[y * y_stride + x];
                if (yv >= 218 && (du * du + dv * dv) < 14.0f * 14.0f && mean_sy < 175.0f) {
                    m = gate;
                }
            }
        }
    }
    mask_out[y * w + x] = clampf(m, 0.0f, 1.0f);
}

// 4. Dilate 3px + soft feather 2px to remove residual colored fringe at banner perimeter
__global__ void dilate_feather_mask_kernel(
    const float* __restrict__ mask_in,
    float* __restrict__ mask_out,
    int x0, int y0, int x1, int y1, int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;

    float max_core = 0.0f;
    float sum_soft = 0.0f;
    int cnt_soft = 0;
    for (int dy = -4; dy <= 4; ++dy) {
        int yy = min(h - 1, max(0, y + dy));
        for (int dx = -4; dx <= 4; ++dx) {
            int xx = min(w - 1, max(0, x + dx));
            float v = mask_in[yy * w + xx];
            if (abs(dx) <= 3 && abs(dy) <= 3) {
                if (v > max_core) max_core = v;
            }
            sum_soft += v;
            cnt_soft++;
        }
    }
    // Keep solid 1.0 inside dilated core, smooth feather on the outer 1-2px ring
    float avg_soft = (cnt_soft > 0) ? (sum_soft / (float)cnt_soft) : 0.0f;
    mask_out[y * w + x] = (max_core >= 0.5f) ? max_core : clampf(avg_soft * 1.4f, 0.0f, 1.0f);
}

// 5. Banner-color-safe outside-only vertical/horizontal anchor fill for Y (NEVER samples banner colors or orig!)
__global__ void init_banner_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ active_mask,
    const unsigned int* __restrict__ surround_uv_hist,
    int x0, int y0, int x1, int y1, int w, int h,
    float* __restrict__ work_y
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;
    int idx = y * w + x;
    float orig = (float)cur_y[y * cur_stride + x];
    if (active_mask[idx] < 0.03f) { work_y[idx] = orig; return; }

    auto is_clean_px = [&](int px, int py) -> bool {
        if (active_mask[py * w + px] >= 0.05f) return false;
        if (cur_uv) {
            int ux = px >> 1, uy = py >> 1;
            uint8_t u = cur_uv[uy * cur_uv_stride + (ux << 1)];
            uint8_t v = cur_uv[uy * cur_uv_stride + (ux << 1) + 1];
            if (is_banner_exclusive_uv(u, v, surround_uv_hist)) return false;
        }
        return true;
    };

    float top_v = 0.0f, bot_v = 0.0f;
    int d_top = 0, d_bot = 0;
    bool has_top = false, has_bot = false;
    for (int s = 1; s <= 360; ++s) {
        int py = y - s;
        if (py < 0) break;
        if (is_clean_px(x, py)) {
            // Average 3 clean rows above to suppress single-line edge noise
            float acc = (float)cur_y[py * cur_stride + x];
            int n = 1;
            for (int k = 1; k <= 2 && py - k >= 0; ++k) {
                if (is_clean_px(x, py - k)) { acc += (float)cur_y[(py - k) * cur_stride + x]; n++; }
            }
            top_v = acc / (float)n;
            d_top = s;
            has_top = true;
            break;
        }
    }
    for (int s = 1; s <= 360; ++s) {
        int py = y + s;
        if (py >= h) break;
        if (is_clean_px(x, py)) {
            float acc = (float)cur_y[py * cur_stride + x];
            int n = 1;
            for (int k = 1; k <= 2 && py + k < h; ++k) {
                if (is_clean_px(x, py + k)) { acc += (float)cur_y[(py + k) * cur_stride + x]; n++; }
            }
            bot_v = acc / (float)n;
            d_bot = s;
            has_bot = true;
            break;
        }
    }

    if (has_top && has_bot) {
        float wt = 1.0f / (float)max(1, d_top);
        float wb = 1.0f / (float)max(1, d_bot);
        work_y[idx] = (top_v * wt + bot_v * wb) / (wt + wb);
    } else if (has_top) {
        work_y[idx] = top_v;
    } else if (has_bot) {
        work_y[idx] = bot_v;
    } else {
        // Horizontal fallback if neither vertical side was clean
        float lv = orig, rv = orig;
        bool hl = false, hr = false;
        int dl = 1, dr = 1;
        for (int s = 1; s <= 360 && x - s >= 0; ++s) {
            if (is_clean_px(x - s, y)) { lv = (float)cur_y[y * cur_stride + (x - s)]; dl = s; hl = true; break; }
        }
        for (int s = 1; s <= 360 && x + s < w; ++s) {
            if (is_clean_px(x + s, y)) { rv = (float)cur_y[y * cur_stride + (x + s)]; dr = s; hr = true; break; }
        }
        if (hl && hr) work_y[idx] = (lv / dl + rv / dr) / (1.0f / dl + 1.0f / dr);
        else if (hl) work_y[idx] = lv;
        else if (hr) work_y[idx] = rv;
        else work_y[idx] = orig;
    }
}

__global__ void init_banner_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ active_mask,
    const unsigned int* __restrict__ surround_uv_hist,
    int ux0, int uy0, int ux1, int uy1, int uw, int uh, int w,
    float* __restrict__ work_u, float* __restrict__ work_v
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux >= uw || uy >= uh) return;
    int uidx = uy * uw + ux;
    float ou = (float)cur_uv[uy * cur_uv_stride + (ux << 1)];
    float ov = (float)cur_uv[uy * cur_uv_stride + (ux << 1) + 1];
    if (active_mask[(uy << 1) * w + (ux << 1)] < 0.03f) { work_u[uidx] = ou; work_v[uidx] = ov; return; }

    auto is_clean_uv = [&](int cux, int cuy) -> bool {
        if (active_mask[(cuy << 1) * w + (cux << 1)] >= 0.05f) return false;
        uint8_t u = cur_uv[cuy * cur_uv_stride + (cux << 1)];
        uint8_t v = cur_uv[cuy * cur_uv_stride + (cux << 1) + 1];
        return !is_banner_exclusive_uv(u, v, surround_uv_hist);
    };

    float tu = 128.0f, tv = 128.0f, bu = 128.0f, bv = 128.0f;
    int dt = 0, db = 0;
    bool has_t = false, has_b = false;
    for (int s = 1; s <= 180; ++s) {
        int py = uy - s;
        if (py < 0) break;
        if (is_clean_uv(ux, py)) {
            tu = (float)cur_uv[py * cur_uv_stride + (ux << 1)];
            tv = (float)cur_uv[py * cur_uv_stride + (ux << 1) + 1];
            dt = s; has_t = true; break;
        }
    }
    for (int s = 1; s <= 180; ++s) {
        int py = uy + s;
        if (py >= uh) break;
        if (is_clean_uv(ux, py)) {
            bu = (float)cur_uv[py * cur_uv_stride + (ux << 1)];
            bv = (float)cur_uv[py * cur_uv_stride + (ux << 1) + 1];
            db = s; has_b = true; break;
        }
    }
    if (has_t && has_b) {
        float wt = 1.0f / (float)max(1, dt), wb = 1.0f / (float)max(1, db);
        work_u[uidx] = (tu * wt + bu * wb) / (wt + wb);
        work_v[uidx] = (tv * wt + bv * wb) / (wt + wb);
    } else if (has_t) {
        work_u[uidx] = tu; work_v[uidx] = tv;
    } else if (has_b) {
        work_u[uidx] = bu; work_v[uidx] = bv;
    } else {
        work_u[uidx] = 128.0f; work_v[uidx] = 128.0f;
    }
}

__global__ void banner_rb_sor_uv_kernel(
    float* __restrict__ buf_u, float* __restrict__ buf_v,
    const float* __restrict__ active_mask,
    int ux0, int uy0, int ux1, int uy1, int uw, int uh, int w, int parity, float omega
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux < 1 || uy < 1 || ux >= uw - 1 || uy >= uh - 1) return;
    if (((ux + uy) & 1) != parity) return;
    if (active_mask[(uy << 1) * w + (ux << 1)] < 0.03f) return;
    int uidx = uy * uw + ux;
    float avu = 0.25f * (buf_u[uidx - 1] + buf_u[uidx + 1] + buf_u[uidx - uw] + buf_u[uidx + uw]);
    float avv = 0.25f * (buf_v[uidx - 1] + buf_v[uidx + 1] + buf_v[uidx - uw] + buf_v[uidx + uw]);
    buf_u[uidx] = clampf(buf_u[uidx] + omega * (avu - buf_u[uidx]), 16.0f, 240.0f);
    buf_v[uidx] = clampf(buf_v[uidx] + omega * (avv - buf_v[uidx]), 16.0f, 240.0f);
}

__global__ void banner_rb_sor_y_kernel(
    float* __restrict__ buf, const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1, int w, int h, int parity, float omega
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

__global__ void banner_write_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    const float* __restrict__ active_mask, const float* __restrict__ work_y,
    int x0, int y0, int x1, int y1, int w, int h, float strength,
    unsigned long long* __restrict__ mod_count
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;
    int idx = y * w + x;
    float m = active_mask[idx];
    if (m < 0.02f) return;
    float orig = (float)cur_y[y * cur_stride + x];
    float blend = clampf(m * strength, 0.0f, 1.0f);
    uint8_t out_u8 = (uint8_t)clampf(lrintf(orig * (1.0f - blend) + work_y[idx] * blend), 16.0f, 235.0f);
    dst_y[y * dst_stride + x] = out_u8;
    if (out_u8 != (uint8_t)orig) atomicAdd(mod_count, 1ULL);
}

__global__ void banner_write_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    const float* __restrict__ active_mask,
    const float* __restrict__ work_u, const float* __restrict__ work_v,
    int ux0, int uy0, int ux1, int uy1, int uw, int uh, int w, float strength
) {
    int ux = ux0 + blockIdx.x * blockDim.x + threadIdx.x;
    int uy = uy0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (ux >= ux1 || uy >= uy1 || ux >= uw || uy >= uh) return;
    float m = active_mask[(uy << 1) * w + (ux << 1)];
    if (m < 0.02f) return;
    int uidx = uy * uw + ux;
    float ou = (float)cur_uv[uy * cur_uv_stride + (ux << 1)];
    float ov = (float)cur_uv[uy * cur_uv_stride + (ux << 1) + 1];
    float blend = clampf(m * strength, 0.0f, 1.0f);
    dst_uv[uy * dst_uv_stride + (ux << 1)]     = (uint8_t)clampf(lrintf(ou * (1.0f - blend) + work_u[uidx] * blend), 16.0f, 240.0f);
    dst_uv[uy * dst_uv_stride + (ux << 1) + 1] = (uint8_t)clampf(lrintf(ov * (1.0f - blend) + work_v[uidx] * blend), 16.0f, 240.0f);
}

void free_banner_state(BannerRemovalState* st) {
    if (!st) return;
    cudaSetDevice(st->device_id);
    if (st->d_corr_acc) { cudaFree(st->d_corr_acc); st->d_corr_acc = nullptr; }
    if (st->d_active_mask) { cudaFree(st->d_active_mask); st->d_active_mask = nullptr; }
    if (st->d_mask_tmp) { cudaFree(st->d_mask_tmp); st->d_mask_tmp = nullptr; }
    if (st->d_work_y) { cudaFree(st->d_work_y); st->d_work_y = nullptr; }
    if (st->d_work_u) { cudaFree(st->d_work_u); st->d_work_u = nullptr; }
    if (st->d_work_v) { cudaFree(st->d_work_v); st->d_work_v = nullptr; }
    if (st->d_col_ymin) { cudaFree(st->d_col_ymin); st->d_col_ymin = nullptr; }
    if (st->d_col_ymax) { cudaFree(st->d_col_ymax); st->d_col_ymax = nullptr; }
    if (st->d_surround_uv_hist) { cudaFree(st->d_surround_uv_hist); st->d_surround_uv_hist = nullptr; }
    if (st->d_surround_y_stats) { cudaFree(st->d_surround_y_stats); st->d_surround_y_stats = nullptr; }
    if (st->d_excl_stats) { cudaFree(st->d_excl_stats); st->d_excl_stats = nullptr; }
    if (st->d_row_excl) { cudaFree(st->d_row_excl); st->d_row_excl = nullptr; }
    if (st->d_mod_count) { cudaFree(st->d_mod_count); st->d_mod_count = nullptr; }
    if (st->h_mod_count) { cudaFreeHost(st->h_mod_count); st->h_mod_count = nullptr; }
    for (auto& h : st->hints) {
        if (h.owns_mask && h.d_mask) cudaFree(const_cast<uint8_t*>(h.d_mask));
        if (h.owns_grad && h.d_gx)   cudaFree(const_cast<float*>(h.d_gx));
        if (h.owns_grad && h.d_gy)   cudaFree(const_cast<float*>(h.d_gy));
        h.d_mask = nullptr; h.d_gx = nullptr; h.d_gy = nullptr;
        h.owns_mask = h.owns_grad = false;
    }
    st->width = 0; st->height = 0; st->hints_bound = false;
}

bool ensure_banner_buffers(BannerRemovalState* st, int w, int h, const VcHostServicesV2* host_v2) {
    if (st->width == w && st->height == h && st->d_work_y) return true;
    free_banner_state(st);
    cudaSetDevice(st->device_id);
    size_t np = (size_t)w * (size_t)h;
    size_t nuv = (size_t)(w >> 1) * (size_t)(h >> 1);
    bool ok = true;
    ok &= (cudaMalloc(&st->d_corr_acc, 4 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_active_mask, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mask_tmp, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_y, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_u, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_v, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_col_ymin, (size_t)w * sizeof(int)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_col_ymax, (size_t)w * sizeof(int)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_surround_uv_hist, 1024 * sizeof(unsigned int)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_surround_y_stats, 2 * sizeof(unsigned int)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_excl_stats, 2 * sizeof(unsigned int)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_row_excl, (size_t)h * sizeof(unsigned int)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_mod_count, sizeof(unsigned long long)) == cudaSuccess);
    ok &= (cudaHostAlloc(&st->h_mod_count, sizeof(unsigned long long), cudaHostAllocDefault) == cudaSuccess);
    if (!ok) { free_banner_state(st); return false; }

    st->banner_indices.clear();
    for (int hi = 0; hi < (int)st->hints.size(); ++hi) {
        auto& hint = st->hints[hi];
        bool is_banner = (hint.role == "banner" ||
                          hint.template_kind == "banner_experimental" ||
                          hint.w >= (int)(w * 0.30f));
        if (!is_banner) continue;

        size_t expected = (size_t)hint.w * (size_t)hint.h;
        auto try_blob = [&](const std::string& key, size_t req_bytes) -> const void* {
            if (!host_v2 || !host_v2->get_vram_blob || key.empty()) return nullptr;
            VcGpuBlobView bv{};
            if (host_v2->get_vram_blob(host_v2->blob_ctx, key.c_str(), st->device_id, &bv) &&
                bv.d_ptr && bv.byte_size >= req_bytes) return bv.d_ptr;
            return nullptr;
        };
        if (const void* dp = try_blob(hint.mask_vram_key, expected)) {
            hint.d_mask = static_cast<const uint8_t*>(dp); hint.owns_mask = false; hint.mask_loaded = true;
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
            hint.d_gx = static_cast<const float*>(dgx); hint.d_gy = static_cast<const float*>(dgy);
            hint.owns_grad = false; hint.has_grad_prior = true;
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
        st->banner_indices.push_back(hi);
    }
    st->width = w; st->height = h; st->hints_bound = true;
    return true;
}

int process_banner_core(
    BannerRemovalState* st,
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
    if (!ensure_banner_buffers(st, w, h, host_v2)) return -2;

    cudaMemcpy2DAsync(output.d_y, output.y_stride, cur.d_y, cur.y_stride, w, h, cudaMemcpyDeviceToDevice, stream);
    if (cur.d_uv && output.d_uv) {
        cudaMemcpy2DAsync(output.d_uv, output.uv_stride, cur.d_uv, cur.uv_stride, w, h / 2, cudaMemcpyDeviceToDevice, stream);
    }
    st->frames_seen++;

    if (st->strength <= 0.01f || st->banner_indices.empty()) {
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                          "BannerRemoval[experimental passthrough banners=%zu]", st->banner_indices.size());
        }
        return 0;
    }

    // Fast PTS time-window pre-filter: bypass ALL Sobel/NCC locate + inpaint work when cur.pts_sec
    // is outside every banner's detected [start_sec - pad, end_sec + pad] window!
    // Un-timed hints (start_sec < 0 and peak_sec < 0) always evaluate for backwards compatibility.
    const double cur_pts = cur.pts_sec;
    const double pad = (double)st->time_pad_sec;
    auto in_time_window = [&](const BannerHint& bh) -> bool {
        if (cur_pts < 0.0) return true;
        if (bh.start_sec >= 0.0 && bh.end_sec > bh.start_sec) {
            return (cur_pts >= (bh.start_sec - pad)) && (cur_pts <= (bh.end_sec + pad));
        }
        if (bh.peak_sec >= 0.0) {
            return (cur_pts >= (bh.peak_sec - 14.0 - pad)) && (cur_pts <= (bh.peak_sec + 14.0 + pad));
        }
        return true;
    };

    int due_indices[kMaxBanners];
    int due_cnt = 0;
    for (int hi : st->banner_indices) {
        if (due_cnt < kMaxBanners && in_time_window(st->hints[hi])) {
            due_indices[due_cnt++] = hi;
        }
    }
    if (due_cnt == 0) {
        // Zero-cost async VRAM bypass (no Sobel, no NCC locate, no cudaStreamSynchronize!)
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                          "BannerRemoval[time-bypass pts=%.1fs banners=%zu]", cur_pts, st->banner_indices.size());
        }
        return 0;
    }

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    dim3 blk(16, 16);
    int active_cnt = 0;
    int uw = w >> 1, uh = h >> 1;

    for (int di = 0; di < due_cnt; ++di) {
        int hi = due_indices[di];
        const auto& bh = st->hints[hi];
        vidclean::logo::Location at{1.0f, 0, 0};
        if (bh.has_grad_prior && bh.d_gx && bh.d_gy) {
            const vidclean::logo::Template tpl{bh.d_mask, bh.d_gx, bh.d_gy, bh.x, bh.y, bh.w, bh.h};
            if (st->slide_track > 0.5f) {
                at = vidclean::logo::locate(cur.d_y, cur.y_stride, w, h, tpl, st->d_corr_acc, stream);
            } else {
                at.corr = vidclean::logo::match(cur.d_y, cur.y_stride, w, h, tpl, 0, 0, st->d_corr_acc, stream);
            }
        }
        float gate = vidclean::logo::strength(at.corr);
        int bx0 = std::max(0, bh.x + at.dx);
        int by0 = std::max(0, bh.y + at.dy);
        int bx1 = std::min(w, bh.x + at.dx + bh.w);
        int by1 = std::min(h, bh.y + at.dy + bh.h);
        int x0 = std::max(0, bx0 - 28), y0 = std::max(0, by0 - 12);
        int x1 = std::min(w, bx1 + 28), y1 = std::min(h, by1 + 12);
        int rw = x1 - x0, rh = y1 - y0;
        if (rw < 16 || rh < 8) continue;

        // 1. Sample clean surround color gamut strictly outside the banner box
        cudaMemsetAsync(st->d_surround_uv_hist, 0, 1024 * sizeof(unsigned int), stream);
        cudaMemsetAsync(st->d_surround_y_stats, 0, 2 * sizeof(unsigned int), stream);
        int srx0 = std::max(0, bx0 - 28), sry0 = std::max(0, by0 - 28);
        int srx1 = std::min(w, bx1 + 28), sry1 = std::min(h, by1 + 28);
        dim3 sgrid((((srx1 - srx0) / 2 + 1) + 15) / 16, (((sry1 - sry0) / 2 + 1) + 15) / 16);
        build_surround_gamut_kernel<<<sgrid, blk, 0, stream>>>(
            cur.d_y, cur.y_stride, cur.d_uv, cur.uv_stride,
            bx0, by0, bx1, by1, w, h,
            st->d_surround_uv_hist, st->d_surround_y_stats
        );

        // 1b. Multi-phase morph + Color-guided bottom slide-in/slide-out tracking:
        //     If Sobel template NCC dropped (e.g., banner morphed into another graphic/color phase
        //     OR is sliding up/down from the bottom edge y=h where coarse dy steps miss), project
        //     banner-exclusive UV pixels per row across [by0..h]:
        //       - Home multi-phase: excl_frac >= 0.18 inside [by0..by1] -> gate = 1.0 at dy = 0.
        //       - Bottom slide (slide_track > 0.5): find topmost contiguous run (>= 4 sampled rows)
        //         with row_excl_frac >= 0.14 -> rigid mask translation at.dy = max(0, y_top - bh.y - 24)!
        if (gate <= 0.02f && cur.d_uv) {
            cudaMemsetAsync(st->d_excl_stats, 0, 2 * sizeof(unsigned int), stream);
            int scan_h = std::max(0, h - by0);
            if (scan_h > 0) {
                cudaMemsetAsync(st->d_row_excl + by0, 0, (size_t)scan_h * sizeof(unsigned int), stream);
                dim3 egrid((((bx1 - bx0) / 2 + 1) + 15) / 16, ((scan_h / 2 + 1) + 15) / 16);
                count_banner_excl_kernel<<<egrid, blk, 0, stream>>>(
                    cur.d_uv, cur.uv_stride, bx0, by0, bx1, by1, w, h,
                    st->d_surround_uv_hist, st->d_excl_stats, st->d_row_excl
                );
                unsigned int h_es[2] = {0u, 0u};
                cudaMemcpyAsync(h_es, st->d_excl_stats, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
                std::vector<unsigned int> h_rows((size_t)scan_h, 0u);
                if (st->slide_track > 0.5f) {
                    cudaMemcpyAsync(h_rows.data(), st->d_row_excl + by0, (size_t)scan_h * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
                }
                cudaStreamSynchronize(stream);
                float excl_frac = (h_es[1] > 0u) ? ((float)h_es[0] / (float)h_es[1]) : 0.0f;
                if (excl_frac >= 0.18f) {
                    gate = 1.0f;
                } else if (st->slide_track > 0.5f) {
                    int row_samples = std::max(1, (bx1 - bx0) / 2);
                    unsigned int row_min = (unsigned int)std::max(12, (int)(0.14f * (float)row_samples));
                    int run = 0, run_start = -1, found_y_top = -1;
                    for (int ry = 0; ry < scan_h; ry += 2) {
                        if (h_rows[ry] >= row_min) {
                            if (run == 0) run_start = by0 + ry;
                            run++;
                            if (run >= 3) { found_y_top = run_start; break; }
                        } else {
                            run = 0;
                        }
                    }
                    if (found_y_top >= 0 && found_y_top < h - 4) {
                        int new_dy = std::max(0, found_y_top - bh.y - 24);
                        at.dx = 0;
                        at.dy = new_dy;
                        gate = 1.0f;
                        bx0 = std::max(0, bh.x);
                        by0 = std::max(0, bh.y + at.dy);
                        bx1 = std::min(w, bh.x + bh.w);
                        by1 = std::min(h, bh.y + at.dy + bh.h);
                        x0 = std::max(0, bx0 - 28); y0 = std::max(0, by0 - 12);
                        x1 = std::min(w, bx1 + 28); y1 = std::min(h, by1 + 12);
                        rw = x1 - x0; rh = y1 - y0;
                        if (rw < 16 || rh < 8) continue;
                    }
                }
            }
        }
        if (gate <= 0.02f) continue;
        active_cnt++;

        // 2. Compute per-column vertical rail bounds of the learned banner mask
        dim3 cgrid((rw + 127) / 128);
        banner_col_minmax_kernel<<<cgrid, 128, 0, stream>>>(
            bh.d_mask, bh.x, bh.y, bh.w, bh.h, at.dx, at.dy,
            x0, x1, h, st->d_col_ymin, st->d_col_ymax
        );

        // 3. Complete banner mask (solid bar interior + banner-exclusive colors + QR box) + dilate/feather
        dim3 rgrid((rw + 15) / 16, (rh + 15) / 16);
        complete_banner_mask_kernel<<<rgrid, blk, 0, stream>>>(
            bh.d_mask, bh.x, bh.y, bh.w, bh.h, at.dx, at.dy, gate,
            cur.d_y, cur.y_stride, cur.d_uv, cur.uv_stride,
            st->d_col_ymin, st->d_col_ymax,
            st->d_surround_uv_hist, st->d_surround_y_stats,
            st->d_mask_tmp, bx0, by0, bx1, by1, x0, y0, x1, y1, w, h
        );
        dilate_feather_mask_kernel<<<rgrid, blk, 0, stream>>>(
            st->d_mask_tmp, st->d_active_mask, x0, y0, x1, y1, w, h
        );

        // 4. Banner-color-safe outside-only luma fill + Red-Black SOR harmonic blend
        init_banner_y_kernel<<<rgrid, blk, 0, stream>>>(
            cur.d_y, cur.y_stride, cur.d_uv, cur.uv_stride,
            st->d_active_mask, st->d_surround_uv_hist,
            x0, y0, x1, y1, w, h, st->d_work_y
        );
        for (int it = 0; it < 16; ++it) {
            banner_rb_sor_y_kernel<<<rgrid, blk, 0, stream>>>(st->d_work_y, st->d_active_mask, x0, y0, x1, y1, w, h, 0, 1.55f);
            banner_rb_sor_y_kernel<<<rgrid, blk, 0, stream>>>(st->d_work_y, st->d_active_mask, x0, y0, x1, y1, w, h, 1, 1.55f);
        }
        banner_write_y_kernel<<<rgrid, blk, 0, stream>>>(
            cur.d_y, cur.y_stride, output.d_y, output.y_stride,
            st->d_active_mask, st->d_work_y, x0, y0, x1, y1, w, h, st->strength, st->d_mod_count
        );
        if (cur.d_uv && output.d_uv) {
            int ux0 = x0 >> 1, uy0 = y0 >> 1;
            int ux1 = std::min(uw, (x1 + 1) >> 1), uy1 = std::min(uh, (y1 + 1) >> 1);
            dim3 ugrid(((ux1 - ux0) + 15) / 16, ((uy1 - uy0) + 15) / 16);
            init_banner_uv_kernel<<<ugrid, blk, 0, stream>>>(
                cur.d_uv, cur.uv_stride, st->d_active_mask, st->d_surround_uv_hist,
                ux0, uy0, ux1, uy1, uw, uh, w, st->d_work_u, st->d_work_v
            );
            for (int it = 0; it < 10; ++it) {
                banner_rb_sor_uv_kernel<<<ugrid, blk, 0, stream>>>(st->d_work_u, st->d_work_v, st->d_active_mask, ux0, uy0, ux1, uy1, uw, uh, w, 0, 1.45f);
                banner_rb_sor_uv_kernel<<<ugrid, blk, 0, stream>>>(st->d_work_u, st->d_work_v, st->d_active_mask, ux0, uy0, ux1, uy1, uw, uh, w, 1, 1.45f);
            }
            banner_write_uv_kernel<<<ugrid, blk, 0, stream>>>(
                cur.d_uv, cur.uv_stride, output.d_uv, output.uv_stride,
                st->d_active_mask, st->d_work_u, st->d_work_v, ux0, uy0, ux1, uy1, uw, uh, w, st->strength
            );
        }
    }

    if (out_telemetry) {
        if (active_cnt > 0) {
            cudaMemcpyAsync(st->h_mod_count, st->d_mod_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            out_telemetry->pixels_modified = *st->h_mod_count;
        } else {
            out_telemetry->pixels_modified = 0;
        }
        out_telemetry->primary_metric = (float)active_cnt;
        std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                      "BannerRemoval[experimental active=%d/%zu checked=%d]", active_cnt, st->banner_indices.size(), due_cnt);
    }
    return 0;
}

static const char* kParamsSchemaJson = R"JSON([
  {"name":"strength","label":"Banner Blend Strength","type":"float","min":0.0,"max":1.0,"step":0.05,"default":1.0,"description":"Blend strength across detected wide lower-third/1/3-screen banners"},
  {"name":"slide_track","label":"Animated Slide Tracking","type":"float","min":0.0,"max":1.0,"step":1.0,"default":1.0,"description":"Track slide-in/slide-out offset paths for animated banners"},
  {"name":"seam_align","label":"Boundary Seam Alignment","type":"float","min":0.0,"max":1.0,"step":0.1,"default":1.0,"description":"Align vertical top/bottom boundary gradients across replaced banners"},
  {"name":"time_pad_sec","label":"Time-Window Guard Pad (s)","type":"float","min":0.0,"max":15.0,"step":0.5,"default":6.0,"description":"Bypass banner processing outside detected [start_sec - pad, end_sec + pad] windows"}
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
    "banner_removal",
    "0.1.0",
    "Experimental Wide Lower-Third & 1/3-Screen Banner Remover (v0.1 Experimental)",
    "banner_removal",
    660,
    "Standalone experimental ABI v2 plugin decoupled from corner bug_removal. Handles wide lower-third and 1/3-screen promo banners with zero impact on corner BUG speed or accuracy.",
    8,
    8,
    1,
    kParamsSchemaJson,
    kCompatJson
};

} // namespace

extern "C" {

const VcPluginDescriptor* vidclean_plugin_describe(void) { return &kDescriptor; }

void* vidclean_plugin_create(int device_id, const char* params_json) {
    auto* st = new BannerRemovalState();
    st->device_id   = device_id;
    st->strength     = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "strength", 1.0f)));
    st->slide_track  = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "slide_track", 1.0f)));
    st->seam_align   = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "seam_align", 1.0f)));
    st->time_pad_sec = std::max(0.0f, std::min(15.0f, parse_json_float(params_json, "time_pad_sec", 6.0f)));
    parse_banner_hints(params_json, st->hints);
    return st;
}

void vidclean_plugin_reset(void* instance) {
    auto* st = static_cast<BannerRemovalState*>(instance);
    if (st) st->frames_seen = 0;
}

int vidclean_plugin_process_v2(void* instance, const VcProcessRequestV2* req, VcProcessTelemetry* out_telemetry) {
    if (!req) return -1;
    return process_banner_core(
        static_cast<BannerRemovalState*>(instance),
        req->video_window, req->video_window_len, req->video_center_idx,
        req->video_output,
        reinterpret_cast<cudaStream_t>(req->cuda_stream),
        req->device_id, req->host_services, out_telemetry
    );
}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    if (!req) return -1;
    return process_banner_core(
        static_cast<BannerRemovalState*>(instance),
        req->window, req->window_len, req->center_idx,
        req->output,
        reinterpret_cast<cudaStream_t>(req->cuda_stream),
        req->device_id, nullptr, out_telemetry
    );
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<BannerRemovalState*>(instance);
    if (!st) return;
    free_banner_state(st);
    delete st;
}

} // extern "C"
