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

static constexpr int kMaxBanners = 12;

struct BannerHint {
    int x = 0, y = 0, w = 0, h = 0;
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

    float strength   = 1.0f;
    float seam_align = 1.0f;
    float slide_track = 1.0f;

    std::vector<BannerHint> hints;
    std::vector<int> banner_indices;

    float*   d_corr_acc    = nullptr;
    float*   d_active_mask = nullptr;
    float*   d_work_y      = nullptr;
    float*   d_work_u      = nullptr;
    float*   d_work_v      = nullptr;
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

__global__ void stamp_banner_mask_kernel(
    const uint8_t* __restrict__ h_mask,
    int hx, int hy, int hw, int hh,
    int slide_dx, int slide_dy,
    float gate,
    float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1, int w, int h
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;
    int rx = x - (hx + slide_dx), ry = y - (hy + slide_dy);
    float m = 0.0f;
    if (h_mask && rx >= 0 && rx < hw && ry >= 0 && ry < hh) {
        m = ((float)h_mask[ry * hw + rx] * (1.0f / 255.0f)) * gate;
    }
    active_mask[y * w + x] = clampf(m, 0.0f, 1.0f);
}

// Fast vertical top-bottom linear anchor + Red-Black SOR harmonic solver for wide banners
__global__ void init_banner_y_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const float* __restrict__ active_mask,
    int x0, int y0, int x1, int y1, int w, int h,
    float* __restrict__ work_y
) {
    int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || y >= y1 || x >= w || y >= h) return;
    int idx = y * w + x;
    float orig = (float)cur_y[y * cur_stride + x];
    if (active_mask[idx] < 0.03f) { work_y[idx] = orig; return; }
    float top_v = orig, bot_v = orig;
    int d_top = 128, d_bot = 128;
    for (int s = 1; s <= 120; ++s) {
        if (y - s >= 0 && active_mask[(y - s) * w + x] < 0.05f) { top_v = (float)cur_y[(y - s) * cur_stride + x]; d_top = s; break; }
    }
    for (int s = 1; s <= 120; ++s) {
        if (y + s < h && active_mask[(y + s) * w + x] < 0.05f) { bot_v = (float)cur_y[(y + s) * cur_stride + x]; d_bot = s; break; }
    }
    float wt = 1.0f / (float)max(1, d_top);
    float wb = 1.0f / (float)max(1, d_bot);
    work_y[idx] = (top_v * wt + bot_v * wb) / (wt + wb);
}

__global__ void init_banner_uv_kernel(
    const uint8_t* __restrict__ cur_uv, int cur_uv_stride,
    const float* __restrict__ active_mask,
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
    float tu = ou, tv = ov, bu = ou, bv = ov;
    int dt = 64, db = 64;
    for (int s = 1; s <= 60; ++s) {
        if (uy - s >= 0 && active_mask[((uy - s) << 1) * w + (ux << 1)] < 0.05f) {
            tu = (float)cur_uv[(uy - s) * cur_uv_stride + (ux << 1)];
            tv = (float)cur_uv[(uy - s) * cur_uv_stride + (ux << 1) + 1];
            dt = s; break;
        }
    }
    for (int s = 1; s <= 60; ++s) {
        if (uy + s < uh && active_mask[((uy + s) << 1) * w + (ux << 1)] < 0.05f) {
            bu = (float)cur_uv[(uy + s) * cur_uv_stride + (ux << 1)];
            bv = (float)cur_uv[(uy + s) * cur_uv_stride + (ux << 1) + 1];
            db = s; break;
        }
    }
    float wt = 1.0f / (float)max(1, dt), wb = 1.0f / (float)max(1, db);
    work_u[uidx] = (tu * wt + bu * wb) / (wt + wb);
    work_v[uidx] = (tv * wt + bv * wb) / (wt + wb);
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
    if (st->d_work_y) { cudaFree(st->d_work_y); st->d_work_y = nullptr; }
    if (st->d_work_u) { cudaFree(st->d_work_u); st->d_work_u = nullptr; }
    if (st->d_work_v) { cudaFree(st->d_work_v); st->d_work_v = nullptr; }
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
    ok &= (cudaMalloc(&st->d_work_y, np * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_u, nuv * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&st->d_work_v, nuv * sizeof(float)) == cudaSuccess);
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

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    dim3 blk(16, 16);
    int active_cnt = 0;
    int uw = w >> 1, uh = h >> 1;

    for (int hi : st->banner_indices) {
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
        if (gate <= 0.02f) continue;
        active_cnt++;

        int x0 = std::max(0, bh.x + at.dx - 8), y0 = std::max(0, bh.y + at.dy - 8);
        int x1 = std::min(w, bh.x + at.dx + bh.w + 8), y1 = std::min(h, bh.y + at.dy + bh.h + 8);
        int rw = x1 - x0, rh = y1 - y0;
        if (rw < 16 || rh < 8) continue;

        dim3 rgrid((rw + 15) / 16, (rh + 15) / 16);
        stamp_banner_mask_kernel<<<rgrid, blk, 0, stream>>>(
            bh.d_mask, bh.x, bh.y, bh.w, bh.h, at.dx, at.dy, gate,
            st->d_active_mask, x0, y0, x1, y1, w, h
        );
        init_banner_y_kernel<<<rgrid, blk, 0, stream>>>(
            cur.d_y, cur.y_stride, st->d_active_mask, x0, y0, x1, y1, w, h, st->d_work_y
        );
        for (int it = 0; it < 14; ++it) {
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
                cur.d_uv, cur.uv_stride, st->d_active_mask, ux0, uy0, ux1, uy1, uw, uh, w, st->d_work_u, st->d_work_v
            );
            banner_write_uv_kernel<<<ugrid, blk, 0, stream>>>(
                cur.d_uv, cur.uv_stride, output.d_uv, output.uv_stride,
                st->d_active_mask, st->d_work_u, st->d_work_v, ux0, uy0, ux1, uy1, uw, uh, w, st->strength
            );
        }
    }

    if (out_telemetry) {
        cudaMemcpyAsync(st->h_mod_count, st->d_mod_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        out_telemetry->pixels_modified = *st->h_mod_count;
        out_telemetry->primary_metric = (float)active_cnt;
        std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                      "BannerRemoval[experimental active=%d/%zu]", active_cnt, st->banner_indices.size());
    }
    return 0;
}

static const char* kParamsSchemaJson = R"JSON([
  {"name":"strength","label":"Banner Blend Strength","type":"float","min":0.0,"max":1.0,"step":0.05,"default":1.0,"description":"Blend strength across detected wide lower-third/1/3-screen banners"},
  {"name":"slide_track","label":"Animated Slide Tracking","type":"float","min":0.0,"max":1.0,"step":1.0,"default":1.0,"description":"Track slide-in/slide-out offset paths for animated banners"},
  {"name":"seam_align","label":"Boundary Seam Alignment","type":"float","min":0.0,"max":1.0,"step":0.1,"default":1.0,"description":"Align vertical top/bottom boundary gradients across replaced banners"}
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
    st->strength    = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "strength", 1.0f)));
    st->slide_track = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "slide_track", 1.0f)));
    st->seam_align  = std::max(0.0f, std::min(1.0f, parse_json_float(params_json, "seam_align", 1.0f)));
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
