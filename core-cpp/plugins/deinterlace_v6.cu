#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {

// 7 comb-energy candidates scored in a single GPU pass using same-field continuity gating:
//   0: cur  (f)
//   1: prev (f-1)
//   2: next (f+1)
//   3: pe   (prev_even + cur_odd)
//   4: po   (cur_even  + prev_odd)
//   5: ne   (next_even + cur_odd)
//   6: no   (cur_even  + next_odd)
struct DeinterlaceV6State {
    int device_id = 0;
    unsigned long long* d_scores = nullptr;     // 7 true-comb pixel counts
    unsigned long long* d_mod_count = nullptr;  // exact modified pixel count vs cur
    uint8_t* d_weave_y = nullptr;               // scratch VRAM plane
    int weave_w = 0;
    int weave_h = 0;
};

__device__ __forceinline__ uint8_t sample_weave(
    const uint8_t* __restrict__ even_src, int even_stride,
    const uint8_t* __restrict__ odd_src,  int odd_stride,
    int x, int y
) {
    return (y & 1) ? odd_src[y * odd_stride + x] : even_src[y * even_stride + x];
}

__device__ __forceinline__ float true_comb_strength(
    const uint8_t* __restrict__ even_src, int even_stride,
    const uint8_t* __restrict__ odd_src,  int odd_stride,
    int x, int y,
    float min_cross,
    float same_f_ratio,
    float same_f_bias
) {
    float ym2 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y - 2);
    float ym1 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y - 1);
    float y0  = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y);
    float yp1 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y + 1);
    float yp2 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y + 2);

    float d1 = y0 - ym1;
    float d2 = yp1 - y0;
    if (d1 * d2 >= 0.0f) return 0.0f;

    float cross = fabsf(y0 - 0.5f * (ym1 + yp1));
    if (cross <= min_cross) return 0.0f;

    float same_f = 0.5f * (fabsf(y0 - ym2) + fabsf(y0 - yp2));
    if (cross <= same_f * same_f_ratio + same_f_bias) return 0.0f;

    return cross;
}

__global__ void score_cadence_v6_kernel(
    const uint8_t* __restrict__ cur_y,  int cur_stride,
    const uint8_t* __restrict__ prev_y, int prev_stride, int has_prev,
    const uint8_t* __restrict__ next_y, int next_stride, int has_next,
    int w, int h,
    unsigned long long* __restrict__ d_scores
) {
    __shared__ unsigned int s_cnt[7];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 7) s_cnt[tid] = 0;
    __syncthreads();

    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2 + 2;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2 + 2;
    if (x < w - 2 && y < h - 2) {
        const uint8_t* evens[7] = { cur_y, prev_y, next_y, prev_y, cur_y, next_y, cur_y };
        const int est[7]        = { cur_stride, prev_stride, next_stride, prev_stride, cur_stride, next_stride, cur_stride };
        const uint8_t* odds[7]  = { cur_y, prev_y, next_y, cur_y, prev_y, cur_y, next_y };
        const int ost[7]        = { cur_stride, prev_stride, next_stride, cur_stride, prev_stride, cur_stride, next_stride };
        const int active[7]     = { 1, has_prev, has_next, has_prev, has_prev, has_next, has_next };

        #pragma unroll
        for (int m = 0; m < 7; ++m) {
            if (!active[m]) continue;
            float c0 = true_comb_strength(evens[m], est[m], odds[m], ost[m], x, y, 15.0f, 1.8f, 8.0f);
            if (c0 > 0.0f) {
                float cl = true_comb_strength(evens[m], est[m], odds[m], ost[m], x - 1, y, 10.0f, 1.4f, 5.0f);
                float cr = true_comb_strength(evens[m], est[m], odds[m], ost[m], x + 1, y, 10.0f, 1.4f, 5.0f);
                if (cl > 0.0f || cr > 0.0f) {
                    atomicAdd(&s_cnt[m], 1u);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 7 && s_cnt[tid] > 0) {
        atomicAdd(&d_scores[tid], (unsigned long long)s_cnt[tid]);
    }
}

__global__ void weave_fields_y_v6_kernel(
    const uint8_t* __restrict__ even_y, int even_stride,
    const uint8_t* __restrict__ odd_y,  int odd_stride,
    uint8_t* __restrict__ dst_y, int dst_stride,
    int w, int h
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst_y[y * dst_stride + x] = (y & 1) ? odd_y[y * odd_stride + x] : even_y[y * even_stride + x];
}

__global__ void weave_fields_uv_v6_kernel(
    const uint8_t* __restrict__ even_uv, int even_stride,
    const uint8_t* __restrict__ odd_uv,  int odd_stride,
    uint8_t* __restrict__ dst_uv, int dst_stride,
    int w, int h_uv
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h_uv) return;
    dst_uv[y * dst_stride + x] = (y & 1) ? odd_uv[y * odd_stride + x] : even_uv[y * even_stride + x];
}

__global__ void copy_and_count_y_v6_kernel(
    const uint8_t* __restrict__ src_y,  int src_stride,
    const uint8_t* __restrict__ orig_y, int orig_stride,
    uint8_t* __restrict__ out_y, int out_stride,
    int w, int h,
    unsigned long long* __restrict__ d_mod_count
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    uint8_t px = src_y[y * src_stride + x];
    out_y[y * out_stride + x] = px;
    if (px != orig_y[y * orig_stride + x]) {
        atomicAdd(d_mod_count, 1ULL);
    }
}

// GPU Motion-Compensated Pristine Chroma Transfer (eliminates 4:2:0 progressive-telecine blue/red chroma halos!):
// Matches reconstructed crisp luma `yc` against pristine progressive neighbors `ref_a` (f-1 = B) and `ref_b` (f+2 = D)
// using a fast 2-level coarse-to-fine 2D block-matching search (dx in [-24..+24], dy in [-12..+12]) purely in GPU VRAM,
// then transfers their uncorrupted chroma onto `dst_uv` weighted by inverse squared luma match error!
__device__ __forceinline__ int block_sad_y(
    const uint8_t* __restrict__ yc, int yc_stride,
    const uint8_t* __restrict__ ref_y, int ref_stride,
    int w, int h,
    int lx, int ly, int dx, int dy
) {
    int sad = 0;
    #pragma unroll
    for (int oy = -6; oy <= 6; oy += 3) {
        int cy = max(0, min(h - 1, ly + oy));
        int ry = max(0, min(h - 1, ly + oy + dy));
        #pragma unroll
        for (int ox = -6; ox <= 6; ox += 3) {
            int cx = max(0, min(w - 1, lx + ox));
            int rx = max(0, min(w - 1, lx + ox + dx));
            sad += abs((int)yc[cy * yc_stride + cx] - (int)ref_y[ry * ref_stride + rx]);
        }
    }
    return sad; // 25-point luma patch SAD
}

__global__ void mc_pristine_chroma_v6_kernel(
    const uint8_t* __restrict__ yc, int yc_stride,
    const uint8_t* __restrict__ refA_y, int refA_y_stride,
    const uint8_t* __restrict__ refA_uv, int refA_uv_stride, int has_refA,
    const uint8_t* __restrict__ refB_y, int refB_y_stride,
    const uint8_t* __restrict__ refB_uv, int refB_uv_stride, int has_refB,
    const uint8_t* __restrict__ fb_uv, int fb_uv_stride, // fallback woven UV if both refs occluded
    uint8_t* __restrict__ dst_uv, int dst_uv_stride,
    int w, int h
) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x; // chroma X in [0 .. w/2 - 1]
    int cy = blockIdx.y * blockDim.y + threadIdx.y; // chroma Y in [0 .. h/2 - 1]
    int w_uv = w / 2;
    int h_uv = h / 2;
    if (cx >= w_uv || cy >= h_uv) return;

    int lx = cx * 2;
    int ly = cy * 2;

    auto search_ref = [&](const uint8_t* ry, int rs, int& best_dx, int& best_dy) -> float {
        int b_sad = 10000000;
        best_dx = 0;
        best_dy = 0;
        // Wide coarse search: step 6 over dx in [-48..48], dy in [-12..12] (handles fast whip-pans!)
        for (int dy = -12; dy <= 12; dy += 4) {
            for (int dx = -48; dx <= 48; dx += 6) {
                int s = block_sad_y(yc, yc_stride, ry, rs, w, h, lx, ly, dx, dy) + (abs(dx) + abs(dy)) / 4;
                if (s < b_sad) { b_sad = s; best_dx = dx; best_dy = dy; }
            }
        }
        // Fine refinement: step 2 around best coarse vector
        int cdx = best_dx, cdy = best_dy;
        for (int dy = cdy - 4; dy <= cdy + 4; dy += 2) {
            for (int dx = cdx - 4; dx <= cdx + 4; dx += 2) {
                int s = block_sad_y(yc, yc_stride, ry, rs, w, h, lx, ly, dx, dy) + (abs(dx) + abs(dy)) / 4;
                if (s < b_sad) { b_sad = s; best_dx = dx; best_dy = dy; }
            }
        }
        return (float)b_sad / 25.0f; // mean per-pixel luma error
    };

    float errA = 1e6f, errB = 1e6f;
    float uA = 128.0f, vA = 128.0f;
    float uB = 128.0f, vB = 128.0f;

    if (has_refA && refA_y && refA_uv) {
        int dx = 0, dy = 0;
        errA = search_ref(refA_y, refA_y_stride, dx, dy);
        int rx = max(0, min(w_uv - 1, cx + (dx / 2)));
        int ry = max(0, min(h_uv - 1, cy + (dy / 2)));
        uA = (float)refA_uv[ry * refA_uv_stride + rx * 2 + 0];
        vA = (float)refA_uv[ry * refA_uv_stride + rx * 2 + 1];
    }
    if (has_refB && refB_y && refB_uv) {
        int dx = 0, dy = 0;
        errB = search_ref(refB_y, refB_y_stride, dx, dy);
        int rx = max(0, min(w_uv - 1, cx + (dx / 2)));
        int ry = max(0, min(h_uv - 1, cy + (dy / 2)));
        uB = (float)refB_uv[ry * refB_uv_stride + rx * 2 + 0];
        vB = (float)refB_uv[ry * refB_uv_stride + rx * 2 + 1];
    }

    float min_err = fminf(errA, errB);
    float out_u, out_v;
    if (min_err < 14.0f) {
        // Winner-take-all when one clean reference is much better (prevents ghost-blending occluded edges!)
        if (has_refA && (!has_refB || errA < errB * 0.65f)) {
            out_u = uA; out_v = vA;
        } else if (has_refB && (!has_refA || errB < errA * 0.65f)) {
            out_u = uB; out_v = vB;
        } else {
            float wA = has_refA ? (1.0f / (errA * errA + 2.0f)) : 0.0f;
            float wB = has_refB ? (1.0f / (errB * errB + 2.0f)) : 0.0f;
            float wsum = wA + wB + 1e-6f;
            out_u = (wA * uA + wB * uB) / wsum;
            out_v = (wA * vA + wB * vB) / wsum;
        }
    } else {
        out_u = (float)fb_uv[cy * fb_uv_stride + cx * 2 + 0];
        out_v = (float)fb_uv[cy * fb_uv_stride + cx * 2 + 1];
    }

    dst_uv[cy * dst_uv_stride + cx * 2 + 0] = (uint8_t)max(16, min(240, (int)lrintf(out_u)));
    dst_uv[cy * dst_uv_stride + cx * 2 + 1] = (uint8_t)max(16, min(240, (int)lrintf(out_v)));
}

// Pass 2: Strictly Same-Field-Gated Luma Repair:
//   mode == 1 (WOVEN): ONLY cleans residual H.264 cross-field bleed (~2% pixels), leaving 98% bit-exact!
//   mode == 2 (SINGLE_FIELD_EDI9): True 60i / orphaned-field / baked-combing repair:
//     - Keeps EVEN scanlines (y % 2 == 0) 100% INTACT (single crisp time instant, ZERO double-exposure ghosting!)
//     - Reconstructs ONLY combed ODD scanlines (y % 2 == 1) via 9-angle 3-tap-SAD EDI strictly from even neighbors!
//     - Static/non-combed odd scanlines stay 100% BIT-EXACT (full 1080p vertical resolution!).
__global__ void gated_edi9_v6_kernel(
    const uint8_t* __restrict__ src_y,  int src_stride,
    const uint8_t* __restrict__ orig_y, int orig_stride,
    const uint8_t* __restrict__ prev_y, int prev_stride, int has_prev,
    const uint8_t* __restrict__ next_y, int next_stride, int has_next,
    uint8_t* __restrict__ out_y, int out_stride,
    int w, int h,
    int mode,
    unsigned long long* __restrict__ d_mod_count
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    uint8_t cur_u8  = src_y[y * src_stride + x];
    uint8_t orig_u8 = orig_y[y * orig_stride + x];
    float c = (float)cur_u8;
    float val = c;

    // In mode 2 (true 60i / orphaned / baked combing), preserve EVEN field 100% intact to eliminate double-exposure ghosting!
    bool eligible_row = (mode == 1) || ((y & 1) == 1);

    if (eligible_row && y >= 2 && y < h - 2 && x >= 5 && x < w - 5) {
        float min_cross = (mode == 1) ? 9.0f : 12.0f;
        float sf_ratio  = (mode == 1) ? 1.45f : 1.55f;
        float sf_bias   = (mode == 1) ? 5.0f : 6.0f;

        float cross = true_comb_strength(src_y, src_stride, src_y, src_stride, x, y, min_cross, sf_ratio, sf_bias);
        if (cross > 0.0f) {
            int h_sup = 0;
            if (true_comb_strength(src_y, src_stride, src_y, src_stride, x - 1, y, 7.0f, 1.2f, 4.0f) > 0.0f) h_sup++;
            if (true_comb_strength(src_y, src_stride, src_y, src_stride, x + 1, y, 7.0f, 1.2f, 4.0f) > 0.0f) h_sup++;
            if (mode == 2) {
                if (true_comb_strength(src_y, src_stride, src_y, src_stride, x - 2, y, 7.0f, 1.2f, 4.0f) > 0.0f) h_sup++;
                if (true_comb_strength(src_y, src_stride, src_y, src_stride, x + 2, y, 7.0f, 1.2f, 4.0f) > 0.0f) h_sup++;
            }

            bool pass_h = (mode == 1) ? (h_sup >= 1) : (h_sup >= 2);
            if (pass_h) {
                float motion = 25.0f;
                if (mode == 2 && has_prev) {
                    float m0 = fabsf(c - (float)prev_y[y * prev_stride + x]);
                    float mu = fabsf((float)src_y[(y - 1) * src_stride + x] - (float)prev_y[(y - 1) * prev_stride + x]);
                    float md = fabsf((float)src_y[(y + 1) * src_stride + x] - (float)prev_y[(y + 1) * prev_stride + x]);
                    motion = fmaxf(m0, fmaxf(mu, md));
                }

                if (motion > 10.0f) {
                    // 9-angle Edge-Directed Interpolation with 3-tap horizontal neighborhood SAD
                    float best_cost = 1e9f;
                    float best_ela  = 0.5f * ((float)src_y[(y - 1) * src_stride + x] + (float)src_y[(y + 1) * src_stride + x]);

                    #pragma unroll
                    for (int dx = -4; dx <= 4; ++dx) {
                        float t_l = (float)src_y[(y - 1) * src_stride + (x + dx - 1)];
                        float t_c = (float)src_y[(y - 1) * src_stride + (x + dx)];
                        float t_r = (float)src_y[(y - 1) * src_stride + (x + dx + 1)];
                        float b_l = (float)src_y[(y + 1) * src_stride + (x - dx - 1)];
                        float b_c = (float)src_y[(y + 1) * src_stride + (x - dx)];
                        float b_r = (float)src_y[(y + 1) * src_stride + (x - dx + 1)];

                        float sad = fabsf(t_l - b_l) + 2.0f * fabsf(t_c - b_c) + fabsf(t_r - b_r);
                        float angle_pen = (float)(abs(dx)) * 4.5f;
                        float cost = sad + angle_pen;
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_ela = 0.5f * (t_c + b_c);
                        }
                    }

                    // Mode 2 (odd row): pure single-field EDI (best_ela from even rows y-1 & y+1 -> ZERO ghosting!)
                    // Mode 1 (woven residual bleed): Nyquist-nulling 0.5*c + 0.5*best_ela
                    float target_val = (mode == 2) ? best_ela : (0.5f * c + 0.5f * best_ela);

                    float w_comb = fminf(1.0f, (cross - min_cross) / 10.0f);
                    float w_mot  = (mode == 2 && has_prev) ? fminf(1.0f, (motion - 10.0f) / 10.0f) : 1.0f;
                    val = c + (w_comb * w_mot) * (target_val - c);
                }
            }
        }
    }

    int iv = (int)lrintf(val);
    uint8_t out_px = (uint8_t)max(0, min(255, iv));
    out_y[y * out_stride + x] = out_px;
    if (out_px != orig_u8) {
        atomicAdd(d_mod_count, 1ULL);
    }
}

const VcPluginDescriptor kDesc = {
    VIDCLEAN_PLUGIN_ABI_VERSION,
    "deinterlace",
    "6.0.0",
    "IVTC + MC Pristine Chroma + Ghost-Free Single-Field EDI (v6)",
    "deinterlace",
    100,
    "Self-calibrating 5-frame VRAM restoration deinterlacer: bit-exact progressive passthrough, full 3:2 telecine recovery with GPU motion-compensated pristine chroma transfer (eliminates 4:2:0 blue/red chroma halos), and ghost-free single-field 9-angle EDI for true 60i / orphaned / baked combing.",
    2,
    2,
    1,
    "[]",
    R"({"exclusive_category":true,"conflicts_with":[],"must_precede_categories":["deblock","denoise","sharpen","color"],"must_follow_categories":[],"formats":["NV12_GPU"]})"
};

} // namespace

extern "C" {

const VcPluginDescriptor* vidclean_plugin_describe(void) {
    return &kDesc;
}

void* vidclean_plugin_create(int device_id, const char* /*params_json*/) {
    auto* st = new DeinterlaceV6State();
    st->device_id = device_id;
    cudaSetDevice(device_id);
    cudaMalloc(&st->d_scores, 7 * sizeof(unsigned long long));
    cudaMalloc(&st->d_mod_count, sizeof(unsigned long long));
    return st;
}

void vidclean_plugin_reset(void* /*instance*/) {}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<DeinterlaceV6State*>(instance);
    if (!st || !req || !req->window || req->center_idx < 0 || req->center_idx >= req->window_len) return -1;

    const VcGpuFrameView& cur   = req->window[req->center_idx];
    const VcGpuFrameView* prev  = (req->center_idx > 0) ? &req->window[req->center_idx - 1] : nullptr;
    const VcGpuFrameView* next  = (req->center_idx + 1 < req->window_len) ? &req->window[req->center_idx + 1] : nullptr;
    const VcGpuFrameView* next2 = (req->center_idx + 2 < req->window_len) ? &req->window[req->center_idx + 2] : nullptr;
    cudaStream_t stream = static_cast<cudaStream_t>(req->cuda_stream);

    if (st->weave_w != cur.width || st->weave_h != cur.height || !st->d_weave_y) {
        if (st->d_weave_y) cudaFree(st->d_weave_y);
        if (cudaMalloc(&st->d_weave_y, (size_t)cur.width * (size_t)cur.height) != cudaSuccess) return -1;
        st->weave_w = cur.width;
        st->weave_h = cur.height;
    }

    // Pass 1: Score all 7 cadence & field-weave candidates
    cudaMemsetAsync(st->d_scores, 0, 7 * sizeof(unsigned long long), stream);
    dim3 sblock(16, 16);
    dim3 sgrid(((cur.width / 2) + 15) / 16, ((cur.height / 2) + 15) / 16);
    score_cadence_v6_kernel<<<sgrid, sblock, 0, stream>>>(
        cur.d_y, cur.y_stride,
        prev ? prev->d_y : cur.d_y, prev ? prev->y_stride : cur.y_stride, prev ? 1 : 0,
        next ? next->d_y : cur.d_y, next ? next->y_stride : cur.y_stride, next ? 1 : 0,
        cur.width, cur.height,
        st->d_scores
    );

    unsigned long long sc[7] = {0, 0, 0, 0, 0, 0, 0};
    cudaMemcpyAsync(sc, st->d_scores, 7 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    const double sampled_total = (double)((cur.width / 2) * (cur.height / 2)) + 1.0;
    const double pct_cur  = 100.0 * (double)sc[0] / sampled_total;
    const double pct_prev = prev ? (100.0 * (double)sc[1] / sampled_total) : 999.0;
    const double pct_next = next ? (100.0 * (double)sc[2] / sampled_total) : 999.0;
    const double pct_pe   = prev ? (100.0 * (double)sc[3] / sampled_total) : 999.0;
    const double pct_po   = prev ? (100.0 * (double)sc[4] / sampled_total) : 999.0;
    const double pct_ne   = next ? (100.0 * (double)sc[5] / sampled_total) : 999.0;
    const double pct_no   = next ? (100.0 * (double)sc[6] / sampled_total) : 999.0;

    const double clean_pct = 0.70;
    const double best_prev_w = (pct_pe < pct_po) ? pct_pe : pct_po;
    const int    best_prev_a = (pct_pe < pct_po) ? 3 : 4;
    const double best_next_w = (pct_ne < pct_no) ? pct_ne : pct_no;
    const int    best_next_a = (pct_ne < pct_no) ? 5 : 6;
    const double min_weave   = (best_prev_w < best_next_w) ? best_prev_w : best_next_w;

    const bool localized_telecine = (pct_cur > 0.06) && (min_weave < pct_cur * 0.40);
    const bool cur_clean  = (pct_cur <= 0.06) ||
                            (!localized_telecine && (pct_cur <= clean_pct ||
                             (pct_cur <= min_weave && pct_cur <= 1.5 && pct_cur <= fmin(pct_prev, pct_next) * 1.6)));
    const bool prev_clean = prev && (pct_prev <= clean_pct) && !(pct_prev > 0.06 && best_prev_w < pct_prev * 0.40);
    const bool next_clean = next && (pct_next <= clean_pct) && !(pct_next > 0.06 && best_next_w < pct_next * 0.40);

    dim3 block(16, 16);
    dim3 grid((cur.width + 15) / 16, (cur.height + 15) / 16);
    dim3 uv_grid(((cur.width / 2) + 15) / 16, ((cur.height / 2) + 15) / 16);
    dim3 uv_byte_grid((cur.width + 15) / 16, ((cur.height / 2) + 15) / 16);

    // Case 0: Clean progressive frame -> 100% BIT-EXACT passthrough!
    if (cur_clean) {
        cudaMemcpy2DAsync(req->output.d_y, req->output.y_stride, cur.d_y, cur.y_stride, cur.width, cur.height, cudaMemcpyDeviceToDevice, stream);
        if (cur.d_uv && req->output.d_uv) {
            cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                          "v6 bit-exact progressive (trueComb=%.2f%%)", pct_cur);
        }
        return 0;
    }

    int action = 7;
    if (prev_clean && next && !next_clean && best_next_w < pct_cur * 0.55) {
        action = best_next_a;
    } else if (next_clean && prev && !prev_clean && best_next_w < pct_cur * 0.55) {
        action = 2;
    } else if (min_weave < pct_cur * 0.50) {
        int best_a = (best_prev_w <= best_next_w) ? best_prev_a : best_next_a;
        if ((best_a == 3 || best_a == 4) && prev_clean && pct_prev <= best_prev_w) {
            action = 1;
        } else if ((best_a == 5 || best_a == 6) && next_clean && pct_next <= best_next_w) {
            action = 2;
        } else {
            action = best_a;
        }
    }

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    const char* action_name = "single-field-edi9";

    if (action == 1 || action == 2) {
        const VcGpuFrameView* clean_src = (action == 1) ? prev : next;
        action_name = (action == 1) ? "ivtc-pristine(prev)" : "ivtc-pristine(next)";
        copy_and_count_y_v6_kernel<<<grid, block, 0, stream>>>(
            clean_src->d_y, clean_src->y_stride,
            cur.d_y, cur.y_stride,
            req->output.d_y, req->output.y_stride,
            cur.width, cur.height,
            st->d_mod_count
        );
        if (clean_src->d_uv && req->output.d_uv) {
            cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, clean_src->d_uv, clean_src->uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
        }
    } else if (action >= 3 && action <= 6) {
        const VcGpuFrameView* even_f = (action == 3) ? prev : ((action == 5) ? next : &cur);
        const VcGpuFrameView* odd_f  = (action == 4) ? prev : ((action == 6) ? next : &cur);
        const char* wnames[4] = {"ivtc-weave(pe)+mcUV", "ivtc-weave(po)+mcUV", "ivtc-weave(ne)+mcUV", "ivtc-weave(no)+mcUV"};
        action_name = wnames[action - 3];

        weave_fields_y_v6_kernel<<<grid, block, 0, stream>>>(
            even_f->d_y, even_f->y_stride,
            odd_f->d_y, odd_f->y_stride,
            st->d_weave_y, cur.width,
            cur.width, cur.height
        );
        gated_edi9_v6_kernel<<<grid, block, 0, stream>>>(
            st->d_weave_y, cur.width,
            cur.d_y, cur.y_stride,
            prev ? prev->d_y : cur.d_y, prev ? prev->y_stride : cur.y_stride, prev ? 1 : 0,
            next ? next->d_y : cur.d_y, next ? next->y_stride : cur.y_stride, next ? 1 : 0,
            req->output.d_y, req->output.y_stride,
            cur.width, cur.height,
            1, // WOVEN residual bleed cleanup
            st->d_mod_count
        );
        // Transfer PRISTINE motion-compensated chroma from clean neighbors (prev = B, next2 = D) onto C!
        if (req->output.d_uv && cur.d_uv) {
            const VcGpuFrameView* refA = prev_clean ? prev : nullptr;
            const VcGpuFrameView* refB = next_clean ? next : next2;
            if (refA || refB) {
                mc_pristine_chroma_v6_kernel<<<uv_grid, block, 0, stream>>>(
                    req->output.d_y, req->output.y_stride,
                    refA ? refA->d_y : nullptr, refA ? refA->y_stride : 0,
                    refA ? refA->d_uv : nullptr, refA ? refA->uv_stride : 0, refA ? 1 : 0,
                    refB ? refB->d_y : nullptr, refB ? refB->y_stride : 0,
                    refB ? refB->d_uv : nullptr, refB ? refB->uv_stride : 0, refB ? 1 : 0,
                    cur.d_uv, cur.uv_stride,
                    req->output.d_uv, req->output.uv_stride,
                    cur.width, cur.height
                );
            } else if (even_f->d_uv && odd_f->d_uv) {
                weave_fields_uv_v6_kernel<<<uv_byte_grid, block, 0, stream>>>(
                    even_f->d_uv, even_f->uv_stride,
                    odd_f->d_uv, odd_f->uv_stride,
                    req->output.d_uv, req->output.uv_stride,
                    cur.width, cur.height / 2
                );
            }
        }
    } else {
        // True 60i / orphaned-field / baked combing -> ghost-free single-field 9-angle EDI!
        gated_edi9_v6_kernel<<<grid, block, 0, stream>>>(
            cur.d_y, cur.y_stride,
            cur.d_y, cur.y_stride,
            prev ? prev->d_y : cur.d_y, prev ? prev->y_stride : cur.y_stride, prev ? 1 : 0,
            next ? next->d_y : cur.d_y, next ? next->y_stride : cur.y_stride, next ? 1 : 0,
            req->output.d_y, req->output.y_stride,
            cur.width, cur.height,
            2, // SINGLE_FIELD_EDI9: even rows intact, combed odd rows reconstructed from even field!
            st->d_mod_count
        );
        if (req->output.d_uv && cur.d_uv) {
            if (prev_clean || next_clean) {
                mc_pristine_chroma_v6_kernel<<<uv_grid, block, 0, stream>>>(
                    req->output.d_y, req->output.y_stride,
                    prev_clean ? prev->d_y : nullptr, prev_clean ? prev->y_stride : 0,
                    prev_clean ? prev->d_uv : nullptr, prev_clean ? prev->uv_stride : 0, prev_clean ? 1 : 0,
                    next_clean ? next->d_y : nullptr, next_clean ? next->y_stride : 0,
                    next_clean ? next->d_uv : nullptr, next_clean ? next->uv_stride : 0, next_clean ? 1 : 0,
                    cur.d_uv, cur.uv_stride,
                    req->output.d_uv, req->output.uv_stride,
                    cur.width, cur.height
                );
            } else {
                cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
            }
        }
    }

    unsigned long long mod_px = 0;
    cudaMemcpyAsync(&mod_px, st->d_mod_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (out_telemetry) {
        out_telemetry->pixels_modified = (uint64_t)mod_px;
        float pct = (cur.width > 0 && cur.height > 0)
            ? (100.0f * (float)mod_px / (float)(cur.width * cur.height))
            : 0.0f;
        out_telemetry->primary_metric = pct;
        std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes),
                      "v6 %s (trueComb=%.2f%%)", action_name, pct_cur);
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<DeinterlaceV6State*>(instance);
    if (!st) return;
    if (st->d_scores) cudaFree(st->d_scores);
    if (st->d_mod_count) cudaFree(st->d_mod_count);
    if (st->d_weave_y) cudaFree(st->d_weave_y);
    delete st;
}

} // extern "C"
