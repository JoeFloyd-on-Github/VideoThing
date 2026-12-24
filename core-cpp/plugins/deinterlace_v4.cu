#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {

// 7 comb-energy candidates scored in a single GPU pass:
//   0: cur  (f)
//   1: prev (f-1)
//   2: next (f+1)
//   3: pe   (prev_even + cur_odd)
//   4: po   (cur_even  + prev_odd)
//   5: ne   (next_even + cur_odd)
//   6: no   (cur_even  + next_odd)
struct DeinterlaceV4State {
    int device_id = 0;
    unsigned long long* d_scores = nullptr;    // 7 candidates
    unsigned long long* d_mod_count = nullptr; // exact modified pixel count vs cur
    uint8_t* d_weave_y = nullptr;              // scratch VRAM plane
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

__device__ __forceinline__ float weave_comb_amp(
    const uint8_t* __restrict__ even_src, int even_stride,
    const uint8_t* __restrict__ odd_src,  int odd_stride,
    int x, int y
) {
    float ym2 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y - 2);
    float ym1 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y - 1);
    float y0  = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y);
    float yp1 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y + 1);
    float yp2 = (float)sample_weave(even_src, even_stride, odd_src, odd_stride, x, y + 2);

    float d0 = ym1 - ym2;
    float d1 = y0  - ym1;
    float d2 = yp1 - y0;
    float d3 = yp2 - yp1;

    if (d1 * d2 >= 0.0f) return 0.0f;
    bool cont_up   = (d0 * d1 < 0.0f) && (fabsf(d0) > 8.0f);
    bool cont_down = (d2 * d3 < 0.0f) && (fabsf(d3) > 8.0f);
    if (!cont_up && !cont_down) return 0.0f;
    return fminf(fabsf(d1), fabsf(d2));
}

__global__ void score_cadence_v4_kernel(
    const uint8_t* __restrict__ cur_y,  int cur_stride,
    const uint8_t* __restrict__ prev_y, int prev_stride, int has_prev,
    const uint8_t* __restrict__ next_y, int next_stride, int has_next,
    int w, int h,
    unsigned long long* __restrict__ d_scores
) {
    __shared__ unsigned int s_acc[7];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 7) s_acc[tid] = 0;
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
            float amp = weave_comb_amp(evens[m], est[m], odds[m], ost[m], x, y);
            if (amp > 12.0f) {
                float amp_l = weave_comb_amp(evens[m], est[m], odds[m], ost[m], x - 1, y);
                float amp_r = weave_comb_amp(evens[m], est[m], odds[m], ost[m], x + 1, y);
                if (amp_l > 9.0f && amp_r > 9.0f) {
                    atomicAdd(&s_acc[m], (unsigned int)amp);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 7 && s_acc[tid] > 0) {
        atomicAdd(&d_scores[tid], (unsigned long long)s_acc[tid]);
    }
}

__global__ void weave_fields_y_v4_kernel(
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

__global__ void weave_fields_uv_v4_kernel(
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

// Copy a pristine progressive neighbor frame and count modified pixels vs cur
__global__ void copy_and_count_y_v4_kernel(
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

// Stage 3: Vinverse Cross-Field DCT Bleed Cleaner + 9-Angle Edge-Directed Decomber (BWDIF-inspired).
//   mode == 1 (WOVEN): runs Vinverse residual comb cleaner on H.264 cross-field bleed + 9-angle EDI on strong residual comb.
//   mode == 2 (DECOMB_9ANGLE): true 60i / baked bad-deinterlace 4-gate + 9-angle EDI with 3-tap directional window matching.
__global__ void vinverse_edi9_v4_kernel(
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

    if (y >= 2 && y < h - 2 && x >= 5 && x < w - 5) {
        // 1. Vinverse residual H.264 cross-field bleed suppression (ONLY on woven telecine frames!)
        if (mode == 1) {
            float ym2 = (float)src_y[(y - 2) * src_stride + x];
            float ym1 = (float)src_y[(y - 1) * src_stride + x];
            float yp1 = (float)src_y[(y + 1) * src_stride + x];
            float yp2 = (float)src_y[(y + 2) * src_stride + x];

            float b1 = 0.25f * (ym1 + 2.0f * c + yp1);
            float b2 = (ym2 + 4.0f * ym1 + 6.0f * c + 4.0f * yp1 + yp2) * 0.0625f;
            float d1 = c - b1;
            float d2 = b1 - b2;

            // Vinverse core: only act when 3-tap and 5-tap blur differences agree in sign (true 1px vertical tooth)
            if (d1 * d2 > 0.0f && fabsf(d1) > 3.5f) {
                // Require horizontal support (at least 1 neighbor also oscillating)
                float d1_l = (float)src_y[y * src_stride + (x - 1)] - 0.25f * (
                    (float)src_y[(y - 1) * src_stride + (x - 1)] + 2.0f * (float)src_y[y * src_stride + (x - 1)] + (float)src_y[(y + 1) * src_stride + (x - 1)]
                );
                float d1_r = (float)src_y[y * src_stride + (x + 1)] - 0.25f * (
                    (float)src_y[(y - 1) * src_stride + (x + 1)] + 2.0f * (float)src_y[y * src_stride + (x + 1)] + (float)src_y[(y + 1) * src_stride + (x + 1)]
                );
                if ((d1 * d1_l > 0.0f && fabsf(d1_l) > 2.5f) || (d1 * d1_r > 0.0f && fabsf(d1_r) > 2.5f)) {
                    float amt = fminf(fabsf(d1), fminf(fabsf(d2) * 2.7f, 24.0f));
                    val = c - copysignf(amt, d1);
                }
            }
        }

        // 2. Strong comb tooth repair via 9-angle Edge-Directed Interpolation (dx in {-4..+4})
        float amp = weave_comb_amp(src_y, src_stride, src_y, src_stride, x, y);
        float amp_thresh = (mode == 1) ? 12.0f : 14.0f;
        if (amp > amp_thresh) {
            int h_sup = 0;
            if (weave_comb_amp(src_y, src_stride, src_y, src_stride, x - 2, y) > 9.0f) h_sup++;
            if (weave_comb_amp(src_y, src_stride, src_y, src_stride, x - 1, y) > 9.0f) h_sup++;
            if (weave_comb_amp(src_y, src_stride, src_y, src_stride, x + 1, y) > 9.0f) h_sup++;
            if (weave_comb_amp(src_y, src_stride, src_y, src_stride, x + 2, y) > 9.0f) h_sup++;

            if (h_sup >= 2) {
                float motion = 25.0f;
                if (mode == 2 && has_prev) {
                    float m0 = fabsf(c - (float)prev_y[y * prev_stride + x]);
                    float mu = fabsf((float)src_y[(y - 1) * src_stride + x] - (float)prev_y[(y - 1) * prev_stride + x]);
                    float md = fabsf((float)src_y[(y + 1) * src_stride + x] - (float)prev_y[(y + 1) * prev_stride + x]);
                    motion = fmaxf(m0, fmaxf(mu, md));
                }
                if (motion > 10.0f) {
                    // 9-angle EDI with 3-tap horizontal neighborhood SAD per angle (NNEDI/EEDI-inspired)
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

                    // Nyquist-nulling directional blend (field-parity agnostic)
                    float decomb_val = 0.5f * val + 0.5f * best_ela;

                    // BWDIF-style temporal coherence clamping when both prev & next are available
                    if (mode == 2 && has_prev && has_next) {
                        float pv = (float)prev_y[y * prev_stride + x];
                        float nv = (float)next_y[y * next_stride + x];
                        float lo = fminf(pv, nv) - 18.0f;
                        float hi = fmaxf(pv, nv) + 18.0f;
                        // Only clamp if prev & next are temporally coherent
                        if (fabsf(pv - nv) < 28.0f) {
                            decomb_val = fmaxf(lo, fminf(hi, decomb_val));
                        }
                    }

                    float w_comb = fminf(1.0f, (amp - amp_thresh) / 14.0f);
                    float w_mot  = (mode == 2 && has_prev) ? fminf(1.0f, (motion - 10.0f) / 10.0f) : 1.0f;
                    val = val + (w_comb * w_mot) * (decomb_val - val);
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
    "4.0.0",
    "Multi-Frame IVTC + Vinverse + 9-Angle EDI (v4)",
    "deinterlace",
    100,
    "Self-calibrating 5-frame VRAM restoration deinterlacer: detects 3:2 pulldown cadence to recover every film frame without judder, uses pristine progressive neighbors to eliminate H.264 cross-field DCT bleed, applies Vinverse residual bleed removal, and falls back to 9-angle temporal-clamped EDI on true 60i or baked combing.",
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
    auto* st = new DeinterlaceV4State();
    st->device_id = device_id;
    cudaSetDevice(device_id);
    cudaMalloc(&st->d_scores, 7 * sizeof(unsigned long long));
    cudaMalloc(&st->d_mod_count, sizeof(unsigned long long));
    return st;
}

void vidclean_plugin_reset(void* /*instance*/) {}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<DeinterlaceV4State*>(instance);
    if (!st || !req || !req->window || req->center_idx < 0 || req->center_idx >= req->window_len) return -1;

    const VcGpuFrameView& cur  = req->window[req->center_idx];
    const VcGpuFrameView* prev = (req->center_idx > 0) ? &req->window[req->center_idx - 1] : nullptr;
    const VcGpuFrameView* next = (req->center_idx + 1 < req->window_len) ? &req->window[req->center_idx + 1] : nullptr;
    cudaStream_t stream = static_cast<cudaStream_t>(req->cuda_stream);

    if (st->weave_w != cur.width || st->weave_h != cur.height || !st->d_weave_y) {
        if (st->d_weave_y) cudaFree(st->d_weave_y);
        if (cudaMalloc(&st->d_weave_y, (size_t)cur.width * (size_t)cur.height) != cudaSuccess) return -1;
        st->weave_w = cur.width;
        st->weave_h = cur.height;
    }

    // Pass 1: Score all 7 cadence & field-weave candidates in VRAM
    cudaMemsetAsync(st->d_scores, 0, 7 * sizeof(unsigned long long), stream);
    dim3 sblock(16, 16);
    dim3 sgrid(((cur.width / 2) + 15) / 16, ((cur.height / 2) + 15) / 16);
    score_cadence_v4_kernel<<<sgrid, sblock, 0, stream>>>(
        cur.d_y, cur.y_stride,
        prev ? prev->d_y : cur.d_y, prev ? prev->y_stride : cur.y_stride, prev ? 1 : 0,
        next ? next->d_y : cur.d_y, next ? next->y_stride : cur.y_stride, next ? 1 : 0,
        cur.width, cur.height,
        st->d_scores
    );

    unsigned long long sc[7] = {0, 0, 0, 0, 0, 0, 0};
    cudaMemcpyAsync(sc, st->d_scores, 7 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    const unsigned long long s_cur  = sc[0];
    const unsigned long long s_prev = prev ? sc[1] : 999999999ULL;
    const unsigned long long s_next = next ? sc[2] : 999999999ULL;
    const unsigned long long s_pe   = prev ? sc[3] : 999999999ULL;
    const unsigned long long s_po   = prev ? sc[4] : 999999999ULL;
    const unsigned long long s_ne   = next ? sc[5] : 999999999ULL;
    const unsigned long long s_no   = next ? sc[6] : 999999999ULL;

    // Self-calibrated progressive cleanliness threshold (~0.25% sampled comb energy)
    const unsigned long long clean_thresh = (unsigned long long)((cur.width * cur.height) / 400);
    const bool cur_clean  = (s_cur <= clean_thresh);
    const bool prev_clean = prev && (s_prev <= clean_thresh);
    const bool next_clean = next && (s_next <= clean_thresh);

    dim3 block(16, 16);
    dim3 grid((cur.width + 15) / 16, (cur.height + 15) / 16);
    dim3 uv_grid((cur.width + 15) / 16, ((cur.height / 2) + 15) / 16);

    // Case 0: Clean progressive frame -> 100% BIT-EXACT passthrough (0 pixels modified!)
    if (cur_clean) {
        cudaMemcpy2DAsync(req->output.d_y, req->output.y_stride, cur.d_y, cur.y_stride, cur.width, cur.height, cudaMemcpyDeviceToDevice, stream);
        if (cur.d_uv && req->output.d_uv) {
            cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        if (out_telemetry) {
            out_telemetry->pixels_modified = 0;
            out_telemetry->primary_metric = 0.0f;
            std::snprintf(out_telemetry->notes, sizeof(out_telemetry->notes), "v4 bit-exact progressive (comb %llu)", s_cur);
        }
        return 0;
    }

    // Decide among:
    //   action 1: copy pristine prev (zero H.264 cross-field bleed)
    //   action 2: copy pristine next (zero H.264 cross-field bleed)
    //   action 3..6: weave pe/po/ne/no + Vinverse residual cleaner
    //   action 7: 9-angle temporal-clamped EDI decomber (true 60i / baked combing)
    int action = 7;
    const unsigned long long best_next_weave = (s_ne < s_no) ? s_ne : s_no;
    const int best_next_act = (s_ne < s_no) ? 5 : 6;
    const unsigned long long best_prev_weave = (s_pe < s_po) ? s_pe : s_po;
    const int best_prev_act = (s_pe < s_po) ? 3 : 4;

    if (prev_clean && next && !next_clean && best_next_weave * 2 < s_cur) {
        // Telecine COMBED #1 (B_e, C_o): prev already gave clean B -> reconstruct Film Frame C from cur + next!
        action = best_next_act;
    } else if (next_clean && prev && !prev_clean && best_next_weave * 2 < s_cur) {
        // Telecine COMBED #2 (C_e, D_o): prev already gave Film Frame C -> use PRISTINE clean next (D) with ZERO DCT bleed!
        action = 2;
    } else {
        // General field match: pick cleanest neighbor weave if it cuts comb energy by >50%
        unsigned long long best_w = s_cur;
        int best_a = 7;
        if (best_prev_weave < best_w) { best_w = best_prev_weave; best_a = best_prev_act; }
        if (best_next_weave < best_w) { best_w = best_next_weave; best_a = best_next_act; }
        if (best_a != 7 && best_w * 2 < s_cur) {
            // If the matched neighbor frame itself is pristine progressive and cleaner than the weave, use it directly!
            if ((best_a == 3 || best_a == 4) && prev_clean && s_prev <= best_w) {
                action = 1;
            } else if ((best_a == 5 || best_a == 6) && next_clean && s_next <= best_w) {
                action = 2;
            } else {
                action = best_a;
            }
        }
    }

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    const char* action_name = "edi9-decomb";

    if (action == 1 || action == 2) {
        const VcGpuFrameView* clean_src = (action == 1) ? prev : next;
        action_name = (action == 1) ? "ivtc-pristine(prev)" : "ivtc-pristine(next)";
        copy_and_count_y_v4_kernel<<<grid, block, 0, stream>>>(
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
        const char* wnames[4] = {"ivtc-weave(pe)+vinverse", "ivtc-weave(po)+vinverse", "ivtc-weave(ne)+vinverse", "ivtc-weave(no)+vinverse"};
        action_name = wnames[action - 3];

        weave_fields_y_v4_kernel<<<grid, block, 0, stream>>>(
            even_f->d_y, even_f->y_stride,
            odd_f->d_y, odd_f->y_stride,
            st->d_weave_y, cur.width,
            cur.width, cur.height
        );
        if (even_f->d_uv && odd_f->d_uv && req->output.d_uv) {
            weave_fields_uv_v4_kernel<<<uv_grid, block, 0, stream>>>(
                even_f->d_uv, even_f->uv_stride,
                odd_f->d_uv, odd_f->uv_stride,
                req->output.d_uv, req->output.uv_stride,
                cur.width, cur.height / 2
            );
        }
        vinverse_edi9_v4_kernel<<<grid, block, 0, stream>>>(
            st->d_weave_y, cur.width,
            cur.d_y, cur.y_stride,
            prev ? prev->d_y : cur.d_y, prev ? prev->y_stride : cur.y_stride, prev ? 1 : 0,
            next ? next->d_y : cur.d_y, next ? next->y_stride : cur.y_stride, next ? 1 : 0,
            req->output.d_y, req->output.y_stride,
            cur.width, cur.height,
            1, // WOVEN + Vinverse residual bleed cleaner
            st->d_mod_count
        );
    } else {
        if (cur.d_uv && req->output.d_uv) {
            cudaMemcpy2DAsync(req->output.d_uv, req->output.uv_stride, cur.d_uv, cur.uv_stride, cur.width, cur.height / 2, cudaMemcpyDeviceToDevice, stream);
        }
        vinverse_edi9_v4_kernel<<<grid, block, 0, stream>>>(
            cur.d_y, cur.y_stride,
            cur.d_y, cur.y_stride,
            prev ? prev->d_y : cur.d_y, prev ? prev->y_stride : cur.y_stride, prev ? 1 : 0,
            next ? next->d_y : cur.d_y, next ? next->y_stride : cur.y_stride, next ? 1 : 0,
            req->output.d_y, req->output.y_stride,
            cur.width, cur.height,
            2, // DECOMB_9ANGLE (true 60i / baked combing)
            st->d_mod_count
        );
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
                      "v4 %s (cur_comb=%llu)", action_name, s_cur);
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<DeinterlaceV4State*>(instance);
    if (!st) return;
    if (st->d_scores) cudaFree(st->d_scores);
    if (st->d_mod_count) cudaFree(st->d_mod_count);
    if (st->d_weave_y) cudaFree(st->d_weave_y);
    delete st;
}

} // extern "C"
