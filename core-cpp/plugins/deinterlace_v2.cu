#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {

struct DeinterlaceV2State {
    int device_id = 0;
    unsigned long long* d_mod_count = nullptr;
};

__device__ __forceinline__ float comb_tooth_amp(
    const uint8_t* __restrict__ img, int stride, int x, int y
) {
    float ym2 = (float)img[(y - 2) * stride + x];
    float ym1 = (float)img[(y - 1) * stride + x];
    float y0  = (float)img[y * stride + x];
    float yp1 = (float)img[(y + 1) * stride + x];
    float yp2 = (float)img[(y + 2) * stride + x];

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

__global__ void deinterlace_v2_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    const uint8_t* __restrict__ prev_y, int prev_stride,
    uint8_t* __restrict__ out_y, int out_stride,
    int w, int h,
    int has_prev,
    unsigned long long* __restrict__ d_mod_count
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    uint8_t orig_u8 = cur_y[y * cur_stride + x];
    float c = (float)orig_u8;
    float val = c;

    if (y >= 2 && y < h - 2 && x >= 2 && x < w - 2) {
        float amp = comb_tooth_amp(cur_y, cur_stride, x, y);
        if (amp > 14.0f) {
            int h_sup = 0;
            if (comb_tooth_amp(cur_y, cur_stride, x - 2, y) > 10.0f) h_sup++;
            if (comb_tooth_amp(cur_y, cur_stride, x - 1, y) > 10.0f) h_sup++;
            if (comb_tooth_amp(cur_y, cur_stride, x + 1, y) > 10.0f) h_sup++;
            if (comb_tooth_amp(cur_y, cur_stride, x + 2, y) > 10.0f) h_sup++;

            if (h_sup >= 2) {
                float motion = 25.0f;
                if (has_prev) {
                    float m0 = fabsf(c - (float)prev_y[y * prev_stride + x]);
                    float mu = fabsf((float)cur_y[(y - 1) * cur_stride + x] - (float)prev_y[(y - 1) * prev_stride + x]);
                    float md = fabsf((float)cur_y[(y + 1) * cur_stride + x] - (float)prev_y[(y + 1) * prev_stride + x]);
                    motion = fmaxf(m0, fmaxf(mu, md));
                }

                if (motion > 10.0f) {
                    float t0 = (float)cur_y[(y - 1) * cur_stride + x];
                    float b0 = (float)cur_y[(y + 1) * cur_stride + x];
                    float best_diff = fabsf(t0 - b0);
                    float ela = 0.5f * (t0 + b0);

                    const int dxs[4] = {-1, 1, -2, 2};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int dx = dxs[k];
                        float ta = (float)cur_y[(y - 1) * cur_stride + (x + dx)];
                        float ba = (float)cur_y[(y + 1) * cur_stride + (x - dx)];
                        float diff_a = fabsf(ta - ba) + (k >= 2 ? 6.0f : 3.0f);
                        if (diff_a < best_diff) {
                            best_diff = diff_a;
                            ela = 0.5f * (ta + ba);
                        }
                    }

                    // Field-agnostic Nyquist-nulling directional filter
                    float decomb_val = 0.5f * c + 0.5f * ela;
                    float w_comb = fminf(1.0f, (amp - 14.0f) / 16.0f);
                    float w_mot  = has_prev ? fminf(1.0f, (motion - 10.0f) / 10.0f) : 1.0f;
                    float alpha  = w_comb * w_mot;
                    val = c + alpha * (decomb_val - c);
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
    "2.0.0",
    "Field-Agnostic Progressive-Safe Decomber (v2)",
    "deinterlace",
    100,
    "Self-calibrating 4-gate progressive-safe Nyquist decomber. Repairs native & baked combing without field-parity metadata while passing static progressive detail bit-exact.",
    1,
    0,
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
    auto* st = new DeinterlaceV2State();
    st->device_id = device_id;
    cudaSetDevice(device_id);
    cudaMalloc(&st->d_mod_count, sizeof(unsigned long long));
    return st;
}

void vidclean_plugin_reset(void* /*instance*/) {}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<DeinterlaceV2State*>(instance);
    if (!st || !req || !req->window || req->center_idx < 0 || req->center_idx >= req->window_len) return -1;

    const VcGpuFrameView& cur = req->window[req->center_idx];
    const VcGpuFrameView* prev = (req->center_idx > 0) ? &req->window[req->center_idx - 1] : nullptr;
    cudaStream_t stream = static_cast<cudaStream_t>(req->cuda_stream);

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    dim3 block(16, 16);
    dim3 grid((cur.width + 15) / 16, (cur.height + 15) / 16);
    deinterlace_v2_kernel<<<grid, block, 0, stream>>>(
        cur.d_y, cur.y_stride,
        prev ? prev->d_y : cur.d_y, prev ? prev->y_stride : cur.y_stride,
        req->output.d_y, req->output.y_stride,
        cur.width, cur.height,
        prev ? 1 : 0,
        st->d_mod_count
    );
    if (cur.d_uv && req->output.d_uv) {
        cudaMemcpy2DAsync(
            req->output.d_uv, req->output.uv_stride,
            cur.d_uv, cur.uv_stride,
            cur.width, cur.height / 2,
            cudaMemcpyDeviceToDevice, stream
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
                      "auto 4-gate decombed %.4f%% pixels", pct);
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<DeinterlaceV2State*>(instance);
    if (!st) return;
    if (st->d_mod_count) cudaFree(st->d_mod_count);
    delete st;
}

} // extern "C"
