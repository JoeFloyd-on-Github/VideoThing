#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {

struct DeinterlaceV1State {
    int device_id = 0;
    unsigned long long* d_mod_count = nullptr;
};

__global__ void deinterlace_v1_kernel(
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

    float c = (float)cur_y[y * cur_stride + x];
    float val = c;

    if (y >= 1 && y < h - 1 && x >= 1 && x < w - 1) {
        float t = (float)cur_y[(y - 1) * cur_stride + x];
        float b = (float)cur_y[(y + 1) * cur_stride + x];
        float avg_tb = 0.5f * (t + b);
        float comb = fabsf(c - avg_tb) - 0.5f * fabsf(t - b);
        if (comb > 7.5f) {
            float tl = (float)cur_y[(y - 1) * cur_stride + (x - 1)];
            float tr = (float)cur_y[(y - 1) * cur_stride + (x + 1)];
            float bl = (float)cur_y[(y + 1) * cur_stride + (x - 1)];
            float br = (float)cur_y[(y + 1) * cur_stride + (x + 1)];
            float d0 = fabsf(t - b);
            float d1 = fabsf(tl - br);
            float d2 = fabsf(tr - bl);
            float ela = avg_tb;
            if (d1 < d0 && d1 <= d2) ela = 0.5f * (tl + br);
            else if (d2 < d0 && d2 < d1) ela = 0.5f * (tr + bl);

            float motion = has_prev ? fabsf(c - (float)prev_y[y * prev_stride + x]) : 25.0f;
            float alpha = (motion > 10.0f) ? fminf(1.0f, (comb - 7.5f) / 14.0f) : 0.35f;
            val = c + alpha * (ela - c);
        }
    }

    int iv = (int)lrintf(val);
    uint8_t out_px = (uint8_t)max(0, min(255, iv));
    out_y[y * out_stride + x] = out_px;
    if (out_px != cur_y[y * cur_stride + x]) {
        atomicAdd(d_mod_count, 1ULL);
    }
}

const VcPluginDescriptor kDesc = {
    VIDCLEAN_PLUGIN_ABI_VERSION,
    "deinterlace",
    "1.0.0",
    "Legacy ELA Decomber (v1)",
    "deinterlace",
    100,
    "Original single-frame 3-angle ELA decomber (kept for A/B regression comparison against v2).",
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
    auto* st = new DeinterlaceV1State();
    st->device_id = device_id;
    cudaSetDevice(device_id);
    cudaMalloc(&st->d_mod_count, sizeof(unsigned long long));
    return st;
}

void vidclean_plugin_reset(void* /*instance*/) {}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<DeinterlaceV1State*>(instance);
    if (!st || !req || !req->window || req->center_idx < 0 || req->center_idx >= req->window_len) return -1;

    const VcGpuFrameView& cur = req->window[req->center_idx];
    const VcGpuFrameView* prev = (req->center_idx > 0) ? &req->window[req->center_idx - 1] : nullptr;
    cudaStream_t stream = static_cast<cudaStream_t>(req->cuda_stream);

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    dim3 block(16, 16);
    dim3 grid((cur.width + 15) / 16, (cur.height + 15) / 16);
    deinterlace_v1_kernel<<<grid, block, 0, stream>>>(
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
                      "v1 legacy ELA modified %.3f%% pixels", pct);
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<DeinterlaceV1State*>(instance);
    if (!st) return;
    if (st->d_mod_count) cudaFree(st->d_mod_count);
    delete st;
}

} // extern "C"
