#include "vidclean/plugin_abi.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {

struct DeblockV1State {
    int device_id = 0;
    unsigned long long* d_mod_count = nullptr;
};

__global__ void deblock_v1_kernel(
    const uint8_t* __restrict__ cur_y, int cur_stride,
    uint8_t* __restrict__ out_y, int out_stride,
    int w, int h,
    unsigned long long* __restrict__ d_mod_count
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    uint8_t orig_u8 = cur_y[y * cur_stride + x];
    float val = (float)orig_u8;

    if (x >= 2 && x < w - 2 && y >= 2 && y < h - 2) {
        int mx = x & 7;
        if (mx == 0 || mx == 7) {
            int dir = (mx == 0) ? -1 : 1;
            float q0 = val;
            float q1 = (float)cur_y[y * cur_stride + (x - dir)];
            float p0 = (float)cur_y[y * cur_stride + (x + dir)];
            float p1 = (float)cur_y[y * cur_stride + (x + 2 * dir)];
            float seam = fabsf(q0 - p0);
            float inner = 0.5f * (fabsf(q1 - q0) + fabsf(p1 - p0));
            if (seam > 4.0f && seam < 22.0f && seam > inner * 2.2f + 2.5f) {
                float w_db = fminf(0.35f, (seam - inner * 2.2f) / 36.0f);
                val = val + w_db * (p0 - val);
            }
        }
        int my = y & 7;
        if (my == 0 || my == 7) {
            int dir = (my == 0) ? -1 : 1;
            float q0 = val;
            float q1 = (float)cur_y[(y - dir) * cur_stride + x];
            float p0 = (float)cur_y[(y + dir) * cur_stride + x];
            float p1 = (float)cur_y[(y + 2 * dir) * cur_stride + x];
            float seam = fabsf(q0 - p0);
            float inner = 0.5f * (fabsf(q1 - q0) + fabsf(p1 - p0));
            if (seam > 4.0f && seam < 22.0f && seam > inner * 2.2f + 2.5f) {
                float w_db = fminf(0.35f, (seam - inner * 2.2f) / 36.0f);
                val = val + w_db * (p0 - val);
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
    "deblock",
    "1.0.0",
    "Adaptive 8x8 Macroblock Deblocker (v1)",
    "deblock",
    300,
    "Self-calibrating 8x8 MPEG/H.264 block-boundary filter that smooths macroblock seams while preserving interior edges.",
    0,
    0,
    1,
    "[]",
    R"({"exclusive_category":true,"conflicts_with":[],"must_precede_categories":["sharpen"],"must_follow_categories":["deinterlace"],"formats":["NV12_GPU"]})"
};

} // namespace

extern "C" {

const VcPluginDescriptor* vidclean_plugin_describe(void) {
    return &kDesc;
}

void* vidclean_plugin_create(int device_id, const char* /*params_json*/) {
    auto* st = new DeblockV1State();
    st->device_id = device_id;
    cudaSetDevice(device_id);
    cudaMalloc(&st->d_mod_count, sizeof(unsigned long long));
    return st;
}

void vidclean_plugin_reset(void* /*instance*/) {}

int vidclean_plugin_process(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry) {
    auto* st = static_cast<DeblockV1State*>(instance);
    if (!st || !req || !req->window || req->center_idx < 0 || req->center_idx >= req->window_len) return -1;

    const VcGpuFrameView& cur = req->window[req->center_idx];
    cudaStream_t stream = static_cast<cudaStream_t>(req->cuda_stream);

    cudaMemsetAsync(st->d_mod_count, 0, sizeof(unsigned long long), stream);
    dim3 block(16, 16);
    dim3 grid((cur.width + 15) / 16, (cur.height + 15) / 16);
    deblock_v1_kernel<<<grid, block, 0, stream>>>(
        cur.d_y, cur.y_stride,
        req->output.d_y, req->output.y_stride,
        cur.width, cur.height,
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
                      "auto 8x8 deblocked %.4f%% seam pixels", pct);
    }
    return 0;
}

void vidclean_plugin_destroy(void* instance) {
    auto* st = static_cast<DeblockV1State*>(instance);
    if (!st) return;
    if (st->d_mod_count) cudaFree(st->d_mod_count);
    delete st;
}

} // extern "C"
