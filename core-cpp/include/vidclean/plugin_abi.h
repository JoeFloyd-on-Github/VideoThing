#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VIDCLEAN_PLUGIN_ABI_VERSION 1u

// A single NV12 frame resident in GPU VRAM (zero host copies).
typedef struct VcGpuFrameView {
    uint8_t* d_y;       // Device pointer to Y plane (8-bit luma)
    int y_stride;       // Row pitch in bytes
    uint8_t* d_uv;      // Device pointer to interleaved UV plane
    int uv_stride;      // Row pitch in bytes
    int width;
    int height;
    double pts_sec;
    int64_t frame_index;
} VcGpuFrameView;

// Local crop + mask repaint request sent from a GPU plugin to the Host AI service
typedef struct VcAiInpaintRequest {
    const uint8_t* crop_bgr24;    // Host-memory BGR24 crop (crop_w * crop_h * 3)
    const uint8_t* mask_u8;       // Host-memory binary mask (crop_w * crop_h; 255=repaint, 0=keep)
    int crop_w;
    int crop_h;
    int frame_x0;                 // Top-left X in full frame
    int frame_y0;                 // Top-left Y in full frame
    int64_t frame_index;
    double pts_sec;
    float residual_score;         // Plugin's measured residual artifact energy
    const char* prompt_hint;      // Optional guidance from plugin
    const char* negative_hint;    // Optional negative prompt
    int max_attempts;             // Max generate->check->refine rounds (e.g. 2)
} VcAiInpaintRequest;

typedef struct VcAiInpaintResponse {
    uint8_t* out_bgr24;           // Caller-allocated BGR24 output buffer (crop_w * crop_h * 3)
    int accepted;                 // 1 = AI output passed host quality check; 0 = rejected/unavailable
    int attempts_used;            // How many generate->check->refine rounds ran
    float quality_score;          // 0..1 host verifier score
    char notes[256];              // Verifier feedback / model timing
} VcAiInpaintResponse;

typedef int (*VcHostAiInpaintFn)(
    void* user_data,
    const VcAiInpaintRequest* req,
    VcAiInpaintResponse* resp
);

// Optional Host-provided bidirectional service callbacks (appended to VcProcessRequest
// for 100% binary compatibility with existing ABI v1 plugins).
typedef struct VcHostServices {
    uint32_t struct_size;         // sizeof(VcHostServices)
    VcHostAiInpaintFn ai_inpaint; // nullptr if AI touch-up disabled
    void* user_data;
} VcHostServices;

// Multi-frame VRAM processing request passed from host to plugin.
// `window[center_idx]` is the current frame; indices < center_idx are past frames
// and indices > center_idx are future frames (up to plugin's declared lookback/lookahead).
typedef struct VcProcessRequest {
    const VcGpuFrameView* window;
    int window_len;
    int center_idx;
    VcGpuFrameView output;
    void* cuda_stream;  // cudaStream_t (nullptr = default stream)
    int device_id;
    const VcHostServices* host_services; // Optional host callbacks (nullptr if none registered)
} VcProcessRequest;

// Per-frame telemetry returned by a processor plugin.
typedef struct VcProcessTelemetry {
    uint64_t pixels_modified;   // Exact count of pixels altered (0 = bit-exact passthrough)
    float primary_metric;       // Processor-specific internal measurement (e.g. comb/block score)
    char notes[256];            // Optional auto-calibration / decision summary
} VcProcessTelemetry;

// Self-describing plugin descriptor returned by `vidclean_plugin_describe()`.
typedef struct VcPluginDescriptor {
    uint32_t abi_version;           // Must equal VIDCLEAN_PLUGIN_ABI_VERSION
    const char* id;                 // Stable processor family id, e.g. "deinterlace"
    const char* version;            // SemVer string, e.g. "2.0.0"
    const char* display_name;       // Human-friendly name for Lab / Production UI
    const char* category;           // e.g. "deinterlace", "deblock", "denoise", "color", "bug_removal"
    int stage_order;                // Canonical chain order (100=deinterlace, 300=deblock, 600=color, 700=sharpen)
    const char* description;        // Concise explanation of what this version does
    int lookback_frames;            // Past frames requested in GPU VRAM window
    int lookahead_frames;           // Future frames requested in GPU VRAM window
    int self_calibrating;           // 1 = self-determines parameters internally; 0 = requires user params
    const char* params_schema_json; // JSON array of optional user inputs (empty "[]" if none needed)
    const char* compatibility_json; // JSON object: {exclusive_category, conflicts_with, must_precede_categories, must_follow_categories, formats}
} VcPluginDescriptor;

// Required exported symbols for every VidClean GPU processor plugin (.so)
typedef const VcPluginDescriptor* (*VcPluginDescribeFn)(void);
typedef void* (*VcPluginCreateFn)(int device_id, const char* params_json);
typedef void (*VcPluginResetFn)(void* instance);
typedef int (*VcPluginProcessFn)(void* instance, const VcProcessRequest* req, VcProcessTelemetry* out_telemetry);
typedef void (*VcPluginDestroyFn)(void* instance);

#ifdef __cplusplus
}
#endif
