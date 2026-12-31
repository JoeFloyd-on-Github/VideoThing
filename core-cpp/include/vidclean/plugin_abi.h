#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VIDCLEAN_PLUGIN_ABI_VERSION_1 1u
#define VIDCLEAN_PLUGIN_ABI_VERSION_2 2u
#define VIDCLEAN_PLUGIN_ABI_VERSION   VIDCLEAN_PLUGIN_ABI_VERSION_1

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

// An audio chunk resident in GPU VRAM (interleaved float32 PCM, zero disk I/O).
typedef struct VcGpuAudioView {
    float*   d_pcm;          // Device pointer: [num_samples * channels] float32 in [-1, 1]
    int      num_samples;    // Samples per channel in this chunk
    int      channels;       // e.g. 2 (stereo) or 6 (5.1 AC3)
    int      sample_rate;    // e.g. 48000
    uint64_t channel_layout; // FFmpeg AVChannelLayout bitmask (tracks 5.1 <-> 2.0 switches)
    double   pts_sec;
    double   duration_sec;
} VcGpuAudioView;

typedef enum VcBlobDtype {
    VC_BLOB_BYTES = 0,
    VC_BLOB_U8    = 1,
    VC_BLOB_F32   = 2,
    VC_BLOB_I32   = 3
} VcBlobDtype;

// DirectShow-inspired Filter Graph Model (ABI v2):
// Every plugin is a Filter with typed Input/Output Pins connected by the Graph Manager
// over shared GPU VRAM Media Samples, with zero-copy SampleGrabber Taps attachable on any pin.
typedef enum VcFilterKind {
    VC_FILTER_TRANSFORM   = 1, // Media processor (Video/Audio in -> Video/Audio out)
    VC_FILTER_ANALYZER    = 2, // Read-only detector sink (VRAM media in -> SQLite evidence)
    VC_FILTER_DIAGNOSTIC  = 3, // SampleGrabber / diagnostic renderer (1 or 2 taps -> RGB + metrics)
    VC_FILTER_SOURCE      = 4, // Demux / NVDEC / Audio source -> VRAM pins
    VC_FILTER_RENDERER    = 5  // NVENC / Live preview / Stream sink
} VcFilterKind;

typedef enum VcMediaMajorType {
    VC_MEDIA_VIDEO_NV12_VRAM = 1,
    VC_MEDIA_AUDIO_F32_VRAM  = 2,
    VC_MEDIA_VIDEO_RGB_VRAM  = 3,
    VC_MEDIA_METADATA_DB     = 4
} VcMediaMajorType;

typedef enum VcPinDirection {
    VC_PIN_INPUT  = 0,
    VC_PIN_OUTPUT = 1
} VcPinDirection;

typedef struct VcPinDescriptor {
    const char*      name;       // e.g. "video_in", "video_out", "audio_in", "tap_b"
    VcPinDirection   direction;
    VcMediaMajorType media_type;
    int              optional;   // 1 if pin may remain unconnected (e.g. audio passthrough)
} VcPinDescriptor;

// Zero-copy SampleGrabber / Tap callback invoked when a VRAM media sample crosses any pin edge.
typedef void (*VcSampleGrabberFn)(
    void*                  user_data,
    int                    tap_index,
    const char*            tap_label,
    const VcGpuFrameView*  video_sample, // nullptr if audio-only tap
    const VcGpuAudioView*  audio_sample  // nullptr if video-only tap
);

// Immutable VRAM blob handle (e.g. BUG mask, gx/gy gradient template, LUT) — zero /tmp files!
typedef struct VcGpuBlobView {
    const char* name;
    const void* d_ptr;       // GPU device pointer managed by Host VramBlobPool
    size_t      byte_size;
    int         width;
    int         height;
    int         stride;
    int         dtype;       // VcBlobDtype
    int         device_id;
} VcGpuBlobView;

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

// ABI v2 Host callbacks: zero-copy VRAM template lookup + structured control-plane event emission.
typedef int (*VcHostGetBlobFn)(void* user_data, const char* key, int device_id, VcGpuBlobView* out_blob);
typedef int (*VcHostEmitEventFn)(void* user_data, const char* event_json);

typedef struct VcHostServicesV2 {
    uint32_t          struct_size;   // sizeof(VcHostServicesV2)
    VcHostAiInpaintFn ai_inpaint;    // Preserved at identical offset to VcHostServices
    void*             user_data;     // Host AI user_data
    VcHostGetBlobFn   get_vram_blob; // Fetch immutable template/LUT directly from GPU VRAM
    void*             blob_ctx;      // Opaque host pointer for get_vram_blob
    VcHostEmitEventFn emit_event;    // Optional structured JSON event sink (-> SQLite)
    void*             event_ctx;     // Opaque host pointer for emit_event
} VcHostServicesV2;

// Multi-frame VRAM processing request passed from host to plugin (ABI v1).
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

// ABI v2 multi-frame VRAM processing request (video + audio + VRAM blobs).
typedef struct VcProcessRequestV2 {
    uint32_t                struct_size;      // sizeof(VcProcessRequestV2)
    const VcGpuFrameView*   video_window;
    int                     video_window_len;
    int                     video_center_idx;
    VcGpuFrameView          video_output;
    const VcGpuAudioView*   audio_in;         // nullptr when video-only
    VcGpuAudioView*         audio_out;        // nullptr when audio passthrough
    void*                   cuda_stream;      // cudaStream_t
    int                     device_id;
    const VcHostServicesV2* host_services;    // Always populated by ABI v2 host
} VcProcessRequestV2;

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
typedef int (*VcPluginProcessV2Fn)(void* instance, const VcProcessRequestV2* req, VcProcessTelemetry* out_telemetry);
typedef void (*VcPluginDestroyFn)(void* instance);

#ifdef __cplusplus
}
#endif
