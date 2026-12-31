#pragma once

#include <stdint.h>
#include "vidclean/plugin_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// Register (or clear with nullptr) the Host AI Inpainting callback used by plugins
// (e.g. bug_removal@4.0.0) for keyframe-sparse local-crop AI touch-ups.
void vidclean_set_ai_inpaint_callback(VcHostAiInpaintFn cb, void* user_data);

// Ingest a source media file from disk ONCE into the 3-Tier GPU-First Store
// (Tier 1: GPU VRAM -> Tier 2: Host RAM -> Tier 3: Disk fallback).
// Returns handle > 0 on success, or -1 on failure. Deduplicates by path.
int64_t vidclean_ingest_file(const char* path, int prefer_storage_gpu);

// Return JSON metadata for a resident buffer handle (caller must free with vidclean_free_string).
char* vidclean_get_buffer_info(int64_t handle);

// Return JSON list of ALL resident buffers in TieredVideoStore (for VRAM / DB Inspector).
char* vidclean_list_buffers_json(void);

// Audit strict SemVer major-version backwards compatibility across all loaded `.so` plugins.
char* vidclean_audit_plugin_semver(void);

// GPU VRAM Blob Pool C API (zero-disk template/LUT storage backed by SQLite BLOBs -> VRAM).
int   vidclean_vram_blob_put(const char* key, const uint8_t* data, size_t byte_size, int width, int height, int stride, int dtype, int device_id);
int   vidclean_vram_blob_has(const char* key, int device_id);
int   vidclean_vram_blob_delete(const char* key);
int   vidclean_vram_blob_clear_prefix(const char* prefix);
char* vidclean_vram_blob_list_json(void);

// Release a resident buffer from GPU VRAM / Host RAM. Returns 1 if released, 0 if not found.
int vidclean_release_buffer(int64_t handle);

// Live progress callback invoked periodically from C++/CUDA loops (safe to call into Python ctypes)
typedef void (*VidcleanProgressCb)(
    int64_t frames_done,
    int64_t total_frames,
    double fps,
    double current_pts_sec,
    double duration_sec,
    const char* stage_label,
    void* user_data
);

// Run Zero-Copy NVDEC -> CUDA commercial detection directly from a resident TieredMemoryBuffer
// (zero disk reads!). Returns JSON string (caller must free with vidclean_free_string).
char* vidclean_comdetect_handle(int64_t handle, int compute_gpu);
char* vidclean_comdetect_handle_ex(int64_t handle, int compute_gpu, VidcleanProgressCb progress_cb, void* user_data);
// As _dump, with logo templates (the JSON list from vidclean_ai/logo_detect.py).
char* vidclean_comdetect_handle_logo(
    int64_t handle,
    int compute_gpu,
    const char* dump_features_path,
    const char* logo_templates_json,
    VidcleanProgressCb progress_cb,
    void* user_data
);
// Fast feature-extraction mode (`features_only != 0` skips legacy C++ DP/20fps boundary passes
// when modular parallel plugins consume `StreamFeatures` directly).
char* vidclean_comdetect_handle_v2(
    int64_t handle,
    int compute_gpu,
    const char* dump_features_path,
    const char* logo_templates_json,
    int features_only,
    VidcleanProgressCb progress_cb,
    void* user_data
);
char* vidclean_comdetect_handle_dump(
    int64_t handle,
    int compute_gpu,
    const char* dump_features_path,
    VidcleanProgressCb progress_cb,
    void* user_data
);

// Fused Zero-Copy GPU Cut + Artifact Repair (ELA decomb + 8x8 deblock) + NVENC Remaster:
// Reads kept show segments from `src_handle` (VRAM), repairs & encodes on `compute_gpu`,
// and stores output MP4 into TieredVideoStore (Tier 1 GPU VRAM -> Tier 2 Host RAM -> Tier 3 Disk).
// `segments_json`: JSON array of [start_sec, end_sec] pairs.
// Returns JSON string with `output_handle`, `output_tier`, `output_gpu`, `output_bytes`, `fps`, `elapsed_sec`.
char* vidclean_remaster_handle(
    int64_t src_handle,
    const char* segments_json,
    int enable_decomb,
    int enable_deblock,
    int target_bitrate_kbps,
    int compute_gpu,
    int prefer_storage_gpu
);
char* vidclean_remaster_handle_ex(
    int64_t src_handle,
    const char* segments_json,
    int enable_decomb,
    int enable_deblock,
    int target_bitrate_kbps,
    int compute_gpu,
    int prefer_storage_gpu,
    VidcleanProgressCb progress_cb,
    void* user_data
);

// Versioned GPU Processor Plugin Registry & Chain API:
// Discover and list installed `.so` processor plugins (pass nullptr or "" for default plugin dir).
char* vidclean_list_plugins(const char* plugin_dir);

// Validate compatibility and ordering of an ordered JSON processor chain.
char* vidclean_validate_plugin_chain(const char* chain_json);

// Remaster using an explicit ordered chain of versioned GPU plugins (JSON array of {"id","version","params"}).
char* vidclean_remaster_handle_chain(
    int64_t src_handle,
    const char* segments_json,
    const char* plugin_chain_json,
    int target_bitrate_kbps,
    int compute_gpu,
    int prefer_storage_gpu,
    VidcleanProgressCb progress_cb,
    void* user_data
);

// Same as vidclean_remaster_handle_chain, plus optional JSON dict of custom MP4 metadata tags
// (vidclean_stream_uid, vidclean_content_fp, vidclean_parent_uid, vidclean_pipeline).
char* vidclean_remaster_handle_chain_meta(
    int64_t src_handle,
    const char* segments_json,
    const char* plugin_chain_json,
    const char* metadata_json,
    int target_bitrate_kbps,
    int compute_gpu,
    int prefer_storage_gpu,
    VidcleanProgressCb progress_cb,
    void* user_data
);

// Fast zero-disk bitstream syntax + container integrity + PTS gap scanner + deterministic `stream_uid`.
char* vidclean_scan_syntax_handle(int64_t handle);

// Fast single-session multi-timestamp BGR24 keyframe batch sampler for Diagnostics (~1-2s for 64 frames).
int vidclean_sample_frames_bgr24(
    int64_t handle,
    const double* timestamps_sec,
    int count,
    int dst_w,
    int dst_h,
    uint8_t* out_bgr,
    uint8_t* out_valid
);

// GPU-VRAM Edge-Rail Transient Banner Scanner: detects lower-third / 1/3-screen banners directly
// in GPU VRAM via NVDEC + CUDA Sobel persistence + ON-vs-OFF differential gating.
char* vidclean_scan_banner_hint_handle(
    int64_t handle,
    double start_sec,
    double duration_sec,
    const char* out_dir,
    int compute_gpu
);

// Full-Movie GPU-VRAM Banner Finder: sweeps kept show segments at ~4s intervals via NVDEC
// keyframe-only decode + CUDA center-rail density and verifies each candidate window.
char* vidclean_scan_movie_banners_handle(
    int64_t handle,
    const char* segments_json,
    const char* out_dir,
    int compute_gpu,
    int max_candidates
);

// Flush a resident TieredMemoryBuffer to disk ONCE, optionally shifting audio timestamps losslessly
// by `audio_offset_ms` in memory (if |audio_offset_ms| >= 15 ms). Returns 1 on success, 0 on failure.
int vidclean_flush_buffer_to_file(int64_t handle, const char* out_path, double audio_offset_ms);

// Thread-safe random-access read directly from a resident TieredMemoryBuffer (VRAM / Host RAM / Disk)
// for zero-disk HTTP streaming. Returns bytes read (>= 0), or -1 on invalid handle.
int64_t vidclean_read_buffer_at(int64_t handle, int64_t offset, uint8_t* dst, int64_t nbytes);

// Extract mono float32 audio directly from a VRAM-resident TieredMemoryBuffer (zero ffmpeg subprocesses).
int64_t vidclean_extract_audio_f32(
    int64_t handle,
    double start_sec,
    double duration_sec,
    int sample_rate,
    float* out_pcm,
    int64_t max_samples
);

// Extract resized BGR24 frames at target_fps directly from a VRAM-resident TieredMemoryBuffer via NVDEC + CUDA.
int vidclean_extract_video_bgr24(
    int64_t handle,
    double start_sec,
    double duration_sec,
    double target_fps,
    int dst_w,
    int dst_h,
    int compute_gpu,
    uint8_t* out_bgr_buf,
    int max_frames
);

// Request immediate cancellation of any active in-process GPU VRAM remaster loop.
void vidclean_request_cancel(void);

// Retrieve the latest live PROCESSED GPU output frame (960x540 BGR24) during remastering.
// Returns 1 if a fresh processed frame was copied, 0 otherwise.
int vidclean_get_live_remaster_frame_bgr(
    uint8_t* h_bgr_dst,
    int dst_w,
    int dst_h,
    double* out_pts_sec
);

// Multi-Tap Live Mastering Bank (Tap 0=Source .. Tap N=Final, -1=Final)
char* vidclean_get_live_remaster_taps_json(void);
int vidclean_get_live_remaster_tap_frame_bgr(
    int tap_idx,
    uint8_t* h_bgr_dst,
    int dst_w,
    int dst_h,
    double* out_pts_sec
);

// Multi-Tap Test Bench Raw VRAM Frame Fetch (tap_idx: 0=Source, 1..N=After Plugin K, -1=Final)
int vidclean_eval_raw_get_tap_frame_bgr(
    int64_t raw_session_id,
    int tap_idx,
    int frame_idx,
    int dst_w,
    int dst_h,
    uint8_t* h_bgr_dst
);

// Read bytes of a VRAM blob back to host (pass host_dst=nullptr to query exact byte size).
int64_t vidclean_vram_blob_read(const char* key, int device_id, void* host_dst, size_t max_bytes);

// Fast GPU CUDA corner BUG template learner (stores blobs directly into GPU VRAM Blob Pool).
char* vidclean_learn_corner_templates_vram(
    int64_t handle,
    const char* stream_key,
    const char* approved_boxes_json,
    int compute_gpu,
    int num_samples
);

// Free a JSON string allocated by libvidclean_core.so.
void vidclean_free_string(char* ptr);

#ifdef __cplusplus
}
#endif
