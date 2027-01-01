#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace vidclean {

class TieredMemoryBuffer;

using ProgressCallbackFn = std::function<void(
    int64_t frames_done,
    int64_t total_frames,
    double fps,
    double current_pts_sec,
    double duration_sec,
    const char* stage_label
)>;

struct RemasterOptions {
    bool enable_decomb = true;      // Legacy toggle -> maps to deinterlace@latest plugin when plugin_chain_json is empty
    bool enable_deblock = true;     // Legacy toggle -> maps to deblock@latest plugin when plugin_chain_json is empty
    std::string plugin_chain_json;  // Optional ordered JSON array of {"id","version","params"} versioned plugins
    int target_bitrate_kbps = 0;    // 0 = auto-match source bitrate, <0 = lossless NVENC (qp=0) for exact eval
    int audio_bitrate_kbps = 0;     // 0 = copy original audio bitstream, >0 = transcode audio to target kbps
    std::string video_codec = "h264_nvenc";      // "h264_nvenc", "hevc_nvenc", "h264_nvenc_lossless"
    std::string container_format = "mp4";        // "mp4", "mkv", "mov"
    int cq = 0;                                  // Optional explicit NVENC CQ (0 = auto from bitrate)
    int compute_gpu = 0;            // GPU for NVDEC + CUDA repair + NVENC
    int prefer_storage_gpu = -1;    // GPU for output TieredMemoryBuffer (-1 = auto)
    std::string output_label = "remastered.mp4";
    std::string metadata_json;      // Optional JSON dict of custom MP4 metadata tags (vidclean_stream_uid, content_fp, etc.)
    ProgressCallbackFn progress_cb; // Optional live progress callback (~2 Hz)
};

struct RemasterResult {
    int64_t output_handle = -1;
    std::string output_tier = "none";
    int output_gpu = -1;
    int64_t output_bytes = 0;
    int64_t frames_encoded = 0;
    double output_duration_sec = 0.0;
    double elapsed_sec = 0.0;
    double fps = 0.0;
    std::string backend = "nvdec_cuda_plugin_nvenc_vram";
    uint64_t total_pixels_modified = 0;
    std::string plugin_telemetry_json = "[]";
};

// CUDA NV12 surface artifact-repair wrapper (operates directly on GPU VRAM NV12 planes!)
class CudaNv12RepairEngine {
public:
    explicit CudaNv12RepairEngine(int device_id = 0);
    ~CudaNv12RepairEngine();

    CudaNv12RepairEngine(const CudaNv12RepairEngine&) = delete;
    CudaNv12RepairEngine& operator=(const CudaNv12RepairEngine&) = delete;

    void reset_temporal();

    // Process one NV12 frame purely in GPU VRAM:
    //   src_y/src_uv (NVDEC device ptrs) -> dst_y/dst_uv (NVENC device ptrs)
    bool process_nv12_vram(
        const uint8_t* src_y, int src_y_stride,
        const uint8_t* src_uv, int src_uv_stride,
        uint8_t* dst_y, int dst_y_stride,
        uint8_t* dst_uv, int dst_uv_stride,
        int width, int height,
        bool enable_decomb,
        bool enable_deblock
    );

private:
    int device_id_ = 0;
    uint8_t* d_prev_y_ = nullptr;
    size_t d_prev_y_cap_ = 0;
    bool has_prev_ = false;
};

// Fused Zero-Copy GPU Cut + Artifact Repair + NVENC Remaster:
// Reads kept show segments directly from `src_buf` (GPU VRAM), decodes via NVDEC into VRAM,
// runs custom CUDA NV12 decombing + deblocking in VRAM, encodes via h264_nvenc from VRAM,
// and stores the remastered MP4 into TieredVideoStore (Tier 1 VRAM -> Tier 2 RAM -> Tier 3 Disk).
RemasterResult remaster_tiered_segments(
    const TieredMemoryBuffer& src_buf,
    const std::vector<std::pair<double, double>>& keep_segments,
    const RemasterOptions& opts
);

// Flush a resident TieredMemoryBuffer to disk ONCE, optionally applying a lossless
// audio-packet timestamp shift (`audio_offset_ms`) in memory when |audio_offset_ms| >= 15 ms.
bool flush_tiered_with_resync(
    const TieredMemoryBuffer& buf,
    const std::string& out_path,
    double audio_offset_ms = 0.0,
    const std::string& container_format = "mp4"
);

// GPU NV12 (VRAM) -> resized BGR24 (VRAM -> host dst) helper for Lip-Sync / VLM extraction
bool nv12_vram_to_bgr24_resize(
    const uint8_t* d_y, int y_stride,
    const uint8_t* d_uv, int uv_stride,
    int src_w, int src_h,
    uint8_t* h_bgr_dst,
    int dst_w, int dst_h,
    int device_id = 0
);

// Retrieve the most recent live PROCESSED GPU output frame (960x540 BGR24) captured during
// `remaster_tiered_segments` (returns true if a fresh processed frame is available).
bool get_live_remaster_frame_bgr(
    uint8_t* h_bgr_dst,
    int dst_w,
    int dst_h,
    double* out_pts_sec = nullptr
);

// DirectShow-style Multi-Tap Live Mastering Bank: inspect available taps & fetch ANY tap (0=Source .. N=Final, -1=Final).
std::string get_live_remaster_taps_json();
bool get_live_remaster_tap_frame_bgr(
    int tap_idx,
    uint8_t* h_bgr_dst,
    int dst_w,
    int dst_h,
    double* out_pts_sec = nullptr
);

// Extract mono float32 audio directly from a VRAM-resident TieredMemoryBuffer (zero ffmpeg subprocesses!)
int64_t extract_audio_f32_tiered(
    const TieredMemoryBuffer& buf,
    double start_sec,
    double duration_sec,
    int sample_rate,
    float* out_pcm,
    int64_t max_samples
);

// Extract resized BGR24 frames at target_fps directly from a VRAM-resident TieredMemoryBuffer
// via NVDEC -> CUDA nv12_to_bgr24_resize_kernel (zero ffmpeg subprocesses, zero disk reads!)
int extract_video_bgr24_tiered(
    const TieredMemoryBuffer& buf,
    double start_sec,
    double duration_sec,
    double target_fps,
    int dst_w,
    int dst_h,
    int compute_gpu,
    uint8_t* out_bgr_buf,
    int max_frames
);

// Zero-MP4 Raw VRAM Evaluation Session (Test Bench mode: NVDEC -> CUDA Plugin Chain -> raw NV12 in VRAM, NO NVENC!)
struct RawEvalResult {
    int64_t raw_session_id = -1;
    int width = 0;
    int height = 0;
    int frames_processed = 0;
    int frames_stored = 0;
    int store_stride = 1;
    double source_fps = 0.0;
    double stored_fps = 0.0;
    double elapsed_sec = 0.0;
    double fps = 0.0;
    uint64_t total_pixels_modified = 0;
    std::string plugin_telemetry_json = "[]";
    std::string taps_json = "[]";
};

RawEvalResult eval_raw_vram_clip(
    const TieredMemoryBuffer& src_buf,
    double start_sec,
    double duration_sec,
    const std::string& plugin_chain_json,
    int compute_gpu = 0,
    int max_stored_frames = 900
);

// Pull a single uncompressed frame (orig or proc) directly from a GPU-VRAM RawEvalSession as resized BGR24
bool eval_raw_vram_get_frame_bgr(
    int64_t raw_session_id,
    int frame_idx,
    bool is_proc,
    int dst_w,
    int dst_h,
    uint8_t* h_bgr_dst
);

// Pull a single uncompressed frame from ANY pipeline tap (0=Source, 1..N=After Plugin K, -1=Final) in GPU VRAM!
bool eval_raw_vram_get_tap_frame_bgr(
    int64_t raw_session_id,
    int tap_idx,
    int frame_idx,
    int dst_w,
    int dst_h,
    uint8_t* h_bgr_dst
);

void eval_raw_vram_release(int64_t raw_session_id);
void eval_raw_vram_release_all();

// Thread-safe atomic cancellation signal for active in-process GPU VRAM remaster loops.
void request_gpu_remaster_cancel();
uint64_t gpu_remaster_cancel_epoch();

} // namespace vidclean
