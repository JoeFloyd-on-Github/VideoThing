#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <array>

namespace vidclean {

struct StreamInfo {
    std::string path;
    std::string container_format;
    std::string video_codec;
    std::string video_profile;
    int width = 0;
    int height = 0;
    int fps_num = 30000;
    int fps_den = 1001;
    double fps = 29.97;
    int time_base_num = 1;
    int time_base_den = 90000;
    int64_t video_bitrate = 0;
    std::string field_order = "progressive";
    std::string pix_fmt = "yuv420p";

    std::string audio_codec;
    int audio_channels = 0;
    int audio_sample_rate = 0;
    int64_t audio_bitrate = 0;
    int audio_frame_size = 1024;

    double duration_sec = 0.0;
    int64_t total_video_frames = 0;
    int64_t total_keyframes = 0;
    double avg_gop_sec = 0.0;
    double max_gop_sec = 0.0;
    int64_t bitstream_decode_errors = 0;
    bool has_edit_list_offset = false;
};

struct FrameTelemetry {
    int64_t frame_idx = 0;
    double pts_sec = 0.0;
    bool is_keyframe = false;
    char pict_type = 'U';
    float luma_mean = 0.0f;
    float luma_std = 0.0f;
    float black_score = 0.0f;
    float scene_diff = 0.0f;
    float comb_score = 0.0f;         // Baked-in interlacing / combing metric
    float block_score = 0.0f;        // 8x8 / 16x16 DCT macroblocking metric
    float chroma_anomaly = 0.0f;     // Localized green/magenta MPEG-2 dropout burst metric
    float banner_energy = 0.0f;      // Lower-third / upper-third transient overlay metric
    std::array<float, 4> corner_edge{0.0f, 0.0f, 0.0f, 0.0f}; // TL, TR, BL, BR
    float audio_rms_db = -96.0f;
    uint64_t dhash = 0;
};

struct DefectEvent {
    std::string type;       // baked_dropout, combing_burst, heavy_blocking, freeze_frame, transient_banner, static_bug
    double start_sec = 0.0;
    double end_sec = 0.0;
    double severity = 0.0;  // 0.0 - 1.0
    std::string region;     // full, lower_third, top_left, top_right, bottom_left, bottom_right
    std::string details;
};

struct StaticBugInfo {
    bool detected = false;
    std::string corner;     // top_left, top_right, bottom_left, bottom_right
    double persistence_ratio = 0.0;
    double edge_strength = 0.0;
    double intrusiveness_score = 0.0; // 0.0 - 1.0
};

struct DeinterlaceDiagnosis {
    std::string classification; // clean_progressive, still_interlaced_combed, telecine_cadence_judder, field_blended_ghosting, crude_deinterlace_aliasing
    double mean_comb_score = 0.0;
    double p95_comb_score = 0.0;
    double duplicate_frame_ratio = 0.0;
    bool periodic_3_2_cadence = false;
    double mean_block_score = 0.0;
    double p95_block_score = 0.0;
    std::string recommended_preset;
    std::string explanation;
};

struct QualitySummary {
    double overall_score = 100.0;       // 0 - 100
    double integrity_score = 100.0;     // Penalizes baked dropouts, freezes, decode errors
    double compression_score = 100.0;   // Penalizes 8x8/16x16 blocking and low bitrate
    double deinterlace_score = 100.0;   // Penalizes combing, cadence judder, aliasing
    double bug_cleanliness_score = 100.0; // Penalizes static BUGs and animated promo banners
    int baked_dropout_count = 0;
    int freeze_event_count = 0;
    int transient_banner_count = 0;
    double banner_duration_sec = 0.0;
};

struct AnalysisResult {
    StreamInfo stream;
    DeinterlaceDiagnosis deinterlace;
    QualitySummary quality;
    std::vector<StaticBugInfo> static_bugs;
    std::vector<double> keyframe_pts;
    std::vector<DefectEvent> defects;
    std::vector<FrameTelemetry> timeline; // 1 entry per analyzed frame
    std::string compute_backend = "cpu";
};

struct CutSegment {
    std::string source_path;
    double start_sec = 0.0;
    double end_sec = 0.0;
    std::string label; // e.g., "show_act_1", "rescue_splice_from_B"
};

struct SmartCutPlan {
    std::string mode = "smart_boundary"; // "strict_keyframe" or "smart_boundary"
    double keyframe_snap_tolerance_sec = 0.12;
    std::vector<CutSegment> segments;
    std::string continuous_audio_source; // Optional: override audio source for seamless cross-version splice
};

struct CutExecutionDetail {
    int segment_index = 0;
    std::string source_path;
    double requested_start_sec = 0.0;
    double requested_end_sec = 0.0;
    double actual_start_sec = 0.0;
    double actual_end_sec = 0.0;
    bool used_boundary_reencode = false;
    int64_t copied_video_packets = 0;
    int64_t reencoded_video_packets = 0;
    double boundary_av_drift_ms = 0.0;
};

struct AssemblyReport {
    std::string output_path;
    std::string mode;
    int64_t total_video_packets_copied = 0;
    int64_t total_video_packets_reencoded = 0;
    double lossless_packet_pct = 100.0;
    double max_cumulative_av_drift_ms = 0.0;
    double final_av_drift_ms = 0.0;
    double output_duration_sec = 0.0;
    std::vector<CutExecutionDetail> cuts;
};

// Public engine entry points
AnalysisResult analyze_video(const std::string& path, double sample_fps = 0.0);
AssemblyReport execute_smartcut(const SmartCutPlan& plan, const std::string& output_path);

#ifdef VIDCLEAN_HAS_CUDA
struct CudaFrameMetrics {
    float luma_mean;
    float luma_std;
    float black_score;
    float comb_score;
    float block_score;
    float chroma_anomaly;
    float banner_energy;
};
bool cuda_compute_frame_metrics(
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int width, int height,
    CudaFrameMetrics& out_metrics,
    bool is_nv12 = false
);

// Double-buffered 64-frame batched GPU pipeline (overlaps CPU decode with P40 CUDA execution)
class CudaBatchPipeline {
public:
    explicit CudaBatchPipeline(int batch_size = 64);
    ~CudaBatchPipeline();
    CudaBatchPipeline(const CudaBatchPipeline&) = delete;
    CudaBatchPipeline& operator=(const CudaBatchPipeline&) = delete;

    // Enqueue one frame (returns false if CUDA is unavailable -> caller falls back to CPU)
    bool enqueue(
        size_t timeline_idx,
        const uint8_t* y_plane, int y_stride,
        const uint8_t* u_plane, int u_stride,
        const uint8_t* v_plane, int v_stride,
        int width, int height,
        bool is_nv12,
        std::vector<FrameTelemetry>& timeline
    );

    // Flush all in-flight GPU batches and populate remaining timeline metrics
    void flush(std::vector<FrameTelemetry>& timeline);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};
#endif

} // namespace vidclean
