#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vidclean {

constexpr int kMaxLogoTemplates = 8;

// A logo template as written by vidclean_ai/logo_detect.py (the same files the removal plugin reads).
struct CommLogoTemplate {
    int x = 0, y = 0, w = 0, h = 0;
    std::string mask_path, gx_path, gy_path;
};

struct CommVideoSample {
    double pts_sec = 0.0;
    float black_score = 0.0f;
    float luma_mean = 0.0f;
    float letterbox_score = 0.0f;
    float bug_corr[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // TL, TR, BL, BR Sobel NCC vs learned BUG template
    float scene_diff = 0.0f;                      // L1 diff vs previous sample (64x36 thumb)
    float hist_diff = 0.0f;                       // 16-bin luma histogram L1 diff vs previous sample
    float top_left_edge_density = 0.0f;           // crisp Sobel edge fraction in top_left (TV-G/TV-PG rating box)
    float top_left_static = 0.0f;                 // temporal stillness of top_left vs moving main frame
    float logo[kMaxLogoTemplates] = {};           // match of each shared logo template (logo_match.cuh)
};

struct CommAudioBin {
    double t_sec = 0.0;
    float rms_db = -90.0f;
    float peak_db = -90.0f;
    float crest_db = 20.0f;       // peak_db - rms_db (lower = heavier commercial loudness compression)
    float high_ratio = 0.0f;      // high-frequency (1k-2kHz) / total energy ratio
    float flux = 0.0f;            // temporal spectral/energy discontinuity
    bool is_silence = false;
    bool is_deep_silence = false; // broadcast digital silence gate (<-54 dBFS)
};

struct DetectedBreak {
    std::string id;
    double start_sec = 0.0;
    double end_sec = 0.0;
    double duration_sec = 0.0;
    double total_score = 0.0;
    double start_score = 0.0;
    double end_score = 0.0;
    double confidence = 0.0;
    double bug_drop_delta = 0.0;
    double bug_return_delta = 0.0;
    double loudness_delta_db = 0.0;
    double cut_rate_per_min = 0.0;
    bool snapped_start_black_silence = false;
    bool snapped_end_black_silence = false;
    double start_fade_score = 0.0;
    double end_fade_score = 0.0;
    bool deep_inspected_end = false;
    bool needs_review = false;
    std::string reasoning;
};

struct CommDetectResult {
    std::string compute_backend = "cuda_sm61_fp32";
    std::string video_path;
    double duration_sec = 0.0;
    double fps = 30.0;
    int dominant_bug_corner = -1; // -1 none, 0=TL, 1=TR, 2=BL, 3=BR
    std::string dominant_bug_name = "none";
    double bug_template_strength = 0.0;
    double elapsed_sec = 0.0;
    int video_samples_processed = 0;
    int audio_bins_processed = 0;
    int logo_templates_used = 0; // 0 = built-in corner reader
    std::vector<DetectedBreak> breaks;
};

// CUDA GPU-accelerated Commercial Signal Extraction Engine (Pascal sm_61 FP32)
class CudaCommercialEngine {
public:
    explicit CudaCommercialEngine(int device_id = 0);
    ~CudaCommercialEngine();

    CudaCommercialEngine(const CudaCommercialEngine&) = delete;
    CudaCommercialEngine& operator=(const CudaCommercialEngine&) = delete;

    bool is_ready() const { return ready_; }
    int dominant_bug_corner() const { return dominant_corner_; }
    double bug_template_strength() const { return bug_strength_; }

    // Zero-copy GPU staging API: accepts NVDEC device pointers (VRAM->VRAM copy, zero PCIe traffic!)
    // or host pointers (fallback for non-NVDEC codecs).
    void reset_temporal_state();
    void clear_staged();
    bool stage_y_plane(
        const uint8_t* y_ptr,
        int stride,
        int width,
        int height,
        double pts_sec,
        bool is_device_ptr
    );
    int staged_count() const { return (int)staged_pts_.size(); }

    // Pass A: Learn 4-corner Sobel edge persistence templates directly from GPU-staged frames (zero host copy!)
    bool learn_bug_templates_from_staged();

    // Pass B/D/E (Video): Run global metrics + 4-corner BUG NCC + GPU temporal diffs (scene_diff, hist_diff,
    // top_left_static) entirely in VRAM; copies only 11 scalar floats/frame back to host!
    bool flush_video_batch(std::vector<CommVideoSample>& out_samples);

    // Shared logo templates. Once loaded, every flushed frame records each template's match; after
    // use_logos() the chosen matches also replace bug_corr, so the break solver reads them.
    int load_logo_templates(const std::vector<CommLogoTemplate>& list);
    int logo_count() const { return (int)logos_.size(); }
    void use_logos(unsigned mask) { logo_mask_ = mask; }
    void compose_logo_signal(CommVideoSample& s) const;

    // Pass B (Audio): Extract 10 Hz loudness, crest compression, high-band ratio, silence & deep-silence on GPU
    bool process_audio_bins(
        const std::vector<float>& pcm_4khz,
        int sample_rate,
        std::vector<CommAudioBin>& out_bins
    );

    // Pass C (GPU Bidirectional Timeline Scoring): Computes R_int, Forward S_start (0->T), and
    // Time-Reversed S_end (T->0) in parallel on GPU!
    bool compute_bidirectional_timeline_gpu(
        int T,
        bool has_strong_bug,
        float med_rms,
        float med_crest,
        float med_cut,
        const std::vector<float>& s_bug,
        const std::vector<float>& g_blk,
        const std::vector<float>& g_sil,
        const std::vector<float>& g_deep_sil,
        const std::vector<float>& g_rms,
        const std::vector<float>& g_crest,
        const std::vector<float>& g_cut,
        const std::vector<float>& g_flux,
        const std::vector<float>& g_lbox,
        std::vector<float>& out_R_int,
        std::vector<float>& out_S_start,
        std::vector<float>& out_S_end
    );

private:
    int device_id_ = 0;
    bool ready_ = false;
    int dominant_corner_ = -1;
    double bug_strength_ = 0.0;
    int staged_w_ = 0;
    int staged_h_ = 0;
    std::vector<double> staged_pts_;
    bool has_prev_temporal_ = false;

    // Persistent GPU VRAM allocations (zero per-batch cudaMalloc churn)
    uint8_t* d_batch_y_ = nullptr;
    size_t d_batch_y_cap_ = 0;
    float* d_bug_templates_ = nullptr; // 4 * (128 * 96) FP32 normalized Sobel edge templates
    float* d_bug_norms_ = nullptr;     // 4 FP32 template L2 norms
    float* d_out_metrics_ = nullptr;   // batch * 11 FP32 metrics (0..7 + 8=scene_diff, 9=hist_diff, 10=tl_static)
    uint8_t* d_out_thumbs_ = nullptr;  // batch * (64 * 36) uint8 thumbs (stays in VRAM!)
    float* d_out_hists_ = nullptr;     // batch * 16 FP32 luma histograms (stays in VRAM!)
    uint8_t* d_prev_thumb_ = nullptr;  // 1 * (64 * 36) uint8 persistent previous frame thumb in VRAM
    float* d_prev_hist_ = nullptr;     // 1 * 16 FP32 persistent previous frame hist in VRAM
    float* d_audio_pcm_ = nullptr;
    size_t d_audio_pcm_cap_ = 0;
    float* d_audio_bins_ = nullptr;
    size_t d_audio_bins_cap_ = 0;

    struct Logo {
        uint8_t* d_mask = nullptr;
        float* d_gx = nullptr;
        float* d_gy = nullptr;
        int x = 0, y = 0, w = 0, h = 0;
    };
    std::vector<Logo> logos_;
    unsigned logo_mask_ = 0;
    float* d_logo_acc_ = nullptr;
};

class TieredMemoryBuffer;

// Entry points for `vidclean-core comdetect` (file path, resident TieredMemoryBuffer, or portable feature dataset)
CommDetectResult run_commercial_signal_detection(
    const std::string& video_path,
    int cuda_device = 0,
    const std::string& dump_features_path = "",
    const std::string& logo_templates_json = ""
);

CommDetectResult eval_commercial_features(
    const std::string& features_path,
    int cuda_device = 0
);

using ComdetectProgressFn = std::function<void(
    int64_t frames_done,
    int64_t total_frames,
    double fps,
    double current_pts_sec,
    double duration_sec,
    const char* stage_label
)>;

CommDetectResult run_commercial_signal_detection_tiered(
    const TieredMemoryBuffer& buf,
    int cuda_device = 0,
    ComdetectProgressFn progress_cb = nullptr,
    const std::string& dump_features_path = "",
    const std::string& logo_templates_json = "",
    bool features_only = false
);

} // namespace vidclean
