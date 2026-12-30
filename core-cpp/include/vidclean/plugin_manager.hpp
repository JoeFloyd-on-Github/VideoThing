#pragma once

#include "vidclean/plugin_abi.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace vidclean {

struct PluginInfo {
    std::string id;
    std::string version;
    std::string display_name;
    std::string category;
    int stage_order = 500;
    std::string description;
    int lookback_frames = 0;
    int lookahead_frames = 0;
    bool self_calibrating = true;
    std::string params_schema_json = "[]";
    std::string compatibility_json = "{}";
    std::string library_path;
};

struct PluginChainStep {
    std::string id;
    std::string version;      // empty or "latest" -> highest SemVer for `id`
    std::string params_json;  // optional JSON object, "{}" if omitted
};

struct ChainValidationResult {
    bool valid = true;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    std::vector<PluginChainStep> resolved_chain;
    std::vector<PluginChainStep> suggested_order;
};

struct LoadedPlugin {
    PluginInfo info;
    void* dl_handle = nullptr;
    VcPluginDescribeFn describe_fn = nullptr;
    VcPluginCreateFn create_fn = nullptr;
    VcPluginResetFn reset_fn = nullptr;
    VcPluginProcessFn process_fn = nullptr;
    VcPluginDestroyFn destroy_fn = nullptr;
};

struct PluginStepTelemetry {
    std::string id;
    std::string version;
    uint64_t total_pixels_modified = 0;
    int64_t frames_processed = 0;
    double mean_primary_metric = 0.0;
    std::string last_notes;
};

// Singleton registry that discovers and loads versioned GPU processor `.so` plugins via dlopen.
class PluginManager {
public:
    static PluginManager& instance();

    // Scan `dir` (or default plugin dir if empty) for `*.so` processor plugins.
    // Safe to call repeatedly to hot-discover newly built plugin versions.
    int discover_plugins(const std::string& dir = "");

    std::vector<PluginInfo> list_plugins() const;
    std::string list_plugins_json() const;

    const LoadedPlugin* find_plugin(const std::string& id, const std::string& version = "") const;

    // Validate an ordered processor chain against each plugin's compatibility rules.
    ChainValidationResult validate_chain(const std::vector<PluginChainStep>& chain) const;
    std::string validate_chain_json(const std::string& chain_json) const;

    static std::vector<PluginChainStep> parse_chain_json(const std::string& chain_json);
    static std::string default_plugin_dir();

    // Register / query bidirectional Host AI service callback for plugins
    void set_ai_inpaint_callback(VcHostAiInpaintFn cb, void* user_data);
    const VcHostServices* host_services() const;

private:
    PluginManager() = default;
    ~PluginManager() = default;

    mutable std::mutex mu_;
    std::vector<LoadedPlugin> plugins_;
    bool discovered_ = false;
    VcHostServices host_services_{sizeof(VcHostServices), nullptr, nullptr};
};

// Executes a validated chain of versioned GPU processor plugins purely in GPU VRAM.
class PluginChainRunner {
public:
    PluginChainRunner(int device_id, const std::vector<PluginChainStep>& chain);
    ~PluginChainRunner();

    PluginChainRunner(const PluginChainRunner&) = delete;
    PluginChainRunner& operator=(const PluginChainRunner&) = delete;

    bool ok() const { return ok_; }
    const std::string& error() const { return error_; }
    bool empty() const { return active_steps_.empty(); }
    bool needs_lookahead() const { return max_lookahead_ > 0; }

    void reset_temporal();

    // Process one NV12 frame through the entire plugin chain purely in GPU VRAM (no lookahead).
    bool process_nv12_vram(
        const uint8_t* src_y, int src_y_stride,
        const uint8_t* src_uv, int src_uv_stride,
        uint8_t* dst_y, int dst_y_stride,
        uint8_t* dst_uv, int dst_uv_stride,
        int width, int height,
        double pts_sec,
        int64_t frame_index
    );

    // Lookahead-aware streaming API (purely in GPU VRAM):
    // Returns 1 if an output frame was written to dst (with its PTS in `out_pts_sec`),
    // 0 if the frame was buffered awaiting lookahead, or -1 on error.
    int push_and_process_nv12_vram(
        const uint8_t* src_y, int src_y_stride,
        const uint8_t* src_uv, int src_uv_stride,
        uint8_t* dst_y, int dst_y_stride,
        uint8_t* dst_uv, int dst_uv_stride,
        int width, int height,
        double pts_sec,
        int64_t frame_index,
        double* out_pts_sec
    );

    // Flush the final buffered frame at end-of-segment (returns 1 if written, 0 if empty, -1 on error).
    int flush_one_nv12_vram(
        uint8_t* dst_y, int dst_y_stride,
        uint8_t* dst_uv, int dst_uv_stride,
        double* out_pts_sec
    );

    std::vector<PluginStepTelemetry> telemetry() const;
    uint64_t total_pixels_modified() const;
    int max_lookahead() const { return max_lookahead_; }

private:
    struct ActiveStep {
        const LoadedPlugin* plugin = nullptr;
        void* instance = nullptr;
        uint64_t total_pixels_modified = 0;
        int64_t frames_processed = 0;
        double metric_sum = 0.0;
        std::string last_notes;
    };

    struct VramSlot {
        uint8_t* d_y = nullptr;
        uint8_t* d_uv = nullptr;
        double pts_sec = 0.0;
        int64_t frame_index = -1;
        bool valid = false;
    };

    int device_id_ = 0;
    bool ok_ = false;
    int max_lookback_ = 0;
    int max_lookahead_ = 0;
    std::string error_;
    std::vector<ActiveStep> active_steps_;

    // GPU VRAM scratch buffers: ping-pong for multi-plugin chains + arbitrary [-lookback .. +lookahead] VRAM window
    uint8_t* d_ping_y_ = nullptr;
    uint8_t* d_ping_uv_ = nullptr;
    uint8_t* d_prev_y_ = nullptr;
    uint8_t* d_prev_uv_ = nullptr;
    std::vector<VramSlot> ring_pool_;   // Pre-allocated VRAM slots (size = max_lookback_ + max_lookahead_ + 2)
    std::vector<int> ring_queue_;       // Ordered indices into ring_pool_ of buffered frames
    int ring_center_pos_ = 0;           // Index inside ring_queue_ of the next center frame to process
    int buf_w_ = 0;
    int buf_h_ = 0;
    bool has_prev_ = false;
    double prev_pts_sec_ = 0.0;
    int64_t prev_frame_idx_ = -1;

    bool run_window_vram(
        const VcGpuFrameView* window, int window_len, int center_idx,
        uint8_t* dst_y, int dst_y_stride,
        uint8_t* dst_uv, int dst_uv_stride
    );
    bool ensure_vram_buffers(int width, int height);
    void free_vram_buffers();
};

} // namespace vidclean
