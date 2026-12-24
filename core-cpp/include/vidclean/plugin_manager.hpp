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

private:
    PluginManager() = default;
    ~PluginManager() = default;

    mutable std::mutex mu_;
    std::vector<LoadedPlugin> plugins_;
    bool discovered_ = false;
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

    void reset_temporal();

    // Process one NV12 frame through the entire plugin chain purely in GPU VRAM.
    bool process_nv12_vram(
        const uint8_t* src_y, int src_y_stride,
        const uint8_t* src_uv, int src_uv_stride,
        uint8_t* dst_y, int dst_y_stride,
        uint8_t* dst_uv, int dst_uv_stride,
        int width, int height,
        double pts_sec,
        int64_t frame_index
    );

    std::vector<PluginStepTelemetry> telemetry() const;
    uint64_t total_pixels_modified() const;

private:
    struct ActiveStep {
        const LoadedPlugin* plugin = nullptr;
        void* instance = nullptr;
        uint64_t total_pixels_modified = 0;
        int64_t frames_processed = 0;
        double metric_sum = 0.0;
        std::string last_notes;
    };

    int device_id_ = 0;
    bool ok_ = false;
    std::string error_;
    std::vector<ActiveStep> active_steps_;

    // GPU VRAM scratch buffers (ping-pong for multi-plugin chains + temporal lookback ring)
    uint8_t* d_ping_y_ = nullptr;
    uint8_t* d_ping_uv_ = nullptr;
    uint8_t* d_prev_y_ = nullptr;
    uint8_t* d_prev_uv_ = nullptr;
    int buf_w_ = 0;
    int buf_h_ = 0;
    bool has_prev_ = false;
    double prev_pts_sec_ = 0.0;
    int64_t prev_frame_idx_ = -1;

    bool ensure_vram_buffers(int width, int height);
    void free_vram_buffers();
};

} // namespace vidclean
