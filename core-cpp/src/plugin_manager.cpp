#include "vidclean/plugin_manager.hpp"

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace vidclean {

namespace {

// Compare SemVer strings like "2.0.0" vs "1.10.0"
std::vector<int> parse_semver(const std::string& v) {
    std::vector<int> parts;
    std::stringstream ss(v);
    std::string item;
    while (std::getline(ss, item, '.')) {
        try {
            parts.push_back(std::stoi(item));
        } catch (...) {
            parts.push_back(0);
        }
    }
    while (parts.size() < 3) parts.push_back(0);
    return parts;
}

bool semver_gt(const std::string& a, const std::string& b) {
    return parse_semver(a) > parse_semver(b);
}

json safe_parse_json(const std::string& s, const json& fallback) {
    if (s.empty()) return fallback;
    try {
        return json::parse(s);
    } catch (...) {
        return fallback;
    }
}

} // namespace

PluginManager& PluginManager::instance() {
    static PluginManager mgr;
    return mgr;
}

void PluginManager::set_ai_inpaint_callback(VcHostAiInpaintFn cb, void* user_data) {
    std::lock_guard<std::mutex> lk(mu_);
    host_services_.struct_size = sizeof(VcHostServices);
    host_services_.ai_inpaint = cb;
    host_services_.user_data = user_data;
}

const VcHostServices* PluginManager::host_services() const {
    return host_services_.ai_inpaint ? &host_services_ : nullptr;
}

std::string PluginManager::default_plugin_dir() {
    if (const char* env_dir = std::getenv("VIDCLEAN_PLUGIN_DIR")) {
        if (*env_dir) return std::string(env_dir);
    }
    // Resolve relative to libvidclean_core.so / executable location via dladdr
    Dl_info dli{};
    if (dladdr((void*)&PluginManager::default_plugin_dir, &dli) && dli.dli_fname) {
        fs::path p = fs::path(dli.dli_fname).parent_path() / "plugins";
        if (fs::exists(p) && fs::is_directory(p)) {
            return p.string();
        }
    }
    if (const char* root = std::getenv("VIDCLEAN_ROOT")) {
        if (*root) {
            fs::path p = fs::path(root) / "core-cpp" / "build" / "plugins";
            if (fs::exists(p) && fs::is_directory(p)) return p.string();
        }
    }
    return "/home/jfloyd/GitHub/VideoThing/core-cpp/build/plugins";
}

int PluginManager::discover_plugins(const std::string& dir) {
    std::lock_guard<std::mutex> lock(mu_);
    std::string search_dir = dir.empty() ? default_plugin_dir() : dir;
    if (!fs::exists(search_dir) || !fs::is_directory(search_dir)) {
        discovered_ = true;
        return static_cast<int>(plugins_.size());
    }

    std::set<std::string> already_loaded_paths;
    for (const auto& lp : plugins_) {
        already_loaded_paths.insert(lp.info.library_path);
    }

    for (const auto& entry : fs::directory_iterator(search_dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".so") continue;
        std::string full_path = fs::canonical(entry.path()).string();
        if (already_loaded_paths.count(full_path)) continue;

        void* handle = dlopen(full_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::cerr << "[vidclean-plugins] dlopen failed for " << full_path << ": " << dlerror() << "\n";
            continue;
        }

        auto describe_fn = reinterpret_cast<VcPluginDescribeFn>(dlsym(handle, "vidclean_plugin_describe"));
        auto create_fn   = reinterpret_cast<VcPluginCreateFn>(dlsym(handle, "vidclean_plugin_create"));
        auto reset_fn    = reinterpret_cast<VcPluginResetFn>(dlsym(handle, "vidclean_plugin_reset"));
        auto process_fn  = reinterpret_cast<VcPluginProcessFn>(dlsym(handle, "vidclean_plugin_process"));
        auto destroy_fn  = reinterpret_cast<VcPluginDestroyFn>(dlsym(handle, "vidclean_plugin_destroy"));

        if (!describe_fn || !create_fn || !reset_fn || !process_fn || !destroy_fn) {
            std::cerr << "[vidclean-plugins] missing ABI symbols in " << full_path << "\n";
            dlclose(handle);
            continue;
        }

        const VcPluginDescriptor* desc = describe_fn();
        if (!desc || desc->abi_version != VIDCLEAN_PLUGIN_ABI_VERSION || !desc->id || !desc->version) {
            std::cerr << "[vidclean-plugins] incompatible ABI version in " << full_path << "\n";
            dlclose(handle);
            continue;
        }

        LoadedPlugin lp;
        lp.info.id = desc->id;
        lp.info.version = desc->version;
        lp.info.display_name = desc->display_name ? desc->display_name : desc->id;
        lp.info.category = desc->category ? desc->category : "general";
        lp.info.stage_order = desc->stage_order;
        lp.info.description = desc->description ? desc->description : "";
        lp.info.lookback_frames = desc->lookback_frames;
        lp.info.lookahead_frames = desc->lookahead_frames;
        lp.info.self_calibrating = (desc->self_calibrating != 0);
        lp.info.params_schema_json = desc->params_schema_json ? desc->params_schema_json : "[]";
        lp.info.compatibility_json = desc->compatibility_json ? desc->compatibility_json : "{}";
        lp.info.library_path = full_path;
        lp.dl_handle = handle;
        lp.describe_fn = describe_fn;
        lp.create_fn = create_fn;
        lp.reset_fn = reset_fn;
        lp.process_fn = process_fn;
        lp.destroy_fn = destroy_fn;

        // Replace if same id@version already exists
        plugins_.erase(
            std::remove_if(plugins_.begin(), plugins_.end(), [&](const LoadedPlugin& x) {
                return x.info.id == lp.info.id && x.info.version == lp.info.version;
            }),
            plugins_.end()
        );
        plugins_.push_back(std::move(lp));
    }

    // Sort deterministically by stage_order, id, newest version first
    std::sort(plugins_.begin(), plugins_.end(), [](const LoadedPlugin& a, const LoadedPlugin& b) {
        if (a.info.stage_order != b.info.stage_order) return a.info.stage_order < b.info.stage_order;
        if (a.info.id != b.info.id) return a.info.id < b.info.id;
        return semver_gt(a.info.version, b.info.version);
    });

    discovered_ = true;
    return static_cast<int>(plugins_.size());
}

std::vector<PluginInfo> PluginManager::list_plugins() const {
    if (!discovered_) {
        const_cast<PluginManager*>(this)->discover_plugins();
    }
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<PluginInfo> out;
    out.reserve(plugins_.size());
    for (const auto& lp : plugins_) out.push_back(lp.info);
    return out;
}

std::string PluginManager::list_plugins_json() const {
    auto list = list_plugins();
    json arr = json::array();
    for (const auto& p : list) {
        arr.push_back({
            {"id", p.id},
            {"version", p.version},
            {"key", p.id + "@" + p.version},
            {"display_name", p.display_name},
            {"category", p.category},
            {"stage_order", p.stage_order},
            {"description", p.description},
            {"lookback_frames", p.lookback_frames},
            {"lookahead_frames", p.lookahead_frames},
            {"self_calibrating", p.self_calibrating},
            {"params_schema", safe_parse_json(p.params_schema_json, json::array())},
            {"compatibility", safe_parse_json(p.compatibility_json, json::object())},
            {"library_path", p.library_path},
        });
    }
    return arr.dump();
}

const LoadedPlugin* PluginManager::find_plugin(const std::string& id, const std::string& version) const {
    if (!discovered_) {
        const_cast<PluginManager*>(this)->discover_plugins();
    }
    std::lock_guard<std::mutex> lock(mu_);
    const LoadedPlugin* best = nullptr;
    bool want_latest = version.empty() || version == "latest";
    for (const auto& lp : plugins_) {
        if (lp.info.id != id) continue;
        if (!want_latest) {
            if (lp.info.version == version) return &lp;
        } else {
            if (!best || semver_gt(lp.info.version, best->info.version)) {
                best = &lp;
            }
        }
    }
    return best;
}

std::vector<PluginChainStep> PluginManager::parse_chain_json(const std::string& chain_json) {
    std::vector<PluginChainStep> steps;
    if (chain_json.empty()) return steps;
    try {
        auto j = json::parse(chain_json);
        if (!j.is_array()) return steps;
        for (const auto& item : j) {
            if (!item.is_object()) continue;
            PluginChainStep st;
            st.id = item.value("id", "");
            st.version = item.value("version", "");
            if (item.contains("params") && item["params"].is_object()) {
                st.params_json = item["params"].dump();
            } else {
                st.params_json = "{}";
            }
            if (!st.id.empty()) steps.push_back(std::move(st));
        }
    } catch (...) {
    }
    return steps;
}

ChainValidationResult PluginManager::validate_chain(const std::vector<PluginChainStep>& chain) const {
    if (!discovered_) {
        const_cast<PluginManager*>(this)->discover_plugins();
    }
    ChainValidationResult res;
    std::vector<const LoadedPlugin*> loaded;
    loaded.reserve(chain.size());

    // 1. Resolve all requested plugins
    for (const auto& st : chain) {
        const LoadedPlugin* lp = find_plugin(st.id, st.version);
        if (!lp) {
            res.valid = false;
            res.errors.push_back(
                "Processor plugin not found: " + st.id + (st.version.empty() ? "" : ("@" + st.version))
            );
            continue;
        }
        loaded.push_back(lp);
        PluginChainStep resolved = st;
        resolved.version = lp->info.version;
        if (resolved.params_json.empty()) resolved.params_json = "{}";
        res.resolved_chain.push_back(std::move(resolved));
    }

    if (!res.valid) return res;

    // 2. Check exclusive categories, explicit conflicts, and ordering constraints
    std::map<std::string, std::vector<std::string>> seen_categories;
    for (size_t i = 0; i < loaded.size(); ++i) {
        const auto& a = loaded[i]->info;
        json compat_a = safe_parse_json(a.compatibility_json, json::object());
        bool excl = compat_a.value("exclusive_category", false);
        seen_categories[a.category].push_back(a.id + "@" + a.version);
        if (excl && seen_categories[a.category].size() > 1) {
            res.valid = false;
            res.errors.push_back(
                "Incompatible chain: multiple plugins in exclusive category '" + a.category + "' (" +
                seen_categories[a.category][0] + " and " + a.id + "@" + a.version + ")."
            );
        }

        // Check pairwise rules against every other plugin j in the chain
        auto conflicts = compat_a.value("conflicts_with", std::vector<std::string>{});
        auto must_precede = compat_a.value("must_precede_categories", std::vector<std::string>{});
        auto must_follow  = compat_a.value("must_follow_categories", std::vector<std::string>{});

        for (size_t j = 0; j < loaded.size(); ++j) {
            if (i == j) continue;
            const auto& b = loaded[j]->info;
            std::string b_key = b.id + "@" + b.version;

            for (const auto& c : conflicts) {
                if (c == b.id || c == b_key || c == ("category:" + b.category)) {
                    res.valid = false;
                    res.errors.push_back(
                        a.id + "@" + a.version + " conflicts with " + b_key + "."
                    );
                }
            }
            // If A must precede B's category, then index i must be < j
            for (const auto& cat : must_precede) {
                if (b.category == cat && i > j) {
                    res.valid = false;
                    res.errors.push_back(
                        a.id + "@" + a.version + " (" + a.category + ") must run BEFORE " +
                        b_key + " (" + b.category + ")."
                    );
                }
            }
            // If A must follow B's category, then index i must be > j
            for (const auto& cat : must_follow) {
                if (b.category == cat && i < j) {
                    res.valid = false;
                    res.errors.push_back(
                        a.id + "@" + a.version + " (" + a.category + ") must run AFTER " +
                        b_key + " (" + b.category + ")."
                    );
                }
            }
        }
    }

    // Build canonical suggested order sorted by stage_order
    std::vector<size_t> order(loaded.size());
    for (size_t i = 0; i < loaded.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return loaded[a]->info.stage_order < loaded[b]->info.stage_order;
    });
    for (size_t idx : order) {
        res.suggested_order.push_back(res.resolved_chain[idx]);
    }
    if (res.valid) {
        for (size_t i = 0; i < order.size(); ++i) {
            if (order[i] != i) {
                res.warnings.push_back("Chain order differs from canonical stage_order; consider auto-ordering.");
                break;
            }
        }
    }
    return res;
}

std::string PluginManager::validate_chain_json(const std::string& chain_json) const {
    auto steps = parse_chain_json(chain_json);
    auto v = validate_chain(steps);
    auto steps_to_json = [](const std::vector<PluginChainStep>& s) {
        json arr = json::array();
        for (const auto& st : s) {
            arr.push_back({
                {"id", st.id},
                {"version", st.version},
                {"params", safe_parse_json(st.params_json, json::object())},
            });
        }
        return arr;
    };
    json out = {
        {"valid", v.valid},
        {"errors", v.errors},
        {"warnings", v.warnings},
        {"resolved_chain", steps_to_json(v.resolved_chain)},
        {"suggested_order", steps_to_json(v.suggested_order)},
    };
    return out.dump();
}

// ============================================================================
// PluginChainRunner (GPU VRAM multi-plugin execution engine)
// ============================================================================

PluginChainRunner::PluginChainRunner(int device_id, const std::vector<PluginChainStep>& chain)
    : device_id_(device_id) {
    cudaSetDevice(device_id_);
    cudaFree(0);

    auto& mgr = PluginManager::instance();
    auto val = mgr.validate_chain(chain);
    if (!val.valid) {
        error_ = val.errors.empty() ? "Invalid plugin chain" : val.errors[0];
        ok_ = false;
        return;
    }

    for (const auto& st : val.resolved_chain) {
        const LoadedPlugin* lp = mgr.find_plugin(st.id, st.version);
        if (!lp) {
            error_ = "Plugin disappeared: " + st.id + "@" + st.version;
            ok_ = false;
            return;
        }
        void* inst = lp->create_fn(device_id_, st.params_json.c_str());
        if (!inst) {
            error_ = "Failed to instantiate plugin: " + st.id + "@" + st.version;
            ok_ = false;
            return;
        }
        ActiveStep as;
        as.plugin = lp;
        as.instance = inst;
        if (lp->info.lookback_frames > max_lookback_) {
            max_lookback_ = lp->info.lookback_frames;
        }
        if (lp->info.lookahead_frames > max_lookahead_) {
            max_lookahead_ = lp->info.lookahead_frames;
        }
        active_steps_.push_back(std::move(as));
    }
    ok_ = true;
}

PluginChainRunner::~PluginChainRunner() {
    for (auto& st : active_steps_) {
        if (st.plugin && st.instance) {
            st.plugin->destroy_fn(st.instance);
            st.instance = nullptr;
        }
    }
    free_vram_buffers();
}

void PluginChainRunner::reset_temporal() {
    has_prev_ = false;
    prev_frame_idx_ = -1;
    ring_queue_.clear();
    ring_center_pos_ = 0;
    for (auto& sl : ring_pool_) {
        sl.valid = false;
        sl.frame_index = -1;
    }
    for (auto& st : active_steps_) {
        if (st.plugin && st.instance) {
            st.plugin->reset_fn(st.instance);
        }
    }
}

void PluginChainRunner::free_vram_buffers() {
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(device_id_);
    if (d_ping_y_)  { cudaFree(d_ping_y_);  d_ping_y_ = nullptr; }
    if (d_ping_uv_) { cudaFree(d_ping_uv_); d_ping_uv_ = nullptr; }
    if (d_prev_y_)  { cudaFree(d_prev_y_);  d_prev_y_ = nullptr; }
    if (d_prev_uv_) { cudaFree(d_prev_uv_); d_prev_uv_ = nullptr; }
    for (auto& sl : ring_pool_) {
        if (sl.d_y)  { cudaFree(sl.d_y);  sl.d_y = nullptr; }
        if (sl.d_uv) { cudaFree(sl.d_uv); sl.d_uv = nullptr; }
        sl.valid = false;
    }
    ring_pool_.clear();
    ring_queue_.clear();
    ring_center_pos_ = 0;
    buf_w_ = 0;
    buf_h_ = 0;
    has_prev_ = false;
    if (prev_dev != device_id_) cudaSetDevice(prev_dev);
}

bool PluginChainRunner::ensure_vram_buffers(int width, int height) {
    int needed_slots = std::max(3, max_lookback_ + max_lookahead_ + 2);
    if (buf_w_ == width && buf_h_ == height && d_prev_y_ && d_ping_y_ && (int)ring_pool_.size() >= needed_slots) {
        return true;
    }
    free_vram_buffers();
    size_t y_bytes = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t uv_bytes = static_cast<size_t>(width) * static_cast<size_t>(height / 2);
    if (cudaMalloc(&d_ping_y_, y_bytes) != cudaSuccess ||
        cudaMalloc(&d_ping_uv_, uv_bytes) != cudaSuccess ||
        cudaMalloc(&d_prev_y_, y_bytes) != cudaSuccess ||
        cudaMalloc(&d_prev_uv_, uv_bytes) != cudaSuccess) {
        free_vram_buffers();
        return false;
    }
    ring_pool_.resize(needed_slots);
    for (int i = 0; i < needed_slots; ++i) {
        if (cudaMalloc(&ring_pool_[i].d_y, y_bytes) != cudaSuccess ||
            cudaMalloc(&ring_pool_[i].d_uv, uv_bytes) != cudaSuccess) {
            free_vram_buffers();
            return false;
        }
        ring_pool_[i].valid = false;
    }
    buf_w_ = width;
    buf_h_ = height;
    has_prev_ = false;
    ring_queue_.clear();
    ring_center_pos_ = 0;
    return true;
}

bool PluginChainRunner::run_window_vram(
    const VcGpuFrameView* window, int window_len, int center_idx,
    uint8_t* dst_y, int dst_y_stride,
    uint8_t* dst_uv, int dst_uv_stride
) {
    const VcGpuFrameView& center = window[center_idx];
    VcGpuFrameView ping_view{};
    ping_view.d_y = d_ping_y_;
    ping_view.y_stride = buf_w_;
    ping_view.d_uv = d_ping_uv_;
    ping_view.uv_stride = buf_w_;
    ping_view.width = center.width;
    ping_view.height = center.height;
    ping_view.pts_sec = center.pts_sec;
    ping_view.frame_index = center.frame_index;

    VcGpuFrameView final_out{};
    final_out.d_y = dst_y;
    final_out.y_stride = dst_y_stride;
    final_out.d_uv = dst_uv;
    final_out.uv_stride = dst_uv_stride;
    final_out.width = center.width;
    final_out.height = center.height;
    final_out.pts_sec = center.pts_sec;
    final_out.frame_index = center.frame_index;

    const size_t n = active_steps_.size();
    VcGpuFrameView stage_in = center;
    for (size_t i = 0; i < n; ++i) {
        auto& st = active_steps_[i];
        bool is_last = (i + 1 == n);
        VcGpuFrameView stage_out = is_last ? final_out : ((i % 2 == 0) ? ping_view : final_out);
        if (!is_last && stage_out.d_y == stage_in.d_y) {
            stage_out = (stage_in.d_y == ping_view.d_y) ? final_out : ping_view;
        }

        VcProcessRequest req{};
        std::vector<VcGpuFrameView> step_window;
        if (i == 0) {
            req.window = window;
            req.window_len = window_len;
            req.center_idx = center_idx;
        } else if ((st.plugin->info.lookback_frames > 0 || st.plugin->info.lookahead_frames > 0) && window_len > 1) {
            // Supply full bidirectional VRAM context frames with the center replaced by upstream stage output
            step_window.assign(window, window + window_len);
            step_window[center_idx] = stage_in;
            req.window = step_window.data();
            req.window_len = window_len;
            req.center_idx = center_idx;
        } else {
            req.window = &stage_in;
            req.window_len = 1;
            req.center_idx = 0;
        }
        req.output = stage_out;
        req.cuda_stream = nullptr;
        req.device_id = device_id_;
        req.host_services = PluginManager::instance().host_services();

        VcProcessTelemetry tel{};
        int rc = st.plugin->process_fn(st.instance, &req, &tel);
        if (rc != 0) {
            error_ = "Plugin process failed: " + st.plugin->info.id + "@" + st.plugin->info.version;
            return false;
        }
        st.total_pixels_modified += tel.pixels_modified;
        st.frames_processed += 1;
        st.metric_sum += static_cast<double>(tel.primary_metric);
        if (tel.notes[0] != '\0') st.last_notes = tel.notes;

        stage_in = stage_out;
    }
    return true;
}

int PluginChainRunner::push_and_process_nv12_vram(
    const uint8_t* src_y, int src_y_stride,
    const uint8_t* src_uv, int src_uv_stride,
    uint8_t* dst_y, int dst_y_stride,
    uint8_t* dst_uv, int dst_uv_stride,
    int width, int height,
    double pts_sec,
    int64_t frame_index,
    double* out_pts_sec
) {
    if (!needs_lookahead()) {
        bool ok = process_nv12_vram(
            src_y, src_y_stride, src_uv, src_uv_stride,
            dst_y, dst_y_stride, dst_uv, dst_uv_stride,
            width, height, pts_sec, frame_index
        );
        if (out_pts_sec) *out_pts_sec = pts_sec;
        return ok ? 1 : -1;
    }

    if (!ok_ || !src_y || !dst_y || width <= 0 || height <= 0) return -1;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != device_id_) cudaSetDevice(device_id_);

    if (!ensure_vram_buffers(width, height)) {
        if (prev_dev != device_id_) cudaSetDevice(prev_dev);
        return -1;
    }

    // Acquire a free VRAM slot from ring_pool_ (not currently referenced in ring_queue_)
    int free_slot = -1;
    for (int s = 0; s < (int)ring_pool_.size(); ++s) {
        if (std::find(ring_queue_.begin(), ring_queue_.end(), s) == ring_queue_.end()) {
            free_slot = s;
            break;
        }
    }
    if (free_slot < 0) {
        if (prev_dev != device_id_) cudaSetDevice(prev_dev);
        return -1;
    }

    auto& sl = ring_pool_[free_slot];
    cudaMemcpy2DAsync(sl.d_y, width, src_y, src_y_stride, width, height, cudaMemcpyDeviceToDevice, 0);
    if (src_uv) cudaMemcpy2DAsync(sl.d_uv, width, src_uv, src_uv_stride, width, height / 2, cudaMemcpyDeviceToDevice, 0);
    sl.pts_sec = pts_sec;
    sl.frame_index = frame_index;
    sl.valid = true;
    ring_queue_.push_back(free_slot);

    // Wait until we have `max_lookahead_` frames buffered AFTER `ring_center_pos_`
    int frames_after = (int)ring_queue_.size() - 1 - ring_center_pos_;
    if (frames_after < max_lookahead_) {
        cudaStreamSynchronize(0);
        if (prev_dev != device_id_) cudaSetDevice(prev_dev);
        return 0;
    }

    auto make_view = [&](const VramSlot& s) {
        VcGpuFrameView v{};
        v.d_y = s.d_y;
        v.y_stride = width;
        v.d_uv = s.d_uv;
        v.uv_stride = width;
        v.width = width;
        v.height = height;
        v.pts_sec = s.pts_sec;
        v.frame_index = s.frame_index;
        return v;
    };

    std::vector<VcGpuFrameView> win;
    win.reserve(ring_queue_.size());
    for (int idx : ring_queue_) win.push_back(make_view(ring_pool_[idx]));
    int center_idx = ring_center_pos_;

    bool ok = run_window_vram(win.data(), (int)win.size(), center_idx, dst_y, dst_y_stride, dst_uv, dst_uv_stride);
    if (out_pts_sec) *out_pts_sec = ring_pool_[ring_queue_[center_idx]].pts_sec;

    // Advance center pointer; evict oldest lookback frames beyond `max_lookback_`
    ring_center_pos_++;
    while (ring_center_pos_ > max_lookback_ && !ring_queue_.empty()) {
        ring_pool_[ring_queue_.front()].valid = false;
        ring_queue_.erase(ring_queue_.begin());
        ring_center_pos_--;
    }

    cudaStreamSynchronize(0);
    if (prev_dev != device_id_) cudaSetDevice(prev_dev);
    return ok ? 1 : -1;
}

int PluginChainRunner::flush_one_nv12_vram(
    uint8_t* dst_y, int dst_y_stride,
    uint8_t* dst_uv, int dst_uv_stride,
    double* out_pts_sec
) {
    if (!needs_lookahead() || ring_center_pos_ >= (int)ring_queue_.size()) return 0;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != device_id_) cudaSetDevice(device_id_);

    auto make_view = [&](const VramSlot& s) {
        VcGpuFrameView v{};
        v.d_y = s.d_y;
        v.y_stride = buf_w_;
        v.d_uv = s.d_uv;
        v.uv_stride = buf_w_;
        v.width = buf_w_;
        v.height = buf_h_;
        v.pts_sec = s.pts_sec;
        v.frame_index = s.frame_index;
        return v;
    };

    std::vector<VcGpuFrameView> win;
    win.reserve(ring_queue_.size());
    for (int idx : ring_queue_) win.push_back(make_view(ring_pool_[idx]));
    int center_idx = ring_center_pos_;

    bool ok = run_window_vram(win.data(), (int)win.size(), center_idx, dst_y, dst_y_stride, dst_uv, dst_uv_stride);
    if (out_pts_sec) *out_pts_sec = ring_pool_[ring_queue_[center_idx]].pts_sec;

    ring_center_pos_++;
    while (ring_center_pos_ > max_lookback_ && !ring_queue_.empty()) {
        ring_pool_[ring_queue_.front()].valid = false;
        ring_queue_.erase(ring_queue_.begin());
        ring_center_pos_--;
    }

    cudaStreamSynchronize(0);
    if (prev_dev != device_id_) cudaSetDevice(prev_dev);
    return ok ? 1 : -1;
}

bool PluginChainRunner::process_nv12_vram(
    const uint8_t* src_y, int src_y_stride,
    const uint8_t* src_uv, int src_uv_stride,
    uint8_t* dst_y, int dst_y_stride,
    uint8_t* dst_uv, int dst_uv_stride,
    int width, int height,
    double pts_sec,
    int64_t frame_index
) {
    if (!ok_ || !src_y || !dst_y || width <= 0 || height <= 0) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != device_id_) cudaSetDevice(device_id_);

    if (active_steps_.empty()) {
        cudaMemcpy2DAsync(dst_y, dst_y_stride, src_y, src_y_stride, width, height, cudaMemcpyDeviceToDevice, 0);
        if (src_uv && dst_uv) {
            cudaMemcpy2DAsync(dst_uv, dst_uv_stride, src_uv, src_uv_stride, width, height / 2, cudaMemcpyDeviceToDevice, 0);
        }
        cudaStreamSynchronize(0);
        if (prev_dev != device_id_) cudaSetDevice(prev_dev);
        return true;
    }

    if (!ensure_vram_buffers(width, height)) {
        if (prev_dev != device_id_) cudaSetDevice(prev_dev);
        return false;
    }

    VcGpuFrameView cur_in{};
    cur_in.d_y = const_cast<uint8_t*>(src_y);
    cur_in.y_stride = src_y_stride;
    cur_in.d_uv = const_cast<uint8_t*>(src_uv);
    cur_in.uv_stride = src_uv_stride;
    cur_in.width = width;
    cur_in.height = height;
    cur_in.pts_sec = pts_sec;
    cur_in.frame_index = frame_index;

    VcGpuFrameView prev_in{};
    prev_in.d_y = d_prev_y_;
    prev_in.y_stride = width;
    prev_in.d_uv = d_prev_uv_;
    prev_in.uv_stride = width;
    prev_in.width = width;
    prev_in.height = height;
    prev_in.pts_sec = prev_pts_sec_;
    prev_in.frame_index = prev_frame_idx_;

    VcGpuFrameView ping_view{};
    ping_view.d_y = d_ping_y_;
    ping_view.y_stride = width;
    ping_view.d_uv = d_ping_uv_;
    ping_view.uv_stride = width;
    ping_view.width = width;
    ping_view.height = height;
    ping_view.pts_sec = pts_sec;
    ping_view.frame_index = frame_index;

    VcGpuFrameView final_out{};
    final_out.d_y = dst_y;
    final_out.y_stride = dst_y_stride;
    final_out.d_uv = dst_uv;
    final_out.uv_stride = dst_uv_stride;
    final_out.width = width;
    final_out.height = height;
    final_out.pts_sec = pts_sec;
    final_out.frame_index = frame_index;

    // Execute plugin chain purely in GPU VRAM using ping-pong buffers
    const size_t n = active_steps_.size();
    VcGpuFrameView stage_in = cur_in;
    for (size_t i = 0; i < n; ++i) {
        auto& st = active_steps_[i];
        bool is_last = (i + 1 == n);
        // If not last, alternate between ping_view and final_out so src != dst
        VcGpuFrameView stage_out = is_last ? final_out : ((i % 2 == 0) ? ping_view : final_out);
        if (!is_last && stage_out.d_y == stage_in.d_y) {
            stage_out = (stage_in.d_y == ping_view.d_y) ? final_out : ping_view;
        }

        VcGpuFrameView window[2];
        int win_len = 0;
        int center_idx = 0;
        if (i == 0 && has_prev_) {
            window[0] = prev_in;
            window[1] = stage_in;
            win_len = 2;
            center_idx = 1;
        } else {
            window[0] = stage_in;
            win_len = 1;
            center_idx = 0;
        }

        VcProcessRequest req{};
        req.window = window;
        req.window_len = win_len;
        req.center_idx = center_idx;
        req.output = stage_out;
        req.cuda_stream = nullptr;
        req.device_id = device_id_;
        req.host_services = PluginManager::instance().host_services();

        VcProcessTelemetry tel{};
        int rc = st.plugin->process_fn(st.instance, &req, &tel);
        if (rc != 0) {
            error_ = "Plugin process failed: " + st.plugin->info.id + "@" + st.plugin->info.version;
            if (prev_dev != device_id_) cudaSetDevice(prev_dev);
            return false;
        }
        st.total_pixels_modified += tel.pixels_modified;
        st.frames_processed += 1;
        st.metric_sum += static_cast<double>(tel.primary_metric);
        if (tel.notes[0] != '\0') st.last_notes = tel.notes;

        stage_in = stage_out;
    }

    // Save raw input frame into temporal VRAM reference buffer for next frame's lookback
    cudaMemcpy2DAsync(d_prev_y_, width, src_y, src_y_stride, width, height, cudaMemcpyDeviceToDevice, 0);
    if (src_uv && d_prev_uv_) {
        cudaMemcpy2DAsync(d_prev_uv_, width, src_uv, src_uv_stride, width, height / 2, cudaMemcpyDeviceToDevice, 0);
    }
    has_prev_ = true;
    prev_pts_sec_ = pts_sec;
    prev_frame_idx_ = frame_index;

    cudaStreamSynchronize(0);
    if (prev_dev != device_id_) cudaSetDevice(prev_dev);
    return true;
}

std::vector<PluginStepTelemetry> PluginChainRunner::telemetry() const {
    std::vector<PluginStepTelemetry> out;
    out.reserve(active_steps_.size());
    for (const auto& st : active_steps_) {
        PluginStepTelemetry t;
        t.id = st.plugin->info.id;
        t.version = st.plugin->info.version;
        t.total_pixels_modified = st.total_pixels_modified;
        t.frames_processed = st.frames_processed;
        t.mean_primary_metric = st.frames_processed > 0 ? (st.metric_sum / st.frames_processed) : 0.0;
        t.last_notes = st.last_notes;
        out.push_back(std::move(t));
    }
    return out;
}

uint64_t PluginChainRunner::total_pixels_modified() const {
    uint64_t sum = 0;
    for (const auto& st : active_steps_) sum += st.total_pixels_modified;
    return sum;
}

} // namespace vidclean
