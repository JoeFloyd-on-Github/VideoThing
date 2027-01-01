#include "vidclean/c_api.h"
#include "vidclean/banner_scan.hpp"
#include "vidclean/commercial_kernels.hpp"
#include "vidclean/diagnostics.hpp"
#include "vidclean/gpu_remaster.hpp"
#include "vidclean/logo_learn.hpp"
#include "vidclean/plugin_manager.hpp"
#include "vidclean/tiered_memory.hpp"

#include <nlohmann/json.hpp>
#include <cstdlib>
#include <cstring>
#include <string>

using json = nlohmann::json;

namespace {

char* dup_cstr(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size() + 1);
    return p;
}

} // namespace

extern "C" {

void vidclean_set_ai_inpaint_callback(VcHostAiInpaintFn cb, void* user_data) {
    vidclean::PluginManager::instance().set_ai_inpaint_callback(cb, user_data);
}

int64_t vidclean_ingest_file(const char* path, int prefer_storage_gpu) {
    if (!path || !path[0]) return -1;
    return vidclean::TieredVideoStore::instance().ingest_file(path, prefer_storage_gpu);
}

char* vidclean_get_buffer_info(int64_t handle) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) {
        return dup_cstr(json({{"error", "invalid_handle"}}).dump());
    }
    json j = {
        {"handle", handle},
        {"tier", vidclean::memory_tier_name(buf->tier())},
        {"gpu_device", buf->gpu_device()},
        {"size_bytes", buf->size_bytes()},
        {"path", buf->source_path()},
        {"ingest_elapsed_sec", buf->ingest_elapsed_sec()},
    };
    return dup_cstr(j.dump());
}

char* vidclean_list_buffers_json(void) {
    auto items = vidclean::TieredVideoStore::instance().snapshot_all();
    json arr = json::array();
    int64_t total_vram = 0;
    int64_t total_ram = 0;
    for (const auto& kv : items) {
        const auto& buf = kv.second;
        if (!buf) continue;
        if (buf->tier() == vidclean::MemoryTier::GPU_VRAM) total_vram += buf->size_bytes();
        else if (buf->tier() == vidclean::MemoryTier::HOST_RAM) total_ram += buf->size_bytes();
        arr.push_back({
            {"handle", kv.first},
            {"tier", vidclean::memory_tier_name(buf->tier())},
            {"gpu_device", buf->gpu_device()},
            {"size_bytes", buf->size_bytes()},
            {"path", buf->source_path()},
            {"ingest_elapsed_sec", buf->ingest_elapsed_sec()},
        });
    }
    return dup_cstr(json({
        {"count", arr.size()},
        {"total_vram_bytes", total_vram},
        {"total_ram_bytes", total_ram},
        {"buffers", arr},
    }).dump());
}

char* vidclean_audit_plugin_semver(void) {
    try {
        auto& mgr = vidclean::PluginManager::instance();
        mgr.discover_plugins();
        return dup_cstr(mgr.audit_semver_compatibility_json());
    } catch (const std::exception& e) {
        return dup_cstr(json({{"ok", false}, {"error", e.what()}}).dump());
    }
}

int vidclean_vram_blob_put(
    const char* key,
    const uint8_t* data,
    size_t byte_size,
    int width,
    int height,
    int stride,
    int dtype,
    int device_id
) {
    if (!key || !data || byte_size == 0) return 0;
    return vidclean::PluginManager::instance().vram_blob_put(
        std::string(key), data, byte_size, width, height, stride, dtype, device_id
    ) ? 1 : 0;
}

int vidclean_vram_blob_has(const char* key, int device_id) {
    if (!key) return 0;
    return vidclean::PluginManager::instance().vram_blob_has(std::string(key), device_id) ? 1 : 0;
}

int64_t vidclean_vram_blob_read(const char* key, int device_id, void* host_dst, size_t max_bytes) {
    if (!key) return -1;
    return vidclean::PluginManager::instance().vram_blob_read(std::string(key), device_id, host_dst, max_bytes);
}

char* vidclean_learn_corner_templates_vram(
    int64_t handle,
    const char* stream_key,
    const char* approved_boxes_json,
    int compute_gpu,
    int num_samples
) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) {
        return dup_cstr(json({{"ok", false}, {"error", "Invalid VRAM buffer handle"}}).dump());
    }
    try {
        return dup_cstr(vidclean::learn_corner_templates_vram_json(
            *buf,
            stream_key ? std::string(stream_key) : std::string("stream"),
            approved_boxes_json ? std::string(approved_boxes_json) : std::string("[]"),
            compute_gpu,
            num_samples > 0 ? num_samples : 48
        ));
    } catch (const std::exception& e) {
        return dup_cstr(json({{"ok", false}, {"error", e.what()}}).dump());
    }
}

int vidclean_vram_blob_delete(const char* key) {
    if (!key) return 0;
    return vidclean::PluginManager::instance().vram_blob_delete(std::string(key)) ? 1 : 0;
}

int vidclean_vram_blob_clear_prefix(const char* prefix) {
    if (!prefix) return 0;
    return vidclean::PluginManager::instance().vram_blob_clear_prefix(std::string(prefix));
}

char* vidclean_vram_blob_list_json(void) {
    try {
        return dup_cstr(vidclean::PluginManager::instance().vram_blob_list_json());
    } catch (const std::exception& e) {
        return dup_cstr(json({{"count", 0}, {"error", e.what()}}).dump());
    }
}

int vidclean_release_buffer(int64_t handle) {
    return vidclean::TieredVideoStore::instance().release(handle) ? 1 : 0;
}

char* vidclean_comdetect_handle(int64_t handle, int compute_gpu) {
    return vidclean_comdetect_handle_dump(handle, compute_gpu, nullptr, nullptr, nullptr);
}

char* vidclean_comdetect_handle_ex(int64_t handle, int compute_gpu, VidcleanProgressCb progress_cb, void* user_data) {
    return vidclean_comdetect_handle_dump(handle, compute_gpu, nullptr, progress_cb, user_data);
}

char* vidclean_comdetect_handle_dump(
    int64_t handle,
    int compute_gpu,
    const char* dump_features_path,
    VidcleanProgressCb progress_cb,
    void* user_data
) {
    return vidclean_comdetect_handle_logo(handle, compute_gpu, dump_features_path, nullptr, progress_cb, user_data);
}

char* vidclean_comdetect_handle_logo(
    int64_t handle,
    int compute_gpu,
    const char* dump_features_path,
    const char* logo_templates_json,
    VidcleanProgressCb progress_cb,
    void* user_data
) {
    return vidclean_comdetect_handle_v2(
        handle, compute_gpu, dump_features_path, logo_templates_json, 0, progress_cb, user_data
    );
}

char* vidclean_comdetect_handle_v2(
    int64_t handle,
    int compute_gpu,
    const char* dump_features_path,
    const char* logo_templates_json,
    int features_only,
    VidcleanProgressCb progress_cb,
    void* user_data
) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) {
        return dup_cstr(json({{"error", "invalid_handle"}}).dump());
    }
    try {
        vidclean::ComdetectProgressFn cb = nullptr;
        if (progress_cb) {
            cb = [progress_cb, user_data](int64_t f, int64_t tot, double fps, double pts, double dur, const char* lbl) {
                progress_cb(f, tot, fps, pts, dur, lbl, user_data);
            };
        }
        std::string dump_str = dump_features_path ? std::string(dump_features_path) : std::string();
        std::string logo_str = logo_templates_json ? std::string(logo_templates_json) : std::string();
        auto res = vidclean::run_commercial_signal_detection_tiered(
            *buf, compute_gpu, std::move(cb), dump_str, logo_str, features_only != 0
        );
        json j;
        j["compute_backend"] = res.compute_backend;
        j["storage_tier"] = vidclean::memory_tier_name(buf->tier());
        j["storage_gpu"] = buf->gpu_device();
        j["video_path"] = res.video_path;
        j["duration_sec"] = res.duration_sec;
        j["fps"] = res.fps;
        j["dominant_bug_corner"] = res.dominant_bug_corner;
        j["dominant_bug_name"] = res.dominant_bug_name;
        j["bug_template_strength"] = res.bug_template_strength;
        j["logo_templates_used"] = res.logo_templates_used;
        j["elapsed_sec"] = res.elapsed_sec;
        j["video_samples_processed"] = res.video_samples_processed;
        j["audio_bins_processed"] = res.audio_bins_processed;
        json brks = json::array();
        for (const auto& b : res.breaks) {
            brks.push_back({
                {"id", b.id},
                {"start_sec", b.start_sec},
                {"end_sec", b.end_sec},
                {"duration_sec", b.duration_sec},
                {"total_score", b.total_score},
                {"start_score", b.start_score},
                {"end_score", b.end_score},
                {"confidence", b.confidence},
                {"bug_drop_delta", b.bug_drop_delta},
                {"bug_return_delta", b.bug_return_delta},
                {"loudness_delta_db", b.loudness_delta_db},
                {"cut_rate_per_min", b.cut_rate_per_min},
                {"snapped_start_black_silence", b.snapped_start_black_silence},
                {"snapped_end_black_silence", b.snapped_end_black_silence},
                {"start_fade_score", b.start_fade_score},
                {"end_fade_score", b.end_fade_score},
                {"deep_inspected_end", b.deep_inspected_end},
                {"needs_review", b.needs_review},
                {"reasoning", b.reasoning},
            });
        }
        j["breaks"] = brks;
        return dup_cstr(j.dump());
    } catch (const std::exception& e) {
        return dup_cstr(json({{"error", e.what()}}).dump());
    }
}

char* vidclean_remaster_handle(
    int64_t src_handle,
    const char* segments_json,
    int enable_decomb,
    int enable_deblock,
    int target_bitrate_kbps,
    int compute_gpu,
    int prefer_storage_gpu
) {
    return vidclean_remaster_handle_ex(
        src_handle, segments_json, enable_decomb, enable_deblock,
        target_bitrate_kbps, compute_gpu, prefer_storage_gpu, nullptr, nullptr
    );
}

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
) {
    auto src = vidclean::TieredVideoStore::instance().get(src_handle);
    if (!src) {
        return dup_cstr(json({{"error", "invalid_src_handle"}}).dump());
    }
    try {
        std::vector<std::pair<double, double>> segs;
        if (segments_json && segments_json[0]) {
            auto arr = json::parse(segments_json);
            for (const auto& item : arr) {
                if (item.is_array() && item.size() >= 2) {
                    segs.emplace_back(item[0].get<double>(), item[1].get<double>());
                }
            }
        }
        vidclean::RemasterOptions opts;
        opts.enable_decomb = (enable_decomb != 0);
        opts.enable_deblock = (enable_deblock != 0);
        opts.target_bitrate_kbps = target_bitrate_kbps;
        opts.compute_gpu = compute_gpu;
        opts.prefer_storage_gpu = prefer_storage_gpu;
        opts.output_label = src->source_path() + "#remastered.mp4";
        if (progress_cb) {
            opts.progress_cb = [progress_cb, user_data](int64_t f, int64_t tot, double fps, double pts, double dur, const char* lbl) {
                progress_cb(f, tot, fps, pts, dur, lbl, user_data);
            };
        }

        auto r = vidclean::remaster_tiered_segments(*src, segs, opts);
        json p_tel = json::array();
        try { p_tel = json::parse(r.plugin_telemetry_json); } catch (...) {}
        json j = {
            {"output_handle", r.output_handle},
            {"output_tier", r.output_tier},
            {"output_gpu", r.output_gpu},
            {"output_bytes", r.output_bytes},
            {"frames_encoded", r.frames_encoded},
            {"output_duration_sec", r.output_duration_sec},
            {"elapsed_sec", r.elapsed_sec},
            {"fps", r.fps},
            {"backend", r.backend},
            {"total_pixels_modified", r.total_pixels_modified},
            {"plugin_telemetry", p_tel},
        };
        return dup_cstr(j.dump());
    } catch (const std::exception& e) {
        return dup_cstr(json({{"error", e.what()}}).dump());
    }
}

char* vidclean_list_plugins(const char* plugin_dir) {
    try {
        auto& mgr = vidclean::PluginManager::instance();
        mgr.discover_plugins(plugin_dir ? std::string(plugin_dir) : std::string());
        return dup_cstr(mgr.list_plugins_json());
    } catch (const std::exception& e) {
        return dup_cstr(json({{"error", e.what()}}).dump());
    }
}

char* vidclean_validate_plugin_chain(const char* chain_json) {
    try {
        auto& mgr = vidclean::PluginManager::instance();
        mgr.discover_plugins();
        return dup_cstr(mgr.validate_chain_json(chain_json ? std::string(chain_json) : std::string("[]")));
    } catch (const std::exception& e) {
        return dup_cstr(json({{"valid", false}, {"errors", {e.what()}}}).dump());
    }
}

char* vidclean_remaster_handle_chain(
    int64_t src_handle,
    const char* segments_json,
    const char* plugin_chain_json,
    int target_bitrate_kbps,
    int compute_gpu,
    int prefer_storage_gpu,
    VidcleanProgressCb progress_cb,
    void* user_data
) {
    return vidclean_remaster_handle_chain_meta(
        src_handle, segments_json, plugin_chain_json, nullptr,
        target_bitrate_kbps, compute_gpu, prefer_storage_gpu, progress_cb, user_data
    );
}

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
) {
    auto src = vidclean::TieredVideoStore::instance().get(src_handle);
    if (!src) {
        return dup_cstr(json({{"error", "invalid_src_handle"}}).dump());
    }
    try {
        std::vector<std::pair<double, double>> segs;
        if (segments_json && segments_json[0]) {
            auto arr = json::parse(segments_json);
            for (const auto& item : arr) {
                if (item.is_array() && item.size() >= 2) {
                    segs.emplace_back(item[0].get<double>(), item[1].get<double>());
                }
            }
        }
        vidclean::RemasterOptions opts;
        opts.enable_decomb = false;
        opts.enable_deblock = false;
        opts.plugin_chain_json = plugin_chain_json ? std::string(plugin_chain_json) : std::string("[]");
        if (metadata_json && metadata_json[0]) {
            opts.metadata_json = std::string(metadata_json);
            try {
                auto md = json::parse(opts.metadata_json);
                if (md.is_object()) {
                    if (md.contains("vidclean_output_codec") && md["vidclean_output_codec"].is_string()) {
                        opts.video_codec = md["vidclean_output_codec"].get<std::string>();
                    }
                    if (md.contains("vidclean_output_container") && md["vidclean_output_container"].is_string()) {
                        opts.container_format = md["vidclean_output_container"].get<std::string>();
                    }
                    if (md.contains("vidclean_output_cq") && md["vidclean_output_cq"].is_number_integer()) {
                        opts.cq = md["vidclean_output_cq"].get<int>();
                    }
                    if (md.contains("vidclean_output_audio_bitrate_kbps") && md["vidclean_output_audio_bitrate_kbps"].is_number_integer()) {
                        opts.audio_bitrate_kbps = md["vidclean_output_audio_bitrate_kbps"].get<int>();
                    }
                }
            } catch (...) {
            }
        }
        opts.target_bitrate_kbps = target_bitrate_kbps;
        opts.compute_gpu = compute_gpu;
        opts.prefer_storage_gpu = prefer_storage_gpu;
        std::string out_ext = (opts.container_format == "mkv" || opts.container_format == "matroska")
            ? ".mkv"
            : (opts.container_format == "mov" ? ".mov" : ".mp4");
        opts.output_label = src->source_path() + "#remastered_chain" + out_ext;
        if (progress_cb) {
            opts.progress_cb = [progress_cb, user_data](int64_t f, int64_t tot, double fps, double pts, double dur, const char* lbl) {
                progress_cb(f, tot, fps, pts, dur, lbl, user_data);
            };
        }

        auto r = vidclean::remaster_tiered_segments(*src, segs, opts);
        json p_tel = json::array();
        try { p_tel = json::parse(r.plugin_telemetry_json); } catch (...) {}
        json j = {
            {"output_handle", r.output_handle},
            {"output_tier", r.output_tier},
            {"output_gpu", r.output_gpu},
            {"output_bytes", r.output_bytes},
            {"frames_encoded", r.frames_encoded},
            {"output_duration_sec", r.output_duration_sec},
            {"elapsed_sec", r.elapsed_sec},
            {"fps", r.fps},
            {"backend", r.backend},
            {"total_pixels_modified", r.total_pixels_modified},
            {"plugin_telemetry", p_tel},
        };
        return dup_cstr(j.dump());
    } catch (const std::exception& e) {
        return dup_cstr(json({{"error", e.what()}}).dump());
    }
}

int vidclean_flush_buffer_to_file(int64_t handle, const char* out_path, double audio_offset_ms) {
    if (!out_path || !out_path[0]) return 0;
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) return 0;
    return vidclean::flush_tiered_with_resync(*buf, out_path, audio_offset_ms) ? 1 : 0;
}

int64_t vidclean_read_buffer_at(int64_t handle, int64_t offset, uint8_t* dst, int64_t nbytes) {
    if (!dst || nbytes <= 0 || offset < 0) return 0;
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) return -1;
    return buf->read_at(offset, dst, nbytes);
}

int64_t vidclean_extract_audio_f32(
    int64_t handle,
    double start_sec,
    double duration_sec,
    int sample_rate,
    float* out_pcm,
    int64_t max_samples
) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) return 0;
    return vidclean::extract_audio_f32_tiered(*buf, start_sec, duration_sec, sample_rate, out_pcm, max_samples);
}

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
) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) return 0;
    return vidclean::extract_video_bgr24_tiered(*buf, start_sec, duration_sec, target_fps, dst_w, dst_h, compute_gpu, out_bgr_buf, max_frames);
}

char* vidclean_scan_syntax_handle(int64_t handle) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) {
        return dup_cstr(json({{"error", "invalid_handle"}}).dump());
    }
    try {
        return dup_cstr(vidclean::scan_bitstream_syntax_tiered(*buf));
    } catch (const std::exception& e) {
        return dup_cstr(json({{"error", e.what()}}).dump());
    }
}

int vidclean_sample_frames_bgr24(
    int64_t handle,
    const double* timestamps_sec,
    int count,
    int dst_w,
    int dst_h,
    uint8_t* out_bgr,
    uint8_t* out_valid
) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) return 0;
    try {
        return vidclean::sample_frames_bgr24_tiered(*buf, timestamps_sec, count, dst_w, dst_h, out_bgr, out_valid);
    } catch (...) {
        return 0;
    }
}

char* vidclean_scan_banner_hint_handle(
    int64_t handle,
    double start_sec,
    double duration_sec,
    const char* out_dir,
    int compute_gpu
) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) {
        return dup_cstr(json({{"found", false}, {"error", "invalid_handle"}}).dump());
    }
    try {
        return dup_cstr(vidclean::scan_banner_hint_tiered(
            *buf, start_sec, duration_sec,
            out_dir ? std::string(out_dir) : std::string(),
            compute_gpu
        ));
    } catch (const std::exception& e) {
        return dup_cstr(json({{"found", false}, {"error", e.what()}}).dump());
    }
}

char* vidclean_scan_movie_banners_handle(
    int64_t handle,
    const char* segments_json,
    const char* out_dir,
    int compute_gpu,
    int max_candidates
) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) {
        return dup_cstr(json({{"found_count", 0}, {"banners", json::array()}, {"error", "invalid_handle"}}).dump());
    }
    std::vector<std::pair<double, double>> segs;
    if (segments_json && segments_json[0]) {
        try {
            auto j = json::parse(segments_json);
            if (j.is_array()) {
                for (const auto& item : j) {
                    if (item.is_array() && item.size() >= 2) {
                        segs.emplace_back(item[0].get<double>(), item[1].get<double>());
                    }
                }
            }
        } catch (...) {}
    }
    try {
        return dup_cstr(vidclean::scan_movie_banners_tiered(
            *buf, segs,
            out_dir ? std::string(out_dir) : std::string(),
            compute_gpu,
            max_candidates > 0 ? max_candidates : 12
        ));
    } catch (const std::exception& e) {
        return dup_cstr(json({{"found_count", 0}, {"banners", json::array()}, {"error", e.what()}}).dump());
    }
}

char* vidclean_eval_raw_vram(
    int64_t src_handle,
    double start_sec,
    double duration_sec,
    const char* plugin_chain_json,
    int compute_gpu,
    int max_stored_frames
) {
    auto src = vidclean::TieredVideoStore::instance().get(src_handle);
    if (!src) {
        return dup_cstr(json({{"error", "invalid_src_handle"}}).dump());
    }
    try {
        auto r = vidclean::eval_raw_vram_clip(
            *src, start_sec, duration_sec,
            plugin_chain_json ? std::string(plugin_chain_json) : std::string("[]"),
            compute_gpu, max_stored_frames
        );
        json p_tel = json::array();
        try { p_tel = json::parse(r.plugin_telemetry_json); } catch (...) {}
        json taps_arr = json::array();
        try { taps_arr = json::parse(r.taps_json); } catch (...) {}
        json j = {
            {"raw_session_id", r.raw_session_id},
            {"width", r.width},
            {"height", r.height},
            {"frames_processed", r.frames_processed},
            {"frames_stored", r.frames_stored},
            {"store_stride", r.store_stride},
            {"source_fps", r.source_fps},
            {"stored_fps", r.stored_fps},
            {"elapsed_sec", r.elapsed_sec},
            {"fps", r.fps},
            {"total_pixels_modified", r.total_pixels_modified},
            {"plugin_telemetry", p_tel},
            {"taps", taps_arr},
        };
        return dup_cstr(j.dump());
    } catch (const std::exception& e) {
        return dup_cstr(json({{"error", e.what()}}).dump());
    }
}

int vidclean_eval_raw_get_frame_bgr(
    int64_t raw_session_id,
    int frame_idx,
    int is_proc,
    int dst_w,
    int dst_h,
    uint8_t* h_bgr_dst
) {
    return vidclean::eval_raw_vram_get_frame_bgr(
        raw_session_id, frame_idx, is_proc != 0, dst_w, dst_h, h_bgr_dst
    ) ? 1 : 0;
}

int vidclean_eval_raw_get_tap_frame_bgr(
    int64_t raw_session_id,
    int tap_idx,
    int frame_idx,
    int dst_w,
    int dst_h,
    uint8_t* h_bgr_dst
) {
    return vidclean::eval_raw_vram_get_tap_frame_bgr(
        raw_session_id, tap_idx, frame_idx, dst_w, dst_h, h_bgr_dst
    ) ? 1 : 0;
}

void vidclean_eval_raw_release(int64_t raw_session_id) {
    vidclean::eval_raw_vram_release(raw_session_id);
}

void vidclean_eval_raw_release_all(void) {
    vidclean::eval_raw_vram_release_all();
}

void vidclean_release_all_vram(void) {
    vidclean::eval_raw_vram_release_all();
    vidclean::PluginManager::instance().vram_blob_clear_all();
    vidclean::TieredVideoStore::instance().release_all();
}

void vidclean_request_cancel(void) {
    vidclean::request_gpu_remaster_cancel();
}

int vidclean_get_live_remaster_frame_bgr(
    uint8_t* h_bgr_dst,
    int dst_w,
    int dst_h,
    double* out_pts_sec
) {
    return vidclean::get_live_remaster_frame_bgr(h_bgr_dst, dst_w, dst_h, out_pts_sec) ? 1 : 0;
}

char* vidclean_get_live_remaster_taps_json(void) {
    return dup_cstr(vidclean::get_live_remaster_taps_json());
}

int vidclean_get_live_remaster_tap_frame_bgr(
    int tap_idx,
    uint8_t* h_bgr_dst,
    int dst_w,
    int dst_h,
    double* out_pts_sec
) {
    return vidclean::get_live_remaster_tap_frame_bgr(tap_idx, h_bgr_dst, dst_w, dst_h, out_pts_sec) ? 1 : 0;
}

void vidclean_free_string(char* ptr) {
    if (ptr) std::free(ptr);
}

} // extern "C"
