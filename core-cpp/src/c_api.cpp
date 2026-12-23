#include "vidclean/c_api.h"
#include "vidclean/commercial_kernels.hpp"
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

int vidclean_release_buffer(int64_t handle) {
    return vidclean::TieredVideoStore::instance().release(handle) ? 1 : 0;
}

char* vidclean_comdetect_handle(int64_t handle, int compute_gpu) {
    auto buf = vidclean::TieredVideoStore::instance().get(handle);
    if (!buf) {
        return dup_cstr(json({{"error", "invalid_handle"}}).dump());
    }
    try {
        auto res = vidclean::run_commercial_signal_detection_tiered(*buf, compute_gpu);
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

void vidclean_free_string(char* ptr) {
    if (ptr) std::free(ptr);
}

} // extern "C"
