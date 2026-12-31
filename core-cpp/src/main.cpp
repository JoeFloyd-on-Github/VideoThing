#include "vidclean/types.hpp"
#ifdef VIDCLEAN_HAS_CUDA
#include "vidclean/commercial_kernels.hpp"
#endif

#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using json = nlohmann::json;

namespace {

json analysis_to_json(const vidclean::AnalysisResult& r) {
    json j;
    j["compute_backend"] = r.compute_backend;
    j["stream"] = {
        {"path", r.stream.path},
        {"container_format", r.stream.container_format},
        {"video_codec", r.stream.video_codec},
        {"video_profile", r.stream.video_profile},
        {"width", r.stream.width},
        {"height", r.stream.height},
        {"fps_num", r.stream.fps_num},
        {"fps_den", r.stream.fps_den},
        {"fps", r.stream.fps},
        {"video_bitrate", r.stream.video_bitrate},
        {"field_order", r.stream.field_order},
        {"pix_fmt", r.stream.pix_fmt},
        {"audio_codec", r.stream.audio_codec},
        {"audio_channels", r.stream.audio_channels},
        {"audio_sample_rate", r.stream.audio_sample_rate},
        {"audio_bitrate", r.stream.audio_bitrate},
        {"duration_sec", r.stream.duration_sec},
        {"total_video_frames", r.stream.total_video_frames},
        {"total_keyframes", r.stream.total_keyframes},
        {"avg_gop_sec", r.stream.avg_gop_sec},
        {"max_gop_sec", r.stream.max_gop_sec},
        {"bitstream_decode_errors", r.stream.bitstream_decode_errors},
        {"has_edit_list_offset", r.stream.has_edit_list_offset}
    };
    j["deinterlace"] = {
        {"classification", r.deinterlace.classification},
        {"mean_comb_score", r.deinterlace.mean_comb_score},
        {"p95_comb_score", r.deinterlace.p95_comb_score},
        {"duplicate_frame_ratio", r.deinterlace.duplicate_frame_ratio},
        {"periodic_3_2_cadence", r.deinterlace.periodic_3_2_cadence},
        {"mean_block_score", r.deinterlace.mean_block_score},
        {"p95_block_score", r.deinterlace.p95_block_score},
        {"recommended_preset", r.deinterlace.recommended_preset},
        {"explanation", r.deinterlace.explanation}
    };
    j["quality"] = {
        {"overall_score", r.quality.overall_score},
        {"integrity_score", r.quality.integrity_score},
        {"compression_score", r.quality.compression_score},
        {"deinterlace_score", r.quality.deinterlace_score},
        {"bug_cleanliness_score", r.quality.bug_cleanliness_score},
        {"baked_dropout_count", r.quality.baked_dropout_count},
        {"freeze_event_count", r.quality.freeze_event_count},
        {"transient_banner_count", r.quality.transient_banner_count},
        {"banner_duration_sec", r.quality.banner_duration_sec}
    };
    j["keyframe_pts"] = r.keyframe_pts;

    json sbugs = json::array();
    for (const auto& sb : r.static_bugs) {
        sbugs.push_back({
            {"detected", sb.detected},
            {"corner", sb.corner},
            {"persistence_ratio", sb.persistence_ratio},
            {"edge_strength", sb.edge_strength},
            {"intrusiveness_score", sb.intrusiveness_score}
        });
    }
    j["static_bugs"] = sbugs;

    json defs = json::array();
    for (const auto& d : r.defects) {
        defs.push_back({
            {"type", d.type},
            {"start_sec", d.start_sec},
            {"end_sec", d.end_sec},
            {"severity", d.severity},
            {"region", d.region},
            {"details", d.details}
        });
    }
    j["defects"] = defs;

    json tl = json::array();
    for (const auto& ft : r.timeline) {
        std::ostringstream hs;
        hs << std::hex << ft.dhash;
        tl.push_back({
            {"f", ft.frame_idx},
            {"t", ft.pts_sec},
            {"kf", ft.is_keyframe},
            {"lm", ft.luma_mean},
            {"blk", ft.black_score},
            {"sc", ft.scene_diff},
            {"comb", ft.comb_score},
            {"block", ft.block_score},
            {"chr", ft.chroma_anomaly},
            {"ban", ft.banner_energy},
            {"ce", ft.corner_edge},
            {"adb", ft.audio_rms_db},
            {"dh", hs.str()}
        });
    }
    j["timeline"] = tl;
    return j;
}

json report_to_json(const vidclean::AssemblyReport& r) {
    json j;
    j["output_path"] = r.output_path;
    j["mode"] = r.mode;
    j["total_video_packets_copied"] = r.total_video_packets_copied;
    j["total_video_packets_reencoded"] = r.total_video_packets_reencoded;
    j["lossless_packet_pct"] = r.lossless_packet_pct;
    j["max_cumulative_av_drift_ms"] = r.max_cumulative_av_drift_ms;
    j["final_av_drift_ms"] = r.final_av_drift_ms;
    j["output_duration_sec"] = r.output_duration_sec;

    json cuts = json::array();
    for (const auto& c : r.cuts) {
        cuts.push_back({
            {"segment_index", c.segment_index},
            {"source_path", c.source_path},
            {"requested_start_sec", c.requested_start_sec},
            {"requested_end_sec", c.requested_end_sec},
            {"actual_start_sec", c.actual_start_sec},
            {"actual_end_sec", c.actual_end_sec},
            {"used_boundary_reencode", c.used_boundary_reencode},
            {"copied_video_packets", c.copied_video_packets},
            {"reencoded_video_packets", c.reencoded_video_packets},
            {"boundary_av_drift_ms", c.boundary_av_drift_ms}
        });
    }
    j["cuts"] = cuts;
    return j;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  vidclean-core inspect <input.mp4> --out <analysis.json> [--sample-fps <fps>]\n"
                  << "  vidclean-core smartcut --edl <edl.json> --out <output.mp4> [--report <report.json>]\n";
        return 1;
    }

    std::string cmd = argv[1];
    try {
        if (cmd == "inspect") {
            if (argc < 3) throw std::runtime_error("Missing input path");
            std::string input_path = argv[2];
            std::string out_path;
            double sample_fps = 0.0;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--out" && i + 1 < argc) out_path = argv[++i];
                else if (a == "--sample-fps" && i + 1 < argc) sample_fps = std::stod(argv[++i]);
            }
            auto res = vidclean::analyze_video(input_path, sample_fps);
            json j = analysis_to_json(res);
            if (!out_path.empty()) {
                std::ofstream ofs(out_path);
                ofs << j.dump(2);
            } else {
                std::cout << j.dump(2) << "\n";
            }
            return 0;
        } else if (cmd == "smartcut") {
            std::string edl_path, out_path, report_path;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--edl" && i + 1 < argc) edl_path = argv[++i];
                else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
                else if (a == "--report" && i + 1 < argc) report_path = argv[++i];
            }
            if (edl_path.empty() || out_path.empty()) {
                throw std::runtime_error("smartcut requires --edl and --out");
            }
            std::ifstream ifs(edl_path);
            json ej = json::parse(ifs);
            vidclean::SmartCutPlan plan;
            plan.mode = ej.value("mode", "smart_boundary");
            plan.keyframe_snap_tolerance_sec = ej.value("keyframe_snap_tolerance_sec", 0.12);
            for (const auto& s : ej.at("segments")) {
                vidclean::CutSegment seg;
                seg.source_path = s.at("source_path").get<std::string>();
                seg.start_sec = s.at("start_sec").get<double>();
                seg.end_sec = s.at("end_sec").get<double>();
                seg.label = s.value("label", "");
                plan.segments.push_back(seg);
            }
            auto rep = vidclean::execute_smartcut(plan, out_path);
            json rj = report_to_json(rep);
            if (!report_path.empty()) {
                std::ofstream ofs(report_path);
                ofs << rj.dump(2);
            } else {
                std::cout << rj.dump(2) << "\n";
            }
            return 0;
#ifdef VIDCLEAN_HAS_CUDA
        } else if (cmd == "comdetect") {
            std::string input_path;
            std::string out_path;
            std::string dump_features_path;
            std::string eval_features_path;
            std::string logo_templates_path;
            int gpu_id = 0;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--out" && i + 1 < argc) out_path = argv[++i];
                else if (a == "--gpu" && i + 1 < argc) gpu_id = std::stoi(argv[++i]);
                else if (a == "--dump-features" && i + 1 < argc) dump_features_path = argv[++i];
                else if (a == "--eval-features" && i + 1 < argc) eval_features_path = argv[++i];
                else if (a == "--logo-templates" && i + 1 < argc) logo_templates_path = argv[++i];
                else if (input_path.empty() && a.rfind("--", 0) != 0) input_path = a;
            }
            if (eval_features_path.empty() && input_path.empty()) {
                throw std::runtime_error("Missing input path or --eval-features <path>");
            }
            std::string logo_templates_json;
            if (!logo_templates_path.empty()) {
                std::ifstream in(logo_templates_path);
                std::stringstream ss;
                ss << in.rdbuf();
                logo_templates_json = ss.str();
            }
            auto res = !eval_features_path.empty()
                ? vidclean::eval_commercial_features(eval_features_path, gpu_id)
                : vidclean::run_commercial_signal_detection(input_path, gpu_id, dump_features_path, logo_templates_json);
            json j;
            j["compute_backend"] = res.compute_backend;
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
            if (!out_path.empty()) {
                std::ofstream ofs(out_path);
                ofs << j.dump(2);
            } else {
                std::cout << j.dump(2) << "\n";
            }
            return 0;
#endif
        } else {
            throw std::runtime_error("Unknown command: " + cmd);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 2;
    }
}
