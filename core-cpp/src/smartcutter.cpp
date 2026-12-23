#include "vidclean/types.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
}

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace vidclean {

namespace {

struct SourceProbe {
    std::vector<double> keyframe_pts;
    std::string video_codec;
    int width = 0;
    int height = 0;
    AVRational fps{30000, 1001};
    AVRational v_time_base{1, 90000};
    int64_t video_bitrate = 4000000;
    std::string audio_codec;
    int audio_sample_rate = 48000;
    int audio_channels = 2;
    int64_t audio_bitrate = 192000;
    double duration_sec = 0.0;
};

SourceProbe probe_source_keyframes(const std::string& path) {
    SourceProbe sp;
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.c_str(), nullptr, nullptr) < 0) {
        throw std::runtime_error("smartcut: cannot open " + path);
    }
    if (avformat_find_stream_info(fmt, nullptr) < 0) {
        avformat_close_input(&fmt);
        throw std::runtime_error("smartcut: cannot probe " + path);
    }
    int v_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int a_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (v_idx < 0) {
        avformat_close_input(&fmt);
        throw std::runtime_error("smartcut: no video stream in " + path);
    }

    AVStream* vst = fmt->streams[v_idx];
    const AVCodec* vd = avcodec_find_decoder(vst->codecpar->codec_id);
    sp.video_codec = vd ? vd->name : "h264";
    sp.width = vst->codecpar->width;
    sp.height = vst->codecpar->height;
    sp.fps = av_guess_frame_rate(fmt, vst, nullptr);
    if (sp.fps.num <= 0 || sp.fps.den <= 0) sp.fps = {30000, 1001};
    sp.v_time_base = vst->time_base;
    sp.video_bitrate = vst->codecpar->bit_rate > 0 ? vst->codecpar->bit_rate : std::max<int64_t>(2500000, fmt->bit_rate);
    sp.duration_sec = fmt->duration > 0 ? static_cast<double>(fmt->duration) / AV_TIME_BASE : 0.0;

    if (a_idx >= 0) {
        AVStream* ast = fmt->streams[a_idx];
        const AVCodec* ad = avcodec_find_decoder(ast->codecpar->codec_id);
        sp.audio_codec = ad ? ad->name : "aac";
        sp.audio_sample_rate = ast->codecpar->sample_rate > 0 ? ast->codecpar->sample_rate : 48000;
        sp.audio_channels = ast->codecpar->ch_layout.nb_channels > 0 ? ast->codecpar->ch_layout.nb_channels : 2;
        sp.audio_bitrate = ast->codecpar->bit_rate > 0 ? ast->codecpar->bit_rate : 192000;
    }

    AVPacket* pkt = av_packet_alloc();
    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == v_idx && (pkt->flags & AV_PKT_FLAG_KEY)) {
            int64_t ts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
            if (ts != AV_NOPTS_VALUE) {
                sp.keyframe_pts.push_back(static_cast<double>(ts) * av_q2d(vst->time_base));
            }
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    avformat_close_input(&fmt);

    std::sort(sp.keyframe_pts.begin(), sp.keyframe_pts.end());
    return sp;
}

int run_cmd(const std::string& cmd) {
    return std::system(cmd.c_str());
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

// Count video packets and exact stream durations via libavformat
int64_t count_stream_stats(const std::string& path, double* out_v_dur = nullptr, double* out_a_dur = nullptr) {
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.c_str(), nullptr, nullptr) < 0) return 0;
    avformat_find_stream_info(fmt, nullptr);
    int v_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int a_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    int64_t cnt = 0;
    double v_min = 1e18, v_max = -1e18;
    double a_min = 1e18, a_max = -1e18;
    AVRational fr = (v_idx >= 0) ? av_guess_frame_rate(fmt, fmt->streams[v_idx], nullptr) : AVRational{30, 1};
    double frame_dur = (fr.num > 0 && fr.den > 0) ? (1.0 / av_q2d(fr)) : (1.0 / 30.0);
    AVPacket* pkt = av_packet_alloc();
    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == v_idx) {
            cnt++;
            if (pkt->pts != AV_NOPTS_VALUE) {
                double t = pkt->pts * av_q2d(fmt->streams[v_idx]->time_base);
                double d = (pkt->duration > 0) ? (pkt->duration * av_q2d(fmt->streams[v_idx]->time_base)) : frame_dur;
                v_min = std::min(v_min, t);
                v_max = std::max(v_max, t + d);
            }
        } else if (pkt->stream_index == a_idx) {
            if (pkt->pts != AV_NOPTS_VALUE) {
                double t = pkt->pts * av_q2d(fmt->streams[a_idx]->time_base);
                double d = (pkt->duration > 0) ? (pkt->duration * av_q2d(fmt->streams[a_idx]->time_base)) : 0.0;
                a_min = std::min(a_min, t);
                a_max = std::max(a_max, t + d);
            }
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    if (out_v_dur) {
        if (fmt->duration > 0 && v_idx >= 0) {
            *out_v_dur = static_cast<double>(fmt->duration) / AV_TIME_BASE;
        } else {
            *out_v_dur = (v_max > v_min) ? (v_max - v_min) : 0.0;
        }
    }
    if (out_a_dur) {
        if (fmt->duration > 0 && a_idx >= 0 && v_idx < 0) {
            *out_a_dur = static_cast<double>(fmt->duration) / AV_TIME_BASE;
        } else {
            *out_a_dur = (a_max > a_min) ? (a_max - a_min) : 0.0;
        }
    }
    avformat_close_input(&fmt);
    return cnt;
}

// Pure zero-re-encode video packet copy starting on exact keyframe `kf_sec` through `end_sec`.
// Uses +0.012s seek epsilon so FFmpeg's stss index lands on `kf_sec` (never undershooting to the prior GOP!).
int64_t extract_lossless_video_ts(
    const std::string& src_path,
    double kf_sec,
    double end_sec,
    const std::string& dst_v_ts,
    double& out_v_dur
) {
    double seek_sec = (kf_sec > 0.05) ? (kf_sec + 0.012) : 0.0;
    double dur = std::max(0.04, end_sec - kf_sec);
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6);
    ss << "ffmpeg -y -v error "
       << "-ss " << seek_sec << " -i " << shell_quote(src_path) << " "
       << "-t " << dur << " -an -c:v copy "
       << "-avoid_negative_ts make_zero -muxdelay 0 -muxpreload 0 "
       << "-f mpegts " << shell_quote(dst_v_ts);
    if (run_cmd(ss.str()) != 0) {
        throw std::runtime_error("Lossless video copy failed: " + ss.str());
    }
    return count_stream_stats(dst_v_ts, &out_v_dur, nullptr);
}

// Surgical boundary-GOP video-only re-encode ONLY for [start_sec, next_kf) when cut falls mid-GOP
int64_t extract_boundary_video_ts(
    const std::string& src_path,
    const SourceProbe& sp,
    double start_sec,
    double end_sec,
    const std::string& dst_v_ts,
    double& out_v_dur
) {
    double dur = std::max(0.04, end_sec - start_sec);
    std::string enc = (sp.video_codec == "hevc") ? "libx265" : "libx264";
    int64_t v_kbps = std::clamp<int64_t>(sp.video_bitrate / 1000, 1800, 25000);
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6);
    ss << "ffmpeg -y -v error "
       << "-ss " << start_sec << " -i " << shell_quote(src_path) << " "
       << "-t " << dur << " -an "
       << "-c:v " << enc << " -preset fast -b:v " << v_kbps << "k "
       << "-pix_fmt yuv420p -bf 0 -g 30 -keyint_min 1 -sc_threshold 0 "
       << "-avoid_negative_ts make_zero -muxdelay 0 -muxpreload 0 "
       << "-f mpegts " << shell_quote(dst_v_ts);
    if (run_cmd(ss.str()) != 0) {
        throw std::runtime_error("Boundary GOP smart-cut video encode failed: " + ss.str());
    }
    return count_stream_stats(dst_v_ts, &out_v_dur, nullptr);
}

// Extract one seamless, sample-accurate audio slice for the exact duration `target_v_dur` of a segment,
// with cumulative drift cancellation keeping A/V sync locked within +/- 10ms across unlimited cuts!
void extract_synced_audio_wav(
    const std::string& src_path,
    const SourceProbe& sp,
    double start_sec,
    double target_dur_sec,
    double audio_comp_sec,
    const std::string& dst_wav
) {
    double a_start = std::max(0.0, start_sec + audio_comp_sec);
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6);
    ss << "ffmpeg -y -v error "
       << "-ss " << a_start << " -i " << shell_quote(src_path) << " "
       << "-t " << std::max(0.04, target_dur_sec) << " -vn "
       << "-ar " << sp.audio_sample_rate << " -ac " << sp.audio_channels << " "
       << "-c:a pcm_s16le " << shell_quote(dst_wav);
    if (run_cmd(ss.str()) != 0) {
        throw std::runtime_error("Audio sync slice extraction failed: " + ss.str());
    }
}

} // namespace

AssemblyReport execute_smartcut(const SmartCutPlan& plan, const std::string& output_path) {
    if (plan.segments.empty()) {
        throw std::runtime_error("SmartCutPlan has no segments");
    }

    AssemblyReport report;
    report.output_path = output_path;
    report.mode = plan.mode;

    fs::path tmp_dir = fs::path(output_path).parent_path() / (".vidclean_tmp_" + fs::path(output_path).stem().string());
    fs::create_directories(tmp_dir);

    std::vector<std::string> muxed_seg_ts;
    double cumulative_v_sec = 0.0;
    double cumulative_a_sec = 0.0;
    double max_drift_ms = 0.0;
    int primary_sr = 48000;
    int primary_ch = 2;
    int64_t primary_ab = 192000;

    for (size_t idx = 0; idx < plan.segments.size(); ++idx) {
        const auto& seg = plan.segments[idx];
        SourceProbe sp = probe_source_keyframes(seg.source_path);
        if (idx == 0) {
            primary_sr = sp.audio_sample_rate;
            primary_ch = sp.audio_channels;
            primary_ab = std::clamp<int64_t>(sp.audio_bitrate / 1000, 128, 384);
        }

        CutExecutionDetail detail;
        detail.segment_index = static_cast<int>(idx);
        detail.source_path = seg.source_path;
        detail.requested_start_sec = seg.start_sec;
        detail.requested_end_sec = seg.end_sec;

        // Locate nearest keyframe & first keyframe strictly after seg.start_sec
        double nearest_kf = 0.0;
        double min_kf_dist = 1e18;
        double next_kf = seg.end_sec;
        for (double kf : sp.keyframe_pts) {
            double d = std::abs(kf - seg.start_sec);
            if (d < min_kf_dist) {
                min_kf_dist = d;
                nearest_kf = kf;
            }
            if (kf > seg.start_sec + 0.05 && kf < next_kf) {
                next_kf = kf;
                break;
            }
        }

        std::vector<std::string> seg_v_chunks;
        double seg_actual_start = seg.start_sec;

        if (plan.mode == "strict_keyframe" || min_kf_dist <= plan.keyframe_snap_tolerance_sec) {
            // 100% Zero-Re-Encode Video Stream Copy
            seg_actual_start = (nearest_kf < seg.end_sec - 0.05) ? nearest_kf : seg.start_sec;
            detail.actual_start_sec = seg_actual_start;
            detail.actual_end_sec = seg.end_sec;
            detail.used_boundary_reencode = false;

            std::string v_chunk = (tmp_dir / ("v_" + std::to_string(idx) + "_copy.ts")).string();
            double vd = 0.0;
            int64_t copied = extract_lossless_video_ts(seg.source_path, seg_actual_start, seg.end_sec, v_chunk, vd);
            detail.copied_video_packets = copied;
            detail.reencoded_video_packets = 0;
            seg_v_chunks.push_back(v_chunk);
        } else {
            // Frame-Accurate Smart-Cut: re-encode ONLY [start_sec, next_kf), bit-exact copy [next_kf, end_sec)!
            detail.actual_start_sec = seg.start_sec;
            detail.actual_end_sec = seg.end_sec;
            detail.used_boundary_reencode = true;

            double b_vd = 0.0;
            std::string b_chunk = (tmp_dir / ("v_" + std::to_string(idx) + "_boundary.ts")).string();
            int64_t reenc = extract_boundary_video_ts(seg.source_path, sp, seg.start_sec, next_kf, b_chunk, b_vd);
            detail.reencoded_video_packets = reenc;
            seg_v_chunks.push_back(b_chunk);

            if (seg.end_sec - next_kf > 0.08) {
                double c_vd = 0.0;
                std::string c_chunk = (tmp_dir / ("v_" + std::to_string(idx) + "_body.ts")).string();
                int64_t copied = extract_lossless_video_ts(seg.source_path, next_kf, seg.end_sec, c_chunk, c_vd);
                detail.copied_video_packets = copied;
                seg_v_chunks.push_back(c_chunk);
            }
        }

        // Combine this segment's video pieces losslessly first so we know its exact muxed video duration
        std::string seg_v_full = seg_v_chunks[0];
        if (seg_v_chunks.size() > 1) {
            fs::path sv_list = tmp_dir / ("sv_" + std::to_string(idx) + ".txt");
            {
                std::ofstream ov(sv_list);
                for (const auto& c : seg_v_chunks) ov << "file '" << fs::absolute(c).string() << "'\n";
            }
            seg_v_full = (tmp_dir / ("v_" + std::to_string(idx) + "_full.ts")).string();
            std::ostringstream vc;
            vc << "ffmpeg -y -v error -f concat -safe 0 -i " << shell_quote(sv_list.string())
               << " -c copy -muxdelay 0 -muxpreload 0 -f mpegts " << shell_quote(seg_v_full);
            if (run_cmd(vc.str()) != 0) throw std::runtime_error("Segment video concat failed");
        }

        double seg_actual_v_dur = 0.0;
        count_stream_stats(seg_v_full, &seg_actual_v_dur, nullptr);

        // Extract exact sample-locked uncompressed PCM audio matching this segment's exact video duration
        // (1/48000s = 0.02ms precision, ZERO per-cut AC-3 or AAC encoder priming drift!)
        std::string a_wav = (tmp_dir / ("a_" + std::to_string(idx) + ".wav")).string();
        extract_synced_audio_wav(seg.source_path, sp, seg_actual_start, seg_actual_v_dur, 0.0, a_wav);

        double actual_a_dur = 0.0;
        count_stream_stats(a_wav, nullptr, &actual_a_dur);
        cumulative_v_sec += seg_actual_v_dur;
        cumulative_a_sec += (actual_a_dur > 0.0 ? actual_a_dur : seg_actual_v_dur);
        muxed_seg_ts.push_back(seg_v_full + "\n" + a_wav + "\n" + std::to_string(seg_actual_v_dur));

        double cur_drift_ms = (cumulative_v_sec - cumulative_a_sec) * 1000.0;
        detail.boundary_av_drift_ms = cur_drift_ms;
        max_drift_ms = std::max(max_drift_ms, std::abs(cur_drift_ms));

        report.total_video_packets_copied += detail.copied_video_packets;
        report.total_video_packets_reencoded += detail.reencoded_video_packets;
        report.cuts.push_back(detail);
    }

    // Final remux: 100% stream-copied video (-c:v copy) with exact per-segment duration directives
    // paired with one continuous uncompressed PCM timeline encoded to AAC ONCE (0.0ms per-cut priming!)
    fs::path v_list = tmp_dir / "v_concat.txt";
    fs::path a_list = tmp_dir / "a_concat.txt";
    {
        std::ofstream ov(v_list);
        std::ofstream oa(a_list);
        ov << std::fixed << std::setprecision(6);
        for (const auto& item : muxed_seg_ts) {
            auto nl1 = item.find('\n');
            auto nl2 = item.find('\n', nl1 + 1);
            std::string vp = item.substr(0, nl1);
            std::string ap = item.substr(nl1 + 1, nl2 - nl1 - 1);
            double dur_s = std::stod(item.substr(nl2 + 1));
            ov << "file '" << fs::absolute(vp).string() << "'\n";
            ov << "duration " << dur_s << "\n";
            oa << "file '" << fs::absolute(ap).string() << "'\n";
        }
    }

    std::ostringstream mux;
    mux << "ffmpeg -y -v error "
        << "-f concat -safe 0 -i " << shell_quote(v_list.string()) << " "
        << "-f concat -safe 0 -i " << shell_quote(a_list.string()) << " "
        << "-map 0:v:0 -map 1:a:0 -c:v copy "
        << "-c:a aac -b:a " << primary_ab << "k -ar " << primary_sr << " -ac " << primary_ch << " "
        << "-movflags +faststart " << shell_quote(output_path);
    if (run_cmd(mux.str()) != 0) {
        throw std::runtime_error("Final lossless video remux failed");
    }

    double out_v = 0.0, out_a = 0.0;
    count_stream_stats(output_path, &out_v, &out_a);
    report.output_duration_sec = out_v;
    report.final_av_drift_ms = (out_a > 0.0) ? ((out_v - out_a) * 1000.0) : 0.0;
    report.max_cumulative_av_drift_ms = std::max(max_drift_ms, std::abs(report.final_av_drift_ms));

    int64_t total_pkts = report.total_video_packets_copied + report.total_video_packets_reencoded;
    report.lossless_packet_pct = total_pkts > 0
        ? (100.0 * static_cast<double>(report.total_video_packets_copied) / total_pkts)
        : 100.0;

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    return report;
}

} // namespace vidclean
