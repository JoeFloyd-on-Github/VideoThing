#include "vidclean/diagnostics.hpp"
#include "vidclean/gpu_remaster.hpp"
#include "vidclean/tiered_memory.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/sha.h>
#include <libswscale/swscale.h>
}

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vidclean {
namespace {

using json = nlohmann::json;

struct RawSyntaxEvent {
    double start_sec = 0.0;
    double end_sec = 0.0;
    std::string stream;   // "video" | "audio" | "container"
    std::string kind;     // "corrupt_packet" | "pts_gap" | "pts_backward" | "codec_syntax_error" | "empty_keyframe"
    std::string severity; // "low" | "medium" | "high"
    int count = 1;
    double max_gap_ms = 0.0;
    std::string detail;
};

void push_or_coalesce(std::vector<RawSyntaxEvent>& events, const RawSyntaxEvent& ev) {
    if (!events.empty()) {
        auto& back = events.back();
        if (back.stream == ev.stream && back.kind == ev.kind &&
            ev.start_sec <= back.end_sec + 1.25) {
            back.end_sec = std::max(back.end_sec, ev.end_sec);
            back.count += ev.count;
            back.max_gap_ms = std::max(back.max_gap_ms, ev.max_gap_ms);
            if (ev.severity == "high") back.severity = "high";
            else if (ev.severity == "medium" && back.severity == "low") back.severity = "medium";
            return;
        }
    }
    events.push_back(ev);
}

} // namespace

std::string scan_bitstream_syntax_tiered(const TieredMemoryBuffer& buf) {
    auto t0 = std::chrono::steady_clock::now();
    TieredAvFormat tf;
    if (!tf.open(buf)) {
        return json({{"error", "failed_to_open_tiered_buffer"}}).dump();
    }

    AVFormatContext* fmt = tf.fmt;
    int vst_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int ast_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);

    AVStream* vst = (vst_idx >= 0) ? fmt->streams[vst_idx] : nullptr;
    AVStream* ast = (ast_idx >= 0) ? fmt->streams[ast_idx] : nullptr;

    double duration_sec = (fmt->duration > 0) ? ((double)fmt->duration / (double)AV_TIME_BASE) : 0.0;
    double v_fps = 29.97;
    if (vst && vst->avg_frame_rate.num > 0 && vst->avg_frame_rate.den > 0) {
        v_fps = av_q2d(vst->avg_frame_rate);
    } else if (vst && vst->r_frame_rate.num > 0 && vst->r_frame_rate.den > 0) {
        v_fps = av_q2d(vst->r_frame_rate);
    }
    double frame_dur = (v_fps > 1.0 && v_fps < 240.0) ? (1.0 / v_fps) : (1.0 / 29.97);

    std::string v_codec = (vst && vst->codecpar) ? (avcodec_get_name(vst->codecpar->codec_id) ?: "unknown") : "none";
    std::string a_codec = (ast && ast->codecpar) ? (avcodec_get_name(ast->codecpar->codec_id) ?: "unknown") : "none";
    int width = (vst && vst->codecpar) ? vst->codecpar->width : 0;
    int height = (vst && vst->codecpar) ? vst->codecpar->height : 0;

    // Optional lightweight audio syntax decoder (fast: validates AC3/AAC CRC & syntax in <1.5s)
    AVCodecContext* adec = nullptr;
    AVFrame* afr = nullptr;
    if (ast && ast->codecpar) {
        const AVCodec* ac = avcodec_find_decoder(ast->codecpar->codec_id);
        if (ac) {
            adec = avcodec_alloc_context3(ac);
            if (adec && avcodec_parameters_to_context(adec, ast->codecpar) >= 0) {
                adec->err_recognition = AV_EF_CRCCHECK | AV_EF_BITSTREAM | AV_EF_BUFFER;
                if (avcodec_open2(adec, ac, nullptr) == 0) {
                    afr = av_frame_alloc();
                } else {
                    avcodec_free_context(&adec);
                }
            } else {
                avcodec_free_context(&adec);
            }
        }
    }

    // Deterministic content-addressable stream_uid hash builder:
    // Hashes codec params, resolution, duration, and 16 uniformly sampled 64KB byte slices
    // directly from TieredMemoryBuffer (never uses filename!).
    AVSHA* uid_sha = av_sha_alloc();
    av_sha_init(uid_sha, 256);
    {
        char hdr[256];
        int n = std::snprintf(
            hdr, sizeof(hdr), "vc_uid_v1|%s|%s|%dx%d|%.3f|%lld|",
            v_codec.c_str(), a_codec.c_str(), width, height, duration_sec, (long long)buf.size_bytes()
        );
        if (n > 0) av_sha_update(uid_sha, reinterpret_cast<const uint8_t*>(hdr), (size_t)n);

        const int64_t total_sz = buf.size_bytes();
        const int64_t slice_sz = 65536;
        std::vector<uint8_t> tmp(slice_sz);
        for (int i = 0; i < 16; ++i) {
            int64_t off = (total_sz > slice_sz)
                ? (int64_t)((double)i * (double)(total_sz - slice_sz) / 15.0)
                : 0;
            int64_t got = buf.read_at(off, tmp.data(), std::min(slice_sz, total_sz - off));
            if (got > 0) av_sha_update(uid_sha, tmp.data(), (size_t)got);
        }
    }
    uint8_t uid_digest[32];
    av_sha_final(uid_sha, uid_digest);
    av_free(uid_sha);
    char uid_hex[65];
    for (int i = 0; i < 32; ++i) std::snprintf(uid_hex + i * 2, 3, "%02x", uid_digest[i]);
    uid_hex[64] = '\0';
    std::string stream_uid = std::string("sha256:") + uid_hex;

    AVPacket* pkt = av_packet_alloc();
    std::vector<RawSyntaxEvent> events;

    double last_v_dts = -1e9;
    double last_a_pts = -1e9;
    int64_t total_v_pkts = 0;
    int64_t total_a_pkts = 0;
    int64_t corrupt_v_pkts = 0;
    int64_t corrupt_a_pkts = 0;
    int64_t pts_gap_count = 0;
    int64_t audio_decode_errs = 0;

    const uint64_t start_cancel_epoch = gpu_remaster_cancel_epoch();
    bool cancelled = false;

    while (av_read_frame(fmt, pkt) >= 0) {
        if (gpu_remaster_cancel_epoch() != start_cancel_epoch) {
            cancelled = true;
            av_packet_unref(pkt);
            break;
        }

        if (pkt->stream_index == vst_idx && vst) {
            total_v_pkts++;
            int64_t ts_raw = (pkt->dts != AV_NOPTS_VALUE) ? pkt->dts : pkt->pts;
            double t = (ts_raw != AV_NOPTS_VALUE) ? ((double)ts_raw * av_q2d(vst->time_base)) : std::max(0.0, last_v_dts);

            if (pkt->flags & AV_PKT_FLAG_CORRUPT) {
                corrupt_v_pkts++;
                push_or_coalesce(events, {
                    t, t + frame_dur, "video", "corrupt_packet", "high", 1, 0.0,
                    "Container/demuxer flagged video packet as AV_PKT_FLAG_CORRUPT"
                });
            }
            if ((pkt->flags & AV_PKT_FLAG_KEY) && pkt->size <= 16) {
                corrupt_v_pkts++;
                push_or_coalesce(events, {
                    t, t + frame_dur, "video", "empty_keyframe", "high", 1, 0.0,
                    "Video keyframe packet has truncated/empty payload (<= 16 bytes)"
                });
            }
            if (last_v_dts > -1e8 && ts_raw != AV_NOPTS_VALUE) {
                double dt = t - last_v_dts;
                if (dt < -0.002) {
                    pts_gap_count++;
                    push_or_coalesce(events, {
                        std::max(0.0, t), std::max(0.0, last_v_dts), "video", "pts_backward", "medium", 1,
                        std::fabs(dt) * 1000.0,
                        "Non-monotonic backward video DTS jump"
                    });
                } else if (dt > std::max(0.15, 3.5 * frame_dur)) {
                    pts_gap_count++;
                    push_or_coalesce(events, {
                        std::max(0.0, last_v_dts), std::max(0.0, t), "video", "pts_gap",
                        (dt > 0.5 ? "high" : "medium"), 1, dt * 1000.0,
                        "Missing video frames / PTS discontinuity gap"
                    });
                }
            }
            if (ts_raw != AV_NOPTS_VALUE) last_v_dts = t;
        } else if (pkt->stream_index == ast_idx && ast) {
            total_a_pkts++;
            int64_t ts_raw = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
            double t = (ts_raw != AV_NOPTS_VALUE) ? ((double)ts_raw * av_q2d(ast->time_base)) : std::max(0.0, last_a_pts);

            if (pkt->flags & AV_PKT_FLAG_CORRUPT) {
                corrupt_a_pkts++;
                push_or_coalesce(events, {
                    t, t + 0.032, "audio", "corrupt_packet", "high", 1, 0.0,
                    "Container/demuxer flagged audio packet as AV_PKT_FLAG_CORRUPT"
                });
            }
            if (last_a_pts > -1e8 && ts_raw != AV_NOPTS_VALUE) {
                double dt = t - last_a_pts;
                if (dt > 0.25) {
                    pts_gap_count++;
                    push_or_coalesce(events, {
                        std::max(0.0, last_a_pts), std::max(0.0, t), "audio", "pts_gap",
                        (dt > 0.6 ? "high" : "medium"), 1, dt * 1000.0,
                        "Audio PTS discontinuity gap"
                    });
                }
            }
            if (adec && afr) {
                int rc = avcodec_send_packet(adec, pkt);
                if (rc < 0 && rc != AVERROR(EAGAIN)) {
                    audio_decode_errs++;
                    push_or_coalesce(events, {
                        std::max(0.0, t), std::max(0.0, t) + 0.032, "audio", "codec_syntax_error", "high", 1, 0.0,
                        "Compressed audio bitstream syntax/CRC error (e.g. corrupt AC3/AAC block)"
                    });
                } else {
                    while (avcodec_receive_frame(adec, afr) == 0) {
                        if (afr->decode_error_flags != 0) {
                            audio_decode_errs++;
                            push_or_coalesce(events, {
                                std::max(0.0, t), std::max(0.0, t) + 0.032, "audio", "codec_syntax_error", "medium", 1, 0.0,
                                "Audio decoder reported frame decode_error_flags"
                            });
                        }
                        av_frame_unref(afr);
                    }
                }
            }
            if (ts_raw != AV_NOPTS_VALUE) last_a_pts = t;
        }
        av_packet_unref(pkt);
    }

    av_packet_free(&pkt);
    if (afr) av_frame_free(&afr);
    if (adec) avcodec_free_context(&adec);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    json ev_arr = json::array();
    int high_cnt = 0, med_cnt = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto& e = events[i];
        if (e.severity == "high") high_cnt++;
        else if (e.severity == "medium") med_cnt++;
        double dur = std::max(0.01, e.end_sec - e.start_sec);
        ev_arr.push_back({
            {"id", "syn_" + std::to_string(i + 1)},
            {"start_sec", std::round(e.start_sec * 1000.0) / 1000.0},
            {"end_sec", std::round(e.end_sec * 1000.0) / 1000.0},
            {"duration_sec", std::round(dur * 1000.0) / 1000.0},
            {"stream", e.stream},
            {"kind", e.kind},
            {"severity", e.severity},
            {"packet_count", e.count},
            {"max_gap_ms", std::round(e.max_gap_ms * 10.0) / 10.0},
            {"detail", e.detail},
        });
    }

    json out = {
        {"schema_version", 1},
        {"report_type", "syntax"},
        {"cancelled", cancelled},
        {"stream_uid", stream_uid},
        {"stream_info", {
            {"video_codec", v_codec},
            {"audio_codec", a_codec},
            {"width", width},
            {"height", height},
            {"fps", std::round(v_fps * 1000.0) / 1000.0},
            {"duration_sec", std::round(duration_sec * 1000.0) / 1000.0},
            {"file_size_bytes", buf.size_bytes()},
            {"storage_tier", memory_tier_name(buf.tier())},
        }},
        {"summary", {
            {"status", events.empty() ? "clean" : (high_cnt > 0 ? "errors_found" : "warnings_found")},
            {"total_events", events.size()},
            {"high_severity_count", high_cnt},
            {"medium_severity_count", med_cnt},
            {"total_video_packets", total_v_pkts},
            {"total_audio_packets", total_a_pkts},
            {"corrupt_video_packets", corrupt_v_pkts},
            {"corrupt_audio_packets", corrupt_a_pkts},
            {"audio_syntax_errors", audio_decode_errs},
            {"pts_discontinuities", pts_gap_count},
            {"elapsed_sec", std::round(elapsed * 1000.0) / 1000.0},
        }},
        {"events", ev_arr},
    };
    return out.dump();
}

int sample_frames_bgr24_tiered(
    const TieredMemoryBuffer& buf,
    const double* timestamps_sec,
    int count,
    int dst_w,
    int dst_h,
    uint8_t* out_bgr,
    uint8_t* out_valid
) {
    if (!buf.is_valid() || !timestamps_sec || count <= 0 || dst_w <= 0 || dst_h <= 0 || !out_bgr || !out_valid) {
        return 0;
    }
    std::fill(out_valid, out_valid + count, static_cast<uint8_t>(0));

    TieredAvFormat tf;
    if (!tf.open(buf)) return 0;

    AVFormatContext* fmt = tf.fmt;
    int vst_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vst_idx < 0) return 0;
    AVStream* vst = fmt->streams[vst_idx];

    const AVCodec* vcodec = avcodec_find_decoder(vst->codecpar->codec_id);
    if (!vcodec) return 0;
    AVCodecContext* vdec = avcodec_alloc_context3(vcodec);
    if (!vdec) return 0;
    avcodec_parameters_to_context(vdec, vst->codecpar);
    // Single-frame low-latency decode: avoids multi-thread frame buffering delay when decoding 1 keyframe per seek!
    vdec->thread_count = 1;
    vdec->skip_frame = AVDISCARD_NONKEY;
    if (avcodec_open2(vdec, vcodec, nullptr) < 0) {
        avcodec_free_context(&vdec);
        return 0;
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();
    SwsContext* sws = nullptr;
    int sws_w = 0, sws_h = 0, sws_fmt = -1;
    const size_t frame_bytes = (size_t)dst_w * (size_t)dst_h * 3;
    int ok_count = 0;

    auto convert_frame = [&](int slot_idx) -> bool {
        if (fr->width <= 0 || fr->height <= 0 || !fr->data[0]) return false;
        if (!sws || sws_w != fr->width || sws_h != fr->height || sws_fmt != fr->format) {
            if (sws) sws_freeContext(sws);
            sws = sws_getContext(
                fr->width, fr->height, (AVPixelFormat)fr->format,
                dst_w, dst_h, AV_PIX_FMT_BGR24,
                SWS_AREA, nullptr, nullptr, nullptr
            );
            sws_w = fr->width;
            sws_h = fr->height;
            sws_fmt = fr->format;
        }
        if (!sws) return false;
        uint8_t* dst_data[4] = { out_bgr + (size_t)slot_idx * frame_bytes, nullptr, nullptr, nullptr };
        int dst_linesize[4] = { dst_w * 3, 0, 0, 0 };
        sws_scale(sws, fr->data, fr->linesize, 0, fr->height, dst_data, dst_linesize);
        out_valid[slot_idx] = 1;
        ok_count++;
        return true;
    };

    const uint64_t start_cancel_epoch = gpu_remaster_cancel_epoch();
    for (int i = 0; i < count; ++i) {
        if (gpu_remaster_cancel_epoch() != start_cancel_epoch) break;
        double ts = std::max(0.0, timestamps_sec[i]);
        int64_t seek_ts = (int64_t)(ts / av_q2d(vst->time_base));
        if (av_seek_frame(fmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD) < 0) continue;
        avcodec_flush_buffers(vdec);

        bool got = false;
        bool sent_key = false;
        int tries = 0;
        while (!got && tries < 240 && av_read_frame(fmt, pkt) >= 0) {
            if (pkt->stream_index == vst_idx) {
                tries++;
                if ((pkt->flags & AV_PKT_FLAG_KEY) || tries > 60) {
                    if (avcodec_send_packet(vdec, pkt) == 0) {
                        sent_key = true;
                        while (avcodec_receive_frame(vdec, fr) == 0) {
                            got = convert_frame(i);
                            av_frame_unref(fr);
                            if (got) break;
                        }
                        // If B-frame reordering held the keyframe inside vdec, flush immediately!
                        if (!got && sent_key && (pkt->flags & AV_PKT_FLAG_KEY)) {
                            avcodec_send_packet(vdec, nullptr);
                            while (avcodec_receive_frame(vdec, fr) == 0) {
                                got = convert_frame(i);
                                av_frame_unref(fr);
                                if (got) break;
                            }
                            avcodec_flush_buffers(vdec);
                        }
                    }
                }
            }
            av_packet_unref(pkt);
        }
    }

    if (sws) sws_freeContext(sws);
    av_frame_free(&fr);
    av_packet_free(&pkt);
    avcodec_free_context(&vdec);
    return ok_count;
}

} // namespace vidclean
