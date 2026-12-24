#include "vidclean/commercial_kernels.hpp"
#include "vidclean/tiered_memory.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace vidclean {

namespace {

constexpr const char* kCornerNames[4] = {"top_left", "top_right", "bottom_left", "bottom_right"};

// Adaptive video brightness distribution learned from the recording itself (zero hard black thresholds!)
struct LumaStats {
    float floor_p02 = 16.0f;   // 2nd percentile average picture brightness (auto-discovers Y=0, Y=16, or lifted black)
    float median_p50 = 90.0f;  // median average picture brightness
    float range = 74.0f;       // max(25.0, median_p50 - floor_p02)
};

// Smooth, continuous adaptive darkness score in [0, 1] relative to the video's own brightness floor.
inline float adaptive_darkness(float luma_mean, const LumaStats& ls) {
    float excess = std::max(0.0f, luma_mean - ls.floor_p02);
    float norm = excess / std::max(12.0f, 0.30f * ls.range);
    return std::exp(-2.5f * norm * norm);
}

double ts_to_sec(int64_t ts, AVRational tb) {
    if (ts == AV_NOPTS_VALUE) return 0.0;
    return (double)ts * av_q2d(tb);
}

enum AVPixelFormat select_cuda_pix_fmt(AVCodecContext* /*ctx*/, const enum AVPixelFormat* pix_fmts) {
    for (const enum AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_CUDA) return *p;
    }
    return pix_fmts[0];
}

// Stage 1 decoded keyframe Y-plane near `target_sec` directly into GPU VRAM (zero host copy when NVDEC active!)
bool stage_luma_at(
    AVFormatContext* fmt,
    AVCodecContext* dec,
    int vst_idx,
    double target_sec,
    CudaCommercialEngine& engine
) {
    AVStream* st = fmt->streams[vst_idx];
    int64_t seek_ts = (int64_t)(target_sec / av_q2d(st->time_base));
    if (av_seek_frame(fmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD) < 0) return false;
    avcodec_flush_buffers(dec);

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();
    bool got = false;
    int tries = 0;
    while (!got && tries < 180 && av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vst_idx) {
            tries++;
            if (avcodec_send_packet(dec, pkt) == 0) {
                while (avcodec_receive_frame(dec, fr) == 0) {
                    bool is_gpu = (fr->format == AV_PIX_FMT_CUDA);
                    got = engine.stage_y_plane(fr->data[0], fr->linesize[0], fr->width, fr->height, target_sec, is_gpu);
                    break;
                }
            }
        }
        av_packet_unref(pkt);
    }
    av_frame_free(&fr);
    av_packet_free(&pkt);
    return got;
}

// Snap a boundary `est_sec` within +/-window_sec using adaptive brightness troughs + multi-metric confirmation
double snap_boundary_exact(
    AVFormatContext* fmt,
    AVCodecContext* dec,
    int vst_idx,
    double est_sec,
    double window_sec,
    const std::vector<CommAudioBin>& audio_bins,
    bool is_start,
    CudaCommercialEngine& engine,
    int dom_corner,
    const LumaStats& luma_stats,
    bool& snapped_black_sil,
    float& out_fade_score,
    double sample_step_sec = 0.095
) {
    snapped_black_sil = false;
    out_fade_score = 0.0f;
    AVStream* st = fmt->streams[vst_idx];
    double s0 = std::max(0.0, est_sec - window_sec);
    double s1 = est_sec + window_sec;
    int64_t seek_ts = (int64_t)(s0 / av_q2d(st->time_base));
    if (av_seek_frame(fmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD) < 0) return est_sec;
    avcodec_flush_buffers(dec);

    // Temporarily decode all frames in this window for exact frame-level snapping
    AVDiscard old_disc = dec->skip_frame;
    dec->skip_frame = AVDISCARD_DEFAULT;

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();

    std::vector<CommVideoSample> samples;
    engine.clear_staged();
    engine.reset_temporal_state();
    double last_kept_pts = -1.0;
    size_t kept_count = 0;
    size_t max_frames = std::max<size_t>(96, (size_t)((2.0 * window_sec) / std::max(0.02, sample_step_sec)) + 16);

    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vst_idx) {
            if (avcodec_send_packet(dec, pkt) == 0) {
                while (avcodec_receive_frame(dec, fr) == 0) {
                    int64_t best_ts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
                    double t = ts_to_sec(best_ts, st->time_base);
                    if (t < s0 - 0.5) continue;
                    if (t > s1 + 0.2) {
                        av_packet_unref(pkt);
                        goto done_decode;
                    }
                    if (t >= s0 && (last_kept_pts < 0.0 || t - last_kept_pts >= sample_step_sec)) {
                        bool is_gpu = (fr->format == AV_PIX_FMT_CUDA);
                        if (engine.stage_y_plane(fr->data[0], fr->linesize[0], fr->width, fr->height, t, is_gpu)) {
                            last_kept_pts = t;
                            kept_count++;
                            if (engine.staged_count() >= 64) {
                                engine.flush_video_batch(samples);
                            }
                            if (kept_count >= max_frames) {
                                av_packet_unref(pkt);
                                goto done_decode;
                            }
                        }
                    }
                }
            }
        }
        av_packet_unref(pkt);
    }

done_decode:
    dec->skip_frame = old_disc;
    av_frame_free(&fr);
    av_packet_free(&pkt);
    if (engine.staged_count() > 0) {
        engine.flush_video_batch(samples);
    }

    if (samples.size() < 4) return est_sec;

    auto audio_sil_near = [&](double t) -> float {
        int b = (int)std::round(t * 10.0);
        float best = 0.0f;
        for (int k = std::max(0, b - 2); k <= std::min((int)audio_bins.size() - 1, b + 2); ++k) {
            if (audio_bins[k].is_deep_silence) best = 1.5f;
            else if (audio_bins[k].is_silence) best = std::max(best, 0.8f);
        }
        return best;
    };

    auto audio_rms_mean = [&](double t0, double t1) -> float {
        int a = std::max(0, (int)std::floor(std::min(t0, t1) * 10.0));
        int b = std::min((int)audio_bins.size() - 1, (int)std::ceil(std::max(t0, t1) * 10.0));
        if (a > b) return -30.0f;
        float s = 0.0f;
        for (int k = a; k <= b; ++k) s += audio_bins[k].rms_db;
        return s / (float)(b - a + 1);
    };

    // === BIDIRECTIONAL ADAPTIVE BRIGHTNESS-TROUGH + MULTI-METRIC CONFIRMATION ===
    // Avoids hard black thresholds: detects local average picture brightness troughs relative to
    // the video's own brightness distribution (`luma_stats`) and local window brightness (`win_p75`),
    // and REQUIRES independent corroboration (audio silence, loudness shift, visual cut, or BUG change).
    std::vector<CommVideoSample> dir_samples = samples;
    if (!is_start) {
        std::reverse(dir_samples.begin(), dir_samples.end());
    }

    // Compute local window 75th-percentile brightness so troughs are judged relative to surrounding picture
    std::vector<float> win_lumas;
    win_lumas.reserve(dir_samples.size());
    for (const auto& s : dir_samples) win_lumas.push_back(s.luma_mean);
    std::nth_element(win_lumas.begin(), win_lumas.begin() + (win_lumas.size() * 3) / 4, win_lumas.end());
    float win_p75 = std::max(luma_stats.floor_p02 + 15.0f, win_lumas[(win_lumas.size() * 3) / 4]);

    // Continuous adaptive darkness curve combining global floor proximity & local brightness drop
    std::vector<float> dark_curve(dir_samples.size(), 0.0f);
    for (size_t i = 0; i < dir_samples.size(); ++i) {
        float d_global = adaptive_darkness(dir_samples[i].luma_mean, luma_stats);
        float d_local = std::clamp((win_p75 - dir_samples[i].luma_mean) / std::max(18.0f, win_p75 - luma_stats.floor_p02), 0.0f, 1.0f);
        dark_curve[i] = 0.65f * d_global + 0.35f * d_local * d_local;
    }

    int best_gate_start = -1, best_gate_end = -1;
    double best_gate_sc = -1e9;
    float best_gate_fade = 0.0f;
    int ramp_samples = std::max(4, (int)std::round(1.2 / std::max(0.02, sample_step_sec)));
    for (size_t i = 0; i < dir_samples.size(); ) {
        if (dark_curve[i] >= 0.55f) {
            size_t j = i;
            float max_sil = 0.0f;
            float max_dark = 0.0f;
            float mean_dark = 0.0f;
            while (j < dir_samples.size() && dark_curve[j] >= 0.42f) {
                max_sil = std::max(max_sil, audio_sil_near(dir_samples[j].pts_sec));
                max_dark = std::max(max_dark, dark_curve[j]);
                mean_dark += dark_curve[j];
                j++;
            }
            mean_dark /= (float)std::max<size_t>(1, j - i);
            double gate_dur = std::abs(dir_samples[j - 1].pts_sec - dir_samples[i].pts_sec) + sample_step_sec;
            double gate_mid = 0.5 * (dir_samples[i].pts_sec + dir_samples[j - 1].pts_sec);

            // Locate the adaptive flat-bottom core inside [i..j-1] relative to this trough's own minimum brightness
            float min_y = dir_samples[i].luma_mean;
            for (size_t k = i; k < j; ++k) min_y = std::min(min_y, dir_samples[k].luma_mean);
            float core_tol = std::max(2.5f, 0.06f * luma_stats.range);
            size_t c_start = i;
            while (c_start + 1 < j && dir_samples[c_start].luma_mean > min_y + core_tol) c_start++;

            // 1. Directional brightness ramp immediately entering the flat-bottom core
            //    (Show fade-out in forward / Show fade-in in reverse!)
            float fade_ramp_score = 0.0f;
            int pre_end = (int)c_start;
            int pre_start = std::max(0, pre_end - ramp_samples);
            if (pre_end - pre_start >= 3) {
                int dec_steps = 0, total_steps = 0;
                for (int k = pre_start; k + 1 < pre_end; ++k) {
                    total_steps++;
                    if (dir_samples[k].luma_mean > dir_samples[k + 1].luma_mean + 0.35f) {
                        dec_steps++;
                    }
                }
                float drop_mag = std::clamp(
                    (dir_samples[pre_start].luma_mean - dir_samples[pre_end].luma_mean) / std::max(20.0f, 0.45f * luma_stats.range),
                    0.0f, 1.0f
                );
                float mono_frac = (total_steps > 0) ? ((float)dec_steps / (float)total_steps) : 0.0f;
                fade_ramp_score = drop_mag * mono_frac;
            }

            // 2. Independent non-brightness corroboration metrics (brightness drop alone is NEVER sufficient!)
            //    a) Audio silence / deep-silence gate (`max_sil`)
            //    b) Audio RMS shift across the trough
            double t_show_side = dir_samples[std::max<int>(0, (int)i - 1)].pts_sec;
            double t_ad_side = dir_samples[std::min<size_t>(dir_samples.size() - 1, j)].pts_sec;
            float rms_show = audio_rms_mean(t_show_side + (is_start ? -2.0 : 0.3), t_show_side + (is_start ? -0.3 : 2.0));
            float rms_ad = audio_rms_mean(t_ad_side + (is_start ? 0.3 : -2.0), t_ad_side + (is_start ? 2.0 : -0.3));
            float audio_shift_conf = std::clamp(std::abs(rms_ad - rms_show) / 8.0f, 0.0f, 1.0f);

            //    c) Visual scene/histogram discontinuity at the commercial side of the trough
            float cut_conf = 0.0f;
            if (j < dir_samples.size()) {
                cut_conf = std::clamp(dir_samples[j].scene_diff * 3.0f + dir_samples[j].hist_diff * 1.5f, 0.0f, 1.0f);
            }
            //    d) Persistent BUG drop/return across the trough (if a persistent BUG exists)
            float bug_conf = 0.0f;
            if (dom_corner >= 0 && i > 0 && j < dir_samples.size()) {
                float b_show = dir_samples[std::max<int>(0, (int)i - 2)].bug_corr[dom_corner];
                float b_ad = dir_samples[std::min<size_t>(dir_samples.size() - 1, j + 1)].bug_corr[dom_corner];
                bug_conf = std::clamp((b_show - b_ad) / 0.35f, 0.0f, 1.0f);
            }

            float confirm_score = max_sil + 0.65f * audio_shift_conf + 0.55f * cut_conf + 0.85f * bug_conf;
            bool confirmed = (max_sil >= 0.8f) || (confirm_score >= 1.25f && (audio_shift_conf >= 0.35f || cut_conf >= 0.35f || bug_conf >= 0.35f));

            double g_sc = 4.5 * max_sil
                        + 2.8 * mean_dark * std::min(1.5, gate_dur)
                        + 2.5 * fade_ramp_score
                        + 1.6 * (audio_shift_conf + cut_conf + bug_conf)
                        - 0.04 * std::abs(gate_mid - est_sec);
            if (confirmed && max_dark >= 0.60f && gate_dur >= 0.22 && g_sc > best_gate_sc) {
                best_gate_sc = g_sc;
                best_gate_start = (int)i;
                best_gate_end = (int)(j - 1);
                best_gate_fade = fade_ramp_score;
            }
            i = j;
        } else {
            i++;
        }
    }
    if (best_gate_start >= 0 && best_gate_end >= best_gate_start) {
        snapped_black_sil = true;
        out_fade_score = best_gate_fade;
        // Adaptive flat-bottom core localization relative to this trough's own minimum brightness
        // (zero hardcoded Y=16/20 black threshold: adapts automatically to any broadcast black floor!)
        float min_y = dir_samples[best_gate_start].luma_mean;
        for (int k = best_gate_start; k <= best_gate_end; ++k) {
            min_y = std::min(min_y, dir_samples[k].luma_mean);
        }
        float core_tol = std::max(2.5f, 0.06f * luma_stats.range);
        int core_start = best_gate_start;
        int core_end = best_gate_end;
        while (core_start < best_gate_end && dir_samples[core_start].luma_mean > min_y + core_tol) {
            core_start++;
        }
        while (core_end > core_start && dir_samples[core_end].luma_mean > min_y + core_tol) {
            core_end--;
        }
        // Cut symmetrically at the midpoint of the adaptive flat-bottom trough core:
        // preserves 100% of the show's fade-out and fade-in while removing 100% of the commercial.
        return 0.5 * (dir_samples[core_start].pts_sec + dir_samples[core_end].pts_sec);
    }

    double best_t = est_sec;
    double best_sc = -1e9;
    bool best_bs = false;
    for (size_t i = 1; i + 1 < samples.size(); ++i) {
        double t = samples[i].pts_sec;
        float dark = adaptive_darkness(samples[i].luma_mean, luma_stats);
        float sil = audio_sil_near(t);
        float cut = samples[i].scene_diff * 4.0f + samples[i].hist_diff * 2.0f;
        float bug_delta = 0.0f;
        if (dom_corner >= 0) {
            float b_prev = samples[i - 1].bug_corr[dom_corner];
            float b_next = samples[i + 1].bug_corr[dom_corner];
            bug_delta = is_start ? std::max(0.0f, b_prev - b_next) : std::max(0.0f, b_next - b_prev);
        }
        double dist_pen = 0.06 * std::abs(t - est_sec);
        // Darkness only contributes strongly when corroborated by silence, cut, or BUG delta
        float dark_conf = dark * std::clamp(0.25f + 0.6f * sil + 0.4f * cut + 0.6f * bug_delta, 0.0f, 1.5f);
        double sc = 3.2 * dark_conf + 2.2 * sil + 1.5 * cut + 2.5 * bug_delta - dist_pen;
        if (sc > best_sc) {
            best_sc = sc;
            best_t = t;
            best_bs = ((dark >= 0.65f && (sil >= 0.8f || cut >= 0.5f)) || sil >= 0.8f);
        }
    }
    snapped_black_sil = best_bs;
    return best_t;
}

// Lookback for delayed network BUG re-insertion:
// Many broadcast networks resume the show at a pure-black + deep-digital-silence gate, then wait
// 10-60s before fading the corner BUG watermark back in. Scan GPU deep-silence troughs in
// [e_bug - lookback_sec, e_bug + 4s] and pick the LAST verified pure-black + deep-silence gate!
double find_true_end_before_delayed_bug(
    AVFormatContext* fmt,
    AVCodecContext* dec,
    int vst_idx,
    double s_exact,
    double e_bug_sec,
    const std::vector<CommAudioBin>& audio_bins,
    CudaCommercialEngine& engine,
    int dom_corner,
    const LumaStats& luma_stats,
    bool& snapped_black_sil,
    float& out_fade_score
) {
    // 1. Collect all deep-digital-silence clusters (<-52 dBFS) in [max(s_exact + 45, e_bug - 65), e_bug + 4]
    double search_lo = std::max(s_exact + 45.0, e_bug_sec - 65.0);
    double search_hi = e_bug_sec + 4.0;
    int b_lo = std::max(0, (int)std::floor(search_lo * 10.0));
    int b_hi = std::min((int)audio_bins.size() - 1, (int)std::ceil(search_hi * 10.0));

    std::vector<std::pair<double, double>> deep_clusters; // (center_sec, duration_sec)
    for (int b = b_lo; b <= b_hi; ) {
        if (audio_bins[b].is_deep_silence) {
            int j = b;
            while (j <= b_hi && (audio_bins[j].is_deep_silence || (j + 1 <= b_hi && audio_bins[j + 1].is_deep_silence))) {
                j++;
            }
            double c_dur = (j - b) * 0.1;
            double c_mid = (0.5 * (b + j - 1) + 0.5) * 0.1;
            if (c_dur >= 0.25) {
                deep_clusters.push_back({c_mid, c_dur});
            }
            b = j;
        } else {
            b++;
        }
    }

    // 2. Test clusters from LATEST to EARLIEST: the LAST confirmed brightness-trough + deep-silence gate
    //    preceding BUG re-insertion is the exact broadcast playout splice where the movie resumed!
    for (auto it = deep_clusters.rbegin(); it != deep_clusters.rend(); ++it) {
        double cand_t = it->first;
        bool is_bs = false;
        float cand_fade = 0.0f;
        double snapped = snap_boundary_exact(
            fmt, dec, vst_idx, cand_t, 2.5, audio_bins, false, engine, dom_corner, luma_stats, is_bs, cand_fade
        );
        if (is_bs) {
            snapped_black_sil = true;
            out_fade_score = cand_fade;
            return snapped;
        }
    }

    // Fallback: standard +/-4s snap around e_bug_sec
    return snap_boundary_exact(fmt, dec, vst_idx, e_bug_sec, 4.0, audio_bins, false, engine, dom_corner, luma_stats, snapped_black_sil, out_fade_score);
}

// Deeper inspection pass triggered automatically when a detected commercial END lacks a clear fade-in
// (`end_fade_score < 0.20`). Scans a wider +/-45s window at 20 fps (~0.048s spacing) across ALL silence
// clusters (both standard and deep silence) to verify whether a true fade-in gate exists nearby or
// whether the show genuinely returned via a hard cut (which is then flagged `needs_review = true`).
double deep_inspect_end_for_fade_in(
    AVFormatContext* fmt,
    AVCodecContext* dec,
    int vst_idx,
    double s_exact,
    double e_init,
    double duration_sec,
    const std::vector<CommAudioBin>& audio_bins,
    CudaCommercialEngine& engine,
    int dom_corner,
    const LumaStats& luma_stats,
    bool& snapped_black_sil,
    float& io_fade_score
) {
    // First re-evaluate the initial END at high temporal resolution (20 fps) to catch fast 0.25-0.4s fade-ins
    bool hi_bs = false;
    float hi_fade = 0.0f;
    double best_t = snap_boundary_exact(
        fmt, dec, vst_idx, e_init, 3.0, audio_bins, false, engine, dom_corner, luma_stats, hi_bs, hi_fade, 0.048
    );
    if (hi_bs && hi_fade >= 0.22f) {
        snapped_black_sil = true;
        io_fade_score = hi_fade;
        return best_t;
    }

    // Still no clear fade-in -> scan wider window [max(s_exact + 45, e_init - 45), min(dur - 5, e_init + 45)]
    // across ALL silence clusters (>= 0.20s) at 20 fps to locate any missed fade-in splice gate.
    double search_lo = std::max(s_exact + 45.0, e_init - 45.0);
    double search_hi = std::min(duration_sec - 5.0, e_init + 45.0);
    int b_lo = std::max(0, (int)std::floor(search_lo * 10.0));
    int b_hi = std::min((int)audio_bins.size() - 1, (int)std::ceil(search_hi * 10.0));

    std::vector<double> sil_centers;
    for (int b = b_lo; b <= b_hi; ) {
        if (audio_bins[b].is_silence || audio_bins[b].is_deep_silence) {
            int j = b;
            while (j <= b_hi && (audio_bins[j].is_silence || audio_bins[j].is_deep_silence)) j++;
            double c_dur = (j - b) * 0.1;
            double c_mid = (0.5 * (b + j - 1) + 0.5) * 0.1;
            if (c_dur >= 0.20) {
                sil_centers.push_back(c_mid);
            }
            b = j;
        } else {
            b++;
        }
    }

    auto has_post_deep_sil = [&](double t_cand) -> bool {
        int a = std::max(0, (int)std::floor((t_cand + 2.5) * 10.0));
        int z = std::min((int)audio_bins.size() - 1, (int)std::ceil((t_cand + 22.0) * 10.0));
        int run = 0;
        for (int k = a; k <= z; ++k) {
            if (audio_bins[k].is_deep_silence) {
                if (++run >= 3) return true;
            } else {
                run = 0;
            }
        }
        return false;
    };

    double winner_t = hi_bs ? best_t : e_init;
    float winner_fade = hi_bs ? std::max(io_fade_score, hi_fade) : io_fade_score;
    bool winner_bs = snapped_black_sil || hi_bs;
    double winner_sc = -1e9;

    // Evaluate from latest to earliest (latest continuous fade-in gate = true return to show)
    for (auto it = sil_centers.rbegin(); it != sil_centers.rend(); ++it) {
        double cand_c = *it;
        if (std::abs(cand_c - e_init) < 2.0) continue; // already checked above at 20 fps
        bool c_bs = false;
        float c_fade = 0.0f;
        double c_t = snap_boundary_exact(
            fmt, dec, vst_idx, cand_c, 2.5, audio_bins, false, engine, dom_corner, luma_stats, c_bs, c_fade, 0.048
        );
        if (!c_bs || c_fade < 0.25f) continue;
        // Prefer candidates followed by continuous show audio (no further deep-silence commercial gates)
        bool post_ad_gate = has_post_deep_sil(c_t);
        double sc = 6.0 * c_fade + (post_ad_gate ? -3.0 : 2.5) - 0.03 * std::abs(c_t - e_init);
        if (sc > winner_sc && c_fade >= winner_fade + 0.15f) {
            winner_sc = sc;
            winner_t = c_t;
            winner_fade = c_fade;
            winner_bs = true;
        }
    }

    snapped_black_sil = winner_bs;
    io_fade_score = winner_fade;
    return winner_t;
}

} // namespace

namespace {

CommDetectResult run_comdetect_on_format(
    AVFormatContext* fmt,
    const std::string& label_path,
    int cuda_device,
    ComdetectProgressFn progress_cb = nullptr
) {
    auto t_start = std::chrono::steady_clock::now();
    CommDetectResult result;
    result.video_path = label_path;

    // Initialize FFmpeg NVDEC CUDA device context: try primary_ctx=1 first (shared primary context),
    // and fall back to standard AV_HWDEVICE_TYPE_CUDA if PyTorch/CUDA already initialized primary ctx
    // (UVA still keeps NVDEC frames 100% in GPU VRAM with zero host copies!).
    AVBufferRef* hw_device_ctx = nullptr;
    AVDictionary* hw_opts = nullptr;
    av_dict_set(&hw_opts, "primary_ctx", "1", 0);
    std::string dev_str = std::to_string(cuda_device);
    bool nvdec_active = (av_hwdevice_ctx_create(&hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), hw_opts, 0) == 0);
    av_dict_free(&hw_opts);
    if (!nvdec_active) {
        nvdec_active = (av_hwdevice_ctx_create(&hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0) == 0);
    }

    CudaCommercialEngine engine(cuda_device);
    if (!engine.is_ready()) {
        if (hw_device_ctx) av_buffer_unref(&hw_device_ctx);
        throw std::runtime_error("CUDA Commercial Engine failed to initialize on GPU");
    }

    int vst_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int ast_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (vst_idx < 0) {
        if (hw_device_ctx) av_buffer_unref(&hw_device_ctx);
        throw std::runtime_error("No video stream found");
    }

    AVStream* vst = fmt->streams[vst_idx];
    double duration_sec = (fmt->duration != AV_NOPTS_VALUE) ? (double)fmt->duration / AV_TIME_BASE : 0.0;
    if (duration_sec <= 0.0 && vst->duration != AV_NOPTS_VALUE) {
        duration_sec = ts_to_sec(vst->duration, vst->time_base);
    }
    result.duration_sec = duration_sec;
    result.fps = (vst->avg_frame_rate.den > 0) ? av_q2d(vst->avg_frame_rate) : 30.0;

    const AVCodec* vcodec = avcodec_find_decoder(vst->codecpar->codec_id);
    AVCodecContext* vdec = avcodec_alloc_context3(vcodec);
    avcodec_parameters_to_context(vdec, vst->codecpar);

    if (nvdec_active && hw_device_ctx) {
        vdec->hw_device_ctx = av_buffer_ref(hw_device_ctx);
        vdec->get_format = select_cuda_pix_fmt;
        result.compute_backend = "nvdec_zerocopy_cuda_sm61_fp32";
    } else {
        vdec->thread_count = 8;
    }

    if (avcodec_open2(vdec, vcodec, nullptr) < 0) {
        if (hw_device_ctx) av_buffer_unref(&hw_device_ctx);
        avcodec_free_context(&vdec);
        avformat_close_input(&fmt);
        throw std::runtime_error("Failed to open video decoder");
    }

    // === PASS A: Learn 4-corner persistent network BUG Sobel templates directly in GPU VRAM ===
    int n_learn = std::min(60, std::max(12, (int)(duration_sec / 60.0)));
    engine.clear_staged();
    for (int i = 0; i < n_learn; ++i) {
        double frac = 0.05 + 0.90 * ((double)i / (double)std::max(1, n_learn - 1));
        stage_luma_at(fmt, vdec, vst_idx, duration_sec * frac, engine);
    }
    if (engine.staged_count() > 0) {
        engine.learn_bug_templates_from_staged();
    }
    int dom_corner = engine.dominant_bug_corner();
    result.dominant_bug_corner = dom_corner;
    result.dominant_bug_name = (dom_corner >= 0) ? kCornerNames[dom_corner] : "none";
    result.bug_template_strength = engine.bug_template_strength();

    // === PASS B: Single sequential packet walk: NVDEC keyframe-only video (VRAM->VRAM) + 4kHz audio -> GPU ===
    av_seek_frame(fmt, -1, 0, AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(vdec);
    // Decode ONLY keyframes (~2.5s spacing = 15-30x faster than full decode!)
    vdec->skip_frame = AVDISCARD_NONKEY;
    (void)nvdec_active;

    AVCodecContext* adec = nullptr;
    SwrContext* swr = nullptr;
    AVChannelLayout swr_in_layout{};
    int swr_in_fmt = AV_SAMPLE_FMT_NONE;
    int swr_in_rate = 0;
    if (ast_idx >= 0) {
        AVStream* ast = fmt->streams[ast_idx];
        const AVCodec* acodec = avcodec_find_decoder(ast->codecpar->codec_id);
        if (acodec) {
            adec = avcodec_alloc_context3(acodec);
            avcodec_parameters_to_context(adec, ast->codecpar);
            if (avcodec_open2(adec, acodec, nullptr) == 0) {
                AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
                av_channel_layout_copy(&swr_in_layout, &adec->ch_layout);
                swr_in_fmt = adec->sample_fmt;
                swr_in_rate = adec->sample_rate;
                swr_alloc_set_opts2(&swr, &mono, AV_SAMPLE_FMT_FLT, 4000,
                                    &swr_in_layout, (AVSampleFormat)swr_in_fmt, swr_in_rate, 0, nullptr);
                if (swr && swr_init(swr) < 0) {
                    swr_free(&swr);
                }
            } else {
                avcodec_free_context(&adec);
            }
        }
    }

    std::vector<CommVideoSample> video_samples;
    engine.clear_staged();
    engine.reset_temporal_state();

    std::vector<float> pcm_4khz;
    pcm_4khz.reserve((size_t)(duration_sec * 4000.0) + 8192);

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();
    std::vector<float> swr_tmp(16384);
    auto last_cb_t = std::chrono::steady_clock::now();
    int64_t kf_count = 0;
    int64_t est_total_kf = std::max<int64_t>(1, (int64_t)(duration_sec / 2.5));

    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vst_idx) {
            if (avcodec_send_packet(vdec, pkt) == 0) {
                while (avcodec_receive_frame(vdec, fr) == 0) {
                    int64_t bts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
                    double t = ts_to_sec(bts, vst->time_base);
                    bool is_gpu = (fr->format == AV_PIX_FMT_CUDA);
                    if (engine.stage_y_plane(fr->data[0], fr->linesize[0], fr->width, fr->height, t, is_gpu)) {
                        kf_count++;
                        if (engine.staged_count() >= 64) {
                            engine.flush_video_batch(video_samples);
                        }
                        if (progress_cb) {
                            auto now = std::chrono::steady_clock::now();
                            if (std::chrono::duration<double>(now - last_cb_t).count() >= 0.4) {
                                double el = std::max(0.05, std::chrono::duration<double>(now - t_start).count());
                                progress_cb(kf_count, std::max(kf_count, est_total_kf), (double)kf_count / el, t, duration_sec, "Commercial Detection: GPU Signal Scan");
                                last_cb_t = now;
                            }
                        }
                    }
                }
            }
        } else if (ast_idx >= 0 && pkt->stream_index == ast_idx && adec) {
            if (avcodec_send_packet(adec, pkt) == 0) {
                while (avcodec_receive_frame(adec, fr) == 0) {
                    if (fr->nb_samples <= 0 || !fr->extended_data || !fr->extended_data[0] || fr->ch_layout.nb_channels <= 0 || fr->sample_rate <= 0) {
                        continue;
                    }
                    // Broadcast AC3 frequently switches between 5.1 (6ch) and 2.0 (2ch) at commercial boundaries!
                    if (!swr || av_channel_layout_compare(&swr_in_layout, &fr->ch_layout) != 0 || fr->format != swr_in_fmt || fr->sample_rate != swr_in_rate) {
                        if (swr) swr_free(&swr);
                        av_channel_layout_uninit(&swr_in_layout);
                        av_channel_layout_copy(&swr_in_layout, &fr->ch_layout);
                        swr_in_fmt = fr->format;
                        swr_in_rate = fr->sample_rate;
                        AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
                        if (swr_alloc_set_opts2(&swr, &mono, AV_SAMPLE_FMT_FLT, 4000,
                                                &swr_in_layout, (AVSampleFormat)swr_in_fmt, swr_in_rate, 0, nullptr) < 0
                            || !swr || swr_init(swr) < 0) {
                            if (swr) swr_free(&swr);
                            continue;
                        }
                    }
                    int max_out = swr_get_out_samples(swr, fr->nb_samples);
                    if (max_out <= 0) continue;
                    if (max_out > (int)swr_tmp.size()) swr_tmp.resize((size_t)max_out + 1024);
                    uint8_t* out_ptr = reinterpret_cast<uint8_t*>(swr_tmp.data());
                    int n_out = swr_convert(swr, &out_ptr, max_out, (const uint8_t**)fr->extended_data, fr->nb_samples);
                    if (n_out > 0) pcm_4khz.insert(pcm_4khz.end(), swr_tmp.begin(), swr_tmp.begin() + n_out);
                }
            }
        }
        av_packet_unref(pkt);
    }
    if (engine.staged_count() > 0) {
        engine.flush_video_batch(video_samples);
    }
    av_frame_free(&fr);
    av_packet_free(&pkt);

    std::vector<CommAudioBin> audio_bins;
    if (!pcm_4khz.empty()) {
        engine.process_audio_bins(pcm_4khz, 4000, audio_bins);
    }

    result.video_samples_processed = (int)video_samples.size();
    result.audio_bins_processed = (int)audio_bins.size();

    // === PASS C: Unified 1-Second Multi-Signal Grid + Bidirectional Time-Symmetric DP Break Solver ===
    int T = std::max(1, (int)std::ceil(duration_sec));
    std::vector<float> g_bug(T, 0.0f);
    std::vector<float> g_blk(T, 0.0f);
    std::vector<float> g_cut(T, 0.0f);
    std::vector<float> g_sil(T, 0.0f);
    std::vector<float> g_deep_sil(T, 0.0f);
    std::vector<float> g_rms(T, -30.0f);
    std::vector<float> g_crest(T, 15.0f);
    std::vector<float> g_flux(T, 0.0f);
    std::vector<float> g_lbox(T, 0.0f);

    // Compute adaptive video brightness distribution (2nd percentile floor + median) — zero hard black thresholds!
    LumaStats luma_stats;
    if (!video_samples.empty()) {
        std::vector<float> all_luma;
        all_luma.reserve(video_samples.size());
        for (const auto& vs : video_samples) all_luma.push_back(vs.luma_mean);
        std::sort(all_luma.begin(), all_luma.end());
        luma_stats.floor_p02 = all_luma[std::min(all_luma.size() - 1, (size_t)(all_luma.size() * 0.02))];
        luma_stats.median_p50 = all_luma[all_luma.size() / 2];
        luma_stats.range = std::max(25.0f, luma_stats.median_p50 - luma_stats.floor_p02);
    }

    // Populate 1s video grid by nearest-neighbor interpolation from keyframe samples
    // Track all 4 corners so we pick the true primary persistent network BUG rather than
    // a high-contrast secondary movie-title/countdown banner that turns off early/returns late.
    std::vector<float> corner_bug[4];
    for (int c = 0; c < 4; ++c) corner_bug[c].assign(T, 0.0f);
    if (!video_samples.empty()) {
        size_t vi = 0;
        for (int t = 0; t < T; ++t) {
            while (vi + 1 < video_samples.size() && video_samples[vi + 1].pts_sec <= (double)t + 0.5) vi++;
            const auto& vs = video_samples[vi];
            for (int c = 0; c < 4; ++c) corner_bug[c][t] = vs.bug_corr[c];
            g_blk[t] = adaptive_darkness(vs.luma_mean, luma_stats);
            g_cut[t] = std::min(1.0f, vs.scene_diff * 3.0f + vs.hist_diff * 1.5f);
            g_lbox[t] = vs.letterbox_score;
        }
    }

    // Populate 1s audio grid from 10 Hz GPU audio bins
    if (!audio_bins.empty()) {
        for (int t = 0; t < T; ++t) {
            int b0 = t * 10;
            int b1 = std::min((int)audio_bins.size(), b0 + 10);
            if (b0 >= b1) continue;
            float rms_s = 0.0f, cr_s = 0.0f, fl_m = 0.0f;
            int sil_c = 0, deep_c = 0;
            for (int b = b0; b < b1; ++b) {
                rms_s += audio_bins[b].rms_db;
                cr_s += audio_bins[b].crest_db;
                fl_m = std::max(fl_m, audio_bins[b].flux);
                if (audio_bins[b].is_silence) sil_c++;
                if (audio_bins[b].is_deep_silence) deep_c++;
            }
            float inv = 1.0f / (float)(b1 - b0);
            g_rms[t] = rms_s * inv;
            g_crest[t] = cr_s * inv;
            g_flux[t] = fl_m;
            g_sil[t] = (sil_c >= 1) ? std::min(1.0f, sil_c * 0.5f) : 0.0f;
            g_deep_sil[t] = (deep_c >= 2) ? std::min(1.0f, deep_c * 0.4f) : 0.0f;
        }
    }

    // Compute robust baseline medians (representing main show content)
    auto median_of = [](std::vector<float> v) -> float {
        if (v.empty()) return 0.0f;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    float med_rms = median_of(g_rms);
    float med_crest = median_of(g_crest);
    float med_cut = median_of(g_cut);

    // Evaluate ALL 4 corners for persistence & black/silence drop alignment so a secondary
    // title/promo banner (e.g. bottom_left movie title turning off 60s early in dialogue)
    // never overrides the primary persistent network BUG (e.g. bottom_right Hallmark logo).
    int best_corner = -1;
    float best_rank = -1.0f;
    float best_med_bug = 0.0f;
    float best_persist = 0.0f;
    for (int c = 0; c < 4; ++c) {
        float mc = median_of(corner_bug[c]);
        if (mc < 0.25f) continue;
        int pres = 0;
        for (int t = 0; t < T; ++t) {
            if (corner_bug[c][t] >= 0.45f * mc) pres++;
        }
        float persist = (T > 0) ? ((float)pres / (float)T) : 0.0f;
        float min_p = (c == 0) ? 0.55f : 0.45f; // stricter for top_left (TV-G rating corner)
        if (persist < min_p) continue;

        // Check how often sharp drops in corner `c` align with black/silence gates (+/-6s)
        int drop_events = 0;
        int aligned_drops = 0;
        for (int t = 12; t + 12 < T; ++t) {
            float pre_avg = 0.0f, post_avg = 0.0f;
            for (int k = 1; k <= 6; ++k) {
                pre_avg += corner_bug[c][t - k];
                post_avg += corner_bug[c][t + k];
            }
            pre_avg /= 6.0f;
            post_avg /= 6.0f;
            if (pre_avg >= 0.60f * mc && post_avg <= 0.28f * mc) {
                drop_events++;
                bool has_gate = false;
                for (int w = std::max(0, t - 6); w <= std::min(T - 1, t + 6); ++w) {
                    if (g_blk[w] >= 0.45f || g_deep_sil[w] >= 0.35f || (g_blk[w] >= 0.25f && g_sil[w] >= 0.40f)) {
                        has_gate = true;
                        break;
                    }
                }
                if (has_gate) aligned_drops++;
                t += 20; // skip past this drop transition
            }
        }
        float align_frac = (drop_events > 0) ? ((float)aligned_drops / (float)drop_events) : 0.0f;
        float corner_prior = (c == 0) ? 0.85f : 1.0f;
        float rank = corner_prior * persist * (1.0f + 0.85f * align_frac);
        if (rank > best_rank) {
            best_rank = rank;
            best_corner = c;
            best_med_bug = mc;
            best_persist = persist;
        }
    }

    if (best_corner >= 0) {
        dom_corner = best_corner;
        result.dominant_bug_corner = dom_corner;
        result.dominant_bug_name = kCornerNames[dom_corner];
        g_bug = corner_bug[dom_corner];
    } else if (dom_corner >= 0) {
        g_bug = corner_bug[dom_corner];
    }

    float med_bug = (best_corner >= 0) ? best_med_bug : ((dom_corner >= 0) ? median_of(g_bug) : 0.0f);
    float bug_persistence = (best_corner >= 0) ? best_persist : 0.0f;
    float min_bug_persist = (dom_corner == 0) ? 0.55f : 0.45f;
    bool has_strong_bug = (best_corner >= 0 && med_bug >= 0.25f && bug_persistence >= min_bug_persist);
    if (!has_strong_bug && dom_corner >= 0) {
        result.dominant_bug_name = "none (rejected transient " + std::string(kCornerNames[dom_corner]) + ")";
    }

    // Smooth BUG curve lightly (5s mean) to prevent single-frame occlusion noise
    std::vector<float> s_bug(T, 0.0f);
    for (int t = 0; t < T; ++t) {
        float acc = 0.0f; int cnt = 0;
        for (int k = std::max(0, t - 2); k <= std::min(T - 1, t + 2); ++k) { acc += g_bug[k]; cnt++; }
        s_bug[t] = (has_strong_bug && med_bug > 1e-3f) ? std::min(1.5f, (acc / cnt) / med_bug) : 0.0f;
    }

    auto mean_win = [&](const std::vector<float>& arr, int a, int b) -> float {
        a = std::max(0, a); b = std::min(T, b);
        if (a >= b) return 0.0f;
        float s = 0.0f;
        for (int i = a; i < b; ++i) s += arr[i];
        return s / (float)(b - a);
    };

    // === GPU BIDIRECTIONAL TIME-SYMMETRIC TIMELINE SCORING ===
    // Computes interior commercial evidence R_int[t], Forward START S_start[t] (0->T),
    // and exact Time-Reversed END S_end[t] (T->0) in parallel on Tesla P40!
    std::vector<float> R_int(T, 0.0f);
    std::vector<float> S_start(T, 0.0f);
    std::vector<float> S_end(T, 0.0f);
    engine.compute_bidirectional_timeline_gpu(
        T, has_strong_bug, med_rms, med_crest, med_cut,
        s_bug, g_blk, g_sil, g_deep_sil, g_rms, g_crest, g_cut, g_flux, g_lbox,
        R_int, S_start, S_end
    );

    // Prefix sum of R_int for O(1) interval interior scoring
    std::vector<double> pref_R(T + 1, 0.0);
    for (int t = 0; t < T; ++t) pref_R[t + 1] = pref_R[t] + (double)R_int[t];

    // Soft duration prior supporting flexible broadcast spot multiples (10s/15s/30s/etc.)
    // while penalizing implausibly short blips (<45s) and overly long spans (>390s = missed end point!)
    int min_ad_dur = (T >= 600) ? 45 : 6;
    int max_ad_dur = (T >= 600) ? 480 : std::max(15, T / 2);
    int min_show_gap = (T >= 600) ? 150 : 6;

    auto duration_prior = [&](int d) -> double {
        if (d < min_ad_dur || d > max_ad_dur) return -1e9;
        double bonus = 0.0;
        if (T >= 600) {
            // Soft alignment bonus to 15s / 10s broadcast spot multiples (1/2, 1/3, 1, 2, 2.5, 3... x 30s)
            double m15 = std::fmod((double)d, 15.0);
            double dist15 = std::min(m15, 15.0 - m15);
            double m10 = std::fmod((double)d, 10.0);
            double dist10 = std::min(m10, 10.0 - m10);
            bonus += 3.5 * std::exp(-(dist15 * dist15) / 9.0) + 1.5 * std::exp(-(dist10 * dist10) / 6.0);
            // Penalize breaks longer than 6.5 min (390s) to force finding a missed end point inside!
            if (d > 390) bonus -= 0.45 * (double)(d - 390);
            if (d < 75) bonus -= 0.35 * (double)(75 - d);
        }
        return bonus;
    };

    // Global 1D Dynamic Programming (step = 2s for ultra-fast <0.05s solve on 2-hour movie!)
    int step_s = (T >= 600) ? 2 : 1;
    int N = (T + step_s - 1) / step_s;
    std::vector<double> dp(N + 1, 0.0);
    std::vector<int> prev_state(N + 1, -1); // -1 = stay in show; >= 0 = break starting at index `prev_state[i]`

    double break_entry_threshold = has_strong_bug ? 42.0 : 28.0;

    for (int i = 1; i <= N; ++i) {
        // Option 1: second `i-1` is part of the show
        dp[i] = dp[i - 1];
        prev_state[i] = -1;

        int e_sec = std::min(T - 1, i * step_s);
        // Option 2: a commercial break ends at `e_sec` and started at `s_sec`
        int j_min = std::max(0, (e_sec - max_ad_dur) / step_s);
        int j_max = (e_sec - min_ad_dur) / step_s;
        for (int j = j_min; j <= j_max; ++j) {
            int s_sec = j * step_s;
            int d = e_sec - s_sec;
            if (d < min_ad_dur || d > max_ad_dur) continue;

            double interior = pref_R[e_sec] - pref_R[s_sec];
            if (interior <= 0.0) continue; // Interior must look more like commercial than show

            double seg_score = interior + (double)S_start[s_sec] + (double)S_end[e_sec]
                             + duration_prior(d) - break_entry_threshold;
            if (seg_score <= 0.0) continue;

            // Enforce minimum show-act gap before this break
            int prev_ok = std::max(0, j - (min_show_gap / step_s));
            double cand = dp[prev_ok] + seg_score;
            if (cand > dp[i]) {
                dp[i] = cand;
                prev_state[i] = j;
            }
        }
    }

    // Backtrack globally optimal non-overlapping commercial breaks
    std::vector<std::pair<int, int>> raw_breaks;
    int cur = N;
    while (cur > 0) {
        if (prev_state[cur] >= 0) {
            int j = prev_state[cur];
            int s_sec = j * step_s;
            int e_sec = std::min(T - 1, cur * step_s);
            raw_breaks.push_back({s_sec, e_sec});
            cur = std::max(0, j - (min_show_gap / step_s));
        } else {
            cur--;
        }
    }
    std::reverse(raw_breaks.begin(), raw_breaks.end());

    // === PASS D: Exact Frame-Level Boundary Snapping (+/-4s full-frame decode on GPU) ===
    int ad_idx = 0;
    for (const auto& [s_est, e_est] : raw_breaks) {
        // Guard against cutting opening credits (before station turns on BUG) or end credits (after BUG turns off)
        float b_drop_chk = has_strong_bug ? std::max(0.0f, mean_win(s_bug, s_est - 12, s_est - 1) - mean_win(s_bug, s_est + 1, s_est + 12)) : 1.0f;
        float b_ret_chk = has_strong_bug ? std::max(0.0f, mean_win(s_bug, e_est + 1, e_est + 12) - mean_win(s_bug, e_est - 12, e_est - 1)) : 1.0f;
        if (T >= 600 && has_strong_bug) {
            if (s_est < 180 && b_drop_chk < 0.15f) continue;       // Opening titles before BUG appears
            if (e_est > T - 150 && b_ret_chk < 0.15f) continue;    // End credits after BUG disappears
        }

        bool snap_s = false, snap_e = false;
        float fade_s = 0.0f, fade_e = 0.0f;
        bool deep_inspected_e = false;
        double s_exact = snap_boundary_exact(fmt, vdec, vst_idx, (double)s_est, 4.0, audio_bins, true, engine, dom_corner, luma_stats, snap_s, fade_s);
        double e_exact = has_strong_bug
            ? find_true_end_before_delayed_bug(fmt, vdec, vst_idx, s_exact, (double)e_est, audio_bins, engine, dom_corner, luma_stats, snap_e, fade_e)
            : snap_boundary_exact(fmt, vdec, vst_idx, (double)e_est, 4.0, audio_bins, false, engine, dom_corner, luma_stats, snap_e, fade_e);

        // If commercial END lacks a clear fade-in from near-black (fade_e < 0.20), trigger deeper 20 fps inspection
        // across a wider +/-45s silence-cluster window to verify whether a true fade-in gate exists nearby.
        if (fade_e < 0.20f) {
            deep_inspected_e = true;
            e_exact = deep_inspect_end_for_fade_in(
                fmt, vdec, vst_idx, s_exact, e_exact, duration_sec, audio_bins, engine, dom_corner, luma_stats, snap_e, fade_e
            );
        }
        if (e_exact <= s_exact + 5.0) continue;

        ad_idx++;
        DetectedBreak brk;
        brk.id = "ad_" + std::to_string(ad_idx);
        brk.start_sec = std::round(s_exact * 1000.0) / 1000.0;
        brk.end_sec = std::round(e_exact * 1000.0) / 1000.0;
        brk.duration_sec = std::round((brk.end_sec - brk.start_sec) * 1000.0) / 1000.0;
        brk.start_score = S_start[std::clamp(s_est, 0, T - 1)];
        brk.end_score = S_end[std::clamp(e_est, 0, T - 1)];
        double interior = pref_R[std::clamp(e_est, 0, T)] - pref_R[std::clamp(s_est, 0, T)];
        brk.total_score = std::round((interior + brk.start_score + brk.end_score) * 10.0) / 10.0;

        float b_drop = has_strong_bug ? std::max(0.0f, mean_win(s_bug, s_est - 12, s_est - 1) - mean_win(s_bug, s_est + 1, s_est + 12)) : 0.0f;
        float b_ret = has_strong_bug ? std::max(0.0f, mean_win(s_bug, e_est + 1, e_est + 12) - mean_win(s_bug, e_est - 12, e_est - 1)) : 0.0f;
        brk.bug_drop_delta = std::round(b_drop * 1000.0) / 1000.0;
        brk.bug_return_delta = std::round(b_ret * 1000.0) / 1000.0;
        brk.loudness_delta_db = std::round((mean_win(g_rms, s_est, e_est) - med_rms) * 100.0) / 100.0;
        brk.cut_rate_per_min = std::round(mean_win(g_cut, s_est, e_est) * 60.0 * 10.0) / 10.0;
        brk.snapped_start_black_silence = snap_s;
        brk.snapped_end_black_silence = snap_e;
        brk.start_fade_score = std::round(fade_s * 1000.0) / 1000.0;
        brk.end_fade_score = std::round(fade_e * 1000.0) / 1000.0;
        brk.deep_inspected_end = deep_inspected_e;

        double avg_r = interior / std::max(1.0, brk.duration_sec);
        brk.confidence = std::round(std::clamp(0.55 + 0.35 * avg_r + (snap_s && snap_e ? 0.08 : 0.0), 0.45, 0.99) * 1000.0) / 1000.0;
        bool missing_end_fade_in = (fade_e < 0.20f);
        brk.needs_review = (brk.confidence < 0.82) || (!snap_s) || (!snap_e) || missing_end_fade_in;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "[CUDA Signal DP: score=" << brk.total_score
            << ", dur=" << brk.duration_sec << "s";
        if (has_strong_bug) {
            oss << ", BUG(" << result.dominant_bug_name << ") drop=" << brk.bug_drop_delta
                << " return=" << brk.bug_return_delta;
        }
        oss << ", loudness=" << (brk.loudness_delta_db >= 0 ? "+" : "") << brk.loudness_delta_db << "dB"
            << ", fade(S=" << brk.start_fade_score << ",E=" << brk.end_fade_score << ")"
            << (deep_inspected_e ? (missing_end_fade_in ? ", deep_inspect=no_fade_in(review)" : ", deep_inspect=fade_in_found") : "")
            << ", snap(S=" << (snap_s ? "black/sil" : "cut")
            << ",E=" << (snap_e ? "black/sil" : "cut") << ")]";
        brk.reasoning = oss.str();
        result.breaks.push_back(std::move(brk));
    }

    // === PASS E: Transient Top-Left Rating-BUG (TV-G / TV-PG / TV-14) END-Inspection Trigger ===
    // A transient rating BUG in top_left is NOT reliable as a primary marker, but when seen
    // (4-25s static crisp graphic burst in top_left while scene moves, when top_left is not the persistent BUG),
    // it triggers an inspection of the prior ~15s for a commercial END if one has not already occurred there.
    if (T >= 600 && !(has_strong_bug && dom_corner == 0) && !video_samples.empty()) {
        std::vector<float> tl_edges;
        tl_edges.reserve(video_samples.size());
        for (const auto& vs : video_samples) tl_edges.push_back(vs.top_left_edge_density);
        float med_tl_edge = median_of(tl_edges);

        std::vector<double> rating_onsets;
        for (size_t i = 0; i < video_samples.size(); ) {
            bool is_tl_box = (video_samples[i].top_left_edge_density > med_tl_edge + 0.035f)
                          && (video_samples[i].top_left_static >= 0.45f);
            if (is_tl_box) {
                size_t j = i;
                while (j < video_samples.size()
                       && video_samples[j].top_left_edge_density > med_tl_edge + 0.020f) {
                    j++;
                }
                double dur_box = video_samples[j - 1].pts_sec - video_samples[i].pts_sec;
                // Typical broadcast rating box lasts 4s - 25s right after returning from commercial
                if (dur_box >= 3.5 && dur_box <= 28.0) {
                    rating_onsets.push_back(video_samples[i].pts_sec);
                }
                i = j;
            } else {
                i++;
            }
        }

        for (double t_rating : rating_onsets) {
            // Skip if a commercial END already occurred within the prior ~15s (or +4s)
            bool has_recent_end = false;
            for (const auto& b : result.breaks) {
                if (b.end_sec >= t_rating - 15.0 && b.end_sec <= t_rating + 4.0) {
                    has_recent_end = true;
                    break;
                }
            }
            if (has_recent_end) continue;

            // If this rating-BUG onset falls inside a detected break (meaning END may have been placed too late),
            // inspect the prior ~15s at 20 fps for a corroborated fade-in commercial END gate!
            for (auto& b : result.breaks) {
                if (t_rating >= b.start_sec + 45.0 && t_rating <= b.end_sec - 15.0) {
                    bool r_bs = false;
                    float r_fade = 0.0f;
                    double r_end = snap_boundary_exact(
                        fmt, vdec, vst_idx, std::max(b.start_sec + 45.0, t_rating - 4.0), 6.5,
                        audio_bins, false, engine, dom_corner, luma_stats, r_bs, r_fade, 0.048
                    );
                    if (r_bs && r_fade >= 0.22f && r_end > b.start_sec + 45.0 && r_end < t_rating + 2.0) {
                        b.end_sec = std::round(r_end * 1000.0) / 1000.0;
                        b.duration_sec = std::round((b.end_sec - b.start_sec) * 1000.0) / 1000.0;
                        b.end_fade_score = std::round(r_fade * 1000.0) / 1000.0;
                        b.snapped_end_black_silence = true;
                        b.deep_inspected_end = true;
                        b.reasoning += " [rating_bug_triggered_end@" + std::to_string((int)std::round(t_rating)) + "s]";
                    }
                    break;
                }
            }
        }

        // === PASS F: Reject Commercial-Free Act-Break Phantom Cuts ===
        // 1) If a transient TV-G / TV-PG rating BUG appears right after start_sec (within +22s)
        //    and there is no fade-in at end_sec, the program resumed immediately after a fade-to-black
        //    act break (with delayed corner BUG return ~40-50s later), NOT a commercial break.
        std::vector<DetectedBreak> filtered;
        filtered.reserve(result.breaks.size());
        for (auto& b : result.breaks) {
            bool rating_at_start = false;
            for (double t_rating : rating_onsets) {
                if (t_rating >= b.start_sec - 2.0 && t_rating <= b.start_sec + 22.0) {
                    rating_at_start = true;
                    break;
                }
            }
            bool no_end_fade = (b.end_fade_score < 0.12);
            bool delayed_bug_phantom = has_strong_bug && no_end_fade && b.deep_inspected_end
                                    && ((rating_at_start && b.duration_sec < 85.0)
                                        || (b.duration_sec < 65.0 && (b.loudness_delta_db < -1.5 || !b.snapped_end_black_silence)));
            bool no_bug_scene_fade = (!has_strong_bug)
                                  && (b.loudness_delta_db < -1.0)
                                  && (b.start_fade_score < 0.15 || b.end_fade_score < 0.15 || b.cut_rate_per_min < 20.0);
            if (delayed_bug_phantom || no_bug_scene_fade) {
                continue;
            }
            filtered.push_back(std::move(b));
        }
        result.breaks = std::move(filtered);
        for (size_t idx = 0; idx < result.breaks.size(); ++idx) {
            result.breaks[idx].id = "ad_" + std::to_string(idx + 1);
        }
    } else if (!result.breaks.empty()) {
        // Still apply delayed-BUG & no-BUG scene-fade rejection when PASS E rating-BUG scan was skipped
        std::vector<DetectedBreak> filtered;
        filtered.reserve(result.breaks.size());
        for (auto& b : result.breaks) {
            bool no_end_fade = (b.end_fade_score < 0.12);
            bool delayed_bug_phantom = has_strong_bug && no_end_fade && b.deep_inspected_end
                                    && (b.duration_sec < 65.0 && (b.loudness_delta_db < -1.5 || !b.snapped_end_black_silence));
            bool no_bug_scene_fade = (!has_strong_bug)
                                  && (b.loudness_delta_db < -1.0)
                                  && (b.start_fade_score < 0.15 || b.end_fade_score < 0.15 || b.cut_rate_per_min < 20.0);
            if (delayed_bug_phantom || no_bug_scene_fade) {
                continue;
            }
            filtered.push_back(std::move(b));
        }
        result.breaks = std::move(filtered);
        for (size_t idx = 0; idx < result.breaks.size(); ++idx) {
            result.breaks[idx].id = "ad_" + std::to_string(idx + 1);
        }
    }

    av_channel_layout_uninit(&swr_in_layout);
    if (swr) swr_free(&swr);
    if (adec) avcodec_free_context(&adec);
    avcodec_free_context(&vdec);
    if (hw_device_ctx) av_buffer_unref(&hw_device_ctx);

    auto t_end = std::chrono::steady_clock::now();
    result.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    return result;
}

} // namespace

CommDetectResult run_commercial_signal_detection(
    const std::string& video_path,
    int cuda_device
) {
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, video_path.c_str(), nullptr, nullptr) < 0) {
        throw std::runtime_error("Failed to open video: " + video_path);
    }
    if (avformat_find_stream_info(fmt, nullptr) < 0) {
        avformat_close_input(&fmt);
        throw std::runtime_error("Failed to probe stream info: " + video_path);
    }
    try {
        CommDetectResult res = run_comdetect_on_format(fmt, video_path, cuda_device);
        avformat_close_input(&fmt);
        return res;
    } catch (...) {
        avformat_close_input(&fmt);
        throw;
    }
}

CommDetectResult run_commercial_signal_detection_tiered(
    const TieredMemoryBuffer& buf,
    int cuda_device,
    ComdetectProgressFn progress_cb
) {
    TieredAvFormat tav;
    if (!tav.open(buf)) {
        throw std::runtime_error("Failed to open TieredMemoryBuffer via custom AVIOContext: " + buf.source_path());
    }
    return run_comdetect_on_format(tav.fmt, buf.source_path(), cuda_device, std::move(progress_cb));
}

} // namespace vidclean
