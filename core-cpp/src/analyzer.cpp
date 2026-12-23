#include "vidclean/types.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace vidclean {

namespace {

inline double ts_to_sec(int64_t ts, AVRational tb) {
    if (ts == AV_NOPTS_VALUE) return 0.0;
    return static_cast<double>(ts) * av_q2d(tb);
}

// Compute 64-bit difference hash (9x8 downsampled luma) for fast temporal version alignment
uint64_t compute_dhash(const uint8_t* y, int stride, int w, int h) {
    double grid[8][9];
    for (int gy = 0; gy < 8; ++gy) {
        int y0 = (gy * h) / 8;
        int y1 = std::max(y0 + 1, ((gy + 1) * h) / 8);
        for (int gx = 0; gx < 9; ++gx) {
            int x0 = (gx * w) / 9;
            int x1 = std::max(x0 + 1, ((gx + 1) * w) / 9);
            uint64_t sum = 0;
            uint64_t cnt = 0;
            // Subsample every 2nd pixel for speed
            for (int r = y0; r < y1; r += 2) {
                const uint8_t* row = y + r * stride;
                for (int c = x0; c < x1; c += 2) {
                    sum += row[c];
                    ++cnt;
                }
            }
            grid[gy][gx] = cnt > 0 ? static_cast<double>(sum) / cnt : 0.0;
        }
    }
    uint64_t hash = 0;
    int bit = 0;
    for (int gy = 0; gy < 8; ++gy) {
        for (int gx = 0; gx < 8; ++gx) {
            if (grid[gy][gx] > grid[gy][gx + 1]) {
                hash |= (1ULL << bit);
            }
            ++bit;
        }
    }
    return hash;
}

struct CornerAccum {
    // 32x32 edge persistence grid per corner (TL, TR, BL, BR)
    std::array<std::vector<float>, 4> edge_sum;
    int frames = 0;
    CornerAccum() {
        for (auto& v : edge_sum) v.assign(32 * 32, 0.0f);
    }
};

// CPU pixel-domain metric extractor (mirrored by CUDA sm_61 kernels when VIDCLEAN_HAS_CUDA=1)
void compute_frame_metrics_cpu(
    const uint8_t* y, int y_stride,
    const uint8_t* u, int u_stride,
    const uint8_t* v, int v_stride,
    int w, int h,
    FrameTelemetry& ft,
    CornerAccum& corners,
    std::vector<uint8_t>& prev_thumb,
    bool skip_heavy_loops = false
) {
    if (!skip_heavy_loops) {
    // 1. Luma stats, combing, 8x8 blocking, and lower-third banner edge energy
    double luma_sum = 0.0, luma_sq = 0.0;
    int64_t luma_cnt = 0;

    double comb_sum = 0.0;
    int64_t comb_cnt = 0;

    double edge_grad_sum = 0.0, in_grad_sum = 0.0;
    int64_t edge_grad_cnt = 0, in_grad_cnt = 0;

    double banner_edge_sum = 0.0;
    int64_t banner_cnt = 0;

    int banner_y0 = static_cast<int>(h * 0.80);
    int banner_y1 = static_cast<int>(h * 0.96);

    // Step 2 horizontally on high-res video to keep full-frame scan >60fps on CPU while preserving exact vertical row adjacency for combing!
    int x_step = (w >= 960) ? 2 : 1;

    for (int row = 2; row < h - 2; ++row) {
        const uint8_t* r_up = y + (row - 1) * y_stride;
        const uint8_t* r_c  = y + row * y_stride;
        const uint8_t* r_dn = y + (row + 1) * y_stride;

        bool is_block_y = ((row & 7) == 0);
        bool in_banner = (row >= banner_y0 && row < banner_y1);

        for (int x = 2; x < w - 2; x += x_step) {
            int yc = r_c[x];
            int yu = r_up[x];
            int yd = r_dn[x];
            int yl = r_c[x - 1];
            int yr = r_c[x + 1];

            luma_sum += yc;
            luma_sq  += static_cast<double>(yc) * yc;
            ++luma_cnt;

            // Baked-in combing: alternating vertical sawtooth where center differs in same sign from both upper & lower rows
            int d_up = yc - yu;
            int d_dn = yc - yd;
            int prod = d_up * d_dn;
            if (prod > 160) {
                float h_grad = static_cast<float>(std::abs(yr - yl) + 4);
                comb_sum += std::min(std::sqrt(static_cast<float>(prod)) / h_grad, 4.0f);
            }
            ++comb_cnt;

            // 8x8 block-boundary vs interior gradient ratio
            int dx = std::abs(yc - yl);
            int dy = std::abs(yc - yu);
            if (((x & 7) == 0) || is_block_y) {
                edge_grad_sum += (dx + dy);
                edge_grad_cnt += 2;
            } else {
                in_grad_sum += (dx + dy);
                in_grad_cnt += 2;
            }

            if (in_banner) {
                banner_edge_sum += std::abs(yr - yl) + std::abs(yd - yu);
                ++banner_cnt;
            }
        }
    }

    double mean = (luma_cnt > 0) ? (luma_sum / luma_cnt) : 0.0;
    double var  = (luma_cnt > 0) ? std::max(0.0, (luma_sq / luma_cnt) - mean * mean) : 0.0;
    ft.luma_mean = static_cast<float>(mean);
    ft.luma_std  = static_cast<float>(std::sqrt(var));
    // Digital TV / MP4 limited-range studio black sits at Y=16 (not Y=0)
    ft.black_score = (mean <= 28.0 && ft.luma_std < 12.0)
        ? static_cast<float>(std::clamp((28.0 - mean) / 10.0, 0.0, 1.0))
        : 0.0f;

    ft.comb_score = comb_cnt > 0 ? static_cast<float>(comb_sum / comb_cnt) : 0.0f;

    double edge_mean = edge_grad_cnt > 0 ? (edge_grad_sum / edge_grad_cnt) : 0.0;
    double in_mean   = in_grad_cnt > 0   ? (in_grad_sum / in_grad_cnt)     : 1.0;
    ft.block_score = static_cast<float>(std::max(0.0, (edge_mean / (in_mean + 0.6)) - 1.0));
    ft.banner_energy = banner_cnt > 0 ? static_cast<float>(banner_edge_sum / banner_cnt) : 0.0f;

    // 2. Chroma baked-in MPEG-2 dropout burst detector (neon green/magenta macroblock corruption)
    int cw = w / 2;
    int ch = h / 2;
    int64_t neon_cnt = 0;
    int64_t chroma_block_jump = 0;
    int64_t c_tot = 0;
    for (int cy = 1; cy < ch - 1; ++cy) {
        const uint8_t* ru = u + cy * u_stride;
        const uint8_t* rv = v + cy * v_stride;
        bool by = ((cy & 7) == 0);
        for (int cx = 1; cx < cw - 1; ++cx) {
            int uc = static_cast<int>(ru[cx]) - 128;
            int vc = static_cast<int>(rv[cx]) - 128;
            // Classic MPEG-2 dropout signature: neon green (U low, V low) or neon magenta (U high, V high)
            if ((uc < -42 && vc < -42) || (uc > 42 && vc > 42)) {
                ++neon_cnt;
            }
            if (((cx & 7) == 0) || by) {
                int du = std::abs(uc - (static_cast<int>(ru[cx - 1]) - 128));
                int dv = std::abs(vc - (static_cast<int>(rv[cx - 1]) - 128));
                if (du + dv > 35) ++chroma_block_jump;
            }
            ++c_tot;
        }
    }
    double denom = std::max<int64_t>(1, c_tot);
    double neon_ratio = neon_cnt / denom;
    double jump_ratio = chroma_block_jump / denom;
    // Require BOTH neon MPEG-2 corruption pixels AND localized block-edge chroma discontinuities
    ft.chroma_anomaly = (neon_ratio > 0.015 && jump_ratio > 0.002)
        ? static_cast<float>(neon_ratio * 8.0 + jump_ratio * 25.0)
        : 0.0f;
    } // end if (!skip_heavy_loops)

    // 3. Static corner BUG persistence accumulation (4 corners: 16% x 14% zones downsampled to 32x32)
    int zone_w = std::max(32, static_cast<int>(w * 0.16));
    int zone_h = std::max(32, static_cast<int>(h * 0.14));
    std::array<std::pair<int, int>, 4> origins = {{
        {4, 4},                               // TL
        {w - zone_w - 4, 4},                  // TR
        {4, h - zone_h - 4},                  // BL
        {w - zone_w - 4, h - zone_h - 4}      // BR
    }};
    for (int ci = 0; ci < 4; ++ci) {
        int ox = std::max(1, origins[ci].first);
        int oy = std::max(1, origins[ci].second);
        double corner_e = 0.0;
        for (int gy = 0; gy < 32; ++gy) {
            int py = std::min(h - 2, oy + (gy * zone_h) / 32);
            const uint8_t* r_c  = y + py * y_stride;
            const uint8_t* r_dn = y + (py + 1) * y_stride;
            for (int gx = 0; gx < 32; ++gx) {
                int px = std::min(w - 2, ox + (gx * zone_w) / 32);
                int g = std::abs(static_cast<int>(r_c[px + 1]) - r_c[px]) +
                        std::abs(static_cast<int>(r_dn[px]) - r_c[px]);
                float strong = (g > 28) ? 1.0f : 0.0f;
                corners.edge_sum[ci][gy * 32 + gx] += strong;
                corner_e += g;
            }
        }
        ft.corner_edge[ci] = static_cast<float>(corner_e / 1024.0);
    }
    corners.frames++;

    // 4. Scene diff via 64x36 thumbnail MAD
    constexpr int TW = 64, TH = 36;
    std::vector<uint8_t> cur_thumb(TW * TH);
    for (int ty = 0; ty < TH; ++ty) {
        int py = (ty * h) / TH;
        const uint8_t* row = y + py * y_stride;
        for (int tx = 0; tx < TW; ++tx) {
            int px = (tx * w) / TW;
            cur_thumb[ty * TW + tx] = row[px];
        }
    }
    if (prev_thumb.size() == cur_thumb.size()) {
        double mad = 0.0;
        for (size_t i = 0; i < cur_thumb.size(); ++i) {
            mad += std::abs(static_cast<int>(cur_thumb[i]) - prev_thumb[i]);
        }
        ft.scene_diff = static_cast<float>(mad / (cur_thumb.size() * 255.0));
    } else {
        ft.scene_diff = 0.0f;
    }
    prev_thumb = std::move(cur_thumb);

    // 5. 64-bit perceptual dHash
    ft.dhash = compute_dhash(y, y_stride, w, h);
}

std::string field_order_str(AVFieldOrder fo) {
    switch (fo) {
        case AV_FIELD_PROGRESSIVE: return "progressive";
        case AV_FIELD_TT: return "interlaced_tff";
        case AV_FIELD_BB: return "interlaced_bff";
        case AV_FIELD_TB: return "interlaced_tb";
        case AV_FIELD_BT: return "interlaced_bt";
        default: return "unknown";
    }
}

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t idx = static_cast<size_t>(std::clamp(p, 0.0, 1.0) * (vals.size() - 1));
    return vals[idx];
}

} // namespace

AnalysisResult analyze_video(const std::string& path, double sample_fps) {
    AnalysisResult res;
    res.stream.path = path;
#ifdef VIDCLEAN_HAS_CUDA
    res.compute_backend = "cuda_sm61";
#else
    res.compute_backend = "cpu_cpp20";
#endif

    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.c_str(), nullptr, nullptr) < 0) {
        throw std::runtime_error("Failed to open input video: " + path);
    }
    if (avformat_find_stream_info(fmt, nullptr) < 0) {
        avformat_close_input(&fmt);
        throw std::runtime_error("Failed to probe stream info: " + path);
    }

    int v_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int a_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (v_idx < 0) {
        avformat_close_input(&fmt);
        throw std::runtime_error("No video stream found in: " + path);
    }

    AVStream* vst = fmt->streams[v_idx];
    AVCodecParameters* vpar = vst->codecpar;
    res.stream.container_format = fmt->iformat ? fmt->iformat->name : "unknown";
    const AVCodec* sw_vdec = avcodec_find_decoder(vpar->codec_id);
    if (!sw_vdec) {
        avformat_close_input(&fmt);
        throw std::runtime_error("Unsupported video codec in: " + path);
    }
    res.stream.video_codec = sw_vdec->name ? sw_vdec->name : "unknown";
    const char* prof = avcodec_profile_name(vpar->codec_id, vpar->profile);
    res.stream.video_profile = prof ? prof : "unknown";
    res.stream.width = vpar->width;
    res.stream.height = vpar->height;

    AVRational fr = av_guess_frame_rate(fmt, vst, nullptr);
    if (fr.num <= 0 || fr.den <= 0) fr = {30000, 1001};
    res.stream.fps_num = fr.num;
    res.stream.fps_den = fr.den;
    res.stream.fps = av_q2d(fr);
    res.stream.time_base_num = vst->time_base.num;
    res.stream.time_base_den = vst->time_base.den;
    res.stream.video_bitrate = vpar->bit_rate > 0 ? vpar->bit_rate : fmt->bit_rate;
    res.stream.field_order = field_order_str(vpar->field_order);
    const char* pfmt = av_get_pix_fmt_name(static_cast<AVPixelFormat>(vpar->format));
    res.stream.pix_fmt = pfmt ? pfmt : "yuv420p";
    if (fmt->duration > 0) {
        res.stream.duration_sec = static_cast<double>(fmt->duration) / AV_TIME_BASE;
    }
    if (vst->start_time != AV_NOPTS_VALUE && vst->start_time != 0) {
        res.stream.has_edit_list_offset = true;
    }

    // Use NVIDIA NVDEC hardware decoder (*_cuvid) automatically for full-length recordings (>180s)
    // or when VIDCLEAN_ENABLE_NVDEC=1 (steady-state >430-500 fps on Tesla P40 with near-zero CPU).
    // Short clips (<180s) use multithreaded CPU decode to avoid ~1.5s NVDEC init overhead.
    AVCodecContext* vctx = nullptr;
#ifdef VIDCLEAN_HAS_CUDA
    const char* cuvid_name = nullptr;
    switch (vpar->codec_id) {
        case AV_CODEC_ID_H264:       cuvid_name = "h264_cuvid";  break;
        case AV_CODEC_ID_HEVC:       cuvid_name = "hevc_cuvid";  break;
        case AV_CODEC_ID_MPEG2VIDEO: cuvid_name = "mpeg2_cuvid"; break;
        case AV_CODEC_ID_MPEG4:      cuvid_name = "mpeg4_cuvid"; break;
        case AV_CODEC_ID_VC1:        cuvid_name = "vc1_cuvid";   break;
        case AV_CODEC_ID_VP9:        cuvid_name = "vp9_cuvid";   break;
        default: break;
    }
    const char* disable_nvdec = std::getenv("VIDCLEAN_DISABLE_NVDEC");
    const char* enable_nvdec = std::getenv("VIDCLEAN_ENABLE_NVDEC");
    bool want_nvdec = (enable_nvdec && enable_nvdec[0] == '1') ||
                      (res.stream.duration_sec > 180.0 && !(disable_nvdec && disable_nvdec[0] == '1'));
    if (cuvid_name && want_nvdec) {
        const AVCodec* hw_vdec = avcodec_find_decoder_by_name(cuvid_name);
        if (hw_vdec) {
            AVCodecContext* hw_ctx = avcodec_alloc_context3(hw_vdec);
            avcodec_parameters_to_context(hw_ctx, vpar);
            hw_ctx->pkt_timebase = vst->time_base;
            AVDictionary* opts = nullptr;
            const char* dev_env = std::getenv("VIDCLEAN_CUDA_DEVICE");
            av_dict_set(&opts, "gpu", dev_env ? dev_env : "0", 0);
            if (avcodec_open2(hw_ctx, hw_vdec, &opts) == 0) {
                vctx = hw_ctx;
                res.compute_backend = "cuda_sm61_nvdec";
            } else {
                avcodec_free_context(&hw_ctx);
            }
            av_dict_free(&opts);
        }
    }
#endif
    if (!vctx) {
        vctx = avcodec_alloc_context3(sw_vdec);
        avcodec_parameters_to_context(vctx, vpar);
        vctx->thread_count = 0;
        // When sampling <= 6 fps, skip non-reference B-frames (2.5-3x faster H.264/MPEG-2 decode
        // while keeping every I+P frame for exact 4.0 fps commercial/defect/combing coverage).
        if (sample_fps > 0.0 && sample_fps <= 6.0) {
            vctx->skip_frame = AVDISCARD_NONREF;
        }
        if (avcodec_open2(vctx, sw_vdec, nullptr) < 0) {
            avcodec_free_context(&vctx);
            avformat_close_input(&fmt);
            throw std::runtime_error("Failed to open video decoder");
        }
    }

    // Optional audio decoder for per-frame RMS dBFS
    AVCodecContext* actx = nullptr;
    SwrContext* swr = nullptr;
    if (a_idx >= 0) {
        AVStream* ast = fmt->streams[a_idx];
        AVCodecParameters* apar = ast->codecpar;
        const AVCodec* adec = avcodec_find_decoder(apar->codec_id);
        if (adec) {
            res.stream.audio_codec = adec->name ? adec->name : "unknown";
            res.stream.audio_channels = apar->ch_layout.nb_channels;
            res.stream.audio_sample_rate = apar->sample_rate;
            res.stream.audio_bitrate = apar->bit_rate;
            res.stream.audio_frame_size = apar->frame_size > 0 ? apar->frame_size : 1024;
            actx = avcodec_alloc_context3(adec);
            avcodec_parameters_to_context(actx, apar);
            if (avcodec_open2(actx, adec, nullptr) == 0) {
                AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
                swr_alloc_set_opts2(&swr, &mono, AV_SAMPLE_FMT_FLT, 4000,
                                    &actx->ch_layout, actx->sample_fmt, actx->sample_rate, 0, nullptr);
                swr_init(swr);
            } else {
                avcodec_free_context(&actx);
            }
        }
    }

    // Audio energy binned at 50ms resolution for fast alignment to video frames
    constexpr double BIN_SEC = 0.05;
    size_t est_audio_bins = (res.stream.duration_sec > 0.0)
        ? static_cast<size_t>(res.stream.duration_sec / BIN_SEC) + 64
        : 2048;
    std::vector<double> audio_sq_bins;
    std::vector<int64_t> audio_cnt_bins;
    audio_sq_bins.reserve(est_audio_bins);
    audio_cnt_bins.reserve(est_audio_bins);

    SwsContext* sws = nullptr;
    AVFrame* frame = av_frame_alloc();
    AVFrame* yuv_frame = av_frame_alloc();
    AVFrame* aframe = av_frame_alloc();
    AVPacket* pkt = av_packet_alloc();

    CornerAccum corners;
    std::vector<uint8_t> prev_thumb;
    int64_t decoded_frames = 0;
    int64_t keyframe_count = 0;
    double last_kf_pts = -1.0;
    std::vector<double> gop_durations;
    double next_sample_pts = -1.0;
    double sample_step = (sample_fps > 0.0) ? (1.0 / sample_fps) : 0.0;
    int64_t est_total_frames = (res.stream.duration_sec > 0.0 && res.stream.fps > 0.0)
        ? static_cast<int64_t>(std::llround(res.stream.duration_sec * res.stream.fps))
        : 0;
    auto scan_start_tp = std::chrono::steady_clock::now();
    auto last_prog_tp = scan_start_tp;
#ifdef VIDCLEAN_HAS_CUDA
    CudaBatchPipeline cuda_pipe(64);
#endif

    double last_pts_sec = 0.0;
    auto emit_scan_progress = [&](bool force) {
        auto now = std::chrono::steady_clock::now();
        double since_last = std::chrono::duration<double>(now - last_prog_tp).count();
        if (!force && since_last < 0.4) return;
        last_prog_tp = now;
        double elapsed = std::max(0.001, std::chrono::duration<double>(now - scan_start_tp).count());
        // Use media timestamp progress (accurate even when AVDISCARD_NONREF skips B-frames)
        double frac = (res.stream.duration_sec > 0.1)
            ? std::clamp(last_pts_sec / res.stream.duration_sec, 0.0, 1.0)
            : 0.0;
        int64_t eff_frames = (est_total_frames > 0 && frac > 0.0)
            ? static_cast<int64_t>(std::llround(frac * static_cast<double>(est_total_frames)))
            : decoded_frames;
        double cur_fps = static_cast<double>(eff_frames) / elapsed;
        double pct = frac * 100.0;
        double eta = (frac > 0.002 && frac < 1.0)
            ? (elapsed * (1.0 - frac) / frac)
            : 0.0;
        std::fprintf(
            stderr,
            "VIDCLEAN_PROGRESS frames=%lld total_frames=%lld sampled=%zu fps=%.2f pct=%.1f eta_sec=%.1f\n",
            static_cast<long long>(eff_frames),
            static_cast<long long>(est_total_frames),
            res.timeline.size(),
            cur_fps,
            pct,
            eta
        );
        std::fflush(stderr);
    };

    auto process_video_frame = [&](AVFrame* f) {
        double pts_sec = ts_to_sec(f->best_effort_timestamp, vst->time_base);
        if (pts_sec > last_pts_sec) last_pts_sec = pts_sec;
        int64_t fidx = decoded_frames++;
        emit_scan_progress(false);
        if (sample_step > 0.0 && next_sample_pts >= 0.0 && pts_sec < next_sample_pts) {
            return;
        }
        if (sample_step > 0.0) next_sample_pts = pts_sec + sample_step;

        AVFrame* src = f;
        bool is_nv12 = (f->format == AV_PIX_FMT_NV12);
#ifdef VIDCLEAN_HAS_CUDA
        bool can_direct = (f->format == AV_PIX_FMT_YUV420P || is_nv12);
#else
        bool can_direct = (f->format == AV_PIX_FMT_YUV420P);
#endif
        if (!can_direct) {
            if (!sws) {
                sws = sws_getContext(f->width, f->height, static_cast<AVPixelFormat>(f->format),
                                     f->width, f->height, AV_PIX_FMT_YUV420P,
                                     SWS_BILINEAR, nullptr, nullptr, nullptr);
                yuv_frame->format = AV_PIX_FMT_YUV420P;
                yuv_frame->width = f->width;
                yuv_frame->height = f->height;
                av_frame_get_buffer(yuv_frame, 32);
            }
            sws_scale(sws, f->data, f->linesize, 0, f->height, yuv_frame->data, yuv_frame->linesize);
            src = yuv_frame;
            is_nv12 = false;
        }

        FrameTelemetry ft;
        ft.frame_idx = fidx;
        ft.pts_sec = pts_sec;
        ft.is_keyframe = (f->flags & AV_FRAME_FLAG_KEY) != 0;
        ft.pict_type = av_get_picture_type_char(f->pict_type);

        size_t tidx = res.timeline.size();
        res.timeline.push_back(ft);

        bool cuda_queued = false;
#ifdef VIDCLEAN_HAS_CUDA
        cuda_queued = cuda_pipe.enqueue(
            tidx,
            src->data[0], src->linesize[0],
            src->data[1], src->linesize[1],
            is_nv12 ? nullptr : src->data[2], is_nv12 ? 0 : src->linesize[2],
            src->width, src->height, is_nv12,
            res.timeline
        );
#endif
        compute_frame_metrics_cpu(
            src->data[0], src->linesize[0],
            src->data[1], src->linesize[1],
            is_nv12 ? nullptr : src->data[2], is_nv12 ? 0 : src->linesize[2],
            src->width, src->height,
            res.timeline[tidx], corners, prev_thumb,
            cuda_queued
        );
    };

    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == v_idx) {
            if (pkt->flags & AV_PKT_FLAG_KEY) {
                double kf_pts = ts_to_sec(pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts, vst->time_base);
                res.keyframe_pts.push_back(kf_pts);
                if (last_kf_pts >= 0.0 && kf_pts > last_kf_pts) {
                    gop_durations.push_back(kf_pts - last_kf_pts);
                }
                last_kf_pts = kf_pts;
                ++keyframe_count;
            }
            int ret = avcodec_send_packet(vctx, pkt);
            if (ret < 0) {
                res.stream.bitstream_decode_errors++;
            } else {
                while (avcodec_receive_frame(vctx, frame) == 0) {
                    process_video_frame(frame);
                    av_frame_unref(frame);
                }
            }
        } else if (pkt->stream_index == a_idx && actx && swr) {
            if (avcodec_send_packet(actx, pkt) == 0) {
                while (avcodec_receive_frame(actx, aframe) == 0) {
                    double apts = ts_to_sec(aframe->best_effort_timestamp, fmt->streams[a_idx]->time_base);
                    int out_samples = static_cast<int>(av_rescale_rnd(
                        swr_get_delay(swr, actx->sample_rate) + aframe->nb_samples,
                        4000, actx->sample_rate, AV_ROUND_UP));
                    std::vector<float> mono_buf(out_samples);
                    uint8_t* out_ptrs[1] = { reinterpret_cast<uint8_t*>(mono_buf.data()) };
                    int got = swr_convert(swr, out_ptrs, out_samples,
                                          const_cast<const uint8_t**>(aframe->extended_data), aframe->nb_samples);
                    if (got > 0) {
                        for (int i = 0; i < got; ++i) {
                            double t = apts + static_cast<double>(i) / 4000.0;
                            if (t < 0.0) continue;
                            size_t bin = static_cast<size_t>(t / BIN_SEC);
                            if (bin >= audio_sq_bins.size()) {
                                audio_sq_bins.resize(bin + 1, 0.0);
                                audio_cnt_bins.resize(bin + 1, 0);
                            }
                            audio_sq_bins[bin] += static_cast<double>(mono_buf[i]) * mono_buf[i];
                            audio_cnt_bins[bin] += 1;
                        }
                    }
                    av_frame_unref(aframe);
                }
            }
        }
        av_packet_unref(pkt);
    }

    // Flush video decoder
    avcodec_send_packet(vctx, nullptr);
    while (avcodec_receive_frame(vctx, frame) == 0) {
        process_video_frame(frame);
        av_frame_unref(frame);
    }
#ifdef VIDCLEAN_HAS_CUDA
    cuda_pipe.flush(res.timeline);
#endif
    emit_scan_progress(true);

    res.stream.total_video_frames = decoded_frames;
    res.stream.total_keyframes = keyframe_count;
    if (!gop_durations.empty()) {
        res.stream.avg_gop_sec = std::accumulate(gop_durations.begin(), gop_durations.end(), 0.0) / gop_durations.size();
        res.stream.max_gop_sec = *std::max_element(gop_durations.begin(), gop_durations.end());
    }
    if (res.stream.duration_sec <= 0.0 && !res.timeline.empty()) {
        res.stream.duration_sec = res.timeline.back().pts_sec;
    }

    // Attach audio RMS dBFS to each video timeline frame
    for (auto& ft : res.timeline) {
        size_t bin = static_cast<size_t>(std::max(0.0, ft.pts_sec) / BIN_SEC);
        if (bin < audio_sq_bins.size() && audio_cnt_bins[bin] > 0) {
            double rms = std::sqrt(audio_sq_bins[bin] / audio_cnt_bins[bin]);
            ft.audio_rms_db = static_cast<float>(20.0 * std::log10(std::max(rms, 1e-5)));
        }
    }

    // === Post-pass Analytics: Defects, Deinterlace Diagnosis, Static BUGs & Banners ===
    std::vector<double> comb_vals, block_vals, banner_vals, chroma_vals;
    comb_vals.reserve(res.timeline.size());
    block_vals.reserve(res.timeline.size());
    banner_vals.reserve(res.timeline.size());
    chroma_vals.reserve(res.timeline.size());

    int dup_frames = 0;
    std::vector<int> dup_indices;
    for (size_t i = 0; i < res.timeline.size(); ++i) {
        const auto& ft = res.timeline[i];
        if (ft.black_score < 0.7f) {
            comb_vals.push_back(ft.comb_score);
            block_vals.push_back(ft.block_score);
            banner_vals.push_back(ft.banner_energy);
            chroma_vals.push_back(ft.chroma_anomaly);
        }
        if (i > 0 && ft.black_score < 0.7f && ft.scene_diff < 0.0025f) {
            dup_frames++;
            dup_indices.push_back(static_cast<int>(i));
        }
    }

    double comb_mean = comb_vals.empty() ? 0.0 : std::accumulate(comb_vals.begin(), comb_vals.end(), 0.0) / comb_vals.size();
    double comb_p95  = percentile(comb_vals, 0.95);
    double block_mean = block_vals.empty() ? 0.0 : std::accumulate(block_vals.begin(), block_vals.end(), 0.0) / block_vals.size();
    double block_p95  = percentile(block_vals, 0.95);
    double banner_med = percentile(banner_vals, 0.50);
    double chroma_med = percentile(chroma_vals, 0.50);

    // Check periodic 1-in-5 duplicate pattern (3:2 telecine judder in 29.97p)
    int stride5_hits = 0;
    for (size_t i = 1; i < dup_indices.size(); ++i) {
        int diff = dup_indices[i] - dup_indices[i - 1];
        if (diff == 5 || diff == 4 || diff == 6) stride5_hits++;
    }
    double dup_ratio = res.timeline.empty() ? 0.0 : static_cast<double>(dup_frames) / res.timeline.size();
    bool periodic_3_2 = (dup_indices.size() >= 10 && stride5_hits > static_cast<int>(dup_indices.size() * 0.55) && dup_ratio > 0.12 && dup_ratio < 0.28);

    // Classify baked-in deinterlace damage profile
    res.deinterlace.mean_comb_score = comb_mean;
    res.deinterlace.p95_comb_score = comb_p95;
    res.deinterlace.duplicate_frame_ratio = dup_ratio;
    res.deinterlace.periodic_3_2_cadence = periodic_3_2;
    res.deinterlace.mean_block_score = block_mean;
    res.deinterlace.p95_block_score = block_p95;

    if (comb_p95 > 0.085 || comb_mean > 0.032) {
        res.deinterlace.classification = "still_interlaced_combed";
        res.deinterlace.recommended_preset = "decomb_qtgmc_or_ivtc";
        res.deinterlace.explanation = "High alternating vertical sawtooth combing energy detected in progressive frames (baked-in or unflagged interlacing).";
    } else if (periodic_3_2) {
        res.deinterlace.classification = "telecine_cadence_judder";
        res.deinterlace.recommended_preset = "ivtc_decimate_23976";
        res.deinterlace.explanation = "Periodic 1-in-5 duplicate frame cadence detected (23.976p telecined film encoded at 29.97p). Decimate back to 23.976p before restoration.";
    } else if (block_p95 > 0.30 || block_mean > 0.14) {
        res.deinterlace.classification = "crude_deinterlace_aliasing";
        res.deinterlace.recommended_preset = "temporal_deblock_antialias";
        res.deinterlace.explanation = "Elevated 8x8/16x16 macroblock boundary discontinuity and aliasing typical of double-compressed 1080i MPEG-2 -> MP4 transcodes.";
    } else {
        res.deinterlace.classification = "clean_progressive";
        res.deinterlace.recommended_preset = "light_archival_denoise";
        res.deinterlace.explanation = "Low combing and clean progressive cadence detected.";
    }

    // Detect contiguous defect events
    auto add_events = [&](const std::string& type, const std::string& region,
                          double min_dur, auto predicate, auto sev_fn, const std::string& detail) {
        bool active = false;
        double s_t = 0.0, e_t = 0.0, max_s = 0.0;
        for (size_t i = 0; i < res.timeline.size(); ++i) {
            const auto& ft = res.timeline[i];
            if (predicate(i, ft)) {
                if (!active) { active = true; s_t = ft.pts_sec; max_s = 0.0; }
                e_t = ft.pts_sec;
                max_s = std::max(max_s, static_cast<double>(sev_fn(ft)));
            } else if (active) {
                if ((e_t - s_t) >= min_dur) {
                    res.defects.push_back({type, s_t, e_t + (1.0 / res.stream.fps), std::clamp(max_s, 0.1, 1.0), region, detail});
                }
                active = false;
            }
        }
        if (active && (e_t - s_t) >= min_dur) {
            res.defects.push_back({type, s_t, e_t + (1.0 / res.stream.fps), std::clamp(max_s, 0.1, 1.0), region, detail});
        }
    };

    // 1) Baked-in MPEG-2 dropouts (chroma explosion + block spike)
    double chroma_thresh = std::max(0.28, chroma_med * 3.5 + 0.18);
    add_events(
        "baked_dropout", "full", 0.02,
        [&](size_t, const FrameTelemetry& ft) {
            return ft.black_score < 0.7f && ft.chroma_anomaly > chroma_thresh;
        },
        [&](const FrameTelemetry& ft) { return std::min(1.0f, ft.chroma_anomaly / 1.2f); },
        "Baked-in MPEG-2 macroblock / neon chroma corruption burst detected in pixel domain"
    );

    // 2) Combing bursts
    add_events(
        "combing_burst", "full", 0.35,
        [&](size_t, const FrameTelemetry& ft) {
            return ft.black_score < 0.7f && ft.comb_score > 0.075f;
        },
        [&](const FrameTelemetry& ft) { return std::min(1.0f, ft.comb_score * 4.0f); },
        "Sustained horizontal sawtooth combing artifact detected"
    );

    // 3) Freeze frame glitches (> 0.6s identical non-black frames)
    add_events(
        "freeze_frame", "full", 0.60,
        [&](size_t i, const FrameTelemetry& ft) {
            return i > 0 && ft.black_score < 0.7f && ft.scene_diff < 0.0012f;
        },
        [&](const FrameTelemetry&) { return 0.75f; },
        "Frozen / stuck video frame sequence"
    );

    // 4) Transient lower-third promo banners / crawls (sustained > 1.8s spike above rolling baseline)
    double banner_thresh = banner_med + std::max(6.5, banner_med * 0.48);
    add_events(
        "transient_banner", "lower_third", 1.80,
        [&](size_t, const FrameTelemetry& ft) {
            return ft.black_score < 0.7f && ft.banner_energy > banner_thresh;
        },
        [&](const FrameTelemetry& ft) {
            return std::min(1.0, (ft.banner_energy - banner_med) / std::max(10.0, banner_med));
        },
        "Sustained lower-third promo banner / animated overlay surge detected"
    );

    // 5) Static Corner Network BUGs via temporal edge persistence across non-black frames
    const std::array<std::string, 4> corner_names = {"top_left", "top_right", "bottom_left", "bottom_right"};
    int denom_frames = std::max(1, corners.frames);
    for (int ci = 0; ci < 4; ++ci) {
        int persistent_cells = 0;
        double max_persist = 0.0;
        for (float s : corners.edge_sum[ci]) {
            double p = static_cast<double>(s) / denom_frames;
            if (p > 0.42) persistent_cells++;
            if (p > max_persist) max_persist = p;
        }
        StaticBugInfo sbi;
        sbi.corner = corner_names[ci];
        sbi.persistence_ratio = max_persist;
        sbi.edge_strength = static_cast<double>(persistent_cells) / 1024.0;
        // Require a compact cluster of persistent high-contrast edges (> 12 cells out of 1024)
        if (persistent_cells >= 12 && max_persist >= 0.45) {
            sbi.detected = true;
            sbi.intrusiveness_score = std::clamp((persistent_cells / 160.0) * max_persist, 0.15, 1.0);
            res.static_bugs.push_back(sbi);
        }
    }

    // Compute composite QualitySummary (0-100 scale)
    int dropout_cnt = 0, freeze_cnt = 0, banner_cnt = 0;
    double banner_dur = 0.0;
    for (const auto& d : res.defects) {
        if (d.type == "baked_dropout") dropout_cnt++;
        else if (d.type == "freeze_frame") freeze_cnt++;
        else if (d.type == "transient_banner") {
            banner_cnt++;
            banner_dur += (d.end_sec - d.start_sec);
        }
    }
    res.quality.baked_dropout_count = dropout_cnt;
    res.quality.freeze_event_count = freeze_cnt;
    res.quality.transient_banner_count = banner_cnt;
    res.quality.banner_duration_sec = banner_dur;

    res.quality.integrity_score = std::clamp(
        100.0 - dropout_cnt * 18.0 - freeze_cnt * 12.0 - res.stream.bitstream_decode_errors * 5.0,
        0.0, 100.0);
    res.quality.compression_score = std::clamp(
        100.0 - block_mean * 140.0 - std::max(0.0, block_p95 - 0.15) * 65.0,
        10.0, 100.0);
    res.quality.deinterlace_score = std::clamp(
        100.0 - comb_mean * 600.0 - comb_p95 * 180.0 - (periodic_3_2 ? 18.0 : 0.0),
        5.0, 100.0);

    double bug_pen = banner_cnt * 12.0 + banner_dur * 0.8;
    for (const auto& sb : res.static_bugs) {
        bug_pen += sb.intrusiveness_score * 15.0;
    }
    res.quality.bug_cleanliness_score = std::clamp(100.0 - bug_pen, 0.0, 100.0);

    res.quality.overall_score =
        0.35 * res.quality.integrity_score +
        0.25 * res.quality.compression_score +
        0.25 * res.quality.deinterlace_score +
        0.15 * res.quality.bug_cleanliness_score;

    av_packet_free(&pkt);
    av_frame_free(&frame);
    av_frame_free(&yuv_frame);
    av_frame_free(&aframe);
    if (sws) sws_freeContext(sws);
    if (swr) swr_free(&swr);
    if (actx) avcodec_free_context(&actx);
    avcodec_free_context(&vctx);
    avformat_close_input(&fmt);

    return res;
}

} // namespace vidclean
