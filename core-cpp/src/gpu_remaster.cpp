#include "vidclean/gpu_remaster.hpp"
#include "vidclean/tiered_memory.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vidclean {

namespace {

enum AVPixelFormat pick_cuda_fmt(AVCodecContext* /*ctx*/, const enum AVPixelFormat* pix_fmts) {
    for (const enum AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_CUDA) return *p;
    }
    return pix_fmts[0];
}

double ts_sec(int64_t ts, AVRational tb) {
    if (ts == AV_NOPTS_VALUE) return 0.0;
    return (double)ts * av_q2d(tb);
}

void drain_encoder(
    AVCodecContext* enc,
    AVFormatContext* ofmt,
    AVStream* out_vst,
    AVPacket* enc_pkt
) {
    while (avcodec_receive_packet(enc, enc_pkt) == 0) {
        enc_pkt->stream_index = out_vst->index;
        av_packet_rescale_ts(enc_pkt, enc->time_base, out_vst->time_base);
        av_interleaved_write_frame(ofmt, enc_pkt);
        av_packet_unref(enc_pkt);
    }
}

} // namespace

RemasterResult remaster_tiered_segments(
    const TieredMemoryBuffer& src_buf,
    const std::vector<std::pair<double, double>>& keep_segments,
    const RemasterOptions& opts
) {
    auto t0 = std::chrono::steady_clock::now();
    RemasterResult res;

    if (!src_buf.is_valid() || keep_segments.empty()) {
        throw std::runtime_error("remaster_tiered_segments: invalid source buffer or empty keep_segments");
    }

    // 1. Open source bitstream directly from TieredMemoryBuffer (GPU VRAM -> zero disk reads!)
    TieredAvFormat in_tav;
    if (!in_tav.open(src_buf)) {
        throw std::runtime_error("Failed to open TieredMemoryBuffer for GPU remaster");
    }
    AVFormatContext* ifmt = in_tav.fmt;
    int vst_idx = av_find_best_stream(ifmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int ast_idx = av_find_best_stream(ifmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (vst_idx < 0) throw std::runtime_error("No video stream in source buffer");

    AVStream* in_vst = ifmt->streams[vst_idx];
    AVStream* in_ast = (ast_idx >= 0) ? ifmt->streams[ast_idx] : nullptr;
    int width = in_vst->codecpar->width;
    int height = in_vst->codecpar->height;
    AVRational src_fps = (in_vst->avg_frame_rate.num > 0 && in_vst->avg_frame_rate.den > 0)
        ? in_vst->avg_frame_rate
        : AVRational{30000, 1001};

    // 2. Create CUDA hardware device context on compute_gpu (shared primary ctx or UVA fallback)
    AVBufferRef* hw_dev_ctx = nullptr;
    AVDictionary* hw_opts = nullptr;
    av_dict_set(&hw_opts, "primary_ctx", "1", 0);
    std::string dev_str = std::to_string(opts.compute_gpu);
    if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), hw_opts, 0) < 0) {
        if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0) < 0) {
            av_dict_free(&hw_opts);
            throw std::runtime_error("Failed to create CUDA hardware device context for GPU remaster");
        }
    }
    av_dict_free(&hw_opts);

    // 3. Open NVDEC hardware video decoder
    const AVCodec* vdec_codec = avcodec_find_decoder(in_vst->codecpar->codec_id);
    AVCodecContext* vdec = avcodec_alloc_context3(vdec_codec);
    avcodec_parameters_to_context(vdec, in_vst->codecpar);
    vdec->hw_device_ctx = av_buffer_ref(hw_dev_ctx);
    vdec->get_format = pick_cuda_fmt;
    if (avcodec_open2(vdec, vdec_codec, nullptr) < 0) {
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Failed to open NVDEC decoder");
    }

    // 4. Create dedicated CUDA NV12 hw_frames_ctx for NVENC output surfaces in GPU VRAM
    AVBufferRef* enc_frames_ref = av_hwframe_ctx_alloc(hw_dev_ctx);
    auto* fctx = reinterpret_cast<AVHWFramesContext*>(enc_frames_ref->data);
    fctx->format = AV_PIX_FMT_CUDA;
    fctx->sw_format = AV_PIX_FMT_NV12;
    fctx->width = width;
    fctx->height = height;
    fctx->initial_pool_size = 16;
    if (av_hwframe_ctx_init(enc_frames_ref) < 0) {
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Failed to init CUDA hw_frames_ctx for NVENC");
    }

    // 5. Open h264_nvenc encoder accepting AV_PIX_FMT_CUDA VRAM frames directly (zero host copies!)
    const AVCodec* venc_codec = avcodec_find_encoder_by_name("h264_nvenc");
    if (!venc_codec) {
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("h264_nvenc encoder not found");
    }
    AVCodecContext* venc = avcodec_alloc_context3(venc_codec);
    venc->width = width;
    venc->height = height;
    venc->pix_fmt = AV_PIX_FMT_CUDA;
    venc->hw_frames_ctx = av_buffer_ref(enc_frames_ref);
    venc->time_base = AVRational{1, 90000};
    venc->framerate = src_fps;
    venc->gop_size = std::max(24, (int)std::round(av_q2d(src_fps) * 2.0));
    venc->max_b_frames = 2;
    venc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

    // Source-matched bitrate control (prevents file-size bloat!)
    int64_t src_bps = (in_vst->codecpar->bit_rate > 0) ? in_vst->codecpar->bit_rate : (ifmt->bit_rate > 0 ? ifmt->bit_rate : 5500000);
    int64_t tgt_bps = (opts.target_bitrate_kbps > 0) ? ((int64_t)opts.target_bitrate_kbps * 1000LL) : std::clamp<int64_t>(src_bps, 2000000LL, 12000000LL);
    venc->bit_rate = tgt_bps;
    venc->rc_max_rate = (int64_t)(tgt_bps * 1.25);
    venc->rc_buffer_size = (int64_t)(tgt_bps * 2.0);

    av_opt_set(venc->priv_data, "preset", "p4", 0);
    av_opt_set(venc->priv_data, "rc", "vbr", 0);
    av_opt_set(venc->priv_data, "cq", "22", 0);
    av_opt_set(venc->priv_data, "spatial-aq", "1", 0);

    if (avcodec_open2(venc, venc_codec, nullptr) < 0) {
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Failed to open h264_nvenc");
    }

    // 6. Setup in-memory MP4 muxer (avio_open_dyn_buf -> zero intermediate disk writes!)
    AVFormatContext* ofmt = nullptr;
    if (avformat_alloc_output_context2(&ofmt, nullptr, "mp4", nullptr) < 0 || !ofmt) {
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Failed to allocate in-memory MP4 muxer");
    }
    if (avio_open_dyn_buf(&ofmt->pb) < 0) {
        avformat_free_context(ofmt);
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Failed to open dynamic memory AVIO buffer");
    }

    AVStream* out_vst = avformat_new_stream(ofmt, nullptr);
    avcodec_parameters_from_context(out_vst->codecpar, venc);
    out_vst->time_base = venc->time_base;

    AVStream* out_ast = nullptr;
    if (in_ast) {
        out_ast = avformat_new_stream(ofmt, nullptr);
        avcodec_parameters_copy(out_ast->codecpar, in_ast->codecpar);
        out_ast->codecpar->codec_tag = 0;
        out_ast->time_base = in_ast->time_base;
    }

    AVDictionary* mux_opts = nullptr;
    av_dict_set(&mux_opts, "movflags", "frag_keyframe+empty_moov+default_base_moof", 0);
    if (avformat_write_header(ofmt, &mux_opts) < 0) {
        av_dict_free(&mux_opts);
        uint8_t* dummy = nullptr;
        avio_close_dyn_buf(ofmt->pb, &dummy);
        av_free(dummy);
        avformat_free_context(ofmt);
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Failed to write in-memory MP4 header");
    }
    av_dict_free(&mux_opts);

    // 7. Fused NVDEC -> Custom CUDA NV12 Artifact Repair -> NVENC loop across all kept show segments
    CudaNv12RepairEngine repair_engine(opts.compute_gpu);
    AVPacket* pkt = av_packet_alloc();
    AVPacket* enc_pkt = av_packet_alloc();
    AVFrame* dec_fr = av_frame_alloc();
    AVFrame* out_fr = av_frame_alloc();

    double timeline_offset = 0.0;
    int64_t last_v_pts = -1;
    int64_t last_a_pts = -1;
    int64_t frames_encoded = 0;

    for (const auto& [seg_s, seg_e] : keep_segments) {
        if (seg_e <= seg_s + 0.05) continue;

        int64_t seek_ts = (int64_t)(std::max(0.0, seg_s - 0.5) / av_q2d(in_vst->time_base));
        av_seek_frame(ifmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
        avcodec_flush_buffers(vdec);
        repair_engine.reset_temporal();

        bool v_done = false;
        bool a_done = (in_ast == nullptr);

        while (!(v_done && a_done) && av_read_frame(ifmt, pkt) >= 0) {
            if (pkt->stream_index == vst_idx && !v_done) {
                if (avcodec_send_packet(vdec, pkt) == 0) {
                    while (avcodec_receive_frame(vdec, dec_fr) == 0) {
                        int64_t bts = (dec_fr->best_effort_timestamp != AV_NOPTS_VALUE) ? dec_fr->best_effort_timestamp : dec_fr->pts;
                        double t = ts_sec(bts, in_vst->time_base);
                        if (t < seg_s) continue;
                        if (t > seg_e) {
                            v_done = true;
                            break;
                        }
                        if (dec_fr->format != AV_PIX_FMT_CUDA) continue;

                        av_frame_unref(out_fr);
                        if (av_hwframe_get_buffer(enc_frames_ref, out_fr, 0) < 0) continue;

                        // Pure GPU VRAM -> VRAM custom artifact repair (decomb + deblock)
                        repair_engine.process_nv12_vram(
                            dec_fr->data[0], dec_fr->linesize[0],
                            dec_fr->data[1], dec_fr->linesize[1],
                            out_fr->data[0], out_fr->linesize[0],
                            out_fr->data[1], out_fr->linesize[1],
                            width, height,
                            opts.enable_decomb,
                            opts.enable_deblock
                        );

                        double out_t = timeline_offset + (t - seg_s);
                        int64_t pts90k = (int64_t)std::llround(out_t * 90000.0);
                        if (pts90k <= last_v_pts) pts90k = last_v_pts + 1;
                        last_v_pts = pts90k;
                        out_fr->pts = pts90k;

                        if (avcodec_send_frame(venc, out_fr) == 0) {
                            drain_encoder(venc, ofmt, out_vst, enc_pkt);
                            frames_encoded++;
                        }
                    }
                }
            } else if (in_ast && pkt->stream_index == ast_idx && !a_done) {
                int64_t bts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
                double t = ts_sec(bts, in_ast->time_base);
                if (t >= seg_s && t <= seg_e) {
                    double out_t = timeline_offset + (t - seg_s);
                    int64_t a_pts = (int64_t)std::llround(out_t / av_q2d(out_ast->time_base));
                    if (a_pts <= last_a_pts) a_pts = last_a_pts + 1;
                    last_a_pts = a_pts;

                    AVPacket* ap = av_packet_clone(pkt);
                    ap->stream_index = out_ast->index;
                    ap->pts = a_pts;
                    ap->dts = a_pts;
                    ap->pos = -1;
                    av_interleaved_write_frame(ofmt, ap);
                    av_packet_free(&ap);
                } else if (t > seg_e + 0.5) {
                    a_done = true;
                }
            }
            av_packet_unref(pkt);
        }

        timeline_offset += (seg_e - seg_s);
    }

    // Flush NVENC encoder
    avcodec_send_frame(venc, nullptr);
    drain_encoder(venc, ofmt, out_vst, enc_pkt);
    av_write_trailer(ofmt);

    // Extract complete in-memory MP4 bitstream and store into TieredVideoStore (Tier 1 GPU VRAM!)
    uint8_t* out_mem = nullptr;
    int out_size = avio_close_dyn_buf(ofmt->pb, &out_mem);
    ofmt->pb = nullptr;

    av_frame_free(&out_fr);
    av_frame_free(&dec_fr);
    av_packet_free(&enc_pkt);
    av_packet_free(&pkt);
    avformat_free_context(ofmt);
    avcodec_free_context(&venc);
    av_buffer_unref(&enc_frames_ref);
    avcodec_free_context(&vdec);
    av_buffer_unref(&hw_dev_ctx);

    if (out_size <= 0 || !out_mem) {
        if (out_mem) av_free(out_mem);
        throw std::runtime_error("GPU remaster produced empty output buffer");
    }

    int64_t out_handle = TieredVideoStore::instance().store_memory(
        out_mem, (size_t)out_size, opts.output_label, opts.prefer_storage_gpu
    );
    av_free(out_mem);

    if (out_handle <= 0) {
        throw std::runtime_error("Failed to store remastered output into TieredVideoStore");
    }

    auto out_buf = TieredVideoStore::instance().get(out_handle);
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    res.output_handle = out_handle;
    res.output_tier = out_buf ? memory_tier_name(out_buf->tier()) : "none";
    res.output_gpu = out_buf ? out_buf->gpu_device() : -1;
    res.output_bytes = out_size;
    res.frames_encoded = frames_encoded;
    res.output_duration_sec = timeline_offset;
    res.elapsed_sec = elapsed;
    res.fps = (elapsed > 1e-3) ? ((double)frames_encoded / elapsed) : 0.0;
    return res;
}

bool flush_tiered_with_resync(
    const TieredMemoryBuffer& buf,
    const std::string& out_path,
    double audio_offset_ms
) {
    if (!buf.is_valid() || out_path.empty()) return false;

    // Fast path: no lip-sync shift needed (< 15 ms) -> direct single sequential write to disk!
    if (std::abs(audio_offset_ms) < 15.0) {
        return buf.flush_to_file(out_path);
    }

    // Lossless packet-level audio timestamp shift reading directly from TieredMemoryBuffer (zero disk reads!)
    TieredAvFormat in_tav;
    if (!in_tav.open(buf)) return false;
    AVFormatContext* ifmt = in_tav.fmt;

    AVFormatContext* ofmt = nullptr;
    if (avformat_alloc_output_context2(&ofmt, nullptr, "mp4", out_path.c_str()) < 0 || !ofmt) {
        return false;
    }

    std::vector<int> stream_map(ifmt->nb_streams, -1);
    int out_idx = 0;
    for (unsigned i = 0; i < ifmt->nb_streams; ++i) {
        AVMediaType mt = ifmt->streams[i]->codecpar->codec_type;
        if (mt != AVMEDIA_TYPE_VIDEO && mt != AVMEDIA_TYPE_AUDIO) continue;
        AVStream* os = avformat_new_stream(ofmt, nullptr);
        if (!os) { avformat_free_context(ofmt); return false; }
        avcodec_parameters_copy(os->codecpar, ifmt->streams[i]->codecpar);
        os->codecpar->codec_tag = 0;
        os->time_base = ifmt->streams[i]->time_base;
        stream_map[i] = out_idx++;
    }

    if (!(ofmt->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&ofmt->pb, out_path.c_str(), AVIO_FLAG_WRITE) < 0) {
            avformat_free_context(ofmt);
            return false;
        }
    }

    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "movflags", "+faststart", 0);
    if (avformat_write_header(ofmt, &opts) < 0) {
        av_dict_free(&opts);
        avio_closep(&ofmt->pb);
        avformat_free_context(ofmt);
        return false;
    }
    av_dict_free(&opts);

    double shift_sec = audio_offset_ms / 1000.0;
    AVPacket* pkt = av_packet_alloc();
    while (av_read_frame(ifmt, pkt) >= 0) {
        int oi = (pkt->stream_index < (int)stream_map.size()) ? stream_map[pkt->stream_index] : -1;
        if (oi >= 0) {
            AVStream* is = ifmt->streams[pkt->stream_index];
            AVStream* os = ofmt->streams[oi];
            if (is->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
                int64_t shift_ts = (int64_t)std::llround(shift_sec / av_q2d(is->time_base));
                if (pkt->pts != AV_NOPTS_VALUE) pkt->pts = std::max<int64_t>(0, pkt->pts + shift_ts);
                if (pkt->dts != AV_NOPTS_VALUE) pkt->dts = std::max<int64_t>(0, pkt->dts + shift_ts);
            }
            av_packet_rescale_ts(pkt, is->time_base, os->time_base);
            pkt->stream_index = oi;
            pkt->pos = -1;
            av_interleaved_write_frame(ofmt, pkt);
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    av_write_trailer(ofmt);
    avio_closep(&ofmt->pb);
    avformat_free_context(ofmt);
    return true;
}

} // namespace vidclean
