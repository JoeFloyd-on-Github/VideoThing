#include "vidclean/gpu_remaster.hpp"
#include "vidclean/plugin_manager.hpp"
#include "vidclean/tiered_memory.hpp"
#include <nlohmann/json.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/audio_fifo.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>

namespace vidclean {

namespace {

// Thread-safe Multi-Tap Live Mastering Preview Bank (960x540 BGR24 per tap: Tap 0=Source .. Tap N=Final)
static constexpr int kLivePrevW = 960;
static constexpr int kLivePrevH = 540;
struct LiveRemasterTapSlot {
    std::string label;
    std::vector<uint8_t> bgr;
};
struct LiveRemasterPreview {
    std::mutex mu;
    std::vector<LiveRemasterTapSlot> taps;
    double pts_sec = 0.0;
    std::chrono::steady_clock::time_point updated_at{};
    bool valid = false;
};
static LiveRemasterPreview g_live_preview;

struct LiveTapCaptureCtx {
    bool active = false;
    int compute_gpu = 0;
    std::vector<LiveRemasterTapSlot> staging;
};

static void live_remaster_tap_grabber(
    void* user_data,
    int tap_index,
    const char* tap_label,
    const VcGpuFrameView* video_sample,
    const VcGpuAudioView* /*audio_sample*/
) {
    auto* ctx = static_cast<LiveTapCaptureCtx*>(user_data);
    if (!ctx || !ctx->active || !video_sample || !video_sample->d_y || tap_index < 0) return;
    if ((int)ctx->staging.size() <= tap_index) {
        ctx->staging.resize((size_t)tap_index + 1);
    }
    auto& slot = ctx->staging[(size_t)tap_index];
    slot.label = tap_label ? std::string(tap_label) : ("Tap " + std::to_string(tap_index));
    slot.bgr.resize((size_t)kLivePrevW * kLivePrevH * 3);
    if (!nv12_vram_to_bgr24_resize(
            video_sample->d_y, video_sample->y_stride,
            video_sample->d_uv, video_sample->uv_stride,
            video_sample->width, video_sample->height,
            slot.bgr.data(), kLivePrevW, kLivePrevH,
            ctx->compute_gpu)) {
        slot.bgr.clear();
    }
}

static void publish_live_remaster_taps(
    std::vector<LiveRemasterTapSlot>& staged,
    double pts_sec
) {
    if (staged.empty()) return;
    std::lock_guard<std::mutex> lk(g_live_preview.mu);
    g_live_preview.taps.swap(staged);
    g_live_preview.pts_sec = pts_sec;
    g_live_preview.updated_at = std::chrono::steady_clock::now();
    g_live_preview.valid = true;
}

static void publish_live_remaster_preview(
    const uint8_t* d_y, int y_stride,
    const uint8_t* d_uv, int uv_stride,
    int src_w, int src_h,
    double pts_sec,
    int compute_gpu
) {
    std::vector<uint8_t> tmp((size_t)kLivePrevW * kLivePrevH * 3);
    if (!nv12_vram_to_bgr24_resize(d_y, y_stride, d_uv, uv_stride, src_w, src_h, tmp.data(), kLivePrevW, kLivePrevH, compute_gpu)) {
        return;
    }
    std::vector<LiveRemasterTapSlot> one(1);
    one[0].label = "Tap 0: Final";
    one[0].bgr.swap(tmp);
    publish_live_remaster_taps(one, pts_sec);
}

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

// 64-bit Chunked In-Memory AVIO Writer (64 MiB pages, NO 2 GiB INT_MAX cap like avio_open_dyn_buf!)
struct ChunkedAvioState {
    static constexpr size_t kChunkSize = 64ULL * 1024ULL * 1024ULL; // 64 MiB per page
    std::vector<std::vector<uint8_t>> chunks;
    int64_t pos = 0;
    int64_t total_size = 0;

    int write(const uint8_t* src, int n) {
        if (n <= 0) return 0;
        int rem = n;
        const uint8_t* p = src;
        while (rem > 0) {
            size_t ci = (size_t)(pos / (int64_t)kChunkSize);
            size_t co = (size_t)(pos % (int64_t)kChunkSize);
            while (chunks.size() <= ci) {
                chunks.emplace_back(kChunkSize, 0);
            }
            size_t space = kChunkSize - co;
            size_t take = std::min<size_t>((size_t)rem, space);
            std::memcpy(chunks[ci].data() + co, p, take);
            p += take;
            pos += (int64_t)take;
            if (pos > total_size) total_size = pos;
            rem -= (int)take;
        }
        return n;
    }

    int64_t seek(int64_t offset, int whence) {
        if (whence == AVSEEK_SIZE) return total_size;
        int64_t next = pos;
        if (whence == SEEK_SET) next = offset;
        else if (whence == SEEK_CUR) next = pos + offset;
        else if (whence == SEEK_END) next = total_size + offset;
        else return -1;
        if (next < 0) return -1;
        pos = next;
        return pos;
    }
};

int chunked_write_cb(void* opaque, const uint8_t* buf, int buf_size) {
    return static_cast<ChunkedAvioState*>(opaque)->write(buf, buf_size);
}

int64_t chunked_seek_cb(void* opaque, int64_t offset, int whence) {
    return static_cast<ChunkedAvioState*>(opaque)->seek(offset, whence);
}

std::atomic<uint64_t> g_gpu_remaster_cancel_epoch{0};

} // namespace

void request_gpu_remaster_cancel() {
    g_gpu_remaster_cancel_epoch.fetch_add(1, std::memory_order_release);
}

uint64_t gpu_remaster_cancel_epoch() {
    return g_gpu_remaster_cancel_epoch.load(std::memory_order_acquire);
}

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

    // 2. Bind FFmpeg NVDEC/NVENC to the exact CUDA Runtime primary context (AV_CUDA_USE_CURRENT_CONTEXT = 1<<1)
    // so NVDEC, our custom CUDA repair kernel, and NVENC share the SAME context & stream with 0 race conditions!
    AVBufferRef* hw_dev_ctx = nullptr;
    std::string dev_str = std::to_string(opts.compute_gpu);
    {
        CudaNv12RepairEngine ctx_init(opts.compute_gpu);
        (void)ctx_init;
    }
    constexpr int kAvCudaUseCurrentContext = (1 << 1);
    if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, kAvCudaUseCurrentContext) < 0) {
        if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0) < 0) {
            throw std::runtime_error("Failed to create CUDA hardware device context for GPU remaster");
        }
    }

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

    // 5. Open NVENC encoder (h264_nvenc / hevc_nvenc) accepting AV_PIX_FMT_CUDA VRAM frames directly
    const bool is_hevc = (opts.video_codec == "hevc_nvenc" || opts.video_codec == "hevc" || opts.video_codec == "h265");
    const bool is_lossless_codec = (opts.video_codec == "h264_nvenc_lossless" || opts.target_bitrate_kbps < 0);
    const char* enc_name = is_hevc ? "hevc_nvenc" : "h264_nvenc";
    const AVCodec* venc_codec = avcodec_find_encoder_by_name(enc_name);
    if (!venc_codec) {
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error(std::string(enc_name) + " encoder not found");
    }
    AVCodecContext* venc = avcodec_alloc_context3(venc_codec);
    venc->width = width;
    venc->height = height;
    venc->pix_fmt = AV_PIX_FMT_CUDA;
    venc->hw_frames_ctx = av_buffer_ref(enc_frames_ref);
    venc->time_base = AVRational{1, 90000};
    venc->framerate = src_fps;
    venc->gop_size = std::max(24, (int)std::round(av_q2d(src_fps) * 2.0));
    venc->max_b_frames = is_hevc ? 0 : 2;  // Tesla P40 (Pascal sm_61) HEVC NVENC has no B-frame support
    venc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

    // Source-matched bitrate control (prevents file-size bloat while avoiding coarse CQ blocking!)
    int64_t src_bps = (in_vst->codecpar->bit_rate > 0) ? in_vst->codecpar->bit_rate : (ifmt->bit_rate > 0 ? ifmt->bit_rate : 5500000);
    av_opt_set(venc->priv_data, "preset", "p4", 0);
    if (is_lossless_codec) {
        // Exact lossless NVENC mode for Engineering Lab / zero-harm regression verification
        av_opt_set(venc->priv_data, "tune", "lossless", 0);
        av_opt_set(venc->priv_data, "rc", "constqp", 0);
        av_opt_set(venc->priv_data, "qp", "0", 0);
    } else {
        int64_t tgt_bps = (opts.target_bitrate_kbps > 0)
            ? ((int64_t)opts.target_bitrate_kbps * 1000LL)
            : std::clamp<int64_t>(is_hevc ? (int64_t)(src_bps * 0.68) : src_bps, is_hevc ? 1500000LL : 2000000LL, is_hevc ? 9000000LL : 12000000LL);
        venc->bit_rate = tgt_bps;
        venc->rc_max_rate = (int64_t)(tgt_bps * 1.35);
        venc->rc_buffer_size = (int64_t)(tgt_bps * 2.0);
        av_opt_set(venc->priv_data, "rc", "vbr", 0);
        std::string cq_val = (opts.cq > 0)
            ? std::to_string(std::clamp(opts.cq, 1, 51))
            : ((tgt_bps >= 20000000LL) ? "12" : (tgt_bps >= 14000000LL ? "15" : (is_hevc ? "21" : "18")));
        av_opt_set(venc->priv_data, "cq", cq_val.c_str(), 0);
        av_opt_set(venc->priv_data, "spatial-aq", "1", 0);
    }

    if (avcodec_open2(venc, venc_codec, nullptr) < 0) {
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error(std::string("Failed to open ") + enc_name);
    }

    // 6. Setup 64-bit chunked in-memory muxer (mp4 / matroska / mov — NO 2 GiB cap!)
    const bool is_mkv = (opts.container_format == "mkv" || opts.container_format == "matroska");
    const bool is_mov = (opts.container_format == "mov");
    const char* mux_name = is_mkv ? "matroska" : (is_mov ? "mov" : "mp4");
    AVFormatContext* ofmt = nullptr;
    if (avformat_alloc_output_context2(&ofmt, nullptr, mux_name, nullptr) < 0 || !ofmt) {
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error(std::string("Failed to allocate in-memory ") + mux_name + " muxer");
    }
    ChunkedAvioState out_chunks;
    constexpr int kOutIoBuf = 1 * 1024 * 1024;
    uint8_t* out_io_buf = static_cast<uint8_t*>(av_malloc(kOutIoBuf));
    AVIOContext* out_avio = avio_alloc_context(
        out_io_buf, kOutIoBuf, 1, &out_chunks, nullptr, chunked_write_cb, chunked_seek_cb
    );
    if (!out_avio) {
        av_free(out_io_buf);
        avformat_free_context(ofmt);
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Failed to open 64-bit chunked memory AVIO buffer");
    }
    ofmt->pb = out_avio;
    ofmt->flags |= AVFMT_FLAG_CUSTOM_IO;
    ofmt->strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL; // Allow broadcast AC3/EAC3 5.1 in MP4

    // Embed unique VidClean stream identity & content fingerprint directly in MP4 container metadata
    // so every output file is uniquely identifiable even if renamed or moved.
    if (!opts.metadata_json.empty()) {
        try {
            auto md = nlohmann::json::parse(opts.metadata_json);
            if (md.is_object()) {
                for (auto it = md.begin(); it != md.end(); ++it) {
                    if (it.value().is_string()) {
                        av_dict_set(&ofmt->metadata, it.key().c_str(), it.value().get<std::string>().c_str(), 0);
                    }
                }
            }
        } catch (...) {
        }
    }

    AVStream* out_vst = avformat_new_stream(ofmt, nullptr);
    avcodec_parameters_from_context(out_vst->codecpar, venc);
    if (is_hevc && !is_mkv) {
        // Tag HEVC in MP4/MOV as `hvc1` for Apple / browser playback compatibility
        out_vst->codecpar->codec_tag = MKTAG('h', 'v', 'c', '1');
    }
    out_vst->time_base = venc->time_base;

    AVStream* out_ast = nullptr;
    AVCodecContext* adec = nullptr;
    AVCodecContext* aenc = nullptr;
    SwrContext* swr = nullptr;
    AVAudioFifo* afifo = nullptr;
    AVFrame* a_dec_fr = nullptr;
    AVFrame* a_enc_fr = nullptr;
    AVPacket* a_enc_pkt = nullptr;
    int64_t a_samples_written = 0;
    const bool transcode_audio = (in_ast != nullptr && opts.audio_bitrate_kbps > 0);
    if (in_ast) {
        out_ast = avformat_new_stream(ofmt, nullptr);
        if (transcode_audio) {
            const AVCodec* adec_c = avcodec_find_decoder(in_ast->codecpar->codec_id);
            const int in_ch = std::max(1, in_ast->codecpar->ch_layout.nb_channels);
            const bool use_ac3 = (in_ch > 2 && avcodec_find_encoder_by_name("ac3") != nullptr);
            const AVCodec* aenc_c = avcodec_find_encoder_by_name(use_ac3 ? "ac3" : "aac");
            if (adec_c && aenc_c) {
                adec = avcodec_alloc_context3(adec_c);
                avcodec_parameters_to_context(adec, in_ast->codecpar);
                if (avcodec_open2(adec, adec_c, nullptr) == 0) {
                    aenc = avcodec_alloc_context3(aenc_c);
                    av_channel_layout_copy(&aenc->ch_layout, &adec->ch_layout);
                    if (aenc->ch_layout.nb_channels <= 0) {
                        av_channel_layout_default(&aenc->ch_layout, std::min(in_ch, 2));
                    }
                    aenc->sample_rate = (adec->sample_rate > 0) ? adec->sample_rate : 48000;
                    aenc->sample_fmt = aenc_c->sample_fmts ? aenc_c->sample_fmts[0] : AV_SAMPLE_FMT_FLTP;
                    aenc->bit_rate = (int64_t)std::clamp(opts.audio_bitrate_kbps, 64, 640) * 1000LL;
                    aenc->time_base = AVRational{1, aenc->sample_rate};
                    if (ofmt->oformat->flags & AVFMT_GLOBALHEADER) {
                        aenc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
                    }
                    if (avcodec_open2(aenc, aenc_c, nullptr) == 0) {
                        swr_alloc_set_opts2(
                            &swr,
                            &aenc->ch_layout, aenc->sample_fmt, aenc->sample_rate,
                            &adec->ch_layout, adec->sample_fmt, adec->sample_rate,
                            0, nullptr
                        );
                        if (swr && swr_init(swr) == 0) {
                            afifo = av_audio_fifo_alloc(aenc->sample_fmt, aenc->ch_layout.nb_channels, 4096);
                            a_dec_fr = av_frame_alloc();
                            a_enc_fr = av_frame_alloc();
                            a_enc_pkt = av_packet_alloc();
                            avcodec_parameters_from_context(out_ast->codecpar, aenc);
                            out_ast->codecpar->codec_tag = 0;
                            out_ast->time_base = aenc->time_base;
                        } else {
                            if (swr) swr_free(&swr);
                            avcodec_free_context(&aenc);
                            avcodec_free_context(&adec);
                        }
                    } else {
                        avcodec_free_context(&aenc);
                        avcodec_free_context(&adec);
                    }
                } else {
                    avcodec_free_context(&adec);
                }
            }
        }
        if (!aenc) {
            // Fast lossless audio bitstream copy (default when audio_bitrate_kbps == 0 or fallback)
            avcodec_parameters_copy(out_ast->codecpar, in_ast->codecpar);
            out_ast->codecpar->codec_tag = 0;
            out_ast->time_base = in_ast->time_base;
        }
    }

    AVDictionary* mux_opts = nullptr;
    if (!is_mkv) {
        av_dict_set(&mux_opts, "movflags", "frag_keyframe+delay_moov+default_base_moof+use_metadata_tags", 0);
    }
    av_dict_set(&mux_opts, "strict", "experimental", 0);
    if (avformat_write_header(ofmt, &mux_opts) < 0) {
        av_dict_free(&mux_opts);
        if (out_avio->buffer) av_freep(&out_avio->buffer);
        avio_context_free(&out_avio);
        ofmt->pb = nullptr;
        avformat_free_context(ofmt);
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error(std::string("Failed to write in-memory ") + mux_name + " header");
    }
    av_dict_free(&mux_opts);

    // 7. Build versioned GPU processor plugin chain (runs purely in GPU VRAM!)
    std::vector<PluginChainStep> chain_steps;
    if (!opts.plugin_chain_json.empty()) {
        chain_steps = PluginManager::parse_chain_json(opts.plugin_chain_json);
    } else {
        if (opts.enable_decomb) {
            chain_steps.push_back(PluginChainStep{"deinterlace", "latest", "{}"});
        }
        if (opts.enable_deblock) {
            chain_steps.push_back(PluginChainStep{"deblock", "latest", "{}"});
        }
    }
    PluginChainRunner plugin_runner(opts.compute_gpu, chain_steps);
    if (!plugin_runner.ok()) {
        if (out_avio->buffer) av_freep(&out_avio->buffer);
        avio_context_free(&out_avio);
        ofmt->pb = nullptr;
        avformat_free_context(ofmt);
        avcodec_free_context(&venc);
        av_buffer_unref(&enc_frames_ref);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("Plugin chain error: " + plugin_runner.error());
    }

    AVPacket* pkt = av_packet_alloc();
    AVPacket* enc_pkt = av_packet_alloc();
    AVFrame* dec_fr = av_frame_alloc();
    AVFrame* out_fr = av_frame_alloc();

    double timeline_offset = 0.0;
    double total_keep_dur = 0.0;
    for (const auto& [ss, se] : keep_segments) {
        if (se > ss + 0.05) total_keep_dur += (se - ss);
    }
    int64_t est_total_frames = std::max<int64_t>(1, (int64_t)std::llround(total_keep_dur * av_q2d(src_fps)));
    auto last_cb_t = std::chrono::steady_clock::now();
    int64_t last_v_pts = -1;
    int64_t last_a_pts = -1;
    int64_t frames_encoded = 0;
    const uint64_t start_cancel_epoch = gpu_remaster_cancel_epoch();
    bool cancelled = false;

    for (const auto& [seg_s, seg_e] : keep_segments) {
        if (gpu_remaster_cancel_epoch() != start_cancel_epoch) {
            cancelled = true;
            break;
        }
        if (seg_e <= seg_s + 0.05) continue;

        int64_t seek_ts = (int64_t)(std::max(0.0, seg_s - 0.5) / av_q2d(in_vst->time_base));
        av_seek_frame(ifmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
        avcodec_flush_buffers(vdec);
        plugin_runner.reset_temporal();

        bool v_done = false;
        bool a_done = (in_ast == nullptr);

        while (!(v_done && a_done) && av_read_frame(ifmt, pkt) >= 0) {
            if (gpu_remaster_cancel_epoch() != start_cancel_epoch) {
                cancelled = true;
                av_packet_unref(pkt);
                break;
            }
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

                        // Enable DirectShow SampleGrabber tap capture ONLY on periodic live preview ticks (~2.5 Hz)
                        LiveTapCaptureCtx live_tap_ctx;
                        live_tap_ctx.compute_gpu = opts.compute_gpu;
                        auto now_tick = std::chrono::steady_clock::now();
                        bool want_preview_tick = (frames_encoded == 0) ||
                            ((frames_encoded % 15 == 0) && std::chrono::duration<double>(now_tick - last_cb_t).count() >= 0.4);
                        if (want_preview_tick) {
                            live_tap_ctx.active = true;
                            plugin_runner.set_tap_callback(&live_remaster_tap_grabber, &live_tap_ctx);
                        } else {
                            plugin_runner.set_tap_callback(nullptr, nullptr);
                        }

                        // Pure GPU VRAM -> VRAM versioned processor plugin chain (with lookback + lookahead!)
                        double proc_pts = t;
                        int produced = plugin_runner.push_and_process_nv12_vram(
                            dec_fr->data[0], dec_fr->linesize[0],
                            dec_fr->data[1], dec_fr->linesize[1],
                            out_fr->data[0], out_fr->linesize[0],
                            out_fr->data[1], out_fr->linesize[1],
                            width, height,
                            t,
                            frames_encoded,
                            &proc_pts
                        );
                        plugin_runner.set_tap_callback(nullptr, nullptr);
                        if (produced <= 0) continue;

                        double out_t = timeline_offset + (proc_pts - seg_s);
                        int64_t pts90k = (int64_t)std::llround(out_t * 90000.0);
                        if (pts90k <= last_v_pts) pts90k = last_v_pts + 1;
                        last_v_pts = pts90k;
                        out_fr->pts = pts90k;

                        if (avcodec_send_frame(venc, out_fr) == 0) {
                            drain_encoder(venc, ofmt, out_vst, enc_pkt);
                            frames_encoded++;
                            if (want_preview_tick) {
                                auto now = std::chrono::steady_clock::now();
                                if (!live_tap_ctx.staging.empty()) {
                                    publish_live_remaster_taps(live_tap_ctx.staging, proc_pts);
                                } else {
                                    publish_live_remaster_preview(
                                        out_fr->data[0], out_fr->linesize[0],
                                        out_fr->data[1], out_fr->linesize[1],
                                        width, height, proc_pts, opts.compute_gpu
                                    );
                                }
                                if (opts.progress_cb) {
                                    double el = std::max(0.05, std::chrono::duration<double>(now - t0).count());
                                    opts.progress_cb(
                                        frames_encoded,
                                        std::max(frames_encoded, est_total_frames),
                                        (double)frames_encoded / el,
                                        proc_pts,
                                        total_keep_dur,
                                        "GPU Remaster (NVDEC -> CUDA Repair -> NVENC)"
                                    );
                                }
                                last_cb_t = now;
                            }
                        }
                    }
                }
            } else if (in_ast && pkt->stream_index == ast_idx && !a_done) {
                int64_t bts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
                double t = ts_sec(bts, in_ast->time_base);
                if (t >= seg_s && t <= seg_e) {
                    if (aenc && adec && swr && afifo) {
                        if (avcodec_send_packet(adec, pkt) == 0) {
                            while (avcodec_receive_frame(adec, a_dec_fr) == 0) {
                                int dst_nb = (int)av_rescale_rnd(
                                    swr_get_delay(swr, adec->sample_rate) + a_dec_fr->nb_samples,
                                    aenc->sample_rate, adec->sample_rate, AV_ROUND_UP
                                );
                                uint8_t** conv_data = nullptr;
                                int conv_ls = 0;
                                if (av_samples_alloc_array_and_samples(
                                        &conv_data, &conv_ls, aenc->ch_layout.nb_channels,
                                        dst_nb, aenc->sample_fmt, 0) >= 0) {
                                    int n_out = swr_convert(
                                        swr, conv_data, dst_nb,
                                        const_cast<const uint8_t**>(a_dec_fr->data), a_dec_fr->nb_samples
                                    );
                                    if (n_out > 0) {
                                        av_audio_fifo_realloc(afifo, av_audio_fifo_size(afifo) + n_out);
                                        av_audio_fifo_write(afifo, reinterpret_cast<void**>(conv_data), n_out);
                                    }
                                    av_freep(&conv_data[0]);
                                    av_freep(&conv_data);
                                }
                                av_frame_unref(a_dec_fr);
                                const int fsz = (aenc->frame_size > 0) ? aenc->frame_size : 1024;
                                while (av_audio_fifo_size(afifo) >= fsz) {
                                    av_frame_unref(a_enc_fr);
                                    a_enc_fr->nb_samples = fsz;
                                    av_channel_layout_copy(&a_enc_fr->ch_layout, &aenc->ch_layout);
                                    a_enc_fr->format = aenc->sample_fmt;
                                    a_enc_fr->sample_rate = aenc->sample_rate;
                                    if (av_frame_get_buffer(a_enc_fr, 0) == 0) {
                                        av_audio_fifo_read(afifo, reinterpret_cast<void**>(a_enc_fr->data), fsz);
                                        a_enc_fr->pts = a_samples_written;
                                        a_samples_written += fsz;
                                        if (avcodec_send_frame(aenc, a_enc_fr) == 0) {
                                            drain_encoder(aenc, ofmt, out_ast, a_enc_pkt);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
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
                    }
                } else if (t > seg_e + 0.5) {
                    a_done = true;
                }
            }
            av_packet_unref(pkt);
        }

        // Flush all lookahead-buffered frames at end of segment
        if (plugin_runner.needs_lookahead()) {
            while (true) {
                av_frame_unref(out_fr);
                if (av_hwframe_get_buffer(enc_frames_ref, out_fr, 0) != 0) break;
                double flush_pts = seg_e;
                if (plugin_runner.flush_one_nv12_vram(
                        out_fr->data[0], out_fr->linesize[0],
                        out_fr->data[1], out_fr->linesize[1],
                        &flush_pts) <= 0) {
                    break;
                }
                double out_t = timeline_offset + (flush_pts - seg_s);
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

        if (cancelled) break;
        timeline_offset += (seg_e - seg_s);
    }

    // Flush NVENC encoder, optional audio transcoder & 64-bit chunked AVIO writer (skip if cancelled)
    if (!cancelled) {
        if (aenc && afifo && a_enc_fr && a_enc_pkt) {
            int rem = av_audio_fifo_size(afifo);
            if (rem > 0) {
                av_frame_unref(a_enc_fr);
                a_enc_fr->nb_samples = rem;
                av_channel_layout_copy(&a_enc_fr->ch_layout, &aenc->ch_layout);
                a_enc_fr->format = aenc->sample_fmt;
                a_enc_fr->sample_rate = aenc->sample_rate;
                if (av_frame_get_buffer(a_enc_fr, 0) == 0) {
                    av_audio_fifo_read(afifo, reinterpret_cast<void**>(a_enc_fr->data), rem);
                    a_enc_fr->pts = a_samples_written;
                    a_samples_written += rem;
                    if (avcodec_send_frame(aenc, a_enc_fr) == 0) {
                        drain_encoder(aenc, ofmt, out_ast, a_enc_pkt);
                    }
                }
            }
            avcodec_send_frame(aenc, nullptr);
            drain_encoder(aenc, ofmt, out_ast, a_enc_pkt);
        }
        avcodec_send_frame(venc, nullptr);
        drain_encoder(venc, ofmt, out_vst, enc_pkt);
        av_write_trailer(ofmt);
        avio_flush(out_avio);
    }

    if (out_avio->buffer) av_freep(&out_avio->buffer);
    avio_context_free(&out_avio);
    ofmt->pb = nullptr;

    if (a_enc_pkt) av_packet_free(&a_enc_pkt);
    if (a_enc_fr) av_frame_free(&a_enc_fr);
    if (a_dec_fr) av_frame_free(&a_dec_fr);
    if (afifo) av_audio_fifo_free(afifo);
    if (swr) swr_free(&swr);
    if (aenc) avcodec_free_context(&aenc);
    if (adec) avcodec_free_context(&adec);

    av_frame_free(&out_fr);
    av_frame_free(&dec_fr);
    av_packet_free(&enc_pkt);
    av_packet_free(&pkt);
    avformat_free_context(ofmt);
    avcodec_free_context(&venc);
    av_buffer_unref(&enc_frames_ref);
    avcodec_free_context(&vdec);
    av_buffer_unref(&hw_dev_ctx);

    if (cancelled) {
        out_chunks.chunks.clear();
        out_chunks.chunks.shrink_to_fit();
        throw std::runtime_error("Cancelled by user");
    }

    if (out_chunks.total_size <= 0 || out_chunks.chunks.empty()) {
        throw std::runtime_error("GPU remaster produced empty output buffer");
    }

    int64_t out_handle = TieredVideoStore::instance().store_chunks(
        out_chunks.chunks, (size_t)out_chunks.total_size, opts.output_label, opts.prefer_storage_gpu
    );
    int64_t out_size = out_chunks.total_size;
    out_chunks.chunks.clear();
    out_chunks.chunks.shrink_to_fit();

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
    res.total_pixels_modified = plugin_runner.total_pixels_modified();
    nlohmann::json pt = nlohmann::json::array();
    for (const auto& t : plugin_runner.telemetry()) {
        pt.push_back({
            {"id", t.id},
            {"version", t.version},
            {"total_pixels_modified", t.total_pixels_modified},
            {"frames_processed", t.frames_processed},
            {"mean_primary_metric", t.mean_primary_metric},
            {"notes", t.last_notes},
        });
    }
    res.plugin_telemetry_json = pt.dump();
    return res;
}

bool flush_tiered_with_resync(
    const TieredMemoryBuffer& buf,
    const std::string& out_path,
    double audio_offset_ms,
    const std::string& container_format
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

    // Infer output muxer from container_format or out_path extension
    std::string fmt_name = container_format;
    auto ends_with_ci = [](const std::string& s, const std::string& suf) {
        if (s.size() < suf.size()) return false;
        for (size_t i = 0; i < suf.size(); ++i) {
            if (std::tolower((unsigned char)s[s.size() - suf.size() + i]) != std::tolower((unsigned char)suf[i])) return false;
        }
        return true;
    };
    if (ends_with_ci(out_path, ".mkv") || fmt_name == "mkv" || fmt_name == "matroska") {
        fmt_name = "matroska";
    } else if (ends_with_ci(out_path, ".mov") || fmt_name == "mov") {
        fmt_name = "mov";
    } else {
        fmt_name = "mp4";
    }
    const bool is_mkv = (fmt_name == "matroska");

    AVFormatContext* ofmt = nullptr;
    if (avformat_alloc_output_context2(&ofmt, nullptr, fmt_name.c_str(), out_path.c_str()) < 0 || !ofmt) {
        return false;
    }
    ofmt->strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
    // Preserve all VidClean provenance & custom container metadata across lip-sync resync remuxing
    if (ifmt->metadata) {
        av_dict_copy(&ofmt->metadata, ifmt->metadata, 0);
    }

    std::vector<int> stream_map(ifmt->nb_streams, -1);
    int out_idx = 0;
    for (unsigned i = 0; i < ifmt->nb_streams; ++i) {
        AVMediaType mt = ifmt->streams[i]->codecpar->codec_type;
        if (mt != AVMEDIA_TYPE_VIDEO && mt != AVMEDIA_TYPE_AUDIO) continue;
        AVStream* os = avformat_new_stream(ofmt, nullptr);
        if (!os) { avformat_free_context(ofmt); return false; }
        avcodec_parameters_copy(os->codecpar, ifmt->streams[i]->codecpar);
        os->codecpar->codec_tag = (!is_mkv && mt == AVMEDIA_TYPE_VIDEO && ifmt->streams[i]->codecpar->codec_id == AV_CODEC_ID_HEVC)
            ? MKTAG('h', 'v', 'c', '1')
            : 0;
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
    if (!is_mkv) {
        av_dict_set(&opts, "movflags", "+faststart+use_metadata_tags", 0);
    }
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

int64_t extract_audio_f32_tiered(
    const TieredMemoryBuffer& buf,
    double start_sec,
    double duration_sec,
    int sample_rate,
    float* out_pcm,
    int64_t max_samples
) {
    if (!buf.is_valid() || !out_pcm || max_samples <= 0 || sample_rate <= 0 || duration_sec <= 0.0) return 0;

    TieredAvFormat tav;
    if (!tav.open(buf)) return 0;
    AVFormatContext* fmt = tav.fmt;
    int ast_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (ast_idx < 0) return 0;

    AVStream* ast = fmt->streams[ast_idx];
    const AVCodec* acodec = avcodec_find_decoder(ast->codecpar->codec_id);
    if (!acodec) return 0;
    AVCodecContext* adec = avcodec_alloc_context3(acodec);
    avcodec_parameters_to_context(adec, ast->codecpar);
    if (avcodec_open2(adec, acodec, nullptr) < 0) {
        avcodec_free_context(&adec);
        return 0;
    }

    SwrContext* swr = nullptr;
    AVChannelLayout swr_in_layout{};
    av_channel_layout_copy(&swr_in_layout, &adec->ch_layout);
    int swr_in_fmt = adec->sample_fmt;
    int swr_in_rate = adec->sample_rate;
    AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
    swr_alloc_set_opts2(&swr, &mono, AV_SAMPLE_FMT_FLT, sample_rate,
                        &swr_in_layout, (AVSampleFormat)swr_in_fmt, swr_in_rate, 0, nullptr);
    if (!swr || swr_init(swr) < 0) {
        if (swr) swr_free(&swr);
        av_channel_layout_uninit(&swr_in_layout);
        avcodec_free_context(&adec);
        return 0;
    }

    int64_t seek_ts = (int64_t)(std::max(0.0, start_sec - 0.5) / av_q2d(ast->time_base));
    av_seek_frame(fmt, ast_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(adec);

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();
    std::vector<float> tmp(16384);
    int64_t total_written = 0;
    int64_t target_samples = std::min(max_samples, (int64_t)std::llround(duration_sec * sample_rate));

    while (total_written < target_samples && av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == ast_idx) {
            if (avcodec_send_packet(adec, pkt) == 0) {
                while (total_written < target_samples && avcodec_receive_frame(adec, fr) == 0) {
                    int64_t bts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
                    double t = ts_sec(bts, ast->time_base);
                    double fr_dur = (double)fr->nb_samples / (double)std::max(1, adec->sample_rate);
                    if (t + fr_dur < start_sec) continue;
                    if (t > start_sec + duration_sec + 0.1) {
                        av_packet_unref(pkt);
                        goto done_audio;
                    }
                    if (fr->nb_samples <= 0 || !fr->extended_data || !fr->extended_data[0] || fr->ch_layout.nb_channels <= 0 || fr->sample_rate <= 0) {
                        continue;
                    }
                    if (!swr || av_channel_layout_compare(&swr_in_layout, &fr->ch_layout) != 0 || fr->format != swr_in_fmt || fr->sample_rate != swr_in_rate) {
                        if (swr) swr_free(&swr);
                        av_channel_layout_uninit(&swr_in_layout);
                        av_channel_layout_copy(&swr_in_layout, &fr->ch_layout);
                        swr_in_fmt = fr->format;
                        swr_in_rate = fr->sample_rate;
                        if (swr_alloc_set_opts2(&swr, &mono, AV_SAMPLE_FMT_FLT, sample_rate,
                                                &swr_in_layout, (AVSampleFormat)swr_in_fmt, swr_in_rate, 0, nullptr) < 0
                            || !swr || swr_init(swr) < 0) {
                            if (swr) swr_free(&swr);
                            continue;
                        }
                    }
                    int max_out = swr_get_out_samples(swr, fr->nb_samples);
                    if (max_out <= 0) continue;
                    if (max_out > (int)tmp.size()) tmp.resize((size_t)max_out + 1024);
                    uint8_t* op = reinterpret_cast<uint8_t*>(tmp.data());
                    int n_out = swr_convert(swr, &op, max_out, (const uint8_t**)fr->extended_data, fr->nb_samples);
                    if (n_out > 0) {
                        int skip = 0;
                        if (t < start_sec) {
                            skip = std::min(n_out, (int)std::llround((start_sec - t) * sample_rate));
                        }
                        int take = std::min<int>(n_out - skip, (int)(target_samples - total_written));
                        if (take > 0) {
                            std::memcpy(out_pcm + total_written, tmp.data() + skip, (size_t)take * sizeof(float));
                            total_written += take;
                        }
                    }
                }
            }
        }
        av_packet_unref(pkt);
    }

done_audio:
    av_frame_free(&fr);
    av_packet_free(&pkt);
    av_channel_layout_uninit(&swr_in_layout);
    if (swr) swr_free(&swr);
    avcodec_free_context(&adec);
    return total_written;
}

int extract_video_bgr24_tiered(
    const TieredMemoryBuffer& buf,
    double start_sec,
    double duration_sec,
    double target_fps,
    int dst_w,
    int dst_h,
    int compute_gpu,
    uint8_t* out_bgr_buf,
    int max_frames
) {
    if (!buf.is_valid() || !out_bgr_buf || max_frames <= 0 || dst_w <= 0 || dst_h <= 0 || target_fps <= 0.0) return 0;

    TieredAvFormat tav;
    if (!tav.open(buf)) return 0;
    AVFormatContext* fmt = tav.fmt;
    int vst_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vst_idx < 0) return 0;

    AVStream* vst = fmt->streams[vst_idx];
    // For single/small thumbnail requests (/live-frame, /frame-at, /frame-strip), avoid spinning up
    // a new CUDA/CUVID hardware context every 2 seconds while a GPU scan or remaster is active on
    // the same GPU (prevents CUVID/CUDA context contention & segfaults). Still reads 100% from the
    // Tiered GPU VRAM / Host RAM buffer with zero disk I/O.
    const bool use_hw_cuda = (max_frames > 16);
    static std::mutex s_cuda_extract_mu;
    std::unique_lock<std::mutex> cuda_lk(s_cuda_extract_mu, std::defer_lock);
    if (use_hw_cuda) cuda_lk.lock();

    AVBufferRef* hw_dev_ctx = nullptr;
    if (use_hw_cuda) {
        AVDictionary* hw_opts = nullptr;
        av_dict_set(&hw_opts, "primary_ctx", "1", 0);
        std::string dev_str = std::to_string(compute_gpu);
        if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), hw_opts, 0) < 0) {
            av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0);
        }
        av_dict_free(&hw_opts);
    }

    const AVCodec* vcodec = avcodec_find_decoder(vst->codecpar->codec_id);
    AVCodecContext* vdec = avcodec_alloc_context3(vcodec);
    avcodec_parameters_to_context(vdec, vst->codecpar);
    if (!use_hw_cuda) {
        vdec->thread_count = 2;
    }
    if (hw_dev_ctx) {
        vdec->hw_device_ctx = av_buffer_ref(hw_dev_ctx);
        vdec->get_format = pick_cuda_fmt;
    }
    if (avcodec_open2(vdec, vcodec, nullptr) < 0) {
        avcodec_free_context(&vdec);
        if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);
        return 0;
    }

    int64_t seek_ts = (int64_t)(std::max(0.0, start_sec - 0.8) / av_q2d(vst->time_base));
    av_seek_frame(fmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(vdec);

    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();
    SwsContext* sws = nullptr;
    int sws_w = 0, sws_h = 0, sws_fmt = -1;
    int frames_written = 0;
    int target_n = std::min(max_frames, std::max(1, (int)std::floor(duration_sec * target_fps)));
    double step_sec = 1.0 / target_fps;
    double next_t = start_sec;
    size_t frame_bytes = (size_t)dst_w * (size_t)dst_h * 3;

    while (frames_written < target_n && av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vst_idx) {
            if (avcodec_send_packet(vdec, pkt) == 0) {
                while (frames_written < target_n && avcodec_receive_frame(vdec, fr) == 0) {
                    int64_t bts = (fr->best_effort_timestamp != AV_NOPTS_VALUE) ? fr->best_effort_timestamp : fr->pts;
                    double t = ts_sec(bts, vst->time_base);
                    if (t < next_t - 0.5 * step_sec) continue;
                    if (t > start_sec + duration_sec + 0.15) {
                        av_packet_unref(pkt);
                        goto done_video;
                    }
                    uint8_t* dst = out_bgr_buf + (size_t)frames_written * frame_bytes;
                    if (fr->format == AV_PIX_FMT_CUDA) {
                        if (nv12_vram_to_bgr24_resize(
                                fr->data[0], fr->linesize[0],
                                fr->data[1], fr->linesize[1],
                                fr->width, fr->height,
                                dst, dst_w, dst_h, compute_gpu)) {
                            frames_written++;
                            next_t = start_sec + (double)frames_written * step_sec;
                        }
                    } else if (fr->width > 0 && fr->height > 0) {
                        if (!sws || sws_w != fr->width || sws_h != fr->height || sws_fmt != fr->format) {
                            if (sws) sws_freeContext(sws);
                            sws = sws_getContext(
                                fr->width, fr->height, (AVPixelFormat)fr->format,
                                dst_w, dst_h, AV_PIX_FMT_BGR24,
                                SWS_BILINEAR, nullptr, nullptr, nullptr
                            );
                            sws_w = fr->width;
                            sws_h = fr->height;
                            sws_fmt = fr->format;
                        }
                        if (sws) {
                            uint8_t* dst_planes[4] = {dst, nullptr, nullptr, nullptr};
                            int dst_strides[4] = {dst_w * 3, 0, 0, 0};
                            sws_scale(sws, fr->data, fr->linesize, 0, fr->height, dst_planes, dst_strides);
                            frames_written++;
                            next_t = start_sec + (double)frames_written * step_sec;
                        }
                    }
                }
            }
        }
        av_packet_unref(pkt);
    }

done_video:
    if (sws) sws_freeContext(sws);
    av_frame_free(&fr);
    av_packet_free(&pkt);
    avcodec_free_context(&vdec);
    if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);
    return frames_written;
}

// ============================================================================
// Zero-MP4 Raw VRAM Evaluation Session (Test Bench: NVDEC -> Plugin Chain -> VRAM NV12)
// ============================================================================
namespace {

struct RawEvalSession {
    int64_t id = 0;
    int device_id = 0;
    int width = 0;
    int height = 0;
    int num_frames = 0;
    size_t frame_bytes = 0;
    std::vector<uint8_t*> d_taps_nv12;     // Tap 0 (Source) .. Tap N (Final) in GPU VRAM!
    std::vector<std::string> tap_labels;
};

std::mutex g_raw_eval_mu;
std::map<int64_t, RawEvalSession> g_raw_eval_sessions;
std::deque<int64_t> g_raw_eval_order;
std::atomic<int64_t> g_raw_eval_next_id{1};

void free_raw_eval_session(RawEvalSession& s) {
    if (!s.d_taps_nv12.empty()) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(s.device_id);
        for (auto*& ptr : s.d_taps_nv12) {
            if (ptr) { cudaFree(ptr); ptr = nullptr; }
        }
        s.d_taps_nv12.clear();
        if (prev_dev != s.device_id) cudaSetDevice(prev_dev);
    }
}

struct RawTapGrabCtx {
    RawEvalSession* sess = nullptr;
    int store_stride = 1;
    int alloc_frames = 0;
    int frames_processed = 0;
    int frames_stored = 0;
    size_t y_bytes = 0;
};

static void raw_eval_tap_grabber(
    void* user_data,
    int tap_index,
    const char* /*tap_label*/,
    const VcGpuFrameView* video_sample,
    const VcGpuAudioView* /*audio_sample*/
) {
    auto* ctx = static_cast<RawTapGrabCtx*>(user_data);
    if (!ctx || !ctx->sess || !video_sample || !video_sample->d_y) return;
    if ((ctx->frames_processed % ctx->store_stride) != 0 || ctx->frames_stored >= ctx->alloc_frames) return;
    if (tap_index < 0 || tap_index >= (int)ctx->sess->d_taps_nv12.size()) return;
    uint8_t* dst = ctx->sess->d_taps_nv12[(size_t)tap_index] + (size_t)ctx->frames_stored * ctx->sess->frame_bytes;
    int w = ctx->sess->width;
    int h = ctx->sess->height;
    cudaMemcpy2DAsync(dst, w, video_sample->d_y, video_sample->y_stride, w, h, cudaMemcpyDeviceToDevice, 0);
    if (video_sample->d_uv) {
        cudaMemcpy2DAsync(dst + ctx->y_bytes, w, video_sample->d_uv, video_sample->uv_stride, w, h / 2, cudaMemcpyDeviceToDevice, 0);
    }
}

} // namespace

RawEvalResult eval_raw_vram_clip(
    const TieredMemoryBuffer& src_buf,
    double start_sec,
    double duration_sec,
    const std::string& plugin_chain_json,
    int compute_gpu,
    int max_stored_frames
) {
    auto t0 = std::chrono::steady_clock::now();
    RawEvalResult res;
    if (!src_buf.is_valid() || duration_sec <= 0.05) {
        throw std::runtime_error("eval_raw_vram_clip: invalid source buffer or duration");
    }

    TieredAvFormat in_tav;
    if (!in_tav.open(src_buf)) {
        throw std::runtime_error("eval_raw_vram_clip: failed to open TieredMemoryBuffer");
    }
    AVFormatContext* ifmt = in_tav.fmt;
    int vst_idx = av_find_best_stream(ifmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vst_idx < 0) throw std::runtime_error("eval_raw_vram_clip: no video stream");

    AVStream* in_vst = ifmt->streams[vst_idx];
    int width = in_vst->codecpar->width;
    int height = in_vst->codecpar->height;
    AVRational src_fps_r = (in_vst->avg_frame_rate.num > 0 && in_vst->avg_frame_rate.den > 0)
        ? in_vst->avg_frame_rate
        : AVRational{30000, 1001};
    double src_fps = av_q2d(src_fps_r);
    if (src_fps < 1.0 || src_fps > 240.0) src_fps = 29.97;

    // Bind FFmpeg NVDEC to the exact CUDA Runtime primary context
    AVBufferRef* hw_dev_ctx = nullptr;
    std::string dev_str = std::to_string(compute_gpu);
    {
        CudaNv12RepairEngine ctx_init(compute_gpu);
        (void)ctx_init;
    }
    constexpr int kAvCudaUseCurrentContext = (1 << 1);
    if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, kAvCudaUseCurrentContext) < 0) {
        if (av_hwdevice_ctx_create(&hw_dev_ctx, AV_HWDEVICE_TYPE_CUDA, dev_str.c_str(), nullptr, 0) < 0) {
            throw std::runtime_error("eval_raw_vram_clip: failed to create CUDA hwdevice");
        }
    }

    const AVCodec* dec_codec = avcodec_find_decoder(in_vst->codecpar->codec_id);
    if (!dec_codec) {
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("eval_raw_vram_clip: decoder not found");
    }
    AVCodecContext* vdec = avcodec_alloc_context3(dec_codec);
    avcodec_parameters_to_context(vdec, in_vst->codecpar);
    vdec->hw_device_ctx = av_buffer_ref(hw_dev_ctx);
    vdec->get_format = pick_cuda_fmt;
    vdec->thread_count = 1;
    if (avcodec_open2(vdec, dec_codec, nullptr) < 0) {
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("eval_raw_vram_clip: failed to open NVDEC decoder");
    }

    auto& pmgr = PluginManager::instance();
    pmgr.discover_plugins();
    auto chain_steps = pmgr.parse_chain_json(plugin_chain_json);
    bool passthrough = chain_steps.empty();
    std::unique_ptr<PluginChainRunner> plugin_runner;
    if (!passthrough) {
        plugin_runner = std::make_unique<PluginChainRunner>(compute_gpu, chain_steps);
        if (!plugin_runner->ok()) {
            std::string err = plugin_runner->error();
            avcodec_free_context(&vdec);
            av_buffer_unref(&hw_dev_ctx);
            throw std::runtime_error("eval_raw_vram_clip: " + err);
        }
    }

    int est_frames = std::max(1, (int)std::ceil(duration_sec * src_fps) + 4);
    int cap_frames = std::max(16, std::min(max_stored_frames, 900));
    int store_stride = std::max(1, (est_frames + cap_frames - 1) / cap_frames);
    int alloc_frames = std::min(cap_frames, (est_frames / store_stride) + 8);

    size_t y_bytes = (size_t)width * (size_t)height;
    size_t uv_bytes = (size_t)width * (size_t)(height / 2);
    size_t frame_bytes = y_bytes + uv_bytes;

    // Free old raw eval sessions BEFORE allocating so we never crowd VRAM (keep at most 1 previous)
    {
        std::lock_guard<std::mutex> lk(g_raw_eval_mu);
        while (g_raw_eval_order.size() >= 2) {
            int64_t old_id = g_raw_eval_order.front();
            g_raw_eval_order.pop_front();
            auto it = g_raw_eval_sessions.find(old_id);
            if (it != g_raw_eval_sessions.end()) {
                free_raw_eval_session(it->second);
                g_raw_eval_sessions.erase(it);
            }
        }
    }

    cudaSetDevice(compute_gpu);
    RawEvalSession sess;
    sess.id = g_raw_eval_next_id.fetch_add(1);
    sess.device_id = compute_gpu;
    sess.width = width;
    sess.height = height;
    sess.frame_bytes = frame_bytes;
    sess.tap_labels = plugin_runner ? plugin_runner->tap_labels() : std::vector<std::string>{"Tap 0: Source"};
    int num_taps = std::max(1, (int)sess.tap_labels.size());
    sess.d_taps_nv12.assign((size_t)num_taps, nullptr);

    // Cap per-session VRAM footprint cleanly so even a 6-plugin chain never OOMs (keep <= ~4 GiB total)
    size_t max_sess_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t per_frame_all_taps = (size_t)num_taps * frame_bytes;
    if (per_frame_all_taps > 0 && (size_t)alloc_frames * per_frame_all_taps > max_sess_bytes) {
        alloc_frames = std::max(16, (int)(max_sess_bytes / per_frame_all_taps));
        store_stride = std::max(store_stride, (est_frames + alloc_frames - 1) / alloc_frames);
    }

    bool alloc_ok = true;
    for (int ti = 0; ti < num_taps && alloc_ok; ++ti) {
        alloc_ok &= (cudaMalloc(&sess.d_taps_nv12[(size_t)ti], (size_t)alloc_frames * frame_bytes) == cudaSuccess);
    }

    uint8_t* d_tmp_nv12 = nullptr;
    if (alloc_ok) {
        alloc_ok &= (cudaMalloc(&d_tmp_nv12, frame_bytes) == cudaSuccess);
    }
    if (!alloc_ok) {
        free_raw_eval_session(sess);
        if (d_tmp_nv12) cudaFree(d_tmp_nv12);
        avcodec_free_context(&vdec);
        av_buffer_unref(&hw_dev_ctx);
        throw std::runtime_error("eval_raw_vram_clip: CUDA VRAM allocation failed");
    }

    RawTapGrabCtx tap_ctx;
    tap_ctx.sess = &sess;
    tap_ctx.store_stride = store_stride;
    tap_ctx.alloc_frames = alloc_frames;
    tap_ctx.y_bytes = y_bytes;
    if (plugin_runner) {
        plugin_runner->set_tap_callback(&raw_eval_tap_grabber, &tap_ctx);
    }

    auto advance_counters = [&]() {
        if ((tap_ctx.frames_processed % store_stride) == 0 && tap_ctx.frames_stored < alloc_frames) {
            tap_ctx.frames_stored++;
        }
        tap_ctx.frames_processed++;
    };

    double seg_s = std::max(0.0, start_sec);
    double seg_e = seg_s + duration_sec;
    int64_t seek_ts = (int64_t)(std::max(0.0, seg_s - 0.5) / av_q2d(in_vst->time_base));
    av_seek_frame(ifmt, vst_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(vdec);

    AVPacket* pkt = av_packet_alloc();
    AVFrame* dec_fr = av_frame_alloc();
    bool v_done = false;

    while (!v_done && av_read_frame(ifmt, pkt) >= 0) {
        if (pkt->stream_index == vst_idx) {
            if (avcodec_send_packet(vdec, pkt) == 0) {
                while (avcodec_receive_frame(vdec, dec_fr) == 0) {
                    int64_t bts = (dec_fr->best_effort_timestamp != AV_NOPTS_VALUE) ? dec_fr->best_effort_timestamp : dec_fr->pts;
                    double t = ts_sec(bts, in_vst->time_base);
                    if (t < seg_s) continue;
                    if (t > seg_e) { v_done = true; break; }
                    if (dec_fr->format != AV_PIX_FMT_CUDA) continue;

                    if (passthrough) {
                        if ((tap_ctx.frames_processed % store_stride) == 0 && tap_ctx.frames_stored < alloc_frames) {
                            uint8_t* dst = sess.d_taps_nv12[0] + (size_t)tap_ctx.frames_stored * frame_bytes;
                            cudaMemcpy2DAsync(dst, width, dec_fr->data[0], dec_fr->linesize[0], width, height, cudaMemcpyDeviceToDevice, 0);
                            cudaMemcpy2DAsync(dst + y_bytes, width, dec_fr->data[1], dec_fr->linesize[1], width, height / 2, cudaMemcpyDeviceToDevice, 0);
                        }
                        advance_counters();
                    } else {
                        double proc_pts = t;
                        int produced = plugin_runner->push_and_process_nv12_vram(
                            dec_fr->data[0], dec_fr->linesize[0],
                            dec_fr->data[1], dec_fr->linesize[1],
                            d_tmp_nv12, width,
                            d_tmp_nv12 + y_bytes, width,
                            width, height,
                            t,
                            tap_ctx.frames_processed,
                            &proc_pts
                        );
                        if (produced > 0) {
                            advance_counters();
                        }
                    }
                }
            }
        }
        av_packet_unref(pkt);
    }

    // Flush lookahead frames so EVERY decoded frame has exact 0-frame-aligned taps [Tap 0 .. Tap N]!
    if (plugin_runner && plugin_runner->needs_lookahead()) {
        while (true) {
            double flush_pts = seg_e;
            if (plugin_runner->flush_one_nv12_vram(
                    d_tmp_nv12, width,
                    d_tmp_nv12 + y_bytes, width,
                    &flush_pts) <= 0) {
                break;
            }
            advance_counters();
        }
    }
    if (plugin_runner) {
        plugin_runner->set_tap_callback(nullptr, nullptr);
    }

    cudaStreamSynchronize(0);
    cudaFree(d_tmp_nv12);
    av_frame_free(&dec_fr);
    av_packet_free(&pkt);
    avcodec_free_context(&vdec);
    if (hw_dev_ctx) av_buffer_unref(&hw_dev_ctx);

    int frames_processed = tap_ctx.frames_processed;
    int frames_stored = tap_ctx.frames_stored;
    sess.num_frames = frames_stored;
    double elapsed = std::max(0.001, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    res.raw_session_id = sess.id;
    res.width = width;
    res.height = height;
    res.frames_processed = frames_processed;
    res.frames_stored = frames_stored;
    res.store_stride = store_stride;
    res.source_fps = src_fps;
    res.stored_fps = src_fps / (double)store_stride;
    res.elapsed_sec = elapsed;
    res.fps = (double)frames_processed / elapsed;
    {
        nlohmann::json taps_j = nlohmann::json::array();
        for (int ti = 0; ti < (int)sess.tap_labels.size(); ++ti) {
            taps_j.push_back({{"index", ti}, {"label", sess.tap_labels[(size_t)ti]}});
        }
        res.taps_json = taps_j.dump();
    }
    if (plugin_runner) {
        res.total_pixels_modified = plugin_runner->total_pixels_modified();
        nlohmann::json tarr = nlohmann::json::array();
        for (const auto& pt : plugin_runner->telemetry()) {
            tarr.push_back({
                {"id", pt.id},
                {"version", pt.version},
                {"frames_processed", pt.frames_processed},
                {"total_pixels_modified", pt.total_pixels_modified},
                {"mean_primary_metric", pt.mean_primary_metric},
                {"notes", pt.last_notes},
            });
        }
        res.plugin_telemetry_json = tarr.dump();
    }

    {
        std::lock_guard<std::mutex> lk(g_raw_eval_mu);
        g_raw_eval_sessions[sess.id] = std::move(sess);
        g_raw_eval_order.push_back(res.raw_session_id);
    }
    return res;
}

bool eval_raw_vram_get_tap_frame_bgr(
    int64_t raw_session_id,
    int tap_idx,
    int frame_idx,
    int dst_w,
    int dst_h,
    uint8_t* h_bgr_dst
) {
    if (!h_bgr_dst || dst_w <= 0 || dst_h <= 0) return false;
    int device_id = 0, width = 0, height = 0, num_frames = 0;
    size_t frame_bytes = 0;
    const uint8_t* tap_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_raw_eval_mu);
        auto it = g_raw_eval_sessions.find(raw_session_id);
        if (it == g_raw_eval_sessions.end() || it->second.num_frames <= 0 || it->second.d_taps_nv12.empty()) {
            return false;
        }
        const auto& s = it->second;
        int nt = (int)s.d_taps_nv12.size();
        int ti = (tap_idx < 0) ? (nt - 1) : std::max(0, std::min(nt - 1, tap_idx));
        tap_ptr = s.d_taps_nv12[(size_t)ti];
        device_id = s.device_id;
        width = s.width;
        height = s.height;
        num_frames = s.num_frames;
        frame_bytes = s.frame_bytes;
    }
    if (!tap_ptr) return false;
    int idx = std::max(0, std::min(num_frames - 1, frame_idx));
    const uint8_t* base = tap_ptr + (size_t)idx * frame_bytes;
    size_t y_bytes = (size_t)width * (size_t)height;
    return nv12_vram_to_bgr24_resize(
        base, width,
        base + y_bytes, width,
        width, height,
        h_bgr_dst, dst_w, dst_h,
        device_id
    );
}

bool eval_raw_vram_get_frame_bgr(
    int64_t raw_session_id,
    int frame_idx,
    bool is_proc,
    int dst_w,
    int dst_h,
    uint8_t* h_bgr_dst
) {
    return eval_raw_vram_get_tap_frame_bgr(raw_session_id, is_proc ? -1 : 0, frame_idx, dst_w, dst_h, h_bgr_dst);
}

void eval_raw_vram_release(int64_t raw_session_id) {
    std::lock_guard<std::mutex> lk(g_raw_eval_mu);
    auto it = g_raw_eval_sessions.find(raw_session_id);
    if (it != g_raw_eval_sessions.end()) {
        free_raw_eval_session(it->second);
        g_raw_eval_sessions.erase(it);
    }
}

void eval_raw_vram_release_all() {
    std::lock_guard<std::mutex> lk(g_raw_eval_mu);
    for (auto& kv : g_raw_eval_sessions) {
        free_raw_eval_session(kv.second);
    }
    g_raw_eval_sessions.clear();
    g_raw_eval_order.clear();
}

std::string get_live_remaster_taps_json() {
    std::lock_guard<std::mutex> lk(g_live_preview.mu);
    nlohmann::json arr = nlohmann::json::array();
    bool fresh = g_live_preview.valid &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - g_live_preview.updated_at).count() <= 15.0;
    if (fresh) {
        for (size_t i = 0; i < g_live_preview.taps.size(); ++i) {
            arr.push_back({{"index", (int)i}, {"label", g_live_preview.taps[i].label}});
        }
    }
    return nlohmann::json({
        {"valid", fresh && !arr.empty()},
        {"pts_sec", fresh ? g_live_preview.pts_sec : 0.0},
        {"taps", arr},
    }).dump();
}

bool get_live_remaster_tap_frame_bgr(int tap_idx, uint8_t* h_bgr_dst, int dst_w, int dst_h, double* out_pts_sec) {
    if (!h_bgr_dst || dst_w != kLivePrevW || dst_h != kLivePrevH) return false;
    std::lock_guard<std::mutex> lk(g_live_preview.mu);
    if (!g_live_preview.valid || g_live_preview.taps.empty()) return false;
    auto age = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_live_preview.updated_at).count();
    if (age > 15.0) return false;
    int nt = (int)g_live_preview.taps.size();
    int ti = (tap_idx < 0) ? (nt - 1) : std::max(0, std::min(nt - 1, tap_idx));
    const auto& bgr = g_live_preview.taps[(size_t)ti].bgr;
    if (bgr.size() != (size_t)kLivePrevW * kLivePrevH * 3) return false;
    std::memcpy(h_bgr_dst, bgr.data(), bgr.size());
    if (out_pts_sec) *out_pts_sec = g_live_preview.pts_sec;
    return true;
}

bool get_live_remaster_frame_bgr(uint8_t* h_bgr_dst, int dst_w, int dst_h, double* out_pts_sec) {
    return get_live_remaster_tap_frame_bgr(-1, h_bgr_dst, dst_w, dst_h, out_pts_sec);
}

} // namespace vidclean
