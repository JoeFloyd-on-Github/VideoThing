#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vidclean {

class TieredMemoryBuffer;

struct RemasterOptions {
    bool enable_decomb = true;      // Motion-adaptive ELA decombing in GPU VRAM
    bool enable_deblock = true;     // Adaptive 8x8 block-boundary deblocking in GPU VRAM
    int target_bitrate_kbps = 0;    // 0 = auto-match source video bitrate
    int compute_gpu = 0;            // GPU for NVDEC + CUDA repair + NVENC
    int prefer_storage_gpu = -1;    // GPU for output TieredMemoryBuffer (-1 = auto)
    std::string output_label = "remastered.mp4";
};

struct RemasterResult {
    int64_t output_handle = -1;
    std::string output_tier = "none";
    int output_gpu = -1;
    int64_t output_bytes = 0;
    int64_t frames_encoded = 0;
    double output_duration_sec = 0.0;
    double elapsed_sec = 0.0;
    double fps = 0.0;
    std::string backend = "nvdec_cuda_repair_nvenc_vram";
};

// CUDA NV12 surface artifact-repair wrapper (operates directly on GPU VRAM NV12 planes!)
class CudaNv12RepairEngine {
public:
    explicit CudaNv12RepairEngine(int device_id = 0);
    ~CudaNv12RepairEngine();

    CudaNv12RepairEngine(const CudaNv12RepairEngine&) = delete;
    CudaNv12RepairEngine& operator=(const CudaNv12RepairEngine&) = delete;

    void reset_temporal();

    // Process one NV12 frame purely in GPU VRAM:
    //   src_y/src_uv (NVDEC device ptrs) -> dst_y/dst_uv (NVENC device ptrs)
    bool process_nv12_vram(
        const uint8_t* src_y, int src_y_stride,
        const uint8_t* src_uv, int src_uv_stride,
        uint8_t* dst_y, int dst_y_stride,
        uint8_t* dst_uv, int dst_uv_stride,
        int width, int height,
        bool enable_decomb,
        bool enable_deblock
    );

private:
    int device_id_ = 0;
    uint8_t* d_prev_y_ = nullptr;
    size_t d_prev_y_cap_ = 0;
    bool has_prev_ = false;
};

// Fused Zero-Copy GPU Cut + Artifact Repair + NVENC Remaster:
// Reads kept show segments directly from `src_buf` (GPU VRAM), decodes via NVDEC into VRAM,
// runs custom CUDA NV12 decombing + deblocking in VRAM, encodes via h264_nvenc from VRAM,
// and stores the remastered MP4 into TieredVideoStore (Tier 1 VRAM -> Tier 2 RAM -> Tier 3 Disk).
RemasterResult remaster_tiered_segments(
    const TieredMemoryBuffer& src_buf,
    const std::vector<std::pair<double, double>>& keep_segments,
    const RemasterOptions& opts
);

// Flush a resident TieredMemoryBuffer to disk ONCE, optionally applying a lossless
// audio-packet timestamp shift (`audio_offset_ms`) in memory when |audio_offset_ms| >= 15 ms.
bool flush_tiered_with_resync(
    const TieredMemoryBuffer& buf,
    const std::string& out_path,
    double audio_offset_ms = 0.0
);

} // namespace vidclean
