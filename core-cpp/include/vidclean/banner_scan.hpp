#pragma once

#include <string>

namespace vidclean {

class TieredMemoryBuffer;

// GPU-VRAM Edge-Rail Transient Banner Scanner:
// Decodes up to 60 evenly-spaced frames across [start_sec, start_sec + duration_sec]
// via NVDEC directly into GPU VRAM, computes 360p lower-third Sobel gradients,
// sliding-window temporal persistence, ON-vs-OFF differential gating, and 1D horizontal
// edge-rail silhouette extraction — all on GPU `compute_gpu` (only the tiny 640x137
// edge map crosses PCIe).
// Writes `mask_banner.bin`, `gx_banner.bin`, `gy_banner.bin` into `out_dir` when a
// banner is detected, and returns a JSON string describing the detection + BugHint.
std::string scan_banner_hint_tiered(
    const TieredMemoryBuffer& buf,
    double start_sec,
    double duration_sec,
    const std::string& out_dir,
    int compute_gpu = 0
);

} // namespace vidclean
