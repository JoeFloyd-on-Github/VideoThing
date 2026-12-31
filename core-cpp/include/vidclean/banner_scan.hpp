#pragma once

#include <string>
#include <utility>
#include <vector>

namespace vidclean {

class TieredMemoryBuffer;

// GPU-VRAM Edge-Rail Transient Banner Scanner (single window):
// Decodes up to 60 evenly-spaced frames across [start_sec, start_sec + duration_sec]
// via NVDEC directly into GPU VRAM, computes 360p lower-third Sobel gradients,
// sliding-window temporal persistence, ON-vs-OFF differential gating, and 1D horizontal
// edge-rail silhouette extraction — all on GPU `compute_gpu`.
// Writes `mask_<tag>.bin`, `gx_<tag>.bin`, `gy_<tag>.bin` into `out_dir` when a
// banner is detected, and returns a JSON string describing the detection + BugHint.
std::string scan_banner_hint_tiered(
    const TieredMemoryBuffer& buf,
    double start_sec,
    double duration_sec,
    const std::string& out_dir,
    int compute_gpu = 0,
    const std::string& file_tag = "banner"
);

// Full-Movie GPU-VRAM Banner Finder:
// Sweeps kept show segments at ~4s intervals directly on GPU 0 (NVDEC -> 360p Sobel
// center-50% lower-third horizontal rail density), selects up to `max_candidates`
// strongest non-overlapping spike timestamps (>= 45s apart), and verifies each
// 16-second window with `scan_banner_hint_tiered(...)`.
// Returns JSON: {"found_count", "candidates_checked", "elapsed_sec", "banners": [...]}.
std::string scan_movie_banners_tiered(
    const TieredMemoryBuffer& buf,
    const std::vector<std::pair<double, double>>& keep_segments,
    const std::string& out_dir,
    int compute_gpu = 0,
    int max_candidates = 12
);

} // namespace vidclean
