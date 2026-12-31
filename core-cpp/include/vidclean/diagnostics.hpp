#pragma once

#include <cstdint>
#include <string>

namespace vidclean {

class TieredMemoryBuffer;

// Run fast zero-disk bitstream syntax + container integrity + PTS discontinuity scan
// AND compute deterministic filename-independent `stream_uid` directly from a resident
// TieredMemoryBuffer in GPU VRAM / Host RAM.
// Returns JSON string with `stream_uid`, `stream_info`, `summary`, and `events`.
std::string scan_bitstream_syntax_tiered(const TieredMemoryBuffer& buf);

// Fast single-session multi-timestamp keyframe sampler: opens the container & decoder ONCE
// and grabs resized BGR24 frames at each requested timestamp (~1-2s for 64 samples vs ~75s!).
// Returns number of frames successfully decoded; `out_valid[i]` is 1 if timestamp `i` succeeded.
int sample_frames_bgr24_tiered(
    const TieredMemoryBuffer& buf,
    const double* timestamps_sec,
    int count,
    int dst_w,
    int dst_h,
    uint8_t* out_bgr,
    uint8_t* out_valid
);

} // namespace vidclean
