#pragma once

#include <string>

namespace vidclean {

class TieredMemoryBuffer;

// Run fast zero-disk bitstream syntax + container integrity + PTS discontinuity scan
// AND compute deterministic filename-independent `stream_uid` directly from a resident
// TieredMemoryBuffer in GPU VRAM / Host RAM.
// Returns JSON string with `stream_uid`, `stream_info`, `summary`, and `events`.
std::string scan_bitstream_syntax_tiered(const TieredMemoryBuffer& buf);

} // namespace vidclean
