#pragma once

#include "vidclean/tiered_memory.hpp"
#include <string>

namespace vidclean {

// Fast GPU-accelerated corner BUG template learner (replaces 45-80s CPU Sobel + Telea in logo_detect.py).
// Decodes native-resolution Y-plane corner crops directly from the VRAM-resident TieredMemoryBuffer
// in a single NVDEC/FFmpeg session, runs batched CUDA Sobel, pairwise cosine-cluster peeling,
// temporal median, batched GPU harmonic inpainting, and (s_map, cy_map) alpha fitting,
// and stores finished blobs directly into PluginManager's GPU VRAM Blob Pool (ZERO /tmp disk I/O!).
//
// Returns JSON:
// {
//   "ok": true,
//   "lib_version": "1.2.0",
//   "stream_key": "...",
//   "width": 1920, "height": 1080, "duration_sec": ...,
//   "samples_decoded": 48,
//   "elapsed_sec": 1.85,
//   "templates": [
//     {
//       "template_index": 0, "x": ..., "y": ..., "w": ..., "h": ...,
//       "alpha": 0.51, "deblendable": 1, "coverage_frac": 0.85,
//       "template_kind": "corner_bug", "lib_version": "1.2.0",
//       "mask_vram_key": "tpl:...:0:mask",
//       "gx_vram_key": "tpl:...:0:gx",
//       "gy_vram_key": "tpl:...:0:gy",
//       "s_vram_key": "tpl:...:0:s",
//       "cy_vram_key": "tpl:...:0:cy"
//     }
//   ]
// }
std::string learn_corner_templates_vram_json(
    const TieredMemoryBuffer& buf,
    const std::string& stream_key,
    const std::string& approved_boxes_json,
    int compute_gpu = 0,
    int num_samples = 48
);

} // namespace vidclean
