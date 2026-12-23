#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Ingest a source media file from disk ONCE into the 3-Tier GPU-First Store
// (Tier 1: GPU VRAM -> Tier 2: Host RAM -> Tier 3: Disk fallback).
// Returns handle > 0 on success, or -1 on failure. Deduplicates by path.
int64_t vidclean_ingest_file(const char* path, int prefer_storage_gpu);

// Return JSON metadata for a resident buffer handle (caller must free with vidclean_free_string).
char* vidclean_get_buffer_info(int64_t handle);

// Release a resident buffer from GPU VRAM / Host RAM. Returns 1 if released, 0 if not found.
int vidclean_release_buffer(int64_t handle);

// Run Zero-Copy NVDEC -> CUDA commercial detection directly from a resident TieredMemoryBuffer
// (zero disk reads!). Returns JSON string (caller must free with vidclean_free_string).
char* vidclean_comdetect_handle(int64_t handle, int compute_gpu);

// Free a JSON string allocated by libvidclean_core.so.
void vidclean_free_string(char* ptr);

#ifdef __cplusplus
}
#endif
