#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct AVFormatContext;
struct AVIOContext;

namespace vidclean {

enum class MemoryTier : int {
    NONE = 0,
    GPU_VRAM = 1,
    HOST_RAM = 2,
    DISK_FALLBACK = 3
};

inline const char* memory_tier_name(MemoryTier t) {
    switch (t) {
        case MemoryTier::GPU_VRAM: return "gpu_vram";
        case MemoryTier::HOST_RAM: return "host_ram";
        case MemoryTier::DISK_FALLBACK: return "disk_fallback";
        default: return "none";
    }
}

// 3-Tier GPU-First Memory Buffer:
//   Tier 1: GPU VRAM (cudaMalloc on Tesla P40 with most free VRAM, keeping >= 4 GiB headroom)
//   Tier 2: Host RAM (if VRAM is full, keeping >= 3 GiB host headroom)
//   Tier 3: Direct Disk read-only fallback (only if both VRAM and Host RAM are exhausted)
class TieredMemoryBuffer {
public:
    TieredMemoryBuffer() = default;
    ~TieredMemoryBuffer();

    TieredMemoryBuffer(const TieredMemoryBuffer&) = delete;
    TieredMemoryBuffer& operator=(const TieredMemoryBuffer&) = delete;

    // Read a source file from disk ONCE into the highest available memory tier.
    // prefer_storage_gpu = -1 auto-selects the GPU with the most free VRAM (preferring secondary GPUs
    // when available so GPU 0 stays free for NVDEC/compute).
    bool ingest_from_file(const std::string& file_path, int prefer_storage_gpu = -1);

    // Store an already-encoded in-memory bitstream (e.g., NVENC remastered output) into the highest
    // available memory tier (Tier 1 GPU VRAM -> Tier 2 Host RAM -> Tier 3 Disk spill).
    bool ingest_from_memory(const uint8_t* data, size_t size, const std::string& label, int prefer_storage_gpu = -1);

    // Store a 64-bit chunked in-memory bitstream (supports >2 GiB / 4-10+ GB full-length movies with
    // zero realloc spikes!) into Tier 1 GPU VRAM -> Tier 2 Host RAM -> Tier 3 Disk spill.
    bool ingest_from_chunks(const std::vector<std::vector<uint8_t>>& chunks, size_t total_size, const std::string& label, int prefer_storage_gpu = -1);

    // Flush the entire buffer to disk ONCE (sequential 16 MiB chunks).
    bool flush_to_file(const std::string& out_path) const;

    // Random-access read from whichever tier holds the buffer (thread-safe).
    int64_t read_at(int64_t offset, uint8_t* dst, int64_t nbytes) const;

    MemoryTier tier() const { return tier_; }
    int gpu_device() const { return gpu_device_; }
    int64_t size_bytes() const { return size_bytes_; }
    const std::string& source_path() const { return source_path_; }
    double ingest_elapsed_sec() const { return ingest_elapsed_sec_; }
    bool is_valid() const { return tier_ != MemoryTier::NONE && size_bytes_ > 0; }

private:
    void release();

    MemoryTier tier_ = MemoryTier::NONE;
    int gpu_device_ = -1;
    int64_t size_bytes_ = 0;
    std::string source_path_;
    double ingest_elapsed_sec_ = 0.0;

    uint8_t* d_vram_ptr_ = nullptr; // Tier 1: GPU VRAM
    std::vector<uint8_t> host_buf_; // Tier 2: Host RAM
    int disk_fd_ = -1;              // Tier 3: Read-only disk fd
};

// RAII wrapper for an FFmpeg AVFormatContext reading directly from a TieredMemoryBuffer
// via custom AVIOContext (zero disk reads when buffer is in GPU_VRAM or HOST_RAM!).
struct TieredAvFormat {
    AVFormatContext* fmt = nullptr;
    AVIOContext* avio = nullptr;
    void* state = nullptr;

    ~TieredAvFormat();
    TieredAvFormat() = default;
    TieredAvFormat(const TieredAvFormat&) = delete;
    TieredAvFormat& operator=(const TieredAvFormat&) = delete;

    bool open(const TieredMemoryBuffer& buf);
    void close();
};

// Process-wide thread-safe registry of resident TieredMemoryBuffers (deduplicated by path).
class TieredVideoStore {
public:
    static TieredVideoStore& instance();

    int64_t ingest_file(const std::string& path, int prefer_storage_gpu = -1);
    int64_t store_memory(const uint8_t* data, size_t size, const std::string& label, int prefer_storage_gpu = -1);
    int64_t store_chunks(const std::vector<std::vector<uint8_t>>& chunks, size_t total_size, const std::string& label, int prefer_storage_gpu = -1);
    std::shared_ptr<TieredMemoryBuffer> get(int64_t handle);
    std::vector<std::pair<int64_t, std::shared_ptr<TieredMemoryBuffer>>> snapshot_all();
    bool release(int64_t handle);
    void release_all();

private:
    std::mutex mu_;
    int64_t next_handle_ = 1;
    std::unordered_map<int64_t, std::shared_ptr<TieredMemoryBuffer>> by_handle_;
    std::unordered_map<std::string, int64_t> by_path_;
};

} // namespace vidclean
