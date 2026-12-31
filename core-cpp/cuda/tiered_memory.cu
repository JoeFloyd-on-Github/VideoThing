#include "vidclean/tiered_memory.hpp"

#include <cuda_runtime.h>
extern "C" {
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
}

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace vidclean {

namespace {

constexpr size_t kGpuHeadroomBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // 4 GiB reserved for compute/NVDEC
constexpr size_t kHostHeadroomBytes = 3ULL * 1024ULL * 1024ULL * 1024ULL; // 3 GiB reserved for OS/Python
constexpr size_t kIngestChunkBytes = 16ULL * 1024ULL * 1024ULL;           // 16 MiB pinned staging chunk
constexpr int kAvioBufBytes = 64 * 1024;                                  // 64 KiB FFmpeg AVIO window
constexpr int64_t kVramCacheBlockBytes = 512 * 1024;                      // 512 KiB aligned PCIe read page
constexpr int kVramCacheSlots = 32;                                       // 16 MiB per-stream lazy LRU cache

size_t get_host_mem_available_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            size_t kb = 0;
            iss >> kb;
            return kb * 1024ULL;
        }
    }
    return 0;
}

int pick_storage_gpu(size_t needed_bytes, int prefer_gpu) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    auto check_gpu = [&](int dev, size_t& out_free) -> bool {
        if (dev < 0 || dev >= count) return false;
        if (cudaSetDevice(dev) != cudaSuccess) return false;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
        out_free = free_b;
        return free_b >= needed_bytes + kGpuHeadroomBytes;
    };

    int chosen = -1;
    if (prefer_gpu >= 0 && prefer_gpu < count) {
        size_t fb = 0;
        if (check_gpu(prefer_gpu, fb)) chosen = prefer_gpu;
    }
    if (chosen < 0) {
        size_t best_free = 0;
        // Prefer secondary GPUs (1..count-1) on ties so GPU 0 stays maximally free for NVDEC/compute
        for (int dev = count - 1; dev >= 0; --dev) {
            size_t fb = 0;
            if (check_gpu(dev, fb) && fb > best_free) {
                best_free = fb;
                chosen = dev;
            }
        }
    }

    cudaSetDevice(prev_dev);
    return chosen;
}

struct AvioCacheSlot {
    int64_t block_idx = -1;
    int64_t valid_len = 0;
    uint64_t last_used = 0;
    std::vector<uint8_t> data;
};

struct AvioReadState {
    const TieredMemoryBuffer* buf = nullptr;
    int64_t pos = 0;
    uint64_t clock = 0;
    AvioCacheSlot cache[kVramCacheSlots];

    const AvioCacheSlot* fetch_block(int64_t bidx) {
        // Fast hit check
        for (int i = 0; i < kVramCacheSlots; ++i) {
            if (cache[i].block_idx == bidx && cache[i].valid_len > 0) {
                cache[i].last_used = ++clock;
                return &cache[i];
            }
        }
        // Evict LRU slot (prefer unused slot first)
        int victim = 0;
        uint64_t best_ts = UINT64_MAX;
        for (int i = 0; i < kVramCacheSlots; ++i) {
            if (cache[i].block_idx < 0) {
                victim = i;
                break;
            }
            if (cache[i].last_used < best_ts) {
                best_ts = cache[i].last_used;
                victim = i;
            }
        }
        auto& slot = cache[victim];
        if ((int64_t)slot.data.size() < kVramCacheBlockBytes) {
            slot.data.resize((size_t)kVramCacheBlockBytes);
        }
        int64_t blk_off = bidx * kVramCacheBlockBytes;
        int64_t want = std::min<int64_t>(kVramCacheBlockBytes, buf->size_bytes() - blk_off);
        if (want <= 0) return nullptr;
        int64_t got = buf->read_at(blk_off, slot.data.data(), want);
        if (got <= 0) return nullptr;
        slot.block_idx = bidx;
        slot.valid_len = got;
        slot.last_used = ++clock;
        return &slot;
    }
};

int avio_read_cb(void* opaque, uint8_t* dst, int buf_size) {
    auto* st = static_cast<AvioReadState*>(opaque);
    if (!st || !st->buf || buf_size <= 0) return AVERROR_EOF;
    int64_t rem = st->buf->size_bytes() - st->pos;
    if (rem <= 0) return AVERROR_EOF;
    int64_t to_read = std::min<int64_t>(rem, buf_size);

    // For GPU_VRAM buffers, serve through the 32-slot x 512 KiB LRU host page cache so
    // interleaved MP4 audio/video packet seeks hit RAM instead of thrashing PCIe cudaMemcpy!
    if (st->buf->tier() == MemoryTier::GPU_VRAM) {
        int64_t copied = 0;
        while (copied < to_read) {
            int64_t cur = st->pos + copied;
            int64_t bidx = cur / kVramCacheBlockBytes;
            int64_t boff = cur % kVramCacheBlockBytes;
            const AvioCacheSlot* slot = st->fetch_block(bidx);
            if (!slot || boff >= slot->valid_len) break;
            int64_t avail = slot->valid_len - boff;
            int64_t chunk = std::min(to_read - copied, avail);
            std::memcpy(dst + copied, slot->data.data() + boff, (size_t)chunk);
            copied += chunk;
        }
        if (copied <= 0) return AVERROR_EOF;
        st->pos += copied;
        return (int)copied;
    }

    int64_t got = st->buf->read_at(st->pos, dst, to_read);
    if (got <= 0) return AVERROR_EOF;
    st->pos += got;
    return (int)got;
}

int64_t avio_seek_cb(void* opaque, int64_t offset, int whence) {
    auto* st = static_cast<AvioReadState*>(opaque);
    if (!st || !st->buf) return -1;
    if (whence == AVSEEK_SIZE) return st->buf->size_bytes();
    int64_t next = st->pos;
    if (whence == SEEK_SET) next = offset;
    else if (whence == SEEK_CUR) next = st->pos + offset;
    else if (whence == SEEK_END) next = st->buf->size_bytes() + offset;
    else return -1;
    if (next < 0 || next > st->buf->size_bytes()) return -1;
    st->pos = next;
    return st->pos;
}

} // namespace

TieredMemoryBuffer::~TieredMemoryBuffer() {
    release();
}

void TieredMemoryBuffer::release() {
    if (d_vram_ptr_) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        if (gpu_device_ >= 0) cudaSetDevice(gpu_device_);
        cudaFree(d_vram_ptr_);
        cudaSetDevice(prev_dev);
        d_vram_ptr_ = nullptr;
    }
    host_buf_.clear();
    host_buf_.shrink_to_fit();
    if (disk_fd_ >= 0) {
        ::close(disk_fd_);
        disk_fd_ = -1;
    }
    tier_ = MemoryTier::NONE;
    gpu_device_ = -1;
    size_bytes_ = 0;
}

bool TieredMemoryBuffer::ingest_from_file(const std::string& file_path, int prefer_storage_gpu) {
    release();
    auto t0 = std::chrono::steady_clock::now();

    struct stat st {};
    if (::stat(file_path.c_str(), &st) != 0 || st.st_size <= 0) {
        return false;
    }
    int64_t fsz = (int64_t)st.st_size;
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) return false;

    source_path_ = file_path;
    size_bytes_ = fsz;

    // === TIER 1: GPU VRAM ===
    int target_gpu = pick_storage_gpu((size_t)fsz, prefer_storage_gpu);
    if (target_gpu >= 0) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(target_gpu);
        uint8_t* d_ptr = nullptr;
        if (cudaMalloc(&d_ptr, (size_t)fsz) == cudaSuccess) {
            uint8_t* h_stage = nullptr;
            bool pinned = (cudaHostAlloc(&h_stage, kIngestChunkBytes, cudaHostAllocDefault) == cudaSuccess);
            std::vector<uint8_t> fallback_stage;
            if (!pinned) {
                fallback_stage.resize(kIngestChunkBytes);
                h_stage = fallback_stage.data();
            }

            int64_t off = 0;
            bool ok = true;
            while (off < fsz) {
                size_t want = (size_t)std::min<int64_t>((int64_t)kIngestChunkBytes, fsz - off);
                ssize_t rd = ::pread(fd, h_stage, want, off);
                if (rd <= 0) { ok = false; break; }
                if (cudaMemcpy(d_ptr + off, h_stage, (size_t)rd, cudaMemcpyHostToDevice) != cudaSuccess) {
                    ok = false;
                    break;
                }
                off += rd;
            }
            if (pinned) cudaFreeHost(h_stage);
            cudaSetDevice(prev_dev);

            if (ok && off == fsz) {
                ::close(fd);
                d_vram_ptr_ = d_ptr;
                gpu_device_ = target_gpu;
                tier_ = MemoryTier::GPU_VRAM;
                ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
            cudaSetDevice(target_gpu);
            cudaFree(d_ptr);
            cudaSetDevice(prev_dev);
        } else {
            cudaSetDevice(prev_dev);
        }
    }

    // === TIER 2: HOST RAM ===
    size_t host_avail = get_host_mem_available_bytes();
    if (host_avail >= (size_t)fsz + kHostHeadroomBytes) {
        try {
            host_buf_.resize((size_t)fsz);
            int64_t off = 0;
            bool ok = true;
            while (off < fsz) {
                size_t want = (size_t)std::min<int64_t>((int64_t)kIngestChunkBytes, fsz - off);
                ssize_t rd = ::pread(fd, host_buf_.data() + off, want, off);
                if (rd <= 0) { ok = false; break; }
                off += rd;
            }
            if (ok && off == fsz) {
                ::close(fd);
                tier_ = MemoryTier::HOST_RAM;
                ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
            host_buf_.clear();
            host_buf_.shrink_to_fit();
        } catch (...) {
            host_buf_.clear();
            host_buf_.shrink_to_fit();
        }
    }

    // === TIER 3: DISK FALLBACK (Last Resort) ===
    disk_fd_ = fd;
    tier_ = MemoryTier::DISK_FALLBACK;
    ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}
bool TieredMemoryBuffer::ingest_from_memory(
    const uint8_t* data,
    size_t size,
    const std::string& label,
    int prefer_storage_gpu
) {
    release();
    if (!data || size == 0) return false;
    auto t0 = std::chrono::steady_clock::now();
    source_path_ = label;
    size_bytes_ = (int64_t)size;

    // === TIER 1: GPU VRAM ===
    int target_gpu = pick_storage_gpu(size, prefer_storage_gpu);
    if (target_gpu >= 0) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(target_gpu);
        uint8_t* d_ptr = nullptr;
        if (cudaMalloc(&d_ptr, size) == cudaSuccess) {
            cudaError_t err = cudaMemcpy(d_ptr, data, size, cudaMemcpyHostToDevice);
            cudaSetDevice(prev_dev);
            if (err == cudaSuccess) {
                d_vram_ptr_ = d_ptr;
                gpu_device_ = target_gpu;
                tier_ = MemoryTier::GPU_VRAM;
                ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
            cudaSetDevice(target_gpu);
            cudaFree(d_ptr);
            cudaSetDevice(prev_dev);
        } else {
            cudaSetDevice(prev_dev);
        }
    }

    // === TIER 2: HOST RAM ===
    size_t host_avail = get_host_mem_available_bytes();
    if (host_avail >= size + kHostHeadroomBytes) {
        try {
            host_buf_.assign(data, data + size);
            tier_ = MemoryTier::HOST_RAM;
            ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return true;
        } catch (...) {
            host_buf_.clear();
            host_buf_.shrink_to_fit();
        }
    }

    // === TIER 3: DISK SPILL (Last Resort) ===
    std::string spill_path = "/tmp/vidclean_spill_" + std::to_string(::getpid()) + "_" +
                             std::to_string((uint64_t)this) + ".mp4";
    int fd = ::open(spill_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    ::unlink(spill_path.c_str()); // auto-deleted when fd closes
    size_t off = 0;
    while (off < size) {
        size_t want = std::min(kIngestChunkBytes, size - off);
        ssize_t wr = ::pwrite(fd, data + off, want, (off_t)off);
        if (wr <= 0) {
            ::close(fd);
            return false;
        }
        off += (size_t)wr;
    }
    disk_fd_ = fd;
    tier_ = MemoryTier::DISK_FALLBACK;
    ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool TieredMemoryBuffer::ingest_from_chunks(
    const std::vector<std::vector<uint8_t>>& chunks,
    size_t total_size,
    const std::string& label,
    int prefer_storage_gpu
) {
    release();
    if (chunks.empty() || total_size == 0) return false;
    auto t0 = std::chrono::steady_clock::now();
    source_path_ = label;
    size_bytes_ = (int64_t)total_size;

    // === TIER 1: GPU VRAM (64-bit size_t, zero 2 GiB cap!) ===
    int target_gpu = pick_storage_gpu(total_size, prefer_storage_gpu);
    if (target_gpu >= 0) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(target_gpu);
        uint8_t* d_ptr = nullptr;
        if (cudaMalloc(&d_ptr, total_size) == cudaSuccess) {
            size_t off = 0;
            bool ok = true;
            for (const auto& ch : chunks) {
                if (off >= total_size) break;
                size_t want = std::min(ch.size(), total_size - off);
                if (want == 0) continue;
                if (cudaMemcpy(d_ptr + off, ch.data(), want, cudaMemcpyHostToDevice) != cudaSuccess) {
                    ok = false;
                    break;
                }
                off += want;
            }
            cudaSetDevice(prev_dev);
            if (ok && off == total_size) {
                d_vram_ptr_ = d_ptr;
                gpu_device_ = target_gpu;
                tier_ = MemoryTier::GPU_VRAM;
                ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
            cudaSetDevice(target_gpu);
            cudaFree(d_ptr);
            cudaSetDevice(prev_dev);
        } else {
            cudaSetDevice(prev_dev);
        }
    }

    // === TIER 2: HOST RAM ===
    size_t host_avail = get_host_mem_available_bytes();
    if (host_avail >= total_size + kHostHeadroomBytes) {
        try {
            host_buf_.resize(total_size);
            size_t off = 0;
            for (const auto& ch : chunks) {
                if (off >= total_size) break;
                size_t want = std::min(ch.size(), total_size - off);
                if (want == 0) continue;
                std::memcpy(host_buf_.data() + off, ch.data(), want);
                off += want;
            }
            tier_ = MemoryTier::HOST_RAM;
            ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return true;
        } catch (...) {
            host_buf_.clear();
            host_buf_.shrink_to_fit();
        }
    }

    // === TIER 3: DISK SPILL (Last Resort) ===
    std::string spill_path = "/tmp/vidclean_spill_" + std::to_string(::getpid()) + "_" +
                             std::to_string((uint64_t)this) + ".mp4";
    int fd = ::open(spill_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    ::unlink(spill_path.c_str());
    size_t off = 0;
    for (const auto& ch : chunks) {
        if (off >= total_size) break;
        size_t want = std::min(ch.size(), total_size - off);
        size_t pos = 0;
        while (pos < want) {
            ssize_t wr = ::pwrite(fd, ch.data() + pos, want - pos, (off_t)(off + pos));
            if (wr <= 0) { ::close(fd); return false; }
            pos += (size_t)wr;
        }
        off += want;
    }
    disk_fd_ = fd;
    tier_ = MemoryTier::DISK_FALLBACK;
    ingest_elapsed_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool TieredMemoryBuffer::flush_to_file(const std::string& out_path) const {
    if (!is_valid()) return false;
    int fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    std::vector<uint8_t> chunk(kIngestChunkBytes);
    int64_t off = 0;
    bool ok = true;
    while (off < size_bytes_) {
        int64_t want = std::min<int64_t>((int64_t)kIngestChunkBytes, size_bytes_ - off);
        int64_t got = read_at(off, chunk.data(), want);
        if (got <= 0) { ok = false; break; }
        int64_t written = 0;
        while (written < got) {
            ssize_t wr = ::write(fd, chunk.data() + written, (size_t)(got - written));
            if (wr <= 0) { ok = false; break; }
            written += wr;
        }
        if (!ok) break;
        off += got;
    }
    ::close(fd);
    return ok && off == size_bytes_;
}

int64_t TieredMemoryBuffer::read_at(int64_t offset, uint8_t* dst, int64_t nbytes) const {
    if (!is_valid() || !dst || offset < 0 || offset >= size_bytes_ || nbytes <= 0) return 0;
    int64_t to_read = std::min(nbytes, size_bytes_ - offset);

    if (tier_ == MemoryTier::GPU_VRAM && d_vram_ptr_) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        if (prev_dev != gpu_device_) cudaSetDevice(gpu_device_);
        cudaError_t err = cudaMemcpy(dst, d_vram_ptr_ + offset, (size_t)to_read, cudaMemcpyDeviceToHost);
        if (prev_dev != gpu_device_) cudaSetDevice(prev_dev);
        return (err == cudaSuccess) ? to_read : -1;
    }
    if (tier_ == MemoryTier::HOST_RAM && !host_buf_.empty()) {
        std::memcpy(dst, host_buf_.data() + offset, (size_t)to_read);
        return to_read;
    }
    if (tier_ == MemoryTier::DISK_FALLBACK && disk_fd_ >= 0) {
        ssize_t rd = ::pread(disk_fd_, dst, (size_t)to_read, offset);
        return (rd > 0) ? (int64_t)rd : 0;
    }
    return 0;
}

TieredAvFormat::~TieredAvFormat() {
    close();
}

bool TieredAvFormat::open(const TieredMemoryBuffer& buf) {
    close();
    if (!buf.is_valid()) return false;

    uint8_t* io_buf = static_cast<uint8_t*>(av_malloc(kAvioBufBytes));
    if (!io_buf) return false;

    auto* st = new AvioReadState{&buf, 0};
    avio = avio_alloc_context(io_buf, kAvioBufBytes, 0, st, avio_read_cb, nullptr, avio_seek_cb);
    if (!avio) {
        av_free(io_buf);
        delete st;
        return false;
    }
    state = st;

    fmt = avformat_alloc_context();
    if (!fmt) {
        close();
        return false;
    }
    fmt->pb = avio;
    fmt->flags |= AVFMT_FLAG_CUSTOM_IO;

    if (avformat_open_input(&fmt, nullptr, nullptr, nullptr) < 0) {
        fmt = nullptr; // avformat_open_input frees fmt on failure
        close();
        return false;
    }
    if (avformat_find_stream_info(fmt, nullptr) < 0) {
        close();
        return false;
    }
    return true;
}

void TieredAvFormat::close() {
    if (fmt) {
        avformat_close_input(&fmt);
        fmt = nullptr;
    }
    if (avio) {
        if (avio->buffer) av_freep(&avio->buffer);
        avio_context_free(&avio);
        avio = nullptr;
    }
    if (state) {
        delete static_cast<AvioReadState*>(state);
        state = nullptr;
    }
}

TieredVideoStore& TieredVideoStore::instance() {
    static TieredVideoStore s;
    return s;
}

int64_t TieredVideoStore::ingest_file(const std::string& path, int prefer_storage_gpu) {
    struct stat st{};
    bool has_stat = (::stat(path.c_str(), &st) == 0);
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_path_.find(path);
        if (it != by_path_.end()) {
            auto bh = by_handle_.find(it->second);
            if (bh != by_handle_.end()) {
                // Invalidate cached VRAM buffer if the file on disk changed size!
                if (!has_stat || bh->second->size_bytes() == (int64_t)st.st_size) {
                    return it->second;
                }
                by_handle_.erase(bh);
            }
            by_path_.erase(it);
        }
    }
    auto buf = std::make_shared<TieredMemoryBuffer>();
    if (!buf->ingest_from_file(path, prefer_storage_gpu)) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(mu_);
    int64_t h = next_handle_++;
    by_handle_[h] = std::move(buf);
    by_path_[path] = h;
    return h;
}

int64_t TieredVideoStore::store_memory(
    const uint8_t* data,
    size_t size,
    const std::string& label,
    int prefer_storage_gpu
) {
    auto buf = std::make_shared<TieredMemoryBuffer>();
    if (!buf->ingest_from_memory(data, size, label, prefer_storage_gpu)) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(mu_);
    int64_t h = next_handle_++;
    by_handle_[h] = std::move(buf);
    return h;
}

int64_t TieredVideoStore::store_chunks(
    const std::vector<std::vector<uint8_t>>& chunks,
    size_t total_size,
    const std::string& label,
    int prefer_storage_gpu
) {
    auto buf = std::make_shared<TieredMemoryBuffer>();
    if (!buf->ingest_from_chunks(chunks, total_size, label, prefer_storage_gpu)) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(mu_);
    int64_t h = next_handle_++;
    by_handle_[h] = std::move(buf);
    return h;
}

std::shared_ptr<TieredMemoryBuffer> TieredVideoStore::get(int64_t handle) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_handle_.find(handle);
    return (it != by_handle_.end()) ? it->second : nullptr;
}

std::vector<std::pair<int64_t, std::shared_ptr<TieredMemoryBuffer>>> TieredVideoStore::snapshot_all() {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::pair<int64_t, std::shared_ptr<TieredMemoryBuffer>>> out;
    out.reserve(by_handle_.size());
    for (const auto& kv : by_handle_) {
        out.emplace_back(kv.first, kv.second);
    }
    return out;
}

bool TieredVideoStore::release(int64_t handle) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_handle_.find(handle);
    if (it == by_handle_.end()) return false;
    by_path_.erase(it->second->source_path());
    by_handle_.erase(it);
    return true;
}

void TieredVideoStore::release_all() {
    std::lock_guard<std::mutex> lk(mu_);
    by_handle_.clear();
    by_path_.clear();
}

} // namespace vidclean
