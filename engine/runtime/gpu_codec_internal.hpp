// SPDX-License-Identifier: Apache-2.0
// Internal shared workspace pool, descriptors, and device helpers for batched GPU block codecs.
// Pure native GPU, DuckDB, or vendor-specific headers; wave32/wave64 safe.
#pragma once

#include "runtime/gpu_zstd.hpp"
#include "tenzza_storage_api.h"
#include "runtime/gpu_compat.hpp"
#include "tenzza_tzdb_format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace tenzza::runtime::codec {

constexpr uint32_t kCodecBlockThreads = 64u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kCoopCopyThreshold = 256u;
constexpr uint32_t kPoolSlots = 6u;
constexpr uint32_t kFastSmemPageBytes = 16384u;
constexpr size_t kPoolMaxResidentStageBytes = 16ULL << 20; // 16 MiB resident cap per slot
constexpr size_t kPoolMaxResidentMetaBytes = 4ULL << 20;   // 4 MiB resident metadata cap per slot
constexpr size_t kSparseSrcGapThreshold = 1ULL << 20;      // 1 MiB max tolerated host H2D gap

constexpr uint32_t kValidIoFlags =
    static_cast<uint32_t>(TENZZA_CODEC_FLAG_SRC_DEVICE) |
    static_cast<uint32_t>(TENZZA_CODEC_FLAG_DST_DEVICE);

constexpr uint32_t kDevPageSkipPortable = 1u << 0;

constexpr uint32_t kCmdDone = 0u;
constexpr uint32_t kCmdCopyLit = 1u;
constexpr uint32_t kCmdCopyNonOverlap = 2u;
constexpr uint32_t kCmdFillByte = 3u;

constexpr uint32_t kRansLogM = TZDB_RANS32_LOG_M;
constexpr uint32_t kRansM = TZDB_RANS32_M;
constexpr uint32_t kRansL = TZDB_RANS32_L;
constexpr uint32_t kRansLanes = TZDB_RANS32_LANES;
constexpr uint32_t kRansHeaderBytes = TZDB_RANS32_HEADER_BYTES;
constexpr uint32_t kLz4HashBits = 12u;
constexpr uint32_t kLz4HashEntries = 1u << kLz4HashBits;

using DevicePageDesc = tenzza::runtime::gpu_zstd::ZstdDevicePageDesc;

static_assert(sizeof(DevicePageDesc) == 48u, "DevicePageDesc must be 48 bytes");

struct alignas(8) DeviceCompressPageDesc {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint64_t scratch_offset;
    uint32_t uncompressed_bytes;
    uint32_t max_compressed_bytes;
    uint32_t scratch_cap;
    int32_t codec;
    uint32_t flags;
    uint32_t _pad;
};

static_assert(sizeof(DeviceCompressPageDesc) == 48u, "DeviceCompressPageDesc must be 48 bytes");

inline size_t AlignUp64(size_t n) { return (n + 63u) & ~static_cast<size_t>(63u); }

inline bool EnsureActiveDevice(int *out_dev) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        (void)hipGetLastError();
        return false;
    }
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= count) {
        (void)hipGetLastError();
        if (hipSetDevice(0) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        dev = 0;
    }
    if (out_dev) {
        *out_dev = dev;
    }
    return true;
}

// ============================================================================
// Self-Contained Reusable Codec Stream & Staging Workspace Pool
// ============================================================================

struct CodecPoolSlot {
    int device_id = -1;
    hipStream_t stream = nullptr;
    hipEvent_t default_fence_ev = nullptr;

    uint8_t *d_meta = nullptr;
    size_t d_meta_cap = 0u;
    uint8_t *h_meta = nullptr;
    size_t h_meta_cap = 0u;

    uint8_t *d_src = nullptr;
    size_t d_src_cap = 0u;
    uint8_t *d_dst = nullptr;
    size_t d_dst_cap = 0u;
    uint8_t *d_scratch = nullptr;
    size_t d_scratch_cap = 0u;
};

struct CodecWorkspacePool {
    std::mutex mu;
    uint32_t busy_mask = 0u;
    CodecPoolSlot slots[kPoolSlots]{};

    static CodecWorkspacePool &Instance();
};

inline bool GrowDeviceBuffer(uint8_t *&buf, size_t &cap, size_t need_bytes, size_t min_alloc,
                             size_t max_cap) {
    if (cap >= need_bytes) {
        return true;
    }
    const size_t new_cap =
        std::min(max_cap, std::max<size_t>(need_bytes, std::max<size_t>(cap * 2u, min_alloc)));
    uint8_t *d_new = nullptr;
    if (hipMalloc(&d_new, new_cap) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (buf) {
        (void)hipFree(buf);
    }
    buf = d_new;
    cap = new_cap;
    return true;
}

inline bool GrowPinnedHostBuffer(uint8_t *&buf, size_t &cap, size_t need_bytes, size_t min_alloc,
                                 size_t max_cap) {
    if (cap >= need_bytes) {
        return true;
    }
    const size_t new_cap =
        std::min(max_cap, std::max<size_t>(need_bytes, std::max<size_t>(cap * 2u, min_alloc)));
    uint8_t *h_new = nullptr;
    if (hipHostMalloc(&h_new, new_cap) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (buf) {
        (void)hipHostFree(buf);
    }
    buf = h_new;
    cap = new_cap;
    return true;
}

class CodecWorkspaceLease {
public:
    CodecWorkspaceLease() = default;
    CodecWorkspaceLease(const CodecWorkspaceLease &) = delete;
    CodecWorkspaceLease &operator=(const CodecWorkspaceLease &) = delete;

    ~CodecWorkspaceLease() { Release(); }

    bool Acquire(int device_id, hipStream_t caller_stream) {
        auto &pool = CodecWorkspacePool::Instance();
        int picked = -1;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (uint32_t i = 0u; i < kPoolSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id == device_id) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
            if (picked < 0) {
                for (uint32_t i = 0u; i < kPoolSlots; ++i) {
                    if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id < 0) {
                        pool.busy_mask |= (1u << i);
                        picked = static_cast<int>(i);
                        break;
                    }
                }
            }
        }

        if (picked >= 0) {
            slot_idx_ = picked;
            slot_ = &pool.slots[picked];
            if (slot_->stream == nullptr) {
                if (hipStreamCreateWithFlags(&slot_->stream, hipStreamNonBlocking) != hipSuccess) {
                    (void)hipGetLastError();
                    Release();
                    return false;
                }
                slot_->device_id = device_id;
            }
            exec_stream_ = caller_stream ? caller_stream : slot_->stream;
            return true;
        }

        // All pool slots busy or bound to other devices: allocate private stream if needed.
        if (caller_stream != nullptr) {
            exec_stream_ = caller_stream;
            return true;
        }
        if (hipStreamCreateWithFlags(&private_stream_, hipStreamNonBlocking) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        exec_stream_ = private_stream_;
        return true;
    }

    hipStream_t stream() const { return exec_stream_; }

    void MarkStreamDirty() { stream_dirty_ = true; }
    void ClearStreamDirty() { stream_dirty_ = false; }

    // Orders this non-blocking workspace stream after any pending work on legacy
    // default stream 0 (e.g. tenzza_device_memset / tenzza_memcpy_h2d) with zero host stall.
    bool WaitForDefaultStream() {
        if (!exec_stream_) {
            return true;
        }
        hipEvent_t ev = nullptr;
        if (slot_) {
            if (slot_->default_fence_ev == nullptr) {
                if (hipEventCreateWithFlags(&slot_->default_fence_ev, hipEventDisableTiming) !=
                    hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
            }
            ev = slot_->default_fence_ev;
        } else {
            if (private_fence_ev_ == nullptr) {
                if (hipEventCreateWithFlags(&private_fence_ev_, hipEventDisableTiming) !=
                    hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
            }
            ev = private_fence_ev_;
        }
        if (hipEventRecord(ev, nullptr) != hipSuccess ||
            hipStreamWaitEvent(exec_stream_, ev, 0u) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return true;
    }

    bool EnsureMeta(size_t need_bytes, uint8_t **out_d_meta, uint8_t **out_h_meta) {
        if (need_bytes == 0u) {
            *out_d_meta = nullptr;
            *out_h_meta = nullptr;
            return true;
        }
        if (slot_ && need_bytes <= kPoolMaxResidentMetaBytes) {
            if (!GrowDeviceBuffer(slot_->d_meta, slot_->d_meta_cap, need_bytes, 65536u,
                                  kPoolMaxResidentMetaBytes) ||
                !GrowPinnedHostBuffer(slot_->h_meta, slot_->h_meta_cap, need_bytes, 65536u,
                                      kPoolMaxResidentMetaBytes)) {
                return false;
            }
            *out_d_meta = slot_->d_meta;
            *out_h_meta = slot_->h_meta;
            return true;
        }

        if (hipMalloc(&temp_d_meta_, need_bytes) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        if (hipHostMalloc(&temp_h_meta_, need_bytes) != hipSuccess) {
            (void)hipGetLastError();
            (void)hipFree(temp_d_meta_);
            temp_d_meta_ = nullptr;
            return false;
        }
        *out_d_meta = temp_d_meta_;
        *out_h_meta = temp_h_meta_;
        return true;
    }

    bool EnsureSrcStage(size_t need_bytes, uint8_t **out_d_src) {
        return EnsureStageBuffer(need_bytes, 0, out_d_src);
    }

    bool EnsureDstStage(size_t need_bytes, uint8_t **out_d_dst) {
        return EnsureStageBuffer(need_bytes, 1, out_d_dst);
    }

    bool EnsureScratchStage(size_t need_bytes, uint8_t **out_d_scratch) {
        return EnsureStageBuffer(need_bytes, 2, out_d_scratch);
    }

    void Release() {
        if (stream_dirty_ && exec_stream_) {
            (void)hipStreamSynchronize(exec_stream_);
            (void)hipGetLastError();
            stream_dirty_ = false;
        }
        if (temp_d_src_) {
            (void)hipFree(temp_d_src_);
            temp_d_src_ = nullptr;
        }
        if (temp_d_dst_) {
            (void)hipFree(temp_d_dst_);
            temp_d_dst_ = nullptr;
        }
        if (temp_d_scratch_) {
            (void)hipFree(temp_d_scratch_);
            temp_d_scratch_ = nullptr;
        }
        if (temp_d_meta_) {
            (void)hipFree(temp_d_meta_);
            temp_d_meta_ = nullptr;
        }
        if (temp_h_meta_) {
            (void)hipHostFree(temp_h_meta_);
            temp_h_meta_ = nullptr;
        }
        if (private_fence_ev_) {
            (void)hipEventDestroy(private_fence_ev_);
            private_fence_ev_ = nullptr;
        }
        if (private_stream_) {
            (void)hipStreamDestroy(private_stream_);
            private_stream_ = nullptr;
        }
        if (slot_idx_ >= 0) {
            auto &pool = CodecWorkspacePool::Instance();
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx_));
            slot_idx_ = -1;
            slot_ = nullptr;
        }
        exec_stream_ = nullptr;
    }

private:
    bool EnsureStageBuffer(size_t need_bytes, int which, uint8_t **out_ptr) {
        if (need_bytes == 0u) {
            *out_ptr = nullptr;
            return true;
        }
        if (slot_ && need_bytes <= kPoolMaxResidentStageBytes) {
            uint8_t *&buf = (which == 0) ? slot_->d_src : ((which == 1) ? slot_->d_dst : slot_->d_scratch);
            size_t &cap =
                (which == 0) ? slot_->d_src_cap : ((which == 1) ? slot_->d_dst_cap : slot_->d_scratch_cap);
            if (!GrowDeviceBuffer(buf, cap, need_bytes, 1ULL << 20, kPoolMaxResidentStageBytes)) {
                return false;
            }
            *out_ptr = buf;
            return true;
        }
        uint8_t *&temp_buf =
            (which == 0) ? temp_d_src_ : ((which == 1) ? temp_d_dst_ : temp_d_scratch_);
        if (hipMalloc(&temp_buf, need_bytes) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        *out_ptr = temp_buf;
        return true;
    }

    hipStream_t private_stream_ = nullptr;
    hipEvent_t private_fence_ev_ = nullptr;
    hipStream_t exec_stream_ = nullptr;
    int slot_idx_ = -1;
    CodecPoolSlot *slot_ = nullptr;
    bool stream_dirty_ = false;

    uint8_t *temp_d_meta_ = nullptr;
    uint8_t *temp_h_meta_ = nullptr;
    uint8_t *temp_d_src_ = nullptr;
    uint8_t *temp_d_dst_ = nullptr;
    uint8_t *temp_d_scratch_ = nullptr;
};


__device__ __forceinline__ void RecordPageResult(uint32_t page_idx, int32_t status,
                                                 uint32_t actual_bytes, uint32_t *out_actual,
                                                 int32_t *out_status, int32_t *d_global_err) {
    out_status[page_idx] = status;
    out_actual[page_idx] = (status == TENZZA_CODEC_OK) ? actual_bytes : 0u;
    if (status != TENZZA_CODEC_OK) {
        (void)atomicCAS(d_global_err, 0, status);
    }
}

__device__ __forceinline__ uint16_t DevReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) |
                                 (static_cast<uint32_t>(p[1]) << 8u));
}

__device__ __forceinline__ void DevWriteU16Le(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

__device__ __forceinline__ uint32_t DevReadU32Le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ void DevWriteU32Le(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

} // namespace tenzza::runtime::codec
