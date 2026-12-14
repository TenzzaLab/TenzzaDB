// SPDX-License-Identifier: Apache-2.0
// Portable batched GPU outer block decompression & compression (NONE, SNAPPY, LZ4_RAW,
// RANS_32, LZ4_RANS, and optional runtime-bound nvCOMP ZSTD / GZIP).
// Zero LibTorch, DuckDB, or vendor-specific headers.
// Wave32/wave64 safe, zero spin-locks, strict fail-closed bounds checks on every tag.

#include "gpu_zstd.hpp"
#include "tqex_gpu_codec_c_api.h"
#include "tqex_gpu_compat.hpp"
#include "tqex_tzdb_format.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace tqex_gpu_codec_internal {
namespace {

constexpr uint32_t kCodecBlockThreads = 64u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kCoopCopyThreshold = 256u;
constexpr uint32_t kPoolSlots = 6u;
constexpr uint32_t kFastSmemPageBytes = 16384u;
constexpr size_t kPoolMaxResidentStageBytes = 16ULL << 20; // 16 MiB resident cap per slot
constexpr size_t kPoolMaxResidentMetaBytes = 4ULL << 20;   // 4 MiB resident metadata cap per slot
constexpr size_t kSparseSrcGapThreshold = 1ULL << 20;      // 1 MiB max tolerated host H2D gap

constexpr uint32_t kValidIoFlags =
    static_cast<uint32_t>(TQEX_CODEC_FLAG_SRC_DEVICE) |
    static_cast<uint32_t>(TQEX_CODEC_FLAG_DST_DEVICE);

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

using DevicePageDesc = tqex_gpu_zstd::ZstdDevicePageDesc;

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
// Optional Runtime nvCOMP Binding (ZSTD & GZIP, v3/v4 Low-Level Batched C ABI)
// ============================================================================

using NvcompGetTempSizeFn = int (*)(size_t num_chunks, size_t max_uncompressed_chunk_bytes,
                                    size_t *temp_bytes);
using NvcompDecompressAsyncFn = int (*)(const void *const *device_compressed_ptrs,
                                        const size_t *device_compressed_bytes,
                                        const size_t *device_uncompressed_bytes,
                                        size_t *device_actual_uncompressed_bytes,
                                        size_t batch_size, void *device_temp_ptr,
                                        size_t temp_bytes,
                                        void *const *device_uncompressed_ptrs,
                                        int *device_statuses, hipStream_t stream);

struct NvcompDispatch {
    void *handle = nullptr;
    NvcompGetTempSizeFn zstd_get_temp = nullptr;
    NvcompDecompressAsyncFn zstd_decompress = nullptr;
    NvcompGetTempSizeFn gzip_get_temp = nullptr;
    NvcompDecompressAsyncFn gzip_decompress = nullptr;
    bool has_zstd = false;
    bool has_gzip = false;

    NvcompDispatch() {
#if !defined(TQEX_GPU_BACKEND_ROCM)
        static const char *const kLibNames[] = {
            "libnvcomp.so",
            "libnvcomp.so.4",
            "libnvcomp.so.3",
        };
        for (const char *name : kLibNames) {
            void *h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) {
                continue;
            }
            // Reject v5+ libraries whose batched C API changed to pass options structs by value.
            if (dlsym(h, "nvcompBatchedZstdDecompressGetTempSizeAsync") != nullptr ||
                dlsym(h, "nvcompBatchedGzipDecompressGetTempSizeAsync") != nullptr) {
                (void)dlclose(h);
                continue;
            }
            auto z_tmp = reinterpret_cast<NvcompGetTempSizeFn>(
                dlsym(h, "nvcompBatchedZstdDecompressGetTempSize"));
            auto z_dec = reinterpret_cast<NvcompDecompressAsyncFn>(
                dlsym(h, "nvcompBatchedZstdDecompressAsync"));
            auto g_tmp = reinterpret_cast<NvcompGetTempSizeFn>(
                dlsym(h, "nvcompBatchedGzipDecompressGetTempSize"));
            auto g_dec = reinterpret_cast<NvcompDecompressAsyncFn>(
                dlsym(h, "nvcompBatchedGzipDecompressAsync"));
            const bool z_ok = (z_tmp != nullptr && z_dec != nullptr);
            const bool g_ok = (g_tmp != nullptr && g_dec != nullptr);
            if (z_ok || g_ok) {
                handle = h;
                if (z_ok) {
                    zstd_get_temp = z_tmp;
                    zstd_decompress = z_dec;
                    has_zstd = true;
                }
                if (g_ok) {
                    gzip_get_temp = g_tmp;
                    gzip_decompress = g_dec;
                    has_gzip = true;
                }
                break;
            }
            (void)dlclose(h);
        }
#else
        // Optional ROCm hipCOMP-core dynamic binding (ZSTD) when installed on host.
        static const char *const kHipCompNames[] = {
            "libhipcomp.so",
            "libhipcomp.so.4",
            "libhipcomp.so.3",
            "libhipcomp_core.so",
        };
        for (const char *name : kHipCompNames) {
            void *h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) {
                continue;
            }
            if (dlsym(h, "hipcompBatchedZstdDecompressGetTempSizeAsync") != nullptr) {
                (void)dlclose(h);
                continue;
            }
            auto z_tmp = reinterpret_cast<NvcompGetTempSizeFn>(
                dlsym(h, "hipcompBatchedZstdDecompressGetTempSize"));
            auto z_dec = reinterpret_cast<NvcompDecompressAsyncFn>(
                dlsym(h, "hipcompBatchedZstdDecompressAsync"));
            if (z_tmp != nullptr && z_dec != nullptr) {
                handle = h;
                zstd_get_temp = z_tmp;
                zstd_decompress = z_dec;
                has_zstd = true;
                break;
            }
            (void)dlclose(h);
        }
#endif
    }

    static const NvcompDispatch &Instance() {
        // Immortal singleton avoids teardown ordering hazards with dynamic libraries.
        static const NvcompDispatch *inst = new NvcompDispatch();
        return *inst;
    }
};

// ============================================================================
// Self-Contained Reusable Codec Stream & Staging Workspace Pool
// ============================================================================

struct CodecPoolSlot {
    int device_id = -1;
    hipStream_t stream = nullptr;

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

    static CodecWorkspacePool &Instance() {
        // Immortal singleton so process exit never races with GPU runtime teardown.
        static CodecWorkspacePool *inst = new CodecWorkspacePool();
        return *inst;
    }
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

// ============================================================================
// Portable Batched GPU Block Decompression Kernel (NONE, SNAPPY, LZ4_RAW)
// ============================================================================
// One thread block (`kCodecBlockThreads` = 64) per page in a grid-stride loop.
// All `__syncthreads()` barriers are textually uniform across the entire block
// (100% wave32/wave64 safe, zero spin-locks, strict per-tag bounds verification).

__device__ __forceinline__ void RecordPageResult(uint32_t page_idx, int32_t status,
                                                 uint32_t actual_bytes, uint32_t *out_actual,
                                                 int32_t *out_status, int32_t *d_global_err) {
    out_status[page_idx] = status;
    out_actual[page_idx] = (status == TQEX_CODEC_OK) ? actual_bytes : 0u;
    if (status != TQEX_CODEC_OK) {
        (void)atomicCAS(d_global_err, 0, status);
    }
}

__device__ __forceinline__ void ExecuteCoopCmd(uint32_t cmd, uint32_t tid, uint32_t block_threads,
                                               const uint8_t *src, uint8_t *dst, uint32_t s_off,
                                               uint32_t d_off, uint32_t len, uint8_t fill_byte) {
    if (cmd == kCmdCopyLit) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[d_off + k] = src[s_off + k];
        }
    } else if (cmd == kCmdCopyNonOverlap) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[d_off + k] = dst[s_off + k];
        }
    } else if (cmd == kCmdFillByte) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[d_off + k] = fill_byte;
        }
    }
}

__device__ void DecodeNonePage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                               const uint8_t *src, uint32_t src_end, uint8_t *dst,
                               uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
                               int32_t *d_global_err) {
    if (src_end != dst_end) {
        if (tid == 0u) {
            const int32_t st = (src_end > dst_end) ? TQEX_CODEC_ERR_OUTPUT_OVERFLOW
                                                   : TQEX_CODEC_ERR_CORRUPT_INPUT;
            RecordPageResult(page_idx, st, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
    if (src_end >= 16u && ((src_addr | dst_addr) & 3u) == 0u) {
        const uint32_t words = src_end >> 2;
        const uint32_t *src32 = reinterpret_cast<const uint32_t *>(src);
        uint32_t *dst32 = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t w = tid; w < words; w += block_threads) {
            dst32[w] = src32[w];
        }
        const uint32_t tail_start = words << 2;
        for (uint32_t k = tail_start + tid; k < src_end; k += block_threads) {
            dst[k] = src[k];
        }
    } else {
        for (uint32_t k = tid; k < src_end; k += block_threads) {
            dst[k] = src[k];
        }
    }
    if (tid == 0u) {
        RecordPageResult(page_idx, TQEX_CODEC_OK, src_end, out_actual, out_status, d_global_err);
    }
}

__device__ void DecodeSnappyPage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                 const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                 uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
                                 int32_t *d_global_err, uint32_t &s_cmd, uint32_t &s_src_off,
                                 uint32_t &s_dst_off, uint32_t &s_len, uint8_t &s_fill) {
    uint32_t src_pos = 0u;
    uint32_t dst_pos = 0u;
    bool header_parsed = false;
    int32_t status = TQEX_CODEC_OK;

    for (;;) {
        if (tid == 0u) {
            bool need_coop = false;
            if (!header_parsed) {
                header_parsed = true;
                uint32_t declared_len = 0u;
                uint32_t shift = 0u;
                bool varint_ok = false;
                while (src_pos < src_end && shift <= 28u) {
                    const uint8_t b = src[src_pos++];
                    if (shift == 28u && (b & 0xF0u) != 0u) {
                        status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    declared_len |= static_cast<uint32_t>(b & 0x7Fu) << shift;
                    if ((b & 0x80u) == 0u) {
                        varint_ok = true;
                        break;
                    }
                    shift += 7u;
                }
                if (status == TQEX_CODEC_OK) {
                    if (!varint_ok) {
                        status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                    } else if (declared_len > dst_end) {
                        status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                    } else if (declared_len < dst_end) {
                        status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                }
            }

            while (status == TQEX_CODEC_OK && src_pos < src_end) {
                const uint8_t tag = src[src_pos++];
                const uint32_t tag_type = static_cast<uint32_t>(tag & 0x03u);

                if (tag_type == 0u) {
                    // Literal tag: length 1..60 inline, 60..63 -> 1..4 LE length bytes + 1.
                    const uint32_t len_code = static_cast<uint32_t>(tag >> 2);
                    uint64_t lit_len64 = 0u;
                    if (len_code < 60u) {
                        lit_len64 = static_cast<uint64_t>(len_code) + 1u;
                    } else {
                        const uint32_t extra_bytes = len_code - 59u;
                        if (extra_bytes > src_end - src_pos) {
                            status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        for (uint32_t b = 0u; b < extra_bytes; ++b) {
                            lit_len64 |= static_cast<uint64_t>(src[src_pos++]) << (b * 8u);
                        }
                        lit_len64 += 1u;
                    }
                    if (lit_len64 > static_cast<uint64_t>(src_end - src_pos)) {
                        status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    if (lit_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                        status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }
                    const uint32_t lit_len = static_cast<uint32_t>(lit_len64);
                    if (lit_len >= kCoopCopyThreshold) {
                        s_cmd = kCmdCopyLit;
                        s_src_off = src_pos;
                        s_dst_off = dst_pos;
                        s_len = lit_len;
                        src_pos += lit_len;
                        dst_pos += lit_len;
                        need_coop = true;
                        break;
                    }
                    for (uint32_t k = 0u; k < lit_len; ++k) {
                        dst[dst_pos + k] = src[src_pos + k];
                    }
                    src_pos += lit_len;
                    dst_pos += lit_len;
                } else {
                    uint32_t copy_len = 0u;
                    uint32_t offset = 0u;
                    if (tag_type == 1u) {
                        if (src_pos >= src_end) {
                            status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = ((static_cast<uint32_t>(tag) >> 2) & 0x07u) + 4u;
                        offset = (static_cast<uint32_t>(tag & 0xE0u) << 3) |
                                 static_cast<uint32_t>(src[src_pos++]);
                    } else if (tag_type == 2u) {
                        if (src_end - src_pos < 2u) {
                            status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = (static_cast<uint32_t>(tag) >> 2) + 1u;
                        offset = static_cast<uint32_t>(src[src_pos]) |
                                 (static_cast<uint32_t>(src[src_pos + 1u]) << 8);
                        src_pos += 2u;
                    } else {
                        if (src_end - src_pos < 4u) {
                            status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = (static_cast<uint32_t>(tag) >> 2) + 1u;
                        offset = static_cast<uint32_t>(src[src_pos]) |
                                 (static_cast<uint32_t>(src[src_pos + 1u]) << 8) |
                                 (static_cast<uint32_t>(src[src_pos + 2u]) << 16) |
                                 (static_cast<uint32_t>(src[src_pos + 3u]) << 24);
                        src_pos += 4u;
                    }
                    if (offset == 0u || offset > dst_pos) {
                        status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    if (copy_len > dst_end - dst_pos) {
                        status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }
                    const uint32_t copy_src = dst_pos - offset;
                    for (uint32_t k = 0u; k < copy_len; ++k) {
                        dst[dst_pos + k] = dst[copy_src + k];
                    }
                    dst_pos += copy_len;
                }
            }

            if (!need_coop) {
                if (status == TQEX_CODEC_OK && (src_pos != src_end || dst_pos != dst_end)) {
                    status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                }
                RecordPageResult(page_idx, status, dst_pos, out_actual, out_status, d_global_err);
                s_cmd = kCmdDone;
            }
        }

        __syncthreads();
        const uint32_t cmd = s_cmd;
        if (cmd == kCmdDone) {
            break;
        }
        ExecuteCoopCmd(cmd, tid, block_threads, src, dst, s_src_off, s_dst_off, s_len, s_fill);
        __syncthreads();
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

struct RansDecodeSmem {
    uint16_t freq[256];
    uint16_t cdf[257];
    uint8_t sym_lut[kRansM];
    uint32_t lane_off[kRansLanes + 1u];
    uint32_t final_state[kRansLanes];
    int32_t status;
    uint32_t aux_u32;
};

__device__ int32_t DecodeLz4RawCore(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_end, uint8_t *dst, uint32_t dst_end,
                                    uint32_t &s_cmd, uint32_t &s_src_off, uint32_t &s_dst_off,
                                    uint32_t &s_len, uint8_t &s_fill, int32_t &s_status,
                                    uint32_t &s_actual) {
    uint32_t src_pos = 0u;
    uint32_t dst_pos = 0u;
    bool pending_match = false;
    uint8_t saved_token = 0u;
    int32_t status = TQEX_CODEC_OK;

    for (;;) {
        if (tid == 0u) {
            bool need_coop = false;
            while (status == TQEX_CODEC_OK) {
                if (!pending_match) {
                    if (src_pos >= src_end) {
                        break;
                    }
                    saved_token = src[src_pos++];
                    uint64_t lit_len64 = static_cast<uint64_t>(saved_token >> 4);
                    if (lit_len64 == 15u) {
                        for (;;) {
                            if (src_pos >= src_end) {
                                status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            const uint8_t extra = src[src_pos++];
                            lit_len64 += static_cast<uint64_t>(extra);
                            if (lit_len64 > static_cast<uint64_t>(src_end - src_pos)) {
                                status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            if (extra != 255u) {
                                break;
                            }
                        }
                        if (status != TQEX_CODEC_OK) {
                            break;
                        }
                    }
                    if (lit_len64 > static_cast<uint64_t>(src_end - src_pos)) {
                        status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    if (lit_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                        status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }
                    const uint32_t lit_len = static_cast<uint32_t>(lit_len64);
                    pending_match = true;
                    if (lit_len >= kCoopCopyThreshold) {
                        s_cmd = kCmdCopyLit;
                        s_src_off = src_pos;
                        s_dst_off = dst_pos;
                        s_len = lit_len;
                        src_pos += lit_len;
                        dst_pos += lit_len;
                        need_coop = true;
                        break;
                    }
                    for (uint32_t k = 0u; k < lit_len; ++k) {
                        dst[dst_pos + k] = src[src_pos + k];
                    }
                    src_pos += lit_len;
                    dst_pos += lit_len;
                }

                // Match phase for current sequence; LZ4 raw block's final sequence has no match.
                pending_match = false;
                if (src_pos == src_end) {
                    break;
                }
                if (src_end - src_pos < 2u) {
                    status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }
                const uint32_t offset = static_cast<uint32_t>(src[src_pos]) |
                                        (static_cast<uint32_t>(src[src_pos + 1u]) << 8);
                src_pos += 2u;
                if (offset == 0u || offset > dst_pos) {
                    status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }

                const uint32_t match_nibble = static_cast<uint32_t>(saved_token & 0x0Fu);
                uint64_t match_len64 = static_cast<uint64_t>(match_nibble) + 4u;
                if (match_nibble == 15u) {
                    for (;;) {
                        if (src_pos >= src_end) {
                            status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint8_t extra = src[src_pos++];
                        match_len64 += static_cast<uint64_t>(extra);
                        if (match_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                            status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                            break;
                        }
                        if (extra != 255u) {
                            break;
                        }
                    }
                    if (status != TQEX_CODEC_OK) {
                        break;
                    }
                }
                if (match_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                    status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                    break;
                }
                const uint32_t match_len = static_cast<uint32_t>(match_len64);
                if (offset == 1u && match_len >= kCoopCopyThreshold) {
                    s_cmd = kCmdFillByte;
                    s_dst_off = dst_pos;
                    s_len = match_len;
                    s_fill = dst[dst_pos - 1u];
                    dst_pos += match_len;
                    need_coop = true;
                    break;
                }
                if (offset >= match_len && match_len >= kCoopCopyThreshold) {
                    s_cmd = kCmdCopyNonOverlap;
                    s_src_off = dst_pos - offset;
                    s_dst_off = dst_pos;
                    s_len = match_len;
                    dst_pos += match_len;
                    need_coop = true;
                    break;
                }
                const uint32_t match_src = dst_pos - offset;
                for (uint32_t k = 0u; k < match_len; ++k) {
                    dst[dst_pos + k] = dst[match_src + k];
                }
                dst_pos += match_len;
            }

            if (!need_coop) {
                if (status == TQEX_CODEC_OK && (src_pos != src_end || dst_pos != dst_end)) {
                    status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                }
                s_status = status;
                s_actual = (status == TQEX_CODEC_OK) ? dst_pos : 0u;
                s_cmd = kCmdDone;
            }
        }

        __syncthreads();
        const uint32_t cmd = s_cmd;
        if (cmd == kCmdDone) {
            break;
        }
        ExecuteCoopCmd(cmd, tid, block_threads, src, dst, s_src_off, s_dst_off, s_len, s_fill);
        __syncthreads();
    }
    return s_status;
}

__device__ void DecodeLz4RawPage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                 const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                 uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
                                 int32_t *d_global_err, uint32_t &s_cmd, uint32_t &s_src_off,
                                 uint32_t &s_dst_off, uint32_t &s_len, uint8_t &s_fill,
                                 int32_t &s_status, uint32_t &s_actual) {
    const int32_t st = DecodeLz4RawCore(tid, block_threads, src, src_end, dst, dst_end, s_cmd,
                                        s_src_off, s_dst_off, s_len, s_fill, s_status, s_actual);
    if (tid == 0u) {
        RecordPageResult(page_idx, st, s_actual, out_actual, out_status, d_global_err);
    }
}

__device__ int32_t DecodeRans32Core(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_end, uint8_t *dst, uint32_t dst_end,
                                    RansDecodeSmem &sm) {
    if (dst_end == 0u) {
        if (tid == 0u) {
            sm.status = (src_end == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        __syncthreads();
        return sm.status;
    }

    if (tid == 0u) {
        if (src_end < kRansHeaderBytes) {
            sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
        } else {
            const uint32_t raw_size = DevReadU32Le(src);
            if (raw_size > dst_end) {
                sm.status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            } else if (raw_size < dst_end) {
                sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
            } else {
                sm.status = TQEX_CODEC_OK;
            }
        }
    }
    __syncthreads();
    if (sm.status != TQEX_CODEC_OK) {
        return sm.status;
    }

    for (uint32_t s = tid; s < 256u; s += block_threads) {
        sm.freq[s] = DevReadU16Le(src + 4u + (s << 1u));
    }
    if (tid < kRansLanes) {
        sm.final_state[tid] = DevReadU32Le(src + 516u + (tid << 2u));
        sm.lane_off[tid] = DevReadU32Le(src + 644u + (tid << 2u));
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            sm.cdf[s] = static_cast<uint16_t>(acc);
            acc += static_cast<uint32_t>(sm.freq[s]);
        }
        sm.cdf[256] = static_cast<uint16_t>(acc);
        if (acc != kRansM) {
            sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
        } else {
            uint64_t total_words = 0ULL;
            for (uint32_t k = 0u; k < kRansLanes; ++k) {
                if (sm.final_state[k] < kRansL) {
                    sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }
                const uint32_t cnt = sm.lane_off[k];
                if (total_words > 0xFFFFFFFFULL - static_cast<uint64_t>(cnt)) {
                    sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }
                sm.lane_off[k] = static_cast<uint32_t>(total_words);
                total_words += static_cast<uint64_t>(cnt);
            }
            sm.lane_off[kRansLanes] = static_cast<uint32_t>(total_words);
            if (sm.status == TQEX_CODEC_OK) {
                const uint64_t expected_src =
                    static_cast<uint64_t>(kRansHeaderBytes) + (total_words << 1u);
                if (expected_src != static_cast<uint64_t>(src_end)) {
                    sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                }
            }
        }
    }
    __syncthreads();
    if (sm.status != TQEX_CODEC_OK) {
        return sm.status;
    }

    // Load-balanced parallel sym_lut[0..4095] construction (exact for any distribution).
    for (uint32_t slot = tid; slot < kRansM; slot += block_threads) {
        uint32_t lo = 0u;
        uint32_t hi = 256u;
        while (lo + 1u < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (static_cast<uint32_t>(sm.cdf[mid]) <= slot) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        sm.sym_lut[slot] = static_cast<uint8_t>(lo);
    }
    __syncthreads();

    // 32-lane interleaved parallel decode (100% identical on CUDA wave32 & ROCm wave64).
    if (tid < kRansLanes) {
        const uint32_t lane = tid;
        uint32_t state = sm.final_state[lane];
        uint32_t wpos = sm.lane_off[lane];
        const uint32_t wend = sm.lane_off[lane + 1u];
        const uint8_t *words_base = src + kRansHeaderBytes;
        bool lane_ok = true;

        for (uint32_t pos = lane; pos < dst_end; pos += kRansLanes) {
            const uint32_t slot = state & (kRansM - 1u);
            const uint8_t sym = sm.sym_lut[slot];
            dst[pos] = sym;
            const uint32_t f = static_cast<uint32_t>(sm.freq[sym]);
            const uint32_t c = static_cast<uint32_t>(sm.cdf[sym]);
            state = f * (state >> kRansLogM) + (slot - c);
            if (state < kRansL) {
                if (wpos >= wend) {
                    lane_ok = false;
                    break;
                }
                const uint32_t w = static_cast<uint32_t>(DevReadU16Le(words_base + (wpos << 1u)));
                ++wpos;
                state = (state << 16u) | w;
            }
        }
        if (!lane_ok || state != kRansL || wpos != wend) {
            (void)atomicExch(&sm.status, TQEX_CODEC_ERR_CORRUPT_INPUT);
        }
    }
    __syncthreads();
    return sm.status;
}

__device__ void DecodeRans32Page(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                 const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                 uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
                                 int32_t *d_global_err, RansDecodeSmem &sm) {
    const int32_t st = DecodeRans32Core(tid, block_threads, src, src_end, dst, dst_end, sm);
    if (tid == 0u) {
        RecordPageResult(page_idx, st, (st == TQEX_CODEC_OK) ? dst_end : 0u, out_actual, out_status,
                         d_global_err);
    }
}

__device__ void DecodeLz4RansPage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                  const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                  uint32_t dst_end, uint8_t *scratch, uint32_t scratch_cap,
                                  uint32_t *out_actual, int32_t *out_status, int32_t *d_global_err,
                                  RansDecodeSmem &sm, uint32_t &s_cmd, uint32_t &s_src_off,
                                  uint32_t &s_dst_off, uint32_t &s_len, uint8_t &s_fill,
                                  int32_t &s_status, uint32_t &s_actual) {
    if (dst_end == 0u) {
        if (tid == 0u) {
            const int32_t st = (src_end == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
            RecordPageResult(page_idx, st, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    if (tid == 0u) {
        if (src_end < kRansHeaderBytes || scratch == nullptr) {
            sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
            sm.aux_u32 = 0u;
        } else {
            const uint32_t rans_raw = DevReadU32Le(src);
            if (rans_raw < 4u) {
                sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
                sm.aux_u32 = 0u;
            } else if (rans_raw > scratch_cap) {
                sm.status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                sm.aux_u32 = 0u;
            } else {
                sm.status = TQEX_CODEC_OK;
                sm.aux_u32 = rans_raw;
            }
        }
    }
    __syncthreads();
    if (sm.status != TQEX_CODEC_OK) {
        if (tid == 0u) {
            RecordPageResult(page_idx, sm.status, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    const uint32_t rans_raw = sm.aux_u32;
    const int32_t st1 = DecodeRans32Core(tid, block_threads, src, src_end, scratch, rans_raw, sm);
    if (st1 != TQEX_CODEC_OK) {
        if (tid == 0u) {
            RecordPageResult(page_idx, st1, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    if (tid == 0u) {
        const uint32_t lz4_len = DevReadU32Le(scratch);
        if (lz4_len != rans_raw - 4u) {
            sm.status = TQEX_CODEC_ERR_CORRUPT_INPUT;
            sm.aux_u32 = 0u;
        } else {
            sm.status = TQEX_CODEC_OK;
            sm.aux_u32 = lz4_len;
        }
    }
    __syncthreads();
    if (sm.status != TQEX_CODEC_OK) {
        if (tid == 0u) {
            RecordPageResult(page_idx, sm.status, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    const uint32_t lz4_len = sm.aux_u32;
    const int32_t st2 = DecodeLz4RawCore(tid, block_threads, scratch + 4u, lz4_len, dst, dst_end,
                                         s_cmd, s_src_off, s_dst_off, s_len, s_fill, s_status,
                                         s_actual);
    if (tid == 0u) {
        RecordPageResult(page_idx, st2, s_actual, out_actual, out_status, d_global_err);
    }
}

__global__ void DecompressBatchPortableKernel(const DevicePageDesc *pages, uint32_t num_pages,
                                              const uint8_t *src_base, uint8_t *dst_base,
                                              uint8_t *scratch_base, uint32_t *out_actual,
                                              int32_t *out_status, int32_t *d_global_err) {
    __shared__ uint32_t s_cmd;
    __shared__ uint32_t s_src_off;
    __shared__ uint32_t s_dst_off;
    __shared__ uint32_t s_len;
    __shared__ uint8_t s_fill;
    __shared__ int32_t s_status;
    __shared__ uint32_t s_actual;
    __shared__ RansDecodeSmem s_rans;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t block_threads = static_cast<uint32_t>(blockDim.x);

    for (uint32_t page_idx = static_cast<uint32_t>(blockIdx.x); page_idx < num_pages;
         page_idx += static_cast<uint32_t>(gridDim.x)) {
        const DevicePageDesc desc = pages[page_idx];
        if ((desc.flags & kDevPageSkipPortable) != 0u) {
            __syncthreads();
            continue;
        }
        const uint8_t *src = src_base ? (src_base + desc.src_offset) : nullptr;
        uint8_t *dst = dst_base ? (dst_base + desc.dst_offset) : nullptr;
        uint8_t *scratch =
            (scratch_base && desc.scratch_cap > 0u) ? (scratch_base + desc.scratch_offset) : nullptr;

        if (desc.codec == TQEX_CODEC_NONE) {
            DecodeNonePage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                           desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err);
        } else if (desc.codec == TQEX_CODEC_SNAPPY) {
            DecodeSnappyPage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                             desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err,
                             s_cmd, s_src_off, s_dst_off, s_len, s_fill);
        } else if (desc.codec == TQEX_CODEC_LZ4_RAW) {
            DecodeLz4RawPage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                             desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err,
                             s_cmd, s_src_off, s_dst_off, s_len, s_fill, s_status, s_actual);
        } else if (desc.codec == TQEX_CODEC_RANS_32) {
            DecodeRans32Page(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                             desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err,
                             s_rans);
        } else if (desc.codec == TQEX_CODEC_LZ4_RANS) {
            DecodeLz4RansPage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                              desc.expected_uncompressed_bytes, scratch, desc.scratch_cap,
                              out_actual, out_status, d_global_err, s_rans, s_cmd, s_src_off,
                              s_dst_off, s_len, s_fill, s_status, s_actual);
        } else {
            if (tid == 0u) {
                RecordPageResult(page_idx, TQEX_CODEC_ERR_UNSUPPORTED, 0u, out_actual, out_status,
                                 d_global_err);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Portable Batched GPU Block Compression Kernel (NONE, LZ4_RAW, RANS_32, LZ4_RANS)
// ============================================================================

struct RansEncodeSmem {
    uint32_t hist[256];
    uint16_t freq[256];
    uint16_t cdf[257];
    uint32_t final_state[kRansLanes];
    uint32_t lane_words[kRansLanes];
    uint32_t lane_off[kRansLanes + 1u];
    uint32_t src_buf_u32[(kFastSmemPageBytes + 4u) / 4u];
};

struct Lz4Fast16kSmem {
    uint16_t ht16[kLz4HashEntries];
    uint32_t src_buf_u32[(kFastSmemPageBytes + 4u) / 4u];
};

union CompressScratchSmem {
    uint32_t lz4_ht[kLz4HashEntries];
    Lz4Fast16kSmem lz4_16k;
    RansEncodeSmem rans;
};

__device__ __forceinline__ uint32_t ReadU32LeAligned4Buf(const uint32_t *buf32, uint32_t pos) {
    const uint32_t wi = pos >> 2u;
    const uint32_t sh = (pos & 3u) << 3u;
    const uint32_t w0 = buf32[wi];
    if (sh == 0u) return w0;
    const uint32_t w1 = buf32[wi + 1u];
    return (w0 >> sh) | (w1 << (32u - sh));
}

__device__ __forceinline__ void CopySmemLitToGlobal(uint8_t *dst, const uint8_t *s_src,
                                                    const uint32_t *s32, uint32_t anchor,
                                                    uint32_t lit_len) {
    if (lit_len >= 12u) {
        uint32_t k = 0u;
        const uint32_t head =
            static_cast<uint32_t>((4u - (reinterpret_cast<uintptr_t>(dst) & 3u)) & 3u);
        for (; k < head; ++k) {
            dst[k] = s_src[anchor + k];
        }
        uint32_t *dst32 = reinterpret_cast<uint32_t *>(dst + k);
        uint32_t wi = 0u;
        for (; k + 4u <= lit_len; k += 4u, ++wi) {
            dst32[wi] = ReadU32LeAligned4Buf(s32, anchor + k);
        }
        for (; k < lit_len; ++k) {
            dst[k] = s_src[anchor + k];
        }
    } else {
        for (uint32_t k = 0u; k < lit_len; ++k) {
            dst[k] = s_src[anchor + k];
        }
    }
}

__device__ __forceinline__ uint32_t Lz4Hash4(uint32_t v) {
    return (v * 2654435761u) >> (32u - kLz4HashBits);
}

__device__ __forceinline__ uint32_t Lz4ExtraLenBytes(uint32_t len_minus_15) {
    return (len_minus_15 / 255u) + 1u;
}

__device__ int32_t EncodeLz4RawCore(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_len, uint8_t *dst, uint32_t max_out,
                                    CompressScratchSmem &s_buf, int32_t &s_status,
                                    uint32_t &s_out_len) {
    if (src_len == 0u) {
        if (tid == 0u) {
            s_status = TQEX_CODEC_OK;
            s_out_len = 0u;
        }
        __syncthreads();
        return s_status;
    }

    if (src_len <= kFastSmemPageBytes) {
        Lz4Fast16kSmem &sm16 = s_buf.lz4_16k;
        uint8_t *s_src = reinterpret_cast<uint8_t *>(sm16.src_buf_u32);
        if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
            const uint32_t full_words = src_len >> 2u;
            const uint32_t *src32 = reinterpret_cast<const uint32_t *>(src);
            for (uint32_t w = tid; w < full_words; w += block_threads) {
                sm16.src_buf_u32[w] = src32[w];
            }
            const uint32_t tail_start = full_words << 2u;
            for (uint32_t k = tail_start + tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        } else {
            for (uint32_t k = tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        }
        if (tid < 4u) {
            s_src[src_len + tid] = 0u;
        }
        uint32_t *ht32 = reinterpret_cast<uint32_t *>(sm16.ht16);
        for (uint32_t i = tid; i < (kLz4HashEntries >> 1u); i += block_threads) {
            ht32[i] = 0xFFFFFFFFu;
        }
        __syncthreads();

        if (tid == 0u) {
            constexpr uint32_t kMinMatch = 4u;
            constexpr uint32_t kLastLiterals = 5u;
            constexpr uint32_t kMfLimit = 12u;

            const uint32_t *s32 = sm16.src_buf_u32;
            uint32_t op = 0u;
            uint32_t anchor = 0u;
            int32_t status = TQEX_CODEC_OK;

            if (src_len >= kMfLimit) {
                const uint32_t mflimit = src_len - kMfLimit;
                const uint32_t matchlimit = src_len - kLastLiterals;
                sm16.ht16[Lz4Hash4(ReadU32LeAligned4Buf(s32, 0u))] = 0u;
                uint32_t ip = 1u;

                while (ip <= mflimit) {
                    uint32_t search_match_nb = 1u << 6u;
                    uint32_t match_pos = 0xFFFFFFFFu;

                    while (ip <= mflimit) {
                        const uint32_t v = ReadU32LeAligned4Buf(s32, ip);
                        const uint32_t h = Lz4Hash4(v);
                        const uint32_t cand = static_cast<uint32_t>(sm16.ht16[h]);
                        sm16.ht16[h] = static_cast<uint16_t>(ip);
                        if (cand < ip && ReadU32LeAligned4Buf(s32, cand) == v) {
                            match_pos = cand;
                            break;
                        }
                        const uint32_t step = search_match_nb >> 6u;
                        ++search_match_nb;
                        if (step > mflimit - ip) {
                            ip = mflimit + 1u;
                            break;
                        }
                        ip += step;
                    }

                    if (match_pos == 0xFFFFFFFFu) {
                        break;
                    }

                    while (ip > anchor && match_pos > 0u &&
                           s_src[ip - 1u] == s_src[match_pos - 1u]) {
                        --ip;
                        --match_pos;
                    }

                    uint32_t match_len = kMinMatch;
                    while (ip + match_len + 4u <= matchlimit &&
                           ReadU32LeAligned4Buf(s32, ip + match_len) ==
                               ReadU32LeAligned4Buf(s32, match_pos + match_len)) {
                        match_len += 4u;
                    }
                    while (ip + match_len < matchlimit &&
                           s_src[ip + match_len] == s_src[match_pos + match_len]) {
                        ++match_len;
                    }

                    const uint32_t lit_len = ip - anchor;
                    const uint32_t offset = ip - match_pos;
                    const uint32_t ml_code = match_len - kMinMatch;

                    const uint32_t lit_extra =
                        (lit_len >= 15u) ? Lz4ExtraLenBytes(lit_len - 15u) : 0u;
                    const uint32_t ml_extra =
                        (ml_code >= 15u) ? Lz4ExtraLenBytes(ml_code - 15u) : 0u;
                    const uint64_t need = 1ULL + lit_extra + lit_len + 2ULL + ml_extra;
                    if (need > static_cast<uint64_t>(max_out - op)) {
                        status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }

                    const uint32_t lit_nib = (lit_len < 15u) ? lit_len : 15u;
                    const uint32_t ml_nib = (ml_code < 15u) ? ml_code : 15u;
                    dst[op++] = static_cast<uint8_t>((lit_nib << 4u) | ml_nib);

                    if (lit_len >= 15u) {
                        uint32_t rem = lit_len - 15u;
                        while (rem >= 255u) {
                            dst[op++] = 255u;
                            rem -= 255u;
                        }
                        dst[op++] = static_cast<uint8_t>(rem);
                    }
                    CopySmemLitToGlobal(dst + op, s_src, s32, anchor, lit_len);
                    op += lit_len;

                    dst[op++] = static_cast<uint8_t>(offset & 0xFFu);
                    dst[op++] = static_cast<uint8_t>((offset >> 8u) & 0xFFu);

                    if (ml_code >= 15u) {
                        uint32_t rem = ml_code - 15u;
                        while (rem >= 255u) {
                            dst[op++] = 255u;
                            rem -= 255u;
                        }
                        dst[op++] = static_cast<uint8_t>(rem);
                    }

                    ip += match_len;
                    anchor = ip;
                    if (ip <= mflimit) {
                        const uint32_t prev_p = ip - 2u;
                        sm16.ht16[Lz4Hash4(ReadU32LeAligned4Buf(s32, prev_p))] =
                            static_cast<uint16_t>(prev_p);
                    }
                }
            }

            if (status == TQEX_CODEC_OK) {
                const uint32_t last_lit = src_len - anchor;
                const uint32_t lit_extra =
                    (last_lit >= 15u) ? Lz4ExtraLenBytes(last_lit - 15u) : 0u;
                const uint64_t need = 1ULL + lit_extra + last_lit;
                if (need > static_cast<uint64_t>(max_out - op)) {
                    status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                } else {
                    const uint32_t lit_nib = (last_lit < 15u) ? last_lit : 15u;
                    dst[op++] = static_cast<uint8_t>(lit_nib << 4u);
                    if (last_lit >= 15u) {
                        uint32_t rem = last_lit - 15u;
                        while (rem >= 255u) {
                            dst[op++] = 255u;
                            rem -= 255u;
                        }
                        dst[op++] = static_cast<uint8_t>(rem);
                    }
                    CopySmemLitToGlobal(dst + op, s_src, s32, anchor, last_lit);
                    op += last_lit;
                }
            }

            s_status = status;
            s_out_len = (status == TQEX_CODEC_OK) ? op : 0u;
        }
        __syncthreads();
        return s_status;
    }

    uint32_t *s_ht = s_buf.lz4_ht;
    for (uint32_t i = tid; i < kLz4HashEntries; i += block_threads) {
        s_ht[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    if (tid == 0u) {
        constexpr uint32_t kMinMatch = 4u;
        constexpr uint32_t kLastLiterals = 5u;
        constexpr uint32_t kMfLimit = 12u;

        uint32_t op = 0u;
        uint32_t anchor = 0u;
        int32_t status = TQEX_CODEC_OK;

        if (src_len >= kMfLimit) {
            const uint32_t mflimit = src_len - kMfLimit;
            const uint32_t matchlimit = src_len - kLastLiterals;
            s_ht[Lz4Hash4(DevReadU32Le(src))] = 0u;
            uint32_t ip = 1u;

            while (ip <= mflimit) {
                uint32_t search_match_nb = 1u << 6u;
                uint32_t match_pos = 0xFFFFFFFFu;

                while (ip <= mflimit) {
                    const uint32_t v = DevReadU32Le(src + ip);
                    const uint32_t h = Lz4Hash4(v);
                    const uint32_t cand = s_ht[h];
                    s_ht[h] = ip;
                    if (cand != 0xFFFFFFFFu && ip > cand && (ip - cand) <= 65535u &&
                        DevReadU32Le(src + cand) == v) {
                        match_pos = cand;
                        break;
                    }
                    const uint32_t step = search_match_nb >> 6u;
                    ++search_match_nb;
                    if (step > mflimit - ip) {
                        ip = mflimit + 1u;
                        break;
                    }
                    ip += step;
                }

                if (match_pos == 0xFFFFFFFFu) {
                    break;
                }

                // Extend match backwards into preceding literals when possible.
                while (ip > anchor && match_pos > 0u && src[ip - 1u] == src[match_pos - 1u]) {
                    --ip;
                    --match_pos;
                }

                // Extend match forwards strictly below matchlimit (preserving last 5 literals).
                uint32_t match_len = kMinMatch;
                while (ip + match_len + 4u <= matchlimit &&
                       DevReadU32Le(src + ip + match_len) ==
                           DevReadU32Le(src + match_pos + match_len)) {
                    match_len += 4u;
                }
                while (ip + match_len < matchlimit &&
                       src[ip + match_len] == src[match_pos + match_len]) {
                    ++match_len;
                }

                const uint32_t lit_len = ip - anchor;
                const uint32_t offset = ip - match_pos;
                const uint32_t ml_code = match_len - kMinMatch;

                const uint32_t lit_extra = (lit_len >= 15u) ? Lz4ExtraLenBytes(lit_len - 15u) : 0u;
                const uint32_t ml_extra = (ml_code >= 15u) ? Lz4ExtraLenBytes(ml_code - 15u) : 0u;
                const uint64_t need = 1ULL + lit_extra + lit_len + 2ULL + ml_extra;
                if (need > static_cast<uint64_t>(max_out - op)) {
                    status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                    break;
                }

                const uint32_t lit_nib = (lit_len < 15u) ? lit_len : 15u;
                const uint32_t ml_nib = (ml_code < 15u) ? ml_code : 15u;
                dst[op++] = static_cast<uint8_t>((lit_nib << 4u) | ml_nib);

                if (lit_len >= 15u) {
                    uint32_t rem = lit_len - 15u;
                    while (rem >= 255u) {
                        dst[op++] = 255u;
                        rem -= 255u;
                    }
                    dst[op++] = static_cast<uint8_t>(rem);
                }
                for (uint32_t k = 0u; k < lit_len; ++k) {
                    dst[op + k] = src[anchor + k];
                }
                op += lit_len;

                dst[op++] = static_cast<uint8_t>(offset & 0xFFu);
                dst[op++] = static_cast<uint8_t>((offset >> 8u) & 0xFFu);

                if (ml_code >= 15u) {
                    uint32_t rem = ml_code - 15u;
                    while (rem >= 255u) {
                        dst[op++] = 255u;
                        rem -= 255u;
                    }
                    dst[op++] = static_cast<uint8_t>(rem);
                }

                ip += match_len;
                anchor = ip;
                if (ip <= mflimit) {
                    const uint32_t prev_p = ip - 2u;
                    s_ht[Lz4Hash4(DevReadU32Le(src + prev_p))] = prev_p;
                }
            }
        }

        if (status == TQEX_CODEC_OK) {
            const uint32_t last_lit = src_len - anchor;
            const uint32_t lit_extra = (last_lit >= 15u) ? Lz4ExtraLenBytes(last_lit - 15u) : 0u;
            const uint64_t need = 1ULL + lit_extra + last_lit;
            if (need > static_cast<uint64_t>(max_out - op)) {
                status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            } else {
                const uint32_t lit_nib = (last_lit < 15u) ? last_lit : 15u;
                dst[op++] = static_cast<uint8_t>(lit_nib << 4u);
                if (last_lit >= 15u) {
                    uint32_t rem = last_lit - 15u;
                    while (rem >= 255u) {
                        dst[op++] = 255u;
                        rem -= 255u;
                    }
                    dst[op++] = static_cast<uint8_t>(rem);
                }
                for (uint32_t k = 0u; k < last_lit; ++k) {
                    dst[op + k] = src[anchor + k];
                }
                op += last_lit;
            }
        }

        s_status = status;
        s_out_len = (status == TQEX_CODEC_OK) ? op : 0u;
    }
    __syncthreads();
    return s_status;
}

__device__ int32_t EncodeRans32Core(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_len, uint8_t *dst, uint32_t max_out,
                                    RansEncodeSmem &sm, int32_t &s_status, uint32_t &s_out_len) {
    if (src_len == 0u) {
        if (tid == 0u) {
            s_status = TQEX_CODEC_OK;
            s_out_len = 0u;
        }
        __syncthreads();
        return s_status;
    }
    if (max_out < kRansHeaderBytes) {
        if (tid == 0u) {
            s_status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            s_out_len = 0u;
        }
        __syncthreads();
        return s_status;
    }

    for (uint32_t s = tid; s < 256u; s += block_threads) {
        sm.hist[s] = 0u;
    }
    const uint8_t *in_src = src;
    if (src_len <= kFastSmemPageBytes) {
        uint8_t *s_src = reinterpret_cast<uint8_t *>(sm.src_buf_u32);
        if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
            const uint32_t full_words = src_len >> 2u;
            const uint32_t *src32 = reinterpret_cast<const uint32_t *>(src);
            for (uint32_t w = tid; w < full_words; w += block_threads) {
                sm.src_buf_u32[w] = src32[w];
            }
            const uint32_t tail_start = full_words << 2u;
            for (uint32_t k = tail_start + tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        } else {
            for (uint32_t k = tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        }
        in_src = s_src;
    }
    __syncthreads();

    for (uint32_t i = tid; i < src_len; i += block_threads) {
        (void)atomicAdd(&sm.hist[in_src[i]], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t sum_f = 0u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            const uint32_t h = sm.hist[s];
            if (h == 0u) {
                sm.freq[s] = 0u;
            } else {
                uint32_t f = static_cast<uint32_t>(
                    (static_cast<uint64_t>(h) * static_cast<uint64_t>(kRansM) +
                     static_cast<uint64_t>(src_len >> 1u)) /
                    static_cast<uint64_t>(src_len));
                if (f == 0u) f = 1u;
                if (f > kRansM) f = kRansM;
                sm.freq[s] = static_cast<uint16_t>(f);
                sum_f += f;
            }
        }
        if (sum_f > kRansM) {
            uint32_t excess = sum_f - kRansM;
            while (excess > 0u) {
                uint32_t best_s = 0u;
                uint32_t best_f = 0u;
                for (uint32_t s = 0u; s < 256u; ++s) {
                    if (sm.freq[s] > best_f) {
                        best_f = sm.freq[s];
                        best_s = s;
                    }
                }
                --sm.freq[best_s];
                --excess;
            }
        } else if (sum_f < kRansM) {
            const uint32_t deficit = kRansM - sum_f;
            uint32_t best_s = 0u;
            uint32_t best_h = 0u;
            for (uint32_t s = 0u; s < 256u; ++s) {
                if (sm.hist[s] > best_h) {
                    best_h = sm.hist[s];
                    best_s = s;
                }
            }
            sm.freq[best_s] = static_cast<uint16_t>(static_cast<uint32_t>(sm.freq[best_s]) + deficit);
        }

        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            sm.cdf[s] = static_cast<uint16_t>(acc);
            acc += static_cast<uint32_t>(sm.freq[s]);
        }
        sm.cdf[256] = static_cast<uint16_t>(acc);
    }
    __syncthreads();

    // Pass 1 (dry run): compute exact word counts & final states per lane in registers.
    if (tid < kRansLanes) {
        const uint32_t lane = tid;
        uint32_t state = kRansL;
        uint32_t words = 0u;
        if (lane < src_len) {
            const uint32_t count = ((src_len - 1u - lane) / kRansLanes) + 1u;
            uint32_t pos = lane + (count - 1u) * kRansLanes;
            for (uint32_t step = 0u; step < count; ++step) {
                const uint8_t sym = in_src[pos];
                const uint32_t f = static_cast<uint32_t>(sm.freq[sym]);
                const uint32_t c = static_cast<uint32_t>(sm.cdf[sym]);
                if ((state >> 20u) >= f) {
                    state >>= 16u;
                    ++words;
                }
                const uint32_t q = state / f;
                state = (q << kRansLogM) + (state - q * f) + c;
                pos -= kRansLanes;
            }
        }
        sm.final_state[lane] = state;
        sm.lane_words[lane] = words;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t total_words = 0ULL;
        for (uint32_t k = 0u; k < kRansLanes; ++k) {
            sm.lane_off[k] = static_cast<uint32_t>(total_words);
            total_words += static_cast<uint64_t>(sm.lane_words[k]);
        }
        sm.lane_off[kRansLanes] = static_cast<uint32_t>(total_words);
        const uint64_t total_bytes =
            static_cast<uint64_t>(kRansHeaderBytes) + (total_words << 1u);
        if (total_bytes > static_cast<uint64_t>(max_out)) {
            s_status = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            s_out_len = 0u;
        } else {
            s_status = TQEX_CODEC_OK;
            s_out_len = static_cast<uint32_t>(total_bytes);
        }
    }
    __syncthreads();
    if (s_status != TQEX_CODEC_OK) {
        return s_status;
    }

    // Write 772-byte wire header cooperatively.
    if (tid == 0u) {
        DevWriteU32Le(dst, src_len);
    }
    for (uint32_t s = tid; s < 256u; s += block_threads) {
        DevWriteU16Le(dst + 4u + (s << 1u), sm.freq[s]);
    }
    if (tid < kRansLanes) {
        DevWriteU32Le(dst + 516u + (tid << 2u), sm.final_state[tid]);
        DevWriteU32Le(dst + 644u + (tid << 2u), sm.lane_words[tid]);
    }

    // Pass 2: emit uint16 renormalization words backwards into each lane's slice so decode reads forward.
    if (tid < kRansLanes) {
        const uint32_t lane = tid;
        uint32_t state = kRansL;
        uint32_t write_idx = sm.lane_off[lane + 1u];
        uint8_t *words_base = dst + kRansHeaderBytes;
        if (lane < src_len) {
            const uint32_t count = ((src_len - 1u - lane) / kRansLanes) + 1u;
            uint32_t pos = lane + (count - 1u) * kRansLanes;
            for (uint32_t step = 0u; step < count; ++step) {
                const uint8_t sym = in_src[pos];
                const uint32_t f = static_cast<uint32_t>(sm.freq[sym]);
                const uint32_t c = static_cast<uint32_t>(sm.cdf[sym]);
                if ((state >> 20u) >= f) {
                    --write_idx;
                    DevWriteU16Le(words_base + (write_idx << 1u),
                                  static_cast<uint16_t>(state & 0xFFFFu));
                    state >>= 16u;
                }
                const uint32_t q = state / f;
                state = (q << kRansLogM) + (state - q * f) + c;
                pos -= kRansLanes;
            }
        }
    }
    __syncthreads();
    return TQEX_CODEC_OK;
}

__global__ void CompressBatchPortableKernel(const DeviceCompressPageDesc *pages, uint32_t num_pages,
                                            const uint8_t *src_base, uint8_t *dst_base,
                                            uint8_t *scratch_base, uint32_t *out_comp_bytes,
                                            int32_t *out_status, int32_t *d_global_err) {
    __shared__ CompressScratchSmem s_buf;
    __shared__ int32_t s_status;
    __shared__ uint32_t s_out_len;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t block_threads = static_cast<uint32_t>(blockDim.x);

    for (uint32_t page_idx = static_cast<uint32_t>(blockIdx.x); page_idx < num_pages;
         page_idx += static_cast<uint32_t>(gridDim.x)) {
        const DeviceCompressPageDesc desc = pages[page_idx];
        const uint8_t *src = src_base ? (src_base + desc.src_offset) : nullptr;
        uint8_t *dst = dst_base ? (dst_base + desc.dst_offset) : nullptr;
        uint8_t *scratch =
            (scratch_base && desc.scratch_cap > 0u) ? (scratch_base + desc.scratch_offset) : nullptr;

        if (desc.codec == TQEX_CODEC_NONE) {
            if (desc.uncompressed_bytes > desc.max_compressed_bytes) {
                if (tid == 0u) {
                    RecordPageResult(page_idx, TQEX_CODEC_ERR_OUTPUT_OVERFLOW, 0u, out_comp_bytes,
                                     out_status, d_global_err);
                }
            } else {
                for (uint32_t k = tid; k < desc.uncompressed_bytes; k += block_threads) {
                    dst[k] = src[k];
                }
                if (tid == 0u) {
                    RecordPageResult(page_idx, TQEX_CODEC_OK, desc.uncompressed_bytes,
                                     out_comp_bytes, out_status, d_global_err);
                }
            }
        } else if (desc.codec == TQEX_CODEC_LZ4_RAW) {
            const uint32_t cap =
                (desc.uncompressed_bytes == 0u)
                    ? 0u
                    : ((desc.max_compressed_bytes < desc.uncompressed_bytes - 1u)
                           ? desc.max_compressed_bytes
                           : (desc.uncompressed_bytes - 1u));
            const int32_t st = EncodeLz4RawCore(tid, block_threads, src, desc.uncompressed_bytes,
                                                dst, cap, s_buf, s_status, s_out_len);
            if (tid == 0u) {
                RecordPageResult(page_idx, st, s_out_len, out_comp_bytes, out_status, d_global_err);
            }
        } else if (desc.codec == TQEX_CODEC_RANS_32) {
            const uint32_t cap =
                (desc.uncompressed_bytes == 0u)
                    ? 0u
                    : ((desc.max_compressed_bytes < desc.uncompressed_bytes - 1u)
                           ? desc.max_compressed_bytes
                           : (desc.uncompressed_bytes - 1u));
            const int32_t st = EncodeRans32Core(tid, block_threads, src, desc.uncompressed_bytes,
                                                dst, cap, s_buf.rans, s_status, s_out_len);
            if (tid == 0u) {
                RecordPageResult(page_idx, st, s_out_len, out_comp_bytes, out_status, d_global_err);
            }
        } else if (desc.codec == TQEX_CODEC_LZ4_RANS) {
            if (desc.uncompressed_bytes == 0u) {
                if (tid == 0u) {
                    RecordPageResult(page_idx, TQEX_CODEC_OK, 0u, out_comp_bytes, out_status,
                                     d_global_err);
                }
            } else if (scratch == nullptr || desc.scratch_cap < 4u) {
                if (tid == 0u) {
                    RecordPageResult(page_idx, TQEX_CODEC_ERR_OUTPUT_OVERFLOW, 0u, out_comp_bytes,
                                     out_status, d_global_err);
                }
            } else {
                const uint32_t lz4_cap =
                    (desc.scratch_cap - 4u < desc.uncompressed_bytes)
                        ? (desc.scratch_cap - 4u)
                        : desc.uncompressed_bytes;
                const int32_t st1 = EncodeLz4RawCore(tid, block_threads, src,
                                                     desc.uncompressed_bytes, scratch + 4u, lz4_cap,
                                                     s_buf, s_status, s_out_len);
                if (st1 != TQEX_CODEC_OK) {
                    if (tid == 0u) {
                        RecordPageResult(page_idx, st1, 0u, out_comp_bytes, out_status,
                                         d_global_err);
                    }
                } else {
                    const uint32_t lz4_len = s_out_len;
                    if (tid == 0u) {
                        DevWriteU32Le(scratch, lz4_len);
                    }
                    __syncthreads();
                    const uint32_t rans_cap =
                        (desc.max_compressed_bytes < desc.uncompressed_bytes - 1u)
                            ? desc.max_compressed_bytes
                            : (desc.uncompressed_bytes - 1u);
                    const int32_t st2 = EncodeRans32Core(tid, block_threads, scratch, 4u + lz4_len,
                                                         dst, rans_cap, s_buf.rans, s_status,
                                                         s_out_len);
                    if (tid == 0u) {
                        RecordPageResult(page_idx, st2, s_out_len, out_comp_bytes, out_status,
                                         d_global_err);
                    }
                }
            }
        } else {
            if (tid == 0u) {
                RecordPageResult(page_idx, TQEX_CODEC_ERR_UNSUPPORTED, 0u, out_comp_bytes,
                                 out_status, d_global_err);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Optional nvCOMP Batched Execution Helper (ZSTD / GZIP)
// ============================================================================

struct NvcompSubBatchResult {
    bool ok = false;
    int32_t device_err = TQEX_CODEC_OK;
};

NvcompSubBatchResult RunNvcompSubBatch(NvcompGetTempSizeFn get_temp_fn,
                                       NvcompDecompressAsyncFn decompress_fn,
                                       const std::vector<uint32_t> &indices,
                                       const DevicePageDesc *dev_pages, const uint8_t *d_src_base,
                                       uint8_t *d_dst_base, hipStream_t stream,
                                       uint32_t *h_actual_all, int32_t *h_status_all) {
    NvcompSubBatchResult res{};
    if (indices.empty()) {
        res.ok = true;
        return res;
    }

    const size_t n = indices.size();
    std::vector<const void *> h_comp_ptrs(n, nullptr);
    std::vector<size_t> h_comp_bytes(n, 0u);
    std::vector<size_t> h_uncomp_cap(n, 0u);
    std::vector<void *> h_uncomp_ptrs(n, nullptr);
    size_t max_chunk = 0u;

    for (size_t j = 0u; j < n; ++j) {
        const DevicePageDesc &p = dev_pages[indices[j]];
        h_comp_ptrs[j] = d_src_base ? static_cast<const void *>(d_src_base + p.src_offset) : nullptr;
        h_comp_bytes[j] = static_cast<size_t>(p.compressed_bytes);
        h_uncomp_cap[j] = static_cast<size_t>(p.expected_uncompressed_bytes);
        h_uncomp_ptrs[j] = d_dst_base ? static_cast<void *>(d_dst_base + p.dst_offset) : nullptr;
        if (h_uncomp_cap[j] > max_chunk) {
            max_chunk = h_uncomp_cap[j];
        }
    }

    size_t temp_bytes = 0u;
    if (get_temp_fn(n, max_chunk, &temp_bytes) != 0) {
        for (uint32_t idx : indices) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        res.ok = true;
        return res;
    }

    const void **d_comp_ptrs = nullptr;
    size_t *d_comp_bytes = nullptr;
    size_t *d_uncomp_cap = nullptr;
    size_t *d_actual_bytes = nullptr;
    void **d_uncomp_ptrs = nullptr;
    int *d_statuses = nullptr;
    void *d_temp = nullptr;

    auto cleanup = [&]() {
        if (d_temp) (void)hipFree(d_temp);
        if (d_statuses) (void)hipFree(d_statuses);
        if (d_uncomp_ptrs) (void)hipFree(d_uncomp_ptrs);
        if (d_actual_bytes) (void)hipFree(d_actual_bytes);
        if (d_uncomp_cap) (void)hipFree(d_uncomp_cap);
        if (d_comp_bytes) (void)hipFree(d_comp_bytes);
        if (d_comp_ptrs) (void)hipFree(d_comp_ptrs);
    };

    if (hipMalloc(&d_comp_ptrs, n * sizeof(const void *)) != hipSuccess ||
        hipMalloc(&d_comp_bytes, n * sizeof(size_t)) != hipSuccess ||
        hipMalloc(&d_uncomp_cap, n * sizeof(size_t)) != hipSuccess ||
        hipMalloc(&d_actual_bytes, n * sizeof(size_t)) != hipSuccess ||
        hipMalloc(&d_uncomp_ptrs, n * sizeof(void *)) != hipSuccess ||
        hipMalloc(&d_statuses, n * sizeof(int)) != hipSuccess ||
        (temp_bytes > 0u && hipMalloc(&d_temp, temp_bytes) != hipSuccess)) {
        (void)hipGetLastError();
        cleanup();
        res.device_err = TQEX_CODEC_ERR_DEVICE;
        return res;
    }

    if (hipMemcpyAsync(d_comp_ptrs, h_comp_ptrs.data(), n * sizeof(const void *),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_comp_bytes, h_comp_bytes.data(), n * sizeof(size_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_uncomp_cap, h_uncomp_cap.data(), n * sizeof(size_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_uncomp_ptrs, h_uncomp_ptrs.data(), n * sizeof(void *),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)hipGetLastError();
        cleanup();
        res.device_err = TQEX_CODEC_ERR_DEVICE;
        return res;
    }

    const int nv_rc =
        decompress_fn(d_comp_ptrs, d_comp_bytes, d_uncomp_cap, d_actual_bytes, n, d_temp,
                      temp_bytes, d_uncomp_ptrs, d_statuses, stream);
    if (nv_rc != 0) {
        (void)hipStreamSynchronize(stream);
        (void)hipGetLastError();
        cleanup();
        for (uint32_t idx : indices) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        res.ok = true;
        return res;
    }

    std::vector<size_t> h_actual_sub(n, 0u);
    std::vector<int> h_status_sub(n, 0);
    if (hipMemcpyAsync(h_actual_sub.data(), d_actual_bytes, n * sizeof(size_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_status_sub.data(), d_statuses, n * sizeof(int), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        cleanup();
        res.device_err = TQEX_CODEC_ERR_DEVICE;
        return res;
    }

    cleanup();

    for (size_t j = 0u; j < n; ++j) {
        const uint32_t idx = indices[j];
        const uint32_t exp_bytes = dev_pages[idx].expected_uncompressed_bytes;
        if (h_status_sub[j] != 0) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = (h_actual_sub[j] > static_cast<size_t>(exp_bytes))
                                    ? TQEX_CODEC_ERR_OUTPUT_OVERFLOW
                                    : TQEX_CODEC_ERR_CORRUPT_INPUT;
        } else if (h_actual_sub[j] != static_cast<size_t>(exp_bytes)) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = (h_actual_sub[j] > static_cast<size_t>(exp_bytes))
                                    ? TQEX_CODEC_ERR_OUTPUT_OVERFLOW
                                    : TQEX_CODEC_ERR_CORRUPT_INPUT;
        } else {
            h_actual_all[idx] = exp_bytes;
            h_status_all[idx] = TQEX_CODEC_OK;
        }
    }
    res.ok = true;
    return res;
}

} // namespace
} // namespace tqex_gpu_codec_internal

extern "C" uint32_t tqex_gpu_codec_probe_v1(void) {
    using namespace tqex_gpu_codec_internal;
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) {
        return static_cast<uint32_t>(TQEX_CODEC_CAP_NONE);
    }
    // In-tree portable GPU kernels cover SNAPPY, LZ4_RAW, ZSTD, RANS_32, LZ4_RANS
    // across both NVIDIA CUDA and AMD ROCm HIP with zero external dependencies.
    uint32_t caps = static_cast<uint32_t>(TQEX_CODEC_CAP_SNAPPY) |
                    static_cast<uint32_t>(TQEX_CODEC_CAP_LZ4_RAW) |
                    static_cast<uint32_t>(TQEX_CODEC_CAP_ZSTD) |
                    static_cast<uint32_t>(TQEX_CODEC_CAP_RANS_32) |
                    static_cast<uint32_t>(TQEX_CODEC_CAP_LZ4_RANS) |
                    static_cast<uint32_t>(TQEX_CODEC_CAP_COMPRESS);
    const auto &nvcomp = NvcompDispatch::Instance();
    if (nvcomp.has_gzip) {
        caps |= static_cast<uint32_t>(TQEX_CODEC_CAP_GZIP);
    }
    return caps;
}

extern "C" int32_t tqex_gpu_decompress_batch_v1(const TqexGpuCodecPageDesc *pages,
                                                uint32_t num_pages, const uint8_t *src_buf,
                                                size_t src_total_bytes, uint8_t *dst_buf,
                                                size_t dst_total_bytes, uint32_t io_flags,
                                                void *stream_opaque, uint32_t *out_actual_bytes,
                                                int32_t *out_page_status) {
    using namespace tqex_gpu_codec_internal;

    // 1. Strict overflow-safe host-side pre-validation before touching any GPU state.
    if ((io_flags & ~kValidIoFlags) != 0u) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (num_pages == 0u) {
        return TQEX_CODEC_OK;
    }
    if (pages == nullptr) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if ((src_total_bytes > 0u && src_buf == nullptr) ||
        (dst_total_bytes > 0u && dst_buf == nullptr)) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }

    const auto &nvcomp = NvcompDispatch::Instance();
    const uint64_t src_tot = static_cast<uint64_t>(src_total_bytes);
    const uint64_t dst_tot = static_cast<uint64_t>(dst_total_bytes);

    uint64_t min_src_off = UINT64_MAX;
    uint64_t max_src_end = 0u;
    uint64_t sum_comp_bytes = 0u;
    uint64_t sum_exp_bytes = 0u;

    uint32_t portable_work_pages = 0u;
    uint32_t unsupported_pages = 0u;
    uint32_t max_portable_zstd_exp = 0u;
    std::vector<uint32_t> portable_zstd_indices;
    std::vector<uint32_t> zstd_indices;
    std::vector<uint32_t> gzip_indices;

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const TqexGpuCodecPageDesc &p = pages[i];
        if (p.flags != 0u) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        const uint64_t src_off = p.src_offset;
        const uint64_t comp_len = static_cast<uint64_t>(p.compressed_bytes);
        const uint64_t dst_off = p.dst_offset;
        const uint64_t exp_len = static_cast<uint64_t>(p.expected_uncompressed_bytes);

        if (src_off > src_tot || comp_len > src_tot - src_off) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (dst_off > dst_tot || exp_len > dst_tot - dst_off) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (comp_len > 0u && src_buf == nullptr) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (exp_len > 0u && dst_buf == nullptr) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }

        if (comp_len > 0u) {
            if (src_off < min_src_off) {
                min_src_off = src_off;
            }
            if (src_off + comp_len > max_src_end) {
                max_src_end = src_off + comp_len;
            }
        }
        if (comp_len > UINT64_MAX - sum_comp_bytes || exp_len > UINT64_MAX - sum_exp_bytes) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        sum_comp_bytes += comp_len;
        sum_exp_bytes += exp_len;

        if (p.codec == TQEX_CODEC_NONE || p.codec == TQEX_CODEC_SNAPPY ||
            p.codec == TQEX_CODEC_LZ4_RAW || p.codec == TQEX_CODEC_RANS_32 ||
            p.codec == TQEX_CODEC_LZ4_RANS) {
            ++portable_work_pages;
        } else if (p.codec == TQEX_CODEC_ZSTD) {
            if (nvcomp.has_zstd) {
                zstd_indices.push_back(i);
            } else {
                portable_zstd_indices.push_back(i);
                if (p.expected_uncompressed_bytes > max_portable_zstd_exp) {
                    max_portable_zstd_exp = p.expected_uncompressed_bytes;
                }
            }
        } else if (p.codec == TQEX_CODEC_GZIP && nvcomp.has_gzip) {
            gzip_indices.push_back(i);
        } else {
            ++unsupported_pages;
        }
    }

    // Fast fail-closed path when every page in the batch requests an unsupported codec.
    if (portable_work_pages == 0u && portable_zstd_indices.empty() && zstd_indices.empty() &&
        gzip_indices.empty()) {
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (out_actual_bytes) {
                out_actual_bytes[i] = 0u;
            }
            if (out_page_status) {
                out_page_status[i] = TQEX_CODEC_ERR_UNSUPPORTED;
            }
        }
        return TQEX_CODEC_ERR_UNSUPPORTED;
    }

    // 2. Ensure active GPU device & acquire reusable stream/staging workspace.
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) {
        return TQEX_CODEC_ERR_DEVICE;
    }

    const bool src_is_device = (io_flags & TQEX_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TQEX_CODEC_FLAG_DST_DEVICE) != 0u;

    // Declare host staging vector before lease so lease's destructor always synchronizes
    // the stream before h_src_compact is released on any early-return error path.
    std::vector<uint8_t> h_src_compact;

    CodecWorkspaceLease lease;
    if (!lease.Acquire(dev, reinterpret_cast<hipStream_t>(stream_opaque))) {
        return TQEX_CODEC_ERR_DEVICE;
    }
    hipStream_t stream = lease.stream();

    // Acquire reusable persistent-block literal scratch when portable Zstd pages are present.
    tqex_gpu_zstd::ZstdScratchLease zstd_lease;
    if (!portable_zstd_indices.empty()) {
        if (!zstd_lease.Acquire(dev, static_cast<uint32_t>(portable_zstd_indices.size()),
                                max_portable_zstd_exp, stream)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
    }

    // 3. Plan packed metadata buffer layout:
    //    [DevicePageDesc[num_pages] | (optional zstd_indices) | global_err | actual | status]
    const bool need_zstd_idx_table =
        (!portable_zstd_indices.empty() && portable_zstd_indices.size() < num_pages);
    const size_t desc_bytes = static_cast<size_t>(num_pages) * sizeof(DevicePageDesc);
    const size_t off_zstd_idx = AlignUp64(desc_bytes);
    const size_t zstd_idx_bytes =
        need_zstd_idx_table ? (portable_zstd_indices.size() * sizeof(uint32_t)) : 0u;
    const size_t off_err = AlignUp64(off_zstd_idx + zstd_idx_bytes);
    const size_t off_actual = AlignUp64(off_err + sizeof(int32_t));
    const size_t off_status =
        AlignUp64(off_actual + static_cast<size_t>(num_pages) * sizeof(uint32_t));
    const size_t meta_total =
        AlignUp64(off_status + static_cast<size_t>(num_pages) * sizeof(int32_t));

    uint8_t *d_meta = nullptr;
    uint8_t *h_meta = nullptr;
    if (!lease.EnsureMeta(meta_total, &d_meta, &h_meta)) {
        return TQEX_CODEC_ERR_DEVICE;
    }

    auto *h_dev_pages = reinterpret_cast<DevicePageDesc *>(h_meta);
    if (need_zstd_idx_table) {
        std::memcpy(h_meta + off_zstd_idx, portable_zstd_indices.data(), zstd_idx_bytes);
    }
    auto *h_global_err = reinterpret_cast<int32_t *>(h_meta + off_err);
    auto *h_actual = reinterpret_cast<uint32_t *>(h_meta + off_actual);
    auto *h_status = reinterpret_cast<int32_t *>(h_meta + off_status);
    *h_global_err = 0;

    // 4. Plan source staging (H2D when host-resident, zero-copy when device-resident).
    const uint8_t *d_src_base = nullptr;
    bool use_span_h2d = false;
    size_t src_stage_bytes = 0u;

    if (src_is_device) {
        d_src_base = src_buf;
    } else if (sum_comp_bytes > 0u) {
        const uint64_t src_span = max_src_end - min_src_off;
        if (src_span <= sum_comp_bytes + kSparseSrcGapThreshold) {
            use_span_h2d = true;
            src_stage_bytes = static_cast<size_t>(src_span);
        } else {
            src_stage_bytes = static_cast<size_t>(sum_comp_bytes);
            h_src_compact.resize(src_stage_bytes);
        }
        uint8_t *d_src_stage = nullptr;
        if (!lease.EnsureSrcStage(src_stage_bytes, &d_src_stage)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        d_src_base = d_src_stage;
    }

    // 5. Plan destination staging (compact isolated slices on device when host-resident,
    //    direct in-place VRAM writes when device-resident).
    uint8_t *d_dst_base = nullptr;
    bool host_dst_contiguous = !dst_is_device;
    uint64_t host_dst_base_off = 0u;
    bool host_dst_has_nonempty = false;

    if (dst_is_device) {
        d_dst_base = dst_buf;
    } else if (sum_exp_bytes > 0u) {
        uint8_t *d_dst_stage = nullptr;
        if (!lease.EnsureDstStage(static_cast<size_t>(sum_exp_bytes), &d_dst_stage)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        d_dst_base = d_dst_stage;
    }

    uint64_t total_scratch_bytes = 0u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        if (pages[i].codec == TQEX_CODEC_LZ4_RANS && pages[i].expected_uncompressed_bytes > 0u) {
            const uint64_t exp = static_cast<uint64_t>(pages[i].expected_uncompressed_bytes);
            const uint64_t need = AlignUp64(static_cast<size_t>(exp + (exp / 255u) + 32u));
            if (need > UINT64_MAX - total_scratch_bytes) {
                return TQEX_CODEC_ERR_INVALID_ARG;
            }
            total_scratch_bytes += need;
        }
    }

    uint8_t *d_scratch_base = nullptr;
    if (total_scratch_bytes > 0u) {
        if (!lease.EnsureScratchStage(static_cast<size_t>(total_scratch_bytes), &d_scratch_base)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
    }

    uint64_t compact_src_cursor = 0u;
    uint64_t compact_dst_cursor = 0u;
    uint64_t scratch_cursor = 0u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        const TqexGpuCodecPageDesc &p = pages[i];
        DevicePageDesc dp{};
        dp.compressed_bytes = p.compressed_bytes;
        dp.expected_uncompressed_bytes = p.expected_uncompressed_bytes;
        dp.codec = p.codec;
        dp.flags = 0u;
        dp.scratch_offset = 0u;
        dp.scratch_cap = 0u;
        if (p.codec == TQEX_CODEC_LZ4_RANS && p.expected_uncompressed_bytes > 0u) {
            const uint64_t exp = static_cast<uint64_t>(p.expected_uncompressed_bytes);
            const uint64_t need = AlignUp64(static_cast<size_t>(exp + (exp / 255u) + 32u));
            dp.scratch_offset = scratch_cursor;
            dp.scratch_cap = static_cast<uint32_t>(need);
            scratch_cursor += need;
        }
        if (p.codec == TQEX_CODEC_ZSTD || (p.codec == TQEX_CODEC_GZIP && nvcomp.has_gzip)) {
            dp.flags |= kDevPageSkipPortable;
        }

        if (src_is_device || p.compressed_bytes == 0u) {
            dp.src_offset = src_is_device ? p.src_offset : 0u;
        } else if (use_span_h2d) {
            dp.src_offset = p.src_offset - min_src_off;
        } else {
            dp.src_offset = compact_src_cursor;
            std::memcpy(h_src_compact.data() + compact_src_cursor, src_buf + p.src_offset,
                        p.compressed_bytes);
            compact_src_cursor += static_cast<uint64_t>(p.compressed_bytes);
        }

        if (dst_is_device) {
            dp.dst_offset = p.dst_offset;
        } else {
            dp.dst_offset = compact_dst_cursor;
            if (p.expected_uncompressed_bytes > 0u) {
                if (!host_dst_has_nonempty) {
                    host_dst_base_off = p.dst_offset;
                    host_dst_has_nonempty = true;
                } else if (p.dst_offset < host_dst_base_off ||
                           (p.dst_offset - host_dst_base_off) != compact_dst_cursor) {
                    host_dst_contiguous = false;
                }
            }
            compact_dst_cursor += static_cast<uint64_t>(p.expected_uncompressed_bytes);
        }

        h_dev_pages[i] = dp;
    }

    // 6. Stage host source bytes + device page descriptors H2D on stream.
    if (!src_is_device && src_stage_bytes > 0u) {
        const uint8_t *h_src_ptr =
            use_span_h2d ? (src_buf + min_src_off) : h_src_compact.data();
        if (hipMemcpyAsync(const_cast<uint8_t *>(d_src_base), h_src_ptr, src_stage_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();
    }

    const size_t h2d_meta_bytes = off_err + sizeof(int32_t);
    if (hipMemcpyAsync(d_meta, h_meta, h2d_meta_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    // 7. Launch portable batched GPU decompression kernels for NONE / SNAPPY / LZ4_RAW /
    //    RANS_32 / LZ4_RANS and in-tree portable RFC 8878 ZSTD back-to-back on `stream`,
    //    followed by ONE single D2H status readback + sync.
    const bool run_portable_kernel = (portable_work_pages > 0u || unsupported_pages > 0u);
    const bool run_portable_zstd = !portable_zstd_indices.empty();
    auto *d_dev_pages = reinterpret_cast<const DevicePageDesc *>(d_meta);
    const uint32_t *d_zstd_idx =
        need_zstd_idx_table ? reinterpret_cast<const uint32_t *>(d_meta + off_zstd_idx) : nullptr;
    auto *d_global_err = reinterpret_cast<int32_t *>(d_meta + off_err);
    auto *d_actual = reinterpret_cast<uint32_t *>(d_meta + off_actual);
    auto *d_status = reinterpret_cast<int32_t *>(d_meta + off_status);

    if (run_portable_kernel || run_portable_zstd) {
        if (run_portable_kernel) {
            const uint32_t grid_blocks = std::min<uint32_t>(num_pages, kMaxGridBlocks);
            DecompressBatchPortableKernel<<<grid_blocks, kCodecBlockThreads, 0, stream>>>(
                d_dev_pages, num_pages, d_src_base, d_dst_base, d_scratch_base, d_actual, d_status,
                d_global_err);
            if (hipGetLastError() != hipSuccess) {
                (void)hipStreamSynchronize(stream);
                (void)hipGetLastError();
                lease.ClearStreamDirty();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }
        if (run_portable_zstd) {
            const uint32_t zstd_items =
                need_zstd_idx_table ? static_cast<uint32_t>(portable_zstd_indices.size())
                                    : num_pages;
            zstd_lease.MarkStreamDirty();
            if (tqex_gpu_zstd::LaunchPortableZstdDecompressBatch(
                    d_dev_pages, d_zstd_idx, zstd_items, d_src_base, d_dst_base, zstd_lease,
                    d_actual, d_status, d_global_err, stream) != hipSuccess) {
                (void)hipStreamSynchronize(stream);
                (void)hipGetLastError();
                lease.ClearStreamDirty();
                zstd_lease.ClearStreamDirty();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }
        if (hipMemcpyAsync(h_meta + off_err, d_meta + off_err, meta_total - off_err,
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            lease.ClearStreamDirty();
            zstd_lease.ClearStreamDirty();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();
        zstd_lease.ClearStreamDirty();
    } else {
        for (uint32_t i = 0u; i < num_pages; ++i) {
            h_actual[i] = 0u;
            h_status[i] = TQEX_CODEC_OK;
        }
    }

    // 8. Run optional runtime-bound nvCOMP sub-batches for ZSTD / GZIP when present.
    if (!zstd_indices.empty()) {
        const auto r = RunNvcompSubBatch(nvcomp.zstd_get_temp, nvcomp.zstd_decompress, zstd_indices,
                                         h_dev_pages, d_src_base, d_dst_base, stream, h_actual,
                                         h_status);
        if (!r.ok) {
            return r.device_err;
        }
        lease.ClearStreamDirty();
    }
    if (!gzip_indices.empty()) {
        const auto r = RunNvcompSubBatch(nvcomp.gzip_get_temp, nvcomp.gzip_decompress, gzip_indices,
                                         h_dev_pages, d_src_base, d_dst_base, stream, h_actual,
                                         h_status);
        if (!r.ok) {
            return r.device_err;
        }
        lease.ClearStreamDirty();
    }

    // 9. Determine deterministic overall status and populate caller per-page outputs.
    int32_t overall_status = TQEX_CODEC_OK;
    bool all_pages_ok = true;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        if (h_status[i] != TQEX_CODEC_OK) {
            all_pages_ok = false;
            if (overall_status == TQEX_CODEC_OK) {
                overall_status = h_status[i];
            }
        }
        if (out_actual_bytes) {
            out_actual_bytes[i] = h_actual[i];
        }
        if (out_page_status) {
            out_page_status[i] = h_status[i];
        }
    }
    if (overall_status == TQEX_CODEC_OK && *h_global_err != 0) {
        overall_status = *h_global_err;
        all_pages_ok = false;
    }

    // 10. Copy uncompressed outputs D2H when dst_buf is host-resident.
    //     Contiguous all-OK batches use a single direct D2H transfer; sparse/gap or partial-error
    //     batches copy only successful pages to their exact slices so surrounding sentinel bytes
    //     and gap regions in dst_buf are never modified.
    if (!dst_is_device && sum_exp_bytes > 0u) {
        if (all_pages_ok && host_dst_contiguous && host_dst_has_nonempty) {
            if (hipMemcpyAsync(dst_buf + host_dst_base_off, d_dst_base,
                               static_cast<size_t>(sum_exp_bytes), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else {
            bool any_ok_nonempty = false;
            for (uint32_t i = 0u; i < num_pages; ++i) {
                if (h_status[i] == TQEX_CODEC_OK && h_actual[i] > 0u) {
                    any_ok_nonempty = true;
                    break;
                }
            }
            if (any_ok_nonempty) {
                std::vector<uint8_t> h_dst_tmp(static_cast<size_t>(sum_exp_bytes));
                if (hipMemcpyAsync(h_dst_tmp.data(), d_dst_base, static_cast<size_t>(sum_exp_bytes),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TQEX_CODEC_ERR_DEVICE;
                }
                for (uint32_t i = 0u; i < num_pages; ++i) {
                    if (h_status[i] == TQEX_CODEC_OK && h_actual[i] > 0u) {
                        std::memcpy(dst_buf + pages[i].dst_offset,
                                    h_dst_tmp.data() + h_dev_pages[i].dst_offset, h_actual[i]);
                    }
                }
            }
        }
    }

    return overall_status;
}

extern "C" int32_t tqex_gpu_compress_batch_v1(const TqexGpuCodecCompressPageDesc *pages,
                                              uint32_t num_pages, const uint8_t *src_buf,
                                              size_t src_total_bytes, uint8_t *dst_buf,
                                              size_t dst_total_bytes, uint32_t io_flags,
                                              void *stream_opaque, uint32_t *out_compressed_bytes,
                                              int32_t *out_page_status) {
    using namespace tqex_gpu_codec_internal;

    if ((io_flags & ~kValidIoFlags) != 0u) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (num_pages == 0u) {
        return TQEX_CODEC_OK;
    }
    if (pages == nullptr) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if ((src_total_bytes > 0u && src_buf == nullptr) ||
        (dst_total_bytes > 0u && dst_buf == nullptr)) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }

    const uint64_t src_tot = static_cast<uint64_t>(src_total_bytes);
    const uint64_t dst_tot = static_cast<uint64_t>(dst_total_bytes);

    uint64_t min_src_off = UINT64_MAX;
    uint64_t max_src_end = 0u;
    uint64_t sum_src_bytes = 0u;
    uint64_t sum_dst_cap_bytes = 0u;
    uint64_t total_scratch_bytes = 0u;
    uint32_t supported_pages = 0u;

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const TqexGpuCodecCompressPageDesc &p = pages[i];
        if (p.flags != 0u) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        const uint64_t src_off = p.src_offset;
        const uint64_t raw_len = static_cast<uint64_t>(p.uncompressed_bytes);
        const uint64_t dst_off = p.dst_offset;
        const uint64_t dst_cap = static_cast<uint64_t>(p.max_compressed_bytes);

        if (src_off > src_tot || raw_len > src_tot - src_off) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (dst_off > dst_tot || dst_cap > dst_tot - dst_off) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (raw_len > 0u && src_buf == nullptr) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (dst_cap > 0u && dst_buf == nullptr) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (raw_len > 0u) {
            if (src_off < min_src_off) min_src_off = src_off;
            if (src_off + raw_len > max_src_end) max_src_end = src_off + raw_len;
        }
        if (raw_len > UINT64_MAX - sum_src_bytes || dst_cap > UINT64_MAX - sum_dst_cap_bytes) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        sum_src_bytes += raw_len;
        sum_dst_cap_bytes += dst_cap;

        if (p.codec == TQEX_CODEC_NONE || p.codec == TQEX_CODEC_LZ4_RAW ||
            p.codec == TQEX_CODEC_RANS_32 || p.codec == TQEX_CODEC_LZ4_RANS) {
            ++supported_pages;
            if (p.codec == TQEX_CODEC_LZ4_RANS && raw_len > 0u) {
                const uint64_t need = AlignUp64(static_cast<size_t>(raw_len + 16u));
                if (need > UINT64_MAX - total_scratch_bytes) {
                    return TQEX_CODEC_ERR_INVALID_ARG;
                }
                total_scratch_bytes += need;
            }
        }
    }

    if (supported_pages == 0u) {
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (out_compressed_bytes) out_compressed_bytes[i] = 0u;
            if (out_page_status) out_page_status[i] = TQEX_CODEC_ERR_UNSUPPORTED;
        }
        return TQEX_CODEC_ERR_UNSUPPORTED;
    }

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) {
        return TQEX_CODEC_ERR_DEVICE;
    }

    const bool src_is_device = (io_flags & TQEX_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TQEX_CODEC_FLAG_DST_DEVICE) != 0u;

    std::vector<uint8_t> h_src_compact;

    CodecWorkspaceLease lease;
    if (!lease.Acquire(dev, reinterpret_cast<hipStream_t>(stream_opaque))) {
        return TQEX_CODEC_ERR_DEVICE;
    }
    hipStream_t stream = lease.stream();

    const size_t desc_bytes = static_cast<size_t>(num_pages) * sizeof(DeviceCompressPageDesc);
    const size_t off_err = AlignUp64(desc_bytes);
    const size_t off_actual = AlignUp64(off_err + sizeof(int32_t));
    const size_t off_status =
        AlignUp64(off_actual + static_cast<size_t>(num_pages) * sizeof(uint32_t));
    const size_t meta_total =
        AlignUp64(off_status + static_cast<size_t>(num_pages) * sizeof(int32_t));

    uint8_t *d_meta = nullptr;
    uint8_t *h_meta = nullptr;
    if (!lease.EnsureMeta(meta_total, &d_meta, &h_meta)) {
        return TQEX_CODEC_ERR_DEVICE;
    }

    auto *h_dev_pages = reinterpret_cast<DeviceCompressPageDesc *>(h_meta);
    auto *h_global_err = reinterpret_cast<int32_t *>(h_meta + off_err);
    auto *h_actual = reinterpret_cast<uint32_t *>(h_meta + off_actual);
    auto *h_status = reinterpret_cast<int32_t *>(h_meta + off_status);
    *h_global_err = 0;

    const uint8_t *d_src_base = nullptr;
    bool use_span_h2d = false;
    size_t src_stage_bytes = 0u;
    if (src_is_device) {
        d_src_base = src_buf;
    } else if (sum_src_bytes > 0u) {
        const uint64_t src_span = max_src_end - min_src_off;
        if (src_span <= sum_src_bytes + kSparseSrcGapThreshold) {
            use_span_h2d = true;
            src_stage_bytes = static_cast<size_t>(src_span);
        } else {
            src_stage_bytes = static_cast<size_t>(sum_src_bytes);
            h_src_compact.resize(src_stage_bytes);
        }
        uint8_t *d_src_stage = nullptr;
        if (!lease.EnsureSrcStage(src_stage_bytes, &d_src_stage)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        d_src_base = d_src_stage;
    }

    uint8_t *d_dst_base = nullptr;
    if (dst_is_device) {
        d_dst_base = dst_buf;
    } else if (sum_dst_cap_bytes > 0u) {
        uint8_t *d_dst_stage = nullptr;
        if (!lease.EnsureDstStage(static_cast<size_t>(sum_dst_cap_bytes), &d_dst_stage)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        d_dst_base = d_dst_stage;
    }

    uint8_t *d_scratch_base = nullptr;
    if (total_scratch_bytes > 0u) {
        if (!lease.EnsureScratchStage(static_cast<size_t>(total_scratch_bytes), &d_scratch_base)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
    }

    uint64_t compact_src_cursor = 0u;
    uint64_t compact_dst_cursor = 0u;
    uint64_t scratch_cursor = 0u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        const TqexGpuCodecCompressPageDesc &p = pages[i];
        DeviceCompressPageDesc dp{};
        dp.uncompressed_bytes = p.uncompressed_bytes;
        dp.max_compressed_bytes = p.max_compressed_bytes;
        dp.codec = p.codec;
        dp.flags = 0u;
        dp.scratch_offset = 0u;
        dp.scratch_cap = 0u;
        if (p.codec == TQEX_CODEC_LZ4_RANS && p.uncompressed_bytes > 0u) {
            const uint64_t need =
                AlignUp64(static_cast<size_t>(static_cast<uint64_t>(p.uncompressed_bytes) + 16u));
            dp.scratch_offset = scratch_cursor;
            dp.scratch_cap = static_cast<uint32_t>(need);
            scratch_cursor += need;
        }

        if (src_is_device || p.uncompressed_bytes == 0u) {
            dp.src_offset = src_is_device ? p.src_offset : 0u;
        } else if (use_span_h2d) {
            dp.src_offset = p.src_offset - min_src_off;
        } else {
            dp.src_offset = compact_src_cursor;
            std::memcpy(h_src_compact.data() + compact_src_cursor, src_buf + p.src_offset,
                        p.uncompressed_bytes);
            compact_src_cursor += static_cast<uint64_t>(p.uncompressed_bytes);
        }

        if (dst_is_device) {
            dp.dst_offset = p.dst_offset;
        } else {
            dp.dst_offset = compact_dst_cursor;
            compact_dst_cursor += static_cast<uint64_t>(p.max_compressed_bytes);
        }

        h_dev_pages[i] = dp;
    }

    if (!src_is_device && src_stage_bytes > 0u) {
        const uint8_t *h_src_ptr =
            use_span_h2d ? (src_buf + min_src_off) : h_src_compact.data();
        if (hipMemcpyAsync(const_cast<uint8_t *>(d_src_base), h_src_ptr, src_stage_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();
    }

    const size_t h2d_meta_bytes = off_err + sizeof(int32_t);
    if (hipMemcpyAsync(d_meta, h_meta, h2d_meta_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    auto *d_dev_pages = reinterpret_cast<const DeviceCompressPageDesc *>(d_meta);
    auto *d_global_err = reinterpret_cast<int32_t *>(d_meta + off_err);
    auto *d_actual = reinterpret_cast<uint32_t *>(d_meta + off_actual);
    auto *d_status = reinterpret_cast<int32_t *>(d_meta + off_status);

    const uint32_t grid_blocks = std::min<uint32_t>(num_pages, kMaxGridBlocks);
    CompressBatchPortableKernel<<<grid_blocks, kCodecBlockThreads, 0, stream>>>(
        d_dev_pages, num_pages, d_src_base, d_dst_base, d_scratch_base, d_actual, d_status,
        d_global_err);
    if (hipGetLastError() != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        (void)hipGetLastError();
        lease.ClearStreamDirty();
        return TQEX_CODEC_ERR_DEVICE;
    }
    if (hipMemcpyAsync(h_meta + off_err, d_meta + off_err, meta_total - off_err,
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        lease.ClearStreamDirty();
        return TQEX_CODEC_ERR_DEVICE;
    }
    lease.ClearStreamDirty();

    int32_t overall_status = TQEX_CODEC_OK;
    bool any_ok_nonempty = false;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        if (h_status[i] != TQEX_CODEC_OK) {
            if (overall_status == TQEX_CODEC_OK) {
                overall_status = h_status[i];
            }
        } else if (h_actual[i] > 0u) {
            any_ok_nonempty = true;
        }
        if (out_compressed_bytes) {
            out_compressed_bytes[i] = h_actual[i];
        }
        if (out_page_status) {
            out_page_status[i] = h_status[i];
        }
    }
    if (overall_status == TQEX_CODEC_OK && *h_global_err != 0) {
        overall_status = *h_global_err;
    }

    if (!dst_is_device && any_ok_nonempty && sum_dst_cap_bytes > 0u) {
        if (num_pages == 1u && h_status[0] == TQEX_CODEC_OK) {
            if (hipMemcpyAsync(dst_buf + pages[0].dst_offset, d_dst_base,
                               static_cast<size_t>(h_actual[0]), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else {
            std::vector<uint8_t> h_dst_tmp(static_cast<size_t>(sum_dst_cap_bytes));
            if (hipMemcpyAsync(h_dst_tmp.data(), d_dst_base, static_cast<size_t>(sum_dst_cap_bytes),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            for (uint32_t i = 0u; i < num_pages; ++i) {
                if (h_status[i] == TQEX_CODEC_OK && h_actual[i] > 0u) {
                    std::memcpy(dst_buf + pages[i].dst_offset,
                                h_dst_tmp.data() + h_dev_pages[i].dst_offset, h_actual[i]);
                }
            }
        }
    }

    return overall_status;
}
