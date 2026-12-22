// SPDX-License-Identifier: Apache-2.0
// Portable CUDA/ROCm GPU-Native Parquet Inner Page Decoder (Zero Host Bounce).
// Supports DEF_LEVELS_RLE (V1/V2), PLAIN (fixed/bool/FLBA/VARCHAR), RLE_DICTIONARY
// (fixed, VARCHAR flat, and VARCHAR_DICT_TRANSIENT u32 codes), DELTA_BINARY_PACKED,
// and BYTE_STREAM_SPLIT. Wave32/wave64 safe with zero vendor warp-mask intrinsics.

#include "runtime/gpu_compat.hpp"
#include "runtime/prim_compat.hpp"
#include "storage/parquet_gpu_decode.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

namespace tenzza::storage::parquet_gpu {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kDefTileWords = 32u;
constexpr uint32_t kDefTileRows = kDefTileWords * 64u;
constexpr uint32_t kDictRunBatch = 64u;
constexpr size_t kWorkspaceAlign = 256u;
constexpr size_t kMaxWorkspacesPerDevice = 8u;

inline size_t AlignUp(size_t value, size_t align) {
    return (value + (align - 1u)) & ~(align - 1u);
}

inline uint32_t GridForItems(uint64_t items, uint32_t block_threads = kBlockThreads) {
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + block_threads - 1u) / block_threads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

class DeviceScope {
public:
    bool Select(int device) {
        if (hipGetDevice(&previous_) != hipSuccess) return false;
        if (previous_ == device) return true;
        changed_ = (hipSetDevice(device) == hipSuccess);
        return changed_;
    }

    ~DeviceScope() {
        if (changed_) (void)hipSetDevice(previous_);
    }

private:
    int previous_ = 0;
    bool changed_ = false;
};

// ============================================================================
// Persistent Per-Device Scratch Workspace Pool (Zero Per-Call hipMalloc)
// ============================================================================

struct DecodeWorkspace {
    int device = 0;
    uint8_t *d_scratch = nullptr;
    size_t d_scratch_cap = 0u;
    uint8_t *h_meta = nullptr;
    size_t h_meta_cap = 0u;
    DecodeControl *h_ctrl = nullptr;

    TenzzaStatus Ensure(size_t need_device, size_t need_host) {
        if (!h_ctrl) {
            if (hipHostMalloc(&h_ctrl, sizeof(DecodeControl), hipHostMallocDefault) != hipSuccess) {
                return TENZZA_ERR_DEVICE_ALLOC;
            }
        }
        if (need_device > d_scratch_cap) {
            const size_t next_cap = std::max(need_device, d_scratch_cap * 2u);
            if (d_scratch) {
                (void)hipFree(d_scratch);
                d_scratch = nullptr;
                d_scratch_cap = 0u;
            }
            if (hipMalloc(&d_scratch, next_cap) != hipSuccess) {
                return TENZZA_ERR_DEVICE_ALLOC;
            }
            d_scratch_cap = next_cap;
        }
        if (need_host > h_meta_cap) {
            const size_t next_cap = std::max(need_host, h_meta_cap * 2u);
            if (h_meta) {
                (void)hipHostFree(h_meta);
                h_meta = nullptr;
                h_meta_cap = 0u;
            }
            if (hipHostMalloc(&h_meta, next_cap, hipHostMallocDefault) != hipSuccess) {
                return TENZZA_ERR_DEVICE_ALLOC;
            }
            h_meta_cap = next_cap;
        }
        return TENZZA_OK;
    }
};

class WorkspacePool {
public:
    static WorkspacePool &Instance() {
        // Immortal singleton so process exit never races GPU runtime teardown.
        static WorkspacePool *pool = new WorkspacePool();
        return *pool;
    }

    struct Lease {
        WorkspacePool *pool = nullptr;
        DecodeWorkspace *ws = nullptr;

        Lease() = default;
        Lease(WorkspacePool *p, DecodeWorkspace *w) : pool(p), ws(w) {}
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        ~Lease() {
            if (pool && ws) pool->Release(ws);
        }
    };

    Lease Acquire(int device) {
        DeviceBucket *b = GetBucket(device);
        std::unique_lock<std::mutex> lock(b->mu);
        for (;;) {
            if (!b->idle.empty()) {
                DecodeWorkspace *ws = b->idle.back();
                b->idle.pop_back();
                return Lease(this, ws);
            }
            if (b->total < kMaxWorkspacesPerDevice) {
                ++b->total;
                lock.unlock();
                auto *ws = new DecodeWorkspace();
                ws->device = device;
                return Lease(this, ws);
            }
            b->cv.wait(lock, [b] { return !b->idle.empty(); });
        }
    }

private:
    struct DeviceBucket {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<DecodeWorkspace *> idle;
        size_t total = 0u;
    };

    DeviceBucket *GetBucket(int device) {
        std::lock_guard<std::mutex> lock(map_mu_);
        auto &ptr = buckets_[device];
        if (!ptr) ptr = std::make_unique<DeviceBucket>();
        return ptr.get();
    }

    void Release(DecodeWorkspace *ws) {
        DeviceBucket *b = GetBucket(ws->device);
        {
            std::lock_guard<std::mutex> lock(b->mu);
            b->idle.push_back(ws);
        }
        b->cv.notify_one();
    }

    std::mutex map_mu_;
    std::unordered_map<int, std::unique_ptr<DeviceBucket>> buckets_;
};

// ============================================================================
// Device Bitstream & Type Conversion Helpers (Zero Local Stack Arrays)
// ============================================================================

__device__ __forceinline__ void RecordError(DecodeControl *ctrl, int32_t err) {
    atomicCAS(reinterpret_cast<int *>(&ctrl->status), static_cast<int>(TENZZA_OK),
              static_cast<int>(err));
}

__device__ __forceinline__ uint16_t LoadU16LE(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint32_t LoadU32LE(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ uint64_t LoadU64LE(const uint8_t *p) {
    const uint64_t lo = static_cast<uint64_t>(LoadU32LE(p));
    const uint64_t hi = static_cast<uint64_t>(LoadU32LE(p + 4u));
    return lo | (hi << 32u);
}

__device__ __forceinline__ bool ReadUleb128U32(const uint8_t *data, uint32_t end, uint32_t &pos,
                                               uint32_t &out) {
    uint32_t result = 0u;
    uint32_t shift = 0u;
    for (uint32_t i = 0u; i < 5u; ++i) {
        if (pos >= end) return false;
        const uint8_t b = data[pos++];
        if (i == 4u && (b > 0x0Fu)) return false;
        result |= static_cast<uint32_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            out = result;
            return true;
        }
        shift += 7u;
    }
    return false;
}

__device__ __forceinline__ bool ReadUleb128U64(const uint8_t *data, uint32_t end, uint32_t &pos,
                                               uint64_t &out) {
    uint64_t result = 0ULL;
    uint32_t shift = 0u;
    for (uint32_t i = 0u; i < 10u; ++i) {
        if (pos >= end) return false;
        const uint8_t b = data[pos++];
        if (i == 9u && (b > 0x01u)) return false;
        result |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            out = result;
            return true;
        }
        shift += 7u;
    }
    return false;
}

__device__ __forceinline__ uint64_t ZigZagDecodeToU64(uint64_t zz) {
    return (zz >> 1u) ^ (~(zz & 1ULL) + 1ULL);
}

__device__ __forceinline__ uint32_t ReadBitPackedU32(const uint8_t *base, uint64_t bit_off,
                                                     uint32_t bw) {
    if (bw == 0u) return 0u;
    const uint64_t byte_off = bit_off >> 3u;
    const uint32_t shift = static_cast<uint32_t>(bit_off & 7u);
    const uint32_t need_bytes = (shift + bw + 7u) >> 3u;
    uint64_t acc = 0ULL;
    for (uint32_t i = 0u; i < need_bytes; ++i) {
        acc |= static_cast<uint64_t>(base[byte_off + i]) << (i * 8u);
    }
    const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
    return static_cast<uint32_t>((acc >> shift) & mask);
}

__device__ __forceinline__ uint64_t ReadBitPackedU64(const uint8_t *base, uint64_t bit_off,
                                                     uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint64_t byte_off = bit_off >> 3u;
    const uint32_t shift = static_cast<uint32_t>(bit_off & 7u);
    const uint32_t need_bytes = (shift + bw + 7u) >> 3u;
    uint64_t lo = 0ULL;
    const uint32_t low_bytes = (need_bytes < 8u) ? need_bytes : 8u;
    for (uint32_t i = 0u; i < low_bytes; ++i) {
        lo |= static_cast<uint64_t>(base[byte_off + i]) << (i * 8u);
    }
    uint64_t val = lo >> shift;
    if (need_bytes == 9u) {
        val |= static_cast<uint64_t>(base[byte_off + 8u]) << (64u - shift);
    }
    const uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
    return val & mask;
}

__device__ __forceinline__ uint32_t FindPageIndex(const uint64_t *page_task_offs,
                                                  uint32_t num_pages, uint64_t tid) {
    // Upper bound on monotonic page_task_offs[0..num_pages] skips empty pages cleanly.
    uint32_t lo = 0u;
    uint32_t hi = num_pages;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (page_task_offs[mid + 1u] <= tid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ void StoreZeroFixed(void *d_out_data, uint64_t dst_row,
                                               int32_t dst_dtype) {
    switch (dst_dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        static_cast<uint8_t *>(d_out_data)[dst_row] = 0u;
        break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        static_cast<uint16_t *>(d_out_data)[dst_row] = 0u;
        break;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        static_cast<uint32_t *>(d_out_data)[dst_row] = 0u;
        break;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        static_cast<uint64_t *>(d_out_data)[dst_row] = 0ULL;
        break;
    case TENZZA_DTYPE_I128:
        static_cast<TenzzaI128 *>(d_out_data)[dst_row] = TenzzaI128{0ULL, 0LL};
        break;
    default:
        break;
    }
}

__device__ __forceinline__ void StoreIntFromU64(void *d_out_data, uint64_t dst_row,
                                                int32_t dst_dtype, uint64_t val, uint32_t phys) {
    switch (dst_dtype) {
    case TENZZA_DTYPE_I8:
        static_cast<int8_t *>(d_out_data)[dst_row] = static_cast<int8_t>(val);
        break;
    case TENZZA_DTYPE_U8:
        static_cast<uint8_t *>(d_out_data)[dst_row] = static_cast<uint8_t>(val);
        break;
    case TENZZA_DTYPE_I16:
        static_cast<int16_t *>(d_out_data)[dst_row] =
            (phys == 1u) ? static_cast<int16_t>(static_cast<int8_t>(val))
                         : static_cast<int16_t>(val);
        break;
    case TENZZA_DTYPE_U16:
        static_cast<uint16_t *>(d_out_data)[dst_row] =
            (phys == 1u) ? static_cast<uint16_t>(static_cast<uint8_t>(val))
                         : static_cast<uint16_t>(val);
        break;
    case TENZZA_DTYPE_I32:
        if (phys == 1u) {
            static_cast<int32_t *>(d_out_data)[dst_row] = static_cast<int32_t>(static_cast<int8_t>(val));
        } else if (phys == 2u) {
            static_cast<int32_t *>(d_out_data)[dst_row] = static_cast<int32_t>(static_cast<int16_t>(val));
        } else {
            static_cast<int32_t *>(d_out_data)[dst_row] = static_cast<int32_t>(val);
        }
        break;
    case TENZZA_DTYPE_U32:
        if (phys == 1u) {
            static_cast<uint32_t *>(d_out_data)[dst_row] = static_cast<uint8_t>(val);
        } else if (phys == 2u) {
            static_cast<uint32_t *>(d_out_data)[dst_row] = static_cast<uint16_t>(val);
        } else {
            static_cast<uint32_t *>(d_out_data)[dst_row] = static_cast<uint32_t>(val);
        }
        break;
    case TENZZA_DTYPE_I64:
        if (phys == 4u) {
            static_cast<int64_t *>(d_out_data)[dst_row] = static_cast<int64_t>(static_cast<int32_t>(val));
        } else if (phys == 2u) {
            static_cast<int64_t *>(d_out_data)[dst_row] = static_cast<int64_t>(static_cast<int16_t>(val));
        } else if (phys == 1u) {
            static_cast<int64_t *>(d_out_data)[dst_row] = static_cast<int64_t>(static_cast<int8_t>(val));
        } else {
            static_cast<int64_t *>(d_out_data)[dst_row] = static_cast<int64_t>(val);
        }
        break;
    case TENZZA_DTYPE_U64:
        if (phys == 4u) {
            static_cast<uint64_t *>(d_out_data)[dst_row] = static_cast<uint32_t>(val);
        } else if (phys == 2u) {
            static_cast<uint64_t *>(d_out_data)[dst_row] = static_cast<uint16_t>(val);
        } else if (phys == 1u) {
            static_cast<uint64_t *>(d_out_data)[dst_row] = static_cast<uint8_t>(val);
        } else {
            static_cast<uint64_t *>(d_out_data)[dst_row] = val;
        }
        break;
    default:
        break;
    }
}

__device__ __forceinline__ void StorePlainFixedElem(void *d_out_data, uint64_t dst_row,
                                                    int32_t dst_dtype, const uint8_t *src_bytes,
                                                    uint32_t src_byte_len, uint32_t elem_idx,
                                                    uint32_t phys, bool is_flba,
                                                    DecodeControl *ctrl) {
    if (dst_dtype == TENZZA_DTYPE_BOOL) {
        const uint32_t byte_idx = elem_idx >> 3u;
        if (!src_bytes || byte_idx >= src_byte_len) {
            RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
            return;
        }
        static_cast<uint8_t *>(d_out_data)[dst_row] =
            static_cast<uint8_t>((src_bytes[byte_idx] >> (elem_idx & 7u)) & 1u);
        return;
    }

    if (phys == 0u || phys > 16u) {
        RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        return;
    }
    const uint64_t off = static_cast<uint64_t>(elem_idx) * phys;
    if (!src_bytes || off + phys > src_byte_len) {
        RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
        return;
    }
    const uint8_t *p = src_bytes + off;

    if (is_flba) {
        const bool neg = (p[0] & 0x80u) != 0u;
        if (dst_dtype == TENZZA_DTYPE_I128) {
            uint64_t hi = neg ? ~0ULL : 0ULL;
            uint64_t lo = neg ? ~0ULL : 0ULL;
            for (uint32_t j = 0u; j < phys; ++j) {
                hi = (hi << 8u) | (lo >> 56u);
                lo = (lo << 8u) | static_cast<uint64_t>(p[j]);
            }
            static_cast<TenzzaI128 *>(d_out_data)[dst_row] =
                TenzzaI128{lo, static_cast<int64_t>(hi)};
            return;
        }
        if ((dst_dtype == TENZZA_DTYPE_I64 || dst_dtype == TENZZA_DTYPE_U64) && phys <= 8u) {
            uint64_t acc = neg ? ~0ULL : 0ULL;
            for (uint32_t j = 0u; j < phys; ++j) {
                acc = (acc << 8u) | static_cast<uint64_t>(p[j]);
            }
            static_cast<uint64_t *>(d_out_data)[dst_row] = acc;
            return;
        }
        if (IsIntegerDtype(dst_dtype) && phys <= 4u) {
            uint32_t acc = neg ? 0xFFFFFFFFu : 0u;
            for (uint32_t j = 0u; j < phys; ++j) {
                acc = (acc << 8u) | static_cast<uint32_t>(p[j]);
            }
            StoreIntFromU64(d_out_data, dst_row, dst_dtype, acc, 4u);
            return;
        }
        RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        return;
    }

    if (dst_dtype == TENZZA_DTYPE_I128) {
        if (phys == 16u) {
            const uint64_t lo = LoadU64LE(p);
            const int64_t hi = static_cast<int64_t>(LoadU64LE(p + 8u));
            static_cast<TenzzaI128 *>(d_out_data)[dst_row] = TenzzaI128{lo, hi};
        } else if (phys == 8u) {
            const int64_t v = static_cast<int64_t>(LoadU64LE(p));
            static_cast<TenzzaI128 *>(d_out_data)[dst_row] =
                TenzzaI128{static_cast<uint64_t>(v), v < 0 ? -1LL : 0LL};
        } else if (phys == 4u) {
            const int64_t v = static_cast<int32_t>(LoadU32LE(p));
            static_cast<TenzzaI128 *>(d_out_data)[dst_row] =
                TenzzaI128{static_cast<uint64_t>(v), v < 0 ? -1LL : 0LL};
        } else {
            RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        }
        return;
    }
    if (dst_dtype == TENZZA_DTYPE_F32) {
        if (phys != 4u) {
            RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
            return;
        }
        static_cast<uint32_t *>(d_out_data)[dst_row] = LoadU32LE(p);
        return;
    }
    if (dst_dtype == TENZZA_DTYPE_F64) {
        if (phys != 8u) {
            RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
            return;
        }
        static_cast<uint64_t *>(d_out_data)[dst_row] = LoadU64LE(p);
        return;
    }

    uint64_t raw = 0ULL;
    if (phys == 4u) {
        raw = LoadU32LE(p);
    } else if (phys == 8u) {
        raw = LoadU64LE(p);
    } else if (phys == 2u) {
        raw = LoadU16LE(p);
    } else if (phys == 1u) {
        raw = p[0];
    } else {
        RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        return;
    }
    StoreIntFromU64(d_out_data, dst_row, dst_dtype, raw, phys);
}

__device__ __forceinline__ void StoreByteStreamSplitElem(void *d_out_data, uint64_t dst_row,
                                                         int32_t dst_dtype,
                                                         const uint8_t *src_bytes,
                                                         uint32_t src_byte_len,
                                                         uint32_t non_null_count,
                                                         uint32_t elem_idx, uint32_t phys,
                                                         bool is_flba, DecodeControl *ctrl) {
    if (!IsSupportedByteStreamSplitWidth(phys)) {
        RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        return;
    }
    const uint64_t need = static_cast<uint64_t>(non_null_count) * phys;
    if (!src_bytes || need > src_byte_len || elem_idx >= non_null_count) {
        RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
        return;
    }
    const size_t n = static_cast<size_t>(non_null_count);
    const size_t idx = static_cast<size_t>(elem_idx);

    if (is_flba) {
        const bool neg = (src_bytes[idx] & 0x80u) != 0u;
        if (dst_dtype == TENZZA_DTYPE_I128) {
            uint64_t hi = neg ? ~0ULL : 0ULL;
            uint64_t lo = neg ? ~0ULL : 0ULL;
            for (uint32_t b = 0u; b < phys; ++b) {
                hi = (hi << 8u) | (lo >> 56u);
                lo = (lo << 8u) | static_cast<uint64_t>(src_bytes[static_cast<size_t>(b) * n + idx]);
            }
            static_cast<TenzzaI128 *>(d_out_data)[dst_row] =
                TenzzaI128{lo, static_cast<int64_t>(hi)};
            return;
        }
        if ((dst_dtype == TENZZA_DTYPE_I64 || dst_dtype == TENZZA_DTYPE_U64) && phys <= 8u) {
            uint64_t acc = neg ? ~0ULL : 0ULL;
            for (uint32_t b = 0u; b < phys; ++b) {
                acc = (acc << 8u) | static_cast<uint64_t>(src_bytes[static_cast<size_t>(b) * n + idx]);
            }
            static_cast<uint64_t *>(d_out_data)[dst_row] = acc;
            return;
        }
        if (IsIntegerDtype(dst_dtype) && phys <= 4u) {
            uint32_t acc = neg ? 0xFFFFFFFFu : 0u;
            for (uint32_t b = 0u; b < phys; ++b) {
                acc = (acc << 8u) | static_cast<uint32_t>(src_bytes[static_cast<size_t>(b) * n + idx]);
            }
            StoreIntFromU64(d_out_data, dst_row, dst_dtype, acc, 4u);
            return;
        }
        RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        return;
    }

    if (phys == 2u) {
        if (!IsIntegerDtype(dst_dtype)) {
            RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
            return;
        }
        const uint32_t v = static_cast<uint32_t>(src_bytes[idx]) |
                           (static_cast<uint32_t>(src_bytes[n + idx]) << 8u);
        StoreIntFromU64(d_out_data, dst_row, dst_dtype, v, 2u);
        return;
    }
    if (phys == 4u) {
        const uint32_t v = static_cast<uint32_t>(src_bytes[idx]) |
                           (static_cast<uint32_t>(src_bytes[n + idx]) << 8u) |
                           (static_cast<uint32_t>(src_bytes[2u * n + idx]) << 16u) |
                           (static_cast<uint32_t>(src_bytes[3u * n + idx]) << 24u);
        if (dst_dtype == TENZZA_DTYPE_F32) {
            static_cast<uint32_t *>(d_out_data)[dst_row] = v;
        } else if (IsIntegerDtype(dst_dtype)) {
            StoreIntFromU64(d_out_data, dst_row, dst_dtype, v, 4u);
        } else {
            RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        }
        return;
    }
    if (phys == 8u) {
        uint64_t v = 0ULL;
        for (uint32_t b = 0u; b < 8u; ++b) {
            v |= static_cast<uint64_t>(src_bytes[static_cast<size_t>(b) * n + idx]) << (b * 8u);
        }
        if (dst_dtype == TENZZA_DTYPE_F64) {
            static_cast<uint64_t *>(d_out_data)[dst_row] = v;
        } else if (IsIntegerDtype(dst_dtype)) {
            StoreIntFromU64(d_out_data, dst_row, dst_dtype, v, 8u);
        } else {
            RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
        }
        return;
    }
    if (phys == 16u && dst_dtype == TENZZA_DTYPE_I128) {
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        for (uint32_t b = 0u; b < 8u; ++b) {
            lo |= static_cast<uint64_t>(src_bytes[static_cast<size_t>(b) * n + idx]) << (b * 8u);
            hi |= static_cast<uint64_t>(src_bytes[static_cast<size_t>(b + 8u) * n + idx])
                  << (b * 8u);
        }
        static_cast<TenzzaI128 *>(d_out_data)[dst_row] = TenzzaI128{lo, static_cast<int64_t>(hi)};
        return;
    }
    RecordError(ctrl, TENZZA_ERR_UNSUPPORTED);
}

// ============================================================================
// Kernel 1: Validity / DEF_LEVELS_RLE (V1 & V2) + All-Valid Fast Path
// ============================================================================

__global__ void FillAllValidBitsKernel(uint64_t *d_out_valid_bits, uint64_t total_rows) {
    const uint64_t num_words = (total_rows + 63u) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
         w += stride) {
        const uint64_t rem = total_rows - (w << 6u);
        d_out_valid_bits[w] = (rem >= 64u) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }
}

__global__ void DecodeDefLevelsKernel(const TenzzaParquetPageDecodeReq *pages, uint32_t num_pages,
                                      uint64_t *d_out_valid_bits, uint32_t *d_non_null_idx,
                                      uint32_t *d_page_non_null, DecodeControl *ctrl) {
    __shared__ uint64_t s_bits[kDefTileWords];
    __shared__ uint32_t s_pop[kDefTileWords];
    __shared__ uint32_t s_word_off[kDefTileWords];
    __shared__ uint32_t s_tile_total;
    __shared__ int32_t s_err;

    const uint32_t tid = threadIdx.x;

    for (uint32_t pid = blockIdx.x; pid < num_pages; pid += gridDim.x) {
        const TenzzaParquetPageDecodeReq p = pages[pid];
        if (p.num_values == 0u) {
            if (tid == 0u) d_page_non_null[pid] = 0u;
            __syncthreads();
            continue;
        }

        const bool has_def = ((p.flags & kPageFlagHasNulls) != 0u) && (p.d_def_bytes != nullptr);
        if (!has_def) {
            for (uint32_t i = tid; i < p.num_values; i += blockDim.x) {
                d_non_null_idx[static_cast<uint64_t>(p.row_offset) + i] = i;
            }
            if (d_out_valid_bits) {
                const uint64_t start = static_cast<uint64_t>(p.row_offset);
                const uint64_t end = start + p.num_values;
                const uint64_t first_word = start >> 6u;
                const uint64_t last_word = (end - 1u) >> 6u;
                for (uint64_t w = first_word + tid; w <= last_word; w += blockDim.x) {
                    const uint32_t lo_bit =
                        (w == first_word) ? static_cast<uint32_t>(start & 63u) : 0u;
                    const uint32_t hi_bit =
                        (w == last_word) ? static_cast<uint32_t>((end - 1u) & 63u) : 63u;
                    const uint32_t count = hi_bit - lo_bit + 1u;
                    if (count == 64u) {
                        d_out_valid_bits[w] = ~0ULL;
                    } else {
                        const uint64_t mask = ((1ULL << count) - 1ULL) << lo_bit;
                        atomicOr(reinterpret_cast<unsigned long long *>(&d_out_valid_bits[w]),
                                 static_cast<unsigned long long>(mask));
                    }
                }
            }
            if (tid == 0u) d_page_non_null[pid] = p.num_values;
            __syncthreads();
            continue;
        }

        uint32_t src_pos = 0u;
        uint32_t src_end = p.def_byte_len;
        uint32_t rem_in_run = 0u;
        bool run_is_rle = false;
        uint32_t rle_bit = 0u;
        uint32_t bp_byte_pos = 0u;
        uint32_t bp_bit_pos = 0u;

        if (tid == 0u) {
            s_err = TENZZA_OK;
            if ((p.flags & kPageFlagIsV2Def) == 0u) {
                if (p.def_byte_len < 4u) {
                    s_err = TENZZA_ERR_CORRUPT_INPUT;
                } else {
                    const uint32_t rle_len = LoadU32LE(p.d_def_bytes);
                    if (rle_len > p.def_byte_len - 4u) {
                        s_err = TENZZA_ERR_CORRUPT_INPUT;
                    } else {
                        src_pos = 4u;
                        src_end = 4u + rle_len;
                    }
                }
            }
        }
        __syncthreads();
        if (s_err != TENZZA_OK) {
            if (tid == 0u) {
                d_page_non_null[pid] = 0u;
                RecordError(ctrl, s_err);
            }
            __syncthreads();
            continue;
        }

        uint32_t page_valid_so_far = 0u;
        uint32_t tile_base = 0u;
        bool page_failed = false;

        while (tile_base < p.num_values) {
            const uint32_t rem_rows = p.num_values - tile_base;
            const uint32_t tile_rows = (rem_rows < kDefTileRows) ? rem_rows : kDefTileRows;

            if (tid < kDefTileWords) s_bits[tid] = 0ULL;
            __syncthreads();

            if (tid == 0u) {
                uint32_t filled = 0u;
                int32_t err = TENZZA_OK;
                while (filled < tile_rows && err == TENZZA_OK) {
                    if (rem_in_run == 0u) {
                        uint32_t header = 0u;
                        if (!ReadUleb128U32(p.d_def_bytes, src_end, src_pos, header)) {
                            err = TENZZA_ERR_CORRUPT_INPUT;
                            break;
                        }
                        if ((header & 1u) == 0u) {
                            run_is_rle = true;
                            rem_in_run = header >> 1u;
                            if (src_pos >= src_end) {
                                err = TENZZA_ERR_CORRUPT_INPUT;
                                break;
                            }
                            const uint8_t v = p.d_def_bytes[src_pos++];
                            if (v > 1u) {
                                err = TENZZA_ERR_CORRUPT_INPUT;
                                break;
                            }
                            rle_bit = v;
                            continue;
                        }
                        run_is_rle = false;
                        const uint32_t ng = header >> 1u;
                        if (ng > src_end - src_pos || ng > (0xFFFFFFFFu / 8u)) {
                            err = TENZZA_ERR_CORRUPT_INPUT;
                            break;
                        }
                        bp_byte_pos = src_pos;
                        bp_bit_pos = 0u;
                        src_pos += ng;
                        rem_in_run = ng * 8u;
                        continue;
                    }

                    const uint32_t need = tile_rows - filled;
                    const uint32_t take = (rem_in_run < need) ? rem_in_run : need;
                    if (run_is_rle) {
                        if (rle_bit != 0u) {
                            uint32_t pos = filled;
                            uint32_t left = take;
                            while (left > 0u) {
                                const uint32_t w = pos >> 6u;
                                const uint32_t b = pos & 63u;
                                const uint32_t chunk = (left < (64u - b)) ? left : (64u - b);
                                const uint64_t mask =
                                    (chunk == 64u) ? ~0ULL : (((1ULL << chunk) - 1ULL) << b);
                                s_bits[w] |= mask;
                                pos += chunk;
                                left -= chunk;
                            }
                        }
                        filled += take;
                        rem_in_run -= take;
                    } else {
                        uint32_t left = take;
                        while (left > 0u) {
                            if (bp_bit_pos == 0u && (filled & 7u) == 0u && left >= 8u) {
                                const uint64_t byte_val = p.d_def_bytes[bp_byte_pos++];
                                s_bits[filled >> 6u] |= (byte_val << (filled & 63u));
                                filled += 8u;
                                rem_in_run -= 8u;
                                left -= 8u;
                            } else {
                                const uint32_t src_avail = 8u - bp_bit_pos;
                                const uint32_t dst_avail = 64u - (filled & 63u);
                                uint32_t chunk = left;
                                if (src_avail < chunk) chunk = src_avail;
                                if (dst_avail < chunk) chunk = dst_avail;
                                const uint64_t bits =
                                    (static_cast<uint64_t>(p.d_def_bytes[bp_byte_pos]) >>
                                     bp_bit_pos) &
                                    ((1ULL << chunk) - 1ULL);
                                s_bits[filled >> 6u] |= (bits << (filled & 63u));
                                filled += chunk;
                                rem_in_run -= chunk;
                                left -= chunk;
                                bp_bit_pos += chunk;
                                if (bp_bit_pos == 8u) {
                                    bp_bit_pos = 0u;
                                    ++bp_byte_pos;
                                }
                            }
                        }
                    }
                }
                s_err = err;
            }
            __syncthreads();

            if (s_err != TENZZA_OK) {
                if (tid == 0u) RecordError(ctrl, s_err);
                page_failed = true;
                __syncthreads();
                break;
            }

            if (tid < kDefTileWords) {
                s_pop[tid] = static_cast<uint32_t>(__popcll(s_bits[tid]));
            }
            __syncthreads();

            // Portable wave32/wave64 Hillis-Steele inclusive scan across 32 words.
            for (uint32_t offset = 1u; offset < kDefTileWords; offset <<= 1u) {
                uint32_t add = 0u;
                if (tid < kDefTileWords && tid >= offset) add = s_pop[tid - offset];
                __syncthreads();
                if (tid < kDefTileWords) s_pop[tid] += add;
                __syncthreads();
            }
            if (tid < kDefTileWords) {
                s_word_off[tid] = (tid == 0u) ? 0u : s_pop[tid - 1u];
                if (tid == kDefTileWords - 1u) s_tile_total = s_pop[tid];
            }
            __syncthreads();

            for (uint32_t k = tid; k < tile_rows; k += blockDim.x) {
                const uint32_t w = k >> 6u;
                const uint32_t b = k & 63u;
                const uint64_t word = s_bits[w];
                const bool valid = ((word >> b) & 1ULL) != 0ULL;
                const uint64_t low_mask = (b == 0u) ? 0ULL : ((1ULL << b) - 1ULL);
                const uint32_t rank = page_valid_so_far + s_word_off[w] +
                                      static_cast<uint32_t>(__popcll(word & low_mask));
                d_non_null_idx[static_cast<uint64_t>(p.row_offset) + tile_base + k] =
                    valid ? rank : kNullRowSentinel;
            }

            const uint32_t num_tile_words = (tile_rows + 63u) >> 6u;
            if (d_out_valid_bits && tid < num_tile_words) {
                const uint64_t word = s_bits[tid];
                if (word != 0ULL) {
                    const uint64_t g = static_cast<uint64_t>(p.row_offset) + tile_base +
                                       (static_cast<uint64_t>(tid) << 6u);
                    const uint64_t gw = g >> 6u;
                    const uint32_t sh = static_cast<uint32_t>(g & 63u);
                    const uint64_t end_in_page =
                        static_cast<uint64_t>(tile_base) + ((static_cast<uint64_t>(tid) + 1u) << 6u);
                    if (sh == 0u && end_in_page <= p.num_values) {
                        d_out_valid_bits[gw] = word;
                    } else {
                        atomicOr(reinterpret_cast<unsigned long long *>(&d_out_valid_bits[gw]),
                                 static_cast<unsigned long long>(word << sh));
                        if (sh != 0u) {
                            const uint64_t hi = word >> (64u - sh);
                            if (hi != 0ULL) {
                                atomicOr(
                                    reinterpret_cast<unsigned long long *>(&d_out_valid_bits[gw + 1u]),
                                    static_cast<unsigned long long>(hi));
                            }
                        }
                    }
                }
            }
            __syncthreads();

            page_valid_so_far += s_tile_total;
            tile_base += tile_rows;
        }

        if (tid == 0u) {
            d_page_non_null[pid] = page_failed ? 0u : page_valid_so_far;
            if (!page_failed) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&ctrl->null_count),
                          static_cast<unsigned long long>(p.num_values - page_valid_so_far));
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: RLE_DICTIONARY Index Stream Decoder (Arbitrary Bit-Width 0..32)
// ============================================================================

__global__ void DecodeDictIndicesKernel(const TenzzaParquetPageDecodeReq *pages,
                                        const uint64_t *page_task_offs,
                                        const uint32_t *d_page_non_null, uint32_t num_pages,
                                        uint32_t *d_compact_u32, uint32_t *d_direct_offsets,
                                        bool direct_to_offsets, uint32_t dict_num_values,
                                        bool enforce_dict_bounds, DecodeControl *ctrl) {
    __shared__ uint32_t s_run_out_start[kDictRunBatch];
    __shared__ uint32_t s_run_data[kDictRunBatch];
    __shared__ uint8_t s_run_is_rle[kDictRunBatch];
    __shared__ uint32_t s_num_runs;
    __shared__ uint32_t s_batch_total;
    __shared__ uint32_t s_bw;
    __shared__ uint32_t s_src_pos;
    __shared__ int32_t s_err;

    const uint32_t tid = threadIdx.x;

    for (uint32_t pid = blockIdx.x; pid < num_pages; pid += gridDim.x) {
        __syncthreads();
        if (tid == 0u) s_err = ctrl->status;
        __syncthreads();
        if (s_err != TENZZA_OK) return;
        const TenzzaParquetPageDecodeReq p = pages[pid];
        if (p.encoding != TENZZA_PQ_ENC_RLE_DICTIONARY) continue;

        const uint32_t non_null_count = d_page_non_null[pid];
        if (non_null_count == 0u) continue;

        uint32_t *out_codes = direct_to_offsets ? (d_direct_offsets + p.row_offset)
                                                : (d_compact_u32 + page_task_offs[pid]);

        __syncthreads();
        if (tid == 0u) {
            s_err = TENZZA_OK;
            s_bw = p.dict_bit_width;
            s_src_pos = 0u;
            if (s_bw == 0u) {
                if (!p.d_page_bytes || p.page_byte_len == 0u) {
                    s_err = TENZZA_ERR_CORRUPT_INPUT;
                } else {
                    s_bw = p.d_page_bytes[0];
                    s_src_pos = 1u;
                }
            }
            if (s_err == TENZZA_OK && s_bw > 32u) {
                s_err = TENZZA_ERR_CORRUPT_INPUT;
            }
        }
        __syncthreads();

        if (s_err != TENZZA_OK) {
            if (tid == 0u) RecordError(ctrl, s_err);
            __syncthreads();
            continue;
        }

        const uint32_t bw = s_bw;
        if (bw == 0u) {
            if (enforce_dict_bounds && dict_num_values == 0u) {
                if (tid == 0u) RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
                __syncthreads();
                continue;
            }
            for (uint32_t i = tid; i < non_null_count; i += blockDim.x) {
                out_codes[i] = 0u;
            }
            __syncthreads();
            continue;
        }

        const uint32_t rle_byte_width = (bw + 7u) >> 3u;
        uint32_t decoded = 0u;
        uint32_t src_pos = s_src_pos;

        while (decoded < non_null_count) {
            __syncthreads();
            if (tid == 0u) {
                uint32_t nruns = 0u;
                uint32_t batch_total = 0u;
                int32_t err = TENZZA_OK;
                while (nruns < kDictRunBatch && (decoded + batch_total) < non_null_count) {
                    uint32_t header = 0u;
                    if (!p.d_page_bytes ||
                        !ReadUleb128U32(p.d_page_bytes, p.page_byte_len, src_pos, header)) {
                        err = TENZZA_ERR_CORRUPT_INPUT;
                        break;
                    }
                    const uint32_t rem = non_null_count - (decoded + batch_total);
                    if ((header & 1u) == 0u) {
                        const uint32_t run_len = header >> 1u;
                        if (rle_byte_width > p.page_byte_len - src_pos) {
                            err = TENZZA_ERR_CORRUPT_INPUT;
                            break;
                        }
                        uint32_t val = 0u;
                        for (uint32_t b = 0u; b < rle_byte_width; ++b) {
                            val |= static_cast<uint32_t>(p.d_page_bytes[src_pos++]) << (b * 8u);
                        }
                        const uint32_t take = (run_len < rem) ? run_len : rem;
                        if (take == 0u) continue;
                        s_run_out_start[nruns] = batch_total;
                        s_run_data[nruns] = val;
                        s_run_is_rle[nruns] = 1u;
                        ++nruns;
                        batch_total += take;
                        if (take >= 256u) break;
                    } else {
                        const uint32_t ng = header >> 1u;
                        const uint64_t packed_bytes = static_cast<uint64_t>(ng) * bw;
                        if (packed_bytes > p.page_byte_len - src_pos ||
                            ng > (0xFFFFFFFFu / 8u)) {
                            err = TENZZA_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint32_t run_off = src_pos;
                        src_pos += static_cast<uint32_t>(packed_bytes);
                        const uint32_t run_len = ng * 8u;
                        const uint32_t take = (run_len < rem) ? run_len : rem;
                        if (take == 0u) continue;
                        s_run_out_start[nruns] = batch_total;
                        s_run_data[nruns] = run_off;
                        s_run_is_rle[nruns] = 0u;
                        ++nruns;
                        batch_total += take;
                        if (take >= 256u) break;
                    }
                }
                s_num_runs = nruns;
                s_batch_total = batch_total;
                s_err = err;
            }
            __syncthreads();

            if (s_err != TENZZA_OK) {
                if (tid == 0u) RecordError(ctrl, s_err);
                __syncthreads();
                break;
            }

            const uint32_t nruns = s_num_runs;
            const uint32_t batch_total = s_batch_total;
            if (nruns == 1u) {
                const bool is_rle = (s_run_is_rle[0] != 0u);
                const uint32_t data = s_run_data[0];
                for (uint32_t j = tid; j < batch_total; j += blockDim.x) {
                    const uint32_t code =
                        is_rle ? data
                               : ReadBitPackedU32(p.d_page_bytes + data,
                                                  static_cast<uint64_t>(j) * bw, bw);
                    if (enforce_dict_bounds && code >= dict_num_values) {
                        RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
                    }
                    out_codes[decoded + j] = code;
                }
            } else {
                for (uint32_t j = tid; j < batch_total; j += blockDim.x) {
                    uint32_t lo = 0u;
                    uint32_t hi = nruns;
                    while (lo + 1u < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (s_run_out_start[mid] <= j) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    const uint32_t local_j = j - s_run_out_start[lo];
                    const uint32_t code =
                        (s_run_is_rle[lo] != 0u)
                            ? s_run_data[lo]
                            : ReadBitPackedU32(p.d_page_bytes + s_run_data[lo],
                                               static_cast<uint64_t>(local_j) * bw, bw);
                    if (enforce_dict_bounds && code >= dict_num_values) {
                        RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
                    }
                    out_codes[decoded + j] = code;
                }
            }
            __syncthreads();
            decoded += batch_total;
        }
    }
}

__global__ void ScatterDictCodesKernel(const TenzzaParquetPageDecodeReq *pages,
                                       const uint64_t *page_task_offs, uint32_t num_pages,
                                       uint64_t total_page_rows, const uint32_t *d_non_null_idx,
                                       const uint32_t *d_compact_u32, uint32_t *d_out_offsets,
                                       const DecodeControl *ctrl) {
    if (ctrl->status != TENZZA_OK) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < total_page_rows; tid += stride) {
        const uint32_t pid = FindPageIndex(page_task_offs, num_pages, tid);
        const TenzzaParquetPageDecodeReq p = pages[pid];
        const uint32_t local_row = static_cast<uint32_t>(tid - page_task_offs[pid]);
        const uint64_t dst_row = static_cast<uint64_t>(p.row_offset) + local_row;
        const uint32_t src_idx = d_non_null_idx[dst_row];
        d_out_offsets[dst_row] =
            (src_idx == kNullRowSentinel) ? 0u : d_compact_u32[page_task_offs[pid] + src_idx];
    }
}

// ============================================================================
// Kernel 3: DELTA_BINARY_PACKED Decoder (Exact Parquet Spec, INT32 & INT64)
// ============================================================================

__global__ void DecodeDeltaBinaryPackedKernel(const TenzzaParquetPageDecodeReq *pages,
                                              const uint64_t *page_task_offs,
                                              const uint32_t *d_page_non_null, uint32_t num_pages,
                                              int32_t dst_dtype, void *d_out_data,
                                              uint64_t *d_compact_u64, DecodeControl *ctrl) {
    __shared__ uint64_t s_scan[kBlockThreads];
    __shared__ uint64_t s_running_sum;
    __shared__ uint64_t s_min_delta;
    __shared__ uint32_t s_mb_per_block;
    __shared__ uint32_t s_vals_per_mb;
    __shared__ uint32_t s_bw_base_pos;
    __shared__ uint32_t s_mb_ptr_off;
    __shared__ uint32_t s_mb_bw;
    __shared__ int32_t s_err;

    const uint32_t tid = threadIdx.x;

    for (uint32_t pid = blockIdx.x; pid < num_pages; pid += gridDim.x) {
        __syncthreads();
        if (tid == 0u) s_err = ctrl->status;
        __syncthreads();
        if (s_err != TENZZA_OK) return;
        const TenzzaParquetPageDecodeReq p = pages[pid];
        if (p.encoding != TENZZA_PQ_ENC_DELTA_BINARY_PACKED) continue;

        const uint32_t non_null_count = d_page_non_null[pid];
        if (non_null_count == 0u) continue;

        const bool page_has_nulls =
            ((p.flags & kPageFlagHasNulls) != 0u) && (p.d_def_bytes != nullptr);
        const bool direct_write = !page_has_nulls;
        const uint32_t phys = EffectivePhysicalWidth(p.physical_byte_width, dst_dtype);
        const uint64_t compact_base = page_task_offs[pid];

        uint32_t src_pos = 0u;
        __syncthreads();
        if (tid == 0u) {
            s_err = TENZZA_OK;
            uint64_t block_size = 0ULL;
            uint64_t mb_per_block = 0ULL;
            uint64_t total_val_count = 0ULL;
            uint64_t first_zz = 0ULL;
            if (!p.d_page_bytes ||
                !ReadUleb128U64(p.d_page_bytes, p.page_byte_len, src_pos, block_size) ||
                !ReadUleb128U64(p.d_page_bytes, p.page_byte_len, src_pos, mb_per_block) ||
                !ReadUleb128U64(p.d_page_bytes, p.page_byte_len, src_pos, total_val_count) ||
                !ReadUleb128U64(p.d_page_bytes, p.page_byte_len, src_pos, first_zz)) {
                s_err = TENZZA_ERR_CORRUPT_INPUT;
            } else if (block_size < 128ULL || (block_size & 127ULL) != 0ULL ||
                       block_size > 0xFFFFFFFFULL || mb_per_block == 0ULL ||
                       mb_per_block > block_size || (block_size % mb_per_block) != 0ULL ||
                       total_val_count < non_null_count) {
                s_err = TENZZA_ERR_CORRUPT_INPUT;
            } else {
                const uint64_t vpm = block_size / mb_per_block;
                if (vpm < 32ULL || (vpm & 31ULL) != 0ULL) {
                    s_err = TENZZA_ERR_CORRUPT_INPUT;
                } else {
                    s_mb_per_block = static_cast<uint32_t>(mb_per_block);
                    s_vals_per_mb = static_cast<uint32_t>(vpm);
                    s_running_sum = ZigZagDecodeToU64(first_zz);
                    if (direct_write) {
                        StoreIntFromU64(d_out_data, static_cast<uint64_t>(p.row_offset), dst_dtype,
                                        s_running_sum, phys);
                    } else {
                        d_compact_u64[compact_base] = s_running_sum;
                    }
                }
            }
        }
        __syncthreads();

        if (s_err != TENZZA_OK) {
            if (tid == 0u) RecordError(ctrl, s_err);
            __syncthreads();
            continue;
        }

        const uint32_t mb_per_block = s_mb_per_block;
        const uint32_t vals_per_mb = s_vals_per_mb;
        uint32_t emitted = 1u;

        while (emitted < non_null_count) {
            __syncthreads();
            if (tid == 0u) {
                uint64_t min_delta_zz = 0ULL;
                if (!ReadUleb128U64(p.d_page_bytes, p.page_byte_len, src_pos, min_delta_zz) ||
                    mb_per_block > p.page_byte_len - src_pos) {
                    s_err = TENZZA_ERR_CORRUPT_INPUT;
                } else {
                    s_min_delta = ZigZagDecodeToU64(min_delta_zz);
                    s_bw_base_pos = src_pos;
                    src_pos += mb_per_block;
                }
            }
            __syncthreads();

            if (s_err != TENZZA_OK) {
                if (tid == 0u) RecordError(ctrl, s_err);
                __syncthreads();
                break;
            }

            const uint64_t min_delta = s_min_delta;
            const uint32_t bw_base_pos = s_bw_base_pos;
            bool block_failed = false;

            for (uint32_t mb = 0u; mb < mb_per_block && emitted < non_null_count; ++mb) {
                __syncthreads();
                if (tid == 0u) {
                    const uint32_t bw = p.d_page_bytes[bw_base_pos + mb];
                    const uint64_t mb_bytes = (static_cast<uint64_t>(vals_per_mb) * bw) >> 3u;
                    if (bw > 64u || mb_bytes > p.page_byte_len - src_pos) {
                        s_err = TENZZA_ERR_CORRUPT_INPUT;
                    } else {
                        s_mb_bw = bw;
                        s_mb_ptr_off = src_pos;
                        src_pos += static_cast<uint32_t>(mb_bytes);
                    }
                }
                __syncthreads();

                if (s_err != TENZZA_OK) {
                    if (tid == 0u) RecordError(ctrl, s_err);
                    block_failed = true;
                    __syncthreads();
                    break;
                }

                const uint32_t bw = s_mb_bw;
                const uint32_t mb_ptr_off = s_mb_ptr_off;
                const uint32_t rem = non_null_count - emitted;
                const uint32_t mb_take = (vals_per_mb < rem) ? vals_per_mb : rem;

                uint32_t mb_done = 0u;
                while (mb_done < mb_take) {
                    const uint32_t chunk =
                        (mb_take - mb_done < kBlockThreads) ? (mb_take - mb_done) : kBlockThreads;
                    uint64_t delta = 0ULL;
                    if (tid < chunk) {
                        const uint64_t bit_off = static_cast<uint64_t>(mb_done + tid) * bw;
                        const uint64_t u_delta =
                            ReadBitPackedU64(p.d_page_bytes + mb_ptr_off, bit_off, bw);
                        delta = min_delta + u_delta;
                    }
                    s_scan[tid] = delta;
                    __syncthreads();

                    for (uint32_t offset = 1u; offset < kBlockThreads; offset <<= 1u) {
                        const uint64_t add = (tid >= offset) ? s_scan[tid - offset] : 0ULL;
                        __syncthreads();
                        s_scan[tid] += add;
                        __syncthreads();
                    }

                    const uint64_t val = s_running_sum + s_scan[tid];
                    if (tid < chunk) {
                        const uint32_t out_idx = emitted + mb_done + tid;
                        if (direct_write) {
                            StoreIntFromU64(d_out_data,
                                            static_cast<uint64_t>(p.row_offset) + out_idx,
                                            dst_dtype, val, phys);
                        } else {
                            d_compact_u64[compact_base + out_idx] = val;
                        }
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        s_running_sum += s_scan[chunk - 1u];
                    }
                    __syncthreads();
                    mb_done += chunk;
                }
                emitted += mb_take;
            }

            if (block_failed) break;
        }
    }
}

// ============================================================================
// Kernel 4: Unified Fixed-Width Page Decoder (PLAIN, RLE_DICT, DELTA, BSS)
// ============================================================================

__global__ void DecodeFixedPagesKernel(const TenzzaParquetPageDecodeReq *pages,
                                       const uint64_t *page_task_offs,
                                       const uint32_t *d_page_non_null, uint32_t num_pages,
                                       uint64_t total_page_rows, const uint32_t *d_non_null_idx,
                                       const uint32_t *d_compact_u32,
                                       const uint64_t *d_compact_u64, const uint8_t *d_dict_bytes,
                                       uint32_t dict_byte_len, uint32_t dict_num_values,
                                       int32_t dst_dtype, void *d_out_data, DecodeControl *ctrl) {
    if (ctrl->status != TENZZA_OK) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < total_page_rows; tid += stride) {
        const uint32_t pid = FindPageIndex(page_task_offs, num_pages, tid);
        const TenzzaParquetPageDecodeReq p = pages[pid];
        const uint32_t local_row = static_cast<uint32_t>(tid - page_task_offs[pid]);
        const uint64_t dst_row = static_cast<uint64_t>(p.row_offset) + local_row;

        const bool page_has_nulls =
            ((p.flags & kPageFlagHasNulls) != 0u) && (p.d_def_bytes != nullptr);
        if (p.encoding == TENZZA_PQ_ENC_DELTA_BINARY_PACKED && !page_has_nulls) {
            // Already written directly by DecodeDeltaBinaryPackedKernel.
            continue;
        }

        uint32_t src_idx = local_row;
        if (d_non_null_idx) {
            src_idx = d_non_null_idx[dst_row];
            if (src_idx == kNullRowSentinel) {
                StoreZeroFixed(d_out_data, dst_row, dst_dtype);
                continue;
            }
        }

        const uint32_t phys = EffectivePhysicalWidth(p.physical_byte_width, dst_dtype);
        const bool is_flba = (p.flags & kPageFlagIsFlba) != 0u;

        if (p.encoding == TENZZA_PQ_ENC_PLAIN) {
            StorePlainFixedElem(d_out_data, dst_row, dst_dtype, p.d_page_bytes, p.page_byte_len,
                                src_idx, phys, is_flba, ctrl);
        } else if (p.encoding == TENZZA_PQ_ENC_RLE_DICTIONARY) {
            const uint32_t code = d_compact_u32[page_task_offs[pid] + src_idx];
            if (code >= dict_num_values) {
                RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
                continue;
            }
            StorePlainFixedElem(d_out_data, dst_row, dst_dtype, d_dict_bytes, dict_byte_len, code,
                                phys, is_flba, ctrl);
        } else if (p.encoding == TENZZA_PQ_ENC_DELTA_BINARY_PACKED) {
            const uint64_t val = d_compact_u64[page_task_offs[pid] + src_idx];
            StoreIntFromU64(d_out_data, dst_row, dst_dtype, val, phys);
        } else if (p.encoding == TENZZA_PQ_ENC_BYTE_STREAM_SPLIT) {
            StoreByteStreamSplitElem(d_out_data, dst_row, dst_dtype, p.d_page_bytes,
                                     p.page_byte_len, d_page_non_null[pid], src_idx, phys, is_flba,
                                     ctrl);
        }
    }
}

// ============================================================================
// Kernels 5..8: 2-Pass GPU VARCHAR Decoder (PLAIN + RLE_DICTIONARY Flat)
// ============================================================================

__global__ void ParseVarcharDictKernel(const uint8_t *d_dict_bytes, uint32_t dict_byte_len,
                                       uint32_t dict_num_values, uint32_t *d_dict_str_off,
                                       uint32_t *d_dict_str_len, DecodeControl *ctrl) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    if (ctrl->status != TENZZA_OK) return;
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < dict_num_values; ++i) {
        if (!d_dict_bytes || 4u > dict_byte_len - pos) {
            RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
            return;
        }
        const uint32_t len = LoadU32LE(d_dict_bytes + pos);
        pos += 4u;
        if (len > dict_byte_len - pos) {
            RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
            return;
        }
        d_dict_str_off[i] = pos;
        d_dict_str_len[i] = len;
        pos += len;
    }
}

__global__ void VarcharPass1PlainKernel(const TenzzaParquetPageDecodeReq *pages, uint32_t num_pages,
                                        const uint32_t *d_non_null_idx, uint32_t *d_row_src_off,
                                        uint64_t *d_row_len, DecodeControl *ctrl) {
    if (ctrl->status != TENZZA_OK) return;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x; pid < num_pages; pid += stride) {
        const TenzzaParquetPageDecodeReq p = pages[pid];
        if (p.encoding != TENZZA_PQ_ENC_PLAIN || p.num_values == 0u) continue;
        uint32_t pos = 0u;
        for (uint32_t local_row = 0u; local_row < p.num_values; ++local_row) {
            const uint64_t dst_row = static_cast<uint64_t>(p.row_offset) + local_row;
            if (d_non_null_idx && d_non_null_idx[dst_row] == kNullRowSentinel) {
                d_row_src_off[dst_row] = 0u;
                d_row_len[dst_row] = 0ULL;
                continue;
            }
            if (!p.d_page_bytes || 4u > p.page_byte_len - pos) {
                RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
                return;
            }
            const uint32_t len = LoadU32LE(p.d_page_bytes + pos);
            pos += 4u;
            if (len > p.page_byte_len - pos) {
                RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
                return;
            }
            d_row_src_off[dst_row] = pos;
            d_row_len[dst_row] = static_cast<uint64_t>(len);
            pos += len;
        }
    }
}

__global__ void VarcharPass1DictKernel(const TenzzaParquetPageDecodeReq *pages,
                                       const uint64_t *page_task_offs, uint32_t num_pages,
                                       uint64_t total_page_rows, const uint32_t *d_non_null_idx,
                                       const uint32_t *d_compact_u32,
                                       const uint32_t *d_dict_str_off,
                                       const uint32_t *d_dict_str_len, uint32_t dict_num_values,
                                       uint32_t *d_row_src_off, uint64_t *d_row_len,
                                       DecodeControl *ctrl) {
    if (ctrl->status != TENZZA_OK) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < total_page_rows; tid += stride) {
        const uint32_t pid = FindPageIndex(page_task_offs, num_pages, tid);
        const TenzzaParquetPageDecodeReq p = pages[pid];
        if (p.encoding != TENZZA_PQ_ENC_RLE_DICTIONARY) continue;
        const uint32_t local_row = static_cast<uint32_t>(tid - page_task_offs[pid]);
        const uint64_t dst_row = static_cast<uint64_t>(p.row_offset) + local_row;
        uint32_t src_idx = local_row;
        if (d_non_null_idx) {
            src_idx = d_non_null_idx[dst_row];
            if (src_idx == kNullRowSentinel) {
                d_row_src_off[dst_row] = 0u;
                d_row_len[dst_row] = 0ULL;
                continue;
            }
        }
        const uint32_t code = d_compact_u32[page_task_offs[pid] + src_idx];
        if (code >= dict_num_values) {
            RecordError(ctrl, TENZZA_ERR_CORRUPT_INPUT);
            continue;
        }
        d_row_src_off[dst_row] = d_dict_str_off[code];
        d_row_len[dst_row] = static_cast<uint64_t>(d_dict_str_len[code]);
    }
}

__global__ void VarcharFinalizeOffsetsKernel(const uint64_t *d_offsets64, const uint64_t *d_row_len,
                                             uint64_t total_rows, uint64_t out_data_cap_bytes,
                                             uint32_t *d_out_offsets, uint32_t *d_out_lengths,
                                             DecodeControl *ctrl) {
    if (ctrl->status != TENZZA_OK) return;
    const uint64_t total_bytes = d_offsets64[total_rows];
    if (total_bytes > out_data_cap_bytes) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            RecordError(ctrl, TENZZA_ERR_BUFFER_TOO_SMALL);
        }
        return;
    }
    if (total_bytes > static_cast<uint64_t>(UINT32_MAX)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            RecordError(ctrl, TENZZA_ERR_OVERFLOW);
        }
        return;
    }
    const uint64_t count = total_rows + 1u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        d_out_offsets[i] = static_cast<uint32_t>(d_offsets64[i]);
        if (d_out_lengths && i < total_rows) {
            d_out_lengths[i] = static_cast<uint32_t>(d_row_len[i]);
        }
    }
}

__global__ void VarcharCopyBytesKernel(const TenzzaParquetPageDecodeReq *pages,
                                       const uint64_t *page_task_offs, uint32_t num_pages,
                                       uint64_t total_page_rows, const uint8_t *d_dict_bytes,
                                       const uint32_t *d_row_src_off, const uint64_t *d_row_len,
                                       const uint32_t *d_out_offsets, uint8_t *d_out_data,
                                       const DecodeControl *ctrl) {
    if (ctrl->status != TENZZA_OK) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < total_page_rows; tid += stride) {
        const uint32_t pid = FindPageIndex(page_task_offs, num_pages, tid);
        const TenzzaParquetPageDecodeReq p = pages[pid];
        const uint32_t local_row = static_cast<uint32_t>(tid - page_task_offs[pid]);
        const uint64_t dst_row = static_cast<uint64_t>(p.row_offset) + local_row;
        const uint32_t len = static_cast<uint32_t>(d_row_len[dst_row]);
        if (len == 0u) continue;
        const uint8_t *src_base =
            (p.encoding == TENZZA_PQ_ENC_RLE_DICTIONARY) ? d_dict_bytes : p.d_page_bytes;
        const uint8_t *src = src_base + d_row_src_off[dst_row];
        uint8_t *dst = d_out_data + d_out_offsets[dst_row];
        for (uint32_t k = 0u; k < len; ++k) {
            dst[k] = src[k];
        }
    }
}

// ============================================================================
// Host Orchestration
// ============================================================================

TenzzaStatus DecodePageBatchImpl(const TenzzaParquetPageDecodeReq *pages, uint32_t num_pages,
                                 const TenzzaParquetColDecodeOut *col_out, hipStream_t stream,
                                 int device_id) {
    if (device_id < 0 || !col_out) return TENZZA_ERR_INVALID_ARG;
    if (col_out->h_out_null_count) *col_out->h_out_null_count = 0u;

    const int32_t dst_dtype = col_out->dst_dtype;
    const bool is_varchar = (dst_dtype == TENZZA_DTYPE_VARCHAR);
    const bool is_fixed = IsFixedDtype(dst_dtype);
    if (!is_varchar && !is_fixed) return TENZZA_ERR_UNSUPPORTED;
    if ((col_out->flags & ~kColFlagEmitDictCodesOnly) != 0u) return TENZZA_ERR_INVALID_ARG;

    const bool emit_dict_codes_only = (col_out->flags & kColFlagEmitDictCodesOnly) != 0u;
    if (emit_dict_codes_only && !is_varchar) return TENZZA_ERR_UNSUPPORTED;

    if (num_pages == 0u) {
        if (col_out->total_rows > 0u) return TENZZA_ERR_INVALID_ARG;
        if (is_varchar && !emit_dict_codes_only && col_out->d_out_offsets) {
            DeviceScope scope;
            if (!scope.Select(device_id)) return TENZZA_ERR_DEVICE;
            if (hipMemsetAsync(col_out->d_out_offsets, 0, sizeof(uint32_t), stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return TENZZA_ERR_DEVICE;
            }
        }
        return TENZZA_OK;
    }
    if (!pages) return TENZZA_ERR_INVALID_ARG;

    if (is_varchar) {
        if (!col_out->d_out_offsets) return TENZZA_ERR_INVALID_ARG;
        if (!emit_dict_codes_only && col_out->out_data_cap_bytes > 0u && !col_out->d_out_data) {
            return TENZZA_ERR_INVALID_ARG;
        }
    } else {
        const uint32_t elem_bytes = DtypeByteWidth(dst_dtype);
        if (col_out->total_rows > 0u && !col_out->d_out_data) return TENZZA_ERR_INVALID_ARG;
        if (col_out->total_rows > (std::numeric_limits<uint64_t>::max() / elem_bytes)) {
            return TENZZA_ERR_OVERFLOW;
        }
        if (col_out->out_data_cap_bytes < col_out->total_rows * elem_bytes) {
            return TENZZA_ERR_BUFFER_TOO_SMALL;
        }
    }

    bool has_any_nulls = false;
    bool has_plain = false;
    bool has_dict = false;
    bool has_delta = false;
    uint64_t total_page_rows = 0u;

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const auto &p = pages[i];
        if (p.reserved != 0u || (p.flags & ~kPageFlagKnownMask) != 0u) {
            return TENZZA_ERR_INVALID_ARG;
        }
        if (p.encoding > TENZZA_PQ_ENC_BYTE_STREAM_SPLIT) return TENZZA_ERR_UNSUPPORTED;
        const uint64_t page_end = static_cast<uint64_t>(p.row_offset) + p.num_values;
        if (page_end < p.row_offset || page_end > col_out->total_rows) {
            return TENZZA_ERR_EMPTY_OR_BOUNDS;
        }
        if (p.page_byte_len > 0u && !p.d_page_bytes) return TENZZA_ERR_INVALID_ARG;
        if (p.def_byte_len > 0u && !p.d_def_bytes) return TENZZA_ERR_INVALID_ARG;
        if ((p.flags & kPageFlagHasNulls) != 0u && p.d_def_bytes != nullptr) {
            has_any_nulls = true;
        }
        if (p.num_values > std::numeric_limits<uint64_t>::max() - total_page_rows) {
            return TENZZA_ERR_OVERFLOW;
        }
        total_page_rows += p.num_values;

        if (emit_dict_codes_only && p.encoding != TENZZA_PQ_ENC_RLE_DICTIONARY) {
            return TENZZA_ERR_UNSUPPORTED;
        }
        if (p.encoding == TENZZA_PQ_ENC_PLAIN) {
            has_plain = true;
        } else if (p.encoding == TENZZA_PQ_ENC_RLE_DICTIONARY) {
            has_dict = true;
            if (!emit_dict_codes_only && col_out->dict_num_values > 0u && !col_out->d_dict_bytes) {
                return TENZZA_ERR_INVALID_ARG;
            }
        } else if (p.encoding == TENZZA_PQ_ENC_DELTA_BINARY_PACKED) {
            if (!IsIntegerDtype(dst_dtype)) return TENZZA_ERR_UNSUPPORTED;
            has_delta = true;
        } else if (p.encoding == TENZZA_PQ_ENC_BYTE_STREAM_SPLIT) {
            if (is_varchar || dst_dtype == TENZZA_DTYPE_BOOL) return TENZZA_ERR_UNSUPPORTED;
            const uint32_t phys = EffectivePhysicalWidth(p.physical_byte_width, dst_dtype);
            if (!IsSupportedByteStreamSplitWidth(phys)) return TENZZA_ERR_UNSUPPORTED;
        }
    }

    DeviceScope scope;
    if (!scope.Select(device_id)) return TENZZA_ERR_DEVICE;

    // Query CUB/rocPRIM temporary scan bytes for flat VARCHAR offsets.
    size_t scan_temp_bytes = 0u;
    const bool need_varchar_scan = is_varchar && !emit_dict_codes_only;
    if (need_varchar_scan) {
        if (tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp_bytes,
                                                static_cast<const uint64_t *>(nullptr),
                                                static_cast<uint64_t *>(nullptr),
                                                static_cast<size_t>(col_out->total_rows + 1u),
                                                stream) != hipSuccess) {
            return TENZZA_ERR_DEVICE;
        }
        if (scan_temp_bytes == 0u) scan_temp_bytes = kWorkspaceAlign;
    }

    // Compute single contiguous bump-allocated device workspace size.
    const bool direct_dict_codes = emit_dict_codes_only && !has_any_nulls;
    size_t dev_off = 0u;
    const auto alloc_dev = [&](size_t bytes) -> size_t {
        if (bytes == 0u) return 0u;
        const size_t cur = dev_off;
        dev_off += AlignUp(bytes, kWorkspaceAlign);
        return cur;
    };

    const size_t off_ctrl = alloc_dev(sizeof(DecodeControl));
    const size_t off_pages = alloc_dev(static_cast<size_t>(num_pages) * sizeof(TenzzaParquetPageDecodeReq));
    const size_t off_task_offs = alloc_dev(static_cast<size_t>(num_pages + 1u) * sizeof(uint64_t));
    const size_t off_page_nn = alloc_dev(static_cast<size_t>(num_pages) * sizeof(uint32_t));
    const size_t off_nn_idx =
        has_any_nulls ? alloc_dev(static_cast<size_t>(col_out->total_rows) * sizeof(uint32_t)) : 0u;
    const size_t off_compact_u32 =
        (has_dict && !direct_dict_codes)
            ? alloc_dev(static_cast<size_t>(total_page_rows) * sizeof(uint32_t))
            : 0u;
    const size_t off_compact_u64 =
        (has_delta && has_any_nulls)
            ? alloc_dev(static_cast<size_t>(total_page_rows) * sizeof(uint64_t))
            : 0u;
    const size_t off_dict_str_off =
        (need_varchar_scan && has_dict && col_out->dict_num_values > 0u)
            ? alloc_dev(static_cast<size_t>(col_out->dict_num_values) * sizeof(uint32_t))
            : 0u;
    const size_t off_dict_str_len =
        (need_varchar_scan && has_dict && col_out->dict_num_values > 0u)
            ? alloc_dev(static_cast<size_t>(col_out->dict_num_values) * sizeof(uint32_t))
            : 0u;
    const size_t off_row_src_off =
        need_varchar_scan ? alloc_dev(static_cast<size_t>(col_out->total_rows) * sizeof(uint32_t))
                          : 0u;
    const size_t off_row_len =
        need_varchar_scan
            ? alloc_dev(static_cast<size_t>(col_out->total_rows + 1u) * sizeof(uint64_t))
            : 0u;
    const size_t off_offsets64 =
        need_varchar_scan
            ? alloc_dev(static_cast<size_t>(col_out->total_rows + 1u) * sizeof(uint64_t))
            : 0u;
    const size_t off_scan_temp = need_varchar_scan ? alloc_dev(scan_temp_bytes) : 0u;

    // Pack metadata upload prefix [ctrl, pages, task_offs, page_nn] in one contiguous H2D copy.
    const size_t meta_upload_bytes =
        off_page_nn + AlignUp(static_cast<size_t>(num_pages) * sizeof(uint32_t), kWorkspaceAlign);

    auto lease = WorkspacePool::Instance().Acquire(device_id);
    DecodeWorkspace &ws = *lease.ws;
    const TenzzaStatus ws_st = ws.Ensure(dev_off, meta_upload_bytes);
    if (ws_st != TENZZA_OK) return ws_st;

    // Populate pinned host metadata staging block.
    std::memset(ws.h_meta + off_ctrl, 0, sizeof(DecodeControl));
    std::memcpy(ws.h_meta + off_pages, pages,
                static_cast<size_t>(num_pages) * sizeof(TenzzaParquetPageDecodeReq));
    auto *h_task_offs = reinterpret_cast<uint64_t *>(ws.h_meta + off_task_offs);
    auto *h_page_nn = reinterpret_cast<uint32_t *>(ws.h_meta + off_page_nn);
    uint64_t acc_rows = 0u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        h_task_offs[i] = acc_rows;
        acc_rows += pages[i].num_values;
        h_page_nn[i] = pages[i].num_values;
    }
    h_task_offs[num_pages] = acc_rows;

    if (hipMemcpyAsync(ws.d_scratch, ws.h_meta, meta_upload_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        return TENZZA_ERR_DEVICE;
    }

    auto *d_ctrl = reinterpret_cast<DecodeControl *>(ws.d_scratch + off_ctrl);
    const auto *d_pages = reinterpret_cast<const TenzzaParquetPageDecodeReq *>(ws.d_scratch + off_pages);
    const auto *d_task_offs = reinterpret_cast<const uint64_t *>(ws.d_scratch + off_task_offs);
    auto *d_page_nn = reinterpret_cast<uint32_t *>(ws.d_scratch + off_page_nn);
    auto *d_nn_idx = has_any_nulls ? reinterpret_cast<uint32_t *>(ws.d_scratch + off_nn_idx) : nullptr;
    auto *d_compact_u32 =
        (has_dict && !direct_dict_codes) ? reinterpret_cast<uint32_t *>(ws.d_scratch + off_compact_u32)
                                         : nullptr;
    auto *d_compact_u64 =
        (has_delta && has_any_nulls) ? reinterpret_cast<uint64_t *>(ws.d_scratch + off_compact_u64)
                                     : nullptr;

    // Phase 1: Validity / DEF_LEVELS_RLE decoding.
    const uint64_t valid_words = (col_out->total_rows + 63u) >> 6u;
    if (has_any_nulls) {
        if (col_out->d_out_valid_bits && valid_words > 0u) {
            if (hipMemsetAsync(col_out->d_out_valid_bits, 0,
                               static_cast<size_t>(valid_words * sizeof(uint64_t)), stream) !=
                hipSuccess) {
                return TENZZA_ERR_DEVICE;
            }
        }
        const uint32_t def_grid = std::min(num_pages, kMaxGridBlocks);
        DecodeDefLevelsKernel<<<def_grid, kBlockThreads, 0, stream>>>(
            d_pages, num_pages, col_out->d_out_valid_bits, d_nn_idx, d_page_nn, d_ctrl);
        if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
    } else if (col_out->d_out_valid_bits && valid_words > 0u) {
        FillAllValidBitsKernel<<<GridForItems(valid_words), kBlockThreads, 0, stream>>>(
            col_out->d_out_valid_bits, col_out->total_rows);
        if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
    }

    // Phase 2: Encoding-specific inner decoding.
    const uint32_t page_grid = std::min(num_pages, kMaxGridBlocks);
    if (has_dict) {
        const bool enforce_bounds = !emit_dict_codes_only || (col_out->dict_num_values > 0u);
        DecodeDictIndicesKernel<<<page_grid, kBlockThreads, 0, stream>>>(
            d_pages, d_task_offs, d_page_nn, num_pages, d_compact_u32, col_out->d_out_offsets,
            direct_dict_codes, col_out->dict_num_values, enforce_bounds, d_ctrl);
        if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
    }

    if (emit_dict_codes_only) {
        if (has_any_nulls && total_page_rows > 0u) {
            ScatterDictCodesKernel<<<GridForItems(total_page_rows), kBlockThreads, 0, stream>>>(
                d_pages, d_task_offs, num_pages, total_page_rows, d_nn_idx, d_compact_u32,
                col_out->d_out_offsets, d_ctrl);
            if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
        }
    } else if (is_varchar) {
        auto *d_dict_str_off =
            (has_dict && col_out->dict_num_values > 0u)
                ? reinterpret_cast<uint32_t *>(ws.d_scratch + off_dict_str_off)
                : nullptr;
        auto *d_dict_str_len =
            (has_dict && col_out->dict_num_values > 0u)
                ? reinterpret_cast<uint32_t *>(ws.d_scratch + off_dict_str_len)
                : nullptr;
        auto *d_row_src_off = reinterpret_cast<uint32_t *>(ws.d_scratch + off_row_src_off);
        auto *d_row_len = reinterpret_cast<uint64_t *>(ws.d_scratch + off_row_len);
        auto *d_offsets64 = reinterpret_cast<uint64_t *>(ws.d_scratch + off_offsets64);
        void *d_scan_temp = ws.d_scratch + off_scan_temp;

        if (hipMemsetAsync(d_row_len, 0,
                           static_cast<size_t>((col_out->total_rows + 1u) * sizeof(uint64_t)),
                           stream) != hipSuccess) {
            return TENZZA_ERR_DEVICE;
        }

        if (has_dict && col_out->dict_num_values > 0u) {
            ParseVarcharDictKernel<<<1, 1, 0, stream>>>(col_out->d_dict_bytes,
                                                        col_out->dict_byte_len,
                                                        col_out->dict_num_values, d_dict_str_off,
                                                        d_dict_str_len, d_ctrl);
            if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
        }

        if (has_plain) {
            const uint32_t plain_grid = GridForItems(num_pages, 64u);
            VarcharPass1PlainKernel<<<plain_grid, 64u, 0, stream>>>(
                d_pages, num_pages, d_nn_idx, d_row_src_off, d_row_len, d_ctrl);
            if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
        }
        if (has_dict && total_page_rows > 0u) {
            VarcharPass1DictKernel<<<GridForItems(total_page_rows), kBlockThreads, 0, stream>>>(
                d_pages, d_task_offs, num_pages, total_page_rows, d_nn_idx, d_compact_u32,
                d_dict_str_off, d_dict_str_len, col_out->dict_num_values, d_row_src_off, d_row_len,
                d_ctrl);
            if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
        }

        size_t temp_bytes = scan_temp_bytes;
        if (tenzza::runtime::prim::ExclusiveSum(d_scan_temp, temp_bytes,
                                                static_cast<const uint64_t *>(d_row_len),
                                                d_offsets64,
                                                static_cast<size_t>(col_out->total_rows + 1u),
                                                stream) != hipSuccess) {
            return TENZZA_ERR_KERNEL_LAUNCH;
        }

        VarcharFinalizeOffsetsKernel<<<GridForItems(col_out->total_rows + 1u), kBlockThreads, 0,
                                       stream>>>(d_offsets64, d_row_len, col_out->total_rows,
                                                 col_out->out_data_cap_bytes,
                                                 col_out->d_out_offsets, col_out->d_out_lengths,
                                                 d_ctrl);
        if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;

        if (total_page_rows > 0u) {
            VarcharCopyBytesKernel<<<GridForItems(total_page_rows), kBlockThreads, 0, stream>>>(
                d_pages, d_task_offs, num_pages, total_page_rows, col_out->d_dict_bytes,
                d_row_src_off, d_row_len, col_out->d_out_offsets,
                static_cast<uint8_t *>(col_out->d_out_data), d_ctrl);
            if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
        }
    } else {
        if (has_delta) {
            DecodeDeltaBinaryPackedKernel<<<page_grid, kBlockThreads, 0, stream>>>(
                d_pages, d_task_offs, d_page_nn, num_pages, dst_dtype, col_out->d_out_data,
                d_compact_u64, d_ctrl);
            if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
        }
        if (total_page_rows > 0u) {
            DecodeFixedPagesKernel<<<GridForItems(total_page_rows), kBlockThreads, 0, stream>>>(
                d_pages, d_task_offs, d_page_nn, num_pages, total_page_rows, d_nn_idx,
                d_compact_u32, d_compact_u64, col_out->d_dict_bytes, col_out->dict_byte_len,
                col_out->dict_num_values, dst_dtype, col_out->d_out_data, d_ctrl);
            if (hipGetLastError() != hipSuccess) return TENZZA_ERR_KERNEL_LAUNCH;
        }
    }

    // Phase 3: Lightweight 16-byte pinned status & null-count readback.
    if (hipMemcpyAsync(ws.h_ctrl, d_ctrl, sizeof(DecodeControl), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return TENZZA_ERR_DEVICE;
    }

    if (col_out->h_out_null_count) {
        *col_out->h_out_null_count = ws.h_ctrl->null_count;
    }
    return static_cast<TenzzaStatus>(ws.h_ctrl->status);
}

} // namespace
} // namespace tenzza::storage::parquet_gpu

extern "C" int32_t tenzza_parquet_decode_page_batch(const TenzzaParquetPageDecodeReq *pages,
                                                    uint32_t num_pages,
                                                    const TenzzaParquetColDecodeOut *col_out,
                                                    TenzzaStream stream, int32_t device_id) {
    try {
        return tenzza::storage::parquet_gpu::DecodePageBatchImpl(
            pages, num_pages, col_out, static_cast<hipStream_t>(stream), device_id);
    } catch (const std::bad_alloc &) {
        return TENZZA_ERR_DEVICE_ALLOC;
    } catch (...) {
        return TENZZA_ERR_DEVICE;
    }
}
