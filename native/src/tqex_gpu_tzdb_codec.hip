// SPDX-License-Identifier: Apache-2.0
// Portable GPU `.tzdb` v1 inner+outer columnar encoders & decoders plus zero-GPU CPU
// reference decoders. Supports NVIDIA CUDA and AMD ROCm HIP (wave32 & wave64 safe),
// zero LibTorch, zero Thrust, zero external compression libraries.

#include "tqex_gpu_tzdb_c_api.h"
#include "tqex_gpu_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace tqex_tzdb_internal {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kDecodeTileRows = 1024u;
constexpr uint32_t kCopyTileBytes = 65536u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kTzdbPoolSlots = 4u;
constexpr uint32_t kOuterMicroblockBytes = 16384u;
constexpr uint32_t kOuterAutoMinBytes = 512u;
constexpr uint32_t kFixedDictHashCap = 65536u; // Power-of-2; supports up to 32768 unique values
constexpr uint32_t kFixedDictMaxUnique = 32768u;
constexpr uint32_t kMaxBatchDictSlots = 64u;
constexpr uint64_t kFixedDictEmptyKey = 0x9E3779B97F4A7C15ULL;
constexpr size_t kMaxPinnedStageBytes = 64ULL << 20;
constexpr uint32_t kValidIoFlags =
    static_cast<uint32_t>(TQEX_CODEC_FLAG_SRC_DEVICE) |
    static_cast<uint32_t>(TQEX_CODEC_FLAG_DST_DEVICE);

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
    if (out_dev) *out_dev = dev;
    return true;
}

template <typename T>
struct DevBuf {
    T *ptr = nullptr;
    size_t count = 0u;

    bool Alloc(size_t n) {
        Free();
        if (n == 0u) return true;
        if (hipMalloc(&ptr, n * sizeof(T)) != hipSuccess) {
            (void)hipGetLastError();
            ptr = nullptr;
            return false;
        }
        count = n;
        return true;
    }

    void Free() {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
            count = 0u;
        }
    }

    ~DevBuf() { Free(); }
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
};

template <typename T>
struct ReusableDevBuf {
    T *ptr = nullptr;
    size_t cap = 0u;

    bool Ensure(size_t need) {
        if (need <= cap) return true;
        size_t new_cap = (cap == 0u) ? need : std::max<size_t>(need, cap + (cap >> 1u));
        const size_t bytes = AlignUp64(new_cap * sizeof(T));
        T *new_ptr = nullptr;
        if (hipMalloc(&new_ptr, bytes) != hipSuccess) {
            (void)hipGetLastError();
            const size_t exact_bytes = AlignUp64(need * sizeof(T));
            if (hipMalloc(&new_ptr, exact_bytes) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            new_cap = need;
        }
        if (ptr) {
            (void)hipFree(ptr);
        }
        ptr = new_ptr;
        cap = new_cap;
        return true;
    }

    void Free() {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0u;
        }
    }

    ~ReusableDevBuf() { Free(); }
    ReusableDevBuf() = default;
    ReusableDevBuf(const ReusableDevBuf &) = delete;
    ReusableDevBuf &operator=(const ReusableDevBuf &) = delete;
};

struct ReusablePinnedBuf {
    uint8_t *ptr = nullptr;
    size_t cap = 0u;

    bool Ensure(size_t need_bytes) {
        if (need_bytes <= cap) return true;
        size_t new_cap = (cap == 0u) ? std::max<size_t>(need_bytes, 65536u)
                                     : std::max<size_t>(need_bytes, cap + (cap >> 1u));
        new_cap = AlignUp64(new_cap);
        uint8_t *new_ptr = nullptr;
        if (hipHostMalloc(&new_ptr, new_cap) != hipSuccess) {
            (void)hipGetLastError();
            new_cap = AlignUp64(need_bytes);
            if (hipHostMalloc(&new_ptr, new_cap) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
        }
        if (ptr) {
            (void)hipHostFree(ptr);
        }
        ptr = new_ptr;
        cap = new_cap;
        return true;
    }

    void Free() {
        if (ptr) {
            (void)hipHostFree(ptr);
            ptr = nullptr;
            cap = 0u;
        }
    }

    ~ReusablePinnedBuf() { Free(); }
    ReusablePinnedBuf() = default;
    ReusablePinnedBuf(const ReusablePinnedBuf &) = delete;
    ReusablePinnedBuf &operator=(const ReusablePinnedBuf &) = delete;
};

struct CopyRegionDesc {
    uint64_t src_off;
    uint64_t dst_off;
    uint32_t len;
    uint32_t _pad;
};

struct U32PrefixWriteDesc {
    uint64_t byte_offset;
    uint32_t value;
    uint32_t _pad;
};

struct FixedRgStatsDev {
    int64_t min_i64;
    int64_t max_i64;
    uint64_t min_u64;
    uint64_t max_u64;
    double min_f64;
    double max_f64;
    uint64_t bloom64;
    int64_t min_delta;
    int64_t max_delta;
    uint64_t const_lo;
    uint64_t const_hi;
    uint64_t first_val;
    uint32_t null_count;
    uint32_t num_runs;
    uint32_t has_nan;
    uint32_t not_constant;
    uint32_t delta_overflow;
    uint32_t has_valid;
    uint32_t first_valid_row;
    uint32_t hugeint_fits_i64;
};

struct FixedDictMetaDev {
    uint32_t dict_unique;
    uint32_t dict_overflow;
    uint32_t has_sentinel;
    uint32_t sentinel_code;
};

struct VarcharSortItem {
    uint64_t key8;
    uint32_t rep;
    uint32_t len;
};

struct VarcharDedupMetaDev {
    uint32_t null_count;
    uint32_t num_unique;
    uint64_t bloom64;
};

struct FixedBatchJob {
    uint64_t in_off;         // Byte offset into inner_dev_base (0 for ALL_NULL)
    uint64_t dst_row_offset; // Row offset in dst_values / dst_valid_bits
    uint32_t row_count;
    uint32_t in_len;         // uncompressed_bytes
    uint32_t elem_bytes;     // 1, 2, 4, 8, or 16
    uint32_t vbytes;         // Trailing validity bitmask bytes
    uint32_t aux0;           // RLE: ends_off; Const/Validity: validity_mode
    uint32_t aux1;           // RLE: max_runs upper bound
    uint32_t tile_end;       // Cumulative inclusive tile count end
    uint32_t _pad;
};

struct VarcharBatchJob {
    uint64_t in_off;         // Byte offset into inner_dev_base (0 for ALL_NULL)
    uint64_t bytes_off;      // Byte offset into d_bytes
    uint64_t dict_ends_off;  // Element offset into d_dict_ends / d_weights / d_hash / d_len
    uint64_t codes_off;      // Element offset into d_codes
    uint32_t row_count;
    uint32_t in_len;         // uncompressed_bytes
    uint32_t dict_entries;   // Expected or known dict_entries
    uint32_t bytes_len;      // Expected or known total_dict_bytes
    uint32_t orig_idx;       // Original chunk index [0..num_chunks)
    uint32_t flags;          // low 8 bits: validity_mode; bit 8: check_meta
    uint32_t row_tile_end;   // Cumulative tiles of ceil(row_count / kDecodeTileRows)
    uint32_t byte_tile_end;  // Cumulative tiles of ceil(bytes_len / kCopyTileBytes)
    uint32_t entry_tile_end; // Cumulative tiles of ceil(dict_entries / kDecodeTileRows)
    uint32_t group_tile_end; // Cumulative tiles of ceil(num_groups / kBlockThreads)
};

struct VarcharBatchMetaOut {
    uint32_t empty_code;
    uint32_t has_null;
    uint32_t bit_width;
    uint32_t _pad;
};

// ============================================================================
// Pooled Reusable GPU Encoder Workspaces (16 Non-Blocking Slots)
// ============================================================================

struct TzdbEncodeWorkspaceSlot {
    int device_id = -1;
    hipStream_t stream = nullptr;

    // Shared staging & inner/outer arenas
    ReusableDevBuf<uint8_t> d_in;
    ReusableDevBuf<uint64_t> d_valid;
    ReusableDevBuf<uint8_t> d_inner;
    ReusableDevBuf<uint8_t> d_outer_cand;
    ReusableDevBuf<uint8_t> d_outer_compact;
    ReusableDevBuf<CopyRegionDesc> d_copy_regs;
    ReusableDevBuf<U32PrefixWriteDesc> d_prefix_descs;

    // Fixed-width batch analysis & encoding arenas
    ReusableDevBuf<FixedRgStatsDev> d_stats;
    ReusableDevBuf<FixedDictMetaDev> d_dict_meta;
    ReusableDevBuf<uint64_t> d_dict_keys;
    ReusableDevBuf<uint32_t> d_dict_codes;
    ReusableDevBuf<uint64_t> d_dict_vals;
    ReusableDevBuf<uint8_t> d_hdr_stage;
    ReusableDevBuf<uint32_t> d_tmp_u32_a;
    ReusableDevBuf<uint32_t> d_tmp_u32_b;
    ReusableDevBuf<uint32_t> d_tmp_u32_c;
    ReusableDevBuf<uint32_t> d_scan_u32;
    ReusableDevBuf<uint64_t> d_scan_u64;
    ReusableDevBuf<uint64_t> d_tmp_u64_a;
    ReusableDevBuf<uint64_t> d_tmp_u64_b;

    // VARCHAR dedup, sort & front-coding arenas
    ReusableDevBuf<uint32_t> d_str_offsets;
    ReusableDevBuf<uint32_t> d_hash_rep;
    ReusableDevBuf<uint32_t> d_row_rep;
    ReusableDevBuf<uint32_t> d_rep_to_code;
    ReusableDevBuf<VarcharSortItem> d_sort_items;
    ReusableDevBuf<VarcharDedupMetaDev> d_vmeta;
    ReusableDevBuf<uint32_t> d_fc_a;
    ReusableDevBuf<uint32_t> d_fc_b;
    ReusableDevBuf<uint32_t> d_fc_c;
    ReusableDevBuf<uint32_t> d_fc_d;
    ReusableDevBuf<uint32_t> d_fc_inc;
    ReusableDevBuf<uint32_t> d_err;

    // Batched multi-RG GPU cold decode descriptor & metadata arenas
    ReusableDevBuf<FixedBatchJob> d_fixed_jobs;
    ReusableDevBuf<VarcharBatchJob> d_varchar_jobs;
    ReusableDevBuf<uint32_t> d_vbatch_meta;

    // Pinned host staging buffers for low-latency H2D/D2H transfers
    ReusablePinnedBuf h_pinned;
    ReusablePinnedBuf h_pinned_in;
    ReusablePinnedBuf h_pinned_valid;

    void FreeDeviceWorkspaces() {
        if (stream) {
            (void)hipStreamSynchronize(stream);
        }
        d_in.Free();
        d_valid.Free();
        d_inner.Free();
        d_outer_cand.Free();
        d_outer_compact.Free();
        d_copy_regs.Free();
        d_prefix_descs.Free();
        d_stats.Free();
        d_dict_meta.Free();
        d_dict_keys.Free();
        d_dict_codes.Free();
        d_dict_vals.Free();
        d_hdr_stage.Free();
        d_tmp_u32_a.Free();
        d_tmp_u32_b.Free();
        d_tmp_u32_c.Free();
        d_scan_u32.Free();
        d_scan_u64.Free();
        d_tmp_u64_a.Free();
        d_tmp_u64_b.Free();
        d_str_offsets.Free();
        d_hash_rep.Free();
        d_row_rep.Free();
        d_rep_to_code.Free();
        d_sort_items.Free();
        d_vmeta.Free();
        d_fc_a.Free();
        d_fc_b.Free();
        d_fc_c.Free();
        d_fc_d.Free();
        d_fc_inc.Free();
        d_err.Free();
        d_fixed_jobs.Free();
        d_varchar_jobs.Free();
        d_vbatch_meta.Free();
        (void)hipGetLastError();
    }

    ~TzdbEncodeWorkspaceSlot() {
        if (stream) {
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

struct TzdbEncodeWorkspacePool {
    std::mutex mu;
    uint32_t busy_mask = 0u;
    TzdbEncodeWorkspaceSlot slots[kTzdbPoolSlots]{};

    static TzdbEncodeWorkspacePool &Instance() {
        // Immortal singleton avoids teardown ordering hazards with GPU runtime exit.
        static TzdbEncodeWorkspacePool *inst = new TzdbEncodeWorkspacePool();
        return *inst;
    }
};

class TzdbEncodeWorkspaceLease {
public:
    TzdbEncodeWorkspaceLease() = default;
    TzdbEncodeWorkspaceLease(const TzdbEncodeWorkspaceLease &) = delete;
    TzdbEncodeWorkspaceLease &operator=(const TzdbEncodeWorkspaceLease &) = delete;

    ~TzdbEncodeWorkspaceLease() { Release(); }

    bool Acquire(int device_id, void *stream_opaque) {
        auto &pool = TzdbEncodeWorkspacePool::Instance();
        int picked = -1;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (uint32_t i = 0u; i < kTzdbPoolSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id == device_id) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
            if (picked < 0) {
                for (uint32_t i = 0u; i < kTzdbPoolSlots; ++i) {
                    if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id < 0) {
                        pool.busy_mask |= (1u << i);
                        picked = static_cast<int>(i);
                        break;
                    }
                }
            }
        }

        hipStream_t caller_stream = reinterpret_cast<hipStream_t>(stream_opaque);
        if (picked >= 0) {
            slot_idx_ = picked;
            slot_ = &pool.slots[picked];
            if (slot_->device_id < 0) {
                slot_->device_id = device_id;
            }
            if (caller_stream != nullptr) {
                exec_stream_ = caller_stream;
                return true;
            }
            if (slot_->stream == nullptr) {
                if (hipStreamCreateWithFlags(&slot_->stream, hipStreamNonBlocking) != hipSuccess) {
                    (void)hipGetLastError();
                    Release();
                    return false;
                }
            }
            exec_stream_ = slot_->stream;
            return true;
        }

        // All pooled slots are currently busy or bound to another device: private fallback slot.
        private_slot_ = new TzdbEncodeWorkspaceSlot();
        private_slot_->device_id = device_id;
        slot_ = private_slot_;
        if (caller_stream != nullptr) {
            exec_stream_ = caller_stream;
            return true;
        }
        if (hipStreamCreateWithFlags(&private_slot_->stream, hipStreamNonBlocking) != hipSuccess) {
            (void)hipGetLastError();
            Release();
            return false;
        }
        exec_stream_ = private_slot_->stream;
        return true;
    }

    hipStream_t stream() const { return exec_stream_; }
    TzdbEncodeWorkspaceSlot &ws() { return *slot_; }

    void MarkStreamDirty() { stream_dirty_ = true; }
    void ClearStreamDirty() { stream_dirty_ = false; }

    void Release() {
        if (stream_dirty_ && exec_stream_) {
            (void)hipStreamSynchronize(exec_stream_);
            (void)hipGetLastError();
            stream_dirty_ = false;
        }
        if (private_slot_) {
            delete private_slot_;
            private_slot_ = nullptr;
        }
        if (slot_idx_ >= 0) {
            auto &pool = TzdbEncodeWorkspacePool::Instance();
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx_));
            slot_idx_ = -1;
        }
        slot_ = nullptr;
        exec_stream_ = nullptr;
    }

private:
    int slot_idx_ = -1;
    TzdbEncodeWorkspaceSlot *slot_ = nullptr;
    TzdbEncodeWorkspaceSlot *private_slot_ = nullptr;
    hipStream_t exec_stream_ = nullptr;
    bool stream_dirty_ = false;
};

// ============================================================================
// Portable Device Scalar, Hash, Bloom & Bitpack Helpers
// ============================================================================

__device__ __forceinline__ bool DevValidBit(const uint64_t *valid_bits, uint32_t row) {
    if (!valid_bits) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ bool DevValidBitBytes(const uint8_t *valid_bytes, uint32_t row) {
    if (!valid_bytes) return true;
    return ((valid_bytes[row >> 3u] >> (row & 7u)) & 1u) != 0u;
}

__device__ __forceinline__ uint16_t DevReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) |
                                 (static_cast<uint32_t>(p[1]) << 8u));
}

__device__ __forceinline__ uint32_t DevReadU32Le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ uint64_t DevReadU64Le(const uint8_t *p) {
    return static_cast<uint64_t>(DevReadU32Le(p)) |
           (static_cast<uint64_t>(DevReadU32Le(p + 4u)) << 32u);
}

__device__ __forceinline__ uint64_t DevHashBytes64(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = 0u;
    while (pos + 8u <= len) {
        const uint64_t w = DevReadU64Le(bytes + pos);
        h ^= w;
        h *= 0x9E3779B185EBCA87ULL;
        h ^= h >> 31u;
        pos += 8u;
    }
    uint64_t tail = 0ULL;
    for (uint32_t shift = 0u; pos < len; ++pos, shift += 8u) {
        tail |= static_cast<uint64_t>(bytes[pos]) << shift;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

__device__ __forceinline__ uint64_t DevMix64(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t DevBloomMask(uint64_t h) {
    return (1ULL << (h & 63u)) | (1ULL << ((h >> 16u) & 63u)) | (1ULL << ((h >> 32u) & 63u));
}

__device__ __forceinline__ uint64_t DevStrPrefix8Be(const uint8_t *bytes, uint32_t len) {
    uint64_t out = 0ULL;
    const uint32_t n = (len < 8u) ? len : 8u;
    for (uint32_t i = 0u; i < n; ++i) {
        out |= static_cast<uint64_t>(bytes[i]) << (56u - (i * 8u));
    }
    return out;
}

__device__ __forceinline__ uint32_t DevUnpackU32(const uint8_t *packed, uint32_t idx,
                                                 uint32_t bit_width) {
    if (bit_width == 0u) return 0u;
    if (bit_width >= 32u) return DevReadU32Le(packed + static_cast<uint64_t>(idx) * 4ULL);
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
    const uint64_t word_idx = bit_pos >> 5u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 31ULL);
    const uint32_t w0 = DevReadU32Le(packed + (word_idx << 2u));
    const uint32_t mask = (1u << bit_width) - 1u;
    if (bit_in_word + bit_width <= 32u) {
        return (w0 >> bit_in_word) & mask;
    }
    const uint32_t w1 = DevReadU32Le(packed + ((word_idx + 1ULL) << 2u));
    return ((w0 >> bit_in_word) | (w1 << (32u - bit_in_word))) & mask;
}

__device__ __forceinline__ uint64_t DevUnpackU64(const uint8_t *packed, uint32_t idx,
                                                 uint32_t bit_width) {
    if (bit_width == 0u) return 0ULL;
    if (bit_width <= 32u) return static_cast<uint64_t>(DevUnpackU32(packed, idx, bit_width));
    if (bit_width >= 64u) return DevReadU64Le(packed + static_cast<uint64_t>(idx) * 8ULL);
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
    const uint64_t word_idx = bit_pos >> 6u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 63ULL);
    const uint64_t w0 = DevReadU64Le(packed + (word_idx << 3u));
    const uint64_t mask = (1ULL << bit_width) - 1ULL;
    if (bit_in_word + bit_width <= 64u) {
        return (w0 >> bit_in_word) & mask;
    }
    const uint64_t w1 = DevReadU64Le(packed + ((word_idx + 1ULL) << 3u));
    return ((w0 >> bit_in_word) | (w1 << (64u - bit_in_word))) & mask;
}

__device__ __forceinline__ uint64_t DevLoadFixedRawU64(const uint8_t *data, uint32_t elem_bytes,
                                                       uint32_t idx, uint8_t is_signed) {
    const uint8_t *p = data + static_cast<uint64_t>(idx) * static_cast<uint64_t>(elem_bytes);
    if (elem_bytes == 1u) {
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(*reinterpret_cast<const int8_t *>(p)))
                         : static_cast<uint64_t>(p[0]);
    }
    if (elem_bytes == 2u) {
        uint16_t v = 0u;
        __builtin_memcpy(&v, p, 2u);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (elem_bytes == 4u) {
        uint32_t v = 0u;
        __builtin_memcpy(&v, p, 4u);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    uint64_t v = 0ULL;
    __builtin_memcpy(&v, p, 8u);
    return v;
}

__device__ __forceinline__ void DevStoreFixedRawU64(uint8_t *data, uint32_t elem_bytes,
                                                    uint32_t idx, uint64_t val) {
    uint8_t *p = data + static_cast<uint64_t>(idx) * static_cast<uint64_t>(elem_bytes);
    if (elem_bytes == 1u) {
        p[0] = static_cast<uint8_t>(val & 0xFFu);
    } else if (elem_bytes == 2u) {
        const uint16_t v = static_cast<uint16_t>(val & 0xFFFFu);
        __builtin_memcpy(p, &v, 2u);
    } else if (elem_bytes == 4u) {
        const uint32_t v = static_cast<uint32_t>(val & 0xFFFFFFFFu);
        __builtin_memcpy(p, &v, 4u);
    } else if (elem_bytes == 8u) {
        __builtin_memcpy(p, &val, 8u);
    }
}

__device__ __forceinline__ void DevCopyElem(uint8_t *dst, const uint8_t *src,
                                            uint32_t elem_bytes) {
    if (elem_bytes == 1u) {
        dst[0] = src[0];
    } else if (elem_bytes == 2u) {
        uint16_t v;
        __builtin_memcpy(&v, src, 2u);
        __builtin_memcpy(dst, &v, 2u);
    } else if (elem_bytes == 4u) {
        uint32_t v;
        __builtin_memcpy(&v, src, 4u);
        __builtin_memcpy(dst, &v, 4u);
    } else if (elem_bytes == 8u) {
        uint64_t v;
        __builtin_memcpy(&v, src, 8u);
        __builtin_memcpy(dst, &v, 8u);
    } else {
        uint64_t v0, v1;
        __builtin_memcpy(&v0, src, 8u);
        __builtin_memcpy(&v1, src + 8u, 8u);
        __builtin_memcpy(dst, &v0, 8u);
        __builtin_memcpy(dst + 8u, &v1, 8u);
    }
}

__device__ __forceinline__ uint32_t DevBitpackBytesU32(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    return static_cast<uint32_t>(
        ((static_cast<uint64_t>(count) * static_cast<uint64_t>(bit_width) + 31ULL) / 32ULL) *
        4ULL);
}

__device__ __forceinline__ uint32_t DevBitpackBytesU64(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    if (bit_width <= 32u) return DevBitpackBytesU32(count, bit_width);
    return static_cast<uint32_t>(
        ((static_cast<uint64_t>(count) * static_cast<uint64_t>(bit_width) + 63ULL) / 64ULL) *
        8ULL);
}

template <typename T>
__device__ __forceinline__ T DevBlockInclusiveScan256(T val, uint32_t tid,
                                                      T (&s)[2][kBlockThreads],
                                                      T *out_block_total) {
    int cur = 0;
    s[0][tid] = val;
    __syncthreads();
    for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
        const T v = s[cur][tid];
        s[1 - cur][tid] = (tid >= off) ? static_cast<T>(v + s[cur][tid - off]) : v;
        cur = 1 - cur;
        __syncthreads();
    }
    const T res = s[cur][tid];
    if (out_block_total) {
        *out_block_total = s[cur][kBlockThreads - 1u];
    }
    __syncthreads();
    return res;
}

__device__ __forceinline__ bool DevFixedRowEq(const uint8_t *data, uint32_t elem_bytes,
                                              uint32_t a, uint32_t b) {
    const uint8_t *pa = data + static_cast<uint64_t>(a) * elem_bytes;
    const uint8_t *pb = data + static_cast<uint64_t>(b) * elem_bytes;
    if (elem_bytes == 1u) return pa[0] == pb[0];
    if (elem_bytes == 2u) {
        uint16_t va, vb;
        __builtin_memcpy(&va, pa, 2u);
        __builtin_memcpy(&vb, pb, 2u);
        return va == vb;
    }
    if (elem_bytes == 4u) {
        uint32_t va, vb;
        __builtin_memcpy(&va, pa, 4u);
        __builtin_memcpy(&vb, pb, 4u);
        return va == vb;
    }
    if (elem_bytes == 8u) {
        uint64_t va, vb;
        __builtin_memcpy(&va, pa, 8u);
        __builtin_memcpy(&vb, pb, 8u);
        return va == vb;
    }
    uint64_t a0, a1, b0, b1;
    __builtin_memcpy(&a0, pa, 8u);
    __builtin_memcpy(&a1, pa + 8u, 8u);
    __builtin_memcpy(&b0, pb, 8u);
    __builtin_memcpy(&b1, pb + 8u, 8u);
    return a0 == b0 && a1 == b1;
}

__device__ __forceinline__ void DevAtomicMinI64(int64_t *addr, int64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = atomicAdd(uaddr, 0ULL);
    for (;;) {
        const int64_t cur = static_cast<int64_t>(old);
        if (val >= cur) return;
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ void DevAtomicMaxI64(int64_t *addr, int64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = atomicAdd(uaddr, 0ULL);
    for (;;) {
        const int64_t cur = static_cast<int64_t>(old);
        if (val <= cur) return;
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ void DevAtomicMinU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = atomicAdd(uaddr, 0ULL);
    for (;;) {
        if (val >= static_cast<uint64_t>(old)) return;
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ void DevAtomicMaxU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = atomicAdd(uaddr, 0ULL);
    for (;;) {
        if (val <= static_cast<uint64_t>(old)) return;
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ void DevAtomicMinF64(double *addr, double val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = atomicAdd(uaddr, 0ULL);
    unsigned long long desired = 0ULL;
    __builtin_memcpy(&desired, &val, 8u);
    for (;;) {
        double cur = 0.0;
        __builtin_memcpy(&cur, &old, 8u);
        if (val >= cur) return;
        const unsigned long long prev = atomicCAS(uaddr, old, desired);
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ void DevAtomicMaxF64(double *addr, double val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = atomicAdd(uaddr, 0ULL);
    unsigned long long desired = 0ULL;
    __builtin_memcpy(&desired, &val, 8u);
    for (;;) {
        double cur = 0.0;
        __builtin_memcpy(&cur, &old, 8u);
        if (val <= cur) return;
        const unsigned long long prev = atomicCAS(uaddr, old, desired);
        if (prev == old) return;
        old = prev;
    }
}

// ============================================================================
// Portable Wave32/Wave64 Parallel Prefix Scan (Shared-Memory Hillis-Steele)
// ============================================================================

template <typename T>
__global__ void InclusiveBlockScan256Kernel(const T *in, T *out, T *block_sums, uint32_t n) {
    __shared__ T s[2][kBlockThreads];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;

    int cur = 0;
    s[0][tid] = (idx < n) ? in[idx] : static_cast<T>(0);
    __syncthreads();

    for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
        const T v = s[cur][tid];
        s[1 - cur][tid] = (tid >= off) ? static_cast<T>(v + s[cur][tid - off]) : v;
        cur = 1 - cur;
        __syncthreads();
    }

    if (idx < n) {
        out[idx] = s[cur][tid];
    }
    if (tid == kBlockThreads - 1u && block_sums != nullptr) {
        block_sums[blockIdx.x] = s[cur][kBlockThreads - 1u];
    }
}

template <typename T>
__global__ void AddScannedBlockSumsKernel(T *data, const T *block_sums, uint32_t n) {
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b == 0u) return;
    const uint32_t idx = b * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx < n) {
        data[idx] = static_cast<T>(data[idx] + block_sums[b - 1u]);
    }
}

template <typename T>
__global__ void InclusiveToExclusiveKernel(const T *in_orig, const T *inc, T *exc, uint32_t n) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx < n) {
        exc[idx] = static_cast<T>(inc[idx] - in_orig[idx]);
    }
}

inline size_t ComputeScanScratchElems(uint32_t n) {
    size_t total = 0u;
    uint32_t cur = n;
    while (cur > kBlockThreads) {
        const uint32_t nb = (cur + kBlockThreads - 1u) / kBlockThreads;
        total += AlignUp64(static_cast<size_t>(nb)) * 2u;
        cur = nb;
    }
    return total;
}

// Fully asynchronous workspace-backed inclusive scan (zero hipMalloc, zero intermediate syncs).
// Caller should ensure `d_scratch` has >= ComputeScanScratchElems(n) before launching a pipelined loop.
template <typename T>
bool RunGpuInclusiveScanAsync(const T *d_in, T *d_out, uint32_t n, ReusableDevBuf<T> &d_scratch,
                              hipStream_t stream) {
    if (n == 0u) return true;
    const uint32_t b0 = (n + kBlockThreads - 1u) / kBlockThreads;
    if (b0 == 1u) {
        InclusiveBlockScan256Kernel<T><<<1u, kBlockThreads, 0, stream>>>(d_in, d_out, nullptr, n);
        return hipGetLastError() == hipSuccess;
    }

    uint32_t lv_blocks[6];
    size_t lv_sum_off[6];
    size_t lv_scan_off[6];
    uint32_t num_levels = 0u;
    size_t cursor = 0u;
    uint32_t cur = n;
    while (cur > kBlockThreads && num_levels < 6u) {
        const uint32_t nb = (cur + kBlockThreads - 1u) / kBlockThreads;
        lv_blocks[num_levels] = nb;
        lv_sum_off[num_levels] = cursor;
        cursor += AlignUp64(static_cast<size_t>(nb));
        lv_scan_off[num_levels] = cursor;
        cursor += AlignUp64(static_cast<size_t>(nb));
        ++num_levels;
        cur = nb;
    }
    if (!d_scratch.Ensure(cursor)) return false;

    // Up-sweep: per-block inclusive scan + extract block totals.
    InclusiveBlockScan256Kernel<T><<<lv_blocks[0], kBlockThreads, 0, stream>>>(
        d_in, d_out, d_scratch.ptr + lv_sum_off[0], n);
    if (hipGetLastError() != hipSuccess) return false;

    for (uint32_t lv = 1u; lv < num_levels; ++lv) {
        InclusiveBlockScan256Kernel<T><<<lv_blocks[lv], kBlockThreads, 0, stream>>>(
            d_scratch.ptr + lv_sum_off[lv - 1u], d_scratch.ptr + lv_scan_off[lv - 1u],
            d_scratch.ptr + lv_sum_off[lv], lv_blocks[lv - 1u]);
        if (hipGetLastError() != hipSuccess) return false;
    }

    // Top level fits in 1 block (<= 256 elements).
    InclusiveBlockScan256Kernel<T><<<1u, kBlockThreads, 0, stream>>>(
        d_scratch.ptr + lv_sum_off[num_levels - 1u],
        d_scratch.ptr + lv_scan_off[num_levels - 1u], nullptr, lv_blocks[num_levels - 1u]);
    if (hipGetLastError() != hipSuccess) return false;

    // Down-sweep: propagate scanned block sums back to finer levels.
    for (int lv = static_cast<int>(num_levels) - 1; lv >= 1; --lv) {
        AddScannedBlockSumsKernel<T><<<lv_blocks[lv], kBlockThreads, 0, stream>>>(
            d_scratch.ptr + lv_scan_off[lv - 1u], d_scratch.ptr + lv_scan_off[lv],
            lv_blocks[lv - 1u]);
        if (hipGetLastError() != hipSuccess) return false;
    }
    AddScannedBlockSumsKernel<T><<<lv_blocks[0], kBlockThreads, 0, stream>>>(
        d_out, d_scratch.ptr + lv_scan_off[0], n);
    return hipGetLastError() == hipSuccess;
}

template <typename T>
bool RunGpuExclusiveScanAsync(const T *d_in, T *d_exc, T *d_inc_tmp, uint32_t n,
                              ReusableDevBuf<T> &d_scratch, hipStream_t stream) {
    if (n == 0u) return true;
    if (!RunGpuInclusiveScanAsync<T>(d_in, d_inc_tmp, n, d_scratch, stream)) return false;
    const uint32_t blocks = (n + kBlockThreads - 1u) / kBlockThreads;
    InclusiveToExclusiveKernel<T><<<blocks, kBlockThreads, 0, stream>>>(d_in, d_inc_tmp, d_exc, n);
    return hipGetLastError() == hipSuccess;
}

// ============================================================================
// Outer Micro-Block Framing Helpers (GPU Multi-Chunk Compressor & Decompressor)
// ============================================================================

struct OuterChunkSlice {
    uint64_t inner_offset;
    uint32_t inner_bytes;
    uint8_t inner_codec;
};

struct OuterChunkResult {
    uint8_t outer_codec;
    uint32_t compressed_bytes;
    uint64_t dst_offset;
};

__global__ void ScatterCopyRegionsKernel(const CopyRegionDesc *regions, uint32_t num_regions,
                                         const uint8_t *src_base, uint8_t *dst_base) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t r = static_cast<uint32_t>(blockIdx.x); r < num_regions;
         r += static_cast<uint32_t>(gridDim.x)) {
        const CopyRegionDesc desc = regions[r];
        const uint8_t *s = src_base + desc.src_off;
        uint8_t *d = dst_base + desc.dst_off;
        if (desc.len >= 16u &&
            ((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 3u) == 0u) {
            const uint32_t words = desc.len >> 2u;
            const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s);
            uint32_t *d32 = reinterpret_cast<uint32_t *>(d);
            for (uint32_t w = tid; w < words; w += kBlockThreads) {
                d32[w] = s32[w];
            }
            const uint32_t tail = words << 2u;
            for (uint32_t i = tail + tid; i < desc.len; i += kBlockThreads) {
                d[i] = s[i];
            }
        } else {
            for (uint32_t i = tid; i < desc.len; i += kBlockThreads) {
                d[i] = s[i];
            }
        }
    }
}

__global__ void WriteU32PrefixesKernel(const U32PrefixWriteDesc *descs, uint32_t n,
                                       uint8_t *base) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (i >= n) return;
    const U32PrefixWriteDesc d = descs[i];
    uint8_t *p = base + d.byte_offset;
    p[0] = static_cast<uint8_t>(d.value & 0xFFu);
    p[1] = static_cast<uint8_t>((d.value >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((d.value >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((d.value >> 24u) & 0xFFu);
}

// Compresses one or more contiguous device inner payloads into outer-framed (or raw NONE)
// chunks in `h_out_buf` using 16 KiB parallel micro-blocks and single-pass AUTO compression.
int32_t CompressOuterChunksFromDevice(const uint8_t *d_inner_base, size_t d_inner_total_bytes,
                                      const std::vector<OuterChunkSlice> &slices,
                                      uint32_t outer_codec_pref, hipStream_t stream,
                                      TzdbEncodeWorkspaceSlot &ws,
                                      std::vector<uint8_t> &h_out_buf,
                                      std::vector<OuterChunkResult> &out_results) {
    const uint32_t num_chunks = static_cast<uint32_t>(slices.size());
    out_results.assign(num_chunks, OuterChunkResult{static_cast<uint8_t>(TQEX_CODEC_NONE), 0u, 0u});
    h_out_buf.clear();

    if (num_chunks == 0u) return TQEX_CODEC_OK;

    if (outer_codec_pref == TQEX_TZDB_OUTER_PREF_NONE) {
        size_t total = 0u;
        uint32_t nonempty_cnt = 0u;
        uint32_t last_nonempty = 0u;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            out_results[c].outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
            out_results[c].compressed_bytes = slices[c].inner_bytes;
            out_results[c].dst_offset = total;
            total += slices[c].inner_bytes;
            if (slices[c].inner_bytes > 0u) {
                ++nonempty_cnt;
                last_nonempty = c;
            }
        }
        h_out_buf.resize(total);
        if (total == 0u) return TQEX_CODEC_OK;
        if (nonempty_cnt == 1u) {
            if (hipMemcpyAsync(h_out_buf.data(), d_inner_base + slices[last_nonempty].inner_offset,
                               total, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            return TQEX_CODEC_OK;
        }
        // Coalesce multiple chunks on GPU into one contiguous buffer, then single D2H.
        const size_t regs_bytes = static_cast<size_t>(nonempty_cnt) * sizeof(CopyRegionDesc);
        if (!ws.d_copy_regs.Ensure(nonempty_cnt) || !ws.d_outer_compact.Ensure(total) ||
            !ws.h_pinned.Ensure(regs_bytes)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        auto *h_regs = reinterpret_cast<CopyRegionDesc *>(ws.h_pinned.ptr);
        uint32_t ri = 0u;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            if (slices[c].inner_bytes == 0u) continue;
            h_regs[ri++] = CopyRegionDesc{slices[c].inner_offset, out_results[c].dst_offset,
                                          slices[c].inner_bytes, 0u};
        }
        if (hipMemcpyAsync(ws.d_copy_regs.ptr, h_regs, regs_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        const uint32_t gblocks = std::min<uint32_t>(nonempty_cnt, kMaxGridBlocks);
        ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
            ws.d_copy_regs.ptr, nonempty_cnt, d_inner_base, ws.d_outer_compact.ptr);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out_buf.data(), ws.d_outer_compact.ptr, total, hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        return TQEX_CODEC_OK;
    }

    const bool is_auto = (outer_codec_pref == TQEX_TZDB_OUTER_PREF_AUTO);
    if (!is_auto && outer_codec_pref != TQEX_TZDB_OUTER_PREF_LZ4_RAW &&
        outer_codec_pref != TQEX_TZDB_OUTER_PREF_RANS_32 &&
        outer_codec_pref != TQEX_TZDB_OUTER_PREF_LZ4_RANS) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }

    constexpr uint32_t kMinFrameOverhead =
        static_cast<uint32_t>(sizeof(TzdbOuterFrameHeader) + sizeof(TzdbOuterBlockDesc));

    // Build 16 KiB micro-block list across all eligible chunks.
    struct MbInfo {
        uint32_t chunk_idx;
        uint64_t src_off;
        uint32_t raw_len;
        bool rans_only;
    };
    std::vector<MbInfo> mbs;
    std::vector<uint32_t> chunk_mb_start(num_chunks, 0u);
    std::vector<uint32_t> chunk_mb_count(num_chunks, 0u);
    std::vector<uint32_t> lz4_mbs;
    std::vector<uint32_t> direct_rans_mbs;
    std::vector<uint32_t> explicit_mbs;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        chunk_mb_start[c] = static_cast<uint32_t>(mbs.size());
        const uint32_t in_bytes = slices[c].inner_bytes;
        if (in_bytes == 0u) continue;

        if (is_auto) {
            if (in_bytes < kOuterAutoMinBytes) continue;
            const uint8_t ic = slices[c].inner_codec;
            const bool rans_only = (ic == TZDB_INNER_FOR_BP || ic == TZDB_INNER_DELTA_FOR_BP ||
                                    ic == TZDB_INNER_DICT_BP);
            if (rans_only && in_bytes <= TZDB_RANS32_HEADER_BYTES + kMinFrameOverhead) {
                continue;
            }
            uint32_t rem = in_bytes;
            uint64_t off = slices[c].inner_offset;
            while (rem > 0u) {
                const uint32_t take = (rem > kOuterMicroblockBytes) ? kOuterMicroblockBytes : rem;
                const uint32_t mb_idx = static_cast<uint32_t>(mbs.size());
                mbs.push_back(MbInfo{c, off, take, rans_only});
                if (!rans_only) {
                    if (take > kMinFrameOverhead) {
                        lz4_mbs.push_back(mb_idx);
                    }
                } else {
                    if (take > TZDB_RANS32_HEADER_BYTES) {
                        direct_rans_mbs.push_back(mb_idx);
                    }
                }
                off += take;
                rem -= take;
            }
        } else {
            const uint32_t min_chunk =
                (outer_codec_pref == TQEX_TZDB_OUTER_PREF_LZ4_RAW)
                    ? kMinFrameOverhead
                    : (TZDB_RANS32_HEADER_BYTES + kMinFrameOverhead);
            if (in_bytes <= min_chunk) continue;
            const uint32_t min_mb =
                (outer_codec_pref == TQEX_TZDB_OUTER_PREF_LZ4_RAW) ? 32u : TZDB_RANS32_HEADER_BYTES;
            uint32_t rem = in_bytes;
            uint64_t off = slices[c].inner_offset;
            while (rem > 0u) {
                const uint32_t take = (rem > kOuterMicroblockBytes) ? kOuterMicroblockBytes : rem;
                const uint32_t mb_idx = static_cast<uint32_t>(mbs.size());
                mbs.push_back(MbInfo{c, off, take, false});
                if (take > min_mb) {
                    explicit_mbs.push_back(mb_idx);
                }
                off += take;
                rem -= take;
            }
        }
        chunk_mb_count[c] = static_cast<uint32_t>(mbs.size()) - chunk_mb_start[c];
    }

    const uint32_t num_mbs = static_cast<uint32_t>(mbs.size());

    struct MbWin {
        uint8_t codec;
        uint32_t comp_len;
        bool from_cand;
        uint64_t src_off; // in ws.d_outer_cand if from_cand, else in d_inner_base
    };
    std::vector<MbWin> winners(num_mbs);
    for (uint32_t m = 0u; m < num_mbs; ++m) {
        winners[m] = MbWin{static_cast<uint8_t>(TQEX_CODEC_NONE), mbs[m].raw_len, false, mbs[m].src_off};
    }

    if (is_auto && num_mbs > 0u) {
        // Pre-size single candidate arena so LZ4 outputs and RANS/LZ4_RANS outputs stay valid together.
        uint64_t lz4_arena_bytes = 0u;
        std::vector<uint64_t> lz4_slot_offs(lz4_mbs.size(), 0u);
        for (size_t k = 0u; k < lz4_mbs.size(); ++k) {
            lz4_slot_offs[k] = lz4_arena_bytes;
            lz4_arena_bytes += AlignUp64(4u + mbs[lz4_mbs[k]].raw_len);
        }
        uint64_t rans_arena_bytes = 0u;
        for (uint32_t m = 0u; m < num_mbs; ++m) {
            rans_arena_bytes += AlignUp64(mbs[m].raw_len);
        }
        const uint64_t total_cand_bytes = lz4_arena_bytes + rans_arena_bytes;
        if (total_cand_bytes > 0u && !ws.d_outer_cand.Ensure(static_cast<size_t>(total_cand_bytes))) {
            return TQEX_CODEC_ERR_DEVICE;
        }

        struct Lz4RansJob {
            uint32_t mb_idx;
            uint64_t lz4_slot_off;
            uint32_t lz4_len;
        };
        std::vector<Lz4RansJob> lz4_rans_jobs;

        // Pass 1: Run LZ4_RAW ONCE on LZ4-eligible micro-blocks (writing at slot_off + 4).
        if (!lz4_mbs.empty()) {
            const uint32_t nl = static_cast<uint32_t>(lz4_mbs.size());
            std::vector<TqexGpuCodecCompressPageDesc> lz4_pages(nl);
            for (uint32_t k = 0u; k < nl; ++k) {
                const uint32_t m = lz4_mbs[k];
                lz4_pages[k].src_offset = mbs[m].src_off;
                lz4_pages[k].dst_offset = lz4_slot_offs[k] + 4u;
                lz4_pages[k].uncompressed_bytes = mbs[m].raw_len;
                lz4_pages[k].max_compressed_bytes = mbs[m].raw_len - 1u;
                lz4_pages[k].codec = TQEX_CODEC_LZ4_RAW;
                lz4_pages[k].flags = 0u;
            }
            std::vector<uint32_t> comp_lens(nl, 0u);
            std::vector<int32_t> comp_stats(nl, TQEX_CODEC_OK);
            const int32_t rc = tqex_gpu_compress_batch_v1(
                lz4_pages.data(), nl, d_inner_base, d_inner_total_bytes, ws.d_outer_cand.ptr,
                static_cast<size_t>(lz4_arena_bytes),
                TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                reinterpret_cast<void *>(stream), comp_lens.data(), comp_stats.data());
            if (rc == TQEX_CODEC_ERR_DEVICE || rc == TQEX_CODEC_ERR_INVALID_ARG ||
                rc == TQEX_CODEC_ERR_UNSUPPORTED) {
                return rc;
            }

            lz4_rans_jobs.reserve(nl);
            for (uint32_t k = 0u; k < nl; ++k) {
                const uint32_t m = lz4_mbs[k];
                if (comp_stats[k] == TQEX_CODEC_OK && comp_lens[k] < winners[m].comp_len) {
                    winners[m].codec = static_cast<uint8_t>(TQEX_CODEC_LZ4_RAW);
                    winners[m].comp_len = comp_lens[k];
                    winners[m].from_cand = true;
                    winners[m].src_off = lz4_slot_offs[k] + 4u;
                    if (4u + comp_lens[k] > TZDB_RANS32_HEADER_BYTES && comp_lens[k] > 1u) {
                        lz4_rans_jobs.push_back(Lz4RansJob{m, lz4_slot_offs[k], comp_lens[k]});
                    }
                } else if (mbs[m].raw_len > TZDB_RANS32_HEADER_BYTES) {
                    // LZ4 found no savings; still give RANS_32 a single pass on raw bytes.
                    direct_rans_mbs.push_back(m);
                }
            }
        }

        uint64_t rans_cursor = 0u;
        uint8_t *d_rans_base = ws.d_outer_cand.ptr + lz4_arena_bytes;

        // Pass 2a: Run RANS_32 ONCE on the already-computed LZ4 outputs -> exact LZ4_RANS wire format!
        if (!lz4_rans_jobs.empty()) {
            const uint32_t nj = static_cast<uint32_t>(lz4_rans_jobs.size());
            const size_t pbytes = static_cast<size_t>(nj) * sizeof(U32PrefixWriteDesc);
            if (!ws.d_prefix_descs.Ensure(nj) || !ws.h_pinned.Ensure(pbytes)) {
                return TQEX_CODEC_ERR_DEVICE;
            }
            auto *h_pdesc = reinterpret_cast<U32PrefixWriteDesc *>(ws.h_pinned.ptr);
            std::vector<TqexGpuCodecCompressPageDesc> lr_pages(nj);
            for (uint32_t j = 0u; j < nj; ++j) {
                const auto &job = lz4_rans_jobs[j];
                h_pdesc[j] = U32PrefixWriteDesc{job.lz4_slot_off, job.lz4_len, 0u};
                lr_pages[j].src_offset = job.lz4_slot_off;
                lr_pages[j].dst_offset = rans_cursor;
                lr_pages[j].uncompressed_bytes = 4u + job.lz4_len;
                lr_pages[j].max_compressed_bytes = job.lz4_len - 1u;
                lr_pages[j].codec = TQEX_CODEC_RANS_32;
                lr_pages[j].flags = 0u;
                rans_cursor += AlignUp64(job.lz4_len);
            }
            if (hipMemcpyAsync(ws.d_prefix_descs.ptr, h_pdesc, pbytes, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            const uint32_t pblocks = (nj + kBlockThreads - 1u) / kBlockThreads;
            WriteU32PrefixesKernel<<<pblocks, kBlockThreads, 0, stream>>>(
                ws.d_prefix_descs.ptr, nj, ws.d_outer_cand.ptr);
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }

            std::vector<uint32_t> lr_lens(nj, 0u);
            std::vector<int32_t> lr_stats(nj, TQEX_CODEC_OK);
            const int32_t rc = tqex_gpu_compress_batch_v1(
                lr_pages.data(), nj, ws.d_outer_cand.ptr, static_cast<size_t>(lz4_arena_bytes),
                d_rans_base, static_cast<size_t>(rans_arena_bytes),
                TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                reinterpret_cast<void *>(stream), lr_lens.data(), lr_stats.data());
            if (rc == TQEX_CODEC_ERR_DEVICE || rc == TQEX_CODEC_ERR_INVALID_ARG ||
                rc == TQEX_CODEC_ERR_UNSUPPORTED) {
                return rc;
            }

            for (uint32_t j = 0u; j < nj; ++j) {
                const uint32_t m = lz4_rans_jobs[j].mb_idx;
                if (lr_stats[j] == TQEX_CODEC_OK && lr_lens[j] < winners[m].comp_len) {
                    winners[m].codec = static_cast<uint8_t>(TQEX_CODEC_LZ4_RANS);
                    winners[m].comp_len = lr_lens[j];
                    winners[m].from_cand = true;
                    winners[m].src_off = lz4_arena_bytes + lr_pages[j].dst_offset;
                }
            }
        }

        // Pass 2b: Run RANS_32 ONCE on bitpacked integer micro-blocks (+ LZ4-overflowed micro-blocks).
        if (!direct_rans_mbs.empty()) {
            const uint32_t nr = static_cast<uint32_t>(direct_rans_mbs.size());
            std::vector<TqexGpuCodecCompressPageDesc> dr_pages(nr);
            for (uint32_t j = 0u; j < nr; ++j) {
                const uint32_t m = direct_rans_mbs[j];
                dr_pages[j].src_offset = mbs[m].src_off;
                dr_pages[j].dst_offset = rans_cursor;
                dr_pages[j].uncompressed_bytes = mbs[m].raw_len;
                dr_pages[j].max_compressed_bytes = mbs[m].raw_len - 1u;
                dr_pages[j].codec = TQEX_CODEC_RANS_32;
                dr_pages[j].flags = 0u;
                rans_cursor += AlignUp64(mbs[m].raw_len);
            }
            std::vector<uint32_t> dr_lens(nr, 0u);
            std::vector<int32_t> dr_stats(nr, TQEX_CODEC_OK);
            const int32_t rc = tqex_gpu_compress_batch_v1(
                dr_pages.data(), nr, d_inner_base, d_inner_total_bytes, d_rans_base,
                static_cast<size_t>(rans_arena_bytes),
                TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                reinterpret_cast<void *>(stream), dr_lens.data(), dr_stats.data());
            if (rc == TQEX_CODEC_ERR_DEVICE || rc == TQEX_CODEC_ERR_INVALID_ARG ||
                rc == TQEX_CODEC_ERR_UNSUPPORTED) {
                return rc;
            }
            for (uint32_t j = 0u; j < nr; ++j) {
                const uint32_t m = direct_rans_mbs[j];
                if (dr_stats[j] == TQEX_CODEC_OK && dr_lens[j] < winners[m].comp_len) {
                    winners[m].codec = static_cast<uint8_t>(TQEX_CODEC_RANS_32);
                    winners[m].comp_len = dr_lens[j];
                    winners[m].from_cand = true;
                    winners[m].src_off = lz4_arena_bytes + dr_pages[j].dst_offset;
                }
            }
        }
    } else if (!is_auto && !explicit_mbs.empty()) {
        const uint32_t ne = static_cast<uint32_t>(explicit_mbs.size());
        std::vector<TqexGpuCodecCompressPageDesc> pages(ne);
        uint64_t cand_cursor = 0u;
        for (uint32_t k = 0u; k < ne; ++k) {
            const uint32_t m = explicit_mbs[k];
            pages[k].src_offset = mbs[m].src_off;
            pages[k].dst_offset = cand_cursor;
            pages[k].uncompressed_bytes = mbs[m].raw_len;
            pages[k].max_compressed_bytes = mbs[m].raw_len - 1u;
            pages[k].codec = static_cast<int32_t>(outer_codec_pref);
            pages[k].flags = 0u;
            cand_cursor += AlignUp64(mbs[m].raw_len);
        }
        if (!ws.d_outer_cand.Ensure(static_cast<size_t>(cand_cursor))) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        std::vector<uint32_t> comp_lens(ne, 0u);
        std::vector<int32_t> comp_stats(ne, TQEX_CODEC_OK);
        const int32_t rc = tqex_gpu_compress_batch_v1(
            pages.data(), ne, d_inner_base, d_inner_total_bytes, ws.d_outer_cand.ptr,
            static_cast<size_t>(cand_cursor),
            TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
            reinterpret_cast<void *>(stream), comp_lens.data(), comp_stats.data());
        if (rc == TQEX_CODEC_ERR_DEVICE || rc == TQEX_CODEC_ERR_INVALID_ARG ||
            rc == TQEX_CODEC_ERR_UNSUPPORTED) {
            return rc;
        }
        for (uint32_t k = 0u; k < ne; ++k) {
            const uint32_t m = explicit_mbs[k];
            if (comp_stats[k] == TQEX_CODEC_OK && comp_lens[k] < winners[m].comp_len) {
                winners[m].codec = static_cast<uint8_t>(outer_codec_pref);
                winners[m].comp_len = comp_lens[k];
                winners[m].from_cand = true;
                winners[m].src_off = pages[k].dst_offset;
            }
        }
    }

    // Compute final chunk sizes and pack output buffer (single GPU gather + single D2H).
    size_t total_out_bytes = 0u;
    std::vector<bool> chunk_framed(num_chunks, false);
    std::vector<CopyRegionDesc> cand_copies;
    std::vector<CopyRegionDesc> raw_copies;
    uint64_t compact_cand_len = 0u;
    uint64_t compact_raw_len = 0u;

    struct PatchEntry {
        bool from_cand;
        uint64_t compact_off;
        uint64_t out_off;
        uint32_t len;
    };
    std::vector<PatchEntry> patches;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        out_results[c].dst_offset = total_out_bytes;
        const uint32_t raw_bytes = slices[c].inner_bytes;
        if (raw_bytes == 0u) {
            out_results[c].outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
            out_results[c].compressed_bytes = 0u;
            continue;
        }
        const uint32_t mb0 = chunk_mb_start[c];
        const uint32_t mbn = chunk_mb_count[c];
        uint64_t payload_sum = 0u;
        uint8_t dom_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        for (uint32_t j = 0u; j < mbn; ++j) {
            const MbWin &w = winners[mb0 + j];
            payload_sum += w.comp_len;
            if (w.codec == TQEX_CODEC_LZ4_RANS) {
                dom_codec = static_cast<uint8_t>(TQEX_CODEC_LZ4_RANS);
            } else if (w.codec == TQEX_CODEC_RANS_32 && dom_codec != TQEX_CODEC_LZ4_RANS) {
                dom_codec = static_cast<uint8_t>(TQEX_CODEC_RANS_32);
            } else if (w.codec == TQEX_CODEC_LZ4_RAW && dom_codec == TQEX_CODEC_NONE) {
                dom_codec = static_cast<uint8_t>(TQEX_CODEC_LZ4_RAW);
            }
        }
        const uint64_t hdr_bytes =
            sizeof(TzdbOuterFrameHeader) + static_cast<uint64_t>(mbn) * sizeof(TzdbOuterBlockDesc);
        const uint64_t framed_total = hdr_bytes + payload_sum;

        if (mbn > 0u && dom_codec != TQEX_CODEC_NONE &&
            framed_total < static_cast<uint64_t>(raw_bytes)) {
            chunk_framed[c] = true;
            out_results[c].outer_codec = dom_codec;
            out_results[c].compressed_bytes = static_cast<uint32_t>(framed_total);
            uint64_t out_pay_cursor = total_out_bytes + hdr_bytes;
            for (uint32_t j = 0u; j < mbn; ++j) {
                const MbWin &w = winners[mb0 + j];
                if (w.comp_len > 0u) {
                    if (w.from_cand) {
                        cand_copies.push_back(CopyRegionDesc{w.src_off, compact_cand_len, w.comp_len, 0u});
                        patches.push_back(PatchEntry{true, compact_cand_len, out_pay_cursor, w.comp_len});
                        compact_cand_len += w.comp_len;
                    } else {
                        raw_copies.push_back(CopyRegionDesc{w.src_off, compact_raw_len, w.comp_len, 0u});
                        patches.push_back(PatchEntry{false, compact_raw_len, out_pay_cursor, w.comp_len});
                        compact_raw_len += w.comp_len;
                    }
                    out_pay_cursor += w.comp_len;
                }
            }
            total_out_bytes += static_cast<size_t>(framed_total);
        } else {
            chunk_framed[c] = false;
            out_results[c].outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
            out_results[c].compressed_bytes = raw_bytes;
            raw_copies.push_back(
                CopyRegionDesc{slices[c].inner_offset, compact_raw_len, raw_bytes, 0u});
            patches.push_back(PatchEntry{false, compact_raw_len, total_out_bytes, raw_bytes});
            compact_raw_len += raw_bytes;
            total_out_bytes += static_cast<size_t>(raw_bytes);
        }
    }

    h_out_buf.assign(total_out_bytes, 0u);

    // Write frame headers on host.
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        if (!chunk_framed[c]) continue;
        const uint32_t mb0 = chunk_mb_start[c];
        const uint32_t mbn = chunk_mb_count[c];
        uint8_t *dst = h_out_buf.data() + out_results[c].dst_offset;

        TzdbOuterFrameHeader fhdr{};
        fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
        fhdr.num_blocks = mbn;
        fhdr.block_size = kOuterMicroblockBytes;
        fhdr.uncompressed_bytes = slices[c].inner_bytes;
        std::memcpy(dst, &fhdr, sizeof(fhdr));

        uint32_t pay_off = 0u;
        for (uint32_t j = 0u; j < mbn; ++j) {
            const MbWin &w = winners[mb0 + j];
            TzdbOuterBlockDesc bd{};
            bd.payload_offset = pay_off;
            bd.compressed_bytes = w.comp_len;
            bd.uncompressed_bytes = mbs[mb0 + j].raw_len;
            bd.codec = w.codec;
            std::memcpy(dst + sizeof(fhdr) + static_cast<size_t>(j) * sizeof(bd), &bd, sizeof(bd));
            pay_off += w.comp_len;
        }
    }

    // Gather both candidate and raw winning payloads into one compact buffer, then single D2H + sync.
    const uint64_t compact_total = compact_cand_len + compact_raw_len;
    if (compact_total > 0u) {
        const size_t n_cand = cand_copies.size();
        const size_t n_raw = raw_copies.size();
        const size_t n_all = n_cand + n_raw;
        const size_t regs_bytes = n_all * sizeof(CopyRegionDesc);
        if (!ws.d_copy_regs.Ensure(n_all) ||
            !ws.d_outer_compact.Ensure(static_cast<size_t>(compact_total)) ||
            !ws.h_pinned.Ensure(regs_bytes)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        auto *h_regs = reinterpret_cast<CopyRegionDesc *>(ws.h_pinned.ptr);
        if (n_cand > 0u) {
            std::memcpy(h_regs, cand_copies.data(), n_cand * sizeof(CopyRegionDesc));
        }
        for (size_t i = 0u; i < n_raw; ++i) {
            CopyRegionDesc d = raw_copies[i];
            d.dst_off += compact_cand_len;
            h_regs[n_cand + i] = d;
        }
        if (hipMemcpyAsync(ws.d_copy_regs.ptr, h_regs, regs_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (n_cand > 0u) {
            const uint32_t gblocks = std::min<uint32_t>(static_cast<uint32_t>(n_cand), kMaxGridBlocks);
            ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                ws.d_copy_regs.ptr, static_cast<uint32_t>(n_cand), ws.d_outer_cand.ptr,
                ws.d_outer_compact.ptr);
        }
        if (n_raw > 0u) {
            const uint32_t gblocks = std::min<uint32_t>(static_cast<uint32_t>(n_raw), kMaxGridBlocks);
            ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                ws.d_copy_regs.ptr + n_cand, static_cast<uint32_t>(n_raw), d_inner_base,
                ws.d_outer_compact.ptr);
        }
        if (hipGetLastError() != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }

        std::vector<uint8_t> h_compact_vec;
        uint8_t *h_compact_ptr = nullptr;
        if (compact_total <= (4ULL << 20) && ws.h_pinned_in.Ensure(static_cast<size_t>(compact_total))) {
            h_compact_ptr = ws.h_pinned_in.ptr;
        } else {
            h_compact_vec.resize(static_cast<size_t>(compact_total));
            h_compact_ptr = h_compact_vec.data();
        }
        if (hipMemcpyAsync(h_compact_ptr, ws.d_outer_compact.ptr,
                           static_cast<size_t>(compact_total), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }

        const uint8_t *cand_ptr = h_compact_ptr;
        const uint8_t *raw_ptr = h_compact_ptr + compact_cand_len;
        for (const auto &pe : patches) {
            const uint8_t *src =
                pe.from_cand ? (cand_ptr + pe.compact_off) : (raw_ptr + pe.compact_off);
            std::memcpy(h_out_buf.data() + pe.out_off, src, pe.len);
        }
    }

    return TQEX_CODEC_OK;
}

// Parses outer frames across a batch of chunks and runs ONE batched `tqex_gpu_decompress_batch_v1`
// call into contiguous device inner buffer `d_inner_out`.
struct ChunkOuterMeta {
    uint64_t src_offset;
    uint32_t compressed_bytes;
    uint32_t uncompressed_bytes;
    uint8_t outer_codec;
    uint8_t validity_mode;
};

// Batched 32-byte header gather: eliminates N per-RG synchronous D2H copies during GPU decode!
// If all non-empty chunks are already outer_codec==NONE on host, reads directly with 0 GPU syncs.
bool GatherBatch32BHeaders(const std::vector<ChunkOuterMeta> &chunks,
                           const uint8_t *inner_dev_base,
                           const std::vector<uint64_t> &inner_offsets,
                           const uint8_t *host_src_if_none,
                           hipStream_t stream,
                           TzdbEncodeWorkspaceSlot &ws,
                           std::vector<uint8_t> &h_hdrs_out) {
    const uint32_t n = static_cast<uint32_t>(chunks.size());
    h_hdrs_out.assign(static_cast<size_t>(n) * 32u, 0u);
    if (n == 0u) return true;

    if (host_src_if_none != nullptr) {
        for (uint32_t i = 0u; i < n; ++i) {
            const auto &ch = chunks[i];
            if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
            const uint32_t cn = (ch.uncompressed_bytes < 32u) ? ch.uncompressed_bytes : 32u;
            std::memcpy(h_hdrs_out.data() + static_cast<size_t>(i) * 32u,
                        host_src_if_none + ch.src_offset, cn);
        }
        return true;
    }

    std::vector<CopyRegionDesc> regs;
    regs.reserve(n);
    bool need_zero_stage = false;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) {
            need_zero_stage = true;
            continue;
        }
        const uint32_t cn = (ch.uncompressed_bytes < 32u) ? ch.uncompressed_bytes : 32u;
        if (cn < 32u) need_zero_stage = true;
        regs.push_back(CopyRegionDesc{inner_offsets[i], static_cast<uint64_t>(i) * 32ULL, cn, 0u});
    }
    if (regs.empty()) return true;

    const size_t total_hdr_bytes = static_cast<size_t>(n) * 32u;
    const size_t regs_bytes = regs.size() * sizeof(CopyRegionDesc);
    if (!ws.d_copy_regs.Ensure(regs.size()) || !ws.d_hdr_stage.Ensure(total_hdr_bytes) ||
        !ws.h_pinned.Ensure(std::max<size_t>(regs_bytes, total_hdr_bytes))) {
        return false;
    }
    std::memcpy(ws.h_pinned.ptr, regs.data(), regs_bytes);
    if ((need_zero_stage &&
         hipMemsetAsync(ws.d_hdr_stage.ptr, 0, total_hdr_bytes, stream) != hipSuccess) ||
        hipMemcpyAsync(ws.d_copy_regs.ptr, ws.h_pinned.ptr, regs_bytes, hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    const uint32_t gblocks = std::min<uint32_t>(static_cast<uint32_t>(regs.size()), kMaxGridBlocks);
    ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
        ws.d_copy_regs.ptr, static_cast<uint32_t>(regs.size()), inner_dev_base, ws.d_hdr_stage.ptr);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(ws.h_pinned.ptr, ws.d_hdr_stage.ptr, total_hdr_bytes, hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    std::memcpy(h_hdrs_out.data(), ws.h_pinned.ptr, total_hdr_bytes);
    return true;
}

int32_t DecompressOuterChunksToDevice(const std::vector<ChunkOuterMeta> &chunks,
                                      const uint8_t *src_buf, size_t src_total_bytes,
                                      bool src_is_device, hipStream_t stream,
                                      TzdbEncodeWorkspaceSlot &ws,
                                      ReusableDevBuf<uint8_t> &d_inner_out,
                                      std::vector<uint64_t> &out_inner_offsets,
                                      const uint8_t *host_src_hint = nullptr) {
    const uint32_t n = static_cast<uint32_t>(chunks.size());
    out_inner_offsets.assign(n, 0u);

    uint64_t total_inner = 0u;
    std::vector<uint32_t> comp_indices;
    comp_indices.reserve(n);
    for (uint32_t i = 0u; i < n; ++i) {
        out_inner_offsets[i] = total_inner;
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) {
            continue;
        }
        if (ch.src_offset > src_total_bytes ||
            ch.compressed_bytes > src_total_bytes - ch.src_offset) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (ch.outer_codec == TQEX_CODEC_NONE) {
            if (ch.compressed_bytes != ch.uncompressed_bytes) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
        } else {
            if (ch.compressed_bytes < sizeof(TzdbOuterFrameHeader)) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            comp_indices.push_back(i);
        }
        total_inner += AlignUp64(ch.uncompressed_bytes);
    }

    if (total_inner == 0u) return TQEX_CODEC_OK;
    if (!d_inner_out.Ensure(static_cast<size_t>(total_inner))) {
        return TQEX_CODEC_ERR_DEVICE;
    }

    // Batched outer-frame header & block-table gather when src is device-resident:
    // eliminates 2*N per-chunk synchronous D2H stalls (1 single D2H sync for <= 31 blocks/chunk,
    // plus at most 1 batched overflow gather for rare > 2 MiB chunks).
    constexpr uint32_t kInlineHdrBytes = 512u; // 16B header + up to 31 x 16B TzdbOuterBlockDesc
    std::vector<uint8_t> h_inline_hdrs;
    std::vector<int32_t> chunk_to_comp(n, -1);
    std::vector<TzdbOuterFrameHeader> comp_fhdrs(comp_indices.size());
    std::vector<uint8_t> h_ovf_tables;
    std::vector<uint64_t> comp_ovf_off(comp_indices.size(), UINT64_MAX);

    if (src_is_device && host_src_hint == nullptr && !comp_indices.empty()) {
        const uint32_t num_comp = static_cast<uint32_t>(comp_indices.size());
        std::vector<CopyRegionDesc> regs;
        regs.reserve(num_comp);
        for (uint32_t c = 0u; c < num_comp; ++c) {
            const uint32_t idx = comp_indices[c];
            chunk_to_comp[idx] = static_cast<int32_t>(c);
            const auto &ch = chunks[idx];
            const uint32_t take =
                (ch.compressed_bytes < kInlineHdrBytes) ? ch.compressed_bytes : kInlineHdrBytes;
            regs.push_back(CopyRegionDesc{
                ch.src_offset, static_cast<uint64_t>(c) * static_cast<uint64_t>(kInlineHdrBytes),
                take, 0u});
        }
        const size_t inline_total =
            static_cast<size_t>(num_comp) * static_cast<size_t>(kInlineHdrBytes);
        const size_t regs_bytes = regs.size() * sizeof(CopyRegionDesc);
        if (!ws.d_copy_regs.Ensure(regs.size()) || !ws.d_hdr_stage.Ensure(inline_total) ||
            !ws.h_pinned.Ensure(std::max<size_t>(regs_bytes, inline_total))) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        std::memcpy(ws.h_pinned.ptr, regs.data(), regs_bytes);
        if (hipMemcpyAsync(ws.d_copy_regs.ptr, ws.h_pinned.ptr, regs_bytes, hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        const uint32_t gblocks = std::min<uint32_t>(num_comp, kMaxGridBlocks);
        ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
            ws.d_copy_regs.ptr, num_comp, src_buf, ws.d_hdr_stage.ptr);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(ws.h_pinned.ptr, ws.d_hdr_stage.ptr, inline_total,
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        h_inline_hdrs.resize(inline_total);
        std::memcpy(h_inline_hdrs.data(), ws.h_pinned.ptr, inline_total);

        std::vector<CopyRegionDesc> ovf_regs;
        uint64_t ovf_total = 0ULL;
        for (uint32_t c = 0u; c < num_comp; ++c) {
            const uint32_t idx = comp_indices[c];
            const auto &ch = chunks[idx];
            TzdbOuterFrameHeader fhdr{};
            std::memcpy(&fhdr,
                        h_inline_hdrs.data() +
                            static_cast<size_t>(c) * static_cast<size_t>(kInlineHdrBytes),
                        sizeof(fhdr));
            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                fhdr.uncompressed_bytes != ch.uncompressed_bytes) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            const uint64_t table_bytes =
                static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
            const uint64_t hdr_total = sizeof(TzdbOuterFrameHeader) + table_bytes;
            if (hdr_total > static_cast<uint64_t>(ch.compressed_bytes)) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            comp_fhdrs[c] = fhdr;
            if (hdr_total > static_cast<uint64_t>(kInlineHdrBytes)) {
                comp_ovf_off[c] = ovf_total;
                ovf_regs.push_back(CopyRegionDesc{
                    ch.src_offset + sizeof(TzdbOuterFrameHeader), ovf_total,
                    static_cast<uint32_t>(table_bytes), 0u});
                ovf_total += table_bytes;
            }
        }

        if (!ovf_regs.empty()) {
            const size_t ovf_regs_bytes = ovf_regs.size() * sizeof(CopyRegionDesc);
            const size_t ovf_total_sz = static_cast<size_t>(ovf_total);
            if (!ws.d_copy_regs.Ensure(ovf_regs.size()) || !ws.d_hdr_stage.Ensure(ovf_total_sz) ||
                !ws.h_pinned.Ensure(std::max<size_t>(ovf_regs_bytes, ovf_total_sz))) {
                return TQEX_CODEC_ERR_DEVICE;
            }
            std::memcpy(ws.h_pinned.ptr, ovf_regs.data(), ovf_regs_bytes);
            if (hipMemcpyAsync(ws.d_copy_regs.ptr, ws.h_pinned.ptr, ovf_regs_bytes,
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            const uint32_t ovf_n = static_cast<uint32_t>(ovf_regs.size());
            const uint32_t ovf_grid = std::min<uint32_t>(ovf_n, kMaxGridBlocks);
            ScatterCopyRegionsKernel<<<ovf_grid, kBlockThreads, 0, stream>>>(
                ws.d_copy_regs.ptr, ovf_n, src_buf, ws.d_hdr_stage.ptr);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(ws.h_pinned.ptr, ws.d_hdr_stage.ptr, ovf_total_sz,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            h_ovf_tables.resize(ovf_total_sz);
            std::memcpy(h_ovf_tables.data(), ws.h_pinned.ptr, ovf_total_sz);
        }
    }

    std::vector<TqexGpuCodecPageDesc> pages;
    pages.reserve(n * 4u);

    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) {
            continue;
        }
        if (ch.outer_codec == TQEX_CODEC_NONE) {
            TqexGpuCodecPageDesc pd{};
            pd.src_offset = ch.src_offset;
            pd.dst_offset = out_inner_offsets[i];
            pd.compressed_bytes = ch.compressed_bytes;
            pd.expected_uncompressed_bytes = ch.uncompressed_bytes;
            pd.codec = TQEX_CODEC_NONE;
            pd.flags = 0u;
            pages.push_back(pd);
            continue;
        }

        TzdbOuterFrameHeader fhdr{};
        const uint8_t *blocks_bytes = nullptr;
        if (src_is_device && host_src_hint == nullptr) {
            const uint32_t c = static_cast<uint32_t>(chunk_to_comp[i]);
            fhdr = comp_fhdrs[c];
            if (comp_ovf_off[c] != UINT64_MAX) {
                blocks_bytes = h_ovf_tables.data() + comp_ovf_off[c];
            } else {
                blocks_bytes = h_inline_hdrs.data() +
                               static_cast<size_t>(c) * static_cast<size_t>(kInlineHdrBytes) +
                               sizeof(TzdbOuterFrameHeader);
            }
        } else {
            const uint8_t *hdr_src = src_is_device ? host_src_hint : src_buf;
            std::memcpy(&fhdr, hdr_src + ch.src_offset, sizeof(fhdr));
            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                fhdr.uncompressed_bytes != ch.uncompressed_bytes) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            const uint64_t table_bytes =
                static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
            if (sizeof(TzdbOuterFrameHeader) + table_bytes >
                static_cast<uint64_t>(ch.compressed_bytes)) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            blocks_bytes = hdr_src + ch.src_offset + sizeof(TzdbOuterFrameHeader);
        }

        const uint64_t table_bytes =
            static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        const uint64_t hdr_total = sizeof(TzdbOuterFrameHeader) + table_bytes;
        const uint64_t pay_base = ch.src_offset + hdr_total;
        const uint64_t pay_avail = static_cast<uint64_t>(ch.compressed_bytes) - hdr_total;
        uint64_t dst_cursor = out_inner_offsets[i];
        uint64_t sum_uncomp = 0u;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd{};
            std::memcpy(&bd, blocks_bytes + static_cast<size_t>(b) * sizeof(TzdbOuterBlockDesc),
                        sizeof(bd));
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                static_cast<uint64_t>(bd.uncompressed_bytes) >
                    static_cast<uint64_t>(ch.uncompressed_bytes) - sum_uncomp) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            TqexGpuCodecPageDesc pd{};
            pd.src_offset = pay_base + bd.payload_offset;
            pd.dst_offset = dst_cursor;
            pd.compressed_bytes = bd.compressed_bytes;
            pd.expected_uncompressed_bytes = bd.uncompressed_bytes;
            pd.codec = static_cast<int32_t>(bd.codec);
            pd.flags = 0u;
            pages.push_back(pd);
            dst_cursor += bd.uncompressed_bytes;
            sum_uncomp += bd.uncompressed_bytes;
        }
        if (sum_uncomp != static_cast<uint64_t>(ch.uncompressed_bytes)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
    }

    if (pages.empty()) return TQEX_CODEC_OK;

    const uint32_t dec_flags =
        (src_is_device ? TQEX_CODEC_FLAG_SRC_DEVICE : 0u) | TQEX_CODEC_FLAG_DST_DEVICE;
    return tqex_gpu_decompress_batch_v1(pages.data(), static_cast<uint32_t>(pages.size()), src_buf,
                                        src_total_bytes, d_inner_out.ptr,
                                        static_cast<size_t>(total_inner), dec_flags,
                                        reinterpret_cast<void *>(stream), nullptr, nullptr);
}

// Single-H2D contiguous host staging when all non-empty chunks already have outer_codec == NONE
// on host: bypasses `tqex_gpu_decompress_batch_v1` (zero extra kernels, zero intermediate sync).
int32_t StageAllNoneHostToDevice(const std::vector<ChunkOuterMeta> &chunks, const uint8_t *src_buf,
                                 size_t src_total_bytes, hipStream_t stream,
                                 TzdbEncodeWorkspaceSlot &ws, ReusableDevBuf<uint8_t> &d_inner_out,
                                 std::vector<uint8_t> &h_stage_fallback,
                                 std::vector<uint64_t> &out_inner_offsets) {
    const uint32_t n = static_cast<uint32_t>(chunks.size());
    out_inner_offsets.assign(n, 0ULL);

    uint64_t min_off = UINT64_MAX;
    uint64_t max_end = 0ULL;
    uint64_t sum_bytes = 0ULL;
    uint64_t packed_total = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
        if (ch.compressed_bytes != ch.uncompressed_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        if (ch.src_offset > src_total_bytes ||
            ch.compressed_bytes > src_total_bytes - ch.src_offset) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (ch.src_offset < min_off) min_off = ch.src_offset;
        const uint64_t end = ch.src_offset + static_cast<uint64_t>(ch.compressed_bytes);
        if (end > max_end) max_end = end;
        sum_bytes += static_cast<uint64_t>(ch.compressed_bytes);
        packed_total = tzdb_align_up_u64(packed_total, 8u) + static_cast<uint64_t>(ch.compressed_bytes);
    }

    if (sum_bytes == 0ULL) return TQEX_CODEC_OK;
    if (src_buf == nullptr) return TQEX_CODEC_ERR_INVALID_ARG;

    const uint64_t span = max_end - min_off;
    if (span <= sum_bytes + (64ULL << 10)) {
        const size_t span_sz = static_cast<size_t>(span);
        if (!d_inner_out.Ensure(span_sz)) return TQEX_CODEC_ERR_DEVICE;
        const uint8_t *h_ptr = src_buf + min_off;
        if (span_sz <= kMaxPinnedStageBytes && ws.h_pinned_in.Ensure(span_sz)) {
            std::memcpy(ws.h_pinned_in.ptr, h_ptr, span_sz);
            h_ptr = ws.h_pinned_in.ptr;
        }
        if (hipMemcpyAsync(d_inner_out.ptr, h_ptr, span_sz, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            const auto &ch = chunks[i];
            if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
            out_inner_offsets[i] = ch.src_offset - min_off;
        }
        return TQEX_CODEC_OK;
    }

    const size_t packed_sz = static_cast<size_t>(packed_total);
    if (!d_inner_out.Ensure(packed_sz)) return TQEX_CODEC_ERR_DEVICE;
    uint8_t *dst_stage = nullptr;
    if (packed_sz <= kMaxPinnedStageBytes && ws.h_pinned_in.Ensure(packed_sz)) {
        dst_stage = ws.h_pinned_in.ptr;
    } else {
        h_stage_fallback.resize(packed_sz);
        dst_stage = h_stage_fallback.data();
    }
    uint64_t cursor = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
        cursor = tzdb_align_up_u64(cursor, 8u);
        out_inner_offsets[i] = cursor;
        std::memcpy(dst_stage + cursor, src_buf + ch.src_offset, ch.compressed_bytes);
        cursor += static_cast<uint64_t>(ch.compressed_bytes);
    }
    if (hipMemcpyAsync(d_inner_out.ptr, dst_stage, packed_sz, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    return TQEX_CODEC_OK;
}

// ============================================================================
// GPU Fixed-Width Analysis, Encode & Decode Kernels
// ============================================================================

__device__ __forceinline__ double DevPosInfF64() {
    const uint64_t bits = 0x7FF0000000000000ULL;
    double v = 0.0;
    __builtin_memcpy(&v, &bits, 8u);
    return v;
}

__device__ __forceinline__ double DevNegInfF64() {
    const uint64_t bits = 0xFFF0000000000000ULL;
    double v = 0.0;
    __builtin_memcpy(&v, &bits, 8u);
    return v;
}

// Block-reduced fixed-width RG analyzer: accumulates per-thread in registers, reduces across
// 256 threads in shared memory, and emits at most 1 global atomic per block per field.
__global__ void AnalyzeFixedRgKernel(const uint8_t *data, const uint64_t *valid_bits,
                                     uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                     uint8_t is_floating, uint8_t has_null,
                                     FixedRgStatsDev *stats) {
    constexpr uint32_t kFlHasValid = 1u << 0u;
    constexpr uint32_t kFlHasNan = 1u << 1u;
    constexpr uint32_t kFlDeltaOverflow = 1u << 2u;
    constexpr uint32_t kFlHugeintNotI64 = 1u << 3u;
    constexpr uint32_t kFlHasI64 = 1u << 4u;
    constexpr uint32_t kFlHasF64 = 1u << 5u;
    constexpr uint32_t kFlHasDelta = 1u << 6u;

    __shared__ uint32_t s_null[kBlockThreads];
    __shared__ uint32_t s_runs[kBlockThreads];
    __shared__ uint32_t s_fval[kBlockThreads];
    __shared__ uint32_t s_flags[kBlockThreads];
    __shared__ uint64_t s_bloom[kBlockThreads];
    __shared__ union {
        int64_t i64[kBlockThreads];
        uint64_t u64[kBlockThreads];
        double f64[kBlockThreads];
    } s_min;
    __shared__ union {
        int64_t i64[kBlockThreads];
        uint64_t u64[kBlockThreads];
        double f64[kBlockThreads];
    } s_max;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t grid_stride = static_cast<uint32_t>(gridDim.x) * kBlockThreads;

    uint32_t t_null = 0u;
    uint32_t t_runs = 0u;
    uint32_t t_fval = UINT32_MAX;
    uint32_t t_flags = 0u;
    uint64_t t_bloom = 0ULL;
    int64_t t_min_i64 = INT64_MAX;
    int64_t t_max_i64 = INT64_MIN;
    uint64_t t_min_u64 = UINT64_MAX;
    uint64_t t_max_u64 = 0ULL;
    double t_min_f64 = DevPosInfF64();
    double t_max_f64 = DevNegInfF64();
    int64_t t_min_delta = INT64_MAX;
    int64_t t_max_delta = INT64_MIN;

    for (uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid; idx < row_count;
         idx += grid_stride) {
        const bool valid = !has_null || DevValidBit(valid_bits, idx);
        if (!valid) {
            ++t_null;
        } else {
            t_flags |= kFlHasValid;
            if (idx < t_fval) t_fval = idx;
        }

        // Run count (for RLE): treat NULL as 0 so runs collapse cleanly alongside validity mask.
        if (idx == 0u) {
            ++t_runs;
        } else {
            const bool prev_valid = !has_null || DevValidBit(valid_bits, idx - 1u);
            bool same = false;
            if (!valid && !prev_valid) {
                same = true;
            } else if (valid && prev_valid) {
                same = DevFixedRowEq(data, elem_bytes, idx, idx - 1u);
            }
            if (!same) {
                ++t_runs;
            }
        }

        if (!valid) continue;

        if (elem_bytes == 16u) {
            const uint8_t *p = data + static_cast<uint64_t>(idx) * 16ULL;
            const uint64_t h = DevHashBytes64(p, 16u);
            t_bloom |= DevBloomMask(h);
            uint64_t lo = 0ULL;
            int64_t hi = 0;
            __builtin_memcpy(&lo, p, 8u);
            __builtin_memcpy(&hi, p + 8u, 8u);
            const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
            if (hi != expected_hi) {
                t_flags |= kFlHugeintNotI64;
            } else {
                const int64_t sv = static_cast<int64_t>(lo);
                if (sv < t_min_i64) t_min_i64 = sv;
                if (sv > t_max_i64) t_max_i64 = sv;
                t_flags |= kFlHasI64;
            }
            continue;
        }

        const uint64_t raw_u64 =
            DevLoadFixedRawU64(data, elem_bytes, idx, is_signed && !is_floating);
        t_bloom |= DevBloomMask(DevMix64(raw_u64));

        if (is_floating) {
            double fv = 0.0;
            if (elem_bytes == 4u) {
                float f32 = 0.0f;
                const uint32_t bits = static_cast<uint32_t>(raw_u64);
                __builtin_memcpy(&f32, &bits, 4u);
                fv = static_cast<double>(f32);
            } else {
                __builtin_memcpy(&fv, &raw_u64, 8u);
            }
            if (fv != fv) {
                t_flags |= kFlHasNan;
            } else {
                if (fv < t_min_f64) t_min_f64 = fv;
                if (fv > t_max_f64) t_max_f64 = fv;
                t_flags |= kFlHasF64;
            }
        } else if (is_signed) {
            if (idx == 0u && !has_null) {
                stats->first_val = raw_u64;
            }
            const int64_t sv = static_cast<int64_t>(raw_u64);
            if (sv < t_min_i64) t_min_i64 = sv;
            if (sv > t_max_i64) t_max_i64 = sv;
            t_flags |= kFlHasI64;
            if (!has_null && idx > 0u) {
                const int64_t prev_sv =
                    static_cast<int64_t>(DevLoadFixedRawU64(data, elem_bytes, idx - 1u, 1u));
                const uint64_t diff_u =
                    static_cast<uint64_t>(sv) - static_cast<uint64_t>(prev_sv);
                const int64_t diff_s = static_cast<int64_t>(diff_u);
                if (((sv ^ prev_sv) < 0) && ((sv ^ diff_s) < 0)) {
                    t_flags |= kFlDeltaOverflow;
                } else {
                    if (diff_s < t_min_delta) t_min_delta = diff_s;
                    if (diff_s > t_max_delta) t_max_delta = diff_s;
                    t_flags |= kFlHasDelta;
                }
            }
        } else {
            if (idx == 0u && !has_null) {
                stats->first_val = raw_u64;
            }
            if (raw_u64 < t_min_u64) t_min_u64 = raw_u64;
            if (raw_u64 > t_max_u64) t_max_u64 = raw_u64;
            if (!has_null && idx > 0u) {
                const uint64_t prev_u = DevLoadFixedRawU64(data, elem_bytes, idx - 1u, 0u);
                const uint64_t diff_u = raw_u64 - prev_u;
                const int64_t diff_s = static_cast<int64_t>(diff_u);
                if ((raw_u64 >= prev_u && diff_s < 0) || (raw_u64 < prev_u && diff_s >= 0)) {
                    t_flags |= kFlDeltaOverflow;
                } else {
                    if (diff_s < t_min_delta) t_min_delta = diff_s;
                    if (diff_s > t_max_delta) t_max_delta = diff_s;
                    t_flags |= kFlHasDelta;
                }
            }
        }
    }

    s_null[tid] = t_null;
    s_runs[tid] = t_runs;
    s_fval[tid] = t_fval;
    s_flags[tid] = t_flags;
    s_bloom[tid] = t_bloom;
    if (is_floating) {
        s_min.f64[tid] = t_min_f64;
        s_max.f64[tid] = t_max_f64;
    } else if (is_signed || elem_bytes == 16u) {
        s_min.i64[tid] = t_min_i64;
        s_max.i64[tid] = t_max_i64;
    } else {
        s_min.u64[tid] = t_min_u64;
        s_max.u64[tid] = t_max_u64;
    }
    __syncthreads();

    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint32_t o = tid + stride;
            s_null[tid] += s_null[o];
            s_runs[tid] += s_runs[o];
            if (s_fval[o] < s_fval[tid]) s_fval[tid] = s_fval[o];
            s_flags[tid] |= s_flags[o];
            s_bloom[tid] |= s_bloom[o];
            if (is_floating) {
                if (s_min.f64[o] < s_min.f64[tid]) s_min.f64[tid] = s_min.f64[o];
                if (s_max.f64[o] > s_max.f64[tid]) s_max.f64[tid] = s_max.f64[o];
            } else if (is_signed || elem_bytes == 16u) {
                if (s_min.i64[o] < s_min.i64[tid]) s_min.i64[tid] = s_min.i64[o];
                if (s_max.i64[o] > s_max.i64[tid]) s_max.i64[tid] = s_max.i64[o];
            } else {
                if (s_min.u64[o] < s_min.u64[tid]) s_min.u64[tid] = s_min.u64[o];
                if (s_max.u64[o] > s_max.u64[tid]) s_max.u64[tid] = s_max.u64[o];
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const uint32_t fl = s_flags[0];
        if (s_null[0] != 0u) (void)atomicAdd(&stats->null_count, s_null[0]);
        if (s_runs[0] != 0u) (void)atomicAdd(&stats->num_runs, s_runs[0]);
        if (s_bloom[0] != 0ULL) {
            (void)atomicOr(reinterpret_cast<unsigned long long *>(&stats->bloom64),
                           static_cast<unsigned long long>(s_bloom[0]));
        }
        if ((fl & kFlHasValid) != 0u) {
            (void)atomicExch(&stats->has_valid, 1u);
            (void)atomicMin(&stats->first_valid_row, s_fval[0]);
        }
        if ((fl & kFlHasNan) != 0u) (void)atomicExch(&stats->has_nan, 1u);
        if ((fl & kFlDeltaOverflow) != 0u) (void)atomicExch(&stats->delta_overflow, 1u);
        if ((fl & kFlHugeintNotI64) != 0u) (void)atomicExch(&stats->hugeint_fits_i64, 0u);

        if (is_floating) {
            if ((fl & kFlHasF64) != 0u) {
                DevAtomicMinF64(&stats->min_f64, s_min.f64[0]);
                DevAtomicMaxF64(&stats->max_f64, s_max.f64[0]);
            }
        } else if (is_signed || elem_bytes == 16u) {
            if ((fl & kFlHasI64) != 0u) {
                DevAtomicMinI64(&stats->min_i64, s_min.i64[0]);
                DevAtomicMaxI64(&stats->max_i64, s_max.i64[0]);
            }
        } else {
            if ((fl & kFlHasValid) != 0u) {
                DevAtomicMinU64(&stats->min_u64, s_min.u64[0]);
                DevAtomicMaxU64(&stats->max_u64, s_max.u64[0]);
            }
        }
    }

    if (!is_floating && elem_bytes <= 8u && !has_null) {
        __syncthreads();
        s_min.i64[tid] = t_min_delta;
        s_max.i64[tid] = t_max_delta;
        __syncthreads();
        for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                const uint32_t o = tid + stride;
                if (s_min.i64[o] < s_min.i64[tid]) s_min.i64[tid] = s_min.i64[o];
                if (s_max.i64[o] > s_max.i64[tid]) s_max.i64[tid] = s_max.i64[o];
            }
            __syncthreads();
        }
        if (tid == 0u && (s_flags[0] & kFlHasDelta) != 0u) {
            DevAtomicMinI64(&stats->min_delta, s_min.i64[0]);
            DevAtomicMaxI64(&stats->max_delta, s_max.i64[0]);
        }
    }
}

__global__ void InitFixedDictKeysKernel(uint64_t *d_keys, size_t total_slots) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * kBlockThreads + static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * kBlockThreads;
    for (size_t i = idx; i < total_slots; i += stride) {
        d_keys[i] = kFixedDictEmptyKey;
    }
}

// Wait-free L2-coherent 64-bit hash-table dictionary probe (up to kFixedDictMaxUnique = 32768).
// Populates `d_ht_keys`, `d_ht_codes`, and `d_dict_vals` directly in one pass.
__global__ void ProbeFixedDictKernel(const uint8_t *data, const uint64_t *valid_bits,
                                     uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                     uint8_t is_floating, uint8_t has_null,
                                     FixedDictMetaDev *d_meta, uint64_t *d_ht_keys,
                                     uint32_t *d_ht_codes, uint64_t *d_dict_vals) {
    __shared__ uint32_t s_overflow;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid == 0u) {
        s_overflow = atomicAdd(&d_meta->dict_overflow, 0u);
    }
    __syncthreads();
    if (s_overflow != 0u) return;

    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;
    if (idx >= row_count) return;
    if (has_null && !DevValidBit(valid_bits, idx)) return;

    const uint64_t raw_u64 = DevLoadFixedRawU64(data, elem_bytes, idx, is_signed && !is_floating);
    if (raw_u64 == kFixedDictEmptyKey) {
        if (atomicCAS(&d_meta->has_sentinel, 0u, 1u) == 0u) {
            const uint32_t uid = atomicAdd(&d_meta->dict_unique, 1u);
            if (uid < kFixedDictMaxUnique) {
                d_dict_vals[uid] = raw_u64;
                d_meta->sentinel_code = uid;
            } else {
                (void)atomicExch(&d_meta->dict_overflow, 1u);
            }
        }
        return;
    }

    uint32_t slot = static_cast<uint32_t>(DevMix64(raw_u64)) & (kFixedDictHashCap - 1u);
    for (uint32_t probe = 0u; probe < kFixedDictHashCap; ++probe) {
        const unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long *>(&d_ht_keys[slot]),
            static_cast<unsigned long long>(kFixedDictEmptyKey),
            static_cast<unsigned long long>(raw_u64));
        if (prev == static_cast<unsigned long long>(raw_u64)) {
            return;
        }
        if (prev == static_cast<unsigned long long>(kFixedDictEmptyKey)) {
            const uint32_t uid = atomicAdd(&d_meta->dict_unique, 1u);
            if (uid < kFixedDictMaxUnique) {
                d_dict_vals[uid] = raw_u64;
                d_ht_codes[slot] = uid;
            } else {
                (void)atomicExch(&d_meta->dict_overflow, 1u);
            }
            return;
        }
        if ((probe & 15u) == 15u && atomicAdd(&d_meta->dict_overflow, 0u) != 0u) {
            return;
        }
        slot = (slot + 1u) & (kFixedDictHashCap - 1u);
    }
    (void)atomicExch(&d_meta->dict_overflow, 1u);
}

__global__ void CheckFixedConstantKernel(const uint8_t *data, const uint64_t *valid_bits,
                                         uint32_t row_count, uint32_t elem_bytes, uint8_t has_null,
                                         FixedRgStatsDev *stats) {
    const uint32_t ref = stats->first_valid_row;
    if (ref >= row_count) return;
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx == 0u) {
        const uint8_t *p = data + static_cast<uint64_t>(ref) * elem_bytes;
        uint64_t lo = 0ULL, hi = 0ULL;
        if (elem_bytes == 16u) {
            __builtin_memcpy(&lo, p, 8u);
            __builtin_memcpy(&hi, p + 8u, 8u);
        } else {
            __builtin_memcpy(&lo, p, elem_bytes);
        }
        stats->const_lo = lo;
        stats->const_hi = hi;
    }
    if (idx >= row_count) return;
    const bool valid = !has_null || DevValidBit(valid_bits, idx);
    if (!valid) return;
    if (!DevFixedRowEq(data, elem_bytes, idx, ref)) {
        (void)atomicExch(&stats->not_constant, 1u);
    }
}

// Mark run starts for RLE encoding.
__global__ void MarkFixedRunStartsKernel(const uint8_t *data, const uint64_t *valid_bits,
                                         uint32_t row_count, uint32_t elem_bytes, uint8_t has_null,
                                         uint32_t *d_is_start) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx >= row_count) return;
    if (idx == 0u) {
        d_is_start[0] = 1u;
        return;
    }
    const bool v = !has_null || DevValidBit(valid_bits, idx);
    const bool pv = !has_null || DevValidBit(valid_bits, idx - 1u);
    bool same = false;
    if (!v && !pv) same = true;
    else if (v && pv) same = DevFixedRowEq(data, elem_bytes, idx, idx - 1u);
    d_is_start[idx] = same ? 0u : 1u;
}

__global__ void ScatterFixedRunStartsKernel(const uint32_t *d_is_start, const uint32_t *d_run_id,
                                            uint32_t row_count, uint32_t *d_run_start_pos) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx < row_count && d_is_start[idx] != 0u) {
        d_run_start_pos[d_run_id[idx] - 1u] = idx;
    }
}

__global__ void EmitFixedRleKernel(const uint8_t *data, const uint64_t *valid_bits,
                                   const uint32_t *d_run_start_pos, uint32_t num_runs,
                                   uint32_t row_count, uint32_t elem_bytes, uint8_t has_null,
                                   uint8_t *out_vals, uint32_t *out_lens) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (r >= num_runs) return;
    const uint32_t start = d_run_start_pos[r];
    const uint32_t end = (r + 1u < num_runs) ? d_run_start_pos[r + 1u] : row_count;
    out_lens[r] = end - start;
    uint8_t *dst = out_vals + static_cast<uint64_t>(r) * elem_bytes;
    const bool valid = !has_null || DevValidBit(valid_bits, start);
    if (!valid) {
        for (uint32_t b = 0u; b < elem_bytes; ++b) dst[b] = 0u;
    } else {
        const uint8_t *src = data + static_cast<uint64_t>(start) * elem_bytes;
        for (uint32_t b = 0u; b < elem_bytes; ++b) dst[b] = src[b];
    }
}

// Lock-free 1-thread-per-word GPU bitpacker (uint32 words for bit_width in 1..32).
__global__ void BitpackForU32Kernel(const uint8_t *data, const uint64_t *valid_bits,
                                    uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                    uint8_t has_null, uint64_t base_val, uint32_t bit_width,
                                    uint32_t num_words, uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    const uint32_t mask = (bit_width == 32u) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    uint32_t word = 0u;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        uint32_t code = 0u;
        if (!has_null || DevValidBit(valid_bits, r)) {
            const uint64_t v = DevLoadFixedRawU64(data, elem_bytes, r, is_signed);
            code = static_cast<uint32_t>((v - base_val) & mask);
        }
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

// Lock-free 1-thread-per-word GPU bitpacker (uint64 words for bit_width in 33..64).
__global__ void BitpackForU64Kernel(const uint8_t *data, const uint64_t *valid_bits,
                                    uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                    uint8_t has_null, uint64_t base_val, uint32_t bit_width,
                                    uint32_t num_words, uint64_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 64ULL;
    const uint64_t bit_hi = bit_lo + 63ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    const uint64_t mask = (bit_width == 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    uint64_t word = 0ULL;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        uint64_t code = 0ULL;
        if (!has_null || DevValidBit(valid_bits, r)) {
            const uint64_t v = DevLoadFixedRawU64(data, elem_bytes, r, is_signed);
            code = (v - base_val) & mask;
        }
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

__global__ void BitpackDeltaForU32Kernel(const uint8_t *data, uint32_t num_deltas,
                                         uint32_t elem_bytes, uint8_t is_signed,
                                         uint64_t min_delta_u64, uint32_t bit_width,
                                         uint32_t num_words, uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t d_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t d_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (d_end >= num_deltas) d_end = num_deltas - 1u;

    const uint32_t mask = (bit_width == 32u) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    uint32_t word = 0u;
    for (uint32_t d = d_start; d <= d_end; ++d) {
        const uint64_t cur = DevLoadFixedRawU64(data, elem_bytes, d + 1u, is_signed);
        const uint64_t prev = DevLoadFixedRawU64(data, elem_bytes, d, is_signed);
        const uint32_t code = static_cast<uint32_t>(((cur - prev) - min_delta_u64) & mask);
        const int64_t shift = static_cast<int64_t>(d) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

__global__ void BitpackDeltaForU64Kernel(const uint8_t *data, uint32_t num_deltas,
                                         uint32_t elem_bytes, uint8_t is_signed,
                                         uint64_t min_delta_u64, uint32_t bit_width,
                                         uint32_t num_words, uint64_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 64ULL;
    const uint64_t bit_hi = bit_lo + 63ULL;
    const uint32_t d_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t d_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (d_end >= num_deltas) d_end = num_deltas - 1u;

    const uint64_t mask = (bit_width == 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    uint64_t word = 0ULL;
    for (uint32_t d = d_start; d <= d_end; ++d) {
        const uint64_t cur = DevLoadFixedRawU64(data, elem_bytes, d + 1u, is_signed);
        const uint64_t prev = DevLoadFixedRawU64(data, elem_bytes, d, is_signed);
        const uint64_t code = ((cur - prev) - min_delta_u64) & mask;
        const int64_t shift = static_cast<int64_t>(d) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

__global__ void BuildFixedDictLookupKernel(const uint64_t *dict_vals, uint32_t num_dict,
                                           uint64_t *ht_keys, uint32_t *ht_codes) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (i >= num_dict) return;
    const uint64_t v = dict_vals[i];
    if (v == kFixedDictEmptyKey) return;
    uint32_t slot = static_cast<uint32_t>(DevMix64(v)) & (kFixedDictHashCap - 1u);
    for (uint32_t p = 0u; p < kFixedDictHashCap; ++p) {
        const unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long *>(&ht_keys[slot]),
            static_cast<unsigned long long>(kFixedDictEmptyKey),
            static_cast<unsigned long long>(v));
        if (prev == static_cast<unsigned long long>(kFixedDictEmptyKey)) {
            ht_codes[slot] = i;
            return;
        }
        slot = (slot + 1u) & (kFixedDictHashCap - 1u);
    }
}

__global__ void EmitFixedDictValsKernel(const uint64_t *dict_vals, uint32_t num_dict,
                                        uint32_t elem_bytes, uint8_t *out_dict) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (i < num_dict) {
        DevStoreFixedRawU64(out_dict, elem_bytes, i, dict_vals[i]);
    }
}

__global__ void BitpackFixedDictCodesKernel(const uint8_t *data, const uint64_t *valid_bits,
                                            uint32_t row_count, uint32_t elem_bytes,
                                            uint8_t is_signed, uint8_t is_floating,
                                            uint8_t has_null, const uint64_t *ht_keys,
                                            const uint32_t *ht_codes, uint32_t sentinel_code,
                                            uint32_t bit_width, uint32_t num_words,
                                            uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    uint32_t word = 0u;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        uint32_t code = 0u;
        if (!has_null || DevValidBit(valid_bits, r)) {
            const uint64_t v = DevLoadFixedRawU64(data, elem_bytes, r, is_signed && !is_floating);
            if (v == kFixedDictEmptyKey) {
                code = sentinel_code;
            } else {
                uint32_t slot = static_cast<uint32_t>(DevMix64(v)) & (kFixedDictHashCap - 1u);
                for (uint32_t p = 0u; p < kFixedDictHashCap; ++p) {
                    if (ht_keys[slot] == v) {
                        code = ht_codes[slot];
                        break;
                    }
                    slot = (slot + 1u) & (kFixedDictHashCap - 1u);
                }
            }
        }
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

// ============================================================================
// Batched Multi-RG GPU Fixed-Width Inner Decode Kernels (Wave32/Wave64 Safe)
// ============================================================================

__device__ __forceinline__ void DevFindFixedJobTile(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                    uint32_t tile_id, uint32_t &out_job_idx,
                                                    uint32_t &out_local_tile) {
    uint32_t lo = 0u;
    uint32_t hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].tile_end <= tile_id) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].tile_end;
    out_local_tile = tile_id - prev;
}

__global__ void BatchWriteValidityBitsKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                             uint32_t total_tiles, const uint8_t *inner_base,
                                             uint64_t *dst_valid_bits) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (!dst_valid_bits) return;

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
        }
        __syncthreads();

        const FixedBatchJob job = jobs[s_job_idx];
        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        if (r_begin >= job.row_count) continue;
        const uint32_t r_end =
            (r_begin + kDecodeTileRows < job.row_count) ? (r_begin + kDecodeTileRows) : job.row_count;
        const uint8_t vmode = static_cast<uint8_t>(job.aux0);
        const uint8_t *src_vbytes =
            (vmode == TZDB_VAL_BITMASK && job.vbytes > 0u)
                ? (inner_base + job.in_off + (job.in_len - job.vbytes))
                : nullptr;

        if ((job.dst_row_offset & 63ULL) == 0ULL) {
            const uint32_t w_begin = r_begin >> 6u;
            const uint32_t w_full_end = r_end >> 6u;
            const uint32_t n_words = w_full_end - w_begin;
            if (tid < n_words) {
                const uint32_t w = w_begin + tid;
                const uint64_t dst_w = (job.dst_row_offset >> 6u) + static_cast<uint64_t>(w);
                if (vmode == TZDB_VAL_ALL_VALID) {
                    dst_valid_bits[dst_w] = 0xFFFFFFFFFFFFFFFFULL;
                } else if (vmode == TZDB_VAL_ALL_NULL) {
                    dst_valid_bits[dst_w] = 0ULL;
                } else if (src_vbytes != nullptr) {
                    dst_valid_bits[dst_w] = DevReadU64Le(src_vbytes + (static_cast<size_t>(w) << 3u));
                }
            }
            const uint32_t tail_start = w_full_end << 6u;
            if (tail_start + tid < r_end) {
                const uint32_t r = tail_start + tid;
                const uint64_t gr = job.dst_row_offset + static_cast<uint64_t>(r);
                auto *u32_dst = reinterpret_cast<unsigned int *>(dst_valid_bits);
                const uint32_t w32 = static_cast<uint32_t>(gr >> 5u);
                const unsigned int mask = 1u << static_cast<uint32_t>(gr & 31ULL);
                bool is_valid = true;
                if (vmode == TZDB_VAL_ALL_NULL) {
                    is_valid = false;
                } else if (vmode == TZDB_VAL_BITMASK && src_vbytes != nullptr) {
                    is_valid = DevValidBitBytes(src_vbytes, r);
                }
                if (is_valid) {
                    (void)atomicOr(u32_dst + w32, mask);
                } else {
                    (void)atomicAnd(u32_dst + w32, ~mask);
                }
            }
        } else {
            auto *u32_dst = reinterpret_cast<unsigned int *>(dst_valid_bits);
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                const uint64_t gr = job.dst_row_offset + static_cast<uint64_t>(r);
                const uint32_t w32 = static_cast<uint32_t>(gr >> 5u);
                const unsigned int mask = 1u << static_cast<uint32_t>(gr & 31ULL);
                bool is_valid = true;
                if (vmode == TZDB_VAL_ALL_NULL) {
                    is_valid = false;
                } else if (vmode == TZDB_VAL_BITMASK && src_vbytes != nullptr) {
                    is_valid = DevValidBitBytes(src_vbytes, r);
                }
                if (is_valid) {
                    (void)atomicOr(u32_dst + w32, mask);
                } else {
                    (void)atomicAnd(u32_dst + w32, ~mask);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedConstKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                            uint32_t total_tiles, const uint8_t *inner_base,
                                            uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint64_t s_val_lo;
    __shared__ uint64_t s_val_hi;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.aux0 == TZDB_VAL_ALL_NULL) {
                s_val_lo = 0ULL;
                s_val_hi = 0ULL;
            } else {
                const uint32_t need = (job.elem_bytes == 16u) ? 16u : 8u;
                if (job.in_len < need + job.vbytes) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    const uint8_t *d_in = inner_base + job.in_off;
                    s_val_lo = DevReadU64Le(d_in);
                    s_val_hi = (job.elem_bytes == 16u) ? DevReadU64Le(d_in + 8u) : 0ULL;
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint64_t vlo = s_val_lo;
            const uint64_t vhi = s_val_hi;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                uint8_t *p = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                if (eb == 16u) {
                    __builtin_memcpy(p, &vlo, 8u);
                    __builtin_memcpy(p + 8u, &vhi, 8u);
                } else {
                    __builtin_memcpy(p, &vlo, eb);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedRawKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                          uint32_t total_tiles, const uint8_t *inner_base,
                                          uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerRawFixedHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerRawFixedHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) +
                                      static_cast<uint64_t>(job.row_count) * job.elem_bytes;
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    need + static_cast<uint64_t>(job.vbytes) > static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint32_t eb = job.elem_bytes;
            const uint8_t *src =
                inner_base + job.in_off + sizeof(TzdbInnerRawFixedHeader) +
                static_cast<uint64_t>(r_begin) * eb;
            uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r_begin)) * eb;
            const uint32_t copy_bytes = (r_end - r_begin) * eb;
            if (copy_bytes >= 16u &&
                ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3u) ==
                    0u) {
                const uint32_t words = copy_bytes >> 2u;
                const uint32_t *s32 = reinterpret_cast<const uint32_t *>(src);
                uint32_t *d32 = reinterpret_cast<uint32_t *>(dst);
                for (uint32_t w = tid; w < words; w += kBlockThreads) {
                    d32[w] = s32[w];
                }
                const uint32_t tail = words << 2u;
                for (uint32_t b = tail + tid; b < copy_bytes; b += kBlockThreads) {
                    dst[b] = src[b];
                }
            } else {
                for (uint32_t b = tid; b < copy_bytes; b += kBlockThreads) {
                    dst[b] = src[b];
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchFixedRlePrefixSumKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                             const uint8_t *inner_base, uint32_t *d_rle_ends,
                                             uint32_t *d_err) {
    __shared__ uint32_t s_tile[kDecodeTileRows];
    __shared__ uint32_t s_scan[2][kBlockThreads];
    __shared__ uint32_t s_num_runs;
    __shared__ uint32_t s_lens_off;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const FixedBatchJob job = jobs[j];
        if (tid == 0u) {
            s_bad = 0u;
            s_num_runs = 0u;
            s_lens_off = 0u;
            if (job.in_len < sizeof(TzdbInnerRleHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerRleHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t vals_raw =
                    static_cast<uint64_t>(hdr.num_runs) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t vals_padded = (vals_raw + 3ULL) & ~3ULL;
                const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vals_padded +
                                      static_cast<uint64_t>(hdr.num_runs) * 4ULL;
                if (hdr.num_runs == 0u || hdr.num_runs > job.aux1 ||
                    hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    need + static_cast<uint64_t>(job.vbytes) > static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_num_runs = hdr.num_runs;
                    s_lens_off = static_cast<uint32_t>(sizeof(hdr) + vals_padded);
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const uint32_t num_runs = s_num_runs;
        const uint8_t *lens_bytes = inner_base + job.in_off + s_lens_off;
        uint32_t *out_ends = d_rle_ends + job.aux0;
        uint32_t carry = 0u;

        for (uint32_t base = 0u; base < num_runs; base += kDecodeTileRows) {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t idx = base + local;
                s_tile[local] =
                    (idx < num_runs) ? DevReadU32Le(lens_bytes + static_cast<size_t>(idx) * 4u) : 0u;
            }
            __syncthreads();

            const uint32_t b4 = tid * 4u;
            const uint32_t v0 = s_tile[b4 + 0u];
            const uint32_t v1 = v0 + s_tile[b4 + 1u];
            const uint32_t v2 = v1 + s_tile[b4 + 2u];
            const uint32_t v3 = v2 + s_tile[b4 + 3u];

            uint32_t tile_total = 0u;
            const uint32_t t_inc = DevBlockInclusiveScan256<uint32_t>(v3, tid, s_scan, &tile_total);
            const uint32_t t_exc = carry + (t_inc - v3);

            s_tile[b4 + 0u] = t_exc + v0;
            s_tile[b4 + 1u] = t_exc + v1;
            s_tile[b4 + 2u] = t_exc + v2;
            s_tile[b4 + 3u] = t_exc + v3;
            __syncthreads();

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t idx = base + local;
                if (idx < num_runs) {
                    out_ends[idx] = s_tile[local];
                }
            }
            __syncthreads();
            carry += tile_total;
        }
    }
}

__global__ void BatchDecodeFixedRleKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                          uint32_t total_tiles, const uint8_t *inner_base,
                                          const uint32_t *d_rle_ends, uint8_t *dst_vals) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_num_runs;
    __shared__ uint32_t s_run_lo;
    __shared__ uint32_t s_run_hi;
    __shared__ uint32_t s_ends[kBlockThreads];
    __shared__ uint8_t s_const_val[16];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_num_runs = 0u;
            if (job.in_len >= sizeof(TzdbInnerRleHeader) + job.vbytes) {
                TzdbInnerRleHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t vals_raw =
                    static_cast<uint64_t>(hdr.num_runs) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t vals_padded = (vals_raw + 3ULL) & ~3ULL;
                const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vals_padded +
                                      static_cast<uint64_t>(hdr.num_runs) * 4ULL;
                if (hdr.num_runs > 0u && hdr.num_runs <= job.aux1 &&
                    hdr.num_rows == job.row_count && hdr.elem_bytes == job.elem_bytes &&
                    need + static_cast<uint64_t>(job.vbytes) <= static_cast<uint64_t>(job.in_len)) {
                    s_num_runs = hdr.num_runs;
                }
            }
        }
        __syncthreads();
        const uint32_t num_runs = s_num_runs;
        if (num_runs == 0u) continue;

        const FixedBatchJob job = jobs[s_job_idx];
        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint32_t *run_ends = d_rle_ends + job.aux0;
        const uint8_t *run_vals = inner_base + job.in_off + sizeof(TzdbInnerRleHeader);
        const uint32_t eb = job.elem_bytes;

        if (tid == 0u) {
            uint32_t lo = 0u, hi = num_runs;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (run_ends[mid] <= r_begin) lo = mid + 1u;
                else hi = mid;
            }
            s_run_lo = (lo < num_runs) ? lo : (num_runs - 1u);
        }
        if (tid == 1u) {
            const uint32_t r_last = r_end - 1u;
            uint32_t lo = 0u, hi = num_runs;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (run_ends[mid] <= r_last) lo = mid + 1u;
                else hi = mid;
            }
            s_run_hi = (lo < num_runs) ? lo : (num_runs - 1u);
        }
        __syncthreads();

        const uint32_t run_lo = s_run_lo;
        const uint32_t run_hi = (s_run_hi >= run_lo) ? s_run_hi : run_lo;

        if (run_lo == run_hi) {
            if (tid < eb) {
                s_const_val[tid] = run_vals[static_cast<uint64_t>(run_lo) * eb + tid];
            }
            __syncthreads();
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                DevCopyElem(dst, s_const_val, eb);
            }
        } else {
            const uint32_t span = run_hi - run_lo + 1u;
            if (span <= kBlockThreads) {
                if (tid < span) {
                    s_ends[tid] = run_ends[run_lo + tid];
                }
                __syncthreads();
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint32_t lo = 0u, hi = span;
                    while (lo < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (s_ends[mid] <= r) lo = mid + 1u;
                        else hi = mid;
                    }
                    const uint32_t run_idx = run_lo + ((lo < span) ? lo : (span - 1u));
                    const uint8_t *src = run_vals + static_cast<uint64_t>(run_idx) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            } else {
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint32_t lo = run_lo, hi = run_hi + 1u;
                    while (lo < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (run_ends[mid] <= r) lo = mid + 1u;
                        else hi = mid;
                    }
                    const uint32_t run_idx = (lo <= run_hi) ? lo : run_hi;
                    const uint8_t *src = run_vals + static_cast<uint64_t>(run_idx) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedForBpKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                            uint32_t total_tiles, const uint8_t *inner_base,
                                            uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint64_t s_base_val;
    __shared__ uint32_t s_bit_width;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerForBpHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerForBpHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint32_t pbytes = DevBitpackBytesU64(job.row_count, hdr.bit_width);
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    hdr.bit_width > 64u ||
                    static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(pbytes) +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    uint64_t bv = 0ULL;
                    __builtin_memcpy(&bv, &hdr.base_val, 8u);
                    s_base_val = bv;
                    s_bit_width = hdr.bit_width;
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint8_t *packed = inner_base + job.in_off + sizeof(TzdbInnerForBpHeader);
            const uint64_t base_val = s_base_val;
            const uint32_t bw = s_bit_width;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                const uint64_t val = base_val + DevUnpackU64(packed, r, bw);
                uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                __builtin_memcpy(dst, &val, eb);
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedDeltaForBpKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                 const uint8_t *inner_base, uint8_t *dst_vals,
                                                 uint32_t *d_err) {
    __shared__ uint64_t s_tile[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ uint64_t s_first_val;
    __shared__ uint64_t s_min_delta;
    __shared__ uint32_t s_bit_width;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const FixedBatchJob job = jobs[j];
        if (tid == 0u) {
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerDeltaForBpHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerDeltaForBpHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint32_t ndeltas = (job.row_count > 1u) ? (job.row_count - 1u) : 0u;
                const uint32_t pbytes = DevBitpackBytesU64(ndeltas, hdr.bit_width);
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    hdr.bit_width > 64u ||
                    static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(pbytes) +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    uint64_t fv = 0ULL, md = 0ULL;
                    __builtin_memcpy(&fv, &hdr.first_val, 8u);
                    __builtin_memcpy(&md, &hdr.min_delta, 8u);
                    s_first_val = fv;
                    s_min_delta = md;
                    s_bit_width = hdr.bit_width;
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const uint8_t *packed = inner_base + job.in_off + sizeof(TzdbInnerDeltaForBpHeader);
        const uint64_t first_val = s_first_val;
        const uint64_t min_delta = s_min_delta;
        const uint32_t bw = s_bit_width;
        const uint32_t eb = job.elem_bytes;
        uint64_t carry = 0ULL;

        for (uint32_t base = 0u; base < job.row_count; base += kDecodeTileRows) {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t r = base + local;
                uint64_t d = 0ULL;
                if (r > 0u && r < job.row_count) {
                    d = DevUnpackU64(packed, r - 1u, bw);
                }
                s_tile[local] = d;
            }
            __syncthreads();

            const uint32_t b4 = tid * 4u;
            const uint64_t v0 = s_tile[b4 + 0u];
            const uint64_t v1 = v0 + s_tile[b4 + 1u];
            const uint64_t v2 = v1 + s_tile[b4 + 2u];
            const uint64_t v3 = v2 + s_tile[b4 + 3u];

            uint64_t tile_total = 0ULL;
            const uint64_t t_inc = DevBlockInclusiveScan256<uint64_t>(v3, tid, s_scan, &tile_total);
            const uint64_t t_exc = carry + (t_inc - v3);

            s_tile[b4 + 0u] = t_exc + v0;
            s_tile[b4 + 1u] = t_exc + v1;
            s_tile[b4 + 2u] = t_exc + v2;
            s_tile[b4 + 3u] = t_exc + v3;
            __syncthreads();

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t r = base + local;
                if (r < job.row_count) {
                    const uint64_t val =
                        first_val + static_cast<uint64_t>(r) * min_delta + s_tile[local];
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    __builtin_memcpy(dst, &val, eb);
                }
            }
            __syncthreads();
            carry += tile_total;
        }
    }
}

__global__ void BatchDecodeFixedDictBpKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                             uint32_t total_tiles, const uint8_t *inner_base,
                                             uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_num_dict;
    __shared__ uint32_t s_bit_width;
    __shared__ uint32_t s_dict_padded;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerDictBpHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerDictBpHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t dict_raw =
                    static_cast<uint64_t>(hdr.num_dict) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t dict_padded = (dict_raw + 3ULL) & ~3ULL;
                const uint32_t pbytes = DevBitpackBytesU32(job.row_count, hdr.bit_width);
                if (hdr.num_dict == 0u || hdr.num_rows != job.row_count ||
                    hdr.elem_bytes != job.elem_bytes || hdr.bit_width > 32u ||
                    static_cast<uint64_t>(sizeof(hdr)) + dict_padded +
                            static_cast<uint64_t>(pbytes) + static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_num_dict = hdr.num_dict;
                    s_bit_width = hdr.bit_width;
                    s_dict_padded = static_cast<uint32_t>(dict_padded);
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint8_t *dict_vals = inner_base + job.in_off + sizeof(TzdbInnerDictBpHeader);
            const uint8_t *packed_codes = dict_vals + s_dict_padded;
            const uint32_t num_dict = s_num_dict;
            const uint32_t bw = s_bit_width;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                const uint32_t code = DevUnpackU32(packed_codes, r, bw);
                if (code >= num_dict) {
                    (void)atomicExch(d_err, 1u);
                } else {
                    const uint8_t *src = dict_vals + static_cast<uint64_t>(code) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedByteSplitKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_tiles, const uint8_t *inner_base,
                                                uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint64_t s_tile[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint64_t s_base_val;
    __shared__ uint64_t s_scale_factor;
    __shared__ uint32_t s_active_bytes;
    __shared__ uint32_t s_is_zigzag;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            s_is_zigzag = 0u;
            if (job.in_len < sizeof(TzdbInnerByteSplitHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerByteSplitHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t planes_bytes = static_cast<uint64_t>(hdr.active_bytes) *
                                              static_cast<uint64_t>(job.row_count);
                const bool is_zz = ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u);
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    hdr.active_bytes == 0u || hdr.active_bytes > job.elem_bytes ||
                    (is_zz && job.elem_bytes > 8u) ||
                    static_cast<uint64_t>(sizeof(hdr)) + planes_bytes +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_base_val = hdr.base_val;
                    s_scale_factor =
                        ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL)
                            ? hdr.scale_factor
                            : 1ULL;
                    s_active_bytes = hdr.active_bytes;
                    s_is_zigzag = is_zz ? 1u : 0u;
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const FixedBatchJob job = jobs[s_job_idx];
        const uint8_t *planes = inner_base + job.in_off + sizeof(TzdbInnerByteSplitHeader);
        const uint32_t eb = job.elem_bytes;
        const uint32_t active_bytes = s_active_bytes;
        const uint64_t base_val = s_base_val;
        const uint64_t scale_factor = s_scale_factor;

        if (s_is_zigzag != 0u) {
            if (s_local_tile != 0u) continue;
            uint64_t carry = 0ULL;
            for (uint32_t base = 0u; base < job.row_count; base += kDecodeTileRows) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    uint64_t sdelta = 0ULL;
                    if (r > 0u && r < job.row_count) {
                        uint64_t zz = 0ULL;
                        for (uint32_t b = 0u; b < active_bytes; ++b) {
                            zz |= static_cast<uint64_t>(
                                      planes[static_cast<size_t>(b) * job.row_count + r])
                                  << (b * 8u);
                        }
                        sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                    s_tile[local] = sdelta;
                }
                __syncthreads();

                const uint32_t b4 = tid * 4u;
                const uint64_t v0 = s_tile[b4 + 0u];
                const uint64_t v1 = v0 + s_tile[b4 + 1u];
                const uint64_t v2 = v1 + s_tile[b4 + 2u];
                const uint64_t v3 = v2 + s_tile[b4 + 3u];

                uint64_t tile_total = 0ULL;
                const uint64_t t_inc =
                    DevBlockInclusiveScan256<uint64_t>(v3, tid, s_scan, &tile_total);
                const uint64_t t_exc = carry + (t_inc - v3);

                s_tile[b4 + 0u] = t_exc + v0;
                s_tile[b4 + 1u] = t_exc + v1;
                s_tile[b4 + 2u] = t_exc + v2;
                s_tile[b4 + 3u] = t_exc + v3;
                __syncthreads();

                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    if (r < job.row_count) {
                        const uint64_t val = base_val + s_tile[local] * scale_factor;
                        uint8_t *dst =
                            dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                        __builtin_memcpy(dst, &val, eb);
                    }
                }
                __syncthreads();
                carry += tile_total;
            }
        } else {
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            if (eb == 16u) {
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * 16u;
                    for (uint32_t b = 0u; b < active_bytes; ++b) {
                        dst[b] = planes[static_cast<size_t>(b) * job.row_count + r];
                    }
                    for (uint32_t b = active_bytes; b < 16u; ++b) {
                        dst[b] = 0u;
                    }
                }
            } else {
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint64_t delta = 0ULL;
                    for (uint32_t b = 0u; b < active_bytes; ++b) {
                        delta |= static_cast<uint64_t>(
                                     planes[static_cast<size_t>(b) * job.row_count + r])
                                 << (b * 8u);
                    }
                    const uint64_t val = base_val + delta * scale_factor;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    __builtin_memcpy(dst, &val, eb);
                }
            }
            __syncthreads();
        }
    }
}

__global__ void BatchDecodeFixedDictByteSplitKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                    uint32_t total_tiles, const uint8_t *inner_base,
                                                    uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_num_dict;
    __shared__ uint32_t s_code_bytes;
    __shared__ uint32_t s_dict_padded;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerDictBsHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerDictBsHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t dict_raw =
                    static_cast<uint64_t>(hdr.num_dict) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t dict_padded = (dict_raw + 7ULL) & ~7ULL;
                const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) *
                                        static_cast<uint64_t>(job.row_count);
                if (hdr.num_dict == 0u || hdr.num_dict > 65536u ||
                    hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
                    static_cast<uint64_t>(sizeof(hdr)) + dict_padded + cbytes +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_num_dict = hdr.num_dict;
                    s_code_bytes = hdr.code_bytes;
                    s_dict_padded = static_cast<uint32_t>(dict_padded);
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint8_t *dict_vals = inner_base + job.in_off + sizeof(TzdbInnerDictBsHeader);
            const uint8_t *code_planes = dict_vals + s_dict_padded;
            const uint32_t num_dict = s_num_dict;
            const uint32_t code_bytes = s_code_bytes;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                uint32_t code = static_cast<uint32_t>(code_planes[r]);
                if (code_bytes >= 2u) {
                    code |= static_cast<uint32_t>(code_planes[static_cast<size_t>(job.row_count) + r])
                            << 8u;
                }
                if (code >= num_dict) {
                    (void)atomicExch(d_err, 1u);
                } else {
                    const uint8_t *src = dict_vals + static_cast<uint64_t>(code) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// GPU VARCHAR Dedup, Lexicographical Sort, Front-Coding Encode & Decode Kernels
// ============================================================================

__device__ __forceinline__ bool DevBytesEq(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t wa, wb;
        __builtin_memcpy(&wa, a + i, 8u);
        __builtin_memcpy(&wb, b + i, 8u);
        if (wa != wb) return false;
        i += 8u;
    }
    while (i < len) {
        if (a[i] != b[i]) return false;
        ++i;
    }
    return true;
}

__device__ __forceinline__ bool DevVarcharItemLess(const VarcharSortItem &a,
                                                   const VarcharSortItem &b,
                                                   const uint32_t *offsets,
                                                   const uint8_t *bytes) {
    if (a.rep == 0xFFFFFFFFu) return false;
    if (b.rep == 0xFFFFFFFFu) return true;
    if (a.key8 != b.key8) return a.key8 < b.key8;
    if (a.rep == b.rep) return false;
    const uint32_t common = (a.len < b.len) ? a.len : b.len;
    if (common > 8u) {
        const uint8_t *pa = bytes + offsets[a.rep] + 8u;
        const uint8_t *pb = bytes + offsets[b.rep] + 8u;
        const uint32_t tail = common - 8u;
        for (uint32_t i = 0u; i < tail; ++i) {
            if (pa[i] != pb[i]) return pa[i] < pb[i];
        }
    }
    return a.len < b.len;
}

__global__ void VarcharHashDedupKernel(const uint32_t *offsets, const uint8_t *bytes,
                                       const uint64_t *valid_bits, uint32_t row_count,
                                       uint8_t has_null, uint32_t ht_mask, uint32_t *d_ht_rep,
                                       uint32_t *d_row_rep, VarcharDedupMetaDev *d_vmeta) {
    __shared__ uint32_t s_null[kBlockThreads];
    __shared__ uint64_t s_bloom[kBlockThreads];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;
    uint32_t t_null = 0u;
    uint64_t t_bloom = 0ULL;

    if (r < row_count) {
        if (has_null && !DevValidBit(valid_bits, r)) {
            t_null = 1u;
            d_row_rep[r] = 0xFFFFFFFFu;
        } else {
            const uint32_t off0 = offsets[r];
            const uint32_t len = offsets[r + 1u] - off0;
            const uint64_t h = DevHashBytes64(bytes + off0, len);
            t_bloom = DevBloomMask(h);

            uint32_t slot = static_cast<uint32_t>(h) & ht_mask;
            for (;;) {
                const uint32_t cur = atomicCAS(&d_ht_rep[slot], 0xFFFFFFFFu, r);
                if (cur == 0xFFFFFFFFu) {
                    d_row_rep[r] = r;
                    break;
                }
                const uint32_t c0 = offsets[cur];
                const uint32_t clen = offsets[cur + 1u] - c0;
                if (clen == len && DevBytesEq(bytes + c0, bytes + off0, len)) {
                    d_row_rep[r] = cur;
                    break;
                }
                slot = (slot + 1u) & ht_mask;
            }
        }
    }

    s_null[tid] = t_null;
    s_bloom[tid] = t_bloom;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_null[tid] += s_null[tid + stride];
            s_bloom[tid] |= s_bloom[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_null[0] != 0u) (void)atomicAdd(&d_vmeta->null_count, s_null[0]);
        if (s_bloom[0] != 0ULL) {
            (void)atomicOr(reinterpret_cast<unsigned long long *>(&d_vmeta->bloom64),
                           static_cast<unsigned long long>(s_bloom[0]));
        }
    }
}

__global__ void VarcharCollectUniqueKernel(const uint32_t *offsets, const uint8_t *bytes,
                                           const uint32_t *d_row_rep, uint32_t row_count,
                                           VarcharSortItem *d_unique_items,
                                           uint32_t *d_num_unique) {
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;
    const bool is_rep = (r < row_count && d_row_rep[r] == r);
    uint32_t local_id = 0u;
    if (is_rep) {
        local_id = atomicAdd(&s_cnt, 1u);
    }
    __syncthreads();
    if (tid == 0u && s_cnt > 0u) {
        s_base = atomicAdd(d_num_unique, s_cnt);
    }
    __syncthreads();
    if (is_rep) {
        const uint32_t uid = s_base + local_id;
        const uint32_t off0 = offsets[r];
        const uint32_t len = offsets[r + 1u] - off0;
        d_unique_items[uid].key8 = DevStrPrefix8Be(bytes + off0, len);
        d_unique_items[uid].rep = r;
        d_unique_items[uid].len = len;
    }
}

__global__ void VarcharPadSortItemsKernel(VarcharSortItem *items, uint32_t num_unique,
                                          uint32_t sort_n) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    const uint32_t pos = num_unique + idx;
    if (pos < sort_n) {
        items[pos].key8 = 0xFFFFFFFFFFFFFFFFULL;
        items[pos].rep = 0xFFFFFFFFu;
        items[pos].len = 0u;
    }
}

// Local shared-memory bitonic sort for tiles of 512 items (256 threads x 2 items).
__global__ void VarcharBitonicLocal512Kernel(VarcharSortItem *items, uint32_t sort_n,
                                             const uint32_t *offsets, const uint8_t *bytes) {
    __shared__ VarcharSortItem s[512];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t base = static_cast<uint32_t>(blockIdx.x) * 512u;
    const uint32_t i0 = base + tid;
    const uint32_t i1 = base + tid + 256u;

    s[tid] = (i0 < sort_n) ? items[i0] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    s[tid + 256u] =
        (i1 < sort_n) ? items[i1] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    __syncthreads();

    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t ix = (tid / j) * (2u * j) + (tid % j);
            const uint32_t iy = ix + j;
            const uint32_t global_ix = base + ix;
            const bool asc = ((global_ix & k) == 0u);
            const VarcharSortItem a = s[ix];
            const VarcharSortItem b = s[iy];
            const bool swap_needed = asc ? DevVarcharItemLess(b, a, offsets, bytes)
                                         : DevVarcharItemLess(a, b, offsets, bytes);
            if (swap_needed) {
                s[ix] = b;
                s[iy] = a;
            }
            __syncthreads();
        }
    }

    if (i0 < sort_n) items[i0] = s[tid];
    if (i1 < sort_n) items[i1] = s[tid + 256u];
}

__global__ void VarcharBitonicGlobalStepKernel(VarcharSortItem *items, uint32_t sort_n, uint32_t k,
                                               uint32_t j, const uint32_t *offsets,
                                               const uint8_t *bytes) {
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    const uint32_t pairs = sort_n >> 1u;
    if (tid >= pairs) return;
    const uint32_t ix = (tid / j) * (2u * j) + (tid % j);
    const uint32_t iy = ix + j;
    const bool asc = ((ix & k) == 0u);
    const VarcharSortItem a = items[ix];
    const VarcharSortItem b = items[iy];
    const bool swap_needed = asc ? DevVarcharItemLess(b, a, offsets, bytes)
                                 : DevVarcharItemLess(a, b, offsets, bytes);
    if (swap_needed) {
        items[ix] = b;
        items[iy] = a;
    }
}

__global__ void VarcharBitonicMergeLocal512Kernel(VarcharSortItem *items, uint32_t sort_n,
                                                  uint32_t k, const uint32_t *offsets,
                                                  const uint8_t *bytes) {
    __shared__ VarcharSortItem s[512];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t base = static_cast<uint32_t>(blockIdx.x) * 512u;
    const uint32_t i0 = base + tid;
    const uint32_t i1 = base + tid + 256u;

    s[tid] = (i0 < sort_n) ? items[i0] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    s[tid + 256u] =
        (i1 < sort_n) ? items[i1] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    __syncthreads();

    const bool asc = ((base & k) == 0u);
    for (uint32_t j = 256u; j > 0u; j >>= 1u) {
        const uint32_t ix = (tid / j) * (2u * j) + (tid % j);
        const uint32_t iy = ix + j;
        const VarcharSortItem a = s[ix];
        const VarcharSortItem b = s[iy];
        const bool swap_needed = asc ? DevVarcharItemLess(b, a, offsets, bytes)
                                     : DevVarcharItemLess(a, b, offsets, bytes);
        if (swap_needed) {
            s[ix] = b;
            s[iy] = a;
        }
        __syncthreads();
    }

    if (i0 < sort_n) items[i0] = s[tid];
    if (i1 < sort_n) items[i1] = s[tid + 256u];
}

__global__ void VarcharMapSortedCodesKernel(const VarcharSortItem *sorted, uint32_t num_unique,
                                            uint32_t *d_rep_to_code) {
    const uint32_t rank = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (rank < num_unique) {
        d_rep_to_code[sorted[rank].rep] = rank + 1u; // Code 0 is reserved for NULL
    }
}

__device__ __forceinline__ uint32_t DevComputeLcp255(const uint8_t *a, uint32_t la,
                                                     const uint8_t *b, uint32_t lb) {
    uint32_t lim = (la < lb) ? la : lb;
    if (lim > 255u) lim = 255u;
    uint32_t lcp = 0u;
    while (lcp < lim && a[lcp] == b[lcp]) ++lcp;
    return lcp;
}

__global__ void VarcharMeasureFcGroupsKernel(const VarcharSortItem *sorted, const uint32_t *offsets,
                                             const uint8_t *bytes, uint32_t dict_entries,
                                             uint32_t num_groups, uint32_t *d_group_fc_bytes,
                                             uint32_t *d_group_raw_bytes) {
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (g >= num_groups) return;

    const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
    uint32_t e_end = e_begin + TZDB_FC_RESTART_INTERVAL;
    if (e_end > dict_entries) e_end = dict_entries;

    uint32_t fc_bytes = 0u;
    uint32_t raw_bytes = 0u;
    const uint8_t *prev_ptr = nullptr;
    uint32_t prev_len = 0u;

    for (uint32_t e = e_begin; e < e_end; ++e) {
        if (e == 0u) {
            // NULL sentinel entry: lcp=0, suffix_len=0 -> 2 bytes.
            fc_bytes += 2u;
            prev_ptr = nullptr;
            prev_len = 0u;
            continue;
        }
        const uint32_t rep = sorted[e - 1u].rep;
        const uint32_t off0 = offsets[rep];
        const uint32_t len = offsets[rep + 1u] - off0;
        const uint8_t *cur_ptr = bytes + off0;
        const uint32_t lcp =
            (e == e_begin || prev_len == 0u) ? 0u : DevComputeLcp255(prev_ptr, prev_len, cur_ptr, len);
        const uint32_t suf_len = len - lcp;
        fc_bytes += 1u + ((suf_len < 255u) ? 1u : 5u) + suf_len;
        raw_bytes += len;
        prev_ptr = cur_ptr;
        prev_len = len;
    }

    d_group_fc_bytes[g] = fc_bytes;
    d_group_raw_bytes[g] = raw_bytes;
}

__global__ void VarcharEmitFcGroupsKernel(const VarcharSortItem *sorted, const uint32_t *offsets,
                                          const uint8_t *bytes, uint32_t dict_entries,
                                          uint32_t num_groups, const uint32_t *restart_offsets,
                                          uint8_t *fc_stream) {
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (g >= num_groups) return;

    const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
    uint32_t e_end = e_begin + TZDB_FC_RESTART_INTERVAL;
    if (e_end > dict_entries) e_end = dict_entries;

    uint8_t *out = fc_stream + restart_offsets[g];
    const uint8_t *prev_ptr = nullptr;
    uint32_t prev_len = 0u;

    for (uint32_t e = e_begin; e < e_end; ++e) {
        if (e == 0u) {
            *out++ = 0u;
            *out++ = 0u;
            prev_ptr = nullptr;
            prev_len = 0u;
            continue;
        }
        const uint32_t rep = sorted[e - 1u].rep;
        const uint32_t off0 = offsets[rep];
        const uint32_t len = offsets[rep + 1u] - off0;
        const uint8_t *cur_ptr = bytes + off0;
        const uint32_t lcp =
            (e == e_begin || prev_len == 0u) ? 0u : DevComputeLcp255(prev_ptr, prev_len, cur_ptr, len);
        const uint32_t suf_len = len - lcp;
        *out++ = static_cast<uint8_t>(lcp);
        if (suf_len < 255u) {
            *out++ = static_cast<uint8_t>(suf_len);
        } else {
            *out++ = 255u;
            out[0] = static_cast<uint8_t>(suf_len & 0xFFu);
            out[1] = static_cast<uint8_t>((suf_len >> 8u) & 0xFFu);
            out[2] = static_cast<uint8_t>((suf_len >> 16u) & 0xFFu);
            out[3] = static_cast<uint8_t>((suf_len >> 24u) & 0xFFu);
            out += 4u;
        }
        for (uint32_t k = 0u; k < suf_len; ++k) {
            out[k] = cur_ptr[lcp + k];
        }
        out += suf_len;
        prev_ptr = cur_ptr;
        prev_len = len;
    }
}

__global__ void VarcharBitpackCodesKernel(const uint32_t *d_row_rep, const uint32_t *d_rep_to_code,
                                          uint32_t row_count, uint32_t bit_width,
                                          uint32_t num_words, uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    uint32_t word = 0u;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        const uint32_t rep = d_row_rep[r];
        const uint32_t code = (rep == 0xFFFFFFFFu) ? 0u : d_rep_to_code[rep];
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

// ============================================================================
// Batched Multi-RG GPU VARCHAR Inner Decode Kernels (Direct to LOCAL_DICT)
// ============================================================================

__device__ __forceinline__ uint16_t DevEncodeVNativeLen(uint32_t len) {
    if (len == 0u) return 0u;
    return (len >= 32766u) ? static_cast<uint16_t>(0x7FFEu) : static_cast<uint16_t>(len);
}

__device__ __forceinline__ uint32_t DevBitsRequiredU32(uint32_t max_val) {
    uint32_t bits = 0u;
    while (max_val != 0u) {
        max_val >>= 1u;
        ++bits;
    }
    return bits;
}

__device__ __forceinline__ void DevFindVarcharJobByRowTile(const VarcharBatchJob *jobs,
                                                           uint32_t num_jobs, uint32_t tile_id,
                                                           uint32_t &out_job_idx,
                                                           uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].row_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].row_tile_end;
    out_local_tile = tile_id - prev;
}

__device__ __forceinline__ void DevFindVarcharJobByByteTile(const VarcharBatchJob *jobs,
                                                            uint32_t num_jobs, uint32_t tile_id,
                                                            uint32_t &out_job_idx,
                                                            uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].byte_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].byte_tile_end;
    out_local_tile = tile_id - prev;
}

__device__ __forceinline__ void DevFindVarcharJobByEntryTile(const VarcharBatchJob *jobs,
                                                             uint32_t num_jobs, uint32_t tile_id,
                                                             uint32_t &out_job_idx,
                                                             uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].entry_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].entry_tile_end;
    out_local_tile = tile_id - prev;
}

__device__ __forceinline__ void DevFindVarcharJobByGroupTile(const VarcharBatchJob *jobs,
                                                             uint32_t num_jobs, uint32_t tile_id,
                                                             uint32_t &out_job_idx,
                                                             uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].group_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].group_tile_end;
    out_local_tile = tile_id - prev;
}

// Validates a TZDB_INNER_VARCHAR_DICT_SUBSTREAM header directly on GPU.
// Returns 0 if valid, 1 on corrupt input, 2 on caller meta-hint mismatch.
__device__ __forceinline__ uint32_t DevValidateDictSubstreamHdr(
    const VarcharBatchJob &job, const uint8_t *d_in, TzdbInnerVarcharDictSubstreamHeader &sh) {
    if (job.in_len < sizeof(sh)) return 1u;
    __builtin_memcpy(&sh, d_in, sizeof(sh));
    if (sh.num_rows != job.row_count || sh.dict_entries == 0u ||
        sh.code_bytes < 1u || sh.code_bytes > 3u) {
        return 1u;
    }
    const uint64_t codes_bytes =
        static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(job.row_count);
    if (sh.ends_mode == 2u) {
        const uint32_t ng =
            (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
        const uint32_t exp_ends_bytes = ng * 8u;
        const uint64_t ends_padded = (static_cast<uint64_t>(sh.ends_bytes) + 7ULL) & ~7ULL;
        const uint64_t fc_padded = (static_cast<uint64_t>(sh.fc_stream_bytes) + 7ULL) & ~7ULL;
        if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
            static_cast<uint64_t>(sizeof(sh)) + ends_padded + fc_padded + codes_bytes >
                static_cast<uint64_t>(job.in_len)) {
            return 1u;
        }
    } else {
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const uint64_t ends_padded = (static_cast<uint64_t>(sh.ends_bytes) + 7ULL) & ~7ULL;
        const uint64_t bytes_padded = (static_cast<uint64_t>(sh.total_dict_bytes) + 7ULL) & ~7ULL;
        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
            static_cast<uint64_t>(sizeof(sh)) + ends_padded + bytes_padded + codes_bytes >
                static_cast<uint64_t>(job.in_len)) {
            return 1u;
        }
    }
    if ((job.flags & 0x100u) != 0u &&
        (sh.dict_entries != job.dict_entries || sh.total_dict_bytes != job.bytes_len)) {
        return 2u;
    }
    return 0u;
}

__device__ __forceinline__ void DevDecodeFcGroup(
    const uint8_t *fc_stream, uint32_t fc_stream_bytes, const uint8_t *ro_bytes,
    const uint8_t *roo_bytes, uint32_t g, uint32_t dict_entries, uint32_t total_dict_bytes,
    uint32_t restart_interval, uint8_t *rg_bytes, uint32_t *rg_dict_ends,
    uint64_t *rg_dict_full_hash, uint16_t *rg_dict_entry_len, uint32_t *d_err) {
    const uint32_t e_begin = g * restart_interval;
    uint32_t e_end = e_begin + restart_interval;
    if (e_end > dict_entries) e_end = dict_entries;

    uint32_t fpos = DevReadU32Le(ro_bytes + static_cast<size_t>(g) * 4u);
    uint32_t cum_out = DevReadU32Le(roo_bytes + static_cast<size_t>(g) * 4u);
    if (fpos > fc_stream_bytes || cum_out > total_dict_bytes) {
        (void)atomicOr(d_err, 1u);
        return;
    }

    const uint8_t *prev_ptr = nullptr;
    uint32_t prev_len = 0u;

    for (uint32_t e = e_begin; e < e_end; ++e) {
        if (fpos + 2u > fc_stream_bytes) {
            (void)atomicOr(d_err, 1u);
            return;
        }
        const uint32_t lcp = static_cast<uint32_t>(fc_stream[fpos++]);
        uint32_t suf_len = static_cast<uint32_t>(fc_stream[fpos++]);
        if (suf_len == 255u) {
            if (fpos + 4u > fc_stream_bytes) {
                (void)atomicOr(d_err, 1u);
                return;
            }
            suf_len = DevReadU32Le(fc_stream + fpos);
            fpos += 4u;
        }
        if (lcp > prev_len || suf_len > fc_stream_bytes - fpos) {
            (void)atomicOr(d_err, 1u);
            return;
        }
        const uint32_t full_len = lcp + suf_len;
        if (full_len > total_dict_bytes - cum_out) {
            (void)atomicOr(d_err, 1u);
            return;
        }

        const uint32_t cum_end = cum_out + full_len;
        rg_dict_ends[e] = cum_end;

        if (e == 0u) {
            if (rg_dict_full_hash) rg_dict_full_hash[0] = 0ULL;
            if (rg_dict_entry_len) rg_dict_entry_len[0] = 0xFFFFu;
            fpos += suf_len;
            cum_out = cum_end;
            prev_ptr = nullptr;
            prev_len = 0u;
            continue;
        }

        uint8_t *cur_ptr = nullptr;
        if (full_len > 0u) {
            cur_ptr = rg_bytes + (total_dict_bytes - cum_end);
            for (uint32_t k = 0u; k < lcp; ++k) {
                cur_ptr[k] = prev_ptr[k];
            }
            for (uint32_t k = 0u; k < suf_len; ++k) {
                cur_ptr[lcp + k] = fc_stream[fpos + k];
            }
        }
        fpos += suf_len;
        cum_out = cum_end;

        if (rg_dict_full_hash) {
            rg_dict_full_hash[e] = (full_len > 0u) ? DevHashBytes64(cur_ptr, full_len) : 0ULL;
        }
        if (rg_dict_entry_len) {
            rg_dict_entry_len[e] = DevEncodeVNativeLen(full_len);
        }
        prev_ptr = cur_ptr;
        prev_len = full_len;
    }
}

// 1-launch batched dictionary ends/lens-scan (or legacy FC decode) for all DICT_SUBSTREAM RGs.
// Fuses u16->u32 length expansion + tiled SMEM inclusive prefix sum for arbitrary dict_entries.
__global__ void BatchDecodeVarcharDictSubstreamDictKernel(
    const VarcharBatchJob *jobs, uint32_t num_jobs, const uint8_t *inner_base, uint8_t *d_bytes,
    uint32_t *d_ends, uint64_t *d_hash, uint16_t *d_len, VarcharBatchMetaOut *d_vmeta_out,
    uint32_t *d_err) {
    __shared__ uint32_t s_tile[kDecodeTileRows];
    __shared__ uint32_t s_scan[2][kBlockThreads];
    __shared__ TzdbInnerVarcharDictSubstreamHeader s_sh;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const VarcharBatchJob job = jobs[j];
        const uint8_t *d_in = inner_base + job.in_off;
        if (tid == 0u) {
            TzdbInnerVarcharDictSubstreamHeader sh{};
            const uint32_t st = DevValidateDictSubstreamHdr(job, d_in, sh);
            s_status = st;
            if (st != 0u) {
                (void)atomicOr(d_err, st);
            } else {
                s_sh = sh;
                if (d_vmeta_out != nullptr) {
                    d_vmeta_out[job.orig_idx].empty_code = sh.empty_code;
                    d_vmeta_out[job.orig_idx].has_null = static_cast<uint32_t>(sh.has_null);
                    d_vmeta_out[job.orig_idx].bit_width = sh.code_bytes * 8u;
                    d_vmeta_out[job.orig_idx]._pad = 0u;
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const TzdbInnerVarcharDictSubstreamHeader sh = s_sh;
        uint32_t *rg_ends = d_ends + job.dict_ends_off;

        if (sh.ends_mode == 1u) {
            const uint8_t *lens_p = d_in + sizeof(sh);
            const bool lens_aligned2 = ((reinterpret_cast<uintptr_t>(lens_p) & 1u) == 0u);
            const uint16_t *lens_u16 =
                lens_aligned2 ? reinterpret_cast<const uint16_t *>(lens_p) : nullptr;
            const uint32_t n = sh.dict_entries;
            uint32_t carry = 0u;
            for (uint32_t base = 0u; base < n; base += kDecodeTileRows) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t idx = base + local;
                    if (idx < n) {
                        s_tile[local] = lens_aligned2
                                            ? static_cast<uint32_t>(lens_u16[idx])
                                            : static_cast<uint32_t>(DevReadU16Le(
                                                  lens_p + static_cast<size_t>(idx) * 2u));
                    } else {
                        s_tile[local] = 0u;
                    }
                }
                __syncthreads();

                const uint32_t b4 = tid * 4u;
                const uint32_t v0 = s_tile[b4 + 0u];
                const uint32_t v1 = v0 + s_tile[b4 + 1u];
                const uint32_t v2 = v1 + s_tile[b4 + 2u];
                const uint32_t v3 = v2 + s_tile[b4 + 3u];

                uint32_t tile_total = 0u;
                const uint32_t t_inc =
                    DevBlockInclusiveScan256<uint32_t>(v3, tid, s_scan, &tile_total);
                const uint32_t t_exc = carry + (t_inc - v3);

                s_tile[b4 + 0u] = t_exc + v0;
                s_tile[b4 + 1u] = t_exc + v1;
                s_tile[b4 + 2u] = t_exc + v2;
                s_tile[b4 + 3u] = t_exc + v3;
                __syncthreads();

                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t idx = base + local;
                    if (idx < n) {
                        rg_ends[idx] = s_tile[local];
                    }
                }
                __syncthreads();
                carry += tile_total;
            }
        } else if (sh.ends_mode == 0u) {
            const uint8_t *ends_p = d_in + sizeof(sh);
            const bool ends_aligned4 = ((reinterpret_cast<uintptr_t>(ends_p) & 3u) == 0u);
            const uint32_t *ends_u32 =
                ends_aligned4 ? reinterpret_cast<const uint32_t *>(ends_p) : nullptr;
            const uint32_t n = sh.dict_entries;
            for (uint32_t e = tid; e < n; e += kBlockThreads) {
                rg_ends[e] = ends_aligned4 ? ends_u32[e]
                                           : DevReadU32Le(ends_p + static_cast<size_t>(e) * 4u);
            }
            __syncthreads();
        } else {
            // Legacy ends_mode == 2: 16-entry Front-Coded dict inside DICT_SUBSTREAM.
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const size_t off_ro = sizeof(sh);
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = sizeof(sh) + ((static_cast<size_t>(sh.ends_bytes) + 7u) & ~7u);
            uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
            uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
            uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;
            for (uint32_t g = tid; g < ng; g += kBlockThreads) {
                DevDecodeFcGroup(d_in + off_fc, sh.fc_stream_bytes, d_in + off_ro, d_in + off_roo,
                                 g, sh.dict_entries, sh.total_dict_bytes, TZDB_FC_RESTART_INTERVAL,
                                 rg_bytes, rg_ends, rg_hash, rg_len, d_err);
            }
            __syncthreads();
        }
    }
}

// 1-launch tiled vectorized HBM copy (or legacy forward->backwards reversal) of dict string bytes
// across all DICT_SUBSTREAM RGs (replaces N per-RG D2D hipMemcpyAsync calls).
__global__ void BatchCopyVarcharDictBytesKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_byte_tiles,
                                                const uint8_t *inner_base, const uint32_t *d_ends,
                                                uint8_t *d_bytes, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ TzdbInnerVarcharDictSubstreamHeader s_sh;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_byte_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindVarcharJobByByteTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            TzdbInnerVarcharDictSubstreamHeader sh{};
            s_status = DevValidateDictSubstreamHdr(job, inner_base + job.in_off, sh);
            if (s_status == 0u) {
                s_sh = sh;
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const TzdbInnerVarcharDictSubstreamHeader sh = s_sh;
        if (sh.ends_mode == 2u || sh.total_dict_bytes == 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const size_t off_bytes = sizeof(sh) + ((static_cast<size_t>(sh.ends_bytes) + 7u) & ~7u);
        const uint8_t *src_base = inner_base + job.in_off + off_bytes;
        uint8_t *dst_base = d_bytes + job.bytes_off;

        if (sh.bytes_backwards != 0u) {
            const uint32_t b_begin = s_local_tile * kCopyTileBytes;
            if (b_begin < sh.total_dict_bytes) {
                const uint32_t b_end = (b_begin + kCopyTileBytes < sh.total_dict_bytes)
                                           ? (b_begin + kCopyTileBytes)
                                           : sh.total_dict_bytes;
                const uint32_t len = b_end - b_begin;
                const uint8_t *s = src_base + b_begin;
                uint8_t *d = dst_base + b_begin;
                const uintptr_t align_bits =
                    reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d);
                if (len >= 64u && (align_bits & 15u) == 0u) {
                    const uint32_t n16 = len >> 4u;
                    const uint4 *s16 = reinterpret_cast<const uint4 *>(s);
                    uint4 *d16 = reinterpret_cast<uint4 *>(d);
                    for (uint32_t i = tid; i < n16; i += kBlockThreads) {
                        d16[i] = s16[i];
                    }
                    const uint32_t tail = n16 << 4u;
                    for (uint32_t i = tail + tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                } else if (len >= 32u && (align_bits & 7u) == 0u) {
                    const uint32_t n8 = len >> 3u;
                    const uint2 *s8 = reinterpret_cast<const uint2 *>(s);
                    uint2 *d8 = reinterpret_cast<uint2 *>(d);
                    for (uint32_t i = tid; i < n8; i += kBlockThreads) {
                        d8[i] = s8[i];
                    }
                    const uint32_t tail = n8 << 3u;
                    for (uint32_t i = tail + tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                } else if (len >= 16u && (align_bits & 3u) == 0u) {
                    const uint32_t n4 = len >> 2u;
                    const uint32_t *s4 = reinterpret_cast<const uint32_t *>(s);
                    uint32_t *d4 = reinterpret_cast<uint32_t *>(d);
                    for (uint32_t i = tid; i < n4; i += kBlockThreads) {
                        d4[i] = s4[i];
                    }
                    const uint32_t tail = n4 << 2u;
                    for (uint32_t i = tail + tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                } else {
                    for (uint32_t i = tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                }
            }
        } else if (s_local_tile == 0u) {
            const uint32_t *rg_ends = d_ends + job.dict_ends_off;
            for (uint32_t e = 1u + tid; e < sh.dict_entries; e += kBlockThreads) {
                const uint32_t off0 = rg_ends[e - 1u];
                const uint32_t off1 = rg_ends[e];
                if (off0 > off1 || off1 > sh.total_dict_bytes) {
                    (void)atomicOr(d_err, 1u);
                } else {
                    const uint32_t slen = off1 - off0;
                    if (slen > 0u) {
                        uint8_t *dst = dst_base + (sh.total_dict_bytes - off1);
                        for (uint32_t k = 0u; k < slen; ++k) {
                            dst[k] = src_base[off0 + k];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchHashLocalDictEntriesKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_entry_tiles,
                                                const uint8_t *inner_base, const uint8_t *d_bytes,
                                                const uint32_t *d_ends, uint64_t *d_hash,
                                                uint16_t *d_len, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ TzdbInnerVarcharDictSubstreamHeader s_sh;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_entry_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindVarcharJobByEntryTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            TzdbInnerVarcharDictSubstreamHeader sh{};
            s_status = DevValidateDictSubstreamHdr(job, inner_base + job.in_off, sh);
            if (s_status == 0u) {
                s_sh = sh;
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const TzdbInnerVarcharDictSubstreamHeader sh = s_sh;
        if (sh.ends_mode == 2u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const uint32_t e_begin = s_local_tile * kDecodeTileRows;
        const uint32_t e_end = (e_begin + kDecodeTileRows < sh.dict_entries)
                                   ? (e_begin + kDecodeTileRows)
                                   : sh.dict_entries;
        const uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
        const uint32_t *rg_ends = d_ends + job.dict_ends_off;
        uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
        uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;

        for (uint32_t e = e_begin + tid; e < e_end; e += kBlockThreads) {
            if (e == 0u) {
                if (rg_hash) rg_hash[0] = 0ULL;
                if (rg_len) rg_len[0] = 0xFFFFu;
                continue;
            }
            const uint32_t off0 = rg_ends[e - 1u];
            const uint32_t off1 = rg_ends[e];
            if (off0 > off1 || off1 > sh.total_dict_bytes) {
                (void)atomicOr(d_err, 1u);
                continue;
            }
            const uint32_t len = off1 - off0;
            if (rg_hash) {
                rg_hash[e] =
                    (len > 0u) ? DevHashBytes64(rg_bytes + (sh.total_dict_bytes - off1), len) : 0ULL;
            }
            if (rg_len) {
                rg_len[e] = DevEncodeVNativeLen(len);
            }
        }
        __syncthreads();
    }
}

// Packs up to kDecodeTileRows (1024) decoded u32 codes from shared memory directly into
// word-aligned dst_tile_words at exact bit-width dst_bw (1..32). Because 1024 is a multiple
// of 32, every tile starts on an exact 32-bit word boundary (tile * 32 * dst_bw) with zero
// cross-tile overlap and zero 64-bit divisions.
__device__ __forceinline__ void DevPackTile1024ToBitpacked(const uint32_t *s_codes,
                                                           uint32_t tile_rows, uint32_t dst_bw,
                                                           uint32_t tx, uint32_t *dst_tile_words) {
    if (dst_bw == 0u || tile_rows == 0u) return;
    if (dst_bw >= 32u) {
        for (uint32_t i = tx; i < tile_rows; i += kBlockThreads) {
            dst_tile_words[i] = s_codes[i];
        }
        return;
    }
    const uint32_t tile_words = (tile_rows * dst_bw + 31u) >> 5u;
    if (dst_bw == 16u) {
        for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
            const uint32_t i0 = w << 1u;
            uint32_t out_w = s_codes[i0] & 0xFFFFu;
            if (i0 + 1u < tile_rows) {
                out_w |= (s_codes[i0 + 1u] & 0xFFFFu) << 16u;
            }
            dst_tile_words[w] = out_w;
        }
        return;
    }
    if (dst_bw == 8u) {
        for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
            const uint32_t i0 = w << 2u;
            uint32_t out_w = s_codes[i0] & 0xFFu;
            if (i0 + 1u < tile_rows) out_w |= (s_codes[i0 + 1u] & 0xFFu) << 8u;
            if (i0 + 2u < tile_rows) out_w |= (s_codes[i0 + 2u] & 0xFFu) << 16u;
            if (i0 + 3u < tile_rows) out_w |= (s_codes[i0 + 3u] & 0xFFu) << 24u;
            dst_tile_words[w] = out_w;
        }
        return;
    }
    if (dst_bw == 1u) {
        for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
            const uint32_t i0 = w << 5u;
            const uint32_t n = (tile_rows - i0 < 32u) ? (tile_rows - i0) : 32u;
            uint32_t out_w = 0u;
            for (uint32_t b = 0u; b < n; ++b) {
                out_w |= (s_codes[i0 + b] & 1u) << b;
            }
            dst_tile_words[w] = out_w;
        }
        return;
    }
    const uint32_t mask = (1u << dst_bw) - 1u;
    for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
        const uint32_t bit_start = w << 5u;
        const uint32_t bit_end = bit_start + 32u;
        uint32_t e = bit_start / dst_bw;
        uint32_t eb = e * dst_bw;
        uint32_t out_w = 0u;
        while (e < tile_rows && eb < bit_end) {
            const uint32_t code = s_codes[e] & mask;
            if (eb >= bit_start) {
                out_w |= (code << (eb - bit_start));
            } else {
                out_w |= (code >> (bit_start - eb));
            }
            eb += dst_bw;
            ++e;
        }
        dst_tile_words[w] = out_w;
    }
}

// 1-launch tiled multi-RG byte-split code decoder + SMEM-reduced weight histogram
// (with optional fused SMEM->bitpacked output when (job.flags & 0x200u) != 0u).
__global__ void BatchDecodeVarcharByteSplitCodesKernel(
    const VarcharBatchJob *jobs, uint32_t num_jobs, uint32_t total_row_tiles,
    const uint8_t *inner_base, uint32_t *d_codes, uint32_t *d_weights, uint32_t *d_err) {
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_hist[kBlockThreads];
    __shared__ uint32_t s_hot_cnt[kBlockThreads];
    __shared__ uint32_t s_hot_code;
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_code_bytes;
    __shared__ uint32_t s_dict_entries;
    __shared__ uint64_t s_off_codes;
    __shared__ uint32_t s_status;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            TzdbInnerVarcharDictSubstreamHeader sh{};
            const uint32_t st = DevValidateDictSubstreamHdr(job, inner_base + job.in_off, sh);
            s_status = st;
            if (st == 0u) {
                s_code_bytes = sh.code_bytes;
                s_dict_entries = sh.dict_entries;
                const uint64_t ends_padded = (static_cast<uint64_t>(sh.ends_bytes) + 7ULL) & ~7ULL;
                const uint64_t mid_padded =
                    (sh.ends_mode == 2u)
                        ? ((static_cast<uint64_t>(sh.fc_stream_bytes) + 7ULL) & ~7ULL)
                        : ((static_cast<uint64_t>(sh.total_dict_bytes) + 7ULL) & ~7ULL);
                s_off_codes = static_cast<uint64_t>(sizeof(sh)) + ends_padded + mid_padded;
            }
            s_hot_code = 0xFFFFFFFFu;
        }
        if (d_weights != nullptr) {
            s_hist[tx] = 0u;
            s_hot_cnt[tx] = 0u;
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint8_t *code_planes = inner_base + job.in_off + s_off_codes;
        const uint32_t code_bytes = s_code_bytes;
        const uint32_t dict_entries = s_dict_entries;
        uint32_t *rg_codes = d_codes + job.codes_off;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;

        uint32_t c_reg[4];
        bool v_reg[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t local = tx + k * kBlockThreads;
            const uint32_t r = r_begin + local;
            if (r < r_end) {
                uint32_t code = static_cast<uint32_t>(code_planes[r]);
                if (code_bytes >= 2u) {
                    code |= static_cast<uint32_t>(
                                code_planes[static_cast<size_t>(job.row_count) + r])
                            << 8u;
                }
                if (code_bytes >= 3u) {
                    code |= static_cast<uint32_t>(
                                code_planes[static_cast<size_t>(job.row_count) * 2u + r])
                            << 16u;
                }
                if (code >= dict_entries) {
                    (void)atomicOr(d_err, 1u);
                    v_reg[k] = false;
                    c_reg[k] = 0u;
                    if (pack_smem) s_codes[local] = 0u;
                } else {
                    if (!bitpacked || dst_bw >= 32u) {
                        rg_codes[r] = code;
                    } else if (pack_smem) {
                        s_codes[local] = code;
                    }
                    v_reg[k] = true;
                    c_reg[k] = code;
                    if (k == 0u && tx == 0u) s_hot_code = code;
                }
            } else {
                v_reg[k] = false;
                c_reg[k] = 0u;
            }
        }

        if (pack_smem || rg_weights != nullptr) {
            __syncthreads();
        }
        if (pack_smem) {
            DevPackTile1024ToBitpacked(
                s_codes, r_end - r_begin, dst_bw, tx,
                rg_codes + static_cast<size_t>(s_local_tile) * 32u * static_cast<size_t>(dst_bw));
        }

        if (rg_weights != nullptr) {
            const uint32_t hot = s_hot_code;
            uint32_t local_hot = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (v_reg[k]) {
                    const uint32_t code = c_reg[k];
                    if (code == hot) {
                        ++local_hot;
                    } else if (code < kBlockThreads) {
                        (void)atomicAdd(&s_hist[code], 1u);
                    } else {
                        (void)atomicAdd(&rg_weights[code], 1u);
                    }
                }
            }
            s_hot_cnt[tx] = local_hot;
            __syncthreads();

            for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
                if (tx < stride) {
                    s_hot_cnt[tx] += s_hot_cnt[tx + stride];
                }
                __syncthreads();
            }
            if (tx == 0u && hot < dict_entries && s_hot_cnt[0] != 0u) {
                (void)atomicAdd(&rg_weights[hot], s_hot_cnt[0]);
            }
            if (tx < dict_entries && s_hist[tx] != 0u) {
                (void)atomicAdd(&rg_weights[tx], s_hist[tx]);
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharConstKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                              uint32_t total_row_tiles, const uint8_t *inner_base,
                                              uint8_t *d_bytes, uint32_t *d_ends,
                                              uint32_t *d_codes, uint32_t *d_weights,
                                              uint64_t *d_hash, uint16_t *d_len,
                                              VarcharBatchMetaOut *d_vmeta_out, uint32_t *d_err) {
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_cnt0[kBlockThreads];
    __shared__ uint32_t s_cnt1[kBlockThreads];
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_str_len;
    __shared__ uint32_t s_status;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
            s_status = 0u;
            s_str_len = 0u;
            if (vmode != TZDB_VAL_ALL_NULL) {
                const uint32_t vbytes =
                    (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
                if (job.in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) {
                    s_status = 1u;
                    (void)atomicOr(d_err, 1u);
                } else {
                    TzdbInnerVarcharConstHeader ch{};
                    __builtin_memcpy(&ch, inner_base + job.in_off, sizeof(ch));
                    if (ch.num_rows != job.row_count ||
                        static_cast<uint64_t>(sizeof(ch)) + static_cast<uint64_t>(ch.str_len) +
                                static_cast<uint64_t>(vbytes) >
                            static_cast<uint64_t>(job.in_len)) {
                        s_status = 1u;
                        (void)atomicOr(d_err, 1u);
                    } else if ((job.flags & 0x100u) != 0u &&
                               (2u != job.dict_entries || ch.str_len != job.bytes_len)) {
                        s_status = 2u;
                        (void)atomicOr(d_err, 2u);
                    } else {
                        s_str_len = ch.str_len;
                    }
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
        uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
        uint32_t *rg_ends = d_ends + job.dict_ends_off;
        uint32_t *rg_codes = d_codes ? (d_codes + job.codes_off) : nullptr;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;
        uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
        uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;

        if (s_local_tile == 0u) {
            const uint32_t slen = s_str_len;
            const uint8_t *str_src =
                (vmode != TZDB_VAL_ALL_NULL)
                    ? (inner_base + job.in_off + sizeof(TzdbInnerVarcharConstHeader))
                    : nullptr;
            if (tx == 0u) {
                rg_ends[0] = 0u;
                if (rg_hash) rg_hash[0] = 0ULL;
                if (rg_len) rg_len[0] = 0xFFFFu;
                if (vmode != TZDB_VAL_ALL_NULL) {
                    rg_ends[1] = slen;
                    if (rg_hash) rg_hash[1] = (slen > 0u) ? DevHashBytes64(str_src, slen) : 0ULL;
                    if (rg_len) rg_len[1] = DevEncodeVNativeLen(slen);
                    if (d_vmeta_out != nullptr) {
                        d_vmeta_out[job.orig_idx].empty_code =
                            (slen == 0u) ? 1u : static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
                        d_vmeta_out[job.orig_idx].has_null =
                            (vmode == TZDB_VAL_BITMASK) ? 1u : 0u;
                        d_vmeta_out[job.orig_idx].bit_width = 1u;
                        d_vmeta_out[job.orig_idx]._pad = 0u;
                    }
                } else if (d_vmeta_out != nullptr) {
                    d_vmeta_out[job.orig_idx].empty_code = static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
                    d_vmeta_out[job.orig_idx].has_null = (job.row_count > 0u) ? 1u : 0u;
                    d_vmeta_out[job.orig_idx].bit_width = 0u;
                    d_vmeta_out[job.orig_idx]._pad = 0u;
                }
            }
            if (vmode != TZDB_VAL_ALL_NULL && slen > 0u) {
                for (uint32_t k = tx; k < slen; k += kBlockThreads) {
                    rg_bytes[k] = str_src[k];
                }
            }
        }

        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint32_t vbytes =
            (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
        const uint8_t *vptr =
            (vmode == TZDB_VAL_BITMASK) ? (inner_base + job.in_off + (job.in_len - vbytes)) : nullptr;

        uint32_t c0 = 0u, c1 = 0u;
        for (uint32_t r = r_begin + tx; r < r_end; r += kBlockThreads) {
            uint32_t code = 1u;
            if (vmode == TZDB_VAL_ALL_NULL) {
                code = 0u;
            } else if (vmode == TZDB_VAL_BITMASK && vptr != nullptr) {
                code = DevValidBitBytes(vptr, r) ? 1u : 0u;
            }
            if (!bitpacked || dst_bw >= 32u) {
                if (rg_codes) rg_codes[r] = code;
            } else if (pack_smem) {
                s_codes[r - r_begin] = code;
            }
            if (code == 0u) ++c0;
            else ++c1;
        }

        if (pack_smem) {
            __syncthreads();
            if (rg_codes) {
                DevPackTile1024ToBitpacked(
                    s_codes, r_end - r_begin, dst_bw, tx,
                    rg_codes + static_cast<size_t>(s_local_tile) * 32u * static_cast<size_t>(dst_bw));
            }
        }

        if (rg_weights != nullptr) {
            s_cnt0[tx] = c0;
            s_cnt1[tx] = c1;
            __syncthreads();
            for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
                if (tx < stride) {
                    s_cnt0[tx] += s_cnt0[tx + stride];
                    s_cnt1[tx] += s_cnt1[tx + stride];
                }
                __syncthreads();
            }
            if (tx == 0u) {
                if (s_cnt0[0] != 0u) (void)atomicAdd(&rg_weights[0], s_cnt0[0]);
                if (s_cnt1[0] != 0u && vmode != TZDB_VAL_ALL_NULL) {
                    (void)atomicAdd(&rg_weights[1], s_cnt1[0]);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharRawKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                            uint32_t total_row_tiles, const uint8_t *inner_base,
                                            uint8_t *d_bytes, uint32_t *d_ends, uint32_t *d_codes,
                                            uint32_t *d_weights, uint64_t *d_hash, uint16_t *d_len,
                                            VarcharBatchMetaOut *d_vmeta_out, uint32_t *d_err) {
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_total_bytes;
    __shared__ uint32_t s_status;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
            const uint32_t vbytes =
                (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
            s_status = 0u;
            s_total_bytes = 0u;
            if (job.in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) {
                s_status = 1u;
                (void)atomicOr(d_err, 1u);
            } else {
                TzdbInnerVarcharRawHeader rh{};
                __builtin_memcpy(&rh, inner_base + job.in_off, sizeof(rh));
                const uint64_t need = static_cast<uint64_t>(sizeof(rh)) +
                                      (static_cast<uint64_t>(job.row_count) + 1ULL) * 4ULL +
                                      static_cast<uint64_t>(rh.total_bytes);
                if (rh.num_rows != job.row_count ||
                    need + static_cast<uint64_t>(vbytes) > static_cast<uint64_t>(job.in_len)) {
                    s_status = 1u;
                    (void)atomicOr(d_err, 1u);
                } else if ((job.flags & 0x100u) != 0u &&
                           ((job.row_count + 1u) != job.dict_entries ||
                            rh.total_bytes != job.bytes_len)) {
                    s_status = 2u;
                    (void)atomicOr(d_err, 2u);
                } else {
                    s_total_bytes = rh.total_bytes;
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
        const uint32_t total_bytes = s_total_bytes;
        const uint8_t *d_in = inner_base + job.in_off;
        const uint8_t *offs_bytes = d_in + sizeof(TzdbInnerVarcharRawHeader);
        const uint8_t *raw_bytes =
            offs_bytes + (static_cast<size_t>(job.row_count) + 1u) * sizeof(uint32_t);
        const uint32_t vbytes =
            (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
        const uint8_t *vptr = (vmode == TZDB_VAL_BITMASK) ? (d_in + (job.in_len - vbytes)) : nullptr;

        uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
        uint32_t *rg_ends = d_ends + job.dict_ends_off;
        uint32_t *rg_codes = d_codes ? (d_codes + job.codes_off) : nullptr;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;
        uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
        uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;

        if (s_local_tile == 0u && tx == 0u) {
            rg_ends[0] = 0u;
            if (rg_hash) rg_hash[0] = 0ULL;
            if (rg_len) rg_len[0] = 0xFFFFu;
            if (d_vmeta_out != nullptr) {
                d_vmeta_out[job.orig_idx].empty_code = static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
                d_vmeta_out[job.orig_idx].has_null = (vmode == TZDB_VAL_BITMASK) ? 1u : 0u;
                d_vmeta_out[job.orig_idx].bit_width = DevBitsRequiredU32(job.row_count);
                d_vmeta_out[job.orig_idx]._pad = 0u;
            }
        }

        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        for (uint32_t r = r_begin + tx; r < r_end; r += kBlockThreads) {
            const uint32_t off0 = DevReadU32Le(offs_bytes + static_cast<size_t>(r) * 4u);
            const uint32_t off1 = DevReadU32Le(offs_bytes + static_cast<size_t>(r + 1u) * 4u);
            if (off0 > off1 || off1 > total_bytes) {
                if (pack_smem) s_codes[r - r_begin] = 0u;
                (void)atomicOr(d_err, 1u);
                continue;
            }
            const uint32_t len = off1 - off0;
            const uint32_t e = r + 1u;
            rg_ends[e] = off1;
            uint8_t *dst_ptr = nullptr;
            if (len > 0u) {
                dst_ptr = rg_bytes + (total_bytes - off1);
                for (uint32_t k = 0u; k < len; ++k) dst_ptr[k] = raw_bytes[off0 + k];
            }
            if (rg_hash) rg_hash[e] = (len > 0u) ? DevHashBytes64(dst_ptr, len) : 0ULL;
            if (rg_len) rg_len[e] = DevEncodeVNativeLen(len);
            bool valid = true;
            if (vmode == TZDB_VAL_ALL_NULL) valid = false;
            else if (vmode == TZDB_VAL_BITMASK && vptr != nullptr) valid = DevValidBitBytes(vptr, r);
            const uint32_t code = valid ? e : 0u;
            if (!bitpacked || dst_bw >= 32u) {
                if (rg_codes) rg_codes[r] = code;
            } else if (pack_smem) {
                s_codes[r - r_begin] = code;
            }
            if (rg_weights) (void)atomicAdd(&rg_weights[code], 1u);
        }
        if (pack_smem) {
            __syncthreads();
            if (rg_codes) {
                DevPackTile1024ToBitpacked(
                    s_codes, r_end - r_begin, dst_bw, tx,
                    rg_codes + static_cast<size_t>(s_local_tile) * 32u * static_cast<size_t>(dst_bw));
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharFcDictGroupsKernel(
    const VarcharBatchJob *jobs, uint32_t num_jobs, uint32_t total_group_tiles,
    const uint8_t *inner_base, uint8_t *d_bytes, uint32_t *d_ends, uint64_t *d_hash,
    uint16_t *d_len, VarcharBatchMetaOut *d_vmeta_out, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ TzdbInnerVarcharFcDictHeader s_fh;
    __shared__ uint32_t s_ng;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_group_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindVarcharJobByGroupTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            s_status = 0u;
            s_ng = 0u;
            if (job.in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                s_status = 1u;
                (void)atomicOr(d_err, 1u);
            } else {
                TzdbInnerVarcharFcDictHeader fh{};
                __builtin_memcpy(&fh, inner_base + job.in_off, sizeof(fh));
                if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                    s_status = 1u;
                    (void)atomicOr(d_err, 1u);
                } else {
                    const uint32_t ng =
                        (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t fc_pad = (static_cast<uint64_t>(fh.fc_stream_bytes) + 3ULL) & ~3ULL;
                    const uint64_t need = static_cast<uint64_t>(sizeof(fh)) +
                                          static_cast<uint64_t>(ng) * 8ULL + fc_pad +
                                          static_cast<uint64_t>(fh.codes_bytes);
                    if (need > static_cast<uint64_t>(job.in_len) ||
                        fh.codes_bytes < DevBitpackBytesU32(job.row_count, fh.bit_width)) {
                        s_status = 1u;
                        (void)atomicOr(d_err, 1u);
                    } else if ((job.flags & 0x100u) != 0u &&
                               (fh.dict_entries != job.dict_entries ||
                                fh.total_dict_bytes != job.bytes_len ||
                                fh.restart_interval != TZDB_FC_RESTART_INTERVAL)) {
                        s_status = 2u;
                        (void)atomicOr(d_err, 2u);
                    } else {
                        s_fh = fh;
                        s_ng = ng;
                        if (s_local_tile == 0u && d_vmeta_out != nullptr) {
                            d_vmeta_out[job.orig_idx].empty_code = fh.empty_code;
                            d_vmeta_out[job.orig_idx].has_null = fh.has_null;
                            d_vmeta_out[job.orig_idx].bit_width = fh.bit_width;
                            d_vmeta_out[job.orig_idx]._pad = 0u;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const uint32_t g = s_local_tile * kBlockThreads + tid;
        if (g < s_ng) {
            const VarcharBatchJob job = jobs[s_job_idx];
            const TzdbInnerVarcharFcDictHeader fh = s_fh;
            const uint8_t *d_in = inner_base + job.in_off;
            const size_t off_ro = sizeof(fh);
            const size_t off_roo = off_ro + static_cast<size_t>(s_ng) * 4u;
            const size_t off_fc = off_roo + static_cast<size_t>(s_ng) * 4u;
            uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
            uint32_t *rg_ends = d_ends + job.dict_ends_off;
            uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
            uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;
            DevDecodeFcGroup(d_in + off_fc, fh.fc_stream_bytes, d_in + off_ro, d_in + off_roo, g,
                             fh.dict_entries, fh.total_dict_bytes, fh.restart_interval, rg_bytes,
                             rg_ends, rg_hash, rg_len, d_err);
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharFcCodesKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_row_tiles, const uint8_t *inner_base,
                                                uint32_t *d_codes, uint32_t *d_weights,
                                                uint32_t *d_err) {
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_hist[kBlockThreads];
    __shared__ uint32_t s_hot_cnt[kBlockThreads];
    __shared__ uint32_t s_hot_code;
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_bit_width;
    __shared__ uint32_t s_dict_entries;
    __shared__ uint64_t s_off_codes;
    __shared__ uint32_t s_status;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            s_status = 0u;
            s_hot_code = 0xFFFFFFFFu;
            if (job.in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                s_status = 1u;
            } else {
                TzdbInnerVarcharFcDictHeader fh{};
                __builtin_memcpy(&fh, inner_base + job.in_off, sizeof(fh));
                if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                    s_status = 1u;
                } else {
                    const uint32_t ng =
                        (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t fc_pad = (static_cast<uint64_t>(fh.fc_stream_bytes) + 3ULL) & ~3ULL;
                    const uint64_t off_codes = static_cast<uint64_t>(sizeof(fh)) +
                                               static_cast<uint64_t>(ng) * 8ULL + fc_pad;
                    if (off_codes + static_cast<uint64_t>(fh.codes_bytes) >
                            static_cast<uint64_t>(job.in_len) ||
                        fh.codes_bytes < DevBitpackBytesU32(job.row_count, fh.bit_width)) {
                        s_status = 1u;
                    } else if ((job.flags & 0x100u) != 0u &&
                               (fh.dict_entries != job.dict_entries ||
                                fh.total_dict_bytes != job.bytes_len ||
                                fh.restart_interval != TZDB_FC_RESTART_INTERVAL)) {
                        s_status = 2u;
                    } else {
                        s_bit_width = fh.bit_width;
                        s_dict_entries = fh.dict_entries;
                        s_off_codes = off_codes;
                    }
                }
            }
        }
        if (d_weights != nullptr) {
            s_hist[tx] = 0u;
            s_hot_cnt[tx] = 0u;
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint8_t *packed_codes = inner_base + job.in_off + s_off_codes;
        const uint32_t bw = s_bit_width;
        const uint32_t dict_entries = s_dict_entries;
        uint32_t *rg_codes = d_codes + job.codes_off;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;

        uint32_t c_reg[4];
        bool v_reg[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t local = tx + k * kBlockThreads;
            const uint32_t r = r_begin + local;
            if (r < r_end) {
                const uint32_t code = DevUnpackU32(packed_codes, r, bw);
                if (code >= dict_entries) {
                    (void)atomicOr(d_err, 1u);
                    v_reg[k] = false;
                    c_reg[k] = 0u;
                    if (pack_smem) s_codes[local] = 0u;
                } else {
                    if (!bitpacked || dst_bw >= 32u) {
                        rg_codes[r] = code;
                    } else if (pack_smem) {
                        s_codes[local] = code;
                    }
                    v_reg[k] = true;
                    c_reg[k] = code;
                    if (k == 0u && tx == 0u) s_hot_code = code;
                }
            } else {
                v_reg[k] = false;
                c_reg[k] = 0u;
            }
        }

        if (pack_smem || rg_weights != nullptr) {
            __syncthreads();
        }
        if (pack_smem) {
            DevPackTile1024ToBitpacked(
                s_codes, r_end - r_begin, dst_bw, tx,
                rg_codes + static_cast<size_t>(s_local_tile) * 32u * static_cast<size_t>(dst_bw));
        }

        if (rg_weights != nullptr) {
            const uint32_t hot = s_hot_code;
            uint32_t local_hot = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (v_reg[k]) {
                    const uint32_t code = c_reg[k];
                    if (code == hot) {
                        ++local_hot;
                    } else if (code < kBlockThreads) {
                        (void)atomicAdd(&s_hist[code], 1u);
                    } else {
                        (void)atomicAdd(&rg_weights[code], 1u);
                    }
                }
            }
            s_hot_cnt[tx] = local_hot;
            __syncthreads();

            for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
                if (tx < stride) {
                    s_hot_cnt[tx] += s_hot_cnt[tx + stride];
                }
                __syncthreads();
            }
            if (tx == 0u && hot < dict_entries && s_hot_cnt[0] != 0u) {
                (void)atomicAdd(&rg_weights[hot], s_hot_cnt[0]);
            }
            if (tx < dict_entries && s_hist[tx] != 0u) {
                (void)atomicAdd(&rg_weights[tx], s_hist[tx]);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// CPU Reference Decompression Helpers (Zero GPU Dependency)
// ============================================================================

inline uint16_t CpuReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) |
                                 (static_cast<uint32_t>(p[1]) << 8u));
}

int32_t CpuDecodeSnappy(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    uint32_t sp = 0u;
    uint32_t dp = 0u;
    uint32_t declared = 0u;
    uint32_t shift = 0u;
    bool ok_var = false;
    while (sp < src_len && shift <= 28u) {
        const uint8_t b = src[sp++];
        if (shift == 28u && (b & 0xF0u) != 0u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        declared |= static_cast<uint32_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            ok_var = true;
            break;
        }
        shift += 7u;
    }
    if (!ok_var || declared < dst_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    if (declared > dst_len) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;

    while (sp < src_len) {
        const uint8_t tag = src[sp++];
        const uint32_t tt = tag & 3u;
        if (tt == 0u) {
            const uint32_t code = tag >> 2u;
            uint64_t lit = 0u;
            if (code < 60u) {
                lit = code + 1u;
            } else {
                const uint32_t extra = code - 59u;
                if (extra > src_len - sp) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                for (uint32_t i = 0u; i < extra; ++i) {
                    lit |= static_cast<uint64_t>(src[sp++]) << (i * 8u);
                }
                lit += 1u;
            }
            if (lit > static_cast<uint64_t>(src_len - sp)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            if (lit > static_cast<uint64_t>(dst_len - dp)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            std::memcpy(dst + dp, src + sp, static_cast<size_t>(lit));
            sp += static_cast<uint32_t>(lit);
            dp += static_cast<uint32_t>(lit);
        } else {
            uint32_t clen = 0u;
            uint32_t off = 0u;
            if (tt == 1u) {
                if (sp >= src_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                clen = ((tag >> 2u) & 7u) + 4u;
                off = (static_cast<uint32_t>(tag & 0xE0u) << 3u) | src[sp++];
            } else if (tt == 2u) {
                if (src_len - sp < 2u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                clen = (tag >> 2u) + 1u;
                off = CpuReadU16Le(src + sp);
                sp += 2u;
            } else {
                if (src_len - sp < 4u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                clen = (tag >> 2u) + 1u;
                off = tzdb_read_u32_le(src + sp);
                sp += 4u;
            }
            if (off == 0u || off > dp) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            if (clen > dst_len - dp) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            const uint32_t csrc = dp - off;
            for (uint32_t k = 0u; k < clen; ++k) dst[dp + k] = dst[csrc + k];
            dp += clen;
        }
    }
    return (sp == src_len && dp == dst_len) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
}

int32_t CpuDecodeLz4Raw(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    uint32_t sp = 0u;
    uint32_t dp = 0u;
    while (sp < src_len) {
        const uint8_t tok = src[sp++];
        uint64_t lit = tok >> 4u;
        if (lit == 15u) {
            for (;;) {
                if (sp >= src_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                lit += ex;
                if (lit > static_cast<uint64_t>(src_len - sp)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                if (ex != 255u) break;
            }
        }
        if (lit > static_cast<uint64_t>(src_len - sp)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        if (lit > static_cast<uint64_t>(dst_len - dp)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        if (lit > 0u) {
            std::memcpy(dst + dp, src + sp, static_cast<size_t>(lit));
            sp += static_cast<uint32_t>(lit);
            dp += static_cast<uint32_t>(lit);
        }
        if (sp == src_len) break;
        if (src_len - sp < 2u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t off = CpuReadU16Le(src + sp);
        sp += 2u;
        if (off == 0u || off > dp) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        uint64_t mlen = static_cast<uint64_t>(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            for (;;) {
                if (sp >= src_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                mlen += ex;
                if (mlen > static_cast<uint64_t>(dst_len - dp)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                if (ex != 255u) break;
            }
        }
        if (mlen > static_cast<uint64_t>(dst_len - dp)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        const uint32_t msrc = dp - off;
        for (uint32_t k = 0u; k < static_cast<uint32_t>(mlen); ++k) dst[dp + k] = dst[msrc + k];
        dp += static_cast<uint32_t>(mlen);
    }
    return (sp == src_len && dp == dst_len) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
}

int32_t CpuDecodeRans32(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    if (dst_len == 0u) {
        return (src_len == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    if (src_len < TZDB_RANS32_HEADER_BYTES) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    const uint32_t raw_size = tzdb_read_u32_le(src);
    if (raw_size > dst_len) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
    if (raw_size < dst_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;

    uint16_t freq[256];
    uint16_t cdf[257];
    uint8_t sym_lut[TZDB_RANS32_M];
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        freq[s] = CpuReadU16Le(src + 4u + (s << 1u));
        cdf[s] = static_cast<uint16_t>(acc);
        for (uint32_t k = 0u; k < freq[s] && (acc + k) < TZDB_RANS32_M; ++k) {
            sym_lut[acc + k] = static_cast<uint8_t>(s);
        }
        acc += freq[s];
    }
    cdf[256] = static_cast<uint16_t>(acc);
    if (acc != TZDB_RANS32_M) return TQEX_CODEC_ERR_CORRUPT_INPUT;

    uint32_t states[TZDB_RANS32_LANES];
    uint32_t lane_off[TZDB_RANS32_LANES + 1u];
    uint64_t total_words = 0ULL;
    for (uint32_t k = 0u; k < TZDB_RANS32_LANES; ++k) {
        states[k] = tzdb_read_u32_le(src + 516u + (k << 2u));
        if (states[k] < TZDB_RANS32_L) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t cnt = tzdb_read_u32_le(src + 644u + (k << 2u));
        if (total_words > 0xFFFFFFFFULL - cnt) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        lane_off[k] = static_cast<uint32_t>(total_words);
        total_words += cnt;
    }
    lane_off[TZDB_RANS32_LANES] = static_cast<uint32_t>(total_words);
    if (static_cast<uint64_t>(TZDB_RANS32_HEADER_BYTES) + (total_words << 1u) !=
        static_cast<uint64_t>(src_len)) {
        return TQEX_CODEC_ERR_CORRUPT_INPUT;
    }

    const uint8_t *words_base = src + TZDB_RANS32_HEADER_BYTES;
    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        uint32_t st = states[lane];
        uint32_t wpos = lane_off[lane];
        const uint32_t wend = lane_off[lane + 1u];
        for (uint32_t pos = lane; pos < dst_len; pos += TZDB_RANS32_LANES) {
            const uint32_t slot = st & (TZDB_RANS32_M - 1u);
            const uint8_t sym = sym_lut[slot];
            dst[pos] = sym;
            st = static_cast<uint32_t>(freq[sym]) * (st >> TZDB_RANS32_LOG_M) +
                 (slot - static_cast<uint32_t>(cdf[sym]));
            if (st < TZDB_RANS32_L) {
                if (wpos >= wend) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t w = CpuReadU16Le(words_base + (wpos << 1u));
                ++wpos;
                st = (st << 16u) | w;
            }
        }
        if (st != TZDB_RANS32_L || wpos != wend) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    return TQEX_CODEC_OK;
}

inline void CpuWriteValidMask(uint64_t *dst_valid_bits, uint32_t row_count, uint8_t validity_mode,
                              const uint8_t *src_valid_bytes) {
    if (!dst_valid_bits || row_count == 0u) return;
    const uint32_t words = (row_count + 63u) / 64u;
    if (validity_mode == TZDB_VAL_ALL_VALID) {
        for (uint32_t w = 0u; w < words; ++w) dst_valid_bits[w] = 0xFFFFFFFFFFFFFFFFULL;
        const uint32_t tail = row_count & 63u;
        if (tail != 0u) dst_valid_bits[words - 1u] = (1ULL << tail) - 1ULL;
    } else if (validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
    } else if (src_valid_bytes != nullptr) {
        std::memcpy(dst_valid_bits, src_valid_bytes, static_cast<size_t>(words) * 8u);
    }
}

} // namespace
} // namespace tqex_tzdb_internal

// ============================================================================
// Exported C API Implementation: GPU `.tzdb` Encoders & Decoders
// ============================================================================

extern "C" int32_t tqex_gpu_tzdb_compress_outer_blob_v1(const uint8_t *src_host,
                                                        uint32_t src_bytes,
                                                        uint32_t outer_codec_pref,
                                                        void *stream_opaque,
                                                        uint8_t *dst_host,
                                                        size_t dst_cap,
                                                        uint8_t *out_outer_codec,
                                                        uint32_t *out_compressed_bytes) {
    using namespace tqex_tzdb_internal;
    if ((src_bytes > 0u && src_host == nullptr) || !out_outer_codec || !out_compressed_bytes) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (src_bytes == 0u) {
        *out_outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        *out_compressed_bytes = 0u;
        return TQEX_CODEC_OK;
    }
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TQEX_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TQEX_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    if (!ws.d_in.Ensure(src_bytes)) return TQEX_CODEC_ERR_DEVICE;
    if (hipMemcpyAsync(ws.d_in.ptr, src_host, src_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    std::vector<OuterChunkSlice> slices = {OuterChunkSlice{0u, src_bytes, 0xFFu}};
    std::vector<uint8_t> h_out;
    std::vector<OuterChunkResult> results;
    const int32_t rc = CompressOuterChunksFromDevice(ws.d_in.ptr, src_bytes, slices,
                                                     outer_codec_pref, stream, ws, h_out, results);
    if (rc != TQEX_CODEC_OK) return rc;
    lease.ClearStreamDirty();

    *out_outer_codec = results[0].outer_codec;
    *out_compressed_bytes = results[0].compressed_bytes;
    if (dst_host == nullptr || dst_cap < results[0].compressed_bytes) {
        return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
    }
    if (results[0].compressed_bytes > 0u) {
        std::memcpy(dst_host, h_out.data(), results[0].compressed_bytes);
    }
    return TQEX_CODEC_OK;
}

extern "C" int32_t tqex_gpu_tzdb_encode_fixed_batch_v1(const TzdbFixedEncodeInput *rgs,
                                                       uint32_t num_rgs,
                                                       uint32_t outer_codec_pref,
                                                       uint32_t io_flags,
                                                       void *stream_opaque,
                                                       uint8_t *dst_buf,
                                                       size_t dst_cap,
                                                       TzdbChunkDesc *out_chunk_descs,
                                                       size_t *out_total_bytes) {
    using namespace tqex_tzdb_internal;

    if ((io_flags & ~kValidIoFlags) != 0u) return TQEX_CODEC_ERR_INVALID_ARG;
    if (out_total_bytes) *out_total_bytes = 0u;
    if (num_rgs == 0u) return TQEX_CODEC_OK;
    if (!rgs || !out_chunk_descs) return TQEX_CODEC_ERR_INVALID_ARG;

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const uint32_t eb = rgs[i].elem_bytes;
        if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (rgs[i].row_count > 0u && rgs[i].data == nullptr) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        if (rgs[i].has_null && rgs[i].row_count > 0u && rgs[i].valid_bits == nullptr) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
    }

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TQEX_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TQEX_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    const bool src_is_device = (io_flags & TQEX_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TQEX_CODEC_FLAG_DST_DEVICE) != 0u;

    auto read_host_u64 = [](const void *data, uint32_t elem_bytes, uint32_t row_idx,
                            bool sign_ext) -> uint64_t {
        const uint8_t *p =
            reinterpret_cast<const uint8_t *>(data) + static_cast<size_t>(row_idx) * elem_bytes;
        if (elem_bytes == 1u) {
            return sign_ext
                       ? static_cast<uint64_t>(static_cast<int64_t>(*reinterpret_cast<const int8_t *>(p)))
                       : static_cast<uint64_t>(p[0]);
        }
        if (elem_bytes == 2u) {
            uint16_t v = 0u;
            std::memcpy(&v, p, 2u);
            return sign_ext
                       ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)))
                       : static_cast<uint64_t>(v);
        }
        if (elem_bytes == 4u) {
            uint32_t v = 0u;
            std::memcpy(&v, p, 4u);
            return sign_ext
                       ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                       : static_cast<uint64_t>(v);
        }
        uint64_t v = 0ULL;
        std::memcpy(&v, p, 8u);
        return v;
    };

    // Step 1A: Coalesce all host-resident RG inputs into ONE contiguous device arena (single H2D).
    std::vector<const uint8_t *> d_data_ptrs(num_rgs, nullptr);
    std::vector<const uint64_t *> d_valid_ptrs(num_rgs, nullptr);
    std::vector<size_t> in_offsets(num_rgs, 0u);
    std::vector<size_t> valid_word_offsets(num_rgs, 0u);
    size_t total_in_bytes = 0u;
    size_t total_valid_words = 0u;

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        if (rg.row_count == 0u) continue;
        if (src_is_device) {
            d_data_ptrs[i] = reinterpret_cast<const uint8_t *>(rg.data);
            d_valid_ptrs[i] = rg.has_null ? rg.valid_bits : nullptr;
        } else {
            in_offsets[i] = total_in_bytes;
            total_in_bytes += AlignUp64(static_cast<size_t>(rg.row_count) * rg.elem_bytes);
            if (rg.has_null) {
                valid_word_offsets[i] = total_valid_words;
                const size_t vwords = static_cast<size_t>(tzdb_valid_bitmask_bytes(rg.row_count)) / 8u;
                total_valid_words += (vwords + 7u) & ~static_cast<size_t>(7u);
            }
        }
    }

    if (!src_is_device) {
        if (total_in_bytes > 0u) {
            if (!ws.d_in.Ensure(total_in_bytes)) return TQEX_CODEC_ERR_DEVICE;
            if (total_in_bytes <= kMaxPinnedStageBytes && ws.h_pinned_in.Ensure(total_in_bytes)) {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u) continue;
                    const size_t db = static_cast<size_t>(rgs[i].row_count) * rgs[i].elem_bytes;
                    std::memcpy(ws.h_pinned_in.ptr + in_offsets[i], rgs[i].data, db);
                }
                if (hipMemcpyAsync(ws.d_in.ptr, ws.h_pinned_in.ptr, total_in_bytes,
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TQEX_CODEC_ERR_DEVICE;
                }
            } else {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u) continue;
                    const size_t db = static_cast<size_t>(rgs[i].row_count) * rgs[i].elem_bytes;
                    if (hipMemcpyAsync(ws.d_in.ptr + in_offsets[i], rgs[i].data, db,
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return TQEX_CODEC_ERR_DEVICE;
                    }
                }
            }
            lease.MarkStreamDirty();
            for (uint32_t i = 0u; i < num_rgs; ++i) {
                if (rgs[i].row_count > 0u) {
                    d_data_ptrs[i] = ws.d_in.ptr + in_offsets[i];
                }
            }
        }
        if (total_valid_words > 0u) {
            const size_t total_valid_bytes = total_valid_words * sizeof(uint64_t);
            if (!ws.d_valid.Ensure(total_valid_words)) return TQEX_CODEC_ERR_DEVICE;
            if (total_valid_bytes <= kMaxPinnedStageBytes &&
                ws.h_pinned_valid.Ensure(total_valid_bytes)) {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u || !rgs[i].has_null) continue;
                    const size_t vb = static_cast<size_t>(tzdb_valid_bitmask_bytes(rgs[i].row_count));
                    std::memcpy(ws.h_pinned_valid.ptr + valid_word_offsets[i] * sizeof(uint64_t),
                                rgs[i].valid_bits, vb);
                }
                if (hipMemcpyAsync(ws.d_valid.ptr, ws.h_pinned_valid.ptr, total_valid_bytes,
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TQEX_CODEC_ERR_DEVICE;
                }
            } else {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u || !rgs[i].has_null) continue;
                    const size_t vb = static_cast<size_t>(tzdb_valid_bitmask_bytes(rgs[i].row_count));
                    if (hipMemcpyAsync(ws.d_valid.ptr + valid_word_offsets[i], rgs[i].valid_bits,
                                       vb, hipMemcpyHostToDevice, stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return TQEX_CODEC_ERR_DEVICE;
                    }
                }
            }
            lease.MarkStreamDirty();
            for (uint32_t i = 0u; i < num_rgs; ++i) {
                if (rgs[i].row_count > 0u && rgs[i].has_null) {
                    d_valid_ptrs[i] = ws.d_valid.ptr + valid_word_offsets[i];
                }
            }
        }
    }

    // Step 1B: Launch ALL `num_rgs` block-reduced fixed analyses back-to-back with ZERO per-RG syncs!
    const size_t stats_bytes = static_cast<size_t>(num_rgs) * sizeof(FixedRgStatsDev);
    if (!ws.d_stats.Ensure(num_rgs) || !ws.h_pinned.Ensure(stats_bytes)) {
        return TQEX_CODEC_ERR_DEVICE;
    }
    auto *h_stats_pinned = reinterpret_cast<FixedRgStatsDev *>(ws.h_pinned.ptr);
    bool any_nonempty_rg = false;
    for (uint32_t i = 0u; i < num_rgs; ++i) {
        FixedRgStatsDev &st = h_stats_pinned[i];
        std::memset(&st, 0, sizeof(st));
        st.min_i64 = INT64_MAX;
        st.max_i64 = INT64_MIN;
        st.min_u64 = UINT64_MAX;
        st.max_u64 = 0ULL;
        st.min_f64 = std::numeric_limits<double>::infinity();
        st.max_f64 = -std::numeric_limits<double>::infinity();
        st.min_delta = INT64_MAX;
        st.max_delta = INT64_MIN;
        st.first_valid_row = UINT32_MAX;
        st.hugeint_fits_i64 = (rgs[i].elem_bytes == 16u) ? 1u : 0u;
        if (rgs[i].row_count > 0u) any_nonempty_rg = true;
    }

    std::vector<bool> ran_const_kernel(num_rgs, false);
    std::vector<FixedRgStatsDev> h_stats(num_rgs);

    if (any_nonempty_rg) {
        if (hipMemcpyAsync(ws.d_stats.ptr, h_stats_pinned, stats_bytes, hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();

        for (uint32_t i = 0u; i < num_rgs; ++i) {
            const TzdbFixedEncodeInput &rg = rgs[i];
            if (rg.row_count == 0u) continue;
            const uint32_t raw_blocks = (rg.row_count + kBlockThreads - 1u) / kBlockThreads;
            const uint32_t analyze_blocks = std::min<uint32_t>(raw_blocks, 256u);
            AnalyzeFixedRgKernel<<<analyze_blocks, kBlockThreads, 0, stream>>>(
                d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                rg.is_floating, rg.has_null, ws.d_stats.ptr + i);
            if ((rg.is_floating || rg.elem_bytes == 16u) && (rg.has_null || src_is_device)) {
                ran_const_kernel[i] = true;
                CheckFixedConstantKernel<<<raw_blocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.has_null,
                    ws.d_stats.ptr + i);
            }
        }
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_stats_pinned, ws.d_stats.ptr, stats_bytes, hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();
        std::memcpy(h_stats.data(), h_stats_pinned, stats_bytes);
    }

    // Step 1C: Populate ZoneMaps, price non-dict inner codecs, and collect DICT_BP candidates.
    struct FixedPlan {
        uint8_t inner_codec = TZDB_INNER_RAW_FIXED;
        uint8_t validity_mode = TZDB_VAL_ALL_VALID;
        uint32_t inner_data_bytes = 0u;
        uint32_t inner_total_bytes = 0u;
        uint32_t bit_width = 0u;
        uint32_t num_runs = 0u;
        uint32_t num_dict = 0u;
        uint32_t sentinel_code = 0u;
        int32_t dict_gpu_slot = -1;
        uint64_t base_val = 0ULL;
        uint64_t first_val = 0ULL;
        uint64_t min_delta = 0ULL;
        uint64_t const_lo = 0ULL;
        uint64_t const_hi = 0ULL;
        std::vector<uint64_t> dict_vals;
    };

    std::vector<FixedPlan> plans(num_rgs);
    std::vector<uint64_t> best_sizes(num_rgs, UINT64_MAX);
    std::vector<uint32_t> dict_cands;
    dict_cands.reserve(num_rgs);

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        TzdbChunkDesc &cd = out_chunk_descs[i];
        std::memset(&cd, 0, sizeof(cd));
        cd.row_start = rg.row_start;
        cd.row_count = rg.row_count;
        cd.zone_map.is_floating = rg.is_floating ? 1u : 0u;
        cd.zone_map.is_unsigned =
            (!rg.is_signed && !rg.is_floating && rg.elem_bytes <= 8u) ? 1u : 0u;

        if (rg.row_count == 0u) {
            plans[i].inner_codec = TZDB_INNER_RAW_FIXED;
            plans[i].validity_mode = TZDB_VAL_ALL_VALID;
            plans[i].inner_data_bytes = sizeof(TzdbInnerRawFixedHeader);
            plans[i].inner_total_bytes = sizeof(TzdbInnerRawFixedHeader);
            best_sizes[i] = sizeof(TzdbInnerRawFixedHeader);
            continue;
        }

        const FixedRgStatsDev &h_st = h_stats[i];
        const size_t data_bytes = static_cast<size_t>(rg.row_count) * rg.elem_bytes;

        cd.zone_map.null_count = h_st.null_count;
        cd.zone_map.bloom64 = h_st.bloom64;
        if (h_st.null_count == rg.row_count || h_st.has_valid == 0u) {
            cd.zone_map.has_min_max = 0u;
            cd.zone_map.distinct_count = 0u;
            plans[i].inner_codec = TZDB_INNER_CONSTANT;
            plans[i].validity_mode = TZDB_VAL_ALL_NULL;
            plans[i].inner_data_bytes = 0u;
            plans[i].inner_total_bytes = 0u;
            best_sizes[i] = 0u;
            continue;
        }

        if (rg.is_floating) {
            if (h_st.has_nan == 0u) {
                cd.zone_map.has_min_max = 1u;
                cd.zone_map.min_f64 = h_st.min_f64;
                cd.zone_map.max_f64 = h_st.max_f64;
            }
        } else if (rg.elem_bytes == 16u) {
            if (h_st.hugeint_fits_i64 != 0u) {
                cd.zone_map.has_min_max = 1u;
                cd.zone_map.min_i64 = h_st.min_i64;
                cd.zone_map.max_i64 = h_st.max_i64;
            }
        } else if (rg.is_signed) {
            cd.zone_map.has_min_max = 1u;
            cd.zone_map.min_i64 = h_st.min_i64;
            cd.zone_map.max_i64 = h_st.max_i64;
        } else {
            cd.zone_map.has_min_max = 1u;
            std::memcpy(&cd.zone_map.min_i64, &h_st.min_u64, 8u);
            std::memcpy(&cd.zone_map.max_i64, &h_st.max_u64, 8u);
        }

        // Exact constant detection without per-column CheckFixedConstantKernel on integer/non-null cols.
        bool is_const = false;
        uint64_t const_lo = 0ULL;
        uint64_t const_hi = 0ULL;
        if (ran_const_kernel[i]) {
            is_const = (h_st.not_constant == 0u);
            const_lo = h_st.const_lo;
            const_hi = h_st.const_hi;
        } else if (!rg.is_floating && rg.elem_bytes <= 8u) {
            is_const =
                rg.is_signed ? (h_st.min_i64 == h_st.max_i64) : (h_st.min_u64 == h_st.max_u64);
            if (is_const) {
                if (!src_is_device) {
                    const_lo = read_host_u64(rg.data, rg.elem_bytes, h_st.first_valid_row, false);
                } else {
                    const uint64_t raw =
                        rg.is_signed ? static_cast<uint64_t>(h_st.min_i64) : h_st.min_u64;
                    const_lo = (rg.elem_bytes == 8u)
                                   ? raw
                                   : (raw & ((1ULL << (rg.elem_bytes * 8u)) - 1ULL));
                }
            }
        } else {
            // Non-null host-resident float/double/hugeint: num_runs == 1 iff all rows bitwise equal.
            is_const = (h_st.num_runs == 1u);
            if (is_const) {
                const uint8_t *p = reinterpret_cast<const uint8_t *>(rg.data);
                if (rg.elem_bytes == 16u) {
                    std::memcpy(&const_lo, p, 8u);
                    std::memcpy(&const_hi, p + 8u, 8u);
                } else {
                    std::memcpy(&const_lo, p, rg.elem_bytes);
                }
            }
        }

        if (is_const) {
            cd.zone_map.distinct_count = 1u;
        }

        const bool rg_has_nulls = (h_st.null_count > 0u);
        plans[i].validity_mode = rg_has_nulls ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;

        uint64_t best_size = UINT64_MAX;
        uint8_t best_codec = TZDB_INNER_RAW_FIXED;

        auto consider = [&](uint8_t codec, uint64_t data_sz) {
            if (data_sz < best_size) {
                best_size = data_sz;
                best_codec = codec;
            }
        };

        // 1) RAW_FIXED baseline
        consider(TZDB_INNER_RAW_FIXED, sizeof(TzdbInnerRawFixedHeader) + data_bytes);

        // 2) CONSTANT
        if (is_const) {
            consider(TZDB_INNER_CONSTANT, (rg.elem_bytes == 16u) ? 16u : 8u);
            plans[i].const_lo = const_lo;
            plans[i].const_hi = const_hi;
        }

        // 3) RLE
        if (h_st.num_runs > 0u) {
            const uint64_t rle_sz =
                sizeof(TzdbInnerRleHeader) +
                tzdb_align_up_u64(static_cast<uint64_t>(h_st.num_runs) * rg.elem_bytes, 4u) +
                static_cast<uint64_t>(h_st.num_runs) * 4ULL;
            consider(TZDB_INNER_RLE, rle_sz);
            plans[i].num_runs = h_st.num_runs;
        }

        // 4) FOR_BP (integer columns elem_bytes <= 8)
        uint32_t for_bw = 0u;
        uint64_t for_base = 0ULL;
        if (!rg.is_floating && rg.elem_bytes <= 8u) {
            uint64_t range = 0ULL;
            if (rg.is_signed) {
                for_base = static_cast<uint64_t>(h_st.min_i64);
                range = static_cast<uint64_t>(h_st.max_i64) - static_cast<uint64_t>(h_st.min_i64);
            } else {
                for_base = h_st.min_u64;
                range = h_st.max_u64 - h_st.min_u64;
            }
            for_bw = tzdb_bits_required_u64(range);
            const uint64_t for_sz = sizeof(TzdbInnerForBpHeader) +
                                    static_cast<uint64_t>(tzdb_bitpack_bytes_u64(rg.row_count, for_bw));
            consider(TZDB_INNER_FOR_BP, for_sz);
        }

        // 5) DELTA_FOR_BP (non-null integer columns elem_bytes <= 8, row_count >= 2)
        uint32_t delta_bw = 0u;
        uint64_t delta_min = 0ULL;
        if (!rg.is_floating && rg.elem_bytes <= 8u && !rg.has_null && !rg_has_nulls &&
            rg.row_count >= 2u && h_st.delta_overflow == 0u && h_st.min_delta <= h_st.max_delta) {
            delta_min = static_cast<uint64_t>(h_st.min_delta);
            const uint64_t drange =
                static_cast<uint64_t>(h_st.max_delta) - static_cast<uint64_t>(h_st.min_delta);
            delta_bw = tzdb_bits_required_u64(drange);
            const uint64_t dsz =
                sizeof(TzdbInnerDeltaForBpHeader) +
                static_cast<uint64_t>(tzdb_bitpack_bytes_u64(rg.row_count - 1u, delta_bw));
            consider(TZDB_INNER_DELTA_FOR_BP, dsz);
        }

        plans[i].inner_codec = best_codec;
        best_sizes[i] = best_size;
        if (best_codec == TZDB_INNER_FOR_BP) {
            plans[i].bit_width = for_bw;
            plans[i].base_val = for_base;
        } else if (best_codec == TZDB_INNER_DELTA_FOR_BP) {
            plans[i].bit_width = delta_bw;
            plans[i].min_delta = delta_min;
            plans[i].first_val =
                !src_is_device ? read_host_u64(rg.data, rg.elem_bytes, 0u, rg.is_signed != 0u)
                               : h_st.first_val;
        }

        // 6) Queue DICT_BP candidate only when a dictionary could strictly beat `best_size`.
        if (!is_const && rg.row_count > 1u && rg.elem_bytes >= 2u && rg.elem_bytes <= 8u) {
            const uint64_t min_dict_sz =
                sizeof(TzdbInnerDictBpHeader) +
                tzdb_align_up_u64(2ULL * rg.elem_bytes, 4u) +
                static_cast<uint64_t>(tzdb_bitpack_bytes_u32(rg.row_count, 1u));
            if (min_dict_sz < best_size) {
                dict_cands.push_back(i);
            }
        }
    }

    // Step 1D: Batched wait-free DICT_BP probe (up to 32768 unique values per column, 1 sync per wave).
    if (!dict_cands.empty()) {
        const bool single_wave = (dict_cands.size() <= kMaxBatchDictSlots);
        for (size_t w_begin = 0u; w_begin < dict_cands.size(); w_begin += kMaxBatchDictSlots) {
            const size_t w_end = std::min<size_t>(w_begin + kMaxBatchDictSlots, dict_cands.size());
            const uint32_t wn = static_cast<uint32_t>(w_end - w_begin);
            const size_t total_ht_slots = static_cast<size_t>(wn) * kFixedDictHashCap;
            const size_t total_val_slots = static_cast<size_t>(wn) * kFixedDictMaxUnique;
            const size_t meta_bytes = static_cast<size_t>(wn) * sizeof(FixedDictMetaDev);

            if (!ws.d_dict_meta.Ensure(wn) || !ws.d_dict_keys.Ensure(total_ht_slots) ||
                !ws.d_dict_codes.Ensure(total_ht_slots) || !ws.d_dict_vals.Ensure(total_val_slots) ||
                !ws.h_pinned.Ensure(meta_bytes)) {
                return TQEX_CODEC_ERR_DEVICE;
            }
            if (hipMemsetAsync(ws.d_dict_meta.ptr, 0, meta_bytes, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            const uint32_t init_blocks = std::min<uint32_t>(
                static_cast<uint32_t>((total_ht_slots + kBlockThreads - 1u) / kBlockThreads),
                kMaxGridBlocks);
            InitFixedDictKeysKernel<<<init_blocks, kBlockThreads, 0, stream>>>(ws.d_dict_keys.ptr,
                                                                               total_ht_slots);
            lease.MarkStreamDirty();

            for (uint32_t k = 0u; k < wn; ++k) {
                const uint32_t rg_i = dict_cands[w_begin + k];
                const TzdbFixedEncodeInput &rg = rgs[rg_i];
                const uint32_t blocks = (rg.row_count + kBlockThreads - 1u) / kBlockThreads;
                ProbeFixedDictKernel<<<blocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[rg_i], d_valid_ptrs[rg_i], rg.row_count, rg.elem_bytes,
                    rg.is_signed, rg.is_floating, rg.has_null, ws.d_dict_meta.ptr + k,
                    ws.d_dict_keys.ptr + static_cast<size_t>(k) * kFixedDictHashCap,
                    ws.d_dict_codes.ptr + static_cast<size_t>(k) * kFixedDictHashCap,
                    ws.d_dict_vals.ptr + static_cast<size_t>(k) * kFixedDictMaxUnique);
            }
            auto *h_dm_pinned = reinterpret_cast<FixedDictMetaDev *>(ws.h_pinned.ptr);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_dm_pinned, ws.d_dict_meta.ptr, meta_bytes, hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            lease.ClearStreamDirty();

            bool need_wave_d2h_sync = false;
            for (uint32_t k = 0u; k < wn; ++k) {
                const uint32_t rg_i = dict_cands[w_begin + k];
                const TzdbFixedEncodeInput &rg = rgs[rg_i];
                const FixedDictMetaDev &dm = h_dm_pinned[k];
                if (dm.dict_overflow == 0u && dm.dict_unique > 0u) {
                    out_chunk_descs[rg_i].zone_map.distinct_count = dm.dict_unique;
                }
                if (dm.dict_overflow == 0u && dm.dict_unique > 1u &&
                    dm.dict_unique <= kFixedDictMaxUnique) {
                    const uint32_t dict_bw = tzdb_bits_required_u64(dm.dict_unique - 1u);
                    const uint64_t dsz =
                        sizeof(TzdbInnerDictBpHeader) +
                        tzdb_align_up_u64(static_cast<uint64_t>(dm.dict_unique) * rg.elem_bytes, 4u) +
                        static_cast<uint64_t>(tzdb_bitpack_bytes_u32(rg.row_count, dict_bw));
                    if (dsz < best_sizes[rg_i]) {
                        best_sizes[rg_i] = dsz;
                        plans[rg_i].inner_codec = TZDB_INNER_DICT_BP;
                        plans[rg_i].num_dict = dm.dict_unique;
                        plans[rg_i].bit_width = dict_bw;
                        plans[rg_i].sentinel_code = dm.sentinel_code;
                        if (single_wave) {
                            plans[rg_i].dict_gpu_slot = static_cast<int32_t>(k);
                        } else {
                            plans[rg_i].dict_gpu_slot = -1;
                            plans[rg_i].dict_vals.resize(dm.dict_unique);
                            if (hipMemcpyAsync(
                                    plans[rg_i].dict_vals.data(),
                                    ws.d_dict_vals.ptr +
                                        static_cast<size_t>(k) * kFixedDictMaxUnique,
                                    static_cast<size_t>(dm.dict_unique) * sizeof(uint64_t),
                                    hipMemcpyDeviceToHost, stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return TQEX_CODEC_ERR_DEVICE;
                            }
                            need_wave_d2h_sync = true;
                        }
                    }
                }
            }
            if (need_wave_d2h_sync) {
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TQEX_CODEC_ERR_DEVICE;
                }
            }
        }
    }

    // Finalize inner buffer layout and pre-size Step 2 workspace scratch once (zero reallocs mid-loop).
    size_t total_inner_alloc = 0u;
    std::vector<OuterChunkSlice> outer_slices(num_rgs);
    uint32_t max_rle_rows = 0u;
    uint32_t max_rle_runs = 0u;
    bool any_dict_rebuild = false;
    uint32_t hdr_count = 0u;

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        FixedPlan &pl = plans[i];
        if (pl.validity_mode == TZDB_VAL_ALL_NULL) {
            pl.inner_data_bytes = 0u;
            pl.inner_total_bytes = 0u;
        } else {
            const uint32_t data_sz = static_cast<uint32_t>(best_sizes[i]);
            const uint32_t tail_valid_bytes =
                (pl.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(rg.row_count) : 0u;
            pl.inner_data_bytes = data_sz;
            pl.inner_total_bytes = (pl.validity_mode == TZDB_VAL_BITMASK)
                                       ? (tzdb_align_up_u32(data_sz, 8u) + tail_valid_bytes)
                                       : data_sz;
            ++hdr_count;
            if (pl.inner_codec == TZDB_INNER_RLE) {
                if (rg.row_count > max_rle_rows) max_rle_rows = rg.row_count;
                if (pl.num_runs > max_rle_runs) max_rle_runs = pl.num_runs;
            } else if (pl.inner_codec == TZDB_INNER_DICT_BP && pl.dict_gpu_slot < 0) {
                any_dict_rebuild = true;
            }
        }
        outer_slices[i] = OuterChunkSlice{total_inner_alloc, pl.inner_total_bytes, pl.inner_codec};
        total_inner_alloc += AlignUp64(pl.inner_total_bytes);
    }

    // Step 2: Emit all inner payloads into reusable device buffer `ws.d_inner` with ZERO per-RG syncs.
    if (total_inner_alloc > 0u) {
        if (!ws.d_inner.Ensure(total_inner_alloc) ||
            hipMemsetAsync(ws.d_inner.ptr, 0, total_inner_alloc, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();
    }
    if (max_rle_rows > 0u) {
        if (!ws.d_tmp_u32_a.Ensure(max_rle_rows) || !ws.d_tmp_u32_b.Ensure(max_rle_rows) ||
            !ws.d_tmp_u32_c.Ensure(max_rle_runs) ||
            !ws.d_scan_u32.Ensure(ComputeScanScratchElems(max_rle_rows))) {
            return TQEX_CODEC_ERR_DEVICE;
        }
    }
    if (any_dict_rebuild) {
        if (!ws.d_dict_keys.Ensure(kFixedDictHashCap) ||
            !ws.d_dict_codes.Ensure(kFixedDictHashCap) ||
            !ws.d_dict_vals.Ensure(kFixedDictMaxUnique)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
    }

    // Batch ALL inner headers (<= 32B each) into ONE H2D + ONE ScatterCopyRegionsKernel!
    // Uses `ws.h_pinned_valid` + `ws.d_hdr_stage` (disjoint from Step 3's `ws.h_pinned`/`ws.d_copy_regs`).
    if (hdr_count > 0u) {
        const size_t regs_bytes = AlignUp64(static_cast<size_t>(hdr_count) * sizeof(CopyRegionDesc));
        const size_t hdrs_bytes = static_cast<size_t>(hdr_count) * 32u;
        const size_t stage_bytes = regs_bytes + hdrs_bytes;
        if (!ws.h_pinned_valid.Ensure(stage_bytes) || !ws.d_hdr_stage.Ensure(stage_bytes)) {
            return TQEX_CODEC_ERR_DEVICE;
        }
        auto *h_hdr_regs = reinterpret_cast<CopyRegionDesc *>(ws.h_pinned_valid.ptr);
        uint8_t *h_hdr_data = ws.h_pinned_valid.ptr + regs_bytes;
        uint32_t hi = 0u;
        for (uint32_t i = 0u; i < num_rgs; ++i) {
            const TzdbFixedEncodeInput &rg = rgs[i];
            const FixedPlan &pl = plans[i];
            if (pl.validity_mode == TZDB_VAL_ALL_NULL) continue;

            uint8_t *h_dst = h_hdr_data + static_cast<size_t>(hi) * 32u;
            uint32_t hlen = 0u;
            if (pl.inner_codec == TZDB_INNER_CONSTANT) {
                uint64_t buf[2] = {pl.const_lo, pl.const_hi};
                hlen = (rg.elem_bytes == 16u) ? 16u : 8u;
                std::memcpy(h_dst, buf, hlen);
            } else if (pl.inner_codec == TZDB_INNER_RAW_FIXED) {
                TzdbInnerRawFixedHeader hdr{rg.row_count, rg.elem_bytes, rg.is_signed ? 0u : 1u, 0u};
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_RLE) {
                TzdbInnerRleHeader hdr{pl.num_runs, rg.elem_bytes, rg.row_count, 0u};
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_FOR_BP) {
                TzdbInnerForBpHeader hdr{};
                std::memcpy(&hdr.base_val, &pl.base_val, 8u);
                hdr.bit_width = pl.bit_width;
                hdr.num_rows = rg.row_count;
                hdr.elem_bytes = rg.elem_bytes;
                hdr.flags = rg.is_signed ? 0u : 1u;
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
                TzdbInnerDeltaForBpHeader hdr{};
                std::memcpy(&hdr.first_val, &pl.first_val, 8u);
                std::memcpy(&hdr.min_delta, &pl.min_delta, 8u);
                hdr.bit_width = pl.bit_width;
                hdr.num_rows = rg.row_count;
                hdr.elem_bytes = rg.elem_bytes;
                hdr.flags = rg.is_signed ? 0u : 1u;
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_DICT_BP) {
                TzdbInnerDictBpHeader hdr{pl.num_dict, rg.elem_bytes, pl.bit_width, rg.row_count,
                                          rg.is_signed ? 0u : 1u, 0u};
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            }
            h_hdr_regs[hi] = CopyRegionDesc{static_cast<uint64_t>(hi) * 32ULL,
                                            outer_slices[i].inner_offset, hlen, 0u};
            ++hi;
        }
        if (hipMemcpyAsync(ws.d_hdr_stage.ptr, ws.h_pinned_valid.ptr, stage_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        const uint32_t gblocks = std::min<uint32_t>(hdr_count, kMaxGridBlocks);
        ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const CopyRegionDesc *>(ws.d_hdr_stage.ptr), hdr_count,
            ws.d_hdr_stage.ptr + regs_bytes, ws.d_inner.ptr);
        if (hipGetLastError() != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
    }

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        const FixedPlan &pl = plans[i];
        TzdbChunkDesc &cd = out_chunk_descs[i];
        cd.inner_codec = pl.inner_codec;
        cd.validity_mode = pl.validity_mode;
        cd.uncompressed_bytes = pl.inner_total_bytes;
        cd.extra_u32_1 = rg.elem_bytes;

        if (pl.validity_mode == TZDB_VAL_ALL_NULL) {
            cd.extra_u32_0 = 0u;
            continue;
        }

        uint8_t *d_out = ws.d_inner.ptr + outer_slices[i].inner_offset;
        const uint32_t blocks = (rg.row_count + kBlockThreads - 1u) / kBlockThreads;

        if (pl.inner_codec == TZDB_INNER_CONSTANT) {
            cd.extra_u32_0 = 0u;
        } else if (pl.inner_codec == TZDB_INNER_RAW_FIXED) {
            cd.extra_u32_0 = 0u;
            if (rg.row_count > 0u) {
                const size_t data_bytes = static_cast<size_t>(rg.row_count) * rg.elem_bytes;
                if (hipMemcpyAsync(d_out + sizeof(TzdbInnerRawFixedHeader), d_data_ptrs[i],
                                   data_bytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TQEX_CODEC_ERR_DEVICE;
                }
            }
        } else if (pl.inner_codec == TZDB_INNER_RLE) {
            cd.extra_u32_0 = pl.num_runs;
            const uint32_t vals_padded = tzdb_align_up_u32(pl.num_runs * rg.elem_bytes, 4u);
            MarkFixedRunStartsKernel<<<blocks, kBlockThreads, 0, stream>>>(
                d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.has_null,
                ws.d_tmp_u32_a.ptr);
            if (hipGetLastError() != hipSuccess ||
                !RunGpuInclusiveScanAsync<uint32_t>(ws.d_tmp_u32_a.ptr, ws.d_tmp_u32_b.ptr,
                                                    rg.row_count, ws.d_scan_u32, stream)) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            ScatterFixedRunStartsKernel<<<blocks, kBlockThreads, 0, stream>>>(
                ws.d_tmp_u32_a.ptr, ws.d_tmp_u32_b.ptr, rg.row_count, ws.d_tmp_u32_c.ptr);
            const uint32_t rblocks = (pl.num_runs + kBlockThreads - 1u) / kBlockThreads;
            EmitFixedRleKernel<<<rblocks, kBlockThreads, 0, stream>>>(
                d_data_ptrs[i], d_valid_ptrs[i], ws.d_tmp_u32_c.ptr, pl.num_runs, rg.row_count,
                rg.elem_bytes, rg.has_null, d_out + sizeof(TzdbInnerRleHeader),
                reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerRleHeader) + vals_padded));
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else if (pl.inner_codec == TZDB_INNER_FOR_BP) {
            cd.extra_u32_0 = pl.bit_width;
            if (pl.bit_width > 0u && pl.bit_width <= 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u32(rg.row_count, pl.bit_width) / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackForU32Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                    rg.has_null, pl.base_val, pl.bit_width, nwords,
                    reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerForBpHeader)));
            } else if (pl.bit_width > 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u64(rg.row_count, pl.bit_width) / 8u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackForU64Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                    rg.has_null, pl.base_val, pl.bit_width, nwords,
                    reinterpret_cast<uint64_t *>(d_out + sizeof(TzdbInnerForBpHeader)));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else if (pl.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
            cd.extra_u32_0 = pl.bit_width;
            const uint32_t ndeltas = rg.row_count - 1u;
            if (pl.bit_width > 0u && pl.bit_width <= 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u32(ndeltas, pl.bit_width) / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackDeltaForU32Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], ndeltas, rg.elem_bytes, rg.is_signed, pl.min_delta,
                    pl.bit_width, nwords,
                    reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerDeltaForBpHeader)));
            } else if (pl.bit_width > 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u64(ndeltas, pl.bit_width) / 8u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackDeltaForU64Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], ndeltas, rg.elem_bytes, rg.is_signed, pl.min_delta,
                    pl.bit_width, nwords,
                    reinterpret_cast<uint64_t *>(d_out + sizeof(TzdbInnerDeltaForBpHeader)));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else if (pl.inner_codec == TZDB_INNER_DICT_BP) {
            cd.extra_u32_0 = pl.num_dict;
            const uint32_t dict_padded = tzdb_align_up_u32(pl.num_dict * rg.elem_bytes, 4u);
            const uint32_t dblocks = (pl.num_dict + kBlockThreads - 1u) / kBlockThreads;
            const uint64_t *ht_keys_ptr = nullptr;
            const uint32_t *ht_codes_ptr = nullptr;
            const uint64_t *dict_vals_ptr = nullptr;

            if (pl.dict_gpu_slot >= 0) {
                const size_t s = static_cast<size_t>(pl.dict_gpu_slot);
                ht_keys_ptr = ws.d_dict_keys.ptr + s * kFixedDictHashCap;
                ht_codes_ptr = ws.d_dict_codes.ptr + s * kFixedDictHashCap;
                dict_vals_ptr = ws.d_dict_vals.ptr + s * kFixedDictMaxUnique;
            } else {
                if (hipMemcpyAsync(ws.d_dict_vals.ptr, pl.dict_vals.data(),
                                   static_cast<size_t>(pl.num_dict) * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TQEX_CODEC_ERR_DEVICE;
                }
                const uint32_t init_blocks =
                    (kFixedDictHashCap + kBlockThreads - 1u) / kBlockThreads;
                InitFixedDictKeysKernel<<<init_blocks, kBlockThreads, 0, stream>>>(
                    ws.d_dict_keys.ptr, kFixedDictHashCap);
                BuildFixedDictLookupKernel<<<dblocks, kBlockThreads, 0, stream>>>(
                    ws.d_dict_vals.ptr, pl.num_dict, ws.d_dict_keys.ptr, ws.d_dict_codes.ptr);
                ht_keys_ptr = ws.d_dict_keys.ptr;
                ht_codes_ptr = ws.d_dict_codes.ptr;
                dict_vals_ptr = ws.d_dict_vals.ptr;
            }

            EmitFixedDictValsKernel<<<dblocks, kBlockThreads, 0, stream>>>(
                dict_vals_ptr, pl.num_dict, rg.elem_bytes, d_out + sizeof(TzdbInnerDictBpHeader));
            if (pl.bit_width > 0u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u32(rg.row_count, pl.bit_width) / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackFixedDictCodesKernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                    rg.is_floating, rg.has_null, ht_keys_ptr, ht_codes_ptr, pl.sentinel_code,
                    pl.bit_width, nwords,
                    reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerDictBpHeader) + dict_padded));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }

        // Append 8-byte-aligned validity bitmask if needed.
        if (pl.validity_mode == TZDB_VAL_BITMASK) {
            const uint32_t voff = tzdb_align_up_u32(pl.inner_data_bytes, 8u);
            const uint32_t vbytes = tzdb_valid_bitmask_bytes(rg.row_count);
            if (hipMemcpyAsync(d_out + voff, d_valid_ptrs[i], vbytes, hipMemcpyDeviceToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }
    }

    // Step 3: Outer 16 KiB micro-block compression across all RGs in the batch (same stream, no extra sync).
    std::vector<uint8_t> h_encoded;
    std::vector<OuterChunkResult> outer_res;
    const int32_t outer_rc = CompressOuterChunksFromDevice(
        ws.d_inner.ptr, total_inner_alloc, outer_slices, outer_codec_pref, stream, ws, h_encoded,
        outer_res);
    if (outer_rc != TQEX_CODEC_OK) return outer_rc;
    lease.ClearStreamDirty();

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        out_chunk_descs[i].outer_codec = outer_res[i].outer_codec;
        out_chunk_descs[i].compressed_bytes = outer_res[i].compressed_bytes;
        out_chunk_descs[i].file_offset = outer_res[i].dst_offset;
    }

    if (out_total_bytes) *out_total_bytes = h_encoded.size();
    if (h_encoded.size() > 0u) {
        if (dst_buf == nullptr || dst_cap < h_encoded.size()) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (dst_is_device) {
            if (hipMemcpyAsync(dst_buf, h_encoded.data(), h_encoded.size(), hipMemcpyHostToDevice,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else {
            std::memcpy(dst_buf, h_encoded.data(), h_encoded.size());
        }
    }
    return TQEX_CODEC_OK;
}

extern "C" int32_t tqex_gpu_tzdb_encode_varchar_rg_v1(const TzdbVarcharEncodeInput *input,
                                                      uint32_t outer_codec_pref,
                                                      uint32_t io_flags,
                                                      void *stream_opaque,
                                                      uint8_t *dst_buf,
                                                      size_t dst_cap,
                                                      TzdbChunkDesc *out_chunk_desc) {
    using namespace tqex_tzdb_internal;

    if ((io_flags & ~kValidIoFlags) != 0u || !input || !out_chunk_desc) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (input->row_count > 0u && input->offsets == nullptr) return TQEX_CODEC_ERR_INVALID_ARG;
    if (input->bytes_len > 0u && input->bytes == nullptr) return TQEX_CODEC_ERR_INVALID_ARG;
    if (input->has_null && input->row_count > 0u && input->valid_bits == nullptr) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }

    std::memset(out_chunk_desc, 0, sizeof(*out_chunk_desc));
    out_chunk_desc->row_start = input->row_start;
    out_chunk_desc->row_count = input->row_count;

    const bool src_is_device = (io_flags & TQEX_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TQEX_CODEC_FLAG_DST_DEVICE) != 0u;

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TQEX_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TQEX_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    if (input->row_count == 0u) {
        TzdbInnerVarcharRawHeader hdr{0u, 0u, 0u, 0u};
        uint32_t zero_off = 0u;
        const uint32_t sz = sizeof(hdr) + sizeof(zero_off);
        out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_RAW;
        out_chunk_desc->outer_codec = TQEX_CODEC_NONE;
        out_chunk_desc->validity_mode = TZDB_VAL_ALL_VALID;
        out_chunk_desc->uncompressed_bytes = sz;
        out_chunk_desc->compressed_bytes = sz;
        if (dst_buf == nullptr || dst_cap < sz) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        uint8_t tmp[sizeof(hdr) + sizeof(zero_off)];
        std::memcpy(tmp, &hdr, sizeof(hdr));
        std::memcpy(tmp + sizeof(hdr), &zero_off, sizeof(zero_off));
        if (dst_is_device) {
            if (hipMemcpyAsync(dst_buf, tmp, sz, hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else {
            std::memcpy(dst_buf, tmp, sz);
        }
        return TQEX_CODEC_OK;
    }

    // Stage input arrays into reusable workspace arenas if host-resident (ZERO per-call hipMalloc).
    const uint32_t *d_offsets = input->offsets;
    const uint8_t *d_bytes = input->bytes;
    const uint64_t *d_valid = input->has_null ? input->valid_bits : nullptr;

    if (!src_is_device) {
        const size_t off_count = static_cast<size_t>(input->row_count) + 1u;
        if (!ws.d_str_offsets.Ensure(off_count)) return TQEX_CODEC_ERR_DEVICE;
        if (hipMemcpyAsync(ws.d_str_offsets.ptr, input->offsets, off_count * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        d_offsets = ws.d_str_offsets.ptr;
        lease.MarkStreamDirty();

        if (input->bytes_len > 0u) {
            if (!ws.d_in.Ensure(input->bytes_len) ||
                hipMemcpyAsync(ws.d_in.ptr, input->bytes, input->bytes_len, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            d_bytes = ws.d_in.ptr;
        } else {
            d_bytes = nullptr;
        }
        if (input->has_null) {
            const uint32_t vbytes = tzdb_valid_bitmask_bytes(input->row_count);
            if (!ws.d_valid.Ensure(vbytes / 8u) ||
                hipMemcpyAsync(ws.d_valid.ptr, input->valid_bits, vbytes, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            d_valid = ws.d_valid.ptr;
        }
    }

    // Step 1: Lock-free GPU string hash deduplication + block-reduced ZoneMap.
    uint32_t ht_cap = 256u;
    while (ht_cap < input->row_count * 2u && ht_cap < (1u << 30u)) ht_cap <<= 1u;
    if (ht_cap <= input->row_count) return TQEX_CODEC_ERR_INVALID_ARG;

    uint32_t sort_cap = input->row_count;
    if (src_is_device) {
        sort_cap = 2u;
        while (sort_cap < input->row_count && sort_cap < (1u << 30u)) sort_cap <<= 1u;
    }

    if (!ws.d_hash_rep.Ensure(ht_cap) || !ws.d_row_rep.Ensure(input->row_count) ||
        !ws.d_vmeta.Ensure(1u) || !ws.d_sort_items.Ensure(sort_cap) ||
        !ws.h_pinned.Ensure(sizeof(VarcharDedupMetaDev))) {
        return TQEX_CODEC_ERR_DEVICE;
    }
    if (hipMemsetAsync(ws.d_hash_rep.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t),
                       stream) != hipSuccess ||
        hipMemsetAsync(ws.d_vmeta.ptr, 0, sizeof(VarcharDedupMetaDev), stream) != hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    const uint32_t rblocks = (input->row_count + kBlockThreads - 1u) / kBlockThreads;
    VarcharHashDedupKernel<<<rblocks, kBlockThreads, 0, stream>>>(
        d_offsets, d_bytes, d_valid, input->row_count, input->has_null, ht_cap - 1u,
        ws.d_hash_rep.ptr, ws.d_row_rep.ptr, ws.d_vmeta.ptr);
    VarcharCollectUniqueKernel<<<rblocks, kBlockThreads, 0, stream>>>(
        d_offsets, d_bytes, ws.d_row_rep.ptr, input->row_count, ws.d_sort_items.ptr,
        &ws.d_vmeta.ptr->num_unique);

    auto *h_vmeta = reinterpret_cast<VarcharDedupMetaDev *>(ws.h_pinned.ptr);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_vmeta, ws.d_vmeta.ptr, sizeof(VarcharDedupMetaDev), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    lease.ClearStreamDirty();

    const uint32_t null_count = h_vmeta->null_count;
    const uint32_t num_unique = h_vmeta->num_unique;
    out_chunk_desc->zone_map.null_count = null_count;
    out_chunk_desc->zone_map.distinct_count = num_unique;
    out_chunk_desc->zone_map.bloom64 = h_vmeta->bloom64;

    // Special case 1: ALL NULL.
    if (num_unique == 0u) {
        out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_chunk_desc->outer_codec = TQEX_CODEC_NONE;
        out_chunk_desc->validity_mode = TZDB_VAL_ALL_NULL;
        out_chunk_desc->uncompressed_bytes = 0u;
        out_chunk_desc->compressed_bytes = 0u;
        out_chunk_desc->extra_u32_0 = 1u;
        out_chunk_desc->extra_u32_1 = 0u;
        return TQEX_CODEC_OK;
    }

    uint32_t inner_total_bytes = 0u;

    // Special case 2: Single constant non-null string.
    if (num_unique == 1u) {
        VarcharSortItem only_item{};
        if (hipMemcpyAsync(&only_item, ws.d_sort_items.ptr, sizeof(only_item),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        uint32_t str_off0 = 0u;
        const uint32_t slen = only_item.len;
        if (!src_is_device) {
            str_off0 = input->offsets[only_item.rep];
        } else if (slen > 0u) {
            if (hipMemcpyAsync(&str_off0, d_offsets + only_item.rep, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }
        out_chunk_desc->zone_map.has_min_max = 1u;
        out_chunk_desc->zone_map.min_str8 = only_item.key8;
        out_chunk_desc->zone_map.max_str8 = only_item.key8;
        out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_chunk_desc->validity_mode = (null_count > 0u) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_chunk_desc->extra_u32_0 = 2u;
        out_chunk_desc->extra_u32_1 = slen;

        const uint32_t data_sz = sizeof(TzdbInnerVarcharConstHeader) + slen;
        const uint32_t vbytes = (null_count > 0u) ? tzdb_valid_bitmask_bytes(input->row_count) : 0u;
        inner_total_bytes = (null_count > 0u) ? (tzdb_align_up_u32(data_sz, 8u) + vbytes) : data_sz;
        if (!ws.d_inner.Ensure(inner_total_bytes) ||
            !ws.h_pinned_valid.Ensure(sizeof(TzdbInnerVarcharConstHeader)) ||
            hipMemsetAsync(ws.d_inner.ptr, 0, inner_total_bytes, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        TzdbInnerVarcharConstHeader hdr{input->row_count, slen, 0u, 0u};
        std::memcpy(ws.h_pinned_valid.ptr, &hdr, sizeof(hdr));
        if (hipMemcpyAsync(ws.d_inner.ptr, ws.h_pinned_valid.ptr, sizeof(hdr),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();
        if (slen > 0u &&
            hipMemcpyAsync(ws.d_inner.ptr + sizeof(hdr), d_bytes + str_off0, slen,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (null_count > 0u &&
            hipMemcpyAsync(ws.d_inner.ptr + tzdb_align_up_u32(data_sz, 8u), d_valid, vbytes,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
    } else {
        // Step 2: Exact lexicographical sort of unique non-null entries.
        uint32_t empty_code = static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
        if (!src_is_device) {
            // Ultra-fast prefix-8 host-assisted sort (1 D2H + std::sort + 1 H2D instead of ~150 bitonic launches).
            const size_t items_bytes = static_cast<size_t>(num_unique) * sizeof(VarcharSortItem);
            if (!ws.h_pinned.Ensure(items_bytes)) return TQEX_CODEC_ERR_DEVICE;
            auto *h_items = reinterpret_cast<VarcharSortItem *>(ws.h_pinned.ptr);
            if (hipMemcpyAsync(h_items, ws.d_sort_items.ptr, items_bytes, hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }

            const uint32_t *h_offsets = input->offsets;
            const uint8_t *h_bytes = input->bytes;
            std::sort(h_items, h_items + num_unique,
                      [h_offsets, h_bytes](const VarcharSortItem &a, const VarcharSortItem &b) {
                          if (a.key8 != b.key8) return a.key8 < b.key8;
                          const uint32_t common = (a.len < b.len) ? a.len : b.len;
                          if (common > 8u) {
                              const uint8_t *pa = h_bytes + h_offsets[a.rep] + 8u;
                              const uint8_t *pb = h_bytes + h_offsets[b.rep] + 8u;
                              const int cmp = std::memcmp(pa, pb, common - 8u);
                              if (cmp != 0) return cmp < 0;
                          }
                          return a.len < b.len;
                      });

            out_chunk_desc->zone_map.has_min_max = 1u;
            out_chunk_desc->zone_map.min_str8 = h_items[0].key8;
            out_chunk_desc->zone_map.max_str8 = h_items[num_unique - 1u].key8;
            if (h_items[0].len == 0u) empty_code = 1u;

            if (hipMemcpyAsync(ws.d_sort_items.ptr, h_items, items_bytes, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            lease.MarkStreamDirty();
        } else {
            // Device-only caller path: exact GPU bitonic sort.
            uint32_t sort_n = 2u;
            while (sort_n < num_unique) sort_n <<= 1u;
            if (sort_n > num_unique) {
                const uint32_t pad_cnt = sort_n - num_unique;
                const uint32_t pblocks = (pad_cnt + kBlockThreads - 1u) / kBlockThreads;
                VarcharPadSortItemsKernel<<<pblocks, kBlockThreads, 0, stream>>>(
                    ws.d_sort_items.ptr, num_unique, sort_n);
            }
            const uint32_t local_tiles = (sort_n + 511u) / 512u;
            VarcharBitonicLocal512Kernel<<<local_tiles, kBlockThreads, 0, stream>>>(
                ws.d_sort_items.ptr, sort_n, d_offsets, d_bytes);
            for (uint32_t k = 1024u; k <= sort_n; k <<= 1u) {
                for (uint32_t j = k >> 1u; j >= 512u; j >>= 1u) {
                    const uint32_t pairs = sort_n >> 1u;
                    const uint32_t gblocks = (pairs + kBlockThreads - 1u) / kBlockThreads;
                    VarcharBitonicGlobalStepKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                        ws.d_sort_items.ptr, sort_n, k, j, d_offsets, d_bytes);
                }
                VarcharBitonicMergeLocal512Kernel<<<local_tiles, kBlockThreads, 0, stream>>>(
                    ws.d_sort_items.ptr, sort_n, k, d_offsets, d_bytes);
            }
            lease.MarkStreamDirty();

            VarcharSortItem min_item{}, max_item{};
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&min_item, ws.d_sort_items.ptr, sizeof(min_item),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(&max_item, ws.d_sort_items.ptr + (num_unique - 1u), sizeof(max_item),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            lease.ClearStreamDirty();
            out_chunk_desc->zone_map.has_min_max = 1u;
            out_chunk_desc->zone_map.min_str8 = min_item.key8;
            out_chunk_desc->zone_map.max_str8 = max_item.key8;
            if (min_item.len == 0u) empty_code = 1u;
        }

        // Step 3: Measure 16-entry restart Front-Coding groups on GPU with single-sync dual scan.
        const uint32_t dict_entries = num_unique + 1u; // Entry 0 = NULL sentinel
        const uint32_t num_groups =
            (dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;

        if (!ws.d_fc_a.Ensure(num_groups) || !ws.d_fc_b.Ensure(num_groups) ||
            !ws.d_fc_c.Ensure(num_groups) || !ws.d_fc_d.Ensure(num_groups) ||
            !ws.d_fc_inc.Ensure(num_groups) ||
            !ws.d_scan_u32.Ensure(ComputeScanScratchElems(num_groups))) {
            return TQEX_CODEC_ERR_DEVICE;
        }

        const uint32_t gblocks = (num_groups + kBlockThreads - 1u) / kBlockThreads;
        VarcharMeasureFcGroupsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
            ws.d_sort_items.ptr, d_offsets, d_bytes, dict_entries, num_groups, ws.d_fc_a.ptr,
            ws.d_fc_b.ptr);
        lease.MarkStreamDirty();

        uint32_t h_totals[2] = {0u, 0u};
        if (hipGetLastError() != hipSuccess ||
            !RunGpuExclusiveScanAsync<uint32_t>(ws.d_fc_a.ptr, ws.d_fc_c.ptr, ws.d_fc_inc.ptr,
                                                num_groups, ws.d_scan_u32, stream) ||
            hipMemcpyAsync(&h_totals[0], ws.d_fc_inc.ptr + (num_groups - 1u), sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !RunGpuExclusiveScanAsync<uint32_t>(ws.d_fc_b.ptr, ws.d_fc_d.ptr, ws.d_fc_inc.ptr,
                                                num_groups, ws.d_scan_u32, stream) ||
            hipMemcpyAsync(&h_totals[1], ws.d_fc_inc.ptr + (num_groups - 1u), sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();

        const uint32_t total_fc_bytes = h_totals[0];
        const uint32_t total_dict_bytes = h_totals[1];

        const uint32_t bit_width = tzdb_bits_required_u64(dict_entries - 1u);
        const uint32_t codes_bytes = tzdb_bitpack_bytes_u32(input->row_count, bit_width);
        const uint32_t fc_padded = tzdb_align_up_u32(total_fc_bytes, 4u);
        const uint64_t fc_inner_sz64 = sizeof(TzdbInnerVarcharFcDictHeader) +
                                       static_cast<uint64_t>(num_groups) * 8ULL + fc_padded +
                                       codes_bytes;

        const uint64_t raw_data_sz64 = sizeof(TzdbInnerVarcharRawHeader) +
                                       (static_cast<uint64_t>(input->row_count) + 1ULL) * 4ULL +
                                       input->bytes_len;
        const uint64_t raw_inner_sz64 =
            (null_count > 0u)
                ? (tzdb_align_up_u64(raw_data_sz64, 8u) + tzdb_valid_bitmask_bytes(input->row_count))
                : raw_data_sz64;

        // Prefer SORTED_FC_DICT whenever <= RAW (or within 5%, since GPU LOCAL_DICT decode is faster).
        if (fc_inner_sz64 <= raw_inner_sz64 + (raw_inner_sz64 / 20u)) {
            inner_total_bytes = static_cast<uint32_t>(fc_inner_sz64);
            if (!ws.d_inner.Ensure(inner_total_bytes) ||
                !ws.d_rep_to_code.Ensure(input->row_count) ||
                !ws.h_pinned_valid.Ensure(sizeof(TzdbInnerVarcharFcDictHeader)) ||
                hipMemsetAsync(ws.d_inner.ptr, 0, inner_total_bytes, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            lease.MarkStreamDirty();

            TzdbInnerVarcharFcDictHeader hdr{};
            hdr.dict_entries = dict_entries;
            hdr.has_null = (null_count > 0u) ? 1u : 0u;
            hdr.empty_code = empty_code;
            hdr.total_dict_bytes = total_dict_bytes;
            hdr.fc_stream_bytes = total_fc_bytes;
            hdr.bit_width = bit_width;
            hdr.codes_bytes = codes_bytes;
            hdr.restart_interval = TZDB_FC_RESTART_INTERVAL;
            std::memcpy(ws.h_pinned_valid.ptr, &hdr, sizeof(hdr));

            const size_t off_restart = sizeof(hdr);
            const size_t off_restart_out = off_restart + static_cast<size_t>(num_groups) * 4u;
            const size_t off_fc = off_restart_out + static_cast<size_t>(num_groups) * 4u;
            const size_t off_codes = off_fc + fc_padded;

            if (hipMemcpyAsync(ws.d_inner.ptr, ws.h_pinned_valid.ptr, sizeof(hdr),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(ws.d_inner.ptr + off_restart, ws.d_fc_c.ptr,
                               static_cast<size_t>(num_groups) * 4u, hipMemcpyDeviceToDevice,
                               stream) != hipSuccess ||
                hipMemcpyAsync(ws.d_inner.ptr + off_restart_out, ws.d_fc_d.ptr,
                               static_cast<size_t>(num_groups) * 4u, hipMemcpyDeviceToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }

            const uint32_t ublocks = (num_unique + kBlockThreads - 1u) / kBlockThreads;
            VarcharMapSortedCodesKernel<<<ublocks, kBlockThreads, 0, stream>>>(
                ws.d_sort_items.ptr, num_unique, ws.d_rep_to_code.ptr);
            VarcharEmitFcGroupsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                ws.d_sort_items.ptr, d_offsets, d_bytes, dict_entries, num_groups, ws.d_fc_c.ptr,
                ws.d_inner.ptr + off_fc);

            if (bit_width > 0u && codes_bytes > 0u) {
                const uint32_t nwords = codes_bytes / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                VarcharBitpackCodesKernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    ws.d_row_rep.ptr, ws.d_rep_to_code.ptr, input->row_count, bit_width, nwords,
                    reinterpret_cast<uint32_t *>(ws.d_inner.ptr + off_codes));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }

            out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_SORTED_FC_DICT;
            out_chunk_desc->validity_mode = (null_count > 0u) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
            out_chunk_desc->extra_u32_0 = dict_entries;
            out_chunk_desc->extra_u32_1 = total_dict_bytes;
        } else {
            inner_total_bytes = static_cast<uint32_t>(raw_inner_sz64);
            if (!ws.d_inner.Ensure(inner_total_bytes) ||
                !ws.h_pinned_valid.Ensure(sizeof(TzdbInnerVarcharRawHeader)) ||
                hipMemsetAsync(ws.d_inner.ptr, 0, inner_total_bytes, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            lease.MarkStreamDirty();

            TzdbInnerVarcharRawHeader hdr{input->row_count, input->bytes_len, 0u, 0u};
            std::memcpy(ws.h_pinned_valid.ptr, &hdr, sizeof(hdr));
            const size_t off_bytes =
                sizeof(hdr) + (static_cast<size_t>(input->row_count) + 1u) * sizeof(uint32_t);
            if (hipMemcpyAsync(ws.d_inner.ptr, ws.h_pinned_valid.ptr, sizeof(hdr),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(ws.d_inner.ptr + sizeof(hdr), d_offsets,
                               (static_cast<size_t>(input->row_count) + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess ||
                (input->bytes_len > 0u &&
                 hipMemcpyAsync(ws.d_inner.ptr + off_bytes, d_bytes, input->bytes_len,
                                hipMemcpyDeviceToDevice, stream) != hipSuccess)) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            if (null_count > 0u) {
                const uint32_t vbytes = tzdb_valid_bitmask_bytes(input->row_count);
                if (hipMemcpyAsync(
                        ws.d_inner.ptr + tzdb_align_up_u32(static_cast<uint32_t>(raw_data_sz64), 8u),
                        d_valid, vbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TQEX_CODEC_ERR_DEVICE;
                }
            }
            out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_RAW;
            out_chunk_desc->validity_mode = (null_count > 0u) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
            out_chunk_desc->extra_u32_0 = input->row_count + 1u;
            out_chunk_desc->extra_u32_1 = input->bytes_len;
        }
    }

    out_chunk_desc->uncompressed_bytes = inner_total_bytes;

    // Step 4: Outer 16 KiB single-pass micro-block compression (same stream, zero extra sync).
    std::vector<OuterChunkSlice> slices = {
        OuterChunkSlice{0u, inner_total_bytes, out_chunk_desc->inner_codec}};
    std::vector<uint8_t> h_encoded;
    std::vector<OuterChunkResult> outer_res;
    const int32_t outer_rc = CompressOuterChunksFromDevice(
        ws.d_inner.ptr, inner_total_bytes, slices, outer_codec_pref, stream, ws, h_encoded,
        outer_res);
    if (outer_rc != TQEX_CODEC_OK) return outer_rc;
    lease.ClearStreamDirty();

    out_chunk_desc->outer_codec = outer_res[0].outer_codec;
    out_chunk_desc->compressed_bytes = outer_res[0].compressed_bytes;
    if (h_encoded.size() > 0u) {
        if (dst_buf == nullptr || dst_cap < h_encoded.size()) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (dst_is_device) {
            if (hipMemcpyAsync(dst_buf, h_encoded.data(), h_encoded.size(), hipMemcpyHostToDevice,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        } else {
            std::memcpy(dst_buf, h_encoded.data(), h_encoded.size());
        }
    }
    return TQEX_CODEC_OK;
}

extern "C" int32_t tqex_gpu_tzdb_decode_fixed_batch_v1(const TzdbFixedDecodeChunkDesc *chunks,
                                                       uint32_t num_chunks,
                                                       const uint8_t *src_buf,
                                                       size_t src_total_bytes,
                                                       void *dst_values,
                                                       size_t dst_values_bytes,
                                                       uint64_t *dst_valid_bits,
                                                       size_t dst_valid_bytes,
                                                       uint32_t io_flags,
                                                       void *stream_opaque) {
    using namespace tqex_tzdb_internal;

    if ((io_flags & ~kValidIoFlags) != 0u) return TQEX_CODEC_ERR_INVALID_ARG;
    if (num_chunks == 0u) return TQEX_CODEC_OK;
    if (!chunks) return TQEX_CODEC_ERR_INVALID_ARG;

    const bool src_is_device = (io_flags & TQEX_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TQEX_CODEC_FLAG_DST_DEVICE) != 0u;

    uint64_t max_val_end_bytes = 0u;
    uint64_t max_valid_end_bytes = 0u;
    std::vector<ChunkOuterMeta> outer_meta(num_chunks);
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.elem_bytes != 1u && c.elem_bytes != 2u && c.elem_bytes != 4u &&
            c.elem_bytes != 8u && c.elem_bytes != 16u) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        const uint64_t row_end = c.dst_row_offset + static_cast<uint64_t>(c.row_count);
        const uint64_t val_end = row_end * c.elem_bytes;
        if (val_end > dst_values_bytes) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        if (val_end > max_val_end_bytes) max_val_end_bytes = val_end;
        if (dst_valid_bits != nullptr && c.row_count > 0u) {
            const uint64_t vend = ((row_end + 63ULL) / 64ULL) * 8ULL;
            if (vend > dst_valid_bytes) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            if (vend > max_valid_end_bytes) max_valid_end_bytes = vend;
        }
        outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                       c.outer_codec, c.validity_mode};
    }
    if (max_val_end_bytes > 0u && dst_values == nullptr) return TQEX_CODEC_ERR_INVALID_ARG;

    // Declare host staging vectors BEFORE lease so ~lease() syncs before freeing host memory.
    std::vector<uint8_t> h_host_stage;
    std::vector<FixedBatchJob> all_jobs;

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TQEX_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TQEX_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    // Step 1: Prepare device-resident uncompressed inner payloads (0 extra kernels on NONE).
    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (outer_meta[i].validity_mode != TZDB_VAL_ALL_NULL &&
            outer_meta[i].uncompressed_bytes > 0u &&
            outer_meta[i].outer_codec != TQEX_CODEC_NONE) {
            all_outer_none = false;
            break;
        }
    }
    std::vector<uint64_t> inner_offsets;
    const uint8_t *inner_dev_base = nullptr;
    if (all_outer_none && src_is_device) {
        inner_offsets.resize(num_chunks, 0ULL);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            if (outer_meta[i].validity_mode == TZDB_VAL_ALL_NULL ||
                outer_meta[i].uncompressed_bytes == 0u) {
                continue;
            }
            if (outer_meta[i].compressed_bytes != outer_meta[i].uncompressed_bytes ||
                outer_meta[i].src_offset > src_total_bytes ||
                outer_meta[i].compressed_bytes > src_total_bytes - outer_meta[i].src_offset) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = outer_meta[i].src_offset;
        }
        inner_dev_base = src_buf;
    } else if (all_outer_none && !src_is_device) {
        const int32_t stage_rc = StageAllNoneHostToDevice(
            outer_meta, src_buf, src_total_bytes, stream, ws, ws.d_inner, h_host_stage,
            inner_offsets);
        if (stage_rc != TQEX_CODEC_OK) return stage_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    } else {
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, src_buf, src_total_bytes, src_is_device, stream, ws, ws.d_inner, inner_offsets);
        if (outer_rc != TQEX_CODEC_OK) return outer_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    }

    // Step 2: Partition chunks into batched encoding groups (0 header gather D2H, 0 mid-wave sync).
    std::vector<FixedBatchJob> val_jobs;
    std::vector<FixedBatchJob> const_jobs;
    std::vector<FixedBatchJob> raw_jobs;
    std::vector<FixedBatchJob> rle_jobs;
    std::vector<FixedBatchJob> for_jobs;
    std::vector<FixedBatchJob> delta_jobs;
    std::vector<FixedBatchJob> dict_bp_jobs;
    std::vector<FixedBatchJob> bs_jobs;
    std::vector<FixedBatchJob> dict_bs_jobs;

    uint32_t val_tiles = 0u;
    uint32_t const_tiles = 0u;
    uint32_t raw_tiles = 0u;
    uint32_t rle_tiles = 0u;
    uint32_t for_tiles = 0u;
    uint32_t dict_bp_tiles = 0u;
    uint32_t bs_tiles = 0u;
    uint32_t dict_bs_tiles = 0u;
    uint64_t total_rle_ends = 0ULL;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        const uint32_t tiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;

        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            FixedBatchJob j{};
            j.in_off = 0ULL;
            j.dst_row_offset = c.dst_row_offset;
            j.row_count = c.row_count;
            j.in_len = 0u;
            j.elem_bytes = c.elem_bytes;
            j.vbytes = 0u;
            j.aux0 = TZDB_VAL_ALL_NULL;
            j.aux1 = 0u;
            const_tiles += tiles;
            j.tile_end = const_tiles;
            const_jobs.push_back(j);
            if (dst_valid_bits != nullptr) {
                val_tiles += tiles;
                j.tile_end = val_tiles;
                val_jobs.push_back(j);
            }
            continue;
        }

        const uint32_t in_len = c.uncompressed_bytes;
        const uint32_t vbytes =
            (c.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
        if (vbytes > in_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;

        FixedBatchJob base{};
        base.in_off = inner_offsets[i];
        base.dst_row_offset = c.dst_row_offset;
        base.row_count = c.row_count;
        base.in_len = in_len;
        base.elem_bytes = c.elem_bytes;
        base.vbytes = vbytes;
        base.aux0 = c.validity_mode;
        base.aux1 = 0u;
        base.tile_end = 0u;

        if (dst_valid_bits != nullptr) {
            FixedBatchJob vj = base;
            val_tiles += tiles;
            vj.tile_end = val_tiles;
            val_jobs.push_back(vj);
        }

        if (c.inner_codec == TZDB_INNER_CONSTANT) {
            const_tiles += tiles;
            base.tile_end = const_tiles;
            const_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RAW_FIXED) {
            raw_tiles += tiles;
            base.tile_end = raw_tiles;
            raw_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RLE) {
            const uint32_t avail =
                (in_len > sizeof(TzdbInnerRleHeader) + vbytes)
                    ? (in_len - static_cast<uint32_t>(sizeof(TzdbInnerRleHeader)) - vbytes)
                    : 0u;
            const uint32_t max_runs = avail / (c.elem_bytes + 4u);
            if (total_rle_ends > 0xFFFFFFFFULL - static_cast<uint64_t>(max_runs)) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            base.aux0 = static_cast<uint32_t>(total_rle_ends);
            base.aux1 = max_runs;
            total_rle_ends += static_cast<uint64_t>(max_runs);
            rle_tiles += tiles;
            base.tile_end = rle_tiles;
            rle_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_FOR_BP) {
            for_tiles += tiles;
            base.tile_end = for_tiles;
            for_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
            base.tile_end = static_cast<uint32_t>(delta_jobs.size() + 1u);
            delta_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BP) {
            dict_bp_tiles += tiles;
            base.tile_end = dict_bp_tiles;
            dict_bp_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_BYTE_SPLIT) {
            bs_tiles += tiles;
            base.tile_end = bs_tiles;
            bs_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
            dict_bs_tiles += tiles;
            base.tile_end = dict_bs_tiles;
            dict_bs_jobs.push_back(base);
        } else {
            return TQEX_CODEC_ERR_UNSUPPORTED;
        }
    }

    const size_t total_jobs = val_jobs.size() + const_jobs.size() + raw_jobs.size() +
                              rle_jobs.size() + for_jobs.size() + delta_jobs.size() +
                              dict_bp_jobs.size() + bs_jobs.size() + dict_bs_jobs.size();
    if (total_jobs == 0u) {
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();
        return TQEX_CODEC_OK;
    }

    // Step 3: Prepare destination device buffers.
    DevBuf<uint8_t> d_val_stage;
    DevBuf<uint64_t> d_valid_stage;
    uint8_t *d_dst_vals = reinterpret_cast<uint8_t *>(dst_values);
    uint64_t *d_dst_valid = dst_valid_bits;
    if (!dst_is_device) {
        if (max_val_end_bytes > 0u) {
            if (!d_val_stage.Alloc(static_cast<size_t>(max_val_end_bytes)) ||
                hipMemsetAsync(d_val_stage.ptr, 0, static_cast<size_t>(max_val_end_bytes),
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            d_dst_vals = d_val_stage.ptr;
        }
        if (dst_valid_bits != nullptr && max_valid_end_bytes > 0u) {
            if (!d_valid_stage.Alloc(static_cast<size_t>(max_valid_end_bytes / 8u)) ||
                hipMemsetAsync(d_valid_stage.ptr, 0, static_cast<size_t>(max_valid_end_bytes),
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            d_dst_valid = d_valid_stage.ptr;
        }
    }

    if (total_rle_ends > 0ULL && !ws.d_tmp_u32_a.Ensure(static_cast<size_t>(total_rle_ends))) {
        return TQEX_CODEC_ERR_DEVICE;
    }

    // Pack all job groups into ONE descriptor array and upload with ONE H2D transfer.
    all_jobs.reserve(total_jobs);
    auto append_group = [&](const std::vector<FixedBatchJob> &g) -> size_t {
        const size_t off = all_jobs.size();
        all_jobs.insert(all_jobs.end(), g.begin(), g.end());
        return off;
    };
    const size_t off_val = append_group(val_jobs);
    const size_t off_const = append_group(const_jobs);
    const size_t off_raw = append_group(raw_jobs);
    const size_t off_rle = append_group(rle_jobs);
    const size_t off_for = append_group(for_jobs);
    const size_t off_delta = append_group(delta_jobs);
    const size_t off_dict_bp = append_group(dict_bp_jobs);
    const size_t off_bs = append_group(bs_jobs);
    const size_t off_dict_bs = append_group(dict_bs_jobs);

    const size_t jobs_bytes = all_jobs.size() * sizeof(FixedBatchJob);
    if (!ws.d_fixed_jobs.Ensure(all_jobs.size()) || !ws.d_err.Ensure(1u) ||
        hipMemsetAsync(ws.d_err.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    const void *jobs_src_ptr = all_jobs.data();
    if (jobs_bytes <= kMaxPinnedStageBytes && ws.h_pinned.Ensure(jobs_bytes)) {
        std::memcpy(ws.h_pinned.ptr, all_jobs.data(), jobs_bytes);
        jobs_src_ptr = ws.h_pinned.ptr;
    }
    if (hipMemcpyAsync(ws.d_fixed_jobs.ptr, jobs_src_ptr, jobs_bytes, hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    // Step 4: Launch at most 1 batched multi-RG kernel per active encoding group!
    if (!val_jobs.empty() && d_dst_valid != nullptr) {
        const uint32_t grid = std::min<uint32_t>(val_tiles, kMaxGridBlocks);
        BatchWriteValidityBitsKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_val, static_cast<uint32_t>(val_jobs.size()), val_tiles,
            inner_dev_base, d_dst_valid);
    }
    if (!const_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(const_tiles, kMaxGridBlocks);
        BatchDecodeFixedConstKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_const, static_cast<uint32_t>(const_jobs.size()), const_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!raw_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(raw_tiles, kMaxGridBlocks);
        BatchDecodeFixedRawKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_raw, static_cast<uint32_t>(raw_jobs.size()), raw_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!rle_jobs.empty()) {
        const uint32_t pgrid =
            std::min<uint32_t>(static_cast<uint32_t>(rle_jobs.size()), kMaxGridBlocks);
        BatchFixedRlePrefixSumKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_rle, static_cast<uint32_t>(rle_jobs.size()), inner_dev_base,
            ws.d_tmp_u32_a.ptr, ws.d_err.ptr);
        const uint32_t egrid = std::min<uint32_t>(rle_tiles, kMaxGridBlocks);
        BatchDecodeFixedRleKernel<<<egrid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_rle, static_cast<uint32_t>(rle_jobs.size()), rle_tiles,
            inner_dev_base, ws.d_tmp_u32_a.ptr, d_dst_vals);
    }
    if (!for_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(for_tiles, kMaxGridBlocks);
        BatchDecodeFixedForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_for, static_cast<uint32_t>(for_jobs.size()), for_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!delta_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(delta_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixedDeltaForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_delta, static_cast<uint32_t>(delta_jobs.size()),
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!dict_bp_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bp_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_dict_bp, static_cast<uint32_t>(dict_bp_jobs.size()),
            dict_bp_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_bs, static_cast<uint32_t>(bs_jobs.size()), bs_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!dict_bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_dict_bs, static_cast<uint32_t>(dict_bs_jobs.size()),
            dict_bs_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }

    uint32_t h_err = 0u;
    uint32_t *h_err_dst = &h_err;
    bool err_pinned = false;
    if (ws.h_pinned_valid.Ensure(sizeof(uint32_t))) {
        h_err_dst = reinterpret_cast<uint32_t *>(ws.h_pinned_valid.ptr);
        err_pinned = true;
    }
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_err_dst, ws.d_err.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    if (err_pinned) h_err = *h_err_dst;
    lease.ClearStreamDirty();
    if (h_err != 0u) return TQEX_CODEC_ERR_CORRUPT_INPUT;

    if (!dst_is_device) {
        if (max_val_end_bytes > 0u &&
            hipMemcpyAsync(dst_values, d_val_stage.ptr, static_cast<size_t>(max_val_end_bytes),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (dst_valid_bits != nullptr && max_valid_end_bytes > 0u &&
            hipMemcpyAsync(dst_valid_bits, d_valid_stage.ptr,
                           static_cast<size_t>(max_valid_end_bytes), hipMemcpyDeviceToHost,
                           stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
    }
    return TQEX_CODEC_OK;
}

extern "C" int32_t tqex_gpu_tzdb_decode_varchar_batch_v1(const TzdbVarcharDecodeChunkDesc *chunks,
                                                         uint32_t num_chunks,
                                                         const uint8_t *src_buf,
                                                         size_t src_total_bytes,
                                                         TzdbVarcharDecodedBatchOut *out,
                                                         uint32_t io_flags,
                                                         void *stream_opaque) {
    using namespace tqex_tzdb_internal;

    if ((io_flags & ~kValidIoFlags) != 0u || !out) return TQEX_CODEC_ERR_INVALID_ARG;
    if (num_chunks == 0u) return TQEX_CODEC_OK;
    if (!chunks || !out->out_rg_meta) return TQEX_CODEC_ERR_INVALID_ARG;

    const bool src_is_device = (io_flags & TQEX_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TQEX_CODEC_FLAG_DST_DEVICE) != 0u;

    std::vector<ChunkOuterMeta> outer_meta(num_chunks);
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        outer_meta[i] = ChunkOuterMeta{chunks[i].src_offset, chunks[i].compressed_bytes,
                                       chunks[i].uncompressed_bytes, chunks[i].outer_codec,
                                       chunks[i].validity_mode};
    }

    // Declare host staging vectors BEFORE lease so ~lease() syncs before freeing host memory.
    std::vector<uint8_t> h_host_stage;
    std::vector<VarcharBatchJob> all_jobs;
    std::vector<uint32_t> h_vmeta_raw;

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TQEX_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TQEX_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    // Step 1: Prepare device-resident uncompressed inner payloads (0 extra kernels on NONE).
    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (outer_meta[i].validity_mode != TZDB_VAL_ALL_NULL &&
            outer_meta[i].uncompressed_bytes > 0u &&
            outer_meta[i].outer_codec != TQEX_CODEC_NONE) {
            all_outer_none = false;
            break;
        }
    }
    std::vector<uint64_t> inner_offsets;
    const uint8_t *inner_dev_base = nullptr;
    if (all_outer_none && src_is_device) {
        inner_offsets.resize(num_chunks, 0ULL);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            if (outer_meta[i].validity_mode == TZDB_VAL_ALL_NULL ||
                outer_meta[i].uncompressed_bytes == 0u) {
                continue;
            }
            if (outer_meta[i].compressed_bytes != outer_meta[i].uncompressed_bytes ||
                outer_meta[i].src_offset > src_total_bytes ||
                outer_meta[i].compressed_bytes > src_total_bytes - outer_meta[i].src_offset) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = outer_meta[i].src_offset;
        }
        inner_dev_base = src_buf;
    } else if (all_outer_none && !src_is_device) {
        const int32_t stage_rc = StageAllNoneHostToDevice(
            outer_meta, src_buf, src_total_bytes, stream, ws, ws.d_inner, h_host_stage,
            inner_offsets);
        if (stage_rc != TQEX_CODEC_OK) return stage_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    } else {
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, src_buf, src_total_bytes, src_is_device, stream, ws, ws.d_inner, inner_offsets);
        if (outer_rc != TQEX_CODEC_OK) return outer_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    }

    // Decide whether we can bypass `GatherBatch32BHeaders` completely (eliminates ScatterCopy +
    // mid-wave D2H + mid-wave sync!) by trusting valid caller dict_entries/total_dict_bytes hints
    // and validating them on-GPU inside the batched decode kernels (error bit 2 triggers fallback).
    bool can_skip_hdr = !(all_outer_none && !src_is_device);
    if (can_skip_hdr) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            if (c.validity_mode == TZDB_VAL_ALL_NULL) continue;
            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
                c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
                if (c.dict_entries == 0u || (c.dict_entries > 2u && c.total_dict_bytes == 0u)) {
                    can_skip_hdr = false;
                    break;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                if (c.dict_entries != 2u || c.total_dict_bytes > c.uncompressed_bytes) {
                    can_skip_hdr = false;
                    break;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                if (c.dict_entries != c.row_count + 1u ||
                    c.total_dict_bytes > c.uncompressed_bytes) {
                    can_skip_hdr = false;
                    break;
                }
            } else {
                return TQEX_CODEC_ERR_UNSUPPORTED;
            }
        }
    }

    // Step 2-4: Plan offsets and dispatch batched multi-RG VARCHAR decode kernels.
    // Pass 0 skips header gather when hints are present; pass 1 falls back to GatherBatch32BHeaders
    // only if a synthetic caller supplied stale hints (error bit 2) or exceeded output cap.
    const int max_passes = can_skip_hdr ? 2 : 1;
    std::vector<uint8_t> h_all_hdrs;

    DevBuf<uint8_t> st_bytes;
    DevBuf<uint32_t> st_ends, st_codes, st_weights;
    DevBuf<uint64_t> st_hash;
    DevBuf<uint16_t> st_len;
    uint64_t total_bytes = 0u;
    uint64_t total_dict_entries = 0u;
    uint64_t total_rows = 0u;
    uint8_t *d_bytes = out->d_bytes;
    uint32_t *d_ends = out->d_dict_ends;
    uint32_t *d_codes = out->d_codes;
    uint32_t *d_weights = out->d_dict_weights;
    uint64_t *d_hash = out->d_dict_full_hash;
    uint16_t *d_len = out->d_dict_entry_len;

    for (int pass = 0; pass < max_passes; ++pass) {
        const bool skip_hdr = (pass == 0 && can_skip_hdr);
        if (!skip_hdr) {
            h_all_hdrs.clear();
            if (!GatherBatch32BHeaders(outer_meta, inner_dev_base, inner_offsets,
                                       (all_outer_none && !src_is_device) ? src_buf : nullptr,
                                       stream, ws, h_all_hdrs)) {
                return TQEX_CODEC_ERR_DEVICE;
            }
            if (!(all_outer_none && !src_is_device)) {
                lease.ClearStreamDirty();
            }
        }

        total_bytes = 0u;
        total_dict_entries = 0u;
        total_rows = 0u;

        std::vector<VarcharBatchJob> sub_jobs;
        std::vector<VarcharBatchJob> const_jobs;
        std::vector<VarcharBatchJob> raw_jobs;
        std::vector<VarcharBatchJob> fc_jobs;
        uint32_t sub_row_tiles = 0u;
        uint32_t sub_byte_tiles = 0u;
        uint32_t sub_entry_tiles = 0u;
        uint32_t const_row_tiles = 0u;
        uint32_t raw_row_tiles = 0u;
        uint32_t fc_row_tiles = 0u;
        uint32_t fc_group_tiles = 0u;

        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            TzdbVarcharDecodedRgMeta &meta = out->out_rg_meta[i];
            std::memset(&meta, 0, sizeof(meta));
            meta.row_start = c.row_start;
            meta.row_count = c.row_count;
            meta.bytes_off = total_bytes;
            meta.dict_ends_off = total_dict_entries;
            meta.codes_off = total_rows;
            meta.empty_code = TZDB_NO_EMPTY_CODE;

            if (c.validity_mode == TZDB_VAL_ALL_NULL) {
                meta.dict_entries = 1u;
                meta.has_null = (c.row_count > 0u) ? 1u : 0u;
                meta.bytes_len = 0u;

                VarcharBatchJob job{};
                job.in_off = 0ULL;
                job.bytes_off = meta.bytes_off;
                job.dict_ends_off = meta.dict_ends_off;
                job.codes_off = meta.codes_off;
                job.row_count = c.row_count;
                job.in_len = 0u;
                job.dict_entries = 1u;
                job.bytes_len = 0u;
                job.orig_idx = i;
                job.flags = static_cast<uint32_t>(TZDB_VAL_ALL_NULL);
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                const_jobs.push_back(job);

                total_dict_entries += 1u;
                total_rows += c.row_count;
                continue;
            }

            const uint32_t in_len = c.uncompressed_bytes;
            const uint8_t *h_hdr =
                skip_hdr ? nullptr : (h_all_hdrs.data() + static_cast<size_t>(i) * 32u);
            uint32_t fc_ng = 0u;

            if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                    fc_ng = (c.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharFcDictHeader fh{};
                    std::memcpy(&fh, h_hdr, sizeof(fh));
                    if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    fc_ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t need = sizeof(fh) + static_cast<uint64_t>(fc_ng) * 8ULL +
                                          tzdb_align_up_u64(fh.fc_stream_bytes, 4u) +
                                          fh.codes_bytes;
                    if (need > in_len ||
                        fh.codes_bytes < tzdb_bitpack_bytes_u32(c.row_count, fh.bit_width)) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = fh.dict_entries;
                    meta.empty_code = fh.empty_code;
                    meta.has_null = fh.has_null;
                    meta.bit_width = fh.bit_width;
                    meta.bytes_len = fh.total_dict_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                if (skip_hdr) {
                    meta.dict_entries = 2u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharConstHeader ch{};
                    std::memcpy(&ch, h_hdr, sizeof(ch));
                    if (ch.num_rows != c.row_count || sizeof(ch) + ch.str_len + vbytes > in_len) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = 2u;
                    meta.empty_code = (ch.str_len == 0u) ? 1u : TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = 1u;
                    meta.bytes_len = ch.str_len;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                if (skip_hdr) {
                    meta.dict_entries = c.row_count + 1u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharRawHeader rh{};
                    std::memcpy(&rh, h_hdr, sizeof(rh));
                    const uint64_t need =
                        sizeof(rh) + (static_cast<uint64_t>(c.row_count) + 1ULL) * 4ULL +
                        rh.total_bytes;
                    if (rh.num_rows != c.row_count || need + vbytes > in_len) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = c.row_count + 1u;
                    meta.empty_code = TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = tzdb_bits_required_u64(c.row_count);
                    meta.bytes_len = rh.total_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharDictSubstreamHeader sh{};
                    std::memcpy(&sh, h_hdr, sizeof(sh));
                    const uint64_t codes_bytes =
                        static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(c.row_count);
                    if (sh.num_rows != c.row_count || sh.dict_entries == 0u ||
                        (sh.code_bytes < 1u || sh.code_bytes > 3u)) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    if (sh.ends_mode == 2u) {
                        const uint32_t ng =
                            (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                        const uint32_t exp_ends_bytes = ng * 8u;
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t fc_padded = tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
                        if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + fc_padded + codes_bytes > in_len) {
                            return TQEX_CODEC_ERR_CORRUPT_INPUT;
                        }
                    } else {
                        const uint32_t exp_ends_bytes =
                            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t bytes_padded = tzdb_align_up_u64(sh.total_dict_bytes, 8u);
                        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) ||
                            sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + bytes_padded + codes_bytes > in_len) {
                            return TQEX_CODEC_ERR_CORRUPT_INPUT;
                        }
                    }
                    meta.dict_entries = sh.dict_entries;
                    meta.empty_code = sh.empty_code;
                    meta.has_null = sh.has_null;
                    meta.bit_width = sh.code_bytes * 8u;
                    meta.bytes_len = sh.total_dict_bytes;
                }
            } else {
                return TQEX_CODEC_ERR_UNSUPPORTED;
            }

            VarcharBatchJob job{};
            job.in_off = inner_offsets[i];
            job.bytes_off = meta.bytes_off;
            job.dict_ends_off = meta.dict_ends_off;
            job.codes_off = meta.codes_off;
            job.row_count = c.row_count;
            job.in_len = in_len;
            job.dict_entries = meta.dict_entries;
            job.bytes_len = meta.bytes_len;
            job.orig_idx = i;
            job.flags = static_cast<uint32_t>(c.validity_mode) | (skip_hdr ? 0x100u : 0u);

            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                const uint32_t rtiles =
                    (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t btiles =
                    (meta.bytes_len > 0u) ? ((meta.bytes_len + kCopyTileBytes - 1u) / kCopyTileBytes)
                                          : 0u;
                const uint32_t etiles =
                    (meta.dict_entries + kDecodeTileRows - 1u) / kDecodeTileRows;
                sub_row_tiles += rtiles;
                sub_byte_tiles += btiles;
                sub_entry_tiles += etiles;
                job.row_tile_end = sub_row_tiles;
                job.byte_tile_end = sub_byte_tiles;
                job.entry_tile_end = sub_entry_tiles;
                sub_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                const_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                raw_row_tiles += rtiles;
                job.row_tile_end = raw_row_tiles;
                raw_jobs.push_back(job);
            } else {
                const uint32_t rtiles =
                    (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t gtiles =
                    (fc_ng > 0u) ? ((fc_ng + kBlockThreads - 1u) / kBlockThreads) : 1u;
                fc_row_tiles += rtiles;
                fc_group_tiles += gtiles;
                job.row_tile_end = fc_row_tiles;
                job.group_tile_end = fc_group_tiles;
                fc_jobs.push_back(job);
            }

            // 16-byte align every RG's dictionary byte slice for vectorized uint4 loads.
            total_bytes = tzdb_align_up_u64(total_bytes + meta.bytes_len, 16u);
            total_dict_entries += meta.dict_entries;
            total_rows += c.row_count;
        }

        if (total_bytes > out->bytes_cap || total_dict_entries > out->dict_ends_cap ||
            total_rows > out->codes_cap) {
            if (skip_hdr) continue; // Retry with exact header gather before failing overflow.
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if ((total_bytes > 0u && !out->d_bytes) ||
            (total_dict_entries > 0u && !out->d_dict_ends) ||
            (total_rows > 0u && !out->d_codes)) {
            if (skip_hdr) continue;
            return TQEX_CODEC_ERR_INVALID_ARG;
        }

        d_bytes = out->d_bytes;
        d_ends = out->d_dict_ends;
        d_codes = out->d_codes;
        d_weights = out->d_dict_weights;
        d_hash = out->d_dict_full_hash;
        d_len = out->d_dict_entry_len;

        if (!dst_is_device) {
            if (total_bytes > 0u) {
                if (!st_bytes.Alloc(static_cast<size_t>(total_bytes))) return TQEX_CODEC_ERR_DEVICE;
                d_bytes = st_bytes.ptr;
            }
            if (total_dict_entries > 0u) {
                if (!st_ends.Alloc(static_cast<size_t>(total_dict_entries))) {
                    return TQEX_CODEC_ERR_DEVICE;
                }
                d_ends = st_ends.ptr;
                if (out->d_dict_weights) {
                    if (!st_weights.Alloc(static_cast<size_t>(total_dict_entries))) {
                        return TQEX_CODEC_ERR_DEVICE;
                    }
                    d_weights = st_weights.ptr;
                }
                if (out->d_dict_full_hash) {
                    if (!st_hash.Alloc(static_cast<size_t>(total_dict_entries))) {
                        return TQEX_CODEC_ERR_DEVICE;
                    }
                    d_hash = st_hash.ptr;
                }
                if (out->d_dict_entry_len) {
                    if (!st_len.Alloc(static_cast<size_t>(total_dict_entries))) {
                        return TQEX_CODEC_ERR_DEVICE;
                    }
                    d_len = st_len.ptr;
                }
            }
            if (total_rows > 0u) {
                if (!st_codes.Alloc(static_cast<size_t>(total_rows))) return TQEX_CODEC_ERR_DEVICE;
                d_codes = st_codes.ptr;
            }
        }

        if (d_weights != nullptr && total_dict_entries > 0u) {
            if (hipMemsetAsync(d_weights, 0,
                               static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }

        // Combined error flag (first 16B) + optional VarcharBatchMetaOut[num_chunks] readback.
        const size_t meta_u32_count =
            4u + (skip_hdr ? (static_cast<size_t>(num_chunks) * 4u) : 0u);
        if (!ws.d_vbatch_meta.Ensure(meta_u32_count) ||
            hipMemsetAsync(ws.d_vbatch_meta.ptr, 0, meta_u32_count * sizeof(uint32_t), stream) !=
                hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        uint32_t *d_err = ws.d_vbatch_meta.ptr;
        VarcharBatchMetaOut *d_vmeta_out =
            skip_hdr ? reinterpret_cast<VarcharBatchMetaOut *>(ws.d_vbatch_meta.ptr + 4u)
                     : nullptr;

        // Pack all VARCHAR job groups into ONE descriptor array and upload with ONE H2D.
        all_jobs.clear();
        all_jobs.reserve(sub_jobs.size() + const_jobs.size() + raw_jobs.size() + fc_jobs.size());
        auto append_vgroup = [&](const std::vector<VarcharBatchJob> &g) -> size_t {
            const size_t off = all_jobs.size();
            all_jobs.insert(all_jobs.end(), g.begin(), g.end());
            return off;
        };
        const size_t off_sub = append_vgroup(sub_jobs);
        const size_t off_const = append_vgroup(const_jobs);
        const size_t off_raw = append_vgroup(raw_jobs);
        const size_t off_fc = append_vgroup(fc_jobs);

        if (!all_jobs.empty()) {
            const size_t jobs_bytes = all_jobs.size() * sizeof(VarcharBatchJob);
            if (!ws.d_varchar_jobs.Ensure(all_jobs.size())) return TQEX_CODEC_ERR_DEVICE;
            const void *jobs_src_ptr = all_jobs.data();
            if (jobs_bytes <= kMaxPinnedStageBytes && ws.h_pinned.Ensure(jobs_bytes)) {
                std::memcpy(ws.h_pinned.ptr, all_jobs.data(), jobs_bytes);
                jobs_src_ptr = ws.h_pinned.ptr;
            }
            if (hipMemcpyAsync(ws.d_varchar_jobs.ptr, jobs_src_ptr, jobs_bytes,
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }
        lease.MarkStreamDirty();

        // Launch batched multi-RG VARCHAR decode kernels (at most 3-4 launches total for ALL RGs!).
        if (!sub_jobs.empty()) {
            const uint32_t dgrid =
                std::min<uint32_t>(static_cast<uint32_t>(sub_jobs.size()), kMaxGridBlocks);
            BatchDecodeVarcharDictSubstreamDictKernel<<<dgrid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                inner_dev_base, d_bytes, d_ends, d_hash, d_len, d_vmeta_out, d_err);
            if (sub_byte_tiles > 0u) {
                const uint32_t bgrid = std::min<uint32_t>(sub_byte_tiles, kMaxGridBlocks);
                BatchCopyVarcharDictBytesKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                    sub_byte_tiles, inner_dev_base, d_ends, d_bytes, d_err);
            }
            if ((d_hash != nullptr || d_len != nullptr) && sub_entry_tiles > 0u) {
                const uint32_t egrid = std::min<uint32_t>(sub_entry_tiles, kMaxGridBlocks);
                BatchHashLocalDictEntriesKernel<<<egrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                    sub_entry_tiles, inner_dev_base, d_bytes, d_ends, d_hash, d_len, d_err);
            }
            if (sub_row_tiles > 0u) {
                const uint32_t rgrid = std::min<uint32_t>(sub_row_tiles, kMaxGridBlocks);
                BatchDecodeVarcharByteSplitCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                    sub_row_tiles, inner_dev_base, d_codes, d_weights, d_err);
            }
        }
        if (!const_jobs.empty()) {
            const uint32_t grid = std::min<uint32_t>(const_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharConstKernel<<<grid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_const, static_cast<uint32_t>(const_jobs.size()),
                const_row_tiles, inner_dev_base, d_bytes, d_ends, d_codes, d_weights, d_hash, d_len,
                d_vmeta_out, d_err);
        }
        if (!raw_jobs.empty()) {
            const uint32_t grid = std::min<uint32_t>(raw_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharRawKernel<<<grid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_raw, static_cast<uint32_t>(raw_jobs.size()),
                raw_row_tiles, inner_dev_base, d_bytes, d_ends, d_codes, d_weights, d_hash, d_len,
                d_vmeta_out, d_err);
        }
        if (!fc_jobs.empty()) {
            const uint32_t ggrid = std::min<uint32_t>(fc_group_tiles, kMaxGridBlocks);
            BatchDecodeVarcharFcDictGroupsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_fc, static_cast<uint32_t>(fc_jobs.size()),
                fc_group_tiles, inner_dev_base, d_bytes, d_ends, d_hash, d_len, d_vmeta_out, d_err);
            if (fc_row_tiles > 0u) {
                const uint32_t rgrid = std::min<uint32_t>(fc_row_tiles, kMaxGridBlocks);
                BatchDecodeVarcharFcCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_fc, static_cast<uint32_t>(fc_jobs.size()),
                    fc_row_tiles, inner_dev_base, d_codes, d_weights, d_err);
            }
        }

        const size_t meta_bytes = meta_u32_count * sizeof(uint32_t);
        const uint32_t *h_vmeta_ptr = nullptr;
        if (meta_bytes <= kMaxPinnedStageBytes && ws.h_pinned_valid.Ensure(meta_bytes)) {
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(ws.h_pinned_valid.ptr, ws.d_vbatch_meta.ptr, meta_bytes,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = reinterpret_cast<const uint32_t *>(ws.h_pinned_valid.ptr);
        } else {
            h_vmeta_raw.resize(meta_u32_count);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_vmeta_raw.data(), ws.d_vbatch_meta.ptr, meta_bytes,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = h_vmeta_raw.data();
        }
        lease.ClearStreamDirty();

        const uint32_t h_err = h_vmeta_ptr[0];
        if ((h_err & 1u) != 0u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        if ((h_err & 2u) != 0u) {
            if (skip_hdr) continue; // Hint mismatch -> fall back to exact header gather.
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (skip_hdr) {
            const auto *h_vmeta =
                reinterpret_cast<const VarcharBatchMetaOut *>(h_vmeta_ptr + 4u);
            for (uint32_t i = 0u; i < num_chunks; ++i) {
                out->out_rg_meta[i].empty_code = h_vmeta[i].empty_code;
                out->out_rg_meta[i].has_null = static_cast<uint8_t>(h_vmeta[i].has_null);
                out->out_rg_meta[i].bit_width = h_vmeta[i].bit_width;
            }
        }
        break;
    }

    if (!dst_is_device) {
        if (total_bytes > 0u &&
            hipMemcpyAsync(out->d_bytes, d_bytes, static_cast<size_t>(total_bytes),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_ends, d_ends,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (total_rows > 0u &&
            hipMemcpyAsync(out->d_codes, d_codes,
                           static_cast<size_t>(total_rows) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (out->d_dict_weights && total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_weights, d_weights,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (out->d_dict_full_hash && total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_full_hash, d_hash,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (out->d_dict_entry_len && total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_entry_len, d_len,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
    }
    return TQEX_CODEC_OK;
}

// ============================================================================
// Exported C API Implementation: Zero-GPU CPU Reference Decoders
// ============================================================================

extern "C" int32_t tqex_cpu_block_decompress_v1(int32_t codec, const uint8_t *src,
                                                uint32_t src_bytes, uint8_t *dst,
                                                uint32_t expected_dst_bytes,
                                                uint32_t *out_actual_bytes) {
    using namespace tqex_tzdb_internal;
    if (out_actual_bytes) *out_actual_bytes = 0u;
    if ((src_bytes > 0u && !src) || (expected_dst_bytes > 0u && !dst)) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }

    int32_t rc = TQEX_CODEC_OK;
    if (codec == TQEX_CODEC_NONE) {
        if (src_bytes != expected_dst_bytes) {
            return (src_bytes > expected_dst_bytes) ? TQEX_CODEC_ERR_OUTPUT_OVERFLOW
                                                    : TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (src_bytes > 0u) std::memcpy(dst, src, src_bytes);
    } else if (codec == TQEX_CODEC_SNAPPY) {
        rc = CpuDecodeSnappy(src, src_bytes, dst, expected_dst_bytes);
    } else if (codec == TQEX_CODEC_LZ4_RAW) {
        rc = CpuDecodeLz4Raw(src, src_bytes, dst, expected_dst_bytes);
    } else if (codec == TQEX_CODEC_RANS_32) {
        rc = CpuDecodeRans32(src, src_bytes, dst, expected_dst_bytes);
    } else if (codec == TQEX_CODEC_LZ4_RANS) {
        if (expected_dst_bytes == 0u) {
            rc = (src_bytes == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
        } else if (src_bytes < TZDB_RANS32_HEADER_BYTES) {
            rc = TQEX_CODEC_ERR_CORRUPT_INPUT;
        } else {
            const uint32_t rans_raw = tzdb_read_u32_le(src);
            const uint64_t max_lz4 =
                static_cast<uint64_t>(expected_dst_bytes) + (expected_dst_bytes / 255u) + 32u;
            if (rans_raw < 4u) {
                rc = TQEX_CODEC_ERR_CORRUPT_INPUT;
            } else if (rans_raw > max_lz4) {
                rc = TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            } else {
                std::vector<uint8_t> tmp(rans_raw);
                rc = CpuDecodeRans32(src, src_bytes, tmp.data(), rans_raw);
                if (rc == TQEX_CODEC_OK) {
                    const uint32_t lz4_len = tzdb_read_u32_le(tmp.data());
                    if (lz4_len != rans_raw - 4u) {
                        rc = TQEX_CODEC_ERR_CORRUPT_INPUT;
                    } else {
                        rc = CpuDecodeLz4Raw(tmp.data() + 4u, lz4_len, dst, expected_dst_bytes);
                    }
                }
            }
        }
    } else {
        return TQEX_CODEC_ERR_UNSUPPORTED;
    }

    if (rc == TQEX_CODEC_OK && out_actual_bytes) *out_actual_bytes = expected_dst_bytes;
    return rc;
}

extern "C" int32_t tqex_cpu_tzdb_decompress_outer_v1(uint8_t outer_codec, const uint8_t *src,
                                                     uint32_t src_bytes, uint8_t *dst,
                                                     uint32_t expected_uncompressed_bytes) {
    using namespace tqex_tzdb_internal;
    if (expected_uncompressed_bytes == 0u) {
        return (src_bytes == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    if (!src || !dst) return TQEX_CODEC_ERR_INVALID_ARG;

    if (outer_codec == TQEX_CODEC_NONE) {
        if (src_bytes != expected_uncompressed_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(dst, src, src_bytes);
        return TQEX_CODEC_OK;
    }

    if (src_bytes < sizeof(TzdbOuterFrameHeader)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    TzdbOuterFrameHeader fhdr{};
    std::memcpy(&fhdr, src, sizeof(fhdr));
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        fhdr.uncompressed_bytes != expected_uncompressed_bytes) {
        return TQEX_CODEC_ERR_CORRUPT_INPUT;
    }

    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > src_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;

    const uint8_t *pay_base = src + hdr_total;
    const uint64_t pay_avail = static_cast<uint64_t>(src_bytes) - hdr_total;
    uint32_t dst_pos = 0u;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        TzdbOuterBlockDesc bd{};
        std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const int32_t rc = tqex_cpu_block_decompress_v1(
            static_cast<int32_t>(bd.codec), pay_base + bd.payload_offset, bd.compressed_bytes,
            dst + dst_pos, bd.uncompressed_bytes, nullptr);
        if (rc != TQEX_CODEC_OK) return rc;
        dst_pos += bd.uncompressed_bytes;
    }
    return (dst_pos == expected_uncompressed_bytes) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
}

extern "C" int32_t tqex_cpu_tzdb_decode_fixed_chunk_v1(const TzdbFixedDecodeChunkDesc *desc,
                                                       const uint8_t *src_chunk, void *dst_values,
                                                       uint64_t *dst_valid_bits) {
    using namespace tqex_tzdb_internal;
    if (!desc) return TQEX_CODEC_ERR_INVALID_ARG;
    const uint32_t eb = desc->elem_bytes;
    if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (desc->row_count == 0u) return TQEX_CODEC_OK;
    if (!dst_values) return TQEX_CODEC_ERR_INVALID_ARG;

    auto *out = reinterpret_cast<uint8_t *>(dst_values);
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(out, 0, static_cast<size_t>(desc->row_count) * eb);
        CpuWriteValidMask(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TQEX_CODEC_OK;
    }
    if (!src_chunk && desc->compressed_bytes > 0u) return TQEX_CODEC_ERR_INVALID_ARG;

    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TQEX_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        const int32_t outer_rc = tqex_cpu_tzdb_decompress_outer_v1(
            desc->outer_codec, src_chunk, desc->compressed_bytes, inner.data(),
            desc->uncompressed_bytes);
        if (outer_rc != TQEX_CODEC_OK) return outer_rc;
        in = inner.data();
    }

    const uint32_t in_len = desc->uncompressed_bytes;
    const uint32_t vbytes =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
    if (vbytes > in_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    const uint8_t *vptr = (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
    CpuWriteValidMask(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
    if (desc->inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (eb == 16u) ? 16u : 8u;
        if (in_len < need + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            std::memcpy(out + static_cast<size_t>(r) * eb, in, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RAW_FIXED) {
        TzdbInnerRawFixedHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t need = sizeof(hdr) + static_cast<uint64_t>(desc->row_count) * eb;
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || need + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        std::memcpy(out, in + sizeof(hdr), static_cast<size_t>(desc->row_count) * eb);
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RLE) {
        TzdbInnerRleHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t vals_padded = tzdb_align_up_u32(hdr.num_runs * eb, 4u);
        const uint64_t need = sizeof(hdr) + vals_padded + static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.num_runs == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            need + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vals = in + sizeof(hdr);
        const uint8_t *lens = vals + vals_padded;
        uint32_t row = 0u;
        for (uint32_t run = 0u; run < hdr.num_runs; ++run) {
            const uint32_t rlen = tzdb_read_u32_le(lens + static_cast<size_t>(run) * 4u);
            if (rlen > desc->row_count - row) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            const uint8_t *vp = vals + static_cast<size_t>(run) * eb;
            for (uint32_t k = 0u; k < rlen; ++k) {
                std::memcpy(out + static_cast<size_t>(row + k) * eb, vp, eb);
            }
            row += rlen;
        }
        return (row == desc->row_count) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    if (desc->inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(desc->row_count, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t base_u64 = 0ULL;
        std::memcpy(&base_u64, &hdr.base_val, 8u);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint64_t val = base_u64 + tzdb_unpack_u64(packed, r, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DELTA_FOR_BP) {
        TzdbInnerDeltaForBpHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t nd = (desc->row_count > 1u) ? (desc->row_count - 1u) : 0u;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t acc = 0ULL, min_d = 0ULL;
        std::memcpy(&acc, &hdr.first_val, 8u);
        std::memcpy(&min_d, &hdr.min_delta, 8u);
        std::memcpy(out, &acc, eb);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 1u; r < desc->row_count; ++r) {
            acc += min_d + tzdb_unpack_u64(packed, r - 1u, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(desc->row_count, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, hdr.bit_width);
            if (code >= hdr.num_dict) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb, dvals + static_cast<size_t>(code) * eb, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t planes_bytes =
            static_cast<uint64_t>(hdr.active_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + planes_bytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *planes = in + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            if (eb > 8u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            uint64_t acc = hdr.base_val;
            std::memcpy(out, &acc, eb);
            for (uint32_t r = 1u; r < desc->row_count; ++r) {
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * desc->row_count + r])
                          << (b * 8u);
                }
                const uint64_t sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                acc += sdelta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
            }
        } else if (eb == 16u) {
            std::memset(out, 0, static_cast<size_t>(desc->row_count) * 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                const uint8_t *pb = planes + static_cast<size_t>(b) * desc->row_count;
                for (uint32_t r = 0u; r < desc->row_count; ++r) {
                    out[static_cast<size_t>(r) * 16u + b] = pb[r];
                }
            }
        } else {
            for (uint32_t r = 0u; r < desc->row_count; ++r) {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    delta |= static_cast<uint64_t>(
                                 planes[static_cast<size_t>(b) * desc->row_count + r])
                             << (b * 8u);
                }
                const uint64_t val = hdr.base_val + delta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
            }
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes =
            static_cast<uint64_t>(hdr.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_dict == 0u || hdr.num_dict > 65536u || hdr.num_rows != desc->row_count ||
            hdr.elem_bytes != eb || (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dict_padded + cbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *cplanes = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            uint32_t code = static_cast<uint32_t>(cplanes[r]);
            if (hdr.code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cplanes[static_cast<size_t>(desc->row_count) + r])
                        << 8u;
            }
            if (code >= hdr.num_dict) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb, dvals + static_cast<size_t>(code) * eb,
                        eb);
        }
        return TQEX_CODEC_OK;
    }
    return TQEX_CODEC_ERR_UNSUPPORTED;
}

extern "C" int32_t tqex_cpu_tzdb_decode_varchar_chunk_v1(const TzdbVarcharDecodeChunkDesc *desc,
                                                         const uint8_t *src_chunk,
                                                         uint32_t *dst_offsets,
                                                         uint8_t *dst_bytes, size_t dst_bytes_cap,
                                                         uint64_t *dst_valid_bits,
                                                         size_t *out_total_bytes) {
    using namespace tqex_tzdb_internal;
    if (!desc || !dst_offsets || !out_total_bytes) return TQEX_CODEC_ERR_INVALID_ARG;
    *out_total_bytes = 0u;

    if (desc->row_count == 0u) {
        dst_offsets[0] = 0u;
        return TQEX_CODEC_OK;
    }

    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_offsets, 0, (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        CpuWriteValidMask(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TQEX_CODEC_OK;
    }

    if (!src_chunk && desc->compressed_bytes > 0u) return TQEX_CODEC_ERR_INVALID_ARG;
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TQEX_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        const int32_t outer_rc = tqex_cpu_tzdb_decompress_outer_v1(
            desc->outer_codec, src_chunk, desc->compressed_bytes, inner.data(),
            desc->uncompressed_bytes);
        if (outer_rc != TQEX_CODEC_OK) return outer_rc;
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;

    if (desc->inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharConstHeader hdr{};
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != desc->row_count || sizeof(hdr) + hdr.str_len + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vptr = (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        const auto *vwords = reinterpret_cast<const uint64_t *>(vptr);
        size_t need_bytes = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid) need_bytes += hdr.str_len;
        }
        *out_total_bytes = need_bytes;
        if (need_bytes > 0u && (!dst_bytes || dst_bytes_cap < need_bytes)) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        CpuWriteValidMask(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid && hdr.str_len > 0u) {
                std::memcpy(dst_bytes + pos, in + sizeof(hdr), hdr.str_len);
                pos += hdr.str_len;
            }
            dst_offsets[r + 1u] = pos;
        }
        return TQEX_CODEC_OK;
    }

    if (desc->inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharRawHeader hdr{};
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t off_bytes =
            sizeof(hdr) + (static_cast<uint64_t>(desc->row_count) + 1ULL) * 4ULL;
        if (hdr.num_rows != desc->row_count || off_bytes + hdr.total_bytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        *out_total_bytes = hdr.total_bytes;
        if (hdr.total_bytes > 0u && (!dst_bytes || dst_bytes_cap < hdr.total_bytes)) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        std::memcpy(dst_offsets, in + sizeof(hdr),
                    (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        if (hdr.total_bytes > 0u) {
            std::memcpy(dst_bytes, in + off_bytes, hdr.total_bytes);
        }
        const uint8_t *vptr = (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        CpuWriteValidMask(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        return TQEX_CODEC_OK;
    }

    if (desc->inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharFcDictHeader fh{};
        std::memcpy(&fh, in, sizeof(fh));
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const size_t off_ro = sizeof(fh);
        const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
        const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
        const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(desc->row_count, fh.bit_width)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }

        // Reconstruct dictionary entries on CPU.
        std::vector<uint8_t> dict_buf(fh.total_dict_bytes);
        std::vector<uint32_t> dict_off(fh.dict_entries + 1u, 0u);
        const uint8_t *fc = in + off_fc;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t e_begin = g * fh.restart_interval;
            const uint32_t e_end =
                std::min<uint32_t>(e_begin + fh.restart_interval, fh.dict_entries);
            uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
            uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
            if (fpos > fh.fc_stream_bytes || opos > fh.total_dict_bytes) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            uint32_t prev_off = 0u;
            uint32_t prev_len = 0u;
            for (uint32_t e = e_begin; e < e_end; ++e) {
                if (fpos + 2u > fh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t lcp = fc[fpos++];
                uint32_t slen = fc[fpos++];
                if (slen == 255u) {
                    if (fpos + 4u > fh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    slen = tzdb_read_u32_le(fc + fpos);
                    fpos += 4u;
                }
                if (lcp > prev_len || slen > fh.fc_stream_bytes - fpos) {
                    return TQEX_CODEC_ERR_CORRUPT_INPUT;
                }
                const uint32_t flen = lcp + slen;
                if (flen > fh.total_dict_bytes - opos) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                dict_off[e] = opos;
                if (lcp > 0u) std::memcpy(dict_buf.data() + opos, dict_buf.data() + prev_off, lcp);
                if (slen > 0u) std::memcpy(dict_buf.data() + opos + lcp, fc + fpos, slen);
                prev_off = opos;
                prev_len = flen;
                fpos += slen;
                opos += flen;
                dict_off[e + 1u] = opos;
            }
        }

        const uint8_t *packed = in + off_codes;
        size_t need_bytes = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code >= fh.dict_entries) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need_bytes += (dict_off[code + 1u] - dict_off[code]);
        }
        *out_total_bytes = need_bytes;
        if (need_bytes > 0u && (!dst_bytes || dst_bytes_cap < need_bytes)) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }

        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t d0 = dict_off[code];
                const uint32_t dlen = dict_off[code + 1u] - d0;
                if (dlen > 0u) {
                    std::memcpy(dst_bytes + pos, dict_buf.data() + d0, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TQEX_CODEC_OK;
    }

    if (desc->inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        TzdbInnerVarcharDictSubstreamHeader sh{};
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (sh.num_rows != desc->row_count || sh.dict_entries == 0u ||
            (sh.code_bytes < 1u || sh.code_bytes > 3u)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }

        const size_t off_ends = sizeof(sh);
        std::vector<uint32_t> dict_ends(sh.dict_entries, 0u);
        std::vector<uint8_t> fc_dict_buf;
        const uint8_t *db = nullptr;
        const uint8_t *cp = nullptr;
        bool is_backwards = (sh.bytes_backwards != 0u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint32_t exp_ends_bytes = ng * 8u;
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            fc_dict_buf.resize(sh.total_dict_bytes);
            const uint8_t *fc = in + off_fc;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    return TQEX_CODEC_ERR_CORRUPT_INPUT;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    if (lcp > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos, fc_dict_buf.data() + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos + lcp, fc + fpos, slen);
                    }
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                    dict_ends[e] = opos;
                }
            }
            db = fc_dict_buf.empty() ? nullptr : fc_dict_buf.data();
            cp = in + off_codes;
            is_backwards = false;
        } else {
            const uint32_t exp_ends_bytes =
                (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
            const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
            if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            if (sh.ends_mode == 0u) {
                std::memcpy(dict_ends.data(), in + off_ends,
                            static_cast<size_t>(sh.dict_entries) * sizeof(uint32_t));
            } else {
                uint32_t acc = 0u;
                for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                    const uint32_t ln = static_cast<uint32_t>(
                        CpuReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                    if (ln > sh.total_dict_bytes - acc) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    acc += ln;
                    dict_ends[e] = acc;
                }
            }
            db = in + off_bytes;
            cp = in + off_codes;
        }
        if (dict_ends[0] != 0u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            if (dict_ends[e] < dict_ends[e - 1u] || dict_ends[e] > sh.total_dict_bytes) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
        }

        auto read_code = [&](uint32_t r) -> uint32_t {
            uint32_t c = static_cast<uint32_t>(cp[r]);
            if (sh.code_bytes >= 2u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) + r]) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) * 2u + r])
                     << 16u;
            }
            return c;
        };

        size_t need_bytes = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code >= sh.dict_entries) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need_bytes += (dict_ends[code] - dict_ends[code - 1u]);
        }
        *out_total_bytes = need_bytes;
        if (need_bytes > 0u && (!dst_bytes || dst_bytes_cap < need_bytes)) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t e0 = dict_ends[code - 1u];
                const uint32_t e1 = dict_ends[code];
                const uint32_t dlen = e1 - e0;
                if (dlen > 0u) {
                    const uint8_t *sp =
                        is_backwards ? (db + (sh.total_dict_bytes - e1)) : (db + e0);
                    std::memcpy(dst_bytes + pos, sp, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TQEX_CODEC_OK;
    }

    return TQEX_CODEC_ERR_UNSUPPORTED;
}

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupTzdbCodecNoopKernel() {}
} // namespace
void WarmupTzdbCodecModule(hipStream_t stream) {
    WarmupTzdbCodecNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

void DrainIdleTzdbCodecWorkspaces() {
    auto &pool = tqex_tzdb_internal::TzdbEncodeWorkspacePool::Instance();
    uint32_t claimed_mask = 0u;
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        for (uint32_t i = 0u; i < tqex_tzdb_internal::kTzdbPoolSlots; ++i) {
            if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id >= 0) {
                pool.busy_mask |= (1u << i);
                claimed_mask |= (1u << i);
            }
        }
    }
    if (claimed_mask == 0u) return;
    int saved_dev = -1;
    const bool had_dev = (hipGetDevice(&saved_dev) == hipSuccess);
    for (uint32_t i = 0u; i < tqex_tzdb_internal::kTzdbPoolSlots; ++i) {
        if ((claimed_mask & (1u << i)) == 0u) continue;
        const int slot_dev = pool.slots[i].device_id;
        if (slot_dev >= 0) {
            int cur_dev = -1;
            if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev != slot_dev) {
                (void)hipSetDevice(slot_dev);
            }
            pool.slots[i].FreeDeviceWorkspaces();
        }
    }
    if (had_dev && saved_dev >= 0) {
        (void)hipSetDevice(saved_dev);
    }
    (void)hipGetLastError();
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        pool.busy_mask &= ~claimed_mask;
    }
}

// ============================================================================
// Internal Zero-Per-Wave-Sync Async Batch Decoders (VARCHAR Bitpacked & Fixed)
// ============================================================================

struct TzdbVarcharAsyncSession {
    tqex_tzdb_internal::TzdbEncodeWorkspaceLease lease;
    size_t job_stride = 0u;
    size_t job_slot_bytes = 0u;
    std::vector<tqex_tzdb_internal::VarcharBatchJob> sub_jobs;
    std::vector<tqex_tzdb_internal::VarcharBatchJob> const_jobs;
    std::vector<tqex_tzdb_internal::VarcharBatchJob> raw_jobs;
    std::vector<tqex_tzdb_internal::VarcharBatchJob> fc_jobs;
    std::vector<tqex_tzdb_internal::VarcharBatchJob> all_jobs;
};

void *TzdbVarcharAsyncBegin(uint32_t max_wave_chunks, void *stream_opaque) {
    using namespace tqex_tzdb_internal;
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return nullptr;
    auto *sess = new TzdbVarcharAsyncSession();
    if (!sess->lease.Acquire(dev, stream_opaque)) {
        delete sess;
        return nullptr;
    }
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();
    const size_t stride = std::max<size_t>(16u, static_cast<size_t>(max_wave_chunks));
    const size_t slot_bytes = AlignUp64(stride * sizeof(VarcharBatchJob));
    if (!ws.d_varchar_jobs.Ensure(2u * stride) ||
        !ws.h_pinned.Ensure(2u * slot_bytes) ||
        !ws.d_err.Ensure(1u) ||
        hipMemsetAsync(ws.d_err.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        delete sess;
        return nullptr;
    }
    sess->lease.MarkStreamDirty();
    sess->job_stride = stride;
    sess->job_slot_bytes = slot_bytes;
    sess->sub_jobs.reserve(stride);
    sess->const_jobs.reserve(stride);
    sess->raw_jobs.reserve(stride);
    sess->fc_jobs.reserve(stride);
    sess->all_jobs.reserve(stride);
    return static_cast<void *>(sess);
}

uint32_t *TzdbVarcharAsyncErrDevPtr(void *session_opaque) {
    if (!session_opaque) return nullptr;
    auto *sess = static_cast<TzdbVarcharAsyncSession *>(session_opaque);
    return sess->lease.ws().d_err.ptr;
}

void TzdbVarcharAsyncMarkSynced(void *session_opaque) {
    if (!session_opaque) return;
    auto *sess = static_cast<TzdbVarcharAsyncSession *>(session_opaque);
    sess->lease.ClearStreamDirty();
}

void TzdbVarcharAsyncDestroy(void *session_opaque) {
    if (!session_opaque) return;
    delete static_cast<TzdbVarcharAsyncSession *>(session_opaque);
}

int32_t TzdbVarcharAsyncEnqueueWave(void *session_opaque, int ring_slot,
                                    const ::TzdbVarcharDecodeChunkDesc *chunks,
                                    uint32_t num_chunks, const uint8_t *d_src_buf,
                                    const uint8_t *h_src_buf, size_t src_total_bytes,
                                    const uint8_t *seg_bw, const uint64_t *seg_packed_off,
                                    uint8_t *d_bytes, size_t bytes_cap, uint32_t *d_dict_ends,
                                    size_t dict_ends_cap, uint8_t *d_packed_base,
                                    uint32_t *d_dict_weights, ::TzdbVarcharDecodedRgMeta *out_rg_meta,
                                    bool weights_prezeroed, bool *out_did_sync) {
    using namespace tqex_tzdb_internal;
    if (out_did_sync) *out_did_sync = false;
    if (!session_opaque || !chunks || !seg_bw || !seg_packed_off || !out_rg_meta ||
        (ring_slot != 0 && ring_slot != 1)) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (num_chunks == 0u) return TQEX_CODEC_OK;

    auto *sess = static_cast<TzdbVarcharAsyncSession *>(session_opaque);
    if (static_cast<size_t>(num_chunks) > sess->job_stride) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();

    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].validity_mode != TZDB_VAL_ALL_NULL &&
            chunks[i].uncompressed_bytes > 0u &&
            chunks[i].outer_codec != TQEX_CODEC_NONE) {
            all_outer_none = false;
            break;
        }
    }

    std::vector<uint64_t> inner_offsets(num_chunks, 0ULL);
    const uint8_t *inner_dev_base = nullptr;
    bool host_hdr_ready = false;

    if (all_outer_none) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            if (c.validity_mode == TZDB_VAL_ALL_NULL || c.uncompressed_bytes == 0u) continue;
            if (c.compressed_bytes != c.uncompressed_bytes ||
                c.src_offset > src_total_bytes ||
                c.compressed_bytes > src_total_bytes - c.src_offset) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = c.src_offset;
        }
        inner_dev_base = d_src_buf;
        host_hdr_ready = (h_src_buf != nullptr);
    } else {
        std::vector<ChunkOuterMeta> outer_meta(num_chunks);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                           c.outer_codec, c.validity_mode};
        }
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, d_src_buf, src_total_bytes, /*src_is_device=*/true, stream, ws, ws.d_inner,
            inner_offsets, /*host_src_hint=*/h_src_buf);
        if (outer_rc != TQEX_CODEC_OK) return outer_rc;
        sess->lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
        host_hdr_ready = false;
    }

    auto launch_wave = [&](bool host_parse, bool skip_hdr,
                           const std::vector<uint8_t> *h_all_hdrs,
                           uint32_t *wave_err_ptr,
                           VarcharBatchMetaOut *d_vmeta_out) -> int32_t {
        uint64_t total_bytes = 0ULL;
        uint64_t total_dict_entries = 0ULL;
        uint64_t total_rows = 0ULL;

        sess->sub_jobs.clear();
        sess->const_jobs.clear();
        sess->raw_jobs.clear();
        sess->fc_jobs.clear();
        uint32_t sub_row_tiles = 0u;
        uint32_t sub_byte_tiles = 0u;
        uint32_t const_row_tiles = 0u;
        uint32_t raw_row_tiles = 0u;
        uint32_t fc_row_tiles = 0u;
        uint32_t fc_group_tiles = 0u;

        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            const uint8_t bw = seg_bw[i];
            const uint64_t p_off = seg_packed_off[i];
            if ((p_off & 3ULL) != 0ULL) return TQEX_CODEC_ERR_INVALID_ARG;

            TzdbVarcharDecodedRgMeta &meta = out_rg_meta[i];
            std::memset(&meta, 0, sizeof(meta));
            meta.row_start = c.row_start;
            meta.row_count = c.row_count;
            meta.bytes_off = total_bytes;
            meta.dict_ends_off = total_dict_entries;
            meta.codes_off = total_rows;
            meta.empty_code = TZDB_NO_EMPTY_CODE;

            const uint32_t bp_flags = 0x200u | (static_cast<uint32_t>(bw) << 16u);
            if (c.validity_mode == TZDB_VAL_ALL_NULL) {
                meta.dict_entries = 1u;
                meta.has_null = (c.row_count > 0u) ? 1u : 0u;
                meta.bytes_len = 0u;
                meta.bit_width = 0u;

                VarcharBatchJob job{};
                job.in_off = 0ULL;
                job.bytes_off = meta.bytes_off;
                job.dict_ends_off = meta.dict_ends_off;
                job.codes_off = p_off >> 2u;
                job.row_count = c.row_count;
                job.in_len = 0u;
                job.dict_entries = 1u;
                job.bytes_len = 0u;
                job.orig_idx = i;
                job.flags = static_cast<uint32_t>(TZDB_VAL_ALL_NULL) | bp_flags;
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                sess->const_jobs.push_back(job);

                total_dict_entries += 1u;
                total_rows += c.row_count;
                continue;
            }

            const uint32_t in_len = c.uncompressed_bytes;
            const uint8_t *h_hdr = nullptr;
            if (host_parse) {
                h_hdr = h_src_buf + inner_offsets[i];
            } else if (!skip_hdr && h_all_hdrs != nullptr) {
                h_hdr = h_all_hdrs->data() + static_cast<size_t>(i) * 32u;
            }
            uint32_t fc_ng = 0u;

            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharDictSubstreamHeader sh{};
                    std::memcpy(&sh, h_hdr, sizeof(sh));
                    const uint64_t codes_bytes =
                        static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(c.row_count);
                    if (sh.num_rows != c.row_count || sh.dict_entries == 0u ||
                        sh.code_bytes < 1u || sh.code_bytes > 3u) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    if (sh.ends_mode == 2u) {
                        const uint32_t ng =
                            (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                        const uint32_t exp_ends_bytes = ng * 8u;
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t fc_padded = tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
                        if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + fc_padded + codes_bytes > in_len) {
                            return TQEX_CODEC_ERR_CORRUPT_INPUT;
                        }
                    } else {
                        const uint32_t exp_ends_bytes =
                            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t bytes_padded = tzdb_align_up_u64(sh.total_dict_bytes, 8u);
                        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) ||
                            sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + bytes_padded + codes_bytes > in_len) {
                            return TQEX_CODEC_ERR_CORRUPT_INPUT;
                        }
                    }
                    meta.dict_entries = sh.dict_entries;
                    meta.empty_code = sh.empty_code;
                    meta.has_null = sh.has_null;
                    meta.bit_width = sh.code_bytes * 8u;
                    meta.bytes_len = sh.total_dict_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                if (skip_hdr) {
                    meta.dict_entries = 2u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharConstHeader ch{};
                    std::memcpy(&ch, h_hdr, sizeof(ch));
                    if (ch.num_rows != c.row_count || sizeof(ch) + ch.str_len + vbytes > in_len) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = 2u;
                    meta.empty_code = (ch.str_len == 0u) ? 1u : TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = 1u;
                    meta.bytes_len = ch.str_len;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                if (skip_hdr) {
                    meta.dict_entries = c.row_count + 1u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharRawHeader rh{};
                    std::memcpy(&rh, h_hdr, sizeof(rh));
                    const uint64_t need =
                        sizeof(rh) + (static_cast<uint64_t>(c.row_count) + 1ULL) * 4ULL +
                        rh.total_bytes;
                    if (rh.num_rows != c.row_count || need + vbytes > in_len) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = c.row_count + 1u;
                    meta.empty_code = TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = tzdb_bits_required_u64(c.row_count);
                    meta.bytes_len = rh.total_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                    fc_ng = (c.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharFcDictHeader fh{};
                    std::memcpy(&fh, h_hdr, sizeof(fh));
                    if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    fc_ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t need = sizeof(fh) + static_cast<uint64_t>(fc_ng) * 8ULL +
                                          tzdb_align_up_u64(fh.fc_stream_bytes, 4u) +
                                          fh.codes_bytes;
                    if (need > in_len ||
                        fh.codes_bytes < tzdb_bitpack_bytes_u32(c.row_count, fh.bit_width)) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = fh.dict_entries;
                    meta.empty_code = fh.empty_code;
                    meta.has_null = fh.has_null;
                    meta.bit_width = fh.bit_width;
                    meta.bytes_len = fh.total_dict_bytes;
                }
            } else {
                return TQEX_CODEC_ERR_UNSUPPORTED;
            }

            const uint64_t max_allowed_entries =
                (bw == 0u) ? 1ULL : ((bw >= 32u) ? (1ULL << 32u) : (1ULL << bw));
            if (static_cast<uint64_t>(meta.dict_entries) > max_allowed_entries) {
                return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
            }

            VarcharBatchJob job{};
            job.in_off = inner_offsets[i];
            job.bytes_off = meta.bytes_off;
            job.dict_ends_off = meta.dict_ends_off;
            job.codes_off = p_off >> 2u;
            job.row_count = c.row_count;
            job.in_len = in_len;
            job.dict_entries = meta.dict_entries;
            job.bytes_len = meta.bytes_len;
            job.orig_idx = i;
            job.flags = static_cast<uint32_t>(c.validity_mode) | (skip_hdr ? 0x100u : 0u) | bp_flags;

            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                const uint32_t rtiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t btiles =
                    (meta.bytes_len > 0u)
                        ? ((meta.bytes_len + kCopyTileBytes - 1u) / kCopyTileBytes)
                        : 0u;
                sub_row_tiles += rtiles;
                sub_byte_tiles += btiles;
                job.row_tile_end = sub_row_tiles;
                job.byte_tile_end = sub_byte_tiles;
                job.entry_tile_end = 0u;
                sess->sub_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                sess->const_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                raw_row_tiles += rtiles;
                job.row_tile_end = raw_row_tiles;
                sess->raw_jobs.push_back(job);
            } else {
                const uint32_t rtiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t gtiles =
                    (fc_ng > 0u) ? ((fc_ng + kBlockThreads - 1u) / kBlockThreads) : 1u;
                fc_row_tiles += rtiles;
                fc_group_tiles += gtiles;
                job.row_tile_end = fc_row_tiles;
                job.group_tile_end = fc_group_tiles;
                sess->fc_jobs.push_back(job);
            }

            total_bytes = tzdb_align_up_u64(total_bytes + meta.bytes_len, 16u);
            total_dict_entries += meta.dict_entries;
            total_rows += c.row_count;
        }

        if (total_bytes > bytes_cap || total_dict_entries > dict_ends_cap) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (!weights_prezeroed && d_dict_weights != nullptr && total_dict_entries > 0u) {
            if (hipMemsetAsync(d_dict_weights, 0,
                               static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }

        sess->all_jobs.clear();
        auto append_vgroup = [&](const std::vector<VarcharBatchJob> &g) -> size_t {
            const size_t off = sess->all_jobs.size();
            sess->all_jobs.insert(sess->all_jobs.end(), g.begin(), g.end());
            return off;
        };
        const size_t off_sub = append_vgroup(sess->sub_jobs);
        const size_t off_const = append_vgroup(sess->const_jobs);
        const size_t off_raw = append_vgroup(sess->raw_jobs);
        const size_t off_fc = append_vgroup(sess->fc_jobs);

        VarcharBatchJob *d_slot_jobs =
            ws.d_varchar_jobs.ptr + static_cast<size_t>(ring_slot) * sess->job_stride;
        if (!sess->all_jobs.empty()) {
            const size_t jobs_bytes = sess->all_jobs.size() * sizeof(VarcharBatchJob);
            uint8_t *h_slot =
                ws.h_pinned.ptr + static_cast<size_t>(ring_slot) * sess->job_slot_bytes;
            std::memcpy(h_slot, sess->all_jobs.data(), jobs_bytes);
            if (hipMemcpyAsync(d_slot_jobs, h_slot, jobs_bytes, hipMemcpyHostToDevice, stream) !=
                hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
        }
        sess->lease.MarkStreamDirty();

        auto *d_packed_u32 = reinterpret_cast<uint32_t *>(d_packed_base);
        if (!sess->sub_jobs.empty()) {
            const uint32_t dgrid =
                std::min<uint32_t>(static_cast<uint32_t>(sess->sub_jobs.size()), kMaxGridBlocks);
            BatchDecodeVarcharDictSubstreamDictKernel<<<dgrid, kBlockThreads, 0, stream>>>(
                d_slot_jobs + off_sub, static_cast<uint32_t>(sess->sub_jobs.size()),
                inner_dev_base, d_bytes, d_dict_ends, nullptr, nullptr, d_vmeta_out, wave_err_ptr);
            if (sub_byte_tiles > 0u) {
                const uint32_t bgrid = std::min<uint32_t>(sub_byte_tiles, kMaxGridBlocks);
                BatchCopyVarcharDictBytesKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                    d_slot_jobs + off_sub, static_cast<uint32_t>(sess->sub_jobs.size()),
                    sub_byte_tiles, inner_dev_base, d_dict_ends, d_bytes, wave_err_ptr);
            }
            if (sub_row_tiles > 0u) {
                const uint32_t rgrid = std::min<uint32_t>(sub_row_tiles, kMaxGridBlocks);
                BatchDecodeVarcharByteSplitCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    d_slot_jobs + off_sub, static_cast<uint32_t>(sess->sub_jobs.size()),
                    sub_row_tiles, inner_dev_base, d_packed_u32, d_dict_weights, wave_err_ptr);
            }
        }
        if (!sess->const_jobs.empty()) {
            const uint32_t grid = std::min<uint32_t>(const_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharConstKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_slot_jobs + off_const, static_cast<uint32_t>(sess->const_jobs.size()),
                const_row_tiles, inner_dev_base, d_bytes, d_dict_ends, d_packed_u32, d_dict_weights,
                nullptr, nullptr, d_vmeta_out, wave_err_ptr);
        }
        if (!sess->raw_jobs.empty()) {
            const uint32_t grid = std::min<uint32_t>(raw_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharRawKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_slot_jobs + off_raw, static_cast<uint32_t>(sess->raw_jobs.size()),
                raw_row_tiles, inner_dev_base, d_bytes, d_dict_ends, d_packed_u32, d_dict_weights,
                nullptr, nullptr, d_vmeta_out, wave_err_ptr);
        }
        if (!sess->fc_jobs.empty()) {
            const uint32_t ggrid = std::min<uint32_t>(fc_group_tiles, kMaxGridBlocks);
            BatchDecodeVarcharFcDictGroupsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_slot_jobs + off_fc, static_cast<uint32_t>(sess->fc_jobs.size()),
                fc_group_tiles, inner_dev_base, d_bytes, d_dict_ends, nullptr, nullptr, d_vmeta_out,
                wave_err_ptr);
            if (fc_row_tiles > 0u) {
                const uint32_t rgrid = std::min<uint32_t>(fc_row_tiles, kMaxGridBlocks);
                BatchDecodeVarcharFcCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    d_slot_jobs + off_fc, static_cast<uint32_t>(sess->fc_jobs.size()),
                    fc_row_tiles, inner_dev_base, d_packed_u32, d_dict_weights, wave_err_ptr);
            }
        }
        if (hipGetLastError() != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        return TQEX_CODEC_OK;
    };

    if (host_hdr_ready) {
        // Fast async path: zero per-wave hipStreamSynchronize; errors accumulate into ws.d_err.
        return launch_wave(/*host_parse=*/true, /*skip_hdr=*/false, nullptr, ws.d_err.ptr, nullptr);
    }

    // Compressed-outer fallback (e.g., GPU Zstd / LZ4): still uses fused direct bitpacking and
    // host_src_hint (zero GPU outer-header roundtrip), syncing only to read back per-RG meta.
    bool can_skip_hdr = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
            c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
            if (c.dict_entries == 0u || (c.dict_entries > 2u && c.total_dict_bytes == 0u)) {
                can_skip_hdr = false;
                break;
            }
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            if (c.dict_entries != 2u || c.total_dict_bytes > c.uncompressed_bytes) {
                can_skip_hdr = false;
                break;
            }
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            if (c.dict_entries != c.row_count + 1u || c.total_dict_bytes > c.uncompressed_bytes) {
                can_skip_hdr = false;
                break;
            }
        } else {
            return TQEX_CODEC_ERR_UNSUPPORTED;
        }
    }

    std::vector<ChunkOuterMeta> outer_meta(num_chunks);
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                       c.outer_codec, c.validity_mode};
    }

    const int max_passes = can_skip_hdr ? 2 : 1;
    std::vector<uint8_t> h_all_hdrs;
    std::vector<uint32_t> h_vmeta_raw;
    for (int pass = 0; pass < max_passes; ++pass) {
        const bool skip_hdr = (pass == 0 && can_skip_hdr);
        if (!skip_hdr) {
            h_all_hdrs.clear();
            if (!GatherBatch32BHeaders(outer_meta, inner_dev_base, inner_offsets, nullptr, stream,
                                       ws, h_all_hdrs)) {
                return TQEX_CODEC_ERR_DEVICE;
            }
            sess->lease.ClearStreamDirty();
        }
        const size_t meta_u32_count =
            4u + (skip_hdr ? (static_cast<size_t>(num_chunks) * 4u) : 0u);
        if (!ws.d_vbatch_meta.Ensure(meta_u32_count) ||
            hipMemsetAsync(ws.d_vbatch_meta.ptr, 0, meta_u32_count * sizeof(uint32_t), stream) !=
                hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        uint32_t *d_wave_err = ws.d_vbatch_meta.ptr;
        VarcharBatchMetaOut *d_vmeta_out =
            skip_hdr ? reinterpret_cast<VarcharBatchMetaOut *>(ws.d_vbatch_meta.ptr + 4u) : nullptr;

        const int32_t lrc = launch_wave(/*host_parse=*/false, skip_hdr,
                                        skip_hdr ? nullptr : &h_all_hdrs, d_wave_err, d_vmeta_out);
        if (lrc != TQEX_CODEC_OK) {
            if (skip_hdr && lrc == TQEX_CODEC_ERR_OUTPUT_OVERFLOW) continue;
            return lrc;
        }

        const size_t meta_bytes = meta_u32_count * sizeof(uint32_t);
        const uint32_t *h_vmeta_ptr = nullptr;
        if (meta_bytes <= kMaxPinnedStageBytes && ws.h_pinned_valid.Ensure(meta_bytes)) {
            if (hipMemcpyAsync(ws.h_pinned_valid.ptr, ws.d_vbatch_meta.ptr, meta_bytes,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = reinterpret_cast<const uint32_t *>(ws.h_pinned_valid.ptr);
        } else {
            h_vmeta_raw.resize(meta_u32_count);
            if (hipMemcpyAsync(h_vmeta_raw.data(), ws.d_vbatch_meta.ptr, meta_bytes,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TQEX_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = h_vmeta_raw.data();
        }
        sess->lease.ClearStreamDirty();
        if (out_did_sync) *out_did_sync = true;

        const uint32_t h_err = h_vmeta_ptr[0];
        if ((h_err & 1u) != 0u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        if ((h_err & 2u) != 0u) {
            if (skip_hdr) continue;
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (skip_hdr) {
            const auto *h_vmeta =
                reinterpret_cast<const VarcharBatchMetaOut *>(h_vmeta_ptr + 4u);
            for (uint32_t i = 0u; i < num_chunks; ++i) {
                out_rg_meta[i].empty_code = h_vmeta[i].empty_code;
                out_rg_meta[i].has_null = static_cast<uint8_t>(h_vmeta[i].has_null);
                out_rg_meta[i].bit_width = h_vmeta[i].bit_width;
            }
        }
        return TQEX_CODEC_OK;
    }
    return TQEX_CODEC_ERR_CORRUPT_INPUT;
}

struct TzdbFixedAsyncSession {
    tqex_tzdb_internal::TzdbEncodeWorkspaceLease lease;
    size_t job_stride = 0u;
    size_t job_slot_bytes = 0u;
    std::vector<tqex_tzdb_internal::FixedBatchJob> val_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> const_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> raw_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> rle_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> for_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> delta_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> dict_bp_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> bs_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> dict_bs_jobs;
    std::vector<tqex_tzdb_internal::FixedBatchJob> all_jobs;
};

void *TzdbFixedAsyncBegin(uint32_t max_wave_chunks, void *stream_opaque) {
    using namespace tqex_tzdb_internal;
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return nullptr;
    auto *sess = new TzdbFixedAsyncSession();
    if (!sess->lease.Acquire(dev, stream_opaque)) {
        delete sess;
        return nullptr;
    }
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();
    const size_t stride = std::max<size_t>(32u, static_cast<size_t>(max_wave_chunks) * 2u);
    const size_t slot_bytes = AlignUp64(stride * sizeof(FixedBatchJob));
    if (!ws.d_fixed_jobs.Ensure(2u * stride) ||
        !ws.h_pinned.Ensure(2u * slot_bytes) ||
        !ws.d_err.Ensure(1u) ||
        hipMemsetAsync(ws.d_err.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        delete sess;
        return nullptr;
    }
    sess->lease.MarkStreamDirty();
    sess->job_stride = stride;
    sess->job_slot_bytes = slot_bytes;
    sess->all_jobs.reserve(stride);
    return static_cast<void *>(sess);
}

int32_t TzdbFixedAsyncEnqueueWave(void *session_opaque, int ring_slot,
                                  const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
                                  const uint8_t *d_src_buf, const uint8_t *h_src_buf,
                                  size_t src_total_bytes, void *d_dst_vals_void,
                                  size_t dst_values_bytes, uint64_t *d_dst_valid,
                                  size_t dst_valid_bytes, bool *out_did_sync) {
    using namespace tqex_tzdb_internal;
    if (out_did_sync) *out_did_sync = false;
    if (!session_opaque || !chunks || (ring_slot != 0 && ring_slot != 1)) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (num_chunks == 0u) return TQEX_CODEC_OK;

    auto *sess = static_cast<TzdbFixedAsyncSession *>(session_opaque);
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();

    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.elem_bytes != 1u && c.elem_bytes != 2u && c.elem_bytes != 4u &&
            c.elem_bytes != 8u && c.elem_bytes != 16u) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        const uint64_t row_end = c.dst_row_offset + static_cast<uint64_t>(c.row_count);
        if (row_end * c.elem_bytes > dst_values_bytes) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        if (d_dst_valid != nullptr && c.row_count > 0u) {
            const uint64_t vend = ((row_end + 63ULL) / 64ULL) * 8ULL;
            if (vend > dst_valid_bytes) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (c.validity_mode != TZDB_VAL_ALL_NULL && c.uncompressed_bytes > 0u &&
            c.outer_codec != TQEX_CODEC_NONE) {
            all_outer_none = false;
        }
    }

    std::vector<uint64_t> inner_offsets(num_chunks, 0ULL);
    const uint8_t *inner_dev_base = nullptr;
    if (all_outer_none) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            if (c.validity_mode == TZDB_VAL_ALL_NULL || c.uncompressed_bytes == 0u) continue;
            if (c.compressed_bytes != c.uncompressed_bytes ||
                c.src_offset > src_total_bytes ||
                c.compressed_bytes > src_total_bytes - c.src_offset) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = c.src_offset;
        }
        inner_dev_base = d_src_buf;
    } else {
        std::vector<ChunkOuterMeta> outer_meta(num_chunks);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                           c.outer_codec, c.validity_mode};
        }
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, d_src_buf, src_total_bytes, /*src_is_device=*/true, stream, ws, ws.d_inner,
            inner_offsets, /*host_src_hint=*/h_src_buf);
        if (outer_rc != TQEX_CODEC_OK) return outer_rc;
        sess->lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    }

    sess->val_jobs.clear();
    sess->const_jobs.clear();
    sess->raw_jobs.clear();
    sess->rle_jobs.clear();
    sess->for_jobs.clear();
    sess->delta_jobs.clear();
    sess->dict_bp_jobs.clear();
    sess->bs_jobs.clear();
    sess->dict_bs_jobs.clear();

    uint32_t val_tiles = 0u, const_tiles = 0u, raw_tiles = 0u, rle_tiles = 0u;
    uint32_t for_tiles = 0u, dict_bp_tiles = 0u, bs_tiles = 0u, dict_bs_tiles = 0u;
    uint64_t total_rle_ends = 0ULL;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        const uint32_t tiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;

        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            FixedBatchJob j{};
            j.in_off = 0ULL;
            j.dst_row_offset = c.dst_row_offset;
            j.row_count = c.row_count;
            j.in_len = 0u;
            j.elem_bytes = c.elem_bytes;
            j.vbytes = 0u;
            j.aux0 = TZDB_VAL_ALL_NULL;
            j.aux1 = 0u;
            const_tiles += tiles;
            j.tile_end = const_tiles;
            sess->const_jobs.push_back(j);
            if (d_dst_valid != nullptr) {
                val_tiles += tiles;
                j.tile_end = val_tiles;
                sess->val_jobs.push_back(j);
            }
            continue;
        }

        const uint32_t in_len = c.uncompressed_bytes;
        const uint32_t vbytes =
            (c.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
        if (vbytes > in_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;

        FixedBatchJob base{};
        base.in_off = inner_offsets[i];
        base.dst_row_offset = c.dst_row_offset;
        base.row_count = c.row_count;
        base.in_len = in_len;
        base.elem_bytes = c.elem_bytes;
        base.vbytes = vbytes;
        base.aux0 = c.validity_mode;
        base.aux1 = 0u;
        base.tile_end = 0u;

        if (d_dst_valid != nullptr) {
            FixedBatchJob vj = base;
            val_tiles += tiles;
            vj.tile_end = val_tiles;
            sess->val_jobs.push_back(vj);
        }

        if (c.inner_codec == TZDB_INNER_CONSTANT) {
            const_tiles += tiles;
            base.tile_end = const_tiles;
            sess->const_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RAW_FIXED) {
            raw_tiles += tiles;
            base.tile_end = raw_tiles;
            sess->raw_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RLE) {
            const uint32_t avail =
                (in_len > sizeof(TzdbInnerRleHeader) + vbytes)
                    ? (in_len - static_cast<uint32_t>(sizeof(TzdbInnerRleHeader)) - vbytes)
                    : 0u;
            const uint32_t max_runs = avail / (c.elem_bytes + 4u);
            if (total_rle_ends > 0xFFFFFFFFULL - static_cast<uint64_t>(max_runs)) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            base.aux0 = static_cast<uint32_t>(total_rle_ends);
            base.aux1 = max_runs;
            total_rle_ends += static_cast<uint64_t>(max_runs);
            rle_tiles += tiles;
            base.tile_end = rle_tiles;
            sess->rle_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_FOR_BP) {
            for_tiles += tiles;
            base.tile_end = for_tiles;
            sess->for_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
            base.tile_end = static_cast<uint32_t>(sess->delta_jobs.size() + 1u);
            sess->delta_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BP) {
            dict_bp_tiles += tiles;
            base.tile_end = dict_bp_tiles;
            sess->dict_bp_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_BYTE_SPLIT) {
            bs_tiles += tiles;
            base.tile_end = bs_tiles;
            sess->bs_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
            dict_bs_tiles += tiles;
            base.tile_end = dict_bs_tiles;
            sess->dict_bs_jobs.push_back(base);
        } else {
            return TQEX_CODEC_ERR_UNSUPPORTED;
        }
    }

    const size_t total_jobs = sess->val_jobs.size() + sess->const_jobs.size() +
                              sess->raw_jobs.size() + sess->rle_jobs.size() +
                              sess->for_jobs.size() + sess->delta_jobs.size() +
                              sess->dict_bp_jobs.size() + sess->bs_jobs.size() +
                              sess->dict_bs_jobs.size();
    if (total_jobs == 0u) return TQEX_CODEC_OK;
    if (total_jobs > sess->job_stride) return TQEX_CODEC_ERR_INVALID_ARG;

    if (total_rle_ends > 0ULL && !ws.d_tmp_u32_a.Ensure(static_cast<size_t>(total_rle_ends))) {
        return TQEX_CODEC_ERR_DEVICE;
    }

    sess->all_jobs.clear();
    auto append_group = [&](const std::vector<FixedBatchJob> &g) -> size_t {
        const size_t off = sess->all_jobs.size();
        sess->all_jobs.insert(sess->all_jobs.end(), g.begin(), g.end());
        return off;
    };
    const size_t off_val = append_group(sess->val_jobs);
    const size_t off_const = append_group(sess->const_jobs);
    const size_t off_raw = append_group(sess->raw_jobs);
    const size_t off_rle = append_group(sess->rle_jobs);
    const size_t off_for = append_group(sess->for_jobs);
    const size_t off_delta = append_group(sess->delta_jobs);
    const size_t off_dict_bp = append_group(sess->dict_bp_jobs);
    const size_t off_bs = append_group(sess->bs_jobs);
    const size_t off_dict_bs = append_group(sess->dict_bs_jobs);

    FixedBatchJob *d_slot_jobs =
        ws.d_fixed_jobs.ptr + static_cast<size_t>(ring_slot) * sess->job_stride;
    const size_t jobs_bytes = sess->all_jobs.size() * sizeof(FixedBatchJob);
    uint8_t *h_slot = ws.h_pinned.ptr + static_cast<size_t>(ring_slot) * sess->job_slot_bytes;
    std::memcpy(h_slot, sess->all_jobs.data(), jobs_bytes);
    if (hipMemcpyAsync(d_slot_jobs, h_slot, jobs_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }
    sess->lease.MarkStreamDirty();

    auto *d_dst_vals = reinterpret_cast<uint8_t *>(d_dst_vals_void);
    if (!sess->val_jobs.empty() && d_dst_valid != nullptr) {
        const uint32_t grid = std::min<uint32_t>(val_tiles, kMaxGridBlocks);
        BatchWriteValidityBitsKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_val, static_cast<uint32_t>(sess->val_jobs.size()), val_tiles,
            inner_dev_base, d_dst_valid);
    }
    if (!sess->const_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(const_tiles, kMaxGridBlocks);
        BatchDecodeFixedConstKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_const, static_cast<uint32_t>(sess->const_jobs.size()), const_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->raw_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(raw_tiles, kMaxGridBlocks);
        BatchDecodeFixedRawKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_raw, static_cast<uint32_t>(sess->raw_jobs.size()), raw_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->rle_jobs.empty()) {
        const uint32_t pgrid =
            std::min<uint32_t>(static_cast<uint32_t>(sess->rle_jobs.size()), kMaxGridBlocks);
        BatchFixedRlePrefixSumKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_rle, static_cast<uint32_t>(sess->rle_jobs.size()), inner_dev_base,
            ws.d_tmp_u32_a.ptr, ws.d_err.ptr);
        const uint32_t egrid = std::min<uint32_t>(rle_tiles, kMaxGridBlocks);
        BatchDecodeFixedRleKernel<<<egrid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_rle, static_cast<uint32_t>(sess->rle_jobs.size()), rle_tiles,
            inner_dev_base, ws.d_tmp_u32_a.ptr, d_dst_vals);
    }
    if (!sess->for_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(for_tiles, kMaxGridBlocks);
        BatchDecodeFixedForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_for, static_cast<uint32_t>(sess->for_jobs.size()), for_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->delta_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(sess->delta_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixedDeltaForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_delta, static_cast<uint32_t>(sess->delta_jobs.size()),
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->dict_bp_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bp_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_dict_bp, static_cast<uint32_t>(sess->dict_bp_jobs.size()),
            dict_bp_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_bs, static_cast<uint32_t>(sess->bs_jobs.size()), bs_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->dict_bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_dict_bs, static_cast<uint32_t>(sess->dict_bs_jobs.size()),
            dict_bs_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (hipGetLastError() != hipSuccess) {
        (void)hipGetLastError();
        return TQEX_CODEC_ERR_DEVICE;
    }

    // Sync only if shared single-slot ws.d_inner or ws.d_tmp_u32_a was touched.
    if (!all_outer_none || !sess->rle_jobs.empty()) {
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TQEX_CODEC_ERR_DEVICE;
        }
        sess->lease.ClearStreamDirty();
        if (out_did_sync) *out_did_sync = true;
    }
    return TQEX_CODEC_OK;
}

int32_t TzdbFixedAsyncCheckErrorAndEnd(void *session_opaque) {
    if (!session_opaque) return TQEX_CODEC_OK;
    auto *sess = static_cast<TzdbFixedAsyncSession *>(session_opaque);
    hipStream_t stream = sess->lease.stream();
    auto &ws = sess->lease.ws();
    uint32_t h_err = 0u;
    uint32_t *h_err_dst = &h_err;
    bool err_pinned = false;
    if (ws.h_pinned_valid.Ensure(sizeof(uint32_t))) {
        h_err_dst = reinterpret_cast<uint32_t *>(ws.h_pinned_valid.ptr);
        err_pinned = true;
    }
    if (hipMemcpyAsync(h_err_dst, ws.d_err.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        delete sess;
        return TQEX_CODEC_ERR_DEVICE;
    }
    if (err_pinned) h_err = *h_err_dst;
    sess->lease.ClearStreamDirty();
    delete sess;
    return (h_err != 0u) ? TQEX_CODEC_ERR_CORRUPT_INPUT : TQEX_CODEC_OK;
}

void TzdbFixedAsyncDestroy(void *session_opaque) {
    if (!session_opaque) return;
    delete static_cast<TzdbFixedAsyncSession *>(session_opaque);
}
} // namespace tqex_gpu_store_internal
