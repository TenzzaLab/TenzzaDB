// SPDX-License-Identifier: Apache-2.0
// Internal shared workspace pool, job descriptors, device helpers, and cross-TU declarations
// for GPU-native `.tzdb` (`TZDB0001`) columnar codecs.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#pragma once

#include "common/storage_views/tzdb_format_helpers.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace tenzza::storage::tzdb {

using namespace tenzza::common::storage_views::tzdb;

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
struct TzdbDecodeBufAdapter : private tenzza::runtime::StreamScopedDeviceBuf {
    using Base = tenzza::runtime::StreamScopedDeviceBuf;
    T *ptr = nullptr;
    size_t count = 0u;

    bool Alloc(size_t n) {
        Free();
        if (n == 0u) return true;
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) return false;
        int cur = 0;
        if (hipGetDevice(&cur) != hipSuccess || cur < 0) {
            (void)hipGetLastError();
            cur = 0;
        }
        if (!Base::Alloc(static_cast<uint64_t>(n * sizeof(T)), static_cast<int32_t>(cur))) {
            Base::Reset();
            return false;
        }
        ptr = Base::As<T>();
        count = n;
        return true;
    }

    bool Alloc(size_t n, hipStream_t stream) {
        Free();
        if (n == 0u) return true;
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) return false;
        int cur = 0;
        if (hipGetDevice(&cur) != hipSuccess || cur < 0) {
            (void)hipGetLastError();
            cur = 0;
        }
        if (!Base::Alloc(static_cast<uint64_t>(n * sizeof(T)), static_cast<int32_t>(cur),
                         stream)) {
            Base::Reset();
            return false;
        }
        ptr = Base::As<T>();
        count = n;
        return true;
    }

    void Free() noexcept {
        if (ptr != nullptr) {
            // Untouched callers (tzdb_decode_fixed.hip, tzdb_decode_varchar.hip) declare
            // DevBuf after TzdbEncodeWorkspaceLease and call 1-arg Alloc(n) before async
            // work on lease.stream(). Synchronize before returning unbound slabs to
            // DevicePool (preserving prior hipFree safety on early error exits).
            if (!Base::stream_bound) {
                tenzza::runtime::ScopedFenceDeviceGuard dev_guard(Base::dev);
                if (dev_guard.ok) {
                    (void)hipDeviceSynchronize();
                }
            }
            Base::Reset();
            ptr = nullptr;
            count = 0u;
        }
    }

    ~TzdbDecodeBufAdapter() noexcept { Free(); }
    TzdbDecodeBufAdapter() noexcept = default;
    TzdbDecodeBufAdapter(const TzdbDecodeBufAdapter &) = delete;
    TzdbDecodeBufAdapter &operator=(const TzdbDecodeBufAdapter &) = delete;
};

template <typename T>
using DevBuf = TzdbDecodeBufAdapter<T>;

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

    static TzdbEncodeWorkspacePool &Instance();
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
// Portable Device Scalar, Hash, Bloom & Bitpack Helpers (wired to SSOT)
// ============================================================================

__device__ __forceinline__ bool DevValidBit(const uint64_t *valid_bits, uint32_t row) {
    return tenzza::common::storage_views::tzdb::ValidBit(valid_bits, row);
}

__device__ __forceinline__ bool DevValidBitBytes(const uint8_t *valid_bytes, uint32_t row) {
    return tenzza::common::storage_views::tzdb::ValidBitBytes(valid_bytes, row);
}

__device__ __forceinline__ uint16_t DevReadU16Le(const uint8_t *p) {
    return tenzza::common::storage_views::tzdb::ReadU16Le(p);
}

__device__ __forceinline__ uint32_t DevReadU32Le(const uint8_t *p) {
    return tenzza::common::storage_views::tzdb::ReadU32Le(p);
}

__device__ __forceinline__ uint64_t DevReadU64Le(const uint8_t *p) {
    return tenzza::common::storage_views::tzdb::ReadU64Le(p);
}

__device__ __forceinline__ uint64_t DevHashBytes64(const uint8_t *bytes, uint32_t len) {
    return tenzza::common::storage_views::tzdb::HashBytes64(bytes, len);
}

__device__ __forceinline__ uint64_t DevMix64(uint64_t x) {
    return tenzza::common::storage_views::tzdb::Mix64(x);
}

__device__ __forceinline__ uint64_t DevBloomMask(uint64_t h) {
    return tenzza::common::storage_views::tzdb::BloomMask(h);
}

__device__ __forceinline__ uint64_t DevStrPrefix8Be(const uint8_t *bytes, uint32_t len) {
    return tenzza::common::storage_views::tzdb::StrPrefix8Be(bytes, len);
}

__device__ __forceinline__ uint32_t DevUnpackU32(const uint8_t *packed, uint32_t idx,
                                                 uint32_t bit_width) {
    return tenzza::common::storage_views::tzdb::UnpackU32(packed, idx, bit_width);
}

__device__ __forceinline__ uint64_t DevUnpackU64(const uint8_t *packed, uint32_t idx,
                                                 uint32_t bit_width) {
    return tenzza::common::storage_views::tzdb::UnpackU64(packed, idx, bit_width);
}

__device__ __forceinline__ uint64_t DevLoadFixedRawU64(const uint8_t *data, uint32_t elem_bytes,
                                                       uint32_t idx, uint8_t is_signed) {
    return tenzza::common::storage_views::tzdb::LoadFixedRawU64(data, elem_bytes, idx, is_signed);
}

__device__ __forceinline__ void DevStoreFixedRawU64(uint8_t *data, uint32_t elem_bytes,
                                                    uint32_t idx, uint64_t val) {
    tenzza::common::storage_views::tzdb::StoreFixedRawU64(data, elem_bytes, idx, val);
}

__device__ __forceinline__ void DevCopyElem(uint8_t *dst, const uint8_t *src,
                                            uint32_t elem_bytes) {
    tenzza::common::storage_views::tzdb::CopyElem(dst, src, elem_bytes);
}

__device__ __forceinline__ uint32_t DevBitpackBytesU32(uint32_t count, uint32_t bit_width) {
    return tenzza::common::storage_views::tzdb::BitpackBytesU32(count, bit_width);
}

__device__ __forceinline__ uint32_t DevBitpackBytesU64(uint32_t count, uint32_t bit_width) {
    return tenzza::common::storage_views::tzdb::BitpackBytesU64(count, bit_width);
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
    return tenzza::common::storage_views::tzdb::FixedRowEq(data, elem_bytes, a, b);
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


template <typename T>
bool RunGpuInclusiveScanAsync(const T *d_in, T *d_out, uint32_t n, ReusableDevBuf<T> &d_scratch,
                              hipStream_t stream);

template <typename T>
bool RunGpuExclusiveScanAsync(const T *d_in, T *d_exc, T *d_inc_tmp, uint32_t n,
                              ReusableDevBuf<T> &d_scratch, hipStream_t stream);

void LaunchScatterCopyRegions(uint32_t grid, const CopyRegionDesc *regions, uint32_t num_regions,
                              const uint8_t *src_base, uint8_t *dst_base, hipStream_t stream);

int32_t CompressOuterChunksFromDevice(const uint8_t *d_inner_base, size_t d_inner_total_bytes,
                                      const std::vector<OuterChunkSlice> &slices,
                                      uint32_t outer_codec_pref, hipStream_t stream,
                                      TzdbEncodeWorkspaceSlot &ws,
                                      std::vector<uint8_t> &h_out_buf,
                                      std::vector<OuterChunkResult> &out_results);

bool GatherBatch32BHeaders(const std::vector<ChunkOuterMeta> &chunks,
                           const uint8_t *inner_dev_base,
                           const std::vector<uint64_t> &inner_offsets,
                           const uint8_t *host_src_if_none,
                           hipStream_t stream,
                           TzdbEncodeWorkspaceSlot &ws,
                           std::vector<uint8_t> &h_hdrs_out);

int32_t DecompressOuterChunksToDevice(const std::vector<ChunkOuterMeta> &chunks,
                                      const uint8_t *src_buf, size_t src_total_bytes,
                                      bool src_is_device, hipStream_t stream,
                                      TzdbEncodeWorkspaceSlot &ws,
                                      ReusableDevBuf<uint8_t> &d_inner_out,
                                      std::vector<uint64_t> &out_inner_offsets,
                                      const uint8_t *host_src_hint = nullptr);

int32_t StageAllNoneHostToDevice(const std::vector<ChunkOuterMeta> &chunks, const uint8_t *src_buf,
                                 size_t src_total_bytes, hipStream_t stream,
                                 TzdbEncodeWorkspaceSlot &ws, ReusableDevBuf<uint8_t> &d_inner_out,
                                 std::vector<uint8_t> &h_stage_fallback,
                                 std::vector<uint64_t> &out_inner_offsets);

int32_t LaunchVarcharAsyncWaveKernels(
    const VarcharBatchJob *d_slot_jobs, uint32_t off_sub, uint32_t num_sub, uint32_t sub_byte_tiles,
    uint32_t sub_row_tiles, uint32_t off_const, uint32_t num_const, uint32_t const_row_tiles,
    uint32_t off_raw, uint32_t num_raw, uint32_t raw_row_tiles, uint32_t off_fc, uint32_t num_fc,
    uint32_t fc_group_tiles, uint32_t fc_row_tiles, const uint8_t *inner_dev_base, uint8_t *d_bytes,
    uint32_t *d_dict_ends, uint32_t *d_packed_u32, uint32_t *d_dict_weights,
    VarcharBatchMetaOut *d_vmeta_out, uint32_t *wave_err_ptr, hipStream_t stream);

void WarmupTzdbDecodeFixedModule(hipStream_t stream);
void WarmupTzdbDecodeVarcharModule(hipStream_t stream);

} // namespace tenzza::storage::tzdb
