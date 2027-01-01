// SPDX-License-Identifier: Apache-2.0
// Native zero-copy Tenzza Primitive 1 (Gather: flat, store-ref fixed/comp/varchar)
// plus span-fill and row-id composition helpers.
// Portable across NVIDIA and AMD ROCm HIP via tenzza::runtime::prim and hip* wrappers.

#include "runtime/primitives_internal.hpp"
#include "runtime/prim_compat.hpp"
#include "storage/column_store_internal.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/fixed_comp_cursor.hpp"
#include "runtime/device_table.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

namespace tenzza::runtime::prim_core {
namespace {

// Internal zero-ABI-overhead tags carried in TenzzaColumnView::_reserved_m2.
// Normal callers leave _reserved_m2 == 0 and experience 100% unchanged C ABI behavior.
constexpr uint64_t kGatherTagMask = 0xFFFFFFFF00000000ULL;
constexpr uint64_t kGatherVarcharProbePrefix = 0x545A565000000000ULL; // "TZVP"
constexpr uint64_t kGatherVarcharProbeReqTag = 0x545A565200000000ULL; // "TZVR"
constexpr uint64_t kGatherBatchStartTag = 0x545A474200000000ULL;      // "TZGB"
constexpr uint64_t kGatherBatchActivePrefix = 0x545A474100000000ULL;  // "TZGA"
constexpr uint64_t kGatherBatchFlushPrefix = 0x545A474600000000ULL;   // "TZGF"
constexpr uint64_t kGatherStatsQueryPrefix = 0x545A475300000000ULL;   // "TZGS"
constexpr uint64_t kGatherQueryStoreHasNullsTag = 0x545A474E00000000ULL; // "TZGN"

enum GatherStatMetric : uint32_t {
    kStatNullFreeFixedLaunches = 1u,
    kStatNullFreeCompLaunches = 2u,
    kStatNullFreeStoreFixedLaunches = 3u,
    kStatNullableFixedLaunches = 4u,
    kStatVarcharStoreMetaPasses = 5u,
    kStatVarcharStoreModeBFastCopies = 6u,
    kStatVarcharFlatMetaPasses = 7u,
    kStatVarcharFlatModeBFastCopies = 8u,
    kStatBatchEnqueues = 9u,
    kStatBatchFlushes = 10u,
    kStatResetAll = 0xFFFFu,
};

struct GatherTelemetryCounters {
    std::atomic<uint64_t> null_free_fixed_launches{0ULL};
    std::atomic<uint64_t> null_free_comp_launches{0ULL};
    std::atomic<uint64_t> null_free_store_fixed_launches{0ULL};
    std::atomic<uint64_t> nullable_fixed_launches{0ULL};
    std::atomic<uint64_t> varchar_store_meta_passes{0ULL};
    std::atomic<uint64_t> varchar_store_mode_b_fast_copies{0ULL};
    std::atomic<uint64_t> varchar_flat_meta_passes{0ULL};
    std::atomic<uint64_t> varchar_flat_mode_b_fast_copies{0ULL};
    std::atomic<uint64_t> batch_enqueues{0ULL};
    std::atomic<uint64_t> batch_flushes{0ULL};
};

GatherTelemetryCounters &GatherStats() noexcept {
    static auto *inst = new GatherTelemetryCounters();
    return *inst;
}

uint64_t HandleGatherStatsQuery(uint32_t metric) noexcept {
    auto &st = GatherStats();
    switch (metric) {
    case kStatNullFreeFixedLaunches:
        return st.null_free_fixed_launches.load(std::memory_order_relaxed);
    case kStatNullFreeCompLaunches:
        return st.null_free_comp_launches.load(std::memory_order_relaxed);
    case kStatNullFreeStoreFixedLaunches:
        return st.null_free_store_fixed_launches.load(std::memory_order_relaxed);
    case kStatNullableFixedLaunches:
        return st.nullable_fixed_launches.load(std::memory_order_relaxed);
    case kStatVarcharStoreMetaPasses:
        return st.varchar_store_meta_passes.load(std::memory_order_relaxed);
    case kStatVarcharStoreModeBFastCopies:
        return st.varchar_store_mode_b_fast_copies.load(std::memory_order_relaxed);
    case kStatVarcharFlatMetaPasses:
        return st.varchar_flat_meta_passes.load(std::memory_order_relaxed);
    case kStatVarcharFlatModeBFastCopies:
        return st.varchar_flat_mode_b_fast_copies.load(std::memory_order_relaxed);
    case kStatBatchEnqueues:
        return st.batch_enqueues.load(std::memory_order_relaxed);
    case kStatBatchFlushes:
        return st.batch_flushes.load(std::memory_order_relaxed);
    case kStatResetAll:
        st.null_free_fixed_launches.store(0ULL, std::memory_order_relaxed);
        st.null_free_comp_launches.store(0ULL, std::memory_order_relaxed);
        st.null_free_store_fixed_launches.store(0ULL, std::memory_order_relaxed);
        st.nullable_fixed_launches.store(0ULL, std::memory_order_relaxed);
        st.varchar_store_meta_passes.store(0ULL, std::memory_order_relaxed);
        st.varchar_store_mode_b_fast_copies.store(0ULL, std::memory_order_relaxed);
        st.varchar_flat_meta_passes.store(0ULL, std::memory_order_relaxed);
        st.varchar_flat_mode_b_fast_copies.store(0ULL, std::memory_order_relaxed);
        st.batch_enqueues.store(0ULL, std::memory_order_relaxed);
        st.batch_flushes.store(0ULL, std::memory_order_relaxed);
        return 0ULL;
    default:
        return 0ULL;
    }
}

struct VarcharProbeEntry {
    uint64_t token = 0ULL;
    bool is_store_ref = false;
    int32_t storage_kind = 0;
    int32_t device_id = 0;
    uint8_t allow_null_sentinel = 0u;
    uint8_t has_nulls = 0u;
    uint64_t store_table_hash = 0ULL;
    uint64_t store_table_rows = 0ULL;
    uint32_t store_col_idx = 0u;
    std::weak_ptr<void> store_entry_weak;
    const void *src_d_data = nullptr;
    const uint32_t *src_d_offs = nullptr;
    const uint32_t *src_d_lens = nullptr;
    const uint64_t *src_d_valid_bits = nullptr;
    uint64_t src_row_count = 0ULL;
    uint64_t src_byte_count = 0ULL;
    const int32_t *d_indices = nullptr;
    uint64_t out_count = 0ULL;
    const uint32_t *dst_d_offs = nullptr;
    const uint32_t *dst_d_lens = nullptr;
    const uint64_t *dst_d_valid_bits = nullptr;
    uint64_t total_bytes = 0ULL;
    uint32_t max_len = 0u;
};

struct VarcharProbeCache {
    static constexpr size_t kCap = 64u;
    std::mutex mu;
    VarcharProbeEntry entries[kCap]{};
    uint32_t next_slot = 0u;
    std::atomic<uint32_t> next_seq{1u};

    uint64_t Record(VarcharProbeEntry e) {
        uint32_t seq = next_seq.fetch_add(1u, std::memory_order_relaxed);
        if (seq == 0u) seq = next_seq.fetch_add(1u, std::memory_order_relaxed);
        const uint64_t tok = kGatherVarcharProbePrefix | static_cast<uint64_t>(seq);
        e.token = tok;
        std::lock_guard<std::mutex> lk(mu);
        entries[next_slot] = std::move(e);
        next_slot = (next_slot + 1u) % kCap;
        return tok;
    }

    bool TryConsume(uint64_t token, const TenzzaColumnView *src, bool is_store_ref,
                    const void *expected_store_entry_ptr, const int32_t *d_indices,
                    uint64_t out_count, uint8_t allow_null_sentinel,
                    const TenzzaColumnView *dst_out, int32_t device_id, uint64_t &total_bytes_out,
                    uint8_t &has_nulls_out, bool &undersized_out,
                    uint32_t *max_len_out = nullptr) {
        if ((token & kGatherTagMask) != kGatherVarcharProbePrefix) return false;
        const uint64_t ref_rows =
            (src->store_table_rows != 0u) ? src->store_table_rows : src->row_count;
        // Declared strictly before mutex lock so any last-reference destruction runs outside mu.
        std::shared_ptr<void> keep_outside_lock;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (size_t i = 0u; i < kCap; ++i) {
                auto &e = entries[i];
                if (e.token != token) continue;
                if (e.is_store_ref != is_store_ref || e.storage_kind != src->storage_kind ||
                    e.device_id != device_id || e.allow_null_sentinel != allow_null_sentinel ||
                    e.d_indices != d_indices || e.out_count != out_count ||
                    e.dst_d_offs != dst_out->d_offs || e.dst_d_lens != dst_out->d_lens ||
                    e.dst_d_valid_bits != dst_out->d_valid_bits) {
                    e.token = 0ULL;
                    e.store_entry_weak.reset();
                    return false;
                }
                if (is_store_ref) {
                    if (e.store_table_hash != src->store_table_hash ||
                        e.store_table_rows != ref_rows || e.store_col_idx != src->store_col_idx) {
                        e.token = 0ULL;
                        e.store_entry_weak.reset();
                        return false;
                    }
                    keep_outside_lock = e.store_entry_weak.lock();
                    if (!keep_outside_lock ||
                        keep_outside_lock.get() != expected_store_entry_ptr) {
                        e.token = 0ULL;
                        e.store_entry_weak.reset();
                        return false;
                    }
                } else {
                    if (e.src_d_data != src->d_data || e.src_d_offs != src->d_offs ||
                        e.src_d_lens != src->d_lens || e.src_d_valid_bits != src->d_valid_bits ||
                        e.src_row_count != src->row_count || e.src_byte_count != src->byte_count) {
                        e.token = 0ULL;
                        e.store_entry_weak.reset();
                        return false;
                    }
                }
                total_bytes_out = e.total_bytes;
                has_nulls_out = e.has_nulls;
                if (max_len_out != nullptr) *max_len_out = e.max_len;
                const bool check_cap = is_store_ref || (dst_out->byte_count > 0u);
                if (check_cap && e.total_bytes > dst_out->byte_count) {
                    undersized_out = true;
                    return true;
                }
                undersized_out = false;
                e.token = 0ULL;
                e.store_entry_weak.reset();
                return true;
            }
        }
        return false;
    }
};

VarcharProbeCache &GetVarcharProbeCache() noexcept {
    static auto *inst = new VarcharProbeCache();
    return *inst;
}

struct GatherBatchSlot {
    static constexpr uint32_t kMaxCols = 64u;
    std::atomic<bool> in_use{false};
    std::atomic<uint32_t> generation{1u};
    std::atomic<int32_t> device_id{0};
    uint32_t col_count = 0u;
    hipStream_t stream = nullptr;
    uint32_t *d_flags = nullptr; // 2 * kMaxCols uint32_t
    uint32_t *h_flags = nullptr; // 2 * kMaxCols uint32_t pinned host
    std::vector<std::shared_ptr<void>> keepalive;
};

struct GatherBatchPool {
    static constexpr uint32_t kNumSlots = 16u;
    std::mutex init_mu;
    GatherBatchSlot slots[kNumSlots];

    bool EnsureSlotReady(GatherBatchSlot &slot, int32_t device_id) {
        if (slot.stream != nullptr && slot.d_flags != nullptr && slot.h_flags != nullptr) {
            return true;
        }
        std::lock_guard<std::mutex> lk(init_mu);
        if (slot.stream != nullptr && slot.d_flags != nullptr && slot.h_flags != nullptr) {
            return true;
        }
        if (ValidateDevice(device_id) != TENZZA_PRIM_OK) return false;
        if (slot.stream == nullptr) {
            if (HipFail(hipStreamCreateWithFlags(&slot.stream, hipStreamNonBlocking))) {
                slot.stream = nullptr;
                return false;
            }
        }
        if (slot.d_flags == nullptr) {
            if (HipFail(hipMalloc(&slot.d_flags,
                                  sizeof(uint32_t) * 2u * GatherBatchSlot::kMaxCols))) {
                slot.d_flags = nullptr;
                return false;
            }
        }
        if (slot.h_flags == nullptr) {
            if (HipFail(hipHostMalloc(&slot.h_flags,
                                      sizeof(uint32_t) * 2u * GatherBatchSlot::kMaxCols,
                                      hipHostMallocDefault))) {
                slot.h_flags = nullptr;
                return false;
            }
        }
        return true;
    }

    GatherBatchSlot *TryAcquire(int32_t device_id, uint64_t &active_token_out) {
        if (device_id != 0) return nullptr;
        for (uint32_t i = 0u; i < kNumSlots; ++i) {
            bool expected = false;
            if (slots[i].in_use.compare_exchange_strong(expected, true,
                                                        std::memory_order_acq_rel)) {
                if (!EnsureSlotReady(slots[i], device_id)) {
                    slots[i].in_use.store(false, std::memory_order_release);
                    return nullptr;
                }
                slots[i].device_id.store(device_id, std::memory_order_release);
                slots[i].col_count = 0u;
                slots[i].keepalive.clear();
                const uint32_t gen = slots[i].generation.load(std::memory_order_acquire) & 0x00FFFFFFu;
                active_token_out =
                    kGatherBatchActivePrefix | (static_cast<uint64_t>(gen) << 8u) | i;
                return &slots[i];
            }
        }
        return nullptr;
    }

    GatherBatchSlot *ResolveActive(uint64_t token, uint64_t expected_prefix, int32_t device_id) {
        if ((token & kGatherTagMask) != expected_prefix) return nullptr;
        const uint32_t idx = static_cast<uint32_t>(token & 0xFFu);
        const uint32_t gen = static_cast<uint32_t>((token >> 8u) & 0x00FFFFFFu);
        if (idx >= kNumSlots) return nullptr;
        auto &slot = slots[idx];
        if (!slot.in_use.load(std::memory_order_acquire)) return nullptr;
        if ((slot.generation.load(std::memory_order_acquire) & 0x00FFFFFFu) != gen ||
            slot.device_id.load(std::memory_order_acquire) != device_id) {
            return nullptr;
        }
        return &slot;
    }

    void Release(GatherBatchSlot *slot) {
        if (!slot) return;
        slot->col_count = 0u;
        uint32_t next_gen = (slot->generation.load(std::memory_order_relaxed) + 1u) & 0x00FFFFFFu;
        if (next_gen == 0u) next_gen = 1u;
        slot->generation.store(next_gen, std::memory_order_release);
        slot->in_use.store(false, std::memory_order_release);
    }
};

GatherBatchPool &GetGatherBatchPool() noexcept {
    static auto *inst = new GatherBatchPool();
    return *inst;
}

int32_t QueryStoreRefHasNulls(const TenzzaColumnView *src, TenzzaColumnView *dst_out,
                                int32_t device_id) {
    if (device_id != 0) {
        dst_out->has_nulls = 1u;
        dst_out->_reserved_m2 = 1ULL;
        return TENZZA_PRIM_OK;
    }
    const uint64_t ref_rows = (src->store_table_rows != 0u) ? src->store_table_rows : src->row_count;
    TenzzaColKey ck{src->store_table_hash, ref_rows, src->store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    bool has_null = true;
    if (entry) {
        if (entry->layout == TENZZA_COL_FIXED && entry->fixed) {
            has_null = entry->fixed->has_null || (entry->fixed->d_valid != nullptr);
        } else if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
            has_null = entry->fixed_comp->has_null;
        } else if (entry->layout == TENZZA_COL_VARCHAR_NATIVE_COMP && entry->vnative) {
            has_null = entry->vnative->has_null;
        } else if (entry->layout == TENZZA_COL_VARCHAR_DICT && entry->vdict) {
            has_null = (entry->vdict->null_rows > 0ULL);
        } else if (entry->layout == TENZZA_COL_VARCHAR_FLAT && entry->vflat) {
            has_null = (entry->vflat->null_rows > 0ULL);
        } else if (entry->layout == TENZZA_COL_VARCHAR_COMP && entry->vcomp) {
            has_null = (entry->vcomp->null_rows > 0ULL);
        }
    }
    dst_out->row_count = 0u;
    dst_out->has_nulls = has_null ? 1u : 0u;
    dst_out->_reserved_m2 = has_null ? 1ULL : 0ULL;
    return TENZZA_PRIM_OK;
}

int32_t FlushGatherBatch(uint64_t token, TenzzaColumnView *dst_out, int32_t device_id) {
    auto &pool = GetGatherBatchPool();
    GatherBatchSlot *slot = pool.ResolveActive(token, kGatherBatchFlushPrefix, device_id);
    if (!slot) return TENZZA_PRIM_ERR_INVALID_ARG;

    const uint32_t ncols = slot->col_count;
    bool sync_err = false;
    if (ncols > 0u) {
        if (HipFail(hipMemcpyAsync(slot->h_flags, slot->d_flags,
                                   sizeof(uint32_t) * 2u * ncols, hipMemcpyDeviceToHost,
                                   slot->stream)) ||
            HipFail(hipStreamSynchronize(slot->stream))) {
            sync_err = true;
            (void)hipStreamSynchronize(slot->stream);
        }
    }

    uint64_t nulls_mask = 0ULL;
    bool any_oob = false;
    if (!sync_err) {
        for (uint32_t i = 0u; i < ncols && i < GatherBatchSlot::kMaxCols; ++i) {
            if (slot->h_flags[2u * i] != 0u) any_oob = true;
            if (slot->h_flags[2u * i + 1u] != 0u) nulls_mask |= (1ULL << i);
        }
    }

    std::vector<std::shared_ptr<void>> keepalive = std::move(slot->keepalive);
    pool.Release(slot);
    keepalive.clear();
    GatherStats().batch_flushes.fetch_add(1ULL, std::memory_order_relaxed);

    dst_out->row_count = 0u;
    dst_out->has_nulls = (nulls_mask != 0ULL) ? 1u : 0u;
    dst_out->_reserved_m2 = nulls_mask;
    if (sync_err) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (any_oob) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    return TENZZA_PRIM_OK;
}

struct RowSpanU32 {
    uint32_t row_start;
    uint32_t out_off;
    uint32_t len;
};

__launch_bounds__(256)
__global__ void FillSpansU32Kernel(const RowSpanU32 *__restrict__ spans, uint32_t num_spans,
                                   uint64_t total_rows, uint32_t *__restrict__ d_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t hint = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_rows;
         i += stride) {
        const uint32_t idx = static_cast<uint32_t>(i);
        uint32_t sp_i = hint;
        if (sp_i >= num_spans || idx < spans[sp_i].out_off ||
            idx >= spans[sp_i].out_off + spans[sp_i].len) {
            uint32_t lo = 0u;
            uint32_t hi = num_spans;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (spans[mid].out_off <= idx) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            sp_i = lo;
            hint = lo;
        }
        const RowSpanU32 sp = spans[sp_i];
        d_out[i] = sp.row_start + (idx - sp.out_off);
    }
}

__launch_bounds__(256)
__global__ void ComposeRowIdsKernel(const int32_t *__restrict__ base_ids, uint64_t base_n,
                                    const int32_t *__restrict__ gather_ids, uint64_t out_n,
                                    uint8_t allow_null_sentinel, int32_t *__restrict__ out_ids,
                                    uint32_t *__restrict__ d_oob) {
    uint32_t local_oob = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < out_n; row += stride) {
        const int32_t g = gather_ids[row];
        if (allow_null_sentinel != 0u && g < 0) {
            out_ids[row] = -1;
        } else if (g >= 0 && static_cast<uint64_t>(g) < base_n) {
            out_ids[row] =
                (base_ids != nullptr) ? base_ids[static_cast<uint64_t>(g)] : g;
        } else {
            out_ids[row] = -1;
            local_oob = 1u;
        }
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

// ---------------------------------------------------------------------------
// Primitive 1: Gather (Fixed types + null-free fast path + gather_or_null + VARCHAR)
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ T LdgScalar(const T *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(p);
#else
    return *p;
#endif
}

template <>
__device__ __forceinline__ TenzzaI128 LdgScalar<TenzzaI128>(const TenzzaI128 *p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        const uint4 v = *reinterpret_cast<const uint4 *>(p);
        TenzzaI128 out{};
        out.lo = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u);
        out.hi = static_cast<int64_t>(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u));
        return out;
    }
    return *p;
}

template <typename T>
__device__ __forceinline__ void Store4Coalesced(T *dst, uint64_t base_row, T v0, T v1, T v2, T v3) {
    if constexpr (sizeof(T) == 4u) {
        uint32_t b0, b1, b2, b3;
        std::memcpy(&b0, &v0, 4u);
        std::memcpy(&b1, &v1, 4u);
        std::memcpy(&b2, &v2, 4u);
        std::memcpy(&b3, &v3, 4u);
        *reinterpret_cast<uint4 *>(dst + base_row) = make_uint4(b0, b1, b2, b3);
    } else if constexpr (sizeof(T) == 8u) {
        uint64_t a0, a1, a2, a3;
        std::memcpy(&a0, &v0, 8u);
        std::memcpy(&a1, &v1, 8u);
        std::memcpy(&a2, &v2, 8u);
        std::memcpy(&a3, &v3, 8u);
        auto *p = reinterpret_cast<uint4 *>(dst + base_row);
        p[0] = make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32u),
                          static_cast<uint32_t>(a1), static_cast<uint32_t>(a1 >> 32u));
        p[1] = make_uint4(static_cast<uint32_t>(a2), static_cast<uint32_t>(a2 >> 32u),
                          static_cast<uint32_t>(a3), static_cast<uint32_t>(a3 >> 32u));
    } else if constexpr (sizeof(T) == 2u) {
        uint16_t a0, a1, a2, a3;
        std::memcpy(&a0, &v0, 2u);
        std::memcpy(&a1, &v1, 2u);
        std::memcpy(&a2, &v2, 2u);
        std::memcpy(&a3, &v3, 2u);
        *reinterpret_cast<uint2 *>(dst + base_row) = make_uint2(
            static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u),
            static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16u));
    } else if constexpr (sizeof(T) == 1u) {
        uint8_t a0, a1, a2, a3;
        std::memcpy(&a0, &v0, 1u);
        std::memcpy(&a1, &v1, 1u);
        std::memcpy(&a2, &v2, 1u);
        std::memcpy(&a3, &v3, 1u);
        *reinterpret_cast<uint32_t *>(dst + base_row) =
            static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 8u) |
            (static_cast<uint32_t>(a2) << 16u) | (static_cast<uint32_t>(a3) << 24u);
    } else {
        dst[base_row] = v0;
        dst[base_row + 1ULL] = v1;
        dst[base_row + 2ULL] = v2;
        dst[base_row + 3ULL] = v3;
    }
}

// Null-free fast gather for flat fixed-width columns (0 SMEM, 0 barriers, 0 dst_valid writes,
// vectorized int4 index loads & coalesced stores when 16B-aligned).
template <typename T>
__launch_bounds__(256)
__global__ void GatherFixedNullFreeKernel(const T *__restrict__ src_data, uint64_t src_rows,
                                          const int32_t *__restrict__ indices, uint64_t out_count,
                                          T *__restrict__ dst_data, uint32_t *__restrict__ d_oob) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;

    const bool aligned_vec =
        ((reinterpret_cast<uintptr_t>(indices) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_data) & 15u) == 0u);
    const uint64_t vec_quads = aligned_vec ? (out_count >> 2u) : 0ULL;
    const uint64_t vec_end = vec_quads << 2u;

    for (uint64_t q = tid; q < vec_quads; q += stride) {
        const int4 iv = reinterpret_cast<const int4 *>(indices)[q];
        auto fetch = [&](int32_t idx) -> T {
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                local_oob = 1u;
                return T{};
            }
            return LdgScalar(src_data + static_cast<uint64_t>(idx));
        };
        const T v0 = fetch(iv.x);
        const T v1 = fetch(iv.y);
        const T v2 = fetch(iv.z);
        const T v3 = fetch(iv.w);
        Store4Coalesced(dst_data, q << 2u, v0, v1, v2, v3);
    }
    for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
        const int32_t idx = indices[row];
        if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
            dst_data[row] = T{};
            local_oob = 1u;
        } else {
            dst_data[row] = LdgScalar(src_data + static_cast<uint64_t>(idx));
        }
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

template <typename T>
__global__ void GatherFixedKernel(const T *src_data, const uint64_t *src_valid, uint64_t src_rows,
                                  const int32_t *indices, uint64_t out_count,
                                  uint8_t allow_null_sentinel, T *dst_data, uint64_t *dst_valid,
                                  uint32_t *d_flags) {
    __shared__ uint32_t s_valid[8];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < out_count) {
            const int32_t idx = indices[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                dst_data[row] = T{};
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else {
                const uint64_t uidx = static_cast<uint64_t>(idx);
                if (tenzza::runtime::prim::BitmaskRowValid(src_valid, uidx)) {
                    dst_data[row] = src_data[uidx];
                    valid_flag = 1u;
                } else {
                    dst_data[row] = T{};
                    local_null = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void GatherVarcharMetaKernel(const uint32_t *src_offsets, const uint32_t *src_lengths,
                                        const uint64_t *src_valid, uint64_t src_rows,
                                        uint64_t src_byte_count, const int32_t *indices,
                                        uint64_t out_count, uint8_t allow_null_sentinel,
                                        uint32_t *d_len_scratch, uint32_t *dst_lengths,
                                        uint64_t *dst_valid, uint32_t *d_flags,
                                        unsigned long long *d_total_bytes) {
    __shared__ uint32_t s_valid[8];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    if (d_len_scratch != nullptr && blockIdx.x == 0u && tid == 0u) d_len_scratch[out_count] = 0u;

    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        uint32_t len = 0u;
        if (row < out_count) {
            const int32_t idx = indices[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else {
                const uint64_t uidx = static_cast<uint64_t>(idx);
                if (tenzza::runtime::prim::BitmaskRowValid(src_valid, uidx)) {
                    const uint32_t off = src_offsets[uidx];
                    bool ok_span = true;
                    if (src_lengths != nullptr) {
                        len = src_lengths[uidx];
                    } else {
                        const uint32_t end_off = src_offsets[uidx + 1u];
                        if (end_off < off) ok_span = false;
                        else len = end_off - off;
                    }
                    if (ok_span && src_byte_count > 0u &&
                        static_cast<uint64_t>(off) + static_cast<uint64_t>(len) > src_byte_count) {
                        ok_span = false;
                    }
                    if (!ok_span) {
                        len = 0u;
                        local_oob = 1u;
                    } else {
                        valid_flag = 1u;
                        thread_bytes += static_cast<uint64_t>(len);
                    }
                } else {
                    local_null = 1u;
                }
            }
            if (d_len_scratch != nullptr) d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    s_bytes[tid] = thread_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
// Warp-cooperative coalesced flat byte copy for strings >= 16 bytes.
// Caller MUST invoke with all 32 lanes of each warp converged (warp-uniform loop condition).
__device__ __forceinline__ void WarpCooperativeFlatCopy(const uint8_t *flat_src, uint8_t *flat_dst,
                                                        uint32_t flat_len, bool need_warp_copy) {
    const uint32_t lane_id = threadIdx.x & 31u;
    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, need_warp_copy);
    while (active_mask != 0u) {
        const int src_lane = __ffs(static_cast<int>(active_mask)) - 1;
        active_mask &= (active_mask - 1u);

        const unsigned long long s_addr = __shfl_sync(
            0xFFFFFFFFu, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(flat_src)),
            src_lane);
        const unsigned long long d_addr = __shfl_sync(
            0xFFFFFFFFu, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(flat_dst)),
            src_lane);
        const uint32_t n = __shfl_sync(0xFFFFFFFFu, flat_len, src_lane);

        const uint8_t *src_p = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(s_addr));
        uint8_t *dst_p = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d_addr));
        for (uint32_t j = lane_id; j < n; j += 32u) {
            dst_p[j] = __ldg(src_p + j);
        }
    }
}
#endif

constexpr uint32_t kGatherCopyTileBytes = 4096u;
constexpr uint32_t kGatherCopySmemRows = 512u;
constexpr uint32_t kGatherCopyLongThresh = 256u;
constexpr uint32_t kGatherCopyMaxLongList = 32u;

__device__ __forceinline__ uint64_t BucketizeDstRowInRange(const uint32_t *dst_offsets,
                                                           uint64_t lo_row, uint64_t hi_row,
                                                           uint32_t byte_pos) {
    uint64_t lo = lo_row;
    uint64_t hi = hi_row + 1ULL;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (dst_offsets[mid] <= byte_pos) lo = mid + 1ULL;
        else hi = mid;
    }
    return (lo > lo_row) ? (lo - 1ULL) : lo_row;
}

__device__ __forceinline__ void CopyBytesAlignedThread(uint8_t *__restrict__ dp,
                                                       const uint8_t *__restrict__ sp,
                                                       uint32_t len) {
    uint32_t j = 0u;
    if (len >= 16u) {
        const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dp) & 7u);
        if (mis != 0u) {
            const uint32_t head = 8u - mis;
            for (; j < head; ++j) dp[j] = sp[j];
        }
        for (; j + 8u <= len; j += 8u) {
            uint64_t w8 = 0ULL;
            __builtin_memcpy(&w8, sp + j, 8u);
            *reinterpret_cast<uint64_t *>(dp + j) = w8;
        }
    }
    if (j + 4u <= len && (reinterpret_cast<uintptr_t>(dp + j) & 3u) == 0u) {
        for (; j + 4u <= len; j += 4u) {
            uint32_t w4 = 0u;
            __builtin_memcpy(&w4, sp + j, 4u);
            *reinterpret_cast<uint32_t *>(dp + j) = w4;
        }
    }
    for (; j < len; ++j) dp[j] = sp[j];
}

__device__ __forceinline__ void CoopCopyBytesBulk(uint8_t *__restrict__ dst,
                                                  const uint8_t *__restrict__ src, uint32_t len,
                                                  uint32_t tid) {
    if (len < 32u) {
        for (uint32_t i = tid; i < len; i += kBlockThreads) dst[i] = src[i];
        return;
    }
    const uint32_t head =
        static_cast<uint32_t>((8u - (reinterpret_cast<uintptr_t>(dst) & 7u)) & 7u);
    if (tid < head) dst[tid] = src[tid];
    const uint32_t rem = len - head;
    const uint32_t body_bytes = rem & ~7u;
    for (uint32_t off = tid * 8u; off < body_bytes; off += kBlockThreads * 8u) {
        uint64_t w8 = 0ULL;
        __builtin_memcpy(&w8, src + head + off, 8u);
        *reinterpret_cast<uint64_t *>(dst + head + off) = w8;
    }
    const uint32_t tail_off = head + body_bytes;
    const uint32_t tail_len = len - tail_off;
    if (tid < tail_len) dst[tail_off + tid] = src[tail_off + tid];
}

// Skew-resistant Byte-Tiled CTA Merge-Path flat VARCHAR gather copy.
// Splits large outlier strings (e.g. 64 KB) across multiple CTAs with zero warp divergence.
__global__ void CopyVarcharGatherByteTiledKernel(
    const uint8_t *__restrict__ src_chars, const uint32_t *__restrict__ src_offsets,
    const int32_t *__restrict__ indices, const uint32_t *__restrict__ dst_offsets,
    uint64_t out_count, uint64_t total_bytes, uint8_t *__restrict__ dst_chars) {
    __shared__ uint64_t s_row_lo;
    __shared__ uint64_t s_row_hi;
    __shared__ uint32_t s_dst_off[kGatherCopySmemRows + 1u];
    __shared__ uint32_t s_src_off[kGatherCopySmemRows];
    __shared__ uint32_t s_long_idx[kGatherCopyMaxLongList];
    __shared__ uint32_t s_long_cnt;
    __shared__ uint32_t s_long_ovf;

    if (out_count == 0ULL || total_bytes == 0ULL) return;
    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles =
        (total_bytes + static_cast<uint64_t>(kGatherCopyTileBytes) - 1ULL) / kGatherCopyTileBytes;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * static_cast<uint64_t>(kGatherCopyTileBytes);
        const uint64_t tile_b1 =
            (static_cast<uint64_t>(kGatherCopyTileBytes) < total_bytes - tile_b0)
                ? (tile_b0 + static_cast<uint64_t>(kGatherCopyTileBytes))
                : total_bytes;

        __syncthreads();
        if (tid == 0u) {
            s_row_lo = BucketizeDstRowInRange(dst_offsets, 0ULL, out_count - 1ULL,
                                              static_cast<uint32_t>(tile_b0));
        } else if (tid == 1u) {
            s_row_hi = BucketizeDstRowInRange(dst_offsets, 0ULL, out_count - 1ULL,
                                              static_cast<uint32_t>(tile_b1 - 1ULL));
        }
        __syncthreads();

        const uint64_t r_lo = s_row_lo;
        const uint64_t r_hi = s_row_hi;
        if (r_lo >= out_count || r_hi >= out_count || r_lo > r_hi) continue;

        const uint64_t tile_rows = r_hi - r_lo + 1ULL;
        if (tile_rows == 1ULL) {
            const uint32_t d0 = dst_offsets[r_lo];
            const uint32_t s0 = src_offsets[static_cast<uint64_t>(indices[r_lo])];
            const uint32_t copy_len = static_cast<uint32_t>(tile_b1 - tile_b0);
            const uint32_t src_off = s0 + static_cast<uint32_t>(tile_b0 - static_cast<uint64_t>(d0));
            CoopCopyBytesBulk(dst_chars + tile_b0, src_chars + src_off, copy_len, tid);
            continue;
        }

        const uint32_t tb0_u32 = static_cast<uint32_t>(tile_b0);
        const uint32_t tb1_u32 = static_cast<uint32_t>(tile_b1);
        if (tile_rows > 2048ULL) {
            for (uint64_t pos = tile_b0 + static_cast<uint64_t>(tid) * 16ULL; pos < tile_b1;
                 pos += static_cast<uint64_t>(kBlockThreads) * 16ULL) {
                const uint64_t chunk_end = (pos + 16ULL < tile_b1) ? (pos + 16ULL) : tile_b1;
                uint64_t cur_p = pos;
                while (cur_p < chunk_end) {
                    const uint64_t r = BucketizeDstRowInRange(
                        dst_offsets, r_lo, r_hi, static_cast<uint32_t>(cur_p));
                    const uint32_t d0 = dst_offsets[r];
                    const uint32_t d1 = dst_offsets[r + 1ULL];
                    const uint32_t seg_end =
                        (static_cast<uint64_t>(d1) < chunk_end) ? d1 : static_cast<uint32_t>(chunk_end);
                    if (seg_end <= static_cast<uint32_t>(cur_p)) break;
                    const uint32_t clen = seg_end - static_cast<uint32_t>(cur_p);
                    const uint32_t s0 = src_offsets[static_cast<uint64_t>(indices[r])];
                    CopyBytesAlignedThread(dst_chars + cur_p,
                                           src_chars + s0 + (static_cast<uint32_t>(cur_p) - d0),
                                           clen);
                    cur_p = static_cast<uint64_t>(seg_end);
                }
            }
            continue;
        }

        for (uint64_t rb = r_lo; rb <= r_hi; rb += kGatherCopySmemRows) {
            const uint32_t batch_rows = static_cast<uint32_t>(
                (static_cast<uint64_t>(kGatherCopySmemRows) < (r_hi - rb + 1ULL))
                    ? static_cast<uint64_t>(kGatherCopySmemRows)
                    : (r_hi - rb + 1ULL));
            for (uint32_t i = tid; i <= batch_rows; i += kBlockThreads) {
                s_dst_off[i] = dst_offsets[rb + static_cast<uint64_t>(i)];
            }
            if (tid == 0u) {
                s_long_cnt = 0u;
                s_long_ovf = 0u;
            }
            __syncthreads();

            for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                const uint32_t d0 = s_dst_off[i];
                const uint32_t d1 = s_dst_off[i + 1u];
                s_src_off[i] = (d1 > d0)
                                   ? src_offsets[static_cast<uint64_t>(indices[rb + i])]
                                   : 0u;
            }
            __syncthreads();

            for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                const uint32_t d0 = s_dst_off[i];
                const uint32_t d1 = s_dst_off[i + 1u];
                const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                if (out_lo >= out_hi) continue;
                const uint32_t len = out_hi - out_lo;
                if (len >= kGatherCopyLongThresh) {
                    const uint32_t lpos = atomicAdd(&s_long_cnt, 1u);
                    if (lpos < kGatherCopyMaxLongList) s_long_idx[lpos] = i;
                    else atomicOr(&s_long_ovf, 1u);
                } else {
                    const uint32_t src_lo = s_src_off[i] + (out_lo - d0);
                    CopyBytesAlignedThread(dst_chars + out_lo, src_chars + src_lo, len);
                }
            }
            __syncthreads();

            const uint32_t n_long = s_long_cnt;
            if (n_long > 0u) {
                if (s_long_ovf == 0u) {
                    for (uint32_t k = 0u; k < n_long; ++k) {
                        const uint32_t i = s_long_idx[k];
                        const uint32_t d0 = s_dst_off[i];
                        const uint32_t d1 = s_dst_off[i + 1u];
                        const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                        const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                        const uint32_t src_lo = s_src_off[i] + (out_lo - d0);
                        CoopCopyBytesBulk(dst_chars + out_lo, src_chars + src_lo, out_hi - out_lo, tid);
                    }
                } else {
                    for (uint32_t i = 0u; i < batch_rows; ++i) {
                        const uint32_t d0 = s_dst_off[i];
                        const uint32_t d1 = s_dst_off[i + 1u];
                        const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                        const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                        if (out_lo < out_hi && (out_hi - out_lo) >= kGatherCopyLongThresh) {
                            const uint32_t src_lo = s_src_off[i] + (out_lo - d0);
                            CoopCopyBytesBulk(dst_chars + out_lo, src_chars + src_lo,
                                              out_hi - out_lo, tid);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}



template <typename T>
void LaunchGatherFixedOnStream(const TenzzaColumnView *src, const int32_t *d_indices,
                               uint64_t out_count, uint8_t allow_null_sentinel,
                               TenzzaColumnView *dst_out, uint32_t *d_flags, hipStream_t stream) {
    const bool null_free =
        (src->d_valid_bits == nullptr && dst_out->d_valid_bits == nullptr &&
         allow_null_sentinel == 0u);
    if (null_free) {
        const uint64_t work_items = (out_count >= 1024ULL) ? ((out_count + 3ULL) >> 2u) : out_count;
        GatherStats().null_free_fixed_launches.fetch_add(1ULL, std::memory_order_relaxed);
        GatherFixedNullFreeKernel<T><<<GridBlocksFor(work_items), kBlockThreads, 0, stream>>>(
            static_cast<const T *>(src->d_data), src->row_count, d_indices, out_count,
            static_cast<T *>(dst_out->d_data), d_flags);
    } else {
        GatherStats().nullable_fixed_launches.fetch_add(1ULL, std::memory_order_relaxed);
        GatherFixedKernel<T><<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
            static_cast<const T *>(src->d_data), src->d_valid_bits, src->row_count, d_indices,
            out_count, allow_null_sentinel, static_cast<T *>(dst_out->d_data),
            dst_out->d_valid_bits, d_flags);
    }
}

template <typename T>
int32_t DispatchGatherFixed(const TenzzaColumnView *src, const int32_t *d_indices,
                            uint64_t out_count, uint8_t allow_null_sentinel,
                            TenzzaColumnView *dst_out, int32_t device_id) {
    if (!dst_out->d_data || (src->row_count > 0u && !src->d_data)) return TENZZA_PRIM_ERR_INVALID_ARG;

    const uint64_t req_tag = dst_out->_reserved_m2;
    const bool want_batch_start = (req_tag == kGatherBatchStartTag);
    const bool want_batch_append = ((req_tag & kGatherTagMask) == kGatherBatchActivePrefix);
    if (want_batch_start || want_batch_append) {
        auto &bpool = GetGatherBatchPool();
        uint64_t active_token = req_tag;
        GatherBatchSlot *slot = nullptr;
        bool acquired_here = false;
        if (want_batch_start) {
            slot = bpool.TryAcquire(device_id, active_token);
            acquired_here = (slot != nullptr);
        } else {
            slot = bpool.ResolveActive(req_tag, kGatherBatchActivePrefix, device_id);
            if (!slot || slot->col_count >= GatherBatchSlot::kMaxCols) {
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
        }
        if (slot != nullptr) {
            if (acquired_here) {
                DefaultStreamFence fence;
                if (!fence.Wait(slot->stream, device_id) ||
                    HipFail(hipMemsetAsync(slot->d_flags, 0,
                                           sizeof(uint32_t) * 2u * GatherBatchSlot::kMaxCols,
                                           slot->stream))) {
                    (void)hipStreamSynchronize(slot->stream);
                    bpool.Release(slot);
                    dst_out->_reserved_m2 = 0ULL;
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            }
            const uint32_t col_slot = slot->col_count;
            LaunchGatherFixedOnStream<T>(src, d_indices, out_count, allow_null_sentinel, dst_out,
                                         &slot->d_flags[2u * col_slot], slot->stream);
            if (HipFail(hipGetLastError())) {
                if (acquired_here) {
                    (void)hipStreamSynchronize(slot->stream);
                    bpool.Release(slot);
                    dst_out->_reserved_m2 = 0ULL;
                }
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            slot->col_count = col_slot + 1u;
            GatherStats().batch_enqueues.fetch_add(1ULL, std::memory_order_relaxed);
            dst_out->row_count = out_count;
            dst_out->has_nulls = 0u;
            dst_out->_reserved_m2 = active_token;
            return TENZZA_PRIM_OK;
        }
        dst_out->_reserved_m2 = 0ULL;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_flags) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    LaunchGatherFixedOnStream<T>(src, d_indices, out_count, allow_null_sentinel, dst_out, d_flags,
                                 stream);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

int32_t DispatchGatherVarchar(const TenzzaColumnView *src, const int32_t *d_indices,
                              uint64_t out_count, uint8_t allow_null_sentinel,
                              TenzzaColumnView *dst_out, int32_t device_id) {
    if (src->row_count > 0u && !src->d_offs) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (dst_out->d_data != nullptr && dst_out->d_offs == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->row_count > 0u && src->byte_count > 0u && !src->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (out_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const bool probe_cache_opt_in =
        (dst_out->d_data == nullptr && dst_out->_reserved_m2 == kGatherVarcharProbeReqTag);
    if (probe_cache_opt_in ||
        (dst_out->d_data != nullptr && dst_out->_reserved_m2 == kGatherVarcharProbeReqTag)) {
        dst_out->_reserved_m2 = 0ULL;
    }

    // Mode B fast path: reuse precomputed d_offs/d_lens/d_valid_bits from Mode A probe
    // (0 duplicate meta passes, 0 duplicate ExclusiveSum passes, 0 D2H metadata stalls).
    if (dst_out->d_data != nullptr &&
        (dst_out->_reserved_m2 & kGatherTagMask) == kGatherVarcharProbePrefix) {
        uint64_t cached_bytes = 0ULL;
        uint8_t cached_nulls = 0u;
        bool undersized = false;
        if (GetVarcharProbeCache().TryConsume(dst_out->_reserved_m2, src, /*is_store_ref=*/false,
                                              /*expected_store_entry_ptr=*/nullptr, d_indices,
                                              out_count, allow_null_sentinel, dst_out, device_id,
                                              cached_bytes, cached_nulls, undersized)) {
            if (undersized) {
                dst_out->row_count = out_count;
                dst_out->byte_count = cached_bytes;
                dst_out->has_nulls = cached_nulls;
                return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
            }
            dst_out->_reserved_m2 = 0ULL;
            GatherStats().varchar_flat_mode_b_fast_copies.fetch_add(1ULL,
                                                                    std::memory_order_relaxed);
            if (cached_bytes > 0u) {
                if (!src->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
                DefaultStreamFence fence;
                auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
                    tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
                if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
                hipStream_t stream = sc.stream();
                if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                const uint64_t n_tiles =
                    (cached_bytes + static_cast<uint64_t>(kGatherCopyTileBytes) - 1ULL) /
                    kGatherCopyTileBytes;
                const uint32_t tgrid = static_cast<uint32_t>(
                    n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
                CopyVarcharGatherByteTiledKernel<<<tgrid, kBlockThreads, 0, stream>>>(
                    static_cast<const uint8_t *>(src->d_data), src->d_offs, d_indices,
                    dst_out->d_offs, out_count, cached_bytes,
                    static_cast<uint8_t *>(dst_out->d_data));
                if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = out_count;
            dst_out->byte_count = cached_bytes;
            dst_out->has_nulls = cached_nulls;
            return TENZZA_PRIM_OK;
        }
        dst_out->_reserved_m2 = 0ULL;
    }

    const bool need_offsets = (dst_out->d_offs != nullptr);
    const size_t scan_count = static_cast<size_t>(out_count) + 1u;
    size_t len_bytes = 0u;
    if (need_offsets && MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    size_t temp_bytes = 0u;
    if (need_offsets && HipFail(tenzza::runtime::prim::ExclusiveSum(
                            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
                            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    size_t need = 0u;
    const size_t temp_alloc =
        need_offsets ? AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes) : 0u;
    if (AddOverflow(need_offsets ? AlignUp(len_bytes) : 0u, temp_alloc, &need) ||
        AddOverflow(need, kScratchAlign * 2u, &need)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    struct VarcharMetaDev {
        uint32_t flags[2];
        unsigned long long total_bytes;
    };
    static_assert(sizeof(VarcharMetaDev) == 16u, "VarcharMetaDev layout");

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<VarcharMetaDev>(1u);
    uint32_t *d_len = need_offsets ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    void *d_temp = need_offsets ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_meta || (need_offsets && (!d_len || !d_temp))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(VarcharMetaDev), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(out_count);
    GatherStats().varchar_flat_meta_passes.fetch_add(1ULL, std::memory_order_relaxed);
    GatherVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
        src->d_offs, src->d_lens, src->d_valid_bits, src->row_count, src->byte_count, d_indices,
        out_count, allow_null_sentinel, d_len, dst_out->d_lens, dst_out->d_valid_bits,
        d_meta->flags, &d_meta->total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    // Overlap ExclusiveSum with D2H metadata readback so Mode A probe & empty results need 1 sync.
    if (need_offsets) {
        size_t exec_temp = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->d_offs,
                                                        scan_count, stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    auto *h_meta = reinterpret_cast<VarcharMetaDev *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(VarcharMetaDev), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    if (h_meta->flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const uint8_t has_nulls = (h_meta->flags[1] != 0u) ? 1u : 0u;
    if (dst_out->d_data == nullptr) {
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        if (probe_cache_opt_in && need_offsets && total_bytes > 0u) {
            VarcharProbeEntry pe{};
            pe.is_store_ref = false;
            pe.storage_kind = src->storage_kind;
            pe.device_id = device_id;
            pe.allow_null_sentinel = allow_null_sentinel;
            pe.has_nulls = has_nulls;
            pe.src_d_data = src->d_data;
            pe.src_d_offs = src->d_offs;
            pe.src_d_lens = src->d_lens;
            pe.src_d_valid_bits = src->d_valid_bits;
            pe.src_row_count = src->row_count;
            pe.src_byte_count = src->byte_count;
            pe.d_indices = d_indices;
            pe.out_count = out_count;
            pe.dst_d_offs = dst_out->d_offs;
            pe.dst_d_lens = dst_out->d_lens;
            pe.dst_d_valid_bits = dst_out->d_valid_bits;
            pe.total_bytes = total_bytes;
            dst_out->_reserved_m2 = GetVarcharProbeCache().Record(std::move(pe));
        }
        return TENZZA_PRIM_OK;
    }

    if (dst_out->byte_count > 0u && total_bytes > dst_out->byte_count) {
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

    if (total_bytes > 0u) {
        if (!src->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t n_tiles =
            (total_bytes + static_cast<uint64_t>(kGatherCopyTileBytes) - 1ULL) /
            kGatherCopyTileBytes;
        const uint32_t tgrid = static_cast<uint32_t>(
            n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
        CopyVarcharGatherByteTiledKernel<<<tgrid, kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(src->d_data), src->d_offs, d_indices, dst_out->d_offs,
            out_count, total_bytes, static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError())) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    dst_out->row_count = out_count;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = has_nulls;
    return TENZZA_PRIM_OK;
}

// ---------------------------------------------------------------------------
// Resident GpuColumnStore Zero-Copy Unpack & Late-Materialization Gather
// ---------------------------------------------------------------------------

// Null-free fast gather from resident flat GpuFixedCol (0 SMEM, 0 barriers, vectorized).
template <typename DstT, bool RawBitsMode>
__launch_bounds__(256)
__global__ void GatherFromStoreFixedNullFreeKernel(const void *__restrict__ src_data,
                                                   uint8_t src_width, uint64_t src_rows,
                                                   const int32_t *__restrict__ indices_or_null,
                                                   uint64_t out_count, DstT *__restrict__ dst_data,
                                                   uint32_t *__restrict__ d_oob) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;

    auto read_one = [&](uint64_t uidx) -> DstT {
        if constexpr (RawBitsMode) {
            return LdgScalar(static_cast<const DstT *>(src_data) + uidx);
        } else {
            return static_cast<DstT>(
                tenzza::storage::internal::ReadFixedValDev(src_data, src_width, uidx));
        }
    };

    const bool dst_aligned = ((reinterpret_cast<uintptr_t>(dst_data) & 15u) == 0u);
    if (indices_or_null == nullptr) {
        const uint64_t vec_quads = (dst_aligned && out_count <= src_rows) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const uint64_t b = q << 2u;
            Store4Coalesced(dst_data, b, read_one(b), read_one(b + 1ULL), read_one(b + 2ULL),
                            read_one(b + 3ULL));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            if (row >= src_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = read_one(row);
            }
        }
    } else {
        const bool idx_aligned = ((reinterpret_cast<uintptr_t>(indices_or_null) & 15u) == 0u);
        const uint64_t vec_quads = (dst_aligned && idx_aligned) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const int4 iv = reinterpret_cast<const int4 *>(indices_or_null)[q];
            auto fetch = [&](int32_t idx) -> DstT {
                if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                    local_oob = 1u;
                    return DstT{};
                }
                return read_one(static_cast<uint64_t>(idx));
            };
            Store4Coalesced(dst_data, q << 2u, fetch(iv.x), fetch(iv.y), fetch(iv.z), fetch(iv.w));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            const int32_t idx = indices_or_null[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = read_one(static_cast<uint64_t>(idx));
            }
        }
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

// Null-free fast gather directly from GpuFixedCompCol using FixedCompSegmentCursor
// (0 SMEM, 0 PackBlockValidBits, 0 __syncthreads(), vectorized 4-wide index loads & stores).
template <typename DstT, bool RawBitsMode>
__launch_bounds__(256)
__global__ void GatherFromFixedCompCursorNullFreeKernel(
    tenzza::storage::internal::FixedCompCursorView fc,
    const int32_t *__restrict__ indices_or_null, uint64_t out_count,
    DstT *__restrict__ dst_data, uint32_t *__restrict__ d_flags) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    tenzza::storage::internal::FixedCompSegmentCursor cursor{};

    auto decode_one = [&](uint64_t uidx) -> DstT {
        if constexpr (RawBitsMode) {
            uint64_t raw = 0ULL;
            if (tenzza::storage::internal::ReadFixedCompRawWithCursor(fc, uidx, &cursor, raw)) {
                return static_cast<DstT>(raw);
            }
            local_null = 1u;
            return DstT{};
        } else {
            int64_t val = 0LL;
            if (tenzza::storage::internal::ReadFixedCompI64WithCursor(fc, uidx, &cursor, val)) {
                return static_cast<DstT>(val);
            }
            local_null = 1u;
            return DstT{};
        }
    };

    const bool dst_aligned = ((reinterpret_cast<uintptr_t>(dst_data) & 15u) == 0u);
    if (indices_or_null == nullptr) {
        const uint64_t vec_quads =
            (dst_aligned && out_count <= fc.total_rows) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const uint64_t b = q << 2u;
            Store4Coalesced(dst_data, b, decode_one(b), decode_one(b + 1ULL), decode_one(b + 2ULL),
                            decode_one(b + 3ULL));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            if (row >= fc.total_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = decode_one(row);
            }
        }
    } else {
        const bool idx_aligned = ((reinterpret_cast<uintptr_t>(indices_or_null) & 15u) == 0u);
        const uint64_t vec_quads = (dst_aligned && idx_aligned) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const int4 iv = reinterpret_cast<const int4 *>(indices_or_null)[q];
            auto fetch = [&](int32_t idx) -> DstT {
                if (idx < 0 || static_cast<uint64_t>(idx) >= fc.total_rows) {
                    local_oob = 1u;
                    return DstT{};
                }
                return decode_one(static_cast<uint64_t>(idx));
            };
            Store4Coalesced(dst_data, q << 2u, fetch(iv.x), fetch(iv.y), fetch(iv.z), fetch(iv.w));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            const int32_t idx = indices_or_null[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= fc.total_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = decode_one(static_cast<uint64_t>(idx));
            }
        }
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

template <typename DstT, bool RawBitsMode>
__global__ void GatherFromStoreFixedKernel(const void *__restrict__ src_data, uint8_t src_width,
                                           const uint8_t *__restrict__ src_valid_u8,
                                           uint64_t src_rows,
                                           const int32_t *__restrict__ indices_or_null,
                                           uint64_t out_count, uint8_t allow_null_sentinel,
                                           DstT *__restrict__ dst_data,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags) {
    __shared__ uint32_t s_valid[8];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < out_count) {
            uint64_t uidx = row;
            bool in_bounds = true;
            if (indices_or_null != nullptr) {
                const int32_t idx = indices_or_null[row];
                if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                    in_bounds = false;
                } else {
                    uidx = static_cast<uint64_t>(idx);
                }
            } else if (uidx >= src_rows) {
                in_bounds = false;
            }
            if (!in_bounds) {
                dst_data[row] = DstT{};
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else if (!src_valid_u8 || src_valid_u8[uidx] != 0u) {
                if (RawBitsMode) {
                    dst_data[row] = static_cast<const DstT *>(src_data)[uidx];
                } else {
                    const int64_t v =
                        tenzza::storage::internal::ReadFixedValDev(src_data, src_width, uidx);
                    dst_data[row] = static_cast<DstT>(v);
                }
                valid_flag = 1u;
            } else {
                dst_data[row] = DstT{};
                local_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

// Direct zero-decompress gather from GpuFixedCompCol using shared FixedCompSegmentCursor.
// Supports all FixedComp segment encodings (CONST_ALL_NULL, CONST_VAL, UNCOMPRESSED, RLE,
// BITPACKED), sequential or indexed access, exact output width/raw bits, and allow_null_sentinel.
template <typename DstT, bool RawBitsMode>
__global__ void GatherFromFixedCompCursorKernel(
    tenzza::storage::internal::FixedCompCursorView fc,
    const int32_t *__restrict__ indices_or_null, uint64_t out_count,
    uint8_t allow_null_sentinel, DstT *__restrict__ dst_data,
    uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags) {
    __shared__ uint32_t s_valid[8];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    tenzza::storage::internal::FixedCompSegmentCursor cursor{};

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < out_count) {
            uint64_t uidx = row;
            bool in_bounds = true;
            if (indices_or_null != nullptr) {
                const int32_t idx = indices_or_null[row];
                if (idx < 0 || static_cast<uint64_t>(idx) >= fc.total_rows) {
                    in_bounds = false;
                } else {
                    uidx = static_cast<uint64_t>(idx);
                }
            } else if (uidx >= fc.total_rows) {
                in_bounds = false;
            }
            if (!in_bounds) {
                dst_data[row] = DstT{};
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else if constexpr (RawBitsMode) {
                uint64_t raw = 0ULL;
                if (tenzza::storage::internal::ReadFixedCompRawWithCursor(
                        fc, uidx, &cursor, raw)) {
                    dst_data[row] = static_cast<DstT>(raw);
                    valid_flag = 1u;
                } else {
                    dst_data[row] = DstT{};
                    local_null = 1u;
                }
            } else {
                int64_t val = 0LL;
                if (tenzza::storage::internal::ReadFixedCompI64WithCursor(
                        fc, uidx, &cursor, val)) {
                    dst_data[row] = static_cast<DstT>(val);
                    valid_flag = 1u;
                } else {
                    dst_data[row] = DstT{};
                    local_null = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

template <typename DstT, bool RawBitsMode>
void LaunchGatherFixedFromStoreOnStream(
    bool use_direct_comp, const tenzza::storage::internal::FixedCompCursorView &cursor_view,
    const tenzza::storage::internal::GpuFixedCol *flat, const TenzzaColumnView *src,
    const int32_t *d_indices, uint64_t out_count, uint8_t allow_null_sentinel,
    TenzzaColumnView *dst_out, uint32_t *d_flags, hipStream_t stream) {
    const bool null_free_dst =
        (src->d_valid_bits == nullptr && dst_out->d_valid_bits == nullptr &&
         allow_null_sentinel == 0u);
    const uint64_t fast_work = (out_count >= 1024ULL) ? ((out_count + 3ULL) >> 2u) : out_count;
    if (use_direct_comp) {
        if (null_free_dst) {
            GatherStats().null_free_comp_launches.fetch_add(1ULL, std::memory_order_relaxed);
            GatherFromFixedCompCursorNullFreeKernel<DstT, RawBitsMode>
                <<<GridBlocksFor(fast_work), kBlockThreads, 0, stream>>>(
                    cursor_view, d_indices, out_count, static_cast<DstT *>(dst_out->d_data),
                    d_flags);
        } else {
            GatherStats().nullable_fixed_launches.fetch_add(1ULL, std::memory_order_relaxed);
            GatherFromFixedCompCursorKernel<DstT, RawBitsMode>
                <<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
                    cursor_view, d_indices, out_count, allow_null_sentinel,
                    static_cast<DstT *>(dst_out->d_data), dst_out->d_valid_bits, d_flags);
        }
    } else if (null_free_dst && flat->d_valid == nullptr) {
        GatherStats().null_free_store_fixed_launches.fetch_add(1ULL, std::memory_order_relaxed);
        GatherFromStoreFixedNullFreeKernel<DstT, RawBitsMode>
            <<<GridBlocksFor(fast_work), kBlockThreads, 0, stream>>>(
                flat->d_data, flat->width, flat->rows, d_indices, out_count,
                static_cast<DstT *>(dst_out->d_data), d_flags);
    } else {
        GatherStats().nullable_fixed_launches.fetch_add(1ULL, std::memory_order_relaxed);
        GatherFromStoreFixedKernel<DstT, RawBitsMode>
            <<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
                flat->d_data, flat->width, flat->d_valid, flat->rows, d_indices, out_count,
                allow_null_sentinel, static_cast<DstT *>(dst_out->d_data), dst_out->d_valid_bits,
                d_flags);
    }
}

template <typename DstT, bool RawBitsMode>
int32_t DispatchGatherFixedFromStore(const TenzzaColumnView *src, const int32_t *d_indices,
                                     uint64_t out_count, uint8_t allow_null_sentinel,
                                     TenzzaColumnView *dst_out, int32_t device_id) {
    if (device_id != 0 || !dst_out->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t ref_rows = (src->store_table_rows != 0u) ? src->store_table_rows : src->row_count;
    if (d_indices == nullptr && out_count > ref_rows) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

    TenzzaColKey ck{src->store_table_hash, ref_rows, src->store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    if (!entry) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

    // Zero-decompress FixedCompSegmentCursor gather avoids materializing full-column flat
    // copies in VRAM (zero MRU flat cache). Only huge DELTA_FOR columns (> 64K rows) fall back
    // to ephemeral warp-parallel unpack via ResolveFixedColView.
    bool use_direct_comp = false;
    tenzza::storage::internal::FixedCompCursorView cursor_view{};
    std::shared_ptr<tenzza::storage::internal::GpuFixedCol> flat;
    if (entry->layout == TENZZA_COL_FIXED && entry->fixed) {
        flat = entry->fixed;
    } else if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
        flat = tenzza::storage::internal::Store().GetLazyFlat(entry);
        if (!flat && (!RawBitsMode || entry->fixed_comp->src_width == sizeof(DstT))) {
            const bool allow_delta_for = (out_count <= 65536ULL);
            if (tenzza::storage::internal::TryBuildFixedCompCursorView(
                    entry->fixed_comp, cursor_view, allow_delta_for)) {
                use_direct_comp = true;
            }
        }
        if (!flat && !use_direct_comp) {
            // Resolve BEFORE acquiring ArenaPool slot to obey strict lock ordering.
            flat = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        }
    } else {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    if (!use_direct_comp) {
        if (!flat || !flat->d_data) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (RawBitsMode && flat->width != sizeof(DstT)) return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    const uint64_t req_tag = dst_out->_reserved_m2;
    const bool want_batch_start = (req_tag == kGatherBatchStartTag);
    const bool want_batch_append = ((req_tag & kGatherTagMask) == kGatherBatchActivePrefix);
    if (want_batch_start || want_batch_append) {
        auto &bpool = GetGatherBatchPool();
        uint64_t active_token = req_tag;
        GatherBatchSlot *slot = nullptr;
        bool acquired_here = false;
        if (want_batch_start) {
            slot = bpool.TryAcquire(device_id, active_token);
            acquired_here = (slot != nullptr);
        } else {
            slot = bpool.ResolveActive(req_tag, kGatherBatchActivePrefix, device_id);
            if (!slot || slot->col_count >= GatherBatchSlot::kMaxCols) {
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
        }
        if (slot != nullptr) {
            if (acquired_here) {
                DefaultStreamFence fence;
                if (!fence.Wait(slot->stream, device_id) ||
                    HipFail(hipMemsetAsync(slot->d_flags, 0,
                                           sizeof(uint32_t) * 2u * GatherBatchSlot::kMaxCols,
                                           slot->stream))) {
                    (void)hipStreamSynchronize(slot->stream);
                    bpool.Release(slot);
                    dst_out->_reserved_m2 = 0ULL;
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            }
            const uint32_t col_slot = slot->col_count;
            LaunchGatherFixedFromStoreOnStream<DstT, RawBitsMode>(
                use_direct_comp, cursor_view, flat.get(), src, d_indices, out_count,
                allow_null_sentinel, dst_out, &slot->d_flags[2u * col_slot], slot->stream);
            if (HipFail(hipGetLastError())) {
                if (acquired_here) {
                    (void)hipStreamSynchronize(slot->stream);
                    bpool.Release(slot);
                    dst_out->_reserved_m2 = 0ULL;
                }
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            // Pin entry & any ephemeral flat unpack until FlushGatherBatch syncs slot->stream.
            slot->keepalive.push_back(std::move(entry));
            if (flat) slot->keepalive.push_back(std::move(flat));
            slot->col_count = col_slot + 1u;
            GatherStats().batch_enqueues.fetch_add(1ULL, std::memory_order_relaxed);
            dst_out->row_count = out_count;
            dst_out->has_nulls = 0u;
            dst_out->_reserved_m2 = active_token;
            return TENZZA_PRIM_OK;
        }
        dst_out->_reserved_m2 = 0ULL;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_flags) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    LaunchGatherFixedFromStoreOnStream<DstT, RawBitsMode>(
        use_direct_comp, cursor_view, flat.get(), src, d_indices, out_count, allow_null_sentinel,
        dst_out, d_flags, stream);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

__global__ void GatherStoreVarcharMetaKernel(tenzza::storage::internal::FlexStrColDev scol,
                                             uint64_t src_rows,
                                             const int32_t *__restrict__ indices_or_null,
                                             uint64_t out_count, uint8_t allow_null_sentinel,
                                             uint32_t *__restrict__ d_len_scratch,
                                             uint32_t *__restrict__ dst_lengths,
                                             uint64_t *__restrict__ dst_valid,
                                             uint32_t *__restrict__ d_flags,
                                             unsigned long long *__restrict__ d_total_bytes,
                                             uint32_t *__restrict__ d_max_len) {
    __shared__ uint32_t s_valid[8];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ tenzza::storage::BlockFsstLenCache s_fsst;
    __shared__ uint32_t s_cand_fseg;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool has_fsst_col =
        (scol.kind == 1 && scol.vn.d_fsst_slens != nullptr && scol.vn.num_segs > 0u);
    uint32_t loaded_fseg = tenzza::storage::BlockFsstLenCache::kUnloadedSeg;

    if (d_len_scratch != nullptr && blockIdx.x == 0u && tid == 0u) {
        d_len_scratch[out_count] = 0u;
    }

    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        uint32_t len = 0u;
        uint64_t uidx = row;
        bool active = (row < out_count);
        bool in_bounds = active;
        if (active) {
            if (indices_or_null != nullptr) {
                const int32_t idx = indices_or_null[row];
                if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) in_bounds = false;
                else uidx = static_cast<uint64_t>(idx);
            } else if (uidx >= src_rows) {
                in_bounds = false;
            }
        }
        ::tenzza::tl::VarcharNativeRowSpan sp{};
        sp.is_null = 1u;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        uint32_t my_fseg = tenzza::storage::BlockFsstLenCache::kUnloadedSeg;
        if (active && in_bounds) {
            sp = tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
            if (has_fsst_col && sp.is_null == 0u && sp.is_fsst != 0u && slen != nullptr) {
                my_fseg = static_cast<uint32_t>((slen - scol.vn.d_fsst_slens) >> 8u);
            }
        }
        if (has_fsst_col) {
            __syncthreads();
            if (tid == 0u) s_cand_fseg = tenzza::storage::BlockFsstLenCache::kUnloadedSeg;
            __syncthreads();
            if (my_fseg < tenzza::storage::BlockFsstLenCache::kClearedSeg) {
                atomicMin(&s_cand_fseg, my_fseg);
            }
            __syncthreads();
            const uint32_t cand = s_cand_fseg;
            if (cand < tenzza::storage::BlockFsstLenCache::kClearedSeg) {
                s_fsst.Load(scol.vn.d_fsst_slens, cand, loaded_fseg);
            }
        }
        if (active) {
            if (!in_bounds) {
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else if (sp.is_null != 0u) {
                local_null = 1u;
            } else {
                const uint8_t *eff_slen =
                    (sp.is_fsst != 0u && my_fseg == loaded_fseg &&
                     loaded_fseg < tenzza::storage::BlockFsstLenCache::kClearedSeg)
                        ? s_fsst.slen : slen;
                len = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, eff_slen);
                if (len >= 512u && d_max_len != nullptr) atomicMax(d_max_len, len);
                valid_flag = 1u;
                thread_bytes += static_cast<uint64_t>(len);
            }
            if (d_len_scratch != nullptr) d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    s_bytes[tid] = thread_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void CopyStoreVarcharKernel(tenzza::storage::internal::FlexStrColDev scol,
                                       uint64_t src_rows,
                                       const int32_t *__restrict__ indices_or_null,
                                       const uint32_t *__restrict__ dst_offsets,
                                       const uint32_t *__restrict__ dst_lengths,
                                       uint64_t out_count, uint8_t *__restrict__ dst_chars) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_cand_fseg;
    const uint32_t tid = threadIdx.x;
    const bool has_fsst_col = (scol.kind == 1 && scol.vn.d_fsst_syms != nullptr &&
                               scol.vn.d_fsst_slens != nullptr && scol.vn.num_segs > 0u);
    uint32_t loaded_fseg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * blockDim.x;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        ::tenzza::tl::VarcharNativeRowSpan sp{};
        sp.is_null = 1u;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        uint32_t my_fseg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
        bool has_work = false;
        if (row < out_count) {
            const uint32_t len = (dst_lengths != nullptr)
                                     ? dst_lengths[row]
                                     : (dst_offsets[row + 1ULL] - dst_offsets[row]);
            if (len > 0u) {
                const uint64_t uidx = (indices_or_null != nullptr)
                                          ? static_cast<uint64_t>(indices_or_null[row])
                                          : row;
                if (uidx < src_rows) {
                    sp = tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
                    if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                        has_work = true;
                        if (has_fsst_col && sp.is_fsst != 0u && slen != nullptr) {
                            my_fseg = static_cast<uint32_t>((slen - scol.vn.d_fsst_slens) >> 8u);
                        }
                    }
                }
            }
        }
        if (has_fsst_col) {
            __syncthreads();
            if (tid == 0u) s_cand_fseg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
            __syncthreads();
            if (my_fseg < tenzza::storage::BlockFsstSymCache::kClearedSeg) {
                atomicMin(&s_cand_fseg, my_fseg);
            }
            __syncthreads();
            const uint32_t cand = s_cand_fseg;
            if (cand < tenzza::storage::BlockFsstSymCache::kClearedSeg) {
                s_fsst.Load(scol.vn.d_fsst_syms, scol.vn.d_fsst_slens, cand, loaded_fseg);
            }
        }
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const uint8_t *flat_src = nullptr;
        uint8_t *flat_dst = nullptr;
        uint32_t flat_len = 0u;
        bool need_warp_copy = false;
        if (has_work) {
            const uint32_t dst_off = dst_offsets[row];
            if (sp.is_fsst != 0u) {
                const bool use_smem =
                    (my_fseg == loaded_fseg &&
                     loaded_fseg < tenzza::storage::BlockFsstSymCache::kClearedSeg);
                (void)tenzza::storage::internal::VNativeRowCopyBytesDev(
                    sp, use_smem ? s_fsst.sym : sym, use_smem ? s_fsst.slen : slen,
                    dst_chars, dst_off);
            } else if (sp.len < 16u) {
                uint8_t *dp = dst_chars + dst_off;
                const uint8_t *src_p = sp.ptr;
                for (uint32_t j = 0u; j < sp.len; ++j) dp[j] = __ldg(src_p + j);
            } else {
                flat_src = sp.ptr;
                flat_dst = dst_chars + dst_off;
                flat_len = sp.len;
                need_warp_copy = true;
            }
        }
        WarpCooperativeFlatCopy(flat_src, flat_dst, flat_len, need_warp_copy);
#else
        if (has_work) {
            const bool use_smem =
                (sp.is_fsst != 0u && my_fseg == loaded_fseg &&
                 loaded_fseg < tenzza::storage::BlockFsstSymCache::kClearedSeg);
            (void)tenzza::storage::internal::VNativeRowCopyBytesDev(
                sp, use_smem ? s_fsst.sym : sym, use_smem ? s_fsst.slen : slen,
                dst_chars, dst_offsets[row]);
        }
#endif
    }
}

// Skew-resistant Byte-Tiled CTA Merge-Path copy from resident FlexStrColDev store.
// Uncompressed/Dict rows split across multiple 4 KB CTAs; any FSST row is decoded once
// by the tile covering its output start offset d0.
__global__ void CopyStoreVarcharByteTiledKernel(
    tenzza::storage::internal::FlexStrColDev scol, uint64_t src_rows,
    const int32_t *__restrict__ indices_or_null, const uint32_t *__restrict__ dst_offsets,
    uint64_t out_count, uint64_t total_bytes, uint8_t *__restrict__ dst_chars) {
    __shared__ uint64_t s_row_lo;
    __shared__ uint64_t s_row_hi;
    __shared__ uint32_t s_dst_off[kGatherCopySmemRows + 1u];
    __shared__ uint32_t s_long_idx[kGatherCopyMaxLongList];
    __shared__ uint32_t s_long_cnt;
    __shared__ uint32_t s_long_ovf;

    if (out_count == 0ULL || total_bytes == 0ULL) return;
    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles =
        (total_bytes + static_cast<uint64_t>(kGatherCopyTileBytes) - 1ULL) / kGatherCopyTileBytes;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * static_cast<uint64_t>(kGatherCopyTileBytes);
        const uint64_t tile_b1 =
            (static_cast<uint64_t>(kGatherCopyTileBytes) < total_bytes - tile_b0)
                ? (tile_b0 + static_cast<uint64_t>(kGatherCopyTileBytes))
                : total_bytes;

        __syncthreads();
        if (tid == 0u) {
            s_row_lo = BucketizeDstRowInRange(dst_offsets, 0ULL, out_count - 1ULL,
                                              static_cast<uint32_t>(tile_b0));
        } else if (tid == 1u) {
            s_row_hi = BucketizeDstRowInRange(dst_offsets, 0ULL, out_count - 1ULL,
                                              static_cast<uint32_t>(tile_b1 - 1ULL));
        }
        __syncthreads();

        const uint64_t r_lo = s_row_lo;
        const uint64_t r_hi = s_row_hi;
        if (r_lo >= out_count || r_hi >= out_count || r_lo > r_hi) continue;

        const uint64_t tile_rows = r_hi - r_lo + 1ULL;
        const uint32_t tb0_u32 = static_cast<uint32_t>(tile_b0);
        const uint32_t tb1_u32 = static_cast<uint32_t>(tile_b1);
        if (tile_rows == 1ULL) {
            const uint32_t d0 = dst_offsets[r_lo];
            const uint64_t uidx = (indices_or_null != nullptr)
                                      ? static_cast<uint64_t>(indices_or_null[r_lo])
                                      : r_lo;
            if (uidx < src_rows) {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
                if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                    if (sp.is_fsst == 0u) {
                        const uint32_t copy_len = static_cast<uint32_t>(tile_b1 - tile_b0);
                        const uint32_t rel = tb0_u32 - d0;
                        CoopCopyBytesBulk(dst_chars + tile_b0, sp.ptr + rel, copy_len, tid);
                    } else if (tid == 0u && d0 >= tb0_u32 && d0 < tb1_u32) {
                        (void)tenzza::storage::internal::VNativeRowCopyBytesDev(
                            sp, sym, slen, dst_chars, d0);
                    }
                }
            }
            continue;
        }

        if (tile_rows > 2048ULL) {
            for (uint64_t pos = tile_b0 + static_cast<uint64_t>(tid) * 16ULL; pos < tile_b1;
                 pos += static_cast<uint64_t>(kBlockThreads) * 16ULL) {
                const uint64_t chunk_end = (pos + 16ULL < tile_b1) ? (pos + 16ULL) : tile_b1;
                uint64_t cur_p = pos;
                while (cur_p < chunk_end) {
                    const uint64_t r = BucketizeDstRowInRange(
                        dst_offsets, r_lo, r_hi, static_cast<uint32_t>(cur_p));
                    const uint32_t d0 = dst_offsets[r];
                    const uint32_t d1 = dst_offsets[r + 1ULL];
                    const uint32_t seg_end =
                        (static_cast<uint64_t>(d1) < chunk_end) ? d1 : static_cast<uint32_t>(chunk_end);
                    if (seg_end <= static_cast<uint32_t>(cur_p)) break;
                    const uint64_t uidx = (indices_or_null != nullptr)
                                              ? static_cast<uint64_t>(indices_or_null[r])
                                              : r;
                    if (uidx < src_rows) {
                        const uint64_t *sym = nullptr;
                        const uint8_t *slen = nullptr;
                        const auto sp =
                            tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
                        if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                            if (sp.is_fsst == 0u) {
                                const uint32_t clen = seg_end - static_cast<uint32_t>(cur_p);
                                CopyBytesAlignedThread(
                                    dst_chars + cur_p,
                                    sp.ptr + (static_cast<uint32_t>(cur_p) - d0), clen);
                            } else if (static_cast<uint32_t>(cur_p) == d0) {
                                (void)tenzza::storage::internal::VNativeRowCopyBytesDev(
                                    sp, sym, slen, dst_chars, d0);
                            }
                        }
                    }
                    cur_p = static_cast<uint64_t>(seg_end);
                }
            }
            continue;
        }

        for (uint64_t rb = r_lo; rb <= r_hi; rb += kGatherCopySmemRows) {
            const uint32_t batch_rows = static_cast<uint32_t>(
                (static_cast<uint64_t>(kGatherCopySmemRows) < (r_hi - rb + 1ULL))
                    ? static_cast<uint64_t>(kGatherCopySmemRows)
                    : (r_hi - rb + 1ULL));
            for (uint32_t i = tid; i <= batch_rows; i += kBlockThreads) {
                s_dst_off[i] = dst_offsets[rb + static_cast<uint64_t>(i)];
            }
            if (tid == 0u) {
                s_long_cnt = 0u;
                s_long_ovf = 0u;
            }
            __syncthreads();

            for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                const uint32_t d0 = s_dst_off[i];
                const uint32_t d1 = s_dst_off[i + 1u];
                const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                if (out_lo >= out_hi) continue;
                const uint32_t len = out_hi - out_lo;
                if (len >= kGatherCopyLongThresh) {
                    const uint32_t lpos = atomicAdd(&s_long_cnt, 1u);
                    if (lpos < kGatherCopyMaxLongList) s_long_idx[lpos] = i;
                    else atomicOr(&s_long_ovf, 1u);
                } else {
                    const uint64_t r = rb + static_cast<uint64_t>(i);
                    const uint64_t uidx = (indices_or_null != nullptr)
                                              ? static_cast<uint64_t>(indices_or_null[r])
                                              : r;
                    if (uidx < src_rows) {
                        const uint64_t *sym = nullptr;
                        const uint8_t *slen = nullptr;
                        const auto sp =
                            tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
                        if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                            if (sp.is_fsst == 0u) {
                                CopyBytesAlignedThread(dst_chars + out_lo, sp.ptr + (out_lo - d0),
                                                       len);
                            } else if (d0 >= tb0_u32 && d0 < tb1_u32) {
                                (void)tenzza::storage::internal::VNativeRowCopyBytesDev(
                                    sp, sym, slen, dst_chars, d0);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            const uint32_t n_long = s_long_cnt;
            if (n_long > 0u) {
                auto handle_long = [&](uint32_t i) {
                    const uint32_t d0 = s_dst_off[i];
                    const uint32_t d1 = s_dst_off[i + 1u];
                    const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                    const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                    if (out_lo >= out_hi || (out_hi - out_lo) < kGatherCopyLongThresh) return;
                    const uint64_t r = rb + static_cast<uint64_t>(i);
                    const uint64_t uidx = (indices_or_null != nullptr)
                                              ? static_cast<uint64_t>(indices_or_null[r])
                                              : r;
                    if (uidx < src_rows) {
                        const uint64_t *sym = nullptr;
                        const uint8_t *slen = nullptr;
                        const auto sp =
                            tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
                        if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                            if (sp.is_fsst == 0u) {
                                CoopCopyBytesBulk(dst_chars + out_lo, sp.ptr + (out_lo - d0),
                                                  out_hi - out_lo, tid);
                            } else if (tid == 0u && d0 >= tb0_u32 && d0 < tb1_u32) {
                                (void)tenzza::storage::internal::VNativeRowCopyBytesDev(
                                    sp, sym, slen, dst_chars, d0);
                            }
                        }
                    }
                };
                if (s_long_ovf == 0u) {
                    for (uint32_t k = 0u; k < n_long; ++k) handle_long(s_long_idx[k]);
                } else {
                    for (uint32_t i = 0u; i < batch_rows; ++i) handle_long(i);
                }
            }
            __syncthreads();
        }
    }
}

int32_t DispatchGatherVarcharFromStore(const TenzzaColumnView *src, const int32_t *d_indices,
                                       uint64_t out_count, uint8_t allow_null_sentinel,
                                       TenzzaColumnView *dst_out, int32_t device_id) {
    if (device_id != 0) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t ref_rows = (src->store_table_rows != 0u) ? src->store_table_rows : src->row_count;
    if (d_indices == nullptr && out_count > ref_rows) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    if (dst_out->d_data != nullptr && dst_out->d_offs == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (out_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    TenzzaColKey ck{src->store_table_hash, ref_rows, src->store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    if (!entry) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    const auto scol = tenzza::storage::internal::MakeFlexStrColDev(entry.get());
    if (scol.kind == 0) return TENZZA_PRIM_ERR_INVALID_ARG;

    const bool probe_cache_opt_in =
        (dst_out->d_data == nullptr && dst_out->_reserved_m2 == kGatherVarcharProbeReqTag);
    if (probe_cache_opt_in ||
        (dst_out->d_data != nullptr && dst_out->_reserved_m2 == kGatherVarcharProbeReqTag)) {
        dst_out->_reserved_m2 = 0ULL;
    }

    // Mode B fast path: reuse Mode A's precomputed d_offs/d_lens/d_valid_bits with
    // 0 duplicate meta passes, 0 duplicate ExclusiveSum passes, and 0 D2H metadata stalls.
    if (dst_out->d_data != nullptr &&
        (dst_out->_reserved_m2 & kGatherTagMask) == kGatherVarcharProbePrefix) {
        uint64_t cached_bytes = 0ULL;
        uint8_t cached_nulls = 0u;
        bool undersized = false;
        uint32_t cached_max_len = 0u;
        if (GetVarcharProbeCache().TryConsume(dst_out->_reserved_m2, src, /*is_store_ref=*/true,
                                              entry.get(), d_indices, out_count,
                                              allow_null_sentinel, dst_out, device_id, cached_bytes,
                                              cached_nulls, undersized, &cached_max_len)) {
            if (undersized) {
                dst_out->row_count = out_count;
                dst_out->byte_count = cached_bytes;
                dst_out->has_nulls = cached_nulls;
                return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
            }
            dst_out->_reserved_m2 = 0ULL;
            GatherStats().varchar_store_mode_b_fast_copies.fetch_add(1ULL,
                                                                     std::memory_order_relaxed);
            if (cached_bytes > 0u) {
                DefaultStreamFence fence;
                auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
                    tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
                if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
                hipStream_t stream = sc.stream();
                if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                const bool has_fsst_col = (scol.kind == 1 && scol.vn.d_fsst_syms != nullptr &&
                                           scol.vn.d_fsst_slens != nullptr && scol.vn.num_segs > 0u);
                if (!has_fsst_col || cached_max_len >= 512u) {
                    const uint64_t n_tiles =
                        (cached_bytes + static_cast<uint64_t>(kGatherCopyTileBytes) - 1ULL) /
                        kGatherCopyTileBytes;
                    const uint32_t tgrid = static_cast<uint32_t>(
                        n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
                    CopyStoreVarcharByteTiledKernel<<<tgrid, kBlockThreads, 0, stream>>>(
                        scol, ref_rows, d_indices, dst_out->d_offs, out_count, cached_bytes,
                        static_cast<uint8_t *>(dst_out->d_data));
                } else {
                    const uint32_t grid = GridBlocksFor(out_count);
                    CopyStoreVarcharKernel<<<grid, kBlockThreads, 0, stream>>>(
                        scol, ref_rows, d_indices, dst_out->d_offs, dst_out->d_lens, out_count,
                        static_cast<uint8_t *>(dst_out->d_data));
                }
                if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = out_count;
            dst_out->byte_count = cached_bytes;
            dst_out->has_nulls = cached_nulls;
            return TENZZA_PRIM_OK;
        }
        dst_out->_reserved_m2 = 0ULL;
    }

    const bool need_offsets = (dst_out->d_offs != nullptr);
    const size_t scan_count = static_cast<size_t>(out_count) + 1u;
    size_t len_bytes = 0u;
    if (need_offsets && MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    size_t temp_bytes = 0u;
    if (need_offsets && HipFail(tenzza::runtime::prim::ExclusiveSum(
                            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
                            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    size_t need = 0u;
    const size_t temp_alloc =
        need_offsets ? AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes) : 0u;
    if (AddOverflow(need_offsets ? AlignUp(len_bytes) : 0u, temp_alloc, &need) ||
        AddOverflow(need, kScratchAlign * 2u, &need)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    struct VarcharMetaDev {
        uint32_t flags[2];
        unsigned long long total_bytes;
        uint32_t max_len;
        uint32_t _pad;
    };
    static_assert(sizeof(VarcharMetaDev) == 24u, "VarcharMetaDev layout");

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<VarcharMetaDev>(1u);
    uint32_t *d_len = need_offsets ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    void *d_temp = need_offsets ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_meta || (need_offsets && (!d_len || !d_temp))) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(VarcharMetaDev), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(out_count);
    GatherStats().varchar_store_meta_passes.fetch_add(1ULL, std::memory_order_relaxed);
    GatherStoreVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
        scol, ref_rows, d_indices, out_count, allow_null_sentinel, d_len, dst_out->d_lens,
        dst_out->d_valid_bits, d_meta->flags, &d_meta->total_bytes, &d_meta->max_len);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    // Overlap ExclusiveSum with D2H metadata readback so Mode A probe & empty results need 1 sync.
    if (need_offsets) {
        size_t exec_temp = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->d_offs,
                                                scan_count, stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    auto *h_meta = reinterpret_cast<VarcharMetaDev *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(VarcharMetaDev), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    if (h_meta->flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const uint8_t has_nulls = (h_meta->flags[1] != 0u) ? 1u : 0u;
    // Mode A (probe): dst_out->d_data == nullptr returns exact byte_count (offsets already synced)
    // and records a single-use token in dst_out->_reserved_m2 when caller explicitly opted in
    // with kGatherVarcharProbeReqTag and total_bytes > 0.
    if (dst_out->d_data == nullptr) {
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        if (probe_cache_opt_in && need_offsets && total_bytes > 0u) {
            VarcharProbeEntry pe{};
            pe.is_store_ref = true;
            pe.storage_kind = src->storage_kind;
            pe.device_id = device_id;
            pe.allow_null_sentinel = allow_null_sentinel;
            pe.has_nulls = has_nulls;
            pe.store_table_hash = src->store_table_hash;
            pe.store_table_rows = ref_rows;
            pe.store_col_idx = src->store_col_idx;
            pe.store_entry_weak = entry;
            pe.d_indices = d_indices;
            pe.out_count = out_count;
            pe.dst_d_offs = dst_out->d_offs;
            pe.dst_d_lens = dst_out->d_lens;
            pe.dst_d_valid_bits = dst_out->d_valid_bits;
            pe.total_bytes = total_bytes;
            pe.max_len = h_meta->max_len;
            dst_out->_reserved_m2 = GetVarcharProbeCache().Record(std::move(pe));
        }
        return TENZZA_PRIM_OK;
    }

    // Mode B (copy): require dst_out->byte_count >= total_bytes; if undersized, report exact
    // required byte_count in dst_out->byte_count and return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS.
    if (total_bytes > dst_out->byte_count) {
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

    if (total_bytes > 0u) {
        const bool has_fsst_col = (scol.kind == 1 && scol.vn.d_fsst_syms != nullptr &&
                                   scol.vn.d_fsst_slens != nullptr && scol.vn.num_segs > 0u);
        if (!has_fsst_col || h_meta->max_len >= 512u) {
            const uint64_t n_tiles =
                (total_bytes + static_cast<uint64_t>(kGatherCopyTileBytes) - 1ULL) /
                kGatherCopyTileBytes;
            const uint32_t tgrid = static_cast<uint32_t>(
                n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
            CopyStoreVarcharByteTiledKernel<<<tgrid, kBlockThreads, 0, stream>>>(
                scol, ref_rows, d_indices, dst_out->d_offs, out_count, total_bytes,
                static_cast<uint8_t *>(dst_out->d_data));
        } else {
            CopyStoreVarcharKernel<<<grid, kBlockThreads, 0, stream>>>(
                scol, ref_rows, d_indices, dst_out->d_offs, d_len, out_count,
                static_cast<uint8_t *>(dst_out->d_data));
        }
        if (HipFail(hipGetLastError())) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    dst_out->row_count = out_count;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = has_nulls;
    return TENZZA_PRIM_OK;
}

} // namespace
} // namespace tenzza::runtime::prim_core

// ============================================================================
// Pure-C ABI Exports (ABI Version, Gather, Span Fill & Row-ID Composition)
// ============================================================================

extern "C" uint32_t tenzza_prim_abi_version(void) {
    return TENZZA_PRIMITIVES_ABI_VERSION;
}

extern "C" int32_t tenzza_prim_gather(const TenzzaColumnView *src, const int32_t *d_indices,
                                      uint64_t out_count, uint8_t allow_null_sentinel,
                                      TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!src || !dst_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    const bool src_is_flat = (src->storage_kind == TENZZA_STORAGE_FLAT);
    const bool src_is_store_ref =
        (src->storage_kind == TENZZA_STORAGE_FIXED_COMP_REF ||
         src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if ((!src_is_flat && !src_is_store_ref) ||
        dst_out->storage_kind != TENZZA_STORAGE_FLAT || src->dtype != dst_out->dtype) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    const auto dtype = static_cast<TenzzaDType>(src->dtype);
    if ((dtype != TENZZA_DTYPE_VARCHAR && tenzza::runtime::table::DTypeByteWidth(dtype) == 0u) ||
        (src_is_store_ref && dtype == TENZZA_DTYPE_I128)) {
        return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    if (out_count == 0u) {
        if ((dst_out->_reserved_m2 & kGatherTagMask) == kGatherStatsQueryPrefix) {
            const uint32_t metric = static_cast<uint32_t>(dst_out->_reserved_m2 & 0xFFFFFFFFULL);
            dst_out->_reserved_m2 = HandleGatherStatsQuery(metric);
            dst_out->row_count = 0u;
            dst_out->has_nulls = 0u;
            return TENZZA_PRIM_OK;
        }
        if ((dst_out->_reserved_m2 & kGatherTagMask) == kGatherBatchFlushPrefix) {
            return FlushGatherBatch(dst_out->_reserved_m2, dst_out, device_id);
        }
        if (dst_out->_reserved_m2 == kGatherQueryStoreHasNullsTag && src_is_store_ref) {
            return QueryStoreRefHasNulls(src, dst_out, device_id);
        }
        if (dtype == TENZZA_DTYPE_VARCHAR) {
            if (dst_out->_reserved_m2 == kGatherVarcharProbeReqTag) {
                dst_out->_reserved_m2 = 0ULL;
            }
            if (dst_out->d_offs != nullptr) {
                DefaultStreamFence fence;
                auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u,
                                                               device_id);
                if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
                if (!fence.Wait(sc.stream(), device_id) ||
                    HipFail(hipMemsetAsync(dst_out->d_offs, 0, sizeof(uint32_t), sc.stream()))) {
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            }
            dst_out->byte_count = 0u;
        }
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }

    if (src_is_store_ref) {
        switch (dtype) {
        case TENZZA_DTYPE_I8:
            return DispatchGatherFixedFromStore<int8_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_I16:
            return DispatchGatherFixedFromStore<int16_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_I32:
            return DispatchGatherFixedFromStore<int32_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_I64:
            return DispatchGatherFixedFromStore<int64_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_BOOL:
            return DispatchGatherFixedFromStore<uint8_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U16:
            return DispatchGatherFixedFromStore<uint16_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U32:
            return DispatchGatherFixedFromStore<uint32_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U64:
            return DispatchGatherFixedFromStore<uint64_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_F32:
            return DispatchGatherFixedFromStore<uint32_t, true>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_F64:
            return DispatchGatherFixedFromStore<uint64_t, true>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_VARCHAR:
            return DispatchGatherVarcharFromStore(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        default:
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
    }

    if (!d_indices) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->row_count == 0u && allow_null_sentinel == 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    switch (dtype) {
    case TENZZA_DTYPE_I8: return DispatchGatherFixed<int8_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I16: return DispatchGatherFixed<int16_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I32: return DispatchGatherFixed<int32_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I64: return DispatchGatherFixed<int64_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I128: return DispatchGatherFixed<TenzzaI128>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return DispatchGatherFixed<uint8_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U16: return DispatchGatherFixed<uint16_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U32: return DispatchGatherFixed<uint32_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U64: return DispatchGatherFixed<uint64_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_F32: return DispatchGatherFixed<float>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_F64: return DispatchGatherFixed<double>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_VARCHAR: return DispatchGatherVarchar(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_prim_fill_spans_u32(
    const uint32_t *h_starts, const uint32_t *h_out_offs, const uint32_t *h_lens,
    uint32_t num_spans, uint64_t total_rows, uint32_t *d_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (total_rows == 0ULL || num_spans == 0u) return TENZZA_PRIM_OK;
    if (!h_starts || !h_out_offs || !h_lens || !d_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (total_rows > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const size_t spans_bytes = static_cast<size_t>(num_spans) * sizeof(RowSpanU32);
    const size_t need_dev = AlignUp(spans_bytes);
    const size_t need_host = AlignUp(spans_bytes, 64u);

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *h_stage = reinterpret_cast<RowSpanU32 *>(sc.h_meta());
    for (uint32_t s = 0u; s < num_spans; ++s) {
        h_stage[s] = RowSpanU32{h_starts[s], h_out_offs[s], h_lens[s]};
    }
    auto *d_spans = reinterpret_cast<RowSpanU32 *>(sc.d_base());
    if (HipFail(hipMemcpyAsync(d_spans, h_stage, spans_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    FillSpansU32Kernel<<<GridBlocksFor(total_rows), kBlockThreads, 0, stream>>>(
        d_spans, num_spans, total_rows, d_out);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_PRIM_OK;
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_prim_compose_row_ids(
    const int32_t *base_ids, uint64_t base_n, const int32_t *gather_ids, uint64_t out_n,
    uint8_t allow_null_sentinel, int32_t *out_ids, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (out_n == 0ULL) return TENZZA_PRIM_OK;
    if (!gather_ids || !out_ids) return TENZZA_PRIM_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                   kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *d_oob = reinterpret_cast<uint32_t *>(sc.d_base());
    auto *h_oob = reinterpret_cast<uint32_t *>(sc.h_meta());
    *h_oob = 0u;
    if (HipFail(hipMemsetAsync(d_oob, 0, sizeof(uint32_t), stream))) {
        (void)hipStreamSynchronize(stream);
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    ComposeRowIdsKernel<<<GridBlocksFor(out_n), kBlockThreads, 0, stream>>>(
        base_ids, base_n, gather_ids, out_n, allow_null_sentinel, out_ids, d_oob);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_oob, d_oob, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        (void)hipStreamSynchronize(stream);
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (*h_oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    return TENZZA_PRIM_OK;
}
