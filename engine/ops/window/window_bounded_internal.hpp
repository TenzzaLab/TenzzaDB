// SPDX-License-Identifier: Apache-2.0
// Shared host utilities, IntervalPrefix types, and cross-TU entry declarations
// for extended GPU window execution (order, hash fast paths, prefix/RMQ, frames).
#pragma once

#include "ops/window/window_bounded_common.hpp"
#include "common/semantics/exact_avg.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "tenzza_expr_api.h"

#include <cmath>
#include <type_traits>

namespace tenzza::window::ext {

// The row-ID bound gives signed 64-bit month/day totals and 96-bit tick
// totals. Keep them wide until the requested interval has been isolated.
struct IntervalPrefix {
    int64_t months;
    int64_t days;
    TenzzaI128 ticks;
    uint32_t count;
    uint32_t large;
};

struct AddIntervalPrefix {
    __host__ __device__ inline IntervalPrefix operator()(const IntervalPrefix &a,
                                                         const IntervalPrefix &b) const {
        return IntervalPrefix{a.months + b.months, a.days + b.days, AddI128Vals(a.ticks, b.ticks),
                              a.count + b.count, a.large + b.large};
    }
};



inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddRegion(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    const size_t min_raw = (raw == 0u) ? kScratchAlign : raw;
    if (min_raw > std::numeric_limits<size_t>::max() - kScratchAlign) return false;
    const size_t aligned = AlignUp(min_raw);
    if (aligned > std::numeric_limits<size_t>::max() - total) return false;
    total += aligned;
    return true;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint64_t ComputeWinEffectiveFreeVram(
    int32_t device_id, uint64_t row_count = std::numeric_limits<uint64_t>::max()) {
    if (row_count <= 65536ULL) {
        TenzzaMemoryArbitratorStats mst{};
        if (tenzza_mem_arbitrator_stats(device_id, &mst) == TENZZA_PRIM_OK &&
            mst.effective_budget_bytes > 0ULL) {
            uint64_t used_b = mst.store_live_bytes;
            used_b = (mst.query_live_bytes > std::numeric_limits<uint64_t>::max() - used_b)
                         ? std::numeric_limits<uint64_t>::max()
                         : (used_b + mst.query_live_bytes);
            used_b = (mst.scratch_live_bytes > std::numeric_limits<uint64_t>::max() - used_b)
                         ? std::numeric_limits<uint64_t>::max()
                         : (used_b + mst.scratch_live_bytes);
            const uint64_t arb_rem =
                (mst.effective_budget_bytes > used_b) ? (mst.effective_budget_bytes - used_b) : 0ULL;
            const uint64_t reserve =
                tenzza::runtime::hw::GetGpuDeviceProfile(device_id).ScratchReserveBytes();
            if (arb_rem >= reserve + (64ULL << 20)) {
                return arb_rem;
            }
        }
    }
    return tenzza::runtime::QueryEffectiveFreeVramBytes(device_id);
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline uint64_t NumBitmaskWords(uint64_t rows) { return (rows + 63ULL) >> 6u; }

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

inline int32_t ValidateDevice(int32_t device_id) {
    return (tenzza::runtime::prim_core::ValidateDeviceFast(device_id, true) == TENZZA_PRIM_OK)
               ? TENZZA_WIN_OK
               : TENZZA_WIN_ERR_INVALID_ARG;
}

using tenzza::runtime::DefaultStreamFence;

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c), off(0u) {}
    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }
    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr
                                                     : static_cast<T *>(AllocBytes(bytes));
    }
};

inline bool IsValidDType(int32_t dt) {
    return dt >= static_cast<int32_t>(TENZZA_DTYPE_I8) && dt <= static_cast<int32_t>(TENZZA_DTYPE_I128);
}

inline bool IsIntOutDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32;
}

inline bool IsNumericDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_I128;
}

inline bool IsIntLikeDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_I128;
}

// As in DuckDB, SMALLINT and its DECIMAL representation use binary64
// division. Wider integers divide with a 64-bit significand before narrowing.
__device__ inline double FinalizeWindowAverage(TenzzaI128 sum, uint64_t count,
                                              int32_t dtype, uint64_t scale_bits) {
    if (!scale_bits) scale_bits = tenzza::runtime::semantics::DoubleToBits(1.0);
    if (dtype == TENZZA_DTYPE_I16) {
        return static_cast<double>(static_cast<int64_t>(sum.lo)) /
               (static_cast<double>(count) * tenzza::runtime::semantics::BitsToDouble(scale_bits));
    }
    return tenzza::common::semantics::DivI128ByU64ScaleToDoubleExact({sum.lo, sum.hi}, count, scale_bits);
}

inline int32_t ResolveWinCol(const TenzzaColumnView &v, uint64_t expected_rows, int32_t device_id,
                             std::vector<std::shared_ptr<void>> &pins, WinDeviceCol &out) {
    out = WinDeviceCol{};
    if (!IsValidDType(v.dtype) || v.row_count != expected_rows) return TENZZA_WIN_ERR_INVALID_ARG;
    out.dtype = v.dtype;
    out.avg_scale_bits = v._reserved_m2;

    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (expected_rows > 0ULL) {
            if (v.dtype == TENZZA_DTYPE_VARCHAR) {
                if (!v.d_offs || (v.byte_count > 0ULL && !v.d_data)) {
                    return TENZZA_WIN_ERR_INVALID_ARG;
                }
            } else if (!v.d_data) {
                return TENZZA_WIN_ERR_INVALID_ARG;
            }
        }
        out.data = v.d_data;
        out.offsets = v.d_offs;
        out.lengths = v.d_lens;
        out.valid_bits = v.d_valid_bits;
        out.byte_count = v.byte_count;
        return TENZZA_WIN_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        if (v.d_indexed_row_ids != nullptr || v.dtype == TENZZA_DTYPE_VARCHAR || v.dtype == TENZZA_DTYPE_I128) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        if (expected_rows == 0ULL) return TENZZA_WIN_OK;
        if (device_id != 0) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : expected_rows;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_WIN_ERR_INVALID_ARG;
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < expected_rows) return TENZZA_WIN_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        if ((v.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
            (v.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.fixed_width = ff->width;
        out.valid_is_u8 = (out.valid_u8 != nullptr) ? 1u : 0u;
        return TENZZA_WIN_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        if (expected_rows == 0ULL) return TENZZA_WIN_OK;
        if (device_id != 0) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : expected_rows;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_WIN_ERR_INVALID_ARG;
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        if (flex.kind == 1 &&
            (!entry->vnative || (v.d_indexed_row_ids == nullptr && entry->vnative->total_rows < expected_rows))) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        if (flex.kind == 2 &&
            (!entry->vdict || (v.d_indexed_row_ids == nullptr && entry->vdict->total_rows < expected_rows))) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        pins.push_back(std::move(entry));
        out.is_flex_str = 1u;
        out.flex_str = flex;
        return TENZZA_WIN_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        if (expected_rows == 0ULL) return TENZZA_WIN_OK;
        TenzzaColumnView flat_v{};
        const int32_t mrc = tenzza_dict_materialize_flat(&v, &flat_v, device_id);
        if (mrc != TENZZA_EXPR_OK) {
            return (mrc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? TENZZA_WIN_ERR_DEVICE_ALLOC
                                                         : TENZZA_WIN_ERR_INVALID_ARG;
        }
        std::shared_ptr<TenzzaColumnView> flat_pin(
            new TenzzaColumnView(flat_v), [device_id](TenzzaColumnView *p) {
                if (!p) return;
                if (p->d_data) (void)tenzza_device_free(p->d_data, device_id);
                if (p->d_offs) (void)tenzza_device_free(p->d_offs, device_id);
                if (p->d_lens) (void)tenzza_device_free(p->d_lens, device_id);
                if (p->d_valid_bits) (void)tenzza_device_free(p->d_valid_bits, device_id);
                delete p;
            });
        out.data = flat_pin->d_data;
        out.offsets = flat_pin->d_offs;
        out.lengths = flat_pin->d_lens;
        out.valid_bits = flat_pin->d_valid_bits;
        out.byte_count = flat_pin->byte_count;
        pins.push_back(std::move(flat_pin));
        return TENZZA_WIN_OK;
    }

    return TENZZA_WIN_ERR_UNSUPPORTED_OP;
}

template <typename T>
inline int32_t CopyScalarToHostSync(hipStream_t stream, const T *d_src, void *h_scratch, T &out) {
    auto *h_dst = reinterpret_cast<T *>(h_scratch);
    if (HipFail(hipMemcpyAsync(h_dst, d_src, sizeof(T), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    out = *h_dst;
    return TENZZA_WIN_OK;
}

// Returns true iff frame_kind is ROWS_BOUNDED with static max window span <= 16 rows.
inline bool IsSmallStaticBoundedWindow(int32_t frame_kind,
                                       const TenzzaWindowBoundedFrameSpec &b) {
    if (frame_kind != TENZZA_WIN_FRAME_ROWS_BOUNDED) return false;
    auto is_rel = [](int32_t k) {
        return k == TENZZA_WIN_BOUND_PRECEDING || k == TENZZA_WIN_BOUND_CURRENT_ROW ||
               k == TENZZA_WIN_BOUND_FOLLOWING;
    };
    if (!is_rel(b.start_kind) || !is_rel(b.end_kind)) return false;
    if (b.start_offset > 1000000LL || b.end_offset > 1000000LL) return false;
    const int64_t s_rel = (b.start_kind == TENZZA_WIN_BOUND_PRECEDING)
                              ? -b.start_offset
                              : ((b.start_kind == TENZZA_WIN_BOUND_FOLLOWING) ? b.start_offset : 0LL);
    const int64_t e_rel = (b.end_kind == TENZZA_WIN_BOUND_PRECEDING)
                              ? -b.end_offset
                              : ((b.end_kind == TENZZA_WIN_BOUND_FOLLOWING) ? b.end_offset : 0LL);
    return (e_rel - s_rel) <= 15LL;
}

inline uint32_t ComputeRmqLevels(uint64_t num_blocks) {
    uint32_t levels = 1u;
    while ((1ULL << levels) <= num_blocks) {
        ++levels;
    }
    return levels;
}


inline int32_t MapSortV2StatusToRa(int32_t rc) {
    switch (rc) {
    case TENZZA_SORT_OK:                         return TENZZA_WIN_OK;
    case TENZZA_SORT_ERR_INVALID_ARG:            return TENZZA_WIN_ERR_INVALID_ARG;
    case TENZZA_SORT_ERR_UNSUPPORTED:            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    case TENZZA_SORT_ERR_NON_BINARY_COLLATION:   return TENZZA_WIN_ERR_NON_BINARY_COLLATION;
    case TENZZA_SORT_ERR_DEVICE_ALLOC:           return TENZZA_WIN_ERR_DEVICE_ALLOC;
    case TENZZA_SORT_ERR_BUFFER_TOO_SMALL:       return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
    default:                                   return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
}

// Sorts ONLY partition + order key row IDs via fast radix-accelerated sort_v2 when applicable.
// MUST be called with ZERO ExecSlotLease held (lock-order invariant).
inline int32_t TryPreSortViaSortV2(const TenzzaTableDesc *input_table,
                                   const TenzzaWindowSpec *spec, uint64_t n, int32_t device_id,
                                   ScopedDeviceRaw &d_presorted_out, bool &used_sort_v2) {
    used_sort_v2 = false;
    const uint32_t total_keys = spec->num_partition_keys + spec->num_order_keys;
    if (total_keys == 0u || total_keys > TENZZA_SORT_MAX_KEYS || n < kSortV2MinRows) {
        return TENZZA_WIN_OK;
    }
    TenzzaSortKeySpec ks[TENZZA_SORT_MAX_KEYS]{};
    for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
        ks[k].col_idx = spec->partition_col_idxs[k];
        ks[k].order_flags = 0u; // ASC | NULLS_FIRST (groups NULL==NULL contiguously)
    }
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
        ks[spec->num_partition_keys + k].col_idx = spec->order_col_idxs[k];
        ks[spec->num_partition_keys + k].order_flags = spec->order_flags[k];
    }
    TenzzaSortPlanDesc plan{};
    plan.num_keys = total_keys;
    plan.stable_tiebreak = 1u;
    plan.has_limit = 0u;
    plan.keys = ks;

    if (!d_presorted_out.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), device_id)) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    uint64_t sorted_cnt = 0ULL;
    const int32_t src = tenzza_sort_multi_key(
        input_table, &plan, static_cast<uint32_t *>(d_presorted_out.ptr), &sorted_cnt, device_id);
    if (src == TENZZA_SORT_OK && sorted_cnt == n) {
        used_sort_v2 = true;
        return TENZZA_WIN_OK;
    }
    d_presorted_out.Reset();
    if (src == TENZZA_SORT_OK) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    if (src == TENZZA_SORT_ERR_UNSUPPORTED) return TENZZA_WIN_OK; // fall back to MergeSortPairs
    return MapSortV2StatusToRa(src);
}


// Cross-TU entry points implemented in window_bounded.hip, window_hash_fast.hip,
// and window_bounded_prefix.hip (WindowOrder::Build/Release live in window_order.hip).
void LaunchFillArangeU32(hipStream_t stream, uint32_t grid, uint32_t *dst, uint64_t n);
void LaunchFillAllValidBitmask(hipStream_t stream, uint32_t grid, uint64_t *valid_bits, uint64_t n);

int32_t TryEvalUnorderedFullPartitionFast(const TenzzaWindowSpec *specs,
                                          const WinDeviceCol *key_cols,
                                          const WinDeviceCol *val_cols, uint32_t count, uint64_t n,
                                          TenzzaColumnView *outputs, int32_t device_id,
                                          bool &used_fast, uint64_t fallback_budget);

int32_t TryQualifyPartitionedTop1Hash(const TenzzaWindowSpec *spec, const WinDeviceCol *h_key_cols,
                                      uint64_t n, uint64_t max_rank_incl, uint32_t *d_out_row_ids,
                                      uint64_t *h_out_count,
                                      TenzzaColumnView *out_rank_col_or_null, uint64_t rank_cap,
                                      int32_t device_id, bool &used_fast, uint64_t fallback_budget);

constexpr uint32_t kWinHashMaxBatch = 8u;

int32_t QueryWindowPrefixScanTempBytes(bool use_interval_prefix, bool use_i64_fast_sum,
                                       bool use_i64_valid_fast_sum, bool use_i128_prefix,
                                       bool use_float_prefix, size_t n_sz, size_t &max_temp_inout);

int32_t EvalRunningSumI64Window(const WindowOrder &order, const WinDeviceCol &value, uint64_t n,
                                int64_t *prefix, void *temp, size_t capacity,
                                TenzzaColumnView &dst);

int32_t EvalRunningSumI64ValidWindow(const WindowOrder &order, const WinDeviceCol &value,
                                     uint64_t n, I64SumValidState *prefix, void *temp,
                                     size_t capacity, TenzzaColumnView &dst, uint8_t *valid);

int32_t EvalIntegralWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                           TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                           uint64_t n, I128SumState *prefix, void *temp, size_t capacity,
                           TenzzaColumnView &dst, uint8_t *valid, uint32_t *status,
                           bool reuse_prefix);

int32_t EvalIntervalWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                           TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                           uint64_t n, IntervalPrefix *prefix, void *temp, size_t capacity,
                           TenzzaColumnView &dst, uint8_t *valid, uint32_t *status,
                           bool reuse_prefix);

int32_t EvalFloatWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                        TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                        uint64_t n, FloatSumState *prefix, void *temp, size_t capacity,
                        TenzzaColumnView &dst, uint8_t *valid, bool reuse_prefix);

int32_t EvalMinMaxRowsWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                             TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                             uint64_t n, bool is_max, bool extreme_rows, bool use_rmq,
                             uint64_t rmq_blocks, uint32_t rmq_levels, void *d_rmq_vals,
                             void *d_rmq_pref, void *d_rmq_suff, void *d_rmq_st, uint32_t *ids,
                             uint8_t *valid);

int32_t EvalMinMaxFixedWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                              TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                              uint64_t n, bool is_max, bool use_rmq, uint64_t rmq_blocks,
                              uint32_t rmq_levels, void *d_rmq_vals, void *d_rmq_pref,
                              void *d_rmq_suff, void *d_rmq_st, TenzzaColumnView &dst,
                              uint8_t *valid);

} // namespace tenzza::window::ext
