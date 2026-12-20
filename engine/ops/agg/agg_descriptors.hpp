// SPDX-License-Identifier: Apache-2.0
// Device-copyable column, key, aggregate, SoA, spill, and distinct lookup descriptors.
#pragma once

#include "ops/agg/agg_common_helpers.hpp"

namespace tenzza::agg {

// ---------------------------------------------------------------------------
// Device-Copyable Column, Key, Aggregate, & Partial State Descriptors
// ---------------------------------------------------------------------------

struct GaggFlexVarcharRef {
    tenzza::storage::internal::FlexStrColDev flex{};
    // Strictly per-query ephemeral LocalDict entry hashes/lengths (owned by GaggResolvedContext,
    // freed automatically when the query completes; zero cross-query store state).
    const uint64_t *d_ephemeral_dict_h64 = nullptr;
    const uint32_t *d_ephemeral_dict_len = nullptr;
    const uint32_t *d_ephemeral_seg_dict_base = nullptr;
    uint32_t ephemeral_num_segs = 0u;
    uint8_t is_transient_dict = 0u;
    uint8_t dict_is_canonical = 0u;
    uint8_t _pad_td[2]{};
    const uint64_t *d_dict_valid_bits = nullptr;
    const uint64_t *d_row_valid_bits = nullptr;
};

struct GaggDeviceCol {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    const GaggFlexVarcharRef *d_flex;
    uint64_t row_count;
    uint64_t byte_count;
    int16_t dtype;
    uint8_t val_transform;   // TenzzaAggValTransform (0=identity, 1=char_len, 2=octet_len)
    uint8_t _pad_col;
    uint8_t has_nulls;
    uint8_t valid_is_u8;     // 1 = valid_u8 (1B/row from GpuFixedCol), 0 = valid_bits bitmask
    uint8_t fixed_width;     // 0 = flat native dtype width; 1/2/4/8 = GpuFixedCol storage width
    uint8_t is_flex_varchar; // 1 = resident FlexStrColDev wrapper at *d_flex
};
static_assert(sizeof(GaggDeviceCol) == 72u, "GaggDeviceCol size must stay compact");

inline GaggDeviceCol MakeDeviceCol(const TenzzaColumnView &v) {
    GaggDeviceCol c{};
    c.data = v.d_data;
    c.offsets = v.d_offs;
    c.lengths = v.d_lens;
    c.valid_bits = v.d_valid_bits;
    c.valid_u8 = nullptr;
    c.d_flex = nullptr;
    c.row_count = v.row_count;
    c.byte_count = v.byte_count;
    c.dtype = static_cast<int16_t>(v.dtype);
    c.val_transform = TENZZA_AGG_VAL_IDENTITY;
    c._pad_col = 0u;
    c.has_nulls = (v.has_nulls != 0u && v.d_valid_bits != nullptr) ? 1u : 0u;
    c.valid_is_u8 = 0u;
    c.fixed_width = 0u;
    c.is_flex_varchar = 0u;
    return c;
}

struct GaggKeySet {
    uint32_t num_keys;
    uint32_t _pad;
    GaggDeviceCol cols[TENZZA_AGG_MAX_KEYS];
};

struct GaggAggDesc {
    int32_t agg_op;
    int32_t distinct_tier_hint;
    GaggDeviceCol val_col;
    const uint64_t *filter_bits;
    const tenzza::storage::internal::GpuVarcharNativeCompCol *host_vnative; // host-only metadata
    uint8_t has_filter;
    uint8_t is_int_avg;
    uint8_t val_transform;
    uint8_t val_xform_leaf_ok; // 1 = flat VARCHAR or all-LocalDict with d_ephemeral_dict_len
    uint8_t _pad[4];
};
static_assert(sizeof(GaggAggDesc) == 104u, "GaggAggDesc size must stay compact");

__host__ __device__ inline bool IsRowIdMinMaxCol(const GaggDeviceCol &col) {
    return (col.dtype == TENZZA_DTYPE_VARCHAR && col.val_transform == TENZZA_AGG_VAL_IDENTITY) ||
           col.dtype == TENZZA_DTYPE_I128;
}

__host__ __device__ inline bool IsVarcharMinMaxAgg(const GaggAggDesc &ad) {
    return IsMinMaxOp(ad.agg_op) && ad.val_col.dtype == TENZZA_DTYPE_VARCHAR &&
           ad.val_transform == TENZZA_AGG_VAL_IDENTITY;
}

struct GaggAggSet {
    uint32_t num_aggs;
    uint32_t _pad;
    const uint64_t *global_filter;
    GaggAggDesc aggs[TENZZA_AGG_MAX_AGGS];
};

struct GaggPartialAggState {
    uint64_t u0; // count / sum_i128.lo / ord_key / best_row_id
    uint64_t u1; // sum_i128.hi / valid_cnt
    uint64_t u2; // sum_i128.ext
    uint64_t u3; // sum_i128.cnt / valid_cnt
    double d0;   // sum_f64 / welford.mean
    double d1;   // welford.m2
};

struct AggSoaPtrs {
    uint64_t *u64_a;  // count / lo / ord_key
    uint64_t *u64_b;  // hi / cnt (for MIN/MAX fixed, SUM_F64, AVG, VAR)
    uint64_t *u64_c;  // ext (SUM_I128 / int AVG)
    uint64_t *u64_d;  // cnt (SUM_I128)
    double *f64_a;    // sum (SUM_F64, AVG, VAR)
    double *f64_b;    // m2 (VAR)
    double *f64_c;    // corr (VAR)
    uint32_t *row_id; // best_row (MIN/MAX VARCHAR/I128)
    WelfordState *wf; // optional Welford merge accumulator
};

struct AggSoaSet {
    AggSoaPtrs ptrs[TENZZA_AGG_MAX_AGGS];
};

struct FlushedSmemKey {
    uint32_t owner_row;
    uint32_t _pad;
    uint64_t hash64;
};

struct SpillHandoff {
    const FlushedSmemKey *d_flushed_keys;
    const GaggPartialAggState *d_flushed_aggs; // [num_flushed * num_aggs]
    uint64_t num_flushed;
    const uint32_t *d_overflow_rows;
    uint64_t num_overflow_rows;
    const uint8_t *d_tile_done; // [num_tiles], 1 = aggregated in SMEM+overflow, 0 = unclaimed
    uint64_t num_tiles;
    uint32_t tile_rows;
};

struct GaggInlineAggExprSet {
    uint32_t inline_key_mask = 0u; // bit k = 1 iff key[k] evaluates inline E3 program
    uint32_t inline_agg_mask = 0u; // bit a = 1 iff agg[a] evaluates inline E3 program
    tenzza::expr::inlined::ExprInlineProgramRef filter_prog{};
    tenzza::expr::inlined::ExprInlineProgramRef key_progs[TENZZA_AGG_MAX_KEYS]{};
    tenzza::expr::inlined::ExprInlineProgramRef agg_progs[TENZZA_AGG_MAX_AGGS]{};
};

struct GaggResolvedContext {
    uint64_t row_count = 0ULL;
    const uint32_t *d_active_rows = nullptr;
    uint64_t active_row_count = 0ULL;
    bool global_filter_all_false = false;
    bool has_precomputed_filter_popcnt = false;
    uint64_t precomputed_filter_popcnt = 0ULL;
    GaggKeySet keys{};
    GaggAggSet aggs{};
    GaggInlineAggExprSet inline_exprs{};
    const GaggInlineAggExprSet *d_inline_exprs = nullptr;
    uint32_t *d_external_overflow_flag = nullptr;
    hipStream_t caller_stream = nullptr;
    bool has_inline_filter = false;
    bool has_inline_key_expr = false;
    bool has_inline_agg_expr = false;
    mutable bool pending_default_stream_work = false;
    TenzzaColumnView key_views[TENZZA_AGG_MAX_KEYS]{};
    TenzzaColumnView agg_views[TENZZA_AGG_MAX_AGGS]{};
    const tenzza::storage::internal::GpuVarcharNativeCompCol
        *key_host_vnative[TENZZA_AGG_MAX_KEYS]{};
    const uint64_t *key_ephemeral_dict_h64[TENZZA_AGG_MAX_KEYS]{};
    uint64_t *key_ephemeral_dict_h64_mut[TENZZA_AGG_MAX_KEYS]{};
    const uint32_t *key_ephemeral_ld_seg_ids[TENZZA_AGG_MAX_KEYS]{};
    const uint32_t *key_ephemeral_ld_prefix[TENZZA_AGG_MAX_KEYS]{};
    uint32_t key_ephemeral_num_ld_segs[TENZZA_AGG_MAX_KEYS]{};
    uint32_t key_ephemeral_total_entries[TENZZA_AGG_MAX_KEYS]{};
    bool key_ephemeral_hashes_deferred[TENZZA_AGG_MAX_KEYS]{};
    bool key_is_known_const[TENZZA_AGG_MAX_KEYS]{};
    bool has_any_var = false;
    bool has_any_distinct = false;
    std::vector<DeviceBuf> owned_expr_bufs;
    std::vector<std::shared_ptr<void>> pinned_store_refs;

    ~GaggResolvedContext() {
        if (pending_default_stream_work) {
            (void)hipStreamSynchronize(nullptr);
            pending_default_stream_work = false;
        }
    }
};

inline bool IsPureFusedCountStar(const GaggAggSet &aggs) {
    return aggs.num_aggs == 1u &&
           aggs.aggs[0].agg_op == TENZZA_AGG_OP_COUNT_STAR &&
           aggs.aggs[0].has_filter == 0u;
}

inline bool HasAnyNonDistinctAgg(const GaggAggSet &aggs) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) return true;
    }
    return false;
}

inline bool HasAnyValTransform(const GaggAggSet &aggs) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (aggs.aggs[a].val_transform != TENZZA_AGG_VAL_IDENTITY) return true;
    }
    return false;
}

inline bool CanUseFusedInlineMultiAgg(const GaggAggSet &aggs, bool &has_varchar_mm_out) {
    has_varchar_mm_out = false;
    if (aggs.num_aggs == 0u || aggs.num_aggs > kFusedMultiAggMaxAggrs) return false;
    if (IsPureFusedCountStar(aggs)) return false;
    bool any_non_distinct = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        any_non_distinct = true;
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY && ad.val_xform_leaf_ok == 0u) {
            return false;
        }
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
            break;
        case TENZZA_AGG_OP_COUNT:
            if (ad.val_col.is_flex_varchar != 0u && ad.val_transform == TENZZA_AGG_VAL_IDENTITY) {
                return false;
            }
            break;
        case TENZZA_AGG_OP_SUM_I128:
        case TENZZA_AGG_OP_SUM_F64:
        case TENZZA_AGG_OP_AVG:
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                has_varchar_mm_out = true;
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                return false;
            }
            break;
        default:
            return false;
        }
    }
    return any_non_distinct;
}

struct alignas(16) DistinctSlot128 {
    uint64_t meta;
    uint64_t val;
};

struct InlineKeyGidLookup {
    GaggKeySet keys{};
    const uint64_t *d_inline_keys = nullptr;
    const uint32_t *d_slot_gid = nullptr;
    uint64_t ht_cap = 0ULL;
    uint8_t pair32 = 0u;
};

} // namespace tenzza::agg
