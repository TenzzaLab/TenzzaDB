#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_sort_api.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace m8 {
int tryL2RadixAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                  TenzzaAggResultDesc &out);
int tryL2RadixBitmaskAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                         const TenzzaBitmaskDistinctHint *hints, uint32_t numHints,
                         TenzzaAggResultDesc &out);
int tryAutoSmallSpanBitmaskDistinct(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                                    TenzzaAggResultDesc &out);
int tryL2PartitionedCountDistinct(const TenzzaColumnView &src, uint32_t rows, uint32_t groups,
                                  const uint64_t *aggFilterMask, const uint64_t *globalFilterMask,
                                  const uint32_t *rowGroupBuf, TenzzaColumnView &dst);
int tryL2PartitionedCountDistinctBatch(const TenzzaTableDesc &input,
                                       const TenzzaAggPlanDesc &plan,
                                       const std::vector<uint32_t> &distOrigIdx,
                                       uint32_t rows,
                                       uint32_t groups,
                                       const uint32_t *rowGroupBuf,
                                       TenzzaAggResultDesc &out,
                                       std::vector<uint8_t> &handledOut);
} // namespace m8

namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
using U64 = uint64_t;

constexpr int kInvalid = TENZZA_AGG_ERR_INVALID_ARG;
constexpr int kUnsupported = TENZZA_AGG_ERR_UNSUPPORTED;
constexpr int kAlloc = TENZZA_AGG_ERR_DEVICE_ALLOC;
constexpr int kLaunch = TENZZA_AGG_ERR_KERNEL_LAUNCH;
constexpr int kSmall = TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

struct AfBuf {
    void *ptr = nullptr;
    AfBuf() = default;
    AfBuf(const AfBuf &) = delete;
    AfBuf &operator=(const AfBuf &) = delete;
    ~AfBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    void *release() { return std::exchange(ptr, nullptr); }
    U32 *u32() const { return static_cast<U32 *>(ptr); }
    U64 *u64() const { return static_cast<U64 *>(ptr); }
};

struct AfKeyDesc {
    U64 data, valid, offs, lens;
    U32 dtype, byteCount;
};
struct AfStdAggDesc {
    U64 data, valid, filter, outData, outValid, outAvg;
    U32 op, inDtype, outDtype, accOff, narrowSum, pad;
};
struct AfBmHintDesc {
    int64_t minVal, maxVal;
    U64 data, valid, filter, outData, outValid;
    U32 inDtype, isSigned, maxSpan, wordOff32, numWords32, pad;
};
struct AfBmCfg {
    U32 rows, htCap, numKeys, keyIsVarchar, numStdAggs, numHints, stdWords, bmWords, capGroups, pad;
    U64 globalMask;
    AfKeyDesc keys[2];
    U64 outKeyData[2], outKeyValid[2];
    AfStdAggDesc stdAggs[10];
    AfBmHintDesc hints[8];
};
struct AfHcCfg {
    U32 rows, htCap, numKeys, numAggs, accWords, primaryAggIdx, orderDesc, hasSec, targetK, maxCandOut;
    U64 globalMask, minOrd, maxOrd, cutLo, cutHi;
    U32 capEqual, pad0;
    AfKeyDesc keys[2];
    AfStdAggDesc aggs[8];
};
struct AfHgCfg {
    U32 rows, htCap, numKeys, numStdAggs, stdWords, capGroups;
    U64 globalMask;
    AfKeyDesc keys[3];
    U64 outKeyData[3], outKeyValid[3];
    AfStdAggDesc stdAggs[8];
};

static_assert(sizeof(AfKeyDesc) == 40);
static_assert(sizeof(AfStdAggDesc) == 72);
static_assert(sizeof(AfBmHintDesc) == 80);

inline bool isFixedScalarType(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL;
}
inline bool isIntOrBoolType(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}
inline bool isNarrowIntType(int dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_BOOL;
}
inline size_t fixedWidth(int dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        case TENZZA_DTYPE_I128: return 16u;
        default: return 0u;
    }
}

bool mapStdAgg(const TenzzaAggSpec &spec, const Column *cols, U32 numCols, U64 rows,
               const Column &dst, AfStdAggDesc &ad, U32 &accWords, bool &hasMin, bool &isAvg) {
    ad = {};
    isAvg = false;
    if (spec.expr_input_or_null) return false;
    if (spec.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
        if (dst.dtype != TENZZA_DTYPE_I64 && dst.dtype != TENZZA_DTYPE_U64) return false;
        ad.op = 0u;
        ad.outDtype = U32(dst.dtype);
        ad.accOff = accWords;
        accWords += 1u;
    } else if (spec.agg_op == TENZZA_AGG_OP_COUNT) {
        if (spec.value_col_idx >= numCols) return false;
        if (dst.dtype != TENZZA_DTYPE_I64 && dst.dtype != TENZZA_DTYPE_U64) return false;
        const Column &src = cols[spec.value_col_idx];
        if (src.storage_kind != TENZZA_STORAGE_FLAT || src.d_indexed_row_ids) return false;
        ad.op = 1u;
        ad.inDtype = U32(src.dtype);
        ad.outDtype = U32(dst.dtype);
        ad.accOff = accWords;
        accWords += 1u;
        if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, ad.valid)) {
            return false;
        }
    } else if (spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
               spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
        if (spec.value_col_idx >= numCols) return false;
        const Column &src = cols[spec.value_col_idx];
        if (src.storage_kind != TENZZA_STORAGE_FLAT || src.d_indexed_row_ids) return false;
        if (!isIntOrBoolType(src.dtype) || src.dtype == TENZZA_DTYPE_U64) return false;
        const bool avg = (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128);
        if (avg && dst.dtype != TENZZA_DTYPE_F64 && dst.dtype != TENZZA_DTYPE_F32) return false;
        if (!avg && dst.dtype != TENZZA_DTYPE_I128) return false;
        const bool narrow = isNarrowIntType(src.dtype) && rows < (1ull << 31);
        ad.op = avg ? 3u : 2u;
        ad.inDtype = U32(src.dtype);
        ad.outDtype = U32(dst.dtype);
        ad.narrowSum = narrow ? 1u : 0u;
        ad.accOff = accWords;
        accWords += narrow ? 3u : 4u;
        isAvg = avg;
        size_t w = fixedWidth(src.dtype);
        if (rows && !m8::resolveSpan(src.d_data, rows * w, ad.data)) return false;
        if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, ad.valid)) {
            return false;
        }
    } else if (spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) {
        if (spec.value_col_idx >= numCols) return false;
        const Column &src = cols[spec.value_col_idx];
        if (src.storage_kind != TENZZA_STORAGE_FLAT || src.d_indexed_row_ids) return false;
        if (!isFixedScalarType(src.dtype) || dst.dtype != src.dtype ||
            src.dtype == TENZZA_DTYPE_F32 || src.dtype == TENZZA_DTYPE_F64) return false;
        if (accWords & 1u) ++accWords; // 8-byte alignment for atomic_ulong min/max!
        ad.op = (spec.agg_op == TENZZA_AGG_OP_MIN) ? 4u : 5u;
        ad.inDtype = U32(src.dtype);
        ad.outDtype = U32(dst.dtype);
        ad.accOff = accWords;
        accWords += 3u;
        if (ad.op == 4u) hasMin = true;
        size_t w = fixedWidth(src.dtype);
        if (rows && !m8::resolveSpan(src.d_data, rows * w, ad.data)) return false;
        if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, ad.valid)) {
            return false;
        }
    } else {
        return false;
    }
    if (spec.has_filter_mask && spec.d_filter_bitmask_or_null) {
        if (!m8::resolveSpan(spec.d_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, ad.filter)) {
            return false;
        }
    }
    if (!m8::resolveSpan(dst.d_data, 1u, ad.outData)) return false;
    if (dst.d_valid_bits && !m8::resolveSpan(dst.d_valid_bits, 8u, ad.outValid)) return false;
    return true;
}

bool resolveKeyCol(const Column &src, U64 rows, AfKeyDesc &kd, bool allowVarchar) {
    kd = {};
    if (src.storage_kind != TENZZA_STORAGE_FLAT || src.d_indexed_row_ids) return false;
    kd.dtype = U32(src.dtype);
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        if (!allowVarchar || src.byte_count > UINT32_MAX || !src.d_offs) return false;
        kd.byteCount = U32(src.byte_count);
        if (src.byte_count && !m8::resolveSpan(src.d_data, src.byte_count, kd.data)) return false;
        if (rows && !m8::resolveSpan(src.d_offs, (rows + (src.d_lens ? 0ull : 1ull)) * 4ull, kd.offs)) return false;
        if (src.d_lens && rows && !m8::resolveSpan(src.d_lens, rows * 4ull, kd.lens)) return false;
    } else if (isFixedScalarType(src.dtype)) {
        size_t w = fixedWidth(src.dtype);
        if (rows && !m8::resolveSpan(src.d_data, rows * w, kd.data)) return false;
    } else {
        return false;
    }
    if (src.d_valid_bits && rows &&
        !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, kd.valid)) return false;
    return true;
}

U64 estimateActiveRows(const U64 *globalMask, U64 rows) {
    if (!globalMask || rows == 0ull) return rows;
    if (m8::isPtrPending(globalMask) && !m8::flush()) return rows;
    U64 fullW = rows / 64ull;
    U64 pop = 0ull;
    for (U64 w = 0ull; w < fullW; ++w) pop += U64(std::popcount(globalMask[w]));
    if (rows & 63ull) pop += U64(std::popcount(globalMask[fullW] & ((1ull << (rows & 63ull)) - 1ull)));
    return pop;
}
} // namespace

// ============================================================================
// 1. C ABI: tenzza_agg_l2_radix_bitmask_eval
// ============================================================================
extern "C" int32_t tenzza_agg_l2_radix_bitmask_eval(const TenzzaTableDesc *table,
                                                    const TenzzaAggPlanDesc *plan,
                                                    const TenzzaBitmaskDistinctHint *hints,
                                                    uint32_t num_hints,
                                                    TenzzaAggResultDesc *result_inout,
                                                    int32_t device_id) try {
    if (!table || !plan || !result_inout || device_id != 0 || (num_hints && !hints)) return kInvalid;
    if (m8::specializationsDisabled()) return kUnsupported;
    if (num_hints == 0u || num_hints > 8u || plan->num_keys > 2u || plan->num_aggs == 0u ||
        plan->num_aggs > 10u || plan->has_limit || !result_inout->out_agg_cols) {
        return kUnsupported;
    }
    if (table->row_count > UINT32_MAX) return kUnsupported;
    const U64 rows = table->row_count;

    // Resolve store refs and canonical dictionary keys
    std::vector<Column> cols(table->cols, table->cols + table->num_cols);
    std::vector<std::shared_ptr<const void>> pins;
    std::vector<Column> origDictKeys(plan->num_keys);
    std::vector<bool> isCanonDictKey(plan->num_keys, false);
    std::vector<bool> isKeyCol(table->num_cols, false);
    for (U32 k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].is_expr || plan->keys[k].col_idx >= table->num_cols) return kUnsupported;
        isKeyCol[plan->keys[k].col_idx] = true;
    }
    for (size_t c = 0u; c < cols.size(); ++c) {
        auto &col = cols[c];
        if (col.d_indexed_row_ids) return kUnsupported;
        if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            auto p = m8::pinFixed(col);
            if (!p) return kUnsupported;
            pins.push_back(std::move(p));
        } else if (col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                   col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
            auto vp = m8::pinVarchar(col);
            if (!vp) return kUnsupported;
            m8::fillVarcharView(*vp, col);
            pins.push_back(std::move(vp));
        }
    }
    if (plan->num_keys >= 1u && rows >= 65536ull &&
        (plan->ndv_hint == 0ull || plan->ndv_hint > 16384ull ||
         plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)) {
        TenzzaTableDesc resolvedTbl{U32(cols.size()), 0u, rows, cols.data()};
        int l2Rc = m8::tryL2RadixBitmaskAgg(resolvedTbl, *plan, hints, num_hints, *result_inout);
        if (l2Rc <= 0) return l2Rc;
    }
    for (U32 k = 0u; k < plan->num_keys; ++k) {
        auto &col = cols[plan->keys[k].col_idx];
        if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
            col.dict_is_canonical && !col.d_dict_valid_bits && col.d_dict_codes) {
            origDictKeys[k] = col;
            isCanonDictKey[k] = true;
            Column codeKey{};
            codeKey.dtype = TENZZA_DTYPE_U32;
            codeKey.storage_kind = TENZZA_STORAGE_FLAT;
            codeKey.row_count = col.row_count;
            codeKey.byte_count = col.row_count * 4ull;
            codeKey.d_data = const_cast<U32 *>(col.d_dict_codes);
            codeKey.d_valid_bits = col.d_valid_bits;
            codeKey.has_nulls = col.has_nulls;
            col = codeKey;
        }
    }

    // Build hint map + validate hints
    std::vector<int> aggHintIdx(plan->num_aggs, -1);
    AfBmCfg cfg{};
    cfg.rows = U32(rows);
    cfg.numKeys = plan->num_keys;
    if (plan->d_global_filter_bitmask_or_null && rows) {
        if (!m8::resolveSpan(plan->d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, cfg.globalMask)) {
            return kUnsupported;
        }
    }

    bool keyIsVarchar = false;
    for (U32 k = 0u; k < plan->num_keys; ++k) {
        const Column &kc = cols[plan->keys[k].col_idx];
        if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
            if (plan->num_keys != 1u) return kUnsupported;
            keyIsVarchar = true;
        }
        if (!resolveKeyCol(kc, rows, cfg.keys[k], plan->num_keys == 1u)) return kUnsupported;
    }
    cfg.keyIsVarchar = keyIsVarchar ? 1u : 0u;

    U32 bmWords = 0u;
    for (U32 h = 0u; h < num_hints; ++h) {
        const auto &inH = hints[h];
        if (inH.agg_index >= plan->num_aggs || aggHintIdx[inH.agg_index] >= 0) return kUnsupported;
        const auto &aspec = plan->aggs[inH.agg_index];
        if (aspec.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT || aspec.expr_input_or_null ||
            aspec.value_col_idx >= table->num_cols) return kUnsupported;
        if (inH.max_span == 0u || inH.max_span > 256u) return kUnsupported;
        const Column &src = cols[aspec.value_col_idx];
        const Column &dst = result_inout->out_agg_cols[inH.agg_index];
        if (src.storage_kind != TENZZA_STORAGE_FLAT || !isIntOrBoolType(src.dtype)) return kUnsupported;
        if (dst.dtype != TENZZA_DTYPE_I64 && dst.dtype != TENZZA_DTYPE_U64) return kUnsupported;
        U32 nw = (U32(inH.max_span) + 31u) / 32u;
        if (bmWords + nw > 64u) return kUnsupported;
        AfBmHintDesc hd{};
        hd.minVal = inH.min_val;
        hd.maxVal = inH.max_val;
        hd.inDtype = U32(src.dtype);
        hd.isSigned = inH.is_signed ? 1u : 0u;
        hd.maxSpan = U32(inH.max_span);
        hd.wordOff32 = bmWords;
        hd.numWords32 = nw;
        bmWords += nw;
        size_t w = fixedWidth(src.dtype);
        if (rows && !m8::resolveSpan(src.d_data, rows * w, hd.data)) return kUnsupported;
        if (src.d_valid_bits && rows &&
            !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, hd.valid)) return kUnsupported;
        if (aspec.has_filter_mask && aspec.d_filter_bitmask_or_null && rows &&
            !m8::resolveSpan(aspec.d_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, hd.filter)) return kUnsupported;
        if (!m8::resolveSpan(dst.d_data, 1u, hd.outData)) return kUnsupported;
        if (dst.d_valid_bits && !m8::resolveSpan(dst.d_valid_bits, 8u, hd.outValid)) return kUnsupported;
        cfg.hints[cfg.numHints++] = hd;
        aggHintIdx[inH.agg_index] = int(h);
    }
    cfg.bmWords = bmWords;

    U32 stdWords = 0u;
    bool hasMin = false;
    std::vector<U32> stdOrigIdx;
    std::vector<bool> stdIsAvg;
    for (U32 a = 0u; a < plan->num_aggs; ++a) {
        if (aggHintIdx[a] >= 0) continue;
        if (cfg.numStdAggs >= 10u) return kUnsupported;
        AfStdAggDesc ad{};
        bool isAvg = false;
        if (!mapStdAgg(plan->aggs[a], cols.data(), table->num_cols, rows,
                       result_inout->out_agg_cols[a], ad, stdWords, hasMin, isAvg)) {
            return kUnsupported;
        }
        cfg.stdAggs[cfg.numStdAggs++] = ad;
        stdOrigIdx.push_back(a);
        stdIsAvg.push_back(isAvg);
    }
    if (stdWords & 1u) ++stdWords; // keep 8-byte aligned for 64-bit atomics!
    cfg.stdWords = stdWords;

    // Ungrouped (0 keys) fast path
    if (plan->num_keys == 0u) {
        if (result_inout->capacity_groups < 1ull) {
            result_inout->out_num_groups = 1ull;
            return kSmall;
        }
        AfBuf gStd, gBm, oorBuf, avgBufs[10];
        if (!gStd.alloc(std::max<size_t>(16u, size_t(stdWords) * 4u)) ||
            !gBm.alloc(std::max<size_t>(16u, size_t(bmWords) * 4u)) ||
            !oorBuf.alloc(4u)) return kAlloc;
        for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
            if (stdIsAvg[i]) {
                if (!avgBufs[i].alloc(16u)) return kAlloc;
                if (!m8::resolveSpan(avgBufs[i].ptr, 16u, cfg.stdAggs[i].outAvg)) return kUnsupported;
            }
        }
        cfg.htCap = 1u;
        cfg.capGroups = 1u;
        {
            m8::BatchScope batch;
            if (!m8::fillZero(gStd.ptr, std::max<size_t>(16u, size_t(stdWords) * 4u)) ||
                !m8::fillZero(gBm.ptr, std::max<size_t>(16u, size_t(bmWords) * 4u)) ||
                !m8::fillZero(oorBuf.ptr, 4u)) return kLaunch;
            if (hasMin && !m8::dispatch("agg_bm_init_minmax", 1u, {gStd.ptr}, &cfg, sizeof(cfg))) return kLaunch;
            if (rows > 0ull) {
                U32 groups = std::min<U32>(512u, std::max<U32>(1u, U32((rows + 4095ull) / 4096ull)));
                if (!m8::dispatchGroups("agg_bm_ungrouped", groups, 256u,
                                        {gStd.ptr, gBm.ptr, oorBuf.ptr}, &cfg, sizeof(cfg))) return kLaunch;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        if (*oorBuf.u32() != 0u) return kUnsupported;

        for (U32 a = 0u; a < plan->num_aggs; ++a) {
            if (result_inout->out_agg_cols[a].d_valid_bits) result_inout->out_agg_cols[a].d_valid_bits[0] = 0ull;
        }
        if (!m8::dispatch("agg_bm_finalize", 1u, {gStd.ptr, gStd.ptr, gBm.ptr, nullptr, nullptr},
                          &cfg, sizeof(cfg))) return kLaunch;
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
            if (stdIsAvg[i] && avgBufs[i].ptr) {
                void *old = m8::exchangeAverage(result_inout->out_agg_cols[stdOrigIdx[i]].d_data, avgBufs[i].release());
                if (old) tenzza_device_free(old, 0);
            }
        }
        for (U32 a = 0u; a < plan->num_aggs; ++a) {
            auto &dst = result_inout->out_agg_cols[a];
            dst.row_count = 1ull;
            dst.has_nulls = (dst.d_valid_bits && (dst.d_valid_bits[0] & 1ull) == 0ull) ? 1u : 0u;
        }
        result_inout->out_num_groups = 1ull;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
        return 0;
    }

    // Grouped (1 or 2 keys)
    const U64 effRows = estimateActiveRows(plan->d_global_filter_bitmask_or_null, rows);
    if (effRows == 0ull) {
        result_inout->out_num_groups = 0ull;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
        for (U32 k = 0u; result_inout->out_key_cols && k < plan->num_keys; ++k) {
            result_inout->out_key_cols[k].row_count = 0ull;
        }
        for (U32 a = 0u; a < plan->num_aggs; ++a) result_inout->out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    U64 initGuess = (plan->ndv_hint > 0ull) ? std::min<U64>(effRows, plan->ndv_hint) : std::min<U64>(effRows, 65536ull);
    U64 htCap = std::clamp<U64>(std::bit_ceil(initGuess * 2ull), 1024ull, 1ull << 23);
    AfBuf htRep, htTag, htStd, htBm, ovfBuf, oorBuf, cntBuf;
    if (!ovfBuf.alloc(4u) || !oorBuf.alloc(4u) || !cntBuf.alloc(4u)) return kAlloc;

    bool built = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (!htRep.alloc(size_t(htCap) * 4u) || !htTag.alloc(size_t(htCap) * 4u) ||
            !htBm.alloc(size_t(htCap) * size_t(bmWords) * 4u)) return kAlloc;
        if (stdWords && !htStd.alloc(size_t(htCap) * size_t(stdWords) * 4u)) return kAlloc;
        cfg.htCap = U32(htCap);
        {
            m8::BatchScope batch;
            if (!m8::fillZero(htRep.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htTag.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htBm.ptr, size_t(htCap) * size_t(bmWords) * 4u) ||
                !m8::fillZero(ovfBuf.ptr, 4u) || !m8::fillZero(oorBuf.ptr, 4u) ||
                !m8::fillZero(cntBuf.ptr, 4u)) return kLaunch;
            if (stdWords && !m8::fillZero(htStd.ptr, size_t(htCap) * size_t(stdWords) * 4u)) return kLaunch;
            if (hasMin && !m8::dispatch("agg_bm_init_minmax", htCap, {htStd.ptr}, &cfg, sizeof(cfg))) return kLaunch;
            if (!m8::dispatch("agg_bm_grouped_accum", rows,
                              {htRep.ptr, htTag.ptr, stdWords ? htStd.ptr : htRep.ptr,
                               htBm.ptr, ovfBuf.ptr, oorBuf.ptr},
                              &cfg, sizeof(cfg))) return kLaunch;
            U32 capArg = U32(htCap);
            if (!m8::dispatch("agg_bm_count_slots", htCap, {htRep.ptr, cntBuf.ptr}, &capArg, sizeof(capArg))) {
                return kLaunch;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        if (*oorBuf.u32() != 0u) return kUnsupported;
        if (*ovfBuf.u32() == 0u) { built = true; break; }
        if (htCap >= (1ull << 23)) return kUnsupported;
        htCap *= 2ull;
    }
    if (!built) return kUnsupported;

    const U32 gCount = *cntBuf.u32();
    result_inout->out_num_groups = gCount;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
    if (gCount > result_inout->capacity_groups) return kSmall;
    if (gCount == 0u) {
        for (U32 k = 0u; result_inout->out_key_cols && k < plan->num_keys; ++k) {
            result_inout->out_key_cols[k].row_count = 0ull;
        }
        for (U32 a = 0u; a < plan->num_aggs; ++a) result_inout->out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    cfg.capGroups = gCount;
    const size_t maskBytes = ((size_t(gCount) + 63u) / 64u) * 8u;
    AfBuf repsTmp, outIdxBuf, avgBufs[10];
    if (!outIdxBuf.alloc(4u)) return kAlloc;
    U32 *repsDst = result_inout->d_rep_row_ids_out;
    bool needGatherKey = keyIsVarchar;
    for (U32 k = 0u; k < plan->num_keys; ++k) {
        if (isCanonDictKey[k]) needGatherKey = true;
    }
    if (!repsDst && needGatherKey) {
        if (!repsTmp.alloc(size_t(gCount) * 4u)) return kAlloc;
        repsDst = repsTmp.u32();
    }
    if (result_inout->out_key_cols && !keyIsVarchar) {
        for (U32 k = 0u; k < plan->num_keys; ++k) {
            if (isCanonDictKey[k]) continue;
            auto &ok = result_inout->out_key_cols[k];
            if (!m8::resolveSpan(ok.d_data, 1u, cfg.outKeyData[k])) return kUnsupported;
            if (ok.d_valid_bits) {
                if (!m8::resolveSpan(ok.d_valid_bits, maskBytes, cfg.outKeyValid[k])) return kUnsupported;
            }
        }
    }
    for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
        if (stdIsAvg[i]) {
            if (!avgBufs[i].alloc(size_t(gCount) * 16u)) return kAlloc;
            if (!m8::resolveSpan(avgBufs[i].ptr, size_t(gCount) * 16u, cfg.stdAggs[i].outAvg)) return kUnsupported;
        }
    }

    {
        m8::BatchScope batch;
        if (!m8::fillZero(outIdxBuf.ptr, 4u)) return kLaunch;
        for (U32 k = 0u; result_inout->out_key_cols && k < plan->num_keys; ++k) {
            if (!keyIsVarchar && !isCanonDictKey[k] && result_inout->out_key_cols[k].d_valid_bits) {
                if (!m8::fillZero(result_inout->out_key_cols[k].d_valid_bits, maskBytes)) return kLaunch;
            }
        }
        for (U32 a = 0u; a < plan->num_aggs; ++a) {
            if (result_inout->out_agg_cols[a].d_valid_bits) {
                if (!m8::fillZero(result_inout->out_agg_cols[a].d_valid_bits, maskBytes)) return kLaunch;
            }
        }
        if (!m8::dispatch("agg_bm_finalize", htCap,
                          {htRep.ptr, stdWords ? htStd.ptr : htRep.ptr, htBm.ptr,
                           repsDst, outIdxBuf.ptr},
                          &cfg, sizeof(cfg))) return kLaunch;
    }

    if (repsDst) m8::markValidRowIds(repsDst, gCount, rows);
    if (result_inout->out_key_cols) {
        for (U32 k = 0u; k < plan->num_keys; ++k) {
            auto &ok = result_inout->out_key_cols[k];
            if (keyIsVarchar || isCanonDictKey[k]) {
                const Column &srcKey = isCanonDictKey[k] ? origDictKeys[k] : cols[plan->keys[k].col_idx];
                int gr = tenzza_prim_gather(&srcKey, reinterpret_cast<const int32_t *>(repsDst), gCount, 0, &ok, 0);
                if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return kSmall;
                if (gr) return kLaunch;
            } else {
                ok.row_count = gCount;
                ok.has_nulls = (cols[plan->keys[k].col_idx].d_valid_bits != nullptr) ? 1u : 0u;
            }
        }
    }
    for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
        if (stdIsAvg[i] && avgBufs[i].ptr) {
            void *old = m8::exchangeAverage(result_inout->out_agg_cols[stdOrigIdx[i]].d_data, avgBufs[i].release());
            if (old) tenzza_device_free(old, 0);
        }
    }
    for (U32 a = 0u; a < plan->num_aggs; ++a) {
        auto &dst = result_inout->out_agg_cols[a];
        dst.row_count = gCount;
        dst.has_nulls = (dst.d_valid_bits != nullptr) ? 1u : 0u;
    }
    return 0;
} catch (...) {
    return kAlloc;
}

namespace m8 {
// ============================================================================
// 2. COMPACT HIGH-CARD NUMERIC HASH AGG + FUSED GPU TOP-K
// ============================================================================
// Returns 0 on success, <0 on error, >0 to delegate to generic bounded().
int tryFastHighCardTopK(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                        TenzzaAggResultDesc &out) {
    if (int l2Rc = m8::tryL2RadixAgg(input, plan, out); l2Rc <= 0) return l2Rc;
    if (!plan.has_limit || plan.num_keys == 0u || plan.num_keys > 2u ||
        plan.num_aggs == 0u || plan.num_aggs > 8u || plan.order_by_agg_idx >= plan.num_aggs) {
        return 1;
    }
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) {
        return 1;
    }
    const U64 rows = input.row_count;
    if (rows < 65536ull || rows > UINT32_MAX) return 1;
    const U64 targetK = plan.offset_m + plan.limit_k;
    if (targetK == 0ull || targetK > 4096ull) return 1;
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (plan.keys[k].is_expr || plan.keys[k].col_idx >= input.num_cols) return 1;
        const Column &kc = input.cols[plan.keys[k].col_idx];
        if (!isFixedScalarType(kc.dtype) || kc.storage_kind != TENZZA_STORAGE_FLAT || kc.d_indexed_row_ids) return 1;
    }

    AfHcCfg cfg{};
    cfg.rows = U32(rows);
    cfg.numKeys = plan.num_keys;
    cfg.numAggs = plan.num_aggs;
    cfg.primaryAggIdx = plan.order_by_agg_idx;
    cfg.orderDesc = U32(plan.order_desc);
    const uint8_t secFlags = plan._pad[0];
    const uint8_t secKeyIdx = plan._pad[1];
    const bool hasSec = ((secFlags & 0x01u) != 0u) && (U32(secKeyIdx) < plan.num_keys);
    cfg.hasSec = hasSec ? 1u : 0u;
    cfg.targetK = U32(targetK);
    if (plan.d_global_filter_bitmask_or_null) {
        if (!m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, cfg.globalMask)) {
            return 1;
        }
    }
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (!resolveKeyCol(input.cols[plan.keys[k].col_idx], rows, cfg.keys[k], false)) return 1;
    }

    U32 accWords = 0u;
    bool hasMin = false;
    bool isAvg[8]{};
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (out.out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) return 1;
        if (!mapStdAgg(plan.aggs[a], input.cols, input.num_cols, rows,
                       out.out_agg_cols[a], cfg.aggs[a], accWords, hasMin, isAvg[a])) {
            return 1;
        }
    }
    if (accWords & 1u) ++accWords;
    cfg.accWords = accWords;

    const U64 effRows = estimateActiveRows(plan.d_global_filter_bitmask_or_null, rows);
    if (effRows == 0ull) {
        out.out_num_groups = 0ull;
        out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    U64 initEst = (plan.ndv_hint > 0ull) ? std::min<U64>(effRows, plan.ndv_hint) : effRows;
    if (effRows >= 1000000ull && initEst < effRows / 3ull && initEst >= 200000ull) {
        initEst = effRows / 3ull;
    }
    U64 htCap = (initEst <= (1ull << 21)) ? std::bit_ceil(initEst * 3ull) : std::bit_ceil(initEst * 2ull);
    htCap = std::clamp<U64>(htCap, 4096ull, 1ull << 24);

    AfBuf htRep, htTag, htAcc, ovfBuf, statsBuf, minMaxBuf, indMinMax;
    if (!ovfBuf.alloc(4u) || !statsBuf.alloc(8u) || !minMaxBuf.alloc(16u) || !indMinMax.alloc(16u)) return kAlloc;

    bool built = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (!htRep.alloc(size_t(htCap) * 4u) || !htTag.alloc(size_t(htCap) * 4u) ||
            !htAcc.alloc(size_t(htCap) * size_t(accWords) * 4u)) return kAlloc;
        cfg.htCap = U32(htCap);
        minMaxBuf.u64()[0] = UINT64_MAX;
        minMaxBuf.u64()[1] = 0ull;
        {
            m8::BatchScope batch;
            if (!m8::fillZero(htRep.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htTag.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htAcc.ptr, size_t(htCap) * size_t(accWords) * 4u) ||
                !m8::fillZero(ovfBuf.ptr, 4u) || !m8::fillZero(statsBuf.ptr, 8u)) return kLaunch;
            if (hasMin && !m8::dispatchRW("agg_hc_init_minmax", htCap, {htAcc.ptr}, (1u << 0), &cfg, sizeof(cfg))) return kLaunch;
            const size_t simdRows = ((rows + 31ull) / 32ull) * 32ull;
            if (!m8::dispatch("agg_hc_accum", simdRows, {htRep.ptr, htTag.ptr, htAcc.ptr, ovfBuf.ptr},
                              &cfg, sizeof(cfg))) return kLaunch;
            struct { U32 groups, checkCount, maxAllowed, pad; } indCfg{
                U32((htCap + 255ull) / 256ull), 0u, 0u, 0u};
            if (!m8::dispatch("prim_make_indirect_if_zero", 1u,
                              {ovfBuf.ptr, nullptr, indMinMax.ptr}, &indCfg, sizeof(indCfg))) return kLaunch;
            if (!m8::dispatchIndirect("agg_hc_topk_minmax", indMinMax.ptr, 256u,
                                      {htRep.ptr, htAcc.ptr, statsBuf.ptr, minMaxBuf.ptr},
                                      &cfg, sizeof(cfg))) return kLaunch;
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        if (*ovfBuf.u32() == 0u) { built = true; break; }
        if (htCap >= (1ull << 24)) return 1;
        htCap = std::min<U64>(htCap * 4ull, 1ull << 24);
    }
    if (!built) return 1;

    const U32 totalGroups = statsBuf.u32()[0];
    const U32 nullGroups = statsBuf.u32()[1];
    const U64 nonNullGroups = (totalGroups > nullGroups) ? U64(totalGroups - nullGroups) : 0ull;
    const U64 minOrd = minMaxBuf.u64()[0];
    const U64 maxOrd = minMaxBuf.u64()[1];

    const U64 outSize = (plan.offset_m < U64(totalGroups))
                            ? std::min<U64>(plan.limit_k, U64(totalGroups) - plan.offset_m)
                            : 0ull;
    if (outSize > out.capacity_groups) return kSmall;
    if (outSize == 0ull) {
        out.out_num_groups = 0ull;
        out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    const bool desc = (plan.order_desc & 0x01u) != 0u;
    const bool nullsFirst = (plan.order_desc & 0x02u) != 0u;
    U64 cutLo = 0ull, cutHi = UINT64_MAX;
    U32 capEqual = 0u;
    U32 maxCand = 0u;

    if (totalGroups <= 32768u) {
        // Small group count: extract all groups directly
        cutLo = 0ull; cutHi = UINT64_MAX; capEqual = 0u; maxCand = totalGroups;
    } else if (!hasSec && (minOrd == maxOrd || nonNullGroups == 0ull)) {
        // All groups tied (e.g., high-cardinality unique keys with uniform COUNT(*) = 1) & no secondary ORDER BY:
        // Any targetK occupied slots are an exact valid Top-K!
        cutLo = minOrd; cutHi = maxOrd;
        capEqual = U32(targetK);
        maxCand = U32(targetK + (nullsFirst ? nullGroups : 0u));
    } else {
        // Narrow [lo, hi] via up to 2 passes of 1024-bin exact monotonic radix histogram!
        U64 lo = minOrd, hi = maxOrd;
        U64 strictAbove = nullsFirst ? U64(nullGroups) : 0ull;
        if (strictAbove >= targetK) {
            if (hasSec) return 1; // let generic handle huge NULLS FIRST tie
            cutLo = UINT64_MAX; cutHi = 0ull; capEqual = 0u; maxCand = U32(std::min<U64>(nullGroups, 65536ull));
        } else {
            AfBuf histBuf;
            if (!histBuf.alloc(1024u * 4u)) return kAlloc;
            U64 bandCount = nonNullGroups;
            for (int iter = 0; iter < 3 && lo < hi && bandCount > 16384ull; ++iter) {
                cfg.minOrd = lo;
                cfg.maxOrd = hi;
                {
                    m8::BatchScope batch;
                    if (!m8::fillZero(histBuf.ptr, 1024u * 4u)) return kLaunch;
                    if (!m8::dispatch("agg_hc_topk_hist", htCap, {htRep.ptr, htAcc.ptr, histBuf.ptr},
                                      &cfg, sizeof(cfg))) return kLaunch;
                }
                if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
                const U32 *hp = histBuf.u32();
                const U64 span = hi - lo;
                const U32 shift = (span >= 1024ull) ? U32(64u - std::countl_zero(span) - 10u) : 0u;
                U64 acc = strictAbove;
                int foundBin = -1;
                if (desc) {
                    for (int b = 1023; b >= 0; --b) {
                        if (acc + hp[b] >= targetK) { foundBin = b; break; }
                        acc += hp[b];
                    }
                } else {
                    for (int b = 0; b < 1024; ++b) {
                        if (acc + hp[b] >= targetK) { foundBin = b; break; }
                        acc += hp[b];
                    }
                }
                if (foundBin < 0) break;
                strictAbove = acc;
                bandCount = hp[foundBin];
                U64 bLo = lo + (U64(foundBin) << shift);
                __uint128_t hiCand = __uint128_t(lo) + ((__uint128_t(U64(foundBin) + 1ull) << shift) - 1u);
                U64 bHi = (foundBin == 1023 || hiCand >= __uint128_t(hi)) ? hi : U64(hiCand);
                lo = bLo;
                hi = bHi;
                if (shift == 0u) break;
            }
            cutLo = lo;
            cutHi = hi;
            if (!hasSec && cutLo == cutHi && strictAbove < targetK) {
                capEqual = U32(targetK - strictAbove);
                maxCand = U32(targetK);
            } else if (strictAbove + bandCount <= 65536ull) {
                capEqual = 0u;
                maxCand = U32(strictAbove + bandCount);
            } else {
                // Too many ties with secondary ORDER BY -> delegate cleanly to generic bounded()
                return 1;
            }
        }
    }

    // Pass 3: Extract ONLY the `maxCand` winning slot indices from the HT!
    AfBuf candSlots, outTotalBuf, eqTakenBuf;
    maxCand = std::max<U32>(maxCand, U32(targetK));
    if (!candSlots.alloc(size_t(maxCand) * 4u) || !outTotalBuf.alloc(4u) || !eqTakenBuf.alloc(4u)) return kAlloc;
    cfg.cutLo = cutLo;
    cfg.cutHi = cutHi;
    cfg.capEqual = capEqual;
    cfg.maxCandOut = maxCand;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(outTotalBuf.ptr, 4u) || !m8::fillZero(eqTakenBuf.ptr, 4u)) return kLaunch;
        if (!m8::dispatch("agg_hc_topk_extract", htCap,
                          {htRep.ptr, htAcc.ptr, candSlots.ptr, outTotalBuf.ptr, eqTakenBuf.ptr},
                          &cfg, sizeof(cfg))) return kLaunch;
    }
    if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
    const U32 M = std::min<U32>(*outTotalBuf.u32(), maxCand);
    if (M < U32(targetK) && totalGroups >= U32(targetK)) return 1; // safety guard

    // Materialize ONLY the M (typically 10..200!) candidate groups!
    AfBuf candReps, candVals[8], candMasks[8], candAvg[8], sortedIds;
    Column candCols[8]{};
    const size_t candMaskBytes = ((size_t(M) + 63u) / 64u) * 8u;
    if (!candReps.alloc(size_t(M) * 4u) || !sortedIds.alloc(size_t(M) * 4u)) return kAlloc;
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        size_t w = fixedWidth(out.out_agg_cols[a].dtype);
        if (!candVals[a].alloc(std::max<size_t>(16u, size_t(M) * w)) ||
            !candMasks[a].alloc(candMaskBytes)) return kAlloc;
        candCols[a].dtype = out.out_agg_cols[a].dtype;
        candCols[a].storage_kind = TENZZA_STORAGE_FLAT;
        candCols[a].row_count = M;
        candCols[a].d_data = candVals[a].ptr;
        candCols[a].d_valid_bits = candMasks[a].u64();
        if (!m8::resolveSpan(candCols[a].d_data, 1u, cfg.aggs[a].outData) ||
            !m8::resolveSpan(candCols[a].d_valid_bits, candMaskBytes, cfg.aggs[a].outValid)) return 1;
        if (isAvg[a]) {
            if (!candAvg[a].alloc(size_t(M) * 16u)) return kAlloc;
            if (!m8::resolveSpan(candAvg[a].ptr, size_t(M) * 16u, cfg.aggs[a].outAvg)) return 1;
        }
    }
    cfg.maxCandOut = M;
    {
        m8::BatchScope batch;
        for (U32 a = 0u; a < plan.num_aggs; ++a) {
            if (!m8::fillZero(candMasks[a].ptr, candMaskBytes)) return kLaunch;
        }
        if (!m8::dispatch("agg_hc_materialize_slots", M,
                          {candSlots.ptr, htRep.ptr, htAcc.ptr, candReps.ptr},
                          &cfg, sizeof(cfg))) return kLaunch;
    }

    // Sort ONLY the M candidates via tenzza_sort_multi_key (for M=10..200 this takes <0.1ms!)
    Column sortCols[16]{};
    TenzzaSortKeySpec sortKeys[8]{};
    for (U32 a = 0u; a < plan.num_aggs; ++a) sortCols[a] = candCols[a];
    U32 numSortCols = plan.num_aggs;
    sortKeys[0].col_idx = plan.order_by_agg_idx;
    sortKeys[0].order_flags = ((plan.order_desc & 0x01u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                              ((plan.order_desc & 0x02u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
    U32 numSortKeys = 1u;
    AfBuf secKeyData[2], secKeyValid[2];
    if (hasSec) {
        const U32 kEnd = ((secFlags & 0x08u) != 0u) ? plan.num_keys : (U32(secKeyIdx) + 1u);
        const U32 secOrderFlags = ((secFlags & 0x02u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                                  ((secFlags & 0x04u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
        m8::markValidRowIds(candReps.ptr, M, rows);
        for (U32 k = secKeyIdx; k < kEnd; ++k) {
            const Column &src = input.cols[plan.keys[k].col_idx];
            size_t w = fixedWidth(src.dtype);
            if (!secKeyData[k].alloc(size_t(M) * w)) return kAlloc;
            Column gCol{};
            gCol.dtype = src.dtype;
            gCol.storage_kind = TENZZA_STORAGE_FLAT;
            gCol.row_count = M;
            gCol.d_data = secKeyData[k].ptr;
            if (src.d_valid_bits) {
                if (!secKeyValid[k].alloc(candMaskBytes)) return kAlloc;
                gCol.d_valid_bits = secKeyValid[k].u64();
            }
            if (tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(candReps.ptr), M, 0, &gCol, 0)) {
                return kLaunch;
            }
            sortKeys[numSortKeys].col_idx = numSortCols;
            sortKeys[numSortKeys].order_flags = secOrderFlags;
            sortCols[numSortCols++] = gCol;
            ++numSortKeys;
        }
    }
    TenzzaSortPlanDesc order{};
    order.num_keys = numSortKeys;
    order.stable_tiebreak = 1u;
    order.keys = sortKeys;
    order.has_limit = 1u;
    order.offset_m = plan.offset_m;
    order.limit_k = plan.limit_k;
    TenzzaTableDesc sortTable{numSortCols, 0u, M, sortCols};
    U64 sortedN = 0ull;
    if (tenzza_sort_multi_key(&sortTable, &order, sortedIds.u32(), &sortedN, 0)) return kLaunch;
    if (sortedN > out.capacity_groups) return kSmall;

    const auto *perm = reinterpret_cast<const int32_t *>(sortedIds.u32());
    m8::markValidRowIds(sortedIds.ptr, sortedN, M);
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (tenzza_prim_gather(&candCols[a], perm, sortedN, 0, &out.out_agg_cols[a], 0)) return kLaunch;
        if (isAvg[a] && candAvg[a].ptr && sortedN) {
            if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
            AfBuf topAvg;
            if (!topAvg.alloc(size_t(sortedN) * 16u)) return kAlloc;
            const U64 *sAvg = candAvg[a].u64();
            U64 *dAvg = topAvg.u64();
            for (U64 i = 0ull; i < sortedN; ++i) {
                dAvg[i * 2u] = sAvg[size_t(perm[i]) * 2u];
                dAvg[i * 2u + 1u] = sAvg[size_t(perm[i]) * 2u + 1u];
            }
            void *old = m8::exchangeAverage(out.out_agg_cols[a].d_data, topAvg.release());
            if (old) tenzza_device_free(old, 0);
        }
    }
    AfBuf finalReps;
    U32 *repDst = out.d_rep_row_ids_out;
    if (!repDst) {
        if (!finalReps.alloc(size_t(sortedN) * 4u)) return kAlloc;
        repDst = finalReps.u32();
    }
    Column repSrc{};
    repSrc.dtype = TENZZA_DTYPE_U32;
    repSrc.storage_kind = TENZZA_STORAGE_FLAT;
    repSrc.row_count = M;
    repSrc.d_data = candReps.ptr;
    Column repCol = repSrc;
    repCol.row_count = sortedN;
    repCol.d_data = repDst;
    if (tenzza_prim_gather(&repSrc, perm, sortedN, 0, &repCol, 0)) return kLaunch;
    m8::markValidRowIds(repDst, sortedN, rows);
    for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
        int gr = tenzza_prim_gather(&input.cols[plan.keys[k].col_idx],
                                    reinterpret_cast<const int32_t *>(repDst), sortedN, 0, &out.out_key_cols[k], 0);
        if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return kSmall;
        if (gr) return kLaunch;
    }
    out.out_num_groups = sortedN;
    out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    return 0;
}

// ============================================================================
// 2B. NON-LIMIT COMPACT TAGGED + SIMD RUN-COALESCED HIGH-CARD HASH AGG
// ============================================================================

struct AfInlineDistCfg {
    U64 data, valid, indexedIds, globalMask, outData, outValid, outAggData, outAggValid, outRepRows;
    U32 rows, dtype, aggOutDtype, baseRows, htCap, capGroups, flags, pad;
};
static_assert(sizeof(AfInlineDistCfg) == 104);

static int tryInline32Distinct(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                               TenzzaAggResultDesc &out) {
    if (m8::specializationsDisabled()) return 1;
    if (plan.has_limit || plan.num_keys != 1u || plan.num_aggs > 1u) return 1;
    const bool hasCountStar = (plan.num_aggs == 1u);
    if (hasCountStar) {
        const auto &sp = plan.aggs[0];
        if (sp.agg_op != TENZZA_AGG_OP_COUNT_STAR || sp.has_filter_mask || !out.out_agg_cols ||
            !out.out_agg_cols[0].d_data || out.out_agg_cols[0].storage_kind != TENZZA_STORAGE_FLAT ||
            (out.out_agg_cols[0].dtype != TENZZA_DTYPE_I64 && out.out_agg_cols[0].dtype != TENZZA_DTYPE_U64)) {
            return 1;
        }
    }
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) return 1;
    const U64 rows = input.row_count;
    if (rows < 65536ull || rows > UINT32_MAX) return 1;
    if (plan.keys[0].is_expr || plan.keys[0].col_idx >= input.num_cols) return 1;

    Column orig = input.cols[plan.keys[0].col_idx];
    const int dt = orig.dtype;
    const bool okDt = (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
                       dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
                       dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_BOOL);
    if (!okDt) return 1;
    if (out.out_key_cols && (out.out_key_cols[0].dtype != dt ||
        out.out_key_cols[0].storage_kind != TENZZA_STORAGE_FLAT || !out.out_key_cols[0].d_data)) return 1;
    if (orig.storage_kind != TENZZA_STORAGE_FLAT && orig.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) return 1;

    const int32_t *savedIdx = orig.d_indexed_row_ids;
    std::shared_ptr<const void> pin;
    Column kc = orig;
    if (kc.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        pin = m8::pinFixed(kc);
        if (!pin) return 1;
    }
    U64 baseRows = kc.row_count;
    if (savedIdx && kc.store_table_rows > baseRows) baseRows = kc.store_table_rows;
    if (baseRows > UINT32_MAX) return 1;

    constexpr U32 kCap = 65536u;
    AfInlineDistCfg cfg{};
    cfg.rows = U32(rows);
    cfg.dtype = U32(dt);
    cfg.aggOutDtype = hasCountStar ? U32(out.out_agg_cols[0].dtype) : 0u;
    cfg.baseRows = U32(baseRows);
    cfg.htCap = kCap;
    cfg.capGroups = U32(std::min<U64>(out.capacity_groups, UINT32_MAX));
    cfg.flags = (hasCountStar ? 1u : 0u) | (out.d_rep_row_ids_out ? 2u : 0u);
    const size_t w = fixedWidth(dt);
    if (baseRows && !m8::resolveSpan(kc.d_data, baseRows * w, cfg.data)) return 1;
    if (kc.d_valid_bits && baseRows &&
        !m8::resolveSpan(kc.d_valid_bits, ((baseRows + 63ull) / 64ull) * 8ull, cfg.valid)) return 1;
    if (savedIdx && rows && !m8::resolveSpan(savedIdx, rows * 4ull, cfg.indexedIds)) return 1;
    if (plan.d_global_filter_bitmask_or_null &&
        !m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, cfg.globalMask)) {
        return 1;
    }
    const size_t outMaskBytes = ((size_t(cfg.capGroups) + 63u) / 64u) * 8u;
    if (out.out_key_cols) {
        if (!m8::resolveSpan(out.out_key_cols[0].d_data, std::max<size_t>(16u, size_t(cfg.capGroups) * w), cfg.outData)) {
            return 1;
        }
        if (out.out_key_cols[0].d_valid_bits &&
            !m8::resolveSpan(out.out_key_cols[0].d_valid_bits, std::max<size_t>(8u, outMaskBytes), cfg.outValid)) {
            return 1;
        }
    }
    if (hasCountStar) {
        if (!m8::resolveSpan(out.out_agg_cols[0].d_data, std::max<size_t>(16u, size_t(cfg.capGroups) * 8u), cfg.outAggData)) {
            return 1;
        }
        if (out.out_agg_cols[0].d_valid_bits &&
            !m8::resolveSpan(out.out_agg_cols[0].d_valid_bits, std::max<size_t>(8u, outMaskBytes), cfg.outAggValid)) {
            return 1;
        }
    }
    if (out.d_rep_row_ids_out && cfg.capGroups &&
        !m8::resolveSpan(out.d_rep_row_ids_out, size_t(cfg.capGroups) * 4u, cfg.outRepRows)) {
        return 1;
    }

    AfBuf htKey, htRep, htCnt, status, outCnt;
    if (!htKey.alloc(size_t(kCap) * 4u) || !htRep.alloc(size_t(kCap) * 4u) ||
        !htCnt.alloc(size_t(kCap) * 4u) || !status.alloc(32u) || !outCnt.alloc(4u)) return kAlloc;
    const size_t simdRows = ((size_t(rows) + 31u) / 32u) * 32u;
    {
        m8::BatchScope batch;
        U32 capArg = kCap;
        if (!m8::fillZero(status.ptr, 32u) || !m8::fillZero(outCnt.ptr, 4u)) return kLaunch;
        if (out.out_key_cols && out.out_key_cols[0].d_valid_bits && cfg.capGroups &&
            !m8::fillZero(out.out_key_cols[0].d_valid_bits, outMaskBytes)) return kLaunch;
        if (hasCountStar && out.out_agg_cols[0].d_valid_bits && cfg.capGroups &&
            !m8::fillZero(out.out_agg_cols[0].d_valid_bits, outMaskBytes)) return kLaunch;
        if (!m8::dispatchRW("agg_dist_inline32_init", kCap, {htKey.ptr, htCnt.ptr}, (1u << 0) | (1u << 1), &capArg, sizeof(capArg)) ||
            !m8::dispatch("agg_dist_inline32_insert", simdRows, {htKey.ptr, htRep.ptr, htCnt.ptr, status.ptr},
                          &cfg, sizeof(cfg)) ||
            !m8::dispatch("agg_dist_inline32_compact", kCap + 2u,
                          {htKey.ptr, htRep.ptr, htCnt.ptr, status.ptr, outCnt.ptr},
                          &cfg, sizeof(cfg))) {
            return kLaunch;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
    if (status.u32()[2] != 0u) return 1; // overflow or >32-bit value -> seamless agg_l2 fallback!

    const U32 gCount = *outCnt.u32();
    if (gCount > out.capacity_groups) return kSmall;
    out.out_num_groups = gCount;
    out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    if (out.out_key_cols) {
        out.out_key_cols[0].row_count = gCount;
        out.out_key_cols[0].has_nulls = (status.u32()[1] != 0u) ? 1u : 0u;
    }
    if (hasCountStar) {
        out.out_agg_cols[0].row_count = gCount;
        out.out_agg_cols[0].has_nulls = 0u;
    }
    return 0;
}

int tryFastHighCardCompact(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                           TenzzaAggResultDesc &out) {
    if (int dRc = tryInline32Distinct(input, plan, out); dRc <= 0) return dRc;
    if (int l2Rc = m8::tryL2RadixAgg(input, plan, out); l2Rc <= 0) return l2Rc;
    if (plan.has_limit || plan.num_keys == 0u || plan.num_keys > 2u ||
        plan.num_aggs == 0u || plan.num_aggs > 8u) return 1;
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) return 1;
    const U64 rows = input.row_count;
    if (rows < 32768ull || rows > UINT32_MAX) return 1;
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (plan.keys[k].is_expr || plan.keys[k].col_idx >= input.num_cols) return 1;
        const Column &kc = input.cols[plan.keys[k].col_idx];
        if (!isFixedScalarType(kc.dtype) || kc.storage_kind != TENZZA_STORAGE_FLAT || kc.d_indexed_row_ids) return 1;
    }

    AfHcCfg cfg{};
    cfg.rows = U32(rows);
    cfg.numKeys = plan.num_keys;
    cfg.numAggs = plan.num_aggs;
    if (plan.d_global_filter_bitmask_or_null) {
        if (!m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, cfg.globalMask)) {
            return 1;
        }
    }
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (!resolveKeyCol(input.cols[plan.keys[k].col_idx], rows, cfg.keys[k], false)) return 1;
    }

    U32 accWords = 0u;
    bool hasMin = false;
    bool isAvg[8]{};
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (out.out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) return 1;
        if (!mapStdAgg(plan.aggs[a], input.cols, input.num_cols, rows,
                       out.out_agg_cols[a], cfg.aggs[a], accWords, hasMin, isAvg[a])) return 1;
    }
    if (accWords & 1u) ++accWords;
    cfg.accWords = accWords;

    const U64 effRows = estimateActiveRows(plan.d_global_filter_bitmask_or_null, rows);
    if (effRows == 0ull) {
        out.out_num_groups = 0ull;
        out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    // Size HT to actual estimated NDV (NOT out.capacity_groups which can be 10M for 9 groups -> 192-512 MB waste!)
    U64 baseEst = (plan.ndv_hint > 0ull)
                      ? std::min<U64>(plan.ndv_hint * 3ull, effRows)
                      : std::min<U64>(effRows, 65536ull);
    U64 htCap = (baseEst <= (1ull << 22)) ? std::bit_ceil(std::max<U64>(2048ull, baseEst * 2ull)) : std::bit_ceil(baseEst);
    htCap = std::clamp<U64>(htCap, 4096ull, 1ull << 24);

    AfBuf htRep, htTag, htAcc, ovfBuf, cntBuf, outIdxBuf;
    if (!ovfBuf.alloc(4u) || !cntBuf.alloc(4u) || !outIdxBuf.alloc(4u)) return kAlloc;

    const size_t simdRows = ((rows + 31ull) / 32ull) * 32ull;
    bool built = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (!htRep.alloc(size_t(htCap) * 4u) || !htTag.alloc(size_t(htCap) * 4u) ||
            !htAcc.alloc(size_t(htCap) * size_t(accWords) * 4u)) return kAlloc;
        cfg.htCap = U32(htCap);
        {
            m8::BatchScope batch;
            if (!m8::fillZero(htRep.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htTag.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htAcc.ptr, size_t(htCap) * size_t(accWords) * 4u) ||
                !m8::fillZero(ovfBuf.ptr, 4u) || !m8::fillZero(cntBuf.ptr, 4u)) return kLaunch;
            if (hasMin && !m8::dispatchRW("agg_hc_init_minmax", htCap, {htAcc.ptr}, (1u << 0), &cfg, sizeof(cfg))) return kLaunch;
            if (!m8::dispatch("agg_hc_accum", simdRows, {htRep.ptr, htTag.ptr, htAcc.ptr, ovfBuf.ptr},
                              &cfg, sizeof(cfg))) return kLaunch;
            U32 capArg = U32(htCap);
            if (!m8::dispatch("agg_bm_count_slots", htCap, {htRep.ptr, cntBuf.ptr}, &capArg, sizeof(capArg))) return kLaunch;
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        if (*ovfBuf.u32() == 0u) { built = true; break; }
        if (htCap >= (1ull << 24)) return 1;
        htCap = std::min<U64>(htCap * 4ull, 1ull << 24);
    }
    if (!built) return 1;

    const U32 gCount = *cntBuf.u32();
    out.out_num_groups = gCount;
    out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    if (gCount > out.capacity_groups) return kSmall;
    if (gCount == 0u) {
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    cfg.maxCandOut = gCount;
    const size_t maskBytes = ((size_t(gCount) + 63u) / 64u) * 8u;
    AfBuf keyDataAddrs, keyValidAddrs, avgBufs[8];
    if (!keyDataAddrs.alloc(16u) || !keyValidAddrs.alloc(16u)) return kAlloc;
    keyDataAddrs.u64()[0] = keyDataAddrs.u64()[1] = 0ull;
    keyValidAddrs.u64()[0] = keyValidAddrs.u64()[1] = 0ull;
    if (out.out_key_cols) {
        for (U32 k = 0u; k < plan.num_keys; ++k) {
            auto &ok = out.out_key_cols[k];
            if (!m8::resolveSpan(ok.d_data, 1u, keyDataAddrs.u64()[k])) return 1;
            if (ok.d_valid_bits && !m8::resolveSpan(ok.d_valid_bits, maskBytes, keyValidAddrs.u64()[k])) return 1;
        }
    }
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        U64 tmpAddr = 0ull;
        auto &oa = out.out_agg_cols[a];
        if (oa.d_data) m8::resolveSpan(oa.d_data, 1u, tmpAddr);
        if (oa.d_valid_bits) m8::resolveSpan(oa.d_valid_bits, 1u, tmpAddr);
        if (isAvg[a]) {
            if (!avgBufs[a].alloc(size_t(gCount) * 16u)) return kAlloc;
            if (!m8::resolveSpan(avgBufs[a].ptr, size_t(gCount) * 16u, cfg.aggs[a].outAvg)) return 1;
        }
    }
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        U64 tmpAddr = 0ull;
        const auto &kc = input.cols[plan.keys[k].col_idx];
        if (kc.d_data) m8::resolveSpan(kc.d_data, 1u, tmpAddr);
        if (kc.d_valid_bits) m8::resolveSpan(kc.d_valid_bits, 1u, tmpAddr);
        if (kc.d_dict_codes) m8::resolveSpan(kc.d_dict_codes, 1u, tmpAddr);
        if (kc.d_indexed_row_ids) m8::resolveSpan(kc.d_indexed_row_ids, 1u, tmpAddr);
    }
    {
        m8::BatchScope batch;
        if (!m8::fillZero(outIdxBuf.ptr, 4u)) return kLaunch;
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
            if (out.out_key_cols[k].d_valid_bits && !m8::fillZero(out.out_key_cols[k].d_valid_bits, maskBytes)) return kLaunch;
        }
        for (U32 a = 0u; a < plan.num_aggs; ++a) {
            if (out.out_agg_cols[a].d_valid_bits && !m8::fillZero(out.out_agg_cols[a].d_valid_bits, maskBytes)) return kLaunch;
        }
        if (!m8::dispatch("agg_hc_compact_all", htCap,
                          {htRep.ptr, htAcc.ptr, out.d_rep_row_ids_out, outIdxBuf.ptr,
                           keyDataAddrs.ptr, keyValidAddrs.ptr},
                          &cfg, sizeof(cfg))) return kLaunch;
    }
    if (out.d_rep_row_ids_out) m8::markValidRowIds(out.d_rep_row_ids_out, gCount, rows);
    for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
        out.out_key_cols[k].row_count = gCount;
        out.out_key_cols[k].has_nulls = (input.cols[plan.keys[k].col_idx].d_valid_bits != nullptr) ? 1u : 0u;
    }
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        auto &dst = out.out_agg_cols[a];
        if (isAvg[a] && avgBufs[a].ptr) {
            void *old = m8::exchangeAverage(dst.d_data, avgBufs[a].release());
            if (old) tenzza_device_free(old, 0);
        }
        dst.row_count = gCount;
        dst.has_nulls = (dst.d_valid_bits != nullptr) ? 1u : 0u;
    }
    return 0;
}

// ============================================================================
// 3. FAST HASH-GROUPED AGG WITH COUNT(DISTINCT) (replaces Groups::build sort!)
// ============================================================================
// Eliminates multi-pass 10M-row radix sort in Groups::build for 1-key & 2-key
// numeric grouped aggs containing COUNT(DISTINCT) across low-to-high cardinality inputs.
int tryFastHashGroupDistinct(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                             TenzzaAggResultDesc &out) {
    if (int bmRc = m8::tryAutoSmallSpanBitmaskDistinct(input, plan, out); bmRc <= 0) return bmRc;
    if (plan.has_limit || plan.num_keys == 0u || plan.num_keys > 3u ||
        plan.num_aggs == 0u || plan.num_aggs > 8u) {
        return 1;
    }
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) {
        return 1;
    }
    const U64 rows = input.row_count;
    if (rows < 16384ull || rows > UINT32_MAX) return 1;
    bool hasDistinct = false;
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (plan.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) hasDistinct = true;
        if (out.out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) return 1;
    }
    if (!hasDistinct) return 1;

    bool anyVarcharKey = false;
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (plan.keys[k].is_expr || plan.keys[k].col_idx >= input.num_cols) return 1;
        const Column &kc = input.cols[plan.keys[k].col_idx];
        if (kc.storage_kind != TENZZA_STORAGE_FLAT || kc.d_indexed_row_ids) return 1;
        if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
            anyVarcharKey = true;
        } else if (!isFixedScalarType(kc.dtype)) {
            return 1;
        }
    }

    AfHgCfg cfg{};
    cfg.rows = U32(rows);
    cfg.numKeys = plan.num_keys;
    if (plan.d_global_filter_bitmask_or_null) {
        if (!m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, cfg.globalMask)) {
            return 1;
        }
    }
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (!resolveKeyCol(input.cols[plan.keys[k].col_idx], rows, cfg.keys[k], true)) return 1;
    }

    U32 stdWords = 0u;
    bool hasMin = false;
    std::vector<U32> stdOrigIdx, distOrigIdx;
    std::vector<bool> stdIsAvg;
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (plan.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            if (plan.aggs[a].expr_input_or_null || plan.aggs[a].value_col_idx >= input.num_cols) return 1;
            const Column &src = input.cols[plan.aggs[a].value_col_idx];
            if (src.d_indexed_row_ids) return 1;
            if (src.storage_kind != TENZZA_STORAGE_FLAT &&
                !(src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes)) return 1;
            distOrigIdx.push_back(a);
            continue;
        }
        AfStdAggDesc ad{};
        bool isAvg = false;
        if (!mapStdAgg(plan.aggs[a], input.cols, input.num_cols, rows,
                       out.out_agg_cols[a], ad, stdWords, hasMin, isAvg)) return 1;
        cfg.stdAggs[cfg.numStdAggs++] = ad;
        stdOrigIdx.push_back(a);
        stdIsAvg.push_back(isAvg);
    }
    if (stdWords & 1u) ++stdWords;
    cfg.stdWords = stdWords;

    const U64 effRows = estimateActiveRows(plan.d_global_filter_bitmask_or_null, rows);
    if (effRows == 0ull) {
        out.out_num_groups = 0ull;
        out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    // Size HT to actual estimated NDV (NOT out.capacity_groups which can be 10M for 9 groups -> 192-512 MB waste!)
    U64 baseEst = (plan.ndv_hint > 0ull)
                      ? std::min<U64>(plan.ndv_hint * 3ull, effRows)
                      : std::min<U64>(effRows, 65536ull);
    U64 htCap = (baseEst <= (1ull << 22)) ? std::bit_ceil(std::max<U64>(2048ull, baseEst * 2ull)) : std::bit_ceil(baseEst);
    htCap = std::clamp<U64>(htCap, 4096ull, 1ull << 24);
    AfBuf htRep, htTag, htGid, rowSlot, ovfBuf, totalBuf, indBuf, gStd, rowGroupBuf, tmpReps, avgBufs[8];
    if (!rowSlot.alloc(size_t(rows) * 4u) || !ovfBuf.alloc(4u) || !totalBuf.alloc(4u) ||
        !indBuf.alloc(16u) || !rowGroupBuf.alloc(size_t(rows) * 4u)) return kAlloc;
    cfg.capGroups = U32(std::min<U64>(out.capacity_groups, UINT32_MAX));
    const size_t capMaskBytes = ((size_t(cfg.capGroups) + 63u) / 64u) * 8u;
    U32 *repOutPtr = out.d_rep_row_ids_out;
    if (anyVarcharKey && out.out_key_cols && !repOutPtr) {
        if (!tmpReps.alloc(std::max<size_t>(16u, size_t(cfg.capGroups) * 4u))) return kAlloc;
        repOutPtr = tmpReps.u32();
    }
    if (out.out_key_cols) {
        for (U32 k = 0u; k < plan.num_keys; ++k) {
            if (cfg.keys[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
            auto &ok = out.out_key_cols[k];
            if (!m8::resolveSpan(ok.d_data, 1u, cfg.outKeyData[k])) return 1;
            if (ok.d_valid_bits && !m8::resolveSpan(ok.d_valid_bits, capMaskBytes, cfg.outKeyValid[k])) return 1;
        }
    }

    bool built = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (!htRep.alloc(size_t(htCap) * 4u) || !htTag.alloc(size_t(htCap) * 4u) ||
            !htGid.alloc(size_t(htCap) * 4u)) return kAlloc;
        cfg.htCap = U32(htCap);
        const size_t zeroMaskBytes = ((std::min<size_t>(size_t(cfg.capGroups), size_t(htCap)) + 63u) / 64u) * 8u;
        {
            m8::BatchScope batch;
            if (!m8::fillZero(htRep.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htTag.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(ovfBuf.ptr, 4u) ||
                !m8::fillZero(totalBuf.ptr, 4u)) return kLaunch;
            for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
                if (cfg.keys[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
                if (out.out_key_cols[k].d_valid_bits && zeroMaskBytes &&
                    !m8::fillZero(out.out_key_cols[k].d_valid_bits, zeroMaskBytes)) {
                    return kLaunch;
                }
            }
            if (!m8::dispatch("agg_hg_insert", rows, {htRep.ptr, htTag.ptr, rowSlot.ptr, ovfBuf.ptr},
                              &cfg, sizeof(cfg))) return kLaunch;
            struct { U32 groups, checkCount, maxAllowed, pad; } indCfg{
                U32((htCap + 255ull) / 256ull), 0u, 0u, 0u};
            if (!m8::dispatch("prim_make_indirect_if_zero", 1u,
                              {ovfBuf.ptr, nullptr, indBuf.ptr},
                              &indCfg, sizeof(indCfg))) return kLaunch;
            if (!m8::dispatchIndirect("agg_hg_assign_gid", indBuf.ptr, 256u,
                                      {htRep.ptr, htGid.ptr, repOutPtr, totalBuf.ptr},
                                      &cfg, sizeof(cfg))) return kLaunch;
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        if (*ovfBuf.u32() == 0u) { built = true; break; }
        if (htCap >= (1ull << 24)) return 1;
        htCap = std::min<U64>(htCap * 4ull, 1ull << 24);
    }
    if (!built) return 1;
    const U32 gCount = *totalBuf.u32();
    out.out_num_groups = gCount;
    out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    if (gCount > out.capacity_groups) return kSmall;
    if (repOutPtr && gCount > 0u) m8::markValidRowIds(repOutPtr, gCount, rows);
    if (gCount == 0u) {
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
        return 0;
    }
    if (anyVarcharKey && out.out_key_cols) {
        for (U32 k = 0u; k < plan.num_keys; ++k) {
            if (cfg.keys[k].dtype != TENZZA_DTYPE_VARCHAR) continue;
            int gr = tenzza_prim_gather(&input.cols[plan.keys[k].col_idx],
                                        reinterpret_cast<const int32_t *>(repOutPtr), gCount, 0,
                                        &out.out_key_cols[k], 0);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return kSmall;
            if (gr) return kLaunch;
        }
    }

    cfg.capGroups = gCount;
    const size_t gMaskBytes = ((size_t(gCount) + 63u) / 64u) * 8u;
    if (stdWords) {
        if (!gStd.alloc(size_t(gCount) * size_t(stdWords) * 4u)) return kAlloc;
        for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
            if (stdIsAvg[i]) {
                if (!avgBufs[i].alloc(size_t(gCount) * 16u)) return kAlloc;
                if (!m8::resolveSpan(avgBufs[i].ptr, size_t(gCount) * 16u, cfg.stdAggs[i].outAvg)) return 1;
            }
        }
    }

    {
        m8::BatchScope batch;
        if (stdWords) {
            if (!m8::fillZero(gStd.ptr, size_t(gCount) * size_t(stdWords) * 4u)) return kLaunch;
            if (hasMin && !m8::dispatch("agg_hg_init_std_minmax", gCount, {gStd.ptr}, &cfg, sizeof(cfg))) return kLaunch;
        }
        if (!m8::dispatch("agg_hg_map_and_accum", rows,
                          {rowSlot.ptr, htGid.ptr, rowGroupBuf.ptr, stdWords ? gStd.ptr : htGid.ptr},
                          &cfg, sizeof(cfg))) return kLaunch;
        if (stdWords) {
            for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
                auto &dst = out.out_agg_cols[stdOrigIdx[i]];
                if (dst.d_valid_bits && !m8::fillZero(dst.d_valid_bits, gMaskBytes)) return kLaunch;
            }
            if (!m8::dispatch("agg_hg_finalize_std", gCount, {gStd.ptr}, &cfg, sizeof(cfg))) return kLaunch;
        }
    }

    // Now evaluate each COUNT(DISTINCT) via batched L2-partitioned + SIMD-dedup (fallback to agg_distinct_ht)
    std::vector<uint8_t> distHandled(distOrigIdx.size(), 0u);
    if (distOrigIdx.size() > 1u) {
        int bRc = m8::tryL2PartitionedCountDistinctBatch(
            input, plan, distOrigIdx, U32(rows), gCount, rowGroupBuf.u32(), out, distHandled);
        if (bRc < 0) return bRc;
    }
    struct DistinctHtArgs { U32 rows, groups, htSlots, flags, dtype, isVarchar, isDict, pad; };
    for (size_t di = 0u; di < distOrigIdx.size(); ++di) {
        if (distHandled[di]) continue;
        U32 a = distOrigIdx[di];
        const auto &spec = plan.aggs[a];
        const Column &src = input.cols[spec.value_col_idx];
        Column &dst = out.out_agg_cols[a];
        int l2dRc = m8::tryL2PartitionedCountDistinct(
            src, U32(rows), gCount,
            spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
            plan.d_global_filter_bitmask_or_null,
            rowGroupBuf.u32(), dst);
        if (l2dRc < 0) return l2dRc;
        if (l2dRc == 0) continue;
        const bool isText = (src.dtype == TENZZA_DTYPE_VARCHAR);
        const bool isDict = isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes != nullptr;
        const bool isCanonDict = isDict && src.dict_is_canonical;
        U32 flags = (src.d_valid_bits ? 1u : 0u) | (spec.has_filter_mask ? 2u : 0u) |
                    (plan.d_global_filter_bitmask_or_null ? 4u : 0u) | 8u;
        AfBuf gCounts, ovf;
        if (!gCounts.alloc(size_t(gCount) * 4u) || !ovf.alloc(4u)) return kAlloc;
        U64 cap64 = std::bit_ceil(std::clamp<U64>(effRows * 2ull, 4096ull, 1ull << 24));
        if (effRows > (1ull << 22)) cap64 = std::min<U64>(cap64, 1ull << 23);
        bool ok = false;
        for (int attempt = 0; attempt < 3; ++attempt) {
            AfBuf dht;
            if (!dht.alloc(size_t(cap64) * 4u)) return kAlloc;
            DistinctHtArgs dargs{U32(rows), gCount, U32(cap64), flags, U32(src.dtype),
                                 isText ? 1u : 0u, isCanonDict ? 1u : 0u, 0u};
            {
                m8::BatchScope batch;
                if (!m8::fillZero(dht.ptr, size_t(cap64) * 4u) ||
                    !m8::fillZero(gCounts.ptr, size_t(gCount) * 4u) ||
                    !m8::fillZero(ovf.ptr, 4u)) return kLaunch;
                if (!m8::dispatch("agg_distinct_ht", rows,
                                  {src.d_data ? src.d_data : src.d_offs, src.d_offs, src.d_lens,
                                   isDict ? src.d_dict_codes : nullptr, src.d_valid_bits,
                                   spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                                   plan.d_global_filter_bitmask_or_null, rowGroupBuf.ptr,
                                   dht.ptr, gCounts.ptr, ovf.ptr},
                                  &dargs, sizeof(dargs))) return kLaunch;
            }
            if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
            if (*ovf.u32() == 0u) { ok = true; break; }
            if (cap64 >= (1ull << 25)) break;
            cap64 *= 2ull;
        }
        if (!ok) return 1;
        auto *out64 = static_cast<U64 *>(dst.d_data);
        const U32 *gc = gCounts.u32();
        for (U32 g = 0u; g < gCount; ++g) out64[g] = gc[g];
        if (dst.d_valid_bits) {
            std::memset(dst.d_valid_bits, 0xFF, gMaskBytes);
            if (gCount & 63u) dst.d_valid_bits[(gCount >> 6u)] = (1ull << (gCount & 63u)) - 1ull;
        }
        dst.row_count = gCount;
        dst.has_nulls = 0u;
    }

    for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
        auto &dst = out.out_agg_cols[stdOrigIdx[i]];
        if (stdIsAvg[i] && avgBufs[i].ptr) {
            void *old = m8::exchangeAverage(dst.d_data, avgBufs[i].release());
            if (old) tenzza_device_free(old, 0);
        }
        dst.row_count = gCount;
        dst.has_nulls = (dst.d_valid_bits != nullptr) ? 1u : 0u;
    }
    if (out.out_key_cols) {
        for (U32 k = 0u; k < plan.num_keys; ++k) {
            if (cfg.keys[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
            out.out_key_cols[k].row_count = gCount;
            out.out_key_cols[k].has_nulls = (input.cols[plan.keys[k].col_idx].d_valid_bits != nullptr) ? 1u : 0u;
        }
    }
    return 0;
}
} // namespace m8
