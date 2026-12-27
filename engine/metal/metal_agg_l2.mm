// L2-cache-friendly 2-stage persistent-workgroup radix-partitioned hash aggregation
// + Auto Small-Span Bitmask COUNT(DISTINCT) for Apple Silicon Metal 4
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_sort_api.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace m8 {
int tryUmaSmallAggWithLimit(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                            TenzzaAggResultDesc &out, uint32_t maxGroupedRows);
} // namespace m8

namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
using U64 = uint64_t;

constexpr int kAlloc = TENZZA_AGG_ERR_DEVICE_ALLOC;
constexpr int kLaunch = TENZZA_AGG_ERR_KERNEL_LAUNCH;
constexpr int kSmall = TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

struct L2Buf {
    void *ptr = nullptr;
    L2Buf() = default;
    L2Buf(const L2Buf &) = delete;
    L2Buf &operator=(const L2Buf &) = delete;
    ~L2Buf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    void *release() { return std::exchange(ptr, nullptr); }
    U32 *u32() const { return static_cast<U32 *>(ptr); }
    U64 *u64() const { return static_cast<U64 *>(ptr); }
};

struct L2StdAggDesc {
    U64 data, valid, filter, outData, outValid, outAvg;
    U32 op, inDtype, outDtype, accOff, narrowSum, pad;
};
struct L2BmHintDesc {
    int64_t minVal, maxVal;
    U64 data, valid, filter, outData, outValid;
    U32 inDtype, isSigned, maxSpan, wordOff32, numWords32, pad;
};
struct L2KeyDesc {
    U64 data, valid, offs, lens, dictCodes, indexedIds;
    U32 dtype, byteCount, encKind, width;
};
struct L2AggCfg {
    U32 rows, numParts, logParts, numHistBlocks, htCap, numWorkers;
    U32 numKeys, numStdAggs, numHints, stdWords, bmWords, totalAccWords;
    U32 capGroups, topK, primaryAggIdx, orderDesc, hasSec, secKeyIdx, secOrderDesc, hasMin;
    U32 flags, flatStrKeyIdx;
    U64 globalMask;
    L2KeyDesc keys[3];
    U64 outKeyData[3], outKeyValid[3];
    L2StdAggDesc stdAggs[8];
    L2BmHintDesc hints[4];
};
struct L2MinMaxCfg {
    U32 rows, dtype;
    U64 data, valid, filter, globalMask;
};

static_assert(sizeof(L2StdAggDesc) == 72);
static_assert(sizeof(L2BmHintDesc) == 80);
static_assert(sizeof(L2KeyDesc) == 64);

inline bool isFixedScalar(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL;
}
inline bool isIntOrBool(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}
inline bool isNarrowInt(int dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_BOOL;
}
inline size_t elemWidth(int dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        case TENZZA_DTYPE_I128: return 16u;
        default: return 0u;
    }
}

bool resolveL2Key(const Column &orig, U64 rows, L2KeyDesc &kd,
                  std::vector<std::shared_ptr<const void>> &pins) {
    kd = {};
    Column src = orig;
    const int32_t *savedIdx = src.d_indexed_row_ids;
    if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        auto p = m8::pinFixed(src);
        if (!p) return false;
        pins.push_back(std::move(p));
        src.d_indexed_row_ids = savedIdx;
    } else if (src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
               src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        auto vp = m8::pinVarchar(src);
        if (!vp) return false;
        m8::fillVarcharView(*vp, src);
        pins.push_back(std::move(vp));
        src.d_indexed_row_ids = savedIdx;
    }
    const U64 baseRows = (savedIdx != nullptr && src.store_table_rows > src.row_count)
                             ? src.store_table_rows : src.row_count;
    if (baseRows > UINT32_MAX || rows > UINT32_MAX) return false;
    kd.dtype = U32(src.dtype);
    if (savedIdx && rows) {
        if (!m8::resolveSpan(savedIdx, size_t(rows) * 4u, kd.indexedIds)) return false;
    }
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        const bool isCanonDict = (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                                  src.dict_is_canonical && src.d_dict_codes != nullptr);
        if (isCanonDict) {
            kd.encKind = 2u;
            kd.width = 4u;
            if (baseRows && !m8::resolveSpan(src.d_dict_codes, size_t(baseRows) * 4u, kd.dictCodes)) return false;
        } else if (src.storage_kind == TENZZA_STORAGE_FLAT && src.d_offs && src.byte_count <= UINT32_MAX) {
            kd.encKind = 1u;
            kd.byteCount = U32(src.byte_count);
            if (src.byte_count && !m8::resolveSpan(src.d_data, size_t(src.byte_count), kd.data)) return false;
            if (baseRows && !m8::resolveSpan(src.d_offs, size_t(baseRows + (src.d_lens ? 0ull : 1ull)) * 4u, kd.offs)) return false;
            if (src.d_lens && baseRows && !m8::resolveSpan(src.d_lens, size_t(baseRows) * 4u, kd.lens)) return false;
        } else {
            return false;
        }
    } else if (isFixedScalar(src.dtype) && src.storage_kind == TENZZA_STORAGE_FLAT) {
        kd.encKind = 0u;
        size_t w = elemWidth(src.dtype);
        kd.width = U32(w);
        if (baseRows && !m8::resolveSpan(src.d_data, size_t(baseRows) * w, kd.data)) return false;
    } else {
        return false;
    }
    if (src.d_valid_bits && baseRows &&
        !m8::resolveSpan(src.d_valid_bits, ((size_t(baseRows) + 63u) / 64u) * 8u, kd.valid)) return false;
    return true;
}

static bool isBitmaskAllValid(const uint64_t *vb, U64 rows) {
    if (!vb || rows == 0ull) return true;
    if (m8::isPtrPending(vb) && !m8::flush()) return false;
    const size_t fullW = size_t(rows >> 6u);
    for (size_t w = 0u; w < fullW; ++w) {
        if (vb[w] != ~0ull) return false;
    }
    if (rows & 63ull) {
        const U64 tail = (1ull << (rows & 63ull)) - 1ull;
        if ((vb[fullW] & tail) != tail) return false;
    }
    return true;
}

bool mapL2StdAgg(const TenzzaAggSpec &spec, const Column *cols, U32 numCols, U64 rows,
                 const Column &dst, L2StdAggDesc &ad, U32 &accWords, bool &hasMin, bool &isAvg) {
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
        if (!isIntOrBool(src.dtype) || src.dtype == TENZZA_DTYPE_U64) return false;
        const bool avg = (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128);
        if (avg && dst.dtype != TENZZA_DTYPE_F64 && dst.dtype != TENZZA_DTYPE_F32) return false;
        if (!avg && dst.dtype != TENZZA_DTYPE_I128 && dst.dtype != TENZZA_DTYPE_I64) return false;
        const bool narrow = isNarrowInt(src.dtype) && rows < (1ull << 31);
        ad.op = avg ? 3u : 2u;
        ad.inDtype = U32(src.dtype);
        ad.outDtype = U32(dst.dtype);
        ad.narrowSum = narrow ? 1u : 0u;
        ad.accOff = accWords;
        accWords += narrow ? 3u : 4u;
        isAvg = avg;
        size_t w = elemWidth(src.dtype);
        if (rows && !m8::resolveSpan(src.d_data, rows * w, ad.data)) return false;
        if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, ad.valid)) {
            return false;
        }
    } else if (spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) {
        if (spec.value_col_idx >= numCols) return false;
        const Column &src = cols[spec.value_col_idx];
        if (src.storage_kind != TENZZA_STORAGE_FLAT || src.d_indexed_row_ids) return false;
        if (!isFixedScalar(src.dtype) || dst.dtype != src.dtype ||
            src.dtype == TENZZA_DTYPE_F32 || src.dtype == TENZZA_DTYPE_F64) return false;
        if (accWords & 1u) ++accWords;
        ad.op = (spec.agg_op == TENZZA_AGG_OP_MIN) ? 4u : 5u;
        ad.inDtype = U32(src.dtype);
        ad.outDtype = U32(dst.dtype);
        ad.accOff = accWords;
        accWords += 3u;
        if (ad.op == 4u) hasMin = true;
        size_t w = elemWidth(src.dtype);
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

inline U32 matchSimpleKeyXform(const TenzzaExprProgramDesc *prog, U32 numCols, U32 &srcColOut, int &outDtypeOut) {
    if (!prog || prog->collation_is_non_binary || prog->num_instructions != 2u) return 0u;
    const auto &i0 = prog->instructions[0];
    const auto &i1 = prog->instructions[1];
    if (i0.opcode != TENZZA_EOP_COLUMN || i0.src0_reg >= numCols) return 0u;
    if (i1.src0_reg != i0.dst_reg || i1.dst_reg != prog->output_reg) return 0u;
    U32 xop = 0u;
    switch (i1.opcode) {
        case TENZZA_EOP_EXTRACT_YEAR:       xop = 1u; break;
        case TENZZA_EOP_EXTRACT_MONTH:      xop = 2u; break;
        case TENZZA_EOP_EXTRACT_DAY:        xop = 3u; break;
        case TENZZA_EOP_EXTRACT_HOUR:       xop = 4u; break;
        case TENZZA_EOP_EXTRACT_MINUTE:     xop = 5u; break;
        case TENZZA_EOP_DATE_TRUNC_SECOND:  xop = 6u; break;
        case TENZZA_EOP_DATE_TRUNC_MINUTE:  xop = 7u; break;
        case TENZZA_EOP_DATE_TRUNC_HOUR:    xop = 8u; break;
        case TENZZA_EOP_DATE_TRUNC_DAY:     xop = 10u; break;
        case TENZZA_EOP_TIMESTAMP_TO_DATE:  xop = 10u; break;
        case TENZZA_EOP_EXTRACT_SECOND:     xop = 11u; break;
        default: return 0u;
    }
    if (i0.result_type != TENZZA_DTYPE_I32 && i0.result_type != TENZZA_DTYPE_I64) return 0u;
    if (!isIntOrBool(prog->output_dtype)) return 0u;
    srcColOut = i0.src0_reg;
    outDtypeOut = prog->output_dtype;
    return xop;
}

inline int64_t hostFloorDiv(int64_t a, int64_t b) {
    int64_t q = a / b, r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? (q - 1) : q;
}

inline void hostCivilFromDays32(int64_t days, int32_t &y, int32_t &m, int32_t &d) {
    int32_t z = int32_t(days) + 719468;
    int32_t era = (z >= 0 ? z : z - 146096) / 146097;
    uint32_t doe = uint32_t(z - era * 146097);
    uint32_t yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    int32_t yr = int32_t(yoe) + era * 400;
    uint32_t doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    uint32_t mp = (5u * doy + 2u) / 153u;
    d = int32_t(doy - (153u * mp + 2u) / 5u + 1u);
    uint32_t mo = mp + (mp < 10u ? 3u : uint32_t(-9));
    m = int32_t(mo);
    y = yr + int32_t(mo <= 2u);
}

inline U64 hostApplyKeyXform(U64 raw, U32 srcDtype, U32 xformOp, bool &outNull) {
    int ik = 0;
    if (srcDtype == TENZZA_DTYPE_I32) {
        int32_t d32 = int32_t(U32(raw));
        if (d32 == 2147483647) ik = 1;
        else if (d32 == -2147483647) ik = -1;
        else if (d32 == (-2147483647 - 1)) ik = -2;
    } else {
        int64_t r64 = int64_t(raw);
        if (r64 == 9223372036854775807ll) ik = 1;
        else if (r64 == -9223372036854775807ll) ik = -1;
        else if (r64 == (-9223372036854775807ll - 1ll)) ik = -2;
    }
    if (ik != 0) {
        if (xformOp >= 6u && xformOp <= 9u) {
            return U64(ik == 1 ? 9223372036854775807ll : (ik == -1 ? -9223372036854775807ll : (-9223372036854775807ll - 1ll)));
        }
        if (xformOp == 10u) {
            return U64(int64_t(ik == 1 ? 2147483647 : (ik == -1 ? -2147483647 : (-2147483647 - 1))));
        }
        outNull = true;
        return 0ull;
    }
    int64_t days = (srcDtype == TENZZA_DTYPE_I32) ? int64_t(int32_t(U32(raw))) : hostFloorDiv(int64_t(raw), 86400000000ll);
    int64_t us = (srcDtype == TENZZA_DTYPE_I32) ? (days * 86400000000ll) : int64_t(raw);
    int64_t secs = (us - days * 86400000000ll) / 1000000ll;
    int32_t cy = 0, cm = 0, cd = 0;
    if (xformOp >= 1u && xformOp <= 3u) hostCivilFromDays32(days, cy, cm, cd);
    switch (xformOp) {
        case 1u: return U64(int64_t(cy));
        case 2u: return U64(int64_t(cm));
        case 3u: return U64(int64_t(cd));
        case 4u: return U64(secs / 3600ll);
        case 5u: return U64((secs / 60ll) % 60ll);
        case 6u: return U64(hostFloorDiv(us, 1000000ll) * 1000000ll);
        case 7u: return U64(hostFloorDiv(us, 60000000ll) * 60000000ll);
        case 8u: return U64(hostFloorDiv(us, 3600000000ll) * 3600000000ll);
        case 9u: return U64(days * 86400000000ll);
        case 10u: return U64(days);
        case 11u: return U64(secs % 60ll);
        default: return raw;
    }
}

int runL2RadixCore(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                   const TenzzaAggFusedExprInput *fusion,
                   const TenzzaBitmaskDistinctHint *hints, U32 numHints,
                   TenzzaAggResultDesc &out, bool allowRunFast = true) {
    const U64 rows = input.row_count;
    const bool forcedL2 = (plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
                           plan.variant_hint == TENZZA_AGG_VARIANT_L2_RADIX);
    const U64 minRows = forcedL2 ? 1ull : ((numHints > 0u || fusion != nullptr) ? 65536ull : 262144ull);
    if (rows < minRows || rows > UINT32_MAX) return 1;
    if (plan.num_keys == 0u || plan.num_keys > 3u || plan.num_aggs > 8u) return 1;
    if (numHints > 4u || (plan.num_aggs > 0u && !out.out_agg_cols)) return 1;
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) return 1;
    if (!forcedL2 && plan.ndv_hint > 0ull && plan.ndv_hint <= (fusion ? 1024ull : 32768ull) && numHints == 0u && !plan.has_limit) return 1;

    const bool distinctLimitOnly = (plan.has_limit != 0u && plan.num_aggs == 0u && numHints == 0u);
    const bool topKMode = (plan.has_limit != 0u && !distinctLimitOnly);
    U64 targetK = 0ull;
    if (topKMode) {
        if (plan.num_aggs == 0u || numHints > 0u || plan.order_by_agg_idx >= plan.num_aggs) return 1;
        targetK = plan.offset_m + plan.limit_k;
        if (targetK == 0ull || targetK > 64ull) return 1;
    }

    L2AggCfg cfg{};
    cfg.rows = U32(rows);
    cfg.numKeys = plan.num_keys;
    // P=512 for >= 1M rows keeps each partition ~10-19K rows so per-worker HT stays 100% L2-resident!
    cfg.numParts = (rows >= 1048576ull) ? 512u : 256u;
    cfg.logParts = (cfg.numParts == 512u) ? 9u : 8u;
    cfg.numHistBlocks = std::min<U32>(256u, U32((rows + 255ull) / 256ull));
    cfg.numWorkers = 20u;
    cfg.flatStrKeyIdx = 0xFFFFFFFFu;

    if (plan.d_global_filter_bitmask_or_null) {
        if (!m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, cfg.globalMask)) {
            return 1;
        }
    }

    U32 flatStrCount = 0u;
    bool allKeysScalar = true;
    bool keyIsXform[3]{};
    U32 keyXformOp[3]{};
    const Column *keyXformSrcPtr[3]{};
    int keyOutDtype[3]{};
    std::vector<std::shared_ptr<const void>> pins;
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        const TenzzaExprProgramDesc *kp =
            (fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k])
                ? fusion->key_progs_or_null[k]
                : (plan.keys[k].is_expr ? plan.keys[k].expr_program_or_null : nullptr);
        if (kp) {
            const Column *kSrcCols = (fusion && fusion->key_prog_cols_or_null && fusion->key_prog_cols_or_null[k])
                                         ? fusion->key_prog_cols_or_null[k]
                                         : input.cols;
            const U32 kNumCols = (fusion && fusion->key_prog_cols_or_null && fusion->key_prog_cols_or_null[k] &&
                                  fusion->key_prog_num_cols_or_null)
                                     ? fusion->key_prog_num_cols_or_null[k]
                                     : input.num_cols;
            U32 sCol = 0u;
            int outDt = 0;
            U32 xop = matchSimpleKeyXform(kp, kNumCols, sCol, outDt);
            if (!xop) return 1;
            if (!resolveL2Key(kSrcCols[sCol], rows, cfg.keys[k], pins)) return 1;
            if ((cfg.keys[k].encKind & 0xFFu) != 0u) return 1;
            cfg.keys[k].encKind |= (xop << 8u);
            U32 effW = (xop <= 5u || xop == 10u || xop == 11u) ? 4u : U32(elemWidth(outDt));
            cfg.keys[k].width = effW | (U32(outDt + 1) << 8u);
            keyIsXform[k] = true;
            keyXformOp[k] = xop;
            keyXformSrcPtr[k] = &kSrcCols[sCol];
            keyOutDtype[k] = outDt;
            continue;
        }
        if (plan.keys[k].col_idx >= input.num_cols) return 1;
        if (!resolveL2Key(input.cols[plan.keys[k].col_idx], rows, cfg.keys[k], pins)) return 1;
        keyOutDtype[k] = input.cols[plan.keys[k].col_idx].dtype;
        if ((cfg.keys[k].encKind & 0xFFu) != 0u) allKeysScalar = false;
        if ((cfg.keys[k].encKind & 0xFFu) == 1u) {
            ++flatStrCount;
            cfg.flatStrKeyIdx = k;
        }
    }
    if (flatStrCount > 1u) cfg.flatStrKeyIdx = 0xFFFFFFFFu;
    if (topKMode && numHints == 0u && plan.variant_hint != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) {
        if (plan.num_keys == 1u && allKeysScalar && plan.ndv_hint <= 4000000ull) return 1;
        if (plan.num_keys == 2u && !allKeysScalar) return 1;
    }

    // Partition aggs into standard vs bitmask-distinct
    bool isBmAgg[10]{};
    U32 bmWords = 0u;
    for (U32 h = 0u; h < numHints; ++h) {
        const auto &srcH = hints[h];
        if (srcH.agg_index >= plan.num_aggs || isBmAgg[srcH.agg_index]) return 1;
        const auto &spec = plan.aggs[srcH.agg_index];
        if (spec.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT || spec.expr_input_or_null ||
            spec.value_col_idx >= input.num_cols) return 1;
        if (srcH.max_span == 0u || srcH.max_span > 256u) return 1;
        const Column &vc = input.cols[spec.value_col_idx];
        if (vc.storage_kind != TENZZA_STORAGE_FLAT || vc.d_indexed_row_ids || !isIntOrBool(vc.dtype)) return 1;
        const Column &dst = out.out_agg_cols[srcH.agg_index];
        if (dst.dtype != TENZZA_DTYPE_I64 && dst.dtype != TENZZA_DTYPE_U64) return 1;
        isBmAgg[srcH.agg_index] = true;
        auto &hd = cfg.hints[cfg.numHints++];
        hd.minVal = srcH.min_val;
        hd.maxVal = srcH.max_val;
        hd.inDtype = U32(vc.dtype);
        hd.isSigned = srcH.is_signed ? 1u : 0u;
        hd.maxSpan = srcH.max_span;
        hd.wordOff32 = bmWords;
        hd.numWords32 = (srcH.max_span + 31u) / 32u;
        bmWords += hd.numWords32;
        size_t w = elemWidth(vc.dtype);
        if (rows && !m8::resolveSpan(vc.d_data, rows * w, hd.data)) return 1;
        if (vc.d_valid_bits && !m8::resolveSpan(vc.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, hd.valid)) return 1;
        if (spec.has_filter_mask && spec.d_filter_bitmask_or_null &&
            !m8::resolveSpan(spec.d_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, hd.filter)) return 1;
        if (!m8::resolveSpan(dst.d_data, 1u, hd.outData)) return 1;
        if (dst.d_valid_bits && !m8::resolveSpan(dst.d_valid_bits, 8u, hd.outValid)) return 1;
    }

    U32 stdWords = 0u;
    bool hasMin = false;
    bool hasMinMax64 = false;
    U32 stdOrigIdx[8]{};
    bool stdIsAvg[8]{};
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (isBmAgg[a]) continue;
        if (cfg.numStdAggs >= 8u || out.out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) return 1;
        if (!mapL2StdAgg(plan.aggs[a], input.cols, input.num_cols, rows,
                         out.out_agg_cols[a], cfg.stdAggs[cfg.numStdAggs],
                         stdWords, hasMin, stdIsAvg[cfg.numStdAggs])) {
            return 1;
        }
        if (cfg.stdAggs[cfg.numStdAggs].op == 4u || cfg.stdAggs[cfg.numStdAggs].op == 5u) {
            hasMinMax64 = true;
        }
        stdOrigIdx[cfg.numStdAggs++] = a;
    }
    if (hasMinMax64 && (stdWords & 1u)) ++stdWords;
    U32 totalAccWords = stdWords + bmWords;
    if (hasMinMax64 && (totalAccWords & 1u)) ++totalAccWords;
    if (totalAccWords == 0u) totalAccWords = 1u;
    cfg.stdWords = stdWords;
    cfg.bmWords = bmWords;
    cfg.totalAccWords = totalAccWords;
    cfg.hasMin = hasMin ? 1u : 0u;

    // Strip dummy all-1s d_valid_bits on 1-key scalar high-row plans so non-null inputs hit fast 16B SIMD-run Tiny!
    if (allKeysScalar && plan.num_keys == 1u && !keyIsXform[0] && rows >= 262144ull) {
        const Column &k0c = input.cols[plan.keys[0].col_idx];
        if (cfg.keys[0].valid && !cfg.keys[0].indexedIds && isBitmaskAllValid(k0c.d_valid_bits, rows)) {
            cfg.keys[0].valid = 0ull;
        }
        if (cfg.numStdAggs >= 1u && cfg.numStdAggs <= 2u) {
            for (U32 si = 0u; si < cfg.numStdAggs; ++si) {
                if (cfg.stdAggs[si].valid && cfg.stdAggs[si].op >= 2u) {
                    const U32 vci = plan.aggs[stdOrigIdx[si]].value_col_idx;
                    if (vci < input.num_cols && isBitmaskAllValid(input.cols[vci].d_valid_bits, rows)) {
                        cfg.stdAggs[si].valid = 0ull;
                    }
                }
            }
        }
    }
    // Choose 16-byte Tiny tuple vs 32-byte Wide tuple (Tiny supports 1..2 keys, Wide supports 1..3 keys)
    const bool singleKeyFast = allKeysScalar && plan.num_keys == 1u && !out.d_rep_row_ids_out &&
                               cfg.numHints == 0u && !cfg.keys[0].valid && !cfg.keys[0].indexedIds && !keyIsXform[0];
    const bool singleCountAgg = (cfg.numStdAggs == 1u &&
                                 ((cfg.stdAggs[0].op == 0u && !cfg.stdAggs[0].filter) ||
                                  (cfg.stdAggs[0].op == 1u && !cfg.stdAggs[0].valid && !cfg.stdAggs[0].filter)));
    const bool tiny1SumAvg = singleKeyFast && cfg.numStdAggs == 1u &&
                             (cfg.stdAggs[0].op == 2u || cfg.stdAggs[0].op == 3u) &&
                             !cfg.stdAggs[0].valid && !cfg.stdAggs[0].filter;
    const bool tiny1MinMax = allowRunFast && singleKeyFast && !topKMode && cfg.numStdAggs == 2u &&
                             ((cfg.stdAggs[0].op == 4u && cfg.stdAggs[1].op == 5u) ||
                              (cfg.stdAggs[0].op == 5u && cfg.stdAggs[1].op == 4u)) &&
                             cfg.stdAggs[0].data == cfg.stdAggs[1].data &&
                             cfg.stdAggs[0].inDtype == cfg.stdAggs[1].inDtype &&
                             isIntOrBool(int(cfg.stdAggs[0].inDtype)) &&
                             !cfg.stdAggs[0].valid && !cfg.stdAggs[1].valid &&
                             !cfg.stdAggs[0].filter && !cfg.stdAggs[1].filter;
    const bool tiny1CountValid = allowRunFast && singleKeyFast && !topKMode && cfg.numStdAggs == 1u &&
                                 (cfg.stdAggs[0].op == 0u || cfg.stdAggs[0].op == 1u) &&
                                 !cfg.stdAggs[0].filter;
    const bool tiny1RunSum = allowRunFast && tiny1SumAvg && (cfg.stdAggs[0].op == 2u) &&
                             (cfg.stdAggs[0].inDtype != TENZZA_DTYPE_U64);
    const bool k1Fits32 = (plan.num_keys == 1u) || (plan.num_keys == 2u && (cfg.keys[1].width & 0xFFu) <= 4u);
    const bool two64NonNull = allKeysScalar && plan.num_keys == 2u && !k1Fits32 &&
                              !cfg.keys[0].valid && !cfg.keys[1].valid &&
                              !cfg.keys[0].indexedIds && !cfg.keys[1].indexedIds &&
                              cfg.numHints == 0u && (cfg.numStdAggs == 0u || singleCountAgg);
    const bool useTiny = tiny1SumAvg || tiny1MinMax || tiny1CountValid ||
                         (allKeysScalar && plan.num_keys <= 2u && !out.d_rep_row_ids_out &&
                          (cfg.numStdAggs == 0u || singleCountAgg) &&
                          ((cfg.numHints <= 1u && k1Fits32) || two64NonNull));
    if (tiny1MinMax) {
        cfg.flags |= (64u | 32u);
        cfg.stdWords = 2u;
        cfg.totalAccWords = 2u;
        totalAccWords = 2u;
    } else if (tiny1CountValid) {
        cfg.flags |= (128u | 32u);
    } else if (tiny1SumAvg) {
        cfg.flags |= 16u;
        if (tiny1RunSum) {
            cfg.flags |= 32u;
            cfg.stdAggs[0].narrowSum = 2u;
            cfg.stdWords = 2u;
            cfg.totalAccWords = 2u;
            totalAccWords = 2u;
        }
    } else if (two64NonNull && useTiny) {
        cfg.flags |= 4u;
    }
    // 2-Step Exact Primary-Only Top-K: when multi-agg Top-K misses useTiny, run 1-agg primary
    // Top-K using fast 16B Tiny + 2-level L2 partitioning, then evaluate secondary aggs ONLY on the <=64 winners!
    const bool anyKeyXform = keyIsXform[0] || keyIsXform[1] || keyIsXform[2];
    if (topKMode && !useTiny && plan.num_aggs > 1u && cfg.numHints == 0u && allKeysScalar &&
        plan.num_keys <= 2u && !out.d_rep_row_ids_out && !anyKeyXform && rows >= 1000000ull) {
        const U32 pOrig = plan.order_by_agg_idx;
        const auto &pAd = cfg.stdAggs[pOrig];
        const bool pSingleCnt = (pAd.op == 0u && !pAd.filter) || (pAd.op == 1u && !pAd.valid && !pAd.filter);
        const bool pTiny1SumAvg = (plan.num_keys == 1u) && (pAd.op == 2u || pAd.op == 3u) &&
                                  !cfg.keys[0].valid && !cfg.keys[0].indexedIds && !pAd.valid && !pAd.filter;
        const bool pTwo64 = (plan.num_keys == 2u) && !k1Fits32 && !cfg.keys[0].valid && !cfg.keys[1].valid &&
                            !cfg.keys[0].indexedIds && !cfg.keys[1].indexedIds && pSingleCnt;
        const bool primaryWouldBeTiny = pTiny1SumAvg || (pSingleCnt && (k1Fits32 || pTwo64));
        if (primaryWouldBeTiny) {
            TenzzaAggPlanDesc p1Plan = plan;
            TenzzaAggSpec p1Spec = plan.aggs[pOrig];
            p1Plan.num_aggs = 1u;
            p1Plan.aggs = &p1Spec;
            p1Plan.order_by_agg_idx = 0u;
            L2Buf tmpKeyData[2], tmpKeyValid[2];
            Column winKeyCols[2]{};
            if (out.out_key_cols) {
                for (U32 k = 0u; k < plan.num_keys; ++k) winKeyCols[k] = out.out_key_cols[k];
            } else {
                const size_t tMaskB = ((size_t(targetK) + 63u) / 64u) * 8u;
                for (U32 k = 0u; k < plan.num_keys; ++k) {
                    const int kdt = keyOutDtype[k];
                    if (!tmpKeyData[k].alloc(size_t(targetK) * elemWidth(kdt))) return kAlloc;
                    winKeyCols[k].dtype = kdt;
                    winKeyCols[k].storage_kind = TENZZA_STORAGE_FLAT;
                    winKeyCols[k].d_data = tmpKeyData[k].ptr;
                    if (cfg.keys[k].valid) {
                        if (!tmpKeyValid[k].alloc(tMaskB)) return kAlloc;
                        winKeyCols[k].d_valid_bits = tmpKeyValid[k].u64();
                    }
                }
            }
            TenzzaAggResultDesc p1Out{};
            p1Out.capacity_groups = out.capacity_groups;
            p1Out.out_key_cols = winKeyCols;
            p1Out.out_agg_cols = &out.out_agg_cols[pOrig];
            int p1Rc = runL2RadixCore(input, p1Plan, nullptr, nullptr, 0u, p1Out);
            if (p1Rc < 0) return p1Rc;
            if (p1Rc == 0) {
                const U32 winN = U32(p1Out.out_num_groups);
                out.out_num_groups = winN;
                out.executed_variant = p1Out.executed_variant;
                out.peak_scratch_bytes = p1Out.peak_scratch_bytes;
                out.spill_triggered = 0u;
                out.partitions_processed = p1Out.partitions_processed;
                if (out.out_key_cols) {
                    for (U32 k = 0u; k < plan.num_keys; ++k) out.out_key_cols[k] = winKeyCols[k];
                }
                if (winN == 0u) {
                    for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
                    return 0;
                }
                if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
                struct L2WinSet {
                    U32 winCount, pad[3];
                    U64 k0[64], k1[64];
                    U32 nm[64], ht[256];
                };
                L2Buf wsBuf, secAccBuf;
                if (!wsBuf.alloc(sizeof(L2WinSet))) return kAlloc;
                auto *ws = static_cast<L2WinSet *>(wsBuf.ptr);
                std::memset(ws, 0, sizeof(L2WinSet));
                ws->winCount = winN;
                for (U32 i = 0u; i < 256u; ++i) ws->ht[i] = 0xFFFFFFFFu;
                auto loadHostFixed = [](const void *data, int dt, U32 r) -> U64 {
                    const auto *p = static_cast<const uint8_t *>(data);
                    switch (dt) {
                        case TENZZA_DTYPE_I8: return U64(int64_t(reinterpret_cast<const int8_t *>(p)[r]));
                        case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return U64(int64_t(v)); }
                        case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return U64(int64_t(v)); }
                        case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return U64(v); }
                        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[r];
                        case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return v; }
                        case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return v; }
                        case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return v; }
                        case TENZZA_DTYPE_F32: { uint32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return v; }
                        case TENZZA_DTYPE_F64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return v; }
                        default: return 0ull;
                    }
                };
                auto hostHash64 = [](U64 x) -> U64 {
                    x += 0x9e3779b97f4a7c15ull;
                    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
                    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
                    return x ^ (x >> 31u);
                };
                for (U32 i = 0u; i < winN; ++i) {
                    bool n0 = winKeyCols[0].d_valid_bits && (((winKeyCols[0].d_valid_bits[i >> 6u] >> (i & 63u)) & 1ull) == 0ull);
                    bool n1 = (plan.num_keys > 1u) && winKeyCols[1].d_valid_bits &&
                              (((winKeyCols[1].d_valid_bits[i >> 6u] >> (i & 63u)) & 1ull) == 0ull);
                    U64 k0 = n0 ? 0ull : loadHostFixed(winKeyCols[0].d_data, winKeyCols[0].dtype, i);
                    U64 k1 = (plan.num_keys > 1u && !n1) ? loadHostFixed(winKeyCols[1].d_data, winKeyCols[1].dtype, i) : 0ull;
                    U32 nm = (n0 ? 1u : 0u) | (n1 ? 2u : 0u);
                    ws->k0[i] = k0; ws->k1[i] = k1; ws->nm[i] = nm;
                    U64 h0 = n0 ? 0x517cc1b727220a95ull : hostHash64(k0);
                    U64 h1 = (plan.num_keys > 1u) ? (n1 ? 0x517cc1b727220a95ull : hostHash64(k1)) : 0ull;
                    U64 h = hostHash64(h0 ^ (U64(nm) * 0x9e3779b97f4a7c15ull));
                    if (plan.num_keys > 1u) h = hostHash64(h ^ (h1 + 0x9e3779b97f4a7c15ull));
                    U32 sl = U32(h) & 255u;
                    while (ws->ht[sl] != 0xFFFFFFFFu) sl = (sl + 1u) & 255u;
                    ws->ht[sl] = i;
                }
                L2AggCfg secCfg = cfg;
                secCfg.numStdAggs = 0u;
                secCfg.numHints = 0u;
                secCfg.capGroups = winN;
                U32 secWords = 0u;
                bool secHasMin = false, secHasMM = false;
                U32 secOrig[8]{};
                bool secAvg[8]{};
                L2Buf secAvgBufs[8];
                for (U32 a = 0u; a < plan.num_aggs; ++a) {
                    if (a == pOrig) continue;
                    L2StdAggDesc ad{};
                    bool isA = false;
                    if (!mapL2StdAgg(plan.aggs[a], input.cols, input.num_cols, rows,
                                     out.out_agg_cols[a], ad, secWords, secHasMin, isA)) return 1;
                    if (ad.op == 4u || ad.op == 5u) secHasMM = true;
                    if (isA) {
                        if (!secAvgBufs[secCfg.numStdAggs].alloc(size_t(winN) * 16u)) return kAlloc;
                        if (!m8::resolveSpan(secAvgBufs[secCfg.numStdAggs].ptr, size_t(winN) * 16u, ad.outAvg)) return 1;
                    }
                    secAvg[secCfg.numStdAggs] = isA;
                    secOrig[secCfg.numStdAggs] = a;
                    secCfg.stdAggs[secCfg.numStdAggs++] = ad;
                }
                if (secHasMM && (secWords & 1u)) ++secWords;
                if (secWords == 0u) secWords = 1u;
                secCfg.stdWords = secWords;
                secCfg.bmWords = 0u;
                secCfg.totalAccWords = secWords;
                secCfg.hasMin = secHasMin ? 1u : 0u;
                if (!secAccBuf.alloc(size_t(winN) * size_t(secWords) * 4u)) return kAlloc;
                std::memset(secAccBuf.ptr, 0, size_t(winN) * size_t(secWords) * 4u);
                if (secHasMin) {
                    auto *ap = secAccBuf.u32();
                    for (U32 w = 0u; w < winN; ++w) {
                        for (U32 i = 0u; i < secCfg.numStdAggs; ++i) {
                            if (secCfg.stdAggs[i].op == 4u) {
                                ap[w * secWords + secCfg.stdAggs[i].accOff + 0u] = 0xFFFFFFFFu;
                                ap[w * secWords + secCfg.stdAggs[i].accOff + 1u] = 0xFFFFFFFFu;
                            }
                        }
                    }
                }
                const size_t wMaskBytes = ((size_t(winN) + 63u) / 64u) * 8u;
                {
                    m8::BatchScope batch;
                    for (U32 i = 0u; i < secCfg.numStdAggs; ++i) {
                        auto &dst = out.out_agg_cols[secOrig[i]];
                        if (dst.d_valid_bits && !m8::fillZero(dst.d_valid_bits, wMaskBytes)) return kLaunch;
                    }
                    const U32 scanBlocks = std::min<U32>(512u, U32((rows + 255ull) / 256ull));
                    if (!m8::dispatchGroups("agg_l2_eval_topk_secondary", scanBlocks, 256u,
                                            {wsBuf.ptr, secAccBuf.ptr}, &secCfg, sizeof(secCfg))) return kLaunch;
                    if (!m8::dispatch("agg_l2_finalize_topk_secondary", winN,
                                      {secAccBuf.ptr}, &secCfg, sizeof(secCfg))) return kLaunch;
                }
                if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
                for (U32 i = 0u; i < secCfg.numStdAggs; ++i) {
                    auto &dst = out.out_agg_cols[secOrig[i]];
                    if (secAvg[i] && secAvgBufs[i].ptr) {
                        void *old = m8::exchangeAverage(dst.d_data, secAvgBufs[i].release());
                        if (old) tenzza_device_free(old, 0);
                    }
                    dst.row_count = winN;
                    dst.has_nulls = (dst.d_valid_bits != nullptr && secCfg.stdAggs[i].op >= 2u) ? 1u : 0u;
                }
                return 0;
            }
        }
    }

    U64 effRows = rows;
    if (plan.d_global_filter_bitmask_or_null && rows >= 262144ull) {
        if (m8::isPtrPending(plan.d_global_filter_bitmask_or_null) && !m8::flush()) return kLaunch;
        const size_t fullW = size_t(rows >> 6u);
        const auto *gm = plan.d_global_filter_bitmask_or_null;
        U64 cnt = 0ull;
        for (size_t w = 0u; w < fullW; ++w) cnt += U64(__builtin_popcountll(gm[w]));
        if (rows & 63ull) {
            cnt += U64(__builtin_popcountll(gm[fullW] & ((1ull << (rows & 63ull)) - 1ull)));
        }
        effRows = cnt;
        if (effRows == 0ull) {
            out.out_num_groups = 0ull;
            out.executed_variant = (numHints > 0u || plan.variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                       ? TENZZA_AGG_VARIANT_L2_RADIX
                                       : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
            for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
            for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
            return 0;
        }
    }
    // Selective global-filter fast path: when effRows <= 16384 out of a large table, extract active
    // row IDs directly on UMA and evaluate via tryUmaSmallAggWithLimit (0 GPU radix passes!).
    if (plan.d_global_filter_bitmask_or_null && rows >= 262144ull && effRows > 0ull && effRows <= 16384ull &&
        !topKMode && !distinctLimitOnly && numHints == 0u && allKeysScalar &&
        !out.d_rep_row_ids_out && !m8::shaderValidationEnabled()) {
        bool canUmaFiltered = true;
        for (U32 a = 0u; a < plan.num_aggs && canUmaFiltered; ++a) {
            if (plan.aggs[a].has_filter_mask) canUmaFiltered = false;
            if (plan.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                input.cols[plan.aggs[a].value_col_idx].d_indexed_row_ids != nullptr) {
                canUmaFiltered = false;
            }
        }
        for (U32 k = 0u; k < plan.num_keys && canUmaFiltered; ++k) {
            const Column &kc = keyIsXform[k] ? *keyXformSrcPtr[k] : input.cols[plan.keys[k].col_idx];
            if (kc.d_indexed_row_ids != nullptr) canUmaFiltered = false;
        }
        if (canUmaFiltered) {
            L2Buf activeIdsBuf, xformData[3], xformValid[3];
            if (activeIdsBuf.alloc(size_t(effRows) * 4u)) {
                auto *rids = static_cast<int32_t *>(activeIdsBuf.ptr);
                const auto *gm = plan.d_global_filter_bitmask_or_null;
                const size_t totalW = size_t((rows + 63ull) >> 6u);
                const size_t fullW = size_t(rows >> 6u);
                U64 outPos = 0ull;
                for (size_t w = 0u; w < totalW; ++w) {
                    U64 bits = gm[w];
                    if (w == fullW && (rows & 63ull)) bits &= ((1ull << (rows & 63ull)) - 1ull);
                    const U32 baseR = U32(w << 6u);
                    while (bits) {
                        rids[outPos++] = int32_t(baseR + U32(__builtin_ctzll(bits)));
                        bits &= (bits - 1ull);
                    }
                }
                if (outPos == effRows) {
                    std::vector<Column> subCols(input.cols, input.cols + input.num_cols);
                    TenzzaAggKeySpec subKeys[3]{};
                    for (U32 k = 0u; k < plan.num_keys; ++k) subKeys[k] = plan.keys[k];
                    bool prepOk = true;
                    for (U32 k = 0u; k < plan.num_keys && prepOk; ++k) {
                        if (keyIsXform[k]) {
                            Column src = *keyXformSrcPtr[k];
                            if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
                                auto p = m8::pinFixed(src);
                                if (!p) { prepOk = false; break; }
                                pins.push_back(std::move(p));
                            }
                            if (src.storage_kind != TENZZA_STORAGE_FLAT || !src.d_data) { prepOk = false; break; }
                            if ((m8::isPtrPending(src.d_data) || m8::isPtrPending(src.d_valid_bits)) && !m8::flush()) {
                                return kLaunch;
                            }
                            const int outDt = keyOutDtype[k];
                            const size_t outW = elemWidth(outDt);
                            const size_t vBytes = ((size_t(effRows) + 63u) / 64u) * 8u;
                            if (!xformData[k].alloc(size_t(effRows) * outW) || !xformValid[k].alloc(vBytes)) {
                                prepOk = false;
                                break;
                            }
                            std::memset(xformValid[k].ptr, 0, vBytes);
                            auto *dp = static_cast<uint8_t *>(xformData[k].ptr);
                            auto *dv = xformValid[k].u64();
                            const auto *sp = static_cast<const uint8_t *>(src.d_data);
                            bool anyN = false;
                            for (U32 i = 0u; i < U32(effRows); ++i) {
                                const U32 phy = U32(rids[i]);
                                bool ok = !src.d_valid_bits || (((src.d_valid_bits[phy >> 6u] >> (phy & 63u)) & 1ull) != 0ull);
                                U64 raw = 0ull;
                                if (ok) {
                                    if (src.dtype == TENZZA_DTYPE_I32) {
                                        int32_t v; std::memcpy(&v, sp + size_t(phy) * 4u, 4u); raw = U64(int64_t(v));
                                    } else {
                                        int64_t v; std::memcpy(&v, sp + size_t(phy) * 8u, 8u); raw = U64(v);
                                    }
                                    bool xNull = false;
                                    U64 xv = hostApplyKeyXform(raw, U32(src.dtype), keyXformOp[k], xNull);
                                    if (xNull) ok = false;
                                    else raw = xv;
                                }
                                if (ok) {
                                    if (outW == 4u) { U32 v32 = U32(raw); std::memcpy(dp + size_t(i) * 4u, &v32, 4u); }
                                    else if (outW == 8u) { std::memcpy(dp + size_t(i) * 8u, &raw, 8u); }
                                    else if (outW == 2u) { uint16_t v16 = uint16_t(raw); std::memcpy(dp + size_t(i) * 2u, &v16, 2u); }
                                    else { dp[i] = uint8_t(raw); }
                                    dv[i >> 6u] |= (1ull << (i & 63u));
                                } else {
                                    std::memset(dp + size_t(i) * outW, 0, outW);
                                    anyN = true;
                                }
                            }
                            Column xCol{};
                            xCol.dtype = outDt;
                            xCol.storage_kind = TENZZA_STORAGE_FLAT;
                            xCol.row_count = effRows;
                            xCol.d_data = xformData[k].ptr;
                            xCol.d_valid_bits = anyN ? dv : nullptr;
                            xCol.has_nulls = anyN ? 1u : 0u;
                            subKeys[k].col_idx = U32(subCols.size());
                            subKeys[k].is_expr = 0u;
                            subCols.push_back(xCol);
                        } else {
                            auto &kc = subCols[plan.keys[k].col_idx];
                            if (kc.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
                                auto p = m8::pinFixed(kc);
                                if (!p) { prepOk = false; break; }
                                pins.push_back(std::move(p));
                            }
                            kc.d_indexed_row_ids = rids;
                            kc.row_count = effRows;
                        }
                    }
                    for (U32 a = 0u; a < plan.num_aggs && prepOk; ++a) {
                        if (plan.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
                        auto &vc = subCols[plan.aggs[a].value_col_idx];
                        vc.d_indexed_row_ids = rids;
                        vc.row_count = effRows;
                    }
                    if (prepOk) {
                        TenzzaTableDesc subTable{U32(subCols.size()), 0u, effRows, subCols.data()};
                        TenzzaAggPlanDesc subPlan = plan;
                        subPlan.keys = subKeys;
                        subPlan.d_global_filter_bitmask_or_null = nullptr;
                        subPlan.variant_hint = (plan.variant_hint != TENZZA_AGG_VARIANT_AUTO)
                                                   ? plan.variant_hint
                                                   : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
                        int uRc = m8::tryUmaSmallAggWithLimit(subTable, subPlan, out, 16384u);
                        if (uRc <= 0) return uRc;
                    }
                }
            }
        }
    }
    const U64 estNdv0 = (plan.ndv_hint > 0ull) ? std::min<U64>(effRows, plan.ndv_hint) : effRows;
    const bool preSizeRuns = ((cfg.flags & 32u) != 0u) && (effRows >= 4000000ull);
    bool use2Level = (effRows >= 2000000ull && estNdv0 >= 1000000ull) &&
                     (useTiny || (!topKMode && estNdv0 >= 2000000ull));
    if (!preSizeRuns) {
        if (use2Level) {
            if (estNdv0 >= 4000000ull) {
                cfg.numParts = 4096u;
                cfg.logParts = 12u;
            } else {
                cfg.numParts = 2048u;
                cfg.logParts = 11u;
            }
        } else if (effRows <= 16384ull) {
            cfg.numParts = 16u;
            cfg.logParts = 4u;
        } else if (effRows < 65536ull) {
            cfg.numParts = 64u;
            cfg.logParts = 6u;
        } else if (effRows <= 4000000ull && estNdv0 <= 262144ull) {
            cfg.numParts = (estNdv0 <= 8192ull && effRows <= 1048576ull) ? 64u : 128u;
            cfg.logParts = (cfg.numParts == 64u) ? 6u : 7u;
        }
    } else {
        // Defer final numParts & use2Level decision until exact post-SIMD-run count `allocTuplesN` is known!
        cfg.numParts = 64u;
        cfg.logParts = 6u;
    }
    const bool needRep = (!useTiny) && (topKMode || !allKeysScalar || out.d_rep_row_ids_out != nullptr);
    if (needRep) cfg.flags |= 1u;

    // Setup Top-K metadata
    U32 maxCand = 0u;
    L2Buf candKeyData[3], candKeyValid[3], candAggData[8], candAggValid[8], candAggAvg[8], candReps;
    Column candAggCols[8]{};
    Column candKeyCols[3]{};
    const uint8_t secFlags = plan._pad[0];
    const uint8_t secKeyIdx = plan._pad[1];
    if (topKMode && !useTiny) {
        for (U32 k = 0u; k < plan.num_keys; ++k) {
            if (keyIsXform[k]) return 1;
        }
    }
    const bool hasSec = topKMode && ((secFlags & 0x01u) != 0u) && (U32(secKeyIdx) < plan.num_keys);

    if (topKMode) {
        cfg.topK = U32(targetK);
        cfg.primaryAggIdx = plan.order_by_agg_idx;
        cfg.orderDesc = U32(plan.order_desc);
        cfg.hasSec = hasSec ? 1u : 0u;
        cfg.secKeyIdx = hasSec ? U32(secKeyIdx) : 0u;
        cfg.secOrderDesc = hasSec ? (((secFlags & 0x02u) ? 1u : 0u) | ((secFlags & 0x04u) ? 2u : 0u)) : 0u;
        if ((cfg.stdAggs[cfg.primaryAggIdx].op <= 1u) && ((cfg.orderDesc & 1u) != 0u)) {
            cfg.flags |= 8u; // exact 32-bit globalCut for DESC COUNT*/COUNT
        }
        maxCand = std::max<U32>(65536u, cfg.numParts * cfg.topK * 8u);
        cfg.capGroups = maxCand;
        const size_t candMaskBytes = ((size_t(maxCand) + 63u) / 64u) * 8u;
        if (!useTiny && !candReps.alloc(size_t(maxCand) * 4u)) return kAlloc;
        if (useTiny) {
            for (U32 k = 0u; k < plan.num_keys; ++k) {
                const int kdt = keyOutDtype[k];
                size_t w = elemWidth(kdt);
                if (!candKeyData[k].alloc(size_t(maxCand) * w)) return kAlloc;
                if (!m8::resolveSpan(candKeyData[k].ptr, size_t(maxCand) * w, cfg.outKeyData[k])) return 1;
                candKeyCols[k] = {};
                candKeyCols[k].dtype = kdt;
                candKeyCols[k].storage_kind = TENZZA_STORAGE_FLAT;
                candKeyCols[k].d_data = candKeyData[k].ptr;
                if (cfg.keys[k].valid) {
                    if (!candKeyValid[k].alloc(candMaskBytes)) return kAlloc;
                    if (!m8::resolveSpan(candKeyValid[k].ptr, candMaskBytes, cfg.outKeyValid[k])) return 1;
                    candKeyCols[k].d_valid_bits = candKeyValid[k].u64();
                    candKeyCols[k].has_nulls = 1u;
                }
            }
        }
        for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
            const U32 origA = stdOrigIdx[i];
            const Column &dst = out.out_agg_cols[origA];
            size_t w = elemWidth(dst.dtype);
            if (!candAggData[i].alloc(size_t(maxCand) * w) || !candAggValid[i].alloc(candMaskBytes)) return kAlloc;
            if (!m8::resolveSpan(candAggData[i].ptr, size_t(maxCand) * w, cfg.stdAggs[i].outData) ||
                !m8::resolveSpan(candAggValid[i].ptr, candMaskBytes, cfg.stdAggs[i].outValid)) return 1;
            candAggCols[i] = {};
            candAggCols[i].dtype = dst.dtype;
            candAggCols[i].storage_kind = TENZZA_STORAGE_FLAT;
            candAggCols[i].d_data = candAggData[i].ptr;
            candAggCols[i].d_valid_bits = candAggValid[i].u64();
            if (stdIsAvg[i]) {
                if (!candAggAvg[i].alloc(size_t(maxCand) * 16u)) return kAlloc;
                if (!m8::resolveSpan(candAggAvg[i].ptr, size_t(maxCand) * 16u, cfg.stdAggs[i].outAvg)) return 1;
            }
        }
    } else {
        cfg.capGroups = U32(std::min<U64>(out.capacity_groups, UINT32_MAX));
        const size_t capMaskBytes = ((size_t(cfg.capGroups) + 63u) / 64u) * 8u;
        if (out.out_key_cols) {
            for (U32 k = 0u; k < plan.num_keys; ++k) {
                if ((cfg.keys[k].encKind & 0xFFu) != 0u) continue;
                auto &ok = out.out_key_cols[k];
                if (!m8::resolveSpan(ok.d_data, 1u, cfg.outKeyData[k])) return 1;
                if (ok.d_valid_bits && !m8::resolveSpan(ok.d_valid_bits, capMaskBytes, cfg.outKeyValid[k])) return 1;
            }
        }
    }

    // Allocate Stage 1 buffers (hist, off, partOff).
    // When tinyRunCombine (flags & 32u) is active on large tables (>= 4M rows), run hist+prefix FIRST (4 ms)
    // to obtain exact pre-combined tuple count (`actualTuples`, e.g. 16.4M instead of 60M -> 262 MB instead of 960 MB!)
    // so tuples + tuples2 stay 100% inside the scratch idle pool with ZERO page-fault / residency_commit stalls!
    const U32 stage1Parts = (preSizeRuns || use2Level) ? 64u : cfg.numParts;
    L2Buf blockHist, blockOff, partOff, partOff2, tuples, tuples2, oorBuf;
    const size_t histElems = size_t(cfg.numHistBlocks) * size_t(stage1Parts);
    if (!blockHist.alloc(histElems * 4u) || !blockOff.alloc(histElems * 4u) ||
        !partOff.alloc((size_t(stage1Parts) + 1u) * 4u) || !oorBuf.alloc(4u)) {
        return kAlloc;
    }

    bool histPreDone = false;
    U64 allocTuplesN = effRows;
    if (preSizeRuns) {
        L2AggCfg s1Cfg = cfg;
        s1Cfg.numParts = 64u;
        s1Cfg.logParts = 6u;
        {
            m8::BatchScope batch;
            if (!m8::dispatchGroups("agg_l2_hist", s1Cfg.numHistBlocks, 256u,
                                    {blockHist.ptr}, &s1Cfg, sizeof(s1Cfg)) ||
                !m8::dispatchGroups("agg_l2_prefix", 1u, 256u,
                                    {blockHist.ptr, blockOff.ptr, partOff.ptr}, &s1Cfg, sizeof(s1Cfg))) {
                return kLaunch;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        allocTuplesN = U64(partOff.u32()[stage1Parts]);
        histPreDone = true;
        if (!topKMode && allocTuplesN >= 1000000ull) {
            use2Level = true;
            if (allocTuplesN >= 4000000ull) {
                cfg.numParts = 4096u;
                cfg.logParts = 12u;
            } else {
                cfg.numParts = 2048u;
                cfg.logParts = 11u;
            }
        } else {
            use2Level = false;
            cfg.numParts = 64u;
            cfg.logParts = 6u;
        }
    }
    if (use2Level && !partOff2.alloc((size_t(cfg.numParts) + 1u) * 4u)) return kAlloc;

    const size_t tupleBytes = std::max<size_t>(32u, size_t(allocTuplesN) * (useTiny ? 16u : 32u));
    if (!tuples.alloc(tupleBytes)) return kAlloc;
    if (use2Level && !tuples2.alloc(tupleBytes)) return kAlloc;

    // Estimate per-partition HT capacity keeping workers 100% L2-resident while avoiding overflow retries
    // when DuckDB's ndv_hint underestimates multi-key / high-card NDV (e.g. 48K hint vs 15M actual!).
    U64 estNdv = (plan.ndv_hint > 0ull)
                     ? std::min<U64>(allocTuplesN, plan.ndv_hint)
                     : allocTuplesN;
    if (histPreDone) {
        // Post-SIMD-run count is already a tight upper bound on unique groups; avoid 3-4 overflow retries!
        estNdv = std::max<U64>(estNdv, allocTuplesN);
    } else if (effRows >= 2000000ull && estNdv < effRows / 4ull &&
               (tiny1SumAvg || tiny1MinMax || tiny1CountValid || plan.num_keys >= 2u || estNdv >= 200000ull)) {
        estNdv = effRows / 4ull;
    }
    const U64 avgPerPart = estNdv / cfg.numParts;
    U64 perPartEst = (avgPerPart <= 3072ull)
                         ? std::max<U64>(512ull, (avgPerPart * 5ull) / 2ull)
                         : ((avgPerPart * 3ull) / 2ull);
    U32 htCap = U32(std::clamp<U64>(std::bit_ceil(perPartEst), (effRows < 65536ull) ? 512ull : 2048ull, 32768ull));
    // Scale persistent worker threadgroups to keep total HT well inside M5's 16 MB L2 while saturating all 10 cores!
    const size_t bytesPerSlot = 4u + size_t(totalAccWords) * 4u;
    const size_t maxL2Workers = std::max<size_t>(16u, (8ull << 20) / std::max<size_t>(1u, size_t(htCap) * bytesPerSlot));
    cfg.numWorkers = U32(std::clamp<size_t>(maxL2Workers, std::min<size_t>(20u, cfg.numParts), std::min<size_t>(28u, cfg.numParts)));

    L2Buf htRep, htAcc, nextPart, outCount, globalCut, statusBuf, fullReps, avgBufs[8];
    if (!nextPart.alloc(4u) || !outCount.alloc(4u) || !globalCut.alloc(4u) || !statusBuf.alloc(8u)) {
        return kAlloc;
    }
    U32 *repDstPtr = nullptr;
    if (!topKMode) {
        if (out.d_rep_row_ids_out) {
            repDstPtr = out.d_rep_row_ids_out;
        } else if (needRep) {
            if (!fullReps.alloc(size_t(cfg.capGroups) * 4u)) return kAlloc;
            repDstPtr = fullReps.u32();
        }
        for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
            if (stdIsAvg[i]) {
                if (!avgBufs[i].alloc(size_t(cfg.capGroups) * 16u)) return kAlloc;
                if (!m8::resolveSpan(avgBufs[i].ptr, size_t(cfg.capGroups) * 16u, cfg.stdAggs[i].outAvg)) return 1;
            }
        }
    } else {
        repDstPtr = candReps.u32();
    }

    // Elide 15-45M global atomic_fetch_or writes on output valid bitmasks when outputs are guaranteed non-null!
    const bool elideValidAtomics = !topKMode && (tiny1SumAvg || tiny1MinMax || tiny1CountValid);
    if (elideValidAtomics) {
        cfg.outKeyValid[0] = 0ull;
        for (U32 i = 0u; i < cfg.numStdAggs; ++i) cfg.stdAggs[i].outValid = 0ull;
    }

    // Run Pass 1A + 1B + 1C + Stage 2 in ONE SINGLE Metal 4 BatchScope (1 flush total!)
    bool stage1Done = false;
    bool ok = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        // Keep worker arena within M5 L2 (~14 MB cap) while saturating all 10 Apple GPU cores!
        cfg.htCap = htCap;
        const size_t perWorkerBytes = size_t(htCap) * size_t(1u + totalAccWords) * 4u;
        const size_t maxW = std::min<size_t>(32u, cfg.numParts);
        const size_t minW = std::min<size_t>(12u, maxW);
        cfg.numWorkers = U32(std::clamp<size_t>((14u * 1024u * 1024u) / std::max<size_t>(1u, perWorkerBytes), minW, maxW));
        const size_t repBytes = size_t(cfg.numWorkers) * size_t(htCap) * 4u;
        const size_t accBytes = size_t(cfg.numWorkers) * size_t(htCap) * size_t(totalAccWords) * 4u;
        if (!htRep.alloc(repBytes) || !htAcc.alloc(accBytes)) return kAlloc;
        {
            m8::BatchScope batch;
            if (!stage1Done) {
                if (!m8::fillZero(oorBuf.ptr, 4u)) return kLaunch;
                L2AggCfg s1Cfg = cfg;
                if (use2Level) {
                    s1Cfg.numParts = 64u;
                    s1Cfg.logParts = 6u;
                }
                if (!histPreDone) {
                    if (!m8::dispatchGroups("agg_l2_hist", s1Cfg.numHistBlocks, 256u,
                                            {blockHist.ptr}, &s1Cfg, sizeof(s1Cfg))) return kLaunch;
                    if (!m8::dispatchGroups("agg_l2_prefix", 1u, 256u,
                                            {blockHist.ptr, blockOff.ptr, partOff.ptr}, &s1Cfg, sizeof(s1Cfg))) return kLaunch;
                }
                if (!m8::dispatchGroups(useTiny ? "agg_l2_scatter_tiny" : "agg_l2_scatter_wide",
                                        s1Cfg.numHistBlocks, 256u,
                                        {blockOff.ptr, tuples.ptr, oorBuf.ptr}, &s1Cfg, sizeof(s1Cfg))) return kLaunch;
                if (use2Level) {
                    if (!m8::dispatchGroups(useTiny ? "agg_l2_subpart_tiny" : "agg_l2_subpart_wide", 64u, 256u,
                                            {partOff.ptr, tuples.ptr, tuples2.ptr, partOff2.ptr},
                                            &cfg, sizeof(cfg))) return kLaunch;
                }
                stage1Done = true;
            }
            if (!m8::fillZero(nextPart.ptr, 4u) || !m8::fillZero(outCount.ptr, 4u) ||
                !m8::fillZero(globalCut.ptr, 4u) || !m8::fillZero(statusBuf.ptr, 8u)) return kLaunch;
            // Zero output valid bitmasks before atomic_fetch_or writes
            const size_t maskBytes = ((size_t(cfg.capGroups) + 63u) / 64u) * 8u;
            if (topKMode) {
                if (useTiny) {
                    for (U32 k = 0u; k < plan.num_keys; ++k) {
                        if (candKeyValid[k].ptr && !m8::fillZero(candKeyValid[k].ptr, maskBytes)) return kLaunch;
                    }
                }
                for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
                    if (!m8::fillZero(candAggValid[i].ptr, maskBytes)) return kLaunch;
                }
            } else if (!elideValidAtomics) {
                for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
                    if ((cfg.keys[k].encKind & 0xFFu) == 0u && out.out_key_cols[k].d_valid_bits &&
                        !m8::fillZero(out.out_key_cols[k].d_valid_bits, maskBytes)) return kLaunch;
                }
                for (U32 a = 0u; a < plan.num_aggs; ++a) {
                    if (out.out_agg_cols[a].d_valid_bits &&
                        !m8::fillZero(out.out_agg_cols[a].d_valid_bits, maskBytes)) return kLaunch;
                }
            }
            if (useTiny) {
                if (!m8::dispatchGroups("agg_l2_reduce_tiny", cfg.numWorkers, 256u,
                                        {use2Level ? partOff2.ptr : partOff.ptr,
                                         use2Level ? tuples2.ptr : tuples.ptr,
                                         htRep.ptr, htAcc.ptr,
                                         nextPart.ptr, outCount.ptr, globalCut.ptr, statusBuf.ptr},
                                        &cfg, sizeof(cfg))) return kLaunch;
            } else {
                if (!m8::dispatchGroups("agg_l2_reduce_wide", cfg.numWorkers, 256u,
                                        {use2Level ? partOff2.ptr : partOff.ptr,
                                         use2Level ? tuples2.ptr : tuples.ptr,
                                         htRep.ptr, htAcc.ptr,
                                         nextPart.ptr, outCount.ptr, globalCut.ptr, statusBuf.ptr,
                                         repDstPtr ? static_cast<void *>(repDstPtr) : outCount.ptr,
                                         oorBuf.ptr},
                                        &cfg, sizeof(cfg))) return kLaunch;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        if (*oorBuf.u32() != 0u) {
            if (numHints > 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (allowRunFast && (cfg.flags & 32u) != 0u) {
                return runL2RadixCore(input, plan, fusion, hints, numHints, out, false);
            }
        }
        if (statusBuf.u32()[0] == 0u) {
            ok = true;
            break;
        }
        if (htCap >= 131072u) return 1;
        htCap *= 2u;
    }
    if (!ok) return 1;
    if (topKMode && statusBuf.u32()[1] != 0u) return 1; // cand overflow -> clean fallback

    U32 gCount = *outCount.u32();
    if (!topKMode) {
        if (distinctLimitOnly) {
            const U32 avail = std::min<U32>(gCount, cfg.capGroups);
            const U32 off = U32(std::min<U64>(plan.offset_m, U64(avail)));
            const U32 take = U32(std::min<U64>(plan.limit_k, U64(avail - off)));
            if (off > 0u && take > 0u && repDstPtr) {
                std::memmove(repDstPtr, repDstPtr + off, size_t(take) * sizeof(U32));
            }
            gCount = take;
        }
        out.out_num_groups = gCount;
        out.executed_variant = (numHints > 0u || plan.variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                   ? TENZZA_AGG_VARIANT_L2_RADIX
                                   : ((plan.variant_hint == TENZZA_AGG_VARIANT_A4_GLOBAL_HASH)
                                          ? TENZZA_AGG_VARIANT_A4_GLOBAL_HASH
                                          : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED);
        if (gCount > out.capacity_groups) return kSmall;
        if (elideValidAtomics) {
            auto fillAllValid = [](uint64_t *vb, U32 n) {
                if (!vb || n == 0u) return;
                const size_t fullW = size_t(n >> 6u);
                if (fullW) std::memset(vb, 0xFF, fullW * 8u);
                if (n & 63u) vb[fullW] = (1ull << (n & 63u)) - 1ull;
            };
            if (out.out_key_cols && out.out_key_cols[0].d_valid_bits) {
                fillAllValid(out.out_key_cols[0].d_valid_bits, gCount);
                out.out_key_cols[0].has_nulls = 0u;
            }
            for (U32 a = 0u; a < plan.num_aggs; ++a) {
                if (out.out_agg_cols[a].d_valid_bits) {
                    fillAllValid(out.out_agg_cols[a].d_valid_bits, gCount);
                    out.out_agg_cols[a].has_nulls = 0u;
                }
            }
        }
        // Gather any VARCHAR output keys using repDstPtr
        if (out.out_key_cols && gCount > 0u) {
            if (repDstPtr) m8::markValidRowIds(repDstPtr, gCount, rows);
            for (U32 k = 0u; k < plan.num_keys; ++k) {
                if ((cfg.keys[k].encKind & 0xFFu) != 0u) {
                    int gr = tenzza_prim_gather(&input.cols[plan.keys[k].col_idx],
                                                reinterpret_cast<const int32_t *>(repDstPtr),
                                                gCount, 0, &out.out_key_cols[k], 0);
                    if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return kSmall;
                    if (gr) return kLaunch;
                } else {
                    out.out_key_cols[k].row_count = gCount;
                    out.out_key_cols[k].has_nulls = (cfg.keys[k].valid != 0ull) ? 1u : 0u;
                }
            }
        } else if (out.out_key_cols) {
            for (U32 k = 0u; k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        }
        for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
            auto &dst = out.out_agg_cols[stdOrigIdx[i]];
            if (stdIsAvg[i] && avgBufs[i].ptr) {
                void *old = m8::exchangeAverage(dst.d_data, avgBufs[i].release());
                if (old) tenzza_device_free(old, 0);
            }
            dst.row_count = gCount;
            dst.has_nulls = (dst.d_valid_bits != nullptr && cfg.stdAggs[i].op >= 2u) ? 1u : 0u;
        }
        for (U32 h = 0u; h < numHints; ++h) {
            auto &dst = out.out_agg_cols[hints[h].agg_index];
            dst.row_count = gCount;
            dst.has_nulls = 0u;
        }
        return 0;
    }

    // TOP-K FINALIZATION: sort ONLY the M (typically 50..2,000!) candidate rows!
    const U32 M = std::min<U32>(gCount, maxCand);
    if (M == 0u) {
        out.out_num_groups = 0ull;
        out.executed_variant = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0ull;
        return 0;
    }

    Column sortCols[16]{};
    TenzzaSortKeySpec sortKeys[8]{};
    for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
        candAggCols[i].row_count = M;
        candAggCols[i].has_nulls = (cfg.stdAggs[i].op >= 2u) ? 1u : 0u;
        sortCols[i] = candAggCols[i];
    }
    U32 numSortCols = cfg.numStdAggs;
    sortKeys[0].col_idx = plan.order_by_agg_idx;
    sortKeys[0].order_flags = ((plan.order_desc & 0x01u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                              ((plan.order_desc & 0x02u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
    U32 numSortKeys = 1u;
    L2Buf secKeyData[3], secKeyValid[3], secKeyOffs[3], secKeyLens[3];
    if (hasSec) {
        const U32 kEnd = ((secFlags & 0x08u) != 0u) ? plan.num_keys : (U32(secKeyIdx) + 1u);
        const U32 secOrderFlags = ((secFlags & 0x02u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                                  ((secFlags & 0x04u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
        const size_t candMaskBytes = ((size_t(M) + 63u) / 64u) * 8u;
        if (!useTiny) m8::markValidRowIds(candReps.ptr, M, rows);
        for (U32 k = secKeyIdx; k < kEnd; ++k) {
            if (useTiny) {
                candKeyCols[k].row_count = M;
                sortCols[numSortCols] = candKeyCols[k];
            } else {
                const Column &src = input.cols[plan.keys[k].col_idx];
                Column gCol{};
                gCol.dtype = src.dtype;
                gCol.storage_kind = TENZZA_STORAGE_FLAT;
                gCol.row_count = M;
                if (src.dtype == TENZZA_DTYPE_VARCHAR) {
                    if (!secKeyOffs[k].alloc((size_t(M) + 1u) * 4u) ||
                        !secKeyLens[k].alloc(size_t(M) * 4u) ||
                        !secKeyValid[k].alloc(candMaskBytes)) return kAlloc;
                    gCol.d_offs = secKeyOffs[k].u32();
                    gCol.d_lens = secKeyLens[k].u32();
                    gCol.d_valid_bits = secKeyValid[k].u64();
                    if (tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(candReps.ptr),
                                           M, 0, &gCol, 0)) return kLaunch;
                    if (gCol.byte_count > 0ull) {
                        if (!secKeyData[k].alloc(size_t(gCol.byte_count))) return kAlloc;
                        gCol.d_data = secKeyData[k].ptr;
                        if (tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(candReps.ptr),
                                               M, 0, &gCol, 0)) return kLaunch;
                    }
                } else {
                    size_t w = elemWidth(src.dtype);
                    if (!secKeyData[k].alloc(size_t(M) * w)) return kAlloc;
                    gCol.d_data = secKeyData[k].ptr;
                    if (src.d_valid_bits) {
                        if (!secKeyValid[k].alloc(candMaskBytes)) return kAlloc;
                        gCol.d_valid_bits = secKeyValid[k].u64();
                    }
                    if (tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(candReps.ptr),
                                           M, 0, &gCol, 0)) return kLaunch;
                }
                sortCols[numSortCols] = gCol;
            }
            sortKeys[numSortKeys].col_idx = numSortCols;
            sortKeys[numSortKeys].order_flags = secOrderFlags;
            ++numSortCols;
            ++numSortKeys;
        }
    }

    L2Buf sortedIds;
    if (!sortedIds.alloc(size_t(M) * 4u)) return kAlloc;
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
    for (U32 i = 0u; i < cfg.numStdAggs; ++i) {
        const U32 origA = stdOrigIdx[i];
        if (tenzza_prim_gather(&candAggCols[i], perm, sortedN, 0, &out.out_agg_cols[origA], 0)) return kLaunch;
        if (stdIsAvg[i] && candAggAvg[i].ptr && sortedN) {
            if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
            L2Buf topAvg;
            if (!topAvg.alloc(size_t(sortedN) * 16u)) return kAlloc;
            const U64 *sAvg = candAggAvg[i].u64();
            U64 *dAvg = topAvg.u64();
            for (U64 r = 0ull; r < sortedN; ++r) {
                dAvg[r * 2u] = sAvg[size_t(perm[r]) * 2u];
                dAvg[r * 2u + 1u] = sAvg[size_t(perm[r]) * 2u + 1u];
            }
            void *old = m8::exchangeAverage(out.out_agg_cols[origA].d_data, topAvg.release());
            if (old) tenzza_device_free(old, 0);
        }
    }
    if (useTiny) {
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
            candKeyCols[k].row_count = M;
            if (tenzza_prim_gather(&candKeyCols[k], perm, sortedN, 0, &out.out_key_cols[k], 0)) return kLaunch;
        }
    } else {
        L2Buf finalReps;
        U32 *repOut = out.d_rep_row_ids_out;
        if (!repOut) {
            if (!finalReps.alloc(size_t(sortedN) * 4u)) return kAlloc;
            repOut = finalReps.u32();
        }
        Column repSrc{}, repCol{};
        repSrc.dtype = repCol.dtype = TENZZA_DTYPE_U32;
        repSrc.storage_kind = repCol.storage_kind = TENZZA_STORAGE_FLAT;
        repSrc.row_count = M;
        repSrc.d_data = candReps.ptr;
        repCol.row_count = sortedN;
        repCol.d_data = repOut;
        if (tenzza_prim_gather(&repSrc, perm, sortedN, 0, &repCol, 0)) return kLaunch;
        m8::markValidRowIds(repOut, sortedN, rows);
        for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
            int gr = tenzza_prim_gather(&input.cols[plan.keys[k].col_idx],
                                        reinterpret_cast<const int32_t *>(repOut),
                                        sortedN, 0, &out.out_key_cols[k], 0);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return kSmall;
            if (gr) return kLaunch;
        }
    }
    out.out_num_groups = sortedN;
    out.executed_variant = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    return 0;
}
} // namespace

namespace m8 {

int tryL2RadixAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                  TenzzaAggResultDesc &out) {
    return runL2RadixCore(input, plan, nullptr, nullptr, 0u, out);
}

int tryL2RadixFusedAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                       const TenzzaAggFusedExprInput *fusion,
                       TenzzaAggResultDesc &out) {
    if (fusion && fusion->agg_progs_or_null) {
        for (U32 a = 0u; a < plan.num_aggs; ++a) {
            if (fusion->agg_progs_or_null[a] != nullptr) return 1;
        }
    }
    return runL2RadixCore(input, plan, fusion, nullptr, 0u, out);
}

int tryL2RadixBitmaskAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                         const TenzzaBitmaskDistinctHint *hints, uint32_t numHints,
                         TenzzaAggResultDesc &out) {
    return runL2RadixCore(input, plan, nullptr, hints, numHints, out);
}

int tryAutoSmallSpanBitmaskDistinct(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                                    TenzzaAggResultDesc &out) {
    const U64 rows = input.row_count;
    if (rows < 65536ull || rows > UINT32_MAX || plan.has_limit ||
        plan.num_keys == 0u || plan.num_keys > 2u || plan.num_aggs == 0u || plan.num_aggs > 8u) {
        return 1;
    }
    std::vector<U32> distIdxs;
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        const auto &sp = plan.aggs[a];
        if (sp.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            if (sp.expr_input_or_null || sp.value_col_idx >= input.num_cols) return 1;
            const Column &vc = input.cols[sp.value_col_idx];
            if (vc.storage_kind != TENZZA_STORAGE_FLAT || vc.d_indexed_row_ids || !isIntOrBool(vc.dtype)) return 1;
            distIdxs.push_back(a);
        }
    }
    if (distIdxs.empty() || distIdxs.size() > 4u) return 1;

    // Exact mathematical lower-bound early reject: for ANY subset S of active rows,
    // (max(S) - min(S)) <= (max(all) - min(all)). Sampling 256 evenly-spaced rows on UMA
    // takes ~2 us (0 GPU flushes) and immediately rejects wide-span integer key distributions!
    if (!m8::shaderValidationEnabled() && !m8::isPtrPending(plan.d_global_filter_bitmask_or_null)) {
        const U64 *gMask = plan.d_global_filter_bitmask_or_null;
        const U64 step = std::max<U64>(1ull, rows / 256ull);
        for (U32 a : distIdxs) {
            const auto &sp = plan.aggs[a];
            const Column &vc = input.cols[sp.value_col_idx];
            if (m8::isPtrPending(vc.d_data) || m8::isPtrPending(vc.d_valid_bits) ||
                (sp.has_filter_mask && m8::isPtrPending(sp.d_filter_bitmask_or_null))) {
                continue;
            }
            const U64 *fMask = sp.has_filter_mask ? sp.d_filter_bitmask_or_null : nullptr;
            const U64 *vMask = vc.d_valid_bits;
            const bool isSigned = (vc.dtype >= TENZZA_DTYPE_I8 && vc.dtype <= TENZZA_DTYPE_I64);
            U64 sMin = std::numeric_limits<U64>::max();
            U64 sMax = 0ull;
            bool seen = false;
            for (U64 r = 0ull; r < rows; r += step) {
                if (gMask && !((gMask[r >> 6u] >> (r & 63u)) & 1ull)) continue;
                if (fMask && !((fMask[r >> 6u] >> (r & 63u)) & 1ull)) continue;
                if (vMask && !((vMask[r >> 6u] >> (r & 63u)) & 1ull)) continue;
                U64 ord = 0ull;
                switch (vc.dtype) {
                    case TENZZA_DTYPE_I8:   ord = U64(static_cast<int64_t>(static_cast<const int8_t *>(vc.d_data)[r])) ^ 0x8000000000000000ull; break;
                    case TENZZA_DTYPE_I16:  ord = U64(static_cast<int64_t>(static_cast<const int16_t *>(vc.d_data)[r])) ^ 0x8000000000000000ull; break;
                    case TENZZA_DTYPE_I32:  ord = U64(static_cast<int64_t>(static_cast<const int32_t *>(vc.d_data)[r])) ^ 0x8000000000000000ull; break;
                    case TENZZA_DTYPE_I64:  ord = U64(static_cast<const int64_t *>(vc.d_data)[r]) ^ 0x8000000000000000ull; break;
                    case TENZZA_DTYPE_U8:   ord = static_cast<const uint8_t *>(vc.d_data)[r]; break;
                    case TENZZA_DTYPE_U16:  ord = static_cast<const uint16_t *>(vc.d_data)[r]; break;
                    case TENZZA_DTYPE_U32:  ord = static_cast<const uint32_t *>(vc.d_data)[r]; break;
                    case TENZZA_DTYPE_U64:  ord = static_cast<const uint64_t *>(vc.d_data)[r]; break;
                    case TENZZA_DTYPE_BOOL: ord = static_cast<const uint8_t *>(vc.d_data)[r] != 0u ? 1ull : 0ull; break;
                    default: continue;
                }
                (void)isSigned;
                if (!seen) { sMin = sMax = ord; seen = true; }
                else {
                    if (ord < sMin) sMin = ord;
                    if (ord > sMax) sMax = ord;
                    if ((sMax - sMin) >= 256ull) return 1;
                }
            }
        }
    }

    // 1-pass fast GPU min/max per distinct column (all batched in ONE command buffer!)
    const size_t nDist = distIdxs.size();
    std::vector<L2Buf> mmBufs(nDist), cntBufs(nDist);
    U64 gMaskAddr = 0ull;
    if (plan.d_global_filter_bitmask_or_null &&
        !m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, gMaskAddr)) {
        return 1;
    }
    {
        m8::BatchScope batch;
        for (size_t i = 0u; i < nDist; ++i) {
            if (!mmBufs[i].alloc(16u) || !cntBufs[i].alloc(4u)) return kAlloc;
            mmBufs[i].u64()[0] = std::numeric_limits<U64>::max();
            mmBufs[i].u64()[1] = 0ull;
            *cntBufs[i].u32() = 0u;
            const auto &sp = plan.aggs[distIdxs[i]];
            const Column &vc = input.cols[sp.value_col_idx];
            L2MinMaxCfg mc{};
            mc.rows = U32(rows);
            mc.dtype = U32(vc.dtype);
            mc.globalMask = gMaskAddr;
            size_t w = elemWidth(vc.dtype);
            if (!m8::resolveSpan(vc.d_data, rows * w, mc.data)) return 1;
            if (vc.d_valid_bits && !m8::resolveSpan(vc.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, mc.valid)) return 1;
            if (sp.has_filter_mask && sp.d_filter_bitmask_or_null &&
                !m8::resolveSpan(sp.d_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, mc.filter)) return 1;
            const size_t nGroups = std::min<size_t>(512u, (size_t(rows) + 255u) / 256u);
            if (!m8::dispatchGroups("agg_l2_minmax_i64", nGroups, 256u,
                                    {mmBufs[i].ptr, cntBufs[i].ptr},
                                    &mc, sizeof(mc))) return kLaunch;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return kLaunch;

    std::vector<TenzzaBitmaskDistinctHint> hints(nDist);
    for (size_t i = 0u; i < nDist; ++i) {
        const U32 a = distIdxs[i];
        const Column &vc = input.cols[plan.aggs[a].value_col_idx];
        const bool isSigned = (vc.dtype >= TENZZA_DTYPE_I8 && vc.dtype <= TENZZA_DTYPE_I64);
        auto &hd = hints[i];
        hd = {};
        hd.agg_index = a;
        hd.is_signed = isSigned ? 1u : 0u;
        if (*cntBufs[i].u32() == 0u) {
            hd.min_val = 0;
            hd.max_val = 0;
            hd.max_span = 1u;
            continue;
        }
        const U64 okMin = mmBufs[i].u64()[0];
        const U64 okMax = mmBufs[i].u64()[1];
        if (okMax < okMin) return 1;
        const U64 spanMinus1 = okMax - okMin;
        if (spanMinus1 >= 256ull) return 1; // span > 256 -> use hash distinct
        if (isSigned) {
            hd.min_val = static_cast<int64_t>(okMin ^ 0x8000000000000000ull);
            hd.max_val = static_cast<int64_t>(okMax ^ 0x8000000000000000ull);
        } else {
            hd.min_val = static_cast<int64_t>(okMin);
            hd.max_val = static_cast<int64_t>(okMax);
        }
        hd.max_span = U32(spanMinus1 + 1ull);
    }

    int rc = runL2RadixCore(input, plan, nullptr, hints.data(), U32(hints.size()), out);
    return (rc == TENZZA_AGG_ERR_UNSUPPORTED) ? 1 : rc;
}

} // namespace m8
