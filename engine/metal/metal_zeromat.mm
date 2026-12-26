#include "metal_column_store.hpp"
// Metal 4 Zero-Materialization Star-Join -> Aggregation Dispatcher
// Implements tenzza_join_partitioned_zeromat_eval and enable_zero_mat_agg_sink
// for both single-stage (tenzza_join_core_eval) and multi-stage (tenzza_join_chained_probe).
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

namespace {
using Col = TenzzaColumnView;
using Table = TenzzaTableDesc;
using JoinPlan = TenzzaJoinPlanDesc;
using JoinRes = TenzzaJoinResultDesc;
using AggPlan = TenzzaAggPlanDesc;
using AggRes = TenzzaAggResultDesc;
using U32 = uint32_t;
using U64 = uint64_t;

struct ZmBuf {
    void *ptr = nullptr;
    ZmBuf() = default;
    ZmBuf(const ZmBuf &) = delete;
    ZmBuf &operator=(const ZmBuf &) = delete;
    ZmBuf(ZmBuf &&o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
    ZmBuf &operator=(ZmBuf &&o) noexcept {
        if (this != &o) {
            if (ptr) tenzza_device_free(ptr, 0);
            ptr = std::exchange(o.ptr, nullptr);
        }
        return *this;
    }
    ~ZmBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    void *release() { return std::exchange(ptr, nullptr); }
    U32 *u32() const { return static_cast<U32 *>(ptr); }
    int32_t *i32() const { return static_cast<int32_t *>(ptr); }
};

struct ZmColDesc {
    U64 data, valid, offs, lens, codes, dictValid, indexedIds;
    U32 dtype, isDict, byteCount, tableIdx, allowNullId, baseRows;
};
struct ZmStageDesc {
    U64 headsAddr, linksAddr, bTagAddr, bMatchedAddr, bloomAddr;
    U32 builds, stride, kind, bucketMask, nullSafe, useDedup, bloomMask, pad0;
    U32 bCol[4], pCol[4];
};
struct ZmKeySpec {
    U32 colIdx, exprIdx, dtype, tableIdx, outDtype, bitWidth;
};
struct ZmAggDesc {
    U64 outData, outValid, outAvg;
    U32 op, colIdx, inDtype, outDtype, accOff, exprIdx, checked, pad;
};
struct ZmCfg {
    U64 globalMask;
    U32 probes, numStages, numKeys, numAggs, accWords, htCap, capGroups;
    U32 residualExprIdx, mode, flags, keyTableIdx, numBlocks;
    ZmKeySpec keys[8];
    ZmAggDesc aggs[8];
    U64 outKeyData[8];
    U64 outKeyValid[8];
};
struct ZmVmParams {
    TenzzaExprProgramDesc program;
    U32 rows, base, mode, target, width, scale, output, options;
};
static_assert(sizeof(ZmColDesc) == 80);
static_assert(sizeof(ZmStageDesc) == 104);
static_assert(sizeof(ZmKeySpec) == 24);
static_assert(sizeof(ZmAggDesc) == 56);
static_assert(sizeof(ZmVmParams) == 1904);

constexpr U32 kElemW[] = {1, 2, 4, 8, 1, 2, 4, 8, 4, 8, 1, 0, 16};

bool isSupportedVmExpr(const TenzzaExprProgramDesc *prog, U32 totalCols) {
    if (!prog || !prog->num_instructions || prog->num_instructions > 64u ||
        prog->max_live_regs > 24u || prog->output_reg >= 24u ||
        prog->num_string_lits > 16u || prog->string_pool_bytes > 256u ||
        prog->collation_is_non_binary != 0u) {
        return false;
    }
    for (U32 pc = 0u; pc < prog->num_instructions; ++pc) {
        const auto &ins = prog->instructions[pc];
        const int op = ins.opcode;
        if (op == TENZZA_EOP_STRING_PRED_REF || op == TENZZA_EOP_MAKE_DATE ||
            op == TENZZA_EOP_ADD_MONTHS_INTERVAL || op == TENZZA_EOP_DECIMAL_ROUND ||
            op == TENZZA_EOP_DECIMAL_TRUNC || (op >= 56 && op <= 59) ||
            (op >= 61 && op <= 65)) {
            return false;
        }
        if (op == TENZZA_EOP_COLUMN && ins.src0_reg >= totalCols) return false;
    }
    return true;
}

bool pinAndBuildColDesc(const Col &orig, U32 tableIdx, U64 logicalRows, ZmColDesc &out,
                        Col &resolvedOut, std::vector<std::shared_ptr<const void>> &pins) {
    out = {};
    if (orig.dtype < 0 || orig.dtype > TENZZA_DTYPE_I128) return false;
    const int32_t *savedIdx = orig.d_indexed_row_ids;
    const uint8_t savedAllow = orig.indexed_allow_null_sentinel;
    Col src = orig;
    if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && src.dtype != TENZZA_DTYPE_VARCHAR &&
        src.dtype != TENZZA_DTYPE_I128 && src.dtype != TENZZA_DTYPE_F32 && src.dtype != TENZZA_DTYPE_F64) {
        m8::FixedCompView fcv{};
        auto fcPin = m8::pinFixedComp(src, fcv);
        if (fcPin && fcv.bitWidth <= 63u && fcv.rowCount <= UINT32_MAX) {
            out.dtype = U32(src.dtype);
            out.isDict = 2u;
            out.byteCount = U32(fcv.bitWidth) | (U32(fcv.srcWidth) << 8u) | (fcv.isSigned ? 0x10000u : 0u);
            out.offs = fcv.baseVal;
            out.tableIdx = tableIdx;
            out.allowNullId = savedAllow;
            out.baseRows = U32(fcv.rowCount);
            if (savedIdx && logicalRows && !m8::resolveSpan(savedIdx, size_t(logicalRows) * 4u, out.indexedIds)) {
                return false;
            }
            const U64 packedWords = ((fcv.rowCount + 31ull) / 32ull) * U64(fcv.bitWidth);
            if (packedWords > 0ull && !m8::resolveSpan(fcv.packed, size_t(packedWords) * 4u, out.data)) {
                return false;
            }
            if (fcv.validBits && !m8::resolveSpan(fcv.validBits, ((size_t(fcv.rowCount) + 63u) / 64u) * 8u, out.valid)) {
                return false;
            }
            pins.push_back(std::move(fcPin));
            resolvedOut = src;
            resolvedOut.d_indexed_row_ids = nullptr;
            resolvedOut.d_valid_bits = const_cast<uint64_t *>(fcv.validBits);
            return true;
        }
        auto p = m8::pinFixed(src);
        if (!p) return false;
        pins.push_back(std::move(p));
    } else if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        auto p = m8::pinFixed(src);
        if (!p) return false;
        pins.push_back(std::move(p));
    } else if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
               src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        auto vp = m8::pinVarchar(src);
        if (!vp) return false;
        m8::fillVarcharView(*vp, src);
        pins.push_back(std::move(vp));
    }
    const bool isDict = (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                         src.dtype == TENZZA_DTYPE_VARCHAR && src.d_dict_codes != nullptr);
    if (src.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return false;
    const U64 baseRows = src.row_count;
    if (baseRows > UINT32_MAX || src.byte_count > UINT32_MAX) return false;

    out.dtype = U32(src.dtype);
    out.isDict = isDict ? 1u : 0u;
    out.byteCount = U32(src.byte_count);
    out.tableIdx = tableIdx;
    out.allowNullId = savedAllow;
    out.baseRows = U32(baseRows);

    if (savedIdx && logicalRows) {
        if (!m8::resolveSpan(savedIdx, size_t(logicalRows) * 4u, out.indexedIds)) return false;
    }
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        const U64 elemN = isDict ? U64(src.dict_cardinality) : baseRows;
        if (src.byte_count && !m8::resolveSpan(src.d_data, size_t(src.byte_count), out.data)) return false;
        if (elemN && !m8::resolveSpan(src.d_offs, size_t(elemN + (src.d_lens ? 0ull : 1ull)) * 4u, out.offs)) return false;
        if (src.d_lens && elemN && !m8::resolveSpan(src.d_lens, size_t(elemN) * 4u, out.lens)) return false;
        if (isDict && baseRows && !m8::resolveSpan(src.d_dict_codes, size_t(baseRows) * 4u, out.codes)) return false;
        if (isDict && src.d_dict_valid_bits && elemN &&
            !m8::resolveSpan(src.d_dict_valid_bits, ((size_t(elemN) + 63u) / 64u) * 8u, out.dictValid)) return false;
    } else {
        size_t w = kElemW[src.dtype];
        if (baseRows && !m8::resolveSpan(src.d_data, size_t(baseRows) * w, out.data)) return false;
    }
    if (src.d_valid_bits && baseRows &&
        !m8::resolveSpan(src.d_valid_bits, ((size_t(baseRows) + 63u) / 64u) * 8u, out.valid)) return false;

    resolvedOut = src;
    resolvedOut.d_indexed_row_ids = nullptr;
    return true;
}

U32 keyPackedWidth(int dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 8u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 16u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 32u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 64u;
        default: return 0u;
    }
}

bool mapAggOp(int op, int inDt, int outDt, U32 &zmOp, U32 &checked) {
    checked = 0u;
    switch (op) {
        case TENZZA_AGG_OP_COUNT_STAR:
            if (outDt != TENZZA_DTYPE_I64 && outDt != TENZZA_DTYPE_U64) return false;
            zmOp = 0u;
            return true;
        case TENZZA_AGG_OP_COUNT:
            if (outDt != TENZZA_DTYPE_I64 && outDt != TENZZA_DTYPE_U64) return false;
            zmOp = 1u;
            return true;
        case TENZZA_AGG_OP_SUM_CHECKED_I128:
            checked = 1u;
            [[fallthrough]];
        case TENZZA_AGG_OP_SUM_I128:
            if (outDt != TENZZA_DTYPE_I128 && outDt != TENZZA_DTYPE_I64 && outDt != TENZZA_DTYPE_U64) return false;
            if (inDt == TENZZA_DTYPE_VARCHAR) return false;
            zmOp = 2u;
            return true;
        case TENZZA_AGG_OP_SUM_F64:
            if (outDt != TENZZA_DTYPE_F64 || inDt == TENZZA_DTYPE_VARCHAR) return false;
            zmOp = 3u;
            return true;
        case TENZZA_AGG_OP_AVG_CHECKED_I128:
            checked = 1u;
            [[fallthrough]];
        case TENZZA_AGG_OP_AVG:
            if (outDt != TENZZA_DTYPE_F64 || inDt == TENZZA_DTYPE_VARCHAR) return false;
            zmOp = 4u;
            return true;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX:
            if (inDt == TENZZA_DTYPE_VARCHAR || inDt == TENZZA_DTYPE_I128 ||
                inDt == TENZZA_DTYPE_F32 || inDt == TENZZA_DTYPE_F64 || outDt != inDt) return false;
            zmOp = (op == TENZZA_AGG_OP_MIN) ? 5u : 6u;
            return true;
        default:
            return false;
    }
}

// Fast single-pass Zero-Mat Star-Join -> Agg GPU path.
// Returns 0 on success, <0 on hard error (e.g. BUFFER_TOO_SMALL / OVERFLOW), >0 to use zero-re-exec fallback.
int trySinglePassZeroMat(const Table *builds, U32 numStages, const Table *probe,
                         const JoinPlan *stagePlans, JoinRes *joinOut,
                         const AggPlan *aggPlan, AggRes *aggOut) {
    if (numStages == 0u || numStages > 8u || !aggPlan || !aggOut || !aggOut->out_agg_cols) return 1;
    if (aggPlan->has_limit || aggPlan->num_keys > 8u || aggPlan->num_aggs == 0u || aggPlan->num_aggs > 8u) return 1;
    if (probe->row_count > UINT32_MAX) return 1;

    // Validate stage kinds and keys (native 1-stage RIGHT outer supported without residual expr!)
    const bool isRightOuter = (numStages == 1u && stagePlans[0].join_kind == TENZZA_JOIN_RIGHT &&
                               stagePlans[0].residual_expr_or_null == nullptr && aggPlan->num_keys > 0u);
    for (U32 s = 0u; s < numStages; ++s) {
        const auto &sp = stagePlans[s];
        if (sp.join_kind != TENZZA_JOIN_INNER && sp.join_kind != TENZZA_JOIN_LEFT &&
            sp.join_kind != TENZZA_JOIN_SEMI && sp.join_kind != TENZZA_JOIN_ANTI &&
            !(isRightOuter && s == 0u && sp.join_kind == TENZZA_JOIN_RIGHT)) {
            return 1;
        }
        if (sp.num_keys == 0u || sp.num_keys > 4u || !sp.keys || builds[s].row_count > UINT32_MAX) return 1;
        if (s + 1u < numStages && sp.residual_expr_or_null != nullptr) return 1;
        for (U32 k = 0u; k < sp.num_keys; ++k) {
            if (sp.keys[k].cmp_op != TENZZA_JOIN_CMP_EQ || sp.keys[k].has_expr_key ||
                sp.keys[k].build_expr_or_null || sp.keys[k].probe_expr_or_null ||
                sp.keys[k].collation_is_non_binary) {
                return 1;
            }
        }
    }

    // Build combined column table: [build_0..., build_1..., ..., build_{S-1}..., probe...]
    U32 bbase[9]{};
    for (U32 s = 0u; s < numStages; ++s) bbase[s + 1u] = bbase[s] + builds[s].num_cols;
    const U32 totalCols = bbase[numStages] + probe->num_cols;
    if (totalCols == 0u || totalCols > 128u) return 1;

    std::vector<ZmColDesc> colDescs(totalCols);
    std::vector<Col> resolvedCols(totalCols);
    std::vector<std::shared_ptr<const void>> pins;
    pins.reserve(totalCols);
    for (U32 s = 0u; s < numStages; ++s) {
        for (U32 c = 0u; c < builds[s].num_cols; ++c) {
            if (!pinAndBuildColDesc(builds[s].cols[c], s, builds[s].row_count,
                                    colDescs[bbase[s] + c], resolvedCols[bbase[s] + c], pins)) {
                return 1;
            }
        }
    }
    for (U32 c = 0u; c < probe->num_cols; ++c) {
        if (!pinAndBuildColDesc(probe->cols[c], numStages, probe->row_count,
                                colDescs[bbase[numStages] + c], resolvedCols[bbase[numStages] + c], pins)) {
            return 1;
        }
    }

    // Build stage descriptors & check key types
    std::vector<ZmStageDesc> stageDescs(numStages);
    std::vector<ZmBuf> stHeads(numStages), stLinks(numStages), stTag(numStages), stBloom(numStages);
    std::vector<size_t> stBloomBytes(numStages, 0u);
    ZmBuf rightMatchedBuf;
    for (U32 s = 0u; s < numStages; ++s) {
        const auto &sp = stagePlans[s];
        auto &sd = stageDescs[s];
        sd = {};
        sd.builds = U32(builds[s].row_count);
        sd.stride = sp.num_keys;
        sd.kind = U32(sp.join_kind);
        sd.nullSafe = sp.is_not_distinct_from_mask;
        for (U32 k = 0u; k < sp.num_keys; ++k) {
            if (sp.keys[k].is_not_distinct_from) sd.nullSafe |= (1u << k);
            U32 bi = sp.keys[k].build_col_idx;
            if (bi >= builds[s].num_cols) return 1;
            U32 bc = bbase[s] + bi;
            U32 rawPi = sp.keys[k].probe_col_idx;
            U32 pc = 0u;
            if (rawPi < probe->num_cols) {
                pc = bbase[numStages] + rawPi;
            } else {
                U32 bOff = rawPi - probe->num_cols;
                if (bOff >= bbase[s]) return 1;
                pc = bOff;
            }
            if (colDescs[bc].dtype != colDescs[pc].dtype) return 1;
            if (colDescs[bc].dtype == TENZZA_DTYPE_I128) return 1;
            sd.bCol[k] = bc;
            sd.pCol[k] = pc;
        }
        const bool isSemiAnti = (sd.kind == TENZZA_JOIN_SEMI || sd.kind == TENZZA_JOIN_ANTI);
        sd.useDedup = (isSemiAnti && sd.builds > 0u && sd.builds <= (1u << 22)) ? 1u : 0u;
        const U64 slots = std::bit_ceil(std::max<U64>(16ull, U64(sd.builds) * (sd.useDedup ? 4ull : 2ull)));
        if (slots > (1ull << 24)) return 1;
        sd.bucketMask = U32(slots - 1ull);
        if (!stHeads[s].alloc(size_t(slots) * 4u) ||
            (!sd.useDedup && !stLinks[s].alloc(std::max<size_t>(16u, size_t(sd.builds) * 4u))) ||
            !stTag[s].alloc(std::max<size_t>(16u, size_t(sd.useDedup ? slots : sd.builds) * 4u))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        if (!m8::resolveSpan(stHeads[s].ptr, size_t(slots) * 4u, sd.headsAddr)) return 1;
        if (!sd.useDedup && !m8::resolveSpan(stLinks[s].ptr, std::max<size_t>(16u, size_t(sd.builds) * 4u), sd.linksAddr)) return 1;
        if (!m8::resolveSpan(stTag[s].ptr, std::max<size_t>(16u, size_t(sd.useDedup ? slots : sd.builds) * 4u), sd.bTagAddr)) return 1;
        if (isRightOuter && s == 0u && sd.builds > 0u) {
            if (!rightMatchedBuf.alloc(size_t(sd.builds) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (!m8::resolveSpan(rightMatchedBuf.ptr, size_t(sd.builds) * 4u, sd.bMatchedAddr)) return 1;
        }
        if (sd.builds >= 1u && sd.builds <= 4194304u && probe->row_count >= 262144ull) {
            const U32 bBits = (sd.builds <= 4096u) ? 32768u
                              : ((sd.builds <= 32768u) ? 262144u
                                 : ((sd.builds <= 262144u) ? 2097152u : 8388608u));
            stBloomBytes[s] = size_t(bBits >> 3u);
            if (!stBloom[s].alloc(stBloomBytes[s])) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (!m8::resolveSpan(stBloom[s].ptr, stBloomBytes[s], sd.bloomAddr)) return 1;
            sd.bloomMask = bBits - 1u;
        }
    }

    // Collect inline VM programs (residual + key exprs + agg exprs)
    std::vector<ZmVmParams> progs;
    auto pushProg = [&](const TenzzaExprProgramDesc *p, U32 &outIdx) -> bool {
        if (!isSupportedVmExpr(p, totalCols)) return false;
        outIdx = U32(progs.size());
        ZmVmParams vp{};
        vp.program = *p;
        vp.output = U32(p->output_dtype);
        progs.push_back(vp);
        return true;
    };

    ZmCfg cfg{};
    cfg.probes = U32(probe->row_count);
    cfg.numStages = numStages;
    cfg.numKeys = aggPlan->num_keys;
    cfg.numAggs = aggPlan->num_aggs;
    cfg.residualExprIdx = 0xFFFFFFFFu;
    if (aggPlan->d_global_filter_bitmask_or_null && cfg.probes > 0u) {
        if (!m8::resolveSpan(aggPlan->d_global_filter_bitmask_or_null,
                             ((size_t(cfg.probes) + 63u) / 64u) * 8u, cfg.globalMask)) {
            return 1;
        }
        cfg.flags |= 4u;
    }
    if (stagePlans[numStages - 1u].residual_expr_or_null) {
        if (!pushProg(stagePlans[numStages - 1u].residual_expr_or_null, cfg.residualExprIdx)) return 1;
    }

    // Analyze group keys & choose mode (0=ungrouped, 1=packed32, 2=single_table_rep)
    bool canPack32 = (cfg.numKeys > 0u);
    U32 packedBits = 0u;
    bool hasVarcharKey = false;
    int singleKeyTable = -2; // -2=unset, -1=multi-table, >=0=owning table
    auto noteKeyTable = [&](int t) {
        if (singleKeyTable == -2) singleKeyTable = t;
        else if (singleKeyTable != t) singleKeyTable = -1;
    };
    std::vector<bool> canonDictKey(cfg.numKeys, false);
    std::vector<Col> origKeyCols(cfg.numKeys);

    for (U32 k = 0u; k < cfg.numKeys; ++k) {
        const auto &ks = aggPlan->keys[k];
        auto &dk = cfg.keys[k];
        dk = {};
        dk.exprIdx = 0xFFFFFFFFu;
        if (!aggOut->out_key_cols) return 1;
        const Col &ok = aggOut->out_key_cols[k];
        dk.outDtype = U32(ok.dtype);

        if (ks.is_expr && ks.expr_program_or_null) {
            if (!pushProg(ks.expr_program_or_null, dk.exprIdx)) return 1;
            dk.dtype = U32(ks.expr_program_or_null->output_dtype);
            if (dk.dtype == TENZZA_DTYPE_VARCHAR || dk.dtype == TENZZA_DTYPE_I128) return 1;
            for (U32 pc = 0u; pc < ks.expr_program_or_null->num_instructions; ++pc) {
                const auto &ins = ks.expr_program_or_null->instructions[pc];
                if (ins.opcode == TENZZA_EOP_COLUMN) noteKeyTable(int(colDescs[ins.src0_reg].tableIdx));
            }
        } else {
            if (ks.col_idx >= totalCols) return 1;
            dk.colIdx = ks.col_idx;
            dk.dtype = colDescs[ks.col_idx].dtype;
            dk.tableIdx = colDescs[ks.col_idx].tableIdx;
            noteKeyTable(int(dk.tableIdx));
            if (dk.dtype == TENZZA_DTYPE_I128) return 1;
            if (dk.dtype == TENZZA_DTYPE_VARCHAR) {
                const Col &rc = resolvedCols[ks.col_idx];
                if (rc.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                    rc.dict_is_canonical && !rc.d_dict_valid_bits && rc.d_dict_codes &&
                    !colDescs[ks.col_idx].indexedIds) {
                    canonDictKey[k] = true;
                    origKeyCols[k] = rc;
                    colDescs[ks.col_idx].data = colDescs[ks.col_idx].codes;
                    colDescs[ks.col_idx].dtype = TENZZA_DTYPE_U32;
                    colDescs[ks.col_idx].isDict = 0u;
                    dk.dtype = TENZZA_DTYPE_U32;
                    dk.outDtype = TENZZA_DTYPE_U32;
                } else {
                    hasVarcharKey = true;
                    canPack32 = false;
                }
            }
        }
        if (canPack32) {
            U32 bw = keyPackedWidth(int(dk.dtype));
            if (cfg.numKeys == 1u && (dk.dtype == TENZZA_DTYPE_I64 || dk.dtype == TENZZA_DTYPE_U64)) {
                dk.bitWidth = 33u;
                packedBits = 32u;
            } else if (bw == 0u || bw > 32u) {
                canPack32 = false;
            } else if (cfg.numKeys == 1u) {
                dk.bitWidth = bw;
                packedBits = (bw == 32u) ? 32u : (bw + 1u);
            } else {
                if (bw == 32u || packedBits + bw + 1u > 31u) canPack32 = false;
                else {
                    dk.bitWidth = bw;
                    packedBits += bw + 1u;
                }
            }
        }
    }

    if (cfg.numKeys == 0u) {
        cfg.mode = 0u;
    } else if (canPack32) {
        cfg.mode = 1u;
    } else if (singleKeyTable >= 0) {
        cfg.mode = 2u;
        cfg.keyTableIdx = U32(singleKeyTable);
    } else {
        // Multi-table wide keys -> handled cleanly by zero-re-exec fallback!
        return 1;
    }

    // Configure aggs
    U32 accWords = 0u;
    std::vector<bool> isAvgAgg(cfg.numAggs, false);
    for (U32 a = 0u; a < cfg.numAggs; ++a) {
        const auto &as = aggPlan->aggs[a];
        if (as.has_filter_mask && as.d_filter_bitmask_or_null) return 1;
        auto &da = cfg.aggs[a];
        da = {};
        da.exprIdx = 0xFFFFFFFFu;
        int inDt = TENZZA_DTYPE_I64;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (as.has_expr_input && as.expr_input_or_null) {
                if (!pushProg(as.expr_input_or_null, da.exprIdx)) return 1;
                inDt = as.expr_input_or_null->output_dtype;
            } else {
                if (as.value_col_idx >= totalCols) return 1;
                da.colIdx = as.value_col_idx;
                inDt = int(colDescs[as.value_col_idx].dtype);
            }
        }
        const Col &dst = aggOut->out_agg_cols[a];
        if (dst.storage_kind != TENZZA_STORAGE_FLAT || !dst.d_data) return 1;
        if (!mapAggOp(as.agg_op, inDt, dst.dtype, da.op, da.checked)) return 1;
        // Grouped mode uses lock-free integer atomics (delegate float SUM/AVG in grouped mode to zero-re-exec fallback)
        if (cfg.mode != 0u && (da.op == 3u || ((da.op == 2u || da.op == 4u) &&
            (inDt == TENZZA_DTYPE_F32 || inDt == TENZZA_DTYPE_F64)))) {
            return 1;
        }
        if (da.op == 5u) cfg.flags |= 1u;
        if (da.op == 6u) cfg.flags |= 2u;
        if (da.op == 4u) isAvgAgg[a] = true;
        da.inDtype = U32(inDt);
        da.outDtype = U32(dst.dtype);
        da.accOff = accWords;
        accWords += 6u; // w0,w1,w2,w3,cntLo,cntHi (8-byte aligned!)
    }
    cfg.accWords = accWords;
    // Enable 64-slot threadgroup SMEM aggregator for mode==1 when <=4 integer COUNT/SUM/AVG aggs (0 global atomic contention!)
    if (cfg.mode == 1u && cfg.numAggs <= 4u) {
        bool smemOk = true;
        for (U32 a = 0u; a < cfg.numAggs; ++a) {
            const auto &da = cfg.aggs[a];
            if (da.op > 4u || da.op == 3u || da.checked != 0u ||
                da.inDtype == TENZZA_DTYPE_F32 || da.inDtype == TENZZA_DTYPE_F64) {
                smemOk = false;
                break;
            }
        }
        if (smemOk) cfg.flags |= 8u;
    }

    // Upload descriptors & programs
    ZmBuf colDescBuf, stageDescBuf, progBuf, buildStatusBuf;
    if (!colDescBuf.alloc(colDescs.size() * sizeof(ZmColDesc)) ||
        !stageDescBuf.alloc(stageDescs.size() * sizeof(ZmStageDesc)) ||
        !progBuf.alloc(std::max<size_t>(1u, progs.size()) * sizeof(ZmVmParams)) ||
        !buildStatusBuf.alloc(16u)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    std::memcpy(colDescBuf.ptr, colDescs.data(), colDescs.size() * sizeof(ZmColDesc));
    std::memcpy(stageDescBuf.ptr, stageDescs.data(), stageDescs.size() * sizeof(ZmStageDesc));
    if (!progs.empty()) std::memcpy(progBuf.ptr, progs.data(), progs.size() * sizeof(ZmVmParams));

    // Build all stage hash tables in ONE batch (ZERO intermediate flushes!)
    bool anyDedup = false;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(buildStatusBuf.ptr, 16u)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        for (U32 s = 0u; s < numStages; ++s) {
            const auto &sd = stageDescs[s];
            const size_t slots = size_t(sd.bucketMask) + 1u;
            if (sd.useDedup) anyDedup = true;
            if (!m8::fillZero(stHeads[s].ptr, slots * 4u) ||
                !m8::fillZero(stTag[s].ptr, std::max<size_t>(16u, size_t(sd.useDedup ? slots : sd.builds) * 4u))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (stBloomBytes[s] > 0u && !m8::fillZero(stBloom[s].ptr, stBloomBytes[s])) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (sd.builds > 0u) {
                if (!m8::dispatch("zm_stage_build", sd.builds,
                                  {colDescBuf.ptr, stageDescBuf.ptr, buildStatusBuf.ptr},
                                  &s, sizeof(s))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }

    // Choose initial HT size for grouped mode (mode 1 or 2)
    U64 htCap = 1ull;
    if (cfg.mode != 0u) {
        U64 guess = aggPlan->ndv_hint ? aggPlan->ndv_hint : std::min<U64>(std::max<U64>(cfg.probes, 256ull), 16384ull);
        if (cfg.mode == 2u && cfg.keyTableIdx == 0u && numStages == 1u &&
            stageDescs[0].kind == 0u && stageDescs[0].builds > 0u) {
            guess = std::min<U64>(guess, U64(stageDescs[0].builds));
        }
        if (guess > 262144ull) {
            htCap = (numStages == 1u && stageDescs[0].builds >= 32768u) ? 262144ull : 65536ull;
        } else {
            htCap = std::clamp<U64>(std::bit_ceil(guess * 2ull), 256ull, 1ull << 21);
        }
    }

    ZmBuf htKeyOrPair, htTag, htAcc, sentUsed, overflowBuf, errBuf, groupCntBuf;
    if (!sentUsed.alloc(16u) || !overflowBuf.alloc(4u) || !errBuf.alloc(16u) || !groupCntBuf.alloc(4u)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    const U32 probeBlocks = std::min<U32>(512u, std::max<U32>(1u, (cfg.probes + 2047u) / 2048u));
    cfg.numBlocks = probeBlocks;
    bool built = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        cfg.htCap = U32(htCap);
        const size_t totalSlots = (cfg.mode == 0u) ? size_t(probeBlocks) : (size_t(htCap) + 2u);
        if (!htAcc.alloc(totalSlots * size_t(accWords) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        if (cfg.mode != 0u) {
            if (!htKeyOrPair.alloc(size_t(htCap) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (cfg.mode == 2u && !htTag.alloc(size_t(htCap) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        } else {
            if (!htKeyOrPair.alloc(16u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        {
            m8::BatchScope batch;
            if (!m8::fillZero(htAcc.ptr, totalSlots * size_t(accWords) * 4u) ||
                !m8::fillZero(sentUsed.ptr, 16u) || !m8::fillZero(overflowBuf.ptr, 4u) ||
                !m8::fillZero(errBuf.ptr, 16u) || !m8::fillZero(groupCntBuf.ptr, 4u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (cfg.mode == 1u) {
                U32 cap32 = U32(htCap);
                if (!m8::dispatch("zm_init_keys32", cap32, {htKeyOrPair.ptr}, &cap32, sizeof(cap32))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            } else if (cfg.mode == 2u) {
                if (!m8::fillZero(htKeyOrPair.ptr, size_t(htCap) * 4u) ||
                    !m8::fillZero(htTag.ptr, size_t(htCap) * 4u)) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (cfg.mode != 0u && (cfg.flags & 1u)) {
                if (!m8::dispatch("zm_init_minmax", U32(totalSlots), {htAcc.ptr}, &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (isRightOuter && stageDescs[0].builds > 0u) {
                if (!m8::fillZero(rightMatchedBuf.ptr, size_t(stageDescs[0].builds) * 4u)) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (cfg.probes > 0u) {
                const bool useFastS1 = (numStages == 1u) && progs.empty() &&
                                       (stageDescs[0].kind == 0u) &&
                                       (cfg.mode == 1u || cfg.mode == 2u);
                const char *probeKernel = useFastS1 ? "zm_probe_agg_s1" : "zm_probe_agg";
                if (!m8::dispatchGroups(probeKernel, probeBlocks, 256u,
                                        {colDescBuf.ptr, stageDescBuf.ptr, progBuf.ptr,
                                         htKeyOrPair.ptr, cfg.mode == 2u ? htTag.ptr : htKeyOrPair.ptr,
                                         htAcc.ptr, sentUsed.ptr, overflowBuf.ptr, errBuf.ptr},
                                        &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (isRightOuter && stageDescs[0].builds > 0u) {
                const U32 rightBlocks = std::min<U32>(512u, std::max<U32>(1u, (stageDescs[0].builds + 255u) / 256u));
                if (!m8::dispatchGroups("zm_right_unmatched_agg", rightBlocks, 256u,
                                        {colDescBuf.ptr, stageDescBuf.ptr, progBuf.ptr,
                                         htKeyOrPair.ptr, cfg.mode == 2u ? htTag.ptr : htKeyOrPair.ptr,
                                         htAcc.ptr, sentUsed.ptr, overflowBuf.ptr, errBuf.ptr},
                                        &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (cfg.mode != 0u) {
                U32 cntSlots = U32(htCap) + ((cfg.mode == 1u) ? 2u : 0u);
                if (!m8::dispatch("zm_count_groups", cntSlots,
                                  {htKeyOrPair.ptr, sentUsed.ptr, groupCntBuf.ptr},
                                  &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (anyDedup && buildStatusBuf.u32()[2] != 0u) return 1;
        if (*errBuf.u32() != 0u) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
        const U32 ovfVal = *overflowBuf.u32();
        if (cfg.mode == 0u || ovfVal == 0u) {
            built = true;
            break;
        }
        if ((ovfVal & 2u) != 0u) {
            if (singleKeyTable >= 0) {
                cfg.mode = 2u;
                cfg.keyTableIdx = U32(singleKeyTable);
                cfg.keys[0].bitWidth = 0u;
                continue;
            }
            return 1;
        }
        if (htCap >= (1ull << 21)) return 1;
        htCap = std::min<U64>(htCap * 4ull, 1ull << 21);
    }
    if (!built) return 1;

    // Mode 0 (ungrouped): finalize per-TG partials directly on UMA host (<=512 partials -> 0.005 ms, ZERO extra flush!)
    if (cfg.mode == 0u) {
        aggOut->out_num_groups = 1ull;
        aggOut->executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        if (joinOut) {
            joinOut->out_match_count = U64(errBuf.u32()[1]) | (U64(errBuf.u32()[2]) << 32u);
            joinOut->executed_variant = (stagePlans[0].variant_hint != TENZZA_JOIN_VARIANT_AUTO)
                                            ? stagePlans[0].variant_hint
                                            : ((numStages == 1u && builds[0].row_count <= 4096u)
                                                   ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                   : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);
        }
        if (aggOut->capacity_groups == 0ull) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        const U32 *parts = htAcc.u32();
        for (U32 a = 0u; a < cfg.numAggs; ++a) {
            const auto &ad = cfg.aggs[a];
            auto &oa = aggOut->out_agg_cols[a];
            const bool isF64 = (ad.op == 3u) || ((ad.op == 2u || ad.op == 4u) &&
                               (ad.inDtype == TENZZA_DTYPE_F32 || ad.inDtype == TENZZA_DTYPE_F64));
            __int128 sum128 = 0;
            double sumF64 = 0.0;
            U64 mmOrd = 0ull;
            U64 totalCnt = 0ull;
            for (U32 b = 0u; b < probeBlocks; ++b) {
                const U32 *ap = parts + size_t(b) * accWords + ad.accOff;
                U64 cnt = U64(ap[4]) | (U64(ap[5]) << 32u);
                if (cnt == 0ull) continue;
                U64 lo = U64(ap[0]) | (U64(ap[1]) << 32u);
                U64 hi = U64(ap[2]) | (U64(ap[3]) << 32u);
                if (ad.op == 0u || ad.op == 1u) {
                    totalCnt += cnt;
                } else if (isF64) {
                    double pv = 0.0;
                    std::memcpy(&pv, &lo, 8u);
                    sumF64 += pv;
                    totalCnt += cnt;
                } else if (ad.op == 5u || ad.op == 6u) {
                    if (totalCnt == 0ull) mmOrd = lo;
                    else mmOrd = (ad.op == 5u) ? std::min(mmOrd, lo) : std::max(mmOrd, lo);
                    totalCnt += cnt;
                } else {
                    unsigned __int128 v = (static_cast<unsigned __int128>(hi) << 64u) | lo;
                    __int128 sv = static_cast<__int128>(v);
                    if (ad.checked && ((sv > 0 && sum128 > (static_cast<__int128>(~static_cast<unsigned __int128>(0) >> 1) - sv)) ||
                                       (sv < 0 && sum128 < (-static_cast<__int128>(~static_cast<unsigned __int128>(0) >> 1) - 1 - sv)))) {
                        return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
                    }
                    sum128 += sv;
                    totalCnt += cnt;
                }
            }
            if (oa.d_valid_bits) oa.d_valid_bits[0] = 0ull;
            oa.row_count = 1ull;
            if (ad.op == 0u || ad.op == 1u) {
                std::memcpy(oa.d_data, &totalCnt, 8u);
                if (oa.d_valid_bits) oa.d_valid_bits[0] = 1ull;
                oa.has_nulls = 0u;
                continue;
            }
            if (totalCnt == 0ull) {
                std::memset(oa.d_data, 0, kElemW[oa.dtype]);
                oa.has_nulls = 1u;
                continue;
            }
            if (oa.d_valid_bits) oa.d_valid_bits[0] = 1ull;
            oa.has_nulls = 0u;
            if (ad.op == 2u) {
                if (isF64) std::memcpy(oa.d_data, &sumF64, 8u);
                else if (oa.dtype == TENZZA_DTYPE_I128) std::memcpy(oa.d_data, &sum128, 16u);
                else { U64 lo = static_cast<U64>(sum128); std::memcpy(oa.d_data, &lo, 8u); }
            } else if (ad.op == 3u) {
                std::memcpy(oa.d_data, &sumF64, 8u);
            } else if (ad.op == 4u) {
                double sf = isF64 ? sumF64 : static_cast<double>(sum128);
                double avg = sf / static_cast<double>(totalCnt);
                std::memcpy(oa.d_data, &avg, 8u);
                ZmBuf av;
                if (av.alloc(16u)) {
                    auto *p = static_cast<U64 *>(av.ptr);
                    std::memcpy(&p[0], &sf, 8u);
                    p[1] = totalCnt;
                    void *old = m8::exchangeAverage(oa.d_data, av.release());
                    if (old) tenzza_device_free(old, 0);
                }
            } else if (ad.op == 5u || ad.op == 6u) {
                U64 raw = mmOrd;
                if (ad.inDtype <= TENZZA_DTYPE_I64) raw ^= 0x8000000000000000ull;
                else if (ad.inDtype == TENZZA_DTYPE_F32) {
                    U32 u = U32(mmOrd);
                    raw = (u == 0x80000000u) ? 0ull : (u == 0xFFFFFFFFu) ? 0x7FC00000ull
                        : U64((u < 0x80000000u) ? (0x80000000u | (0x7FFFFFFFu - u)) : (u - 0x80000000u));
                } else if (ad.inDtype == TENZZA_DTYPE_F64) {
                    raw = (mmOrd == 0x8000000000000000ull) ? 0ull : (mmOrd == 0xFFFFFFFFFFFFFFFFull) ? 0x7FF8000000000000ull
                        : ((mmOrd < 0x8000000000000000ull) ? (0x8000000000000000ull | (0x7FFFFFFFFFFFFFFFull - mmOrd)) : (mmOrd - 0x8000000000000000ull));
                }
                std::memcpy(oa.d_data, &raw, kElemW[oa.dtype]);
            }
        }
        return TENZZA_JOIN_OK;
    }

    const U32 gCount = (cfg.mode == 0u) ? 1u : *groupCntBuf.u32();
    aggOut->out_num_groups = gCount;
    aggOut->executed_variant = (cfg.mode == 0u) ? TENZZA_AGG_VARIANT_A0_TREE_RLE : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    if (joinOut) {
        joinOut->out_match_count = U64(errBuf.u32()[1]) | (U64(errBuf.u32()[2]) << 32u);
        joinOut->executed_variant = (stagePlans[0].variant_hint != TENZZA_JOIN_VARIANT_AUTO)
                                        ? stagePlans[0].variant_hint
                                        : ((numStages == 1u && builds[0].row_count <= 4096u)
                                               ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                               : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);
    }
    if (gCount > aggOut->capacity_groups) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    if (gCount == 0u) {
        for (U32 k = 0u; aggOut->out_key_cols && k < cfg.numKeys; ++k) aggOut->out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < cfg.numAggs; ++a) aggOut->out_agg_cols[a].row_count = 0ull;
        return TENZZA_JOIN_OK;
    }

    // Bind output addresses & compact directly into caller's buffers
    cfg.capGroups = gCount;
    const size_t gMaskBytes = ((size_t(gCount) + 63u) / 64u) * 8u;
    std::vector<ZmBuf> dictCodeBufs(cfg.numKeys), dictValidBufs(cfg.numKeys);
    std::vector<ZmBuf> avgBufs(cfg.numAggs);
    ZmBuf outCursorBuf, repRowsBuf;
    if (!outCursorBuf.alloc(4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    if (hasVarcharKey && !repRowsBuf.alloc(size_t(cfg.numKeys) * size_t(gCount) * 4u)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    for (U32 k = 0u; k < cfg.numKeys; ++k) {
        if (canonDictKey[k]) {
            if (!dictCodeBufs[k].alloc(size_t(gCount) * 4u) ||
                !dictValidBufs[k].alloc(gMaskBytes)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (!m8::resolveSpan(dictCodeBufs[k].ptr, size_t(gCount) * 4u, cfg.outKeyData[k]) ||
                !m8::resolveSpan(dictValidBufs[k].ptr, gMaskBytes, cfg.outKeyValid[k])) return 1;
        } else if (cfg.keys[k].dtype != TENZZA_DTYPE_VARCHAR) {
            auto &ok = aggOut->out_key_cols[k];
            if (!m8::resolveSpan(ok.d_data, 1u, cfg.outKeyData[k])) return 1;
            if (ok.d_valid_bits && !m8::resolveSpan(ok.d_valid_bits, gMaskBytes, cfg.outKeyValid[k])) return 1;
        }
    }
    for (U32 a = 0u; a < cfg.numAggs; ++a) {
        auto &oa = aggOut->out_agg_cols[a];
        if (!m8::resolveSpan(oa.d_data, 1u, cfg.aggs[a].outData)) return 1;
        if (oa.d_valid_bits && !m8::resolveSpan(oa.d_valid_bits, gMaskBytes, cfg.aggs[a].outValid)) return 1;
        if (isAvgAgg[a]) {
            if (!avgBufs[a].alloc(size_t(gCount) * 16u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (!m8::resolveSpan(avgBufs[a].ptr, size_t(gCount) * 16u, cfg.aggs[a].outAvg)) return 1;
        }
    }

    {
        m8::BatchScope batch;
        if (!m8::fillZero(outCursorBuf.ptr, 4u)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        for (U32 k = 0u; k < cfg.numKeys; ++k) {
            if (canonDictKey[k]) {
                if (!m8::fillZero(dictValidBufs[k].ptr, gMaskBytes)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            } else if (cfg.keys[k].dtype != TENZZA_DTYPE_VARCHAR && aggOut->out_key_cols[k].d_valid_bits) {
                if (!m8::fillZero(aggOut->out_key_cols[k].d_valid_bits, gMaskBytes)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        for (U32 a = 0u; a < cfg.numAggs; ++a) {
            if (aggOut->out_agg_cols[a].d_valid_bits &&
                !m8::fillZero(aggOut->out_agg_cols[a].d_valid_bits, gMaskBytes)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        for (const auto &rc : resolvedCols) {
            U64 tmpAddr = 0ull;
            if (rc.d_data) m8::resolveSpan(rc.d_data, 1u, tmpAddr);
            if (rc.d_valid_bits) m8::resolveSpan(rc.d_valid_bits, 1u, tmpAddr);
            if (rc.d_offs) m8::resolveSpan(rc.d_offs, 1u, tmpAddr);
            if (rc.d_lens) m8::resolveSpan(rc.d_lens, 1u, tmpAddr);
            if (rc.d_dict_codes) m8::resolveSpan(rc.d_dict_codes, 1u, tmpAddr);
            if (rc.d_dict_valid_bits) m8::resolveSpan(rc.d_dict_valid_bits, 1u, tmpAddr);
            if (rc.d_indexed_row_ids) m8::resolveSpan(rc.d_indexed_row_ids, 1u, tmpAddr);
        }
        const U32 compactSlots = (cfg.mode == 0u) ? 1u : (U32(htCap) + ((cfg.mode == 1u) ? 2u : 0u));
        if (!m8::dispatch("zm_compact_out", compactSlots,
                          {colDescBuf.ptr, progBuf.ptr, htKeyOrPair.ptr, htAcc.ptr,
                           sentUsed.ptr, outCursorBuf.ptr, hasVarcharKey ? repRowsBuf.ptr : outCursorBuf.ptr},
                          &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }

    // Materialize canonical dict keys and VARCHAR keys (if any) via tenzza_prim_gather
    for (U32 k = 0u; k < cfg.numKeys; ++k) {
        auto &ok = aggOut->out_key_cols[k];
        if (canonDictKey[k]) {
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            const auto *codes = dictCodeBufs[k].u32();
            const auto *vbits = static_cast<const U64 *>(dictValidBufs[k].ptr);
            ZmBuf gatherIds;
            if (!gatherIds.alloc(size_t(gCount) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            auto *gids = gatherIds.i32();
            for (U32 g = 0u; g < gCount; ++g) {
                bool v = ((vbits[g >> 6u] >> (g & 63u)) & 1ull) != 0ull;
                gids[g] = v ? int32_t(codes[g]) : -1;
            }
            Col dictFlat{};
            dictFlat.dtype = TENZZA_DTYPE_VARCHAR;
            dictFlat.storage_kind = TENZZA_STORAGE_FLAT;
            dictFlat.row_count = origKeyCols[k].dict_cardinality;
            dictFlat.byte_count = origKeyCols[k].byte_count;
            dictFlat.d_data = origKeyCols[k].d_data;
            dictFlat.d_offs = origKeyCols[k].d_offs;
            dictFlat.d_lens = origKeyCols[k].d_lens;
            int gr = tenzza_prim_gather(&dictFlat, gids, gCount, 1, &ok, 0);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            if (gr) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        } else if (cfg.keys[k].dtype == TENZZA_DTYPE_VARCHAR) {
            const Col &srcBase = resolvedCols[cfg.keys[k].colIdx];
            const int32_t *gids = repRowsBuf.i32() + size_t(k) * size_t(gCount);
            int gr = tenzza_prim_gather(&srcBase, gids, gCount, 1, &ok, 0);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            if (gr) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        } else {
            ok.row_count = gCount;
            ok.has_nulls = (ok.d_valid_bits != nullptr) ? 1u : 0u;
        }
    }

    for (U32 a = 0u; a < cfg.numAggs; ++a) {
        auto &oa = aggOut->out_agg_cols[a];
        if (isAvgAgg[a] && avgBufs[a].ptr) {
            void *old = m8::exchangeAverage(oa.d_data, avgBufs[a].release());
            if (old) tenzza_device_free(old, 0);
        }
        oa.row_count = gCount;
        oa.has_nulls = (oa.d_valid_bits != nullptr && cfg.aggs[a].op >= 2u) ? 1u : 0u;
    }
    return TENZZA_JOIN_OK;
}

// Zero-re-execution fallback: runs join stages directly on the ALREADY-EVALUATED tables,
// gathers ONLY columns referenced by residual/agg, and calls tenzza_agg_eval!
// Eliminates redundant child subtree re-execution in ops_join_agg.cpp!
int fallbackJoinThenAgg(const Table *builds, U32 numStages, const Table *probe,
                        const JoinPlan *stagePlans, JoinRes *joinOut,
                        const AggPlan *aggPlan, AggRes *aggOut) {
    if (numStages == 0u || numStages > 8u || !aggPlan || !aggOut) return TENZZA_JOIN_ERR_UNSUPPORTED;
    for (U32 s = 0u; s < numStages; ++s) {
        if (stagePlans[s].join_kind == TENZZA_JOIN_MARK) return TENZZA_JOIN_ERR_UNSUPPORTED;
    }

    // Track per-table row IDs for surviving rows: tableIds[0..S-1] for build tables, tableIds[S] for probe
    std::vector<ZmBuf> tableIds(numStages + 1u);
    std::vector<uint8_t> tableHasNullId(numStages + 1u, 0u);
    U64 curRows = probe->row_count;
    bool probeIsIdentity = true;

    // Apply probe global filter bitmask first if present (shrinks intermediate join size!)
    if (aggPlan->d_global_filter_bitmask_or_null && curRows > 0ull) {
        if (!tableIds[numStages].alloc(size_t(curRows) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        U64 surv = 0ull;
        if (tenzza_prim_select_nonzero(nullptr, aggPlan->d_global_filter_bitmask_or_null, curRows,
                                       tableIds[numStages].u32(), &surv, 0)) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        curRows = surv;
        probeIsIdentity = false;
    }

    U32 bbase[9]{};
    for (U32 s = 0u; s < numStages; ++s) bbase[s + 1u] = bbase[s] + builds[s].num_cols;
    const U32 totalCols = bbase[numStages] + probe->num_cols;

    auto gatherCol = [](const Col &origSrc, const int32_t *ids, U64 n, uint8_t allowNull,
                        std::deque<ZmBuf> &pool, Col &dst) -> int {
        dst = {};
        dst.dtype = origSrc.dtype;
        dst.storage_kind = TENZZA_STORAGE_FLAT;
        dst.row_count = n;
        if (n == 0ull) return 0;
        Col src = origSrc;
        const int32_t *effIds = ids;
        uint8_t effAllowNull = allowNull;
        if (src.d_indexed_row_ids != nullptr) {
            if (effIds == nullptr) {
                effIds = src.d_indexed_row_ids;
                effAllowNull = src.indexed_allow_null_sentinel;
            } else {
                pool.emplace_back(); ZmBuf &compIds = pool.back();
                if (!compIds.alloc(size_t(n) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                if (tenzza_prim_compose_row_ids(src.d_indexed_row_ids, src.row_count, effIds, n,
                                                effAllowNull, compIds.i32(), 0)) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                effIds = compIds.i32();
                effAllowNull = (effAllowNull || src.indexed_allow_null_sentinel) ? 1u : 0u;
            }
            src.d_indexed_row_ids = nullptr;
            if (src.storage_kind == TENZZA_STORAGE_FLAT && src.store_table_rows > src.row_count) {
                src.row_count = src.store_table_rows;
            }
        }
        const size_t vBytes = ((size_t(n) + 63u) / 64u) * 8u;
        if (src.dtype == TENZZA_DTYPE_VARCHAR) {
            pool.emplace_back(); ZmBuf &bOffs = pool.back();
            pool.emplace_back(); ZmBuf &bLens = pool.back();
            pool.emplace_back(); ZmBuf &bVal = pool.back();
            if (!bOffs.alloc((size_t(n) + 1u) * 4u) || !bLens.alloc(size_t(n) * 4u) || !bVal.alloc(vBytes)) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            dst.d_offs = bOffs.u32();
            dst.d_lens = bLens.u32();
            dst.d_valid_bits = static_cast<U64 *>(bVal.ptr);
            if (tenzza_prim_gather(&src, effIds, n, effAllowNull, &dst, 0)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            if (dst.byte_count > 0ull) {
                pool.emplace_back(); ZmBuf &bData = pool.back();
                if (!bData.alloc(size_t(dst.byte_count))) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                dst.d_data = bData.ptr;
                if (tenzza_prim_gather(&src, effIds, n, effAllowNull, &dst, 0)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        } else {
            size_t w = (src.dtype >= 0 && src.dtype <= TENZZA_DTYPE_I128) ? kElemW[src.dtype] : 0u;
            if (!w) return TENZZA_JOIN_ERR_UNSUPPORTED;
            pool.emplace_back(); ZmBuf &bData = pool.back();
            if (!bData.alloc(size_t(n) * w)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            dst.d_data = bData.ptr;
            if (src.d_valid_bits || effAllowNull) {
                pool.emplace_back(); ZmBuf &bVal = pool.back();
                if (!bVal.alloc(vBytes)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                dst.d_valid_bits = static_cast<U64 *>(bVal.ptr);
            }
            if (tenzza_prim_gather(&src, effIds, n, effAllowNull, &dst, 0)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        return 0;
    };

    // Execute stages 0..numStages-1
    for (U32 s = 0u; s < numStages && curRows > 0ull; ++s) {
        const auto &sp = stagePlans[s];
        std::deque<ZmBuf> tmpKeyPool;
        std::vector<Col> probeKeyCols(sp.num_keys);
        std::vector<TenzzaJoinKeySpec> remappedKeys(sp.num_keys);
        for (U32 k = 0u; k < sp.num_keys; ++k) {
            remappedKeys[k] = sp.keys[k];
            U32 rawPi = sp.keys[k].probe_col_idx;
            U32 ownerTbl = numStages;
            U32 ownerCol = rawPi;
            if (rawPi >= probe->num_cols) {
                U32 off = rawPi - probe->num_cols;
                ownerTbl = 0u;
                while (ownerTbl < s && off >= bbase[ownerTbl + 1u]) ++ownerTbl;
                ownerCol = off - bbase[ownerTbl];
            }
            const Col &srcCol = (ownerTbl == numStages) ? probe->cols[ownerCol] : builds[ownerTbl].cols[ownerCol];
            if (ownerTbl == numStages && probeIsIdentity) {
                probeKeyCols[k] = srcCol;
            } else {
                int gr = gatherCol(srcCol, tableIds[ownerTbl].i32(), curRows, tableHasNullId[ownerTbl],
                                   tmpKeyPool, probeKeyCols[k]);
                if (gr) return gr;
            }
            remappedKeys[k].probe_col_idx = k;
        }
        Table pTable{};
        pTable.cols = probeKeyCols.data();
        pTable.num_cols = sp.num_keys;
        pTable.row_count = curRows;

        JoinPlan jplan = sp;
        jplan.enable_zero_mat_agg_sink = 0u;
        jplan.chained_agg_plan_or_null = nullptr;
        jplan.residual_expr_or_null = nullptr;
        jplan.plan_flags &= ~(TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT |
                              TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT |
                              TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK);
        jplan.keys = remappedKeys.data();

        const bool isSemiAnti = (sp.join_kind == TENZZA_JOIN_SEMI || sp.join_kind == TENZZA_JOIN_ANTI);
        U64 cap = std::max<U64>(64ull, std::min<U64>(curRows * 2ull, curRows + 16777216ull));
        ZmBuf outP, outB;
        JoinRes jres{};
        for (int attempt = 0; attempt < 6; ++attempt) {
            if (!outP.alloc(size_t(cap) * 4u) || (!isSemiAnti && !outB.alloc(size_t(cap) * 4u))) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            jres = {};
            jres.capacity_pairs = cap;
            jres.d_probe_row_ids_out = outP.i32();
            jres.d_build_row_ids_out = isSemiAnti ? nullptr : outB.i32();
            int rc = tenzza_join_core_eval(&builds[s], &pTable, &jplan, &jres, 0);
            if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL && jres.out_match_count > cap) {
                cap = jres.out_match_count;
                continue;
            }
            if (rc != 0) return rc;
            break;
        }
        const U64 nextRows = jres.out_match_count;
        if (nextRows == 0ull) { curRows = 0ull; break; }

        // Remap all existing tableIds (0..s-1 and probe) through outP
        for (U32 t = 0u; t <= numStages; ++t) {
            if (t >= s && t < numStages) continue;
            if (t == numStages && probeIsIdentity) {
                tableIds[numStages] = std::move(outP);
                probeIsIdentity = false;
                break;
            }
            if (!tableIds[t].ptr) continue;
            ZmBuf remapped;
            if (!remapped.alloc(size_t(nextRows) * 4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            Col idSrc{}, idDst{};
            idSrc.dtype = idDst.dtype = TENZZA_DTYPE_I32;
            idSrc.row_count = curRows;
            idSrc.d_data = tableIds[t].ptr;
            idDst.row_count = nextRows;
            idDst.d_data = remapped.ptr;
            if (tenzza_prim_gather(&idSrc, outP.i32(), nextRows, 0, &idDst, 0)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            tableIds[t] = std::move(remapped);
        }
        if (isSemiAnti) {
            tableHasNullId[s] = 1u;
        } else {
            tableIds[s] = std::move(outB);
            tableHasNullId[s] = (sp.join_kind == TENZZA_JOIN_LEFT) ? 1u : 0u;
        }
        curRows = nextRows;
    }

    if (curRows == 0ull) {
        if (aggPlan->num_keys == 0u) {
            // Let tenzza_agg_eval emit the standard 1-row ungrouped empty result
            Table emptyTbl{};
            emptyTbl.row_count = 0ull;
            std::vector<Col> emptyCols(totalCols);
            for (U32 s = 0u; s < numStages; ++s) {
                for (U32 c = 0u; c < builds[s].num_cols; ++c) {
                    emptyCols[bbase[s] + c] = builds[s].cols[c];
                    emptyCols[bbase[s] + c].row_count = 0ull;
                    emptyCols[bbase[s] + c].d_indexed_row_ids = nullptr;
                }
            }
            for (U32 c = 0u; c < probe->num_cols; ++c) {
                emptyCols[bbase[numStages] + c] = probe->cols[c];
                emptyCols[bbase[numStages] + c].row_count = 0ull;
                emptyCols[bbase[numStages] + c].d_indexed_row_ids = nullptr;
            }
            emptyTbl.cols = emptyCols.data();
            emptyTbl.num_cols = totalCols;
            AggPlan cleanAgg = *aggPlan;
            cleanAgg.d_global_filter_bitmask_or_null = nullptr;
            int rc = tenzza_agg_eval(&emptyTbl, &cleanAgg, aggOut, 0);
            if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            return rc ? TENZZA_JOIN_ERR_KERNEL_LAUNCH : TENZZA_JOIN_OK;
        }
        aggOut->out_num_groups = 0ull;
        for (U32 k = 0u; aggOut->out_key_cols && k < aggPlan->num_keys; ++k) aggOut->out_key_cols[k].row_count = 0ull;
        for (U32 a = 0u; a < aggPlan->num_aggs; ++a) aggOut->out_agg_cols[a].row_count = 0ull;
        return TENZZA_JOIN_OK;
    }

    // Determine which combined columns are actually referenced by residual / agg_plan
    std::vector<uint8_t> needed(totalCols, 0u);
    auto markProg = [&](const TenzzaExprProgramDesc *p) {
        if (!p) return;
        for (U32 pc = 0u; pc < p->num_instructions; ++pc) {
            if (p->instructions[pc].opcode == TENZZA_EOP_COLUMN && p->instructions[pc].src0_reg < totalCols) {
                needed[p->instructions[pc].src0_reg] = 1u;
            }
        }
    };
    const TenzzaExprProgramDesc *resProg = stagePlans[numStages - 1u].residual_expr_or_null;
    markProg(resProg);
    for (U32 k = 0u; k < aggPlan->num_keys; ++k) {
        if (aggPlan->keys[k].is_expr) markProg(aggPlan->keys[k].expr_program_or_null);
        else if (aggPlan->keys[k].col_idx < totalCols) needed[aggPlan->keys[k].col_idx] = 1u;
    }
    for (U32 a = 0u; a < aggPlan->num_aggs; ++a) {
        if (aggPlan->aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (aggPlan->aggs[a].has_expr_input) markProg(aggPlan->aggs[a].expr_input_or_null);
        else if (aggPlan->aggs[a].value_col_idx < totalCols) needed[aggPlan->aggs[a].value_col_idx] = 1u;
    }

    std::deque<ZmBuf> colPool;
    ZmBuf dummyUnusedBuf;
    bool anyUnused = false;
    for (U32 c = 0u; c < totalCols; ++c) if (!needed[c]) { anyUnused = true; break; }
    if (anyUnused && !dummyUnusedBuf.alloc(std::max<size_t>(16u, size_t(curRows)))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    std::vector<Col> combinedCols(totalCols);
    for (U32 c = 0u; c < totalCols; ++c) {
        U32 tbl = numStages;
        U32 localCol = c;
        if (c < bbase[numStages]) {
            tbl = 0u;
            while (tbl < numStages && c >= bbase[tbl + 1u]) ++tbl;
            localCol = c - bbase[tbl];
        } else {
            localCol = c - bbase[numStages];
        }
        const Col &src = (tbl == numStages) ? probe->cols[localCol] : builds[tbl].cols[localCol];
        if (!needed[c]) {
            combinedCols[c] = {};
            combinedCols[c].dtype = TENZZA_DTYPE_U8;
            combinedCols[c].storage_kind = TENZZA_STORAGE_FLAT;
            combinedCols[c].row_count = curRows;
            combinedCols[c].byte_count = curRows;
            combinedCols[c].d_data = dummyUnusedBuf.ptr;
            continue;
        }
        if (tbl == numStages && probeIsIdentity) {
            combinedCols[c] = src;
        } else {
            if (!tableIds[tbl].ptr) return TENZZA_JOIN_ERR_UNSUPPORTED;
            int gr = gatherCol(src, tableIds[tbl].i32(), curRows, tableHasNullId[tbl], colPool, combinedCols[c]);
            if (gr) return gr;
        }
    }

    Table joinedTbl{};
    joinedTbl.cols = combinedCols.data();
    joinedTbl.num_cols = totalCols;
    joinedTbl.row_count = curRows;

    AggPlan cleanAgg = *aggPlan;
    cleanAgg.d_global_filter_bitmask_or_null = nullptr;
    TenzzaAggFusedExprInput fusion{};
    fusion.filter_prog_or_null = resProg;
    int rc = tenzza_agg_eval_fused(&joinedTbl, &cleanAgg, resProg ? &fusion : nullptr, aggOut, 0);
    if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    if (rc == TENZZA_AGG_ERR_OVERFLOW) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
    if (rc == TENZZA_AGG_ERR_UNSUPPORTED) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (rc != 0) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    if (joinOut) {
        joinOut->out_match_count = curRows;
        joinOut->executed_variant = (stagePlans[0].variant_hint != TENZZA_JOIN_VARIANT_AUTO)
                                        ? stagePlans[0].variant_hint
                                        : ((numStages == 1u && builds[0].row_count <= 4096u)
                                               ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                               : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);
    }
    return TENZZA_JOIN_OK;
}
} // namespace

namespace m8 {
int evalZeroMatJoinAgg(const TenzzaTableDesc *builds, uint32_t numStages,
                       const TenzzaTableDesc *probe, const TenzzaJoinPlanDesc *stagePlans,
                       TenzzaJoinResultDesc *joinOut, const TenzzaAggPlanDesc *aggPlan,
                       TenzzaAggResultDesc *aggOut) {
    constexpr uint8_t kKnownPlanFlags = TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT |
                                        TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK |
                                        TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP |
                                        TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT;
    for (uint32_t s = 0u; s < numStages; ++s) {
        if ((stagePlans[s].plan_flags & ~kKnownPlanFlags) != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    int rc = trySinglePassZeroMat(builds, numStages, probe, stagePlans, joinOut, aggPlan, aggOut);
    if (rc <= 0) return rc;
    return fallbackJoinThenAgg(builds, numStages, probe, stagePlans, joinOut, aggPlan, aggOut);
}
} // namespace m8

extern "C" int32_t tenzza_join_partitioned_zeromat_eval(const TenzzaTableDesc *build_table,
                                                        const TenzzaTableDesc *probe_table,
                                                        const TenzzaJoinPlanDesc *join_plan,
                                                        const TenzzaAggPlanDesc *agg_plan,
                                                        TenzzaAggResultDesc *agg_result_inout,
                                                        int32_t device_id) {
    if (device_id || !build_table || !probe_table || !join_plan || !agg_plan || !agg_result_inout) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (m8::specializationsDisabled()) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    return m8::evalZeroMatJoinAgg(build_table, 1u, probe_table, join_plan, nullptr, agg_plan, agg_result_inout);
}
