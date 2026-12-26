// SPDX-License-Identifier: Apache-2.0
// Metal 4 Runtime JIT Fused Grouped Aggregation (inline key exprs, agg exprs,
// dynamic up-to-1024-slot SMEM hash table, and 4-wave divergence-safe SIMD coalescing).
#include "metal_jit_internal.hpp"
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>

namespace m8 {
using namespace m8::jit;

int jitEvalFusedAggGrouped(const TenzzaTableDesc &table,
                           const TenzzaAggPlanDesc &plan,
                           const TenzzaAggFusedExprInput *fusion,
                           const TenzzaJoinBloomFilterHandle *sipBloomOrNull,
                           uint32_t sipKeyColIdx,
                           TenzzaAggResultDesc &out) {
    if (aggSpecializationsDisabled(plan, fusion) || !plan.num_keys || plan.num_keys > 4u || plan.has_limit ||
        !plan.num_aggs || plan.num_aggs > 10u || table.row_count < 4096ull ||
        table.row_count > UINT32_MAX || !out.out_agg_cols || !out.capacity_groups) {
        return 1;
    }
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) {
        return 1;
    }
    bool hasAnyFusion = (fusion && fusion->filter_prog_or_null != nullptr) ||
                        (sipBloomOrNull && sipBloomOrNull->d_bloom_words && sipBloomOrNull->num_blocks > 0u);
    for (U32 k = 0; k < plan.num_keys && !hasAnyFusion; ++k) {
        if (plan.keys[k].is_expr || (fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k] != nullptr)) {
            hasAnyFusion = true;
        }
    }
    for (U32 a = 0; a < plan.num_aggs && !hasAnyFusion; ++a) {
        if (plan.aggs[a].has_expr_input || (fusion && fusion->agg_progs_or_null && fusion->agg_progs_or_null[a] != nullptr)) {
            hasAnyFusion = true;
        }
    }
    if (!hasAnyFusion && (plan.num_keys > 3u || table.row_count < 32768ull || plan.ndv_hint > 512ull)) return 1;
    if (plan.ndv_hint > 2048ull && !hasAnyFusion) return 1;

    const bool hasSip = sipBloomOrNull && sipBloomOrNull->d_bloom_words && sipBloomOrNull->num_blocks > 0u;
    if (hasSip && (sipKeyColIdx >= table.num_cols || !isJitIntOrBool(table.cols[sipKeyColIdx].dtype))) return 1;

    ColSlot cols[32]{};
    TenzzaColumnView pinnedCols[32]{};
    int colTypes[32]{};
    U32 numCols = 0u;
    std::vector<std::shared_ptr<void>> pins;
    auto addCol = [&](const TenzzaColumnView &orig, U32 &mappedIdx) -> bool {
        TenzzaColumnView flatCol = orig;
        ColSlot sl{};
        if (!resolveNumericCol(flatCol, sl, pins)) return false;
        for (U32 i = 0; i < numCols; ++i) {
            if (cols[i].data == sl.data && cols[i].valid == sl.valid && cols[i].dtype == sl.dtype &&
                cols[i].compFlags == sl.compFlags && cols[i].compBw == sl.compBw && cols[i].compBase == sl.compBase) {
                mappedIdx = i;
                return true;
            }
        }
        if (numCols >= 32u) return false;
        mappedIdx = numCols;
        cols[numCols] = sl;
        pinnedCols[numCols] = flatCol;
        colTypes[numCols] = flatCol.dtype;
        ++numCols;
        return true;
    };

    auto remapProg = [&](const TenzzaExprProgramDesc &src, const TenzzaColumnView *srcCols, U32 nSrc,
                         TenzzaExprProgramDesc &dst) -> bool {
        dst = src;
        if (!srcCols) {
            srcCols = table.cols;
            nSrc = table.num_cols;
        }
        for (U32 pc = 0; pc < dst.num_instructions; ++pc) {
            if (dst.instructions[pc].opcode == TENZZA_EOP_COLUMN) {
                const U32 ci = dst.instructions[pc].src0_reg;
                if (ci >= nSrc) return false;
                U32 mapped = 0u;
                if (!addCol(srcCols[ci], mapped)) return false;
                dst.instructions[pc].src0_reg = static_cast<uint8_t>(mapped);
            }
        }
        return true;
    };

    U32 keyMapped[4]{};
    TenzzaExprProgramDesc keyProgs[4]{};
    bool keyHasProg[4]{};
    int keyTypes[4]{};
    for (U32 k = 0; k < plan.num_keys; ++k) {
        const TenzzaExprProgramDesc *kp =
            (fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k])
                ? fusion->key_progs_or_null[k]
                : (plan.keys[k].is_expr ? plan.keys[k].expr_program_or_null : nullptr);
        if (kp) {
            const TenzzaColumnView *kc =
                (fusion && fusion->key_prog_cols_or_null) ? fusion->key_prog_cols_or_null[k] : nullptr;
            const U32 nkc =
                (fusion && fusion->key_prog_num_cols_or_null) ? fusion->key_prog_num_cols_or_null[k] : 0u;
            if (!remapProg(*kp, kc, nkc, keyProgs[k])) return 1;
            if (!isJitNumericType(keyProgs[k].output_dtype)) return 1;
            keyHasProg[k] = true;
            keyTypes[k] = keyProgs[k].output_dtype;
        } else {
            if (plan.keys[k].col_idx >= table.num_cols) return 1;
            const auto &kc = table.cols[plan.keys[k].col_idx];
            if (!isJitNumericType(kc.dtype)) return 1;
            if (!addCol(kc, keyMapped[k])) return 1;
            keyTypes[k] = kc.dtype;
        }
        if (out.out_key_cols && out.out_key_cols[k].storage_kind != TENZZA_STORAGE_FLAT) return 1;
    }

    U32 mappedSipCol = 0u;
    if (hasSip && !addCol(table.cols[sipKeyColIdx], mappedSipCol)) return 1;

    bool hasFilter = false;
    TenzzaExprProgramDesc filtProg{};
    if (fusion && fusion->filter_prog_or_null) {
        if (fusion->filter_prog_or_null->output_dtype != TENZZA_DTYPE_BOOL) return 1;
        if (!remapProg(*fusion->filter_prog_or_null, fusion->filter_cols_or_null,
                       fusion->num_filter_cols, filtProg)) return 1;
        hasFilter = true;
    }

    TenzzaExprProgramDesc aggProgs[10]{};
    bool aggHasProg[10]{};
    U32 aggColIdx[10]{};
    int aggInputType[10]{};
    U64 aggFilterAddrs[10]{};
    bool hasAnyAggFilter = false;
    bool hasAnyMinMax = false;
    U32 accOff[10]{};
    U32 accKind[10]{}; // 0=count(1w), 1=minmax32(2w), 2=narrowSum(3w), 3=wideSum(4w)
    U32 accWordsPerSlot = 0u;

    auto isNarrowSumType = [](int dt) {
        return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
               dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
               dt == TENZZA_DTYPE_BOOL;
    };

    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &sp = plan.aggs[a];
        if (sp.val_transform != 0u || sp.collation_is_non_binary) return 1;
        if (sp.has_filter_mask && sp.d_filter_bitmask_or_null) {
            if (!m8::resolveSpan(sp.d_filter_bitmask_or_null, ((table.row_count + 63ull) / 64ull) * 8ull, aggFilterAddrs[a])) {
                return 1;
            }
            hasAnyAggFilter = true;
        }
        const int op = sp.agg_op;
        if (op != TENZZA_AGG_OP_COUNT_STAR && op != TENZZA_AGG_OP_COUNT &&
            op != TENZZA_AGG_OP_SUM_I128 && op != TENZZA_AGG_OP_SUM_F64 && op != TENZZA_AGG_OP_SUM_CHECKED_I128 &&
            op != TENZZA_AGG_OP_AVG && op != TENZZA_AGG_OP_AVG_CHECKED_I128 &&
            op != TENZZA_AGG_OP_MIN && op != TENZZA_AGG_OP_MAX) {
            return 1;
        }
        if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) hasAnyMinMax = true;
        if (out.out_agg_cols[a].storage_kind != TENZZA_STORAGE_FLAT || !out.out_agg_cols[a].d_data) return 1;
        if (out.out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) return 1;
        const TenzzaExprProgramDesc *ap =
            (fusion && fusion->agg_progs_or_null && fusion->agg_progs_or_null[a])
                ? fusion->agg_progs_or_null[a]
                : (sp.has_expr_input ? sp.expr_input_or_null : nullptr);
        if (ap) {
            const TenzzaColumnView *ac =
                (fusion && fusion->agg_prog_cols_or_null) ? fusion->agg_prog_cols_or_null[a] : nullptr;
            const U32 nac = (fusion && fusion->agg_prog_num_cols_or_null) ? fusion->agg_prog_num_cols_or_null[a] : 0u;
            if (!remapProg(*ap, ac, nac, aggProgs[a])) return 1;
            aggHasProg[a] = true;
            aggInputType[a] = aggProgs[a].output_dtype;
        } else if (op != TENZZA_AGG_OP_COUNT_STAR) {
            if (sp.value_col_idx >= table.num_cols) return 1;
            if (!addCol(table.cols[sp.value_col_idx], aggColIdx[a])) return 1;
            aggInputType[a] = table.cols[sp.value_col_idx].dtype;
        } else {
            aggInputType[a] = TENZZA_DTYPE_I64;
        }
        if ((op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
             op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) &&
            isFloatType(aggInputType[a])) {
            return 1;
        }
        if ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) &&
            (aggInputType[a] == TENZZA_DTYPE_I64 || aggInputType[a] == TENZZA_DTYPE_U64 ||
             aggInputType[a] == TENZZA_DTYPE_F32 || aggInputType[a] == TENZZA_DTYPE_F64)) {
            return 1;
        }
        accOff[a] = accWordsPerSlot;
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            accKind[a] = 0u;
            accWordsPerSlot += 1u;
        } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            accKind[a] = 1u;
            accWordsPerSlot += 2u;
        } else if (isNarrowSumType(aggInputType[a])) {
            accKind[a] = 2u;
            accWordsPerSlot += 3u;
        } else {
            accKind[a] = 3u;
            accWordsPerSlot += 4u;
        }
    }

    // Choose dynamic SMEM slot count fitting comfortably in 28 KB threadgroup memory
    const U32 bytesPerSlot = (1u + accWordsPerSlot) * 4u;
    U32 kSmemSlots = 64u;
    if (bytesPerSlot * 1024u <= 28672u) kSmemSlots = 1024u;
    else if (bytesPerSlot * 512u <= 28672u) kSmemSlots = 512u;
    else if (bytesPerSlot * 256u <= 28672u) kSmemSlots = 256u;
    else if (bytesPerSlot * 128u <= 28672u) kSmemSlots = 128u;
    if (plan.ndv_hint > 0ull && plan.ndv_hint <= 16ull && plan.num_aggs >= 4u) {
        kSmemSlots = 64u;
    }
    // Skip threadgroup SMEM HT when estimated group cardinality exceeds 2x SMEM slot capacity.
    if (plan.ndv_hint > U64(kSmemSlots) * 2ull) return 1;
    const U32 kGlobalCap = kSmemSlots;

    bool needF64 = false, needI128 = true;
    U32 totalImms = 0u;
    U32 filtImmBase = 0u;
    if (hasFilter) {
        if (!canJitProgram(filtProg, colTypes, numCols, 0u, needF64, needI128)) return 1;
        totalImms += filtProg.num_instructions;
    }
    U32 keyImmBase[4]{};
    for (U32 k = 0; k < plan.num_keys; ++k) {
        keyImmBase[k] = totalImms;
        if (keyHasProg[k]) {
            if (!canJitProgram(keyProgs[k], colTypes, numCols, 0u, needF64, needI128)) return 1;
            totalImms += keyProgs[k].num_instructions;
        }
    }
    U32 aggImmBase[10]{};
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        aggImmBase[a] = totalImms;
        if (aggHasProg[a]) {
            if (!canJitProgram(aggProgs[a], colTypes, numCols, 0u, needF64, needI128)) return 1;
            totalImms += aggProgs[a].num_instructions;
        }
    }
    if (totalImms > 128u) return 1;

    // Detect tiny-NDV register-local 4-slot accumulator eligibility (100% general; spills 5th+ key to SMEM!)
    bool allSumAvgCnt = (plan.num_aggs > 0u);
    bool anyKeyExpr = false;
    for (U32 k = 0; k < plan.num_keys; ++k) {
        if (keyHasProg[k]) anyKeyExpr = true;
    }
    int sumGroup[10];
    U32 numUniqueSums = 0u;
    U32 uniqueSumRep[10]{};
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        sumGroup[a] = -1;
        if (accKind[a] == 1u) { allSumAvgCnt = false; continue; }
        if (accKind[a] == 2u || accKind[a] == 3u) {
            int foundG = -1;
            if (!aggHasProg[a]) {
                for (U32 u = 0; u < numUniqueSums; ++u) {
                    U32 prev = uniqueSumRep[u];
                    if (!aggHasProg[prev] && aggColIdx[prev] == aggColIdx[a] &&
                        aggInputType[prev] == aggInputType[a] && accKind[prev] == accKind[a]) {
                        foundG = int(u);
                        break;
                    }
                }
            }
            if (foundG < 0) {
                foundG = int(numUniqueSums);
                uniqueSumRep[numUniqueSums++] = a;
            }
            sumGroup[a] = foundG;
        }
    }
    const bool useReg4 = (plan.ndv_hint > 0ull && plan.ndv_hint <= 8ull &&
                          plan.num_keys >= 1u && plan.num_keys <= 2u &&
                          !hasAnyAggFilter && !anyKeyExpr && allSumAvgCnt && numUniqueSums <= 6u);

    Hash128 sig;
    sig.mix(0x4147474734ULL);
    sig.mix(useReg4 ? 1ULL : 0ULL);
    sig.mix(kSmemSlots);
    sig.mix(plan.d_global_filter_bitmask_or_null != nullptr);
    sig.mix(hasSip ? (1ULL + mappedSipCol) : 0ULL);
    sig.mix(hasFilter);
    sig.mix(plan.num_keys);
    sig.mix(plan.num_aggs);
    for (U32 k = 0; k < plan.num_keys; ++k) {
        sig.mix(keyHasProg[k]);
        sig.mix(keyMapped[k]);
        sig.mix(static_cast<U64>(keyTypes[k]));
        if (keyHasProg[k]) hashProgramStructure(sig, keyProgs[k], colTypes, numCols, cols);
    }
    if (hasFilter) hashProgramStructure(sig, filtProg, colTypes, numCols, cols);
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        sig.mix(static_cast<U64>(plan.aggs[a].agg_op));
        sig.mix(aggHasProg[a]);
        sig.mix(aggColIdx[a]);
        sig.mix(static_cast<U64>(aggInputType[a]));
        sig.mix(accKind[a]);
        if (aggHasProg[a]) hashProgramStructure(sig, aggProgs[a], colTypes, numCols, cols);
    }
    sig.mix(hasAnyAggFilter ? 1ULL : 0ULL);
    for (U32 a = 0; a < plan.num_aggs; ++a) sig.mix(aggFilterAddrs[a] != 0ULL ? (1ULL << a) : 0ULL);
    const std::string key = "aggg2_" + sig.hex();

    auto emitNormKey = [](std::ostringstream &os, int dt, const std::string &var) {
        if (dt == TENZZA_DTYPE_F32) {
            os << "    { uint _b = uint(" << var << "); if ((_b & 0x7FFFFFFFu) == 0u) _b = 0u; "
               << "else if ((_b & 0x7FFFFFFFu) > 0x7F800000u) _b = 0x7FC00000u; " << var << " = ulong(_b); }\n";
        } else if (dt == TENZZA_DTYPE_F64) {
            os << "    { ulong _m = " << var << " & 0x7FFFFFFFFFFFFFFFul; if (_m == 0ul) " << var << " = 0ul; "
               << "else if (_m > 0x7FF0000000000000ul) " << var << " = 0x7FF8000000000000ul; }\n";
        }
    };

    auto emitEvalKey = [&](std::ostringstream &os, U32 k, const std::string &rowExpr,
                           const std::string &valOut, const std::string &validOut, const std::string &pfx) {
        if (keyHasProg[k]) {
            std::string kv, kvk;
            os << "    {\n";
            emitProgramMsl(os, keyProgs[k], colTypes, pfx, "cfg.cols", "preds", "cfg.imm", keyImmBase[k],
                           rowExpr, "anyErr", kv, kvk, cols);
            os << "      " << validOut << " = " << kvk << "; " << valOut << " = " << kvk << " ? " << kv << " : 0ul;\n    }\n";
        } else {
            emitTypedColLoad(os, "cfg.cols", keyMapped[k], keyTypes[k], rowExpr, valOut, validOut, false, colSlotCompMode(cols[keyMapped[k]]));
        }
        emitNormKey(os, keyTypes[k], valOut);
    };

    std::ostringstream src;
    src << softMathSource() << "\n" << commonJitHelpersSource() << "\n";
    src << "struct AggGJitCfg {\n"
        << "  uint rows, numBlocks, bloomBlocks, sipKeyCol, hasSip, hasGlobalMask;\n"
        << "  JitColSlot cols[32];\n"
        << "  ulong aggFilter[10];\n"
        << "  long imm[128];\n"
        << "};\n"
        << "struct AggGSlotOut {\n"
        << "  uint repRow;\n"
        << "  uint validAndKeyMask;\n"
        << "  ulong keys[" << plan.num_keys << "];\n"
        << "  ulong lo[" << plan.num_aggs << "];\n"
        << "  long hi[" << plan.num_aggs << "];\n"
        << "  ulong cnt[" << plan.num_aggs << "];\n"
        << "};\n"
        << "inline void atomicAdd64(threadgroup atomic_uint *p, ulong v) {\n"
        << "  uint lo = uint(v), hi = uint(v >> 32u);\n"
        << "  uint oldLo = atomic_fetch_add_explicit(p + 0u, lo, memory_order_relaxed);\n"
        << "  uint c = (oldLo + lo < oldLo) ? 1u : 0u;\n"
        << "  uint hAdd = hi + c;\n"
        << "  if (hAdd) atomic_fetch_add_explicit(p + 1u, hAdd, memory_order_relaxed);\n"
        << "}\n"
        << "inline void atomicAdd96(threadgroup atomic_uint *p, long v) {\n"
        << "  uint lo = uint(ulong(v));\n"
        << "  uint mid = uint(ulong(v) >> 32u);\n"
        << "  uint hi = (v < 0l) ? 0xFFFFFFFFu : 0u;\n"
        << "  uint oldLo = atomic_fetch_add_explicit(p + 0u, lo, memory_order_relaxed);\n"
        << "  uint c1 = (oldLo + lo < oldLo) ? 1u : 0u;\n"
        << "  uint mAdd = mid + c1;\n"
        << "  uint c2 = (mAdd < mid) ? 1u : 0u;\n"
        << "  uint oldMid = atomic_fetch_add_explicit(p + 1u, mAdd, memory_order_relaxed);\n"
        << "  c2 += (oldMid + mAdd < oldMid) ? 1u : 0u;\n"
        << "  uint hAdd = hi + c2;\n"
        << "  if (hAdd) atomic_fetch_add_explicit(p + 2u, hAdd, memory_order_relaxed);\n"
        << "}\n"
        << "inline void atomicAddU96(threadgroup atomic_uint *p, ulong v) {\n"
        << "  uint lo = uint(v), mid = uint(v >> 32u);\n"
        << "  uint oldLo = atomic_fetch_add_explicit(p + 0u, lo, memory_order_relaxed);\n"
        << "  uint c1 = (oldLo + lo < oldLo) ? 1u : 0u;\n"
        << "  uint mAdd = mid + c1;\n"
        << "  uint c2 = (mAdd < mid) ? 1u : 0u;\n"
        << "  uint oldMid = atomic_fetch_add_explicit(p + 1u, mAdd, memory_order_relaxed);\n"
        << "  c2 += (oldMid + mAdd < oldMid) ? 1u : 0u;\n"
        << "  if (c2) atomic_fetch_add_explicit(p + 2u, c2, memory_order_relaxed);\n"
        << "}\n"
        << "inline void atomicAdd96Wide(threadgroup atomic_uint *p, ulong lo64, uint hi32) {\n"
        << "  uint lo = uint(lo64), mid = uint(lo64 >> 32u);\n"
        << "  uint oldLo = atomic_fetch_add_explicit(p + 0u, lo, memory_order_relaxed);\n"
        << "  uint c1 = (oldLo + lo < oldLo) ? 1u : 0u;\n"
        << "  uint mAdd = mid + c1;\n"
        << "  uint c2 = (mAdd < mid) ? 1u : 0u;\n"
        << "  uint oldMid = atomic_fetch_add_explicit(p + 1u, mAdd, memory_order_relaxed);\n"
        << "  c2 += (oldMid + mAdd < oldMid) ? 1u : 0u;\n"
        << "  uint hAdd = hi32 + c2;\n"
        << "  if (hAdd) atomic_fetch_add_explicit(p + 2u, hAdd, memory_order_relaxed);\n"
        << "}\n"
        << "kernel void jit_agg_g(constant AggGJitCfg &cfg [[buffer(0)]],\n"
        << "                      device const ulong *globalMask [[buffer(1)]],\n"
        << "                      device const uint *bloomWords [[buffer(2)]],\n"
        << "                      device AggGSlotOut *blockOut [[buffer(3)]],\n"
        << "                      device atomic_uint *statusFlags [[buffer(4)]],\n"
        << "                      uint bid [[threadgroup_position_in_grid]],\n"
        << "                      uint tid [[thread_index_in_threadgroup]],\n"
        << "                      uint lane [[thread_index_in_simdgroup]]) {\n"
        << "  constexpr uint kSlots = " << kSmemSlots << "u;\n"
        << "  constexpr uint kAccW = " << accWordsPerSlot << "u;\n"
        << "  threadgroup atomic_uint sRep[kSlots];\n"
        << "  threadgroup atomic_uint sAcc[kSlots * kAccW];\n"
        << "  threadgroup atomic_uint sOverflow;\n"
        << "  for (uint s = tid; s < kSlots; s += 256u) {\n"
        << "    atomic_store_explicit(&sRep[s], 0xFFFFFFFFu, memory_order_relaxed);\n"
        << "  }\n"
        << "  for (uint i = tid; i < kSlots * kAccW; i += 256u) {\n"
        << "    atomic_store_explicit(&sAcc[i], 0u, memory_order_relaxed);\n"
        << "  }\n"
        << "  if (tid == 0u) atomic_store_explicit(&sOverflow, 0u, memory_order_relaxed);\n";
    if (hasAnyMinMax) {
        for (U32 a = 0; a < plan.num_aggs; ++a) {
            if (plan.aggs[a].agg_op == TENZZA_AGG_OP_MIN) {
                src << "  for (uint s = tid; s < kSlots; s += 256u) atomic_store_explicit(&sAcc[s * kAccW + "
                    << accOff[a] << "u], 0xFFFFFFFFu, memory_order_relaxed);\n";
            }
        }
    }
    src << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  const uint numPreds = 0u;\n"
        << "  device const uchar *preds = nullptr;\n"
        << "  const uint rows = cfg.rows;\n"
        << "  const uint stride = cfg.numBlocks * 256u;\n"
        << "  const uint nIters = (rows + stride - 1u) / stride;\n"
        << "  bool anyErr = false;\n";
    if (useReg4) {
        src << "  uint rUsed = 0u;\n"
            << "  uint rSlot[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};\n"
            << "  uint rKm[4] = {0u, 0u, 0u, 0u};\n"
            << "  ulong rK0[4] = {0ul, 0ul, 0ul, 0ul};\n";
        if (plan.num_keys > 1u) src << "  ulong rK1[4] = {0ul, 0ul, 0ul, 0ul};\n";
        src << "  uint rCStar[4] = {0u, 0u, 0u, 0u};\n";
        for (U32 u = 0; u < numUniqueSums; ++u) {
            U32 repA = uniqueSumRep[u];
            src << "  ulong rLo" << u << "[4] = {0ul, 0ul, 0ul, 0ul};\n";
            if (accKind[repA] == 3u) src << "  int rHi" << u << "[4] = {0, 0, 0, 0};\n";
            src << "  uint rCnt" << u << "[4] = {0u, 0u, 0u, 0u};\n";
        }
        for (U32 a = 0; a < plan.num_aggs; ++a) {
            if (plan.aggs[a].agg_op == TENZZA_AGG_OP_COUNT) {
                src << "  uint rACnt" << a << "[4] = {0u, 0u, 0u, 0u};\n";
            }
        }
    } else if (plan.num_keys <= 2u) {
        src << "  uint lastSlot = 0xFFFFFFFFu; uint lastKvMask = 0u;\n"
            << "  ulong lastK0 = 0ul;\n";
        if (plan.num_keys > 1u) src << "  ulong lastK1 = 0ul;\n";
    }
    src << "  for (uint iter = 0u; iter < nIters; ++iter) {\n"
        << "    if (atomic_load_explicit(&sOverflow, memory_order_relaxed)) break;\n"
        << "    uint row = iter * stride + bid * 256u + tid;\n"
        << "    bool active = (row < rows);\n"
        << "    if (active && cfg.hasGlobalMask && !jitBit(globalMask, row)) active = false;\n"
        << "    if (active && cfg.hasSip && !jitSipProbe(cfg.cols[cfg.sipKeyCol], row, bloomWords, cfg.bloomBlocks)) active = false;\n";

    if (hasFilter) {
        src << "    if (active) {\n";
        std::string fVal, fValid;
        emitProgramMsl(src, filtProg, colTypes, "f_", "cfg.cols", "preds", "cfg.imm", filtImmBase,
                       "row", "anyErr", fVal, fValid, cols);
        src << "      if (!" << fValid << " || " << fVal << " == 0ul) active = false;\n    }\n";
    }

    // Lookup/insert key into SMEM HT for active rows
    src << "    uint found = 0xFFFFFFFFu;\n"
        << "    if (active) {\n"
        << "      uint kvMask = 0u; uint h = 2166136261u;\n";
    for (U32 k = 0; k < plan.num_keys; ++k) {
        src << "      bool kv" << k << " = false; ulong k" << k << " = 0ul;\n";
        emitEvalKey(src, k, "row", "k" + std::to_string(k), "kv" + std::to_string(k), "k" + std::to_string(k) + "_");
        src << "      if (kv" << k << ") {\n"
            << "        kvMask |= (1u << " << k << "u);\n"
            << "        ulong x = k" << k << " * 0x9E3779B97F4A7C15ul;\n"
            << "        h ^= uint(x ^ (x >> 32u)); h *= 16777619u;\n"
            << "      } else { h ^= (0x5A5Au + " << k << "u); h *= 16777619u; }\n";
    }
    if (useReg4) {
        src << "      uint rIdx = 4u;\n"
            << "      for (uint _ri = 0u; _ri < rUsed; ++_ri) {\n"
            << "        if (rKm[_ri] == kvMask && (!(kvMask & 1u) || rK0[_ri] == k0)";
        if (plan.num_keys > 1u) src << " && (!(kvMask & 2u) || rK1[_ri] == k1)";
        src << ") { rIdx = _ri; found = rSlot[_ri]; break; }\n"
            << "      }\n"
            << "      if (rIdx == 4u) {\n";
    } else if (plan.num_keys <= 2u) {
        src << "      if (lastSlot != 0xFFFFFFFFu && kvMask == lastKvMask && (!(kvMask & 1u) || k0 == lastK0)";
        if (plan.num_keys > 1u) src << " && (!(kvMask & 2u) || k1 == lastK1)";
        src << ") { found = lastSlot; } else {\n";
    }
    src << "      h ^= (h >> 16u); h *= 0x85EBCA6Bu; h ^= (h >> 13u);\n"
        << "      uint slot = h & (kSlots - 1u);\n"
        << "      for (uint probe = 0u; probe < kSlots; ++probe) {\n"
        << "        uint cur = atomic_load_explicit(&sRep[slot], memory_order_relaxed);\n"
        << "        if (cur == 0xFFFFFFFFu) {\n"
        << "          uint exp = 0xFFFFFFFFu;\n"
        << "          if (atomic_compare_exchange_weak_explicit(&sRep[slot], &exp, row, memory_order_relaxed, memory_order_relaxed)) {\n"
        << "            found = slot; break;\n"
        << "          }\n"
        << "          if (exp == 0xFFFFFFFFu) { --probe; continue; }\n"
        << "          cur = exp;\n"
        << "        }\n"
        << "        bool eq = true;\n";
    for (U32 k = 0; k < plan.num_keys; ++k) {
        src << "        if (eq) {\n"
            << "          bool cv" << k << " = false; ulong c" << k << " = 0ul;\n";
        emitEvalKey(src, k, "cur", "c" + std::to_string(k), "cv" + std::to_string(k), "ck" + std::to_string(k) + "_");
        src << "          if (cv" << k << " != kv" << k << " || (kv" << k << " && c" << k << " != k" << k << ")) eq = false;\n        }\n";
    }
    src << "        if (eq) { found = slot; break; }\n"
        << "        slot = (slot + 1u) & (kSlots - 1u);\n"
        << "      }\n"
        << "      if (found == 0xFFFFFFFFu) {\n"
        << "        atomic_store_explicit(&sOverflow, 1u, memory_order_relaxed);\n"
        << "      }";
    if (useReg4) {
        src << " else if (rUsed < 4u) {\n"
            << "        rIdx = rUsed++; rSlot[rIdx] = found; rKm[rIdx] = kvMask; rK0[rIdx] = k0;\n";
        if (plan.num_keys > 1u) src << "        rK1[rIdx] = k1;\n";
        src << "      }\n"
            << "      }\n"
            << "      if (rIdx < 4u) {\n"
            << "        rCStar[rIdx] += 1u;\n";
        for (U32 u = 0; u < numUniqueSums; ++u) {
            U32 repA = uniqueSumRep[u];
            src << "        {\n"
                << "          ulong _rv = 0ul; bool _rok = false;\n";
            if (aggHasProg[repA]) {
                std::string valV, validV;
                emitProgramMsl(src, aggProgs[repA], colTypes, "ru" + std::to_string(u) + "_",
                               "cfg.cols", "preds", "cfg.imm", aggImmBase[repA], "row", "anyErr", valV, validV, cols);
                src << "          _rok = " << validV << "; _rv = " << validV << " ? " << valV << " : 0ul;\n";
            } else {
                emitTypedColLoad(src, "cfg.cols", aggColIdx[repA], aggInputType[repA], "row", "_rv", "_rok", false, colSlotCompMode(cols[aggColIdx[repA]]));
            }
            src << "          if (_rok) {\n";
            if (accKind[repA] == 2u) {
                src << "            rLo" << u << "[rIdx] += _rv;\n";
            } else {
                const bool sgn = isSignedType(aggInputType[repA]);
                src << "            ulong _nlo = rLo" << u << "[rIdx] + _rv;\n"
                    << "            int _cry = int(_nlo < rLo" << u << "[rIdx]);\n";
                if (sgn) {
                    src << "            rHi" << u << "[rIdx] += (long(_rv) < 0l ? -1 : 0) + _cry;\n";
                } else {
                    src << "            rHi" << u << "[rIdx] += _cry;\n";
                }
                src << "            rLo" << u << "[rIdx] = _nlo;\n";
            }
            src << "            rCnt" << u << "[rIdx] += 1u;\n"
                << "          }\n"
                << "        }\n";
        }
        for (U32 a = 0; a < plan.num_aggs; ++a) {
            if (plan.aggs[a].agg_op == TENZZA_AGG_OP_COUNT) {
                src << "        { ulong _cv = 0ul; bool _cok = false;\n";
                if (aggHasProg[a]) {
                    std::string valV, validV;
                    emitProgramMsl(src, aggProgs[a], colTypes, "rc" + std::to_string(a) + "_",
                                   "cfg.cols", "preds", "cfg.imm", aggImmBase[a], "row", "anyErr", valV, validV, cols);
                    src << "          _cok = " << validV << ";\n";
                } else {
                    emitTypedColLoad(src, "cfg.cols", aggColIdx[a], aggInputType[a], "row", "_cv", "_cok", false, colSlotCompMode(cols[aggColIdx[a]]));
                }
                src << "          if (_cok) rACnt" << a << "[rIdx] += 1u; }\n";
            }
        }
        src << "        found = 0xFFFFFFFFu; // already accumulated in registers!\n"
            << "      }\n"
            << "    }\n";
    } else if (plan.num_keys <= 2u) {
        src << " else {\n"
            << "        lastSlot = found; lastKvMask = kvMask; lastK0 = k0;\n";
        if (plan.num_keys > 1u) src << "        lastK1 = k1;\n";
        src << "      }\n"
            << "      }\n"
            << "    }\n";
    } else {
        src << "\n    }\n";
    }

    // Precompute all aggregate inputs into thread-local registers for active rows
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        src << "    ulong av" << a << " = 0ul; bool aok" << a << " = false;\n";
    }
    src << "    if (found != 0xFFFFFFFFu) {\n";
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const bool hasAF = (aggFilterAddrs[a] != 0ULL);
        src << "      {\n";
        if (hasAF) {
            src << "        bool _af = jitBit(reinterpret_cast<device const ulong *>(cfg.aggFilter[" << a << "u]), row);\n"
                << "        if (_af) {\n";
        }
        if (op == TENZZA_AGG_OP_COUNT_STAR) {
            src << "        aok" << a << " = true;\n";
        } else if (aggHasProg[a]) {
            std::string valV, validV;
            emitProgramMsl(src, aggProgs[a], colTypes, "a" + std::to_string(a) + "_",
                           "cfg.cols", "preds", "cfg.imm", aggImmBase[a], "row", "anyErr", valV, validV, cols);
            src << "        aok" << a << " = " << validV << "; av" << a << " = " << validV << " ? " << valV << " : 0ul;\n";
        } else {
            emitTypedColLoad(src, "cfg.cols", aggColIdx[a], aggInputType[a], "row",
                             "av" + std::to_string(a), "aok" + std::to_string(a), false, colSlotCompMode(cols[aggColIdx[a]]));
        }
        if (hasAF) src << "        }\n";
        src << "      }\n";
    }
    src << "    }\n";

    // 4-wave 100% DIVERGENCE-SAFE SIMDgroup coalescing!
    // Every simd_ballot / simd_broadcast / simd_sum / simd_min / simd_max is executed uniformly by all 32 lanes.
    src << "    bool todo = (found != 0xFFFFFFFFu);\n"
        << "    for (uint wave = 0u; wave < 4u; ++wave) {\n"
        << "      uint todoMask = uint(uint64_t(simd_vote::vote_t(simd_ballot(todo))));\n"
        << "      if (todoMask == 0u) break;\n"
        << "      uint leadLane = ctz(todoMask);\n"
        << "      uint targetS = simd_broadcast(found, ushort(leadLane));\n"
        << "      bool isM = todo && (found == targetS);\n"
        << "      threadgroup atomic_uint *baseP = &sAcc[targetS * kAccW];\n";

    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        const U32 off = accOff[a];
        const U32 kind = accKind[a];
        src << "      {\n"
            << "        bool actA = isM && aok" << a << ";\n";
        if (kind == 0u) {
            src << "        uint cA = popcount(uint(uint64_t(simd_vote::vote_t(simd_ballot(actA)))));\n"
                << "        if (lane == leadLane && cA != 0u) {\n"
                << "          atomic_fetch_add_explicit(baseP + " << off << "u, cA, memory_order_relaxed);\n"
                << "        }\n";
        } else if (kind == 1u) {
            const bool isMin = (op == TENZZA_AGG_OP_MIN);
            src << "        uint cA = popcount(uint(uint64_t(simd_vote::vote_t(simd_ballot(actA)))));\n";
            if (inDt <= TENZZA_DTYPE_I32) {
                src << "        uint ok32 = actA ? (uint(int(av" << a << ")) ^ 0x80000000u) : " << (isMin ? "0xFFFFFFFFu" : "0u") << ";\n";
            } else if (inDt == TENZZA_DTYPE_F32) {
                src << "        uint fb = uint(av" << a << "); uint ord = ((fb & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu : ((fb & 0x80000000u) ? ~fb : (fb ^ 0x80000000u));\n"
                    << "        uint ok32 = actA ? ord : " << (isMin ? "0xFFFFFFFFu" : "0u") << ";\n";
            } else {
                src << "        uint ok32 = actA ? uint(av" << a << ") : " << (isMin ? "0xFFFFFFFFu" : "0u") << ";\n";
            }
            src << "        uint red = " << (isMin ? "simd_min(ok32)" : "simd_max(ok32)") << ";\n"
                << "        if (lane == leadLane && cA != 0u) {\n"
                << "          " << (isMin ? "atomic_fetch_min_explicit" : "atomic_fetch_max_explicit")
                << "(baseP + " << off << "u, red, memory_order_relaxed);\n"
                << "          atomic_fetch_add_explicit(baseP + " << (off + 1u) << "u, cA, memory_order_relaxed);\n"
                << "        }\n";
        } else {
            src << "        uint cA = popcount(uint(uint64_t(simd_vote::vote_t(simd_ballot(actA)))));\n";
            if (kind == 2u) {
                // Narrow integer (<= 32-bit): 32 lanes sum fits easily in 38 bits! Split into 2x 16-bit limbs -> 2 simd_sums!
                if (isSignedType(inDt)) {
                    src << "        long sv = actA ? long(av" << a << ") : 0l;\n"
                        << "        ulong vlo = ulong(sv);\n"
                        << "        uint sNeg = popcount(uint(uint64_t(simd_vote::vote_t(simd_ballot(actA && sv < 0l)))));\n"
                        << "        uint s0 = simd_sum(uint(vlo & 0xFFFFul));\n"
                        << "        uint s1 = simd_sum(uint((vlo >> 16u) & 0xFFFFul));\n"
                        << "        if (lane == leadLane && cA != 0u) {\n"
                        << "          ulong loSum = ulong(s0) + (ulong(s1) << 16u) - (ulong(sNeg) << 32u);\n"
                        << "          atomicAdd64(baseP + " << off << "u, loSum);\n"
                        << "          atomic_fetch_add_explicit(baseP + " << (off + 2u) << "u, cA, memory_order_relaxed);\n"
                        << "        }\n";
                } else {
                    src << "        ulong vlo = actA ? av" << a << " : 0ul;\n"
                        << "        uint s0 = simd_sum(uint(vlo & 0xFFFFul));\n"
                        << "        uint s1 = simd_sum(uint((vlo >> 16u) & 0xFFFFul));\n"
                        << "        if (lane == leadLane && cA != 0u) {\n"
                        << "          ulong loSum = ulong(s0) + (ulong(s1) << 16u);\n"
                        << "          atomicAdd64(baseP + " << off << "u, loSum);\n"
                        << "          atomic_fetch_add_explicit(baseP + " << (off + 2u) << "u, cA, memory_order_relaxed);\n"
                        << "        }\n";
                }
            } else {
                // Wide 64-bit integer: 3-limb 96-bit SIMD sum
                if (inDt == TENZZA_DTYPE_U64) {
                    src << "        ulong vlo = actA ? av" << a << " : 0ul;\n"
                        << "        uint sNeg = 0u;\n";
                } else {
                    src << "        long sv = actA ? long(av" << a << ") : 0l;\n"
                        << "        ulong vlo = ulong(sv);\n"
                        << "        uint sNeg = popcount(uint(uint64_t(simd_vote::vote_t(simd_ballot(actA && sv < 0l)))));\n";
                }
                src << "        uint s0 = simd_sum(uint(vlo & 0x3FFFFFul));\n"
                    << "        uint s1 = simd_sum(uint((vlo >> 22u) & 0x1FFFFFul));\n"
                    << "        uint s2 = simd_sum(uint(vlo >> 43u));\n"
                    << "        if (lane == leadLane && cA != 0u) {\n"
                    << "          ulong t0 = ulong(s0);\n"
                    << "          ulong t1 = ulong(s1) + (t0 >> 22u);\n"
                    << "          ulong t2 = ulong(s2) + (t1 >> 21u);\n"
                    << "          ulong sumLo = (t0 & 0x3FFFFFul) | ((t1 & 0x1FFFFFul) << 22u) | ((t2 & 0x1FFFFFul) << 43u);\n"
                    << "          uint sumHi = uint(t2 >> 21u) - sNeg;\n"
                    << "          atomicAdd96Wide(baseP + " << off << "u, sumLo, sumHi);\n"
                    << "          atomic_fetch_add_explicit(baseP + " << (off + 3u) << "u, cA, memory_order_relaxed);\n"
                    << "        }\n";
            }
        }
        src << "      }\n";
    }
    src << "      todo = todo && !isM;\n"
        << "    }\n"
        << "    if (todo) {\n"
        << "      threadgroup atomic_uint *baseP = &sAcc[found * kAccW];\n";
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        const U32 off = accOff[a];
        const U32 kind = accKind[a];
        src << "      if (aok" << a << ") {\n";
        if (kind == 0u) {
            src << "        atomic_fetch_add_explicit(baseP + " << off << "u, 1u, memory_order_relaxed);\n";
        } else if (kind == 1u) {
            const bool isMin = (op == TENZZA_AGG_OP_MIN);
            if (inDt <= TENZZA_DTYPE_I32) {
                src << "        uint ok32 = uint(int(av" << a << ")) ^ 0x80000000u;\n";
            } else if (inDt == TENZZA_DTYPE_F32) {
                src << "        uint fb = uint(av" << a << "); uint ok32 = ((fb & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu : ((fb & 0x80000000u) ? ~fb : (fb ^ 0x80000000u));\n";
            } else {
                src << "        uint ok32 = uint(av" << a << ");\n";
            }
            src << "        " << (isMin ? "atomic_fetch_min_explicit" : "atomic_fetch_max_explicit")
                << "(baseP + " << off << "u, ok32, memory_order_relaxed);\n"
                << "        atomic_fetch_add_explicit(baseP + " << (off + 1u) << "u, 1u, memory_order_relaxed);\n";
        } else if (kind == 2u) {
            src << "        atomicAdd64(baseP + " << off << "u, av" << a << ");\n"
                << "        atomic_fetch_add_explicit(baseP + " << (off + 2u) << "u, 1u, memory_order_relaxed);\n";
        } else {
            if (inDt == TENZZA_DTYPE_U64) src << "        atomicAddU96(baseP + " << off << "u, av" << a << ");\n";
            else src << "        atomicAdd96(baseP + " << off << "u, long(av" << a << "));\n";
            src << "        atomic_fetch_add_explicit(baseP + " << (off + 3u) << "u, 1u, memory_order_relaxed);\n";
        }
        src << "      }\n";
    }
    src << "    }\n"
        << "  }\n";
    if (useReg4) {
        src << "  if (!atomic_load_explicit(&sOverflow, memory_order_relaxed)) {\n"
            << "    for (uint _ri = 0u; _ri < rUsed; ++_ri) {\n"
            << "      threadgroup atomic_uint *baseP = &sAcc[rSlot[_ri] * kAccW];\n";
        for (U32 a = 0; a < plan.num_aggs; ++a) {
            const int op = plan.aggs[a].agg_op;
            const U32 off = accOff[a];
            if (op == TENZZA_AGG_OP_COUNT_STAR) {
                src << "      if (rCStar[_ri]) atomic_fetch_add_explicit(baseP + " << off << "u, rCStar[_ri], memory_order_relaxed);\n";
            } else if (op == TENZZA_AGG_OP_COUNT) {
                src << "      if (rACnt" << a << "[_ri]) atomic_fetch_add_explicit(baseP + " << off << "u, rACnt" << a << "[_ri], memory_order_relaxed);\n";
            } else if (accKind[a] == 2u) {
                int u = sumGroup[a];
                src << "      if (rCnt" << u << "[_ri]) {\n"
                    << "        atomicAdd64(baseP + " << off << "u, rLo" << u << "[_ri]);\n"
                    << "        atomic_fetch_add_explicit(baseP + " << (off + 2u) << "u, rCnt" << u << "[_ri], memory_order_relaxed);\n"
                    << "      }\n";
            } else if (accKind[a] == 3u) {
                int u = sumGroup[a];
                src << "      if (rCnt" << u << "[_ri]) {\n"
                    << "        uint _lo = uint(rLo" << u << "[_ri]);\n"
                    << "        uint _mid = uint(rLo" << u << "[_ri] >> 32u);\n"
                    << "        uint _o0 = atomic_fetch_add_explicit(baseP + " << off << "u, _lo, memory_order_relaxed);\n"
                    << "        uint _c0 = ((_o0 + _lo) < _o0) ? 1u : 0u;\n"
                    << "        uint _o1 = atomic_fetch_add_explicit(baseP + " << (off + 1u) << "u, _mid + _c0, memory_order_relaxed);\n"
                    << "        uint _c1 = (((_mid + _c0) < _mid) ? 1u : 0u) + (((_o1 + _mid + _c0) < _o1) ? 1u : 0u);\n"
                    << "        atomic_fetch_add_explicit(baseP + " << (off + 2u) << "u, uint(rHi" << u << "[_ri]) + _c1, memory_order_relaxed);\n"
                    << "        atomic_fetch_add_explicit(baseP + " << (off + 3u) << "u, rCnt" << u << "[_ri], memory_order_relaxed);\n"
                    << "      }\n";
            }
        }
        src << "    }\n"
            << "  }\n";
    }
    src << "  if (anyErr) atomic_fetch_or_explicit(statusFlags, 1u, memory_order_relaxed);\n"
        << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  if (tid == 0u && atomic_load_explicit(&sOverflow, memory_order_relaxed)) {\n"
        << "    atomic_fetch_or_explicit(statusFlags, 2u, memory_order_relaxed);\n"
        << "  }\n"
        << "  for (uint s = tid; s < kSlots; s += 256u) {\n"
        << "    uint rep = atomic_load_explicit(&sRep[s], memory_order_relaxed);\n"
        << "    AggGSlotOut outS;\n"
        << "    outS.repRow = rep;\n"
        << "    uint validBit = (rep < rows) ? 1u : 0u;\n"
        << "    uint km = 0u;\n"
        << "    if (validBit) {\n";
    for (U32 k = 0; k < plan.num_keys; ++k) {
        src << "      bool ov" << k << " = false; ulong ok" << k << " = 0ul;\n";
        emitEvalKey(src, k, "rep", "ok" + std::to_string(k), "ov" + std::to_string(k), "ok" + std::to_string(k) + "_");
        src << "      outS.keys[" << k << "u] = ok" << k << "; if (ov" << k << ") km |= (1u << " << (k + 1u) << "u);\n";
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const U32 off = accOff[a];
        const U32 kind = accKind[a];
        const int inDt = aggInputType[a];
        src << "      {\n"
            << "        threadgroup atomic_uint *ap = &sAcc[s * kAccW + " << off << "u];\n";
        if (kind == 0u) {
            src << "        uint c0 = atomic_load_explicit(ap, memory_order_relaxed);\n"
                << "        outS.lo[" << a << "u] = 0ul; outS.hi[" << a << "u] = 0l; outS.cnt[" << a << "u] = ulong(c0);\n";
        } else if (kind == 1u) {
            src << "        uint w0 = atomic_load_explicit(ap + 0u, memory_order_relaxed);\n"
                << "        uint c0 = atomic_load_explicit(ap + 1u, memory_order_relaxed);\n"
                << "        outS.lo[" << a << "u] = ulong(w0); outS.hi[" << a << "u] = 0l; outS.cnt[" << a << "u] = ulong(c0);\n";
        } else if (kind == 2u) {
            src << "        uint w0 = atomic_load_explicit(ap + 0u, memory_order_relaxed);\n"
                << "        uint w1 = atomic_load_explicit(ap + 1u, memory_order_relaxed);\n"
                << "        uint c0 = atomic_load_explicit(ap + 2u, memory_order_relaxed);\n"
                << "        ulong s64 = ulong(w0) | (ulong(w1) << 32u);\n"
                << "        outS.lo[" << a << "u] = s64;\n"
                << "        outS.hi[" << a << "u] = " << (isSignedType(inDt) ? "(long(s64) < 0l ? -1l : 0l)" : "0l") << ";\n"
                << "        outS.cnt[" << a << "u] = ulong(c0);\n";
        } else {
            src << "        uint w0 = atomic_load_explicit(ap + 0u, memory_order_relaxed);\n"
                << "        uint w1 = atomic_load_explicit(ap + 1u, memory_order_relaxed);\n"
                << "        uint w2 = atomic_load_explicit(ap + 2u, memory_order_relaxed);\n"
                << "        uint c0 = atomic_load_explicit(ap + 3u, memory_order_relaxed);\n"
                << "        outS.lo[" << a << "u] = ulong(w0) | (ulong(w1) << 32u);\n"
                << "        outS.hi[" << a << "u] = long(int(w2));\n"
                << "        outS.cnt[" << a << "u] = ulong(c0);\n";
        }
        src << "      }\n";
    }
    src << "    }\n"
        << "    outS.validAndKeyMask = validBit | km;\n"
        << "    blockOut[bid * kSlots + s] = outS;\n"
        << "  }\n}\n";

    id<MTLComputePipelineState> st = getOrCompileJitPipeline(key, src.str(), "jit_agg_g");
    if (!st) return 1;

    struct AggGJitCfg {
        U32 rows, numBlocks, bloomBlocks, sipKeyCol, hasSip, hasGlobalMask;
        ColSlot cols[32];
        U64 aggFilter[10];
        I64 imm[128];
    };
    const size_t slotOutBytes = 8u + size_t(plan.num_keys) * 8u + size_t(plan.num_aggs) * 24u;
    const U32 maxBlocks = (kSmemSlots <= 128u) ? 256u : ((kSmemSlots <= 512u) ? 128u : 64u);
    const U32 numBlocks = std::min<U32>(maxBlocks, std::max<U32>(1u, U32((table.row_count + 8191ull) / 8192ull)));
    const size_t outBufBytes = size_t(numBlocks) * kSmemSlots * slotOutBytes;

    JitScratch cfgBuf, outBuf, statBuf;
    if (!cfgBuf.alloc(sizeof(AggGJitCfg)) || !outBuf.alloc(outBufBytes) || !statBuf.alloc(4)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    auto *cfg = static_cast<AggGJitCfg *>(cfgBuf.ptr);
    std::memset(cfg, 0, sizeof(AggGJitCfg));
    cfg->rows = U32(table.row_count);
    cfg->numBlocks = numBlocks;
    cfg->bloomBlocks = hasSip ? U32(sipBloomOrNull->num_blocks) : 0u;
    cfg->sipKeyCol = mappedSipCol;
    cfg->hasSip = hasSip ? 1u : 0u;
    cfg->hasGlobalMask = plan.d_global_filter_bitmask_or_null != nullptr ? 1u : 0u;
    for (U32 c = 0; c < numCols; ++c) cfg->cols[c] = cols[c];
    for (U32 a = 0; a < plan.num_aggs; ++a) cfg->aggFilter[a] = aggFilterAddrs[a];
    if (hasFilter) {
        for (U32 pc = 0; pc < filtProg.num_instructions; ++pc) {
            cfg->imm[filtImmBase + pc] = filtProg.instructions[pc].imm_i64;
        }
    }
    for (U32 k = 0; k < plan.num_keys; ++k) {
        if (keyHasProg[k]) {
            for (U32 pc = 0; pc < keyProgs[k].num_instructions; ++pc) {
                cfg->imm[keyImmBase[k] + pc] = keyProgs[k].instructions[pc].imm_i64;
            }
        }
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        if (aggHasProg[a]) {
            for (U32 pc = 0; pc < aggProgs[a].num_instructions; ++pc) {
                cfg->imm[aggImmBase[a] + pc] = aggProgs[a].instructions[pc].imm_i64;
            }
        }
    }
    *static_cast<U32 *>(statBuf.ptr) = 0u;

    if (!dispatchPipeline(st, numBlocks, 256u, true,
                          {cfgBuf.ptr, plan.d_global_filter_bitmask_or_null,
                           hasSip ? sipBloomOrNull->d_bloom_words : nullptr,
                           outBuf.ptr, statBuf.ptr})) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    const U32 stFlags = *static_cast<U32 *>(statBuf.ptr);
    if (stFlags & 1u) return TENZZA_AGG_ERR_OVERFLOW;
    if (stFlags & 2u) return 1;

    struct HostKey {
        U64 vals[4]{};
        U32 validMask = 0u;
        bool operator==(const HostKey &o) const {
            return validMask == o.validMask && std::memcmp(vals, o.vals, sizeof(vals)) == 0;
        }
    };
    struct HostGroup {
        HostKey key;
        U32 repRow = 0u;
        __int128 sum[10]{};
        U64 cnt[10]{};
    };

    // Fast open-addressing host merge table (O(1) even for 512..1024 groups!)
    const U32 hCap = std::bit_ceil(std::max<U32>(64u, kGlobalCap * 2u));
    const U32 hMask = hCap - 1u;
    std::vector<U32> ht(hCap, 0xFFFFFFFFu);
    std::vector<HostGroup> groups;
    groups.reserve(std::min<U32>(kGlobalCap, 256u));

    const auto *rawSlots = static_cast<const uint8_t *>(outBuf.ptr);
    const size_t nKeys = plan.num_keys;
    const size_t nAggs = plan.num_aggs;
    for (U32 b = 0; b < numBlocks; ++b) {
        for (U32 s = 0; s < kSmemSlots; ++s) {
            const auto *p = rawSlots + (size_t(b) * kSmemSlots + s) * slotOutBytes;
            U32 repRow = 0u, vm = 0u;
            std::memcpy(&repRow, p, 4);
            std::memcpy(&vm, p + 4, 4);
            if ((vm & 1u) == 0u) continue;
            HostKey hk{};
            hk.validMask = vm >> 1u;
            const auto *keyArr = reinterpret_cast<const U64 *>(p + 8);
            for (size_t k = 0; k < nKeys; ++k) hk.vals[k] = keyArr[k];
            const auto *loArr = reinterpret_cast<const U64 *>(p + 8 + nKeys * 8);
            const auto *hiArr = reinterpret_cast<const I64 *>(p + 8 + nKeys * 8 + nAggs * 8);
            const auto *cntArr = reinterpret_cast<const U64 *>(p + 8 + nKeys * 8 + nAggs * 16);

            U64 hh = 0xCBF29CE484222325ULL ^ hk.validMask;
            for (size_t k = 0; k < nKeys; ++k) {
                hh ^= hk.vals[k] * 0x9E3779B97F4A7C15ULL;
                hh ^= (hh >> 33u);
                hh *= 0xFF51AFD7ED558CCDULL;
            }
            U32 slot = U32(hh) & hMask;
            U32 gIdx = 0xFFFFFFFFu;
            while (true) {
                U32 cur = ht[slot];
                if (cur == 0xFFFFFFFFu) {
                    if (groups.size() >= kGlobalCap) return 1;
                    gIdx = U32(groups.size());
                    ht[slot] = gIdx;
                    HostGroup ng{};
                    ng.key = hk;
                    ng.repRow = repRow;
                    groups.push_back(ng);
                    break;
                }
                if (groups[cur].key == hk) { gIdx = cur; break; }
                slot = (slot + 1u) & hMask;
            }
            auto &g = groups[gIdx];
            if (repRow < g.repRow) g.repRow = repRow;
            for (size_t a = 0; a < nAggs; ++a) {
                const int aop = plan.aggs[a].agg_op;
                if (aop == TENZZA_AGG_OP_MIN || aop == TENZZA_AGG_OP_MAX) {
                    if (cntArr[a] > 0ull) {
                        U32 curOk = U32(loArr[a]);
                        if (g.cnt[a] == 0ull) {
                            g.sum[a] = static_cast<__int128>(curOk);
                        } else {
                            U32 prevOk = U32(static_cast<U64>(g.sum[a]));
                            if ((aop == TENZZA_AGG_OP_MIN && curOk < prevOk) ||
                                (aop == TENZZA_AGG_OP_MAX && curOk > prevOk)) {
                                g.sum[a] = static_cast<__int128>(curOk);
                            }
                        }
                        g.cnt[a] += cntArr[a];
                    }
                } else {
                    __int128 pv = (static_cast<__int128>(hiArr[a]) << 64) | static_cast<unsigned __int128>(loArr[a]);
                    g.sum[a] += pv;
                    g.cnt[a] += cntArr[a];
                }
            }
        }
    }

    const U64 gCount = groups.size();
    if (gCount > out.capacity_groups) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    out.out_num_groups = gCount;
    out.executed_variant = TENZZA_AGG_VARIANT_A1_SMEM_DIRECT;
    out.peak_scratch_bytes = sizeof(AggGJitCfg) + outBufBytes + 4u;
    out.spill_triggered = 0u;
    out.partitions_processed = 1u;

    if (out.d_rep_row_ids_out) {
        for (U64 g = 0; g < gCount; ++g) out.d_rep_row_ids_out[g] = groups[g].repRow;
    }

    const size_t maskBytes = ((gCount + 63ull) / 64ull) * 8ull;
    if (out.out_key_cols) {
        for (U32 k = 0; k < plan.num_keys; ++k) {
            auto &dst = out.out_key_cols[k];
            const U32 w = kTypeWidths[dst.dtype];
            if (dst.d_valid_bits) std::memset(dst.d_valid_bits, 0, maskBytes);
            bool anyNull = false;
            for (U64 g = 0; g < gCount; ++g) {
                const bool ok = (groups[g].key.validMask & (1u << k)) != 0u;
                if (!ok) {
                    anyNull = true;
                    std::memset(static_cast<uint8_t *>(dst.d_data) + g * w, 0, w);
                    continue;
                }
                if (dst.d_valid_bits) dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
                U64 raw = groups[g].key.vals[k];
                std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * w, &raw, w);
            }
            dst.row_count = gCount;
            dst.has_nulls = anyNull ? 1u : 0u;
        }
    }

    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        auto &dst = out.out_agg_cols[a];
        const U32 w = kTypeWidths[dst.dtype];
        if (dst.d_valid_bits) std::memset(dst.d_valid_bits, 0, maskBytes);
        bool anyNull = false;
        void *avgStatePtr = nullptr;
        if ((op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) && gCount > 0ull) {
            if (tenzza_device_alloc(gCount * 16ull, &avgStatePtr, 0)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        for (U64 g = 0; g < gCount; ++g) {
            const U64 cnt = groups[g].cnt[a];
            const __int128 sum = groups[g].sum[a];
            bool valid = true;
            if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
                U64 c = cnt;
                std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * w, &c, w);
            } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
                if (cnt == 0ull) {
                    valid = false;
                    std::memset(static_cast<uint8_t *>(dst.d_data) + g * w, 0, w);
                } else {
                    U32 ok32 = U32(static_cast<U64>(sum));
                    U64 raw = 0ull;
                    if (inDt <= TENZZA_DTYPE_I32) {
                        raw = U64(I64(int32_t(ok32 ^ 0x80000000u)));
                    } else if (inDt == TENZZA_DTYPE_F32) {
                        U32 fb = (ok32 == 0xFFFFFFFFu) ? 0x7FC00000u
                               : ((ok32 & 0x80000000u) ? (ok32 ^ 0x80000000u) : ~ok32);
                        raw = U64(fb);
                    } else {
                        raw = U64(ok32);
                    }
                    std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * w, &raw, w);
                }
            } else if (op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
                if (cnt == 0ull) {
                    valid = false;
                    std::memset(static_cast<uint8_t *>(dst.d_data) + g * w, 0, w);
                    if (avgStatePtr) std::memset(static_cast<uint8_t *>(avgStatePtr) + g * 16ull, 0, 16u);
                } else {
                    double sF64 = static_cast<double>(sum);
                    double avg = sF64 / static_cast<double>(cnt);
                    if (dst.dtype == TENZZA_DTYPE_F32) {
                        float f = static_cast<float>(avg);
                        std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * 4ull, &f, 4u);
                    } else {
                        std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * 8ull, &avg, 8u);
                    }
                    if (avgStatePtr) {
                        U64 bits = 0ull;
                        std::memcpy(&bits, &sF64, 8u);
                        auto *ap = static_cast<U64 *>(avgStatePtr);
                        ap[g * 2ull] = bits;
                        ap[g * 2ull + 1ull] = cnt;
                    }
                }
            } else {
                if (cnt == 0ull) {
                    valid = false;
                    std::memset(static_cast<uint8_t *>(dst.d_data) + g * w, 0, w);
                } else if (dst.dtype == TENZZA_DTYPE_I128) {
                    std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * 16ull, &sum, 16u);
                } else if (dst.dtype == TENZZA_DTYPE_F64) {
                    double dv = static_cast<double>(sum);
                    std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * 8ull, &dv, 8u);
                } else if (dst.dtype == TENZZA_DTYPE_I64) {
                    if (sum < static_cast<__int128>(INT64_MIN) || sum > static_cast<__int128>(INT64_MAX)) {
                        if (avgStatePtr) tenzza_device_free(avgStatePtr, 0);
                        return TENZZA_AGG_ERR_OVERFLOW;
                    }
                    I64 v = static_cast<I64>(sum);
                    std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * 8ull, &v, 8u);
                } else if (dst.dtype == TENZZA_DTYPE_U64) {
                    U64 v = static_cast<U64>(sum);
                    std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * 8ull, &v, 8u);
                } else {
                    U64 v = static_cast<U64>(sum);
                    std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * w, &v, w);
                }
            }
            if (valid) {
                if (dst.d_valid_bits) dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
            } else {
                anyNull = true;
            }
        }
        if (avgStatePtr) {
            void *prev = m8::exchangeAverage(dst.d_data, avgStatePtr);
            if (prev) tenzza_device_free(prev, 0);
        }
        dst.row_count = gCount;
        dst.has_nulls = anyNull ? 1u : 0u;
    }
    return TENZZA_AGG_OK;
}

} // namespace m8
