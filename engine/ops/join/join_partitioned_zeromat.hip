// SPDX-License-Identifier: Apache-2.0
// Unified Zero-Materialization Join -> Agg Sink Entrypoints:
//   1. Fast Fused Path: Single-pass StageIR ProbeBrick -> AggSink via
//      tenzza::jit::TryRunStageProbeAgg (zero intermediate (probe_rid, build_rid) HBM).
//   2. Clean GPU Two-Step Fallback: Pure-GPU stage-by-stage join + compose_row_ids +
//      tenzza_prim_gather + tenzza_agg_eval_fused (zero CPU fallback, exact DuckDB parity).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include "expr/jit_codegen/stage_launch_gpu.hpp"
#include "ops/join/join_probe_internal.hpp"
#include "runtime/runtime_policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace tenzza::join::core {
namespace {

inline int32_t MapAggStatusToJoinStatus(int32_t rc) noexcept {
    switch (rc) {
    case TENZZA_AGG_OK: return TENZZA_JOIN_OK;
    case TENZZA_AGG_ERR_INVALID_ARG: return TENZZA_JOIN_ERR_INVALID_ARG;
    case TENZZA_AGG_ERR_UNSUPPORTED: return TENZZA_JOIN_ERR_UNSUPPORTED;
    case TENZZA_AGG_ERR_NON_BINARY_COLLATION: return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    case TENZZA_AGG_ERR_DEVICE_ALLOC: return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    case TENZZA_AGG_ERR_KERNEL_LAUNCH: return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    case TENZZA_AGG_ERR_OVERFLOW: return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
    case TENZZA_AGG_ERR_BUFFER_TOO_SMALL: return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    case TENZZA_ERR_CANCELLED: return TENZZA_ERR_CANCELLED;
    default: return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
}

inline int32_t MapPrimStatusToJoinStatus(int32_t rc) noexcept {
    switch (rc) {
    case TENZZA_PRIM_OK: return TENZZA_JOIN_OK;
    case TENZZA_PRIM_ERR_INVALID_ARG: return TENZZA_JOIN_ERR_INVALID_ARG;
    case TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE:
    case TENZZA_PRIM_ERR_UNSUPPORTED: return TENZZA_JOIN_ERR_UNSUPPORTED;
    case TENZZA_PRIM_ERR_DEVICE_ALLOC: return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    case TENZZA_PRIM_ERR_OVERFLOW: return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
    case TENZZA_PRIM_ERR_CANCELLED: return TENZZA_ERR_CANCELLED;
    default: return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
}

inline bool IsSignedIntKeyDType(int32_t dt) noexcept {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 ||
           dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}

inline bool IsCountIntegerDType(int32_t dt) noexcept {
    return dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 ||
           dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8;
}

inline bool IsStageProbeSupportedAggOp(int32_t op) noexcept {
    switch (op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
    case TENZZA_AGG_OP_COUNT_DISTINCT:
    case TENZZA_AGG_OP_SUM_I128:
    case TENZZA_AGG_OP_SUM_F64:
    case TENZZA_AGG_OP_AVG:
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
    case TENZZA_AGG_OP_SUM_CHECKED_I128:
    case TENZZA_AGG_OP_AVG_CHECKED_I128:
        return true;
    default:
        return false;
    }
}

__global__ void SumCountColToU64Kernel(const void *d_data, int32_t dtype, uint64_t n, U64 *d_out) {
    __shared__ uint64_t s_red[kBlockThreads];
    uint64_t local = 0ULL;
    TENZZA_HJ_GSTRIDE(i, n) {
        switch (dtype) {
        case TENZZA_DTYPE_I64: local += static_cast<uint64_t>(static_cast<const int64_t *>(d_data)[i]); break;
        case TENZZA_DTYPE_U64: local += static_cast<const uint64_t *>(d_data)[i]; break;
        case TENZZA_DTYPE_I32: local += static_cast<uint64_t>(static_cast<const int32_t *>(d_data)[i]); break;
        case TENZZA_DTYPE_U32: local += static_cast<uint64_t>(static_cast<const uint32_t *>(d_data)[i]); break;
        case TENZZA_DTYPE_I16: local += static_cast<uint64_t>(static_cast<const int16_t *>(d_data)[i]); break;
        case TENZZA_DTYPE_U16: local += static_cast<uint64_t>(static_cast<const uint16_t *>(d_data)[i]); break;
        case TENZZA_DTYPE_I8:  local += static_cast<uint64_t>(static_cast<const int8_t *>(d_data)[i]); break;
        case TENZZA_DTYPE_U8:  local += static_cast<uint64_t>(static_cast<const uint8_t *>(d_data)[i]); break;
        default: break;
        }
    }
    const uint64_t tot = BlockReduceSum256U64(local, s_red);
    if (threadIdx.x == 0u && tot > 0ULL) atomicAdd(d_out, static_cast<U64>(tot));
}

__global__ void PopcountMaskU64Kernel(const uint64_t *d_bits, uint64_t n, U64 *d_out) {
    __shared__ uint64_t s_red[kBlockThreads];
    const uint64_t nw = BitWords(n);
    uint64_t local = 0ULL;
    TENZZA_HJ_GSTRIDE(w, nw) {
        uint64_t word = d_bits[w];
        const uint64_t rem = n - (w << 6u);
        if (rem < 64ULL) word &= ((1ULL << rem) - 1ULL);
        local += static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
    }
    const uint64_t tot = BlockReduceSum256U64(local, s_red);
    if (threadIdx.x == 0u && tot > 0ULL) atomicAdd(d_out, static_cast<U64>(tot));
}

__global__ void GatherBitmaskByRowIdsKernel(const uint64_t *d_src_bits, const int32_t *d_rids,
                                            uint64_t n, uint64_t *d_dst_bits) {
    const uint64_t nw = BitWords(n);
    TENZZA_HJ_GSTRIDE(w, nw) {
        uint64_t out_word = 0ULL;
        const uint64_t base = w << 6u;
        const uint64_t lim = (base + 64ULL < n) ? (base + 64ULL) : n;
        for (uint64_t r = base; r < lim; ++r) {
            const int32_t rid = d_rids[r];
            if (rid >= 0 && RowIsValid(d_src_bits, static_cast<uint64_t>(rid))) {
                out_word |= (1ULL << (r - base));
            }
        }
        d_dst_bits[w] = out_word;
    }
}

__global__ void RemapRepRowIdsKernel(uint32_t *d_rep_ids, const int32_t *d_probe_rids,
                                     uint64_t num_groups, uint64_t joined_rows) {
    TENZZA_HJ_GSTRIDE(g, num_groups) {
        const uint32_t idx = d_rep_ids[g];
        if (idx < joined_rows) {
            const int32_t pr = d_probe_rids[idx];
            d_rep_ids[g] = (pr >= 0) ? static_cast<uint32_t>(pr) : 0u;
        }
    }
}

int32_t SumCountColToHost(const TenzzaColumnView &col, uint64_t n, int32_t device_id,
                          uint64_t &sum_out) {
    sum_out = 0ULL;
    if (n == 0ULL) return TENZZA_JOIN_OK;
    if (!col.d_data || !IsCountIntegerDType(col.dtype)) return TENZZA_JOIN_ERR_INVALID_ARG;
    const size_t need = kScratchAlign * 2u;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    hipStream_t st = sc.stream();
    StreamSyncGuard guard(st);
    if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    guard.dirty = true;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_sum = ba.Alloc<U64>(1u);
    if (!d_sum || !ZeroAsync(d_sum, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    SumCountColToU64Kernel<<<GridFor(n), kBlockThreads, 0, st>>>(col.d_data, col.dtype, n, d_sum);
    U64 h_sum = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_sum, d_sum, sizeof(U64), hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    sum_out = static_cast<uint64_t>(h_sum);
    return TENZZA_JOIN_OK;
}

int32_t PopcountMaskToHost(const uint64_t *d_bits, uint64_t n, int32_t device_id,
                           uint64_t &cnt_out) {
    cnt_out = 0ULL;
    if (n == 0ULL) return TENZZA_JOIN_OK;
    if (!d_bits) {
        cnt_out = n;
        return TENZZA_JOIN_OK;
    }
    const size_t need = kScratchAlign * 2u;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    hipStream_t st = sc.stream();
    StreamSyncGuard guard(st);
    if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    guard.dirty = true;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_cnt = ba.Alloc<U64>(1u);
    if (!d_cnt || !ZeroAsync(d_cnt, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    PopcountMaskU64Kernel<<<GridFor(BitWords(n)), kBlockThreads, 0, st>>>(d_bits, n, d_cnt);
    U64 h_cnt = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_cnt, d_cnt, sizeof(U64), hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    cnt_out = static_cast<uint64_t>(h_cnt);
    return TENZZA_JOIN_OK;
}

void ZeroEmptyVarcharKeyOffs(TenzzaAggResultDesc *agg_res, uint32_t num_keys, int32_t device_id) {
    if (!agg_res || agg_res->out_num_groups != 0ULL || !agg_res->out_key_cols || num_keys == 0u) {
        return;
    }
    bool any_vc = false;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (agg_res->out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR &&
            agg_res->out_key_cols[k].d_offs != nullptr) {
            any_vc = true;
            break;
        }
    }
    if (!any_vc) return;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return;
    hipStream_t st = sc.stream();
    if (!fence.Wait(st)) return;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (agg_res->out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR &&
            agg_res->out_key_cols[k].d_offs != nullptr) {
            (void)hipMemsetAsync(agg_res->out_key_cols[k].d_offs, 0, sizeof(uint32_t), st);
        }
    }
    (void)hipStreamSynchronize(st);
}

// Remaps C-ABI combined column indices [build_0..build_{P-1}, probe] to an arbitrary
// target mapping vector `col_map[ci]`. Returns false if any referenced column is unmapped
// or exceeds uint8_t instruction operand width.
bool RemapExprColumns(const TenzzaExprProgramDesc &src, const std::vector<uint32_t> &col_map,
                      uint32_t new_num_inputs, TenzzaExprProgramDesc &dst) {
    dst = src;
    dst.num_inputs = (new_num_inputs <= 255u) ? static_cast<uint8_t>(new_num_inputs) : 0u;
    const uint16_t nins = std::min<uint16_t>(dst.num_instructions, TENZZA_EXPR_MAX_INSTRUCTIONS);
    for (uint16_t pc = 0u; pc < nins; ++pc) {
        auto &ins = dst.instructions[pc];
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        if (ins.src0_reg >= col_map.size()) return false;
        const uint32_t mapped = col_map[ins.src0_reg];
        if (mapped == UINT32_MAX || mapped > 255u) return false;
        ins.src0_reg = static_cast<uint8_t>(mapped);
    }
    return true;
}

bool ValidateAggColsAgainstBuildKinds(const TenzzaTableDesc *build_tables,
                                      uint32_t num_build_tables,
                                      const TenzzaTableDesc *probe_table,
                                      const TenzzaJoinPlanDesc *stage_plans,
                                      const TenzzaAggPlanDesc *agg_plan,
                                      const std::vector<uint32_t> &bbase) {
    const uint32_t total_build_cols = bbase[num_build_tables];
    const uint32_t total_cols = total_build_cols + probe_table->num_cols;
    std::vector<uint8_t> ref_mask(total_cols, 0u);
    MarkAggReferencedCols(agg_plan, ref_mask);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const int32_t jk = stage_plans[s].join_kind;
        if (jk != TENZZA_JOIN_MARK && jk != TENZZA_JOIN_ANTI && jk != TENZZA_JOIN_SEMI) continue;
        for (uint32_t c = 0u; c < build_tables[s].num_cols; ++c) {
            if (ref_mask[bbase[s] + c] != 0u) return false;
        }
    }
    return true;
}

// ===========================================================================
// Path 1: Fast Single-Pass StageIR ProbeBrick -> AggSink (Zero Intermediate HBM)
// ===========================================================================

int32_t TryExecuteStageProbeAgg(const TenzzaTableDesc *build_tables,
                                uint32_t num_build_tables,
                                const TenzzaTableDesc *probe_table,
                                const TenzzaJoinPlanDesc *stage_plans,
                                const TenzzaAggPlanDesc *agg_plan,
                                TenzzaAggResultDesc *agg_result_inout,
                                TenzzaJoinResultDesc *join_result_or_null,
                                const std::vector<uint32_t> &bbase,
                                int32_t device_id,
                                bool &handled_out) {
    handled_out = false;
    if (num_build_tables == 0u || num_build_tables > tenzza::jit::kStageMaxProbes) {
        return TENZZA_JOIN_OK;
    }
    if (tenzza::runtime::IsSpecializationsDisabledEffective(nullptr)) {
        return TENZZA_JOIN_OK;
    }
    if (!agg_plan || !agg_result_inout || !agg_plan->aggs || !agg_result_inout->out_agg_cols) {
        return TENZZA_JOIN_OK;
    }
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        if (stage_plans[s].residual_expr_or_null != nullptr &&
            tenzza::runtime::IsSpecializationsDisabledEffective(
                stage_plans[s].residual_expr_or_null)) {
            return TENZZA_JOIN_OK;
        }
    }
    if (agg_plan->keys != nullptr) {
        const uint32_t nk_chk = std::min<uint32_t>(agg_plan->num_keys, TENZZA_AGG_MAX_KEYS);
        for (uint32_t k = 0u; k < nk_chk; ++k) {
            if (agg_plan->keys[k].is_expr != 0u &&
                agg_plan->keys[k].expr_program_or_null != nullptr &&
                tenzza::runtime::IsSpecializationsDisabledEffective(
                    agg_plan->keys[k].expr_program_or_null)) {
                return TENZZA_JOIN_OK;
            }
        }
    }
    {
        const uint32_t na_chk = std::min<uint32_t>(agg_plan->num_aggs, TENZZA_AGG_MAX_AGGS);
        for (uint32_t a = 0u; a < na_chk; ++a) {
            if (agg_plan->aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                agg_plan->aggs[a].has_expr_input != 0u &&
                agg_plan->aggs[a].expr_input_or_null != nullptr &&
                tenzza::runtime::IsSpecializationsDisabledEffective(
                    agg_plan->aggs[a].expr_input_or_null)) {
                return TENZZA_JOIN_OK;
            }
        }
    }
    if (agg_plan->has_limit != 0u || agg_plan->num_keys > tenzza::jit::kStageMaxKeys ||
        agg_plan->num_aggs == 0u) {
        return TENZZA_JOIN_OK;
    }
    const bool is_grouped = (agg_plan->num_keys > 0u);
    const uint32_t max_aggs =
        is_grouped ? tenzza::jit::kStageMaxGroupedAggs : tenzza::jit::kStageMaxAggs;
    if (agg_plan->num_aggs > max_aggs) return TENZZA_JOIN_OK;
    if (is_grouped && (!agg_plan->keys ||
                       (agg_result_inout->d_rep_row_ids_out && !agg_result_inout->out_key_cols))) {
        return TENZZA_JOIN_OK;
    }
    if (probe_table->row_count >= static_cast<uint64_t>(INT32_MAX)) return TENZZA_JOIN_OK;

    const uint32_t total_build_cols = bbase[num_build_tables];
    const uint32_t probe_cols = probe_table->num_cols;
    const uint32_t total_cols = total_build_cols + probe_cols;

    // Early cheap check on agg specs before building hash tables.
    bool any_distinct_or_checked = false;
    int32_t existing_count_idx = -1;
    for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
        const auto &as = agg_plan->aggs[a];
        if (!IsStageProbeSupportedAggOp(as.agg_op) ||
            as.collation_is_non_binary != 0u ||
            as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_JOIN_OK;
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT ||
            as.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
            as.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            any_distinct_or_checked = true;
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR && as.has_filter_mask == 0u &&
            existing_count_idx < 0 &&
            IsCountIntegerDType(agg_result_inout->out_agg_cols[a].dtype)) {
            existing_count_idx = static_cast<int32_t>(a);
        }
    }
    for (uint32_t k = 0u; k < agg_plan->num_keys; ++k) {
        const auto &ks = agg_plan->keys[k];
        if (ks.collation_is_non_binary != 0u) return TENZZA_JOIN_OK;
        if (ks.is_expr == 0u) {
            if (ks.col_idx >= total_cols) return TENZZA_JOIN_OK;
            const bool is_probe_col = (ks.col_idx >= total_build_cols);
            const TenzzaColumnView *cv = nullptr;
            if (is_probe_col) {
                cv = &probe_table->cols[ks.col_idx - total_build_cols];
            } else {
                uint32_t ow = 0u;
                while (ow + 1u < num_build_tables && bbase[ow + 1u] <= ks.col_idx) ++ow;
                cv = &build_tables[ow].cols[ks.col_idx - bbase[ow]];
            }
            // StageIR ProbeBrick does not support build-side flat VARCHAR group keys.
            if (cv->dtype == TENZZA_DTYPE_VARCHAR && cv->storage_kind == TENZZA_STORAGE_FLAT) {
                if (!is_probe_col || agg_plan->num_keys != 1u ||
                    (probe_table->row_count > 0ULL &&
                     cv->byte_count > probe_table->row_count * 15ULL)) {
                    return TENZZA_JOIN_OK;
                }
            }
        }
    }

    // If caller requires join_result_or_null->out_match_count and plan lacks an unfiltered
    // COUNT(*), append 1 scratch COUNT(*) agg when capacity & agg-slot budget allow.
    const bool need_scratch_count = (join_result_or_null != nullptr && existing_count_idx < 0);
    if (need_scratch_count) {
        if (agg_plan->num_aggs >= max_aggs) return TENZZA_JOIN_OK;
        const uint64_t eff_cap = is_grouped ? agg_result_inout->capacity_groups : 1ULL;
        if (eff_cap > (8ULL << 20)) return TENZZA_JOIN_OK; // cap scratch count col at 64 MiB
    }

    // Validate per-stage join key eligibility for ProbeBrick OP3 inline-key HTs.
    struct StageKeyBinding {
        uint8_t pk_tid = 0u; // 0 = probe table, 1..s = prior build table
        uint32_t pk_col = 0u;
        uint32_t bk_col = 0u;
        uint8_t inline_mode = 0u;
        uint8_t is_signed = 0u;
        bool is_ndf = false;
        bool dedup_build = false;
        tenzza::jit::StageProbeKind probe_kind = tenzza::jit::StageProbeKind::UNIQUE_INNER;
    };
    std::vector<StageKeyBinding> bindings(num_build_tables);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const auto &sp = stage_plans[s];
        if (sp.num_keys != 1u || !sp.keys) return TENZZA_JOIN_OK;
        const auto &ks = sp.keys[0];
        if (ks.cmp_op != TENZZA_JOIN_CMP_EQ || ks.collation_is_non_binary != 0u ||
            ks.has_expr_key != 0u) {
            return TENZZA_JOIN_OK;
        }
        const bool is_ndf =
            (ks.is_not_distinct_from != 0u) || ((sp.is_not_distinct_from_mask & 1u) != 0u);
        if (is_ndf && sp.join_kind == TENZZA_JOIN_MARK) {
            return TENZZA_JOIN_OK;
        }
        if (ks.build_col_idx >= build_tables[s].num_cols || !build_tables[s].cols) {
            return TENZZA_JOIN_OK;
        }
        const TenzzaColumnView &bcol = build_tables[s].cols[ks.build_col_idx];
        uint8_t pk_tid = 0u;
        uint32_t pk_col = 0u;
        const TenzzaColumnView *pcol = nullptr;
        if (ks.probe_col_idx < probe_cols) {
            if (!probe_table->cols) return TENZZA_JOIN_OK;
            pk_tid = 0u;
            pk_col = ks.probe_col_idx;
            pcol = &probe_table->cols[pk_col];
        } else if (s > 0u) {
            const uint32_t si = ks.probe_col_idx - probe_cols;
            if (si >= bbase[s]) return TENZZA_JOIN_OK;
            uint32_t ow = 0u;
            while (ow + 1u < s && bbase[ow + 1u] <= si) ++ow;
            pk_tid = static_cast<uint8_t>(ow + 1u);
            pk_col = si - bbase[ow];
            if (!build_tables[ow].cols) return TENZZA_JOIN_OK;
            pcol = &build_tables[ow].cols[pk_col];
        } else {
            return TENZZA_JOIN_OK;
        }
        if (bcol.dtype != pcol->dtype || !IsFixed64JoinKeyDType(bcol.dtype) ||
            bcol.d_indexed_row_ids != nullptr || pcol->d_indexed_row_ids != nullptr) {
            return TENZZA_JOIN_OK;
        }
        const uint8_t imode = SelectInlineKeyMode(bcol.dtype);
        if (imode != 1u && imode != 2u) return TENZZA_JOIN_OK;

        auto &bd = bindings[s];
        bd.pk_tid = pk_tid;
        bd.pk_col = pk_col;
        bd.bk_col = ks.build_col_idx;
        bd.inline_mode = imode;
        bd.is_signed = IsSignedIntKeyDType(bcol.dtype) ? 1u : 0u;
        bd.is_ndf = is_ndf;
        switch (sp.join_kind) {
        case TENZZA_JOIN_INNER: bd.probe_kind = tenzza::jit::StageProbeKind::UNIQUE_INNER; break;
        case TENZZA_JOIN_LEFT:  bd.probe_kind = tenzza::jit::StageProbeKind::UNIQUE_LEFT; break;
        case TENZZA_JOIN_SEMI:  bd.probe_kind = tenzza::jit::StageProbeKind::SEMI; break;
        case TENZZA_JOIN_ANTI:  bd.probe_kind = tenzza::jit::StageProbeKind::ANTI; break;
        case TENZZA_JOIN_MARK:  bd.probe_kind = tenzza::jit::StageProbeKind::MARK; break;
        default: return TENZZA_JOIN_OK;
        }
        bd.dedup_build =
            (sp.join_kind == TENZZA_JOIN_SEMI || sp.join_kind == TENZZA_JOIN_ANTI ||
             sp.join_kind == TENZZA_JOIN_MARK) &&
            (sp.residual_expr_or_null == nullptr);
    }

    // Build StageIR combined column map: C ABI [build_0..build_{P-1}, probe] ->
    // StageIR [probe (0..probe_cols-1), build_0..build_{P-1} (probe_cols..)].
    std::vector<uint32_t> stage_col_map(total_cols, UINT32_MAX);
    for (uint32_t ci = 0u; ci < total_cols; ++ci) {
        stage_col_map[ci] =
            (ci >= total_build_cols) ? (ci - total_build_cols) : (probe_cols + ci);
    }

    // Copy table/column views and normalize missing per-column row_count fields.
    std::array<TenzzaTableDesc, 1u + tenzza::jit::kStageMaxProbes> stage_tables{};
    std::vector<std::vector<TenzzaColumnView>> stage_col_vecs(1u + num_build_tables);
    auto copy_table = [&](uint32_t dst_idx, const TenzzaTableDesc &src) {
        stage_tables[dst_idx] = src;
        stage_col_vecs[dst_idx].resize(src.num_cols);
        for (uint32_t c = 0u; c < src.num_cols; ++c) {
            TenzzaColumnView cv = src.cols[c];
            if (cv.row_count == 0ULL) cv.row_count = src.row_count;
            stage_col_vecs[dst_idx][c] = cv;
        }
        stage_tables[dst_idx].cols =
            stage_col_vecs[dst_idx].empty() ? nullptr : stage_col_vecs[dst_idx].data();
    };
    copy_table(0u, *probe_table);
    for (uint32_t s = 0u; s < num_build_tables; ++s) copy_table(1u + s, build_tables[s]);

    // Remap residual, key, and aggregate expressions to StageIR column order.
    std::vector<TenzzaExprProgramDesc> stage_residuals(num_build_tables);
    std::vector<uint8_t> has_stage_residual(num_build_tables, 0u);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        if (stage_plans[s].residual_expr_or_null != nullptr) {
            if (!RemapExprColumns(*stage_plans[s].residual_expr_or_null, stage_col_map, total_cols,
                                  stage_residuals[s])) {
                return TENZZA_JOIN_OK;
            }
            has_stage_residual[s] = 1u;
        }
    }

    std::vector<TenzzaAggKeySpec> stage_keys(agg_plan->num_keys);
    std::vector<TenzzaExprProgramDesc> stage_key_progs(agg_plan->num_keys);
    for (uint32_t k = 0u; k < agg_plan->num_keys; ++k) {
        stage_keys[k] = agg_plan->keys[k];
        if (stage_keys[k].is_expr != 0u) {
            if (!stage_keys[k].expr_program_or_null ||
                !RemapExprColumns(*stage_keys[k].expr_program_or_null, stage_col_map, total_cols,
                                  stage_key_progs[k])) {
                return TENZZA_JOIN_OK;
            }
            stage_keys[k].expr_program_or_null = &stage_key_progs[k];
        } else {
            if (stage_keys[k].col_idx >= total_cols) return TENZZA_JOIN_OK;
            stage_keys[k].col_idx = stage_col_map[stage_keys[k].col_idx];
        }
    }

    const uint32_t work_num_aggs = agg_plan->num_aggs + (need_scratch_count ? 1u : 0u);
    std::vector<TenzzaAggSpec> stage_aggs(work_num_aggs);
    std::vector<TenzzaExprProgramDesc> stage_agg_progs(agg_plan->num_aggs);
    for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
        stage_aggs[a] = agg_plan->aggs[a];
        if (stage_aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (stage_aggs[a].has_expr_input != 0u) {
            if (!stage_aggs[a].expr_input_or_null ||
                !RemapExprColumns(*stage_aggs[a].expr_input_or_null, stage_col_map, total_cols,
                                  stage_agg_progs[a])) {
                return TENZZA_JOIN_OK;
            }
            stage_aggs[a].expr_input_or_null = &stage_agg_progs[a];
        } else {
            if (stage_aggs[a].value_col_idx >= total_cols) return TENZZA_JOIN_OK;
            stage_aggs[a].value_col_idx = stage_col_map[stage_aggs[a].value_col_idx];
        }
    }
    if (need_scratch_count) {
        TenzzaAggSpec cs{};
        cs.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        stage_aggs[agg_plan->num_aggs] = cs;
    }

    TenzzaAggPlanDesc stage_agg_plan = *agg_plan;
    stage_agg_plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    stage_agg_plan.num_aggs = work_num_aggs;
    stage_agg_plan.keys = stage_keys.empty() ? nullptr : stage_keys.data();
    stage_agg_plan.aggs = stage_aggs.data();

    // Build OP3 inline-key hash tables for all non-empty build stages.
    OwnedTempPool ht_pool(device_id);
    std::vector<JoinKeyColumnDevice> bkey_devs(num_build_tables);
    std::vector<uint64_t> ht_caps(num_build_tables, 0ULL);
    std::vector<JoinHashSlot16 *> d_slots_arr(num_build_tables, nullptr);
    std::vector<uint32_t *> d_dup_arr(num_build_tables, nullptr);

    bool any_nonempty_build = false;
    uint64_t total_ht_bytes = 0ULL;
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const uint64_t brows = build_tables[s].row_count;
        if (brows == 0ULL) continue;
        any_nonempty_build = true;
        const int32_t krc = BuildJoinKeyColumnDev(
            build_tables[s].cols[bindings[s].bk_col], brows, 0u, ht_pool, bkey_devs[s]);
        if (krc != TENZZA_JOIN_OK) return TENZZA_JOIN_OK;

        const uint64_t cap = NextPow2(std::max<uint64_t>(64ULL, brows * 2ULL));
        const uint64_t alloc_slots = (bindings[s].inline_mode == 2u) ? (cap + 1ULL) : cap;
        size_t slot_bytes = 0u;
        size_t dup_bytes = 0u;
        if (MulOvf(static_cast<size_t>(alloc_slots), sizeof(JoinHashSlot16), &slot_bytes) ||
            (!bindings[s].dedup_build &&
             MulOvf(static_cast<size_t>(brows), sizeof(uint32_t), &dup_bytes))) {
            return TENZZA_JOIN_OK;
        }
        total_ht_bytes += static_cast<uint64_t>(slot_bytes) + static_cast<uint64_t>(dup_bytes);
        if (stage_plans[s].vram_budget_bytes > 0ULL &&
            total_ht_bytes > stage_plans[s].vram_budget_bytes) {
            return TENZZA_JOIN_OK;
        }
        ht_caps[s] = cap;
        d_slots_arr[s] = ht_pool.Alloc<JoinHashSlot16>(static_cast<size_t>(alloc_slots));
        if (!d_slots_arr[s]) return TENZZA_JOIN_OK;
        if (!bindings[s].dedup_build) {
            d_dup_arr[s] = ht_pool.Alloc<uint32_t>(static_cast<size_t>(brows));
            if (!d_dup_arr[s]) return TENZZA_JOIN_OK;
        }
    }

    std::vector<uint32_t> h_meta(static_cast<size_t>(num_build_tables) * 2u, 0u);
    if (any_nonempty_build) {
        const size_t meta_need = AlignUp(h_meta.size() * sizeof(uint32_t)) + kScratchAlign;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            LaneFor(meta_need), meta_need, device_id);
        if (!sc || !sc.Ensure(meta_need, kScratchAlign, device_id)) return TENZZA_JOIN_OK;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return TENZZA_JOIN_OK;
        guard.dirty = true;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<uint32_t>(h_meta.size());
        if (!d_meta || !ZeroAsync(d_meta, h_meta.size(), st)) return TENZZA_JOIN_OK;

        for (uint32_t s = 0u; s < num_build_tables; ++s) {
            const uint64_t brows = build_tables[s].row_count;
            if (brows == 0ULL) continue;
            const JoinFixedKeyView bk0 = MakeJoinFixedKeyView(bkey_devs[s]);
            const int32_t brc = LaunchBuildHashTableInlineKeyAsync(
                bk0, brows, ht_caps[s], bindings[s].dedup_build, /*dir_bkt=*/false,
                bindings[s].inline_mode, d_slots_arr[s], d_dup_arr[s], nullptr,
                &d_meta[static_cast<size_t>(s) * 2u],
                &d_meta[static_cast<size_t>(s) * 2u + 1u], st);
            if (brc != TENZZA_JOIN_OK) return TENZZA_JOIN_OK;
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta.data(), d_meta, h_meta.size() * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_JOIN_OK;
        }
        guard.dirty = false;
        ht_pool.preparing = false;
    }

    // Populate StageProbeTableInput array and verify chain-length / 1:N caps.
    std::array<tenzza::jit::StageProbeTableInput, tenzza::jit::kStageMaxProbes> probe_inputs{};
    uint32_t max_observed_chain = 0u;
    bool any_non_unique_inner_left = false;
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const uint64_t brows = build_tables[s].row_count;
        const uint32_t b_has_null = h_meta[static_cast<size_t>(s) * 2u];
        const uint32_t max_chain = h_meta[static_cast<size_t>(s) * 2u + 1u];
        max_observed_chain = std::max(max_observed_chain, max_chain);

        if (bindings[s].is_ndf && b_has_null != 0u) {
            return TENZZA_JOIN_OK;
        }
        if (brows > 0ULL && !bindings[s].dedup_build && max_chain > 64u) {
            return TENZZA_JOIN_OK;
        }
        const bool is_unique = (brows == 0ULL) || bindings[s].dedup_build || (max_chain <= 1u);
        if (!is_unique &&
            (bindings[s].probe_kind == tenzza::jit::StageProbeKind::UNIQUE_INNER ||
             bindings[s].probe_kind == tenzza::jit::StageProbeKind::UNIQUE_LEFT)) {
            any_non_unique_inner_left = true;
        }
        const uint8_t mci =
            is_unique ? 16u
                      : static_cast<uint8_t>(std::max<uint32_t>(16u, std::min<uint32_t>(64u, max_chain)));

        auto &pin = probe_inputs[s];
        pin.kind = bindings[s].probe_kind;
        pin.is_build_key_unique = is_unique ? 1u : 0u;
        pin.is_dict_preprobe = 0u;
        pin.is_signed_key = bindings[s].is_signed;
        pin.max_chain_inline = mci;
        pin.null_aware_anti = 0u;
        pin.probe_key_table_id = bindings[s].pk_tid;
        pin.probe_key_col_idx = bindings[s].pk_col;
        pin.probe_key_expr_or_null = nullptr;
        pin.residual_expr_or_null = has_stage_residual[s] ? &stage_residuals[s] : nullptr;
        pin.ht.d_slots = reinterpret_cast<const tenzza::jit::StageHashSlot16 *>(d_slots_arr[s]);
        pin.ht.d_dup_next = d_dup_arr[s];
        pin.ht.d_dup_key = nullptr;
        pin.ht.ht_mask = (brows > 0ULL) ? (ht_caps[s] - 1ULL) : 0ULL;
        pin.ht.build_rows = brows;
        pin.ht.d_dict_remap = nullptr;
        pin.ht.d_build_has_null = nullptr;
        pin.ht.min_key = 0LL;
        pin.ht.dict_remap_len = 0u;
        pin.ht.max_chain_inline = mci;
        pin.ht.dir_bkt = 0u;
        pin.ht.inline_key_mode = bindings[s].inline_mode;
        pin.ht.build_has_null = (b_has_null != 0u) ? 1u : 0u;
        pin.ht.key_is_signed = bindings[s].is_signed;
    }
    if (any_non_unique_inner_left && any_distinct_or_checked) {
        return TENZZA_JOIN_OK;
    }

    // Prepare output agg result descriptor (and optional scratch COUNT(*) output buffer).
    const TenzzaAggResultDesc saved_agg_res = *agg_result_inout;
    std::vector<TenzzaColumnView> saved_key_cols;
    if (is_grouped && agg_result_inout->out_key_cols != nullptr) {
        saved_key_cols.assign(agg_result_inout->out_key_cols,
                              agg_result_inout->out_key_cols + agg_plan->num_keys);
    }
    std::vector<TenzzaColumnView> work_agg_cols(
        agg_result_inout->out_agg_cols, agg_result_inout->out_agg_cols + agg_plan->num_aggs);
    tenzza::runtime::StreamScopedDeviceBuf scratch_cnt_buf(device_id, nullptr);
    if (need_scratch_count) {
        const uint64_t eff_cap =
            std::max<uint64_t>(1ULL, is_grouped ? agg_result_inout->capacity_groups : 1ULL);
        if (!scratch_cnt_buf.Alloc(eff_cap * sizeof(int64_t))) return TENZZA_JOIN_OK;
        TenzzaColumnView scv{};
        scv.d_data = scratch_cnt_buf.ptr;
        scv.dtype = TENZZA_DTYPE_I64;
        scv.storage_kind = TENZZA_STORAGE_FLAT;
        scv.row_count = eff_cap;
        work_agg_cols.push_back(scv);
    }

    TenzzaAggResultDesc work_agg_res = *agg_result_inout;
    work_agg_res.out_agg_cols = work_agg_cols.data();

    tenzza::jit::StageProbeAggPlanDesc probe_agg_desc{};
    probe_agg_desc.tables = stage_tables.data();
    probe_agg_desc.num_probes = num_build_tables;
    probe_agg_desc.probes = probe_inputs.data();
    probe_agg_desc.agg_plan = &stage_agg_plan;
    probe_agg_desc.fused_expr_or_null = nullptr;
    probe_agg_desc.ignore_min_rows = tenzza::jit::ShouldBlockStageCompile();

    bool stage_handled = false;
    const TenzzaAggStatus stage_rc =
        tenzza::jit::TryRunStageProbeAgg(&probe_agg_desc, &work_agg_res, device_id, &stage_handled);
    if (!stage_handled) {
        *agg_result_inout = saved_agg_res;
        if (!saved_key_cols.empty() && agg_result_inout->out_key_cols != nullptr) {
            std::memcpy(agg_result_inout->out_key_cols, saved_key_cols.data(),
                        saved_key_cols.size() * sizeof(TenzzaColumnView));
        }
        return TENZZA_JOIN_OK;
    }

    // Copy updated metadata back to caller's agg_result_inout.
    agg_result_inout->out_num_groups = work_agg_res.out_num_groups;
    agg_result_inout->executed_variant = work_agg_res.executed_variant;
    agg_result_inout->spill_triggered = work_agg_res.spill_triggered;
    agg_result_inout->partitions_processed =
        std::max<uint32_t>(1u, work_agg_res.partitions_processed);
    agg_result_inout->peak_scratch_bytes =
        std::max<uint64_t>(work_agg_res.peak_scratch_bytes, total_ht_bytes);
    for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
        agg_result_inout->out_agg_cols[a] = work_agg_cols[a];
    }

    if (stage_rc != TENZZA_AGG_OK) {
        handled_out = true;
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        return MapAggStatusToJoinStatus(static_cast<int32_t>(stage_rc));
    }

    ZeroEmptyVarcharKeyOffs(agg_result_inout, agg_plan->num_keys, device_id);

    if (join_result_or_null != nullptr) {
        const uint32_t cnt_idx =
            need_scratch_count ? agg_plan->num_aggs : static_cast<uint32_t>(existing_count_idx);
        uint64_t total_matches = 0ULL;
        const int32_t src = SumCountColToHost(
            work_agg_cols[cnt_idx], agg_result_inout->out_num_groups, device_id, total_matches);
        if (src != TENZZA_JOIN_OK) {
            handled_out = true;
            return src;
        }
        join_result_or_null->out_match_count = total_matches;
        join_result_or_null->max_chain_len_observed = max_observed_chain;
    }

    handled_out = true;
    return TENZZA_JOIN_OK;
}

// ===========================================================================
// Path 2: Clean GPU Two-Step Fallback (Join -> Gather -> Fused Agg, 0 CPU)
// ===========================================================================

int32_t GatherColumnOnGpu(const TenzzaColumnView &src, uint64_t src_rows,
                          const int32_t *d_rids_or_null, uint64_t out_rows,
                          OwnedTempPool &pool, int32_t device_id, TenzzaColumnView &dst_out) {
    dst_out = TenzzaColumnView{};
    dst_out.dtype = src.dtype;
    dst_out.storage_kind = TENZZA_STORAGE_FLAT;
    dst_out.row_count = out_rows;

    if (out_rows == 0ULL) {
        dst_out.has_nulls = 0u;
        return TENZZA_JOIN_OK;
    }

    // Empty source gathered through -1 NULL sentinels (e.g. LEFT JOIN on empty build):
    // emit an all-NULL flat column directly on GPU.
    if (src_rows == 0ULL) {
        const size_t vb_bytes = static_cast<size_t>(BitWords(out_rows)) * sizeof(uint64_t);
        dst_out.d_valid_bits = pool.Alloc<uint64_t>(static_cast<size_t>(BitWords(out_rows)));
        if (!dst_out.d_valid_bits) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        dst_out.has_nulls = 1u;

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        guard.dirty = true;

        if (HipFail(hipMemsetAsync(dst_out.d_valid_bits, 0, vb_bytes, st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (src.dtype == TENZZA_DTYPE_VARCHAR) {
            const size_t off_bytes = static_cast<size_t>(out_rows + 1ULL) * sizeof(uint32_t);
            const size_t len_bytes = static_cast<size_t>(out_rows) * sizeof(uint32_t);
            dst_out.d_offs = pool.Alloc<uint32_t>(static_cast<size_t>(out_rows + 1ULL));
            dst_out.d_lens = pool.Alloc<uint32_t>(static_cast<size_t>(out_rows));
            dst_out.d_data = pool.AllocBytes(16u);
            dst_out.byte_count = 0ULL;
            if (!dst_out.d_offs || !dst_out.d_lens || !dst_out.d_data) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(dst_out.d_offs, 0, off_bytes, st)) ||
                HipFail(hipMemsetAsync(dst_out.d_lens, 0, len_bytes, st))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        } else {
            const size_t w = FixedWidth(src.dtype);
            if (w == 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
            size_t data_bytes = 0u;
            if (MulOvf(static_cast<size_t>(out_rows), w, &data_bytes)) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            dst_out.d_data = pool.AllocBytes(data_bytes);
            if (!dst_out.d_data) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(dst_out.d_data, 0, data_bytes, st))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (HipFail(hipStreamSynchronize(st))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        return TENZZA_JOIN_OK;
    }

    TenzzaColumnView flat_src{};
    const int32_t mrc = MaterializeColToFlat(src, src_rows, pool, flat_src);
    if (mrc != TENZZA_JOIN_OK) return mrc;
    flat_src.row_count = src_rows;

    // Identity row IDs (nullptr): zero-copy reuse of flat_src.
    if (d_rids_or_null == nullptr) {
        dst_out = flat_src;
        return TENZZA_JOIN_OK;
    }

    dst_out.d_valid_bits = pool.Alloc<uint64_t>(static_cast<size_t>(BitWords(out_rows)));
    if (!dst_out.d_valid_bits) return TENZZA_JOIN_ERR_DEVICE_ALLOC;

    if (flat_src.dtype == TENZZA_DTYPE_VARCHAR) {
        dst_out.d_offs = pool.Alloc<uint32_t>(static_cast<size_t>(out_rows + 1ULL));
        dst_out.d_lens = pool.Alloc<uint32_t>(static_cast<size_t>(out_rows));
        if (!dst_out.d_offs || !dst_out.d_lens) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        dst_out.d_data = nullptr;
        dst_out.byte_count = 0ULL;

        const int32_t prc_a = tenzza_prim_gather(&flat_src, d_rids_or_null, out_rows, 1u,
                                                 &dst_out, device_id);
        if (prc_a != TENZZA_PRIM_OK) return MapPrimStatusToJoinStatus(prc_a);

        if (dst_out.byte_count > 0ULL) {
            dst_out.d_data = pool.AllocBytes(static_cast<size_t>(dst_out.byte_count));
            if (!dst_out.d_data) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            const int32_t prc_b = tenzza_prim_gather(&flat_src, d_rids_or_null, out_rows, 1u,
                                                     &dst_out, device_id);
            if (prc_b != TENZZA_PRIM_OK) return MapPrimStatusToJoinStatus(prc_b);
        } else {
            dst_out.d_data = pool.AllocBytes(16u);
            if (!dst_out.d_data) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        return TENZZA_JOIN_OK;
    }

    const size_t w = FixedWidth(flat_src.dtype);
    if (w == 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    size_t data_bytes = 0u;
    if (MulOvf(static_cast<size_t>(out_rows), w, &data_bytes)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    dst_out.d_data = pool.AllocBytes(data_bytes);
    if (!dst_out.d_data) return TENZZA_JOIN_ERR_DEVICE_ALLOC;

    const int32_t prc = tenzza_prim_gather(&flat_src, d_rids_or_null, out_rows, 1u,
                                           &dst_out, device_id);
    return MapPrimStatusToJoinStatus(prc);
}

int32_t RunCoreJoinWithRetry(const TenzzaTableDesc *build_tbl,
                             const TenzzaTableDesc *probe_tbl,
                             const TenzzaJoinPlanDesc *plan,
                             const uint64_t *probe_fmask_or_null,
                             bool need_build_rids,
                             int32_t device_id,
                             tenzza::runtime::StreamScopedDeviceBuf &probe_rids_buf,
                             tenzza::runtime::StreamScopedDeviceBuf &build_rids_buf,
                             TenzzaJoinResultDesc &jres_out) {
    const uint64_t prows = probe_tbl->row_count;
    uint64_t cap = std::max<uint64_t>(64ULL, prows);
    if (need_build_rids && prows > 0ULL && prows <= (1ULL << 20)) {
        cap = std::max<uint64_t>(cap, prows * 2ULL);
    }

    TenzzaJoinPlanDesc eff_plan = *plan;
    eff_plan.enable_zero_mat_agg_sink = 0u;
    eff_plan.chained_agg_plan_or_null = nullptr;
    eff_plan.max_output_pairs = 0ULL;
    eff_plan.plan_flags &= static_cast<uint8_t>(TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP);
    if (probe_fmask_or_null != nullptr) {
        eff_plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
    }

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (cap > 0ULL) {
            if (!probe_rids_buf.Alloc(cap * sizeof(int32_t))) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (need_build_rids && !build_rids_buf.Alloc(cap * sizeof(int32_t))) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
        }
        jres_out = TenzzaJoinResultDesc{};
        jres_out.capacity_pairs = cap;
        jres_out.d_probe_row_ids_out = cap ? probe_rids_buf.As<int32_t>() : nullptr;
        jres_out.d_build_row_ids_out = (cap && need_build_rids) ? build_rids_buf.As<int32_t>() : nullptr;
        if (probe_fmask_or_null != nullptr) {
            jres_out.d_mark_valid_bits_out = const_cast<uint64_t *>(probe_fmask_or_null);
        }
        const int32_t rc = tenzza_join_core_eval(build_tbl, probe_tbl, &eff_plan, &jres_out, device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL && attempt == 0 && jres_out.out_match_count > cap) {
            cap = jres_out.out_match_count;
            continue;
        }
        return rc;
    }
    return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
}

int32_t ExecuteJoinZeroMatTwoStepGpu(const TenzzaTableDesc *build_tables,
                                     uint32_t num_build_tables,
                                     const TenzzaTableDesc *probe_table,
                                     const TenzzaJoinPlanDesc *stage_plans,
                                     const TenzzaAggPlanDesc *agg_plan,
                                     TenzzaAggResultDesc *agg_result_inout,
                                     TenzzaJoinResultDesc *join_result_or_null,
                                     const std::vector<uint32_t> &bbase,
                                     int32_t device_id) {
    const uint32_t total_build_cols = bbase[num_build_tables];
    const uint32_t probe_cols = probe_table->num_cols;
    const uint32_t total_cols = total_build_cols + probe_cols;

    OwnedTempPool temp_pool(device_id);

    // Special case: single-stage MARK join (all active probe rows enter agg;
    // build columns already rejected by ValidateAggColsAgainstBuildKinds).
    if (num_build_tables == 1u && stage_plans[0].join_kind == TENZZA_JOIN_MARK) {
        const uint64_t prows = probe_table->row_count;
        TenzzaJoinPlanDesc mark_plan = stage_plans[0];
        mark_plan.enable_zero_mat_agg_sink = 0u;
        mark_plan.chained_agg_plan_or_null = nullptr;
        mark_plan.max_output_pairs = 0ULL;
        mark_plan.plan_flags &= static_cast<uint8_t>(TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP);
        TenzzaJoinResultDesc mark_res{};
        if (agg_plan->d_global_filter_bitmask_or_null != nullptr) {
            mark_plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
            mark_res.d_probe_row_ids_out = const_cast<int32_t *>(
                reinterpret_cast<const int32_t *>(agg_plan->d_global_filter_bitmask_or_null));
        }
        tenzza::runtime::StreamScopedDeviceBuf mv_buf(device_id, nullptr);
        tenzza::runtime::StreamScopedDeviceBuf mvb_buf(device_id, nullptr);
        if (prows > 0ULL) {
            if (!mv_buf.Alloc(prows) || !mvb_buf.Alloc(BitWords(prows) * sizeof(uint64_t))) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            mark_res.d_mark_values_out = mv_buf.As<uint8_t>();
            mark_res.d_mark_valid_bits_out = mvb_buf.As<uint64_t>();
        }
        const int32_t mrc = tenzza_join_core_eval(&build_tables[0], probe_table, &mark_plan,
                                                  &mark_res, device_id);
        if (mrc != TENZZA_JOIN_OK) return mrc;

        std::vector<uint32_t> probe_map(total_cols, UINT32_MAX);
        for (uint32_t c = 0u; c < probe_cols; ++c) probe_map[total_build_cols + c] = c;

        std::vector<TenzzaAggKeySpec> eff_keys(agg_plan->num_keys);
        std::vector<TenzzaExprProgramDesc> eff_key_progs(agg_plan->num_keys);
        for (uint32_t k = 0u; k < agg_plan->num_keys; ++k) {
            eff_keys[k] = agg_plan->keys[k];
            if (eff_keys[k].is_expr != 0u) {
                if (!eff_keys[k].expr_program_or_null ||
                    !RemapExprColumns(*eff_keys[k].expr_program_or_null, probe_map, probe_cols,
                                      eff_key_progs[k])) {
                    return TENZZA_JOIN_ERR_INVALID_ARG;
                }
                eff_keys[k].expr_program_or_null = &eff_key_progs[k];
            } else {
                if (eff_keys[k].col_idx < total_build_cols || eff_keys[k].col_idx >= total_cols) {
                    return TENZZA_JOIN_ERR_UNSUPPORTED;
                }
                eff_keys[k].col_idx -= total_build_cols;
            }
        }
        std::vector<TenzzaAggSpec> eff_aggs(agg_plan->num_aggs);
        std::vector<TenzzaExprProgramDesc> eff_agg_progs(agg_plan->num_aggs);
        for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
            eff_aggs[a] = agg_plan->aggs[a];
            if (eff_aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
            if (eff_aggs[a].has_expr_input != 0u) {
                if (!eff_aggs[a].expr_input_or_null ||
                    !RemapExprColumns(*eff_aggs[a].expr_input_or_null, probe_map, probe_cols,
                                      eff_agg_progs[a])) {
                    return TENZZA_JOIN_ERR_INVALID_ARG;
                }
                eff_aggs[a].expr_input_or_null = &eff_agg_progs[a];
            } else {
                if (eff_aggs[a].value_col_idx < total_build_cols ||
                    eff_aggs[a].value_col_idx >= total_cols) {
                    return TENZZA_JOIN_ERR_UNSUPPORTED;
                }
                eff_aggs[a].value_col_idx -= total_build_cols;
            }
        }
        TenzzaAggPlanDesc eff_agg_plan = *agg_plan;
        eff_agg_plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
        eff_agg_plan.keys = eff_keys.empty() ? nullptr : eff_keys.data();
        eff_agg_plan.aggs = eff_aggs.data();

        const int32_t arc =
            tenzza_agg_eval_fused(probe_table, &eff_agg_plan, nullptr, agg_result_inout, device_id);
        if (arc != TENZZA_AGG_OK) {
            if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
            return MapAggStatusToJoinStatus(arc);
        }
        agg_result_inout->partitions_processed =
            std::max<uint32_t>(1u, agg_result_inout->partitions_processed);
        ZeroEmptyVarcharKeyOffs(agg_result_inout, agg_plan->num_keys, device_id);
        if (join_result_or_null != nullptr) {
            uint64_t active_rows = prows;
            if (agg_plan->d_global_filter_bitmask_or_null != nullptr) {
                const int32_t prc = PopcountMaskToHost(
                    agg_plan->d_global_filter_bitmask_or_null, prows, device_id, active_rows);
                if (prc != TENZZA_JOIN_OK) return prc;
            }
            join_result_or_null->out_match_count = active_rows;
            join_result_or_null->max_chain_len_observed = mark_res.max_chain_len_observed;
        }
        return TENZZA_JOIN_OK;
    }

    // Per-table composed row-ID buffers: index 0..P-1 = build tables, index P = probe table.
    // nullptr for probe table before stage 0 means identity [0..probe_rows-1].
    std::vector<tenzza::runtime::StreamScopedDeviceBuf> tbl_rids;
    tbl_rids.reserve(static_cast<size_t>(num_build_tables) + 1u);
    for (uint32_t t = 0u; t <= num_build_tables; ++t) {
        tbl_rids.emplace_back(device_id, nullptr);
    }

    uint64_t cur_rows = probe_table->row_count;
    uint32_t max_chain_seen = 0u;
    uint64_t bloom_pruned_sum = 0ULL;

    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        if (cur_rows == 0ULL && s > 0u) break;
        const auto &sp = stage_plans[s];
        const bool need_b_rids =
            (sp.join_kind != TENZZA_JOIN_SEMI && sp.join_kind != TENZZA_JOIN_ANTI);
        const uint64_t *step_fmask =
            (s == 0u) ? agg_plan->d_global_filter_bitmask_or_null : nullptr;

        TenzzaTableDesc cur_probe{};
        std::vector<TenzzaColumnView> step_probe_cols;
        std::vector<TenzzaJoinKeySpec> step_keys(sp.keys, sp.keys + sp.num_keys);
        std::vector<TenzzaExprProgramDesc> step_probe_key_exprs(sp.num_keys);
        TenzzaExprProgramDesc step_res_prog{};
        TenzzaJoinPlanDesc step_plan = sp;
        step_plan.keys = step_keys.data();

        if (s == 0u) {
            cur_probe = *probe_table;
            if (sp.residual_expr_or_null != nullptr && num_build_tables > 1u) {
                std::vector<uint32_t> rmap(total_cols, UINT32_MAX);
                for (uint32_t c = 0u; c < build_tables[0].num_cols; ++c) rmap[c] = c;
                for (uint32_t c = 0u; c < probe_cols; ++c) {
                    rmap[total_build_cols + c] = build_tables[0].num_cols + c;
                }
                if (!RemapExprColumns(*sp.residual_expr_or_null, rmap,
                                      build_tables[0].num_cols + probe_cols, step_res_prog)) {
                    return TENZZA_JOIN_ERR_INVALID_ARG;
                }
                step_plan.residual_expr_or_null = &step_res_prog;
            }
        } else {
            // Stage s > 0: gather only the prior-table columns referenced by stage s keys/residual.
            OwnedTempPool stage_gather_pool(device_id);
            std::vector<uint32_t> comb_to_local(total_cols, UINT32_MAX);
            auto ensure_gathered = [&](uint32_t ci, uint32_t &local_out) -> int32_t {
                if (ci >= total_cols) return TENZZA_JOIN_ERR_INVALID_ARG;
                if (comb_to_local[ci] != UINT32_MAX) {
                    local_out = comb_to_local[ci];
                    return TENZZA_JOIN_OK;
                }
                uint32_t owner_tbl = num_build_tables;
                uint32_t owner_col = 0u;
                const TenzzaTableDesc *src_td = probe_table;
                if (ci >= total_build_cols) {
                    owner_tbl = num_build_tables;
                    owner_col = ci - total_build_cols;
                    src_td = probe_table;
                } else {
                    if (ci >= bbase[s]) return TENZZA_JOIN_ERR_INVALID_ARG;
                    uint32_t ow = 0u;
                    while (ow + 1u < s && bbase[ow + 1u] <= ci) ++ow;
                    owner_tbl = ow;
                    owner_col = ci - bbase[ow];
                    src_td = &build_tables[ow];
                    if (stage_plans[ow].join_kind == TENZZA_JOIN_SEMI ||
                        stage_plans[ow].join_kind == TENZZA_JOIN_ANTI) {
                        return TENZZA_JOIN_ERR_UNSUPPORTED;
                    }
                }
                TenzzaColumnView gv{};
                const int32_t grc = GatherColumnOnGpu(
                    src_td->cols[owner_col], src_td->row_count,
                    tbl_rids[owner_tbl].As<int32_t>(), cur_rows,
                    stage_gather_pool, device_id, gv);
                if (grc != TENZZA_JOIN_OK) return grc;
                local_out = static_cast<uint32_t>(step_probe_cols.size());
                comb_to_local[ci] = local_out;
                step_probe_cols.push_back(gv);
                return TENZZA_JOIN_OK;
            };

            for (uint32_t k = 0u; k < sp.num_keys; ++k) {
                auto &ks = step_keys[k];
                if (ks.has_expr_key != 0u && ks.probe_expr_or_null != nullptr) {
                    std::vector<uint32_t> pmap(probe_cols, UINT32_MAX);
                    const uint16_t nins = std::min<uint16_t>(
                        ks.probe_expr_or_null->num_instructions, TENZZA_EXPR_MAX_INSTRUCTIONS);
                    for (uint16_t pc = 0u; pc < nins; ++pc) {
                        const auto &ins = ks.probe_expr_or_null->instructions[pc];
                        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
                        if (ins.src0_reg >= probe_cols) return TENZZA_JOIN_ERR_INVALID_ARG;
                        uint32_t loc = 0u;
                        const int32_t grc =
                            ensure_gathered(total_build_cols + ins.src0_reg, loc);
                        if (grc != TENZZA_JOIN_OK) return grc;
                        pmap[ins.src0_reg] = loc;
                    }
                    if (!RemapExprColumns(*ks.probe_expr_or_null, pmap,
                                          static_cast<uint32_t>(step_probe_cols.size()),
                                          step_probe_key_exprs[k])) {
                        return TENZZA_JOIN_ERR_INVALID_ARG;
                    }
                    ks.probe_expr_or_null = &step_probe_key_exprs[k];
                } else {
                    uint32_t ci = 0u;
                    if (ks.probe_col_idx < probe_cols) {
                        ci = total_build_cols + ks.probe_col_idx;
                    } else {
                        const uint32_t si = ks.probe_col_idx - probe_cols;
                        if (si >= bbase[s]) return TENZZA_JOIN_ERR_INVALID_ARG;
                        ci = si;
                    }
                    uint32_t loc = 0u;
                    const int32_t grc = ensure_gathered(ci, loc);
                    if (grc != TENZZA_JOIN_OK) return grc;
                    ks.probe_col_idx = loc;
                }
            }

            if (sp.residual_expr_or_null != nullptr) {
                const uint16_t nins = std::min<uint16_t>(
                    sp.residual_expr_or_null->num_instructions, TENZZA_EXPR_MAX_INSTRUCTIONS);
                for (uint16_t pc = 0u; pc < nins; ++pc) {
                    const auto &ins = sp.residual_expr_or_null->instructions[pc];
                    if (ins.opcode != TENZZA_EOP_COLUMN) continue;
                    const uint32_t ci = ins.src0_reg;
                    if (ci >= bbase[s] && ci < bbase[s + 1u]) continue; // current build table s
                    uint32_t loc = 0u;
                    const int32_t grc = ensure_gathered(ci, loc);
                    if (grc != TENZZA_JOIN_OK) return grc;
                }
                std::vector<uint32_t> rmap(total_cols, UINT32_MAX);
                for (uint32_t c = 0u; c < build_tables[s].num_cols; ++c) {
                    rmap[bbase[s] + c] = c;
                }
                for (uint32_t ci = 0u; ci < total_cols; ++ci) {
                    if (comb_to_local[ci] != UINT32_MAX) {
                        rmap[ci] = build_tables[s].num_cols + comb_to_local[ci];
                    }
                }
                if (!RemapExprColumns(
                        *sp.residual_expr_or_null, rmap,
                        build_tables[s].num_cols + static_cast<uint32_t>(step_probe_cols.size()),
                        step_res_prog)) {
                    return TENZZA_JOIN_ERR_INVALID_ARG;
                }
                step_plan.residual_expr_or_null = &step_res_prog;
            }

            cur_probe.num_cols = static_cast<uint32_t>(step_probe_cols.size());
            cur_probe.row_count = cur_rows;
            cur_probe.cols = step_probe_cols.empty() ? nullptr : step_probe_cols.data();

            tenzza::runtime::StreamScopedDeviceBuf step_p_buf(device_id, nullptr);
            tenzza::runtime::StreamScopedDeviceBuf step_b_buf(device_id, nullptr);
            TenzzaJoinResultDesc jres{};
            const int32_t jrc = RunCoreJoinWithRetry(
                &build_tables[s], &cur_probe, &step_plan, nullptr, need_b_rids, device_id,
                step_p_buf, step_b_buf, jres);
            if (jrc != TENZZA_JOIN_OK) return jrc;
            stage_gather_pool.preparing = false;

            max_chain_seen = std::max(max_chain_seen, jres.max_chain_len_observed);
            bloom_pruned_sum += jres.bloom_pruned_rows;
            const uint64_t next_rows = jres.out_match_count;

            // Compose all previously active table row-ID maps through step_p_buf.
            for (uint32_t t = 0u; t <= num_build_tables; ++t) {
                if (t >= s && t < num_build_tables) continue;
                if (t < s && (stage_plans[t].join_kind == TENZZA_JOIN_SEMI ||
                              stage_plans[t].join_kind == TENZZA_JOIN_ANTI)) {
                    continue;
                }
                if (next_rows == 0ULL) {
                    tbl_rids[t].Reset();
                    continue;
                }
                tenzza::runtime::StreamScopedDeviceBuf composed(device_id, nullptr);
                if (!composed.Alloc(next_rows * sizeof(int32_t))) {
                    return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                }
                const int32_t crc = tenzza_prim_compose_row_ids(
                    tbl_rids[t].As<int32_t>(), cur_rows, step_p_buf.As<int32_t>(), next_rows, 1u,
                    composed.As<int32_t>(), device_id);
                if (crc != TENZZA_PRIM_OK) return MapPrimStatusToJoinStatus(crc);
                tbl_rids[t] = std::move(composed);
            }
            if (need_b_rids && next_rows > 0ULL) {
                tbl_rids[s] = std::move(step_b_buf);
            }
            cur_rows = next_rows;
            continue;
        }

        // Stage s == 0 execution.
        tenzza::runtime::StreamScopedDeviceBuf step_p_buf(device_id, nullptr);
        tenzza::runtime::StreamScopedDeviceBuf step_b_buf(device_id, nullptr);
        TenzzaJoinResultDesc jres{};
        const int32_t jrc = RunCoreJoinWithRetry(
            &build_tables[0], &cur_probe, &step_plan, step_fmask, need_b_rids, device_id,
            step_p_buf, step_b_buf, jres);
        if (jrc != TENZZA_JOIN_OK) return jrc;

        max_chain_seen = std::max(max_chain_seen, jres.max_chain_len_observed);
        bloom_pruned_sum += jres.bloom_pruned_rows;
        cur_rows = jres.out_match_count;
        if (cur_rows > 0ULL) {
            tbl_rids[num_build_tables] = std::move(step_p_buf);
            if (need_b_rids) tbl_rids[0] = std::move(step_b_buf);
        }
    }

    // Gather ONLY the columns referenced by agg_plan into a compacted flat table on GPU.
    std::vector<uint8_t> agg_ref_mask(total_cols, 0u);
    MarkAggReferencedCols(agg_plan, agg_ref_mask);

    std::vector<uint32_t> agg_col_map(total_cols, UINT32_MAX);
    std::vector<TenzzaColumnView> gathered_cols;
    for (uint32_t ci = 0u; ci < total_cols; ++ci) {
        if (agg_ref_mask[ci] == 0u) continue;
        uint32_t owner_tbl = num_build_tables;
        uint32_t owner_col = 0u;
        const TenzzaTableDesc *src_td = probe_table;
        if (ci >= total_build_cols) {
            owner_tbl = num_build_tables;
            owner_col = ci - total_build_cols;
            src_td = probe_table;
        } else {
            uint32_t ow = 0u;
            while (ow + 1u < num_build_tables && bbase[ow + 1u] <= ci) ++ow;
            owner_tbl = ow;
            owner_col = ci - bbase[ow];
            src_td = &build_tables[ow];
        }
        TenzzaColumnView gv{};
        const int32_t grc = GatherColumnOnGpu(
            src_td->cols[owner_col], src_td->row_count,
            tbl_rids[owner_tbl].As<int32_t>(), cur_rows, temp_pool, device_id, gv);
        if (grc != TENZZA_JOIN_OK) return grc;
        agg_col_map[ci] = static_cast<uint32_t>(gathered_cols.size());
        gathered_cols.push_back(gv);
    }

    const uint32_t g_num_cols = static_cast<uint32_t>(gathered_cols.size());
    std::vector<TenzzaAggKeySpec> eff_keys(agg_plan->num_keys);
    std::vector<TenzzaExprProgramDesc> eff_key_progs(agg_plan->num_keys);
    for (uint32_t k = 0u; k < agg_plan->num_keys; ++k) {
        eff_keys[k] = agg_plan->keys[k];
        if (eff_keys[k].is_expr != 0u) {
            if (!eff_keys[k].expr_program_or_null ||
                !RemapExprColumns(*eff_keys[k].expr_program_or_null, agg_col_map, g_num_cols,
                                  eff_key_progs[k])) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            eff_keys[k].expr_program_or_null = &eff_key_progs[k];
        } else {
            if (eff_keys[k].col_idx >= total_cols || agg_col_map[eff_keys[k].col_idx] == UINT32_MAX) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            eff_keys[k].col_idx = agg_col_map[eff_keys[k].col_idx];
        }
    }

    // Remap agg specs and gather any per-agg FILTER (WHERE ...) bitmasks through probe row IDs.
    std::vector<TenzzaAggSpec> eff_aggs(agg_plan->num_aggs);
    std::vector<TenzzaExprProgramDesc> eff_agg_progs(agg_plan->num_aggs);
    bool any_agg_fmask_gather = false;
    for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
        eff_aggs[a] = agg_plan->aggs[a];
        if (eff_aggs[a].has_filter_mask != 0u && eff_aggs[a].d_filter_bitmask_or_null != nullptr) {
            if (cur_rows == 0ULL) {
                eff_aggs[a].has_filter_mask = 0u;
                eff_aggs[a].d_filter_bitmask_or_null = nullptr;
            } else if (tbl_rids[num_build_tables].ptr != nullptr) {
                any_agg_fmask_gather = true;
            }
        }
        if (eff_aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (eff_aggs[a].has_expr_input != 0u) {
            if (!eff_aggs[a].expr_input_or_null ||
                !RemapExprColumns(*eff_aggs[a].expr_input_or_null, agg_col_map, g_num_cols,
                                  eff_agg_progs[a])) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            eff_aggs[a].expr_input_or_null = &eff_agg_progs[a];
        } else {
            if (eff_aggs[a].value_col_idx >= total_cols ||
                agg_col_map[eff_aggs[a].value_col_idx] == UINT32_MAX) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            eff_aggs[a].value_col_idx = agg_col_map[eff_aggs[a].value_col_idx];
        }
    }

    if (any_agg_fmask_gather) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        const size_t nw = static_cast<size_t>(BitWords(cur_rows));
        for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
            if (eff_aggs[a].has_filter_mask == 0u || !eff_aggs[a].d_filter_bitmask_or_null) continue;
            auto *d_gm = temp_pool.Alloc<uint64_t>(nw);
            if (!d_gm) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            GatherBitmaskByRowIdsKernel<<<GridFor(nw), kBlockThreads, 0, st>>>(
                eff_aggs[a].d_filter_bitmask_or_null, tbl_rids[num_build_tables].As<int32_t>(),
                cur_rows, d_gm);
            eff_aggs[a].d_filter_bitmask_or_null = d_gm;
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    // Release build-side row-ID buffers before aggregation to minimize peak VRAM;
    // keep probe row IDs only if caller requested d_rep_row_ids_out.
    for (uint32_t s = 0u; s < num_build_tables; ++s) tbl_rids[s].Reset();
    if (!agg_result_inout->d_rep_row_ids_out) tbl_rids[num_build_tables].Reset();

    TenzzaTableDesc gathered_table{};
    gathered_table.num_cols = g_num_cols;
    gathered_table.row_count = cur_rows;
    gathered_table.cols = gathered_cols.empty() ? nullptr : gathered_cols.data();

    TenzzaAggPlanDesc eff_agg_plan = *agg_plan;
    eff_agg_plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    eff_agg_plan.keys = eff_keys.empty() ? nullptr : eff_keys.data();
    eff_agg_plan.aggs = eff_aggs.data();
    eff_agg_plan.d_global_filter_bitmask_or_null = nullptr;

    const int32_t arc =
        tenzza_agg_eval_fused(&gathered_table, &eff_agg_plan, nullptr, agg_result_inout, device_id);
    if (arc != TENZZA_AGG_OK) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        return MapAggStatusToJoinStatus(arc);
    }

    if (agg_result_inout->d_rep_row_ids_out != nullptr &&
        agg_result_inout->out_num_groups > 0ULL &&
        tbl_rids[num_build_tables].ptr != nullptr && cur_rows > 0ULL) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        RemapRepRowIdsKernel<<<GridFor(agg_result_inout->out_num_groups), kBlockThreads, 0, st>>>(
            agg_result_inout->d_rep_row_ids_out, tbl_rids[num_build_tables].As<int32_t>(),
            agg_result_inout->out_num_groups, cur_rows);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    temp_pool.preparing = false;
    agg_result_inout->partitions_processed =
        std::max<uint32_t>(1u, agg_result_inout->partitions_processed);
    ZeroEmptyVarcharKeyOffs(agg_result_inout, agg_plan->num_keys, device_id);

    if (join_result_or_null != nullptr) {
        join_result_or_null->out_match_count = cur_rows;
        join_result_or_null->max_chain_len_observed = max_chain_seen;
        join_result_or_null->bloom_pruned_rows = bloom_pruned_sum;
    }
    return TENZZA_JOIN_OK;
}

} // namespace

// ===========================================================================
// Shared Internal Entrypoint (called by partitioned_zeromat, core_eval, chained_probe)
// ===========================================================================

int32_t ExecuteJoinZeroMatAggSink(const TenzzaTableDesc *build_tables,
                                  uint32_t num_build_tables,
                                  const TenzzaTableDesc *probe_table,
                                  const TenzzaJoinPlanDesc *stage_plans,
                                  const TenzzaAggPlanDesc *agg_plan,
                                  TenzzaAggResultDesc *agg_result_inout,
                                  TenzzaJoinResultDesc *join_result_or_null,
                                  int32_t device_id) {
    if (!build_tables || !probe_table || !stage_plans || !agg_plan || !agg_result_inout ||
        num_build_tables == 0u || num_build_tables > kMaxChainStages) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if ((probe_table->num_cols > 0u && !probe_table->cols) ||
        probe_table->row_count > static_cast<uint64_t>(INT32_MAX)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (agg_plan->num_keys > TENZZA_AGG_MAX_KEYS || agg_plan->num_aggs == 0u ||
        agg_plan->num_aggs > TENZZA_AGG_MAX_AGGS || !agg_plan->aggs ||
        (agg_plan->num_keys > 0u && !agg_plan->keys) || !agg_result_inout->out_agg_cols) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (agg_plan->num_keys == 0u && agg_result_inout->capacity_groups < 1ULL) {
        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t vrc = ValidateDevice(device_id);
    if (vrc != TENZZA_JOIN_OK) return vrc;

    std::vector<uint32_t> bbase(num_build_tables + 1u, 0u);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        if ((build_tables[s].num_cols > 0u && !build_tables[s].cols) ||
            build_tables[s].row_count > static_cast<uint64_t>(INT32_MAX) ||
            build_tables[s].num_cols > UINT32_MAX - bbase[s]) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        if (stage_plans[s].num_keys == 0u || !stage_plans[s].keys) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        if (stage_plans[s].residual_expr_or_null != nullptr &&
            stage_plans[s].residual_expr_or_null->collation_is_non_binary != 0u) {
            return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        }
        for (uint32_t k = 0u; k < stage_plans[s].num_keys; ++k) {
            const auto &ks = stage_plans[s].keys[k];
            if (ks.collation_is_non_binary != 0u) {
                return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
            }
            if (ks.has_expr_key != 0u) {
                if ((ks.build_expr_or_null != nullptr &&
                     ks.build_expr_or_null->collation_is_non_binary != 0u) ||
                    (ks.probe_expr_or_null != nullptr &&
                     ks.probe_expr_or_null->collation_is_non_binary != 0u)) {
                    return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
                }
            }
        }
        bbase[s + 1u] = bbase[s] + build_tables[s].num_cols;
    }
    if (probe_table->num_cols > UINT32_MAX - bbase[num_build_tables]) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }

    if (!ValidateAggColsAgainstBuildKinds(build_tables, num_build_tables, probe_table,
                                          stage_plans, agg_plan, bbase)) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }

    // 1. Try single-pass StageIR ProbeBrick -> AggSink fast path (zero intermediate pair HBM).
    bool probe_handled = false;
    const int32_t prc = TryExecuteStageProbeAgg(
        build_tables, num_build_tables, probe_table, stage_plans, agg_plan,
        agg_result_inout, join_result_or_null, bbase, device_id, probe_handled);
    if (probe_handled) return prc;

    // 2. Clean pure-GPU two-step fallback (exact parity for cold compile, >64 chains,
    //    multi-key / VARCHAR / I128 / NDF / expr keys, extended aggs, and DS=1).
    return ExecuteJoinZeroMatTwoStepGpu(
        build_tables, num_build_tables, probe_table, stage_plans, agg_plan,
        agg_result_inout, join_result_or_null, bbase, device_id);
}

} // namespace tenzza::join::core

// ===========================================================================
// Public C ABI: Partitioned / Broadcast Hash Join -> Zero-Mat Agg Sink
// ===========================================================================

extern "C" int32_t tenzza_join_partitioned_zeromat_eval(const TenzzaTableDesc *build_table,
                                                        const TenzzaTableDesc *probe_table,
                                                        const TenzzaJoinPlanDesc *join_plan,
                                                        const TenzzaAggPlanDesc *agg_plan,
                                                        TenzzaAggResultDesc *agg_result_inout,
                                                        int32_t device_id) {
    using namespace tenzza::join::core;

    if (!build_table || !probe_table || !join_plan || !agg_plan || !agg_result_inout) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (join_plan->num_keys == 0u || join_plan->num_keys > TENZZA_JOIN_MAX_KEYS ||
        !join_plan->keys) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if ((build_table->num_cols > 0u && !build_table->cols) ||
        (probe_table->num_cols > 0u && !probe_table->cols)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (join_plan->join_kind != TENZZA_JOIN_INNER && join_plan->join_kind != TENZZA_JOIN_LEFT &&
        join_plan->join_kind != TENZZA_JOIN_SEMI && join_plan->join_kind != TENZZA_JOIN_ANTI &&
        join_plan->join_kind != TENZZA_JOIN_MARK) {
        return TENZZA_ERR_UNSUPPORTED;
    }
    const uint8_t kAllowedPlanFlags = static_cast<uint8_t>(
        TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP | TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT);
    if ((join_plan->plan_flags & ~kAllowedPlanFlags) != 0u) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (build_table->row_count > static_cast<uint64_t>(INT32_MAX) ||
        probe_table->row_count > static_cast<uint64_t>(INT32_MAX) ||
        build_table->num_cols > UINT32_MAX - probe_table->num_cols) {
        return TENZZA_ERR_UNSUPPORTED;
    }

    return ExecuteJoinZeroMatAggSink(build_table, 1u, probe_table, join_plan, agg_plan,
                                     agg_result_inout, nullptr, device_id);
}
