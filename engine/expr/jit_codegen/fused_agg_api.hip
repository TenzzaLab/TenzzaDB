// SPDX-License-Identifier: Apache-2.0
// Thin StageIR forwarding shim for legacy TryRunE5FusedAgg / TryRunE5BitmaskFilter declarations.
// Enforces fail-closed argument guards and exception-safe non-blocking fallback contracts.
// Retained link-clean until Slice J7b physically retires fused_agg_jit.{hpp,cpp}.

#include "expr/jit_codegen/fused_agg_jit.hpp"
#include "expr/jit_codegen/stage_launch_gpu.hpp"

namespace tenzza::jit {

TenzzaAggStatus TryRunE5FusedAgg(const TenzzaTableDesc *input_table,
                                 const TenzzaAggPlanDesc *plan,
                                 const TenzzaAggFusedExprInput *fused_expr_or_null,
                                 TenzzaAggResultDesc *result_inout,
                                 int32_t device_id,
                                 bool *out_handled) {
    if (!out_handled) return TENZZA_AGG_ERR_INVALID_ARG;
    *out_handled = false;
    if (!input_table || !plan || !result_inout) return TENZZA_AGG_OK;
    try {
        StageAggPlanDesc ap{};
        ap.input_table = input_table;
        ap.plan = plan;
        ap.fused_expr_or_null = fused_expr_or_null;
        return TryRunStageAggFused(&ap, result_inout, device_id, out_handled);
    } catch (...) {
        *out_handled = false;
        return TENZZA_AGG_OK;
    }
}

TenzzaAggStatus TryRunE5FusedAgg(const FusedAggPlan *fused_plan,
                                 TenzzaAggResultDesc *result_inout,
                                 int32_t device_id,
                                 bool *out_handled) {
    if (!out_handled) return TENZZA_AGG_ERR_INVALID_ARG;
    *out_handled = false;
    if (!fused_plan || !fused_plan->input_table || !fused_plan->plan || !result_inout) {
        return TENZZA_AGG_OK;
    }
    try {
        StageAggPlanDesc ap{};
        ap.input_table = fused_plan->input_table;
        ap.plan = fused_plan->plan;
        ap.fused_expr_or_null = fused_plan->fused_expr_or_null;
        ap.d_sip_bloom_words_or_null = fused_plan->d_sip_bloom_words_or_null;
        ap.sip_bloom_num_blocks = fused_plan->sip_bloom_num_blocks;
        ap.sip_min_i64 = fused_plan->sip_min_i64;
        ap.sip_max_i64 = fused_plan->sip_max_i64;
        ap.sip_key_col_idx = fused_plan->sip_key_col_idx;
        ap.sip_has_zonemap = fused_plan->sip_has_zonemap;
        return TryRunStageAggFused(&ap, result_inout, device_id, out_handled);
    } catch (...) {
        *out_handled = false;
        return TENZZA_AGG_OK;
    }
}

TenzzaExprStatus TryRunE5BitmaskFilter(const TenzzaExprProgramDesc *prog,
                                       const TenzzaColumnView *cols,
                                       uint32_t num_cols,
                                       uint64_t row_count,
                                       const uint64_t *in_filter_bits_or_null,
                                       uint64_t *dst_bits,
                                       int32_t device_id,
                                       uint64_t *out_popcount_or_null,
                                       bool *out_handled,
                                       const FusedSipBloomDesc *sip_bloom_or_null) {
    if (!out_handled) return TENZZA_EXPR_ERR_INVALID_ARG;
    *out_handled = false;
    if (!prog || (row_count > 0ULL && !dst_bits)) return TENZZA_EXPR_OK;
    try {
        StageSipBloomDesc sip{};
        const StageSipBloomDesc *sip_ptr = nullptr;
        if (sip_bloom_or_null != nullptr) {
            sip.d_bloom_words = sip_bloom_or_null->d_bloom_words;
            sip.num_blocks = sip_bloom_or_null->num_blocks;
            sip.min_i64 = sip_bloom_or_null->min_i64;
            sip.max_i64 = sip_bloom_or_null->max_i64;
            sip.key_col_idx = sip_bloom_or_null->key_col_idx;
            sip.has_zonemap = sip_bloom_or_null->has_zonemap;
            sip_ptr = &sip;
        }
        return TryRunStageFilterBitmask(prog, cols, num_cols, row_count, in_filter_bits_or_null,
                                        dst_bits, device_id, out_popcount_or_null, out_handled,
                                        sip_ptr);
    } catch (...) {
        *out_handled = false;
        return TENZZA_EXPR_OK;
    }
}

} // namespace tenzza::jit
