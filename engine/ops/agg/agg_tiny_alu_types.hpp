// SPDX-License-Identifier: Apache-2.0
// Shared host/device plan descriptors and cross-TU launch declarations for
// Tiny ALU and Fast16 inline E3 fused aggregate kernels.
#pragma once

#include "expr/expr_compressed_reader.hpp"
#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {

inline constexpr uint32_t kTinyMaxInstrs = 48u, kTinyMaxInputs = 8u, kTinyMaxDivs = 4u, kTinyMaxAggs = 8u;
inline constexpr uint32_t kTinyMaxCompCols = 16u;
inline constexpr uint32_t kTinyMaxRowCacheCols = 8u;
inline constexpr uint32_t kTinyMaxDeltaForSlots = 3u;
inline constexpr uint32_t kTinyCombMaxSlots = 256u, kTinyCombPoolWords = 1536u;

enum TinyAluOp : uint8_t {
    TINY_COL = 0, TINY_CONST = 1, TINY_MOV = 2,
    TINY_ADD_S = 3, TINY_SUB_S = 4, TINY_MUL_S = 5,
    TINY_ADD_U = 6, TINY_SUB_U = 7, TINY_MUL_U = 8,
    TINY_F64_ARITH = 9, TINY_F64_DIV_K = 10, TINY_SDIV_K = 11, TINY_SMOD_K = 12,
    TINY_DEC64_DIV_K = 13,
    TINY_CMP_S = 14, TINY_CMP_U = 15, TINY_CMP_F32 = 16, TINY_CMP_F64 = 17,
    TINY_AND = 18, TINY_OR = 19, TINY_NOT = 20, TINY_NULL_TEST = 21,
    TINY_CASE = 22, TINY_COALESCE = 23, TINY_NULLIF = 24,
    TINY_CAST_INT_DEC = 25, TINY_CAST_DEC_F64 = 26,
    TINY_CAST_TO_F64 = 27, TINY_CAST_INT_CHK = 28, TINY_UNARY_S = 29,
    TINY_BITWISE = 30, TINY_MINMAX = 31, TINY_IS_DISTINCT = 32,
    TINY_F64_ROUND = 33, TINY_TEMPORAL = 34, TINY_EPOCH_MS = 35,
    TINY_F32_ARITH = 36, TINY_CAST_TEMPORAL = 37
};

struct TinyMagicDiv64 { uint64_t d, magic; uint8_t shift, flags, _pad[6]; };
static_assert(sizeof(TinyMagicDiv64) == 24u, "TinyMagicDiv64 layout");
struct TinyAluInstr { uint8_t op, dst, s0, s1, s2, aux, use_mask, _pad; uint64_t imm; };
static_assert(sizeof(TinyAluInstr) == 16u, "TinyAluInstr layout");
struct TinyColPtr { const void *data; const void *valid; };

struct alignas(16) TinyAluProg {
    TinyAluInstr instrs[kTinyMaxInstrs]; // 768 B
    TinyColPtr cols[kTinyMaxInputs];     // 128 B
    TinyMagicDiv64 divs[kTinyMaxDivs];   // 96 B
    uint8_t col_tag[kTinyMaxInputs];     // 8 B: 0..10 no-null, 16..26 bitmask, 32..42 u8
    uint8_t col_comp_idx[kTinyMaxInputs]; // 8 B: 0xFF = flat cols[i], else index in plan comp_cols[]
    uint16_t num_instrs;
    uint8_t output_reg, output_dtype, active, _pad[11];
};
static_assert(sizeof(TinyAluProg) % 16u == 0u, "TinyAluProg 16B aligned");

struct TinyEmptyProg { uint32_t unused; };
struct TinyAggColMeta {
    const void *data; const void *valid; const uint64_t *filter_bits;
    uint8_t agg_op, dtype, col_tag, is_int_avg, is_inline_expr, has_filter, comp_idx, row_cache_idx;
};
struct TinyAluA0Plan {
    TinyAggColMeta aggs[kTinyMaxAggs];
    TinyAluProg filter_prog, agg_progs[kTinyMaxAggs];
    tenzza::expr::CompressedFixedColDev comp_cols[kTinyMaxCompCols];
    uint32_t num_aggs, inline_agg_mask;
    uint16_t delta_for_col_mask;
    uint8_t has_filter, num_comp_cols, has_compressed, num_shared_cols, _pad[2];
};
struct TinyAluA4Plan {
    TinyColPtr key0_ptr, key1_ptr;
    uint8_t key0_tag, key0_dtype, key1_tag, key1_dtype;
    uint8_t is_pair32, allow_null_key, has_filter, has_key_expr;
    uint32_t num_aggs, inline_agg_mask; int8_t coal_agg_idx;
    uint8_t cstar_mask, key0_comp_idx, key1_comp_idx, num_comp_cols, has_compressed;
    uint8_t has_key1_expr, num_shared_cols;
    uint16_t delta_for_col_mask;
    uint8_t key0_row_cache_idx, key1_row_cache_idx, _pad[4];
    TinyAggColMeta aggs[kTinyMaxAggs];
    TinyAluProg filter_prog, key_prog, key_prog1, agg_progs[kTinyMaxAggs];
    tenzza::expr::CompressedFixedColDev comp_cols[kTinyMaxCompCols];
};
struct TinyAluSourceProg {
    const TenzzaExprProgramDesc *prog = nullptr; const tenzza::expr::ExprProgramMeta *meta = nullptr;
    const tenzza::expr::ExprDeviceCol *inputs = nullptr; uint32_t num_inputs = 0u;
};

struct FilterProgSmemFast {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
    tenzza::expr::ExprDeviceCol inputs[tenzza::expr::inlined::kInlineMaxInputs];
};

struct EmptyFilterSmemFast {
    uint32_t unused;
};

// Cross-TU entry points implemented in agg_tiny_alu_a0.hip, agg_tiny_alu_a4.hip,
// agg_fast16_a0.hip, and agg_fast16_a4.hip.
bool TryLaunchA0TinyAluMultiAgg(hipStream_t stream, const GaggResolvedContext &ctx,
                                const TinyAluA0Plan *h_plan, uint32_t nblocks,
                                GaggPartialAggState *d_part, uint32_t *d_overflow,
                                void *d_stage_buf, size_t stage_cap,
                                uint32_t *d_need_fb = nullptr);

void LaunchA4TinyAluInline64Kernel(
    hipStream_t stream, uint32_t igrid, const TinyAluA4Plan &h_plan, const TinyAluA4Plan *d_plan,
    const uint64_t *global_filter, const uint32_t *d_act_rows, uint64_t n, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, const AggSoaSet *d_slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t *d_need_grow, uint32_t *d_overflow);

int32_t RunA4TinyAluInline64Direct(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                   const TinyAluA4Plan &h_plan, TenzzaAggResultDesc *result,
                                   int32_t device_id, ScratchBudgetTracker &tracker);

bool TryLaunchA0FusedMultiAggFast(hipStream_t stream, const GaggResolvedContext &ctx,
                                  uint32_t nblocks, GaggPartialAggState *d_part,
                                  uint32_t *d_overflow, void *d_stage_buf, size_t stage_cap,
                                  uint8_t max_fast_mode);

int32_t TryRunA4Inline64MultiAggFusedFast16(const GaggResolvedContext &ctx,
                                            const TenzzaAggPlanDesc *plan,
                                            TenzzaAggResultDesc *result, int32_t device_id,
                                            ScratchBudgetTracker &tracker, uint8_t max_fast_mode,
                                            const TinyAluA4Plan *tiny_a4_or_null = nullptr);

int32_t RunA0UngroupedFused(const GaggResolvedContext &ctx, TenzzaAggResultDesc *result,
                            int32_t device_id, ScratchBudgetTracker &tracker,
                            uint8_t max_fast_mode = 0u,
                            const TinyAluA0Plan *tiny_a0_or_null = nullptr,
                            uint32_t num_tiny_batches = 1u);

} // namespace tenzza::agg
