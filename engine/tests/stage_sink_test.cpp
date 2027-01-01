// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 unit tests for Slice J3a StageIR Sink Bricks:
//   - ComputeStageKeyPackPlan (1..8 keys, 64b/128b/192b, DictCodeU32, float, 1-key I128)
//   - UngroupedReduceSink, SmemHashAggSink, GlobalHashAggSink, DirectArrayAggSink
//   - BlockTopKSink, RadixScatterSink, auto-registration, portability, and fail-closed guards.

#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/stage_bricks_agg_sink.hpp"
#include "expr/jit_codegen/stage_bricks_topk_scatter_sink.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <array>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace tenzza::jit;

// Verify exact bit-for-bit layout/ABI contract with fused_agg_finalize.hpp / emitted RTC structs.
static_assert(std::is_standard_layout_v<StageA0Partial>);
static_assert(std::is_trivially_copyable_v<StageA0Partial>);
static_assert(sizeof(StageA0Partial) == 32u);
static_assert(alignof(StageA0Partial) == 8u);
static_assert(offsetof(StageA0Partial, u0) == 0u);
static_assert(offsetof(StageA0Partial, u1) == 8u);
static_assert(offsetof(StageA0Partial, u2) == 16u);
static_assert(offsetof(StageA0Partial, u3) == 24u);
static_assert(std::is_standard_layout_v<StageAggSoaSlotPtrs>);
static_assert(std::is_trivially_copyable_v<StageAggSoaSlotPtrs>);
static_assert(sizeof(StageAggSoaSlotPtrs) == 5u * sizeof(void *));
static_assert(sizeof(StageAggSoaSlotPtrs) == 40u);
static_assert(alignof(StageAggSoaSlotPtrs) == alignof(void *));
static_assert(offsetof(StageAggSoaSlotPtrs, u64_a) == 0u);
static_assert(offsetof(StageAggSoaSlotPtrs, u64_b) == 8u);
static_assert(offsetof(StageAggSoaSlotPtrs, u64_c) == 16u);
static_assert(offsetof(StageAggSoaSlotPtrs, u64_d) == 24u);
static_assert(offsetof(StageAggSoaSlotPtrs, f64_a) == 32u);
static_assert(std::is_standard_layout_v<StageAggSoaDev>);
static_assert(std::is_trivially_copyable_v<StageAggSoaDev>);
static_assert(sizeof(StageAggSoaDev) == kStageMaxGroupedAggs * sizeof(StageAggSoaSlotPtrs));
static_assert(kStageMaxGroupedAggs == 16u);
static_assert(sizeof(StageAggSoaDev) == 640u);
static_assert(alignof(StageAggSoaDev) == alignof(StageAggSoaSlotPtrs));
static_assert(offsetof(StageAggSoaDev, ptrs) == 0u);

void AssertPortableSource(const std::string &src) {
    assert(src.find("cudaMalloc") == std::string::npos);
    assert(src.find("cudaFree") == std::string::npos);
    assert(src.find("cudaMemcpy") == std::string::npos);
    assert(src.find("cudaStream") == std::string::npos);
    assert(src.find("cuda_runtime") == std::string::npos);
    assert(src.find("__ballot_sync(0xffffffff") == std::string::npos);
    assert(src.find("__ballot_sync(0xFFFFFFFF") == std::string::npos);
    assert(src.find("__shfl_sync") == std::string::npos);
    assert(src.find("__shfl_down_sync") == std::string::npos);
    assert(src.find("__shfl_xor_sync") == std::string::npos);
    assert(src.find("__shfl_up_sync") == std::string::npos);
    assert(src.find("__syncwarp") == std::string::npos);
    assert(src.find("__any_sync") == std::string::npos);
    assert(src.find("__all_sync") == std::string::npos);
    // Zero __threadfence() in AggSink helpers/kernels (only permitted inside dialect pre-SM70 #else guard).
    const std::size_t body_pos = src.find("struct StageAggSoaSlotPtrs");
    const std::size_t entry_pos = src.find("extern \"C\" __global__");
    const std::size_t check_from = (body_pos != std::string::npos) ? body_pos : entry_pos;
    assert(check_from != std::string::npos);
    assert(src.find("__threadfence()", check_from) == std::string::npos);
    assert(src.find("__threadfence_block()", check_from) == std::string::npos);
}

void AssertNoBitOverlap(const StageKeyPackPlan &plan) {
    std::array<bool, 192u> used{};
    const uint32_t max_bits = static_cast<uint32_t>(plan.key_words) * 64u;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const auto &f = plan.fields[k];
        assert(f.val_bits > 0u);
        assert(static_cast<uint32_t>(f.bit_offset) + f.val_bits <= max_bits);
        for (uint32_t b = 0u; b < f.val_bits; ++b) {
            const uint32_t pos = static_cast<uint32_t>(f.bit_offset) + b;
            assert(!used[pos]);
            used[pos] = true;
        }
        if (f.has_null_bit != 0u) {
            assert(f.null_bit_pos < max_bits);
            assert(!used[f.null_bit_pos]);
            used[f.null_bit_pos] = true;
        }
    }
}

StageEmitResult CanonicalizeAndEmit(const StageEmitter &emitter,
                                    const StageIR &raw,
                                    const StageEmitOptions &opts = {}) {
    StageIR canon;
    StageLiteralBindings bind;
    StageSignature sig;
    std::string err;
    const bool ok = CanonicalizeStageIR(raw, canon, bind, sig, err);
    assert(ok && err.empty());
    return emitter.Emit(canon, sig, opts);
}

StageExprInstr MakeColInstr(uint8_t dst, uint16_t col_idx, int32_t dt) {
    return StageExprInstr{TENZZA_EOP_COLUMN, dst, kStageNoReg, kStageNoReg, kStageNoReg,
                          static_cast<uint8_t>(dt), 0u, 0u, col_idx, kStageNoSlot, 0LL, 0ULL, 0u, {}};
}

void TestComputeStageKeyPackPlan() {
    StageKeyPackPlan plan{};
    std::string err;

    // 1. Single direct 64-bit scalar & float & DictCodeU32 keys.
    for (int32_t dt : {TENZZA_DTYPE_BOOL, TENZZA_DTYPE_I8, TENZZA_DTYPE_I16, TENZZA_DTYPE_I32,
                       TENZZA_DTYPE_I64, TENZZA_DTYPE_U8, TENZZA_DTYPE_U16, TENZZA_DTYPE_U32,
                       TENZZA_DTYPE_U64, TENZZA_DTYPE_F32, TENZZA_DTYPE_F64}) {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 1u;
        s.key_dtypes[0] = dt;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 1u && plan.key_is_128 == 0u && plan.single_direct == 1u);
        assert(plan.extra_slots == 2u && plan.fields[0].val_bits == 64u);
        const bool is_flt = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
        assert(plan.fields[0].requires_rep_gather == (is_flt ? 1u : 0u));
        assert(plan.fused_finalize_compat == (is_flt ? 0u : 1u));
        AssertNoBitOverlap(plan);
    }
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 1u;
        s.key_dtypes[0] = TENZZA_DTYPE_U32;
        s.key_is_dict_u32[0] = 1u;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 1u && plan.single_direct == 1u && plan.fields[0].is_dict_code == 1u);
        assert(plan.fields[0].requires_rep_gather == 0u && plan.fused_finalize_compat == 1u);
    }
    // 2. Single 1-key I128 -> key_words=2, key_is_128=1, extra_slots=0, fused_finalize_compat=0.
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 1u;
        s.key_dtypes[0] = TENZZA_DTYPE_I128;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 2u && plan.key_is_128 == 1u && plan.single_direct == 0u);
        assert(plan.extra_slots == 0u && plan.fields[0].val_bits == 128u);
        assert(plan.fields[0].requires_rep_gather == 0u && plan.fused_finalize_compat == 0u);
        AssertNoBitOverlap(plan);
    }
    // 3. Multi-key 64b packed (I32 + I16 + I8 + BOOL = 57 + 4 = 61 <= 64) & 64b with F32.
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 4u;
        s.key_dtypes[0] = TENZZA_DTYPE_I32;
        s.key_dtypes[1] = TENZZA_DTYPE_I16;
        s.key_dtypes[2] = TENZZA_DTYPE_I8;
        s.key_dtypes[3] = TENZZA_DTYPE_BOOL;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 1u && plan.key_is_128 == 0u && plan.single_direct == 0u);
        assert(plan.extra_slots == 1u && plan.total_bits == 61u);
        assert(plan.fused_finalize_compat == 1u);
        for (uint32_t k = 0u; k < 4u; ++k) {
            assert(plan.fields[k].has_null_bit == 1u && plan.fields[k].requires_rep_gather == 0u);
        }
        AssertNoBitOverlap(plan);
    }
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 2u;
        s.key_dtypes[0] = TENZZA_DTYPE_F32;
        s.key_dtypes[1] = TENZZA_DTYPE_I16;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 1u && plan.fused_finalize_compat == 0u);
        assert(plan.fields[0].requires_rep_gather == 1u && plan.fields[1].requires_rep_gather == 0u);
        AssertNoBitOverlap(plan);
    }
    // 4. Multi-key 128b packed (Dict + F64 + F32 = 128b -> rep_gather, 8x I16 = 128b -> compat).
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 3u;
        s.key_dtypes[0] = TENZZA_DTYPE_U32; s.key_is_dict_u32[0] = 1u;
        s.key_dtypes[1] = TENZZA_DTYPE_F64;
        s.key_dtypes[2] = TENZZA_DTYPE_F32;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 2u && plan.key_is_128 == 1u && plan.extra_slots == 0u);
        assert(plan.fields[0].is_dict_code == 1u && plan.fields[0].requires_rep_gather == 0u);
        assert(plan.fields[1].requires_rep_gather == 1u && plan.fields[2].requires_rep_gather == 1u);
        assert(plan.fused_finalize_compat == 0u);
        AssertNoBitOverlap(plan);
    }
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 8u;
        for (uint32_t k = 0u; k < 8u; ++k) s.key_dtypes[k] = TENZZA_DTYPE_I16;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 2u && plan.key_is_128 == 1u && plan.total_bits == 128u);
        assert(plan.fused_finalize_compat == 1u);
        AssertNoBitOverlap(plan);
    }
    // 5. Multi-key 192b packed: with null bits (4x I32 + 2x I16 = 160 + 6 = 166 <= 192) & full 192b (6x I32).
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 6u;
        s.key_dtypes[0] = TENZZA_DTYPE_I32;
        s.key_dtypes[1] = TENZZA_DTYPE_I32;
        s.key_dtypes[2] = TENZZA_DTYPE_I32;
        s.key_dtypes[3] = TENZZA_DTYPE_I32;
        s.key_dtypes[4] = TENZZA_DTYPE_I16;
        s.key_dtypes[5] = TENZZA_DTYPE_I16;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 3u && plan.key_is_128 == 0u && plan.key_has_nulls == 1u);
        assert(plan.total_bits == 166u && plan.fused_finalize_compat == 0u);
        for (uint32_t k = 0u; k < 6u; ++k) assert(plan.fields[k].has_null_bit == 1u);
        AssertNoBitOverlap(plan);
    }
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 6u;
        for (uint32_t k = 0u; k < 6u; ++k) s.key_dtypes[k] = TENZZA_DTYPE_I32;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 3u && plan.key_has_nulls == 0u && plan.total_bits == 192u);
        assert(plan.fused_finalize_compat == 0u);
        AssertNoBitOverlap(plan);
    }
    // 6. Fail-closed cases.
    {
        StageSinkSpec bad{};
        bad.kind = StageKind::AGG_GROUPED;
        bad.num_keys = 0u;
        assert(!ComputeStageKeyPackPlan(bad, plan, err));
        bad.num_keys = 4u;
        for (uint32_t k = 0u; k < 4u; ++k) bad.key_dtypes[k] = TENZZA_DTYPE_I64; // 256b > 192b
        assert(!ComputeStageKeyPackPlan(bad, plan, err));
        bad.num_keys = 2u;
        bad.key_dtypes[0] = TENZZA_DTYPE_I128;
        bad.key_dtypes[1] = TENZZA_DTYPE_I32;
        assert(!ComputeStageKeyPackPlan(bad, plan, err));
        bad.num_keys = 1u;
        bad.key_dtypes[0] = TENZZA_DTYPE_VARCHAR;
        bad.key_is_dict_u32[0] = 0u;
        assert(!ComputeStageKeyPackPlan(bad, plan, err));
        bad.key_dtypes[0] = TENZZA_DTYPE_I64;
        bad.key_is_dict_u32[0] = 1u;
        assert(!ComputeStageKeyPackPlan(bad, plan, err));
    }
}

void TestUngroupedReduceSink() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    // Rich 9-aggregate ungrouped stage: COUNT*, COUNT, SUM_I128, SUM_CHECKED_I128, SUM_F64,
    // AVG(I64), MIN(F64), MAX(F64), MIN(I128), with per-agg FILTER + global filter + IN_LIST + CompCache!
    StageIR ir{};
    ir.kind = StageKind::AGG_UNGROUPED;
    ir.has_input_filter_bitmask = 1u;
    ir.columns = {
        {TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
        {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
    };
    ir.instrs = {
        MakeColInstr(0u, 0u, TENZZA_DTYPE_I64),
        MakeColInstr(1u, 1u, TENZZA_DTYPE_F64),
        MakeColInstr(2u, 2u, TENZZA_DTYPE_I128),
    };
    StageInListSpec il{};
    il.load_id = 0u;
    il.dtype = TENZZA_DTYPE_I64;
    il.use_bitset = 1u;
    il.raw_values = {1ULL, 2ULL, 5ULL, 10ULL};
    ir.in_lists.push_back(il);
    ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});

    ir.sink.kind = StageKind::AGG_UNGROUPED;
    ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
    ir.sink.has_global_filter_bitmask = 1u;
    ir.sink.num_aggs = 9u;
    ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[1] = {TENZZA_AGG_OP_COUNT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 0u, 1u, 1u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[2] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[3] = {TENZZA_AGG_OP_SUM_CHECKED_I128, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 1u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[4] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 1u, 1u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[5] = {TENZZA_AGG_OP_AVG, TENZZA_DTYPE_I64, TENZZA_DTYPE_F64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[6] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[7] = {TENZZA_AGG_OP_MAX, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    ir.sink.aggs[8] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

    const auto res = CanonicalizeAndEmit(emitter, ir);
    assert(res.ok && res.error.empty());
    AssertPortableSource(res.source);
    assert(res.source.find("StageA0Partial* __restrict__ d_partials") != std::string::npos);
    assert(res.source.find("8ULL * Word(gridDim.x) + Word(blockIdx.x)") != std::string::npos);
    assert(res.source.find("reduceA0Count(") != std::string::npos);
    assert(res.source.find("reduceA0I128(") != std::string::npos);
    assert(res.source.find("reduceA0F64(") != std::string::npos);
    assert(res.source.find("reduceA0MinMax(") != std::string::npos);
    assert(res.source.find("reduceA0MinMaxI128(") != std::string::npos);
    // P0-1: safe_i128_hi order-safety fallback guard, zero per-block d_flags[0] false-overflow check.
    assert(res.source.find("const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;") != std::string::npos);
    assert(res.source.find("if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; active = false; break; }") != std::string::npos);
    assert(res.source.find("if (sp[0].u2 != sign_ext)") == std::string::npos);
    assert(res.source.find("af1_bits") != std::string::npos);
    assert(res.source.find("af4_bits") != std::string::npos);
    assert(res.source.find("s_in0_mask") != std::string::npos);
    assert(res.source.find("refreshCompCache") != std::string::npos);

    // Fail-closed checks: unsupported agg_op, bad val_transform, SUM_I128 on F64, checked_i128 on non-I128.
    {
        StageIR bad = ir;
        bad.sink.num_aggs = 1u;
        bad.sink.aggs[0] = {TENZZA_AGG_OP_VAR_SAMP, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);

        bad.sink.aggs[0] = {TENZZA_AGG_OP_COUNT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_VARCHAR_CHAR_LEN, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);

        bad.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_F64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);

        bad.sink.aggs[0] = {TENZZA_AGG_OP_SUM_CHECKED_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 1u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);

        bad.sink.aggs[0] = {TENZZA_AGG_OP_AVG_CHECKED_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_F64, 0u, 1u, 0u, 0u, 1u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);
    }

    // Ungrouped COUNT(DISTINCT) with portable warp-dedup (__match_any_sync + HIP wave64 fallback).
    {
        StageIR cd = ir;
        cd.sink.num_aggs = 2u;
        cd.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        cd.sink.aggs[1] = {TENZZA_AGG_OP_COUNT_DISTINCT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto cd_res = CanonicalizeAndEmit(emitter, cd);
        assert(cd_res.ok);
        AssertPortableSource(cd_res.source);
        assert(cd_res.source.find("warpMatchAnyMask(") != std::string::npos);
        assert(cd_res.source.find("__match_any_sync(") != std::string::npos);
        assert(cd_res.source.find("warpDedupLeader(") != std::string::npos);
        assert(cd_res.source.find("insertDistinctPair(") != std::string::npos);
        assert(cd_res.source.find("d_distinct_soa") != std::string::npos);
    }
}

void TestGroupedAggSinks() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    // 1. SmemHashAggSink: 1-key, 3-key 128b, 6-key 192b, 1-key I128, DictCodeU32, float keys, 8 I128 aggs SMEM budget.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_U32, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 3u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_U32),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_F64),
            MakeColInstr(2u, 2u, TENZZA_DTYPE_I32),
            MakeColInstr(3u, 3u, TENZZA_DTYPE_I64),
        };
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::SMEM_HASH;
        ir.sink.num_keys = 3u;
        ir.sink.key_regs[0] = 0u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_U32; ir.sink.key_is_dict_u32[0] = 1u;
        ir.sink.key_regs[1] = 1u; ir.sink.key_dtypes[1] = TENZZA_DTYPE_F64;
        ir.sink.key_regs[2] = 2u; ir.sink.key_dtypes[2] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 3u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 3u, 1u, 1u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[2] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok && res.approx_smem_bytes <= 36864u);
        AssertPortableSource(res.source);
        assert(res.source.find("lookupSmem128(") != std::string::npos);
        assert(res.source.find("probeGlobal128(") != std::string::npos);
        assert(res.source.find("doubleOrderKey(") != std::string::npos);
        assert(res.source.find("doubleMinMaxOrderKey(") != std::string::npos);
        assert(res.source.find("0xFFFFFFFFu") != std::string::npos);
        // P1-2: s_stop must capture local_ovf || local_fb even if d_flags == nullptr.
        assert(res.source.find("if (local_ovf || local_fb || local_aborted) atomicOr(&s_stop, 1u);") != std::string::npos);
        // P1-3a: dynamic replicated SMEM + 1-entry register coalescer + wait-free acquire/release global HT.
        assert(res.source.find("extern __shared__ Word s_dyn[];") != std::string::npos);
        assert(res.source.find("uint32_t smem_replicas") != std::string::npos);
        assert(res.source.find("uint32_t smem_cap") != std::string::npos);
        assert(res.source.find("tid & (smem_replicas - 1u)") != std::string::npos);
        assert(res.source.find("coal_c0") != std::string::npos);
        assert(res.source.find("storeReleaseU64(") != std::string::npos);
        assert(res.source.find("loadAcquireU64(") != std::string::npos);
        // P0-1: CTA acquire/release ordering on SMEM_HASH 128b, zero atomicExch on rk0/rk1.
        assert(res.source.find("storeReleaseCtaU64(") != std::string::npos);
        assert(res.source.find("loadAcquireCtaU64(") != std::string::npos);
        assert(res.source.find("atomicExch(reinterpret_cast<unsigned long long*>(&rk0[") == std::string::npos);
        assert(res.source.find("atomicExch(reinterpret_cast<unsigned long long*>(&rk1[") == std::string::npos);
    }

    // 2. SmemHashAggSink: 6-key 192b + 8 I128 aggs (with checked I128) stays <= 36 KiB SMEM; 16 aggs supported!
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        for (uint16_t k = 0u; k < 6u; ++k) {
            const int32_t dt = (k < 4u) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I16;
            ir.columns.push_back({dt, StageSourceKind::FLAT, 1u, 0u, k, 0u, kStageNoReg, 0u});
            ir.instrs.push_back(MakeColInstr(static_cast<uint8_t>(k), k, dt));
            ir.sink.key_regs[k] = static_cast<uint8_t>(k);
            ir.sink.key_dtypes[k] = dt;
        }
        ir.columns.push_back({TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 6u, 0u, kStageNoReg, 0u});
        ir.instrs.push_back(MakeColInstr(6u, 6u, TENZZA_DTYPE_I128));
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::SMEM_HASH;
        ir.sink.num_keys = 6u;
        ir.sink.num_aggs = 8u;
        for (uint8_t a = 0u; a < 8u; ++a) {
            const int32_t op = (a == 0u) ? TENZZA_AGG_OP_AVG_CHECKED_I128
                                         : ((a % 2u == 0u) ? TENZZA_AGG_OP_SUM_I128 : TENZZA_AGG_OP_MAX);
            ir.sink.aggs[a] = {op, TENZZA_DTYPE_I128, (a == 0u) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128,
                               6u, 1u, 0u, 0u, static_cast<uint8_t>(a == 0u ? 1u : 0u), TENZZA_AGG_VAL_IDENTITY, {}};
        }
        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok && res.approx_smem_bytes <= 36864u);
        AssertPortableSource(res.source);
        assert(res.source.find("lookupSmem192(") != std::string::npos);
        assert(res.source.find("probeGlobal192(") != std::string::npos);
        assert(res.source.find("atomicMinMaxI128(") != std::string::npos);
        assert(res.source.find("storeReleaseU32(") != std::string::npos);
        assert(res.source.find("loadAcquireU32(") != std::string::npos);
        assert(res.source.find("storeReleaseCtaU32(") != std::string::npos);
        assert(res.source.find("loadAcquireCtaU32(") != std::string::npos);
        assert(res.source.find("atomicExch(reinterpret_cast<unsigned long long*>(&rk2[") == std::string::npos);
        assert(res.source.find("const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;") != std::string::npos);
        assert(res.source.find("if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi)") != std::string::npos);

        // P1-3a: 16 grouped aggs succeed cleanly with ptrs[16]!
        ir.sink.num_aggs = 16u;
        for (uint8_t a = 8u; a < 16u; ++a) ir.sink.aggs[a] = ir.sink.aggs[a % 8u];
        const auto res16 = CanonicalizeAndEmit(emitter, ir);
        assert(res16.ok);
        AssertPortableSource(res16.source);
        assert(res16.source.find("StageAggSoaSlotPtrs ptrs[16];") != std::string::npos);
        assert(res16.source.find("d_soa->ptrs[15u]") != std::string::npos);

        // Fail-closed when num_aggs > 16.
        ir.sink.num_aggs = 17u;
        StageIR canon_bad; StageLiteralBindings bind_bad; StageSignature sig_bad; std::string err_bad;
        assert(!CanonicalizeStageIR(ir, canon_bad, bind_bad, sig_bad, err_bad));
    }

    // 3. GlobalHashAggSink: 1-key I128 + checked I128 SUM/AVG + I128 MIN/MAX + F64 SUM/MAX, no SMEM HT.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_I128),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_F64),
        };
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::GLOBAL_HASH;
        ir.sink.num_keys = 1u;
        ir.sink.key_regs[0] = 0u;
        ir.sink.key_dtypes[0] = TENZZA_DTYPE_I128;
        ir.sink.num_aggs = 4u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_CHECKED_I128, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 1u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[2] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[3] = {TENZZA_AGG_OP_MAX, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok);
        AssertPortableSource(res.source);
        assert(res.source.find("probeGlobal128(") != std::string::npos);
        assert(res.source.find("lookupSmem") == std::string::npos);
        assert(res.source.find("atomicMinMaxI128(") != std::string::npos);
        assert(res.source.find("const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;") != std::string::npos);
        assert(res.source.find("if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi)") != std::string::npos);
    }

    // 4. DirectArrayAggSink: ABI alignment (extra_slots, Word direct_min_key, ht_cap+1/ht_cap, checked I128) + fail-closed checks.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_I32),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_I128),
        };
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::DIRECT_ARRAY;
        ir.sink.num_keys = 1u;
        ir.sink.key_regs[0] = 0u;
        ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 2u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_AVG_CHECKED_I128, TENZZA_DTYPE_I128, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 1u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok);
        AssertPortableSource(res.source);
        assert(res.source.find("uint32_t extra_slots") != std::string::npos);
        assert(res.source.find("Word direct_min_key") != std::string::npos);
        assert(res.source.find("Word direct_range") != std::string::npos);
        assert(res.source.find("if (extra_slots < 2u || ht_cap >= 0xFFFFFFFEULL)") != std::string::npos);
        assert(res.source.find("uint32_t(ht_cap + 1ULL)") != std::string::npos);
        assert(res.source.find("if (extra_slots < 1u || ht_cap >= 0xFFFFFFFFULL)") != std::string::npos);
        assert(res.source.find("uint32_t(ht_cap)") != std::string::npos);
        assert(res.source.find("uint32_t smem_replicas") != std::string::npos);
        assert(res.source.find("extern __shared__ Word s_dyn[];") != std::string::npos);
        assert(res.source.find("tid & (smem_replicas - 1u)") != std::string::npos);
        assert(res.source.find("last_slot") != std::string::npos);
        assert(res.source.find("_enc_k = encodeOrder64(") != std::string::npos);
        assert(res.source.find("d_ht_k0[") != std::string::npos);
        assert(res.source.find("const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;") != std::string::npos);
        assert(res.source.find("if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi)") != std::string::npos);

        // Unsigned U64 high-range DirectArrayAggSink uses unsigned Word comparison (no < 0LL check).
        StageIR u64_ir = ir;
        u64_ir.columns[0].dtype = TENZZA_DTYPE_U64;
        u64_ir.instrs[0].result_dtype = TENZZA_DTYPE_U64;
        u64_ir.sink.key_dtypes[0] = TENZZA_DTYPE_U64;
        const auto u64_res = CanonicalizeAndEmit(emitter, u64_ir);
        assert(u64_res.ok);
        assert(u64_res.source.find("if (_uv < direct_min_key)") != std::string::npos);
        assert(u64_res.source.find("direct_min_key < 0LL") == std::string::npos);

        // Fail-closed: multi-key direct array or float key.
        StageIR bad_multi = ir;
        bad_multi.sink.num_keys = 2u;
        bad_multi.sink.key_regs[1] = 0u;
        bad_multi.sink.key_dtypes[1] = TENZZA_DTYPE_I32;
        assert(!CanonicalizeAndEmit(emitter, bad_multi).ok);

        StageIR bad_flt = ir;
        bad_flt.columns[0].dtype = TENZZA_DTYPE_F64;
        bad_flt.instrs[0].result_dtype = TENZZA_DTYPE_F64;
        bad_flt.sink.key_dtypes[0] = TENZZA_DTYPE_F64;
        assert(!CanonicalizeAndEmit(emitter, bad_flt).ok);
    }
}

void TestBlockTopKSink() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    auto build_topk = [&](uint32_t limit_k, uint32_t offset_m) {
        StageIR ir{};
        ir.kind = StageKind::TOPN_BLOCK;
        ir.columns = {
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_U64, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F32, StageSourceKind::FLAT, 1u, 0u, 3u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_F64),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_I64),
            MakeColInstr(2u, 2u, TENZZA_DTYPE_U64),
            MakeColInstr(3u, 3u, TENZZA_DTYPE_F32),
        };
        ir.sink.kind = StageKind::TOPN_BLOCK;
        ir.sink.limit_k = limit_k;
        ir.sink.offset_m = offset_m;
        ir.sink.num_order_keys = 4u;
        ir.sink.stable_tiebreak = 1u;
        ir.sink.order_keys[0] = {0u, 1u, 0u, 0u, TENZZA_DTYPE_F64}; // DESC NULLS LAST
        ir.sink.order_keys[1] = {1u, 0u, 1u, 0u, TENZZA_DTYPE_I64}; // ASC  NULLS FIRST
        ir.sink.order_keys[2] = {2u, 1u, 1u, 0u, TENZZA_DTYPE_U64}; // DESC NULLS FIRST
        ir.sink.order_keys[3] = {3u, 0u, 0u, 0u, TENZZA_DTYPE_F32}; // ASC  NULLS LAST
        return ir;
    };

    // Verify StageMultiSubSinkDev / StageMultiSinkDev standard-layout ABI.
    static_assert(std::is_standard_layout_v<StageMultiSubSinkDev>);
    static_assert(std::is_trivially_copyable_v<StageMultiSubSinkDev>);
    static_assert(sizeof(StageMultiSubSinkDev) == 80u);
    static_assert(sizeof(StageMultiSinkDev) == 640u);

    // P1-3b: LIMIT 10 OFFSET 0 and LIMIT 25 OFFSET 5 share IDENTICAL StageSignature & kernel source!
    {
        StageIR c1, c2; StageLiteralBindings b1, b2; StageSignature s1, s2; std::string err;
        assert(CanonicalizeStageIR(build_topk(10u, 0u), c1, b1, s1, err));
        assert(CanonicalizeStageIR(build_topk(25u, 5u), c2, b2, s2, err));
        assert(s1 == s2);
        assert(c1.sink.limit_k == 0u && c1.sink.offset_m == 0u);
        assert(ValidateStageIR(c1, err));

        const auto res1 = emitter.Emit(c1, s1);
        const auto res2 = emitter.Emit(c2, s2);
        assert(res1.ok && res2.ok && res1.source == res2.source);
        assert(res1.approx_smem_bytes < 32768u);
        AssertPortableSource(res1.source);
        assert(res1.source.find("StageTopKBlockCand* __restrict__ d_block_cands") != std::string::npos);
        assert(res1.source.find("extern __shared__ Word s_topk_dyn[];") != std::string::npos);
        assert(res1.source.find("uint32_t limit_k") != std::string::npos);
        assert(res1.source.find("uint32_t offset_m") != std::string::npos);
        assert(res1.source.find("const uint32_t k_eff = uint32_t(k_eff64);") != std::string::npos);
        assert(res1.source.find("uint32_t cap_m = 16u; while (cap_m < k_eff) cap_m <<= 1u;") != std::string::npos);
        assert(res1.source.find("constexpr uint32_t kEff") == std::string::npos);
        assert(res1.source.find("topkBitonicSortAsc(v_tile, batch_b, tid)") != std::string::npos);
        assert(res1.source.find("topkBitonicMerge(v_best, 0u, cap_m, true, tid)") != std::string::npos);
        assert(res1.source.find("topkBitonicMerge(v_best, 384u, 128u, false, tid)") != std::string::npos);
        assert(res1.source.find("topkBitonicMerge(v_best, 256u, 256u, false, tid)") != std::string::npos);
        assert(res1.source.find("topkBitonicMerge(v_best, 0u, 512u, true, tid)") != std::string::npos);
        assert(res1.source.find("doubleOrderKey(") != std::string::npos);
        assert(res1.source.find("floatOrderKey(") != std::string::npos);

        // PlanStageTopKSmem exact 8B-aligned sizing & boundary transitions across 1..512.
        const auto sp1 = PlanStageTopKSmem(1u, 1u);
        assert(sp1.cap_m == 16u && sp1.batch_b == 256u && sp1.dyn_smem_bytes > 0u && (sp1.dyn_smem_bytes % 16u) == 0u);
        const auto sp16 = PlanStageTopKSmem(4u, 16u);
        const auto sp17 = PlanStageTopKSmem(4u, 17u);
        assert(sp16.cap_m == 16u && sp16.batch_b == 256u);
        assert(sp17.cap_m == 32u && sp17.batch_b == 256u && sp17.dyn_smem_bytes > sp16.dyn_smem_bytes);
        const auto sp30 = PlanStageTopKSmem(4u, 30u);
        assert(sp30.cap_m == 32u && sp30.batch_b == 256u && sp30.dyn_smem_bytes == sp17.dyn_smem_bytes);
        const auto sp256 = PlanStageTopKSmem(4u, 256u);
        const auto sp257 = PlanStageTopKSmem(4u, 257u);
        assert(sp256.cap_m == 256u && sp256.batch_b == 256u);
        assert(sp257.cap_m == 512u && sp257.batch_b == 128u && sp257.dyn_smem_bytes > sp256.dyn_smem_bytes && sp257.dyn_smem_bytes < 32768u);
        const auto sp512 = PlanStageTopKSmem(4u, 512u);
        assert(sp512.cap_m == 512u && sp512.batch_b == 128u && sp512.dyn_smem_bytes == sp257.dyn_smem_bytes);
        assert(PlanStageTopKSmem(4u, 0u).dyn_smem_bytes == 0u);
        assert(PlanStageTopKSmem(4u, 513u).dyn_smem_bytes == 0u);
        assert(PlanStageTopKSmem(0u, 10u).dyn_smem_bytes == 0u);
    }

    // Inline filter clauses (EXPR_PRED + IN_LIST) inside BlockTopKSink before order-key evaluation.
    {
        StageIR filt_ir = build_topk(15u, 0u);
        filt_ir.instrs.push_back({TENZZA_EOP_CONSTANT, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 42LL, 0ULL, 0u, {}});
        filt_ir.instrs.push_back({TENZZA_EOP_GREATER_THAN, 5u, 1u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        StageInListSpec il{}; il.load_id = 1u; il.dtype = TENZZA_DTYPE_I64; il.use_bitset = 1u; il.raw_values = {10ULL, 20ULL, 30ULL};
        filt_ir.in_lists.push_back(il);
        filt_ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 5u, kStageNoSlot, 0u, 0u});
        filt_ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        const auto fres = CanonicalizeAndEmit(emitter, filt_ir);
        assert(fres.ok);
        AssertPortableSource(fres.source);
        const std::size_t body_pos = fres.source.find(fres.entry_name);
        assert(body_pos != std::string::npos);
        const std::size_t flt_pos = fres.source.find("in0_mask", body_pos);
        const std::size_t ord_pos = fres.source.find("encodeTopKOrder64(", body_pos);
        assert(flt_pos != std::string::npos && ord_pos != std::string::npos && flt_pos < ord_pos);
    }

    // Fail-closed: I128 order key rejected.
    {
        StageIR bad{};
        bad.kind = StageKind::TOPN_BLOCK;
        bad.columns = {{TENZZA_DTYPE_I128, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        bad.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I128)};
        bad.sink.kind = StageKind::TOPN_BLOCK;
        bad.sink.limit_k = 10u;
        bad.sink.num_order_keys = 1u;
        bad.sink.order_keys[0] = {0u, 0u, 0u, 0u, TENZZA_DTYPE_I128};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);
    }
}

void TestRadixScatterSink() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    StageIR ir{};
    ir.kind = StageKind::RADIX_SCATTER;
    ir.columns = {
        {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
        {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
    };
    ir.instrs = {
        MakeColInstr(0u, 0u, TENZZA_DTYPE_I64),
        MakeColInstr(1u, 1u, TENZZA_DTYPE_F64),
        MakeColInstr(2u, 2u, TENZZA_DTYPE_I128),
    };
    ir.sink.kind = StageKind::RADIX_SCATTER;
    ir.sink.num_hash_keys = 3u;
    ir.sink.num_radix_bits = 10u; // 1024 buckets = 4 KiB SMEM
    ir.sink.hash_key_regs[0] = 0u;
    ir.sink.hash_key_regs[1] = 1u;
    ir.sink.hash_key_regs[2] = 2u;

    const auto res = CanonicalizeAndEmit(emitter, ir);
    assert(res.ok && res.approx_smem_bytes >= 4096u && res.approx_smem_bytes <= 8192u);
    AssertPortableSource(res.source);
    assert(res.source.find("uint32_t s_buck[1024];") != std::string::npos);
    assert(res.source.find("uint32_t pass_mode") != std::string::npos);
    assert(res.source.find("doubleOrderKey(") != std::string::npos);
    assert(res.source.find("0xD1B54A32D192ED03ULL") != std::string::npos);
    assert(res.source.find("if (d_out_rids) d_out_rids[pos] = r;") != std::string::npos);
    assert(res.source.find("if (d_out_hashes) d_out_hashes[pos] = h;") != std::string::npos);
    // P1-1: fail-closed entry guard covers pass_mode, 32-bit num_rows cap, and required pass buffers.
    assert(res.source.find("pass_mode > 1u || num_rows > 0xFFFFFFFFULL || (pass_mode == 0u && !d_block_hist) || (pass_mode == 1u && !d_block_offsets)") != std::string::npos);

    // Fail-closed: num_radix_bits > 10 rejected cleanly.
    ir.sink.num_radix_bits = 11u;
    assert(!CanonicalizeAndEmit(emitter, ir).ok);
}

class StubMetalDialect final : public DialectOps {
public:
    DialectKind Kind() const noexcept override { return DialectKind::METAL; }
    std::string ScalarTypeName(int32_t dt) const override { return base_.ScalarTypeName(dt); }
    std::string WideTypeName() const override { return base_.WideTypeName(); }
    std::string GlobalPtr(const std::string &t, bool c, bool r) const override { return base_.GlobalPtr(t, c, r); }
    std::string ConstPtr(const std::string &t, bool r) const override { return base_.ConstPtr(t, r); }
    std::string SharedDecl(const std::string &t, const std::string &n, const std::string &s) const override { return base_.SharedDecl(t, n, s); }
    std::string KernelAttr(uint32_t bt, uint32_t mb) const override { return base_.KernelAttr(bt, mb); }
    std::string KernelEntryHeader(const std::string &e, uint32_t bt, uint32_t mb, const std::vector<std::string> &p) const override { return base_.KernelEntryHeader(e, bt, mb, p); }
    std::string ThreadIdxX() const override { return base_.ThreadIdxX(); }
    std::string BlockIdxX() const override { return base_.BlockIdxX(); }
    std::string BlockDimX() const override { return base_.BlockDimX(); }
    std::string GridDimX() const override { return base_.GridDimX(); }
    std::string BlockBarrier() const override { return base_.BlockBarrier(); }
    void EmitWaveBallot64(const std::string &p, const std::string &d, const std::string &s, const std::string &t, const std::string &i, std::string &o) const override { base_.EmitWaveBallot64(p, d, s, t, i, o); }
    void EmitFilterSubTileZeroSkip(const std::string &u, const std::string &a, const std::string &b, const std::string &t, const std::string &i, std::string &o) const override { base_.EmitFilterSubTileZeroSkip(u, a, b, t, i, o); }
    void EmitFilterSubTileBallot(const std::string &p, const std::string &u, const std::string &r, const std::string &t, const std::string &i, std::string &o) const override { base_.EmitFilterSubTileBallot(p, u, r, t, i, o); }
    void EmitFilterTileFlushWmask(const std::string &a, const std::string &b, const std::string &t, const std::string &i, std::string &o) const override { base_.EmitFilterTileFlushWmask(a, b, t, i, o); }
    std::string AtomicAddU64(const std::string &p, const std::string &v) const override { return base_.AtomicAddU64(p, v); }
    std::string AtomicOrU32(const std::string &p, const std::string &v) const override { return base_.AtomicOrU32(p, v); }
    std::string AtomicAddF64(const std::string &p, const std::string &v) const override { return base_.AtomicAddF64(p, v); }
    std::string BitsToFloatExpr(const std::string &b) const override { return base_.BitsToFloatExpr(b); }
    std::string BitsToDoubleExpr(const std::string &b) const override { return base_.BitsToDoubleExpr(b); }
    std::string CanonicalizeNegZeroExpr(int32_t dt, const std::string &v) const override { return base_.CanonicalizeNegZeroExpr(dt, v); }
    std::string CanonicalizeNaNExpr(int32_t dt, const std::string &v) const override { return base_.CanonicalizeNaNExpr(dt, v); }
    void EmitPrelude(const StagePreludeFlags &f, std::string &o) const override { base_.EmitPrelude(f, o); }
    void EmitEpilogue(std::string &o) const override { base_.EmitEpilogue(o); }

private:
    CudaHipDialect base_;
};

void TestNonCudaHipDialectFailsClosed() {
    StubMetalDialect metal;
    StageEmitter metal_emitter(metal);

    // 1. AGG_UNGROUPED
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_UNGROUPED;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.kind = StageKind::AGG_UNGROUPED;
        ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto auto_res = CanonicalizeAndEmit(metal_emitter, ir);
        assert(!auto_res.ok && auto_res.error.find("no sink emitter") != std::string::npos);

        StageEmitOptions direct_opts{};
        direct_opts.custom_sink_emitter = EmitUngroupedReduceSink;
        const auto direct_res = CanonicalizeAndEmit(metal_emitter, ir, direct_opts);
        assert(!direct_res.ok && direct_res.error.find("CUDA_HIP") != std::string::npos);
    }

    // 2. AGG_GROUPED (all 3 modes)
    for (StageAggMode mode : {StageAggMode::SMEM_HASH, StageAggMode::GLOBAL_HASH, StageAggMode::DIRECT_ARRAY}) {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I32)};
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = mode;
        ir.sink.num_keys = 1u;
        ir.sink.key_regs[0] = 0u;
        ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto auto_res = CanonicalizeAndEmit(metal_emitter, ir);
        assert(!auto_res.ok);

        StageEmitOptions direct_opts{};
        direct_opts.custom_sink_emitter = EmitGroupedAggSink;
        const auto direct_res = CanonicalizeAndEmit(metal_emitter, ir, direct_opts);
        assert(!direct_res.ok && direct_res.error.find("CUDA_HIP") != std::string::npos);
    }

    // 3. TOPN_BLOCK
    {
        StageIR ir{};
        ir.kind = StageKind::TOPN_BLOCK;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.kind = StageKind::TOPN_BLOCK;
        ir.sink.limit_k = 10u;
        ir.sink.num_order_keys = 1u;
        ir.sink.order_keys[0] = {0u, 0u, 0u, 0u, TENZZA_DTYPE_I64};
        assert(!CanonicalizeAndEmit(metal_emitter, ir).ok);

        StageEmitOptions direct_opts{};
        direct_opts.custom_sink_emitter = EmitBlockTopKSink;
        const auto direct_res = CanonicalizeAndEmit(metal_emitter, ir, direct_opts);
        assert(!direct_res.ok && direct_res.error.find("CUDA_HIP") != std::string::npos);
    }

    // 4. RADIX_SCATTER
    {
        StageIR ir{};
        ir.kind = StageKind::RADIX_SCATTER;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.kind = StageKind::RADIX_SCATTER;
        ir.sink.num_hash_keys = 1u;
        ir.sink.num_radix_bits = 4u;
        ir.sink.hash_key_regs[0] = 0u;
        assert(!CanonicalizeAndEmit(metal_emitter, ir).ok);

        StageEmitOptions direct_opts{};
        direct_opts.custom_sink_emitter = EmitRadixScatterSink;
        const auto direct_res = CanonicalizeAndEmit(metal_emitter, ir, direct_opts);
        assert(!direct_res.ok && direct_res.error.find("CUDA_HIP") != std::string::npos);
    }

    // 5. POST_AGG_FINALIZE (both modes) & MULTI_SINK
    {
        StageIR ir{};
        ir.kind = StageKind::POST_AGG_FINALIZE;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.kind = StageKind::POST_AGG_FINALIZE;
        ir.sink.post_agg_topk = 0u; ir.sink.num_project_cols = 1u;
        ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        assert(!CanonicalizeAndEmit(metal_emitter, ir).ok);
        StageEmitOptions direct_opts{}; direct_opts.custom_sink_emitter = EmitPostAggFinalizeSink;
        assert(!CanonicalizeAndEmit(metal_emitter, ir, direct_opts).ok);

        StageIR ms{};
        ms.kind = StageKind::MULTI_SINK;
        ms.columns = {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ms.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I32)};
        ms.sink.kind = StageKind::MULTI_SINK;
        ms.sink.num_keys = 1u; ms.sink.key_regs[0] = 0u; ms.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ms.sink.num_aggs = 1u;
        ms.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ms.sink.num_sub_sinks = 2u;
        ms.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 0x1u, {0u, 0u}};
        ms.sink.sub_sinks[1] = {StageAggMode::UNGROUPED_A0, 0x0u, {0u, 0u}};
        assert(!CanonicalizeAndEmit(metal_emitter, ms).ok);
        direct_opts.custom_sink_emitter = EmitMultiSink;
        assert(!CanonicalizeAndEmit(metal_emitter, ms, direct_opts).ok);
    }
}

void TestPostAggFinalizeAndMultiSink() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // 1. POST_AGG_FINALIZE: compacted HAVING scatter with computed AVG = sum / cnt + I128 output!
    {
        StageIR ir{};
        ir.kind = StageKind::POST_AGG_FINALIZE;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u}, // group key
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u}, // sum
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 2u, 0u, kStageNoReg, 0u}, // cnt
            {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 3u, 0u, kStageNoReg, 0u}, // sum_i128
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_I32),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_F64),
            MakeColInstr(2u, 2u, TENZZA_DTYPE_F64),
            {TENZZA_EOP_DIVIDE, 3u, 1u, 2u, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}, // avg = sum / cnt
            {TENZZA_EOP_CONSTANT, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
            {TENZZA_EOP_GREATER_THAN, 5u, 3u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}, // HAVING avg > c
            MakeColInstr(6u, 3u, TENZZA_DTYPE_I128),
        };
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 5u, kStageNoSlot, 0u, 0u});
        ir.sink.kind = StageKind::POST_AGG_FINALIZE;
        ir.sink.post_agg_topk = 0u;
        ir.sink.num_project_cols = 3u;
        ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.project_regs[1] = 3u; ir.sink.project_dtypes[1] = TENZZA_DTYPE_F64;
        ir.sink.project_regs[2] = 6u; ir.sink.project_dtypes[2] = TENZZA_DTYPE_I128;

        StageIR c1, c2; StageLiteralBindings b1, b2; StageSignature s1, s2;
        assert(CanonicalizeStageIR(ir, c1, b1, s1, err));
        ir.instrs[4].imm_i64 = 0x4024000000000000LL; // different literal (10.0) -> identical signature!
        assert(CanonicalizeStageIR(ir, c2, b2, s2, err));
        assert(s1 == s2);

        const auto res = emitter.Emit(c1, s1);
        assert(res.ok && res.error.empty());
        AssertPortableSource(res.source);
        assert(res.source.find("if (!d_out_count) { if (tid == 0u && d_flags) atomicOr(&d_flags[1], 1u); return; }") != std::string::npos);
        assert(res.source.find("blockCompactSlot(") != std::string::npos);
        assert(res.source.find("warpSize") != std::string::npos);
        assert(res.source.find("__ballot_sync(~0u,") != std::string::npos);
        assert(res.source.find("d_out_count") != std::string::npos);
        assert(res.source.find("ProjectOutArg") != std::string::npos);
        assert(res.source.find("storeWideRaw(") != std::string::npos);

        // Mode 2: HAVING + inline BlockTopK (shared BlockTopK runtime limit_k/offset_m + dynamic SMEM!)
        StageIR tk = ir;
        tk.sink.post_agg_topk = 1u;
        tk.sink.num_project_cols = 0u;
        tk.sink.limit_k = 10u; tk.sink.offset_m = 0u; tk.sink.num_order_keys = 1u;
        tk.sink.order_keys[0] = {3u, 1u, 0u, 0u, TENZZA_DTYPE_F64}; // ORDER BY avg DESC
        StageIR tk2 = tk; tk2.sink.limit_k = 25u; tk2.sink.offset_m = 5u;
        StageIR ct1, ct2; StageLiteralBindings bt1, bt2; StageSignature st1, st2;
        assert(CanonicalizeStageIR(tk, ct1, bt1, st1, err));
        assert(CanonicalizeStageIR(tk2, ct2, bt2, st2, err));
        assert(st1 == st2 && st1 != s1);
        const auto tres = emitter.Emit(ct1, st1);
        assert(tres.ok);
        AssertPortableSource(tres.source);
        assert(tres.source.find("extern __shared__ Word s_topk_dyn[];") != std::string::npos);
        assert(tres.source.find("uint32_t limit_k") != std::string::npos);
        assert(tres.source.find("uint32_t offset_m") != std::string::npos);

        // Reject malformed POST_AGG_FINALIZE IRs cleanly.
        StageIR bad = ir; bad.sink.num_project_cols = 0u; assert(!ValidateStageIR(bad, err));
        bad = ir; bad.sink.num_order_keys = 1u; assert(!ValidateStageIR(bad, err));
        bad = tk; bad.sink.num_project_cols = 1u; assert(!ValidateStageIR(bad, err));
        bad = tk; bad.sink.limit_k = 0u; bad.sink.offset_m = 3u; assert(!ValidateStageIR(bad, err));
    }

    // 2. MULTI_SINK: 3-level ROLLUP(k0, k1) -> key_mask = {0b11, 0b01, 0b00} (2 grouped + 1 ungrouped).
    {
        StageIR ms{};
        ms.kind = StageKind::MULTI_SINK;
        ms.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 3u, 0u, kStageNoReg, 0u},
        };
        ms.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_I32),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_I32),
            MakeColInstr(2u, 2u, TENZZA_DTYPE_I64),
            MakeColInstr(3u, 3u, TENZZA_DTYPE_F64),
        };
        ms.sink.kind = StageKind::MULTI_SINK;
        ms.sink.num_keys = 2u;
        ms.sink.key_regs[0] = 0u; ms.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ms.sink.key_regs[1] = 1u; ms.sink.key_dtypes[1] = TENZZA_DTYPE_I32;
        ms.sink.num_aggs = 3u;
        ms.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ms.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ms.sink.aggs[2] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 3u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ms.sink.num_sub_sinks = 3u;
        ms.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 0x3u, {0u, 0u}};  // (k0, k1)
        ms.sink.sub_sinks[1] = {StageAggMode::DIRECT_ARRAY, 0x1u, {0u, 0u}}; // (k0)
        ms.sink.sub_sinks[2] = {StageAggMode::UNGROUPED_A0, 0x0u, {0u, 0u}}; // ()

        StageIR cm1, cm2; StageLiteralBindings bm1, bm2; StageSignature sm1, sm2;
        assert(CanonicalizeStageIR(ms, cm1, bm1, sm1, err));
        assert(CanonicalizeStageIR(cm1, &bm1, cm2, bm2, sm2, err));
        assert(sm1 == sm2 && cm1 == cm2);

        const auto mres = emitter.Emit(cm1, sm1);
        assert(mres.ok && mres.error.empty());
        AssertPortableSource(mres.source);
        assert(mres.source.find("StageMultiSinkDev") != std::string::npos);
        assert(mres.source.find("d_msink->sinks[0u]") != std::string::npos);
        assert(mres.source.find("d_msink->sinks[1u]") != std::string::npos);
        assert(mres.source.find("d_msink->sinks[2u].d_partials") != std::string::npos);
        assert(mres.source.find("probeGlobal128(") != std::string::npos);
        assert(mres.source.find("reduceA0I128(") != std::string::npos);
        // Single-scan guarantee: each input column is loaded ONCE inside the tile loop!
        const std::size_t first_loop = mres.source.find("for (Word block_row = row_begin;");
        assert(first_loop != std::string::npos);
        assert(mres.source.find("for (Word block_row = row_begin;", first_loop + 1u) == std::string::npos);

        // Fail-closed malformed MULTI_SINK cases (including SMEM_HASH in ValidateStageIR & direct EmitMultiSink).
        StageIR bad = ms; bad.sink.num_sub_sinks = 1u; assert(!ValidateStageIR(bad, err));
        bad = ms; bad.sink.num_sub_sinks = 9u; assert(!ValidateStageIR(bad, err));
        bad = ms; bad.sink.sub_sinks[0].key_mask = 0x4u; assert(!ValidateStageIR(bad, err));
        bad = ms; bad.sink.sub_sinks[2].agg_mode = StageAggMode::GLOBAL_HASH; assert(!ValidateStageIR(bad, err));
        bad = ms; bad.sink.sub_sinks[0].agg_mode = StageAggMode::UNGROUPED_A0; assert(!ValidateStageIR(bad, err));
        bad = ms; bad.sink.sub_sinks[0].agg_mode = StageAggMode::SMEM_HASH; assert(!ValidateStageIR(bad, err));
        {
            StageIR sm_ir = cm1; sm_ir.sink.sub_sinks[0].agg_mode = StageAggMode::SMEM_HASH;
            BrickEmitContext sm_ctx(sm_ir, dialect); uint32_t sm_bytes = 0u;
            assert(!EmitMultiSink(sm_ctx, sm_bytes, err));
            assert(err.find("UNGROUPED_A0, DIRECT_ARRAY, or GLOBAL_HASH") != std::string::npos);
        }
        bad = ms; bad.sink.sub_sinks[0].agg_mode = StageAggMode::DIRECT_ARRAY;
        assert(!CanonicalizeAndEmit(emitter, bad).ok);

        // 3. MULTI_SINK: mixed 64b/128b/192b sub-sinks + per-agg FILTER + checked_i128 + MIN/MAX(I128).
        StageIR m2{};
        m2.kind = StageKind::MULTI_SINK;
        m2.columns = {
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 3u, 0u, kStageNoReg, 0u},
        };
        m2.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64), MakeColInstr(1u, 1u, TENZZA_DTYPE_I64),
                     MakeColInstr(2u, 2u, TENZZA_DTYPE_I32), MakeColInstr(3u, 3u, TENZZA_DTYPE_I128)};
        m2.sink.kind = StageKind::MULTI_SINK; m2.sink.num_keys = 3u;
        m2.sink.key_regs[0] = 0u; m2.sink.key_dtypes[0] = TENZZA_DTYPE_I64;
        m2.sink.key_regs[1] = 1u; m2.sink.key_dtypes[1] = TENZZA_DTYPE_I64;
        m2.sink.key_regs[2] = 2u; m2.sink.key_dtypes[2] = TENZZA_DTYPE_I32;
        m2.sink.num_aggs = 3u;
        m2.sink.aggs[0] = {TENZZA_AGG_OP_SUM_CHECKED_I128, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 3u, 1u, 1u, 0u, 1u, TENZZA_AGG_VAL_IDENTITY, {}};
        m2.sink.aggs[1] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 3u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        m2.sink.aggs[2] = {TENZZA_AGG_OP_MAX, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 3u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        m2.sink.num_sub_sinks = 4u;
        m2.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 0x7u, {0u, 0u}}; // 192b
        m2.sink.sub_sinks[1] = {StageAggMode::GLOBAL_HASH, 0x3u, {0u, 0u}}; // 128b
        m2.sink.sub_sinks[2] = {StageAggMode::GLOBAL_HASH, 0x4u, {0u, 0u}}; // 64b
        m2.sink.sub_sinks[3] = {StageAggMode::UNGROUPED_A0, 0x0u, {0u, 0u}};
        const auto m2res = CanonicalizeAndEmit(emitter, m2);
        assert(m2res.ok);
        AssertPortableSource(m2res.source);
        assert(m2res.source.find("probeGlobal192(") != std::string::npos);
        assert(m2res.source.find("probeGlobal128(") != std::string::npos);
        assert(m2res.source.find("probeGlobal64(") != std::string::npos);
        assert(m2res.source.find("af0_ok") != std::string::npos);
        assert(m2res.source.find("safe_i128_hi") != std::string::npos);
        assert(m2res.source.find("atomicMinMaxI128(") != std::string::npos);
        assert(m2res.source.find("reduceA0MinMaxI128(") != std::string::npos);
    }
}

void TestCustomSinkOverrideStillWorks() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    StageIR ir{};
    ir.kind = StageKind::RADIX_SCATTER;
    ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
    ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
    ir.sink.kind = StageKind::RADIX_SCATTER;
    ir.sink.num_hash_keys = 1u;
    ir.sink.num_radix_bits = 4u;
    ir.sink.hash_key_regs[0] = 0u;

    StageEmitOptions opts{};
    opts.custom_sink_emitter = [](BrickEmitContext &ctx, uint32_t &smem_out, std::string &) -> bool {
        ctx.sections.custom_kernel_body =
            "extern \"C\" __global__ void " + ctx.entry_name + "() { /* override_marker */ }\n";
        smem_out = 0u;
        return true;
    };
    const auto res = CanonicalizeAndEmit(emitter, ir, opts);
    assert(res.ok && res.source.find("override_marker") != std::string::npos);
}

// Host verification of P1-3a 1-atomic narrow64->I192 & U64->I192 carry/borrow exactness.
void TestNarrow64ToI192Arithmetic() {
    struct Acc192 { uint64_t lo = 0ULL, hi = 0ULL, ext = 0ULL; };
    auto add_s64 = [](Acc192 &a, int64_t val) {
        const uint64_t u = static_cast<uint64_t>(val);
        const uint64_t old_lo = a.lo;
        a.lo += u;
        if (val >= 0) {
            if ((old_lo + u) < old_lo) { if (a.hi++ == ~0ULL) ++a.ext; }
        } else {
            if ((old_lo + u) >= old_lo) { if (a.hi-- == 0ULL) --a.ext; }
        }
    };
    auto add_u64 = [](Acc192 &a, uint64_t val) {
        const uint64_t old_lo = a.lo;
        a.lo += val;
        if ((old_lo + val) < old_lo) { if (a.hi++ == ~0ULL) ++a.ext; }
    };
    auto add_ref = [](Acc192 &r, uint64_t vlo, uint64_t vhi, uint64_t vext) {
        const uint64_t nl = r.lo + vlo, c0 = (nl < r.lo) ? 1ULL : 0ULL;
        const uint64_t nh0 = r.hi + vhi, c1a = (nh0 < r.hi) ? 1ULL : 0ULL;
        const uint64_t nh = nh0 + c0, c1b = (nh < nh0) ? 1ULL : 0ULL;
        r.lo = nl; r.hi = nh; r.ext += vext + c1a + c1b;
    };

    // 1. Edge transitions around 0, -1, +1, INT64_MIN, INT64_MAX, and +/- 2^64.
    Acc192 a{}, ref{};
    const int64_t edges[] = {
        0LL, -1LL, -1LL, 1LL, 1LL,
        INT64_MIN, INT64_MIN, INT64_MIN,
        INT64_MAX, INT64_MAX, INT64_MAX,
        1LL, -1LL, INT64_MIN, -1LL, 2LL, INT64_MAX, 1LL, INT64_MIN, INT64_MIN
    };
    for (int64_t v : edges) {
        add_s64(a, v);
        const uint64_t ext = (v < 0) ? ~0ULL : 0ULL;
        add_ref(ref, static_cast<uint64_t>(v), ext, ext);
        assert(a.lo == ref.lo && a.hi == ref.hi && a.ext == ref.ext);
    }

    // 2. Positive & negative 2^128 boundary crossings!
    Acc192 pos{~0ULL, ~0ULL, 0ULL};
    add_s64(pos, 1LL);
    assert(pos.lo == 0ULL && pos.hi == 0ULL && pos.ext == 1ULL);
    add_s64(pos, -1LL);
    assert(pos.lo == ~0ULL && pos.hi == ~0ULL && pos.ext == 0ULL);

    Acc192 neg{0ULL, 0ULL, ~0ULL}; // -2^128
    add_s64(neg, -1LL);
    assert(neg.lo == ~0ULL && neg.hi == ~0ULL && neg.ext == ~1ULL);
    add_s64(neg, 1LL);
    assert(neg.lo == 0ULL && neg.hi == 0ULL && neg.ext == ~0ULL);

    // 3. Unsigned U64 -> I192 boundary crossing past 2^128.
    Acc192 ua{~0ULL, ~0ULL, 0ULL}, uref = ua;
    for (uint64_t v : {0ULL, 1ULL, ~0ULL, 0x8000000000000000ULL, ~0ULL}) {
        add_u64(ua, v);
        add_ref(uref, v, 0ULL, 0ULL);
        assert(ua.lo == uref.lo && ua.hi == uref.hi && ua.ext == uref.ext);
    }
}

void TestOp2SkewResistantParity() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    // 1. PlanStageDirectSmem: 8x -> 4x -> 1x -> 0 fallback cleanly.
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.agg_mode = StageAggMode::DIRECT_ARRAY;
        s.num_keys = 1u; s.key_dtypes[0] = TENZZA_DTYPE_I32;
        s.num_aggs = 2u;
        s.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        s.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto p8 = PlanStageDirectSmem(s, 64ULL, 2u, 45056u);
        assert(p8.replicas == 8u && p8.stride_slots == 66u && p8.dyn_smem_bytes <= 45056u);
        const auto p4 = PlanStageDirectSmem(s, 64ULL, 2u, 16384u);
        assert(p4.replicas == 4u && p4.dyn_smem_bytes <= 16384u);
        const auto p1 = PlanStageDirectSmem(s, 64ULL, 2u, 4096u);
        assert(p1.replicas == 1u && p1.dyn_smem_bytes <= 4096u);
        const auto p0 = PlanStageDirectSmem(s, 4096ULL, 2u, 98304u);
        assert(p0.replicas == 0u && p0.dyn_smem_bytes == 0u);
    }

    // 2. PlanStageSmemHash: 8x replicated low-NDV, 2048-slot dynamic SMEM, and 0 fallback.
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.agg_mode = StageAggMode::SMEM_HASH;
        s.num_keys = 1u; s.key_dtypes[0] = TENZZA_DTYPE_I64;
        s.num_aggs = 1u;
        s.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        StageKeyPackPlan kp{}; std::string err;
        assert(ComputeStageKeyPackPlan(s, kp, err));

        const auto r8 = PlanStageSmemHash(s, kp, 16ULL, 45056u);
        assert(r8.replicas == 8u && r8.smem_cap >= 16u && r8.dyn_smem_bytes <= 45056u);
        const auto c2048 = PlanStageSmemHash(s, kp, 1000ULL, 98304u);
        assert(c2048.replicas == 1u && c2048.smem_cap == 2048u && c2048.dyn_smem_bytes <= 98304u);
        const auto c_small = PlanStageSmemHash(s, kp, 1000ULL, 16384u);
        assert(c_small.replicas == 1u && c_small.smem_cap < 2048u && c_small.dyn_smem_bytes <= 16384u);
        const auto c_zero = PlanStageSmemHash(s, kp, 1000ULL, 128u);
        assert(c_zero.replicas == 0u);
    }

    // 3. Narrow64 -> I192 + volatile SUM count check vs exact AVG count + wait-free GLOBAL_HASH.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_U32, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64), MakeColInstr(1u, 1u, TENZZA_DTYPE_I64), MakeColInstr(2u, 2u, TENZZA_DTYPE_U32)};
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::GLOBAL_HASH;
        ir.sink.num_keys = 2u;
        ir.sink.key_regs[0] = 0u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I64;
        ir.sink.key_regs[1] = 1u; ir.sink.key_dtypes[1] = TENZZA_DTYPE_I64;
        ir.sink.num_aggs = 4u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_AVG, TENZZA_DTYPE_I64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[2] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_U32, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[3] = {TENZZA_AGG_OP_COUNT_DISTINCT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok);
        AssertPortableSource(res.source);
        assert(res.source.find("atomicAddNarrow64ToI192(") != std::string::npos);
        assert(res.source.find("atomicAddU64ToI192(") != std::string::npos);
        assert(res.source.find("ld.acquire.gpu.b64") != std::string::npos);
        assert(res.source.find("st.release.gpu.b64") != std::string::npos);
        assert(res.source.find("__hip_atomic_load") != std::string::npos);
        assert(res.source.find("__hip_atomic_store") != std::string::npos);
        assert(res.source.find("if (*reinterpret_cast<const volatile Word*>(&d_soa->ptrs[0u].u64_d[gslot]) == 0ULL)") != std::string::npos);
        assert(res.source.find("atomicAddU64(&d_soa->ptrs[1u].u64_d[gslot], 1ULL)") != std::string::npos);
        assert(res.source.find("warpDedupLeaderPair(") != std::string::npos);
        assert(res.source.find("__match_any_sync(") != std::string::npos);
        // P0-2: insertDistinctPair uses single-exit reconvergent loop (no early return inside probe loop).
        assert(res.source.find("bool done = false, inserted = false;") != std::string::npos);
        assert(res.source.find("for (Word st = 0ULL; st < max_p && !done; )") != std::string::npos);

        // SMEM_HASH fails closed with COUNT_DISTINCT.
        StageIR smem_cd = ir;
        smem_cd.sink.agg_mode = StageAggMode::SMEM_HASH;
        assert(!CanonicalizeAndEmit(emitter, smem_cd).ok);
    }

    // 4. ShortStrKey128: key plan, signature distinction, and emitted packShortStrKey128.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_SHORT_STR128, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_VARCHAR), MakeColInstr(1u, 1u, TENZZA_DTYPE_I64)};
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::GLOBAL_HASH;
        ir.sink.num_keys = 1u;
        ir.sink.key_regs[0] = 0u;
        ir.sink.key_dtypes[0] = TENZZA_DTYPE_VARCHAR;
        ir.sink.key_is_short_str128[0] = 1u;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        StageKeyPackPlan kp{}; std::string err;
        assert(ComputeStageKeyPackPlan(ir.sink, kp, err));
        assert(kp.key_words == 2u && kp.key_is_128 == 1u && kp.fields[0].is_short_str128 == 1u && kp.fields[0].val_bits == 128u);

        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok);
        AssertPortableSource(res.source);
        assert(res.source.find("StageShortStr128") != std::string::npos);
        assert(res.source.find("StageVarcharFlatDesc") != std::string::npos);
        assert(res.source.find("packShortStrKey128(") != std::string::npos);
        assert(res.source.find("probeGlobal128(") != std::string::npos);

        // P2-3: Fail closed on mutually exclusive short_str128 + dict_u32, and COUNT_DISTINCT over VARCHAR_SHORT_STR128.
        {
            StageIR bad_both = ir;
            bad_both.sink.key_is_dict_u32[0] = 1u;
            std::string verr;
            assert(!ValidateStageIR(bad_both, verr));
        }
        {
            StageIR bad_cd = ir;
            bad_cd.sink.num_aggs = 1u;
            bad_cd.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_DISTINCT, TENZZA_DTYPE_VARCHAR, TENZZA_DTYPE_I64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
            std::string verr;
            assert(!ValidateStageIR(bad_cd, verr));
        }
    }
}

void TestPerfGateCodegenInvariants() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    // 1. 1024ULL (4x256) tile loop across ALL agg modes when num_dfor == 0, plus cached_all_const
    // on compact FIXED_COMP_REF UNGROUPED_A0 and DELTA_FOR fallback to 256ULL.
    for (StageAggMode mode : {StageAggMode::UNGROUPED_A0, StageAggMode::DIRECT_ARRAY,
                              StageAggMode::SMEM_HASH, StageAggMode::GLOBAL_HASH}) {
        StageIR ir{};
        const bool is_ung = (mode == StageAggMode::UNGROUPED_A0);
        ir.kind = is_ung ? StageKind::AGG_UNGROUPED : StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg,
             static_cast<uint8_t>(kStageCompEncConst | kStageCompEncBp)},
            {TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 1u, 0u, kStageNoReg,
             static_cast<uint8_t>(kStageCompEncConst | kStageCompEncRle)},
        };
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I32), MakeColInstr(1u, 1u, TENZZA_DTYPE_I64)};
        ir.sink.kind = ir.kind;
        ir.sink.agg_mode = mode;
        if (!is_ung) {
            ir.sink.num_keys = 1u;
            ir.sink.key_regs[0] = 0u;
            ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        }
        ir.sink.num_aggs = 2u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto res1024 = CanonicalizeAndEmit(emitter, ir);
        assert(res1024.ok);
        AssertPortableSource(res1024.source);
        assert(res1024.source.find("block_row += 1024ULL") != std::string::npos);
        assert(res1024.source.find("computeBlockChunk(num_rows, 1024ULL") != std::string::npos);
        assert(res1024.source.find("(tile_iter & 15u)") != std::string::npos);
        assert(res1024.source.find("for (uint32_t u = 0u; u < 4u; ++u)") != std::string::npos);
        if (is_ung) {
            assert(res1024.source.find("cached_all_const") != std::string::npos);
        }

        // Adding DELTA_FOR forces safe fallback to 256ULL tile loop.
        ir.columns[0].comp_enc_mask = static_cast<uint8_t>(kStageCompEncBp | kStageCompEncDeltaFor);
        const auto res256 = CanonicalizeAndEmit(emitter, ir);
        assert(res256.ok);
        AssertPortableSource(res256.source);
        assert(res256.source.find("block_row += 256ULL") != std::string::npos);
        assert(res256.source.find("computeBlockChunk(num_rows, 256ULL") != std::string::npos);
        assert(res256.source.find("(tile_iter & 63u)") != std::string::npos);
    }

    // 2. Filtered 3-agg UNGROUPED_A0 activates LaneRefill cleanly.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_UNGROUPED;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg, kStageCompEncBp},
            {TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 1u, 0u, kStageNoReg, kStageCompEncBp},
            {TENZZA_DTYPE_F64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 2u, 0u, kStageNoReg, kStageCompEncUncomp},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_I32),
            {TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I32, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
            {TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
            MakeColInstr(3u, 1u, TENZZA_DTYPE_I32),
            MakeColInstr(4u, 2u, TENZZA_DTYPE_F64),
        };
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u});
        ir.sink.kind = StageKind::AGG_UNGROUPED;
        ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        ir.sink.num_aggs = 3u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I32, TENZZA_DTYPE_I128, 3u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[2] = {TENZZA_AGG_OP_AVG, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 4u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok);
        AssertPortableSource(res.source);
        assert(res.source.find("LaneRefillSmem") != std::string::npos);
        assert(res.source.find("flush_refill();") != std::string::npos);
        assert(res.source.find("laneRefillPush(") != std::string::npos);
    }

    // 3. BlockTopKSink CTA worst-threshold pre-filter + 1024ULL tile / DELTA_FOR 256ULL fallback.
    {
        StageIR ir{};
        ir.kind = StageKind::TOPN_BLOCK;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg, kStageCompEncBp}};
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.kind = StageKind::TOPN_BLOCK;
        ir.sink.limit_k = 10u;
        ir.sink.num_order_keys = 1u;
        ir.sink.order_keys[0] = {0u, 0u, 0u, 0u, TENZZA_DTYPE_I64};
        const auto res1024 = CanonicalizeAndEmit(emitter, ir);
        assert(res1024.ok);
        AssertPortableSource(res1024.source);
        assert(res1024.source.find("block_row += 1024ULL") != std::string::npos);
        assert(res1024.source.find("thr_full") != std::string::npos);
        assert(res1024.source.find("s_tile_any") != std::string::npos);
        assert(res1024.source.find("eval_row") != std::string::npos);

        ir.columns[0].comp_enc_mask = static_cast<uint8_t>(kStageCompEncBp | kStageCompEncDeltaFor);
        const auto res256 = CanonicalizeAndEmit(emitter, ir);
        assert(res256.ok);
        assert(res256.source.find("block_row += 256ULL") != std::string::npos);
    }
}

void AssertWavePortable(const std::string &src) {
    assert(src.find("cudaMalloc") == std::string::npos);
    assert(src.find("cudaFree") == std::string::npos);
    assert(src.find("cudaMemcpy") == std::string::npos);
    assert(src.find("cudaStream") == std::string::npos);
    assert(src.find("__ballot_sync(0xffffffff") == std::string::npos);
    assert(src.find("__shfl_sync") == std::string::npos);
    assert(src.find("__syncwarp") == std::string::npos);
    assert(src.find("struct alignas(16) DeviceMorselSlot") != std::string::npos);
    assert(src.find("struct alignas(8) ReadyMorselQueue") != std::string::npos);
    assert(src.find("ready_morsel_q->head") != std::string::npos);
    assert(src.find("ready_morsel_q->tail") != std::string::npos);
    assert(src.find("ready_morsel_q->wave_stop_flag") != std::string::npos);
    assert(src.find("const DeviceMorselSlot& _ms = d_morsels[_slot_idx];") != std::string::npos);
    assert(src.find("_ws_flat[_c].data = reinterpret_cast<const void*>(_ms.col_ptrs[_c]);") != std::string::npos);
    assert(src.find("d_morsels_completed") != std::string::npos);
    assert(src.find("d_rows_processed") != std::string::npos);
}

void TestEmitWaveKernel() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);

    // 1. EXPR_PROJECT computed expression `a * (1.0 - b)`: persistent wave vs single-shot.
    {
        StageIR ir{};
        ir.kind = StageKind::EXPR_PROJECT;
        ir.columns = {
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_F64),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_F64),
            {TENZZA_EOP_CONSTANT, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 0LL, 0x3FF0000000000000ULL, 0u, {}},
            {TENZZA_EOP_SUBTRACT, 3u, 2u, 1u, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
            {TENZZA_EOP_MULTIPLY, 4u, 0u, 3u, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
        };
        ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.sink.num_project_cols = 1u;
        ir.sink.project_regs[0] = 4u;
        ir.sink.project_dtypes[0] = TENZZA_DTYPE_F64;

        StageEmitResult wres{};
        assert(StageEmitter::EmitWaveKernel(ir, dialect, wres, true) && wres.ok);
        assert(wres.entry_name.rfind("tenzza_stage_wave_k_", 0u) == 0u);
        AssertWavePortable(wres.source);

        StageEmitResult sres{};
        assert(StageEmitter::EmitWaveKernel(ir, dialect, sres, false) && sres.ok);
        assert(sres.entry_name.rfind("tenzza_stage_k_", 0u) == 0u);
        assert(sres.source.find("ReadyMorselQueue") == std::string::npos);
        assert(sres.source.find("DeviceMorselSlot") == std::string::npos);
        AssertPortableSource(sres.source);
    }

    // 2. AGG_UNGROUPED (SUM(a * (1 - b))): block_finalize stays outside persistent while(true) loop!
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_UNGROUPED;
        ir.columns = {
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_F64),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_F64),
            {TENZZA_EOP_CONSTANT, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 0LL, 0x3FF0000000000000ULL, 0u, {}},
            {TENZZA_EOP_SUBTRACT, 3u, 2u, 1u, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
            {TENZZA_EOP_MULTIPLY, 4u, 0u, 3u, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
        };
        ir.sink.kind = StageKind::AGG_UNGROUPED;
        ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        ir.sink.num_aggs = 2u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 4u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        StageEmitResult wres{};
        assert(StageEmitter::EmitWaveKernel(ir, dialect, wres, true) && wres.ok);
        AssertWavePortable(wres.source);
        const std::size_t done_pos = wres.source.find("d_morsels_completed");
        const std::size_t part_pos = wres.source.find("d_partials[");
        assert(done_pos != std::string::npos && part_pos != std::string::npos && part_pos > done_pos);
    }

    // 3. AGG_GROUPED with VARCHAR_DICT_REF key + DECIMAL128 (I128) agg + ProbeBrick join.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_U32, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_U32),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_I64),
            MakeColInstr(2u, 2u, TENZZA_DTYPE_I128),
        };
        StageProbeStep pr{};
        pr.kind = StageProbeKind::SEMI;
        pr.build_table_id = 1u;
        pr.num_keys = 1u;
        pr.key_regs[0] = 1u;
        pr.key_dtypes[0] = TENZZA_DTYPE_I64;
        ir.probes.push_back(pr);
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::GLOBAL_HASH;
        ir.sink.num_keys = 1u;
        ir.sink.key_regs[0] = 0u;
        ir.sink.key_dtypes[0] = TENZZA_DTYPE_U32;
        ir.sink.key_is_dict_u32[0] = 1u;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        StageIR canon{}; StageLiteralBindings lits{}; StageSignature sig{}; std::string err;
        assert(CanonicalizeStageIR(ir, canon, lits, sig, err));
        const auto wres = emitter.EmitWaveKernel(canon, sig, true);
        assert(wres.ok && wres.entry_name == ("tenzza_stage_wave_k_" + sig.FormatHex()));
        AssertWavePortable(wres.source);
        assert(wres.source.find("probeGlobal") != std::string::npos);
        assert(wres.source.find("d_probes") != std::string::npos);
    }

    // 4. FILTER_BITMASK + TOPN_BLOCK in persistent wave mode.
    {
        StageIR fir{};
        fir.kind = StageKind::FILTER_BITMASK;
        fir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        fir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_I64),
            {TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 10LL, 0ULL, 0u, {}},
            {TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL, 0u, 0u,
             kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}},
        };
        fir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u});
        fir.sink.kind = StageKind::FILTER_BITMASK;
        StageEmitResult fres{};
        assert(StageEmitter::EmitWaveKernel(fir, dialect, fres, true) && fres.ok);
        AssertWavePortable(fres.source);

        StageIR tir{};
        tir.kind = StageKind::TOPN_BLOCK;
        tir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        tir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
        tir.sink.kind = StageKind::TOPN_BLOCK;
        tir.sink.limit_k = 16u;
        tir.sink.num_order_keys = 1u;
        tir.sink.order_keys[0] = {0u, 0u, 0u, 0u, TENZZA_DTYPE_I64};
        StageEmitResult tres{};
        assert(StageEmitter::EmitWaveKernel(tir, dialect, tres, true) && tres.ok);
        AssertWavePortable(tres.source);
        assert(tres.source.find("thr_full") != std::string::npos);
    }

    // 5. Non-CUDA_HIP dialect fails closed on emit_persistent_wave_loop = true.
    {
        StubMetalDialect fake_metal;
        StageIR ir{};
        ir.kind = StageKind::EXPR_PROJECT;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeColInstr(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.sink.num_project_cols = 1u;
        ir.sink.project_regs[0] = 0u;
        ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        StageEmitResult mres{};
        assert(!StageEmitter::EmitWaveKernel(ir, fake_metal, mres, true) && !mres.ok);
    }
}

} // namespace

int main() {
    TestComputeStageKeyPackPlan();
    TestUngroupedReduceSink();
    TestGroupedAggSinks();
    TestBlockTopKSink();
    TestRadixScatterSink();
    TestNonCudaHipDialectFailsClosed();
    TestCustomSinkOverrideStillWorks();
    TestNarrow64ToI192Arithmetic();
    TestOp2SkewResistantParity();
    TestPostAggFinalizeAndMultiSink();
    TestPerfGateCodegenInvariants();
    TestEmitWaveKernel();
    std::puts("stage_sink_test: ALL PASSED");
    return 0;
}
