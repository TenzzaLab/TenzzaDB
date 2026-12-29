// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 unit tests for Slice J3a StageIR Sink Bricks:
//   - ComputeStageKeyPackPlan (1..8 keys, 64b/128b/192b, DictCodeU32, float, 1-key I128)
//   - UngroupedReduceSink, SmemHashAggSink, GlobalHashAggSink, DirectArrayAggSink
//   - BlockTopKSink, RadixScatterSink, auto-registration, portability, and fail-closed guards.

#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/fused_agg_jit.hpp"
#include "expr/jit_codegen/stage_bricks_agg_sink.hpp"
#include "expr/jit_codegen/stage_bricks_topk_scatter_sink.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tenzza::jit;

// Verify exact bit-for-bit ABI parity with fused_agg_jit.hpp / fused_agg_finalize.hip.
static_assert(sizeof(StageA0Partial) == sizeof(FusedA0Partial));
static_assert(offsetof(StageA0Partial, u0) == offsetof(FusedA0Partial, u0));
static_assert(offsetof(StageA0Partial, u1) == offsetof(FusedA0Partial, u1));
static_assert(offsetof(StageA0Partial, u2) == offsetof(FusedA0Partial, u2));
static_assert(offsetof(StageA0Partial, u3) == offsetof(FusedA0Partial, u3));
static_assert(sizeof(StageAggSoaSlotPtrs) == sizeof(FusedAggSoaSlotPtrs));
static_assert(offsetof(StageAggSoaSlotPtrs, u64_a) == offsetof(FusedAggSoaSlotPtrs, u64_a));
static_assert(offsetof(StageAggSoaSlotPtrs, u64_b) == offsetof(FusedAggSoaSlotPtrs, u64_b));
static_assert(offsetof(StageAggSoaSlotPtrs, u64_c) == offsetof(FusedAggSoaSlotPtrs, u64_c));
static_assert(offsetof(StageAggSoaSlotPtrs, u64_d) == offsetof(FusedAggSoaSlotPtrs, u64_d));
static_assert(offsetof(StageAggSoaSlotPtrs, f64_a) == offsetof(FusedAggSoaSlotPtrs, f64_a));
static_assert(sizeof(StageAggSoaDev) == sizeof(FusedAggSoaDev));

void AssertPortableSource(const std::string &src) {
    assert(src.find("cudaMalloc") == std::string::npos);
    assert(src.find("cudaFree") == std::string::npos);
    assert(src.find("cudaMemcpy") == std::string::npos);
    assert(src.find("cudaStream") == std::string::npos);
    assert(src.find("cuda_runtime") == std::string::npos);
    assert(src.find("__ballot_sync(0xffffffff") == std::string::npos);
    assert(src.find("__ballot_sync(0xFFFFFFFF") == std::string::npos);
    assert(src.find("__shfl") == std::string::npos);
    assert(src.find("__syncwarp") == std::string::npos);
    assert(src.find("__any_sync") == std::string::npos);
    assert(src.find("__all_sync") == std::string::npos);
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
    }
    // 2. Single 1-key I128 -> key_words=2, key_is_128=1, extra_slots=0.
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 1u;
        s.key_dtypes[0] = TENZZA_DTYPE_I128;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 2u && plan.key_is_128 == 1u && plan.single_direct == 0u);
        assert(plan.extra_slots == 0u && plan.fields[0].val_bits == 128u);
        AssertNoBitOverlap(plan);
    }
    // 3. Multi-key 64b packed (I32 + I16 + I8 + BOOL = 57 + 4 = 61 <= 64).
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
        for (uint32_t k = 0u; k < 4u; ++k) assert(plan.fields[k].has_null_bit == 1u);
        AssertNoBitOverlap(plan);
    }
    // 4. Multi-key 128b packed (3x I32 = 96b, 2x I64 = 128b, 8x I16 = 128b, Dict + F64 + F32 = 128b).
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 3u;
        s.key_dtypes[0] = TENZZA_DTYPE_U32; s.key_is_dict_u32[0] = 1u;
        s.key_dtypes[1] = TENZZA_DTYPE_F64;
        s.key_dtypes[2] = TENZZA_DTYPE_F32;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 2u && plan.key_is_128 == 1u && plan.extra_slots == 0u);
        assert(plan.fields[0].is_dict_code == 1u);
        AssertNoBitOverlap(plan);
    }
    {
        StageSinkSpec s{};
        s.kind = StageKind::AGG_GROUPED;
        s.num_keys = 8u;
        for (uint32_t k = 0u; k < 8u; ++k) s.key_dtypes[k] = TENZZA_DTYPE_I16;
        assert(ComputeStageKeyPackPlan(s, plan, err));
        assert(plan.key_words == 2u && plan.key_is_128 == 1u && plan.total_bits == 128u);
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
        assert(plan.total_bits == 166u);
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
    assert(res.source.find("if (sp[0].u2 != sign_ext) atomicOr(&d_flags[0], 1u);") != std::string::npos);
    assert(res.source.find("af1_bits") != std::string::npos);
    assert(res.source.find("af4_bits") != std::string::npos);
    assert(res.source.find("s_in0_mask") != std::string::npos);
    assert(res.source.find("refreshCompCache") != std::string::npos);

    // Fail-closed checks: unsupported agg_op, bad val_transform, SUM_I128 on F64.
    {
        StageIR bad = ir;
        bad.sink.num_aggs = 1u;
        bad.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_DISTINCT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);

        bad.sink.aggs[0] = {TENZZA_AGG_OP_COUNT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_VARCHAR_CHAR_LEN, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);

        bad.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_F64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!CanonicalizeAndEmit(emitter, bad).ok);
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
    }

    // 2. SmemHashAggSink: 6-key 192b + 8 I128 aggs stays <= 36 KiB SMEM.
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
            ir.sink.aggs[a] = {(a % 2u == 0u) ? TENZZA_AGG_OP_SUM_I128 : TENZZA_AGG_OP_MAX,
                               TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 6u, 1u, 0u, 0u, 0u,
                               TENZZA_AGG_VAL_IDENTITY, {}};
        }
        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok && res.approx_smem_bytes <= 36864u);
        AssertPortableSource(res.source);
        assert(res.source.find("lookupSmem192(") != std::string::npos);
        assert(res.source.find("probeGlobal192(") != std::string::npos);
        assert(res.source.find("atomicMinMaxI128(") != std::string::npos);

        // Fail-closed when num_aggs > 8.
        ir.sink.num_aggs = 9u;
        ir.sink.aggs[8] = ir.sink.aggs[0];
        assert(!CanonicalizeAndEmit(emitter, ir).ok);
    }

    // 3. GlobalHashAggSink: 1-key I128 + I128 SUM/MIN/MAX + F64 SUM/MIN/MAX, no SMEM HT.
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
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[2] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[3] = {TENZZA_AGG_OP_MAX, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok);
        AssertPortableSource(res.source);
        assert(res.source.find("probeGlobal128(") != std::string::npos);
        assert(res.source.find("lookupSmem") == std::string::npos);
        assert(res.source.find("atomicMinMaxI128(") != std::string::npos);
    }

    // 4. DirectArrayAggSink: positive + fail-closed checks.
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeColInstr(0u, 0u, TENZZA_DTYPE_I32),
            MakeColInstr(1u, 1u, TENZZA_DTYPE_I64),
        };
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::DIRECT_ARRAY;
        ir.sink.num_keys = 1u;
        ir.sink.key_regs[0] = 0u;
        ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 2u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

        const auto res = CanonicalizeAndEmit(emitter, ir);
        assert(res.ok);
        AssertPortableSource(res.source);
        assert(res.source.find("Int direct_min_key") != std::string::npos);
        assert(res.source.find("Word direct_range") != std::string::npos);
        assert(res.source.find("if (direct_range >= ht_cap)") != std::string::npos);
        assert(res.source.find("const Word _enc_k = encodeOrder64(") != std::string::npos);
        assert(res.source.find("d_ht_k0[slot] = _enc_k;") != std::string::npos);

        // Fail-closed: multi-key direct array or float key.
        StageIR bad_multi = ir;
        bad_multi.sink.num_keys = 2u;
        bad_multi.sink.key_regs[1] = 1u;
        bad_multi.sink.key_dtypes[1] = TENZZA_DTYPE_I64;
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

    // Small K_eff = 17 (cap_m = 32, batch_b = 256)
    {
        const auto res = CanonicalizeAndEmit(emitter, build_topk(10u, 7u));
        assert(res.ok && res.approx_smem_bytes < 24576u);
        AssertPortableSource(res.source);
        assert(res.source.find("StageTopKBlockCand* __restrict__ d_block_cands") != std::string::npos);
        assert(res.source.find("topkBitonicSortAsc(v_tile, 256u, tid)") != std::string::npos);
        assert(res.source.find("topkBitonicMerge(v_best, 0u, 32u, true, tid)") != std::string::npos);
        assert(res.source.find("doubleOrderKey(") != std::string::npos);
        assert(res.source.find("floatOrderKey(") != std::string::npos);
    }

    // Max K_eff = 512 (cap_m = 512, batch_b = 128 -> 3-pass merge, fits <= 32 KiB SMEM!)
    {
        const auto res = CanonicalizeAndEmit(emitter, build_topk(500u, 12u));
        assert(res.ok && res.approx_smem_bytes < 32768u);
        AssertPortableSource(res.source);
        assert(res.source.find("topkBitonicSortAsc(v_tile, 128u, tid)") != std::string::npos);
        assert(res.source.find("topkBitonicMerge(v_best, 384u, 128u, false, tid)") != std::string::npos);
        assert(res.source.find("topkBitonicMerge(v_best, 256u, 256u, false, tid)") != std::string::npos);
        assert(res.source.find("topkBitonicMerge(v_best, 0u, 512u, true, tid)") != std::string::npos);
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

    // Fail-closed: num_radix_bits > 10 rejected cleanly.
    ir.sink.num_radix_bits = 11u;
    assert(!CanonicalizeAndEmit(emitter, ir).ok);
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

} // namespace

int main() {
    TestComputeStageKeyPackPlan();
    TestUngroupedReduceSink();
    TestGroupedAggSinks();
    TestBlockTopKSink();
    TestRadixScatterSink();
    TestCustomSinkOverrideStillWorks();
    std::puts("stage_sink_test: ALL PASSED");
    return 0;
}
