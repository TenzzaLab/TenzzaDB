// SPDX-License-Identifier: Apache-2.0
// Pure host C++23 static codegen test suite for MetalDialect (J12 / Slice P1-6).
// Verifies clean Apple Metal Shading Language (MSL) emission across all 8 StageKinds,
// ProbeBrick, DictBitmapPredBrick, FlatShortStrPredBrick, FIXED_COMP_REF, IN_LIST bitset,
// and SIP_BLOOM, with strict absence of CUDA/HIP-only tokens.

#include "expr/jit_codegen/metal_dialect.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace tenzza::jit;

StageExprInstr MakeCol(uint8_t dst, uint16_t cid, int32_t dt) {
    StageExprInstr ins{};
    ins.opcode = TENZZA_EOP_COLUMN;
    ins.dst_reg = dst;
    ins.result_dtype = static_cast<uint8_t>(dt);
    ins.load_id = cid;
    return ins;
}

StageExprInstr MakeConst(uint8_t dst, int32_t dt, int64_t imm = 0LL) {
    StageExprInstr ins{};
    ins.opcode = TENZZA_EOP_CONSTANT;
    ins.dst_reg = dst;
    ins.result_dtype = static_cast<uint8_t>(dt);
    ins.imm_i64 = imm;
    return ins;
}

StageExprInstr MakeBin(uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, int32_t dt) {
    StageExprInstr ins{};
    ins.opcode = op;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.result_dtype = static_cast<uint8_t>(dt);
    return ins;
}

void AssertPureMsl(const std::string &src, const std::string &tag) {
    static constexpr const char *kRequired[] = {
        "#include <metal_stdlib>",
        "using namespace metal;",
        "kernel void ",
        "[[buffer(",
        "[[thread_position_in_threadgroup]]",
        "[[threadgroup_position_in_grid]]",
        "[[threadgroups_per_grid]]",
        "[[threads_per_threadgroup]]",
        "threadgroup_barrier(mem_flags::mem_threadgroup)",
        "simd_",
        "atomic_fetch_add_explicit",
        "memory_order_relaxed",
        "device ",
        "constant ",
        "threadgroup ",
    };
    for (const char *req : kRequired) {
        if (src.find(req) == std::string::npos) {
            std::cerr << "[FAIL] " << tag << " missing required MSL token: " << req << "\n";
            assert(false);
        }
    }
    static constexpr const char *kForbidden[] = {
        "__global__",
        "__shared__",
        "__syncthreads",
        "__ballot_sync",
        "__shfl_down_sync",
        "__match_any_sync",
        "blockIdx",
        "threadIdx",
        "blockDim",
        "gridDim",
        "asm volatile",
        "__hip_atomic",
        "__device__",
        "__forceinline__",
        "__noinline__",
        "__restrict__",
        "__launch_bounds__",
        "warpSize",
        "__popcll",
    };
    for (const char *bad : kForbidden) {
        if (src.find(bad) != std::string::npos) {
            std::cerr << "[FAIL] " << tag << " leaked forbidden CUDA/HIP token: " << bad << "\n";
            assert(false);
        }
    }
}

StageEmitResult EmitChecked(const StageEmitter &emitter, const StageIR &raw, const std::string &tag) {
    StageIR canon{};
    StageLiteralBindings bind{};
    StageSignature sig{};
    std::string err;
    if (!CanonicalizeStageIR(raw, canon, bind, sig, err)) {
        std::cerr << "[FAIL] " << tag << " canonicalize: " << err << "\n";
        assert(false);
    }
    const StageEmitResult res = emitter.Emit(canon, sig);
    if (!res.ok) {
        std::cerr << "[FAIL] " << tag << " emit: " << res.error << "\n";
        assert(false);
    }
    AssertPureMsl(res.source, tag);
    return res;
}

void TestDialectPrimitives() {
    MetalDialect m;
    assert(m.Kind() == DialectKind::METAL);
    assert(m.ScalarTypeName(TENZZA_DTYPE_I32) == "int32_t");
    assert(m.ScalarTypeName(TENZZA_DTYPE_I64) == "Int");
    assert(m.ScalarTypeName(TENZZA_DTYPE_F64) == "double");
    assert(m.WideTypeName() == "Wide");
    assert(m.GlobalPtr("Word", false) == "device Word*");
    assert(m.GlobalPtr("Word", true) == "const device Word*");
    assert(m.ConstPtr("Word") == "constant Word*");
    assert(m.SharedDecl("uint32_t", "s_buf", "[256]") == "threadgroup uint32_t s_buf[256];");
    assert(m.BlockBarrier() == "threadgroup_barrier(mem_flags::mem_threadgroup);");
    std::string wb;
    m.EmitWaveBallot64("pred", "w64", "s_wmask", "tid", "    ", wb);
    assert(wb.find("simd_ballot") != std::string::npos);
    assert(wb.find("threadgroup_barrier(mem_flags::mem_threadgroup)") != std::string::npos);
    assert(wb.find("__ballot_sync") == std::string::npos && wb.find("__syncthreads") == std::string::npos);
}

void TestAllStageKindsEmitPureMsl() {
    MetalDialect metal;
    StageEmitter emitter(metal);

    // 1. FILTER_BITMASK (FIXED_COMP_REF + range + IN_LIST bitset + SIP_BLOOM)
    {
        StageIR ir{};
        ir.kind = StageKind::FILTER_BITMASK;
        ir.sink.kind = StageKind::FILTER_BITMASK;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32), MakeConst(1u, TENZZA_DTYPE_I32, 10LL),
                     MakeBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, 2u, 0u, 1u, TENZZA_DTYPE_BOOL)};
        ir.sip_bloom = {1u, 1u, 1u};
        StageInListSpec il{};
        il.load_id = 0u; il.dtype = TENZZA_DTYPE_I32; il.use_bitset = 1u; il.num_values = 3u;
        il.raw_values = {1ULL, 2ULL, 5ULL};
        ir.in_lists.push_back(il);
        ir.filters = {
            {static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u},
            {static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u},
            {static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u},
        };
        const auto res = EmitChecked(emitter, ir, "FILTER_BITMASK");
        assert(res.source.find("simd_ballot(") != std::string::npos);
        assert(res.source.find("popcount(") != std::string::npos);
    }

    // 2. EXPR_PROJECT (checked arith + FastDiv + dual_scalar_sum)
    {
        StageIR ir{};
        ir.kind = StageKind::EXPR_PROJECT;
        ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64), MakeConst(1u, TENZZA_DTYPE_I64, 7LL),
                     MakeBin(TENZZA_EOP_INT_DIV, 2u, 0u, 1u, TENZZA_DTYPE_I64)};
        ir.sink.num_project_cols = 1u;
        ir.sink.dual_scalar_sum = 1u;
        ir.sink.project_regs[0] = 2u;
        ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        const auto res = EmitChecked(emitter, ir, "EXPR_PROJECT");
        assert(res.source.find("FastDivU64") != std::string::npos);
        assert(res.source.find("atomicAddF64(") != std::string::npos);
    }

    // 3. AGG_UNGROUPED (UNGROUPED_A0)
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_UNGROUPED;
        ir.sink.kind = StageKind::AGG_UNGROUPED;
        ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        ir.columns = {{TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_F64)};
        ir.sink.num_aggs = 2u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto res = EmitChecked(emitter, ir, "AGG_UNGROUPED");
        assert(res.source.find("simd_shuffle_down") != std::string::npos);
    }

    // 4. AGG_GROUPED (DIRECT_ARRAY, SMEM_HASH, GLOBAL_HASH)
    for (StageAggMode mode : {StageAggMode::DIRECT_ARRAY, StageAggMode::SMEM_HASH, StageAggMode::GLOBAL_HASH}) {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = mode;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32), MakeCol(1u, 1u, TENZZA_DTYPE_I64)};
        ir.sink.num_keys = 1u; ir.sink.key_regs[0] = 0u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 2u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto res = EmitChecked(emitter, ir, "AGG_GROUPED_" + std::to_string(static_cast<int>(mode)));
        assert(res.source.find("atomic_compare_exchange_weak_explicit") != std::string::npos);
    }

    // 5. TOPN_BLOCK
    {
        StageIR ir{};
        ir.kind = StageKind::TOPN_BLOCK;
        ir.sink.kind = StageKind::TOPN_BLOCK;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.limit_k = 10u; ir.sink.num_order_keys = 1u;
        ir.sink.order_keys[0] = {0u, 1u, 0u, 0u, TENZZA_DTYPE_I64};
        const auto res = EmitChecked(emitter, ir, "TOPN_BLOCK");
        assert(res.source.find("limit_k") != std::string::npos && res.source.find("offset_m") != std::string::npos);
    }

    // 6. RADIX_SCATTER
    {
        StageIR ir{};
        ir.kind = StageKind::RADIX_SCATTER;
        ir.sink.kind = StageKind::RADIX_SCATTER;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.num_hash_keys = 1u; ir.sink.hash_key_regs[0] = 0u; ir.sink.num_radix_bits = 6u;
        const auto res = EmitChecked(emitter, ir, "RADIX_SCATTER");
        assert(res.source.find("threadgroup atomic_uint s_buck[64]") != std::string::npos);
    }

    // 7. POST_AGG_FINALIZE (HAVING scatter + HAVING+TopK)
    for (uint8_t topk_mode : {uint8_t{0u}, uint8_t{1u}}) {
        StageIR ir{};
        ir.kind = StageKind::POST_AGG_FINALIZE;
        ir.sink.kind = StageKind::POST_AGG_FINALIZE;
        ir.sink.post_agg_topk = topk_mode;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64), MakeConst(1u, TENZZA_DTYPE_I64, 5LL),
                     MakeBin(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL)};
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u});
        if (topk_mode == 0u) {
            ir.sink.num_project_cols = 1u; ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        } else {
            ir.sink.limit_k = 16u; ir.sink.num_order_keys = 1u; ir.sink.order_keys[0] = {0u, 1u, 0u, 0u, TENZZA_DTYPE_I64};
        }
        (void)EmitChecked(emitter, ir, "POST_AGG_FINALIZE_" + std::to_string(topk_mode));
    }

    // 8. MULTI_SINK (ROLLUP 2 sub-sinks)
    {
        StageIR ir{};
        ir.kind = StageKind::MULTI_SINK;
        ir.sink.kind = StageKind::MULTI_SINK;
        ir.columns = {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32)};
        ir.sink.num_keys = 1u; ir.sink.key_regs[0] = 0u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.num_sub_sinks = 2u;
        ir.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 0x1u, {0u, 0u}};
        ir.sink.sub_sinks[1] = {StageAggMode::UNGROUPED_A0, 0x0u, {0u, 0u}};
        (void)EmitChecked(emitter, ir, "MULTI_SINK");
    }

    // 9. ProbeBrick (UNIQUE_INNER + INDEXED_GATHER + inline DictBitmapPredBrick & FlatShortStrPredBrick)
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::SMEM_HASH;
        ir.columns = {
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I32, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 0u, 1u, 0u, 0u, 0u},
            {TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 2u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_VARCHAR, StageSourceKind::FLAT, 1u, 0u, 3u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64), MakeCol(2u, 1u, TENZZA_DTYPE_I32)};
        StageProbeStep ps{};
        ps.kind = StageProbeKind::UNIQUE_INNER; ps.build_table_id = 1u; ps.num_keys = 1u;
        ps.key_regs[0] = 0u; ps.key_dtypes[0] = TENZZA_DTYPE_I64; ps.out_build_rid_reg = 1u; ps.is_build_key_unique = 1u;
        ir.probes.push_back(ps);
        ir.inline_str_preds = {
            {StageInlineStrPredKind::DICT_BITMAP, 0u, 0u, 0u, 2u, 0u},
            {StageInlineStrPredKind::FLAT_SHORT_STR, 2u, 0u, 5u, 3u, 0u},
        };
        ir.filters = {
            {static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u},
            {static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 1u, 0u, 0u},
        };
        ir.sink.num_keys = 1u; ir.sink.key_regs[0] = 2u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto res = EmitChecked(emitter, ir, "PROBE_AND_INLINE_STR_PREDS");
        assert(res.source.find("StageHashSlot16") != std::string::npos);
        assert(res.source.find("stageProbeLookupUnique") != std::string::npos);
        assert(res.source.find("stageEvalDictBitmapPred") != std::string::npos);
        assert(res.source.find("stageEvalFlatShortStrPred") != std::string::npos);
    }
}

} // namespace

int main() {
    TestDialectPrimitives();
    TestAllStageKindsEmitPureMsl();
    std::cout << "[PASS] metal_dialect_codegen_test (all 8 StageKinds + ProbeBrick + inline string preds)\n";
    return 0;
}
