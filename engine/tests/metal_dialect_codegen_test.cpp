// SPDX-License-Identifier: Apache-2.0
// Pure host C++23 static codegen test suite for MetalDialect (J12 / Slice P1-6).
// Verifies strict Apple Metal Shading Language (MSL 3.x) validity across supported stages
// (FILTER_BITMASK, EXPR_PROJECT, AGG_UNGROUPED, AGG_GROUPED DIRECT_ARRAY & GLOBAL_HASH,
// ProbeBrick, DictBitmapPredBrick, FlatShortStrPredBrick, IN_LIST, SIP_BLOOM, F32 math)
// AND fail-closed rejection on Phase-4 types/sinks (F64, I128, FIXED_COMP_REF, SMEM_HASH,
// TOPN_BLOCK, RADIX_SCATTER, POST_AGG_FINALIZE, MULTI_SINK, dual_scalar_sum).

#include "expr/jit_codegen/metal_dialect.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <regex>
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

StageExprInstr MakeUnary(uint8_t op, uint8_t dst, uint8_t s0, int32_t dt) {
    StageExprInstr ins{};
    ins.opcode = op;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.result_dtype = static_cast<uint8_t>(dt);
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

std::string StripBlockComments(const std::string &src) {
    std::string out;
    out.reserve(src.size());
    for (std::size_t i = 0u; i < src.size();) {
        if (i + 1u < src.size() && src[i] == '/' && src[i + 1u] == '*') {
            const std::size_t end = src.find("*/", i + 2u);
            i = (end == std::string::npos) ? src.size() : end + 2u;
            continue;
        }
        out.push_back(src[i++]);
    }
    return out;
}

void AssertPureMsl(const std::string &src, const std::string &tag) {
    static constexpr const char *kRequired[] = {
        "#include <metal_stdlib>",
        "using namespace metal;",
        "} // namespace stage",
        "using namespace stage;",
        "kernel void ",
        "[[buffer(",
        "[[thread_position_in_threadgroup]]",
        "[[threadgroup_position_in_grid]]",
        "[[threadgroups_per_grid]]",
        "[[threads_per_threadgroup]]",
        "threadgroup_barrier(mem_flags::mem_threadgroup)",
        "static_cast<simd_vote::vote_t>(simd_ballot(",
        "as_type<uint2>(",
        "atomic_fetch_add_explicit",
        "memory_order_relaxed",
        "const device Word* d_in_filter",
        "const device uint32_t* d_abort_flag",
        "const device Byte* d_string_preds",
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

    // kernel void MUST be at global scope (strictly AFTER closing namespace stage).
    const std::size_t ns_close = src.find("} // namespace stage");
    const std::size_t kern_pos = src.find("kernel void ");
    if (ns_close == std::string::npos || kern_pos == std::string::npos || kern_pos < ns_close) {
        std::cerr << "[FAIL] " << tag << " kernel void emitted inside namespace stage!\n";
        assert(false);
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
        "atomic_ulong",
    };
    for (const char *bad : kForbidden) {
        if (src.find(bad) != std::string::npos) {
            std::cerr << "[FAIL] " << tag << " leaked forbidden token: " << bad << "\n";
            assert(false);
        }
    }

    const std::string code = StripBlockComments(src);
    static const std::pair<const char *, std::regex> kForbiddenRegex[] = {
        {"double type", std::regex(R"(\bdouble\b)")},
        {"ULL/LL integer suffix", std::regex(R"([0-9a-fA-F](ULL|LL)\b)")},
        {"unqualified static_cast pointer",
         std::regex(R"(static_cast<\s*(?:const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\*>)")},
        {"unqualified reinterpret_cast const volatile",
         std::regex(R"(reinterpret_cast<\s*const\s+volatile\b)")},
        {"CUDA/C float *f math function",
         std::regex(R"(\b(?:fmodf|fabsf|floorf|ceilf|truncf|sqrtf|powf|logf|log10f|expf)\s*\()")},
    };
    for (const auto &[label, re] : kForbiddenRegex) {
        std::smatch m;
        if (std::regex_search(code, m, re)) {
            std::cerr << "[FAIL] " << tag << " matched forbidden MSL pattern (" << label
                      << "): '" << m.str() << "'\n";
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

void AssertRejected(const StageEmitter &emitter, const StageIR &raw, const std::string &tag) {
    StageIR canon{};
    StageLiteralBindings bind{};
    StageSignature sig{};
    std::string err;
    if (!CanonicalizeStageIR(raw, canon, bind, sig, err)) {
        std::cerr << "[FAIL] " << tag << " canonicalize unexpectedly failed: " << err << "\n";
        assert(false);
    }
    const StageEmitResult res = emitter.Emit(canon, sig);
    if (res.ok || res.error.empty()) {
        std::cerr << "[FAIL] " << tag << " expected fail-closed Metal rejection, but ok=" << res.ok << "\n";
        assert(false);
    }
}

void TestDialectPrimitives() {
    MetalDialect m;
    assert(m.Kind() == DialectKind::METAL);
    assert(m.ScalarTypeName(TENZZA_DTYPE_I32) == "int32_t");
    assert(m.ScalarTypeName(TENZZA_DTYPE_I64) == "Int");
    assert(m.ScalarTypeName(TENZZA_DTYPE_F32) == "float");
    assert(m.ScalarTypeName(TENZZA_DTYPE_F64).empty());
    assert(m.ScalarTypeName(TENZZA_DTYPE_I128).empty());
    assert(m.WideTypeName().empty());
    assert(m.GlobalPtr("Word", false) == "device Word*");
    assert(m.GlobalPtr("Word", true) == "const device Word*");
    assert(m.ConstPtr("Word") == "constant Word*");
    assert(m.SharedDecl("uint32_t", "s_buf", "[256]") == "threadgroup uint32_t s_buf[256];");
    assert(m.BlockBarrier() == "threadgroup_barrier(mem_flags::mem_threadgroup);");
    std::string wb;
    m.EmitWaveBallot64("pred", "w64", "s_wmask", "tid", "    ", wb);
    assert(wb.find("static_cast<simd_vote::vote_t>(simd_ballot(") != std::string::npos);
    assert(wb.find("threadgroup_barrier(mem_flags::mem_threadgroup)") != std::string::npos);
}

void TestSupportedMetalStages() {
    MetalDialect metal;
    StageEmitter emitter(metal);

    // 1. FILTER_BITMASK (FLAT + has_input_filter_bitmask=1 + IN_LIST bitset + SIP_BLOOM + F32 math)
    {
        StageIR ir{};
        ir.kind = StageKind::FILTER_BITMASK;
        ir.has_input_filter_bitmask = 1u;
        ir.sink.kind = StageKind::FILTER_BITMASK;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F32, StageSourceKind::FLAT, 0u, 0u, 2u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeCol(0u, 0u, TENZZA_DTYPE_I32),
            MakeConst(1u, TENZZA_DTYPE_I32, 10LL),
            MakeBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, 2u, 0u, 1u, TENZZA_DTYPE_BOOL),
            MakeCol(3u, 2u, TENZZA_DTYPE_F32),
            MakeUnary(TENZZA_EOP_ABS, 4u, 3u, TENZZA_DTYPE_F32),
            MakeUnary(TENZZA_EOP_SQRT, 5u, 4u, TENZZA_DTYPE_F32),
            MakeConst(6u, TENZZA_DTYPE_F32, 0LL),
            MakeBin(TENZZA_EOP_GREATER_THAN, 7u, 5u, 6u, TENZZA_DTYPE_BOOL),
        };
        ir.sip_bloom = {1u, 1u, 1u};
        StageInListSpec il{};
        il.load_id = 0u; il.dtype = TENZZA_DTYPE_I32; il.use_bitset = 1u; il.num_values = 3u;
        il.raw_values = {1ULL, 2ULL, 5ULL};
        ir.in_lists.push_back(il);
        ir.filters = {
            {static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u},
            {static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u},
            {static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u},
            {static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 7u, kStageNoSlot, 0u, 0u},
        };
        const auto res = EmitChecked(emitter, ir, "FILTER_BITMASK");
        assert(res.source.find("fabs(") != std::string::npos);
        assert(res.source.find("sqrt(") != std::string::npos);
        assert(res.source.find("popcount(") != std::string::npos);
        assert(res.source.find("volatileLoadU32(") != std::string::npos);
    }

    // 2. EXPR_PROJECT (FLAT + input filter + FastDiv + F32 div/mod/floor)
    {
        StageIR ir{};
        ir.kind = StageKind::EXPR_PROJECT;
        ir.has_input_filter_bitmask = 1u;
        ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.columns = {
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_F32, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {
            MakeCol(0u, 0u, TENZZA_DTYPE_I64),
            MakeConst(1u, TENZZA_DTYPE_I64, 7LL),
            MakeBin(TENZZA_EOP_INT_DIV, 2u, 0u, 1u, TENZZA_DTYPE_I64),
            MakeCol(3u, 1u, TENZZA_DTYPE_F32),
            MakeConst(4u, TENZZA_DTYPE_F32, 0x40000000LL),
            MakeBin(TENZZA_EOP_DIVIDE, 5u, 3u, 4u, TENZZA_DTYPE_F32),
            MakeBin(TENZZA_EOP_MOD, 6u, 5u, 4u, TENZZA_DTYPE_F32),
            MakeUnary(TENZZA_EOP_FLOOR, 7u, 6u, TENZZA_DTYPE_F32),
        };
        ir.sink.num_project_cols = 2u;
        ir.sink.project_regs[0] = 2u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        ir.sink.project_regs[1] = 7u; ir.sink.project_dtypes[1] = TENZZA_DTYPE_F32;
        const auto res = EmitChecked(emitter, ir, "EXPR_PROJECT");
        assert(res.source.find("FastDivU64") != std::string::npos);
        assert(res.source.find("fmod(") != std::string::npos);
        assert(res.source.find("floor(") != std::string::npos);
        assert(res.source.find("static_cast<device Int*>(d_outs[0u].data)") != std::string::npos);
        assert(res.source.find("static_cast<device float*>(d_outs[1u].data)") != std::string::npos);
    }

    // 3. AGG_UNGROUPED (COUNT*, COUNT, SUM_I128, MIN, MAX + IN_LIST barrier ordering check)
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_UNGROUPED;
        ir.sink.kind = StageKind::AGG_UNGROUPED;
        ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32), MakeCol(1u, 1u, TENZZA_DTYPE_I64)};
        StageInListSpec il{};
        il.load_id = 0u; il.dtype = TENZZA_DTYPE_I32; il.use_bitset = 1u; il.num_values = 3u;
        il.raw_values = {1ULL, 3ULL, 7ULL};
        ir.in_lists.push_back(il);
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        ir.sink.num_aggs = 5u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_COUNT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[2] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[3] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[4] = {TENZZA_AGG_OP_MAX, TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto res = EmitChecked(emitter, ir, "AGG_UNGROUPED");
        assert(res.source.find("simdReduceSumU64(") != std::string::npos);
        assert(res.source.find("simdReduceMinI64(") != std::string::npos);
        assert(res.source.find("simdReduceMaxI64(") != std::string::npos);
        // P0-4 barrier ordering: s_in0_base write -> threadgroup_barrier -> in0_base read!
        const std::size_t wr = res.source.find("s_in0_base = _lo;");
        const std::size_t rd = res.source.find("const Int in0_base = s_in0_base;");
        const std::size_t br = res.source.find("threadgroup_barrier(mem_flags::mem_threadgroup);", wr);
        assert(wr != std::string::npos && rd != std::string::npos && br != std::string::npos && wr < br && br < rd);
    }

    // 4. AGG_GROUPED (DIRECT_ARRAY & GLOBAL_HASH with IN_LIST + COUNT*, SUM_I128, MIN, MAX)
    for (StageAggMode mode : {StageAggMode::DIRECT_ARRAY, StageAggMode::GLOBAL_HASH}) {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = mode;
        ir.columns = {
            {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u},
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
        };
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32), MakeCol(1u, 1u, TENZZA_DTYPE_I64)};
        StageInListSpec il{};
        il.load_id = 0u; il.dtype = TENZZA_DTYPE_I32; il.use_bitset = 1u; il.num_values = 2u;
        il.raw_values = {2ULL, 4ULL};
        ir.in_lists.push_back(il);
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        ir.sink.num_keys = 1u; ir.sink.key_regs[0] = 0u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 4u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[2] = {TENZZA_AGG_OP_MIN, TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.aggs[3] = {TENZZA_AGG_OP_MAX, TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const auto res = EmitChecked(emitter, ir, "AGG_GROUPED_" + std::to_string(static_cast<int>(mode)));
        assert(res.source.find("atomicAddI128(") != std::string::npos);
        assert(res.source.find("atomicMinU32(") != std::string::npos);
        assert(res.source.find("atomicMaxU32(") != std::string::npos);
        if (mode == StageAggMode::GLOBAL_HASH) {
            assert(res.source.find("stageInsertGlobalKey32(") != std::string::npos);
            assert(res.source.find("atomic_compare_exchange_weak_explicit") != std::string::npos);
        } else {
            assert(res.source.find("direct_min_key") != std::string::npos);
        }
    }

    // 5. ProbeBrick (UNIQUE_INNER + INDEXED_GATHER FLAT + DictBitmapPredBrick & FlatShortStrPredBrick)
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED;
        ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::GLOBAL_HASH;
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

void TestFailClosedMetalRejections() {
    MetalDialect metal;
    StageEmitter emitter(metal);

    // F64 rejected
    {
        StageIR ir{}; ir.kind = StageKind::EXPR_PROJECT; ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.columns = {{TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_F64)};
        ir.sink.num_project_cols = 1u; ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_F64;
        AssertRejected(emitter, ir, "REJECT_F64");
    }
    // I128 rejected
    {
        StageIR ir{}; ir.kind = StageKind::EXPR_PROJECT; ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.columns = {{TENZZA_DTYPE_I128, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I128)};
        ir.sink.num_project_cols = 1u; ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I128;
        AssertRejected(emitter, ir, "REJECT_I128");
    }
    // dual_scalar_sum rejected
    {
        StageIR ir{}; ir.kind = StageKind::EXPR_PROJECT; ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.num_project_cols = 1u; ir.sink.dual_scalar_sum = 1u;
        ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        AssertRejected(emitter, ir, "REJECT_DUAL_SCALAR_SUM");
    }
    // FIXED_COMP_REF rejected
    {
        StageIR ir{}; ir.kind = StageKind::FILTER_BITMASK; ir.sink.kind = StageKind::FILTER_BITMASK;
        ir.columns = {{TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32), MakeConst(1u, TENZZA_DTYPE_I32, 0LL),
                     MakeBin(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL)};
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u});
        AssertRejected(emitter, ir, "REJECT_FIXED_COMP_REF");
    }
    // SMEM_HASH rejected
    {
        StageIR ir{}; ir.kind = StageKind::AGG_GROUPED; ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::SMEM_HASH;
        ir.columns = {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32)};
        ir.sink.num_keys = 1u; ir.sink.key_regs[0] = 0u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        AssertRejected(emitter, ir, "REJECT_SMEM_HASH");
    }
    // TOPN_BLOCK rejected
    {
        StageIR ir{}; ir.kind = StageKind::TOPN_BLOCK; ir.sink.kind = StageKind::TOPN_BLOCK;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.limit_k = 10u; ir.sink.num_order_keys = 1u;
        ir.sink.order_keys[0] = {0u, 1u, 0u, 0u, TENZZA_DTYPE_I64};
        AssertRejected(emitter, ir, "REJECT_TOPN_BLOCK");
    }
    // RADIX_SCATTER rejected
    {
        StageIR ir{}; ir.kind = StageKind::RADIX_SCATTER; ir.sink.kind = StageKind::RADIX_SCATTER;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64)};
        ir.sink.num_hash_keys = 1u; ir.sink.hash_key_regs[0] = 0u; ir.sink.num_radix_bits = 6u;
        AssertRejected(emitter, ir, "REJECT_RADIX_SCATTER");
    }
    // POST_AGG_FINALIZE rejected
    {
        StageIR ir{}; ir.kind = StageKind::POST_AGG_FINALIZE; ir.sink.kind = StageKind::POST_AGG_FINALIZE;
        ir.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I64), MakeConst(1u, TENZZA_DTYPE_I64, 5LL),
                     MakeBin(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL)};
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u});
        ir.sink.num_project_cols = 1u; ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        AssertRejected(emitter, ir, "REJECT_POST_AGG_FINALIZE");
    }
    // MULTI_SINK rejected
    {
        StageIR ir{}; ir.kind = StageKind::MULTI_SINK; ir.sink.kind = StageKind::MULTI_SINK;
        ir.columns = {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}};
        ir.instrs = {MakeCol(0u, 0u, TENZZA_DTYPE_I32)};
        ir.sink.num_keys = 1u; ir.sink.key_regs[0] = 0u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        ir.sink.num_sub_sinks = 2u;
        ir.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 0x1u, {0u, 0u}};
        ir.sink.sub_sinks[1] = {StageAggMode::UNGROUPED_A0, 0x0u, {0u, 0u}};
        AssertRejected(emitter, ir, "REJECT_MULTI_SINK");
    }
}

} // namespace

int main() {
    TestDialectPrimitives();
    TestSupportedMetalStages();
    TestFailClosedMetalRejections();
    std::cout << "[PASS] metal_dialect_codegen_test (pure MSL 3.x + strict address-space/type checks + fail-closed gates)\n";
    return 0;
}
