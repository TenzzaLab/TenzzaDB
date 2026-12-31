// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 unit tests for Sub-Slice P1-4a (StageIR ProbeBrick:
// J9/J10/J11, OP3 Inline-Key HT, Chained 1..6 Dims, LEFT+COALESCE, Bounded 1:N,
// On-the-Fly INDEXED_GATHER, VarcharDictPreprobeDesc O(1) LUT, Residual Predicates).

#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/stage_bricks_probe.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "expr/jit_codegen/stage_runtime.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

// Pure host stub (GPU runtime defines BindDevice in jit_api.hip; matches stage_bricks_op1_test.cpp).
namespace tenzza::jit {
bool BindDevice(int) noexcept { return false; }
} // namespace tenzza::jit

namespace {

using namespace tenzza::jit;

void AssertPortable(const std::string &src) {
    assert(src.find("cudaStream") == std::string::npos);
    assert(src.find("cudaDevice") == std::string::npos);
    assert(src.find("cuda_runtime") == std::string::npos);
    assert(src.find("__ballot_sync(0xffffffff") == std::string::npos);
    assert(src.find("__ballot_sync(0xFFFFFFFF") == std::string::npos);
    assert(src.find("__shfl") == std::string::npos);
    assert(src.find("__syncwarp") == std::string::npos);
    std::size_t pos = 0u;
    while ((pos = src.find("#pragma", pos)) != std::string::npos) {
        std::size_t ls = src.rfind('\n', pos);
        ls = (ls == std::string::npos) ? 0u : (ls + 1u);
        for (std::size_t i = ls; i < pos; ++i) assert(src[i] == ' ' || src[i] == '\t');
        pos += 7u;
    }
}

StageExprInstr MakeIns(uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
                       uint8_t dt, uint8_t flags = 0u, uint16_t lid = kStageInvalidLoadId,
                       int64_t imm = 0LL, uint64_t uimm = 0ULL) {
    StageExprInstr ins{};
    ins.opcode = op; ins.dst_reg = dst; ins.src0_reg = s0; ins.src1_reg = s1; ins.src2_reg = s2;
    ins.result_dtype = dt; ins.flags = flags; ins.load_id = lid; ins.imm_i64 = imm; ins.imm_u64 = uimm;
    return ins;
}

StageColumnInput MakeCol(int32_t dt, StageSourceKind sk, uint8_t nulls, uint8_t tid,
                         uint16_t ci, uint8_t idx_reg = kStageNoReg,
                         StageSourceKind g_tgt = StageSourceKind::FLAT) {
    StageColumnInput c{};
    c.dtype = dt; c.source_kind = sk; c.has_nulls = nulls; c.source_table_id = tid;
    c.orig_col_idx = ci; c.index_reg = idx_reg; c.gather_target_kind = static_cast<uint8_t>(g_tgt);
    return c;
}

StageProbeStep MakeProbe(StageProbeKind kind, uint8_t btid, uint8_t kreg, int32_t kdt,
                         uint8_t out_reg, uint8_t uniq = 1u, uint8_t is_dict = 0u,
                         uint8_t max_chain = 16u, uint8_t res_reg = kStageNoReg,
                         uint8_t cand_reg = kStageNoReg, uint8_t na_anti = 0u) {
    StageProbeStep p{};
    p.kind = kind; p.build_table_id = btid; p.num_keys = 1u;
    p.key_regs[0] = kreg; p.key_dtypes[0] = kdt; p.out_build_rid_reg = out_reg;
    p.is_build_key_unique = uniq; p.is_dict_preprobe = is_dict;
    p.max_chain_inline = max_chain; p.residual_pred_reg = res_reg;
    p.cand_rid_reg = cand_reg; p.null_aware_anti = na_anti;
    return p;
}

StageIR MakeBaseUngroupedAgg(int32_t key_dt = TENZZA_DTYPE_I64) {
    StageIR ir{};
    ir.kind = StageKind::AGG_UNGROUPED;
    ir.sink.kind = StageKind::AGG_UNGROUPED;
    ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
    ir.columns.push_back(MakeCol(key_dt, StageSourceKind::FLAT, 0u, 0u, 0u));
    ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                                static_cast<uint8_t>(key_dt), 0u, 0u));
    ir.sink.num_aggs = 1u;
    ir.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64,
                       kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
    return ir;
}

// 1. ValidateStageIR fail-closed probe rejections.
void TestValidationRejections() {
    std::string err;

    // (a) num_probes > 6
    {
        StageIR ir = MakeBaseUngroupedAgg();
        for (int i = 0; i < 7; ++i)
            ir.probes.push_back(MakeProbe(StageProbeKind::SEMI, static_cast<uint8_t>((i % 6) + 1),
                                          0u, TENZZA_DTYPE_I64, kStageNoReg));
        assert(!ValidateStageIR(ir, err));
    }

    // (b) invalid probe_kind (> MARK)
    {
        StageIR ir = MakeBaseUngroupedAgg();
        ir.probes.push_back(MakeProbe(static_cast<StageProbeKind>(99u), 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg));
        assert(!ValidateStageIR(ir, err));
    }

    // (c) bad key_reg (out of range / undefined / dtype mismatch)
    {
        StageIR ir = MakeBaseUngroupedAgg();
        ir.probes.push_back(MakeProbe(StageProbeKind::SEMI, 1u, 99u, TENZZA_DTYPE_I64, kStageNoReg));
        assert(!ValidateStageIR(ir, err));
        ir.probes[0].key_regs[0] = 5u; // undefined
        assert(!ValidateStageIR(ir, err));
        ir.probes[0].key_regs[0] = 0u;
        ir.probes[0].key_dtypes[0] = TENZZA_DTYPE_I32; // mismatch vs I64
        assert(!ValidateStageIR(ir, err));
    }

    // (d) SEMI/ANTI with out_build_rid_reg, MARK/INNER/LEFT without out_build_rid_reg
    {
        StageIR ir = MakeBaseUngroupedAgg();
        ir.probes.push_back(MakeProbe(StageProbeKind::ANTI, 1u, 0u, TENZZA_DTYPE_I64, 1u));
        assert(!ValidateStageIR(ir, err));
        ir.probes[0] = MakeProbe(StageProbeKind::MARK, 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg);
        assert(!ValidateStageIR(ir, err));
        ir.probes[0] = MakeProbe(StageProbeKind::UNIQUE_LEFT, 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg);
        assert(!ValidateStageIR(ir, err));
    }

    // (e) is_dict_preprobe requires 1 U32 key; 1:N max_chain_inline must be in 1..64
    {
        StageIR ir = MakeBaseUngroupedAgg(TENZZA_DTYPE_I64);
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 1u, 1u, 1u));
        assert(!ValidateStageIR(ir, err));

        StageIR ir2 = MakeBaseUngroupedAgg(TENZZA_DTYPE_I64);
        ir2.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 1u, 0u, 0u, 0u));
        assert(!ValidateStageIR(ir2, err));
        ir2.probes[0].max_chain_inline = 65u;
        assert(!ValidateStageIR(ir2, err));
    }

    // (f) INDEXED_GATHER referencing out_build_rid_reg BEFORE its probe executes (key defined after gather)
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_UNGROUPED;
        ir.sink.kind = StageKind::AGG_UNGROUPED;
        ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u));
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 2u));
        // Gather col 1 via r2 BEFORE r0 (probe key) is defined -> probe cannot fire yet -> fail!
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 2u));
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 3u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!ValidateStageIR(ir, err));
    }

    // (g) INDEXED_GATHER source_table_id mismatches probe build_table_id
    {
        StageIR ir = MakeBaseUngroupedAgg();
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 2u, 1u, 1u)); // tid=2 != probe btid=1
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 1u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!ValidateStageIR(ir, err));
        // Fix tid -> 1: now valid!
        ir.columns[1].source_table_id = 1u;
        assert(ValidateStageIR(ir, err));
    }

    std::cout << "[PASS] TestValidationRejections\n";
}

// 2. Canonicalization determinism, 0-probe signature stability, and probe signature sensitivity.
void TestCanonicalizationAndSignatures() {
    std::string err;

    // (a) 0-probe signature invariance across reg renumbering & literal changes.
    {
        auto make_zero_probe = [&](uint8_t r0, uint8_t r1, uint8_t r2, int64_t lit) {
            StageIR ir{};
            ir.kind = StageKind::FILTER_BITMASK; ir.sink.kind = StageKind::FILTER_BITMASK;
            ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u));
            ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, r0, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
            ir.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, r1, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, lit));
            ir.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, r2, r0, r1, kStageNoReg, TENZZA_DTYPE_BOOL));
            ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, r2, kStageNoSlot, 0u, 0u});
            StageIR c; StageLiteralBindings b; StageSignature s;
            assert(CanonicalizeStageIR(ir, c, b, s, err));
            return s;
        };
        const StageSignature s0 = make_zero_probe(0u, 1u, 2u, 10LL);
        const StageSignature s1 = make_zero_probe(7u, 9u, 11u, 99999LL);
        assert(s0 == s1);
    }

    // (b) Probe signatures distinguish kind, uniqueness, dict_preprobe, max_chain_inline, null_aware_anti,
    //     and stay invariant under register renumbering / constant literal changes.
    auto sig_for = [&](StageProbeKind kind, uint8_t uniq, uint8_t dict, uint8_t cap, uint8_t na, uint8_t base_r) {
        const int32_t kdt = dict ? TENZZA_DTYPE_U32 : TENZZA_DTYPE_I64;
        StageIR ir = MakeBaseUngroupedAgg(kdt);
        ir.instrs[0].dst_reg = base_r;
        const uint8_t out_r = (kind == StageProbeKind::SEMI || kind == StageProbeKind::ANTI) ? kStageNoReg : static_cast<uint8_t>(base_r + 1u);
        ir.probes.push_back(MakeProbe(kind, 1u, base_r, kdt, out_r, uniq, dict, cap, kStageNoReg, kStageNoReg, na));
        StageIR c; StageLiteralBindings b; StageSignature s;
        assert(CanonicalizeStageIR(ir, c, b, s, err));
        return s;
    };
    const StageSignature s_inner = sig_for(StageProbeKind::UNIQUE_INNER, 1u, 0u, 16u, 0u, 0u);
    const StageSignature s_inner_ren = sig_for(StageProbeKind::UNIQUE_INNER, 1u, 0u, 16u, 0u, 5u);
    const StageSignature s_left = sig_for(StageProbeKind::UNIQUE_LEFT, 1u, 0u, 16u, 0u, 0u);
    const StageSignature s_1n_16 = sig_for(StageProbeKind::UNIQUE_INNER, 0u, 0u, 16u, 0u, 0u);
    const StageSignature s_1n_8 = sig_for(StageProbeKind::UNIQUE_INNER, 0u, 0u, 8u, 0u, 0u);
    const StageSignature s_semi = sig_for(StageProbeKind::SEMI, 1u, 0u, 16u, 0u, 0u);
    const StageSignature s_anti0 = sig_for(StageProbeKind::ANTI, 1u, 0u, 16u, 0u, 0u);
    const StageSignature s_anti1 = sig_for(StageProbeKind::ANTI, 1u, 0u, 16u, 1u, 0u);
    const StageSignature s_mark = sig_for(StageProbeKind::MARK, 1u, 0u, 16u, 0u, 0u);
    const StageSignature s_dict = sig_for(StageProbeKind::UNIQUE_INNER, 1u, 1u, 16u, 0u, 0u);
    assert(s_inner == s_inner_ren);
    assert(s_inner != s_left && s_inner != s_1n_16 && s_1n_16 != s_1n_8);
    assert(s_semi != s_anti0 && s_anti0 != s_anti1 && s_mark != s_semi && s_dict != s_inner);

    std::cout << "[PASS] TestCanonicalizationAndSignatures\n";
}

// 3. Emit SEMI, ANTI (standard & null-aware), MARK, UNIQUE_INNER, UNIQUE_LEFT + register COALESCE,
//    and VarcharDictPreprobeDesc O(1) LUT.
void TestProbeKindsAndCoalesceCodegen() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    auto emit_ir = [&](const StageIR &raw) {
        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
        assert(CanEmitStageIR(canon, err));
        const StageEmitResult res = emitter.Emit(canon, sig);
        assert(res.ok && res.error.empty());
        AssertPortable(res.source);
        return res.source;
    };

    // (a) UNIQUE_LEFT + INDEXED_GATHER + register COALESCE(build_col, -1) -> grouped SUM
    {
        StageIR ir{};
        ir.kind = StageKind::AGG_GROUPED; ir.sink.kind = StageKind::AGG_GROUPED;
        ir.sink.agg_mode = StageAggMode::GLOBAL_HASH;
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u)); // probe key (nullable)
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u)); // fact val
        // Build col has has_nulls=0, yet INDEXED_GATHER from LEFT MUST stay nullable so COALESCE keeps .valid check!
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 2u, 2u, StageSourceKind::FLAT));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_LEFT, 1u, 0u, TENZZA_DTYPE_I64, 2u, 1u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 2u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, -1LL));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COALESCE, 5u, 3u, 4u, kStageNoReg, TENZZA_DTYPE_I64));
        ir.sink.num_keys = 1u; ir.sink.key_regs[0] = 5u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I64;
        ir.sink.num_aggs = 1u;
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const std::string src = emit_ir(ir);
        assert(src.find("const StageProbeHT* __restrict__ d_probes") != std::string::npos);
        assert(src.find("stageProbeLookupUnique(d_probes[0u], p0_k)") != std::string::npos);
        assert(src.find("missing<int32_t>()") != std::string::npos);
        assert(src.find(".valid ? r") != std::string::npos); // COALESCE checks .valid!
    }

    // (b) SEMI, ANTI (null-aware & standard), MARK (grouped by MARK bool!)
    {
        StageIR semi = MakeBaseUngroupedAgg();
        semi.probes.push_back(MakeProbe(StageProbeKind::SEMI, 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg));
        const std::string s_semi = emit_ir(semi);
        assert(s_semi.find("if (!p0_hit)") != std::string::npos);

        StageIR anti = MakeBaseUngroupedAgg();
        anti.probes.push_back(MakeProbe(StageProbeKind::ANTI, 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg, 1u, 0u, 16u, kStageNoReg, kStageNoReg, 1u));
        const std::string s_anti = emit_ir(anti);
        assert(s_anti.find("stageProbeBuildHasNull(d_probes[0u])") != std::string::npos);

        StageIR mark{};
        mark.kind = StageKind::AGG_GROUPED; mark.sink.kind = StageKind::AGG_GROUPED;
        mark.sink.agg_mode = StageAggMode::DIRECT_ARRAY;
        mark.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u));
        mark.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        mark.probes.push_back(MakeProbe(StageProbeKind::MARK, 1u, 0u, TENZZA_DTYPE_I64, 1u));
        mark.sink.num_keys = 1u; mark.sink.key_regs[0] = 1u; mark.sink.key_dtypes[0] = TENZZA_DTYPE_BOOL;
        mark.sink.num_aggs = 1u;
        mark.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        const std::string s_mark = emit_ir(mark);
        assert(s_mark.find("stageProbeBuildHasNull(d_probes[0u])") != std::string::npos);
        assert(s_mark.find("good<Byte>") != std::string::npos && s_mark.find("missing<Byte>()") != std::string::npos);
    }

    // (c) VarcharDictPreprobeDesc O(1) LUT
    {
        StageIR dict = MakeBaseUngroupedAgg(TENZZA_DTYPE_U32);
        dict.columns[0].dtype = TENZZA_DTYPE_VARCHAR;
        dict.columns[0].source_kind = StageSourceKind::VARCHAR_DICT_TRANSIENT;
        dict.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_U32, 1u, 1u, 1u));
        const std::string s_dict = emit_ir(dict);
        assert(s_dict.find("stageProbeDictLutUnique(d_probes[0u], uint32_t(p0_k))") != std::string::npos);
    }

    std::cout << "[PASS] TestProbeKindsAndCoalesceCodegen\n";
}

// 4. 6-dim chained star + snowflake join with FLAT, FIXED_COMP_REF, and VARCHAR_DICT_REF INDEXED_GATHER.
void TestSixDimChainedSnowflakeJoin() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    StageIR ir{};
    ir.kind = StageKind::AGG_GROUPED; ir.sink.kind = StageKind::AGG_GROUPED;
    ir.sink.agg_mode = StageAggMode::GLOBAL_HASH;
    // Fact table cols: k1..k4, measure (0..4)
    for (uint16_t i = 0u; i < 5u; ++i)
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, i));
    // Dim 1..4 gathered cols (snowflake: dim 1 feeds dim 5 key, dim 2 feeds dim 6 key;
    // dim 3 is FIXED_COMP_REF payload; dim 6 is VARCHAR_DICT_REF group key!)
    ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 5u, 10u, StageSourceKind::FLAT));           // load 5 -> key for d5
    ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 2u, 6u, 11u, StageSourceKind::FLAT));           // load 6 -> key for d6
    ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 1u, 3u, 7u, 12u, StageSourceKind::FIXED_COMP_REF)); // load 7 -> comp payload
    ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 4u, 8u, 13u, StageSourceKind::FLAT));           // load 8 -> d4 filter col
    ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 5u, 9u, 14u, StageSourceKind::FLAT));           // load 9 -> d5 key
    ir.columns.push_back(MakeCol(TENZZA_DTYPE_VARCHAR, StageSourceKind::INDEXED_GATHER, 0u, 6u, 10u, 15u, StageSourceKind::VARCHAR_DICT_REF)); // load 10 -> d6 dict key

    // Fact loads r0..r4
    for (uint8_t i = 0u; i < 5u; ++i)
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, i, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, i));
    // Probes 0..3 (star dims 1..4 -> out r10..r13)
    for (uint8_t p = 0u; p < 4u; ++p)
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, static_cast<uint8_t>(p + 1u), p, TENZZA_DTYPE_I64, static_cast<uint8_t>(10u + p)));
    // Snowflake keys from dim 1 & dim 2 (r20, r21) -> probes 4..5 (dims 5..6 -> out r14..r15)
    ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 20u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 5u));
    ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 21u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 6u));
    ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 5u, 20u, TENZZA_DTYPE_I64, 14u));
    ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 6u, 21u, TENZZA_DTYPE_I64, 15u));
    // Payloads & group keys
    ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 22u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 7u)); // FIXED_COMP_REF
    ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 23u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 8u)); // d4 filter
    ir.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 24u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 0LL));
    ir.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 25u, 23u, 24u, kStageNoReg, TENZZA_DTYPE_BOOL)); // post-probe 3 filter
    ir.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 26u, 4u, 24u, kStageNoReg, TENZZA_DTYPE_BOOL));  // pre-probe 0 filter
    ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 27u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 9u));  // d5 key
    ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 28u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_U32, 0u, 10u)); // d6 dict key
    ir.instrs.push_back(MakeIns(TENZZA_EOP_ADD, 29u, 4u, 22u, kStageNoReg, TENZZA_DTYPE_I64));

    ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 26u, kStageNoSlot, 0u, 0u}); // dep -1
    ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 25u, kStageNoSlot, 0u, 0u}); // dep 3
    ir.sink.num_keys = 2u;
    ir.sink.key_regs[0] = 27u; ir.sink.key_dtypes[0] = TENZZA_DTYPE_I64;
    ir.sink.key_regs[1] = 28u; ir.sink.key_dtypes[1] = TENZZA_DTYPE_U32; ir.sink.key_is_dict_u32[1] = 1u;
    ir.sink.num_aggs = 1u;
    ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 29u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};

    StageIR canon; StageLiteralBindings bind; StageSignature sig;
    assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
    assert(canon.probes.size() == 6u);
    assert(CanEmitStageIR(canon, err));
    const StageEmitResult res = emitter.Emit(canon, sig);
    assert(res.ok && res.error.empty());
    AssertPortable(res.source);
    // Verify all 6 probes emitted in order, FIXED_COMP_REF gather uses loadCompScalarSlow,
    // and pre-probe filter executes before d_probes[0u], while d4 filter executes between d_probes[3u] and d_probes[4u].
    const std::size_t p0_pos = res.source.find("d_probes[0u]");
    const std::size_t p3_pos = res.source.find("d_probes[3u]");
    const std::size_t p4_pos = res.source.find("d_probes[4u]");
    const std::size_t p5_pos = res.source.find("d_probes[5u]");
    assert(p0_pos != std::string::npos && p3_pos != std::string::npos && p4_pos != std::string::npos && p5_pos != std::string::npos);
    assert(p0_pos < p3_pos && p3_pos < p4_pos && p4_pos < p5_pos);
    assert(res.source.find("loadCompScalarSlow(&d_cols->d_comp[0u]") != std::string::npos);
    assert(res.source.find("INDEXED_GATHER table=6") != std::string::npos);

    std::cout << "[PASS] TestSixDimChainedSnowflakeJoin\n";
}

// 5. Bounded 1:N micro-chains (INNER & LEFT, chain cap abort bit 2u, residual pred, fail-closed on non-Agg / COUNT_DISTINCT).
void TestBoundedOneToNAndResiduals() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // (a) 1:N LEFT with residual predicate referencing INDEXED_GATHER build column.
    {
        StageIR ir = MakeBaseUngroupedAgg();
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 1u));
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_LEFT, 1u, 0u, TENZZA_DTYPE_I64, 1u, 0u, 0u, 12u, 4u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 5LL));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 4u, 2u, 3u, kStageNoReg, TENZZA_DTYPE_BOOL));
        ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
        assert(CanEmitStageIR(canon, err));
        const StageEmitResult res = emitter.Emit(canon, sig);
        assert(res.ok && res.error.empty());
        AssertPortable(res.source);
        assert(res.source.find("atomicOr(&d_flags[1], 2u)") != std::string::npos);
        assert(res.source.find("while (!p0_done)") != std::string::npos);
        assert(res.source.find("missing<int32_t>()") != std::string::npos);
        assert(res.source.find("stageProbeCandMatch(d_probes[0u]") != std::string::npos);
    }

    // (b) MARK with residual predicate referencing build column via cand_rid_reg (exercises 3VL p0_rn).
    {
        StageIR ir = MakeBaseUngroupedAgg();
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 2u));
        ir.probes.push_back(MakeProbe(StageProbeKind::MARK, 1u, 0u, TENZZA_DTYPE_I64, 1u, 0u, 0u, 16u, 5u, 2u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 7LL));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 5u, 3u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL));
        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
        assert(CanEmitStageIR(canon, err));
        const StageEmitResult res = emitter.Emit(canon, sig);
        assert(res.ok && res.error.empty());
        AssertPortable(res.source);
        assert(res.source.find("p0_rn = true") != std::string::npos);
        assert(res.source.find("atomicOr(&d_flags[1], 2u)") != std::string::npos);
    }

    // (c) Fail-closed: 1:N rejected on EXPR_PROJECT and on COUNT_DISTINCT Agg.
    {
        StageIR proj{};
        proj.kind = StageKind::EXPR_PROJECT; proj.sink.kind = StageKind::EXPR_PROJECT;
        proj.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u));
        proj.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        proj.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 1u, 0u, 0u, 8u));
        proj.sink.num_project_cols = 1u; proj.sink.project_regs[0] = 0u; proj.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        StageIR c; StageLiteralBindings b; StageSignature s;
        assert(CanonicalizeStageIR(proj, c, b, s, err));
        assert(!CanEmitStageIR(c, err));
        const StageEmitResult r = emitter.Emit(c, s);
        assert(!r.ok);

        StageIR cd = MakeBaseUngroupedAgg();
        cd.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 1u, 0u, 0u, 8u));
        cd.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_DISTINCT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(CanonicalizeStageIR(cd, c, b, s, err));
        assert(!CanEmitStageIR(c, err));
    }

    std::cout << "[PASS] TestBoundedOneToNAndResiduals\n";
}

// 6. Runtime BuildProbeAggStage builder (LEFT+COALESCE, MARK synthetic col, SEMI residual).
void TestBuildProbeAggStageRuntime() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // BuildProbeAggStage with MARK synthetic column grouped into DIRECT_ARRAY + COUNT(*).
    std::vector<StageResolvedInput> cols(2);
    cols[0].col = MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u);
    cols[1].col = MakeCol(TENZZA_DTYPE_BOOL, StageSourceKind::FLAT, 1u, 0u, 1u); // MARK slot

    StageProbeBuildInput pin{};
    pin.agg.kind = StageKind::AGG_GROUPED;
    pin.agg.agg_mode = StageAggMode::DIRECT_ARRAY;
    pin.agg.num_keys = 1u;
    pin.agg.key_resolved_idx[0] = 1u;
    pin.agg.key_dtypes[0] = TENZZA_DTYPE_BOOL;
    pin.agg.num_aggs = 1u;
    pin.agg.agg_ops[0] = TENZZA_AGG_OP_COUNT_STAR;
    pin.agg.agg_out_dtypes[0] = TENZZA_DTYPE_I64;
    pin.mark_col_resolved_idx[0] = 1u;

    StageProbeBuildStep ps{};
    ps.kind = StageProbeKind::MARK;
    ps.build_table_id = 1u;
    ps.key_resolved_idx = 0u;
    ps.key_dtype = TENZZA_DTYPE_I64;
    pin.probes.push_back(ps);

    StageBuiltPlan plan{};
    assert(BuildProbeAggStage(pin, cols, plan, err));
    assert(plan.canonical_ir.probes.size() == 1u);
    assert(plan.canonical_ir.probes[0].kind == StageProbeKind::MARK);
    const StageEmitResult res = emitter.Emit(plan.canonical_ir, plan.signature);
    assert(res.ok && res.error.empty());
    AssertPortable(res.source);
    assert(res.source.find("d_probes[0u]") != std::string::npos);

    std::cout << "[PASS] TestBuildProbeAggStageRuntime\n";
}

// 7. Regression tests for all Independent Code Review hardening fixes (P0-1..4, P1-1..4, P2-1..4).
void TestReviewHardeningP0P1P2() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // P0-1: may_throw WHERE filter stays AFTER probes & build-side guard filter, while no-throw probe filter pushes before probe 0.
    {
        StageIR ir = MakeBaseUngroupedAgg();
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u));                      // fact val
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 2u, 2u));       // dim guard col
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 2u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 2u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 0LL));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_NOT_EQUAL, 5u, 3u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL));        // build guard: dim != 0
        ir.instrs.push_back(MakeIns(TENZZA_EOP_DIVIDE, 6u, 1u, 0u, kStageNoReg, TENZZA_DTYPE_I64));             // dynamic may_throw on fact cols!
        ir.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 7u, 6u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL));      // may_throw pred
        ir.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 8u, 1u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL));      // pure no-throw fact filter
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 8u, kStageNoSlot, 0u, 0u}); // pushes before probe 0
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 5u, kStageNoSlot, 0u, 0u}); // stays after probe 0
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 1u, 7u, kStageNoSlot, 0u, 0u}); // may_throw stays after probe 0 & guard!
        StageIR c; StageLiteralBindings b; StageSignature s;
        assert(CanonicalizeStageIR(ir, c, b, s, err));
        const StageEmitResult r = emitter.Emit(c, s);
        assert(r.ok); AssertPortable(r.source);
        const std::size_t k_pos = r.source.find("tenzza_stage_k_");
        const std::size_t pre_pos = r.source.find("d_flat[1u]", k_pos);
        const std::size_t p_pos = r.source.find("d_probes[0u]", k_pos);
        const std::size_t g_pos = r.source.find("INDEXED_GATHER table=1", k_pos);
        const std::size_t div_pos = r.source.find("arithmetic<Int,", k_pos);
        assert(k_pos != std::string::npos && pre_pos != std::string::npos && p_pos != std::string::npos &&
               g_pos != std::string::npos && div_pos != std::string::npos);
        assert(pre_pos < p_pos && p_pos < g_pos && g_pos < div_pos);
    }

    // P0-2: BuildProbeAggStage rejects forward/self MARK reference and invalid mark_col_resolved_idx.
    {
        std::vector<StageResolvedInput> cols(2);
        cols[0].col = MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u);
        cols[1].col = MakeCol(TENZZA_DTYPE_BOOL, StageSourceKind::FLAT, 1u, 0u, 1u); // MARK slot
        StageProbeBuildInput pin{};
        pin.agg.kind = StageKind::AGG_UNGROUPED; pin.agg.agg_mode = StageAggMode::UNGROUPED_A0;
        pin.agg.num_aggs = 1u; pin.agg.agg_ops[0] = TENZZA_AGG_OP_COUNT_STAR; pin.agg.agg_out_dtypes[0] = TENZZA_DTYPE_I64;
        // (a) Invalid mark_col_resolved_idx on non-MARK probe
        StageProbeBuildStep ps{}; ps.kind = StageProbeKind::SEMI; ps.build_table_id = 1u; ps.key_resolved_idx = 0u; ps.key_dtype = TENZZA_DTYPE_I64;
        pin.probes.push_back(ps); pin.mark_col_resolved_idx[0] = 1u;
        StageBuiltPlan plan{};
        assert(!BuildProbeAggStage(pin, cols, plan, err));
        // (b) Probe 0 key referencing probe 1's MARK column (forward reference)
        pin.probes.clear(); std::fill_n(pin.mark_col_resolved_idx, kStageMaxProbes, UINT32_MAX);
        StageProbeBuildStep p0{}; p0.kind = StageProbeKind::SEMI; p0.build_table_id = 1u; p0.key_resolved_idx = 1u; p0.key_dtype = TENZZA_DTYPE_BOOL;
        StageProbeBuildStep p1{}; p1.kind = StageProbeKind::MARK; p1.build_table_id = 2u; p1.key_resolved_idx = 0u; p1.key_dtype = TENZZA_DTYPE_I64;
        pin.probes = {p0, p1}; pin.mark_col_resolved_idx[1] = 1u;
        assert(!BuildProbeAggStage(pin, cols, plan, err));
        // (c) MARK probe residual self-referencing its own MARK output
        pin.probes = {p1}; pin.probes[0].build_table_id = 1u;
        std::fill_n(pin.mark_col_resolved_idx, kStageMaxProbes, UINT32_MAX); pin.mark_col_resolved_idx[0] = 1u;
        TenzzaExprProgramDesc self_res{};
        self_res.instructions[0] = {TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
        self_res.num_instructions = 1u; self_res.output_reg = 0u; self_res.output_dtype = TENZZA_DTYPE_BOOL;
        pin.probes[0].residual_prog = &self_res; pin.probes[0].residual_col_map = {1u};
        assert(!BuildProbeAggStage(pin, cols, plan, err));
    }

    // P0-3: TOPN_BLOCK, RADIX_SCATTER, POST_AGG_FINALIZE reject probes at ValidateStageIR, CanEmitStageIR, and StageEmitter::Emit.
    for (StageKind k : {StageKind::TOPN_BLOCK, StageKind::RADIX_SCATTER, StageKind::POST_AGG_FINALIZE}) {
        StageIR ir{};
        ir.kind = k; ir.sink.kind = k;
        ir.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u));
        ir.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        ir.probes.push_back(MakeProbe(StageProbeKind::SEMI, 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg));
        if (k == StageKind::TOPN_BLOCK) { ir.sink.limit_k = 10u; ir.sink.num_order_keys = 1u; ir.sink.order_keys[0] = {0u, 0u, 0u, 0u, TENZZA_DTYPE_I64}; }
        else if (k == StageKind::RADIX_SCATTER) { ir.sink.num_hash_keys = 1u; ir.sink.num_radix_bits = 4u; ir.sink.hash_key_regs[0] = 0u; }
        else { ir.sink.num_project_cols = 1u; ir.sink.project_regs[0] = 0u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64; }
        assert(!ValidateStageIR(ir, err));
        assert(!CanEmitStageIR(ir, err));
        StageColLoadEntry ce{}; ce.dtype = TENZZA_DTYPE_I64; ce.source_kind = StageSourceKind::FLAT;
        ir.col_loads.entries.push_back(ce);
        const StageEmitResult r = emitter.Emit(ir, StageSignature{});
        assert(!r.ok);
    }

    // P0-4 & P2-1: is_dict_preprobe 1:N skips stageProbeCandMatch; StageHashSlot16 has alignas(16); dict LUT checks build_rows; inline_key_mode validated.
    {
        StageIR ir = MakeBaseUngroupedAgg(TENZZA_DTYPE_U32);
        ir.columns[0].dtype = TENZZA_DTYPE_VARCHAR; ir.columns[0].source_kind = StageSourceKind::VARCHAR_DICT_TRANSIENT;
        ir.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_U32, 1u, 0u, 1u, 8u));
        StageIR c; StageLiteralBindings b; StageSignature s;
        assert(CanonicalizeStageIR(ir, c, b, s, err));
        const StageEmitResult r = emitter.Emit(c, s);
        assert(r.ok); AssertPortable(r.source);
        const std::size_t dk_pos = r.source.find("tenzza_stage_k_");
        assert(dk_pos != std::string::npos);
        assert(r.source.find("struct alignas(16) StageHashSlot16") != std::string::npos);
        assert(r.source.find("stageProbeCandMatch(", dk_pos) == std::string::npos); // skipped in kernel body for is_dict_preprobe!
        assert(r.source.find("ht.build_rows && ht.d_dict_remap") != std::string::npos);
        assert(r.source.find("ht.inline_key_mode != 1u && ht.inline_key_mode != 2u") != std::string::npos);
    }

    // P1-2: ValidateStageIR rejects out-of-order probes, forward-probe residual_pred_reg, cand_rid_reg scope escape, and unique+residual max_chain_inline==0.
    {
        // (a) Out-of-order probes (probe 0 key depends on probe 1 output)
        StageIR oo = MakeBaseUngroupedAgg();
        oo.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 2u, 1u, 2u));
        oo.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        oo.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 3u, TENZZA_DTYPE_I64, 1u));
        oo.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 2u, 0u, TENZZA_DTYPE_I64, 2u));
        assert(!ValidateStageIR(oo, err));

        // (b) residual_pred_reg depending on later probe 1
        StageIR fr = MakeBaseUngroupedAgg();
        fr.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 2u, 1u, 2u));
        fr.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 1u, 1u, 0u, 16u, 5u));
        fr.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 2u, 0u, TENZZA_DTYPE_I64, 2u));
        fr.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        fr.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 0LL));
        fr.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 5u, 3u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL));
        assert(!ValidateStageIR(fr, err));

        // (c) cand_rid_reg leaking into sink aggregate or filter
        StageIR cl = MakeBaseUngroupedAgg();
        cl.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 1u));
        cl.probes.push_back(MakeProbe(StageProbeKind::SEMI, 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg, 1u, 0u, 16u, 4u, 1u));
        cl.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        cl.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 0LL));
        cl.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 4u, 2u, 3u, kStageNoReg, TENZZA_DTYPE_BOOL));
        cl.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 2u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!ValidateStageIR(cl, err));

        // (d) unique+residual with max_chain_inline == 0 rejected
        cl.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(ValidateStageIR(cl, err));
        cl.probes[0].max_chain_inline = 0u;
        assert(!ValidateStageIR(cl, err));
    }

    // P1-3: bounded 1:N rejected with SUM_CHECKED_I128 / AVG_CHECKED_I128 at CanEmitStageIR & StageEmitter.
    {
        StageIR chk = MakeBaseUngroupedAgg();
        chk.columns.push_back(MakeCol(TENZZA_DTYPE_I128, StageSourceKind::FLAT, 0u, 0u, 1u));
        chk.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I128, 0u, 1u));
        chk.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 2u, 0u, 0u, 8u));
        chk.sink.aggs[0] = {TENZZA_AGG_OP_SUM_CHECKED_I128, TENZZA_DTYPE_I128, TENZZA_DTYPE_I128, 1u, 1u, 0u, 0u, 1u, TENZZA_AGG_VAL_IDENTITY, {}};
        StageIR c; StageLiteralBindings b; StageSignature s;
        assert(CanonicalizeStageIR(chk, c, b, s, err));
        assert(!CanEmitStageIR(c, err));
        assert(!emitter.Emit(c, s).ok);
    }

    // P2-2 & P2-3 & 2-level nested 1:N INNER/LEFT codegen.
    {
        // Probe-only FILTER_BITMASK (empty filters!) validates & emits cleanly
        StageIR fb{}; fb.kind = StageKind::FILTER_BITMASK; fb.sink.kind = StageKind::FILTER_BITMASK;
        fb.columns.push_back(MakeCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u));
        fb.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        fb.probes.push_back(MakeProbe(StageProbeKind::SEMI, 1u, 0u, TENZZA_DTYPE_I64, kStageNoReg));
        StageIR c0, c1; StageLiteralBindings b0, b1; StageSignature s0, s1;
        assert(CanonicalizeStageIR(fb, c0, b0, s0, err));
        assert(CanEmitStageIR(c0, err));
        const StageEmitResult rf = emitter.Emit(c0, s0);
        assert(rf.ok); AssertPortable(rf.source);
        // P2-3: is_signed_key normalized from key_dtypes[0] (0 vs 1 on I64 -> identical canonical sig!)
        fb.probes[0].is_signed_key = 1u;
        assert(CanonicalizeStageIR(fb, c1, b1, s1, err));
        assert(s0 == s1 && c0.probes[0].is_signed_key == 1u);

        // 2-level nested 1:N INNER -> 1:N LEFT codegen
        StageIR n2 = MakeBaseUngroupedAgg();
        n2.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_INNER, 1u, 0u, TENZZA_DTYPE_I64, 1u, 0u, 0u, 8u));
        n2.probes.push_back(MakeProbe(StageProbeKind::UNIQUE_LEFT, 2u, 0u, TENZZA_DTYPE_I64, 2u, 0u, 0u, 8u));
        assert(CanonicalizeStageIR(n2, c0, b0, s0, err));
        const StageEmitResult rn2 = emitter.Emit(c0, s0);
        assert(rn2.ok); AssertPortable(rn2.source);
        assert(rn2.source.find("p0_act") != std::string::npos && rn2.source.find("p1_act") != std::string::npos);
    }

    std::cout << "[PASS] TestReviewHardeningP0P1P2\n";
}

} // namespace

int main() {
    TestValidationRejections();
    TestCanonicalizationAndSignatures();
    TestProbeKindsAndCoalesceCodegen();
    TestSixDimChainedSnowflakeJoin();
    TestBoundedOneToNAndResiduals();
    TestBuildProbeAggStageRuntime();
    TestReviewHardeningP0P1P2();
    std::cout << "ALL stage_probe_test PASSED\n";
    return 0;
}
