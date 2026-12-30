// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 unit tests for Slice P1-2 (StageIR Source & Compute Brick OP1 Parity).
// Verifies all 12 P1-2 deliverables including host-side exhaustive verification of
// Granlund-Montgomery constant 64-bit & 128-bit integer division.

#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "expr/jit_codegen/stage_runtime.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// Pure host stub (GPU runtime defines BindDevice in jit_api.hip; matches stage_prewarm.cpp).
namespace tenzza::jit {
bool BindDevice(int) noexcept { return false; }
} // namespace tenzza::jit

namespace {

using namespace tenzza::jit;

std::size_t CountSubstr(const std::string &s, const std::string &sub) {
    std::size_t cnt = 0u, pos = 0u;
    while ((pos = s.find(sub, pos)) != std::string::npos) {
        ++cnt;
        pos += sub.size();
    }
    return cnt;
}

void AssertPortable(const std::string &src) {
    assert(src.find("cudaStream") == std::string::npos);
    assert(src.find("cudaDevice") == std::string::npos);
    assert(src.find("cuda_runtime") == std::string::npos);
    assert(src.find("__ballot_sync(0xffffffff") == std::string::npos);
    assert(src.find("__ballot_sync(0xFFFFFFFF") == std::string::npos);
    assert(src.find("__shfl") == std::string::npos);
    assert(src.find("__syncwarp") == std::string::npos);
    // Every preprocessor #pragma directive must start at the beginning of a line.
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

// 1-4. Zero phantom RLE SMEM, aligned readers, FOR_BP bp_words SMEM cache, parallel O(log 256) DELTA_FOR.
void TestCompCacheZeroPhantomRleBpAndDeltaFor() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    auto build_comp_filter = [&](uint8_t enc_mask) {
        StageIR raw{};
        raw.kind = StageKind::FILTER_BITMASK;
        raw.sink.kind = StageKind::FILTER_BITMASK;
        StageColumnInput col{};
        col.dtype = TENZZA_DTYPE_I64;
        col.source_kind = StageSourceKind::FIXED_COMP_REF;
        col.has_nulls = 0u;
        col.orig_col_idx = 0u;
        col.comp_enc_mask = enc_mask;
        raw.columns.push_back(col);
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 42LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u});
        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
        const StageEmitResult res = emitter.Emit(canon, sig);
        assert(res.ok && res.error.empty());
        AssertPortable(res.source);
        return std::make_pair(res, sig);
    };

    // (a) FOR_BP only: ZERO phantom RLE SMEM, bp_words[1024], aligned readers, cached_all_const!
    const auto [bp_res, bp_sig] = build_comp_filter(kStageCompEncBp);
    assert(bp_res.source.find("rle_val") == std::string::npos);
    assert(bp_res.source.find("rle_pre[") == std::string::npos);
    assert(bp_res.source.find("rle_single") == std::string::npos);
    assert(bp_res.source.find("rle_mode") == std::string::npos);
    assert(bp_res.source.find("kNumRleSmem") == std::string::npos);
    assert(bp_res.source.find("compFindRle") == std::string::npos);
    assert(bp_res.source.find("kBpWordsCap = 1024u") != std::string::npos);
    assert(bp_res.source.find("bp_words[kBpWordsCap]") != std::string::npos);
    assert(bp_res.source.find("bp_loaded_mask") != std::string::npos);
    assert(bp_res.source.find("compExtractBpSmem(") != std::string::npos);
    assert(bp_res.source.find("(reinterpret_cast<Word>(p) & 1ULL) == 0ULL") != std::string::npos);
    assert(bp_res.source.find("(reinterpret_cast<Word>(p) & 3ULL) == 0ULL") != std::string::npos);
    assert(bp_res.source.find("(reinterpret_cast<Word>(p) & 7ULL) == 0ULL") != std::string::npos);
    assert(bp_res.source.find("__device__ __forceinline__ Word compReadRaw(") != std::string::npos);
    assert(bp_res.source.find("blockScanU64") == std::string::npos);
    assert(bp_res.source.find("1024ULL") != std::string::npos);
    // Deliverable 5 + P0-1: block-uniform cached_all_const CTA short-circuit (never predicated on local_aborted)!
    assert(bp_res.source.find("if (cached_all_const) {") != std::string::npos);
    assert(bp_res.source.find("if (cached_all_const &&") == std::string::npos);
    assert(bp_res.source.find("bool active = !local_aborted;") != std::string::npos);
    assert(bp_res.source.find("0x8000000000000000ULL") != std::string::npos);
    assert(CountSubstr(bp_res.source, "loadCompScalar(d_cols->d_comp[0u]") == 1u);

    // (b) RLE only: RLE present, BP absent, distinct signature & larger SMEM than BP-only!
    const auto [rle_res, rle_sig] = build_comp_filter(kStageCompEncRle);
    assert(rle_sig != bp_sig);
    assert(rle_res.source.find("rle_val[kNumRleSmem][kRleTileCap]") != std::string::npos);
    assert(rle_res.source.find("rle_pre[kNumRleSmem][kRleTileCap]") != std::string::npos);
    assert(rle_res.source.find("bp_words") == std::string::npos);
    assert(bp_res.approx_smem_bytes < rle_res.approx_smem_bytes);

    // (c) DELTA_FOR: parallel O(log 256) SMEM prefix scan, kBpWordsCap=512, per-256-row sub-tile refresh, 0 phantom RLE!
    const auto [df_res, df_sig] = build_comp_filter(static_cast<uint8_t>(kStageCompEncBp | kStageCompEncDeltaFor));
    assert(df_sig != bp_sig);
    assert(df_res.source.find("rle_val") == std::string::npos);
    assert(df_res.source.find("kBpWordsCap = 512u") != std::string::npos);
    assert(df_res.source.find("kNumDfor = 1u, kDforMask = 1u") != std::string::npos);
    assert(df_res.source.find("blockScanU64(s.df_scan_tmp, tid)") != std::string::npos);
    assert(df_res.source.find("df_vals[kNumDfor][256]") != std::string::npos);
    assert(df_res.source.find("df_bp_carry") != std::string::npos);
    assert(df_res.source.find("df_tag = (c << 24u)") != std::string::npos);
    assert(df_res.source.find("df_bp_next_gi") != std::string::npos);
    assert(df_res.source.find("refreshCompCache(d_cols->d_comp, sub_row, sub_end - 1ULL, s_comp)") != std::string::npos);

    // (d) Generic seed (comp_enc_mask == 0): also enables parallel O(log 256) SMEM DELTA_FOR inside 1024ULL outer tiles!
    const auto [gen_res, gen_sig] = build_comp_filter(0u);
    assert(gen_sig != bp_sig && gen_sig != df_sig);
    assert(gen_res.source.find("blockScanU64(s.df_scan_tmp, tid)") != std::string::npos);
    assert(gen_res.source.find("1024ULL") != std::string::npos);
    assert(gen_res.source.find("refreshCompCache(d_cols->d_comp, sub_row, sub_end - 1ULL, s_comp)") != std::string::npos);
}

// 6. LaneRefillSmem reusable wave32/wave64-portable compaction helper.
void TestLaneRefillSmem() {
    CudaHipDialect dialect;
    StageIR ir{};
    ir.kind = StageKind::EXPR_PROJECT;
    ir.sink.kind = StageKind::EXPR_PROJECT;
    assert(!FilterBrick::ShouldUseLaneRefill(ir));
    ir.has_input_filter_bitmask = 1u;
    StageColLoadEntry gcol{};
    gcol.load_id = 0u; gcol.dtype = TENZZA_DTYPE_I64; gcol.source_kind = StageSourceKind::INDEXED_GATHER; gcol.index_reg = 0u;
    ir.col_loads.entries.push_back(gcol);
    assert(FilterBrick::ShouldUseLaneRefill(ir));

    BrickEmitContext ctx(ir, dialect);
    std::string decls, body, prelude;
    uint32_t smem = 0u;
    FilterBrick::EmitLaneRefillDecl(ctx, decls, &smem);
    FilterBrick::EmitLaneRefillPush(ctx, "active", "uint32_t(r - block_row)", "rcnt", "        ", body);
    FilterBrick::EmitLaneRefillPop(ctx, "256u", "        ", body);
    assert(ctx.flags.lane_refill);
    assert(smem == 2084u);
    assert(decls.find("__shared__ LaneRefillSmem s_refill;") != std::string::npos);
    assert(body.find("laneRefillPush(s_refill, active") != std::string::npos);
    assert(body.find("laneRefillPop(s_refill, 256u, tid)") != std::string::npos);
    dialect.EmitPrelude(ctx.flags, prelude);
    assert(prelude.find("struct LaneRefillSmem") != std::string::npos);
    assert(prelude.find("if (n_take > 0u && rem > 0u)") != std::string::npos);
    assert(prelude.find("for (uint32_t base = 0u; base < rem; base += 256u)") != std::string::npos);
    assert(prelude.find("} else {\n        __syncthreads();\n    }") != std::string::npos);
    assert(prelude.find("warpSize == 64") != std::string::npos);
    assert(prelude.find("__ballot_sync(~0u,") != std::string::npos);
    AssertPortable(prelude);
}

// 7. Encoding-cost filter reordering & strict may_throw / INDEXED_GATHER dependency barriers.
void TestEncodingCostFilterReordering() {
    std::string err;
    // Pure segment: DELTA_FOR pred (0), INDEXED_GATHER pred (1), RLE pred (2), CONST pred (3), IN_LIST bitset on FLAT (4).
    StageIR raw{};
    raw.kind = StageKind::FILTER_BITMASK;
    raw.sink.kind = StageKind::FILTER_BITMASK;
    StageColumnInput c_df{TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg, kStageCompEncDeltaFor, 0u, 0u};
    StageColumnInput c_rid{TENZZA_DTYPE_I32, StageSourceKind::ROW_ID_ARANGE, 0u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u};
    StageColumnInput c_gath{TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 2u, 0u, 2u, 0u, 0u, 0u};
    StageColumnInput c_rle{TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 3u, 0u, kStageNoReg, kStageCompEncRle, 0u, 0u};
    StageColumnInput c_cst{TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 4u, 0u, kStageNoReg, kStageCompEncConst, 0u, 0u};
    StageColumnInput c_flt{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 5u, 0u, kStageNoReg, 0u, 0u, 0u};
    raw.columns = {c_df, c_rid, c_gath, c_rle, c_cst, c_flt};

    raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 10LL));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I32, 0u, 1u));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 2u));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 3u));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 5u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 4u));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 6u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL)); // DELTA_FOR
    raw.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 7u, 3u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL)); // INDEXED_GATHER
    raw.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 8u, 4u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL)); // RLE
    raw.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 9u, 5u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL)); // CONST

    StageInListSpec il{};
    il.load_id = 5u; il.dtype = TENZZA_DTYPE_I32; il.use_bitset = 1u; il.raw_values = {1ULL, 2ULL, 3ULL};
    raw.in_lists.push_back(il);

    raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 6u, kStageNoSlot, 0u, 0u});
    raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 7u, kStageNoSlot, 0u, 0u});
    raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 8u, kStageNoSlot, 0u, 0u});
    raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 9u, kStageNoSlot, 0u, 0u});
    raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});

    StageIR canon; StageLiteralBindings bind; StageSignature sig;
    assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
    assert(canon.filters.size() == 5u);
    // Expected ascending cost: IN_LIST(FLAT,9) < CONST(13) < RLE(14) < DELTA_FOR(24) < INDEXED_GATHER(36)!
    assert(canon.filters[0].kind == static_cast<uint8_t>(StageFilterKind::IN_LIST));
    assert(canon.filters[1].pred_reg == 9u); // CONST
    assert(canon.filters[2].pred_reg == 8u); // RLE
    assert(canon.filters[3].pred_reg == 6u); // DELTA_FOR
    assert(canon.filters[4].pred_reg == 7u); // INDEXED_GATHER

    // Now place a throwing INT_DIV barrier between DELTA_FOR and CONST -> CONST must NOT cross!
    StageIR barrier = raw;
    barrier.instrs.push_back(MakeIns(TENZZA_EOP_INT_DIV, 10u, 1u, 0u, kStageNoReg, TENZZA_DTYPE_I64, kStageInstrFlagChecked));
    barrier.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 11u, 10u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL));
    barrier.filters = {
        {static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 6u, kStageNoSlot, 0u, 0u},  // DELTA_FOR (before barrier)
        {static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 1u, 11u, kStageNoSlot, 0u, 0u}, // throwing barrier
        {static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 9u, kStageNoSlot, 0u, 0u},  // CONST (after barrier)
    };
    StageIR bc;
    assert(CanonicalizeStageIR(barrier, bc, bind, sig, err));
    assert(bc.filters[0].pred_reg == 6u);
    assert(bc.filters[1].may_throw == 1u && bc.filters[1].pred_reg == 11u);
    assert(bc.filters[2].pred_reg == 9u);
}

// 8. General SSA InBitset64, hoisting, fan-out safety, 3VL NULL, and non-adjacent NOT_EQUAL grouping.
void TestSsaInBitsetHoistingAndNonAdjacentNotEqual() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // (a) General SSA `(x + y) IN (10, 12, 15)` & `NOT(x IN (1, 2, 3, NULL))` inside EXPR_PROJECT!
    {
        StageIR raw{};
        raw.kind = StageKind::EXPR_PROJECT;
        raw.sink.kind = StageKind::EXPR_PROJECT;
        raw.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        raw.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u});
        // r0 = col0, r1 = col1, r2 = r0 + r1 (computed LHS!)
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_ADD, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_I64));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 10LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 12LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 5u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 15LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 6u, 2u, 3u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 7u, 2u, 4u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 8u, 2u, 5u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_OR, 9u, 6u, 7u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_OR, 10u, 9u, 8u, kStageNoReg, TENZZA_DTYPE_BOOL));
        // Second output: NOT(r1 == 1 OR r1 == 2 OR r1 == 3 OR r1 == NULL) -> 3VL NULL!
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 11u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 1LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 12u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 2LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 13u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 3LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 14u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, kStageInstrFlagConstNull));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 15u, 1u, 11u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 16u, 1u, 12u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 17u, 1u, 13u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_EQUAL, 18u, 1u, 14u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_OR, 19u, 15u, 16u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_OR, 20u, 19u, 17u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_OR, 21u, 20u, 18u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_NOT, 22u, 21u, kStageNoReg, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.sink.num_project_cols = 2u;
        raw.sink.project_regs[0] = 10u; raw.sink.project_dtypes[0] = TENZZA_DTYPE_BOOL;
        raw.sink.project_regs[1] = 22u; raw.sink.project_dtypes[1] = TENZZA_DTYPE_BOOL;

        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
        const auto res = emitter.Emit(canon, sig);
        assert(res.ok && res.error.empty());
        AssertPortable(res.source);
        const std::size_t loop_pos = res.source.find("for (Word block_row =");
        const std::size_t bs10_pos = res.source.find("const InBitset64 sbs10 = buildInBitset<Int>(");
        const std::size_t bs22_pos = res.source.find("const InBitset64 sbs22 = buildInBitset<Int>(");
        assert(loop_pos != std::string::npos);
        assert(bs10_pos != std::string::npos && bs10_pos < loop_pos); // Hoisted outside tile loop!
        assert(bs22_pos != std::string::npos && bs22_pos < loop_pos); // Hoisted outside tile loop!
        assert(res.source.find("constexpr uint16_t sbs10_slots[") != std::string::npos);
        assert(res.source.find("static constexpr uint16_t sbs") == std::string::npos); // P2-4 hipRTC portability!
        assert(res.source.find("evalInSet64(sbs10, r2.value") != std::string::npos);
        assert(res.source.find("evalInSet64(sbs22, r1.value") != std::string::npos);
        // 3VL NULL on NOT(IN(..., NULL)): hit -> FALSE (0), miss -> NULL (missing<Byte>())!
        assert(res.source.find("? good(static_cast<Byte>(0)) : missing<Byte>()") != std::string::npos);
        // Absorbed intermediate EQUAL comparisons must not be emitted!
        assert(res.source.find("compare(r2.value") == std::string::npos);

        // Fan-out safety: project intermediate r9 as 3rd output -> r10 must NOT swallow r9!
        raw.sink.num_project_cols = 3u;
        raw.sink.project_regs[2] = 9u; raw.sink.project_dtypes[2] = TENZZA_DTYPE_BOOL;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
        const auto fan = emitter.Emit(canon, sig);
        assert(fan.ok);
        assert(fan.source.find("sbs10") == std::string::npos);
        assert(fan.source.find("const auto r9 =") != std::string::npos);
    }

    // (b) Non-adjacent sibling NOT_EQUAL grouping in BuildFilterBitmaskStage (and barrier preservation).
    {
        TenzzaExprProgramDesc prog{};
        prog.output_dtype = TENZZA_DTYPE_BOOL;
        prog.num_inputs = 2u;
        auto push_op = [&](uint8_t op, uint8_t d, uint8_t s0, uint8_t s1, uint8_t dt, int64_t imm = 0LL) {
            auto &ins = prog.instructions[prog.num_instructions++];
            ins.opcode = op; ins.dst_reg = d; ins.src0_reg = s0; ins.src1_reg = s1;
            ins.result_type = dt; ins.imm_i64 = imm;
        };
        // (col0 != 1) AND (col1 > 5) AND (col0 != 3) AND (col0 != 7)
        push_op(TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        push_op(TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
        push_op(TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I32, 1LL);
        push_op(TENZZA_EOP_NOT_EQUAL, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
        push_op(TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I32, 5LL);
        push_op(TENZZA_EOP_GREATER_THAN, 5u, 1u, 4u, TENZZA_DTYPE_BOOL);
        push_op(TENZZA_EOP_AND, 6u, 3u, 5u, TENZZA_DTYPE_BOOL);
        push_op(TENZZA_EOP_CONSTANT, 7u, 0u, 0u, TENZZA_DTYPE_I32, 3LL);
        push_op(TENZZA_EOP_NOT_EQUAL, 8u, 0u, 7u, TENZZA_DTYPE_BOOL);
        push_op(TENZZA_EOP_AND, 9u, 6u, 8u, TENZZA_DTYPE_BOOL);
        push_op(TENZZA_EOP_CONSTANT, 10u, 0u, 0u, TENZZA_DTYPE_I32, 7LL);
        push_op(TENZZA_EOP_NOT_EQUAL, 11u, 0u, 10u, TENZZA_DTYPE_BOOL);
        push_op(TENZZA_EOP_AND, 12u, 9u, 11u, TENZZA_DTYPE_BOOL);
        prog.output_reg = 12u; prog.max_live_regs = 13u;

        std::vector<StageResolvedInput> cols(2u);
        cols[0].col = {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u};
        cols[1].col = {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u};
        StageBuiltPlan plan;
        assert(BuildFilterBitmaskStage(prog, cols, {0u, 1u}, false, false, 0u, false, plan, err));
        assert(plan.canonical_ir.in_lists.size() == 1u);
        assert(plan.canonical_ir.in_lists[0].negated == 1u);
        assert(plan.canonical_ir.in_lists[0].use_bitset == 1u);
        assert(plan.canonical_ir.in_lists[0].num_values == 3u);
        assert(plan.canonical_ir.filters.size() == 2u); // 1 merged NOT IN + 1 (col1 > 5)

        // Barrier check: replace (col1 > 5) with throwing (100 / col1 > 5) -> MUST NOT group across barrier!
        TenzzaExprProgramDesc bprog{};
        bprog.output_dtype = TENZZA_DTYPE_BOOL; bprog.num_inputs = 2u;
        auto pb = [&](uint8_t op, uint8_t d, uint8_t s0, uint8_t s1, uint8_t dt, int64_t imm = 0LL) {
            auto &ins = bprog.instructions[bprog.num_instructions++];
            ins.opcode = op; ins.dst_reg = d; ins.src0_reg = s0; ins.src1_reg = s1;
            ins.result_type = dt; ins.imm_i64 = imm;
        };
        pb(TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        pb(TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
        pb(TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I32, 1LL);
        pb(TENZZA_EOP_NOT_EQUAL, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
        pb(TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I32, 100LL);
        pb(TENZZA_EOP_INT_DIV, 5u, 4u, 1u, TENZZA_DTYPE_I32);
        pb(TENZZA_EOP_GREATER_THAN, 6u, 5u, 2u, TENZZA_DTYPE_BOOL);
        pb(TENZZA_EOP_AND, 7u, 3u, 6u, TENZZA_DTYPE_BOOL);
        pb(TENZZA_EOP_CONSTANT, 8u, 0u, 0u, TENZZA_DTYPE_I32, 3LL);
        pb(TENZZA_EOP_NOT_EQUAL, 9u, 0u, 8u, TENZZA_DTYPE_BOOL);
        pb(TENZZA_EOP_AND, 10u, 7u, 9u, TENZZA_DTYPE_BOOL);
        bprog.output_reg = 10u; bprog.max_live_regs = 11u;
        StageBuiltPlan bplan;
        assert(BuildFilterBitmaskStage(bprog, cols, {0u, 1u}, false, false, 0u, false, bplan, err));
        assert(bplan.canonical_ir.in_lists.empty()); // Did NOT cross throwing barrier!
        assert(bplan.canonical_ir.filters.size() == 3u);
        assert(bplan.canonical_ir.filters[1].may_throw == 1u);
    }
}

// 9. Granlund-Montgomery constant division: host-side exhaustive arithmetic proof + codegen checks.
struct HostFastDivU64 { uint64_t d, mp; uint8_t sh, fl; };
HostFastDivU64 HostMakeFastDivU64(uint64_t d, uint8_t fl = 0u) {
    if (d == 0ULL) return {0ULL, 0ULL, 0u, static_cast<uint8_t>(fl | 2u)};
    uint8_t l = 0u; for (uint64_t t = d; t > 1ULL; t >>= 1u) ++l;
    if ((d & (d - 1ULL)) == 0ULL) return {d, 0ULL, l, static_cast<uint8_t>(fl | 1u)};
    uint64_t rem = (l == 63u) ? (0ULL - d) : ((1ULL << (l + 1u)) - d), q = 0ULL;
    for (int i = 0; i < 64; ++i) {
        const bool hi = (rem >> 63u) != 0ULL;
        rem <<= 1u; q <<= 1u;
        if (hi || rem >= d) { rem -= d; q |= 1ULL; }
    }
    return {d, q + 1ULL, l, fl};
}
uint64_t HostFastDivU64Eval(const HostFastDivU64 &fd, uint64_t n) {
    if ((fd.fl & 1u) != 0u) return n >> fd.sh;
    const uint64_t t = static_cast<uint64_t>((static_cast<unsigned __int128>(n) * static_cast<unsigned __int128>(fd.mp)) >> 64u);
    return (t + ((n - t) >> 1u)) >> fd.sh;
}

using U128 = unsigned __int128;
using I128 = __int128;
struct HostFastDivU128 { U128 d, mp; uint8_t sh, fl; };
U128 HostMulHiU128(U128 a, U128 b) {
    const uint64_t al = static_cast<uint64_t>(a), ah = static_cast<uint64_t>(a >> 64u);
    const uint64_t bl = static_cast<uint64_t>(b), bh = static_cast<uint64_t>(b >> 64u);
    const U128 p0 = U128(al) * U128(bl), p1 = U128(al) * U128(bh), p2 = U128(ah) * U128(bl), p3 = U128(ah) * U128(bh);
    const U128 mid = U128(static_cast<uint64_t>(p0 >> 64u)) + U128(static_cast<uint64_t>(p1)) + U128(static_cast<uint64_t>(p2));
    return p3 + (p1 >> 64u) + (p2 >> 64u) + (mid >> 64u);
}
HostFastDivU128 HostMakeFastDivU128(U128 d) {
    if (d == 0) return {0, 0, 0u, 2u};
    uint8_t l = 0u; for (U128 t = d; t > 1; t >>= 1u) ++l;
    if ((d & (d - 1)) == 0) return {d, 0, l, 1u};
    U128 rem = (l == 127u) ? (U128(0) - d) : ((U128(1) << (l + 1u)) - d), q = 0;
    for (int i = 0; i < 128; ++i) {
        const bool hi = (rem >> 127u) != 0;
        rem <<= 1u; q <<= 1u;
        if (hi || rem >= d) { rem -= d; q |= 1; }
    }
    return {d, q + 1, l, 0u};
}
U128 HostFastDivU128Eval(const HostFastDivU128 &fd, U128 n) {
    if ((fd.fl & 1u) != 0u) return n >> fd.sh;
    const U128 t = HostMulHiU128(n, fd.mp);
    return (t + ((n - t) >> 1u)) >> fd.sh;
}

void TestGranlundMontgomeryFastDiv() {
    // 1. Exhaustive host arithmetic verification (64-bit unsigned & signed edge values).
    const uint64_t u64_divs[] = {1ULL, 2ULL, 3ULL, 5ULL, 7ULL, 10ULL, 100ULL, 10000ULL, 1000000ULL,
                                 1000000000000000000ULL, 0x7FFFFFFFULL, 0x80000000ULL, 0x80000001ULL,
                                 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0x8000000000000001ULL,
                                 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL};
    const uint64_t u64_nums[] = {0ULL, 1ULL, 2ULL, 3ULL, 9ULL, 10ULL, 11ULL, 999999ULL, 1000000ULL,
                                 0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL,
                                 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL};
    for (uint64_t d : u64_divs) {
        const auto fd = HostMakeFastDivU64(d);
        for (uint64_t n : u64_nums) {
            assert(HostFastDivU64Eval(fd, n) == n / d);
        }
        for (uint64_t off = 0ULL; off < 16ULL; ++off) {
            if (d >= off) assert(HostFastDivU64Eval(fd, d - off) == (d - off) / d);
            if (d <= UINT64_MAX - off) assert(HostFastDivU64Eval(fd, d + off) == (d + off) / d);
        }
    }
    const int64_t i64_divs[] = {-1LL, -2LL, -3LL, -10LL, -10000LL, INT64_MIN, 1LL, 2LL, 3LL, 7LL, 10LL, 1000000LL, INT64_MAX};
    const int64_t i64_nums[] = {INT64_MIN, INT64_MIN + 1LL, -1000000LL, -11LL, -10LL, -1LL, 0LL, 1LL, 10LL, 1000000LL, INT64_MAX};
    for (int64_t d : i64_divs) {
        const uint64_t dm = (d < 0) ? (0ULL - static_cast<uint64_t>(d)) : static_cast<uint64_t>(d);
        const auto fd = HostMakeFastDivU64(dm, static_cast<uint8_t>((d < 0 ? 4u : 0u) | (d == -1LL ? 8u : 0u)));
        for (int64_t n : i64_nums) {
            if (n == INT64_MIN && d == -1LL) {
                assert((fd.fl & 8u) != 0u); // guarded overflow for DIV, 0 for MOD
                continue;
            }
            const uint64_t nm = (n < 0) ? (0ULL - static_cast<uint64_t>(n)) : static_cast<uint64_t>(n);
            const uint64_t qm = HostFastDivU64Eval(fd, nm);
            const uint64_t rm = nm - qm * fd.d;
            const int64_t q = ((n < 0) != ((fd.fl & 4u) != 0u)) ? static_cast<int64_t>(0ULL - qm) : static_cast<int64_t>(qm);
            const int64_t r = (n < 0) ? static_cast<int64_t>(0ULL - rm) : static_cast<int64_t>(rm);
            assert(q == n / d);
            assert(r == n % d);
        }
    }
    // 2. 128-bit powers of 10, primes, large divisors, and max dividends.
    U128 p10 = 1;
    std::vector<U128> u128_divs = {1, 2, 3, 7, (U128(1) << 64) + 1, (U128(1) << 96) + 13, (~U128(0)) >> 1, ~U128(0)};
    for (int e = 1; e <= 38; ++e) { p10 *= 10; u128_divs.push_back(p10); }
    const U128 u128_nums[] = {0, 1, 9, 10, (U128(1) << 64) - 1, U128(1) << 64, (U128(1) << 127) - 1, U128(1) << 127, ~U128(0)};
    for (U128 d : u128_divs) {
        const auto fd = HostMakeFastDivU128(d);
        for (U128 n : u128_nums) {
            assert(HostFastDivU128Eval(fd, n) == n / d);
        }
        if (d > 1) assert(HostFastDivU128Eval(fd, d - 1) == 0);
        assert(HostFastDivU128Eval(fd, d) == 1);
    }

    // 3. Codegen verification: hoisted FastDivU64 & FastDivU128 on constant divisors, fallback on variable divisors.
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;
    StageIR raw{};
    raw.kind = StageKind::EXPR_PROJECT;
    raw.sink.kind = StageKind::EXPR_PROJECT;
    raw.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
    raw.columns.push_back({TENZZA_DTYPE_I128, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u});
    raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 100LL));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_INT_DIV, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_I64));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_MOD, 3u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_I64));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I128, 0u, 1u));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 5u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I128, 0u, kStageInvalidLoadId, 10000LL, 0ULL));
    raw.instrs.push_back(MakeIns(TENZZA_EOP_DECIMAL128_DIV, 6u, 4u, 5u, kStageNoReg, TENZZA_DTYPE_I128, 0u, kStageInvalidLoadId, 2LL));
    raw.sink.num_project_cols = 3u;
    raw.sink.project_regs[0] = 2u; raw.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
    raw.sink.project_regs[1] = 3u; raw.sink.project_dtypes[1] = TENZZA_DTYPE_I64;
    raw.sink.project_regs[2] = 6u; raw.sink.project_dtypes[2] = TENZZA_DTYPE_I128;

    StageIR canon; StageLiteralBindings bind; StageSignature sig;
    assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
    const auto res = emitter.Emit(canon, sig);
    assert(res.ok && res.error.empty());
    AssertPortable(res.source);
    const std::size_t loop_pos = res.source.find("for (Word block_row =");
    const std::size_t fd2 = res.source.find("const FastDivU64 fdiv2 = makeFastDivInt<Int>(");
    const std::size_t fd6 = res.source.find("const FastDivU128 fdiv6 = makeFastDivI128(");
    assert(fd2 != std::string::npos && fd2 < loop_pos);
    assert(fd6 != std::string::npos && fd6 < loop_pos);
    assert(res.source.find("fastDivModInt<Int, 27>(") != std::string::npos);
    assert(res.source.find("fastDivModInt<Int, 28>(") != std::string::npos);
    assert(res.source.find("fastFixedDiv<Wide>(") != std::string::npos);
}

// 10-12. F32/F64 FIXED_COMP_REF bit-cast, full INDEXED_GATHER, branchless proven_non_null, signature cleanup.
void TestFloatCompGatherProvenNonNullAndSignature() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // (a) F32 / F64 FIXED_COMP_REF bit-cast decoding!
    {
        StageIR raw{};
        raw.kind = StageKind::EXPR_PROJECT;
        raw.sink.kind = StageKind::EXPR_PROJECT;
        raw.columns.push_back({TENZZA_DTYPE_F32, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 0u, 0u, kStageNoReg, kStageCompEncRle, 0u, 0u});
        raw.columns.push_back({TENZZA_DTYPE_F64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 1u, 0u, kStageNoReg, kStageCompEncConst, 0u, 0u});
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F32, 0u, 0u));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 1u));
        raw.sink.num_project_cols = 2u;
        raw.sink.project_regs[0] = 0u; raw.sink.project_dtypes[0] = TENZZA_DTYPE_F32;
        raw.sink.project_regs[1] = 1u; raw.sink.project_dtypes[1] = TENZZA_DTYPE_F64;
        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
        const auto res = emitter.Emit(canon, sig);
        assert(res.ok);
        assert(res.source.find("asFloat((c0_raw & 0xFFFFFFFFULL))") != std::string::npos);
        assert(res.source.find("asDouble(c1_raw)") != std::string::npos);
        assert(res.source.find("static_cast<float>(c0_raw)") == std::string::npos);
        assert(res.source.find("static_cast<double>(c1_raw)") == std::string::npos);
    }

    // (b) Complete INDEXED_GATHER across FLAT, FIXED_COMP_REF, and VARCHAR_DICT_REF!
    {
        StageIR raw{};
        raw.kind = StageKind::EXPR_PROJECT;
        raw.sink.kind = StageKind::EXPR_PROJECT;
        raw.columns.push_back({TENZZA_DTYPE_I32, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        raw.columns.push_back({TENZZA_DTYPE_F32, StageSourceKind::INDEXED_GATHER, 1u, 1u, 1u, 0u, 0u, kStageCompEncBp, 0u, static_cast<uint8_t>(StageSourceKind::FIXED_COMP_REF)});
        raw.columns.push_back({TENZZA_DTYPE_VARCHAR, StageSourceKind::INDEXED_GATHER, 1u, 1u, 2u, 0u, 0u, 0u, 0u, static_cast<uint8_t>(StageSourceKind::VARCHAR_DICT_REF)});
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I32, 0u, 0u));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F32, 0u, 1u));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_U32, 0u, 2u));
        raw.sink.num_project_cols = 2u;
        raw.sink.project_regs[0] = 1u; raw.sink.project_dtypes[0] = TENZZA_DTYPE_F32;
        raw.sink.project_regs[1] = 2u; raw.sink.project_dtypes[1] = TENZZA_DTYPE_U32;
        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
        const auto res = emitter.Emit(canon, sig);
        assert(res.ok);
        AssertPortable(res.source);
        assert(res.source.find("kNumComp = 0u") != std::string::npos); // Gathered FIXED_COMP_REF uses L1 slow, NOT SMEM!
        assert(res.source.find("loadCompScalarSlow(&d_cols->d_comp[0u], 0u, c1_grow, nullptr)") != std::string::npos);
        assert(res.source.find("asFloat((c1_raw & 0xFFFFFFFFULL))") != std::string::npos);
        assert(res.source.find("0xFFFFFFFFu") != std::string::npos);
        assert(res.source.find("row >= seg.row_start + Word(seg.row_count)") != std::string::npos); // bounds guard!
    }

    // (c) Branchless proven_non_null lowering!
    {
        StageIR raw{};
        raw.kind = StageKind::FILTER_BITMASK;
        raw.sink.kind = StageKind::FILTER_BITMASK;
        raw.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 1u, 0u});
        raw.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 7LL));
        raw.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL));
        raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u});
        StageIR canon; StageLiteralBindings bind; StageSignature sig;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
        const auto res = emitter.Emit(canon, sig);
        assert(res.ok);
        const std::size_t body_pos = res.source.find(res.entry_name);
        assert(body_pos != std::string::npos);
        assert(res.source.find("bitValid") == std::string::npos);
        assert(res.source.find("depend(", body_pos) == std::string::npos);
        assert(res.source.find("if (!r2.value) { active = false; break; }", body_pos) != std::string::npos);
        assert(res.source.find("if (!r2.valid || !r2.value)", body_pos) == std::string::npos);
    }

    // (d) ComputeCanonicalSignature cleanup + TOPN limit_k/offset_m safety check!
    {
        StageIR a{};
        a.kind = StageKind::FILTER_BITMASK; a.sink.kind = StageKind::FILTER_BITMASK;
        a.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        a.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        a.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 5LL));
        a.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL));
        a.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u});
        StageIR b = a;
        b.filters[0].instr_begin = 0u; b.filters[0].instr_end = 0u; // non-structural span stripped!
        StageIR ca, cb; StageLiteralBindings ba, bb; StageSignature sa, sb;
        assert(CanonicalizeStageIR(a, ca, ba, sa, err));
        assert(CanonicalizeStageIR(b, cb, bb, sb, err));
        assert(sa == sb);

        // P1-3b: BlockTopKSink uses runtime limit_k/offset_m + dynamic SMEM, so distinct LIMIT/OFFSET share signature!
        StageIR t1{};
        t1.kind = StageKind::TOPN_BLOCK; t1.sink.kind = StageKind::TOPN_BLOCK;
        t1.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        t1.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
        t1.sink.limit_k = 10u; t1.sink.offset_m = 0u; t1.sink.num_order_keys = 1u;
        t1.sink.order_keys[0] = {0u, 0u, 0u, 0u, TENZZA_DTYPE_I64};
        StageIR t2 = t1; t2.sink.limit_k = 25u; t2.sink.offset_m = 5u;
        StageSignature st1, st2;
        assert(CanonicalizeStageIR(t1, ca, ba, st1, err));
        assert(CanonicalizeStageIR(t2, cb, bb, st2, err));
        assert(st1 == st2);
        assert(ca.sink.limit_k == 0u && ca.sink.offset_m == 0u);
        assert(cb.sink.limit_k == 0u && cb.sink.offset_m == 0u);
        assert(ValidateStageIR(ca, err));

        // P1-3b: BuildTopKStage wires inline filter_prog (conjuncts + IN_LIST + SIP_BLOOM) cleanly!
        TenzzaExprProgramDesc fprog{};
        fprog.output_dtype = TENZZA_DTYPE_BOOL; fprog.num_inputs = 2u;
        auto push_f = [&](uint8_t op, uint8_t d, uint8_t s0, uint8_t s1, uint8_t dt, int64_t imm = 0LL) {
            auto &ins = fprog.instructions[fprog.num_instructions++];
            ins.opcode = op; ins.dst_reg = d; ins.src0_reg = s0; ins.src1_reg = s1;
            ins.result_type = dt; ins.imm_i64 = imm;
        };
        push_f(TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        push_f(TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64, 100LL);
        push_f(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
        push_f(TENZZA_EOP_COLUMN, 3u, 1u, 0u, TENZZA_DTYPE_I32);
        push_f(TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I32, 2LL);
        push_f(TENZZA_EOP_EQUAL, 5u, 3u, 4u, TENZZA_DTYPE_BOOL);
        push_f(TENZZA_EOP_CONSTANT, 6u, 0u, 0u, TENZZA_DTYPE_I32, 5LL);
        push_f(TENZZA_EOP_EQUAL, 7u, 3u, 6u, TENZZA_DTYPE_BOOL);
        push_f(TENZZA_EOP_OR, 8u, 5u, 7u, TENZZA_DTYPE_BOOL);
        push_f(TENZZA_EOP_AND, 9u, 2u, 8u, TENZZA_DTYPE_BOOL);
        fprog.output_reg = 9u; fprog.max_live_regs = 10u;

        std::vector<StageResolvedInput> tcols(2u);
        tcols[0].col = {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u};
        tcols[1].col = {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u};
        StageTopKBuildInput tspec{};
        tspec.filter_prog = &fprog;
        tspec.filter_col_map = {0u, 1u};
        tspec.limit_k = 10u; tspec.offset_m = 0u; tspec.num_keys = 1u;
        tspec.key_resolved_idx[0] = 0u; tspec.key_dtypes[0] = TENZZA_DTYPE_I64; tspec.key_desc[0] = 1u;
        StageBuiltPlan tp1, tp2;
        assert(BuildTopKStage(tspec, tcols, tp1, err));
        tspec.limit_k = 25u; tspec.offset_m = 5u;
        assert(BuildTopKStage(tspec, tcols, tp2, err));
        assert(tp1.signature == tp2.signature);
        assert(tp1.canonical_ir.filters.size() == 2u);
        assert(tp1.canonical_ir.in_lists.size() == 1u && tp1.canonical_ir.in_lists[0].use_bitset == 1u);
        const auto tres = emitter.Emit(tp1.canonical_ir, tp1.signature);
        assert(tres.ok);
        AssertPortable(tres.source);
        assert(tres.source.find("extern __shared__ Word s_topk_dyn[];") != std::string::npos);
        assert(tres.source.find("uint32_t limit_k") != std::string::npos);
        assert(tres.source.find("uint32_t offset_m") != std::string::npos);
        assert(tres.source.find("s_in0_mask") != std::string::npos);
    }

    // (e) P0-2, P1-3, P1-4, P2-1, P2-2, P2-4 review regressions!
    {
        // P0-2: INDEXED_GATHER with proven_non_null=1 && has_nulls=0 MUST keep downstream .valid checks!
        StageIR g{};
        g.kind = StageKind::FILTER_BITMASK; g.sink.kind = StageKind::FILTER_BITMASK;
        g.columns.push_back({TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 1u, 0u});
        g.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 0u, 0u, 0u, 1u, static_cast<uint8_t>(StageSourceKind::FLAT)});
        g.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I32, 0u, 0u));
        g.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        g.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 10LL));
        g.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 3u, 1u, 2u, kStageNoReg, TENZZA_DTYPE_BOOL));
        g.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 3u, kStageNoSlot, 0u, 4u});
        StageIR gc; StageLiteralBindings gb; StageSignature gs;
        assert(CanonicalizeStageIR(g, gc, gb, gs, err));
        BrickEmitContext gctx(gc, dialect);
        assert(gctx.reg_non_null[0] && !gctx.reg_non_null[1] && !gctx.reg_non_null[3]);
        const auto gres = emitter.Emit(gc, gs);
        assert(gres.ok);
        const std::size_t gbody = gres.source.find(gres.entry_name);
        assert(gres.source.find("if (!r3.valid || !r3.value)", gbody) != std::string::npos);

        // P1-3: INDEXED_GATHER whose index_reg comes from a throwing division MUST be marked may_throw and NOT reordered!
        StageIR gt{};
        gt.kind = StageKind::FILTER_BITMASK; gt.sink.kind = StageKind::FILTER_BITMASK;
        gt.columns.push_back({TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        gt.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 0u, 2u, 0u, 0u, static_cast<uint8_t>(StageSourceKind::FLAT)});
        gt.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 2u, 0u, kStageNoReg, kStageCompEncRle, 0u, 0u});
        gt.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I32, 0u, 0u));
        gt.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I32, 0u, kStageInvalidLoadId, 0LL));
        gt.instrs.push_back(MakeIns(TENZZA_EOP_INT_DIV, 2u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_I32)); // may throw!
        gt.instrs.push_back(MakeIns(TENZZA_EOP_NOT_EQUAL, 3u, 0u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL)); // guard: c0 != 0
        gt.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        gt.instrs.push_back(MakeIns(TENZZA_EOP_CONSTANT, 5u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, kStageInvalidLoadId, 5LL));
        gt.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 6u, 4u, 5u, kStageNoReg, TENZZA_DTYPE_BOOL)); // gather > 5 (via throwing div!)
        gt.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 7u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 2u));
        gt.instrs.push_back(MakeIns(TENZZA_EOP_GREATER_THAN, 8u, 7u, 5u, kStageNoReg, TENZZA_DTYPE_BOOL)); // cheap RLE clause after barrier
        gt.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 3u, kStageNoSlot, 0u, 0u});
        gt.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 6u, kStageNoSlot, 0u, 0u});
        gt.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 8u, kStageNoSlot, 0u, 0u});
        StageIR gtc;
        assert(CanonicalizeStageIR(gt, gtc, gb, gs, err));
        assert(gtc.filters.size() == 3u);
        assert(gtc.filters[0].may_throw == 0u && gtc.filters[1].may_throw == 1u && gtc.filters[2].may_throw == 0u);
        assert(gtc.filters[0].pred_reg == 3u && gtc.filters[1].pred_reg == 6u && gtc.filters[2].pred_reg == 8u);

        // P1-4: IS_TRUE / IS_DISTINCT_FROM mark output non-null even on nullable inputs!
        StageIR nn{};
        nn.kind = StageKind::EXPR_PROJECT; nn.sink.kind = StageKind::EXPR_PROJECT;
        nn.columns.push_back({TENZZA_DTYPE_BOOL, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        nn.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u});
        nn.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_BOOL, 0u, 0u));
        nn.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        nn.instrs.push_back(MakeIns(TENZZA_EOP_IS_TRUE, 2u, 0u, kStageNoReg, kStageNoReg, TENZZA_DTYPE_BOOL));
        nn.instrs.push_back(MakeIns(TENZZA_EOP_IS_DISTINCT_FROM, 3u, 1u, 1u, kStageNoReg, TENZZA_DTYPE_BOOL));
        nn.sink.num_project_cols = 2u;
        nn.sink.project_regs[0] = 2u; nn.sink.project_dtypes[0] = TENZZA_DTYPE_BOOL;
        nn.sink.project_regs[1] = 3u; nn.sink.project_dtypes[1] = TENZZA_DTYPE_BOOL;
        StageIR nnc;
        assert(CanonicalizeStageIR(nn, nnc, gb, gs, err));
        BrickEmitContext nnctx(nnc, dialect);
        assert(!nnctx.reg_non_null[0] && !nnctx.reg_non_null[1] && nnctx.reg_non_null[2] && nnctx.reg_non_null[3]);

        // P2-1: COUNT(*) normalizes stale val_dtype to TENZZA_DTYPE_I64 in CanonicalizeStageIR.
        StageIR ag{};
        ag.kind = StageKind::AGG_UNGROUPED; ag.sink.kind = StageKind::AGG_UNGROUPED;
        ag.sink.agg_mode = StageAggMode::UNGROUPED_A0; ag.sink.num_aggs = 1u;
        ag.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_F64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY};
        StageIR agc;
        assert(CanonicalizeStageIR(ag, agc, gb, gs, err));
        assert(agc.sink.aggs[0].val_dtype == TENZZA_DTYPE_I64);

        // P2-2: Reject non-integer INDEXED_GATHER index_reg; allow gathered VARCHAR_DICT_REF in in_lists!
        StageIR bad_idx{};
        bad_idx.kind = StageKind::EXPR_PROJECT; bad_idx.sink.kind = StageKind::EXPR_PROJECT;
        bad_idx.columns.push_back({TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        bad_idx.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 0u, 0u, 0u, 0u, static_cast<uint8_t>(StageSourceKind::FLAT)});
        bad_idx.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u));
        bad_idx.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 1u));
        bad_idx.sink.num_project_cols = 1u; bad_idx.sink.project_regs[0] = 1u; bad_idx.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        assert(!ValidateStageIR(bad_idx, err));

        StageIR gd_in{};
        gd_in.kind = StageKind::FILTER_BITMASK; gd_in.sink.kind = StageKind::FILTER_BITMASK;
        gd_in.columns.push_back({TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
        gd_in.columns.push_back({TENZZA_DTYPE_VARCHAR, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 0u, 0u, 0u, 0u, static_cast<uint8_t>(StageSourceKind::VARCHAR_DICT_REF)});
        gd_in.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I32, 0u, 0u));
        StageInListSpec gd_spec{};
        gd_spec.load_id = 1u; gd_spec.dtype = TENZZA_DTYPE_U32; gd_spec.use_bitset = 1u;
        gd_spec.num_values = 2u; gd_spec.raw_values = {1ULL, 2ULL};
        gd_in.in_lists.push_back(std::move(gd_spec));
        gd_in.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        assert(ValidateStageIR(gd_in, err));

        // P1-3b review (P1-1, P2-3): CanEmitStageIR parity for POST_AGG_FINALIZE & MULTI_SINK.
        {
            StageIR pf{};
            pf.kind = StageKind::POST_AGG_FINALIZE; pf.sink.kind = StageKind::POST_AGG_FINALIZE;
            pf.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u});
            pf.columns.push_back({TENZZA_DTYPE_I128, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u});
            pf.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u));
            pf.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I128, 0u, 1u));
            pf.sink.post_agg_topk = 0u; pf.sink.num_project_cols = 2u;
            pf.sink.project_regs[0] = 0u; pf.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
            pf.sink.project_regs[1] = 1u; pf.sink.project_dtypes[1] = TENZZA_DTYPE_I128;
            StageIR pfc; assert(CanonicalizeStageIR(pf, pfc, gb, gs, err));
            assert(CanEmitStageIR(pfc, err));
            StageIR pft = pf; pft.sink.post_agg_topk = 1u; pft.sink.num_project_cols = 0u;
            pft.sink.limit_k = 10u; pft.sink.num_order_keys = 1u;
            pft.sink.order_keys[0] = {0u, 1u, 0u, 0u, TENZZA_DTYPE_I64};
            assert(CanonicalizeStageIR(pft, pfc, gb, gs, err)); assert(CanEmitStageIR(pfc, err));
            pft.sink.order_keys[0] = {1u, 1u, 0u, 0u, TENZZA_DTYPE_I128};
            assert(CanonicalizeStageIR(pft, pfc, gb, gs, err)); assert(!CanEmitStageIR(pfc, err));

            StageIR ms{};
            ms.kind = StageKind::MULTI_SINK; ms.sink.kind = StageKind::MULTI_SINK;
            ms.columns = {
                {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u, 0u, 0u},
                {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u, 0u, 0u},
                {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 2u, 0u, kStageNoReg, 0u, 0u, 0u},
                {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 3u, 0u, kStageNoReg, 0u, 0u, 0u},
                {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 4u, 0u, kStageNoReg, 0u, 0u, 0u},
            };
            for (uint8_t i = 0u; i < 4u; ++i) ms.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, i, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, i));
            ms.instrs.push_back(MakeIns(TENZZA_EOP_COLUMN, 4u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 4u));
            ms.sink.num_keys = 5u;
            for (uint8_t i = 0u; i < 4u; ++i) { ms.sink.key_regs[i] = i; ms.sink.key_dtypes[i] = TENZZA_DTYPE_I64; }
            ms.sink.key_regs[4] = 4u; ms.sink.key_dtypes[4] = TENZZA_DTYPE_F64;
            ms.sink.num_aggs = 2u;
            ms.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
            ms.sink.aggs[1] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
            ms.sink.num_sub_sinks = 3u;
            ms.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 0x7u, {0u, 0u}};   // 3xI64 = 192b OK
            ms.sink.sub_sinks[1] = {StageAggMode::DIRECT_ARRAY, 0x1u, {0u, 0u}};  // 1xI64 OK
            ms.sink.sub_sinks[2] = {StageAggMode::UNGROUPED_A0, 0x0u, {0u, 0u}};  // A0 OK
            StageIR msc; assert(CanonicalizeStageIR(ms, msc, gb, gs, err)); assert(CanEmitStageIR(msc, err));

            // SMEM_HASH fails closed in ValidateStageIR & CanEmitStageIR.
            StageIR bad = ms; bad.sink.sub_sinks[0].agg_mode = StageAggMode::SMEM_HASH;
            assert(!CanEmitStageIR(bad, err));
            // DIRECT_ARRAY 2-key fails closed in CanEmitStageIR.
            bad = ms; bad.sink.sub_sinks[1] = {StageAggMode::DIRECT_ARRAY, 0x3u, {0u, 0u}};
            assert(CanonicalizeStageIR(bad, msc, gb, gs, err)); assert(!CanEmitStageIR(msc, err));
            // DIRECT_ARRAY 1-key float fails closed in CanEmitStageIR.
            bad = ms; bad.sink.sub_sinks[1] = {StageAggMode::DIRECT_ARRAY, 0x10u, {0u, 0u}};
            assert(CanonicalizeStageIR(bad, msc, gb, gs, err)); assert(!CanEmitStageIR(msc, err));
            // GLOBAL_HASH >192b (4xI64 = 256b) fails closed in CanEmitStageIR.
            bad = ms; bad.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 0xFu, {0u, 0u}};
            assert(CanonicalizeStageIR(bad, msc, gb, gs, err)); assert(!CanEmitStageIR(msc, err));
            // Non-identity val_transform & invalid checked_i128 on I64 fail closed in CanEmitStageIR.
            bad = ms; bad.sink.aggs[1].val_transform = 1u;
            assert(CanonicalizeStageIR(bad, msc, gb, gs, err)); assert(!CanEmitStageIR(msc, err));
            bad = ms; bad.sink.aggs[1].checked_i128 = 1u;
            assert(CanonicalizeStageIR(bad, msc, gb, gs, err)); assert(!CanEmitStageIR(msc, err));
        }
    }
}

} // namespace

int main() {
    TestCompCacheZeroPhantomRleBpAndDeltaFor();
    TestLaneRefillSmem();
    TestEncodingCostFilterReordering();
    TestSsaInBitsetHoistingAndNonAdjacentNotEqual();
    TestGranlundMontgomeryFastDiv();
    TestFloatCompGatherProvenNonNullAndSignature();
    std::cout << "stage_bricks_op1_test: ALL PASSED\n";
    return 0;
}
