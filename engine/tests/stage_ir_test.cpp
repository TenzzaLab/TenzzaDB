// SPDX-License-Identifier: Apache-2.0
// Pure host C++20 unit test suite for StageIR, ColLoadTable deduplication,
// canonicalization & 128-bit structural hashing, jit_disk_cache + read-only seed
// cache isolation (B5), and unified async/sync StageModuleCache.

#include "expr/expr_cast_spec.hpp"
#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/dialect_ops.hpp"
#include "expr/jit_codegen/jit_disk_cache.hpp"
#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
#include "expr/jit_codegen/stage_cache.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "runtime/workspace_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static_assert(TENZZA_EXPR_FLAG_USES_INT128 == (1u << 0));
static_assert(TENZZA_EXPR_FLAG_PRODUCES_VARCHAR == (1u << 1));
static_assert(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS == (1u << 2));
static_assert((TENZZA_EXPR_FLAG_USES_INT128 & TENZZA_EXPR_FLAG_PRODUCES_VARCHAR) == 0u);
static_assert((TENZZA_EXPR_FLAG_USES_INT128 & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) == 0u);
static_assert((TENZZA_EXPR_FLAG_PRODUCES_VARCHAR & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) == 0u);
static_assert(sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES);
static_assert(offsetof(TenzzaExprProgramDesc, instructions) == 336u);

namespace {

using namespace tenzza::jit;

// Helper to save/restore an environment variable without using forbidden SC-02 struct names.
class EnvVarRestorer {
public:
    explicit EnvVarRestorer(const char *name) : name_(name) {
        const char *cur = std::getenv(name_);
        if (cur != nullptr) {
            had_prev_ = true;
            prev_ = cur;
        }
    }
    ~EnvVarRestorer() {
        if (had_prev_) {
            (void)::setenv(name_, prev_.c_str(), 1);
        } else {
            (void)::unsetenv(name_);
        }
    }
    EnvVarRestorer(const EnvVarRestorer &) = delete;
    EnvVarRestorer &operator=(const EnvVarRestorer &) = delete;

private:
    const char *name_;
    bool had_prev_ = false;
    std::string prev_;
};

TenzzaColumnView MakeFlatCol(int32_t dtype, uint8_t has_nulls = 0u) {
    TenzzaColumnView col{};
    col.dtype = dtype;
    col.storage_kind = TENZZA_STORAGE_FLAT;
    col.has_nulls = has_nulls;
    col.row_count = 1024ULL;
    return col;
}

TenzzaExprProgramDesc MakeSimpleAddProgram(int64_t imm_val, uint8_t col_idx = 0u) {
    TenzzaExprProgramDesc prog{};
    prog.num_instructions = 3u;
    prog.output_reg = 0u; // Intentional register overwrite (r0 = col, r1 = const, r0 = r0 + r1)
    prog.output_dtype = TENZZA_DTYPE_I64;
    prog.num_inputs = static_cast<uint8_t>(col_idx + 1u);
    prog.max_live_regs = 2u;

    prog.instructions[0] = {TENZZA_EOP_COLUMN, 0u, col_idx, kStageNoReg, kStageNoReg,
                            TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
    prog.instructions[1] = {TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
                            TENZZA_DTYPE_I64, 0u, 0u, imm_val, 0ULL};
    prog.instructions[2] = {TENZZA_EOP_ADD, 0u, 0u, 1u, kStageNoReg,
                            TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
    return prog;
}

void TestStageCachePrefixes() {
    assert(std::strcmp(StageCachePrefix(StageKind::EXPR_PROJECT), "e5expr_") == 0);
    assert(std::strcmp(StageCachePrefix(StageKind::FILTER_BITMASK), "e5filt_") == 0);
    assert(std::strcmp(StageCachePrefix(StageKind::AGG_UNGROUPED), "e5agg_") == 0);
    assert(std::strcmp(StageCachePrefix(StageKind::AGG_GROUPED), "e5agg_") == 0);
    assert(std::strcmp(StageCachePrefix(StageKind::TOPN_BLOCK), "e5topn_") == 0);
    assert(std::strcmp(StageCachePrefix(StageKind::RADIX_SCATTER), "e5scat_") == 0);
}

void TestLowerAndCanonicalizeLiteralInvariance() {
    TenzzaColumnView inputs1[1] = {MakeFlatCol(TENZZA_DTYPE_I64, 0u)};
    TenzzaColumnView inputs2[4] = {
        MakeFlatCol(TENZZA_DTYPE_F64, 0u),
        MakeFlatCol(TENZZA_DTYPE_I32, 0u),
        MakeFlatCol(TENZZA_DTYPE_I64, 0u),
        MakeFlatCol(TENZZA_DTYPE_I64, 0u),
    };
    inputs2[2].store_table_hash = 99999ULL;
    inputs2[2].store_col_idx = 7u;

    const auto prog1 = MakeSimpleAddProgram(42LL, 0u);
    const auto prog2 = MakeSimpleAddProgram(-123456789LL, 2u);

    StageIR raw1, raw2, canon1, canon2;
    StageLiteralBindings raw_lit1, raw_lit2, bind1, bind2;
    StageSignature sig1, sig2;
    std::string err;

    assert(LowerExprProgramToStageIR(prog1, inputs1, 1u, TENZZA_DTYPE_I64, raw1, raw_lit1, err));
    assert(LowerExprProgramToStageIR(prog2, inputs2, 4u, TENZZA_DTYPE_I64, raw2, raw_lit2, err));
    assert(raw_lit1.words.size() == 1u && raw_lit1.words[0] == 42ULL);
    assert(raw_lit2.words.size() == 1u &&
           raw_lit2.words[0] == static_cast<uint64_t>(-123456789LL));

    assert(CanonicalizeStageIR(raw1, canon1, bind1, sig1, err));
    assert(CanonicalizeStageIR(raw2, canon2, bind2, sig2, err));
    assert(ValidateStageIR(canon1, err));
    assert(ValidateStageIR(canon2, err));

    // Identical structural shape over different literals & column positions -> identical signature!
    assert(sig1 == sig2);
    assert(sig1.FormatHex().size() == 32u);
    assert(bind1.words.size() == 1u && bind1.words[0] == 42ULL);
    assert(bind2.words.size() == 1u && bind2.words[0] == static_cast<uint64_t>(-123456789LL));
    assert(!bind1.has_wide && !bind2.has_wide);
    // Canonical IR must strip raw scalar literals and preserve original column index for binding.
    assert(canon1.instrs[1].imm_i64 == 0LL && canon1.instrs[1].const_slot_idx == 0u);
    assert(canon2.instrs[1].imm_i64 == 0LL && canon2.instrs[1].const_slot_idx == 0u);
    assert(canon1.col_loads.Size() == 1u && canon1.col_loads.entries[0].orig_col_idx == 0u);
    assert(canon2.col_loads.Size() == 1u && canon2.col_loads.entries[0].orig_col_idx == 2u);
    // Register overwrite in bytecode (r0 = r0 + r1) became strict SSA (r2 = r0 + r1).
    assert(canon1.instrs[0].dst_reg == 0u);
    assert(canon1.instrs[1].dst_reg == 1u);
    assert(canon1.instrs[2].dst_reg == 2u && canon1.instrs[2].src0_reg == 0u &&
           canon1.instrs[2].src1_reg == 1u);
    assert(canon1.sink.project_regs[0] == 2u);

    // Changing nullability or opcode MUST change StageSignature.
    inputs1[0].has_nulls = 1u;
    StageIR raw_null, canon_null;
    StageLiteralBindings lit_null, bind_null;
    StageSignature sig_null;
    assert(LowerExprProgramToStageIR(prog1, inputs1, 1u, TENZZA_DTYPE_I64, raw_null, lit_null, err));
    assert(CanonicalizeStageIR(raw_null, canon_null, bind_null, sig_null, err));
    assert(sig_null != sig1);

    // Re-canonicalizing canonical IR with pre-bound literals is idempotent.
    StageIR recanon;
    StageLiteralBindings rebind;
    StageSignature resig;
    assert(CanonicalizeStageIR(canon1, &bind1, recanon, rebind, resig, err));
    assert(resig == sig1 && rebind == bind1 && recanon == canon1);

    // Test 128-bit literal bindings (has_wide == true, 2 words per I128 constant).
    TenzzaExprProgramDesc wide_prog{};
    wide_prog.num_instructions = 1u;
    wide_prog.output_reg = 0u;
    wide_prog.output_dtype = TENZZA_DTYPE_I128;
    wide_prog.instructions[0] = {TENZZA_EOP_CONSTANT, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                                 TENZZA_DTYPE_I128, 0u, 0u, 111LL, 222ULL};
    StageIR raw_w1, raw_w2, canon_w1, canon_w2;
    StageLiteralBindings rlw1, rlw2, bw1, bw2;
    StageSignature sw1, sw2;
    assert(LowerExprProgramToStageIR(wide_prog, nullptr, 0u, TENZZA_DTYPE_I128, raw_w1, rlw1, err));
    wide_prog.instructions[0].imm_i64 = -999LL;
    wide_prog.instructions[0].imm_u64 = 0xDEADBEEFULL;
    assert(LowerExprProgramToStageIR(wide_prog, nullptr, 0u, TENZZA_DTYPE_I128, raw_w2, rlw2, err));
    assert(CanonicalizeStageIR(raw_w1, canon_w1, bw1, sw1, err));
    assert(CanonicalizeStageIR(raw_w2, canon_w2, bw2, sw2, err));
    assert(sw1 == sw2);
    assert(bw1.has_wide && bw2.has_wide);
    assert(bw1.words.size() == 2u && bw1.words[0] == 111ULL && bw1.words[1] == 222ULL);
    assert(bw2.words.size() == 2u && bw2.words[0] == static_cast<uint64_t>(-999LL) &&
           bw2.words[1] == 0xDEADBEEFULL);
    assert(canon_w1.instrs[0].imm_i64 == 0LL && canon_w1.instrs[0].imm_u64 == 0ULL);

    // Narrow-int compute width normalization vs exact width preservation on width-sensitive ops.
    StageIR narrow_ir{};
    narrow_ir.kind = StageKind::EXPR_PROJECT;
    narrow_ir.columns.push_back({TENZZA_DTYPE_I16, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
    // Width-preserving COLUMN / CONSTANT / BIT_AND / COALESCE normalize I16 -> 32b.
    narrow_ir.instrs.push_back(
        {TENZZA_EOP_COLUMN, 5u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I16, 0u, 0u, 0u,
         kStageNoSlot, 0LL, 0ULL, 0u, {}});
    narrow_ir.instrs.push_back(
        {TENZZA_EOP_CONSTANT, 9u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I16, 0u, 0u,
         kStageInvalidLoadId, kStageNoSlot, 7LL, 0ULL, 0u, {}});
    narrow_ir.instrs.push_back(
        {TENZZA_EOP_BIT_AND, 2u, 5u, 9u, kStageNoReg, TENZZA_DTYPE_I16, 0u, 0u, kStageInvalidLoadId,
         kStageNoSlot, 0LL, 0ULL, 0u, {}});
    narrow_ir.instrs.push_back(
        {TENZZA_EOP_COALESCE, 6u, 2u, 9u, kStageNoReg, TENZZA_DTYPE_I16, 0u, 0u, kStageInvalidLoadId,
         kStageNoSlot, 0LL, 0ULL, 0u, {}});
    // Width-sensitive arithmetic/bit ops (ADD, BIT_NOT, BIT_SHL, CAST) preserve exact bit width!
    narrow_ir.instrs.push_back(
        {TENZZA_EOP_ADD, 11u, 5u, 9u, kStageNoReg, TENZZA_DTYPE_I16, 0u, 0u,
         kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    narrow_ir.instrs.push_back(
        {TENZZA_EOP_BIT_NOT, 12u, 5u, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I16, 0u, 0u,
         kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    narrow_ir.instrs.push_back(
        {TENZZA_EOP_CAST, 3u, 6u, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I8, 0u, TENZZA_DTYPE_I16,
         kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    narrow_ir.sink.kind = StageKind::EXPR_PROJECT;
    narrow_ir.sink.num_project_cols = 3u;
    narrow_ir.sink.project_regs[0] = 11u;
    narrow_ir.sink.project_dtypes[0] = TENZZA_DTYPE_I16;
    narrow_ir.sink.project_regs[1] = 12u;
    narrow_ir.sink.project_dtypes[1] = TENZZA_DTYPE_I16;
    narrow_ir.sink.project_regs[2] = 3u;
    narrow_ir.sink.project_dtypes[2] = TENZZA_DTYPE_I8;

    StageIR narrow_canon;
    StageLiteralBindings narrow_bind;
    StageSignature narrow_sig;
    assert(CanonicalizeStageIR(narrow_ir, narrow_canon, narrow_bind, narrow_sig, err));
    assert(ValidateStageIR(narrow_canon, err));
    // Verify canonical sequential SSA renumbering: 5->0, 9->1, 2->2, 6->3, 11->4, 12->5, 3->6.
    assert(narrow_canon.instrs[0].dst_reg == 0u && narrow_canon.instrs[0].norm_compute_width == 32u);
    assert(narrow_canon.instrs[1].dst_reg == 1u && narrow_canon.instrs[1].norm_compute_width == 32u);
    assert(narrow_canon.instrs[2].dst_reg == 2u && narrow_canon.instrs[2].norm_compute_width == 32u);
    assert(narrow_canon.instrs[3].dst_reg == 3u && narrow_canon.instrs[3].norm_compute_width == 32u);
    assert(narrow_canon.instrs[4].dst_reg == 4u && narrow_canon.instrs[4].norm_compute_width == 16u);
    assert(narrow_canon.instrs[5].dst_reg == 5u && narrow_canon.instrs[5].norm_compute_width == 16u);
    assert(narrow_canon.instrs[6].dst_reg == 6u && narrow_canon.instrs[6].norm_compute_width == 8u);
    assert(narrow_canon.sink.project_regs[0] == 4u && narrow_canon.sink.project_regs[1] == 5u &&
           narrow_canon.sink.project_regs[2] == 6u);
}

void TestColLoadTableDeduplication() {
    // 6 duplicate column entries (simulating 6-element IN-list / multi-predicate refs on same col)
    // plus an IN_LIST referencing the same column must collapse to 1 unique StageColLoadEntry!
    StageIR raw{};
    raw.kind = StageKind::FILTER_BITMASK;
    for (int i = 0; i < 6; ++i) {
        StageColumnInput col{};
        col.dtype = TENZZA_DTYPE_I32;
        col.source_kind = StageSourceKind::FIXED_COMP_REF;
        col.has_nulls = 0u;
        col.source_table_id = 0u;
        col.orig_col_idx = 4u;
        raw.columns.push_back(col);
    }

    // Load the same logical column 6 times through different raw column slots, OR them together.
    uint8_t prev_or = kStageNoReg;
    for (uint16_t i = 0u; i < 6u; ++i) {
        const uint8_t col_r = static_cast<uint8_t>(i * 4u);
        const uint8_t cst_r = static_cast<uint8_t>(i * 4u + 1u);
        const uint8_t eq_r = static_cast<uint8_t>(i * 4u + 2u);
        raw.instrs.push_back({TENZZA_EOP_COLUMN, col_r, kStageNoReg, kStageNoReg, kStageNoReg,
                              TENZZA_DTYPE_I32, 0u, 0u, i, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        raw.instrs.push_back({TENZZA_EOP_CONSTANT, cst_r, kStageNoReg, kStageNoReg, kStageNoReg,
                              TENZZA_DTYPE_I32, 0u, 0u, kStageInvalidLoadId, kStageNoSlot,
                              static_cast<int64_t>(100 + i), 0ULL, 0u, {}});
        raw.instrs.push_back({TENZZA_EOP_EQUAL, eq_r, col_r, cst_r, kStageNoReg,
                              TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL,
                              0ULL, 0u, {}});
        if (i == 0u) {
            prev_or = eq_r;
        } else {
            const uint8_t or_r = static_cast<uint8_t>(i * 4u + 3u);
            raw.instrs.push_back({TENZZA_EOP_OR, or_r, prev_or, eq_r, kStageNoReg,
                                  TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL,
                                  0ULL, 0u, {}});
            prev_or = or_r;
        }
    }

    StageInListSpec in_list{};
    in_list.load_id = 3u;
    in_list.dtype = TENZZA_DTYPE_I32;
    in_list.use_bitset = 1u;
    in_list.raw_values = {10ULL, 12ULL, 15ULL, 20ULL, 25ULL, 30ULL};
    assert(CanUseInListBitset(TENZZA_DTYPE_I32, in_list.raw_values));
    raw.in_lists.push_back(in_list);

    StageFilterClause f_expr{};
    f_expr.kind = static_cast<uint8_t>(StageFilterKind::EXPR_PRED);
    f_expr.pred_reg = prev_or;
    f_expr.instr_begin = 0u;
    f_expr.instr_end = static_cast<uint16_t>(raw.instrs.size());
    raw.filters.push_back(f_expr);

    StageFilterClause f_in{};
    f_in.kind = static_cast<uint8_t>(StageFilterKind::IN_LIST);
    f_in.in_list_idx = 0u;
    raw.filters.push_back(f_in);

    raw.sink.kind = StageKind::FILTER_BITMASK;

    StageIR canon;
    StageLiteralBindings bindings;
    StageSignature sig;
    std::string err;
    assert(CanonicalizeStageIR(raw, canon, bindings, sig, err));

    // All 6 raw column refs + the IN_LIST col ref collapsed into ONE StageColLoadEntry!
    assert(canon.col_loads.Size() == 1u);
    assert(canon.col_loads.entries[0].load_id == 0u);
    assert(canon.col_loads.entries[0].orig_col_idx == 4u);
    assert(canon.col_loads.entries[0].source_kind == StageSourceKind::FIXED_COMP_REF);
    for (const auto &ins : canon.instrs) {
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            assert(ins.load_id == 0u);
        }
    }
    assert(canon.in_lists.size() == 1u && canon.in_lists[0].load_id == 0u);
    assert(canon.in_lists[0].raw_values.empty());
    assert(canon.in_lists[0].num_values == 6u);
    // 6 scalar constants + 6 IN-list values = 12 bound words.
    assert(bindings.words.size() == 12u);

    // Changing the 6 IN-list values (same compact bitset eligibility & count) keeps same signature!
    raw.in_lists[0].raw_values = {1000ULL, 1002ULL, 1005ULL, 1010ULL, 1015ULL, 1020ULL};
    StageIR canon_b;
    StageLiteralBindings bindings_b;
    StageSignature sig_b;
    assert(CanonicalizeStageIR(raw, canon_b, bindings_b, sig_b, err));
    assert(sig_b == sig);
    assert(bindings_b.words[6] == 1000ULL && bindings_b.words[11] == 1020ULL);
}

void TestMayThrowBarrierAndValidationFailClosed() {
    // 1. Throwing-predicate barrier preservation:
    //    C0: non-throwing EXPR_PRED (a > 0)
    //    C1: throwing EXPR_PRED (may_throw = 1, 10 / a > 2)  <-- BARRIER
    //    C2: non-throwing IN_LIST
    //    C3: non-throwing SIP_BLOOM
    //    Canonicalization MUST NOT move C2 or C3 before C1, and MUST NOT move C0 after C1,
    //    while allowing C3 (SIP_BLOOM) to sort ahead of C2 (IN_LIST) strictly after C1!
    StageIR ir{};
    ir.kind = StageKind::FILTER_BITMASK;
    ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
    ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u});

    // Instr 0..2: a > 0 -> r2 (no-throw)
    ir.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                         TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    ir.instrs.push_back({TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
                         TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    ir.instrs.push_back({TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg,
                         TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    // Instr 3..6: 10 / a > 2 -> r6 (throws on overflow/div)
    ir.instrs.push_back({TENZZA_EOP_CONSTANT, 3u, kStageNoReg, kStageNoReg, kStageNoReg,
                         TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 10LL, 0ULL, 0u, {}});
    ir.instrs.push_back({TENZZA_EOP_INT_DIV, 4u, 3u, 0u, kStageNoReg,
                         TENZZA_DTYPE_I64, kStageInstrFlagChecked, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    ir.instrs.push_back({TENZZA_EOP_CONSTANT, 5u, kStageNoReg, kStageNoReg, kStageNoReg,
                         TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 2LL, 0ULL, 0u, {}});
    ir.instrs.push_back({TENZZA_EOP_GREATER_THAN, 6u, 4u, 5u, kStageNoReg,
                         TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});

    ir.sip_bloom = {1u, 1u, 1u};
    StageInListSpec il{};
    il.load_id = 1u;
    il.dtype = TENZZA_DTYPE_I64;
    il.raw_values = {1ULL, 2ULL, 3ULL};
    ir.in_lists.push_back(il);

    ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u});
    ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 6u, kStageNoSlot, 3u, 7u}); // Auto-detected may_throw!
    ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
    ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u});
    ir.sink.kind = StageKind::FILTER_BITMASK;

    StageIR canon;
    StageLiteralBindings bind;
    StageSignature sig;
    std::string err;
    assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
    assert(ValidateStageIR(canon, err));
    assert(canon.filters.size() == 4u);
    // C0 stays before barrier C1.
    assert(canon.filters[0].kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED));
    assert(canon.filters[0].pred_reg == 2u && canon.filters[0].may_throw == 0u);
    // C1 barrier stays pinned at index 1 with may_throw == 1.
    assert(canon.filters[1].kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED));
    assert(canon.filters[1].pred_reg == 6u && canon.filters[1].may_throw == 1u);
    // Post-barrier non-throwing segment sorted SIP_BLOOM ahead of IN_LIST without crossing C1.
    assert(canon.filters[2].kind == static_cast<uint8_t>(StageFilterKind::SIP_BLOOM));
    assert(canon.filters[3].kind == static_cast<uint8_t>(StageFilterKind::IN_LIST));

    // Also verify backward SSA def-use may_throw auto-detection when instr_begin == instr_end == 0.
    StageIR ir_nospan = ir;
    ir_nospan.filters[0].instr_begin = ir_nospan.filters[0].instr_end = 0u;
    ir_nospan.filters[1].instr_begin = ir_nospan.filters[1].instr_end = 0u;
    StageIR canon_nospan;
    StageLiteralBindings bind_nospan;
    StageSignature sig_nospan;
    assert(CanonicalizeStageIR(ir_nospan, canon_nospan, bind_nospan, sig_nospan, err));
    assert(canon_nospan.filters[0].may_throw == 0u);
    assert(canon_nospan.filters[1].may_throw == 1u);
    assert(canon_nospan.filters[2].kind == static_cast<uint8_t>(StageFilterKind::SIP_BLOOM));
    assert(canon_nospan.filters[3].kind == static_cast<uint8_t>(StageFilterKind::IN_LIST));

    // 2. Valid chained Phase-4 probe + INDEXED_GATHER + AGG_GROUPED stage.
    {
        StageIR probe_ir{};
        probe_ir.kind = StageKind::AGG_GROUPED;
        probe_ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        // Dim1 payload column gathered by build_rid in register 10.
        probe_ir.columns.push_back({TENZZA_DTYPE_F64, StageSourceKind::INDEXED_GATHER, 1u, 1u, 3u, 0u, 10u, 0u});
        probe_ir.instrs.push_back({TENZZA_EOP_COLUMN, 4u, kStageNoReg, kStageNoReg, kStageNoReg,
                                   TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        StageProbeStep p0{};
        p0.kind = StageProbeKind::UNIQUE_INNER;
        p0.build_table_id = 1u;
        p0.num_keys = 1u;
        p0.key_regs[0] = 4u;
        p0.key_dtypes[0] = TENZZA_DTYPE_I64;
        p0.out_build_rid_reg = 10u;
        probe_ir.probes.push_back(p0);
        probe_ir.instrs.push_back({TENZZA_EOP_COLUMN, 7u, kStageNoReg, kStageNoReg, kStageNoReg,
                                   TENZZA_DTYPE_F64, 0u, 0u, 1u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        probe_ir.sink.kind = StageKind::AGG_GROUPED;
        probe_ir.sink.agg_mode = StageAggMode::SMEM_HASH;
        probe_ir.sink.num_keys = 1u;
        probe_ir.sink.key_regs[0] = 4u;
        probe_ir.sink.key_dtypes[0] = TENZZA_DTYPE_I64;
        probe_ir.sink.num_aggs = 1u;
        probe_ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64,
                                 7u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        StageIR pc;
        StageLiteralBindings pb;
        StageSignature ps;
        assert(CanonicalizeStageIR(probe_ir, pc, pb, ps, err));
        assert(pc.probes.size() == 1u);
        assert(pc.probes[0].key_regs[0] == 0u && pc.probes[0].out_build_rid_reg == 1u);
        assert(pc.col_loads.Size() == 2u);
        assert(pc.col_loads.entries[1].source_kind == StageSourceKind::INDEXED_GATHER);
        assert(pc.col_loads.entries[1].index_reg == 1u);
        assert(pc.sink.aggs[0].val_reg == 2u);
    }

    // 3. Fail-closed rejections:
    //    (a) > 24 active unique columns
    {
        StageIR bad{};
        bad.kind = StageKind::EXPR_PROJECT;
        bad.sink.kind = StageKind::EXPR_PROJECT;
        for (uint16_t i = 0u; i <= kStageMaxActiveCols; ++i) {
            bad.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, i, 0u, kStageNoReg, 0u});
        }
        bad.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                              TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        bad.sink.num_project_cols = 1u;
        bad.sink.project_regs[0] = 0u;
        bad.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        assert(!ValidateStageIR(bad, err) && !err.empty());
    }
    //    (b) > 128 instructions
    {
        StageIR bad{};
        bad.kind = StageKind::EXPR_PROJECT;
        bad.sink.kind = StageKind::EXPR_PROJECT;
        for (uint32_t i = 0u; i <= kStageMaxInstrs; ++i) {
            bad.instrs.push_back({TENZZA_EOP_CONSTANT, static_cast<uint8_t>(i), kStageNoReg,
                                  kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u,
                                  kStageInvalidLoadId, kStageNoSlot, 1LL, 0ULL, 0u, {}});
        }
        bad.sink.num_project_cols = 1u;
        bad.sink.project_regs[0] = 0u;
        bad.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        assert(!ValidateStageIR(bad, err) && !err.empty());
    }
    //    (c) Invalid SSA register (use before def & duplicate def)
    {
        StageIR bad{};
        bad.kind = StageKind::EXPR_PROJECT;
        bad.sink.kind = StageKind::EXPR_PROJECT;
        bad.instrs.push_back({TENZZA_EOP_ADD, 0u, 1u, 2u, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u,
                              kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        bad.sink.num_project_cols = 1u;
        bad.sink.project_regs[0] = 0u;
        bad.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        assert(!ValidateStageIR(bad, err) && !err.empty());

        // Duplicate SSA definition
        StageIR dup{};
        dup.kind = StageKind::EXPR_PROJECT;
        dup.sink.kind = StageKind::EXPR_PROJECT;
        dup.instrs.push_back({TENZZA_EOP_CONSTANT, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                              TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 1LL, 0ULL, 0u, {}});
        dup.instrs.push_back({TENZZA_EOP_CONSTANT, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                              TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 2LL, 0ULL, 0u, {}});
        dup.sink.num_project_cols = 1u;
        dup.sink.project_regs[0] = 0u;
        dup.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        assert(!ValidateStageIR(dup, err) && !err.empty());
    }
    //    (d) Out-of-range TopK bound (> 512 and uint32 wraparound) & > 4 TopK keys
    {
        StageIR bad_topk{};
        bad_topk.kind = StageKind::TOPN_BLOCK;
        bad_topk.sink.kind = StageKind::TOPN_BLOCK;
        bad_topk.instrs.push_back({TENZZA_EOP_CONSTANT, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                                   TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 1LL, 0ULL, 0u, {}});
        bad_topk.sink.limit_k = 500u;
        bad_topk.sink.offset_m = 13u; // 513 > 512
        bad_topk.sink.num_order_keys = 1u;
        bad_topk.sink.order_keys[0] = {0u, 1u, 0u, 0u, TENZZA_DTYPE_I64};
        assert(!ValidateStageIR(bad_topk, err));

        bad_topk.sink.limit_k = 0xFFFFFFFFu;
        bad_topk.sink.offset_m = 1u; // uint32 wraparound check
        assert(!ValidateStageIR(bad_topk, err));

        bad_topk.sink.limit_k = 10u;
        bad_topk.sink.offset_m = 0u;
        bad_topk.sink.num_order_keys = 5u; // > kStageMaxTopKKeys
        assert(!ValidateStageIR(bad_topk, err));

        bad_topk.sink.num_order_keys = 1u;
        assert(ValidateStageIR(bad_topk, err));
    }
    //    (e) Out-of-range Probe (> 6 probes, build_table_id == 0, SEMI with out_build_rid_reg)
    {
        StageIR bad_probe{};
        bad_probe.kind = StageKind::EXPR_PROJECT;
        bad_probe.sink.kind = StageKind::EXPR_PROJECT;
        bad_probe.instrs.push_back({TENZZA_EOP_CONSTANT, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                                    TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 1LL, 0ULL, 0u, {}});
        bad_probe.sink.num_project_cols = 1u;
        bad_probe.sink.project_regs[0] = 0u;
        bad_probe.sink.project_dtypes[0] = TENZZA_DTYPE_I64;

        StageProbeStep p{};
        p.kind = StageProbeKind::SEMI;
        p.build_table_id = 0u; // Invalid: 0 is primary scan
        p.num_keys = 1u;
        p.key_regs[0] = 0u;
        p.key_dtypes[0] = TENZZA_DTYPE_I64;
        bad_probe.probes.push_back(p);
        assert(!ValidateStageIR(bad_probe, err));

        bad_probe.probes[0].build_table_id = 1u;
        bad_probe.probes[0].out_build_rid_reg = 1u; // Invalid for SEMI
        assert(!ValidateStageIR(bad_probe, err));

        bad_probe.probes[0].out_build_rid_reg = kStageNoReg;
        assert(ValidateStageIR(bad_probe, err));
        for (int i = 0; i < 6; ++i) bad_probe.probes.push_back(bad_probe.probes[0]);
        assert(bad_probe.probes.size() == 7u);
        assert(!ValidateStageIR(bad_probe, err));
    }
}

void TestDiskAndSeedCacheIsolation() {
    EnvVarRestorer r_disk("TENZZA_JIT_DISK_CACHE");
    EnvVarRestorer r_seed("TENZZA_JIT_SEED_CACHE");
    EnvVarRestorer r_dir("TENZZA_JIT_DISK_CACHE_DIR");
    EnvVarRestorer r_sdir("TENZZA_JIT_SEED_DIR");
    EnvVarRestorer r_home("HOME");

    const std::filesystem::path base =
        std::filesystem::temp_directory_path() /
        ("tenzza_stage_ir_test_" + std::to_string(static_cast<unsigned long>(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    const std::filesystem::path user_dir = base / "user_cache";
    const std::filesystem::path seed_dir = base / "seed_cache";
    const std::filesystem::path fake_home = base / "fake_home";
    std::filesystem::create_directories(user_dir, ec);
    std::filesystem::create_directories(seed_dir, ec);
    std::filesystem::create_directories(fake_home / ".cache" / "tenzza" / "jit_seed", ec);

    const std::string arch = "sm_89";
    const std::string abi = kStageJitDiskCacheAbiVer;
    const std::string ir_hash = "e5expr_0123456789abcdef0123456789abcdef";
    const std::string kname = "tenzza_stage_k_0123456789abcdef0123456789abcdef";
    const std::vector<uint8_t> seed_payload = {0x7F, 'E', 'L', 'F', 1, 2, 3, 4, 5, 6};
    const std::vector<uint8_t> user_payload = {0x7F, 'E', 'L', 'F', 9, 8, 7, 6, 5, 4};

    // Write a valid .bin file into seed_dir by temporarily pointing user dir there.
    (void)::setenv("TENZZA_JIT_DISK_CACHE", "1", 1);
    (void)::setenv("TENZZA_JIT_SEED_CACHE", "1", 1);
    (void)::setenv("TENZZA_JIT_DISK_CACHE_DIR", seed_dir.c_str(), 1);
    (void)::unsetenv("TENZZA_JIT_SEED_DIR");
    assert(StoreJitBinaryToDisk(arch, abi, ir_hash, kname, seed_payload));

    // Also put a seed entry in fake_home/.cache/tenzza/jit_seed to test B5 isolation!
    const std::filesystem::path home_seed_dir = fake_home / ".cache" / "tenzza" / "jit_seed";
    (void)::setenv("TENZZA_JIT_DISK_CACHE_DIR", home_seed_dir.c_str(), 1);
    assert(StoreJitBinaryToDisk(arch, abi, ir_hash, kname, seed_payload));

    // 1. Strict B5 isolation: when TENZZA_JIT_DISK_CACHE_DIR is explicitly set and
    //    TENZZA_JIT_SEED_DIR is NOT set, GetJitSeedCacheRootDir() MUST return "" so isolated
    //    temp-dir tests do NOT hit default installed / $HOME seed files!
    (void)::setenv("HOME", fake_home.c_str(), 1);
    (void)::setenv("TENZZA_JIT_DISK_CACHE_DIR", user_dir.c_str(), 1);
    (void)::unsetenv("TENZZA_JIT_SEED_DIR");
    assert(GetJitSeedCacheRootDir().empty());
    std::vector<uint8_t> loaded;
    bool from_seed = true;
    assert(!LoadJitBinaryFromDiskOrSeed(arch, abi, ir_hash, kname, loaded, &from_seed));
    assert(!from_seed && loaded.empty());

    // 2. When TENZZA_JIT_SEED_DIR is explicitly set, read-only seed fallback hits!
    (void)::setenv("TENZZA_JIT_SEED_DIR", seed_dir.c_str(), 1);
    assert(GetJitSeedCacheRootDir() == seed_dir.string());
    assert(LoadJitBinaryFromDiskOrSeed(arch, abi, ir_hash, kname, loaded, &from_seed));
    assert(from_seed && loaded == seed_payload);

    // 3. TENZZA_JIT_SEED_CACHE=0 disables seed fallback even when TENZZA_JIT_SEED_DIR is set.
    (void)::setenv("TENZZA_JIT_SEED_CACHE", "0", 1);
    assert(!IsJitSeedCacheEnabled());
    assert(!LoadJitBinaryFromDiskOrSeed(arch, abi, ir_hash, kname, loaded, &from_seed));

    // 4. TENZZA_JIT_DISK_CACHE=0 disables BOTH user disk cache and seed cache.
    (void)::setenv("TENZZA_JIT_SEED_CACHE", "1", 1);
    (void)::setenv("TENZZA_JIT_DISK_CACHE", "false", 1);
    assert(!IsJitDiskCacheEnabled() && !IsJitSeedCacheEnabled());
    assert(!LoadJitBinaryFromDiskOrSeed(arch, abi, ir_hash, kname, loaded, &from_seed));

    // 5. User disk cache takes precedence over seed cache; ClearDiskCache() clears ONLY user dir!
    (void)::setenv("TENZZA_JIT_DISK_CACHE", "1", 1);
    assert(StoreJitBinaryToDisk(arch, abi, ir_hash, kname, user_payload));
    assert(LoadJitBinaryFromDiskOrSeed(arch, abi, ir_hash, kname, loaded, &from_seed));
    assert(!from_seed && loaded == user_payload);

    // Corrupting a single byte in the user .bin MUST be rejected by FNV-1a checksum and fall back to seed!
    const std::filesystem::path user_bin = user_dir / arch / abi / (ir_hash + ".bin");
    {
        std::fstream fs(user_bin, std::ios::in | std::ios::out | std::ios::binary);
        assert(fs.good());
        fs.seekg(-1, std::ios::end);
        char last = 0;
        fs.read(&last, 1);
        last = static_cast<char>(last ^ 0xFF);
        fs.seekp(-1, std::ios::end);
        fs.write(&last, 1);
        fs.flush();
    }
    assert(!LoadJitBinaryFromDisk(arch, abi, ir_hash, kname, loaded));
    assert(LoadJitBinaryFromDiskOrSeed(arch, abi, ir_hash, kname, loaded, &from_seed));
    assert(from_seed && loaded == seed_payload);

    // ClearDiskCache() removes user .bin but NEVER touches seed_dir!
    ClearDiskCache();
    assert(!std::filesystem::exists(user_bin));
    assert(LoadJitBinaryFromDiskOrSeed(arch, abi, ir_hash, kname, loaded, &from_seed));
    assert(from_seed && loaded == seed_payload);

    std::filesystem::remove_all(base, ec);
}

StageCompileRequest MakeReq(const std::string &hash, const std::string &kname = "k") {
    StageCompileRequest req{};
    req.key = {"sm_89", kStageJitDiskCacheAbiVer, hash, kname, 0};
    req.source_code = "extern \"C\" __global__ void " + kname + "() {}";
    return req;
}

void TestStageModuleCacheLifecycleAndB5() {
    // 1. Async non-blocking miss -> dedup -> background completion -> HIT_MEM -> LRU eviction.
    {
        std::mutex mu;
        std::condition_variable cv;
        bool compile_started = false;
        bool allow_finish = false;
        std::atomic<int> compile_calls{0};
        std::atomic<int> store_calls{0};

        StageCompileCallbacks cb{};
        cb.compile_to_binary = [&](const StageCompileRequest &req,
                                   std::vector<uint8_t> &out,
                                   const std::atomic<bool> &) -> bool {
            compile_calls.fetch_add(1, std::memory_order_relaxed);
            if (req.key.ir_hash == "e5expr_async_1") {
                std::unique_lock<std::mutex> lk(mu);
                compile_started = true;
                cv.notify_all();
                cv.wait(lk, [&] { return allow_finish; });
            }
            out.assign(req.key.ir_hash.begin(), req.key.ir_hash.end());
            return true;
        };
        cb.load_binary = [](const StageCacheKey &,
                            const std::vector<uint8_t> &bytes,
                            const std::atomic<bool> &) -> StageModuleHandle {
            return std::make_shared<std::string>(bytes.begin(), bytes.end());
        };
        cb.store_disk = [&](const StageCacheKey &, const std::vector<uint8_t> &) -> bool {
            store_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        };

        StageModuleCache cache(/*capacity=*/2u, /*max_pending=*/4u, std::move(cb));
        StageModuleHandle mod;
        const auto req1 = MakeReq("e5expr_async_1");

        const auto t0 = std::chrono::steady_clock::now();
        assert(cache.LookupOrEnqueueAsync(req1, mod) == StageCacheStatus::MISS_ENQUEUED);
        assert(!mod);
        const auto cold_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
        assert(cold_ms < 50);

        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return compile_started; });
        }

        // Concurrent duplicate misses must dedup with 0 extra compiles.
        for (int i = 0; i < 6; ++i) {
            assert(cache.LookupOrEnqueueAsync(req1, mod) == StageCacheStatus::MISS_ENQUEUED);
        }
        assert(compile_calls.load() == 1);
        assert(cache.Stats().async_enqueued == 1ULL);
        assert(cache.Stats().async_deduped == 6ULL);

        // Concurrent sync caller on the SAME in-flight key must wait (NOT double-compile!).
        StageCacheStatus sync_status = StageCacheStatus::STOPPED;
        StageModuleHandle sync_mod;
        std::thread waiter([&] {
            sync_status = cache.LookupOrCompileSync(req1, sync_mod);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        {
            std::lock_guard<std::mutex> lk(mu);
            allow_finish = true;
        }
        cv.notify_all();
        waiter.join();

        assert(compile_calls.load() == 1);
        assert(StageCacheStatusHasModule(sync_status) && sync_mod != nullptr);
        assert(*std::static_pointer_cast<std::string>(sync_mod) == "e5expr_async_1");

        // Subsequent async lookup hits memory immediately.
        assert(cache.LookupOrEnqueueAsync(req1, mod) == StageCacheStatus::HIT_MEM);
        assert(mod == sync_mod);
        assert(store_calls.load() == 1);

        // Sync compile 2 more keys to force LRU eviction (capacity = 2).
        StageModuleHandle mod2, mod3;
        assert(cache.LookupOrCompileSync(MakeReq("e5expr_k2"), mod2) ==
               StageCacheStatus::COMPILED_SYNC);
        assert(cache.LookupOrCompileSync(MakeReq("e5expr_k3"), mod3) ==
               StageCacheStatus::COMPILED_SYNC);
        const auto st = cache.Stats();
        assert(st.resident_modules == 2u);
        assert(st.evictions == 1ULL);
        assert(st.compile_ok == 3ULL);
    }

    // 2. B5 Clear() contract + seed hit vs allow_seed=false + MISS_QUEUE_FULL + COMPILE_FAILED.
    {
        std::atomic<bool> seed_present{true};
        std::atomic<bool> user_disk_present{false};
        std::atomic<int> clear_disk_calls{0};

        StageCompileCallbacks cb{};
        cb.load_disk_or_seed = [&](const StageCacheKey &key,
                                   bool allow_seed,
                                   std::vector<uint8_t> &bytes_out,
                                   bool &from_seed_out) -> bool {
            if (user_disk_present.load()) {
                from_seed_out = false;
                bytes_out = {'U', 'S', 'E', 'R'};
                return true;
            }
            if (allow_seed && seed_present.load() && key.ir_hash == "e5expr_seeded") {
                from_seed_out = true;
                bytes_out = {'S', 'E', 'E', 'D'};
                return true;
            }
            return false;
        };
        cb.compile_to_binary = [](const StageCompileRequest &req,
                                  std::vector<uint8_t> &bytes_out,
                                  const std::atomic<bool> &) -> bool {
            if (req.key.ir_hash == "e5expr_fail") return false;
            bytes_out = {'C', 'O', 'M', 'P'};
            return true;
        };
        cb.load_binary = [](const StageCacheKey &,
                            const std::vector<uint8_t> &bytes,
                            const std::atomic<bool> &) -> StageModuleHandle {
            return std::make_shared<std::string>(bytes.begin(), bytes.end());
        };
        cb.clear_disk = [&]() {
            clear_disk_calls.fetch_add(1, std::memory_order_relaxed);
            user_disk_present.store(false);
            // Seed directory is NEVER touched by clear_disk!
        };

        StageModuleCache cache(/*capacity=*/8u, /*max_pending=*/4u, std::move(cb));
        StageModuleHandle mod;

        // First lookup hits read-only seed cache.
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_seeded"), mod, /*allow_seed=*/true) ==
               StageCacheStatus::HIT_SEED);
        assert(*std::static_pointer_cast<std::string>(mod) == "SEED");
        assert(cache.Stats().seed_hits == 1ULL);

        // B5 contract: Clear(true) clears LRU & user disk (never seed), sets bypass_seed so
        // next LookupOrEnqueueAsync observes MISS_ENQUEUED instead of hitting read-only seed!
        cache.Clear(/*clear_disk=*/true);
        assert(clear_disk_calls.load() == 1);
        assert(cache.IsSeedBypassed());
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_seeded"), mod, /*allow_seed=*/true) ==
               StageCacheStatus::MISS_ENQUEUED);

        // Wait briefly for background compile of e5expr_seeded to finish, then verify HIT_MEM.
        StageModuleHandle waited_mod;
        assert(StageCacheStatusHasModule(
            cache.LookupOrCompileSync(MakeReq("e5expr_seeded"), waited_mod)));
        assert(*std::static_pointer_cast<std::string>(waited_mod) == "COMP");

        // ResetSeedBypass + allow_seed=false explicitly skips seed even when not globally bypassed.
        cache.Clear(/*clear_disk=*/false);
        cache.ResetSeedBypass();
        assert(!cache.IsSeedBypassed());
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_seeded"), mod, /*allow_seed=*/false) ==
               StageCacheStatus::MISS_ENQUEUED);

        // Compile error is negatively cached and counted.
        assert(cache.LookupOrCompileSync(MakeReq("e5expr_fail"), mod) ==
               StageCacheStatus::COMPILE_FAILED);
        assert(cache.Stats().compile_errors == 1ULL);
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_fail"), mod) ==
               StageCacheStatus::COMPILE_FAILED);
    }

    // 3. Queue-full bounding (max_pending = 0 -> MISS_QUEUE_FULL).
    {
        StageCompileCallbacks cb{};
        cb.compile_to_binary = [](const StageCompileRequest &,
                                  std::vector<uint8_t> &out,
                                  const std::atomic<bool> &) {
            out = {1};
            return true;
        };
        cb.load_binary = [](const StageCacheKey &,
                            const std::vector<uint8_t> &,
                            const std::atomic<bool> &) -> StageModuleHandle {
            return std::make_shared<int>(1);
        };
        StageModuleCache cache(/*capacity=*/4u, /*max_pending=*/0u, std::move(cb));
        StageModuleHandle mod;
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_qfull"), mod) ==
               StageCacheStatus::MISS_QUEUE_FULL);
    }

    // 4. Bounded process-exit StopWorkerForExit(true) never deadlocks on a stuck compile.
    {
        std::mutex stuck_mu;
        std::condition_variable stuck_cv;
        bool stuck_started = false;
        bool release_stuck = false;
        bool stuck_returned = false;

        StageCompileCallbacks cb{};
        cb.compile_to_binary = [&](const StageCompileRequest &,
                                   std::vector<uint8_t> &out,
                                   const std::atomic<bool> &) -> bool {
            std::unique_lock<std::mutex> lk(stuck_mu);
            stuck_started = true;
            stuck_cv.notify_all();
            stuck_cv.wait(lk, [&] { return release_stuck; });
            stuck_returned = true;
            stuck_cv.notify_all();
            out = {1};
            return false;
        };
        cb.load_binary = [](const StageCacheKey &,
                            const std::vector<uint8_t> &,
                            const std::atomic<bool> &) -> StageModuleHandle {
            return std::make_shared<int>(1);
        };

        StageModuleCache cache(/*capacity=*/4u, /*max_pending=*/4u, std::move(cb));
        StageModuleHandle mod;
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_stuck"), mod) ==
               StageCacheStatus::MISS_ENQUEUED);
        {
            std::unique_lock<std::mutex> lk(stuck_mu);
            stuck_cv.wait(lk, [&] { return stuck_started; });
        }

        const auto t0 = std::chrono::steady_clock::now();
        cache.StopWorkerForExit(/*bounded_for_process_exit=*/true, std::chrono::milliseconds(120));
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
        assert(elapsed_ms >= 80 && elapsed_ms < 2500);
        // Idempotent second bounded call returns immediately.
        cache.StopWorkerForExit(/*bounded_for_process_exit=*/true, std::chrono::milliseconds(120));

        // Release blocked mock worker and deterministically wait for exit before stack destroy.
        {
            std::lock_guard<std::mutex> lk(stuck_mu);
            release_stuck = true;
        }
        stuck_cv.notify_all();
        {
            std::unique_lock<std::mutex> lk(stuck_mu);
            stuck_cv.wait(lk, [&] { return stuck_returned; });
        }
        cache.StopWorkerForExit(/*bounded_for_process_exit=*/false);
        assert(cache.Stats().pending_jobs == 0u);
    }

    // 5. End-to-end integration of StageModuleCache + PopulateDefaultDiskCallbacks + real disk/seed dirs.
    {
        EnvVarRestorer r_disk("TENZZA_JIT_DISK_CACHE");
        EnvVarRestorer r_seed("TENZZA_JIT_SEED_CACHE");
        EnvVarRestorer r_dir("TENZZA_JIT_DISK_CACHE_DIR");
        EnvVarRestorer r_sdir("TENZZA_JIT_SEED_DIR");

        const std::filesystem::path base =
            std::filesystem::temp_directory_path() /
            ("tenzza_stage_cache_e2e_" + std::to_string(static_cast<unsigned long>(::getpid())));
        std::error_code ec;
        std::filesystem::remove_all(base, ec);
        const std::filesystem::path user_dir = base / "user";
        const std::filesystem::path seed_dir = base / "seed";
        std::filesystem::create_directories(user_dir, ec);
        std::filesystem::create_directories(seed_dir, ec);

        const auto req = MakeReq("e5agg_fedcba9876543210fedcba9876543210", "tenzza_stage_agg");
        const std::vector<uint8_t> seed_bytes = {'S', 'E', 'E', 'D', '_', 'B', 'I', 'N'};

        (void)::setenv("TENZZA_JIT_DISK_CACHE", "1", 1);
        (void)::setenv("TENZZA_JIT_SEED_CACHE", "1", 1);
        (void)::setenv("TENZZA_JIT_DISK_CACHE_DIR", seed_dir.c_str(), 1);
        (void)::unsetenv("TENZZA_JIT_SEED_DIR");
        assert(StoreJitBinaryToDisk(req.key.gpu_arch, req.key.abi_ver, req.key.ir_hash,
                                    req.key.kernel_name, seed_bytes));

        (void)::setenv("TENZZA_JIT_DISK_CACHE_DIR", user_dir.c_str(), 1);
        (void)::setenv("TENZZA_JIT_SEED_DIR", seed_dir.c_str(), 1);

        std::atomic<int> compiles{0};
        auto make_callbacks = [&]() {
            StageCompileCallbacks cb{};
            PopulateDefaultDiskCallbacks(cb);
            cb.compile_to_binary = [&](const StageCompileRequest &,
                                       std::vector<uint8_t> &out,
                                       const std::atomic<bool> &) -> bool {
                compiles.fetch_add(1, std::memory_order_relaxed);
                out = {'U', 'S', 'E', 'R', '_', 'B', 'I', 'N'};
                return true;
            };
            cb.load_binary = [](const StageCacheKey &,
                                const std::vector<uint8_t> &bytes,
                                const std::atomic<bool> &) -> StageModuleHandle {
                return std::make_shared<std::string>(bytes.begin(), bytes.end());
            };
            return cb;
        };

        {
            StageModuleCache c1(16u, 8u, make_callbacks());
            StageModuleHandle mod;
            // Cold hit directly from read-only seed directory, 0 compiles!
            assert(c1.LookupOrEnqueueAsync(req, mod) == StageCacheStatus::HIT_SEED);
            assert(*std::static_pointer_cast<std::string>(mod) == "SEED_BIN");
            assert(compiles.load() == 0);
            assert(c1.Stats().seed_hits == 1ULL);

            // B5 Clear(true): bypasses seed, next async lookup returns MISS_ENQUEUED!
            c1.Clear(/*clear_disk=*/true);
            assert(c1.LookupOrEnqueueAsync(req, mod) == StageCacheStatus::MISS_ENQUEUED);
            assert(StageCacheStatusHasModule(c1.LookupOrCompileSync(req, mod)));
            assert(*std::static_pointer_cast<std::string>(mod) == "USER_BIN");
            assert(compiles.load() == 1);
        }

        // Fresh cache with seed disabled must hit user disk cache (HIT_DISK, 0 new compiles).
        (void)::setenv("TENZZA_JIT_SEED_CACHE", "0", 1);
        {
            StageModuleCache c2(16u, 8u, make_callbacks());
            StageModuleHandle mod;
            assert(c2.LookupOrEnqueueAsync(req, mod) == StageCacheStatus::HIT_DISK);
            assert(*std::static_pointer_cast<std::string>(mod) == "USER_BIN");
            assert(compiles.load() == 1);
            assert(c2.Stats().disk_hits == 1ULL);
        }

        std::filesystem::remove_all(base, ec);
    }
}

void TestReviewHardeningAndEdgeCases() {
    std::string err;

    // 1. P1 #1: StageInstrMayThrow coverage (SQRT/LN/LOG10/BIT_SHL/ADD_MONTHS_INTERVAL/TRY_CAST+LogicalCast).
    {
        auto mk = [](uint8_t op, uint8_t dt, uint8_t flags = 0u) {
            StageExprInstr ins{};
            ins.opcode = op;
            ins.result_dtype = dt;
            ins.flags = flags;
            return ins;
        };
        assert(StageInstrMayThrow(mk(TENZZA_EOP_SQRT, TENZZA_DTYPE_F64)));
        assert(StageInstrMayThrow(mk(TENZZA_EOP_LN, TENZZA_DTYPE_F64)));
        assert(StageInstrMayThrow(mk(TENZZA_EOP_LOG10, TENZZA_DTYPE_F64)));
        assert(StageInstrMayThrow(mk(TENZZA_EOP_BIT_SHL, TENZZA_DTYPE_I64)));
        assert(StageInstrMayThrow(mk(TENZZA_EOP_ADD_MONTHS_INTERVAL, TENZZA_DTYPE_I32)));
        assert(!StageInstrMayThrow(mk(TENZZA_EOP_TRY_CAST, TENZZA_DTYPE_I64, 0u)));
        assert(StageInstrMayThrow(mk(TENZZA_EOP_TRY_CAST, TENZZA_DTYPE_I64, kStageInstrFlagLogicalCast)));
    }

    // 2. P1 #1: ExprPredMayThrow walks backward cone even when [instr_begin, instr_end) is narrow,
    //    AND SegmentDependsOnExprPredReg propagates through StageProbeStep out_build_rid_reg.
    {
        StageIR ir{};
        ir.kind = StageKind::FILTER_BITMASK;
        ir.sink.kind = StageKind::FILTER_BITMASK;
        ir.columns.push_back({TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u});
        // Instr 0: COL f64 -> r0; Instr 1: SQRT(r0) -> r1 (throws); Instr 2: CONST 1.0 -> r2;
        // Instr 3: GT(r1, r2) -> r3. Clause 0 spans ONLY [3, 4) — backward cone MUST still find SQRT!
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_F64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_SQRT, 1u, 0u, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_F64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_CONSTANT, 2u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_F64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot,
                             static_cast<int64_t>(0x3FF0000000000000ULL), 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_GREATER_THAN, 3u, 1u, 2u, kStageNoReg,
                             TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.sip_bloom = {1u, 0u, 1u};
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 3u, kStageNoSlot, 3u, 4u});
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u});

        StageIR canon;
        StageLiteralBindings bind;
        StageSignature sig;
        assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
        // SQRT in upstream cone marked clause 0 as may_throw=1, preventing SIP_BLOOM from crossing it!
        assert(canon.filters[0].kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED));
        assert(canon.filters[0].may_throw == 1u);
        assert(canon.filters[1].kind == static_cast<uint8_t>(StageFilterKind::SIP_BLOOM));
    }
    {
        // Non-throwing EXPR_PRED defines probe key r0 -> probe produces build_rid r3 -> IN_LIST uses r3.
        // IN_LIST MUST NOT reorder ahead of EXPR_PRED because of probe dependency propagation.
        StageIR ir{};
        ir.kind = StageKind::FILTER_BITMASK;
        ir.sink.kind = StageKind::FILTER_BITMASK;
        ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 1u, 0u, 3u, 0u});
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg,
                             TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        StageProbeStep p{};
        p.kind = StageProbeKind::UNIQUE_INNER;
        p.build_table_id = 1u;
        p.num_keys = 1u;
        p.key_regs[0] = 0u;
        p.key_dtypes[0] = TENZZA_DTYPE_I64;
        p.out_build_rid_reg = 3u;
        ir.probes.push_back(p);
        StageInListSpec il{};
        il.load_id = 1u;
        il.dtype = TENZZA_DTYPE_I64;
        il.raw_values = {10ULL, 20ULL};
        ir.in_lists.push_back(il);
        // Omitted span (0, 0) tests backward cone + probe fixed-point propagation!
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 0u});
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});

        StageIR canon;
        StageLiteralBindings bind;
        StageSignature sig;
        assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
        assert(canon.filters[0].kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED));
        assert(canon.filters[1].kind == static_cast<uint8_t>(StageFilterKind::IN_LIST));
    }

    // 3. P1 #4: ValidateStageIR rejects undefined INDEXED_GATHER on sip_bloom/in_lists,
    //    VARCHAR register operand on scalar ops (allowing IS_NULL/REFERENCE), and agg val_reg dtype mismatch.
    {
        StageIR bad_sb{};
        bad_sb.kind = StageKind::FILTER_BITMASK;
        bad_sb.sink.kind = StageKind::FILTER_BITMASK;
        bad_sb.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 0u, 0u, 9u, 0u});
        bad_sb.sip_bloom = {1u, 0u, 0u};
        assert(!ValidateStageIR(bad_sb, err));

        StageIR bad_il{};
        bad_il.kind = StageKind::FILTER_BITMASK;
        bad_il.sink.kind = StageKind::FILTER_BITMASK;
        bad_il.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::INDEXED_GATHER, 0u, 1u, 0u, 0u, 9u, 0u});
        StageInListSpec il{};
        il.load_id = 0u;
        il.dtype = TENZZA_DTYPE_I64;
        il.raw_values = {1ULL};
        bad_il.in_lists.push_back(il);
        bad_il.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        assert(!ValidateStageIR(bad_il, err));

        // VARCHAR register passed to scalar EQUAL must fail; passed to IS_NULL / REFERENCE succeeds.
        StageIR v_ir{};
        v_ir.kind = StageKind::EXPR_PROJECT;
        v_ir.sink.kind = StageKind::EXPR_PROJECT;
        v_ir.columns.push_back({TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 0u, 0u, kStageNoReg, 0u});
        v_ir.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                               TENZZA_DTYPE_VARCHAR, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        v_ir.instrs.push_back({TENZZA_EOP_EQUAL, 1u, 0u, 0u, kStageNoReg,
                               TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        v_ir.sink.num_project_cols = 1u;
        v_ir.sink.project_regs[0] = 1u;
        v_ir.sink.project_dtypes[0] = TENZZA_DTYPE_BOOL;
        assert(!ValidateStageIR(v_ir, err));

        v_ir.instrs[1] = {TENZZA_EOP_REFERENCE, 1u, 0u, kStageNoReg, kStageNoReg,
                          TENZZA_DTYPE_VARCHAR, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}};
        v_ir.instrs.push_back({TENZZA_EOP_IS_NULL, 2u, 1u, kStageNoReg, kStageNoReg,
                               TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        v_ir.sink.project_regs[0] = 2u;
        assert(ValidateStageIR(v_ir, err));

        // Agg val_reg dtype mismatch rejected; U32 dict code for VARCHAR val_dtype allowed;
        // unused filter_mask_idx zeroed on canonicalization (P2 #4).
        StageIR agg_ir{};
        agg_ir.kind = StageKind::AGG_UNGROUPED;
        agg_ir.sink.kind = StageKind::AGG_UNGROUPED;
        agg_ir.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        agg_ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        agg_ir.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                                 TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        agg_ir.sink.num_aggs = 1u;
        agg_ir.sink.aggs[0] = {TENZZA_AGG_OP_SUM_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64,
                               0u, 1u, 0u, 9u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(!ValidateStageIR(agg_ir, err)); // I64 reg vs F64 val_dtype -> rejected!

        agg_ir.sink.aggs[0].agg_op = TENZZA_AGG_OP_SUM_I128;
        agg_ir.sink.aggs[0].val_dtype = TENZZA_DTYPE_I64;
        agg_ir.sink.aggs[0].out_dtype = TENZZA_DTYPE_I128;
        StageIR agg_c1, agg_c2;
        StageLiteralBindings ab1, ab2;
        StageSignature as1, as2;
        assert(CanonicalizeStageIR(agg_ir, agg_c1, ab1, as1, err));
        assert(agg_c1.sink.aggs[0].filter_mask_idx == 0u);
        agg_ir.sink.aggs[0].filter_mask_idx = 0u;
        assert(CanonicalizeStageIR(agg_ir, agg_c2, ab2, as2, err));
        assert(as1 == as2);

        // Dict U32 code feeding VARCHAR aggregate val_dtype is accepted.
        StageIR dict_agg{};
        dict_agg.kind = StageKind::AGG_UNGROUPED;
        dict_agg.sink.kind = StageKind::AGG_UNGROUPED;
        dict_agg.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        dict_agg.columns.push_back({TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_REF, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        dict_agg.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                                   TENZZA_DTYPE_U32, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        dict_agg.sink.num_aggs = 1u;
        dict_agg.sink.aggs[0] = {TENZZA_AGG_OP_COUNT, TENZZA_DTYPE_VARCHAR, TENZZA_DTYPE_I64,
                                 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(ValidateStageIR(dict_agg, err));
    }

    // 4. P2: CanUseInListBitset boundary spans (INT64_MIN..INT64_MAX, span 63 vs 64).
    {
        const uint64_t imin = static_cast<uint64_t>(INT64_MIN);
        const uint64_t imax = static_cast<uint64_t>(INT64_MAX);
        assert(!CanUseInListBitset(TENZZA_DTYPE_I64, {imin, imax}));
        assert(CanUseInListBitset(TENZZA_DTYPE_I64, {imin, imin + 63ULL}));
        assert(!CanUseInListBitset(TENZZA_DTYPE_I64, {imin, imin + 64ULL}));
        assert(CanUseInListBitset(TENZZA_DTYPE_I32, {static_cast<uint64_t>(-32LL), 31ULL}));
        assert(!CanUseInListBitset(TENZZA_DTYPE_I32, {static_cast<uint64_t>(-32LL), 32ULL}));
        assert(CanUseInListBitset(TENZZA_DTYPE_U64, {100ULL, 163ULL}));
        assert(!CanUseInListBitset(TENZZA_DTYPE_U64, {100ULL, 164ULL}));
    }

    // 5. P2: NaN / -0.0 float literal bit preservation, 5-arg vs 6-arg canonicalization parity,
    //    CASE_WHEN/COALESCE/IS_NULL lowering, count > 256 & STRING_PRED_REF >= 255 fail-closed,
    //    and StageColLoadTable dtype conflict & non-aliasing.
    {
        TenzzaColumnView col = MakeFlatCol(TENZZA_DTYPE_F64, 1u);
        TenzzaExprProgramDesc p{};
        p.num_instructions = 6u;
        p.output_reg = 5u;
        p.output_dtype = TENZZA_DTYPE_F64;
        p.num_inputs = 1u;
        p.max_live_regs = 6u;
        const uint64_t neg_zero_bits = 0x8000000000000000ULL;
        const uint64_t qnan_bits = 0x7FF8000000000000ULL;
        p.instructions[0] = {TENZZA_EOP_COLUMN, 0u, 0u, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u, 0LL, 0ULL};
        p.instructions[1] = {TENZZA_EOP_IS_NULL, 1u, 0u, kStageNoReg, kStageNoReg, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
        p.instructions[2] = {TENZZA_EOP_CONSTANT, 2u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u, static_cast<int64_t>(neg_zero_bits), 0ULL};
        p.instructions[3] = {TENZZA_EOP_CONSTANT, 3u, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u, static_cast<int64_t>(qnan_bits), 0ULL};
        p.instructions[4] = {TENZZA_EOP_COALESCE, 4u, 0u, 2u, kStageNoReg, TENZZA_DTYPE_F64, 0u, 0u, 0LL, 0ULL};
        p.instructions[5] = {TENZZA_EOP_CASE_WHEN, 5u, 1u, 3u, 4u, TENZZA_DTYPE_F64, 0u, 0u, 0LL, 0ULL};

        StageIR raw, c5, c6;
        StageLiteralBindings raw_lit, b5, b6;
        StageSignature s5, s6;
        assert(LowerExprProgramToStageIR(p, &col, 1u, TENZZA_DTYPE_F64, raw, raw_lit, err));
        assert(raw.instrs[2].const_slot_idx == 0u && raw.instrs[3].const_slot_idx == 1u);
        assert(CanonicalizeStageIR(raw, c5, b5, s5, err));
        assert(CanonicalizeStageIR(raw, &raw_lit, c6, b6, s6, err));
        assert(s5 == s6 && b5 == b6 && c5 == c6);
        assert(b5.words.size() == 2u && b5.words[0] == neg_zero_bits && b5.words[1] == qnan_bits);

        // Fail-closed count > 256 and STRING_PRED_REF src0_reg == 255.
        assert(!LowerExprProgramToStageIR(p, &col, 257u, TENZZA_DTYPE_F64, raw, raw_lit, err));
        TenzzaExprProgramDesc bad_sp{};
        bad_sp.num_instructions = 1u;
        bad_sp.output_reg = 0u;
        bad_sp.output_dtype = TENZZA_DTYPE_BOOL;
        bad_sp.instructions[0] = {TENZZA_EOP_STRING_PRED_REF, 0u, 255u, kStageNoReg, kStageNoReg, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
        assert(!LowerExprProgramToStageIR(bad_sp, nullptr, 0u, TENZZA_DTYPE_BOOL, raw, raw_lit, err));

        // StageColLoadTable dtype conflict & distinct-column non-aliasing.
        StageColLoadTable tbl;
        bool conflict = false;
        assert(tbl.Intern({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u}, &conflict) == 0u);
        assert(!conflict);
        assert(tbl.Intern({TENZZA_DTYPE_F64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u}, &conflict) == kStageInvalidLoadId);
        assert(conflict);
        assert(tbl.Intern({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 2u, 0u, kStageNoReg, 0u}, &conflict) == 1u);
        assert(tbl.Intern({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 1u, 1u, 0u, kStageNoReg, 0u}, &conflict) == 2u);
        assert(tbl.Intern({TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, 1u, 0u, kStageNoReg, 0u}, &conflict) == 3u);
        assert(tbl.Size() == 4u);
    }

    // 6. P1 #3: StageModuleCache sync job-stealing & concurrent Clear(true) race
    //    (zero stale .bin resurrection and sync caller never receives bogus MISS_ENQUEUED).
    {
        std::mutex mu;
        std::condition_variable cv;
        bool blocker_started = false;
        bool release_blocker = false;
        bool sync_compile_started = false;
        bool release_sync_compile = false;
        std::atomic<int> blocker_compiles{0};
        std::atomic<int> stolen_compiles{0};
        std::atomic<int> race_compiles{0};
        std::mutex disk_mu;
        std::vector<std::string> disk_files;

        StageCompileCallbacks cb{};
        cb.compile_to_binary = [&](const StageCompileRequest &req,
                                   std::vector<uint8_t> &out,
                                   const std::atomic<bool> &) -> bool {
            if (req.key.ir_hash == "e5expr_block_worker") {
                blocker_compiles.fetch_add(1, std::memory_order_relaxed);
                std::unique_lock<std::mutex> lk(mu);
                blocker_started = true;
                cv.notify_all();
                cv.wait(lk, [&] { return release_blocker; });
            } else if (req.key.ir_hash == "e5expr_steal_me") {
                stolen_compiles.fetch_add(1, std::memory_order_relaxed);
            } else if (req.key.ir_hash == "e5expr_clear_race") {
                const int n = race_compiles.fetch_add(1, std::memory_order_relaxed);
                if (n == 0) {
                    std::unique_lock<std::mutex> lk(mu);
                    sync_compile_started = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return release_sync_compile; });
                }
            }
            out.assign(req.key.ir_hash.begin(), req.key.ir_hash.end());
            return true;
        };
        cb.load_binary = [](const StageCacheKey &,
                            const std::vector<uint8_t> &bytes,
                            const std::atomic<bool> &) -> StageModuleHandle {
            return std::make_shared<std::string>(bytes.begin(), bytes.end());
        };
        cb.store_disk = [&](const StageCacheKey &key, const std::vector<uint8_t> &) -> bool {
            std::lock_guard<std::mutex> lk(disk_mu);
            disk_files.push_back(key.ir_hash);
            return true;
        };
        cb.clear_disk = [&]() {
            std::lock_guard<std::mutex> lk(disk_mu);
            disk_files.clear();
        };

        StageModuleCache cache(16u, 8u, std::move(cb));
        StageModuleHandle mod;
        // Occupy worker with slow job, queue second job, then steal it synchronously!
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_block_worker"), mod) ==
               StageCacheStatus::MISS_ENQUEUED);
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return blocker_started; });
        }
        assert(cache.LookupOrEnqueueAsync(MakeReq("e5expr_steal_me"), mod) ==
               StageCacheStatus::MISS_ENQUEUED);
        assert(cache.LookupOrCompileSync(MakeReq("e5expr_steal_me"), mod) ==
               StageCacheStatus::COMPILED_SYNC);
        assert(stolen_compiles.load() == 1);
        assert(*std::static_pointer_cast<std::string>(mod) == "e5expr_steal_me");

        // Clear(true) while blocker_worker is mid-compile -> blocker must NEVER resurrect .bin!
        cache.Clear(/*clear_disk=*/true);
        {
            std::lock_guard<std::mutex> lk(mu);
            release_blocker = true;
        }
        cv.notify_all();
        // Wait for blocker worker to finish its stale compile before inspecting disk_files.
        for (int spin = 0; spin < 200 && cache.Stats().pending_jobs > 0u; ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        {
            std::lock_guard<std::mutex> lk(disk_mu);
            assert(disk_files.empty());
        }

        // Sync compile interrupted by Clear(true) MUST retry under new generation (never return MISS_ENQUEUED).
        StageCacheStatus sync_st = StageCacheStatus::MISS_ENQUEUED;
        StageModuleHandle race_mod;
        std::thread sync_th([&] {
            sync_st = cache.LookupOrCompileSync(MakeReq("e5expr_clear_race"), race_mod);
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return sync_compile_started; });
        }
        cache.Clear(/*clear_disk=*/true);
        {
            std::lock_guard<std::mutex> lk(mu);
            release_sync_compile = true;
        }
        cv.notify_all();
        sync_th.join();
        assert(sync_st == StageCacheStatus::COMPILED_SYNC);
        assert(race_mod != nullptr &&
               *std::static_pointer_cast<std::string>(race_mod) == "e5expr_clear_race");
        assert(race_compiles.load() == 2);
        {
            std::lock_guard<std::mutex> lk(disk_mu);
            // Only the post-Clear() generation's .bin is persisted (never the stale gen 0).
            assert(disk_files.size() == 1u && disk_files[0] == "e5expr_clear_race");
        }
    }
}

std::size_t CountOccurrences(const std::string &haystack, const std::string &needle) {
    if (needle.empty()) return 0u;
    std::size_t count = 0u;
    std::size_t pos = 0u;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

void AssertPortableNoCudaApiTokens(const std::string &src) {
    assert(src.find("cudaMalloc") == std::string::npos);
    assert(src.find("cudaFree") == std::string::npos);
    assert(src.find("cudaMemcpy") == std::string::npos);
    assert(src.find("cudaStream") == std::string::npos);
    assert(src.find("cudaDevice") == std::string::npos);
    assert(src.find("cuda_runtime") == std::string::npos);
    assert(src.find("__ballot_sync(0xffffffff") == std::string::npos);
    assert(src.find("__ballot_sync(0xFFFFFFFF") == std::string::npos);
    assert(src.find("__shfl") == std::string::npos);
    assert(src.find("__syncwarp") == std::string::npos);
}

void TestCudaHipDialectAndMinimalPrelude() {
    CudaHipDialect dialect;
    assert(dialect.Kind() == DialectKind::CUDA_HIP);
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_I8) == "int8_t");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_I16) == "int16_t");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_I32) == "int32_t");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_I64) == "Int");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_U8) == "uint8_t");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_U16) == "uint16_t");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_U32) == "uint32_t");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_U64) == "Word");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_F32) == "float");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_F64) == "double");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_BOOL) == "Byte");
    assert(dialect.ScalarTypeName(TENZZA_DTYPE_I128) == "Wide");
    assert(dialect.WideTypeName() == "Wide");
    assert(dialect.GlobalPtr("Word") == "Word* __restrict__");
    assert(dialect.ConstPtr("Word") == "const Word* __restrict__");
    assert(dialect.SharedDecl("Word", "s_buf", "[256]") == "__shared__ Word s_buf[256];");
    assert(dialect.BlockBarrier() == "__syncthreads();");
    assert(dialect.ThreadIdxX() == "threadIdx.x");
    assert(dialect.BlockIdxX() == "blockIdx.x");
    assert(dialect.BlockDimX() == "blockDim.x");
    assert(dialect.GridDimX() == "gridDim.x");
    assert(dialect.CanonicalizeNegZeroExpr(TENZZA_DTYPE_F32, "x") == "canonNegZeroF32(x)");
    assert(dialect.CanonicalizeNegZeroExpr(TENZZA_DTYPE_F64, "y") == "canonNegZeroF64(y)");
    assert(dialect.CanonicalizeNaNExpr(TENZZA_DTYPE_F64, "y") == "canonicalNaN(y)");

    std::string ballot_code;
    dialect.EmitWaveBallot64("pred", "w64", "s_wmask", "tid", "    ", ballot_code);
    assert(ballot_code.find("warpSize == 64") != std::string::npos);
    assert(ballot_code.find("__ballot(pred)") != std::string::npos);
    assert(ballot_code.find("__ballot_sync(~0u, pred)") != std::string::npos);
    AssertPortableNoCudaApiTokens(ballot_code);

    // Minimal prelude: simple kernel should NOT pull heavy decimal/calendar/comp helpers.
    StagePreludeFlags min_flags{};
    min_flags.int_arith = true;
    std::string min_prelude;
    dialect.EmitPrelude(min_flags, min_prelude);
    assert(min_prelude.find("arithmetic(") != std::string::npos);
    assert(min_prelude.find("upper()") != std::string::npos); // transitive limits flag
    assert(min_prelude.find("divModBits") == std::string::npos);
    assert(min_prelude.find("makeDate") == std::string::npos);
    assert(min_prelude.find("CompCache") == std::string::npos);
    AssertPortableNoCudaApiTokens(min_prelude);

    // Float bits prelude emits -0.0 canonicalizers strictly from .cpp.
    StagePreludeFlags flt_flags{};
    flt_flags.float_bits = true;
    flt_flags.order_key_f32 = true;
    flt_flags.order_key_f64 = true;
    std::string flt_prelude;
    dialect.EmitPrelude(flt_flags, flt_prelude);
    assert(flt_prelude.find("canonNegZeroF32") != std::string::npos);
    assert(flt_prelude.find("canonNegZeroF64") != std::string::npos);
    assert(flt_prelude.find("floatOrderKey") != std::string::npos);
    assert(flt_prelude.find("doubleOrderKey") != std::string::npos);
    AssertPortableNoCudaApiTokens(flt_prelude);
}

void TestFilterBitmaskInListBitsetSingleLoadAnd3VL() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // 1. 6-element compact integer IN-list on a FIXED_COMP_REF column referenced multiple times:
    //    must decode the column AT MOST ONCE and emit O(1) register bitset shift test.
    StageIR raw{};
    raw.kind = StageKind::FILTER_BITMASK;
    raw.sink.kind = StageKind::FILTER_BITMASK;
    for (int i = 0; i < 3; ++i) {
        raw.columns.push_back(
            {TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, 1u, 0u, 5u, 0u, kStageNoReg, 0u});
    }
    StageInListSpec il{};
    il.load_id = 0u;
    il.dtype = TENZZA_DTYPE_I32;
    il.use_bitset = 1u;
    il.raw_values = {static_cast<uint64_t>(-1LL), 0ULL, 1ULL, 2ULL, 3ULL, 6ULL};
    assert(CanUseInListBitset(TENZZA_DTYPE_I32, il.raw_values));
    raw.in_lists.push_back(il);
    // Also add an EXPR_PRED referencing duplicate raw column slot 2 (same orig_col_idx=5).
    raw.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                          TENZZA_DTYPE_I32, 0u, 0u, 2u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    raw.instrs.push_back({TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
                          TENZZA_DTYPE_I32, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, -10LL, 0ULL, 0u, {}});
    raw.instrs.push_back({TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg,
                          TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
    raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
    raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u});

    StageIR canon;
    StageLiteralBindings bind;
    StageSignature sig;
    assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
    assert(canon.col_loads.Size() == 1u);

    const StageEmitResult emitted = emitter.Emit(canon, sig);
    assert(emitted.ok && emitted.error.empty());
    assert(emitted.entry_name == "tenzza_stage_k_" + sig.FormatHex());
    assert(emitted.approx_smem_bytes > 0u && emitted.approx_smem_bytes < 48u * 1024u);
    AssertPortableNoCudaApiTokens(emitted.source);
    // Single column decode across both IN_LIST and EXPR_PRED!
    assert(CountOccurrences(emitted.source, "loadCompScalar(d_cols->d_comp[0u]") == 1u);
    // Block-setup bitset precomputation + O(1) register shift test in hot row loop!
    assert(emitted.source.find("s_in0_base") != std::string::npos);
    assert(emitted.source.find("s_in0_mask") != std::string::npos);
    assert(emitted.source.find("(((in0_mask >> f0_off) & 1ULL) != 0ULL)") != std::string::npos);
    assert(emitted.source.find("f0_val >= in0_base") != std::string::npos);
    // 1024-row tiles + portable wave64/warp32 ballot + fused popcount reduction!
    assert(emitted.source.find("1024ULL") != std::string::npos);
    assert(emitted.source.find("warpSize == 64") != std::string::npos);
    assert(emitted.source.find("atomicAddU64(d_popcount") != std::string::npos);

    // Changing IN-list values within compact span keeps identical signature and emitted source!
    raw.in_lists[0].raw_values = {100ULL, 101ULL, 102ULL, 103ULL, 104ULL, 107ULL};
    StageIR canon2;
    StageLiteralBindings bind2;
    StageSignature sig2;
    assert(CanonicalizeStageIR(raw, canon2, bind2, sig2, err));
    assert(sig2 == sig);
    const StageEmitResult emitted2 = emitter.Emit(canon2, sig2);
    assert(emitted2.ok && emitted2.source == emitted.source);

    // 2. NOT IN with has_null_entry == 1 (SQL 3VL: always FALSE/NULL in WHERE -> immediate reject).
    {
        StageIR not_in_null{};
        not_in_null.kind = StageKind::FILTER_BITMASK;
        not_in_null.sink.kind = StageKind::FILTER_BITMASK;
        not_in_null.columns.push_back(
            {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u});
        StageInListSpec spec{};
        spec.load_id = 0u;
        spec.dtype = TENZZA_DTYPE_I64;
        spec.negated = 1u;
        spec.has_null_entry = 1u;
        spec.use_bitset = 1u;
        spec.raw_values = {1ULL, 2ULL, 3ULL};
        not_in_null.in_lists.push_back(spec);
        not_in_null.filters.push_back(
            {static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        StageIR c;
        StageLiteralBindings b;
        StageSignature s;
        assert(CanonicalizeStageIR(not_in_null, c, b, s, err));
        const auto r = emitter.Emit(c, s);
        assert(r.ok);
        assert(r.source.find("NOT IN with NULL entry") != std::string::npos);
        assert(r.source.find("active = false; break;") != std::string::npos);
    }

    // 3. NOT IN without NULL entry + non-bitset wide-span / float IN scan (register reuse).
    {
        StageIR not_in_clean{};
        not_in_clean.kind = StageKind::FILTER_BITMASK;
        not_in_clean.sink.kind = StageKind::FILTER_BITMASK;
        not_in_clean.columns.push_back(
            {TENZZA_DTYPE_F64, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u});
        StageInListSpec spec{};
        spec.load_id = 0u;
        spec.dtype = TENZZA_DTYPE_F64;
        spec.negated = 1u;
        spec.has_null_entry = 0u;
        spec.use_bitset = 0u;
        spec.raw_values = {0x3FF0000000000000ULL, 0x7FF8000000000000ULL}; // 1.0, qNaN
        not_in_clean.in_lists.push_back(spec);
        not_in_clean.filters.push_back(
            {static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        StageIR c;
        StageLiteralBindings b;
        StageSignature s;
        assert(CanonicalizeStageIR(not_in_clean, c, b, s, err));
        const auto r = emitter.Emit(c, s);
        assert(r.ok);
        assert(r.source.find("if (!c0_ok) { active = false; break; }") != std::string::npos);
        assert(r.source.find("compare(c0_v, asDouble(") != std::string::npos);
        assert(r.source.find("if (f0_hit) { active = false; break; }") != std::string::npos);
    }
}

void TestSipBloomMayThrowOrderAndSourceKinds() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    // 1. SIP_BLOOM + may_throw ordering: x > 0 (clause 0) BEFORE 100 / x > 5 (clause 1) BEFORE SIP_BLOOM (clause 2).
    {
        StageIR ir{};
        ir.kind = StageKind::FILTER_BITMASK;
        ir.sink.kind = StageKind::FILTER_BITMASK;
        ir.has_input_filter_bitmask = 1u;
        ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u});
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, kStageNoReg,
                             TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_CONSTANT, 3u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 100LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_INT_DIV, 4u, 3u, 0u, kStageNoReg,
                             TENZZA_DTYPE_I64, kStageInstrFlagChecked, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_CONSTANT, 5u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 5LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_GREATER_THAN, 6u, 4u, 5u, kStageNoReg,
                             TENZZA_DTYPE_BOOL, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.sip_bloom = {1u, 1u, 1u};
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u});
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 1u, 6u, kStageNoSlot, 3u, 7u});
        ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u});

        StageIR canon;
        StageLiteralBindings bind;
        StageSignature sig;
        assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
        const auto res = emitter.Emit(canon, sig);
        assert(res.ok);
        AssertPortableNoCudaApiTokens(res.source);

        const std::size_t body_pos = res.source.find(res.entry_name);
        assert(body_pos != std::string::npos);
        const std::size_t pos_c0 = res.source.find("if (!r2.valid || !r2.value)", body_pos);
        const std::size_t pos_div = res.source.find("arithmetic<Int, 27>", body_pos);
        const std::size_t pos_sip = res.source.find("sipBloomTest(", body_pos);
        assert(pos_c0 != std::string::npos);
        assert(pos_div != std::string::npos);
        assert(pos_sip != std::string::npos);
        // Short-circuit barrier strictly preserved in emitted code order!
        assert(pos_c0 < pos_div);
        assert(pos_div < pos_sip);
        assert(res.source.find("d_cols->sip_has_zonemap") != std::string::npos);
        assert(res.source.find("d_in_filter") != std::string::npos);
    }

    // 2. Exact narrow-int width codegen + multi-col EXPR_PROJECT + dual_scalar_sum + all source kinds
    //    (FLAT, VARCHAR_DICT_REF, ROW_ID_ARANGE, INDEXED_GATHER).
    {
        StageIR ir{};
        ir.kind = StageKind::EXPR_PROJECT;
        ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.columns.push_back({TENZZA_DTYPE_I8, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        ir.columns.push_back({TENZZA_DTYPE_I16, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u});
        ir.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::ROW_ID_ARANGE, 0u, 0u, 2u, 0u, kStageNoReg, 0u});
        ir.columns.push_back({TENZZA_DTYPE_U32, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 3u, 0u, kStageNoReg, 0u});
        // Gather from build table 1 indexed by ROW_ID_ARANGE register r4.
        ir.columns.push_back({TENZZA_DTYPE_F64, StageSourceKind::INDEXED_GATHER, 1u, 1u, 7u, 0u, 4u, 0u});

        // r0 = col0 (I8), r1 = const(10, I8), r2 = ADD(r0, r1) -> I8 checked!
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I8, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_CONSTANT, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I8, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 10LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_ADD, 2u, 0u, 1u, kStageNoReg,
                             TENZZA_DTYPE_I8, kStageInstrFlagChecked, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        // r3 = ABS(col1: I16) -> I16 checked!
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 10u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I16, 0u, 0u, 1u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_ABS, 3u, 10u, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I16, kStageInstrFlagChecked, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        // r4 = ROW_ID_ARANGE, r5 = INDEXED_GATHER(table=1, index=r4), r6 = dict code (U32)
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 4u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, 2u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 5u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_F64, 0u, 0u, 4u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        ir.instrs.push_back({TENZZA_EOP_COLUMN, 6u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_U32, 0u, 0u, 3u, kStageNoSlot, 0LL, 0ULL, 0u, {}});

        ir.sink.num_project_cols = 4u;
        ir.sink.dual_scalar_sum = 1u;
        ir.sink.project_regs[0] = 5u; ir.sink.project_dtypes[0] = TENZZA_DTYPE_F64;
        ir.sink.project_regs[1] = 2u; ir.sink.project_dtypes[1] = TENZZA_DTYPE_I8;
        ir.sink.project_regs[2] = 3u; ir.sink.project_dtypes[2] = TENZZA_DTYPE_I16;
        ir.sink.project_regs[3] = 6u; ir.sink.project_dtypes[3] = TENZZA_DTYPE_U32;

        StageIR canon;
        StageLiteralBindings bind;
        StageSignature sig;
        assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
        const auto res = emitter.Emit(canon, sig);
        assert(res.ok);
        AssertPortableNoCudaApiTokens(res.source);
        // Exact narrow-int width codegen verified!
        assert(res.source.find("arithmetic<int8_t, 3>") != std::string::npos);
        assert(res.source.find("lower<int16_t>()") != std::string::npos);
        // All source kinds verified!
        assert(res.source.find("static_cast<Int>(r)") != std::string::npos);
        assert(res.source.find("INDEXED_GATHER table=1 col=7") != std::string::npos);
        assert(res.source.find("0xFFFFFFFFu") != std::string::npos); // VARCHAR_DICT NULL sentinel
        assert(res.source.find("atomicAddF64(d_dual_sum") != std::string::npos);
    }

    // 3. > 12 FIXED_COMP_REF columns: first 12 use SMEM CompCache, >= 12 fall back to L1 slow path!
    {
        StageIR ir{};
        ir.kind = StageKind::EXPR_PROJECT;
        ir.sink.kind = StageKind::EXPR_PROJECT;
        uint8_t acc_reg = kStageNoReg;
        uint8_t next_r = 0u;
        for (uint16_t c = 0u; c < 14u; ++c) {
            ir.columns.push_back(
                {TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, c, 0u, kStageNoReg, 0u});
            const uint8_t cr = next_r++;
            ir.instrs.push_back({TENZZA_EOP_COLUMN, cr, kStageNoReg, kStageNoReg, kStageNoReg,
                                 TENZZA_DTYPE_I64, 0u, 0u, c, kStageNoSlot, 0LL, 0ULL, 0u, {}});
            if (c == 0u) {
                acc_reg = cr;
            } else {
                const uint8_t ar = next_r++;
                ir.instrs.push_back({TENZZA_EOP_ADD, ar, acc_reg, cr, kStageNoReg,
                                     TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
                acc_reg = ar;
            }
        }
        ir.sink.num_project_cols = 1u;
        ir.sink.project_regs[0] = acc_reg;
        ir.sink.project_dtypes[0] = TENZZA_DTYPE_I64;

        StageIR canon;
        StageLiteralBindings bind;
        StageSignature sig;
        assert(CanonicalizeStageIR(ir, canon, bind, sig, err));
        const auto res = emitter.Emit(canon, sig);
        assert(res.ok);
        assert(res.source.find("kNumComp = 12u") != std::string::npos);
        assert(res.source.find("loadCompScalar(d_cols->d_comp[11u], 11u") != std::string::npos);
        assert(res.source.find("loadCompScalarSlow(&d_cols->d_comp[12u], 12u, r, nullptr)") != std::string::npos);
        assert(res.source.find("loadCompScalarSlow(&d_cols->d_comp[13u], 13u, r, nullptr)") != std::string::npos);
    }

    // 4. Pluggable StageSinkEmitterFn hook (for Slice J3) & fail-closed checks.
    {
        StageIR agg{};
        agg.kind = StageKind::AGG_UNGROUPED;
        agg.sink.kind = StageKind::AGG_UNGROUPED;
        agg.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        agg.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        agg.instrs.push_back({TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                              TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}});
        agg.sink.num_aggs = 1u;
        agg.sink.aggs[0] = {TENZZA_AGG_OP_COUNT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64,
                            0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        StageIR canon;
        StageLiteralBindings bind;
        StageSignature sig;
        assert(CanonicalizeStageIR(agg, canon, bind, sig, err));

        // Default StageEmitter auto-registers AGG_UNGROUPED; explicitly clearing it fails closed.
        assert(emitter.Emit(canon, sig).ok);
        StageEmitter empty_emitter(dialect);
        empty_emitter.RegisterSinkEmitter(StageKind::AGG_UNGROUPED, {});
        const auto fail_res = empty_emitter.Emit(canon, sig);
        assert(!fail_res.ok && !fail_res.error.empty());

        // Non-canonical IR (empty col_loads) fails closed.
        const auto non_canon = emitter.Emit(agg, sig);
        assert(!non_canon.ok && !non_canon.error.empty());

        // Register custom J3-style sink hook -> succeeds cleanly!
        StageEmitter hooked_emitter(dialect);
        hooked_emitter.RegisterSinkEmitter(
            StageKind::AGG_UNGROUPED,
            [](BrickEmitContext &ctx, uint32_t &smem_out, std::string &eout) -> bool {
                ctx.flags.block_chunk = true;
                ctx.flags.atomic_u64 = true;
                ctx.sections.AppendExtraParam(ctx.dialect.GlobalPtr("Word") + " d_agg_out");
                ctx.sections.block_setup =
                    "    Word row_begin = 0ULL, row_end = 0ULL;\n"
                    "    computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n"
                    "    Word local_cnt = 0ULL;\n";
                ctx.sections.row_body = "        const Word r = block_row + threadIdx.x;\n"
                                        "        if (r < row_end) {\n";
                if (!ComputeBrick::EmitExprCone(ctx, 0u, "            ", ctx.sections.row_body)) {
                    eout = ctx.error;
                    return false;
                }
                ctx.sections.row_body += "            if (r0.valid) ++local_cnt;\n        }\n";
                ctx.sections.block_finalize =
                    "    if (local_cnt) atomicAddU64(d_agg_out, local_cnt);\n";
                smem_out = 0u;
                return true;
            });
        const auto ok_res = hooked_emitter.Emit(canon, sig);
        assert(ok_res.ok && ok_res.source.find("Word* __restrict__ d_agg_out") != std::string::npos);
        assert(ok_res.source.find("atomicAddU64(d_agg_out, local_cnt)") != std::string::npos);
        AssertPortableNoCudaApiTokens(ok_res.source);
    }
}

void TestJ2ReviewFixesP0AndP1() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    auto make_proj_ir = [](std::vector<StageColumnInput> cols,
                           std::vector<StageExprInstr> instrs,
                           uint8_t out_reg,
                           int32_t out_dt) {
        StageIR ir{};
        ir.kind = StageKind::EXPR_PROJECT;
        ir.sink.kind = StageKind::EXPR_PROJECT;
        ir.columns = std::move(cols);
        ir.instrs = std::move(instrs);
        ir.sink.num_project_cols = 1u;
        ir.sink.project_regs[0] = out_reg;
        ir.sink.project_dtypes[0] = out_dt;
        return ir;
    };
    auto emit_ir = [&](const StageIR &raw, const StageEmitOptions &opts = {}) {
        StageIR canon;
        StageLiteralBindings bind;
        StageSignature sig;
        std::string cerr;
        assert(CanonicalizeStageIR(raw, canon, bind, sig, cerr));
        return emitter.Emit(canon, sig, opts);
    };

    // P0 #1: DuckDB 1.3.0 float-to-int convert<Dest, Src> wrap-on-lim parity.
    {
        StagePreludeFlags cf{};
        cf.casts = true;
        std::string prel;
        dialect.EmitPrelude(cf, prel);
        assert(prel.find("nearbyint(real)") != std::string::npos);
        assert(prel.find("rd == lim ? Dest(low) : Dest(rd)") != std::string::npos);
        assert(prel.find("rint(d)") == std::string::npos);
    }

    // P0 #2: Fail closed on temporal TENZZA_EOP_TRY_CAST (aux_u8 != 0).
    {
        StageIR bad = make_proj_ir(
            {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}},
            {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_TRY_CAST, 1u, 0u, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I32, 0u, 1u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}},
            1u, TENZZA_DTYPE_I32);
        const auto r_bad = emit_ir(bad);
        assert(!r_bad.ok && r_bad.error.find("temporal TRY_CAST") != std::string::npos);

        // Plain CAST with aux_u8 == 1 remains supported; TRY_CAST with aux_u8 == 0 remains supported.
        bad.instrs[1].opcode = TENZZA_EOP_CAST;
        assert(emit_ir(bad).ok);
        bad.instrs[1].opcode = TENZZA_EOP_TRY_CAST;
        bad.instrs[1].aux_u8 = 0u;
        assert(emit_ir(bad).ok);
    }

    // P0 #3: DECIMAL128_DIV rejects F64; DECIMAL_* rejects mismatched dtypes.
    {
        StageIR d128_f64 = make_proj_ir(
            {{TENZZA_DTYPE_I128, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
             {TENZZA_DTYPE_I128, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u}},
            {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I128, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I128, 0u, 0u, 1u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_DECIMAL128_DIV, 2u, 0u, 1u, kStageNoReg,
              TENZZA_DTYPE_F64, 0u, 38u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}},
            2u, TENZZA_DTYPE_F64);
        assert(!emit_ir(d128_f64).ok);

        // Valid DECIMAL128_DIV (I64 / I128 -> I128) succeeds.
        d128_f64.columns[0].dtype = TENZZA_DTYPE_I64;
        d128_f64.instrs[0].result_dtype = TENZZA_DTYPE_I64;
        d128_f64.instrs[2].result_dtype = TENZZA_DTYPE_I128;
        d128_f64.sink.project_dtypes[0] = TENZZA_DTYPE_I128;
        assert(emit_ir(d128_f64).ok);

        // Mismatched DECIMAL_ADD (I64 + I32 -> I64) fails closed.
        StageIR dec_mis = make_proj_ir(
            {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
             {TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u}},
            {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I64, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I32, 0u, 0u, 1u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_DECIMAL_ADD, 2u, 0u, 1u, kStageNoReg,
              TENZZA_DTYPE_I64, 0u, 18u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}},
            2u, TENZZA_DTYPE_I64);
        assert(!emit_ir(dec_mis).ok);
        dec_mis.columns[1].dtype = TENZZA_DTYPE_I64;
        dec_mis.instrs[1].result_dtype = TENZZA_DTYPE_I64;
        assert(emit_ir(dec_mis).ok);
    }

    // P1 #4: kLogicalCast ValidSpec / INTERVAL_KEY rejection & timestampPair prelude parity.
    {
        using namespace tenzza::expr::cast;
        StagePreludeFlags lf{};
        lf.logical_casts = true;
        std::string prel;
        dialect.EmitPrelude(lf, prel);
        assert(prel.find("timestampPair(int src, int dst)") != std::string::npos);
        assert(prel.find("const bool throws = !is_try || (sdom >= 4 && tp);") != std::string::npos);
        assert(prel.find("if (!tp) return missing<Dest>(throws);") != std::string::npos);

        // Invalid spec (NUMBER -> NUMBER) fails closed.
        const uint64_t bad_spec = Encode({NUMBER, NUMBER, 0u, 0u, 0u, 0u});
        StageIR lcast = make_proj_ir(
            {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}},
            {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I32, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_CAST, 1u, 0u, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I64, kLogicalCast, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, bad_spec, 0u, {}}},
            1u, TENZZA_DTYPE_I64);
        assert(!emit_ir(lcast).ok);

        // INTERVAL_KEY fails closed even on valid dtypes.
        const uint64_t iv_spec = Encode({INTERVAL_KEY, INTERVAL_KEY, 0u, 0u, 0u, 0u});
        StageIR iv_ir = make_proj_ir(
            {{TENZZA_DTYPE_I128, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}},
            {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I128, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_CAST, 1u, 0u, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I128, kLogicalCast, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, iv_spec, 0u, {}}},
            1u, TENZZA_DTYPE_I128);
        assert(!emit_ir(iv_ir).ok);

        // Valid DATE (I32) -> MICROS (I64) succeeds.
        lcast.instrs[1].imm_u64 = Encode({DATE, MICROS, 0u, 0u, 0u, 0u});
        assert(emit_ir(lcast).ok);
    }

    // P1 #5: comp_cfg_override honors smem_comp=0, smem_comp=2<4, clamps >num_comp, rejects >cap.
    {
        StageIR c4{};
        c4.kind = StageKind::EXPR_PROJECT;
        c4.sink.kind = StageKind::EXPR_PROJECT;
        uint8_t acc = 0u, nr = 0u;
        for (uint16_t c = 0u; c < 4u; ++c) {
            c4.columns.push_back(
                {TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, 0u, 0u, c, 0u, kStageNoReg, 0u});
            const uint8_t cr = nr++;
            c4.instrs.push_back({TENZZA_EOP_COLUMN, cr, kStageNoReg, kStageNoReg, kStageNoReg,
                                 TENZZA_DTYPE_I64, 0u, 0u, c, kStageNoSlot, 0LL, 0ULL, 0u, {}});
            if (c == 0u) {
                acc = cr;
            } else {
                const uint8_t ar = nr++;
                c4.instrs.push_back({TENZZA_EOP_ADD, ar, acc, cr, kStageNoReg,
                                     TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}});
                acc = ar;
            }
        }
        c4.sink.num_project_cols = 1u;
        c4.sink.project_regs[0] = acc;
        c4.sink.project_dtypes[0] = TENZZA_DTYPE_I64;

        StageEmitOptions opt0{};
        opt0.use_comp_cfg_override = true;
        opt0.comp_cfg_override.smem_comp = 0u;
        opt0.comp_cfg_override.need_const = true;
        opt0.comp_cfg_override.need_uncomp = true;
        const auto r0 = emit_ir(c4, opt0);
        assert(r0.ok);
        assert(r0.source.find("kNumComp = 0u") != std::string::npos);
        assert(r0.source.find("refreshCompCache") == std::string::npos);
        assert(CountOccurrences(r0.source, "loadCompScalarSlow(&d_cols->d_comp[") == 4u);

        StageEmitOptions opt2 = opt0;
        opt2.comp_cfg_override.smem_comp = 2u;
        const auto r2 = emit_ir(c4, opt2);
        assert(r2.ok);
        assert(r2.source.find("kNumComp = 2u") != std::string::npos);
        assert(r2.source.find("loadCompScalar(d_cols->d_comp[0u], 0u") != std::string::npos);
        assert(r2.source.find("loadCompScalar(d_cols->d_comp[1u], 1u") != std::string::npos);
        assert(r2.source.find("loadCompScalarSlow(&d_cols->d_comp[2u], 2u, r, nullptr)") != std::string::npos);
        assert(r2.source.find("loadCompScalarSlow(&d_cols->d_comp[3u], 3u, r, nullptr)") != std::string::npos);

        StageEmitOptions opt_hi = opt0;
        opt_hi.comp_cfg_override.smem_comp = 10u; // clamped to num_comp == 4
        const auto r_hi = emit_ir(c4, opt_hi);
        assert(r_hi.ok && r_hi.source.find("kNumComp = 4u") != std::string::npos);

        StageEmitOptions opt_bad = opt0;
        opt_bad.comp_cfg_override.smem_comp = kStageSmemCompCap + 1u;
        assert(!emit_ir(c4, opt_bad).ok);
    }

    // P1 #6: EmitWaveBallot64 emits trailing __syncthreads() in both warp32 branches (2 + 2 = 4).
    {
        std::string wb;
        dialect.EmitWaveBallot64("p", "w64", "s_wm", "tid", "    ", wb);
        assert(CountOccurrences(wb, "__syncthreads();") == 4u);
    }

    // P1 #7: Fail closed if in_row_do_loop == false; duplicate in_list_idx clauses use f0_*/f1_*.
    {
        StageIR dup{};
        dup.kind = StageKind::FILTER_BITMASK;
        dup.sink.kind = StageKind::FILTER_BITMASK;
        dup.columns.push_back({TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        StageInListSpec il{};
        il.load_id = 0u;
        il.dtype = TENZZA_DTYPE_I32;
        il.use_bitset = 1u;
        il.raw_values = {1ULL, 2ULL, 5ULL};
        dup.in_lists.push_back(il);
        dup.sip_bloom = {1u, 0u, 0u};
        dup.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        dup.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, 0u, 0u, 0u});
        StageIR c;
        StageLiteralBindings b;
        StageSignature s;
        assert(CanonicalizeStageIR(dup, c, b, s, err));

        // Direct FilterBrick call outside do-while loop fails closed.
        BrickEmitContext bad_ctx(c, dialect);
        assert(!bad_ctx.in_row_do_loop);
        std::string dummy;
        assert(!FilterBrick::EmitFilterClause(bad_ctx, 0u, "active", "    ", dummy));
        assert(!FilterBrick::EmitSipBloom(bad_ctx, "active", "    ", dummy));

        // Full StageEmitter emits distinct clause-scoped f0_* and f1_* locals.
        const auto r_dup = emitter.Emit(c, s);
        assert(r_dup.ok);
        assert(r_dup.source.find("f0_val") != std::string::npos);
        assert(r_dup.source.find("f1_val") != std::string::npos);
        assert(r_dup.source.find("f0_hit") != std::string::npos);
        assert(r_dup.source.find("f1_hit") != std::string::npos);
    }

    // P1 #8: Fail-closed operand/result dtype guards in ComputeBrick.
    {
        auto two_col_op = [&](uint8_t op, int32_t dt0, int32_t dt1, int32_t out_dt) {
            return make_proj_ir(
                {{dt0, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
                 {dt1, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u}},
                {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                  static_cast<uint8_t>(dt0), 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
                 {TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
                  static_cast<uint8_t>(dt1), 0u, 0u, 1u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
                 {op, 2u, 0u, 1u, kStageNoReg, static_cast<uint8_t>(out_dt), 0u, 0u,
                  kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}},
                2u, out_dt);
        };
        auto one_col_op = [&](uint8_t op, int32_t dt0, int32_t out_dt) {
            return make_proj_ir(
                {{dt0, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}},
                {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                  static_cast<uint8_t>(dt0), 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
                 {op, 1u, 0u, kStageNoReg, kStageNoReg, static_cast<uint8_t>(out_dt), 0u, 0u,
                  kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}},
                1u, out_dt);
        };

        // Mismatched operand dtypes rejected:
        assert(!emit_ir(two_col_op(TENZZA_EOP_EQUAL, TENZZA_DTYPE_I32, TENZZA_DTYPE_I64, TENZZA_DTYPE_BOOL)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_EQUAL, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_IS_DISTINCT_FROM, TENZZA_DTYPE_I32, TENZZA_DTYPE_I64, TENZZA_DTYPE_BOOL)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_NULLIF, TENZZA_DTYPE_I64, TENZZA_DTYPE_I32, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_GREATEST, TENZZA_DTYPE_I64, TENZZA_DTYPE_I32, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_LEAST, TENZZA_DTYPE_I64, TENZZA_DTYPE_I32, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_COALESCE, TENZZA_DTYPE_I64, TENZZA_DTYPE_F64, TENZZA_DTYPE_I64)).ok);
        // Non-float SQRT/POW/LN/LOG10/EXP rejected; FLOOR on I64 allowed; float INT_DIV rejected.
        assert(!emit_ir(one_col_op(TENZZA_EOP_SQRT, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(one_col_op(TENZZA_EOP_LN, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(one_col_op(TENZZA_EOP_LOG10, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(one_col_op(TENZZA_EOP_EXP, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_POW, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64)).ok);
        assert(emit_ir(one_col_op(TENZZA_EOP_FLOOR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64)).ok);
        assert(!emit_ir(two_col_op(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64)).ok);

        // CASE_WHEN rejects non-BOOL condition and mismatched branch dtypes.
        StageIR cw = make_proj_ir(
            {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
             {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u},
             {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 2u, 0u, kStageNoReg, 0u}},
            {{TENZZA_EOP_COLUMN, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I32, 0u, 0u, 0u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_COLUMN, 1u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I64, 0u, 0u, 1u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_COLUMN, 2u, kStageNoReg, kStageNoReg, kStageNoReg,
              TENZZA_DTYPE_I64, 0u, 0u, 2u, kStageNoSlot, 0LL, 0ULL, 0u, {}},
             {TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, TENZZA_DTYPE_I64, 0u, 0u,
              kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}}},
            3u, TENZZA_DTYPE_I64);
        assert(!emit_ir(cw).ok); // non-BOOL cond
        cw.columns[0].dtype = TENZZA_DTYPE_BOOL;
        cw.instrs[0].result_dtype = TENZZA_DTYPE_BOOL;
        assert(emit_ir(cw).ok); // valid
        cw.columns[2].dtype = TENZZA_DTYPE_I32;
        cw.instrs[2].result_dtype = TENZZA_DTYPE_I32;
        assert(!emit_ir(cw).ok); // mismatched else branch
    }
}

void TestExprProjectLiteralNonLeakageAndRoundBinding() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;

    TenzzaColumnView column = MakeFlatCol(TENZZA_DTYPE_I64, 0u);
    TenzzaExprProgramDesc desc = MakeSimpleAddProgram(987654321LL, 0u);
    desc.instructions[2].dst_reg = 2u;
    desc.output_reg = 2u;
    desc.max_live_regs = 3u;

    StageIR raw, canon;
    StageLiteralBindings raw_lit, bind;
    StageSignature sig;
    auto lower_and_canon = [&]() {
        return LowerExprProgramToStageIR(desc, &column, 1u, desc.output_dtype, raw, raw_lit, err) &&
               CanonicalizeStageIR(raw, canon, bind, sig, err);
    };

    assert(lower_and_canon());
    const StageSignature original = sig;
    assert(bind.words.size() == 1u && bind.words[0] == 987654321ULL);
    assert(canon.instrs[1].const_slot_idx == 0u && canon.instrs[1].imm_i64 == 0LL);

    const StageEmitResult emitted = emitter.Emit(canon, sig);
    assert(emitted.ok && emitted.error.empty());
    assert(emitted.entry_name.starts_with("tenzza_stage_k_") &&
           emitted.source.find(emitted.entry_name) != std::string::npos);
    for (const char *token : {"extern \"C\"", "__global__", "d_consts", "d_abort_flag", "atomic"}) {
        assert(emitted.source.find(token) != std::string::npos);
    }
    for (const char *token :
         {"987654321", "#include", "store_table_hash", "store_col_idx", "SELECT ", "WHERE "}) {
        assert(emitted.source.find(token) == std::string::npos);
    }

    // Mutating literal values and table/storage metadata preserves signature and emitted source.
    desc.instructions[1].imm_i64 = -91LL;
    desc.instructions[1].imm_u64 = 42ULL;
    column.store_table_hash = 101ULL;
    column.store_col_idx = 4u;
    column.row_count = 900ULL;
    assert(lower_and_canon());
    assert(sig == original && bind.words.size() == 1u &&
           bind.words[0] == static_cast<uint64_t>(-91LL));
    const StageEmitResult next_emitted = emitter.Emit(canon, sig);
    assert(next_emitted.ok && next_emitted.source == emitted.source &&
           next_emitted.entry_name == emitted.entry_name);

    // Changing opcode changes structural signature; invalid dtype / instruction count fail closed.
    desc.instructions[2].opcode = TENZZA_EOP_MULTIPLY;
    assert(lower_and_canon() && sig != original);
    desc.instructions[1].result_type = TENZZA_DTYPE_VARCHAR;
    assert(!LowerExprProgramToStageIR(desc, &column, 1u, desc.output_dtype, raw, raw_lit, err));
    desc.instructions[1].result_type = TENZZA_DTYPE_I64;
    desc.num_instructions = TENZZA_EXPR_MAX_INSTRUCTIONS + 1u;
    assert(!LowerExprProgramToStageIR(desc, &column, 1u, desc.output_dtype, raw, raw_lit, err));

    // Single-immediate ROUND literal extraction: changing imm_i64 preserves signature & updates slot.
    TenzzaExprProgramDesc rdesc{};
    rdesc.num_inputs = 0u;
    rdesc.num_instructions = 2u;
    rdesc.max_live_regs = 2u;
    rdesc.output_reg = 1u;
    rdesc.output_dtype = TENZZA_DTYPE_I64;
    rdesc.instructions[0] = {TENZZA_EOP_CONSTANT, 0u, kStageNoReg, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, 987654321LL, 0ULL};
    rdesc.instructions[1] = {TENZZA_EOP_ROUND, 1u, 0u, kStageNoReg, kStageNoReg,
                             TENZZA_DTYPE_I64, 0u, 0u, 4LL, 0ULL};
    assert(LowerExprProgramToStageIR(rdesc, nullptr, 0u, TENZZA_DTYPE_I64, raw, raw_lit, err));
    assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
    const StageSignature rounded_sig = sig;
    assert(bind.words.size() == 2u && bind.words[1] == 4ULL);
    assert(canon.instrs[1].const_slot_idx == 1u && canon.instrs[1].imm_i64 == 0LL);

    rdesc.instructions[1].imm_i64 = -2LL;
    assert(LowerExprProgramToStageIR(rdesc, nullptr, 0u, TENZZA_DTYPE_I64, raw, raw_lit, err));
    assert(CanonicalizeStageIR(raw, canon, bind, sig, err));
    assert(sig == rounded_sig && bind.words.size() == 2u &&
           bind.words[1] == static_cast<uint64_t>(-2LL));
}

void TestLruCacheLifetime() {
    tenzza::common::runtime_utils::LruCache<int, int> cache(2u);
    cache.Put(1, std::make_shared<int>(11));
    cache.Put(2, std::make_shared<int>(22));
    auto active = cache.Get(1);
    std::weak_ptr<int> observed = active;
    auto retired = cache.Put(3, std::make_shared<int>(33));
    assert(*retired == 22 && cache.Size() == 2u && !cache.Get(2));
    cache.Put(4, std::make_shared<int>(44));
    assert(!cache.Get(1) && !observed.expired());
    cache.Clear();
    assert(!cache.Size() && *active == 11);
    active.reset();
    assert(observed.expired());
}

void CheckDynamicPoolLimits() {
    using tenzza::runtime::workspace::ComputeDynamicPoolLimits;
    using tenzza::runtime::workspace::MiB;
    constexpr uint64_t GiB = 1024ULL * MiB;

    // 1. Backwards-compatible 6-arg call on 24 GiB dedicated GPU.
    {
        const auto lim = ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 5ULL * GiB, 0ULL, 0ULL, 0ULL);
        assert(lim.max_cache_bytes == 4ULL * GiB);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
    }

    // 2. 24 GiB WDDM/WSL2 host with 5.5 GiB external VRAM: keep cache ~3.0-3.5 GiB and total
    //    store (5 GiB) + cache + external (5.5 GiB) comfortably below 16 GiB WDDM wall.
    {
        const uint64_t ext = (55ULL * GiB) / 10ULL;
        const uint64_t store = 5ULL * GiB;
        const auto lim = ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, store, 0ULL, 0ULL, 0ULL, ext);
        assert(lim.max_cache_bytes >= 3ULL * GiB);
        assert(lim.max_cache_bytes <= (36ULL * GiB) / 10ULL);
        assert(store + lim.max_cache_bytes + ext < 15ULL * GiB);
        assert(lim.soft_vram_ceiling < 14ULL * GiB);
        assert(lim.phys_vram_ceiling <= (145ULL * GiB) / 10ULL);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
    }

    // 3. 24 GiB dedicated Linux host with 0.5 GiB external VRAM stays at 4.0 GiB.
    {
        const auto lim =
            ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 5ULL * GiB, 0ULL, 0ULL, 0ULL, 512ULL * MiB);
        assert(lim.max_cache_bytes == 4ULL * GiB);
    }

    // 4. 80 GiB GPU stays capped <= 4.0 GiB unless TENZZA_POOL_MAX_MB overrides it.
    {
        const auto lim =
            ComputeDynamicPoolLimits(80ULL * GiB, 0ULL, 10ULL * GiB, 0ULL, 0ULL, 0ULL, 512ULL * MiB);
        assert(lim.max_cache_bytes == 4ULL * GiB);
        const auto ovr =
            ComputeDynamicPoolLimits(80ULL * GiB, 0ULL, 10ULL * GiB, 0ULL, 8ULL * GiB, 0ULL, 512ULL * MiB);
        assert(ovr.max_cache_bytes == 8ULL * GiB);
    }

    // 5. Small GPUs, explicit budgets, and extreme external pressure never underflow.
    for (uint64_t cap : {1ULL * GiB, 2ULL * GiB, 4ULL * GiB}) {
        const auto lim = ComputeDynamicPoolLimits(cap, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
        const auto exp = ComputeDynamicPoolLimits(24ULL * GiB, cap, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL);
        assert(exp.soft_vram_ceiling <= cap);
        assert(exp.max_cache_bytes <= std::max<uint64_t>(exp.warm_floor_bytes, cap / 2ULL));
    }
    {
        const auto extreme =
            ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 24ULL * GiB);
        assert(extreme.soft_vram_ceiling == 0ULL);
        assert(extreme.warm_floor_bytes == 0ULL);
        assert(extreme.max_cache_bytes == 0ULL);
        assert(extreme.max_block_bytes == 0ULL);
    }
}

void TestInlineStringPredBricksAndStageIR() {
    CudaHipDialect dialect;
    StageEmitter emitter(dialect);
    std::string err;
    auto ins_col = [](uint8_t d, uint8_t dt, uint16_t lid) -> StageExprInstr {
        return {TENZZA_EOP_COLUMN, d, kStageNoReg, kStageNoReg, kStageNoReg, dt, 0u, 0u, lid, kStageNoSlot, 0LL, 0ULL, 0u, {}};
    };
    auto ins_cst = [](uint8_t d, int64_t v) -> StageExprInstr {
        return {TENZZA_EOP_CONSTANT, d, kStageNoReg, kStageNoReg, kStageNoReg, TENZZA_DTYPE_I64, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, v, 0ULL, 0u, {}};
    };
    auto ins_bin = [](uint8_t op, uint8_t d, uint8_t a, uint8_t b, uint8_t dt) -> StageExprInstr {
        return {op, d, a, b, kStageNoReg, dt, 0u, 0u, kStageInvalidLoadId, kStageNoSlot, 0LL, 0ULL, 0u, {}};
    };

    // 1. POD builder packing: 0B, 16B, embedded NUL, P2-2 null pattern fail-closed (0xFFu).
    {
        const auto bm = MakeDictBitmapPredDev(nullptr, 128u, true);
        assert(bm.ptr0 == nullptr && bm.card_or_len == 128u && bm.invert == 1u);
        const char emb[4] = {'a', '\0', 'b', 'c'}, p16[17] = "0123456789abcdef";
        const auto f_emb = MakeFlatShortStrPredDev(nullptr, nullptr, nullptr, StageFlatShortStrOp::EQ, emb, 4u);
        assert(f_emb.pat_len == 4u && f_emb.op == 0u && (f_emb.pat_lo & 0xFFULL) == 'a' &&
               ((f_emb.pat_lo >> 8u) & 0xFFULL) == 0u && ((f_emb.pat_lo >> 16u) & 0xFFULL) == 'b' && ((f_emb.pat_lo >> 24u) & 0xFFULL) == 'c');
        const auto f16 = MakeFlatShortStrPredDev(nullptr, nullptr, nullptr, StageFlatShortStrOp::LIKE_PREFIX, p16, 16u);
        assert(f16.pat_len == 16u && f16.op == 2u && (f16.pat_lo & 0xFFULL) == '0' && ((f16.pat_hi >> 56u) & 0xFFULL) == 'f');
        assert(MakeFlatShortStrPredDev(nullptr, nullptr, nullptr, StageFlatShortStrOp::EQ, nullptr, 4u).pat_len == 0xFFu);
    }

    // 2. Validation rejections: pat_len>16, >4 preds, invalid op/kind, storage mismatch, DICT op/pat_len!=0, FLAT VARCHAR COLUMN.
    auto make_flat_str_filt = [](uint8_t op, uint8_t pat_len, uint8_t inv = 0u) {
        StageIR ir{}; ir.kind = StageKind::FILTER_BITMASK; ir.sink.kind = StageKind::FILTER_BITMASK;
        ir.columns.push_back({TENZZA_DTYPE_VARCHAR, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u});
        ir.inline_str_preds.push_back({StageInlineStrPredKind::FLAT_SHORT_STR, op, inv, pat_len, 0u, 0u});
        ir.filters.push_back({static_cast<uint8_t>(StageFilterClauseKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u});
        return ir;
    };
    {
        assert(!ValidateStageIR(make_flat_str_filt(0u, 17u), err) && !err.empty());
        assert(!ValidateStageIR(make_flat_str_filt(3u, 4u), err) && !err.empty());
        StageIR b = make_flat_str_filt(0u, 4u); b.inline_str_preds[0].kind = static_cast<StageInlineStrPredKind>(2u); assert(!ValidateStageIR(b, err));
        b = make_flat_str_filt(0u, 4u); for (uint32_t i = 0u; i < kStageMaxInlineStrPreds; ++i) b.inline_str_preds.push_back(b.inline_str_preds[0]);
        assert(b.inline_str_preds.size() == 5u && !ValidateStageIR(b, err));
        b = make_flat_str_filt(0u, 4u); b.filters[0].in_list_idx = 1u; assert(!ValidateStageIR(b, err));
        b = make_flat_str_filt(0u, 4u); b.columns[0].dtype = TENZZA_DTYPE_I64; assert(!ValidateStageIR(b, err));
        b = make_flat_str_filt(0u, 4u); b.columns[0].source_kind = StageSourceKind::VARCHAR_DICT_REF; assert(!ValidateStageIR(b, err));
        b = make_flat_str_filt(0u, 0u); b.inline_str_preds[0].kind = StageInlineStrPredKind::DICT_BITMAP; assert(!ValidateStageIR(b, err));
        b = make_flat_str_filt(1u, 0u); b.columns[0].source_kind = StageSourceKind::VARCHAR_DICT_REF; b.inline_str_preds[0].kind = StageInlineStrPredKind::DICT_BITMAP; assert(!ValidateStageIR(b, err));
        b = make_flat_str_filt(0u, 3u); b.columns[0].source_kind = StageSourceKind::VARCHAR_DICT_REF; b.inline_str_preds[0].kind = StageInlineStrPredKind::DICT_BITMAP; assert(!ValidateStageIR(b, err));
        b = make_flat_str_filt(0u, 4u); b.instrs.push_back(ins_col(0u, TENZZA_DTYPE_VARCHAR, 0u)); assert(!ValidateStageIR(b, err));
    }

    // 3. Signature invariance across pat_len ("https://" vs "http://"), op/invert sensitivity, emitted guards, 0-pred invariance.
    {
        StageIR c1, c2, c_neq, c_inv; StageLiteralBindings b1, b2, b_neq, b_inv; StageSignature s1, s2, s_neq, s_inv;
        assert(CanonicalizeStageIR(make_flat_str_filt(2u, 8u, 0u), c1, b1, s1, err));
        assert(CanonicalizeStageIR(make_flat_str_filt(2u, 7u, 0u), c2, b2, s2, err));
        assert(s1 == s2 && c1 == c2 && c1.inline_str_preds[0].pat_len == 0u);
        assert(CanonicalizeStageIR(make_flat_str_filt(1u, 8u, 0u), c_neq, b_neq, s_neq, err));
        assert(CanonicalizeStageIR(make_flat_str_filt(2u, 8u, 1u), c_inv, b_inv, s_inv, err));
        assert(s_neq != s1 && s_inv != s1);
        const StageEmitResult r1 = emitter.Emit(c1, s1), r2 = emitter.Emit(c2, s2);
        assert(r1.ok && r2.ok && r1.source == r2.source && r1.source.find("Cell<Byte>") != std::string::npos && r1.source.find("Val<Byte>") == std::string::npos);
        assert(r1.source.find("if (!sp.ptr0 || sp.pat_len > 16u || sp.op > 2u) return missing<Byte>();") != std::string::npos);
        assert(r1.source.find("if (sp.pat_len > 0u && len > 0u && !sp.ptr1) return missing<Byte>();") != std::string::npos);
        assert(r1.source.find("d_inline_spreds") != std::string::npos && r1.source.find("stageEvalFlatShortStrPred") != std::string::npos && r1.source.find("stageEvalDictBitmapPred") == std::string::npos);

        StageIR plain{}; plain.kind = StageKind::FILTER_BITMASK; plain.sink.kind = StageKind::FILTER_BITMASK;
        plain.columns.push_back({TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u});
        plain.instrs = {ins_col(0u, TENZZA_DTYPE_I64, 0u), ins_cst(1u, 5LL), ins_bin(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL)};
        plain.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u});
        StageIR pc; StageLiteralBindings pb; StageSignature ps;
        assert(CanonicalizeStageIR(plain, pc, pb, ps, err));
        const StageEmitResult pr = emitter.Emit(pc, ps);
        assert(pr.ok && pr.source.find("d_inline_spreds") == std::string::npos);
    }

    // 4. Cost ordering, single-decode dedup, EXPR_PROJECT/AGG_UNGROUPED/ProbeBrick+inline, P1-2 unreferenced struct, may_throw barrier, P1-3 4 unsupported sinks.
    {
        StageIR g{}; g.kind = StageKind::AGG_GROUPED; g.sink.kind = StageKind::AGG_GROUPED; g.sink.agg_mode = StageAggMode::SMEM_HASH;
        g.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u},
                     {TENZZA_DTYPE_VARCHAR, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u},
                     {TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 2u, 0u, kStageNoReg, 0u}};
        g.instrs = {ins_col(0u, TENZZA_DTYPE_I64, 0u), ins_cst(1u, 10LL), ins_bin(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL), ins_col(3u, TENZZA_DTYPE_U32, 2u)};
        g.inline_str_preds = {{StageInlineStrPredKind::FLAT_SHORT_STR, 2u, 0u, 5u, 1u, 0u}, {StageInlineStrPredKind::DICT_BITMAP, 0u, 0u, 0u, 2u, 0u}};
        g.filters = {{static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u},
                     {static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u},
                     {static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 1u, 0u, 0u}};
        g.sink.num_keys = 1u; g.sink.key_regs[0] = 3u; g.sink.key_dtypes[0] = TENZZA_DTYPE_U32; g.sink.key_is_dict_u32[0] = 1u;
        g.sink.num_aggs = 1u; g.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        StageIR gc; StageLiteralBindings gb; StageSignature gs;
        assert(CanonicalizeStageIR(g, gc, gb, gs, err) && gc.filters.size() == 3u);
        assert(gc.filters[0].kind == static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED) && gc.filters[0].in_list_idx == 1u);
        assert(gc.filters[1].kind == static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED) && gc.filters[1].in_list_idx == 0u);
        assert(gc.filters[2].kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED));
        const StageEmitResult gr = emitter.Emit(gc, gs);
        assert(gr.ok && gr.source.find("code >= sp.card_or_len") != std::string::npos && gr.source.find("stageEvalDictBitmapPred") != std::string::npos &&
               gr.source.find("stageEvalFlatShortStrPred") != std::string::npos && gr.source.find("d_inline_spreds") != std::string::npos);
        assert(CountOccurrences(gr.source, "d_cols->d_flat[" + std::to_string(gc.inline_str_preds[1].col_load_id) + "u].data") == 1u);

        StageIR proj{}; proj.kind = StageKind::EXPR_PROJECT; proj.sink.kind = StageKind::EXPR_PROJECT;
        proj.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}, {TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_TRANSIENT, 1u, 0u, 1u, 0u, kStageNoReg, 0u}};
        proj.instrs = {ins_col(0u, TENZZA_DTYPE_I64, 0u)};
        proj.inline_str_preds = {{StageInlineStrPredKind::DICT_BITMAP, 0u, 1u, 0u, 1u, 0u}};
        proj.filters = {{static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u}};
        proj.sink.num_project_cols = 1u; proj.sink.project_regs[0] = 0u; proj.sink.project_dtypes[0] = TENZZA_DTYPE_I64;
        StageIR c; StageLiteralBindings b; StageSignature s;
        assert(CanonicalizeStageIR(proj, c, b, s, err) && emitter.Emit(c, s).ok);

        StageIR a0{}; a0.kind = StageKind::AGG_UNGROUPED; a0.sink.kind = StageKind::AGG_UNGROUPED; a0.sink.agg_mode = StageAggMode::UNGROUPED_A0;
        a0.columns = {{TENZZA_DTYPE_VARCHAR, StageSourceKind::FLAT, 1u, 0u, 0u, 0u, kStageNoReg, 0u}, {TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u}};
        a0.instrs = {ins_col(0u, TENZZA_DTYPE_I64, 1u)};
        a0.inline_str_preds = {{StageInlineStrPredKind::FLAT_SHORT_STR, 2u, 0u, 5u, 0u, 0u}};
        a0.filters = {{static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u}};
        a0.sink.num_aggs = 1u; a0.sink.aggs[0] = {TENZZA_AGG_OP_SUM_I128, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, 0u, 1u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(CanonicalizeStageIR(a0, c, b, s, err));
        const StageEmitResult a0r = emitter.Emit(c, s);
        assert(a0r.ok && a0r.source.find("d_inline_spreds") != std::string::npos && a0r.source.find("stageEvalFlatShortStrPred") != std::string::npos);

        // P1-2: unreferenced inline_str_preds still emits struct StageInlineStrPredDev
        StageIR unref{}; unref.kind = StageKind::FILTER_BITMASK; unref.sink.kind = StageKind::FILTER_BITMASK;
        unref.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}, {TENZZA_DTYPE_VARCHAR, StageSourceKind::FLAT, 1u, 0u, 1u, 0u, kStageNoReg, 0u}};
        unref.instrs = {ins_col(0u, TENZZA_DTYPE_I64, 0u), ins_cst(1u, 5LL), ins_bin(TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL)};
        unref.inline_str_preds = {{StageInlineStrPredKind::FLAT_SHORT_STR, 0u, 0u, 3u, 1u, 0u}};
        unref.filters = {{static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, 2u, kStageNoSlot, 0u, 3u}};
        assert(CanonicalizeStageIR(unref, c, b, s, err));
        const StageEmitResult ur = emitter.Emit(c, s);
        assert(ur.ok && ur.source.find("struct alignas(8) StageInlineStrPredDev") != std::string::npos && ur.source.find("d_inline_spreds") != std::string::npos);

        // P1-4: may_throw barrier prevents DICT_BITMAP from crossing throwing EXPR_PRED
        StageIR bar{}; bar.kind = StageKind::FILTER_BITMASK; bar.sink.kind = StageKind::FILTER_BITMASK;
        bar.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}, {TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 1u, 0u, kStageNoReg, 0u}};
        bar.instrs = {ins_col(0u, TENZZA_DTYPE_I64, 0u), ins_cst(1u, 100LL), ins_bin(TENZZA_EOP_DIVIDE, 2u, 1u, 0u, TENZZA_DTYPE_I64), ins_bin(TENZZA_EOP_GREATER_THAN, 3u, 2u, 0u, TENZZA_DTYPE_BOOL)};
        bar.inline_str_preds = {{StageInlineStrPredKind::DICT_BITMAP, 0u, 0u, 0u, 1u, 0u}};
        bar.filters = {{static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 1u, 3u, kStageNoSlot, 0u, 4u}, {static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u}};
        assert(CanonicalizeStageIR(bar, c, b, s, err) && c.filters.size() == 2u &&
               c.filters[0].kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED) && c.filters[0].may_throw == 1u &&
               c.filters[1].kind == static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED));

        // P1-4: ProbeBrick + INLINE_STR_PRED emission combo
        StageIR prb{}; prb.kind = StageKind::AGG_GROUPED; prb.sink.kind = StageKind::AGG_GROUPED; prb.sink.agg_mode = StageAggMode::GLOBAL_HASH;
        prb.columns = {{TENZZA_DTYPE_I32, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}, {TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_REF, 1u, 0u, 1u, 0u, kStageNoReg, 0u}};
        prb.instrs = {ins_col(0u, TENZZA_DTYPE_I32, 0u)};
        StageProbeSpec pspec{}; pspec.kind = StageProbeKind::UNIQUE_INNER; pspec.build_table_id = 1u; pspec.num_keys = 1u;
        pspec.key_regs[0] = 0u; pspec.key_dtypes[0] = TENZZA_DTYPE_I32; pspec.out_build_rid_reg = 1u; pspec.is_build_key_unique = 1u;
        prb.probes = {pspec}; prb.inline_str_preds = {{StageInlineStrPredKind::DICT_BITMAP, 0u, 0u, 0u, 1u, 0u}};
        prb.filters = {{static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u}};
        prb.sink.num_keys = 1u; prb.sink.key_regs[0] = 0u; prb.sink.key_dtypes[0] = TENZZA_DTYPE_I32;
        prb.sink.num_aggs = 1u; prb.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
        assert(CanonicalizeStageIR(prb, c, b, s, err));
        const StageEmitResult prbr = emitter.Emit(c, s);
        assert(prbr.ok && prbr.source.find("d_probes") != std::string::npos && prbr.source.find("d_inline_spreds") != std::string::npos);

        // P1-3: ValidateStageIR upfront rejects ALL 4 unsupported sinks (and StageEmitter::Emit fails closed).
        for (StageKind sk : {StageKind::TOPN_BLOCK, StageKind::RADIX_SCATTER, StageKind::POST_AGG_FINALIZE, StageKind::MULTI_SINK}) {
            StageIR bad{}; bad.kind = sk; bad.sink.kind = sk;
            bad.columns = {{TENZZA_DTYPE_I64, StageSourceKind::FLAT, 0u, 0u, 0u, 0u, kStageNoReg, 0u}, {TENZZA_DTYPE_VARCHAR, StageSourceKind::FLAT, 0u, 0u, 1u, 0u, kStageNoReg, 0u}};
            bad.instrs = {ins_col(0u, TENZZA_DTYPE_I64, 0u)};
            bad.inline_str_preds = {{StageInlineStrPredKind::FLAT_SHORT_STR, 0u, 0u, 3u, 1u, 0u}};
            bad.filters = {{static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, 0u, 0u, 0u}};
            if (sk == StageKind::TOPN_BLOCK) { bad.sink.limit_k = 10u; bad.sink.num_order_keys = 1u; bad.sink.order_keys[0] = {0u, 0u, 0u, 0u, TENZZA_DTYPE_I64}; }
            else if (sk == StageKind::RADIX_SCATTER) { bad.sink.num_hash_keys = 1u; bad.sink.hash_key_regs[0] = 0u; bad.sink.num_radix_bits = 4u; }
            else if (sk == StageKind::POST_AGG_FINALIZE) { bad.sink.num_project_cols = 1u; bad.sink.project_regs[0] = 0u; bad.sink.project_dtypes[0] = TENZZA_DTYPE_I64; }
            else { bad.sink.num_keys = 1u; bad.sink.key_regs[0] = 0u; bad.sink.key_dtypes[0] = TENZZA_DTYPE_I64; bad.sink.num_aggs = 1u;
                   bad.sink.aggs[0] = {TENZZA_AGG_OP_COUNT_STAR, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, kStageNoReg, 0u, 0u, 0u, 0u, TENZZA_AGG_VAL_IDENTITY, {}};
                   bad.sink.num_sub_sinks = 2u; bad.sink.sub_sinks[0] = {StageAggMode::GLOBAL_HASH, 1u, {0u, 0u}}; bad.sink.sub_sinks[1] = {StageAggMode::UNGROUPED_A0, 0u, {0u, 0u}}; }
            assert(!ValidateStageIR(bad, err) && err.find("inline_str_preds unsupported") != std::string::npos);
            assert(!emitter.Emit(bad, StageSignature{}).ok);
        }
    }
}

} // namespace

int main() {
    TestStageCachePrefixes();
    TestLowerAndCanonicalizeLiteralInvariance();
    TestColLoadTableDeduplication();
    TestMayThrowBarrierAndValidationFailClosed();
    TestDiskAndSeedCacheIsolation();
    TestStageModuleCacheLifecycleAndB5();
    TestReviewHardeningAndEdgeCases();
    TestCudaHipDialectAndMinimalPrelude();
    TestFilterBitmaskInListBitsetSingleLoadAnd3VL();
    TestSipBloomMayThrowOrderAndSourceKinds();
    TestJ2ReviewFixesP0AndP1();
    TestExprProjectLiteralNonLeakageAndRoundBinding();
    TestLruCacheLifetime();
    CheckDynamicPoolLimits();
    TestInlineStringPredBricksAndStageIR();
    std::puts("stage_ir_test: ALL PASSED");
    return 0;
}
