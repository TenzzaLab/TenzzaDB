// SPDX-License-Identifier: Apache-2.0
// General, query-agnostic core StageIR skeleton catalog for self-prewarmed seed cache.
// Constructs StageIR shapes matching stage_runtime.cpp canonicalization bit-for-bit so
// cold queries hit prewarmed read-only seed binaries with zero runtime JIT compilation.

#include "expr/jit_codegen/stage_prewarm_catalog.hpp"

#include <unordered_set>
#include <utility>

namespace tenzza::jit {
namespace {

class StageIrBuilder {
public:
    explicit StageIrBuilder(StageKind kind, bool has_input_filter = false) {
        ir_.kind = kind;
        ir_.target_cap_flags = kStageTargetCapNone;
        ir_.has_input_filter_bitmask = has_input_filter ? 1u : 0u;
        ir_.num_string_preds = 0u;
        ir_.sink.kind = kind;
    }

    uint16_t AddCol(int32_t dtype,
                    StageSourceKind source_kind = StageSourceKind::FLAT,
                    bool has_nulls = false) {
        StageColumnInput col{};
        col.dtype = dtype;
        col.source_kind = source_kind;
        col.has_nulls = has_nulls ? 1u : 0u;
        col.source_table_id = 0u;
        col.orig_col_idx = static_cast<uint16_t>(ir_.columns.size());
        col.canonical_slot = 0u;
        col.index_reg = kStageNoReg;
        ir_.columns.push_back(col);
        return col.orig_col_idx;
    }

    uint8_t EmitCol(uint16_t col_idx, int32_t result_dtype) {
        StageExprInstr ins{};
        ins.opcode = TENZZA_EOP_COLUMN;
        ins.dst_reg = next_reg_++;
        ins.result_dtype = static_cast<uint8_t>(result_dtype);
        ins.load_id = col_idx;
        ir_.instrs.push_back(ins);
        return ins.dst_reg;
    }

    uint8_t EmitConst(int32_t dtype, int64_t imm = 0LL) {
        StageExprInstr ins{};
        ins.opcode = TENZZA_EOP_CONSTANT;
        ins.dst_reg = next_reg_++;
        ins.result_dtype = static_cast<uint8_t>(dtype);
        ins.imm_i64 = imm;
        ir_.instrs.push_back(ins);
        return ins.dst_reg;
    }

    uint8_t EmitBin(uint8_t opcode,
                    int32_t result_dtype,
                    uint8_t src0,
                    uint8_t src1,
                    uint8_t flags = 0u) {
        StageExprInstr ins{};
        ins.opcode = opcode;
        ins.dst_reg = next_reg_++;
        ins.src0_reg = src0;
        ins.src1_reg = src1;
        ins.result_dtype = static_cast<uint8_t>(result_dtype);
        ins.flags = flags;
        ir_.instrs.push_back(ins);
        return ins.dst_reg;
    }

    uint8_t EmitCast(int32_t src_dtype,
                     int32_t dst_dtype,
                     uint8_t src0,
                     uint8_t flags = 0u) {
        StageExprInstr ins{};
        ins.opcode = TENZZA_EOP_CAST;
        ins.dst_reg = next_reg_++;
        ins.src0_reg = src0;
        ins.result_dtype = static_cast<uint8_t>(dst_dtype);
        ins.flags = flags;
        ins.aux_u8 = static_cast<uint8_t>(src_dtype);
        ins.imm_u64 = 0ULL;
        ir_.instrs.push_back(ins);
        return ins.dst_reg;
    }

    uint8_t EmitCase(int32_t result_dtype, uint8_t cond_r, uint8_t then_r, uint8_t else_r) {
        StageExprInstr ins{};
        ins.opcode = TENZZA_EOP_CASE_WHEN;
        ins.dst_reg = next_reg_++;
        ins.src0_reg = cond_r;
        ins.src1_reg = then_r;
        ins.src2_reg = else_r;
        ins.result_dtype = static_cast<uint8_t>(result_dtype);
        ir_.instrs.push_back(ins);
        return ins.dst_reg;
    }

    void AddExprFilter(uint8_t pred_reg) {
        StageFilterClause clause{};
        clause.kind = static_cast<uint8_t>(StageFilterKind::EXPR_PRED);
        clause.may_throw = 0u;
        clause.pred_reg = pred_reg;
        clause.in_list_idx = kStageNoSlot;
        ir_.filters.push_back(clause);
    }

    void AddInListBitsetFilter(uint16_t col_idx,
                               int32_t dtype,
                               uint16_t num_values,
                               bool negated = false) {
        StageInListSpec spec{};
        spec.load_id = col_idx;
        spec.dtype = dtype;
        spec.negated = negated ? 1u : 0u;
        spec.has_null_entry = 0u;
        spec.use_bitset = 1u;
        spec.num_values = num_values;
        spec.raw_values.reserve(num_values);
        for (uint16_t i = 0u; i < num_values; ++i) {
            spec.raw_values.push_back(static_cast<uint64_t>(i + 1u));
        }
        const uint16_t idx = static_cast<uint16_t>(ir_.in_lists.size());
        ir_.in_lists.push_back(std::move(spec));

        StageFilterClause clause{};
        clause.kind = static_cast<uint8_t>(StageFilterKind::IN_LIST);
        clause.may_throw = 0u;
        clause.pred_reg = kStageNoReg;
        clause.in_list_idx = idx;
        ir_.filters.push_back(clause);
    }

    void SetProjectSink(uint8_t reg, int32_t dtype) {
        ir_.sink.kind = StageKind::EXPR_PROJECT;
        ir_.sink.num_project_cols = 1u;
        ir_.sink.dual_scalar_sum = 0u;
        ir_.sink.project_regs[0] = reg;
        ir_.sink.project_dtypes[0] = dtype;
    }

    void InitAggSink(StageAggMode mode, bool has_global_filter = false) {
        ir_.sink.kind = ir_.kind;
        ir_.sink.agg_mode = mode;
        ir_.sink.has_global_filter_bitmask = has_global_filter ? 1u : 0u;
        ir_.sink.track_overflow_flag = 1u;
    }

    void AddAggKey(uint16_t col_idx, int32_t key_dtype, bool is_dict_u32 = false) {
        const int32_t load_dt = is_dict_u32 ? TENZZA_DTYPE_U32 : key_dtype;
        const uint8_t kreg = EmitCol(col_idx, load_dt);
        const uint8_t k = ir_.sink.num_keys++;
        ir_.sink.key_regs[k] = kreg;
        ir_.sink.key_dtypes[k] = load_dt;
        ir_.sink.key_is_dict_u32[k] = is_dict_u32 ? 1u : 0u;
    }

    void AddAggCountStar() {
        const uint8_t a = ir_.sink.num_aggs++;
        StageAggItemSpec item{};
        item.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        item.val_dtype = TENZZA_DTYPE_I64;
        item.out_dtype = TENZZA_DTYPE_I64;
        item.val_reg = kStageNoReg;
        item.has_val = 0u;
        item.has_filter_mask = 0u;
        item.filter_mask_idx = a;
        item.checked_i128 = 0u;
        item.val_transform = TENZZA_AGG_VAL_IDENTITY;
        ir_.sink.aggs[a] = item;
    }

    void AddAggCol(int32_t agg_op, uint16_t col_idx, int32_t val_dtype, int32_t out_dtype) {
        const uint8_t vreg = EmitCol(col_idx, val_dtype);
        const uint8_t a = ir_.sink.num_aggs++;
        StageAggItemSpec item{};
        item.agg_op = agg_op;
        item.val_dtype = val_dtype;
        item.out_dtype = out_dtype;
        item.val_reg = vreg;
        item.has_val = 1u;
        item.has_filter_mask = 0u;
        item.filter_mask_idx = a;
        item.checked_i128 = 0u;
        item.val_transform = TENZZA_AGG_VAL_IDENTITY;
        ir_.sink.aggs[a] = item;
    }

    void InitTopKSink(uint32_t limit_k, uint32_t offset_m = 0u, bool stable_tiebreak = true) {
        ir_.sink.kind = StageKind::TOPN_BLOCK;
        ir_.sink.limit_k = limit_k;
        ir_.sink.offset_m = offset_m;
        ir_.sink.stable_tiebreak = stable_tiebreak ? 1u : 0u;
    }

    void AddOrderKey(uint16_t col_idx, int32_t dtype, bool desc, bool nulls_first = false) {
        const uint8_t kreg = EmitCol(col_idx, dtype);
        const uint8_t k = ir_.sink.num_order_keys++;
        StageOrderKeySpec spec{};
        spec.key_reg = kreg;
        spec.dtype = dtype;
        spec.desc = desc ? 1u : 0u;
        spec.nulls_first = nulls_first ? 1u : 0u;
        ir_.sink.order_keys[k] = spec;
    }

    StageIR Finish() { return std::move(ir_); }

private:
    StageIR ir_{};
    uint8_t next_reg_ = 0u;
};

void Push(std::vector<StagePrewarmSkeleton> &out, std::string name, StageIR ir) {
    out.push_back(StagePrewarmSkeleton{std::move(name), std::move(ir)});
}

void AppendExprProjectSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    // 1. I64 col + const (checked SQL arithmetic)
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I64, 1LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r0, r1, kStageInstrFlagChecked);
        b.SetProjectSink(r2, TENZZA_DTYPE_I64);
        Push(out, "expr_i64_add_const_checked_nn", b.Finish());
    }
    // 2. I64 col0 + col1 (checked SQL arithmetic)
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint16_t c1 = b.AddCol(TENZZA_DTYPE_I64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I64);
        const uint8_t r1 = b.EmitCol(c1, TENZZA_DTYPE_I64);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r0, r1, kStageInstrFlagChecked);
        b.SetProjectSink(r2, TENZZA_DTYPE_I64);
        Push(out, "expr_i64_add_col_checked_nn", b.Finish());
    }
    // 3. I64 affine (col * c1 + c2, checked SQL arithmetic, non-null)
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I64, 3LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, r0, r1, kStageInstrFlagChecked);
        const uint8_t r3 = b.EmitConst(TENZZA_DTYPE_I64, 7LL);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r2, r3, kStageInstrFlagChecked);
        b.SetProjectSink(r4, TENZZA_DTYPE_I64);
        Push(out, "expr_i64_affine_checked_nn", b.Finish());
    }
    // 4. I64 affine (col * c1 + c2, unchecked C ABI arithmetic, nullable)
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, /*has_nulls=*/true);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I64, 3LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, r0, r1, 0u);
        const uint8_t r3 = b.EmitConst(TENZZA_DTYPE_I64, 7LL);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r2, r3, 0u);
        b.SetProjectSink(r4, TENZZA_DTYPE_I64);
        Push(out, "expr_i64_affine_unchecked_null", b.Finish());
    }
    // 5. I32 col0 - col1 (checked SQL arithmetic)
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint16_t c1 = b.AddCol(TENZZA_DTYPE_I32);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitCol(c1, TENZZA_DTYPE_I32);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I32, r0, r1, kStageInstrFlagChecked);
        b.SetProjectSink(r2, TENZZA_DTYPE_I32);
        Push(out, "expr_i32_sub_col_checked_nn", b.Finish());
    }
    // 6. F64 col0 * col1
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_F64);
        const uint16_t c1 = b.AddCol(TENZZA_DTYPE_F64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_F64);
        const uint8_t r1 = b.EmitCol(c1, TENZZA_DTYPE_F64);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, r0, r1, 0u);
        b.SetProjectSink(r2, TENZZA_DTYPE_F64);
        Push(out, "expr_f64_mul_col_nn", b.Finish());
    }
    // 7. F64 col0 * (const - col1)
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_F64);
        const uint16_t c1 = b.AddCol(TENZZA_DTYPE_F64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_F64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_F64, 0LL);
        const uint8_t r2 = b.EmitCol(c1, TENZZA_DTYPE_F64);
        const uint8_t r3 = b.EmitBin(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_F64, r1, r2, 0u);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, r0, r3, 0u);
        b.SetProjectSink(r4, TENZZA_DTYPE_F64);
        Push(out, "expr_f64_mul_sub_const_nn", b.Finish());
    }
    // 8. I64 range comparison: (col0 >= c1) AND (col0 <= c2) -> BOOL
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I64, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, r0, r1);
        const uint8_t r3 = b.EmitConst(TENZZA_DTYPE_I64, 100LL);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_LESS_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, r0, r3);
        const uint8_t r5 = b.EmitBin(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, r2, r4);
        b.SetProjectSink(r5, TENZZA_DTYPE_BOOL);
        Push(out, "expr_i64_ge_and_le_const_nn", b.Finish());
    }
    // 9. CASE WHEN col0 > const THEN col1 ELSE const END
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint16_t c1 = b.AddCol(TENZZA_DTYPE_I64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I64, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, r0, r1);
        const uint8_t r3 = b.EmitCol(c1, TENZZA_DTYPE_I64);
        const uint8_t r4 = b.EmitConst(TENZZA_DTYPE_I64, 0LL);
        const uint8_t r5 = b.EmitCase(TENZZA_DTYPE_I64, r2, r3, r4);
        b.SetProjectSink(r5, TENZZA_DTYPE_I64);
        Push(out, "expr_i64_case_gt_const_nn", b.Finish());
    }
    // 10. CAST(I32 -> I64) (checked SQL cast)
    {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitCast(TENZZA_DTYPE_I32, TENZZA_DTYPE_I64, r0, kStageInstrFlagChecked);
        b.SetProjectSink(r1, TENZZA_DTYPE_I64);
        Push(out, "expr_cast_i32_to_i64_checked_nn", b.Finish());
    }
}

void AppendFilterBitmaskSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    // 12. FLAT I32 col = const (non-null)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 1LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, r0, r1);
        b.AddExprFilter(r2);
        Push(out, "filt_flat_i32_eq_const_nn", b.Finish());
    }
    // FIXED_COMP_REF I32 col = const (resident compressed table scan)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, false);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 1LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, r0, r1);
        b.AddExprFilter(r2);
        Push(out, "filt_comp_i32_eq_const_nn", b.Finish());
    }
    // 13. FLAT I32 col <> const (non-null)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_NOT_EQUAL, TENZZA_DTYPE_BOOL, r0, r1);
        b.AddExprFilter(r2);
        Push(out, "filt_flat_i32_ne_const_nn", b.Finish());
    }
    // 14. FLAT I32/DATE half-open range: col >= c1 AND col < c2 (non-null)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, r0, r1);
        const uint8_t r3 = b.EmitConst(TENZZA_DTYPE_I32, 365LL);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, r0, r3);
        b.AddExprFilter(r2);
        b.AddExprFilter(r4);
        Push(out, "filt_flat_i32_ge_and_lt_nn", b.Finish());
    }
    // 15. FIXED_COMP_REF I32/DATE half-open range: col >= c1 AND col < c2 (non-null)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, false);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, r0, r1);
        const uint8_t r3 = b.EmitConst(TENZZA_DTYPE_I32, 365LL);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, r0, r3);
        b.AddExprFilter(r2);
        b.AddExprFilter(r4);
        Push(out, "filt_comp_i32_ge_and_lt_nn", b.Finish());
    }
    // 16. FLAT I64 closed range: col >= c1 AND col <= c2 (non-null)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I64, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, r0, r1);
        const uint8_t r3 = b.EmitConst(TENZZA_DTYPE_I64, 1000LL);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_LESS_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, r0, r3);
        b.AddExprFilter(r2);
        b.AddExprFilter(r4);
        Push(out, "filt_flat_i64_ge_and_le_nn", b.Finish());
    }
    // 17. FLAT F64 open range: col > c1 AND col < c2 (non-null)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_F64);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_F64);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_F64, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, r0, r1);
        const uint8_t r3 = b.EmitConst(TENZZA_DTYPE_F64, 0LL);
        const uint8_t r4 = b.EmitBin(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, r0, r3);
        b.AddExprFilter(r2);
        b.AddExprFilter(r4);
        Push(out, "filt_flat_f64_gt_and_lt_nn", b.Finish());
    }
    // 18. FLAT 2-col nullable filter: col0 > c1 AND col1 < c2
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FLAT, /*has_nulls=*/true);
        const uint16_t c1 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FLAT, /*has_nulls=*/true);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 10LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, r0, r1);
        const uint8_t r3 = b.EmitCol(c1, TENZZA_DTYPE_I32);
        const uint8_t r4 = b.EmitConst(TENZZA_DTYPE_I32, 90LL);
        const uint8_t r5 = b.EmitBin(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, r3, r4);
        b.AddExprFilter(r2);
        b.AddExprFilter(r5);
        Push(out, "filt_flat_2col_i32_gt_and_lt_null", b.Finish());
    }
    // FIXED_COMP_REF I32 IN-list bitset (4 values, resident compressed table scan)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, false);
        b.AddInListBitsetFilter(c0, TENZZA_DTYPE_I32, /*num_values=*/4u, /*negated=*/false);
        Push(out, "filt_comp_i32_in_bitset4_nn", b.Finish());
    }
    // 20. FLAT I32 IN-list bitset (4 values, non-null)
    {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32);
        b.AddInListBitsetFilter(c0, TENZZA_DTYPE_I32, /*num_values=*/4u, /*negated=*/false);
        Push(out, "filt_flat_i32_in_bitset4_nn", b.Finish());
    }
}

void AppendAggUngroupedSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    // 21. COUNT(*)
    {
        StageIrBuilder b(StageKind::AGG_UNGROUPED);
        b.InitAggSink(StageAggMode::UNGROUPED_A0);
        b.AddAggCountStar();
        Push(out, "agg_u_count_star", b.Finish());
    }
    // COUNT(*) WHERE col0(I32, FIXED_COMP_REF) > const (resident compressed table scan)
    {
        StageIrBuilder b(StageKind::AGG_UNGROUPED);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, false);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, r0, r1);
        b.AddExprFilter(r2);
        b.InitAggSink(StageAggMode::UNGROUPED_A0);
        b.AddAggCountStar();
        Push(out, "agg_u_count_star_filt_comp_i32_gt_nn", b.Finish());
    }
    // 23. SUM(I64) -> I128
    {
        StageIrBuilder b(StageKind::AGG_UNGROUPED);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::UNGROUPED_A0);
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, c0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        Push(out, "agg_u_sum_i64_nn", b.Finish());
    }
    // 24. SUM(F64) -> F64
    {
        StageIrBuilder b(StageKind::AGG_UNGROUPED);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_F64);
        b.InitAggSink(StageAggMode::UNGROUPED_A0);
        b.AddAggCol(TENZZA_AGG_OP_SUM_F64, c0, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64);
        Push(out, "agg_u_sum_f64_nn", b.Finish());
    }
    // 25. MIN(I64), MAX(I64)
    {
        StageIrBuilder b(StageKind::AGG_UNGROUPED);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::UNGROUPED_A0);
        b.AddAggCol(TENZZA_AGG_OP_MIN, c0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64);
        b.AddAggCol(TENZZA_AGG_OP_MAX, c0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64);
        Push(out, "agg_u_minmax_i64_nn", b.Finish());
    }
    // 26. COUNT(*), SUM(I64), AVG(I64)
    {
        StageIrBuilder b(StageKind::AGG_UNGROUPED);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::UNGROUPED_A0);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, c0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        b.AddAggCol(TENZZA_AGG_OP_AVG, c0, TENZZA_DTYPE_I64, TENZZA_DTYPE_F64);
        Push(out, "agg_u_cnt_sum_avg_i64_nn", b.Finish());
    }
    // 27. COUNT(*), SUM(I64), MIN(I64), MAX(I64) WHERE col0(I32) > const (nullable)
    {
        StageIrBuilder b(StageKind::AGG_UNGROUPED);
        const uint16_t c0 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FLAT, /*has_nulls=*/true);
        const uint16_t c1 = b.AddCol(TENZZA_DTYPE_I64, StageSourceKind::FLAT, /*has_nulls=*/true);
        const uint8_t r0 = b.EmitCol(c0, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.EmitConst(TENZZA_DTYPE_I32, 0LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, r0, r1);
        b.AddExprFilter(r2);
        b.InitAggSink(StageAggMode::UNGROUPED_A0);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, c1, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        b.AddAggCol(TENZZA_AGG_OP_MIN, c1, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64);
        b.AddAggCol(TENZZA_AGG_OP_MAX, c1, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64);
        Push(out, "agg_u_cnt_sum_minmax_i64_filt_null", b.Finish());
    }
}

void AppendAggGroupedSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    // SMEM_HASH 1-key I32 (FIXED_COMP_REF): COUNT(*), SUM(I64 FIXED_COMP_REF)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I32, StageSourceKind::FIXED_COMP_REF, false);
        const uint16_t v0 = b.AddCol(TENZZA_DTYPE_I64, StageSourceKind::FIXED_COMP_REF, false);
        b.InitAggSink(StageAggMode::SMEM_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_I32);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        Push(out, "agg_g_smem_1k_comp_i32_cnt_sum_nn", b.Finish());
    }
    // 29. SMEM_HASH 1-key I64: COUNT(*)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::SMEM_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_I64);
        b.AddAggCountStar();
        Push(out, "agg_g_smem_1k_i64_cnt_nn", b.Finish());
    }
    // 30. SMEM_HASH 1-key I32: COUNT(*), SUM(I64)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint16_t v0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::SMEM_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_I32);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        Push(out, "agg_g_smem_1k_i32_cnt_sum_nn", b.Finish());
    }
    // 31. SMEM_HASH 1-key I64: COUNT(*), SUM(I64), MIN(I64), MAX(I64)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint16_t v0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::SMEM_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_I64);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        b.AddAggCol(TENZZA_AGG_OP_MIN, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64);
        b.AddAggCol(TENZZA_AGG_OP_MAX, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64);
        Push(out, "agg_g_smem_1k_i64_cnt_sum_minmax_nn", b.Finish());
    }
    // 32. GLOBAL_HASH 1-key I32: COUNT(*), SUM(I64)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint16_t v0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::GLOBAL_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_I32);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        Push(out, "agg_g_global_1k_i32_cnt_sum_nn", b.Finish());
    }
    // 33. GLOBAL_HASH 1-key I64: COUNT(*), SUM(I64)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint16_t v0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::GLOBAL_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_I64);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        Push(out, "agg_g_global_1k_i64_cnt_sum_nn", b.Finish());
    }
    // 34. DIRECT_ARRAY 1-key I32: COUNT(*), SUM(I64)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint16_t v0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::DIRECT_ARRAY);
        b.AddAggKey(k0, TENZZA_DTYPE_I32);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        Push(out, "agg_g_direct_1k_i32_cnt_sum_nn", b.Finish());
    }
    // 35. SMEM_HASH 1-key DictCodeU32 (VARCHAR_DICT_REF): COUNT(*)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_VARCHAR, StageSourceKind::VARCHAR_DICT_REF, false);
        b.InitAggSink(StageAggMode::SMEM_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_U32, /*is_dict_u32=*/true);
        b.AddAggCountStar();
        Push(out, "agg_g_smem_1k_dict_cnt_nn", b.Finish());
    }
    // 36. SMEM_HASH 2-key (I32, I32): COUNT(*), SUM(I64)
    {
        StageIrBuilder b(StageKind::AGG_GROUPED);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I32);
        const uint16_t k1 = b.AddCol(TENZZA_DTYPE_I32);
        const uint16_t v0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitAggSink(StageAggMode::SMEM_HASH);
        b.AddAggKey(k0, TENZZA_DTYPE_I32);
        b.AddAggKey(k1, TENZZA_DTYPE_I32);
        b.AddAggCountStar();
        b.AddAggCol(TENZZA_AGG_OP_SUM_I128, v0, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128);
        Push(out, "agg_g_smem_2k_i32_i32_cnt_sum_nn", b.Finish());
    }
}

void AppendTopKSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    // 37. TOPN_BLOCK 1-key I64 DESC NULLS LAST, LIMIT 10
    {
        StageIrBuilder b(StageKind::TOPN_BLOCK);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitTopKSink(/*limit_k=*/10u, /*offset_m=*/0u, /*stable_tiebreak=*/true);
        b.AddOrderKey(k0, TENZZA_DTYPE_I64, /*desc=*/true, /*nulls_first=*/false);
        Push(out, "topn_1k_i64_desc_k10_nn", b.Finish());
    }
    // 38. TOPN_BLOCK 1-key I64 ASC NULLS LAST, LIMIT 10
    {
        StageIrBuilder b(StageKind::TOPN_BLOCK);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitTopKSink(/*limit_k=*/10u, /*offset_m=*/0u, /*stable_tiebreak=*/true);
        b.AddOrderKey(k0, TENZZA_DTYPE_I64, /*desc=*/false, /*nulls_first=*/false);
        Push(out, "topn_1k_i64_asc_k10_nn", b.Finish());
    }
    // 39. TOPN_BLOCK 1-key F64 DESC NULLS LAST, LIMIT 10
    {
        StageIrBuilder b(StageKind::TOPN_BLOCK);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_F64);
        b.InitTopKSink(/*limit_k=*/10u, /*offset_m=*/0u, /*stable_tiebreak=*/true);
        b.AddOrderKey(k0, TENZZA_DTYPE_F64, /*desc=*/true, /*nulls_first=*/false);
        Push(out, "topn_1k_f64_desc_k10_nn", b.Finish());
    }
    // 40. TOPN_BLOCK 2-key (I64 DESC, I64 ASC) NULLS LAST, LIMIT 10
    {
        StageIrBuilder b(StageKind::TOPN_BLOCK);
        const uint16_t k0 = b.AddCol(TENZZA_DTYPE_I64);
        const uint16_t k1 = b.AddCol(TENZZA_DTYPE_I64);
        b.InitTopKSink(/*limit_k=*/10u, /*offset_m=*/0u, /*stable_tiebreak=*/true);
        b.AddOrderKey(k0, TENZZA_DTYPE_I64, /*desc=*/true, /*nulls_first=*/false);
        b.AddOrderKey(k1, TENZZA_DTYPE_I64, /*desc=*/false, /*nulls_first=*/false);
        Push(out, "topn_2k_i64_desc_i64_asc_k10_nn", b.Finish());
    }
}

} // namespace

std::vector<StagePrewarmSkeleton> BuildCoreStagePrewarmCatalog() {
    std::vector<StagePrewarmSkeleton> catalog;
    catalog.reserve(40u);
    AppendExprProjectSkeletons(catalog);
    AppendFilterBitmaskSkeletons(catalog);
    AppendAggUngroupedSkeletons(catalog);
    AppendAggGroupedSkeletons(catalog);
    AppendTopKSkeletons(catalog);
    return catalog;
}

bool BuildCanonicalStagePrewarmCatalog(std::vector<StageCanonicalSkeleton> &out,
                                       std::string &error_out) {
    out.clear();
    error_out.clear();
    const std::vector<StagePrewarmSkeleton> raw_catalog = BuildCoreStagePrewarmCatalog();
    out.reserve(raw_catalog.size());

    std::unordered_set<std::string> seen_hashes;
    seen_hashes.reserve(raw_catalog.size());

    for (const auto &entry : raw_catalog) {
        StageIR canon{};
        StageLiteralBindings bindings{};
        StageSignature sig{};
        std::string err;
        if (!CanonicalizeStageIR(entry.raw_ir, canon, bindings, sig, err)) {
            error_out = "catalog skeleton '" + entry.name + "' canonicalization failed: " + err;
            out.clear();
            return false;
        }
        if (!ValidateStageIR(canon, err)) {
            error_out = "catalog skeleton '" + entry.name + "' validation failed: " + err;
            out.clear();
            return false;
        }
        const std::string hex = sig.FormatHex();
        const std::string ir_hash = std::string(StageCachePrefix(canon.kind)) + hex;
        const std::string kernel_name = "tenzza_stage_k_" + hex;
        if (!seen_hashes.insert(ir_hash).second) {
            error_out = "duplicate catalog ir_hash detected on '" + entry.name + "': " + ir_hash;
            out.clear();
            return false;
        }
        out.push_back(StageCanonicalSkeleton{
            entry.name,
            std::move(canon),
            sig,
            ir_hash,
            kernel_name,
        });
    }
    return true;
}

} // namespace tenzza::jit
