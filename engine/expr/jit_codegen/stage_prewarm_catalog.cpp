// SPDX-License-Identifier: Apache-2.0
// General, query-agnostic table-driven StageIR skeleton catalog for self-prewarmed seed cache.
// Matches stage_runtime.cpp canonicalization bit-for-bit across EXPR_PROJECT, FILTER_BITMASK,
// AGG_UNGROUPED, AGG_GROUPED, TOPN_BLOCK, RADIX_SCATTER, ProbeBrick, and inline string preds.

#include "expr/jit_codegen/stage_prewarm_catalog.hpp"

#include <initializer_list>
#include <unordered_set>
#include <utility>

namespace tenzza::jit {
namespace {

constexpr auto kF = StageSourceKind::FLAT, kC = StageSourceKind::FIXED_COMP_REF;
constexpr auto kD = StageSourceKind::VARCHAR_DICT_REF, kS = StageSourceKind::VARCHAR_SHORT_STR128;
constexpr auto kG = StageSourceKind::INDEXED_GATHER;
constexpr int32_t I32 = TENZZA_DTYPE_I32, I64 = TENZZA_DTYPE_I64, U32 = TENZZA_DTYPE_U32;
constexpr int32_t F64 = TENZZA_DTYPE_F64, BL = TENZZA_DTYPE_BOOL, I128 = TENZZA_DTYPE_I128, VCH = TENZZA_DTYPE_VARCHAR;

struct AggItemDesc { int32_t op, vdt, odt; uint8_t slot, chk = 0u; };
constexpr AggItemDesc aCnt{TENZZA_AGG_OP_COUNT_STAR, I64, I64, 0xFFu}, aCntC{TENZZA_AGG_OP_COUNT, I64, I64, 0u};
constexpr AggItemDesc aSum64{TENZZA_AGG_OP_SUM_I128, I64, I128, 0u}, aSum32{TENZZA_AGG_OP_SUM_I128, I32, I128, 0u};
constexpr AggItemDesc aSumF{TENZZA_AGG_OP_SUM_F64, F64, F64, 0u}, aSumF1{TENZZA_AGG_OP_SUM_F64, F64, F64, 1u};
constexpr AggItemDesc aAvg64{TENZZA_AGG_OP_AVG, I64, F64, 0u}, aAvgF{TENZZA_AGG_OP_AVG, F64, F64, 0u}, aAvgF1{TENZZA_AGG_OP_AVG, F64, F64, 1u};
constexpr AggItemDesc aMin64{TENZZA_AGG_OP_MIN, I64, I64, 0u}, aMax64{TENZZA_AGG_OP_MAX, I64, I64, 0u};
constexpr AggItemDesc aMinF{TENZZA_AGG_OP_MIN, F64, F64, 0u}, aMinF1{TENZZA_AGG_OP_MIN, F64, F64, 1u}, aMaxF{TENZZA_AGG_OP_MAX, F64, F64, 0u};
constexpr AggItemDesc aDist32{TENZZA_AGG_OP_COUNT_DISTINCT, I32, I64, 0u};
constexpr AggItemDesc aDecS{TENZZA_AGG_OP_SUM_CHECKED_I128, I128, I128, 0u, 1u}, aDecA{TENZZA_AGG_OP_AVG_CHECKED_I128, I128, F64, 0u, 1u};

class StageIrBuilder {
public:
    explicit StageIrBuilder(StageKind kind, bool in_f = false) {
        ir_.kind = kind; ir_.has_input_filter_bitmask = in_f ? 1u : 0u; ir_.sink.kind = kind;
    }
    uint16_t AddCol(int32_t dt, StageSourceKind sk = kF, bool nl = false, uint8_t tid = 0u, uint8_t ireg = kStageNoReg, StageSourceKind gt = kF) {
        const uint16_t id = static_cast<uint16_t>(ir_.columns.size());
        ir_.columns.push_back({dt, sk, static_cast<uint8_t>(nl), tid, id, 0u, ireg, 0u, 0u, static_cast<uint8_t>(gt)});
        return id;
    }
    uint8_t EmitCol(uint16_t cid, int32_t dt) {
        StageExprInstr i{}; i.opcode = TENZZA_EOP_COLUMN; i.dst_reg = reg_++; i.result_dtype = static_cast<uint8_t>(dt); i.load_id = cid;
        ir_.instrs.push_back(i); return i.dst_reg;
    }
    uint8_t EmitConst(int32_t dt, int64_t imm = 0LL) {
        StageExprInstr i{}; i.opcode = TENZZA_EOP_CONSTANT; i.dst_reg = reg_++; i.result_dtype = static_cast<uint8_t>(dt); i.imm_i64 = imm;
        ir_.instrs.push_back(i); return i.dst_reg;
    }
    uint8_t EmitUnary(uint8_t op, int32_t dt, uint8_t s0, uint8_t fl = 0u, uint8_t aux = 0u) {
        StageExprInstr i{}; i.opcode = op; i.dst_reg = reg_++; i.src0_reg = s0; i.result_dtype = static_cast<uint8_t>(dt); i.flags = fl; i.aux_u8 = aux;
        ir_.instrs.push_back(i); return i.dst_reg;
    }
    uint8_t EmitBin(uint8_t op, int32_t dt, uint8_t s0, uint8_t s1, uint8_t fl = 0u, uint8_t aux = 0u, int64_t imm = 0LL) {
        StageExprInstr i{}; i.opcode = op; i.dst_reg = reg_++; i.src0_reg = s0; i.src1_reg = s1;
        i.result_dtype = static_cast<uint8_t>(dt); i.flags = fl; i.aux_u8 = aux; i.imm_i64 = imm;
        ir_.instrs.push_back(i); return i.dst_reg;
    }
    uint8_t EmitCmpConst(uint16_t cid, int32_t dt, uint8_t op, int64_t imm) {
        const uint8_t r0 = EmitCol(cid, dt), r1 = EmitConst(dt, imm);
        return EmitBin(op, BL, r0, r1);
    }
    uint8_t EmitCase(int32_t dt, uint8_t c, uint8_t t, uint8_t e) {
        StageExprInstr i{}; i.opcode = TENZZA_EOP_CASE_WHEN; i.dst_reg = reg_++; i.src0_reg = c; i.src1_reg = t; i.src2_reg = e;
        i.result_dtype = static_cast<uint8_t>(dt); ir_.instrs.push_back(i); return i.dst_reg;
    }
    void AddExprFilter(uint8_t r) { ir_.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, r, kStageNoSlot, 0u, 0u}); }
    void AddSipBloom(uint16_t cid, bool zm = false) {
        ir_.sip_bloom = {1u, static_cast<uint8_t>(zm), cid};
        ir_.filters.push_back({static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u});
    }
    void AddInBitset(uint16_t cid, int32_t dt, uint16_t nv = 4u, bool neg = false) {
        StageInListSpec sp{}; sp.load_id = cid; sp.dtype = dt; sp.negated = static_cast<uint8_t>(neg); sp.use_bitset = 1u; sp.num_values = nv;
        for (uint16_t j = 0u; j < nv; ++j) sp.raw_values.push_back(static_cast<uint64_t>(j + 1u));
        const uint16_t idx = static_cast<uint16_t>(ir_.in_lists.size()); ir_.in_lists.push_back(std::move(sp));
        ir_.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, idx, 0u, 0u});
    }
    void AddInlineStr(uint16_t cid, StageInlineStrPredKind pk, uint8_t op = 0u, uint8_t pl = 0u) {
        const uint16_t idx = static_cast<uint16_t>(ir_.inline_str_preds.size());
        ir_.inline_str_preds.push_back({pk, op, 0u, pl, cid, 0u});
        ir_.filters.push_back({static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED), 0u, kStageNoReg, idx, 0u, 0u});
    }
    uint8_t AddProbe(StageProbeKind k, uint8_t btid, uint8_t kr, int32_t kdt) {
        StageProbeStep st{}; st.kind = k; st.build_table_id = btid; st.num_keys = 1u; st.key_regs[0] = kr; st.key_dtypes[0] = kdt;
        st.is_build_key_unique = 1u; st.is_signed_key = (kdt >= TENZZA_DTYPE_I8 && kdt <= I64) ? 1u : 0u;
        if (k == StageProbeKind::UNIQUE_INNER || k == StageProbeKind::UNIQUE_LEFT || k == StageProbeKind::MARK) st.out_build_rid_reg = reg_++;
        ir_.probes.push_back(st); return st.out_build_rid_reg;
    }
    void SetProject(uint8_t r, int32_t dt) { ir_.sink.num_project_cols = 1u; ir_.sink.project_regs[0] = r; ir_.sink.project_dtypes[0] = dt; }
    void InitAgg(StageAggMode m, bool gf = false) { ir_.sink.agg_mode = m; ir_.sink.has_global_filter_bitmask = gf ? 1u : 0u; ir_.sink.track_overflow_flag = 1u; }
    void AddAggKey(uint16_t cid, int32_t dt, bool is_d = false, bool is_s = false) {
        const int32_t ldt = is_d ? U32 : dt; const uint8_t r = EmitCol(cid, ldt), k = ir_.sink.num_keys++;
        ir_.sink.key_regs[k] = r; ir_.sink.key_dtypes[k] = ldt; ir_.sink.key_is_dict_u32[k] = is_d ? 1u : 0u; ir_.sink.key_is_short_str128[k] = is_s ? 1u : 0u;
    }
    void AddAggKeyReg(uint8_t r, int32_t dt) { const uint8_t k = ir_.sink.num_keys++; ir_.sink.key_regs[k] = r; ir_.sink.key_dtypes[k] = dt; }
    void AddAggReg(int32_t op, uint8_t vr, int32_t vdt, int32_t odt, uint8_t chk = 0u) {
        const uint8_t a = ir_.sink.num_aggs++; const bool cs = (op == TENZZA_AGG_OP_COUNT_STAR);
        ir_.sink.aggs[a] = {op, vdt, odt, cs ? kStageNoReg : vr, static_cast<uint8_t>(!cs), 0u, a, chk, TENZZA_AGG_VAL_IDENTITY, {}};
    }
    void AddAggs(const uint16_t *vc, std::initializer_list<AggItemDesc> items) {
        for (const auto &it : items) {
            if (it.slot == 0xFFu) AddAggReg(TENZZA_AGG_OP_COUNT_STAR, kStageNoReg, I64, I64);
            else AddAggReg(it.op, EmitCol(vc[it.slot], it.vdt), it.vdt, it.odt, it.chk);
        }
    }
    void InitTopK() { ir_.sink.limit_k = 10u; ir_.sink.stable_tiebreak = 1u; }
    void AddOrderKey(uint16_t cid, int32_t dt, bool desc, bool nf = false) {
        ir_.sink.order_keys[ir_.sink.num_order_keys++] = {EmitCol(cid, dt), static_cast<uint8_t>(desc), static_cast<uint8_t>(nf), 0u, dt};
    }
    void InitRadix(uint8_t bits, bool gf = false) { ir_.sink.num_radix_bits = bits; ir_.sink.has_global_filter_bitmask = gf ? 1u : 0u; }
    void AddHashKey(uint16_t cid, int32_t dt) { ir_.sink.hash_key_regs[ir_.sink.num_hash_keys++] = EmitCol(cid, dt); }
    StageIR Finish() { return std::move(ir_); }
private:
    StageIR ir_{}; uint8_t reg_ = 0u;
};

void Push(std::vector<StagePrewarmSkeleton> &o, std::string n, StageIR ir) { o.push_back({std::move(n), std::move(ir)}); }

void AppendExprAndFilterSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    struct BinSpec { const char *n; StageSourceKind sk; int32_t dt; uint8_t op, fl; bool rc; int64_t im; uint8_t aux; };
    static constexpr BinSpec kBins[] = {
        {"expr_i64_add_const_checked_nn", kF, I64, TENZZA_EOP_ADD, kStageInstrFlagChecked, false, 1LL, 0u},
        {"expr_i64_add_col_checked_nn", kF, I64, TENZZA_EOP_ADD, kStageInstrFlagChecked, true, 0LL, 0u},
        {"expr_i32_sub_col_checked_nn", kF, I32, TENZZA_EOP_SUBTRACT, kStageInstrFlagChecked, true, 0LL, 0u},
        {"expr_f64_mul_col_nn", kF, F64, TENZZA_EOP_MULTIPLY, 0u, true, 0LL, 0u},
        {"expr_comp_i64_add_const_checked_nn", kC, I64, TENZZA_EOP_ADD, kStageInstrFlagChecked, false, 1LL, 0u},
        {"expr_i64_fastdiv_const_nn", kF, I64, TENZZA_EOP_INT_DIV, 0u, false, 10LL, 0u},
        {"expr_comp_i32_fastdiv_const_nn", kC, I32, TENZZA_EOP_INT_DIV, 0u, false, 10LL, 0u},
        {"expr_dec128_mul_scale_nn", kF, I128, TENZZA_EOP_DECIMAL128_MUL, 0u, true, 0LL, 38u},
        {"expr_dec128_div_const_nn", kF, I128, TENZZA_EOP_DECIMAL128_DIV, 0u, false, 100LL, 38u},
    };
    for (const auto &s : kBins) {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint16_t c0 = b.AddCol(s.dt, s.sk), c1 = s.rc ? b.AddCol(s.dt, s.sk) : 0u;
        const uint8_t r0 = b.EmitCol(c0, s.dt), r1 = s.rc ? b.EmitCol(c1, s.dt) : b.EmitConst(s.dt, s.im);
        b.SetProject(b.EmitBin(s.op, s.dt, r0, r1, s.fl, s.aux, (s.op == TENZZA_EOP_DECIMAL128_DIV) ? 2LL : 0LL), s.dt);
        Push(out, s.n, b.Finish());
    }
    struct AffSpec { const char *n; StageSourceKind sk; bool nl; uint8_t fl; };
    for (const AffSpec s : {AffSpec{"expr_i64_affine_checked_nn", kF, false, kStageInstrFlagChecked},
                            {"expr_i64_affine_unchecked_null", kF, true, 0u},
                            {"expr_comp_i64_affine_checked_nn", kC, false, kStageInstrFlagChecked}}) {
        StageIrBuilder b(StageKind::EXPR_PROJECT);
        const uint8_t r0 = b.EmitCol(b.AddCol(I64, s.sk, s.nl), I64), r1 = b.EmitConst(I64, 3LL);
        const uint8_t r2 = b.EmitBin(TENZZA_EOP_MULTIPLY, I64, r0, r1, s.fl), r3 = b.EmitConst(I64, 7LL);
        b.SetProject(b.EmitBin(TENZZA_EOP_ADD, I64, r2, r3, s.fl), I64); Push(out, s.n, b.Finish());
    }
    { StageIrBuilder b(StageKind::EXPR_PROJECT); const uint16_t c0 = b.AddCol(F64), c1 = b.AddCol(F64);
      const uint8_t r0 = b.EmitCol(c0, F64), r1 = b.EmitConst(F64, 0LL), r2 = b.EmitCol(c1, F64), r3 = b.EmitBin(TENZZA_EOP_SUBTRACT, F64, r1, r2);
      b.SetProject(b.EmitBin(TENZZA_EOP_MULTIPLY, F64, r0, r3), F64); Push(out, "expr_f64_mul_sub_const_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::EXPR_PROJECT); const uint8_t r0 = b.EmitCol(b.AddCol(I64), I64), r1 = b.EmitConst(I64, 0LL);
      const uint8_t r2 = b.EmitBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, BL, r0, r1), r3 = b.EmitConst(I64, 100LL);
      const uint8_t r4 = b.EmitBin(TENZZA_EOP_LESS_THAN_OR_EQUAL, BL, r0, r3);
      b.SetProject(b.EmitBin(TENZZA_EOP_AND, BL, r2, r4), BL); Push(out, "expr_i64_ge_and_le_const_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::EXPR_PROJECT); const uint16_t c0 = b.AddCol(I64), c1 = b.AddCol(I64);
      const uint8_t r2 = b.EmitCmpConst(c0, I64, TENZZA_EOP_GREATER_THAN, 0LL), r3 = b.EmitCol(c1, I64), r4 = b.EmitConst(I64, 0LL);
      b.SetProject(b.EmitCase(I64, r2, r3, r4), I64); Push(out, "expr_i64_case_gt_const_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::EXPR_PROJECT); const uint16_t c0 = b.AddCol(I32, kC), c1 = b.AddCol(I64, kC);
      const uint8_t r2 = b.EmitCmpConst(c0, I32, TENZZA_EOP_GREATER_THAN, 0LL), r3 = b.EmitCol(c1, I64), r4 = b.EmitConst(I64, 0LL);
      b.SetProject(b.EmitCase(I64, r2, r3, r4), I64); Push(out, "expr_comp_i64_case_i32_gt_const_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::EXPR_PROJECT); const uint8_t r0 = b.EmitCol(b.AddCol(I32), I32);
      b.SetProject(b.EmitUnary(TENZZA_EOP_CAST, I64, r0, kStageInstrFlagChecked, I32), I64); Push(out, "expr_cast_i32_to_i64_checked_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::EXPR_PROJECT); const uint8_t r0 = b.EmitCol(b.AddCol(I64, kF, true), I64), r1 = b.EmitConst(I64, 0LL);
      b.SetProject(b.EmitBin(TENZZA_EOP_COALESCE, I64, r0, r1), I64); Push(out, "expr_i64_coalesce_const_null", b.Finish()); }
    { StageIrBuilder b(StageKind::EXPR_PROJECT); const uint8_t r0 = b.EmitCol(b.AddCol(I32, kC), I32);
      b.SetProject(b.EmitUnary(TENZZA_EOP_EXTRACT_YEAR, I64, r0, 0u, static_cast<uint8_t>(I32)), I64); Push(out, "expr_comp_date_extract_year_nn", b.Finish()); }

    struct Cmp1 { const char *n; StageSourceKind sk; int32_t dt; uint8_t op; bool in_f, sip; };
    for (const Cmp1 s : {
        Cmp1{"filt_flat_i32_eq_const_nn", kF, I32, TENZZA_EOP_EQUAL, false, false},
        {"filt_comp_i32_eq_const_nn", kC, I32, TENZZA_EOP_EQUAL, false, false},
        {"filt_flat_i32_ne_const_nn", kF, I32, TENZZA_EOP_NOT_EQUAL, false, false},
        {"filt_comp_i32_ne_const_nn", kC, I32, TENZZA_EOP_NOT_EQUAL, false, false},
        {"filt_comp_i32_gt_const_nn", kC, I32, TENZZA_EOP_GREATER_THAN, false, false},
        {"filt_comp_i64_eq_const_nn", kC, I64, TENZZA_EOP_EQUAL, false, false},
        {"filt_comp_i64_gt_const_nn", kC, I64, TENZZA_EOP_GREATER_THAN, false, false},
        {"filt_flat_dec128_gt_const_nn", kF, I128, TENZZA_EOP_GREATER_THAN, false, false},
        {"filt_comp_i64_sip_infilt_gt_nn", kC, I64, TENZZA_EOP_GREATER_THAN, true, true}}) {
        StageIrBuilder b(StageKind::FILTER_BITMASK, s.in_f); const uint16_t c0 = b.AddCol(s.dt, s.sk);
        if (s.sip) b.AddSipBloom(c0, true);
        b.AddExprFilter(b.EmitCmpConst(c0, s.dt, s.op, 1LL)); Push(out, s.n, b.Finish());
    }
    struct Rng1 { const char *n; StageSourceKind sk; int32_t dt; uint8_t o0, o1; };
    for (const Rng1 s : {
        Rng1{"filt_flat_i32_ge_and_lt_nn", kF, I32, TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_EOP_LESS_THAN},
        {"filt_comp_i32_ge_and_lt_nn", kC, I32, TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_EOP_LESS_THAN},
        {"filt_comp_i32_ge_and_le_nn", kC, I32, TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_EOP_LESS_THAN_OR_EQUAL},
        {"filt_flat_i64_ge_and_le_nn", kF, I64, TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_EOP_LESS_THAN_OR_EQUAL},
        {"filt_comp_i64_ge_and_le_nn", kC, I64, TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_EOP_LESS_THAN_OR_EQUAL},
        {"filt_flat_f64_gt_and_lt_nn", kF, F64, TENZZA_EOP_GREATER_THAN, TENZZA_EOP_LESS_THAN},
        {"filt_comp_f64_gt_and_lt_nn", kC, F64, TENZZA_EOP_GREATER_THAN, TENZZA_EOP_LESS_THAN}}) {
        StageIrBuilder b(StageKind::FILTER_BITMASK); const uint8_t r0 = b.EmitCol(b.AddCol(s.dt, s.sk), s.dt);
        const uint8_t r1 = b.EmitConst(s.dt, 0LL), r2 = b.EmitBin(s.o0, BL, r0, r1);
        const uint8_t r3 = b.EmitConst(s.dt, 365LL), r4 = b.EmitBin(s.o1, BL, r0, r3);
        b.AddExprFilter(r2); b.AddExprFilter(r4); Push(out, s.n, b.Finish());
    }
    struct Cmp2 { const char *n; StageSourceKind sk; bool nl, is_or; };
    for (const Cmp2 s : {Cmp2{"filt_flat_2col_i32_gt_and_lt_null", kF, true, false},
                         {"filt_comp_2col_i32_gt_and_lt_nn", kC, false, false},
                         {"filt_comp_2col_i32_eq_or_eq_nn", kC, false, true}}) {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        const uint16_t c0 = b.AddCol(I32, s.sk, s.nl), c1 = b.AddCol(I32, s.sk, s.nl);
        const uint8_t p0 = b.EmitCmpConst(c0, I32, s.is_or ? TENZZA_EOP_EQUAL : TENZZA_EOP_GREATER_THAN, 10LL);
        const uint8_t p1 = b.EmitCmpConst(c1, I32, s.is_or ? TENZZA_EOP_EQUAL : TENZZA_EOP_LESS_THAN, 90LL);
        if (s.is_or) b.AddExprFilter(b.EmitBin(TENZZA_EOP_OR, BL, p0, p1)); else { b.AddExprFilter(p0); b.AddExprFilter(p1); }
        Push(out, s.n, b.Finish());
    }
    { StageIrBuilder b(StageKind::FILTER_BITMASK);
      const uint16_t c0 = b.AddCol(I32, kC), c1 = b.AddCol(I32, kC), c2 = b.AddCol(I32, kC);
      const uint8_t r0 = b.EmitCol(c0, I32), k1 = b.EmitConst(I32, 0LL), p0 = b.EmitBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, BL, r0, k1);
      const uint8_t k2 = b.EmitConst(I32, 365LL), p1 = b.EmitBin(TENZZA_EOP_LESS_THAN, BL, r0, k2);
      b.AddExprFilter(p0); b.AddExprFilter(p1);
      b.AddExprFilter(b.EmitCmpConst(c1, I32, TENZZA_EOP_GREATER_THAN, 5LL));
      b.AddExprFilter(b.EmitCmpConst(c2, I32, TENZZA_EOP_EQUAL, 1LL)); Push(out, "filt_comp_3col_i32_range_and_eq_nn", b.Finish()); }
    struct InSpec { const char *n; StageSourceKind sk; int32_t dt; bool neg; };
    for (const InSpec s : {InSpec{"filt_comp_i32_in_bitset4_nn", kC, I32, false}, {"filt_flat_i32_in_bitset4_nn", kF, I32, false},
                           {"filt_comp_i32_not_in_bitset4_nn", kC, I32, true}, {"filt_comp_u32_in_bitset4_nn", kC, U32, false}}) {
        StageIrBuilder b(StageKind::FILTER_BITMASK); b.AddInBitset(b.AddCol(s.dt, s.sk), s.dt, 4u, s.neg); Push(out, s.n, b.Finish());
    }
    for (bool is_n : {false, true}) {
        StageIrBuilder b(StageKind::FILTER_BITMASK);
        b.AddExprFilter(b.EmitUnary(is_n ? TENZZA_EOP_IS_NULL : TENZZA_EOP_IS_NOT_NULL, BL, b.EmitCol(b.AddCol(I32, kC, true), I32)));
        Push(out, is_n ? "filt_comp_i32_is_null" : "filt_comp_i32_is_not_null", b.Finish());
    }
    { StageIrBuilder b(StageKind::FILTER_BITMASK);
      const uint8_t yr = b.EmitUnary(TENZZA_EOP_EXTRACT_YEAR, I64, b.EmitCol(b.AddCol(I32, kC), I32), 0u, static_cast<uint8_t>(I32)), c = b.EmitConst(I64, 2024LL);
      b.AddExprFilter(b.EmitBin(TENZZA_EOP_EQUAL, BL, yr, c)); Push(out, "filt_comp_date_extract_year_eq_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::FILTER_BITMASK); const uint16_t ds = b.AddCol(VCH, kD, true), ci = b.AddCol(I32, kC);
      b.AddInlineStr(ds, StageInlineStrPredKind::DICT_BITMAP);
      b.AddExprFilter(b.EmitCmpConst(ci, I32, TENZZA_EOP_GREATER_THAN, 0LL)); Push(out, "filt_dict_str_bitmap_and_comp_i32_gt_nn", b.Finish()); }
    static constexpr const char *kStrN[3] = {"filt_flat_short_str_eq_nn", "filt_flat_short_str_neq_nn", "filt_flat_short_str_like_prefix_nn"};
    for (uint8_t op = 0u; op < 3u; ++op) {
        StageIrBuilder b(StageKind::FILTER_BITMASK); b.AddInlineStr(b.AddCol(VCH, kF, true), StageInlineStrPredKind::FLAT_SHORT_STR, op, 4u);
        Push(out, kStrN[op], b.Finish());
    }
}

void AppendAggSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    struct USpec { const char *n; StageSourceKind sk; int32_t v0, v1; bool nl, fgt, inf; std::initializer_list<AggItemDesc> ag; };
    for (const USpec s : {
        USpec{"agg_u_count_star", kF, -1, -1, false, false, false, {aCnt}},
        {"agg_u_count_star_filt_comp_i32_gt_nn", kC, -1, -1, false, true, false, {aCnt}},
        {"agg_u_sum_i64_nn", kF, I64, -1, false, false, false, {aSum64}},
        {"agg_u_sum_f64_nn", kF, F64, -1, false, false, false, {aSumF}},
        {"agg_u_minmax_i64_nn", kF, I64, -1, false, false, false, {aMin64, aMax64}},
        {"agg_u_cnt_sum_avg_i64_nn", kF, I64, -1, false, false, false, {aCnt, aSum64, aAvg64}},
        {"agg_u_cnt_sum_minmax_i64_filt_null", kF, I64, -1, true, true, false, {aCnt, aSum64, aMin64, aMax64}},
        {"agg_u_comp_sum_i64_nn", kC, I64, -1, false, false, false, {aSum64}},
        {"agg_u_comp_sum_i64_filt_gt_nn", kC, I64, -1, false, true, false, {aSum64}},
        {"agg_u_comp_sum_i32_nn", kC, I32, -1, false, false, false, {aSum32}},
        {"agg_u_comp_sum_f64_filt_gt_nn", kC, F64, -1, false, true, false, {aSumF}},
        {"agg_u_comp_cnt_col_null", kC, I64, -1, true, false, false, {aCntC}},
        {"agg_u_comp_minmax_i64_nn", kC, I64, -1, false, false, false, {aMin64, aMax64}},
        {"agg_u_comp_minmax_i64_filt_gt_nn", kC, I64, -1, false, true, false, {aMin64, aMax64}},
        {"agg_u_comp_cnt_sum_avg_i64_nn", kC, I64, -1, false, false, false, {aCnt, aSum64, aAvg64}},
        {"agg_u_comp_cnt_sum_avg_i64_filt_gt_nn", kC, I64, -1, false, true, false, {aCnt, aSum64, aAvg64}},
        {"agg_u_comp_6agg_i64_f64_nn", kC, I64, F64, false, false, false, {aCnt, aSum64, aAvg64, aMin64, aMax64, aSumF1}},
        {"agg_u_comp_6agg_i64_f64_filt_gt_nn", kC, I64, F64, false, true, false, {aCnt, aSum64, aAvg64, aMin64, aMax64, aSumF1}},
        {"agg_u_flat_dec128_sum_avg_nn", kF, I128, -1, false, false, false, {aDecS, aDecA}},
        {"agg_u_comp_count_distinct_i32_nn", kC, I32, -1, false, false, false, {aDist32}},
        {"agg_u_comp_cnt_sum_infilt_nn", kC, I64, -1, false, false, true, {aCnt, aSum64}}}) {
        StageIrBuilder b(StageKind::AGG_UNGROUPED, s.inf); uint16_t fc = 0u, vc[2]{};
        if (s.fgt) fc = b.AddCol(I32, s.sk, s.nl);
        if (s.v0 >= 0) vc[0] = b.AddCol(s.v0, (s.v0 == F64) ? kF : s.sk, s.nl);
        if (s.v1 >= 0) vc[1] = b.AddCol(s.v1, (s.v1 == F64) ? kF : s.sk, s.nl);
        if (s.fgt) b.AddExprFilter(b.EmitCmpConst(fc, I32, TENZZA_EOP_GREATER_THAN, 0LL));
        b.InitAgg(StageAggMode::UNGROUPED_A0, s.inf); b.AddAggs(vc, s.ag); Push(out, s.n, b.Finish());
    }
    { StageIrBuilder b(StageKind::AGG_UNGROUPED);
      const uint16_t cd = b.AddCol(I32, kC), cf0 = b.AddCol(F64, kF), cf1 = b.AddCol(F64, kF);
      const uint8_t rd = b.EmitCol(cd, I32), c1 = b.EmitConst(I32, 0LL), p0 = b.EmitBin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, BL, rd, c1);
      const uint8_t c2 = b.EmitConst(I32, 365LL), p1 = b.EmitBin(TENZZA_EOP_LESS_THAN, BL, rd, c2);
      b.AddExprFilter(p0); b.AddExprFilter(p1);
      const uint8_t rf0 = b.EmitCol(cf0, F64), r1 = b.EmitConst(F64, 0LL), rf1 = b.EmitCol(cf1, F64);
      const uint8_t sub = b.EmitBin(TENZZA_EOP_SUBTRACT, F64, r1, rf1), prod = b.EmitBin(TENZZA_EOP_MULTIPLY, F64, rf0, sub);
      b.InitAgg(StageAggMode::UNGROUPED_A0); b.AddAggReg(TENZZA_AGG_OP_SUM_F64, prod, F64, F64);
      Push(out, "agg_u_comp_f64_mulsub_filt_nn", b.Finish()); }

    const auto SM = StageAggMode::SMEM_HASH, GL = StageAggMode::GLOBAL_HASH, DA = StageAggMode::DIRECT_ARRAY;
    struct GSpec { const char *n; StageAggMode m; StageSourceKind ksk, vsk; uint8_t nk; int32_t kd[4]; bool dk, ss; int32_t v0, v1; bool nl, inf, fgt, sip; std::initializer_list<AggItemDesc> ag; };
    for (const GSpec s : {
        GSpec{"agg_g_smem_1k_comp_i32_cnt_sum_nn", SM, kC, kC, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_smem_1k_i64_cnt_nn", SM, kF, kF, 1, {I64}, false, false, -1, -1, false, false, false, false, {aCnt}},
        {"agg_g_smem_1k_i32_cnt_sum_nn", SM, kF, kF, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_smem_1k_i64_cnt_sum_minmax_nn", SM, kF, kF, 1, {I64}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64, aMin64, aMax64}},
        {"agg_g_global_1k_i32_cnt_sum_nn", GL, kF, kF, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_global_1k_i64_cnt_sum_nn", GL, kF, kF, 1, {I64}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_i32_cnt_sum_nn", DA, kF, kF, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_smem_1k_dict_cnt_nn", SM, kD, kF, 1, {VCH}, true, false, -1, -1, false, false, false, false, {aCnt}},
        {"agg_g_smem_2k_i32_i32_cnt_sum_nn", SM, kF, kF, 2, {I32, I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_comp_i32_cnt_nn", DA, kC, kC, 1, {I32}, false, false, -1, -1, false, false, false, false, {aCnt}},
        {"agg_g_direct_1k_comp_i32_cnt_sum_nn", DA, kC, kC, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_comp_i32_cnt_sum_avg_nn", DA, kC, kC, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64, aAvg64}},
        {"agg_g_direct_1k_comp_i32_cnt_sum_minmax_nn", DA, kC, kC, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64, aMin64, aMax64}},
        {"agg_g_direct_1k_comp_i32_f64_4agg_nn", DA, kC, kC, 1, {I32}, false, false, F64, -1, false, false, false, false, {aSumF, aAvgF, aMinF, aMaxF}},
        {"agg_g_direct_1k_comp_i32_cnt_sum_null", DA, kC, kC, 1, {I32}, false, false, I64, -1, true, false, false, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_comp_i32_infilt_cnt_sum_nn", DA, kC, kC, 1, {I32}, false, false, I64, -1, false, true, false, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_comp_i32_filt_gt_cnt_nn", DA, kC, kC, 1, {I32}, false, false, -1, -1, false, false, true, false, {aCnt}},
        {"agg_g_direct_1k_comp_i32_filt_gt_cnt_sum_nn", DA, kC, kC, 1, {I32}, false, false, I64, -1, false, false, true, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_comp_i32_filt_gt_cnt_sum_avg_nn", DA, kC, kC, 1, {I32}, false, false, I64, -1, false, false, true, false, {aCnt, aSum64, aAvg64}},
        {"agg_g_direct_1k_comp_i32_filt_gt_cnt_sum_mm_nn", DA, kC, kC, 1, {I32}, false, false, I64, -1, false, false, true, false, {aCnt, aSum64, aMin64, aMax64}},
        {"agg_g_direct_1k_comp_i32_filt_gt_f64_4agg_nn", DA, kC, kF, 1, {I32}, false, false, F64, -1, false, false, true, false, {aSumF, aAvgF, aMinF, aMaxF}},
        {"agg_g_direct_1k_comp_i32_filt_gt_6agg_nn", DA, kC, kC, 1, {I32}, false, false, I64, F64, false, false, true, false, {aCnt, aSum64, aAvg64, aMin64, aMax64, aSumF1}},
        {"agg_g_direct_1k_comp_i32_6agg_nn", DA, kC, kC, 1, {I32}, false, false, I64, F64, false, false, false, false, {aCnt, aSum64, aAvg64, aMin64, aMax64, aSumF1}},
        {"agg_g_direct_1k_comp_i32_8agg_nn", DA, kC, kC, 1, {I32}, false, false, I64, F64, false, false, false, false, {aCnt, aSum64, aAvg64, aMin64, aMax64, aSumF1, aAvgF1, aMinF1}},
        {"agg_g_direct_1k_comp_i64_cnt_sum_nn", DA, kC, kC, 1, {I64}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_dict_cnt_sum_nn", DA, kD, kC, 1, {VCH}, true, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_direct_1k_comp_i32_dec128_sum_avg_nn", DA, kC, kF, 1, {I32}, false, false, I128, -1, false, false, false, false, {aDecS, aDecA}},
        {"agg_g_smem_1k_comp_i32_cnt_nn", SM, kC, kC, 1, {I32}, false, false, -1, -1, false, false, false, false, {aCnt}},
        {"agg_g_smem_1k_comp_i32_sip_cnt_sum_nn", SM, kC, kC, 1, {I32}, false, false, I64, -1, false, false, false, true, {aCnt, aSum64}},
        {"agg_g_smem_1k_shortstr128_cnt_sum_nn", SM, kS, kF, 1, {VCH}, false, true, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_smem_2k_comp_i32_i32_cnt_sum_nn", SM, kC, kC, 2, {I32, I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_smem_2k_comp_i32_i32_filt_gt_cnt_sum_nn", SM, kC, kC, 2, {I32, I32}, false, false, I64, -1, false, false, true, false, {aCnt, aSum64}},
        {"agg_g_smem_2k_comp_i32_i32_infilt_cnt_sum_nn", SM, kC, kC, 2, {I32, I32}, false, false, I64, -1, false, true, false, false, {aCnt, aSum64}},
        {"agg_g_smem_2k_comp_i32_i32_6agg_nn", SM, kC, kC, 2, {I32, I32}, false, false, I64, F64, false, false, false, false, {aCnt, aSum64, aAvg64, aMin64, aMax64, aSumF1}},
        {"agg_g_smem_2k_comp_i32_i32_8agg_nn", SM, kC, kC, 2, {I32, I32}, false, false, I64, F64, false, false, false, false, {aCnt, aSum64, aAvg64, aMin64, aMax64, aSumF1, aAvgF1, aMinF1}},
        {"agg_g_smem_3k_comp_i32_cnt_sum_nn", SM, kC, kC, 3, {I32, I32, I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_smem_3k_comp_i32_filt_gt_cnt_sum_nn", SM, kC, kC, 3, {I32, I32, I32}, false, false, I64, -1, false, false, true, false, {aCnt, aSum64}},
        {"agg_g_smem_3k_comp_i32_infilt_cnt_sum_nn", SM, kC, kC, 3, {I32, I32, I32}, false, false, I64, -1, false, true, false, false, {aCnt, aSum64}},
        {"agg_g_smem_4k_comp_i32_cnt_sum_nn", SM, kC, kC, 4, {I32, I32, I32, I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_smem_4k_comp_i32_filt_gt_cnt_sum_nn", SM, kC, kC, 4, {I32, I32, I32, I32}, false, false, I64, -1, false, false, true, false, {aCnt, aSum64}},
        {"agg_g_smem_4k_comp_i32_infilt_cnt_sum_nn", SM, kC, kC, 4, {I32, I32, I32, I32}, false, false, I64, -1, false, true, false, false, {aCnt, aSum64}},
        {"agg_g_global_1k_comp_i32_cnt_sum_nn", GL, kC, kC, 1, {I32}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}},
        {"agg_g_global_1k_comp_i32_cnt_distinct_nn", GL, kC, kC, 1, {I32}, false, false, I32, -1, false, false, false, false, {aCnt, aDist32}},
        {"agg_g_global_2k_comp_i32_i64_cnt_sum_nn", GL, kC, kC, 2, {I32, I64}, false, false, I64, -1, false, false, false, false, {aCnt, aSum64}}}) {
        StageIrBuilder b(StageKind::AGG_GROUPED, s.inf); uint16_t kc[4]{}, vc[2]{};
        for (uint8_t k = 0u; k < s.nk; ++k) kc[k] = b.AddCol(s.kd[k], s.ksk);
        if (s.v0 >= 0) vc[0] = b.AddCol(s.v0, (s.v0 == F64) ? kF : s.vsk, s.nl);
        if (s.v1 >= 0) vc[1] = b.AddCol(s.v1, (s.v1 == F64) ? kF : s.vsk, s.nl);
        if (s.fgt) b.AddExprFilter(b.EmitCmpConst(b.AddCol(I32, s.ksk), I32, TENZZA_EOP_GREATER_THAN, 0LL));
        if (s.sip) b.AddSipBloom(kc[0], true);
        b.InitAgg(s.m, s.inf);
        for (uint8_t k = 0u; k < s.nk; ++k) b.AddAggKey(kc[k], s.kd[k], s.dk && k == 0u, s.ss && k == 0u);
        b.AddAggs(vc, s.ag); Push(out, s.n, b.Finish());
    }
    { StageIrBuilder b(StageKind::AGG_GROUPED); const uint16_t k0 = b.AddCol(I32, kC), f0 = b.AddCol(F64, kF), f1 = b.AddCol(F64, kF);
      b.InitAgg(DA); b.AddAggKey(k0, I32); const uint8_t rf0 = b.EmitCol(f0, F64), r1 = b.EmitConst(F64, 0LL), rf1 = b.EmitCol(f1, F64);
      const uint8_t sub = b.EmitBin(TENZZA_EOP_SUBTRACT, F64, r1, rf1);
      b.AddAggReg(TENZZA_AGG_OP_SUM_F64, b.EmitBin(TENZZA_EOP_MULTIPLY, F64, rf0, sub), F64, F64); Push(out, "agg_g_direct_1k_comp_i32_expr_mulsub_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::AGG_GROUPED); const uint16_t k0 = b.AddCol(I32, kC), v0 = b.AddCol(I64, kC), ds = b.AddCol(VCH, kD, true);
      b.AddInlineStr(ds, StageInlineStrPredKind::DICT_BITMAP); b.InitAgg(DA); b.AddAggKey(k0, I32); b.AddAggs(&v0, {aCnt, aSum64});
      Push(out, "agg_g_direct_1k_comp_i32_dict_str_pred_nn", b.Finish()); }
    { StageIrBuilder b(StageKind::AGG_GROUPED); const uint16_t k0 = b.AddCol(I32, kC), fs = b.AddCol(VCH, kF, true);
      b.AddInlineStr(fs, StageInlineStrPredKind::FLAT_SHORT_STR, 0u, 4u); b.InitAgg(DA); b.AddAggKey(k0, I32); b.AddAggs(nullptr, {aCnt});
      Push(out, "agg_g_direct_1k_comp_i32_flat_str_pred_nn", b.Finish()); }
}

void AppendTopKRadixProbeSkeletons(std::vector<StagePrewarmSkeleton> &out) {
    struct TopSpec { const char *n; StageSourceKind sk; uint8_t nk; int32_t dt[4]; bool desc[4], nf[4], nl, inf; };
    for (const TopSpec s : {
        TopSpec{"topn_1k_i64_desc_k10_nn", kF, 1, {I64}, {true}, {false}, false, false},
        {"topn_1k_i64_asc_k10_nn", kF, 1, {I64}, {false}, {false}, false, false},
        {"topn_1k_f64_desc_k10_nn", kF, 1, {F64}, {true}, {false}, false, false},
        {"topn_2k_i64_desc_i64_asc_k10_nn", kF, 2, {I64, I64}, {true, false}, {false, false}, false, false},
        {"topn_1k_comp_i64_desc_nn", kC, 1, {I64}, {true}, {false}, false, false},
        {"topn_1k_comp_i64_asc_nn", kC, 1, {I64}, {false}, {false}, false, false},
        {"topn_1k_comp_i32_desc_nn", kC, 1, {I32}, {true}, {false}, false, false},
        {"topn_1k_comp_f64_desc_nn", kC, 1, {F64}, {true}, {false}, false, false},
        {"topn_1k_comp_i64_desc_nf_null", kC, 1, {I64}, {true}, {true}, true, false},
        {"topn_1k_comp_i64_desc_infilt_nn", kC, 1, {I64}, {true}, {false}, false, true},
        {"topn_1k_comp_i64_asc_infilt_nn", kC, 1, {I64}, {false}, {false}, false, true},
        {"topn_2k_comp_i64_desc_i64_asc_nn", kC, 2, {I64, I64}, {true, false}, {false, false}, false, false},
        {"topn_2k_comp_i32_desc_i64_asc_nn", kC, 2, {I32, I64}, {true, false}, {false, false}, false, false},
        {"topn_3k_comp_i32_i64_f64_nn", kC, 3, {I32, I64, F64}, {false, true, true}, {false, false, false}, false, false},
        {"topn_4k_flat_i32_i64_f64_i32_nn", kF, 4, {I32, I64, F64, I32}, {true, false, true, false}, {false, false, false, false}, false, false}}) {
        StageIrBuilder b(StageKind::TOPN_BLOCK, s.inf); uint16_t kc[4]{};
        for (uint8_t k = 0u; k < s.nk; ++k) kc[k] = b.AddCol(s.dt[k], s.sk, s.nl);
        b.InitTopK(); for (uint8_t k = 0u; k < s.nk; ++k) b.AddOrderKey(kc[k], s.dt[k], s.desc[k], s.nf[k]);
        Push(out, s.n, b.Finish());
    }
    struct ScatSpec { const char *n; StageSourceKind sk; uint8_t nk, bits; int32_t dt[2]; bool dk, inf; };
    for (const ScatSpec s : {
        ScatSpec{"scat_1k_flat_i64_b6_nn", kF, 1, 6, {I64}, false, false}, {"scat_1k_comp_i64_b6_nn", kC, 1, 6, {I64}, false, false},
        {"scat_1k_comp_i32_b6_infilt_nn", kC, 1, 6, {I32}, false, true}, {"scat_1k_dict_u32_b6_nn", kD, 1, 6, {VCH}, true, false},
        {"scat_2k_flat_i32_i64_b6_nn", kF, 2, 6, {I32, I64}, false, false}, {"scat_2k_comp_i32_i32_b8_infilt_nn", kC, 2, 8, {I32, I32}, false, true}}) {
        StageIrBuilder b(StageKind::RADIX_SCATTER, s.inf); uint16_t kc[2]{};
        for (uint8_t k = 0u; k < s.nk; ++k) kc[k] = b.AddCol(s.dt[k], s.sk);
        b.InitRadix(s.bits, s.inf); for (uint8_t k = 0u; k < s.nk; ++k) b.AddHashKey(kc[k], s.dk ? U32 : s.dt[k]);
        Push(out, s.n, b.Finish());
    }
    struct ProbeSpec { const char *n; StageKind sk; StageAggMode m; StageProbeKind pk; uint8_t nd; bool lc; StageSourceKind gt; };
    for (const ProbeSpec s : {
        ProbeSpec{"probe_1d_inner_u_cnt_sum_nn", StageKind::AGG_UNGROUPED, StageAggMode::UNGROUPED_A0, StageProbeKind::UNIQUE_INNER, 1, false, kF},
        {"probe_1d_inner_u_compdim_cnt_sum_nn", StageKind::AGG_UNGROUPED, StageAggMode::UNGROUPED_A0, StageProbeKind::UNIQUE_INNER, 1, false, kC},
        {"probe_1d_inner_g_direct_cnt_sum_nn", StageKind::AGG_GROUPED, StageAggMode::DIRECT_ARRAY, StageProbeKind::UNIQUE_INNER, 1, false, kC},
        {"probe_1d_inner_g_direct_flatdim_cnt_sum_nn", StageKind::AGG_GROUPED, StageAggMode::DIRECT_ARRAY, StageProbeKind::UNIQUE_INNER, 1, false, kF},
        {"probe_1d_inner_g_smem_cnt_sum_nn", StageKind::AGG_GROUPED, StageAggMode::SMEM_HASH, StageProbeKind::UNIQUE_INNER, 1, false, kC},
        {"probe_1d_inner_g_smem_flatdim_cnt_sum_nn", StageKind::AGG_GROUPED, StageAggMode::SMEM_HASH, StageProbeKind::UNIQUE_INNER, 1, false, kF},
        {"probe_1d_left_coalesce_g_smem_nn", StageKind::AGG_GROUPED, StageAggMode::SMEM_HASH, StageProbeKind::UNIQUE_LEFT, 1, true, kC},
        {"probe_1d_semi_u_cnt_sum_nn", StageKind::AGG_UNGROUPED, StageAggMode::UNGROUPED_A0, StageProbeKind::SEMI, 1, false, kC},
        {"probe_1d_anti_u_cnt_nn", StageKind::AGG_UNGROUPED, StageAggMode::UNGROUPED_A0, StageProbeKind::ANTI, 1, false, kC},
        {"probe_1d_mark_u_cnt_sum_nn", StageKind::AGG_UNGROUPED, StageAggMode::UNGROUPED_A0, StageProbeKind::MARK, 1, false, kC},
        {"probe_2d_inner_g_smem_cnt_sum_nn", StageKind::AGG_GROUPED, StageAggMode::SMEM_HASH, StageProbeKind::UNIQUE_INNER, 2, false, kC},
        {"probe_3d_inner_g_smem_cnt_sum_nn", StageKind::AGG_GROUPED, StageAggMode::SMEM_HASH, StageProbeKind::UNIQUE_INNER, 3, false, kC},
        {"probe_4d_inner_g_smem_cnt_sum_nn", StageKind::AGG_GROUPED, StageAggMode::SMEM_HASH, StageProbeKind::UNIQUE_INNER, 4, false, kC}}) {
        StageIrBuilder b(s.sk); uint16_t fk[4]{}; uint8_t rid[4]{};
        for (uint8_t d = 0u; d < s.nd; ++d) fk[d] = b.AddCol(I64, kC);
        const uint16_t fv = b.AddCol(I64, kC);
        for (uint8_t d = 0u; d < s.nd; ++d) rid[d] = b.AddProbe(s.pk, static_cast<uint8_t>(d + 1u), b.EmitCol(fk[d], I64), I64);
        b.InitAgg(s.m);
        if (s.sk == StageKind::AGG_GROUPED) {
            for (uint8_t d = 0u; d < s.nd; ++d) {
                uint8_t kr = b.EmitCol(b.AddCol(I32, kG, s.lc, static_cast<uint8_t>(d + 1u), rid[d], s.gt), I32);
                if (s.lc) { const uint8_t z = b.EmitConst(I32, 0LL); kr = b.EmitBin(TENZZA_EOP_COALESCE, I32, kr, z); }
                b.AddAggKeyReg(kr, I32);
            }
            b.AddAggs(&fv, {aCnt, aSum64});
        } else if (s.pk == StageProbeKind::UNIQUE_INNER) {
            const uint16_t dv = b.AddCol(I64, kG, false, 1u, rid[0], s.gt); b.AddAggs(&dv, {aCnt, aSum64});
        } else if (s.pk == StageProbeKind::MARK) {
            b.AddAggs(nullptr, {aCnt}); b.AddAggReg(TENZZA_AGG_OP_SUM_I128, b.EmitUnary(TENZZA_EOP_CAST, I64, rid[0], 0u, BL), I64, I128);
        } else if (s.pk == StageProbeKind::SEMI) { b.AddAggs(&fv, {aCnt, aSum64}); } else { b.AddAggs(nullptr, {aCnt}); }
        Push(out, s.n, b.Finish());
    }
}

} // namespace

std::vector<StagePrewarmSkeleton> BuildCoreStagePrewarmCatalog() {
    std::vector<StagePrewarmSkeleton> catalog;
    catalog.reserve(160u);
    AppendExprAndFilterSkeletons(catalog);
    AppendAggSkeletons(catalog);
    AppendTopKRadixProbeSkeletons(catalog);
    return catalog;
}

bool BuildCanonicalStagePrewarmCatalog(std::vector<StageCanonicalSkeleton> &out, std::string &error_out) {
    out.clear(); error_out.clear();
    const auto raw = BuildCoreStagePrewarmCatalog(); out.reserve(raw.size());
    std::unordered_set<std::string> seen; seen.reserve(raw.size());
    for (const auto &e : raw) {
        StageIR canon{}; StageLiteralBindings bind{}; StageSignature sig{}; std::string err;
        if (!CanonicalizeStageIR(e.raw_ir, canon, bind, sig, err)) { error_out = "catalog '" + e.name + "' canon: " + err; out.clear(); return false; }
        if (!ValidateStageIR(canon, err)) { error_out = "catalog '" + e.name + "' valid: " + err; out.clear(); return false; }
        const std::string hex = sig.FormatHex(), hash = std::string(StageCachePrefix(canon.kind)) + hex;
        if (!seen.insert(hash).second) { error_out = "duplicate ir_hash on '" + e.name + "': " + hash; out.clear(); return false; }
        out.push_back({e.name, std::move(canon), sig, hash, "tenzza_stage_k_" + hex});
    }
    return true;
}

} // namespace tenzza::jit
