// SPDX-License-Identifier: Apache-2.0
// Deterministic GPU dynamic string, LIKE/ILIKE, regex, reverse hybrid fallback,
// timestamp diff, and float/temporal classification evaluators.
// Strict -std=c++11; zero Try* definitions; SC-08 CanonicalFuncName / CompiledExprNode.

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_m4_general.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/fd_strip_and_rewriters.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace expr_eval_detail {

DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &, const DeviceColumn &, const DeviceBuffer &, uint64_t);
DeviceColumn EvaluateLeafNodeViaDuckDBMasked(ExecRuntimeState &, const DeviceTable &, const Expression &,
                                             const std::vector<const DeviceColumn *> &, const std::vector<LogicalType> &);

namespace {

using dyn_dispatch::ExecDynOpOnGpu;
using dyn_dispatch::IsDynamicIntArgType;
using fused_stage_op::AdoptRawViewToOwnedColumnOnGpu;
using fused_stage_op::ExprProgBuilder;
using fused_stage_op::ScopedRawViewGuard;

static const double kDuckDbPiF64 = 3.14159265358979323846;

bool MatchTimestampDiffExpr(const Expression &expr, const Expression *&ts1, const Expression *&ts2) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION || expr.return_type.id() != LogicalTypeId::INTERVAL) return false;
    const BoundFunctionExpression &sub = expr.Cast<BoundFunctionExpression>();
    if (CanonicalFuncName(sub) != "-" || sub.children.size() != 2u || !sub.children[0] || !sub.children[1]) return false;
    const LogicalTypeId l = sub.children[0]->return_type.id(), r = sub.children[1]->return_type.id();
    if (!((l == LogicalTypeId::TIMESTAMP && r == LogicalTypeId::TIMESTAMP) ||
          (l == LogicalTypeId::TIMESTAMP_TZ && r == LogicalTypeId::TIMESTAMP_TZ))) return false;
    ts1 = sub.children[0].get(); ts2 = sub.children[1].get(); return true;
}

DeviceColumn MaskInactiveRowsToNullOnGpu(const DeviceColumn &src, const DeviceTable &input, int32_t dev) {
    if (!input.has_filter_bitmask || input.filter_bitmask.Empty() || src.row_count == 0ULL || src.row_count != input.row_count)
        return ShareColumn(src);
    DeviceColumn out = ShareColumn(src);
    if (out.IsStoreRef() || out.IsTransientDict()) EnsureFlatOnGpu(out, dev);
    out.valid_bits = (out.has_nulls && !out.valid_bits.Empty())
                         ? IntersectBitmasksOnGpu(out.valid_bits, input.filter_bitmask, out.row_count, dev)
                         : input.filter_bitmask.Share();
    out.has_nulls = true;
    return out;
}

DeviceColumn EvalCheckedTsDiffMicrosOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const DeviceColumn &ts1, const DeviceColumn &ts2) {
    const int64_t kPosInf = std::numeric_limits<int64_t>::max(), kNegInf = -kPosInf;
    const uint8_t ov = TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW;
    ExprProgBuilder b(2u, TENZZA_DTYPE_I64);
    b.Col(0, 0, TENZZA_DTYPE_I64); b.Col(1, 1, TENZZA_DTYPE_I64);
    b.ConstI64(2, TENZZA_DTYPE_I64, kPosInf); b.ConstI64(3, TENZZA_DTYPE_I64, kNegInf);
    b.ConstI64(4, TENZZA_DTYPE_I64, 0LL); b.ConstI64(5, TENZZA_DTYPE_I64, 1LL);
    b.Emit(TENZZA_EOP_EQUAL, 6, 0, 2, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_EQUAL, 7, 0, 3, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_OR, 8, 6, 7, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_EQUAL, 9, 1, 2, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_EQUAL, 10, 1, 3, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_OR, 11, 9, 10, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_OR, 12, 8, 11, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_IS_NOT_NULL, 13, 0, 0, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_IS_NOT_NULL, 14, 1, 0, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_AND, 15, 13, 14, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_AND, 16, 15, 12, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 17, 16, 4, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_CASE_WHEN, 18, 16, 4, 1, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_SUBTRACT, 19, 17, 18, 0, TENZZA_DTYPE_I64, ov);
    b.Emit(TENZZA_EOP_CASE_WHEN, 20, 16, 2, 4, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_ADD, 21, 20, 5, 0, TENZZA_DTYPE_I64, ov);
    b.Emit(TENZZA_EOP_SUBTRACT, 22, 21, 21, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_ADD, 23, 19, 22, 0, TENZZA_DTYPE_I64);

    DeviceColumn m1 = MaskInactiveRowsToNullOnGpu(ts1, input, state.device_id);
    DeviceColumn m2 = MaskInactiveRowsToNullOnGpu(ts2, input, state.device_id);
    std::vector<const DeviceColumn *> ins = {&m1, &m2};
    try { return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::BIGINT); }
    catch (const OutOfRangeException &) {
        TenzzaExprProgramDesc ip; std::memset(&ip, 0, sizeof(ip));
        for (uint16_t i = 0u; i <= 16u; ++i) ip.instructions[i] = b.prog.instructions[i];
        SetInstr(ip.instructions[17], TENZZA_EOP_IS_TRUE, 17, 16, 0, 0, TENZZA_DTYPE_BOOL);
        ip.num_instructions = 18u; ip.output_reg = 17u; ip.output_dtype = TENZZA_DTYPE_BOOL; ip.num_inputs = 2u; ip.max_live_regs = 18u;
        DeviceColumn bad = RunCompiledProgramOnGpu(state, ip, ins, LogicalType::BOOLEAN);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.HasCorePrimitives() && papi.select_nonzero && bad.row_count > 0ULL &&
            bad.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            DeviceBuffer ids(bad.row_count * sizeof(uint32_t), state.device_id); uint64_t ic = 0ULL;
            if (papi.select_nonzero(bad.data.As<uint8_t>(), nullptr, bad.row_count, ids.As<uint32_t>(), &ic, state.device_id) == TENZZA_PRIM_OK && ic > 0ULL)
                throw InvalidInputException("Cannot subtract infinite timestamps");
        }
        throw ConversionException("Timestamp difference is out of bounds");
    }
}

bool ComputeNormalizedIntervalMicros(const interval_t &iv, int64_t &out_us) {
    int64_t rm = 0LL, rd = 0LL, ru = 0LL; iv.Normalize(rm, rd, ru);
    return ((rm >= 0LL && rd >= 0LL && ru >= 0LL) || (rm <= 0LL && rd <= 0LL && ru <= 0LL)) && Interval::TryGetMicro(iv, out_us);
}

DeviceColumn EvalEpochMsOnGpu(ExecRuntimeState &state, const DeviceTable &input, const DeviceColumn &src, LogicalTypeId tid) {
    ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
    if (tid == LogicalTypeId::TIME) {
        b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, 1000LL);
        b.Emit(TENZZA_EOP_INT_DIV, 2, 0, 1, 0, TENZZA_DTYPE_I64);
    } else if (tid == LogicalTypeId::DATE) {
        b.Col(0, 0, TENZZA_DTYPE_I32);
        b.Emit(TENZZA_EOP_EXTRACT_YEAR, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, TENZZA_DTYPE_I32);
        b.Emit(TENZZA_EOP_BIT_XOR, 2, 1, 1, 0, TENZZA_DTYPE_I64);
        b.Emit(TENZZA_EOP_CAST, 3, 0, 0, 0, TENZZA_DTYPE_I64, 0u, TENZZA_DTYPE_I32);
        b.Emit(TENZZA_EOP_ADD, 4, 3, 2, 0, TENZZA_DTYPE_I64); b.ConstI64(5, TENZZA_DTYPE_I64, 86400000LL);
        b.Emit(TENZZA_EOP_MULTIPLY, 6, 4, 5, 0, TENZZA_DTYPE_I64, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    } else {
        const int64_t inf = std::numeric_limits<int64_t>::max();
        b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, inf); b.ConstI64(2, TENZZA_DTYPE_I64, -inf);
        b.ConstI64(3, TENZZA_DTYPE_I64, 0LL, TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
        b.Emit(TENZZA_EOP_EQUAL, 4, 0, 1, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_EQUAL, 5, 0, 2, 0, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_OR, 6, 4, 5, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_CASE_WHEN, 7, 6, 3, 0, TENZZA_DTYPE_I64);
        b.ConstI64(8, TENZZA_DTYPE_I64, 1000LL); b.Emit(TENZZA_EOP_INT_DIV, 9, 7, 8, 0, TENZZA_DTYPE_I64);
    }
    DeviceColumn sm = MaskInactiveRowsToNullOnGpu(src, input, state.device_id);
    return RunCompiledProgramOnGpu(state, b.prog, {&sm}, LogicalType::BIGINT);
}

DeviceColumn EvalFloatClassPredOnGpu(ExecRuntimeState &state, const DeviceColumn &src, const std::string &lname, LogicalTypeId tid) {
    ExprProgBuilder b(1u, TENZZA_DTYPE_BOOL);
    if (tid == LogicalTypeId::FLOAT || tid == LogicalTypeId::DOUBLE) {
        const bool f32 = (tid == LogicalTypeId::FLOAT);
        const uint8_t dt = static_cast<uint8_t>(f32 ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64);
        auto bits = [&](double d) -> int64_t {
            if (f32) { float f = static_cast<float>(d); uint32_t u = 0u; std::memcpy(&u, &f, 4); return static_cast<int64_t>(u); }
            int64_t i = 0LL; std::memcpy(&i, &d, 8); return i;
        };
        b.Col(0, 0, dt);
        if (lname == "isnan") {
            b.ConstI64(1, dt, bits(std::numeric_limits<double>::quiet_NaN()));
            b.Emit(TENZZA_EOP_EQUAL, 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
        } else {
            const int64_t pi = bits(std::numeric_limits<double>::infinity()), ni = bits(-std::numeric_limits<double>::infinity());
            if (lname == "isinf") {
                b.ConstI64(1, dt, pi); b.ConstI64(2, dt, ni);
                b.Emit(TENZZA_EOP_EQUAL, 3, 0, 1, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_EQUAL, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
                b.Emit(TENZZA_EOP_OR, 5, 3, 4, 0, TENZZA_DTYPE_BOOL);
            } else {
                b.ConstI64(1, dt, ni); b.ConstI64(2, dt, pi);
                b.Emit(TENZZA_EOP_GREATER_THAN, 3, 0, 1, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_LESS_THAN, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
                b.Emit(TENZZA_EOP_AND, 5, 3, 4, 0, TENZZA_DTYPE_BOOL);
            }
        }
    } else {
        const bool is_d = (tid == LogicalTypeId::DATE);
        const uint8_t dt = static_cast<uint8_t>(is_d ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64);
        const int64_t pi = is_d ? std::numeric_limits<int32_t>::max() : std::numeric_limits<int64_t>::max();
        b.Col(0, 0, dt); b.ConstI64(1, dt, pi); b.ConstI64(2, dt, -pi);
        b.Emit(TENZZA_EOP_EQUAL, 3, 0, 1, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_EQUAL, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_OR, 5, 3, 4, 0, TENZZA_DTYPE_BOOL);
        if (lname != "isinf") b.Emit(TENZZA_EOP_NOT, 6, 5, 0, 0, TENZZA_DTYPE_BOOL);
    }
    return RunCompiledProgramOnGpu(state, b.prog, {&src}, LogicalType::BOOLEAN);
}

} // namespace

bool ParseLikePatternWithEscapeOnHost(const std::string &pat, const std::string &esc, bool neg, bool non_bin,
                                      bool ci, LoweredStringOp &out, int32_t &fc, std::string &err) {
    auto fail = [&](int32_t code, const char *msg) { fc = code; err = msg; return false; };
    if (non_bin) return fail(TENZZA_STRING_ERR_NON_BINARY_COLLATION, "UNSUPPORTED_COLLATION: LIKE requires binary VARCHAR collation");
    if (esc.size() > 1u) return fail(TENZZA_STRING_ERR_UNSUPPORTED_OP, "LIKE escape string length > 1 requires row-level evaluation");
    if (esc.empty() && pat.find('\0') == std::string::npos) return ExprProgramLowerer::ParseLikePattern(pat, neg, false, out, fc, err, ci);
    const char ec = esc.empty() ? '\0' : esc[0];
    if (ec == '%' && pat.find('%') != std::string::npos) return fail(TENZZA_STRING_ERR_UNSUPPORTED_OP, "LIKE ESCAPE '%' requires row-level evaluation");
    std::string ep = pat;
    if (ci) {
        if (static_cast<uint8_t>(ec) >= 0x80u || PatternHasNonAsciiBytes(pat))
            return fail(TENZZA_STRING_ERR_UNSUPPORTED_OP, "non-ASCII ILIKE ESCAPE requires UTF-8 lowercasing");
        for (size_t i = 0u; i < ep.size(); ++i) if (ep[i] >= 'A' && ep[i] <= 'Z') ep[i] = static_cast<char>(ep[i] + ('a' - 'A'));
    }
    struct Tok { uint8_t ch; bool pct, und; };
    std::vector<Tok> toks; toks.reserve(ep.size());
    for (size_t i = 0u; i < ep.size();) {
        if (ep[i] == ec) {
            if (i + 1u >= ep.size()) return fail(TENZZA_STRING_ERR_UNSUPPORTED_OP, "LIKE pattern ends with escape character");
            toks.push_back(Tok{static_cast<uint8_t>(ep[i + 1u]), false, false}); i += 2u;
        } else { const char c = ep[i++]; toks.push_back(Tok{static_cast<uint8_t>(c), c == '%', c == '_'}); }
    }
    out = LoweredStringOp(); out.has_like_desc = true;
    out.like_desc.negated = neg ? 1u : 0u; out.like_desc.case_insensitive = ci ? 1u : 0u;
    out.like_desc.anchored_start = (!toks.empty() && toks.front().pct) ? 0u : 1u;
    out.like_desc.anchored_end = (!toks.empty() && toks.back().pct) ? 0u : 1u;
    uint32_t segs = 0u; bool has_u = false;
    for (size_t p = 0u; p < toks.size();) {
        while (p < toks.size() && toks[p].pct) ++p;
        if (p >= toks.size()) break;
        size_t e = p; while (e < toks.size() && !toks[e].pct) { if (toks[e].und) has_u = true; ++e; }
        if (segs >= TENZZA_STRING_LIKE_MAX_SEGMENTS) return fail(TENZZA_STRING_ERR_UNSUPPORTED_OP, "LIKE pattern exceeds TENZZA_STRING_LIKE_MAX_SEGMENTS");
        out.like_desc.seg_offsets[segs] = static_cast<uint32_t>(out.pattern_storage.size());
        out.like_desc.seg_lengths[segs] = static_cast<uint32_t>(e - p);
        for (size_t k = p; k < e; ++k) { out.pattern_storage.push_back(toks[k].ch); out.wildcard_storage.push_back(toks[k].und ? 1u : 0u); }
        ++segs; p = e;
    }
    out.like_desc.num_segments = segs; out.has_wildcard = has_u; out.SyncPointers();
    if (!has_u && segs == 1u) {
        if (out.like_desc.anchored_start && out.like_desc.anchored_end) out.op_kind = ci ? TENZZA_STR_OP_LIKE_MULTI_PERCENT : (neg ? TENZZA_STR_OP_NEQ : TENZZA_STR_OP_EQ);
        else out.op_kind = out.like_desc.anchored_start ? TENZZA_STR_OP_PREFIX : (out.like_desc.anchored_end ? TENZZA_STR_OP_SUFFIX : TENZZA_STR_OP_CONTAINS);
    } else out.op_kind = TENZZA_STR_OP_LIKE_MULTI_PERCENT;
    fc = TENZZA_STRING_OK; err.clear(); return true;
}

DeviceColumn EvalReverseWithPerRowFallbackOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                const BoundFunctionExpression &fn, const DeviceColumn &src) {
    DeviceColumn res;
    if (ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE), {&src}, nullptr, 0u,
                       fn.return_type, TENZZA_DTYPE_VARCHAR, "str.reverse", res, true)) { res.logical_type = fn.return_type; return res; }
    const uint64_t n = input.row_count;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (src.row_count == n && n > 0ULL && n <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
        papi.HasCorePrimitives() && papi.select_nonzero && sapi.library_loaded && sapi.string_case_when) {
        DeviceColumn eff = ShareColumn(src), ub;
        auto probe = [&](const DeviceColumn &c, DeviceBuffer &ids, uint64_t &cnt) {
            if (!ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE_UNSUP_MASK), {&c}, nullptr, 0u,
                                LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, "str.reverse_unsup_mask", ub, false)) return false;
            CheckPrimStatus(papi.select_nonzero(ub.data.As<uint8_t>(), nullptr, n, ids.As<uint32_t>(), &cnt, state.device_id),
                            "reverse per-row fallback selection");
            state.RecordKernelLaunch(1ULL); return true;
        };
        DeviceBuffer uids(n * sizeof(uint32_t), state.device_id); uint64_t ucnt = 0ULL;
        if (probe(eff, uids, ucnt)) {
            if (ucnt > 65536ULL && (eff.IsStoreRef() || eff.IsTransientDict())) {
                eff = MaterializeStoreRefToFlatOnGpu(eff, state.device_id);
                if (ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE), {&eff}, nullptr, 0u,
                                   fn.return_type, TENZZA_DTYPE_VARCHAR, "str.reverse", res, false)) { res.logical_type = fn.return_type; return res; }
                (void)probe(eff, uids, ucnt);
            }
            if (ucnt == 0ULL) {
                if (ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE), {&eff}, nullptr, 0u,
                                   fn.return_type, TENZZA_DTYPE_VARCHAR, "str.reverse", res, true)) { res.logical_type = fn.return_type; return res; }
            } else if (ucnt < n) {
                DeviceColumn sb = EvalUnaryVmOp(state, TENZZA_EOP_NOT, ub, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceBuffer sm = PackBoolColumnToBitmaskOnGpu(sb, state.device_id);
                if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) sm = IntersectBitmasksOnGpu(sm, input.filter_bitmask, n, state.device_id);
                DeviceTable st; st.row_count = n; st.device_id = state.device_id; st.has_filter_bitmask = true; st.filter_bitmask = sm.Share();
                DeviceColumn gpu_safe;
                if (ExecDynOpOnGpu(state, st, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE), {&eff}, nullptr, 0u,
                                   fn.return_type, TENZZA_DTYPE_VARCHAR, "str.reverse_safe_gpu", gpu_safe, false)) {
                    DeviceColumn usrc = GatherColumn(eff, reinterpret_cast<const int32_t *>(uids.As<uint32_t>()), ucnt, false, state.device_id);
                    state.RecordKernelLaunch(1ULL); uids.Reset();
                    DeviceColumn cpu_s = ScatterCompactedColumnToMaskOnGpu(
                        state, EvaluateLeafNodeViaDuckDB(state, fn, {&usrc}, {fn.children[0]->return_type}),
                        PackBoolColumnToBitmaskOnGpu(ub, state.device_id), n);
                    const TenzzaColumnView cv = ub.MakeView(), tv = cpu_s.MakeView(), ev = gpu_safe.MakeView();
                    ScopedRawViewGuard mg(state.device_id);
                    const int32_t mrc = sapi.string_case_when(&cv, &tv, 1u, &ev, n, &mg.view, state.device_id);
                    if (mrc == TENZZA_STRING_OK) {
                        DeviceColumn merged = AdoptRawViewToOwnedColumnOnGpu(mg, fn.return_type, TENZZA_DTYPE_VARCHAR, state.device_id);
                        state.RecordVariant("str.reverse_hybrid_merge", "string_case_when"); state.RecordKernelLaunch(1ULL);
                        return merged;
                    }
                    if (mrc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL)
                        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: reverse merge exceeds 32-bit offset limit");
                }
            }
        }
    }
    return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, {&src}, {fn.children[0]->return_type});
}

bool EvalDynamicLikeOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                          const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col) {
    const bool is_2 = (lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*");
    const bool is_3 = (lname == "like_escape" || lname == "not_like_escape" || lname == "ilike_escape" || lname == "not_ilike_escape");
    if ((!is_2 && !is_3) || fn.return_type.id() != LogicalTypeId::BOOLEAN || fn.children.size() != (is_3 ? 3u : 2u)) return false;
    bool any_null = false;
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        const LogicalTypeId tid = fn.children[i]->return_type.id();
        if (tid == LogicalTypeId::SQLNULL) any_null = true;
        else if (tid != LogicalTypeId::VARCHAR) return false;
        else CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
    }
    const bool neg = (lname == "!~~" || lname == "!~~*" || lname == "not_like_escape" || lname == "not_ilike_escape");
    const bool ci = (lname == "~~*" || lname == "!~~*" || lname == "ilike_escape" || lname == "not_ilike_escape");
    if (is_3) {
        bool pn = false, en = false; std::string pat, esc;
        if (ExtractConstVarcharValue(*fn.children[1], pn, pat) && ExtractConstVarcharValue(*fn.children[2], en, esc)) {
            if (pn || en) { out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id); return true; }
            if (esc.size() <= 1u) {
                DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                if (hay.logical_type.id() == LogicalTypeId::SQLNULL) { out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id); return true; }
                LoweredStringOp sop; int32_t pf = 0; std::string pe;
                if (ci && PatternHasNonAsciiBytes(pat)) {
                    DeviceColumn lh;
                    if ((esc.empty() || static_cast<uint8_t>(esc[0]) < 0x80u) &&
                        ParseLikePatternWithEscapeOnHost(Utf8LowerPattern(pat), esc, neg, false, false, sop, pf, pe) &&
                        EvaluateUnicodeLowerOnGpu(state, hay, lh)) { out_col = EvaluateStringOpOnGpu(state, sop, lh); return true; }
                } else if (ParseLikePatternWithEscapeOnHost(pat, esc, neg, false, ci, sop, pf, pe)) { out_col = EvaluateStringOpOnGpu(state, sop, hay); return true; }
            }
        }
    }
    if (any_null) { out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id); return true; }
    DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site), pat = EvaluateExprOnGpu(state, input, *fn.children[1], site), esc;
    std::vector<const DeviceColumn *> args = {&hay, &pat};
    if (is_3) { esc = EvaluateExprOnGpu(state, input, *fn.children[2], site); args.push_back(&esc); }
    const uint8_t cs_m = static_cast<uint8_t>(neg ? TENZZA_STR_DYN_NOT_LIKE_2COL : TENZZA_STR_DYN_LIKE_2COL);
    const uint8_t dm = ci ? static_cast<uint8_t>(neg ? TENZZA_STR_DYN_NOT_ILIKE_2COL : TENZZA_STR_DYN_ILIKE_2COL) : cs_m;
    if (ExecDynOpOnGpu(state, input, dm, args, nullptr, 0u, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, "str.dynamic_like", out_col)) return true;
    DeviceColumn lh, lp;
    if (ci && EvaluateUnicodeLowerOnGpu(state, hay, lh) && EvaluateUnicodeLowerOnGpu(state, pat, lp)) {
        std::vector<const DeviceColumn *> ca = {&lh, &lp}; if (is_3) ca.push_back(&esc);
        return ExecDynOpOnGpu(state, input, cs_m, ca, nullptr, 0u, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, "str.dynamic_ilike_utf8", out_col);
    }
    return false;
}

bool EvalDynamicSplitPartOnGpu(ExecRuntimeState &state, const DeviceTable &input, const Expression &src_e,
                               const Expression &delim_e, const Expression &idx_e, const LogicalType &out_lt,
                               bool coalesce_empty, ExprLoweringSite site, DeviceColumn &out_col) {
    if (out_lt.id() != LogicalTypeId::VARCHAR ||
        (src_e.return_type.id() != LogicalTypeId::VARCHAR && src_e.return_type.id() != LogicalTypeId::SQLNULL) ||
        (delim_e.return_type.id() != LogicalTypeId::VARCHAR && delim_e.return_type.id() != LogicalTypeId::SQLNULL) ||
        (!IsDynamicIntArgType(idx_e.return_type) && idx_e.return_type.id() != LogicalTypeId::SQLNULL)) return false;
    CheckNonBinaryCollationInTypeOrThrow(src_e.return_type); CheckNonBinaryCollationInTypeOrThrow(delim_e.return_type); CheckNonBinaryCollationInTypeOrThrow(out_lt);
    if (src_e.return_type.id() == LogicalTypeId::SQLNULL || idx_e.return_type.id() == LogicalTypeId::SQLNULL ||
        (!coalesce_empty && delim_e.return_type.id() == LogicalTypeId::SQLNULL)) {
        out_col = coalesce_empty ? MakeConstantColumnOnGpu(Value(""), out_lt, input.row_count, state.device_id)
                                 : MakeAllNullColumnOnGpu(out_lt, input.row_count, state.device_id);
        return true;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, src_e, site);
    DeviceColumn delim = delim_e.return_type.id() == LogicalTypeId::SQLNULL
                             ? MakeAllNullColumnOnGpu(LogicalType::VARCHAR, 1ULL, state.device_id)
                             : EvaluateExprOnGpu(state, input, delim_e, site);
    DeviceColumn idx = EvaluateExprOnGpu(state, input, idx_e, site);
    return ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_SPLIT_PART), {&src, &delim, &idx},
                          nullptr, coalesce_empty ? 1u : 0u, out_lt, TENZZA_DTYPE_VARCHAR, "str.dynamic_split_part", out_col);
}

bool EvalDynamicReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                             ExprLoweringSite site, DeviceColumn &out_col) {
    if (fn.children.size() != 3u || fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    for (size_t i = 0u; i < 3u; ++i) {
        if (!fn.children[i]) return false;
        const LogicalTypeId t = fn.children[i]->return_type.id();
        if (t == LogicalTypeId::SQLNULL) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
        if (t != LogicalTypeId::VARCHAR) return false;
        CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
    }
    DeviceColumn s = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    DeviceColumn f = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    DeviceColumn t = EvaluateExprOnGpu(state, input, *fn.children[2], site);
    return ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REPLACE), {&s, &f, &t}, nullptr, 0u,
                          fn.return_type, TENZZA_DTYPE_VARCHAR, "str.dynamic_replace", out_col);
}

bool EvalDynamicScalarFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                                const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col) {
    if (fn.children.size() != 1u || !fn.children[0]) return false;
    const LogicalTypeId cid = fn.children[0]->return_type.id(), rid = fn.return_type.id();
    if (lname == "epoch_ms" && rid == LogicalTypeId::BIGINT) {
        if (cid == LogicalTypeId::SQLNULL) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
        if (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ || cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIME) {
            out_col = EvalEpochMsOnGpu(state, input, EvaluateExprOnGpu(state, input, *fn.children[0], site), cid); return true;
        }
        return false;
    }
    if ((lname == "isnan" || lname == "isinf" || lname == "isfinite") && rid == LogicalTypeId::BOOLEAN) {
        if (cid == LogicalTypeId::SQLNULL) { out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id); return true; }
        if (cid == LogicalTypeId::FLOAT || cid == LogicalTypeId::DOUBLE ||
            (lname != "isnan" && (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ))) {
            out_col = EvalFloatClassPredOnGpu(state, EvaluateExprOnGpu(state, input, *fn.children[0], site), lname, cid); return true;
        }
        return false;
    }
    if ((lname == "degrees" || lname == "radians") && rid == LogicalTypeId::DOUBLE) {
        if (cid == LogicalTypeId::SQLNULL) { out_col = MakeAllNullColumnOnGpu(LogicalType::DOUBLE, input.row_count, state.device_id); return true; }
        if (cid == LogicalTypeId::DOUBLE) {
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            ExprProgBuilder b(1u, TENZZA_DTYPE_F64);
            b.Col(0, 0, TENZZA_DTYPE_F64); b.ConstF64(1, lname == "degrees" ? (180.0 / kDuckDbPiF64) : (kDuckDbPiF64 / 180.0));
            b.Emit(TENZZA_EOP_MULTIPLY, 2, 0, 1, 0, TENZZA_DTYPE_F64);
            out_col = RunCompiledProgramOnGpu(state, b.prog, {&x}, fn.return_type); return true;
        }
    }
    return false;
}

bool EvalTsDiffExtractOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                            const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col) {
    const Expression *ts1_e = nullptr, *ts2_e = nullptr;
    if (MatchTimestampDiffExpr(fn, ts1_e, ts2_e)) {
        DeviceColumn du = EvalCheckedTsDiffMicrosOnGpu(state, input, EvaluateExprOnGpu(state, input, *ts1_e, site),
                                                       EvaluateExprOnGpu(state, input, *ts2_e, site));
        return ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TS_DIFF_INTERVAL), {&du},
                              nullptr, 0u, fn.return_type, TENZZA_DTYPE_I128, "temporal.ts_diff_interval", out_col);
    }
    const Expression *iv_arg = nullptr; int kind = 0;
    if (fn.children.size() == 1u && fn.children[0]) {
        if (lname == "epoch" && fn.return_type.id() == LogicalTypeId::DOUBLE) kind = 1;
        else if (lname == "epoch_ms" && fn.return_type.id() == LogicalTypeId::BIGINT) kind = 2;
        else if (lname == "epoch_us" && fn.return_type.id() == LogicalTypeId::BIGINT) kind = 3;
        else if (lname == "epoch_ns" && fn.return_type.id() == LogicalTypeId::BIGINT) kind = 4;
        if (kind) iv_arg = fn.children[0].get();
    } else if ((lname == "extract" || lname == "date_part" || lname == "datepart") &&
               fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        bool un = false; std::string u;
        if (ExtractConstVarcharValue(*fn.children[0], un, u) && !un) {
            const std::string lu = StringUtil::Lower(u);
            if (lu == "epoch" && fn.return_type.id() == LogicalTypeId::DOUBLE) { kind = 1; iv_arg = fn.children[1].get(); }
            else if ((lu == "epoch_ms" || lu == "milliseconds_since_epoch") && fn.return_type.id() == LogicalTypeId::BIGINT) { kind = 2; iv_arg = fn.children[1].get(); }
        }
    }
    if (!kind || !iv_arg) return dyn_dispatch::EvalIntervalExtractAllUnitsOnGpu(state, input, fn, lname, site, out_col);
    if (!MatchTimestampDiffExpr(*iv_arg, ts1_e, ts2_e)) {
        if (iv_arg->return_type.id() != LogicalTypeId::INTERVAL) return false;
        DeviceColumn ivc = EvaluateExprOnGpu(state, input, *iv_arg, site);
        if (ivc.dtype != TENZZA_DTYPE_I128) return false;
        if (ivc.IsStoreRef() || ivc.IsTransientDict()) EnsureFlatOnGpu(ivc, state.device_id);
        return ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_INTERVAL_EPOCH), {&ivc}, nullptr,
                              static_cast<uint32_t>(kind), fn.return_type, kind == 1 ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64,
                              "temporal.interval_epoch", out_col);
    }
    DeviceColumn du = EvalCheckedTsDiffMicrosOnGpu(state, input, EvaluateExprOnGpu(state, input, *ts1_e, site),
                                                   EvaluateExprOnGpu(state, input, *ts2_e, site));
    if (kind == 3) { out_col = std::move(du); out_col.logical_type = fn.return_type; return true; }
    if (kind == 2 || kind == 4) {
        DeviceColumn sd = (kind == 4) ? MaskInactiveRowsToNullOnGpu(du, input, state.device_id) : ShareColumn(du);
        ExprProgBuilder b(1u, TENZZA_DTYPE_I64); b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, 1000LL);
        b.Emit(kind == 2 ? TENZZA_EOP_INT_DIV : TENZZA_EOP_MULTIPLY, 2, 0, 1, 0, TENZZA_DTYPE_I64,
               kind == 4 ? static_cast<uint32_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) : 0u);
        out_col = RunCompiledProgramOnGpu(state, b.prog, {&sd}, fn.return_type); return true;
    }
    ExprProgBuilder b(1u, TENZZA_DTYPE_F64);
    b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, Interval::MICROS_PER_DAY);
    b.ConstI64(2, TENZZA_DTYPE_I64, Interval::SECS_PER_DAY); b.ConstF64(3, 1000000.0);
    b.Emit(TENZZA_EOP_INT_DIV, 4, 0, 1, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_MOD, 5, 0, 1, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_MULTIPLY, 6, 4, 2, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CAST, 7, 6, 0, 0, TENZZA_DTYPE_F64, 0u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CAST, 8, 5, 0, 0, TENZZA_DTYPE_F64, 0u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_DIVIDE, 9, 8, 3, 0, TENZZA_DTYPE_F64); b.Emit(TENZZA_EOP_ADD, 10, 7, 9, 0, TENZZA_DTYPE_F64);
    out_col = RunCompiledProgramOnGpu(state, b.prog, {&du}, fn.return_type); return true;
}

bool EvalTsDiffIntervalCmpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const BoundComparisonExpression &cmp, ExprLoweringSite site, DeviceColumn &out_col) {
    if (!cmp.left || !cmp.right) return false;
    TenzzaExprOp op = TENZZA_EOP_EQUAL;
    switch (cmp.GetExpressionType()) {
    case ExpressionType::COMPARE_EQUAL: op = TENZZA_EOP_EQUAL; break;
    case ExpressionType::COMPARE_NOTEQUAL: op = TENZZA_EOP_NOT_EQUAL; break;
    case ExpressionType::COMPARE_LESSTHAN: op = TENZZA_EOP_LESS_THAN; break;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = TENZZA_EOP_LESS_THAN_OR_EQUAL; break;
    case ExpressionType::COMPARE_GREATERTHAN: op = TENZZA_EOP_GREATER_THAN; break;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = TENZZA_EOP_GREATER_THAN_OR_EQUAL; break;
    default: return false;
    }
    const Expression *ts1_e = nullptr, *ts2_e = nullptr, *iv_e = nullptr; bool flip = false;
    if (MatchTimestampDiffExpr(*cmp.left, ts1_e, ts2_e) && cmp.right->return_type.id() == LogicalTypeId::INTERVAL &&
        IsSupportedConstantIntervalExpr(*cmp.right)) iv_e = cmp.right.get();
    else if (MatchTimestampDiffExpr(*cmp.right, ts1_e, ts2_e) && cmp.left->return_type.id() == LogicalTypeId::INTERVAL &&
             IsSupportedConstantIntervalExpr(*cmp.left)) { iv_e = cmp.left.get(); flip = true; }
    else return false;
    Value iv_val;
    if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *iv_e, iv_val)) return false;
    if (flip) {
        if (op == TENZZA_EOP_LESS_THAN) op = TENZZA_EOP_GREATER_THAN;
        else if (op == TENZZA_EOP_LESS_THAN_OR_EQUAL) op = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
        else if (op == TENZZA_EOP_GREATER_THAN) op = TENZZA_EOP_LESS_THAN;
        else if (op == TENZZA_EOP_GREATER_THAN_OR_EQUAL) op = TENZZA_EOP_LESS_THAN_OR_EQUAL;
    }
    if (iv_val.IsNull()) {
        (void)EvalCheckedTsDiffMicrosOnGpu(state, input, EvaluateExprOnGpu(state, input, *ts1_e, site),
                                           EvaluateExprOnGpu(state, input, *ts2_e, site));
        out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id); return true;
    }
    int64_t rhs_us = 0LL;
    if (!ComputeNormalizedIntervalMicros(IntervalValue::Get(iv_val), rhs_us)) return false;
    DeviceColumn du = EvalCheckedTsDiffMicrosOnGpu(state, input, EvaluateExprOnGpu(state, input, *ts1_e, site),
                                                   EvaluateExprOnGpu(state, input, *ts2_e, site));
    ExprProgBuilder b(1u, TENZZA_DTYPE_BOOL);
    b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, rhs_us);
    b.Emit(static_cast<uint8_t>(op), 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
    out_col = RunCompiledProgramOnGpu(state, b.prog, {&du}, LogicalType::BOOLEAN); return true;
}

bool EvalSimilarToOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                        const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col,
                        const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = dyn_dispatch::ResolveCompiledExprNode(state, fn, compiled_opt);
    const std::string &cname = (cn && !cn->canonical_name.empty()) ? cn->canonical_name : lname;
    if ((cname != "similar_to" && cname != "not_similar_to") || fn.children.size() != 2u ||
        !fn.children[0] || !fn.children[1] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR || fn.return_type.id() != LogicalTypeId::BOOLEAN) return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
    TenzzaStringRegexNfaEvalAccessorFn nfa_fn = GetStringRegexNfaEvalFn();
    bool p_null = false; std::string sim_pat;
    if (!nfa_fn || !ExtractConstVarcharValue(*fn.children[1], p_null, sim_pat, &state.exec_ctx.client)) return false;
    if (p_null) { out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id); return true; }
    std::string re2; re2.reserve(sim_pat.size() * 2u);
    bool in_cls = false, saw_caret = false; size_t cls_len = 0u;
    for (size_t i = 0u; i < sim_pat.size(); ++i) {
        const char c = sim_pat[i];
        if (c == '\\') { if (i + 1u >= sim_pat.size()) return false; re2.push_back('\\'); re2.push_back(sim_pat[++i]); if (in_cls) ++cls_len; }
        else if (in_cls) {
            if (c == ']' && cls_len > 0u) in_cls = false;
            else if (c == '^' && cls_len == 0u && !saw_caret) saw_caret = true;
            else ++cls_len;
            re2.push_back(c);
        } else if (c == '[') { in_cls = true; cls_len = 0u; saw_caret = false; re2.push_back(c); }
        else if (c == '%') re2.append(".*"); else if (c == '_') re2.push_back('.'); else if (c == '.') re2.append("\\."); else re2.push_back(c);
    }
    if (in_cls) return false;
    DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (hay.row_count == 0ULL) { out_col = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, state.device_id); return true; }
    if (hay.IsIndexedStoreRef() || hay.IsTransientDict()) EnsureFlatOnGpu(hay, state.device_id);
    TenzzaRegexNfaSpec spec; std::memset(&spec, 0, sizeof(spec));
    spec.op_mode = TENZZA_REGEX_NFA_FULL_MATCH; spec.h_pattern = re2.empty() ? nullptr : re2.data(); spec.pattern_len = static_cast<uint32_t>(re2.size());
    const TenzzaColumnView sv = hay.MakeView(); ScopedRawViewGuard rg(state.device_id);
    if (nfa_fn(&sv, &spec, &rg.view, state.device_id) != TENZZA_STRING_OK) return false;
    DeviceColumn matched = AdoptRawViewToOwnedColumnOnGpu(rg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, state.device_id);
    state.RecordVariant("str.similar_to", "string_regex_nfa"); state.RecordKernelLaunch(1ULL);
    const bool negated = (cn && cn->kind == ExprOpDispatchKind::RegexNfa) ? ((cn->flags & expr_plan_flags::kRegexNegated) != 0u) : (cname == "not_similar_to");
    out_col = negated ? EvalUnaryVmOp(state, TENZZA_EOP_NOT, matched, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL) : std::move(matched);
    return true;
}

} // namespace expr_eval_detail

namespace dyn_dispatch {

bool EvalUnicodeCase2PassMaskedOnGpu(ExecRuntimeState &state, const DeviceTable &input, const DeviceColumn &src_col,
                                     bool to_upper, const LogicalType &out_ltype, DeviceColumn &out_col) {
    TenzzaStringUnicodeCase2PassAccessorFn fn = GetStringUnicodeCase2PassFn();
    if (!fn || src_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (src_col.row_count == 0ULL) { out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true; }
    const DeviceColumn *eff = &src_col; DeviceColumn flat_h;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) { flat_h = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id); eff = &flat_h; }
    for (int pass = 0; pass < 2; ++pass) {
        TenzzaColumnView sv = eff->MakeView();
        if (input.has_filter_bitmask && !input.filter_bitmask.Empty() && input.row_count == eff->row_count)
            sv._reserved_m2 = reinterpret_cast<uint64_t>(input.filter_bitmask.As<uint64_t>());
        fused_stage_op::ScopedRawViewGuard rg(state.device_id);
        const int32_t rc = fn(&sv, to_upper ? 1u : 0u, &rg.view, state.device_id);
        if (rc == TENZZA_STRING_OK) {
            out_col = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(rg, out_ltype, TENZZA_DTYPE_VARCHAR, state.device_id);
            state.RecordVariant("str.unicode_case_2pass", "string_unicode_case"); state.RecordKernelLaunch(2ULL); return true;
        }
        if (pass == 0 && rc == TENZZA_STRING_ERR_UNSUPPORTED_OP && eff->IsStoreRef()) { flat_h = MaterializeStoreRefToFlatOnGpu(*eff, state.device_id); eff = &flat_h; continue; }
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL)
            throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: unicode_case_2pass output exceeds 32-bit offset limit");
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_unicode_case_2pass");
    }
    return false;
}

bool EvalRegexUnicodeOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t op_mode, uint8_t sub_op,
                           uint8_t group_idx, const std::string &pat, const std::string &opts, const std::string &rew,
                           const DeviceColumn &src_col, const DeviceColumn *idx_col_or_null, const LogicalType &out_ltype,
                           TenzzaDType out_dtype, const char *variant_tag, DeviceColumn &out_col) {
    if (pat.size() > 65535u || rew.size() > 256u || opts.size() > 255u || group_idx >= 10u) return false;
    std::string pl; pl.reserve(8u + pat.size() + opts.size() + rew.size());
    const char hdr[8] = {static_cast<char>(op_mode), static_cast<char>(sub_op), static_cast<char>(group_idx),
                         static_cast<char>(opts.size()), static_cast<char>(pat.size() & 0xFFu),
                         static_cast<char>((pat.size() >> 8u) & 0xFFu), static_cast<char>(rew.size() & 0xFFu),
                         static_cast<char>((rew.size() >> 8u) & 0xFFu)};
    pl.append(hdr, 8u); pl.append(pat); pl.append(opts); pl.append(rew);
    std::vector<const DeviceColumn *> args(1u, &src_col); if (idx_col_or_null) args.push_back(idx_col_or_null);
    return ExecDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REGEXP_UNICODE), args,
                          pl.data(), static_cast<uint32_t>(pl.size()), out_ltype, out_dtype, variant_tag, out_col);
}

bool EvalRegexUnicodeExprOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                               ExprLoweringSite site, DeviceColumn &out_col, const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = ResolveCompiledExprNode(state, fn, compiled_opt);
    const std::string lname = (cn && !cn->canonical_name.empty()) ? cn->canonical_name : CanonicalFuncName(fn);
    if (fn.children.size() < 2u || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR || fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    uint8_t op_mode = 0u; TenzzaDType out_dt = TENZZA_DTYPE_BOOL;
    std::string pat, opts, rew; bool any_null = false; int64_t grp = 0LL;
    auto ext_s = [&](const Expression &e, std::string &dst) {
        bool n = false;
        if (e.return_type.id() != LogicalTypeId::VARCHAR || !ExtractConstVarcharValue(e, n, dst, &state.exec_ctx.client)) return false;
        any_null = any_null || n; return true;
    };
    if (lname == "regexp_matches" || lname == "regexp_full_match") {
        if (fn.children.size() > 3u || fn.return_type.id() != LogicalTypeId::BOOLEAN || !ext_s(*fn.children[1], pat) ||
            (fn.children.size() == 3u && (!fn.children[2] || !ext_s(*fn.children[2], opts)))) return false;
        op_mode = (lname == "regexp_full_match") ? 1u : 0u;
    } else if (lname == "regexp_extract") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || fn.children.size() > 4u || !ext_s(*fn.children[1], pat)) return false;
        if (fn.children.size() >= 3u) {
            bool gn = false;
            if (!fn.children[2] || !fn.children[2]->return_type.IsIntegral() || !ExtractConstInt64Value(*fn.children[2], gn, grp)) return false;
            any_null = any_null || gn; if (!any_null && (grp < 0LL || grp > 9LL)) return false;
        }
        if (fn.children.size() == 4u && (!fn.children[3] || !ext_s(*fn.children[3], opts))) return false;
        op_mode = 2u; out_dt = TENZZA_DTYPE_VARCHAR;
    } else if (lname == "regexp_replace") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || (fn.children.size() != 3u && fn.children.size() != 4u) ||
            !fn.children[2] || !ext_s(*fn.children[1], pat) || !ext_s(*fn.children[2], rew) ||
            (fn.children.size() == 4u && (!fn.children[3] || !ext_s(*fn.children[3], opts)))) return false;
        op_mode = 3u; out_dt = TENZZA_DTYPE_VARCHAR;
    } else return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
    if (out_dt == TENZZA_DTYPE_VARCHAR) CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    if (any_null) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    return EvalRegexUnicodeOnGpu(state, input, op_mode, 0u, static_cast<uint8_t>(grp), pat, opts, rew,
                                 src, nullptr, fn.return_type, out_dt, "str.regex_unicode", out_col);
}

bool EvalRegexReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                           ExprLoweringSite site, DeviceColumn &out_col, const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = ResolveCompiledExprNode(state, fn, compiled_opt);
    if (cn && (cn->flags & expr_plan_flags::kRegexHasNonAscii) != 0u)
        return EvalRegexUnicodeExprOnGpu(state, input, fn, site, out_col, cn);
    return EvalM4RegexNfaOnGpu(state, input, fn, site, out_col, cn) ||
           EvalRegexUnicodeExprOnGpu(state, input, fn, site, out_col, cn);
}

bool EvalDynamicStringOpOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                              const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col,
                              const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = ResolveCompiledExprNode(state, fn, compiled_opt);
    const std::string &cname = (cn && !cn->canonical_name.empty()) ? cn->canonical_name : lname;
    if (cn) {
        switch (cn->kind) {
        case ExprOpDispatchKind::RegexNfa:
            return (cname == "similar_to" || cname == "not_similar_to")
                       ? expr_eval_detail::EvalSimilarToOnGpu(state, input, fn, cname, site, out_col, cn)
                       : EvalM4RegexNfaOnGpu(state, input, fn, site, out_col, cn);
        case ExprOpDispatchKind::RegexUnicode: return EvalRegexUnicodeExprOnGpu(state, input, fn, site, out_col, cn);
        case ExprOpDispatchKind::RegexReplace: return EvalRegexReplaceOnGpu(state, input, fn, site, out_col, cn);
        case ExprOpDispatchKind::DynamicString:
            if (cn->spec_id != 0u) return DispatchDynScalarOpOnGpu(state, input, fn, cname, site, (cn->flags & expr_plan_flags::kDynSpecPostKey) != 0u, out_col, cn);
            return (cname == "replace") ? expr_eval_detail::EvalDynamicReplaceOnGpu(state, input, fn, site, out_col)
                                        : expr_eval_detail::EvalDynamicLikeOnGpu(state, input, fn, cname, site, out_col);
        default: return false;
        }
    }
    if (cname == "similar_to" || cname == "not_similar_to") return expr_eval_detail::EvalSimilarToOnGpu(state, input, fn, cname, site, out_col);
    return (cname == "replace") ? expr_eval_detail::EvalDynamicReplaceOnGpu(state, input, fn, site, out_col)
                                : expr_eval_detail::EvalDynamicLikeOnGpu(state, input, fn, cname, site, out_col);
}

} // namespace dyn_dispatch
} // namespace tenzza
} // namespace duckdb
