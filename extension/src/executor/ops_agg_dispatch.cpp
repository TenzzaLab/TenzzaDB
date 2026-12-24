// SPDX-License-Identifier: Apache-2.0
// Thin cross-TU aggregate forwarders into `GpuAggSink` plus narrowed temporal EXTRACT / STRFTIME
// key rewriting (Slice S-4D). Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07/SC-08 hits.

#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_internal.hpp"
#include "abi/column_bridge.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace agg_sink_detail {

namespace {

bool MatchTemporalExtractUnit(const std::string &u, TenzzaExprOp &op_out, bool &is_doy_out,
                              bool &is_year_out, uint64_t &max_ndv_out) {
    is_doy_out = is_year_out = false;
    if (u == "year" || u == "yr" || u == "years" || u == "yrs") { op_out = TENZZA_EOP_EXTRACT_YEAR; is_year_out = true; max_ndv_out = 256ULL; return true; }
    if (u == "quarter" || u == "quarters") { op_out = TENZZA_EOP_EXTRACT_QUARTER; max_ndv_out = 5ULL; return true; }
    if (u == "month" || u == "mon" || u == "months" || u == "mons") { op_out = TENZZA_EOP_EXTRACT_MONTH; max_ndv_out = 13ULL; return true; }
    if (u == "day" || u == "dayofmonth" || u == "days") { op_out = TENZZA_EOP_EXTRACT_DAY; max_ndv_out = 32ULL; return true; }
    if (u == "hour" || u == "hr" || u == "hours" || u == "hrs") { op_out = TENZZA_EOP_EXTRACT_HOUR; max_ndv_out = 25ULL; return true; }
    if (u == "minute" || u == "min" || u == "minutes" || u == "mins") { op_out = TENZZA_EOP_EXTRACT_MINUTE; max_ndv_out = 61ULL; return true; }
    if (u == "second" || u == "sec" || u == "seconds" || u == "secs") { op_out = TENZZA_EOP_EXTRACT_SECOND; max_ndv_out = 61ULL; return true; }
    if (u == "dow" || u == "dayofweek") { op_out = TENZZA_EOP_EXTRACT_DOW; max_ndv_out = 8ULL; return true; }
    if (u == "week" || u == "weeks") { op_out = TENZZA_EOP_EXTRACT_WEEK; max_ndv_out = 55ULL; return true; }
    if (u == "doy" || u == "dayofyear") { op_out = TENZZA_EOP_EXTRACT_DOY; is_doy_out = true; max_ndv_out = 367ULL; return true; }
    return false;
}

} // namespace

bool TryMatchSmallDomainExtractExpr(const Expression &expr, SmallDomainExtractSpec &spec_out) {
    spec_out = SmallDomainExtractSpec();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const LogicalTypeId rid = fn.return_type.id();
    const std::string cname = CanonicalFuncName(fn);

    if (rid == LogicalTypeId::VARCHAR && cname == "strftime" && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &fv = fn.children[1]->Cast<BoundConstantExpression>().value;
        const Expression *sarg = fn.children[0].get();
        const LogicalTypeId cid = sarg->return_type.id();
        if (fv.IsNull() || fv.type().id() != LogicalTypeId::VARCHAR ||
            (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP) ||
            sarg->IsVolatile() || sarg->HasSubquery() || ExprContainsErrorFunction(*sarg) ||
            !GetStringExprEngineApi().library_loaded || !GetStringExprEngineApi().expr_eval_strftime) return false;
        const std::string fmt = StringValue::Get(fv);
        TenzzaExprOp op = TENZZA_EOP_DATE_TRUNC_DAY; LogicalType ntype = LogicalType::DATE;
        TenzzaDType ndt = TENZZA_DTYPE_I32; uint64_t ndv = 0ULL;
        if (fmt == "%Y-%m-%d" || fmt == "%F" || fmt == "%Y/%m/%d") ndv = 16384ULL;
        else if (fmt == "%Y-%m") { op = TENZZA_EOP_DATE_TRUNC_MONTH; ndv = 2048ULL; }
        else if (fmt == "%Y") { op = TENZZA_EOP_DATE_TRUNC_YEAR; ndv = 256ULL; }
        else if (fmt == "%Y-%m-%d %H") { op = TENZZA_EOP_DATE_TRUNC_HOUR; ntype = LogicalType::TIMESTAMP; ndt = TENZZA_DTYPE_I64; ndv = 65536ULL; }
        else if (fmt == "%Y-%m-%d %H:%M") { op = TENZZA_EOP_DATE_TRUNC_MINUTE; ntype = LogicalType::TIMESTAMP; ndt = TENZZA_DTYPE_I64; ndv = 262144ULL; }
        else if (fmt == "%Y-%m-%d %H:%M:%S" || fmt == "%F %T") { op = TENZZA_EOP_DATE_TRUNC_SECOND; ntype = LogicalType::TIMESTAMP; ndt = TENZZA_DTYPE_I64; ndv = 1048576ULL; }
        else return false;
        spec_out.active = spec_out.is_strftime = true; spec_out.extract_op = op;
        spec_out.arg_expr = sarg; spec_out.narrow_type = ntype; spec_out.narrow_dtype = ndt;
        spec_out.strftime_fmt = fmt; spec_out.est_max_ndv = ndv;
        return true;
    }

    if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::INTEGER) return false;
    TenzzaExprOp op = TENZZA_EOP_EXTRACT_MINUTE;
    bool is_doy = false, is_year = false, matched = false;
    uint64_t max_ndv = 0ULL;
    const Expression *arg = nullptr;
    if (fn.children.size() == 1u && fn.children[0]) {
        matched = MatchTemporalExtractUnit(cname, op, is_doy, is_year, max_ndv);
        if (matched) arg = fn.children[0].get();
    } else if ((cname == "date_part" || cname == "extract") && fn.children.size() == 2u &&
               fn.children[0] && fn.children[1] &&
               fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
        if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
            matched = MatchTemporalExtractUnit(StringUtil::Lower(StringValue::Get(uv)), op,
                                               is_doy, is_year, max_ndv);
            if (matched) arg = fn.children[1].get();
        }
    }
    if (!matched || arg == nullptr) return false;
    const LogicalTypeId cid = arg->return_type.id();
    if (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP &&
        cid != LogicalTypeId::TIME && cid != LogicalTypeId::TIMESTAMP_TZ) return false;
    if (cid == LogicalTypeId::TIME && op != TENZZA_EOP_EXTRACT_HOUR &&
        op != TENZZA_EOP_EXTRACT_MINUTE && op != TENZZA_EOP_EXTRACT_SECOND) return false;
    if (arg->IsVolatile() || arg->HasSubquery() || ExprContainsErrorFunction(*arg)) return false;

    spec_out.active = true; spec_out.extract_op = op; spec_out.arg_expr = arg;
    spec_out.est_max_ndv = max_ndv;
    spec_out.narrow_type = is_year ? LogicalType::INTEGER
                                   : (is_doy ? LogicalType::USMALLINT : LogicalType::UTINYINT);
    spec_out.narrow_dtype = is_year ? TENZZA_DTYPE_I32 : (is_doy ? TENZZA_DTYPE_U16 : TENZZA_DTYPE_U8);
    return true;
}

bool TryEvalNarrowedExtractKeyOnGpu(ExecRuntimeState &state, const DeviceTable &tbl,
                                    const SmallDomainExtractSpec &spec, ExprLoweringSite site,
                                    DeviceColumn &out_col) {
    if (!spec.active || spec.arg_expr == nullptr) return false;
    DeviceColumn src = EvaluateExprOnGpu(state, tbl, *spec.arg_expr, site);
    if (src.dtype != TENZZA_DTYPE_I32 && src.dtype != TENZZA_DTYPE_I64) return false;
    if (spec.is_strftime && spec.arg_expr->return_type.id() == LogicalTypeId::DATE &&
        spec.extract_op == TENZZA_EOP_DATE_TRUNC_DAY) {
        out_col = std::move(src); out_col.logical_type = spec.narrow_type; return true;
    }
    fused_stage_op::ExprProgBuilder pb(1u, spec.narrow_dtype);
    pb.Emit(TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, src.dtype);
    pb.Emit(static_cast<uint8_t>(spec.extract_op), 1u, 0u, 0u, 0u,
            spec.is_strftime ? spec.narrow_dtype : TENZZA_DTYPE_I32,
            static_cast<uint8_t>(src.dtype));
    if (!spec.is_strftime) pb.Emit(TENZZA_EOP_CAST, 2u, 1u, 0u, 0u, spec.narrow_dtype);
    std::vector<const DeviceColumn *> ins(1u, &src);
    out_col = RunCompiledProgramOnGpu(state, pb.prog, ins, spec.narrow_type);
    return true;
}

DeviceColumn RestoreStrftimeKeyColumnOnGpu(ExecRuntimeState &state,
                                           const DeviceColumn &temporal_col,
                                           const std::string &fmt_str,
                                           const LogicalType &target_type) {
    if (temporal_col.row_count == 0ULL) {
        return AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
    }
    DeviceColumn flat_holder;
    const DeviceColumn *eff = &temporal_col;
    if (temporal_col.IsStoreRef()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(temporal_col, state.device_id);
        eff = &flat_holder;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || !sapi.expr_eval_strftime) {
        throw NotImplementedException("RestoreStrftimeKeyColumnOnGpu: tenzza_expr_eval_strftime unavailable");
    }
    const uint64_t per_row = std::max<uint64_t>(24ULL, fmt_str.size() + 16ULL);
    uint64_t bcap = (eff->row_count > (0x7FFFFFFFULL / per_row)) ? 0x7FFFFFFFULL : std::max<uint64_t>(64ULL, eff->row_count * per_row);
    for (int attempt = 0; attempt < 4; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, eff->row_count, bcap, true, state.device_id);
        const TenzzaColumnView sv = eff->MakeView();
        TenzzaColumnView dv = dst.MakeMutableView();
        const int32_t rc = sapi.expr_eval_strftime(&sv, fmt_str.data(), static_cast<uint32_t>(fmt_str.size()), &dv, state.device_id);
        if (rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL && attempt < 3) {
            const uint64_t grown = (bcap > (0x7FFFFFFFULL / 2ULL)) ? 0x7FFFFFFFULL : (bcap * 2ULL);
            const uint64_t req = (dv.byte_count > 0ULL && dv.byte_count <= 0x7FFFFFFFULL) ? dv.byte_count : grown;
            bcap = std::min<uint64_t>(0x7FFFFFFFULL, std::max<uint64_t>(req, grown));
            continue;
        }
        if (rc != TENZZA_EXPR_OK) MapExprEngineStatusToDuckDBException(rc, "RestoreStrftimeKeyColumnOnGpu");
        dst.row_count = dv.row_count; dst.byte_count = dv.byte_count; dst.has_nulls = (dv.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime"); state.RecordKernelLaunch(1ULL);
        return dst;
    }
    throw NotImplementedException("RestoreStrftimeKeyColumnOnGpu: output buffer size exceeded");
}

bool TryPrepareNarrowedExtractProjAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                           DeviceTable &input_out,
                                           std::vector<int32_t> &narrowed_slot_for_key,
                                           std::vector<std::string> &narrowed_strftime_fmt_for_key,
                                           bool &empty_result_out) {
    empty_result_out = false;
    narrowed_slot_for_key.clear();
    narrowed_strftime_fmt_for_key.clear();
    if (!state.forced_variant.empty() || agg_node.groups.empty() || agg_node.children.size() != 1u ||
        !agg_node.children[0] || agg_node.children[0]->kind != ExecNodeKind::PROJECTION) return false;
    const ExecNode &proj = *agg_node.children[0];
    if (proj.children.size() != 1u || !proj.children[0] ||
        proj.expressions.size() != proj.output_bindings.size() || proj.expressions.empty()) return false;

    const size_t nslots = proj.expressions.size();
    std::unordered_map<uint64_t, size_t> proj_bmap;
    proj_bmap.reserve(nslots);
    std::vector<SmallDomainExtractSpec> slot_specs(nslots);
    bool any_cand = false;
    for (size_t s = 0u; s < nslots; ++s) {
        if (!proj.expressions[s]) return false;
        proj_bmap[PackBindingKey(proj.output_bindings[s])] = s;
        if (TryMatchSmallDomainExtractExpr(*proj.expressions[s], slot_specs[s])) any_cand = true;
    }
    if (!any_cand) return false;

    std::vector<uint8_t> blocked_slot(nslots, 0u);
    auto mark_blocked = [&](const Expression &expr) -> bool {
        std::unordered_set<uint64_t> binds; std::unordered_set<idx_t> refs; bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) return false;
        for (auto it = binds.begin(); it != binds.end(); ++it) {
            auto sit = proj_bmap.find(*it);
            if (sit != proj_bmap.end() && sit->second < nslots) blocked_slot[sit->second] = 1u;
        }
        for (auto it = refs.begin(); it != refs.end(); ++it) if (*it < nslots) blocked_slot[*it] = 1u;
        return true;
    };
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; c < agg.children.size(); ++c) if (agg.children[c] && !mark_blocked(*agg.children[c])) return false;
        if (agg.filter && !mark_blocked(*agg.filter)) return false;
    }

    const size_t num_keys = agg_node.groups.size();
    std::vector<int32_t> key_slot(num_keys, -1);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k]) return false;
        const Expression &ke = *agg_node.groups[k]; size_t ps = 0u;
        if (ResolveExprColSlot(ke, proj.output_bindings, nslots, ps) && slot_specs[ps].active &&
            proj.expressions[ps]->return_type == ke.return_type) key_slot[k] = static_cast<int32_t>(ps);
        else if (!mark_blocked(ke)) return false;
    }

    std::vector<uint8_t> narrow_slot(nslots, 0u);
    bool any_narrow = false, any_strftime = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_slot[k] < 0) continue;
        const size_t ps = static_cast<size_t>(key_slot[k]);
        if (blocked_slot[ps] != 0u) key_slot[k] = -1;
        else { narrow_slot[ps] = 1u; any_narrow = true; if (slot_specs[ps].is_strftime) any_strftime = true; }
    }
    if (!any_narrow) return false;

    DeviceTable proj_base = ExecuteExecNode(state, *proj.children[0]);
    EnsureHostTableUploadedToGpu(state, proj_base);
    if (proj_base.row_count == 0ULL) { empty_result_out = true; return true; }
    if (proj_base.row_count < (any_strftime ? 4096ULL : 262144ULL)) {
        input_out = ExecuteProjectionNodeWithInput(state, proj, std::move(proj_base));
        EnsureHostTableUploadedToGpu(state, input_out);
        narrowed_slot_for_key.assign(num_keys, -1);
        narrowed_strftime_fmt_for_key.assign(num_keys, std::string());
        return true;
    }
    if (proj_base.has_filter_bitmask) {
        bool need_compact = false, has_cv = false;
        for (size_t s = 0u; !need_compact && s < nslots; ++s) {
            if (ExprContainsErrorFunction(*proj.expressions[s])) need_compact = true;
            else if (IsComputedVarcharExpr(*proj.expressions[s], proj_base)) has_cv = true;
        }
        if (!need_compact && has_cv && ComputeEffectiveRowCount(state, proj_base) * 4ULL < proj_base.row_count) {
            need_compact = true;
        }
        if (need_compact) {
            EnsureCompactedOnGpu(proj_base, state.device_id);
            if (proj_base.row_count == 0ULL) { empty_result_out = true; return true; }
        }
    }

    std::vector<uint8_t> actual_narrow(nslots, 0u);
    auto eval_once = [&]() {
        actual_narrow.assign(nslots, 0u);
        DeviceTable out; out.row_count = proj_base.row_count; out.device_id = state.device_id;
        out.bindings = proj.output_bindings; ShareFilterBitmaskMeta(proj_base, out);
        out.columns.reserve(nslots);
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
        for (size_t s = 0u; s < nslots; ++s) {
            const Expression &e = *proj.expressions[s];
            if (narrow_slot[s]) {
                CheckNonBinaryCollationOrThrow(e); DeviceColumn ncol;
                if (TryEvalNarrowedExtractKeyOnGpu(state, proj_base, slot_specs[s], ExprLoweringSite::PROJECTION, ncol)) {
                    out.columns.push_back(std::move(ncol)); actual_narrow[s] = 1u; continue;
                }
            }
            size_t dslot = 0u;
            if (fused_stage_op::ResolveBoundColSlot(proj_base, e, dslot) && proj_base.columns[dslot].logical_type == e.return_type) {
                CheckNonBinaryCollationOrThrow(e);
                DeviceColumn sh = ShareColumn(proj_base.columns[dslot]); sh.logical_type = e.return_type;
                out.columns.push_back(std::move(sh)); continue;
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            auto cit = cse_ok ? cse.find(&e) : cse.end();
            if (cit != cse.end()) { out.columns.push_back(ShareColumn(out.columns[cit->second])); continue; }
            const size_t oi = out.columns.size();
            out.columns.push_back(EvaluateExprOnGpu(state, proj_base, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) cse[&e] = oi;
        }
        return out;
    };
    auto retry_compact = [&](int pass) -> bool {
        if (pass != 0 || !proj_base.has_filter_bitmask) return false;
        EnsureCompactedOnGpu(proj_base, state.device_id);
        if (proj_base.row_count == 0ULL) empty_result_out = true;
        return true;
    };
    for (int pass = 0; pass < 2; ++pass) {
        try { input_out = eval_once(); break; }
        catch (const OutOfRangeException &) { if (!retry_compact(pass)) throw; if (empty_result_out) return true; }
        catch (const ConversionException &) { if (!retry_compact(pass)) throw; if (empty_result_out) return true; }
    }

    narrowed_slot_for_key.assign(num_keys, -1);
    narrowed_strftime_fmt_for_key.assign(num_keys, std::string());
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_slot[k] >= 0 && actual_narrow[static_cast<size_t>(key_slot[k])] != 0u) {
            const size_t ps = static_cast<size_t>(key_slot[k]);
            narrowed_slot_for_key[k] = key_slot[k];
            if (slot_specs[ps].is_strftime) narrowed_strftime_fmt_for_key[k] = slot_specs[ps].strftime_fmt;
        }
    }
    return true;
}

} // namespace agg_sink_detail

namespace ops_detail {

DeviceTable ExecuteAggregateNodeImpl(ExecRuntimeState &state, const ExecNode &node,
                                     const GroupedAggExecOptions *override_opts,
                                     CapturedAggWorkTable *captured_work_out,
                                     DeviceTable *precomputed_input_or_null) {
    return agg_sink_detail::ExecuteAggregateViaGpuAggSink(
        state, node, override_opts, captured_work_out, precomputed_input_or_null, 0);
}

} // namespace ops_detail

DeviceTable ExecuteAggregateNode(ExecRuntimeState &state, const ExecNode &node) {
    return agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, node, nullptr, nullptr, nullptr, 0);
}

DeviceTable ExecuteAggregateNodeOnTable(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable input) {
    return agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, node, nullptr, nullptr, &input, 0);
}

} // namespace tenzza
} // namespace duckdb
