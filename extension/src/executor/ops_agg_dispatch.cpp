// SPDX-License-Identifier: Apache-2.0
// Narrowed temporal-extract aggregate rewriting and main ExecuteAggregateNode dispatch.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/gpu_cost_model.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/morsel_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_e5_sip_helper.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

bool ShouldProactivelyChunkAggInput(const ExecNode &agg_node, const DeviceTable &input);
bool TryExecuteChunkedVarcharAggWithLimitOpts(
    ExecRuntimeState &state, const ExecNode &agg_node,
    const std::vector<const ExecNode *> &proj_chain, const DeviceTable &base_table,
    const ops_detail::GroupedAggExecOptions *override_opts, DeviceTable &out_table);

using namespace ops_detail;

namespace {

struct SmallDomainExtractSpec {
    bool active;
    bool is_strftime;
    TenzzaExprOp extract_op;
    const Expression *arg_expr;
    LogicalType narrow_type;
    TenzzaDType narrow_dtype;
    std::string strftime_fmt;
    uint64_t est_max_ndv;

    SmallDomainExtractSpec()
        : active(false),
          is_strftime(false),
          extract_op(TENZZA_EOP_EXTRACT_MINUTE),
          arg_expr(nullptr),
          narrow_type(LogicalType::UTINYINT),
          narrow_dtype(TENZZA_DTYPE_U8),
          est_max_ndv(0ULL) {}
};

// Matches bounded temporal EXTRACT / DATE_PART / STRFTIME expressions whose exact domain fits
// bijectively in UTINYINT, USMALLINT, or 32-bit INTEGER/DATE, preserving NULL and +/-infinity
// semantics and slashing grouped-agg key width by 2x-8x.
bool TryMatchSmallDomainExtractExpr(const Expression &expr, SmallDomainExtractSpec &spec_out) {
    spec_out = SmallDomainExtractSpec();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const LogicalTypeId rid = fn.return_type.id();
    const std::string lname = StringUtil::Lower(fn.function.name);
    if (rid == LogicalTypeId::VARCHAR && lname == "strftime" && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &fv = fn.children[1]->Cast<BoundConstantExpression>().value;
        const Expression *sarg = fn.children[0].get();
        const LogicalTypeId cid = sarg->return_type.id();
        if (!fv.IsNull() && fv.type().id() == LogicalTypeId::VARCHAR &&
            (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP) &&
            !sarg->IsVolatile() && !sarg->HasSubquery() && !ExprContainsErrorFunction(*sarg) &&
            GetStringExprEngineApi().expr_eval_strftime != nullptr) {
            const std::string fmt = StringValue::Get(fv);
            TenzzaExprOp trunc_op = TENZZA_EOP_DATE_TRUNC_DAY;
            LogicalType ntype = LogicalType::DATE;
            TenzzaDType ndt = TENZZA_DTYPE_I32;
            uint64_t est_ndv = 0ULL;
            bool ok_fmt = false;
            if (fmt == "%Y-%m-%d" || fmt == "%F" || fmt == "%Y/%m/%d") {
                trunc_op = TENZZA_EOP_DATE_TRUNC_DAY; ntype = LogicalType::DATE; ndt = TENZZA_DTYPE_I32; est_ndv = 16384ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m") {
                trunc_op = TENZZA_EOP_DATE_TRUNC_MONTH; ntype = LogicalType::DATE; ndt = TENZZA_DTYPE_I32; est_ndv = 2048ULL; ok_fmt = true;
            } else if (fmt == "%Y") {
                trunc_op = TENZZA_EOP_DATE_TRUNC_YEAR; ntype = LogicalType::DATE; ndt = TENZZA_DTYPE_I32; est_ndv = 256ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m-%d %H") {
                trunc_op = TENZZA_EOP_DATE_TRUNC_HOUR; ntype = LogicalType::TIMESTAMP; ndt = TENZZA_DTYPE_I64; est_ndv = 65536ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m-%d %H:%M") {
                trunc_op = TENZZA_EOP_DATE_TRUNC_MINUTE; ntype = LogicalType::TIMESTAMP; ndt = TENZZA_DTYPE_I64; est_ndv = 262144ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m-%d %H:%M:%S" || fmt == "%F %T") {
                trunc_op = TENZZA_EOP_DATE_TRUNC_SECOND; ntype = LogicalType::TIMESTAMP; ndt = TENZZA_DTYPE_I64; est_ndv = 1048576ULL; ok_fmt = true;
            }
            if (ok_fmt) {
                spec_out.active = true;
                spec_out.is_strftime = true;
                spec_out.extract_op = trunc_op;
                spec_out.arg_expr = sarg;
                spec_out.narrow_type = ntype;
                spec_out.narrow_dtype = ndt;
                spec_out.strftime_fmt = fmt;
                spec_out.est_max_ndv = est_ndv;
                return true;
            }
        }
        return false;
    }
    if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::INTEGER) {
        return false;
    }
    bool matched = false;
    TenzzaExprOp op = TENZZA_EOP_EXTRACT_MINUTE;
    bool is_doy = false;
    bool is_year = false;
    const Expression *arg = nullptr;

    if (fn.children.size() == 1u && fn.children[0]) {
        if (lname == "year") { matched = true; op = TENZZA_EOP_EXTRACT_YEAR; is_year = true; }
        else if (lname == "quarter") { matched = true; op = TENZZA_EOP_EXTRACT_QUARTER; }
        else if (lname == "month") { matched = true; op = TENZZA_EOP_EXTRACT_MONTH; }
        else if (lname == "day" || lname == "dayofmonth") { matched = true; op = TENZZA_EOP_EXTRACT_DAY; }
        else if (lname == "hour") { matched = true; op = TENZZA_EOP_EXTRACT_HOUR; }
        else if (lname == "minute") { matched = true; op = TENZZA_EOP_EXTRACT_MINUTE; }
        else if (lname == "second") { matched = true; op = TENZZA_EOP_EXTRACT_SECOND; }
        else if (lname == "dow" || lname == "dayofweek") { matched = true; op = TENZZA_EOP_EXTRACT_DOW; }
        else if (lname == "week") { matched = true; op = TENZZA_EOP_EXTRACT_WEEK; }
        else if (lname == "doy" || lname == "dayofyear") { matched = true; op = TENZZA_EOP_EXTRACT_DOY; is_doy = true; }
        if (matched) {
            arg = fn.children[0].get();
        }
    } else if ((lname == "date_part" || lname == "extract") && fn.children.size() == 2u &&
               fn.children[0] && fn.children[1] &&
               fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
        if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
            const std::string lu = StringUtil::Lower(StringValue::Get(uv));
            if (lu == "year" || lu == "years") { matched = true; op = TENZZA_EOP_EXTRACT_YEAR; is_year = true; }
            else if (lu == "quarter" || lu == "quarters") { matched = true; op = TENZZA_EOP_EXTRACT_QUARTER; }
            else if (lu == "month" || lu == "months") { matched = true; op = TENZZA_EOP_EXTRACT_MONTH; }
            else if (lu == "day" || lu == "days" || lu == "dayofmonth") { matched = true; op = TENZZA_EOP_EXTRACT_DAY; }
            else if (lu == "hour" || lu == "hours") { matched = true; op = TENZZA_EOP_EXTRACT_HOUR; }
            else if (lu == "minute" || lu == "minutes") { matched = true; op = TENZZA_EOP_EXTRACT_MINUTE; }
            else if (lu == "second" || lu == "seconds") { matched = true; op = TENZZA_EOP_EXTRACT_SECOND; }
            else if (lu == "dow" || lu == "dayofweek") { matched = true; op = TENZZA_EOP_EXTRACT_DOW; }
            else if (lu == "week" || lu == "weeks") { matched = true; op = TENZZA_EOP_EXTRACT_WEEK; }
            else if (lu == "doy" || lu == "dayofyear") { matched = true; op = TENZZA_EOP_EXTRACT_DOY; is_doy = true; }
            if (matched) {
                arg = fn.children[1].get();
            }
        }
    }

    if (!matched || arg == nullptr || arg->IsVolatile() || arg->HasSubquery() ||
        ExprContainsErrorFunction(*arg)) {
        return false;
    }
    const LogicalTypeId cid = arg->return_type.id();
    if (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP &&
        cid != LogicalTypeId::TIMESTAMP_TZ) {
        return false;
    }

    TenzzaDType orig_dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(fn.return_type, orig_dt)) {
        return false;
    }
    const TenzzaDType narrow_dt =
        is_year ? TENZZA_DTYPE_I32 : (is_doy ? TENZZA_DTYPE_U16 : TENZZA_DTYPE_U8);
    if (DTypeElementBytes(orig_dt) <= DTypeElementBytes(narrow_dt)) {
        return false;
    }

    spec_out.active = true;
    spec_out.extract_op = op;
    spec_out.arg_expr = arg;
    spec_out.narrow_type =
        is_year ? LogicalType::INTEGER : (is_doy ? LogicalType::USMALLINT : LogicalType::UTINYINT);
    spec_out.narrow_dtype = narrow_dt;
    spec_out.est_max_ndv = is_year ? 256ULL : (is_doy ? 366ULL : 64ULL);
    return true;
}

// Evaluates a bounded temporal EXTRACT / STRFTIME key directly into a 1-byte, 2-byte, or 4-byte
// key column in a 2- or 3-instruction E3 VM kernel, slashing key memory traffic prior to grouped
// aggregation; compact group outputs are widened back after agg.
bool TryEvalNarrowedExtractKeyOnGpu(ExecRuntimeState &state, const DeviceTable &tbl,
                                    const SmallDomainExtractSpec &spec, ExprLoweringSite site,
                                    DeviceColumn &out_col) {
    if (!spec.active || spec.arg_expr == nullptr) {
        return false;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, tbl, *spec.arg_expr, site);
    if (src.dtype != TENZZA_DTYPE_I32 && src.dtype != TENZZA_DTYPE_I64) {
        return false;
    }

    if (spec.is_strftime || spec.narrow_dtype == TENZZA_DTYPE_I32) {
        if (spec.is_strftime && src.logical_type.id() == LogicalTypeId::DATE &&
            spec.extract_op == TENZZA_EOP_DATE_TRUNC_DAY) {
            out_col = std::move(src);
            return true;
        }
        TenzzaExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 2u;
        prog.output_reg = 1u;
        prog.output_dtype = static_cast<uint8_t>(spec.narrow_dtype);
        prog.num_inputs = 1u;
        prog.max_live_regs = 2u;

        prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
        prog.instructions[0].dst_reg = 0u;
        prog.instructions[0].src0_reg = 0u;
        prog.instructions[0].result_type = static_cast<uint8_t>(src.dtype);

        prog.instructions[1].opcode = static_cast<uint8_t>(spec.extract_op);
        prog.instructions[1].dst_reg = 1u;
        prog.instructions[1].src0_reg = 0u;
        prog.instructions[1].result_type = static_cast<uint8_t>(spec.narrow_dtype);
        prog.instructions[1].aux_u8 = static_cast<uint8_t>(src.dtype);

        std::vector<const DeviceColumn *> ins(1u, &src);
        out_col = RunCompiledProgramOnGpu(state, prog, ins, spec.narrow_type);
        return true;
    }

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = static_cast<uint8_t>(spec.narrow_dtype);
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;

    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(src.dtype);

    prog.instructions[1].opcode = static_cast<uint8_t>(spec.extract_op);
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TENZZA_DTYPE_I32;
    prog.instructions[1].aux_u8 = static_cast<uint8_t>(src.dtype);

    prog.instructions[2].opcode = TENZZA_EOP_CAST;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = static_cast<uint8_t>(spec.narrow_dtype);

    std::vector<const DeviceColumn *> ins(1u, &src);
    out_col = RunCompiledProgramOnGpu(state, prog, ins, spec.narrow_type);
    return true;
}

DeviceColumn RestoreStrftimeKeyColumnOnGpu(ExecRuntimeState &state,
                                              const DeviceColumn &temporal_col,
                                              const std::string &fmt_str,
                                              const LogicalType &target_type) {
    if (temporal_col.row_count == 0ULL) {
        return AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                    state.device_id);
    }
    DeviceColumn flat_holder;
    const DeviceColumn *eff = &temporal_col;
    if (temporal_col.IsStoreRef()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(temporal_col, state.device_id);
        eff = &flat_holder;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    uint64_t byte_cap = std::max<uint64_t>(64ULL, eff->row_count * 24ULL);
    for (int attempt = 0; attempt < 3; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, eff->row_count,
                                                   byte_cap, true, state.device_id);
        const TenzzaColumnView sv = eff->MakeView();
        TenzzaColumnView dv = dst.MakeMutableView();
        const int32_t rc = sapi.expr_eval_strftime(
            &sv, fmt_str.data(), static_cast<uint32_t>(fmt_str.size()), &dv, state.device_id);
        if (rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL && attempt < 2) {
            byte_cap = std::max<uint64_t>(dv.byte_count, byte_cap * 2ULL);
            continue;
        }
        if (rc != TENZZA_EXPR_OK) {
            throw InternalException("RestoreStrftimeKeyColumnOnGpu failed: rc=" +
                                    std::to_string(rc));
        }
        dst.row_count = dv.row_count;
        dst.byte_count = dv.byte_count;
        dst.has_nulls = (dv.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime");
        state.RecordKernelLaunch(1ULL);
        return dst;
    }
    throw InternalException("RestoreStrftimeKeyColumnOnGpu exhausted resize attempts");
}

// Peels a single PROJECTION below AGGREGATE when at least one projection slot computes a
// small-domain EXTRACT used exclusively as bare group key(s): writes UTINYINT/USMALLINT directly
// into that projection slot (avoiding wide 8-byte/row materialization) while keeping the narrowed
// column inside `input_out` so any downstream bitmask compaction stays 100% coherent.
bool TryPrepareNarrowedExtractProjAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                           DeviceTable &input_out,
                                           std::vector<int32_t> &narrowed_input_slot_for_key_out,
                                           std::vector<std::string> &narrowed_strftime_fmt_out,
                                           bool &empty_result_out) {
    empty_result_out = false;
    narrowed_input_slot_for_key_out.clear();
    narrowed_strftime_fmt_out.clear();

    if (!state.forced_variant.empty() || agg_node.groups.empty() ||
        agg_node.children.size() != 1u || !agg_node.children[0] ||
        agg_node.children[0]->kind != ExecNodeKind::PROJECTION) {
        return false;
    }
    const ExecNode &proj = *agg_node.children[0];
    if (proj.children.size() != 1u || !proj.children[0] ||
        proj.expressions.size() != proj.output_bindings.size() || proj.expressions.empty()) {
        return false;
    }

    std::unordered_map<uint64_t, size_t> proj_bmap;
    proj_bmap.reserve(proj.output_bindings.size());
    for (size_t i = 0u; i < proj.output_bindings.size(); ++i) {
        proj_bmap[PackBindingKey(proj.output_bindings[i])] = i;
    }

    const size_t nslots = proj.expressions.size();
    std::vector<SmallDomainExtractSpec> slot_specs(nslots);
    bool any_slot_candidate = false;
    for (size_t s = 0u; s < nslots; ++s) {
        if (!proj.expressions[s]) {
            return false;
        }
        if (TryMatchSmallDomainExtractExpr(*proj.expressions[s], slot_specs[s])) {
            any_slot_candidate = true;
        }
    }
    if (!any_slot_candidate) {
        return false;
    }

    auto mark_blocked = [&](const Expression &expr, std::vector<uint8_t> &blocked) -> bool {
        std::unordered_set<uint64_t> binds;
        std::unordered_set<idx_t> refs;
        bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
            return false;
        }
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = proj_bmap.find(*it);
            if (sit != proj_bmap.end() && sit->second < blocked.size()) {
                blocked[sit->second] = 1u;
            }
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it < blocked.size()) {
                blocked[*it] = 1u;
            }
        }
        return true;
    };

    std::vector<uint8_t> blocked_slot(nslots, 0u);
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; c < agg.children.size(); ++c) {
            if (agg.children[c] && !mark_blocked(*agg.children[c], blocked_slot)) {
                return false;
            }
        }
        if (agg.filter && !mark_blocked(*agg.filter, blocked_slot)) {
            return false;
        }
    }

    const size_t num_keys = agg_node.groups.size();
    std::vector<int32_t> key_slot(num_keys, -1);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k]) {
            return false;
        }
        const Expression &ke = *agg_node.groups[k];
        size_t ps = 0u;
        bool is_bare = false;
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                std::unordered_map<uint64_t, size_t>::const_iterator it =
                    proj_bmap.find(PackBindingKey(cr.binding));
                if (it != proj_bmap.end() && it->second < nslots) {
                    ps = it->second;
                    is_bare = true;
                }
            }
        } else if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ke.Cast<BoundReferenceExpression>();
            if (br.index < nslots) {
                ps = static_cast<size_t>(br.index);
                is_bare = true;
            }
        }
        if (is_bare && proj.expressions[ps] && slot_specs[ps].active &&
            proj.expressions[ps]->return_type == ke.return_type) {
            key_slot[k] = static_cast<int32_t>(ps);
        } else if (!mark_blocked(ke, blocked_slot)) {
            return false;
        }
    }

    std::vector<uint8_t> narrow_slot(nslots, 0u);
    bool any_narrow = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_slot[k] >= 0) {
            const size_t ps = static_cast<size_t>(key_slot[k]);
            if (blocked_slot[ps] != 0u) {
                key_slot[k] = -1;
            } else {
                narrow_slot[ps] = 1u;
                any_narrow = true;
            }
        }
    }
    if (!any_narrow) {
        return false;
    }

    DeviceTable proj_base = ExecuteExecNode(state, *proj.children[0]);
    EnsureHostTableUploadedToGpu(state, proj_base);
    if (proj_base.row_count == 0ULL) {
        empty_result_out = true;
        return true;
    }
    bool any_strftime_slot = false;
    for (size_t s = 0u; s < nslots; ++s) {
        if (narrow_slot[s] != 0u && slot_specs[s].is_strftime) {
            any_strftime_slot = true;
            break;
        }
    }
    const uint64_t min_narrow_rows = any_strftime_slot ? 4096ULL : 262144ULL;
    if (proj_base.row_count < min_narrow_rows) {
        input_out = ExecuteProjectionNodeWithInput(state, proj, std::move(proj_base));
        EnsureHostTableUploadedToGpu(state, input_out);
        narrowed_input_slot_for_key_out.assign(num_keys, -1);
        narrowed_strftime_fmt_out.assign(num_keys, std::string());
        return true;
    }

    // Mirror ExecuteProjectionNodeWithInput's selective mask compaction & overflow retry policy.
    if (proj_base.has_filter_bitmask) {
        bool need_compact = false;
        bool has_computed_varchar = false;
        for (size_t s = 0u; !need_compact && s < nslots; ++s) {
            const Expression &e = *proj.expressions[s];
            if (ExprContainsErrorFunction(e)) {
                need_compact = true;
            } else if (IsComputedVarcharExpr(e, proj_base)) {
                has_computed_varchar = true;
            }
        }
        if (!need_compact && has_computed_varchar) {
            uint64_t surv = 0ULL;
            bool have_surv = false;
            if (proj_base.has_filter_surviving_count &&
                proj_base.filter_surviving_count <= proj_base.row_count) {
                surv = proj_base.filter_surviving_count;
                have_surv = true;
            } else if (TryCountBitmaskSetBitsOnGpu(state, proj_base.filter_bitmask,
                                                   proj_base.row_count, surv)) {
                proj_base.has_filter_surviving_count = true;
                proj_base.filter_surviving_count = surv;
                have_surv = true;
            }
            if (have_surv && surv * 4ULL < proj_base.row_count) {
                need_compact = true;
            }
        }
        if (need_compact) {
            EnsureCompactedOnGpu(proj_base, state.device_id);
            if (proj_base.row_count == 0ULL) {
                empty_result_out = true;
                return true;
            }
        }
    }

    auto eval_narrow_proj = [&](std::vector<uint8_t> &actually_narrowed_out) -> DeviceTable {
        actually_narrowed_out.assign(nslots, 0u);
        DeviceTable out;
        out.row_count = proj_base.row_count;
        out.device_id = state.device_id;
        out.bindings = proj.output_bindings;
        ShareFilterBitmaskMeta(proj_base, out);
        out.columns.reserve(nslots);
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
        cse_cache.reserve(nslots);

        for (size_t s = 0u; s < nslots; ++s) {
            const Expression &e = *proj.expressions[s];
            if (narrow_slot[s] != 0u) {
                CheckNonBinaryCollationOrThrow(e);
                DeviceColumn ncol;
                if (TryEvalNarrowedExtractKeyOnGpu(state, proj_base, slot_specs[s],
                                                   ExprLoweringSite::PROJECTION, ncol)) {
                    out.columns.push_back(std::move(ncol));
                    actually_narrowed_out[s] = 1u;
                    continue;
                }
            }
            const ExpressionClass ecls = e.GetExpressionClass();
            if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                idx_t col_idx = 0;
                if (proj_base.FindColumnByBinding(cr.binding, col_idx) &&
                    col_idx < proj_base.columns.size() &&
                    proj_base.columns[col_idx].logical_type == cr.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    DeviceColumn shared = ShareColumn(proj_base.columns[col_idx]);
                    shared.logical_type = cr.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            } else if (ecls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                if (br.index < proj_base.columns.size() &&
                    proj_base.columns[br.index].logical_type == br.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    DeviceColumn shared = ShareColumn(proj_base.columns[br.index]);
                    shared.logical_type = br.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            if (cse_ok) {
                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                   CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
                if (cit != cse_cache.end()) {
                    out.columns.push_back(ShareColumn(out.columns[cit->second]));
                    continue;
                }
            }
            const size_t out_idx = out.columns.size();
            out.columns.push_back(
                EvaluateExprOnGpu(state, proj_base, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
        }
        return out;
    };

    std::vector<uint8_t> actually_narrowed(nslots, 0u);
    if (proj_base.has_filter_bitmask) {
        try {
            input_out = eval_narrow_proj(actually_narrowed);
        } catch (const OutOfRangeException &) {
            EnsureCompactedOnGpu(proj_base, state.device_id);
            if (proj_base.row_count == 0ULL) {
                empty_result_out = true;
                return true;
            }
            input_out = eval_narrow_proj(actually_narrowed);
        } catch (const ConversionException &) {
            EnsureCompactedOnGpu(proj_base, state.device_id);
            if (proj_base.row_count == 0ULL) {
                empty_result_out = true;
                return true;
            }
            input_out = eval_narrow_proj(actually_narrowed);
        }
    } else {
        input_out = eval_narrow_proj(actually_narrowed);
    }

    narrowed_input_slot_for_key_out.assign(num_keys, -1);
    narrowed_strftime_fmt_out.assign(num_keys, std::string());
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_slot[k] >= 0 && actually_narrowed[static_cast<size_t>(key_slot[k])] != 0u) {
            const size_t ps = static_cast<size_t>(key_slot[k]);
            narrowed_input_slot_for_key_out[k] = key_slot[k];
            if (slot_specs[ps].is_strftime) {
                narrowed_strftime_fmt_out[k] = slot_specs[ps].strftime_fmt;
            }
        }
    }
    return true;
}

// Resolves verified integer/date/bool [min_val, max_val] bounds for a COUNT(DISTINCT col) input
// using type bounds, .tzdb RG zone maps, or DuckDB column NumericStats (zero hardcoding).
bool TryExtractVerifiedColMinMaxForBitmask(ExecRuntimeState &state, const ExecNode &agg_node,
                                           const Expression &val_expr,
                                           const DeviceColumn &val_col, int64_t &min_out,
                                           int64_t &max_out, bool &is_signed_out) {
    min_out = 0LL;
    max_out = 0LL;
    is_signed_out = true;

    bool have_type_fallback = false;
    int64_t fb_min = 0LL;
    int64_t fb_max = 0LL;
    switch (val_col.dtype) {
    case TENZZA_DTYPE_BOOL:
        min_out = 0LL;
        max_out = 1LL;
        is_signed_out = false;
        return true;
    case TENZZA_DTYPE_I8:
        is_signed_out = true;
        have_type_fallback = true;
        fb_min = -128LL;
        fb_max = 127LL;
        break;
    case TENZZA_DTYPE_U8:
        is_signed_out = false;
        have_type_fallback = true;
        fb_min = 0LL;
        fb_max = 255LL;
        break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        is_signed_out = true;
        break;
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
        is_signed_out = false;
        break;
    default:
        return false;
    }

    // Walk down up to 4 simple PROJECTION/FILTER nodes to SEQ_SCAN to inspect RG/column stats.
    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = (!agg_node.children.empty() && agg_node.children[0])
                              ? agg_node.children[0].get()
                              : nullptr;
    for (int hop = 0; hop < 6 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN) {
            break;
        }
        if (cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u &&
            cur->children[0]) {
            proj_chain.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
                   cur->children[0]) {
            cur = cur->children[0].get();
        } else {
            cur = nullptr;
            break;
        }
    }

    const Expression *col_expr = &val_expr;
    for (size_t p = 0u; p < proj_chain.size() && col_expr != nullptr; ++p) {
        if (col_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            col_expr = nullptr;
            break;
        }
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const ExecNode *pn = proj_chain[p];
        const Expression *next_e = nullptr;
        for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
            if (pn->output_bindings[i] == cr.binding) {
                next_e = pn->expressions[i].get();
                break;
            }
        }
        col_expr = next_e;
    }

    if (cur != nullptr && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data &&
        col_expr != nullptr &&
        col_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const bool pushdown_proj = cur->table_function.projection_pushdown;
        const bool use_proj = (pushdown_proj && !cur->projection_ids.empty());
        uint32_t cidx = std::numeric_limits<uint32_t>::max();
        for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
            if (cur->output_bindings[i] == cr.binding) {
                const idx_t rel = use_proj ? cur->projection_ids[i] : i;
                if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                    cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                }
                break;
            }
        }

        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(cur->bind_data.get());
        DuckTableEntry *duck_tbl = nullptr;
        if (cur->table_function.name == "seq_scan") {
            TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
            if (bind.table.IsDuckTable()) {
                duck_tbl = &bind.table.Cast<DuckTableEntry>();
                if (!tz) {
                    tz = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client,
                                                                   *duck_tbl);
                }
            }
        }

        if (tz && cidx < tz->num_cols() && tz->rg_count() > 0u) {
            bool all_ok = true;
            bool any_non_null_rg = false;
            int64_t gmin_s = std::numeric_limits<int64_t>::max();
            int64_t gmax_s = std::numeric_limits<int64_t>::min();
            uint64_t gmin_u = std::numeric_limits<uint64_t>::max();
            uint64_t gmax_u = 0ULL;
            const uint32_t nrgs = tz->rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
                if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                    cd.zone_map.null_count >= cd.row_count) {
                    continue;
                }
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (zm.has_min_max == 0u || zm.is_floating != 0u ||
                    (zm.is_unsigned != 0u) != (!is_signed_out)) {
                    all_ok = false;
                    break;
                }
                any_non_null_rg = true;
                if (is_signed_out) {
                    if (zm.min_i64 < gmin_s) gmin_s = zm.min_i64;
                    if (zm.max_i64 > gmax_s) gmax_s = zm.max_i64;
                } else {
                    const uint64_t lo = static_cast<uint64_t>(zm.min_i64);
                    const uint64_t hi = static_cast<uint64_t>(zm.max_i64);
                    if (lo < gmin_u) gmin_u = lo;
                    if (hi > gmax_u) gmax_u = hi;
                }
            }
            if (all_ok) {
                if (!any_non_null_rg) {
                    min_out = 0LL;
                    max_out = 0LL;
                    return true;
                }
                if (is_signed_out && gmin_s <= gmax_s) {
                    min_out = gmin_s;
                    max_out = gmax_s;
                    return true;
                }
                if (!is_signed_out && gmin_u <= gmax_u) {
                    min_out = static_cast<int64_t>(gmin_u);
                    max_out = static_cast<int64_t>(gmax_u);
                    return true;
                }
            }
        } else if (duck_tbl != nullptr && cidx != std::numeric_limits<uint32_t>::max()) {
            unique_ptr<BaseStatistics> stats =
                duck_tbl->GetStatistics(state.exec_ctx.client, NumericCast<column_t>(cidx));
            if (stats) {
                if (!stats->CanHaveNoNull()) {
                    min_out = 0LL;
                    max_out = 0LL;
                    return true;
                }
                int64_t mn = 0LL;
                int64_t mx = 0LL;
                if (RowGroupPruner::ExtractFixedStatsMinMax(*stats, val_col.logical_type, mn, mx)) {
                    min_out = mn;
                    max_out = mx;
                    return true;
                }
            }
        }
    }

    if (have_type_fallback) {
        min_out = fb_min;
        max_out = fb_max;
        return true;
    }
    return false;
}

bool TryLiftLowCardDictForBitmaskDistinct(ExecRuntimeState &state, const DeviceColumn &val_col,
                                          DeviceColumn &u32_out, int64_t &min_out,
                                          int64_t &max_out, bool &is_signed_out) {
    if (val_col.dtype != TENZZA_DTYPE_VARCHAR || val_col.row_count == 0ULL ||
        !StringType::GetCollation(val_col.logical_type).empty()) {
        return false;
    }
    DeviceColumn td;
    if (val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (!val_col.dict_is_canonical || !val_col.dict_valid_bits.Empty() ||
            val_col.dict_cardinality > 256u) {
            return false;
        }
        td = ShareColumn(val_col);
    } else if (val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
        if (!sapi.HasTransientDictApi()) return false;
        TenzzaTransientDictOpDesc id_op;
        std::memset(&id_op, 0, sizeof(id_op));
        id_op.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_IDENTITY);
        id_op.param0 = 256LL;
        const TenzzaColumnView src_view = val_col.MakeViewAllowIndexed();
        TenzzaColumnView dv;
        std::memset(&dv, 0, sizeof(dv));
        uint8_t owns = 0u;
        if (sapi.expr_eval_transient_dict_string(&src_view, &id_op, 1u, 0u, &dv, &owns,
                                                 state.device_id) != TENZZA_EXPR_OK) {
            return false;
        }
        const uint64_t c64 = static_cast<uint64_t>(dv.dict_cardinality);
        td.logical_type = val_col.logical_type;
        td.dtype = TENZZA_DTYPE_VARCHAR;
        td.row_count = (dv.row_count > 0ULL) ? dv.row_count : val_col.row_count;
        td.byte_count = dv.byte_count;
        td.has_nulls = (dv.has_nulls != 0u);
        td.device_id = state.device_id;
        td.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        td.dict_cardinality = dv.dict_cardinality;
        td.dict_is_canonical = (dv.dict_is_canonical != 0u);
        td.dict_is_sorted_lex = (dv.dict_is_sorted_lex != 0u);
        if (dv.d_data) td.data = DeviceBuffer::Adopt(dv.d_data, std::max<uint64_t>(16ULL, dv.byte_count), state.device_id);
        if (dv.d_offs) td.offsets = DeviceBuffer::Adopt(dv.d_offs, (c64 + 1ULL) * sizeof(uint32_t), state.device_id);
        if (dv.d_lens && c64 > 0ULL) td.lengths = DeviceBuffer::Adopt(dv.d_lens, c64 * sizeof(uint32_t), state.device_id);
        if (dv.d_dict_valid_bits && c64 > 0ULL) {
            td.dict_valid_bits = DeviceBuffer::Adopt(const_cast<uint64_t *>(dv.d_dict_valid_bits),
                                                     BitmaskWordCount(c64) * sizeof(uint64_t), state.device_id);
        }
        if (dv.d_dict_codes) {
            if (owns) td.dict_codes = DeviceBuffer::Adopt(const_cast<uint32_t *>(dv.d_dict_codes), td.row_count * sizeof(uint32_t), state.device_id);
            else td.borrowed_dict_codes = dv.d_dict_codes;
        }
        if (dv.d_valid_bits) {
            if (dv.d_valid_bits == src_view.d_valid_bits && !val_col.valid_bits.Empty()) td.valid_bits = val_col.valid_bits.Share();
            else if (owns && dv.d_valid_bits != src_view.d_valid_bits) td.valid_bits = DeviceBuffer::Adopt(dv.d_valid_bits, BitmaskWordCount(td.row_count) * sizeof(uint64_t), state.device_id);
            else td.borrowed_valid_bits = dv.d_valid_bits;
        }
        if (!td.dict_is_canonical || !td.dict_valid_bits.Empty() || td.dict_cardinality > 256u) return false;
    } else {
        return false;
    }
    if (td.dict_cardinality == 0u) {
        u32_out = MakeAllNullColumnOnGpu(LogicalType::UINTEGER, val_col.row_count, state.device_id);
        min_out = 0LL; max_out = 0LL; is_signed_out = false;
        return true;
    }
    DeviceColumn dummy_vals;
    uint32_t card = 0u;
    bool has_restore = false;
    if (!LiftCanonicalTransientDictToU32Key(state, std::move(td), u32_out, dummy_vals, card,
                                            has_restore) || card == 0u || card > 256u) {
        return false;
    }
    min_out = 0LL;
    max_out = static_cast<int64_t>(card - 1u);
    is_signed_out = false;
    return true;
}

bool BuildBitmaskDistinctHints(ExecRuntimeState &state, const ExecNode &agg_node,
                               const DeviceTable &work_table,
                               const std::vector<TenzzaAggSpec> &agg_specs,
                               std::vector<TenzzaBitmaskDistinctHint> &hints_out,
                               DeviceTable &bm_work_out,
                               std::vector<TenzzaAggSpec> &bm_agg_specs_out,
                               bool &use_bm_work_out) {
    hints_out.clear();
    bm_agg_specs_out.clear();
    use_bm_work_out = false;
    bool saw_distinct = false;
    std::vector<TenzzaAggSpec> eff_specs = agg_specs;
    std::vector<DeviceColumn> lifted_cols;
    std::unordered_map<uint32_t, std::pair<uint32_t, int64_t>> lifted_map;
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        if (agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        saw_distinct = true;
        if (agg_specs[a].has_filter_mask != 0u ||
            agg_specs[a].val_transform != static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY) ||
            agg_specs[a].value_col_idx >= work_table.columns.size() ||
            a >= agg_node.expressions.size() || !agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            hints_out.clear();
            return false;
        }
        const BoundAggregateExpression &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.children.size() != 1u || !ba.children[0]) { hints_out.clear(); return false; }
        const uint32_t orig_c = agg_specs[a].value_col_idx;
        const DeviceColumn &val_col = work_table.columns[orig_c];
        int64_t min_v = 0LL, max_v = 0LL;
        bool is_signed = true;
        if (val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            std::unordered_map<uint32_t, std::pair<uint32_t, int64_t>>::const_iterator it =
                lifted_map.find(orig_c);
            if (it != lifted_map.end()) {
                eff_specs[a].value_col_idx = it->second.first;
                max_v = it->second.second;
                is_signed = false;
            } else {
                DeviceColumn u32_col;
                if (!TryLiftLowCardDictForBitmaskDistinct(state, val_col, u32_col, min_v, max_v, is_signed)) {
                    hints_out.clear();
                    return false;
                }
                const uint32_t new_c = static_cast<uint32_t>(work_table.columns.size() + lifted_cols.size());
                lifted_cols.push_back(std::move(u32_col));
                lifted_map[orig_c] = std::make_pair(new_c, max_v);
                eff_specs[a].value_col_idx = new_c;
            }
        } else if (!TryExtractVerifiedColMinMaxForBitmask(state, agg_node, *ba.children[0], val_col,
                                                          min_v, max_v, is_signed)) {
            hints_out.clear();
            return false;
        }
        uint16_t max_span = 0u;
        if (!EvaluateBitmaskDistinctEligibility(min_v, max_v, is_signed, max_span)) {
            hints_out.clear();
            return false;
        }
        TenzzaBitmaskDistinctHint h;
        std::memset(&h, 0, sizeof(h));
        h.min_val = min_v; h.max_val = max_v; h.agg_index = static_cast<uint32_t>(a);
        h.max_span = max_span; h.is_signed = is_signed ? 1u : 0u; h.stats_verified = 1u;
        hints_out.push_back(h);
    }
    if (!saw_distinct || hints_out.empty()) return false;
    if (!lifted_cols.empty()) {
        bm_work_out = ShareTable(work_table);
        for (size_t i = 0u; i < lifted_cols.size(); ++i) bm_work_out.columns.push_back(std::move(lifted_cols[i]));
        bm_agg_specs_out = std::move(eff_specs);
        use_bm_work_out = true;
    }
    return true;
}

bool IsPipelineBreakerAggChild(const ExecNode *cur) {
    for (int hops = 0; cur != nullptr && hops < 32 &&
                       (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER);
         ++hops) {
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    return cur != nullptr && cur->kind != ExecNodeKind::SEQ_SCAN &&
           cur->kind != ExecNodeKind::DIRECT_STORAGE_SCAN &&
           cur->kind != ExecNodeKind::CHUNK_GET && cur->kind != ExecNodeKind::DUMMY_SCAN &&
           cur->kind != ExecNodeKind::EXPRESSION_GET && cur->kind != ExecNodeKind::EMPTY_RESULT;
}

} // namespace

namespace ops_detail {

// Defined in ops_common.cpp (M5 Routing Hooks B & E).
bool TryRunL2RadixBitmaskAggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table,
                                      const std::vector<TenzzaAggKeySpec> &key_specs,
                                      const std::vector<TenzzaAggSpec> &agg_specs,
                                      const std::vector<LogicalType> &out_agg_types,
                                      const std::vector<TenzzaDType> &out_agg_dtypes,
                                      const std::vector<uint64_t> &out_agg_varchar_caps,
                                      const std::vector<TenzzaBitmaskDistinctHint> &hints,
                                      const GroupedAggExecOptions &opts,
                                      DeviceBuffer &d_rep_row_ids_out,
                                      std::vector<DeviceColumn> &out_key_cols,
                                      std::vector<DeviceColumn> &out_agg_cols,
                                      TenzzaAggResultDesc &final_res);

bool TryPackShortStringKey128OnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const uint64_t *d_filter_bits_or_null,
                                   DeviceColumn &out_hi_col, DeviceColumn &out_lo_col);

DeviceTable ExecuteAggregateNodeImpl(ExecRuntimeState &state, const ExecNode &node,
                                        const GroupedAggExecOptions *override_opts,
                                        CapturedAggWorkTable *captured_work_out,
                                        DeviceTable *precomputed_input_or_null) {
    CheckQueryCancelled(state.exec_ctx.client);
    const bool has_limit_opt = (override_opts != nullptr && override_opts->has_limit);
    const bool prefer_star_join_agg =
        (node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG) ||
        node.opt_prefer_zeromat_star;
    bool tried_star_join_agg = false;
    if (prefer_star_join_agg && precomputed_input_or_null == nullptr &&
        !node.has_extended_aggs && !node.has_grouping_sets && !has_limit_opt) {
        tried_star_join_agg = true;
        DeviceTable star_agg_out;
        if (TryExecuteStarJoinAggFusion(state, node, star_agg_out)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return star_agg_out;
        }
    }
    if (state.use_morsel_pipeline && precomputed_input_or_null == nullptr &&
        !node.has_extended_aggs && !node.has_grouping_sets) {
        DeviceTable morsel_agg_out;
        if (TryExecuteMorselAggregatePipeline(state, node, morsel_agg_out, override_opts)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return morsel_agg_out;
        }
    }
    if (state.forced_variant.empty() && !state.disable_specializations) {
        ExecNode case_enum_agg;
        std::vector<CaseEnumKeyDict> case_enum_dicts;
        if ((override_opts == nullptr || (override_opts->sec_tiebreak_flags & 0x01u) == 0u) &&
            TryBuildCaseEnumRewrittenAggNode(node, precomputed_input_or_null != nullptr,
                                             case_enum_agg, case_enum_dicts,
                                             &state.exec_ctx.client)) {
            DeviceTable res = ExecuteAggregateNodeImpl(
                state, case_enum_agg, override_opts, nullptr, precomputed_input_or_null);
            EnsureHostTableUploadedToGpu(state, res);
            for (size_t k = 0u; k < case_enum_dicts.size() && k < res.columns.size(); ++k) {
                if (case_enum_dicts[k].active) {
                    res.columns[k] = RemapCaseEnumKeyColumnToVarchar(
                        state, res.columns[k], case_enum_dicts[k].dict_vals,
                        case_enum_dicts[k].orig_type);
                }
            }
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return res;
        }
    }
    if (NodeHasM4GeneralAggregates(node)) {
        if (captured_work_out != nullptr) {
            captured_work_out->valid = false;
        }
        return ExecuteM4GeneralAggregateNode(state, node, precomputed_input_or_null);
    }
    if (node.has_extended_aggs || node.has_grouping_sets) {
        if (precomputed_input_or_null == nullptr && IsPureCheckedWideSumAvgExtAggNode(node)) {
            DeviceTable e5_checked_out;
            if (TryExecuteFusedExprAggregate(state, node, override_opts, captured_work_out,
                                             e5_checked_out)) {
                return e5_checked_out;
            }
        }
        DeviceTable ext_out;
        if (!TryExecuteExtendedOrGroupingSetsAggregate(state, node, ext_out, precomputed_input_or_null))
            throw NotImplementedException("Unsupported grouped aggregate contract");
        if (captured_work_out) captured_work_out->valid = false;
        return ext_out;
    }
    if (precomputed_input_or_null == nullptr && !has_limit_opt) {
        DeviceTable meta_out;
        if (TryTzdbMetadataCountStar(state, node, meta_out)) {
            return meta_out;
        }
        if (!tried_star_join_agg) {
            DeviceTable star_agg_out;
            if (TryExecuteStarJoinAggFusion(state, node, star_agg_out)) {
                if (captured_work_out != nullptr) {
                    captured_work_out->valid = false;
                }
                return star_agg_out;
            }
        }
    }

    if (precomputed_input_or_null == nullptr && !node.is_two_stage_gpu_agg && node.groups.size() >= 2u &&
        (override_opts == nullptr || (override_opts->sec_tiebreak_flags & 0x01u) == 0u)) {
        DeviceTable stripped_out;
        if (TryExecuteAggregateWithStrippedGroupKeys(state, node, override_opts, captured_work_out,
                                                     stripped_out)) {
            return stripped_out;
        }
    }

    {
        DeviceTable comp_out;
        if (!captured_work_out &&
            TryExecuteCompositeCountDistinctAgg(state, node, precomputed_input_or_null,
                                                override_opts, comp_out)) {
            return comp_out;
        }
    }

    if (!precomputed_input_or_null) {
        DeviceTable fast;
        if (TryExecuteFusedExprAggregate(state, node, override_opts, captured_work_out, fast))
            return fast;
        if (!has_limit_opt && !captured_work_out && state.forced_variant.empty() &&
            TryExecuteExtendedOrGroupingSetsAggregate(state, node, fast)) return fast;
    }

#ifdef TENZZA_PACKED_VARCHAR_130
    if (precomputed_input_or_null == nullptr && !has_limit_opt) {
        DeviceTable meta_out;
        if (TryStoreFilteredCountStar(state, node, meta_out)) {
            return meta_out;
        }
    }
#endif

    DeviceTable input;
    std::vector<DeviceColumn> pre_eval_keys;
    std::vector<uint8_t> has_pre_eval_key;
    std::vector<int32_t> narrowed_input_slot_for_key;
    std::vector<std::string> narrowed_strftime_fmt_for_key;
    std::vector<int32_t> dict_lifted_input_slot_for_key;
    std::vector<LiftedDictKeyRestore> dict_lifted_restore_for_key;
    LocalDictPreAggPlan ld_plan;
    const bool block_a3_for_a8 =
        (state.forced_variant != "agg.a3_compressed_preagg" && override_opts != nullptr &&
         override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
#ifdef TENZZA_PACKED_VARCHAR_130
    if (precomputed_input_or_null == nullptr && !block_a3_for_a8 && node.groups.size() == 1u &&
        (override_opts == nullptr || (override_opts->sec_tiebreak_flags & 0x01u) == 0u)) {
        DeviceTable s1_slice_out;
        if (TryExecuteZeroCopyLocalDictSliceGroupAgg(state, node, override_opts, s1_slice_out)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return s1_slice_out;
        }
    }
#endif
    if (precomputed_input_or_null != nullptr) {
        input = std::move(*precomputed_input_or_null);
        EnsureHostTableUploadedToGpu(state, input);
    } else if (!block_a3_for_a8 && AnalyzeLocalDictPreAggPlan(state, node, ld_plan)) {
        DeviceTable base_input = ExecuteExecNode(state, *ld_plan.base_child);
        EnsureHostTableUploadedToGpu(state, base_input);
        if (base_input.row_count == 0ULL) {
            if (!node.groups.empty()) {
                RecordEmptyGroupedAggVariant(state, override_opts);
            }
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
        DeviceTable preagg_out;
        if (TryExecuteLocalDictCompressedPreAgg(state, node, ld_plan, base_input, override_opts,
                                                preagg_out)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return preagg_out;
        }
        PreparedDictLiftedAgg ld_dict_prep;
        if (TryPrepareDictLiftedAggInputOnBase(state, node, override_opts, ld_plan.below_projs,
                                               base_input, input, ld_dict_prep)) {
            if (ld_dict_prep.empty_result) {
                if (!node.groups.empty()) {
                    RecordEmptyGroupedAggVariant(state, override_opts);
                }
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
            EnsureHostTableUploadedToGpu(state, input);
            dict_lifted_input_slot_for_key = std::move(ld_dict_prep.lifted_input_slot_for_key);
            dict_lifted_restore_for_key = std::move(ld_dict_prep.lifted_restore_for_key);
        } else {
            // Ineligible at runtime (e.g. FSST segments or cardinality ratio above cap):
            // route large non-shrinking/overflowing VARCHAR transforms through bounded chunked agg
            // on the already-computed `base_input` with zero duplicate scan work and zero evictions.
            const bool ld_chunk_elig =
                IsAggregateEligibleForChunkedVarchar(node, ld_plan.below_projs, false);
            bool ld_any_vref = false;
            for (size_t c = 0u; c < base_input.columns.size(); ++c) {
                if (base_input.columns[c].dtype == TENZZA_DTYPE_VARCHAR &&
                    base_input.columns[c].IsStoreRef()) {
                    ld_any_vref = true;
                    break;
                }
            }
            const uint64_t ld_eff_rows =
                (base_input.has_filter_bitmask && base_input.has_filter_surviving_count &&
                 base_input.filter_surviving_count <= base_input.row_count)
                    ? base_input.filter_surviving_count
                    : base_input.row_count;
            if (ld_chunk_elig && ld_any_vref && ld_eff_rows > 8388608ULL &&
                (!has_limit_opt || state.forced_variant.empty())) {
                DeviceTable chunked_out;
                if (TryExecuteChunkedVarcharAggWithLimitOpts(state, node, ld_plan.below_projs,
                                                             base_input, override_opts,
                                                             chunked_out)) {
                    if (captured_work_out != nullptr) captured_work_out->valid = false;
                    return chunked_out;
                }
            }
            try {
                DeviceTable stage = ld_chunk_elig ? ShareTable(base_input) : std::move(base_input);
                for (size_t p = ld_plan.below_projs.size(); p > 0u; --p) {
                    stage = ExecuteProjectionNodeWithInput(state, *ld_plan.below_projs[p - 1u],
                                                           std::move(stage));
                }
                EnsureHostTableUploadedToGpu(state, stage);
                input = std::move(stage);
            } catch (const FlatVarcharOverflowException &) {
                DeviceTable chunked_out;
                if (ld_chunk_elig &&
                    TryExecuteChunkedVarcharAggWithLimitOpts(state, node, ld_plan.below_projs,
                                                             base_input, override_opts,
                                                             chunked_out)) {
                    if (captured_work_out != nullptr) captured_work_out->valid = false;
                    return chunked_out;
                }
                throw;
            }
        }
    } else {
        bool prepared_special = false;
        bool empty_special = false;
        if (node.is_two_stage_gpu_agg && TryPrepareTwoStageGpuAggInput(state, node, input)) {
            prepared_special = true;
        }
#ifdef TENZZA_PACKED_VARCHAR_130
        if (!prepared_special &&
            TryPrepareFusedCondCaseAggInput(state, node, input, pre_eval_keys, has_pre_eval_key,
                                            empty_special)) {
            prepared_special = true;
        }
#endif
        if (!prepared_special &&
            TryPrepareNarrowedExtractProjAggInput(state, node, input, narrowed_input_slot_for_key,
                                                  narrowed_strftime_fmt_for_key, empty_special)) {
            prepared_special = true;
        }
        if (prepared_special) {
            if (empty_special) {
                if (!node.groups.empty()) {
                    RecordEmptyGroupedAggVariant(state, override_opts);
                }
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
            EnsureHostTableUploadedToGpu(state, input);
        } else {
            // Peel 0..4 PROJECTION layers when a decomposable AGGREGATE involves a computed
            // VARCHAR transform so huge (>3.75 GiB) flat VARCHAR pipelines run in bounded chunks
            // with zero store evictions and zero 32-bit offset overflow.
            std::vector<const ExecNode *> peeled_projs;
            const ExecNode *base_child = node.children[0].get();
            while (base_child != nullptr && base_child->kind == ExecNodeKind::PROJECTION &&
                   peeled_projs.size() < 4u && base_child->children.size() == 1u &&
                   base_child->children[0]) {
                peeled_projs.push_back(base_child);
                base_child = base_child->children[0].get();
            }
            PreparedDictLiftedAgg dict_prep;
            if (TryPrepareDictLiftedAggInput(state, node, override_opts, peeled_projs, base_child,
                                             input, dict_prep)) {
                if (dict_prep.empty_result) {
                    if (!node.groups.empty()) {
                        RecordEmptyGroupedAggVariant(state, override_opts);
                    }
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                EnsureHostTableUploadedToGpu(state, input);
                dict_lifted_input_slot_for_key = std::move(dict_prep.lifted_input_slot_for_key);
                dict_lifted_restore_for_key = std::move(dict_prep.lifted_restore_for_key);
            } else {
                const bool chunk_elig_any =
                    (base_child != nullptr) &&
                    IsAggregateEligibleForChunkedVarchar(node, peeled_projs, false);
                if (chunk_elig_any) {
                    DeviceTable base_tbl = dict_prep.has_base_table
                                               ? std::move(dict_prep.base_table)
                                               : ExecuteExecNode(state, *base_child);
                    EnsureHostTableUploadedToGpu(state, base_tbl);
                    bool any_vref = false;
                    for (size_t c = 0u; c < base_tbl.columns.size(); ++c) {
                        if (base_tbl.columns[c].dtype == TENZZA_DTYPE_VARCHAR &&
                            base_tbl.columns[c].IsStoreRef()) {
                            any_vref = true;
                            break;
                        }
                    }
                    const uint64_t eff_rows =
                        (base_tbl.has_filter_bitmask && base_tbl.has_filter_surviving_count &&
                         base_tbl.filter_surviving_count <= base_tbl.row_count)
                            ? base_tbl.filter_surviving_count
                            : base_tbl.row_count;
                    if (any_vref && eff_rows > 8388608ULL &&
                        (!has_limit_opt || state.forced_variant.empty())) {
                        DeviceTable chunked_out;
                        if (TryExecuteChunkedVarcharAggWithLimitOpts(state, node, peeled_projs,
                                                                     base_tbl, override_opts,
                                                                     chunked_out)) {
                            if (captured_work_out != nullptr) captured_work_out->valid = false;
                            return chunked_out;
                        }
                    }
                    try {
                        DeviceTable stage = ShareTable(base_tbl);
                        for (size_t p = peeled_projs.size(); p > 0u; --p) {
                            stage = ExecuteProjectionNodeWithInput(state, *peeled_projs[p - 1u],
                                                                   std::move(stage));
                        }
                        EnsureHostTableUploadedToGpu(state, stage);
                        if (override_opts == nullptr) {
                            return ExecuteAggregateNodeImpl(state, node, nullptr, captured_work_out,
                                                            &stage);
                        }
                        input = std::move(stage);
                    } catch (const FlatVarcharOverflowException &) {
                        DeviceTable chunked_out;
                        if (TryExecuteChunkedVarcharAggWithLimitOpts(state, node, peeled_projs,
                                                                     base_tbl, override_opts,
                                                                     chunked_out)) {
                            if (captured_work_out != nullptr) captured_work_out->valid = false;
                            return chunked_out;
                        }
                        throw;
                    }
                } else if (dict_prep.has_base_table) {
                    DeviceTable stage = std::move(dict_prep.base_table);
                    for (size_t p = peeled_projs.size(); p > 0u; --p) {
                        stage = ExecuteProjectionNodeWithInput(state, *peeled_projs[p - 1u],
                                                               std::move(stage));
                    }
                    EnsureHostTableUploadedToGpu(state, stage);
                    input = std::move(stage);
                } else {
                    input = ExecuteExecNode(state, *node.children[0]);
                    EnsureHostTableUploadedToGpu(state, input);
                }
            }
        }
    }

    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    if (num_keys > TENZZA_AGG_MAX_KEYS) {
        throw NotImplementedException("Aggregate exceeds GPU key slot limit (16)");
    }

    // Grouped aggregation over 0 input rows always produces 0 output rows.
    if (num_keys > 0 && input.row_count == 0ULL) {
        RecordEmptyGroupedAggVariant(state, override_opts);
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (ShouldProactivelyChunkAggInput(node, input) && (!has_limit_opt || state.forced_variant.empty())) {
        std::vector<const ExecNode *> no_projs;
        DeviceTable chunked_out;
        if (TryExecuteChunkedVarcharAggWithLimitOpts(state, node, no_projs, input, override_opts,
                                                     chunked_out)) {
            if (captured_work_out != nullptr) captured_work_out->valid = false;
            return chunked_out;
        }
    }

    if (input.has_filter_bitmask) {
        bool need_compact = false;
        bool has_computed_varchar = false, has_wide_varchar_out = false;
        for (size_t k = 0; !need_compact && k < num_keys; ++k) {
            if (k < dict_lifted_input_slot_for_key.size() &&
                dict_lifted_input_slot_for_key[k] >= 0) {
                continue;
            }
            if (node.groups[k]) {
                if (ExprContainsErrorFunction(*node.groups[k])) {
                    need_compact = true;
                } else if (IsComputedVarcharExpr(*node.groups[k], input) || ExprHasComputedVarcharTransform(*node.groups[k], false)) {
                    has_computed_varchar = true;
                    if (node.groups[k]->return_type.id() == LogicalTypeId::VARCHAR) has_wide_varchar_out = true;
                }
            }
        }
        for (size_t a = 0; !need_compact && a < num_aggs; ++a) {
            if (node.expressions[a] &&
                node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &agg =
                    node.expressions[a]->Cast<BoundAggregateExpression>();
                for (size_t c = 0; !need_compact && c < agg.children.size(); ++c) {
                    if (agg.children[c]) {
                        if (ExprContainsErrorFunction(*agg.children[c])) {
                            need_compact = true;
                        } else if (IsComputedVarcharExpr(*agg.children[c], input) || ExprHasComputedVarcharTransform(*agg.children[c], false)) {
                            has_computed_varchar = true;
                            if (agg.children[c]->return_type.id() == LogicalTypeId::VARCHAR) has_wide_varchar_out = true;
                        }
                    }
                }
                if (!need_compact && agg.filter && ExprContainsErrorFunction(*agg.filter)) {
                    need_compact = true;
                }
            }
        }
        if (!need_compact && has_computed_varchar && input.row_count >= 262144ULL) {
            uint64_t surv = 0ULL;
            bool have_surv = false;
            if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) {
                surv = input.filter_surviving_count;
                have_surv = true;
            } else if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count,
                                                   surv)) {
                input.has_filter_surviving_count = true;
                input.filter_surviving_count = surv;
                have_surv = true;
            }
            if (have_surv && surv <= (has_wide_varchar_out ? 4194304ULL : 16777216ULL) && surv * 4ULL < input.row_count) {
                need_compact = true;
            }
        }
        if (need_compact) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (num_keys > 0 && input.row_count == 0ULL) {
                RecordEmptyGroupedAggVariant(state, override_opts);
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
        }
    }

    // Build working GPU table holding pre-evaluated group keys and aggregate inputs.
    // When `input` carries a lazy filter bitmask, retry once after compacting if a masked-out
    // row triggers an arithmetic overflow or conversion error during expression evaluation.
    // Attempt 0 tries inline zero-copy VARCHAR length `val_transform`; if the native kernel
    // reports TENZZA_AGG_ERR_UNSUPPORTED for a specific variant/combination, attempt 1 falls back
    // cleanly to materialized evaluation.
    DeviceTable work_table;
    std::vector<TenzzaAggKeySpec> key_specs;
    std::vector<PreparedAggItem> items;
    const bool synthetic_count = (num_aggs == 0);

    int32_t variant_hint = TENZZA_AGG_VARIANT_AUTO;
    int32_t parsed_hint = TENZZA_AGG_VARIANT_AUTO;
    if (TryParseForcedAggVariant(state.forced_variant, parsed_hint)) {
        // In multi-stage plans (e.g. SELECT COUNT(*) FROM (SELECT DISTINCT k ...)), apply the
        // forced variant to matching aggregate nodes; FragmentExecutor still enforces fail-closed
        // INELIGIBLE_FORCED_VARIANT if no node in the tree actually executes the forced variant.
        const bool hint_matches_node =
            (parsed_hint == TENZZA_AGG_VARIANT_A0_TREE_RLE) ? (num_keys == 0) : (num_keys > 0);
        if (hint_matches_node) {
            variant_hint = parsed_hint;
        }
    }

    GroupedAggExecOptions eff_opts;
    if (override_opts != nullptr) {
        eff_opts = *override_opts;
    }
    const uint64_t observed_rows =
        (input.has_filter_bitmask && input.has_filter_surviving_count &&
         input.filter_surviving_count <= input.row_count)
            ? input.filter_surviving_count
            : input.row_count;
    const bool is_breaker_input =
        (precomputed_input_or_null != nullptr) ||
        (!node.children.empty() && IsPipelineBreakerAggChild(node.children[0].get()));
    if (eff_opts.estimated_ndv == 0ULL && num_keys > 0) {
        if (is_breaker_input && observed_rows >= 262144ULL) {
            std::vector<const Expression *> kexprs;
            kexprs.reserve(num_keys);
            for (size_t k = 0u; k < num_keys; ++k) kexprs.push_back(node.groups[k].get());
            const ExecNode *ch =
                (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr;
            eff_opts.estimated_ndv = EstimateKeyExprsNdv(state, ch, kexprs, observed_rows, 0ULL);
        } else {
            eff_opts.estimated_ndv = EstimateGroupedAggNdv(state, node, observed_rows);
        }
    }
    if (eff_opts.estimated_ndv > observed_rows) {
        eff_opts.estimated_ndv = observed_rows;
    }
    if (state.disable_specializations) {
        eff_opts.has_limit = false;
        eff_opts.limit_k = 0ULL;
        eff_opts.offset_m = 0ULL;
        eff_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
        if (state.forced_variant.empty() && num_keys > 0) {
            variant_hint = (eff_opts.estimated_ndv >= 2000000ULL)
                               ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED
                               : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        }
    }
    if (!eff_opts.has_limit && num_keys > 0 && input.row_count >= 2000000ULL) {
        bool all_small_temporal = true;
        uint64_t temporal_ndv_prod = 1ULL;
        const ExecNode *child_proj =
            (!node.children.empty() && node.children[0] &&
             node.children[0]->kind == ExecNodeKind::PROJECTION)
                ? node.children[0].get()
                : nullptr;
        for (size_t k = 0u; k < num_keys; ++k) {
            if (!node.groups[k]) {
                continue;
            }
            const Expression *eff_ke = node.groups[k].get();
            if (IsBareColumnOrBoundRef(*eff_ke) && child_proj != nullptr) {
                if (eff_ke->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                    const BoundReferenceExpression &br = eff_ke->Cast<BoundReferenceExpression>();
                    if (br.index < child_proj->expressions.size() &&
                        child_proj->expressions[br.index]) {
                        eff_ke = child_proj->expressions[br.index].get();
                    }
                } else if (eff_ke->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                    const BoundColumnRefExpression &cr = eff_ke->Cast<BoundColumnRefExpression>();
                    for (size_t pi = 0u; pi < child_proj->output_bindings.size() &&
                                         pi < child_proj->expressions.size();
                         ++pi) {
                        if (child_proj->output_bindings[pi] == cr.binding) {
                            if (child_proj->expressions[pi]) {
                                eff_ke = child_proj->expressions[pi].get();
                            }
                            break;
                        }
                    }
                }
            }
            SmallDomainExtractSpec tmp_spec;
            if (eff_ke != nullptr && TryMatchSmallDomainExtractExpr(*eff_ke, tmp_spec) &&
                tmp_spec.est_max_ndv > 0ULL) {
                if (temporal_ndv_prod <= 4194304ULL / tmp_spec.est_max_ndv) {
                    temporal_ndv_prod *= tmp_spec.est_max_ndv;
                } else {
                    temporal_ndv_prod = 4194304ULL;
                }
                continue;
            }
            all_small_temporal = false;
        }
        if (all_small_temporal && temporal_ndv_prod > 1ULL) {
            const uint64_t capped = std::min<uint64_t>(input.row_count, temporal_ndv_prod);
            if (eff_opts.estimated_ndv == 0ULL || eff_opts.estimated_ndv > capped) {
                eff_opts.estimated_ndv = capped;
            }
        }
    }

    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    bool any_val_transform = false;
    std::vector<uint8_t> narrowed_key_restore(num_keys, 0u);
    std::vector<std::string> narrowed_key_strftime_fmt(num_keys);
    bool any_narrowed_group_key = false;
    std::vector<LiftedDictKeyRestore> lifted_dict_restore(num_keys);
    bool any_dict_lifted_key = false;
    bool defer_dict_topk = false;

    try {
    for (int vt_attempt = 0; vt_attempt < 2; ++vt_attempt) {
        const bool allow_inline_vlen = (vt_attempt == 0) && (state.forced_variant.compare(0, 4, "str.") != 0);
        any_val_transform = false;

        std::vector<LogicalType> input_col_types;
        input_col_types.reserve(input.columns.size());
        for (size_t ic = 0u; ic < input.columns.size(); ++ic) {
            input_col_types.push_back(input.columns[ic].logical_type);
        }

        for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
            try {
                work_table = DeviceTable();
                work_table.row_count = input.row_count;
                work_table.device_id = state.device_id;
                ShareFilterBitmaskMeta(input, work_table);
                any_val_transform = false;
                narrowed_key_restore.assign(num_keys, 0u);
                narrowed_key_strftime_fmt.assign(num_keys, std::string());
                any_narrowed_group_key = false;
                lifted_dict_restore.clear();
                lifted_dict_restore.resize(num_keys);
                any_dict_lifted_key = false;
                std::unordered_map<const Expression *, std::string, CseExprKeyHash,
                                   CseExprKeyEqual>
                    narrowed_key_fmt_cache;

                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual>
                    eval_col_cache;
                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual>
                    narrowed_key_cache;
                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual>
                    cast_f64_cache;
                std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual>
                    filter_mask_cache;
                std::unordered_map<uint32_t, uint32_t> vlen_src_col_cache;
                eval_col_cache.reserve(num_keys + num_aggs);

                key_specs.clear();
                key_specs.reserve(num_keys);
                for (size_t k = 0; k < num_keys; ++k) {
                    CheckNonBinaryCollationOrThrow(*node.groups[k]);
                    const Expression &ke = *node.groups[k];
                    const bool cse_ok = IsExprEligibleForCse(ke);
                    DeviceColumn key_col;
                    bool hit_cse = false;
                    bool is_narrowed = false;
                    if (k < has_pre_eval_key.size() && has_pre_eval_key[k] != 0u) {
                        key_col = ShareColumn(pre_eval_keys[k]);
                        hit_cse = true;
                    } else if (k < dict_lifted_input_slot_for_key.size() &&
                               dict_lifted_input_slot_for_key[k] >= 0 &&
                               static_cast<size_t>(dict_lifted_input_slot_for_key[k]) <
                                   input.columns.size()) {
                        key_col = ShareColumn(
                            input.columns[static_cast<size_t>(dict_lifted_input_slot_for_key[k])]);
                        hit_cse = true;
                        if (k < dict_lifted_restore_for_key.size() &&
                            dict_lifted_restore_for_key[k].active) {
                            lifted_dict_restore[k].active = true;
                            lifted_dict_restore[k].dict_card =
                                dict_lifted_restore_for_key[k].dict_card;
                            lifted_dict_restore[k].dict_values =
                                ShareColumn(dict_lifted_restore_for_key[k].dict_values);
                            any_dict_lifted_key = true;
                        }
                    } else if (k < narrowed_input_slot_for_key.size() &&
                               narrowed_input_slot_for_key[k] >= 0 &&
                               static_cast<size_t>(narrowed_input_slot_for_key[k]) <
                                   input.columns.size()) {
                        key_col = ShareColumn(
                            input.columns[static_cast<size_t>(narrowed_input_slot_for_key[k])]);
                        hit_cse = true;
                        is_narrowed = true;
                        narrowed_key_restore[k] = 1u;
                        if (k < narrowed_strftime_fmt_for_key.size()) {
                            narrowed_key_strftime_fmt[k] = narrowed_strftime_fmt_for_key[k];
                        }
                        any_narrowed_group_key = true;
                    } else if (cse_ok) {
                        std::unordered_map<const Expression *, uint32_t, CseExprKeyHash,
                                           CseExprKeyEqual>::const_iterator ncit =
                            narrowed_key_cache.find(&ke);
                        if (ncit != narrowed_key_cache.end()) {
                            key_col = ShareColumn(work_table.columns[ncit->second]);
                            hit_cse = true;
                            is_narrowed = true;
                            narrowed_key_restore[k] = 1u;
                            std::unordered_map<const Expression *, std::string, CseExprKeyHash,
                                               CseExprKeyEqual>::const_iterator fit =
                                narrowed_key_fmt_cache.find(&ke);
                            if (fit != narrowed_key_fmt_cache.end()) {
                                narrowed_key_strftime_fmt[k] = fit->second;
                            }
                            any_narrowed_group_key = true;
                        } else {
                            std::unordered_map<const Expression *, uint32_t, CseExprKeyHash,
                                               CseExprKeyEqual>::const_iterator cit =
                                eval_col_cache.find(&ke);
                            if (cit != eval_col_cache.end()) {
                                key_col = ShareColumn(work_table.columns[cit->second]);
                                hit_cse = true;
                            }
                        }
                    }
                    const bool allow_dict_lift_k =
                        !state.disable_specializations && state.forced_variant.empty() &&
                        input.row_count >= 4096ULL && k < node.output_types.size() &&
                        node.output_types[k] == ke.return_type &&
                        !((eff_opts.sec_tiebreak_flags & 0x01u) != 0u &&
                          eff_opts.sec_tiebreak_key_idx == k && num_keys > 1u);
                    if (!hit_cse) {
                        SmallDomainExtractSpec ext_spec;
                        if (state.forced_variant.empty() &&
                            TryMatchSmallDomainExtractExpr(ke, ext_spec) &&
                            input.row_count >= (ext_spec.is_strftime ? 4096ULL : 262144ULL) &&
                            TryEvalNarrowedExtractKeyOnGpu(state, input, ext_spec,
                                                           ExprLoweringSite::GROUP_BY_KEY,
                                                           key_col)) {
                            is_narrowed = true;
                            narrowed_key_restore[k] = 1u;
                            if (ext_spec.is_strftime) {
                                narrowed_key_strftime_fmt[k] = ext_spec.strftime_fmt;
                            }
                            any_narrowed_group_key = true;
                        } else if (allow_dict_lift_k &&
                                   TryLiftDictGroupKeyFastOnGpu(
                                       state, node, input, ke, key_col,
                                       lifted_dict_restore[k].dict_values,
                                       lifted_dict_restore[k].dict_card,
                                       lifted_dict_restore[k].active)) {
                            if (lifted_dict_restore[k].active) {
                                any_dict_lifted_key = true;
                            }
                        } else {
                            key_col =
                                EvaluateExprOnGpu(state, input, ke, ExprLoweringSite::GROUP_BY_KEY);
                        }
                    }
                    if (allow_dict_lift_k && !lifted_dict_restore[k].active &&
                        key_col.IsTransientDict() && key_col.dict_cardinality > 0u &&
                        (key_col.dict_cardinality <= 65536u ||
                         (key_col.dict_cardinality <= 262144u &&
                          static_cast<uint64_t>(key_col.dict_cardinality) * 16ULL <=
                              key_col.row_count))) {
                        DeviceColumn lifted_u32;
                        LiftedDictKeyRestore tmp_restore;
                        if (LiftCanonicalTransientDictToU32Key(
                                state, ShareColumn(key_col), lifted_u32, tmp_restore.dict_values,
                                tmp_restore.dict_card, tmp_restore.active)) {
                            key_col = std::move(lifted_u32);
                            lifted_dict_restore[k] = std::move(tmp_restore);
                            any_dict_lifted_key = true;
                        }
                    }
                    TenzzaAggKeySpec ks;
                    std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(key_col));
                    if (cse_ok && !hit_cse && !lifted_dict_restore[k].active) {
                        if (is_narrowed) {
                            narrowed_key_cache[&ke] = ks.col_idx;
                            if (!narrowed_key_strftime_fmt[k].empty()) {
                                narrowed_key_fmt_cache[&ke] = narrowed_key_strftime_fmt[k];
                            }
                        } else {
                            eval_col_cache[&ke] = ks.col_idx;
                        }
                    }
                    key_specs.push_back(ks);
                }
                if (num_keys == 1u && lifted_dict_restore[0].active) {
                    const uint64_t cap = std::min<uint64_t>(
                        observed_rows,
                        static_cast<uint64_t>(lifted_dict_restore[0].dict_card) + 1ULL);
                    if (eff_opts.estimated_ndv == 0ULL || eff_opts.estimated_ndv > cap) {
                        eff_opts.estimated_ndv = cap;
                    }
                }

                items.clear();
                items.reserve(synthetic_count ? 1u : num_aggs);

                if (synthetic_count) {
                    PreparedAggItem dummy;
                    dummy.agg_op = TENZZA_AGG_OP_COUNT_STAR;
                    dummy.return_type = LogicalType::BIGINT;
                    dummy.kernel_out_dtype = TENZZA_DTYPE_I64;
                    items.push_back(std::move(dummy));
                } else {
                    for (size_t a = 0; a < num_aggs; ++a) {
                        if (node.expressions[a]->GetExpressionClass() !=
                            ExpressionClass::BOUND_AGGREGATE) {
                            throw InternalException("Non-aggregate expression inside AGGREGATE node");
                        }
                        const BoundAggregateExpression &agg =
                            node.expressions[a]->Cast<BoundAggregateExpression>();
                        CheckNonBinaryCollationOrThrow(agg);
                        if (agg.order_bys && !agg.order_bys->orders.empty()) {
                            throw NotImplementedException(
                                "Ordered aggregate expressions are unsupported");
                        }

                        const std::string lname = StringUtil::Lower(agg.function.name);
                        const bool is_distinct = agg.IsDistinct();
                        PreparedAggItem item;
                        item.return_type = agg.return_type;

                        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                            item.agg_op = TENZZA_AGG_OP_COUNT_STAR;
                            item.kernel_out_dtype = TENZZA_DTYPE_I64;
                        } else if (lname == "count") {
                            item.agg_op =
                                is_distinct ? TENZZA_AGG_OP_COUNT_DISTINCT : TENZZA_AGG_OP_COUNT;
                            item.has_value_col = true;
                            item.kernel_out_dtype = TENZZA_DTYPE_I64;
                        } else if (lname == "sum" || lname == "sum_no_overflow") {
                            if (is_distinct) {
                                throw NotImplementedException("SUM(DISTINCT) is unsupported on GPU");
                            }
                            item.has_value_col = true;
                            if (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                                agg.return_type.id() == LogicalTypeId::FLOAT) {
                                item.agg_op = TENZZA_AGG_OP_SUM_F64;
                                item.kernel_out_dtype = TENZZA_DTYPE_F64;
                            } else {
                                item.agg_op = TENZZA_AGG_OP_SUM_I128;
                                item.kernel_out_dtype = TENZZA_DTYPE_I128;
                            }
                        } else if (lname == "avg") {
                            if (is_distinct) {
                                throw NotImplementedException("AVG(DISTINCT) is unsupported on GPU");
                            }
                            item.agg_op = TENZZA_AGG_OP_AVG;
                            item.has_value_col = true;
                            item.kernel_out_dtype = TENZZA_DTYPE_F64;
                        } else if (lname == "min") {
                            item.agg_op = TENZZA_AGG_OP_MIN;
                            item.has_value_col = true;
                            if (!TryMapLogicalTypeToBridgeDType(agg.return_type,
                                                                item.kernel_out_dtype)) {
                                throw NotImplementedException("Unsupported MIN return type: " +
                                                              agg.return_type.ToString());
                            }
                        } else if (lname == "max") {
                            item.agg_op = TENZZA_AGG_OP_MAX;
                            item.has_value_col = true;
                            if (!TryMapLogicalTypeToBridgeDType(agg.return_type,
                                                                item.kernel_out_dtype)) {
                                throw NotImplementedException("Unsupported MAX return type: " +
                                                              agg.return_type.ToString());
                            }
                        } else if (lname == "var_samp" || lname == "variance") {
                            item.agg_op = TENZZA_AGG_OP_VAR_SAMP;
                            item.has_value_col = true;
                            item.kernel_out_dtype = TENZZA_DTYPE_F64;
                        } else if (lname == "var_pop") {
                            item.agg_op = TENZZA_AGG_OP_VAR_POP;
                            item.has_value_col = true;
                            item.kernel_out_dtype = TENZZA_DTYPE_F64;
                        } else if (lname == "stddev_samp" || lname == "stddev") {
                            item.agg_op = TENZZA_AGG_OP_STDDEV_SAMP;
                            item.has_value_col = true;
                            item.kernel_out_dtype = TENZZA_DTYPE_F64;
                        } else if (lname == "stddev_pop") {
                            item.agg_op = TENZZA_AGG_OP_STDDEV_POP;
                            item.has_value_col = true;
                            item.kernel_out_dtype = TENZZA_DTYPE_F64;
                        } else {
                            throw NotImplementedException("Unsupported GPU aggregate function: " +
                                                          agg.function.name);
                        }

                        if (item.has_value_col) {
                            if (agg.children.empty()) {
                                throw InternalException(
                                    "Aggregate missing required input child expression");
                            }
                            const Expression *raw_val_expr = agg.children[0].get();
                            if (item.agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                                item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP ||
                                item.agg_op == TENZZA_AGG_OP_STDDEV_POP) {
                                while (raw_val_expr->GetExpressionClass() ==
                                       ExpressionClass::BOUND_CAST) {
                                    const BoundCastExpression &bc =
                                        raw_val_expr->Cast<BoundCastExpression>();
                                    if (bc.try_cast || !bc.child) break;
                                    const LogicalTypeId dst_id = bc.return_type.id();
                                    const LogicalTypeId src_id = bc.child->return_type.id();
                                    const bool ok_f64 =
                                        (dst_id == LogicalTypeId::DOUBLE) &&
                                        (src_id == LogicalTypeId::TINYINT ||
                                         src_id == LogicalTypeId::SMALLINT ||
                                         src_id == LogicalTypeId::INTEGER ||
                                         src_id == LogicalTypeId::UTINYINT ||
                                         src_id == LogicalTypeId::USMALLINT ||
                                         src_id == LogicalTypeId::UINTEGER ||
                                         src_id == LogicalTypeId::FLOAT);
                                    const bool ok_f32 =
                                        (dst_id == LogicalTypeId::FLOAT) &&
                                        (src_id == LogicalTypeId::TINYINT ||
                                         src_id == LogicalTypeId::SMALLINT ||
                                         src_id == LogicalTypeId::UTINYINT ||
                                         src_id == LogicalTypeId::USMALLINT);
                                    if (!ok_f64 && !ok_f32) break;
                                    raw_val_expr = bc.child.get();
                                }
                            }
                            const Expression &val_expr = *raw_val_expr;
                            const LogicalType &val_ltype = val_expr.return_type;
                            bool need_dec_f64_cast = false;
                            if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                                const uint8_t dec_s = DecimalType::GetScale(val_ltype);
                                if (item.agg_op == TENZZA_AGG_OP_AVG && dec_s > 0u) {
                                    item.decimal_post_scale = dec_s;
                                } else if ((item.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                                            item.agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                            item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                                            item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP ||
                                            item.agg_op == TENZZA_AGG_OP_STDDEV_POP) &&
                                           dec_s > 0u) {
                                    need_dec_f64_cast = true;
                                }
                            }

                            uint32_t vlen_src_idx = 0u;
                            uint8_t vlen_vt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
                            if (allow_inline_vlen && !need_dec_f64_cast &&
                                IsAggOpEligibleForVarcharLenTransform(item.agg_op) &&
                                TryExtractVarcharLenAggInput(val_expr, input.bindings,
                                                             input_col_types, vlen_src_idx,
                                                             vlen_vt)) {
                                uint32_t eff_col_idx = 0u;
                                std::unordered_map<uint32_t, uint32_t>::const_iterator vit =
                                    vlen_src_col_cache.find(vlen_src_idx);
                                if (vit != vlen_src_col_cache.end()) {
                                    eff_col_idx = vit->second;
                                } else {
                                    eff_col_idx = static_cast<uint32_t>(work_table.columns.size());
                                    work_table.columns.push_back(
                                        ShareColumn(input.columns[vlen_src_idx]));
                                    vlen_src_col_cache[vlen_src_idx] = eff_col_idx;
                                }
                                item.value_col_idx = eff_col_idx;
                                if (item.agg_op == TENZZA_AGG_OP_COUNT) {
                                    item.val_transform =
                                        static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
                                } else {
                                    item.val_transform = vlen_vt;
                                    if (item.agg_op == TENZZA_AGG_OP_MIN ||
                                        item.agg_op == TENZZA_AGG_OP_MAX) {
                                        item.kernel_out_dtype = TENZZA_DTYPE_I64;
                                        item.varchar_out_cap = 0ULL;
                                    }
                                    any_val_transform = true;
                                }
                            } else {
                                const bool cse_ok = IsExprEligibleForCse(val_expr);
                                uint32_t eff_col_idx = 0u;
                                bool resolved_col = false;
                                if (cse_ok && need_dec_f64_cast) {
                                    std::unordered_map<const Expression *, uint32_t,
                                                       CseExprKeyHash,
                                                       CseExprKeyEqual>::const_iterator fit =
                                        cast_f64_cache.find(&val_expr);
                                    if (fit != cast_f64_cache.end()) {
                                        eff_col_idx = fit->second;
                                        resolved_col = true;
                                    }
                                }
                                if (!resolved_col) {
                                    uint32_t raw_col_idx = 0u;
                                    bool found_raw = false;
                                    if (cse_ok) {
                                        std::unordered_map<const Expression *, uint32_t,
                                                           CseExprKeyHash,
                                                           CseExprKeyEqual>::const_iterator cit =
                                            eval_col_cache.find(&val_expr);
                                        if (cit != eval_col_cache.end()) {
                                            raw_col_idx = cit->second;
                                            found_raw = true;
                                        }
                                    }
                                    if (!found_raw) {
                                        DeviceColumn val_col;
                                        if (item.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT ||
                                            !TryEvalCompositeDistinctArgOnGpu(state, input,
                                                                              val_expr, val_col)) {
                                            val_col = EvaluateExprOnGpu(
                                                state, input, val_expr,
                                                ExprLoweringSite::AGG_INPUT);
                                        }
                                        raw_col_idx =
                                            static_cast<uint32_t>(work_table.columns.size());
                                        work_table.columns.push_back(std::move(val_col));
                                        if (cse_ok) {
                                            eval_col_cache[&val_expr] = raw_col_idx;
                                        }
                                    }
                                    if (need_dec_f64_cast) {
                                        DeviceColumn cast_col = CastColumnOnGpu(
                                            state, work_table.columns[raw_col_idx],
                                            LogicalType::DOUBLE);
                                        eff_col_idx =
                                            static_cast<uint32_t>(work_table.columns.size());
                                        work_table.columns.push_back(std::move(cast_col));
                                        if (cse_ok) {
                                            cast_f64_cache[&val_expr] = eff_col_idx;
                                        }
                                    } else {
                                        eff_col_idx = raw_col_idx;
                                    }
                                }

                                const DeviceColumn &eff_col = work_table.columns[eff_col_idx];
                                if ((item.agg_op == TENZZA_AGG_OP_MIN ||
                                     item.agg_op == TENZZA_AGG_OP_MAX) &&
                                    eff_col.dtype == TENZZA_DTYPE_VARCHAR) {
                                    item.varchar_out_cap =
                                        eff_col.IsStoreRef()
                                            ? 0ULL
                                            : std::max<uint64_t>(16ULL, eff_col.byte_count);
                                }
                                item.value_col_idx = eff_col_idx;
                            }
                        }

                        if (agg.filter) {
                            const Expression &fexpr = *agg.filter;
                            const bool fcse_ok = IsExprEligibleForCse(fexpr);
                            bool hit_filter_cse = false;
                            if (fcse_ok) {
                                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                                   CseExprKeyEqual>::const_iterator fit =
                                    filter_mask_cache.find(&fexpr);
                                if (fit != filter_mask_cache.end() && fit->second < items.size()) {
                                    item.filter_bitmask =
                                        items[fit->second].filter_bitmask.Share();
                                    item.has_filter_mask = true;
                                    hit_filter_cse = true;
                                }
                            }
                            if (!hit_filter_cse) {
                                DeviceBuffer direct_fbits;
                                if (TryEvalSingleVNativeEmptyPredToBitmask(state, input, fexpr,
                                                                           direct_fbits)) {
                                    item.filter_bitmask = std::move(direct_fbits);
                                } else {
                                    DeviceColumn fcol = EvaluateExprOnGpu(
                                        state, input, fexpr, ExprLoweringSite::AGG_FILTER);
                                    if (fcol.dtype != TENZZA_DTYPE_BOOL) {
                                        fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
                                    }
                                    item.filter_bitmask =
                                        PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
                                }
                                item.has_filter_mask = true;
                                if (fcse_ok) {
                                    filter_mask_cache[&fexpr] = items.size();
                                }
                            }
                        }

                        items.push_back(std::move(item));
                    }
                }
                break;
            } catch (const OutOfRangeException &) {
                if (eval_pass == 0 && input.has_filter_bitmask) {
                    EnsureCompactedOnGpu(input, state.device_id);
                    if (num_keys > 0 && input.row_count == 0ULL) {
                        RecordEmptyGroupedAggVariant(state, override_opts);
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    continue;
                }
                throw;
            } catch (const ConversionException &) {
                if (eval_pass == 0 && input.has_filter_bitmask) {
                    EnsureCompactedOnGpu(input, state.device_id);
                    if (num_keys > 0 && input.row_count == 0ULL) {
                        RecordEmptyGroupedAggVariant(state, override_opts);
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    continue;
                }
                throw;
            }
        }

        // Native grouped_agg requires non-empty input_table->cols even for ungrouped COUNT(*).
        if (work_table.columns.empty()) {
            work_table.columns.push_back(MakeConstantColumnOnGpu(
                Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
        }

        std::vector<TenzzaAggSpec> agg_specs;
        std::vector<LogicalType> out_agg_types;
        std::vector<TenzzaDType> out_agg_dtypes;
        std::vector<uint64_t> out_agg_vcaps;
        agg_specs.reserve(items.size());
        out_agg_types.reserve(items.size());
        out_agg_dtypes.reserve(items.size());
        out_agg_vcaps.reserve(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            TenzzaAggSpec as;
            std::memset(&as, 0, sizeof(as));
            as.agg_op = static_cast<int32_t>(items[i].agg_op);
            as.value_col_idx = items[i].value_col_idx;
            as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
            as.has_filter_mask = items[i].has_filter_mask ? 1u : 0u;
            as.val_transform = items[i].val_transform;
            as.d_filter_bitmask_or_null =
                items[i].has_filter_mask ? items[i].filter_bitmask.As<uint64_t>() : nullptr;
            agg_specs.push_back(as);
            const bool min_max_vt =
                (items[i].val_transform != static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY)) &&
                (items[i].agg_op == TENZZA_AGG_OP_MIN || items[i].agg_op == TENZZA_AGG_OP_MAX);
            out_agg_types.push_back(min_max_vt ? LogicalType::BIGINT : items[i].return_type);
            out_agg_dtypes.push_back(items[i].kernel_out_dtype);
            out_agg_vcaps.push_back(items[i].varchar_out_cap);
        }

        d_rep_row_ids.Reset();
        out_key_cols.clear();
        out_agg_cols.clear();
        std::memset(&res_desc, 0, sizeof(res_desc));
        bool vt_unsupported = false;
        bool *vt_unsup_ptr = (allow_inline_vlen && any_val_transform) ? &vt_unsupported : nullptr;

        defer_dict_topk =
            eff_opts.has_limit && (eff_opts.sec_tiebreak_flags & 0x01u) != 0u &&
            static_cast<size_t>(eff_opts.sec_tiebreak_key_idx) < lifted_dict_restore.size() &&
            lifted_dict_restore[eff_opts.sec_tiebreak_key_idx].active;
        GroupedAggExecOptions agg_run_opts = eff_opts;
        if (defer_dict_topk) {
            agg_run_opts.has_limit = false;
            agg_run_opts.limit_k = 0ULL;
            agg_run_opts.offset_m = 0ULL;
            agg_run_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
            agg_run_opts.order_desc = false;
            agg_run_opts.sec_tiebreak_flags = 0u;
            agg_run_opts.sec_tiebreak_key_idx = 0u;
        }

        if (num_keys == 0u && agg_specs.size() > TENZZA_AGG_MAX_AGGS) {
            out_agg_cols.reserve(agg_specs.size());
            for (size_t off = 0u; off < agg_specs.size(); off += TENZZA_AGG_MAX_AGGS) {
                CheckQueryCancelled(state.exec_ctx.client);
                const size_t end = std::min(off + static_cast<size_t>(TENZZA_AGG_MAX_AGGS),
                                            agg_specs.size());
                std::vector<TenzzaAggSpec> sub_specs(agg_specs.begin() + off,
                                                        agg_specs.begin() + end);
                std::vector<LogicalType> sub_types(out_agg_types.begin() + off,
                                                   out_agg_types.begin() + end);
                std::vector<TenzzaDType> sub_dtypes(out_agg_dtypes.begin() + off,
                                                     out_agg_dtypes.begin() + end);
                std::vector<uint64_t> sub_vcaps(out_agg_vcaps.begin() + off,
                                                out_agg_vcaps.begin() + end);
                DeviceBuffer sub_rep;
                std::vector<DeviceColumn> sub_key_cols;
                std::vector<DeviceColumn> sub_agg_cols;
                TenzzaAggResultDesc sub_desc;
                RunGroupedAggWithRetry(state, work_table, key_specs, sub_specs, sub_types,
                                       sub_dtypes, sub_vcaps, variant_hint, true, &eff_opts,
                                       sub_rep, sub_key_cols, sub_agg_cols, sub_desc, nullptr,
                                       nullptr, nullptr, vt_unsup_ptr);
                if (vt_unsupported) {
                    break;
                }
                res_desc = sub_desc;
                for (size_t i = 0u; i < sub_agg_cols.size(); ++i) {
                    out_agg_cols.push_back(std::move(sub_agg_cols[i]));
                }
            }
        } else if (num_keys > 0u && agg_specs.size() > TENZZA_AGG_MAX_AGGS) {
            // Multi-batch grouped aggregation for >16 aggregate expressions:
            // execute in batches of 16 over the same keys, deterministically align each batch on GPU
            // via SortV2 over all group keys (O(G log G)), and concatenate aggregate columns 1-to-1.
            GroupedAggExecOptions batch_opts = eff_opts;
            batch_opts.has_limit = false;
            batch_opts.limit_k = 0ULL;
            batch_opts.offset_m = 0ULL;
            batch_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
            batch_opts.order_desc = false;

            std::vector<TenzzaSortKeySpec> align_key_specs(num_keys);
            for (size_t k = 0; k < num_keys; ++k) {
                std::memset(&align_key_specs[k], 0, sizeof(TenzzaSortKeySpec));
                align_key_specs[k].col_idx = static_cast<uint32_t>(k);
                align_key_specs[k].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST;
            }
            TenzzaSortPlanDesc align_plan;
            std::memset(&align_plan, 0, sizeof(align_plan));
            align_plan.num_keys = static_cast<uint32_t>(num_keys);
            align_plan.stable_tiebreak = 1u;
            align_plan.has_limit = 0u;
            align_plan.keys = &align_key_specs[0];

            out_agg_cols.reserve(agg_specs.size());
            uint64_t expected_groups = 0ULL;
            for (size_t off = 0u; off < agg_specs.size(); off += TENZZA_AGG_MAX_AGGS) {
                CheckQueryCancelled(state.exec_ctx.client);
                const size_t end = std::min(off + static_cast<size_t>(TENZZA_AGG_MAX_AGGS),
                                            agg_specs.size());
                std::vector<TenzzaAggSpec> sub_specs(agg_specs.begin() + off,
                                                        agg_specs.begin() + end);
                std::vector<LogicalType> sub_types(out_agg_types.begin() + off,
                                                   out_agg_types.begin() + end);
                std::vector<TenzzaDType> sub_dtypes(out_agg_dtypes.begin() + off,
                                                     out_agg_dtypes.begin() + end);
                std::vector<uint64_t> sub_vcaps(out_agg_vcaps.begin() + off,
                                                out_agg_vcaps.begin() + end);
                DeviceBuffer sub_rep;
                std::vector<DeviceColumn> sub_key_cols;
                std::vector<DeviceColumn> sub_agg_cols;
                TenzzaAggResultDesc sub_desc;
                RunGroupedAggWithRetry(state, work_table, key_specs, sub_specs, sub_types,
                                       sub_dtypes, sub_vcaps, variant_hint, true, &batch_opts,
                                       sub_rep, sub_key_cols, sub_agg_cols, sub_desc, nullptr,
                                       nullptr, nullptr, vt_unsup_ptr);
                if (vt_unsupported) {
                    break;
                }
                if (off == 0u) {
                    expected_groups = sub_desc.out_num_groups;
                    res_desc = sub_desc;
                    batch_opts.estimated_ndv = std::max<uint64_t>(1ULL, expected_groups);
                } else if (sub_desc.out_num_groups != expected_groups) {
                    throw InternalException(
                        "Multi-batch grouped aggregate group count mismatch across batches");
                }
                if (expected_groups <= 1ULL) {
                    if (off == 0u) {
                        out_key_cols = std::move(sub_key_cols);
                    }
                    for (size_t i = 0u; i < sub_agg_cols.size(); ++i) {
                        out_agg_cols.push_back(std::move(sub_agg_cols[i]));
                    }
                    continue;
                }

                DeviceTable sort_key_tbl;
                sort_key_tbl.row_count = expected_groups;
                sort_key_tbl.device_id = state.device_id;
                sort_key_tbl.columns.reserve(num_keys);
                for (size_t k = 0; k < num_keys; ++k) {
                    sort_key_tbl.columns.push_back(ShareColumn(sub_key_cols[k]));
                }
                std::vector<TenzzaColumnView> sort_key_views;
                const TenzzaTableDesc sort_key_desc = BuildSortOrKeyTableDescFlexSafe(sort_key_tbl, state.device_id, sort_key_views);
                DeviceBuffer d_order_ids(expected_groups * sizeof(uint32_t), state.device_id);
                uint64_t sorted_cnt = 0ULL;
                DispatchSortMultiKey(sort_key_desc, align_plan, d_order_ids.As<uint32_t>(),
                                       &sorted_cnt, state.device_id);
                state.RecordKernelLaunch(1ULL);
                if (sorted_cnt != expected_groups) {
                    throw InternalException("Multi-batch grouped aggregate key alignment failed");
                }
                if (off == 0u) {
                    out_key_cols.reserve(num_keys);
                    for (size_t k = 0; k < num_keys; ++k) {
                        out_key_cols.push_back(GatherColumn(sub_key_cols[k],
                                                               d_order_ids.As<int32_t>(),
                                                               expected_groups, false,
                                                               state.device_id));
                    }
                }
                for (size_t i = 0u; i < sub_agg_cols.size(); ++i) {
                    out_agg_cols.push_back(GatherColumn(sub_agg_cols[i],
                                                           d_order_ids.As<int32_t>(),
                                                           expected_groups, false,
                                                           state.device_id));
                }
            }
        } else {
            // Keep AUTO so agg_global_hash_a4's exact GPU Chao-1 NDV sample chooses
            // A1/A2 SMEM for small actual groups and L2-Radix for true >L2/2 groups.
            const int32_t eff_agg_variant_hint = variant_hint;

            // M5 Routing Hook B2: single-pass L2-radix + 64b/256b bitmask COUNT(DISTINCT)
            // when generic column/RG min-max stats prove span < 64 or < 256.
            bool bitmask_ran = false;
            const bool forced_bitmask = (state.forced_variant == "agg.l2_radix_bitmask_distinct");
            const bool bitmask_allow_limit =
                !agg_run_opts.has_limit ||
                (eff_opts.estimated_ndv <= 524288ULL && eff_opts.min_group_count <= 1ULL);
            if (!state.disable_specializations && bitmask_allow_limit &&
                (!key_specs.empty() || forced_bitmask) &&
                (state.forced_variant.empty() || forced_bitmask)) {
                std::vector<TenzzaBitmaskDistinctHint> bm_hints;
                DeviceTable bm_work;
                std::vector<TenzzaAggSpec> bm_agg_specs;
                bool use_bm_work = false;
                if (BuildBitmaskDistinctHints(state, node, work_table, agg_specs, bm_hints, bm_work,
                                              bm_agg_specs, use_bm_work)) {
                    bitmask_ran = TryRunL2RadixBitmaskAggWithRetry(
                        state, use_bm_work ? bm_work : work_table, key_specs,
                        use_bm_work ? bm_agg_specs : agg_specs, out_agg_types, out_agg_dtypes,
                        out_agg_vcaps, bm_hints, agg_run_opts, d_rep_row_ids, out_key_cols,
                        out_agg_cols, res_desc);
                    if (bitmask_ran && agg_run_opts.has_limit) {
                        defer_dict_topk = true;
                    }
                }
                if (!bitmask_ran && forced_bitmask) {
                    throw NotImplementedException(
                        "INELIGIBLE_FORCED_VARIANT: agg.l2_radix_bitmask_distinct");
                }
            }

            // M5 Routing Hook E: when a single VARCHAR group key fits in <= 15 bytes (ShortStrKey128),
            // pack once to order/equality-preserving (hi, lo) U64 keys and reconstruct original VARCHAR
            // group keys via representative row IDs.
            bool short_str_key_ran = false;
            const bool forced_short_key = (state.forced_variant == "str.short_key128");
            if (!bitmask_ran && !state.disable_specializations &&
                (state.forced_variant.empty() || forced_short_key) &&
                captured_work_out == nullptr && !eff_opts.has_limit &&
                num_keys == 1u && key_specs.size() == 1u &&
                key_specs[0].col_idx < work_table.columns.size() &&
                work_table.columns[key_specs[0].col_idx].dtype == TENZZA_DTYPE_VARCHAR &&
                (work_table.row_count >= 1024ULL || forced_short_key)) {
                const uint32_t orig_kcol = key_specs[0].col_idx;
                const uint64_t *d_fmask = work_table.has_filter_bitmask
                                              ? work_table.filter_bitmask.As<uint64_t>()
                                              : nullptr;
                DeviceColumn hi_col;
                DeviceColumn lo_col;
                if (TryPackShortStringKey128OnGpu(state, work_table.columns[orig_kcol], d_fmask,
                                                  hi_col, lo_col)) {
                    DeviceTable packed_work;
                    packed_work.row_count = work_table.row_count;
                    packed_work.device_id = work_table.device_id;
                    packed_work.has_filter_bitmask = work_table.has_filter_bitmask;
                    if (work_table.has_filter_bitmask) {
                        packed_work.filter_bitmask = work_table.filter_bitmask.Share();
                    }
                    packed_work.has_filter_surviving_count = work_table.has_filter_surviving_count;
                    packed_work.filter_surviving_count = work_table.filter_surviving_count;
                    packed_work.columns.reserve(work_table.columns.size() + 2u);
                    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
                        packed_work.columns.push_back(ShareColumn(work_table.columns[c]));
                    }
                    const uint32_t hi_idx = static_cast<uint32_t>(packed_work.columns.size());
                    packed_work.columns.push_back(std::move(hi_col));
                    const uint32_t lo_idx = static_cast<uint32_t>(packed_work.columns.size());
                    packed_work.columns.push_back(std::move(lo_col));

                    std::vector<TenzzaAggKeySpec> packed_kspecs(2u);
                    std::memset(&packed_kspecs[0], 0, 2u * sizeof(TenzzaAggKeySpec));
                    packed_kspecs[0].col_idx = hi_idx;
                    packed_kspecs[1].col_idx = lo_idx;

                    std::vector<DeviceColumn> packed_out_keys;
                    RunGroupedAggWithRetry(state, packed_work, packed_kspecs, agg_specs,
                                           out_agg_types, out_agg_dtypes, out_agg_vcaps,
                                           eff_agg_variant_hint, false, &eff_opts, d_rep_row_ids,
                                           packed_out_keys, out_agg_cols, res_desc, nullptr,
                                           nullptr, nullptr, vt_unsup_ptr);
                    if (!vt_unsupported) {
                        out_key_cols.clear();
                        if (res_desc.out_num_groups == 0ULL) {
                            out_key_cols.push_back(AllocateDeviceColumn(
                                work_table.columns[orig_kcol].logical_type, TENZZA_DTYPE_VARCHAR,
                                0ULL, 0ULL, true, state.device_id));
                        } else {
                            out_key_cols.push_back(GatherColumn(
                                work_table.columns[orig_kcol], d_rep_row_ids.As<int32_t>(),
                                res_desc.out_num_groups, false, state.device_id));
                        }
                        short_str_key_ran = true;
                    }
                }
            }

            if (!bitmask_ran && !short_str_key_ran) {
                RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                                       out_agg_dtypes, out_agg_vcaps, eff_agg_variant_hint, true,
                                       &agg_run_opts, d_rep_row_ids, out_key_cols, out_agg_cols,
                                       res_desc, nullptr, nullptr, nullptr, vt_unsup_ptr);
            }
        }

        if (vt_unsupported) {
            continue;
        }
        break;
    }
    } catch (const FlatVarcharOverflowException &) {
        work_table = DeviceTable();
        d_rep_row_ids.Reset();
        out_key_cols.clear();
        out_agg_cols.clear();
        std::vector<const ExecNode *> no_projs;
        DeviceTable chunked_out;
        if (input.row_count > 65536ULL &&
            TryExecuteChunkedVarcharAggWithLimitOpts(state, node, no_projs, input, override_opts,
                                                     chunked_out)) {
            if (captured_work_out != nullptr) captured_work_out->valid = false;
            return chunked_out;
        }
        throw;
    }

    DeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0; k < out_key_cols.size(); ++k) {
        DeviceColumn kcol = std::move(out_key_cols[k]);
        if (k < lifted_dict_restore.size() && lifted_dict_restore[k].active) {
            const bool emit_dict_out =
                (k < 64u) && ((node.opt_dict_output_mask & (1ULL << k)) != 0ULL);
            kcol = emit_dict_out
                       ? WrapLiftedDictKeyAsTransientDictOnGpu(
                             state, std::move(kcol), lifted_dict_restore[k],
                             res_desc.out_num_groups)
                       : RestoreLiftedDictKeyColumnOnGpu(state, std::move(kcol),
                                                         lifted_dict_restore[k],
                                                         res_desc.out_num_groups);
        } else if (k < narrowed_key_restore.size() && narrowed_key_restore[k] != 0u &&
                   k < node.output_types.size()) {
            if (k < narrowed_key_strftime_fmt.size() && !narrowed_key_strftime_fmt[k].empty()) {
                kcol = RestoreStrftimeKeyColumnOnGpu(state, kcol, narrowed_key_strftime_fmt[k],
                                                     node.output_types[k]);
            } else {
                TenzzaDType target_kdt = kcol.dtype;
                TryMapLogicalTypeToBridgeDType(node.output_types[k], target_kdt);
                if (kcol.dtype != target_kdt) {
                    kcol = CastColumnOnGpu(state, kcol, node.output_types[k]);
                } else {
                    kcol.logical_type = node.output_types[k];
                }
            }
        }
        out.columns.push_back(std::move(kcol));
    }
    if (!synthetic_count) {
        for (size_t a = 0; a < out_agg_cols.size(); ++a) {
            DeviceColumn col = std::move(out_agg_cols[a]);
            if (items[a].decimal_post_scale > 0u) {
                col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            }
            TenzzaDType target_dt = col.dtype;
            TryMapLogicalTypeToBridgeDType(items[a].return_type, target_dt);
            if (col.dtype != target_dt) {
                col = CastColumnOnGpu(state, col, items[a].return_type);
            } else {
                col.logical_type = items[a].return_type;
            }
            out.columns.push_back(std::move(col));
        }
    }
    if (defer_dict_topk) {
        out = ApplyDeferredDictTopKOnGpu(state, std::move(out), node, eff_opts, num_keys, num_aggs);
    }
    if (captured_work_out != nullptr) {
        if (any_val_transform || any_narrowed_group_key || any_dict_lifted_key) {
            captured_work_out->valid = false;
        } else {
            captured_work_out->work_table = std::move(work_table);
            captured_work_out->items = std::move(items);
            captured_work_out->valid = true;
        }
    }
    return out;
}

} // namespace ops_detail

DeviceTable ExecuteAggregateNode(ExecRuntimeState &state, const ExecNode &node) {
    return ExecuteAggregateNodeImpl(state, node, nullptr);
}

DeviceTable ExecuteAggregateNodeOnTable(ExecRuntimeState &state, const ExecNode &node,
                                           DeviceTable input) {
    return ExecuteAggregateNodeImpl(state, node, nullptr, nullptr, &input);
}

} // namespace tenzza
} // namespace duckdb
