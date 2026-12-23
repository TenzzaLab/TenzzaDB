// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for bit-exact DuckDB 1.3.0 HLL (APPROX_COUNT_DISTINCT),
// PRODUCT, ENTROPY, native create_sort_key ordered ARG_MIN/ARG_MAX, ordered
// ANY_VALUE/ARBITRARY/FIRST/LAST, ordered MODE / WITHIN GROUP, and non-DOUBLE
// multi-point QUANTILE_CONT (DECIMAL, DATE, TIMESTAMP, FLOAT, HUGEINT).
// Strict -std=c++11.

#include "executor/ops_agg_hll_ext.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_relational_ext.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/create_sort_key.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

bool TryMatchCreateSortKeyArg(const Expression &expr, std::vector<CreateSortKeyItem> &out_items) {
    out_items.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (StringUtil::Lower(fn.function.name) != "create_sort_key") {
        return false;
    }
    if (fn.children.size() < 2u || (fn.children.size() & 1u) != 0u) {
        return false;
    }
    const size_t num_keys = fn.children.size() / 2u;
    if (num_keys + 1u > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
        return false;
    }
    out_items.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression *key_expr = fn.children[2u * k].get();
        const Expression *mod_expr = fn.children[2u * k + 1u].get();
        if (!key_expr || !mod_expr) {
            out_items.clear();
            return false;
        }
        if (!ResolveColumnType(key_expr->return_type).Supported()) {
            out_items.clear();
            return false;
        }
        if (mod_expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
            mod_expr->return_type.id() != LogicalTypeId::VARCHAR) {
            out_items.clear();
            return false;
        }
        const BoundConstantExpression &mc = mod_expr->Cast<BoundConstantExpression>();
        if (mc.value.IsNull()) {
            out_items.clear();
            return false;
        }
        OrderModifiers mods(OrderType::ASCENDING, OrderByNullType::NULLS_LAST);
        try {
            mods = OrderModifiers::Parse(StringValue::Get(mc.value));
        } catch (...) {
            out_items.clear();
            return false;
        }
        out_items.push_back(CreateSortKeyItem(
            key_expr, mods.order_type == OrderType::DESCENDING,
            mods.null_type == OrderByNullType::NULLS_FIRST));
    }
    return !out_items.empty();
}

bool IsSupportedHllInputType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::SQLNULL:
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIME_TZ:
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::BLOB:
    case LogicalTypeId::UUID:
        return true;
    case LogicalTypeId::VARCHAR:
        return StringType::GetCollation(type).empty();
    default:
        return false;
    }
}

bool IsNonDoubleMultiQuantileCont(const BoundAggregateExpression &ba) {
    const std::string lname = StringUtil::Lower(ba.function.name);
    if (lname != "quantile_cont" || ba.return_type.id() != LogicalTypeId::LIST ||
        ba.children.empty() || !ba.children[0]) {
        return false;
    }
    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    const LogicalTypeId in_id = ba.children[0]->return_type.id();
    return child_ret.id() != LogicalTypeId::DOUBLE || in_id == LogicalTypeId::DECIMAL ||
           in_id == LogicalTypeId::DATE || in_id == LogicalTypeId::TIMESTAMP ||
           in_id == LogicalTypeId::TIMESTAMP_SEC || in_id == LogicalTypeId::TIMESTAMP_MS ||
           in_id == LogicalTypeId::TIMESTAMP_NS || in_id == LogicalTypeId::TIMESTAMP_TZ ||
           in_id == LogicalTypeId::TIME || in_id == LogicalTypeId::FLOAT ||
           in_id == LogicalTypeId::HUGEINT;
}

bool IsZeroOnEmptyAggregate(const BoundAggregateExpression &ba) {
    const std::string lname = StringUtil::Lower(ba.function.name);
    return lname == "count" || lname == "count_star" || lname == "approx_count_distinct" ||
           lname == "hll" || lname == "entropy" || lname == "regr_count";
}

DeviceColumn MakeEmptyAggDefaultColumnOnGpu(ExecRuntimeState &state,
                                            const BoundAggregateExpression &ba,
                                            uint64_t row_count) {
    const std::string lname = StringUtil::Lower(ba.function.name);
    if (lname == "count" || lname == "count_star" || lname == "approx_count_distinct" ||
        lname == "hll") {
        return MakeConstantColumnOnGpu(Value::BIGINT(0LL), ba.return_type, row_count,
                                       state.device_id);
    }
    if (lname == "regr_count") {
        return MakeConstantColumnOnGpu(Value::UINTEGER(0u), ba.return_type, row_count,
                                       state.device_id);
    }
    if (lname == "entropy") {
        return MakeConstantColumnOnGpu(Value::DOUBLE(0.0), ba.return_type, row_count,
                                       state.device_id);
    }
    return MakeAllNullColumnOnGpu(ba.return_type, row_count, state.device_id);
}

bool IsHllExtAggregate(const BoundAggregateExpression &ba) {
    if (IsRelationalExtAggregate(ba)) {
        return true;
    }
    const std::string lname = StringUtil::Lower(ba.function.name);
    if (lname == "approx_count_distinct" || lname == "hll") {
        return true;
    }
    if (lname == "product" || lname == "entropy") {
        return !ba.IsDistinct();
    }
    if ((lname == "arg_min" || lname == "argmin" || lname == "min_by" ||
         lname == "arg_max" || lname == "argmax" || lname == "max_by" ||
         lname == "arg_min_null" || lname == "arg_max_null") &&
        ba.children.size() == 2u && ba.children[1]) {
        std::vector<CreateSortKeyItem> items;
        if (TryMatchCreateSortKeyArg(*ba.children[1], items)) {
            return true;
        }
    }
    if ((lname == "any_value" || lname == "arbitrary" || lname == "first" || lname == "last") &&
        ba.order_bys && !ba.order_bys->orders.empty()) {
        return true;
    }
    if (!ba.IsDistinct() && lname == "mode" && ba.order_bys && !ba.order_bys->orders.empty()) {
        return true;
    }
    if (!ba.IsDistinct() && IsNonDoubleMultiQuantileCont(ba)) {
        return true;
    }
    return false;
}

namespace {

inline void InitHllExprInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0,
                             uint8_t s1, uint8_t dtype, int64_t imm_i64 = 0LL) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.result_type = dtype;
    ins.imm_i64 = imm_i64;
}

inline uint32_t EncodeSortFlags(bool desc, bool nulls_first) {
    uint32_t f = desc ? static_cast<uint32_t>(TENZZA_ORDER_DESC)
                      : static_cast<uint32_t>(TENZZA_ORDER_ASC);
    f |= nulls_first ? static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST)
                     : static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
    return f;
}

DeviceColumn MakeArangeI32ColOnGpu(ExecRuntimeState &state, uint64_t count) {
    DeviceColumn out;
    out.logical_type = LogicalType::INTEGER;
    out.dtype = TENZZA_DTYPE_I32;
    out.row_count = count;
    out.byte_count = count * sizeof(int32_t);
    out.has_nulls = false;
    out.device_id = state.device_id;
    if (count > 0ULL) {
        out.data = MakeArangeI32OnGpu(0LL, count, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }
    return out;
}

DeviceColumn CoalesceNullToNegOneI32(ExecRuntimeState &state, const DeviceColumn &col) {
    if (!col.has_nulls) {
        return ShareColumn(col);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_I32;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    InitHllExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    InitHllExprInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
    InitHllExprInstr(prog.instructions[2], TENZZA_EOP_COALESCE, 2u, 0u, 1u, TENZZA_DTYPE_I32);
    DeviceColumn out = RunCompiledProgramOnGpu(
        state, prog, std::vector<const DeviceColumn *>(1u, &col), LogicalType::INTEGER);
    out.has_nulls = false;
    return out;
}

DeviceColumn TruncF64ToNarrowDecimalHll(ExecRuntimeState &state, const DeviceColumn &src_f64,
                                        const LogicalType &decimal_type) {
    TenzzaDType target_dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(decimal_type, target_dt)) {
        throw NotImplementedException("Unsupported DECIMAL quantile_cont type: " +
                                      decimal_type.ToString());
    }
    if (src_f64.row_count == 0ULL) {
        return AllocateDeviceColumn(decimal_type, target_dt, 0ULL, 0ULL, true, state.device_id);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = static_cast<uint8_t>(target_dt);
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    InitHllExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    InitHllExprInstr(prog.instructions[1], TENZZA_EOP_TRUNC, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    InitHllExprInstr(prog.instructions[2], TENZZA_EOP_CAST, 2u, 1u, 0u,
                     static_cast<uint8_t>(target_dt));
    DeviceColumn out = RunCompiledProgramOnGpu(
        state, prog, std::vector<const DeviceColumn *>(1u, &src_f64), decimal_type);
    out.logical_type = decimal_type;
    return out;
}

// Re-narrows TenzzaDB's widened I64 storage of DECIMAL(1..9, s) back to DuckDB 1.3.0's
// exact physical INT16 / INT32 representation without decimal rescaling, ensuring 100%
// bit-exact MurmurHash64 parity for negative and positive DECIMAL values.
DeviceColumn PrepareHllInputColumn(ExecRuntimeState &state, const DeviceColumn &raw_col) {
    if (raw_col.logical_type.id() == LogicalTypeId::INTERVAL) {
        return MakeTemporalComparisonKey(state, raw_col);
    }
    if (raw_col.logical_type.id() == LogicalTypeId::DECIMAL) {
        const uint8_t width = DecimalType::GetWidth(raw_col.logical_type);
        if (width <= 9u) {
            DeviceColumn flat = ShareColumn(raw_col);
            if (flat.IsStoreRef() || flat.IsTransientDict()) {
                EnsureFlatOnGpu(flat, state.device_id);
            }
            DeviceColumn as_i64 = ShareColumn(flat);
            as_i64.logical_type = LogicalType::BIGINT;
            const LogicalType narrow_t =
                (width <= 4u) ? LogicalType::SMALLINT : LogicalType::INTEGER;
            return CastColumnOnGpu(state, as_i64, narrow_t);
        }
    }
    DeviceColumn out = ShareColumn(raw_col);
    if (out.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || out.IsIndexedStoreRef() ||
        out.IsTransientDict()) {
        EnsureFlatOnGpu(out, state.device_id);
    }
    return out;
}

DeviceColumn PrepareEntropyInputColumn(ExecRuntimeState &state, const DeviceColumn &raw_col) {
    if (raw_col.IsNativeNested()) {
        return EncodeNativeNestedSortKeyOnGpu(raw_col, state.device_id);
    }
    if (raw_col.logical_type.id() == LogicalTypeId::INTERVAL ||
        raw_col.logical_type.id() == LogicalTypeId::TIME_TZ) {
        return MakeTemporalComparisonKey(state, raw_col);
    }
    DeviceColumn out = ShareColumn(raw_col);
    if (out.IsIndexedStoreRef() && !out.CanUseIndexedFlexStr()) {
        EnsureFlatOnGpu(out, state.device_id);
    }
    return out;
}

DeviceColumn PrepareSortKeyColumnForOrderedAgg(ExecRuntimeState &state,
                                               const DeviceColumn &raw_col) {
    if (raw_col.IsNativeNested()) {
        return EncodeNativeNestedSortKeyOnGpu(raw_col, state.device_id);
    }
    if (raw_col.logical_type.id() == LogicalTypeId::INTERVAL ||
        raw_col.logical_type.id() == LogicalTypeId::TIME_TZ) {
        return MakeTemporalComparisonKey(state, raw_col);
    }
    DeviceColumn out = ShareColumn(raw_col);
    if (out.IsStoreRef() || out.IsTransientDict()) {
        EnsureFlatOnGpu(out, state.device_id);
    }
    return out;
}

bool EvalFilterBitmask(ExecRuntimeState &state, const DeviceTable &input, const Expression &filter,
                       DeviceBuffer &mask_out) {
    CheckNonBinaryCollationOrThrow(filter);
    DeviceColumn fcol = EvaluateExprOnGpu(state, input, filter, ExprLoweringSite::AGG_FILTER);
    if (fcol.dtype != TENZZA_DTYPE_BOOL) {
        fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
    }
    if (fcol.IsStoreRef() || fcol.IsTransientDict()) {
        EnsureFlatOnGpu(fcol, state.device_id);
    }
    mask_out = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
    return true;
}

// Invokes `tenzza_agg_eval_ext` for a single scalar-output op (`APPROX_COUNT_DISTINCT`,
// `PRODUCT`, `ENTROPY`, or fixed-width `ARG_MIN/MAX[_NULL]`) grouped by 0-based `dense_gid`
// (or ungrouped) and aligns output onto `[0 .. total_groups - 1]`.
DeviceColumn EvalSingleScalarExtOpOnGpu(ExecRuntimeState &state, const DeviceColumn &dense_gid,
                                        uint64_t total_groups, bool is_ungrouped,
                                        TenzzaAggOpKind agg_op, const DeviceColumn &val_col,
                                        const DeviceColumn *ord_col_or_null,
                                        const uint64_t *filter_bits_or_null,
                                        const LogicalType &out_ltype, TenzzaDType out_dtype,
                                        bool fill_zero_if_missing, const std::string &variant_tag) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt()) {
        throw NotImplementedException("tenzza_agg_eval_ext unavailable in libtenzza_engine");
    }

    const uint64_t num_rows = val_col.row_count;
    DeviceColumn gid_mat;
    DeviceColumn val_mat = ShareColumn(val_col);
    if (val_mat.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || val_mat.IsIndexedStoreRef() ||
        val_mat.IsTransientDict()) {
        EnsureFlatOnGpu(val_mat, state.device_id);
    }
    DeviceColumn ord_mat;
    if (ord_col_or_null != nullptr) {
        ord_mat = ShareColumn(*ord_col_or_null);
        if (ord_mat.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || ord_mat.IsIndexedStoreRef() ||
            ord_mat.IsTransientDict()) {
            EnsureFlatOnGpu(ord_mat, state.device_id);
        }
    }
    std::vector<TenzzaColumnView> work_views;
    work_views.reserve(3u);
    uint32_t key_col_idx = 0u;
    if (!is_ungrouped) {
        gid_mat = ShareColumn(dense_gid);
        if (gid_mat.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || gid_mat.IsIndexedStoreRef() ||
            gid_mat.IsTransientDict()) {
            EnsureFlatOnGpu(gid_mat, state.device_id);
        }
        work_views.push_back(gid_mat.MakeView());
    }
    const uint32_t val_col_idx = static_cast<uint32_t>(work_views.size());
    work_views.push_back(val_mat.MakeViewAllowIndexed());
    uint32_t ord_col_idx = 0u;
    if (ord_col_or_null != nullptr) {
        ord_col_idx = static_cast<uint32_t>(work_views.size());
        work_views.push_back(ord_mat.MakeViewAllowIndexed());
    }

    TenzzaTableDesc tdesc;
    std::memset(&tdesc, 0, sizeof(tdesc));
    tdesc.num_cols = static_cast<uint32_t>(work_views.size());
    tdesc.row_count = num_rows;
    tdesc.cols = work_views.data();

    TenzzaAggKeySpec kspec;
    std::memset(&kspec, 0, sizeof(kspec));
    kspec.col_idx = key_col_idx;

    TenzzaAggSpec aspec;
    std::memset(&aspec, 0, sizeof(aspec));
    aspec.agg_op = static_cast<int32_t>(agg_op);
    aspec.value_col_idx = val_col_idx;
    if (filter_bits_or_null != nullptr) {
        aspec.has_filter_mask = 1u;
        aspec.d_filter_bitmask_or_null = filter_bits_or_null;
    }

    TenzzaAggExtSpec espec;
    std::memset(&espec, 0, sizeof(espec));
    espec.order_col_idx = ord_col_idx;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = is_ungrouped ? 0u : 1u;
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.ndv_hint = total_groups;
    plan.keys = is_ungrouped ? nullptr : &kspec;
    plan.aggs = &aspec;

    uint64_t cap = is_ungrouped ? 1ULL : std::max<uint64_t>(1ULL, total_groups);
    for (int attempt = 0; attempt < 8; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceColumn sub_gid;
        TenzzaColumnView out_k;
        std::memset(&out_k, 0, sizeof(out_k));
        if (!is_ungrouped) {
            sub_gid = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true,
                                           state.device_id);
            out_k = sub_gid.MakeMutableView();
        }
        DeviceColumn sub_val =
            AllocateDeviceColumn(out_ltype, out_dtype, cap, 0ULL, true, state.device_id);
        TenzzaColumnView out_a = sub_val.MakeMutableView();

        TenzzaAggResultDesc res;
        std::memset(&res, 0, sizeof(res));
        res.capacity_groups = cap;
        res.out_key_cols = is_ungrouped ? nullptr : &out_k;
        res.out_agg_cols = &out_a;

        const int32_t rc = api.agg_eval_ext(&tdesc, &plan, &espec, &res, state.device_id);
        if (rc == TENZZA_ERR_CANCELLED) {
            throw InterruptException();
        }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && res.out_num_groups > cap) {
            cap = res.out_num_groups;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_OVERFLOW) {
            throw OutOfRangeException("GPU extended aggregate out of range for " + variant_tag);
        }
        if (rc != TENZZA_AGG_OK) {
            throw NotImplementedException("GPU tenzza_agg_eval_ext failed for " + variant_tag +
                                          " (status=" + std::to_string(rc) + ")");
        }
        state.RecordVariant(variant_tag, "grouped_agg_ext");
        state.RecordKernelLaunch(1ULL);

        sub_val.row_count = res.out_num_groups;
        sub_val.has_nulls = (out_a.has_nulls != 0u);
        if (is_ungrouped) {
            if (sub_val.logical_type != out_ltype) {
                sub_val = CastColumnOnGpu(state, sub_val, out_ltype);
            }
            return sub_val;
        }
        sub_gid.row_count = res.out_num_groups;
        sub_gid.has_nulls = (out_k.has_nulls != 0u);
        return AlignColumnByDenseGroupIdOnGpu(state, sub_gid, sub_val, total_groups, out_ltype,
                                              fill_zero_if_missing);
    }
    throw NotImplementedException("GPU tenzza_agg_eval_ext exceeded resize attempts for " +
                                  variant_tag);
}

// Executes ordered `ANY_VALUE`/`ARBITRARY`/`FIRST`/`LAST` and `ARG_MIN/MAX[_NULL]` with
// `create_sort_key(...)` (1 or more sort keys, with or without DISTINCT / FILTER / NULLs).
DeviceColumn RunOrderedArgPickOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const DeviceColumn &dense_gid, uint64_t total_groups,
                                    bool is_ungrouped, const BoundAggregateExpression &ba,
                                    const std::vector<CreateSortKeyItem> &raw_sort_items,
                                    bool flip_direction, bool pick_last, bool keep_null_x) {
    if (ba.children.empty() || !ba.children[0]) {
        throw InternalException("Ordered aggregate missing value child expression");
    }
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    // Build effective sort items (flipping ASC/DESC and NULLS FIRST/LAST for ARG_MAX/LAST).
    std::vector<CreateSortKeyItem> eff_items;
    eff_items.reserve(raw_sort_items.size());
    for (size_t i = 0u; i < raw_sort_items.size(); ++i) {
        CreateSortKeyItem it = raw_sort_items[i];
        if (flip_direction) {
            it.desc = !it.desc;
            it.nulls_first = !it.nulls_first;
        }
        eff_items.push_back(it);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);

    std::vector<DeviceColumn> ord_cols;
    ord_cols.reserve(eff_items.size());
    for (size_t i = 0u; i < eff_items.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*eff_items[i].expr);
        ord_cols.push_back(
            EvaluateExprOnGpu(state, input, *eff_items[i].expr, ExprLoweringSite::AGG_INPUT));
    }

    // O(N) zero-sort fast path: 1 non-null non-nested fixed-output sort key, non-DISTINCT.
    // Skip for pick_last (`LAST(x ORDER BY ...)`) so tied ORDER BY keys return the exact LAST row.
    if (!pick_last && eff_items.size() == 1u && !ba.IsDistinct() && !ord_cols[0].has_nulls &&
        !ord_cols[0].IsNativeNested() && !val_col.IsNativeNested() &&
        val_col.dtype != TENZZA_DTYPE_VARCHAR &&
        ord_cols[0].logical_type.id() != LogicalTypeId::INTERVAL &&
        ord_cols[0].logical_type.id() != LogicalTypeId::TIME_TZ) {
        TenzzaDType out_dt = TENZZA_DTYPE_I64;
        if (TryMapLogicalTypeToBridgeDType(ba.return_type, out_dt) &&
            out_dt == val_col.dtype) {
            DeviceBuffer fmask;
            const uint64_t *fmask_ptr = nullptr;
            if (ba.filter != nullptr) {
                EvalFilterBitmask(state, input, *ba.filter, fmask);
                fmask_ptr = fmask.As<uint64_t>();
            }
            const TenzzaAggOpKind op =
                eff_items[0].desc
                    ? (keep_null_x ? TENZZA_AGG_OP_ARG_MAX_NULL : TENZZA_AGG_OP_ARG_MAX)
                    : (keep_null_x ? TENZZA_AGG_OP_ARG_MIN_NULL : TENZZA_AGG_OP_ARG_MIN);
            DeviceColumn vflat = ShareColumn(val_col);
            if (vflat.IsIndexedStoreRef() && !vflat.CanUseIndexedFlexStr()) {
                EnsureFlatOnGpu(vflat, state.device_id);
            }
            DeviceColumn oflat = ShareColumn(ord_cols[0]);
            if (oflat.IsIndexedStoreRef() && !oflat.CanUseIndexedFlexStr()) {
                EnsureFlatOnGpu(oflat, state.device_id);
            }
            return EvalSingleScalarExtOpOnGpu(
                state, dense_gid, total_groups, is_ungrouped, op, vflat, &oflat, fmask_ptr,
                ba.return_type, out_dt, /*fill_zero_if_missing=*/false, "agg.ordered_arg_fast");
        }
    }

    // General GPU sort + first-row gather path: handles nullable sort keys, multi-key
    // create_sort_key, DISTINCT, VARCHAR/DECIMAL/I128/temporal/nested values, and FILTER.
    DeviceColumn gid_cur = ShareColumn(dense_gid);
    uint64_t cur_rows = input.row_count;
    const PrimitivesApiTable &papi = GetPrimitivesApi();

    auto compact_all = [&](const DeviceBuffer &d_ids, uint64_t next_rows) {
        gid_cur = GatherColumn(gid_cur, d_ids.As<int32_t>(), next_rows, false, state.device_id);
        val_col = GatherColumn(val_col, d_ids.As<int32_t>(), next_rows, false, state.device_id);
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            ord_cols[k] =
                GatherColumn(ord_cols[k], d_ids.As<int32_t>(), next_rows, false, state.device_id);
        }
        cur_rows = next_rows;
    };

    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        if (fcol.IsStoreRef() || fcol.IsTransientDict()) {
            EnsureFlatOnGpu(fcol, state.device_id);
        }
        DeviceBuffer d_ids(std::max<uint64_t>(1ULL, cur_rows) * sizeof(uint32_t), state.device_id);
        uint64_t next_n = 0ULL;
        CheckPrimStatus(
            papi.select_nonzero(fcol.data.As<uint8_t>(),
                                fcol.has_nulls ? fcol.valid_bits.As<uint64_t>() : nullptr, cur_rows,
                                d_ids.As<uint32_t>(), &next_n, state.device_id),
            "RunOrderedArgPickOnGpu:filter");
        state.RecordKernelLaunch(1ULL);
        if (next_n == 0ULL) {
            return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
        }
        if (next_n < cur_rows) {
            compact_all(d_ids, next_n);
        }
    }

    if (!keep_null_x && val_col.has_nulls) {
        if (!val_col.IsNativeNested() && (val_col.IsStoreRef() || val_col.IsTransientDict())) {
            EnsureFlatOnGpu(val_col, state.device_id);
        }
        if (val_col.has_nulls && !val_col.valid_bits.Empty()) {
            DeviceBuffer d_ids(std::max<uint64_t>(1ULL, cur_rows) * sizeof(uint32_t),
                               state.device_id);
            uint64_t next_n = 0ULL;
            CheckPrimStatus(
                papi.select_nonzero(nullptr, val_col.valid_bits.As<uint64_t>(), cur_rows,
                                    d_ids.As<uint32_t>(), &next_n, state.device_id),
                "RunOrderedArgPickOnGpu:notnull_val");
            state.RecordKernelLaunch(1ULL);
            if (next_n == 0ULL) {
                return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
            }
            if (next_n < cur_rows) {
                compact_all(d_ids, next_n);
            }
            val_col.has_nulls = false;
        }
    }

    if (ba.IsDistinct()) {
        std::vector<DeviceColumn> dedup_keys;
        dedup_keys.reserve((is_ungrouped ? 0u : 1u) + 1u + ord_cols.size());
        if (!is_ungrouped) {
            dedup_keys.push_back(ShareColumn(gid_cur));
        }
        dedup_keys.push_back(ShareColumn(val_col));
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            dedup_keys.push_back(ShareColumn(ord_cols[k]));
        }
        DeviceBuffer d_rep;
        uint64_t dedup_n = 0ULL;
        if (!RunRepRowDedupOnGpu(state, dedup_keys, cur_rows, d_rep, dedup_n)) {
            throw NotImplementedException("GPU deduplication failed for ordered DISTINCT agg");
        }
        if (dedup_n == 0ULL) {
            return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
        }
        if (dedup_n < cur_rows) {
            compact_all(d_rep, dedup_n);
        }
    }

    // Sort surviving rows by ([dense_gid ASC], eff_items[0..K-1]).
    std::vector<DeviceColumn> sort_cols;
    std::vector<TenzzaColumnView> sort_views;
    std::vector<TenzzaSortKeySpec> sort_specs;
    const size_t total_sort_keys = (is_ungrouped ? 0u : 1u) + ord_cols.size();
    if (!is_ungrouped) {
        DeviceColumn gflat = ShareColumn(gid_cur);
        EnsureFlatOnGpu(gflat, state.device_id);
        sort_cols.push_back(std::move(gflat));
        sort_views.push_back(sort_cols.back().MakeView());
        TenzzaSortKeySpec gs;
        std::memset(&gs, 0, sizeof(gs));
        gs.col_idx = 0u;
        gs.order_flags = EncodeSortFlags(false, true);
        sort_specs.push_back(gs);
    }
    if (total_sort_keys > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
        std::vector<DeviceColumn> prep_ord;
        std::vector<uint32_t> prep_flags;
        prep_ord.reserve(ord_cols.size());
        prep_flags.reserve(ord_cols.size());
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            prep_ord.push_back(PrepareSortKeyColumnForOrderedAgg(state, ord_cols[k]));
            prep_flags.push_back(EncodeSortFlags(eff_items[k].desc, eff_items[k].nulls_first));
        }
        sort_cols.push_back(RankCompositeKeys(state, prep_ord, prep_flags));
        sort_views.push_back(sort_cols.back().MakeView());
        TenzzaSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(sort_cols.size() - 1u);
        ks.order_flags = EncodeSortFlags(false, false);
        sort_specs.push_back(ks);
    } else {
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            sort_cols.push_back(PrepareSortKeyColumnForOrderedAgg(state, ord_cols[k]));
            sort_views.push_back(sort_cols.back().MakeView());
            TenzzaSortKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = static_cast<uint32_t>(sort_cols.size() - 1u);
            ks.order_flags = EncodeSortFlags(eff_items[k].desc, eff_items[k].nulls_first);
            sort_specs.push_back(ks);
        }
    }

    TenzzaTableDesc sort_tbl;
    std::memset(&sort_tbl, 0, sizeof(sort_tbl));
    sort_tbl.num_cols = static_cast<uint32_t>(sort_views.size());
    sort_tbl.row_count = cur_rows;
    sort_tbl.cols = sort_views.data();

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(sort_specs.size());
    splan.stable_tiebreak = 1u;
    splan.keys = sort_specs.data();

    DeviceBuffer d_perm(cur_rows * sizeof(uint32_t), state.device_id);
    uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(sort_tbl, splan, d_perm.As<uint32_t>(), &sorted_n, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (sorted_n == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    DeviceColumn sorted_val =
        GatherColumn(val_col, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    if (!sorted_val.IsNativeNested() &&
        (sorted_val.IsStoreRef() || sorted_val.IsTransientDict())) {
        EnsureFlatOnGpu(sorted_val, state.device_id);
    }

    state.RecordVariant("agg.ordered_arg_sort", "grouped_agg_ext");
    if (is_ungrouped) {
        if (sorted_n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw NotImplementedException("Ordered aggregate exceeds signed row-id capacity");
        }
        const int32_t pick_pos = pick_last ? static_cast<int32_t>(sorted_n - 1ULL) : 0;
        DeviceColumn pick_idx = MakeConstantColumnOnGpu(
            Value::INTEGER(pick_pos), LogicalType::INTEGER, 1ULL, state.device_id);
        DeviceColumn one =
            GatherColumn(sorted_val, pick_idx.data.As<int32_t>(), 1ULL, false, state.device_id);
        if (one.logical_type != ba.return_type) {
            one = CastColumnOnGpu(state, one, ba.return_type);
        }
        return one;
    }

    DeviceColumn sorted_gid =
        GatherColumn(gid_cur, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    DeviceColumn arange_i32 = MakeArangeI32ColOnGpu(state, sorted_n);
    DeviceColumn win_idx = EvalSingleScalarExtOpOnGpu(
        state, sorted_gid, total_groups, /*is_ungrouped=*/false,
        pick_last ? TENZZA_AGG_OP_MAX : TENZZA_AGG_OP_MIN, arange_i32,
        nullptr, nullptr, LogicalType::INTEGER, TENZZA_DTYPE_I32, /*fill_zero_if_missing=*/false,
        pick_last ? "agg.ordered_arg_last_idx" : "agg.ordered_arg_first_idx");
    win_idx = CoalesceNullToNegOneI32(state, win_idx);
    EnsureFlatOnGpu(win_idx, state.device_id);
    DeviceColumn out = GatherColumn(sorted_val, win_idx.data.As<int32_t>(), total_groups,
                                    /*allow_negative_null=*/true, state.device_id);
    if (out.logical_type != ba.return_type) {
        out = CastColumnOnGpu(state, out, ba.return_type);
    }
    return out;
}

// Executes `MODE(x ORDER BY ...)` and `MODE() WITHIN GROUP (ORDER BY x)` with exact
// DuckDB 1.3.0 tie-breaking via GPU pre-sort + `tenzza_agg_multi_quantile_mode_eval`.
DeviceColumn RunOrderedModeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                 const DeviceColumn &dense_gid, uint64_t total_groups,
                                 bool is_ungrouped, const BoundAggregateExpression &ba) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggMultiQuantileMode()) {
        throw NotImplementedException(
            "tenzza_agg_multi_quantile_mode_eval unavailable in libtenzza_engine");
    }
    if (ba.children.empty() || !ba.children[0]) {
        throw InternalException("Ordered MODE missing value child expression");
    }
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    // For MODE(DISTINCT x ORDER BY ...), every distinct value has frequency 1, so picking
    // the first non-NULL value in ORDER BY order is mathematically identical to MODE!
    if (ba.IsDistinct()) {
        std::vector<CreateSortKeyItem> items;
        items.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            items.push_back(CreateSortKeyItem(ob.expression.get(),
                                              ob.type == OrderType::DESCENDING,
                                              ob.null_order == OrderByNullType::NULLS_FIRST));
        }
        return RunOrderedArgPickOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba,
                                      items, /*flip_direction=*/false, /*pick_last=*/false,
                                      /*keep_null_x=*/false);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    std::vector<DeviceColumn> ord_cols;
    std::vector<uint32_t> ord_flags;
    ord_cols.reserve(ba.order_bys->orders.size());
    ord_flags.reserve(ba.order_bys->orders.size());
    for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
        const BoundOrderByNode &ob = ba.order_bys->orders[o];
        CheckNonBinaryCollationOrThrow(*ob.expression);
        ord_cols.push_back(
            EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::PROJECTION));
        ord_flags.push_back(EncodeSortFlags(ob.type == OrderType::DESCENDING,
                                            ob.null_order == OrderByNullType::NULLS_FIRST));
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid);
    uint64_t cur_rows = input.row_count;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    auto compact_all = [&](const DeviceBuffer &d_ids, uint64_t next_rows) {
        gid_cur = GatherColumn(gid_cur, d_ids.As<int32_t>(), next_rows, false, state.device_id);
        val_col = GatherColumn(val_col, d_ids.As<int32_t>(), next_rows, false, state.device_id);
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            ord_cols[k] =
                GatherColumn(ord_cols[k], d_ids.As<int32_t>(), next_rows, false, state.device_id);
        }
        cur_rows = next_rows;
    };

    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        if (fcol.IsStoreRef() || fcol.IsTransientDict()) {
            EnsureFlatOnGpu(fcol, state.device_id);
        }
        DeviceBuffer d_ids(std::max<uint64_t>(1ULL, cur_rows) * sizeof(uint32_t), state.device_id);
        uint64_t next_n = 0ULL;
        CheckPrimStatus(
            papi.select_nonzero(fcol.data.As<uint8_t>(),
                                fcol.has_nulls ? fcol.valid_bits.As<uint64_t>() : nullptr, cur_rows,
                                d_ids.As<uint32_t>(), &next_n, state.device_id),
            "RunOrderedModeOnGpu:filter");
        state.RecordKernelLaunch(1ULL);
        if (next_n == 0ULL) {
            return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
        }
        if (next_n < cur_rows) {
            compact_all(d_ids, next_n);
        }
    }

    // Pre-sort surviving rows by `ba.order_bys` so `ModeSegmentedArgmaxKernel`'s smallest-row-id
    // tie-breaker matches DuckDB 1.3.0's exact ordered MODE / WITHIN GROUP semantics.
    std::vector<DeviceColumn> sort_cols;
    std::vector<TenzzaColumnView> sort_views;
    std::vector<TenzzaSortKeySpec> sort_specs;
    if (ord_cols.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
        std::vector<DeviceColumn> prep_ord;
        prep_ord.reserve(ord_cols.size());
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            prep_ord.push_back(PrepareSortKeyColumnForOrderedAgg(state, ord_cols[k]));
        }
        sort_cols.push_back(RankCompositeKeys(state, prep_ord, ord_flags));
        sort_views.push_back(sort_cols.back().MakeView());
        TenzzaSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = 0u;
        ks.order_flags = EncodeSortFlags(false, false);
        sort_specs.push_back(ks);
    } else {
        sort_cols.reserve(ord_cols.size());
        sort_views.reserve(ord_cols.size());
        sort_specs.reserve(ord_cols.size());
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            sort_cols.push_back(PrepareSortKeyColumnForOrderedAgg(state, ord_cols[k]));
            sort_views.push_back(sort_cols.back().MakeView());
            TenzzaSortKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = static_cast<uint32_t>(k);
            ks.order_flags = ord_flags[k];
            sort_specs.push_back(ks);
        }
    }
    TenzzaTableDesc sort_tbl;
    std::memset(&sort_tbl, 0, sizeof(sort_tbl));
    sort_tbl.num_cols = static_cast<uint32_t>(sort_views.size());
    sort_tbl.row_count = cur_rows;
    sort_tbl.cols = sort_views.data();

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(sort_specs.size());
    splan.stable_tiebreak = 1u;
    splan.keys = sort_specs.data();

    DeviceBuffer d_perm(cur_rows * sizeof(uint32_t), state.device_id);
    uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(sort_tbl, splan, d_perm.As<uint32_t>(), &sorted_n, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (sorted_n == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    DeviceColumn sorted_val =
        GatherColumn(val_col, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    if (sorted_val.IsStoreRef() || sorted_val.IsTransientDict()) {
        EnsureFlatOnGpu(sorted_val, state.device_id);
    }
    DeviceColumn sorted_gid_u32;
    if (!is_ungrouped) {
        DeviceColumn sorted_gid =
            GatherColumn(gid_cur, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
        sorted_gid_u32 = CastColumnOnGpu(state, sorted_gid, LogicalType::UINTEGER);
        EnsureFlatOnGpu(sorted_gid_u32, state.device_id);
    }

    const TenzzaColumnView val_view = sorted_val.MakeView();
    TenzzaMultiQuantileModeSpec mspec;
    std::memset(&mspec, 0, sizeof(mspec));
    mspec.row_count = sorted_n;
    mspec.num_groups = total_groups;
    mspec.d_group_ids_or_null = is_ungrouped ? nullptr : sorted_gid_u32.data.As<uint32_t>();
    mspec.d_filter_bits_or_null = nullptr;
    mspec.value_col = &val_view;
    mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_MODE);

    TenzzaColumnView raw_out;
    std::memset(&raw_out, 0, sizeof(raw_out));
    DispatchAggMultiQuantileMode(mspec, raw_out, state.device_id);
    state.RecordVariant("agg.ordered_mode", "grouped_agg_multi_quantile_mode");
    state.RecordKernelLaunch(1ULL);

    DeviceColumn adopted = AdoptNativeNestedColumn(raw_out, ba.return_type, state.device_id,
                                                   api.agg_free_nested_output);
    if (!ba.return_type.IsNested()) {
        TenzzaDType want_dt = adopted.dtype;
        if (TryMapLogicalTypeToBridgeDType(ba.return_type, want_dt) && adopted.dtype != want_dt) {
            adopted = CastColumnOnGpu(state, adopted, ba.return_type);
        } else {
            adopted.logical_type = ba.return_type;
        }
    }
    return adopted;
}

// Executes multi-point `QUANTILE_CONT(DECIMAL/FLOAT/DATE/TIMESTAMP/TIME/HUGEINT, [...])`
// via batched `TENZZA_AGG_OP_QUANTILE_CONT` (1 sort per <=16 quantiles) + GPU list packing.
DeviceColumn RunNonDoubleMultiQuantileContOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                const DeviceColumn &dense_gid,
                                                uint64_t total_groups, bool is_ungrouped,
                                                const BoundAggregateExpression &ba) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt() || !api.HasAggStringList()) {
        throw NotImplementedException(
            "GPU multi-point QUANTILE_CONT requires agg_eval_ext and agg_string_list_eval");
    }
    std::vector<double> qs;
    bool q_desc = false;
    std::string fail_reason;
    if (!TryExtractMultiQuantileParams(ba, qs, q_desc, fail_reason) || qs.empty()) {
        throw NotImplementedException("Unsupported multi-point QUANTILE_CONT params: " +
                                      fail_reason);
    }
    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    if ((val_col.logical_type.id() == LogicalTypeId::DATE ||
         val_col.logical_type.id() == LogicalTypeId::TIMESTAMP_SEC ||
         val_col.logical_type.id() == LogicalTypeId::TIMESTAMP_MS ||
         val_col.logical_type.id() == LogicalTypeId::TIMESTAMP_NS) &&
        child_ret.id() == LogicalTypeId::TIMESTAMP) {
        val_col = CastColumnOnGpu(state, val_col, LogicalType::TIMESTAMP);
    }
    if (val_col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || val_col.IsIndexedStoreRef() ||
        val_col.IsTransientDict()) {
        EnsureFlatOnGpu(val_col, state.device_id);
    }

    DeviceBuffer fmask;
    const uint64_t *fmask_ptr = nullptr;
    if (ba.filter != nullptr) {
        EvalFilterBitmask(state, input, *ba.filter, fmask);
        fmask_ptr = fmask.As<uint64_t>();
    }

    const bool narrow_dec_trunc = (child_ret.id() == LogicalTypeId::DECIMAL &&
                                   DecimalType::GetWidth(child_ret) <= 18u);
    TenzzaDType kernel_dt = TENZZA_DTYPE_F64;
    LogicalType kernel_ltype = LogicalType::DOUBLE;
    if (!narrow_dec_trunc) {
        if (!TryMapLogicalTypeToBridgeDType(child_ret, kernel_dt)) {
            throw NotImplementedException("Unsupported multi-point QUANTILE_CONT child type: " +
                                          child_ret.ToString());
        }
        kernel_ltype = child_ret;
    }

    // Evaluate all Q quantile slices in chunks of up to TENZZA_AGG_MAX_AGGS (16).
    std::vector<DeviceColumn> q_cols;
    q_cols.reserve(qs.size());

    std::vector<TenzzaColumnView> work_views;
    if (!is_ungrouped) {
        work_views.push_back(dense_gid.MakeView());
    }
    const uint32_t val_idx = static_cast<uint32_t>(work_views.size());
    work_views.push_back(val_col.MakeViewAllowIndexed());

    TenzzaTableDesc tdesc;
    std::memset(&tdesc, 0, sizeof(tdesc));
    tdesc.num_cols = static_cast<uint32_t>(work_views.size());
    tdesc.row_count = input.row_count;
    tdesc.cols = work_views.data();

    TenzzaAggKeySpec kspec;
    std::memset(&kspec, 0, sizeof(kspec));
    kspec.col_idx = 0u;

    for (size_t base = 0u; base < qs.size(); base += static_cast<size_t>(TENZZA_AGG_MAX_AGGS)) {
        const size_t chunk =
            std::min<size_t>(qs.size() - base, static_cast<size_t>(TENZZA_AGG_MAX_AGGS));
        std::vector<TenzzaAggSpec> aspecs(chunk);
        std::vector<TenzzaAggExtSpec> especs(chunk);
        for (size_t i = 0u; i < chunk; ++i) {
            std::memset(&aspecs[i], 0, sizeof(TenzzaAggSpec));
            aspecs[i].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_QUANTILE_CONT);
            aspecs[i].value_col_idx = val_idx;
            if (fmask_ptr != nullptr) {
                aspecs[i].has_filter_mask = 1u;
                aspecs[i].d_filter_bitmask_or_null = fmask_ptr;
            }
            std::memset(&especs[i], 0, sizeof(TenzzaAggExtSpec));
            especs[i].quantile_q = qs[base + i];
            especs[i].quantile_desc = q_desc ? 1u : 0u;
        }

        TenzzaAggPlanDesc plan;
        std::memset(&plan, 0, sizeof(plan));
        plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
        plan.num_keys = is_ungrouped ? 0u : 1u;
        plan.num_aggs = static_cast<uint32_t>(chunk);
        plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
        plan.ndv_hint = total_groups;
        plan.keys = is_ungrouped ? nullptr : &kspec;
        plan.aggs = aspecs.data();

        uint64_t cap = is_ungrouped ? 1ULL : std::max<uint64_t>(1ULL, total_groups);
        bool ok = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            CheckQueryCancelled(state.exec_ctx.client);
            DeviceColumn sub_gid;
            TenzzaColumnView out_k;
            std::memset(&out_k, 0, sizeof(out_k));
            if (!is_ungrouped) {
                sub_gid = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL,
                                               true, state.device_id);
                out_k = sub_gid.MakeMutableView();
            }
            std::vector<DeviceColumn> sub_vals;
            std::vector<TenzzaColumnView> out_as(chunk);
            sub_vals.reserve(chunk);
            for (size_t i = 0u; i < chunk; ++i) {
                sub_vals.push_back(AllocateDeviceColumn(kernel_ltype, kernel_dt, cap, 0ULL, true,
                                                        state.device_id));
                out_as[i] = sub_vals.back().MakeMutableView();
            }

            TenzzaAggResultDesc res;
            std::memset(&res, 0, sizeof(res));
            res.capacity_groups = cap;
            res.out_key_cols = is_ungrouped ? nullptr : &out_k;
            res.out_agg_cols = out_as.data();

            const int32_t rc =
                api.agg_eval_ext(&tdesc, &plan, especs.data(), &res, state.device_id);
            if (rc == TENZZA_ERR_CANCELLED) {
                throw InterruptException();
            }
            if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && res.out_num_groups > cap) {
                cap = res.out_num_groups;
                continue;
            }
            if (rc == TENZZA_AGG_ERR_OVERFLOW) {
                throw OutOfRangeException("GPU batched QUANTILE_CONT out of range");
            }
            if (rc != TENZZA_AGG_OK) {
                throw NotImplementedException(
                    "GPU batched QUANTILE_CONT failed (status=" + std::to_string(rc) + ")");
            }
            state.RecordKernelLaunch(1ULL);
            if (!is_ungrouped) {
                sub_gid.row_count = res.out_num_groups;
                sub_gid.has_nulls = (out_k.has_nulls != 0u);
            }
            for (size_t i = 0u; i < chunk; ++i) {
                sub_vals[i].row_count = res.out_num_groups;
                sub_vals[i].has_nulls = (out_as[i].has_nulls != 0u);
                DeviceColumn col = narrow_dec_trunc
                                       ? TruncF64ToNarrowDecimalHll(state, sub_vals[i], child_ret)
                                       : std::move(sub_vals[i]);
                if (!is_ungrouped) {
                    col = AlignColumnByDenseGroupIdOnGpu(state, sub_gid, col, total_groups,
                                                         child_ret, false);
                } else if (col.logical_type != child_ret) {
                    col = CastColumnOnGpu(state, col, child_ret);
                }
                q_cols.push_back(std::move(col));
            }
            ok = true;
            break;
        }
        if (!ok) {
            throw NotImplementedException("GPU batched QUANTILE_CONT exceeded resize attempts");
        }
    }

    // Pack the Q aligned columns (each length `total_groups`) into a single LIST<child_ret>
    // column via `tenzza_agg_string_list_eval(is_list_output=1, preserve_null_elements=0)`.
    DeviceColumn grp_arange_i32 = MakeArangeI32ColOnGpu(state, total_groups);
    DeviceColumn grp_arange_u32 = CastColumnOnGpu(state, grp_arange_i32, LogicalType::UINTEGER);
    EnsureFlatOnGpu(grp_arange_u32, state.device_id);

    vector<LogicalType> pack_types;
    pack_types.push_back(LogicalType::UINTEGER);
    pack_types.push_back(LogicalType::INTEGER);
    pack_types.push_back(child_ret);
    vector<ColumnBinding> pack_bindings;
    pack_bindings.push_back(ColumnBinding(0, 0));
    pack_bindings.push_back(ColumnBinding(0, 1));
    pack_bindings.push_back(ColumnBinding(0, 2));

    std::vector<DeviceTable> pieces;
    pieces.reserve(q_cols.size());
    for (size_t q = 0u; q < q_cols.size(); ++q) {
        DeviceTable pt;
        pt.row_count = total_groups;
        pt.device_id = state.device_id;
        pt.bindings = pack_bindings;
        pt.columns.push_back(ShareColumn(grp_arange_u32));
        pt.columns.push_back(MakeConstantColumnOnGpu(Value::INTEGER(static_cast<int32_t>(q)),
                                                     LogicalType::INTEGER, total_groups,
                                                     state.device_id));
        pt.columns.push_back(std::move(q_cols[q]));
        pieces.push_back(std::move(pt));
    }
    DeviceTable stacked = ConcatDeviceTablesOnGpu(state, pieces, pack_types, pack_bindings);
    EnsureFlatOnGpu(stacked.columns[0], state.device_id);
    EnsureFlatOnGpu(stacked.columns[1], state.device_id);
    EnsureFlatOnGpu(stacked.columns[2], state.device_id);

    const TenzzaColumnView ord_view = stacked.columns[1].MakeView();
    const TenzzaColumnView val_view = stacked.columns[2].MakeView();
    TenzzaStringListAggSpec sspec;
    std::memset(&sspec, 0, sizeof(sspec));
    sspec.row_count = stacked.row_count;
    sspec.num_groups = total_groups;
    sspec.d_group_ids_or_null = is_ungrouped ? nullptr : stacked.columns[0].data.As<uint32_t>();
    sspec.value_col = &val_view;
    sspec.num_order_cols = 1u;
    sspec.order_cols = &ord_view;
    sspec.order_flags[0] = EncodeSortFlags(false, false);
    sspec.is_distinct = 0u;
    sspec.is_list_output = 1u;
    sspec.preserve_null_elements = 0u;

    TenzzaColumnView raw_list;
    std::memset(&raw_list, 0, sizeof(raw_list));
    DispatchAggStringList(sspec, raw_list, state.device_id);
    state.RecordVariant("agg.multi_quantile_cont_typed", "grouped_agg_ext");
    state.RecordKernelLaunch(1ULL);
    return AdoptNativeNestedColumn(raw_list, ba.return_type, state.device_id,
                                   api.agg_free_nested_output);
}

} // namespace

bool TryExecuteFastNativeHllExtNode(ExecRuntimeState &state, const ExecNode &node,
                                    DeviceTable &out_table,
                                    DeviceTable *precomputed_input_or_null) {
    if (node.has_grouping_sets || node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS) ||
        node.expressions.empty() ||
        node.expressions.size() > static_cast<size_t>(TENZZA_AGG_MAX_AGGS)) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt()) {
        return false;
    }

    // Only engage fast single-pass path when EVERY aggregate is pure HLL / non-DISTINCT PRODUCT /
    // non-DISTINCT ENTROPY and all GROUP BY keys are non-nested non-temporal native columns.
    bool has_target = false;
    for (size_t g = 0u; g < node.groups.size(); ++g) {
        if (!node.groups[g]) return false;
        const LogicalType &gt = node.groups[g]->return_type;
        if (gt.IsNested() || gt.id() == LogicalTypeId::INTERVAL ||
            gt.id() == LogicalTypeId::TIME_TZ) {
            return false;
        }
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(ba.function.name);
        if (lname == "approx_count_distinct" || lname == "hll") {
            if (ba.children.size() != 1u || !ba.children[0] ||
                ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
                return false;
            }
            has_target = true;
        } else if (lname == "product" || lname == "entropy") {
            if (ba.IsDistinct() || ba.children.size() != 1u || !ba.children[0] ||
                ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
                return false;
            }
            has_target = true;
        } else {
            return false;
        }
    }
    if (!has_target) {
        return false;
    }

    CheckQueryCancelled(state.exec_ctx.client);
    DeviceTable input;
    if (precomputed_input_or_null != nullptr) {
        input = std::move(*precomputed_input_or_null);
    } else {
        input = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);

    const size_t K = node.groups.size();
    const size_t A = node.expressions.size();
    if (input.row_count == 0ULL) {
        out_table = DeviceTable();
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        if (K > 0u) {
            out_table.row_count = 0ULL;
            out_table.columns.reserve(K + A);
            for (size_t c = 0u; c < node.output_types.size(); ++c) {
                TenzzaDType dt = TENZZA_DTYPE_I64;
                (void)TryMapLogicalTypeToBridgeDType(node.output_types[c], dt);
                out_table.columns.push_back(
                    AllocateDeviceColumn(node.output_types[c], dt, 0ULL, 0ULL, true,
                                         state.device_id));
            }
            return true;
        }
        out_table.row_count = 1ULL;
        out_table.columns.reserve(A);
        for (size_t a = 0u; a < A; ++a) {
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            out_table.columns.push_back(MakeEmptyAggDefaultColumnOnGpu(state, ba, 1ULL));
        }
        return true;
    }

    std::vector<DeviceColumn> owned_cols;
    std::vector<TenzzaColumnView> work_views;
    owned_cols.reserve(K + A);
    work_views.reserve(K + A);

    std::vector<TenzzaAggKeySpec> key_specs(K);
    std::vector<LogicalType> key_types;
    std::vector<TenzzaDType> key_dtypes;
    std::vector<uint64_t> key_varchar_caps(K, 0ULL);
    key_types.reserve(K);
    key_dtypes.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
        DeviceColumn kc =
            EvaluateExprOnGpu(state, input, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY);
        if (kc.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || kc.IsIndexedStoreRef() ||
            kc.IsTransientDict()) {
            EnsureFlatOnGpu(kc, state.device_id);
        }
        if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
            if (kc.IsStoreRef() || kc.IsTransientDict()) {
                EnsureFlatOnGpu(kc, state.device_id);
            }
            key_varchar_caps[k] = std::max<uint64_t>(256ULL, kc.data.SizeBytes());
        }
        key_types.push_back(kc.logical_type);
        key_dtypes.push_back(kc.dtype);
        std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
        key_specs[k].col_idx = static_cast<uint32_t>(owned_cols.size());
        owned_cols.push_back(std::move(kc));
        work_views.push_back(owned_cols.back().MakeViewAllowIndexed());
    }

    std::vector<TenzzaAggSpec> agg_specs(A);
    std::vector<TenzzaAggExtSpec> ext_specs(A);
    std::vector<DeviceBuffer> filter_bufs(A);
    std::vector<LogicalType> out_agg_types;
    std::vector<TenzzaDType> out_agg_dtypes;
    out_agg_types.reserve(A);
    out_agg_dtypes.reserve(A);
    for (size_t a = 0u; a < A; ++a) {
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(ba.function.name);
        CheckNonBinaryCollationOrThrow(*ba.children[0]);
        DeviceColumn vc =
            EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        std::memset(&agg_specs[a], 0, sizeof(TenzzaAggSpec));
        std::memset(&ext_specs[a], 0, sizeof(TenzzaAggExtSpec));
        if (lname == "approx_count_distinct" || lname == "hll") {
            vc = PrepareHllInputColumn(state, vc);
            agg_specs[a].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_APPROX_COUNT_DISTINCT);
            out_agg_types.push_back(ba.return_type);
            out_agg_dtypes.push_back(TENZZA_DTYPE_I64);
        } else if (lname == "product") {
            if (vc.logical_type.id() != LogicalTypeId::DOUBLE) {
                vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
            }
            if (vc.IsIndexedStoreRef() && !vc.CanUseIndexedFlexStr()) {
                EnsureFlatOnGpu(vc, state.device_id);
            }
            agg_specs[a].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_PRODUCT);
            out_agg_types.push_back(ba.return_type);
            out_agg_dtypes.push_back(TENZZA_DTYPE_F64);
        } else {
            vc = PrepareEntropyInputColumn(state, vc);
            agg_specs[a].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_ENTROPY);
            out_agg_types.push_back(ba.return_type);
            out_agg_dtypes.push_back(TENZZA_DTYPE_F64);
        }
        if (vc.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || vc.IsIndexedStoreRef() ||
            vc.IsTransientDict()) {
            EnsureFlatOnGpu(vc, state.device_id);
        }
        agg_specs[a].value_col_idx = static_cast<uint32_t>(owned_cols.size());
        if (ba.filter != nullptr) {
            EvalFilterBitmask(state, input, *ba.filter, filter_bufs[a]);
            agg_specs[a].has_filter_mask = 1u;
            agg_specs[a].d_filter_bitmask_or_null = filter_bufs[a].As<uint64_t>();
        }
        owned_cols.push_back(std::move(vc));
        work_views.push_back(owned_cols.back().MakeViewAllowIndexed());
    }

    TenzzaTableDesc tdesc;
    std::memset(&tdesc, 0, sizeof(tdesc));
    tdesc.num_cols = static_cast<uint32_t>(work_views.size());
    tdesc.row_count = input.row_count;
    tdesc.cols = work_views.data();

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(K);
    plan.num_aggs = static_cast<uint32_t>(A);
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.ndv_hint = node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL;
    plan.keys = (K > 0u) ? key_specs.data() : nullptr;
    plan.aggs = agg_specs.data();

    uint64_t cap = (K == 0u) ? 1ULL : std::min<uint64_t>(input.row_count, 65536ULL);
    if (K > 0u && node.has_estimated_cardinality && node.estimated_cardinality > cap) {
        cap = std::min<uint64_t>(input.row_count, node.estimated_cardinality);
    }
    if (cap < 1ULL) cap = 1ULL;

    for (int attempt = 0; attempt < 12; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::vector<DeviceColumn> out_keys;
        std::vector<TenzzaColumnView> out_kviews(K);
        out_keys.reserve(K);
        for (size_t k = 0u; k < K; ++k) {
            out_keys.push_back(AllocateDeviceColumn(key_types[k], key_dtypes[k], cap,
                                                    key_varchar_caps[k], true, state.device_id));
            out_kviews[k] = out_keys.back().MakeMutableView();
        }
        std::vector<DeviceColumn> out_aggs;
        std::vector<TenzzaColumnView> out_aviews(A);
        out_aggs.reserve(A);
        for (size_t a = 0u; a < A; ++a) {
            out_aggs.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a], cap, 0ULL,
                                                    true, state.device_id));
            out_aviews[a] = out_aggs.back().MakeMutableView();
        }

        TenzzaAggResultDesc res;
        std::memset(&res, 0, sizeof(res));
        res.capacity_groups = cap;
        res.out_key_cols = (K > 0u) ? out_kviews.data() : nullptr;
        res.out_agg_cols = out_aviews.data();

        const int32_t rc =
            api.agg_eval_ext(&tdesc, &plan, ext_specs.data(), &res, state.device_id);
        if (rc == TENZZA_ERR_CANCELLED) {
            throw InterruptException();
        }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            bool grew = false;
            if (res.out_num_groups > cap) {
                cap = res.out_num_groups;
                grew = true;
            }
            for (size_t k = 0u; k < K; ++k) {
                if (key_dtypes[k] == TENZZA_DTYPE_VARCHAR &&
                    out_kviews[k].byte_count > key_varchar_caps[k]) {
                    key_varchar_caps[k] = out_kviews[k].byte_count;
                    grew = true;
                }
            }
            if (!grew && cap < input.row_count) {
                cap = std::min<uint64_t>(input.row_count, cap * 4ULL);
                grew = true;
            }
            if (grew) continue;
        }
        if (rc == TENZZA_AGG_ERR_OVERFLOW) {
            throw OutOfRangeException("GPU fast HLL/PRODUCT/ENTROPY agg out of range");
        }
        if (rc != TENZZA_AGG_OK) {
            throw NotImplementedException("GPU fast HLL/PRODUCT/ENTROPY agg failed (status=" +
                                          std::to_string(rc) + ")");
        }
        state.RecordVariant("agg.hll_ext_fast", "grouped_agg_ext");
        state.RecordKernelLaunch(1ULL);

        out_table = DeviceTable();
        out_table.row_count = res.out_num_groups;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.reserve(K + A);
        for (size_t k = 0u; k < K; ++k) {
            out_keys[k].row_count = res.out_num_groups;
            out_keys[k].has_nulls = (out_kviews[k].has_nulls != 0u);
            if (key_dtypes[k] == TENZZA_DTYPE_VARCHAR) {
                out_keys[k].byte_count = out_kviews[k].byte_count;
            }
            out_table.columns.push_back(std::move(out_keys[k]));
        }
        for (size_t a = 0u; a < A; ++a) {
            out_aggs[a].row_count = res.out_num_groups;
            out_aggs[a].has_nulls = (out_aviews[a].has_nulls != 0u);
            out_table.columns.push_back(std::move(out_aggs[a]));
        }
        return true;
    }
    throw NotImplementedException("GPU fast HLL/PRODUCT/ENTROPY agg exceeded resize attempts");
}

DeviceColumn RunSingleHllExtAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     const DeviceColumn &dense_gid, uint64_t total_groups,
                                     bool is_ungrouped, const BoundAggregateExpression &ba) {
    if (IsRelationalExtAggregate(ba)) {
        return RunSingleRelationalExtAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped,
                                              ba);
    }
    const std::string lname = StringUtil::Lower(ba.function.name);

    // 1. APPROX_COUNT_DISTINCT / HLL (DISTINCT and ORDER BY are mathematical no-ops).
    if (lname == "approx_count_distinct" || lname == "hll") {
        if (ba.children.size() != 1u || !ba.children[0]) {
            throw InternalException("APPROX_COUNT_DISTINCT requires exactly 1 child");
        }
        if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
            return MakeConstantColumnOnGpu(Value::BIGINT(0LL), ba.return_type, total_groups,
                                           state.device_id);
        }
        CheckNonBinaryCollationOrThrow(*ba.children[0]);
        DeviceColumn raw_v =
            EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        DeviceColumn hll_v = PrepareHllInputColumn(state, raw_v);
        DeviceBuffer fmask;
        const uint64_t *fmask_ptr = nullptr;
        if (ba.filter != nullptr) {
            EvalFilterBitmask(state, input, *ba.filter, fmask);
            fmask_ptr = fmask.As<uint64_t>();
        }
        return EvalSingleScalarExtOpOnGpu(
            state, dense_gid, total_groups, is_ungrouped, TENZZA_AGG_OP_APPROX_COUNT_DISTINCT,
            hll_v, nullptr, fmask_ptr, ba.return_type, TENZZA_DTYPE_I64,
            /*fill_zero_if_missing=*/true, "agg.hll");
    }

    // 2. PRODUCT(x) -> DOUBLE (empty/all-NULL -> NULL).
    if (lname == "product") {
        if (ba.children.size() != 1u || !ba.children[0]) {
            throw InternalException("PRODUCT requires exactly 1 child");
        }
        if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
            return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
        }
        CheckNonBinaryCollationOrThrow(*ba.children[0]);
        DeviceColumn v =
            EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        if (v.logical_type.id() != LogicalTypeId::DOUBLE) {
            v = CastColumnOnGpu(state, v, LogicalType::DOUBLE);
        }
        if (v.IsIndexedStoreRef() && !v.CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(v, state.device_id);
        }
        DeviceBuffer fmask;
        const uint64_t *fmask_ptr = nullptr;
        if (ba.filter != nullptr) {
            EvalFilterBitmask(state, input, *ba.filter, fmask);
            fmask_ptr = fmask.As<uint64_t>();
        }
        return EvalSingleScalarExtOpOnGpu(state, dense_gid, total_groups, is_ungrouped,
                                          TENZZA_AGG_OP_PRODUCT, v, nullptr, fmask_ptr,
                                          ba.return_type, TENZZA_DTYPE_F64,
                                          /*fill_zero_if_missing=*/false, "agg.product");
    }

    // 3. ENTROPY(x) -> DOUBLE (empty/all-NULL -> 0.0 non-NULL).
    if (lname == "entropy") {
        if (ba.children.size() != 1u || !ba.children[0]) {
            throw InternalException("ENTROPY requires exactly 1 child");
        }
        if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
            return MakeConstantColumnOnGpu(Value::DOUBLE(0.0), ba.return_type, total_groups,
                                           state.device_id);
        }
        CheckNonBinaryCollationOrThrow(*ba.children[0]);
        DeviceColumn raw_v =
            EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        DeviceColumn ent_v = PrepareEntropyInputColumn(state, raw_v);
        DeviceBuffer fmask;
        const uint64_t *fmask_ptr = nullptr;
        if (ba.filter != nullptr) {
            EvalFilterBitmask(state, input, *ba.filter, fmask);
            fmask_ptr = fmask.As<uint64_t>();
        }
        return EvalSingleScalarExtOpOnGpu(state, dense_gid, total_groups, is_ungrouped,
                                          TENZZA_AGG_OP_ENTROPY, ent_v, nullptr, fmask_ptr,
                                          ba.return_type, TENZZA_DTYPE_F64,
                                          /*fill_zero_if_missing=*/true, "agg.entropy");
    }

    // 4. ARG_MIN/ARG_MAX[_NULL](x, create_sort_key(...)) native GPU lowering.
    if ((lname == "arg_min" || lname == "argmin" || lname == "min_by" ||
         lname == "arg_max" || lname == "argmax" || lname == "max_by" ||
         lname == "arg_min_null" || lname == "arg_max_null") &&
        ba.children.size() == 2u && ba.children[1]) {
        std::vector<CreateSortKeyItem> items;
        if (TryMatchCreateSortKeyArg(*ba.children[1], items)) {
            const bool is_max = (lname == "arg_max" || lname == "argmax" || lname == "max_by" ||
                                 lname == "arg_max_null");
            const bool keep_null_x = (lname == "arg_min_null" || lname == "arg_max_null");
            return RunOrderedArgPickOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba,
                                          items, /*flip_direction=*/is_max,
                                          /*pick_last=*/false, keep_null_x);
        }
    }

    // 5. Ordered ANY_VALUE / ARBITRARY / FIRST / LAST(x ORDER BY ...).
    if ((lname == "any_value" || lname == "arbitrary" || lname == "first" || lname == "last") &&
        ba.order_bys && !ba.order_bys->orders.empty()) {
        std::vector<CreateSortKeyItem> items;
        items.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            items.push_back(CreateSortKeyItem(ob.expression.get(),
                                              ob.type == OrderType::DESCENDING,
                                              ob.null_order == OrderByNullType::NULLS_FIRST));
        }
        const bool is_last = (lname == "last");
        const bool keep_null_x = (lname != "any_value");
        return RunOrderedArgPickOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba,
                                      items, /*flip_direction=*/false,
                                      /*pick_last=*/is_last, keep_null_x);
    }

    // 6. Ordered MODE(x ORDER BY ...) / MODE() WITHIN GROUP (ORDER BY x).
    if (lname == "mode" && ba.order_bys && !ba.order_bys->orders.empty()) {
        return RunOrderedModeOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    }

    // 7. Non-DOUBLE / DECIMAL / temporal multi-point QUANTILE_CONT.
    if (IsNonDoubleMultiQuantileCont(ba)) {
        return RunNonDoubleMultiQuantileContOnGpu(state, input, dense_gid, total_groups,
                                                  is_ungrouped, ba);
    }

    throw NotImplementedException("Unsupported HLL/extended aggregate: " + ba.function.name);
}

} // namespace tenzza
} // namespace duckdb
