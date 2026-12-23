// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for general DISTINCT aggregates (STDDEV/VAR/MEDIAN/QUANTILE/
// MODE/BIT_XOR/FSUM/FAVG, multi-argument COUNT(DISTINCT a, b, ...)), idempotent DISTINCT
// normalization, and order-insensitive ORDER BY normalization.
// Strict -std=c++11.

#include "executor/ops_agg_distinct_ext.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_m4_general.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

bool IsOrderInsensitiveAggName(const std::string &lname) {
    return lname == "count" || lname == "count_star" || lname == "sum" ||
           lname == "sum_no_overflow" || lname == "fsum" || lname == "kahan_sum" ||
           lname == "sumkahan" || lname == "avg" || lname == "favg" || lname == "min" ||
           lname == "max" ||
           lname == "var_samp" || lname == "variance" || lname == "var_pop" ||
           lname == "stddev_samp" || lname == "stddev" || lname == "stddev_pop" ||
           lname == "corr" || lname == "covar_pop" || lname == "covar_samp" ||
           lname == "bool_and" || lname == "every" || lname == "bool_or" ||
           lname == "bit_and" || lname == "bit_or" || lname == "bit_xor" ||
           lname == "median" || lname == "quantile_cont" || lname == "quantile_disc" ||
           lname == "quantile" || lname == "approx_count_distinct" || lname == "hll" ||
           lname == "product" || lname == "entropy" || lname == "skewness" ||
           lname == "kurtosis" || lname == "kurtosis_pop" || lname == "mad" ||
           lname == "regr_count" || lname == "regr_avgx" || lname == "regr_avgy" ||
           lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy" ||
           lname == "regr_slope" || lname == "regr_intercept" || lname == "regr_r2";
}

bool IsIdempotentDistinctAggName(const std::string &lname) {
    return lname == "min" || lname == "max" || lname == "bit_and" || lname == "bit_or" ||
           lname == "bool_and" || lname == "every" || lname == "bool_or" ||
           lname == "any_value" || lname == "arbitrary" ||
           lname == "approx_count_distinct" || lname == "hll";
}

bool IsCustomDistinctAggregate(const BoundAggregateExpression &ba) {
    if (!ba.IsDistinct()) {
        return false;
    }
    if (IsHllExtAggregate(ba)) {
        return false;
    }
    const std::string lname = StringUtil::Lower(ba.function.name);
    if (lname == "count" && ba.children.size() >= 2u) {
        return true;
    }
    if ((lname == "min" || lname == "max") && ba.children.size() == 2u &&
        ba.return_type.id() == LogicalTypeId::LIST) {
        return true;
    }
    if (lname == "avg" &&
        (ba.return_type.id() == LogicalTypeId::INTERVAL ||
         ba.return_type.id() == LogicalTypeId::TIME_TZ)) {
        return true;
    }
    return lname == "var_samp" || lname == "variance" || lname == "var_pop" ||
           lname == "stddev_samp" || lname == "stddev" || lname == "stddev_pop" ||
           lname == "median" || lname == "quantile_cont" || lname == "quantile_disc" ||
           lname == "quantile" || lname == "mode" || lname == "bit_xor" ||
           lname == "fsum" || lname == "kahan_sum" || lname == "sumkahan" ||
           lname == "favg" || lname == "corr" || lname == "covar_pop" ||
           lname == "covar_samp" || lname == "arg_min" || lname == "argmin" ||
           lname == "min_by" || lname == "arg_max" || lname == "argmax" ||
           lname == "max_by" || lname == "arg_min_null" || lname == "arg_max_null" ||
           lname == "product" || lname == "entropy" || lname == "skewness" ||
           lname == "kurtosis" || lname == "kurtosis_pop" || lname == "mad" ||
           lname == "regr_count" || lname == "regr_avgx" || lname == "regr_avgy" ||
           lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy" ||
           lname == "regr_slope" || lname == "regr_intercept" || lname == "regr_r2";
}

bool NeedsCustomDistinctAggExec(const ExecNode &node) {
    if ((node.has_grouping_sets ||
         node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) &&
        NodeHasM4GeneralAggregates(node)) {
        return true;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            continue;
        }
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        if (IsCustomDistinctAggregate(ba) || IsHllExtAggregate(ba)) {
            return true;
        }
        const std::string lname = StringUtil::Lower(ba.function.name);
        const bool is_topk_minmax =
            ((lname == "min" || lname == "max") && ba.children.size() == 2u);
        if (ba.IsDistinct() && IsIdempotentDistinctAggName(lname) && !is_topk_minmax) {
            return true;
        }
        if (ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(lname)) {
            return true;
        }
    }
    return false;
}

namespace {

inline void InitExprInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0,
                          uint8_t s1, uint8_t dtype, int64_t imm_i64 = 0LL) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.result_type = dtype;
    ins.imm_i64 = imm_i64;
}

DeviceTable MakeEmptyDistinctSchemaTable(const vector<LogicalType> &types,
                                         const vector<ColumnBinding> &bindings,
                                         int32_t device_id) {
    DeviceTable empty;
    empty.row_count = 0ULL;
    empty.device_id = device_id;
    empty.bindings = bindings;
    empty.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        if (types[c].IsNested()) {
            empty.columns.push_back(MakeAllNullColumnOnGpu(types[c], 0ULL, device_id));
            continue;
        }
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TENZZA_DTYPE_I64;
        }
        empty.columns.push_back(AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return empty;
}

DeviceColumn NormalizeEqualityKeyColumn(ExecRuntimeState &state, const DeviceColumn &col) {
    if (col.IsNativeNested()) {
        return EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
    }
    if (col.logical_type.id() == LogicalTypeId::INTERVAL ||
        col.logical_type.id() == LogicalTypeId::TIME_TZ) {
        return MakeTemporalComparisonKey(state, col);
    }
    if (col.IsTransientDict() && !col.dict_is_canonical) {
        return CanonicalizeTransientDictOnGpu(col, state.device_id);
    }
    if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) {
        return MaterializeStoreRefToFlatOnGpu(col, state.device_id);
    }
    return ShareColumn(col);
}

DeviceColumn PrepareDistinctSortKeyCol(ExecRuntimeState &state, const DeviceColumn &raw) {
    if (raw.IsNativeNested()) {
        return EncodeNativeNestedSortKeyOnGpu(raw, state.device_id);
    }
    if (raw.logical_type.id() == LogicalTypeId::INTERVAL ||
        raw.logical_type.id() == LogicalTypeId::TIME_TZ) {
        return MakeTemporalComparisonKey(state, raw);
    }
    DeviceColumn out = ShareColumn(raw);
    if (out.IsStoreRef() || out.IsTransientDict()) {
        EnsureFlatOnGpu(out, state.device_id);
    }
    return out;
}

bool RunRepRowDedupInternal(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                            uint64_t num_rows, DeviceBuffer &d_rep_ids_out,
                            uint64_t &num_unique_out, DeviceColumn *min_pos_out) {
    num_unique_out = 0ULL;
    if (num_rows == 0ULL) {
        return true;
    }
    if (key_cols.empty() || num_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        return false;
    }

    std::vector<DeviceColumn> norm_cols;
    norm_cols.reserve(key_cols.size());
    for (size_t k = 0u; k < key_cols.size(); ++k) {
        norm_cols.push_back(NormalizeEqualityKeyColumn(state, key_cols[k]));
    }

    std::vector<DeviceColumn> agg_cols;
    if (norm_cols.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) {
        agg_cols.push_back(AssignCompositeGroupIdsHash(state, norm_cols));
    } else {
        agg_cols = std::move(norm_cols);
    }

    const size_t K = agg_cols.size();
    std::vector<TenzzaColumnView> work_views;
    work_views.reserve(K + (min_pos_out != nullptr ? 1u : 0u));
    for (size_t k = 0u; k < K; ++k) {
        work_views.push_back(agg_cols[k].MakeViewAllowIndexed());
    }
    DeviceColumn pos_col;
    if (min_pos_out != nullptr) {
        pos_col.logical_type = LogicalType::INTEGER;
        pos_col.dtype = TENZZA_DTYPE_I32;
        pos_col.row_count = num_rows;
        pos_col.byte_count = num_rows * sizeof(int32_t);
        pos_col.has_nulls = false;
        pos_col.device_id = state.device_id;
        pos_col.data = MakeArangeI32OnGpu(0LL, num_rows, state.device_id);
        state.RecordKernelLaunch(1ULL);
        work_views.push_back(pos_col.MakeView());
    }

    TenzzaTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = num_rows;
    work_desc.cols = &work_views[0];

    std::vector<TenzzaAggKeySpec> key_specs(K);
    for (size_t k = 0u; k < K; ++k) {
        std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
        key_specs[k].col_idx = static_cast<uint32_t>(k);
    }
    TenzzaAggSpec agg_spec;
    std::memset(&agg_spec, 0, sizeof(agg_spec));
    if (min_pos_out != nullptr) {
        agg_spec.agg_op = TENZZA_AGG_OP_MIN;
        agg_spec.value_col_idx = static_cast<uint32_t>(K);
    } else {
        agg_spec.agg_op = TENZZA_AGG_OP_COUNT_STAR;
    }

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(K);
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = &key_specs[0];
    plan.aggs = &agg_spec;

    uint64_t cap = std::min<uint64_t>(num_rows, 262144ULL);
    if (cap < 64ULL) {
        cap = std::min<uint64_t>(num_rows, 64ULL);
    }
    for (int attempt = 0; attempt < 12; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceColumn agg_out_col =
            (min_pos_out != nullptr)
                ? AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, cap, 0ULL, true,
                                       state.device_id)
                : AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true,
                                       state.device_id);
        TenzzaColumnView agg_v = agg_out_col.MakeMutableView();
        d_rep_ids_out.Allocate(cap * sizeof(uint32_t), state.device_id);

        TenzzaAggResultDesc res;
        std::memset(&res, 0, sizeof(res));
        res.capacity_groups = cap;
        res.d_rep_row_ids_out = d_rep_ids_out.As<uint32_t>();
        res.out_key_cols = nullptr;
        res.out_agg_cols = &agg_v;

        const int32_t rc = api.agg_eval(&work_desc, &plan, &res, state.device_id);
        if (rc == TENZZA_ERR_CANCELLED) {
            throw InterruptException();
        }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && cap < num_rows) {
            const uint64_t next_cap =
                std::min<uint64_t>(num_rows, std::max<uint64_t>(cap * 4ULL, res.out_num_groups));
            if (next_cap > cap) {
                cap = next_cap;
                continue;
            }
            return false;
        }
        if (rc != TENZZA_AGG_OK) {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        num_unique_out = res.out_num_groups;
        if (min_pos_out != nullptr) {
            agg_out_col.row_count = num_unique_out;
            agg_out_col.has_nulls = false;
            *min_pos_out = std::move(agg_out_col);
        }
        return num_unique_out > 0ULL;
    }
    return false;
}

idx_t PickSyntheticTableIndex(const DeviceTable &tbl) {
    idx_t max_idx = 1000000ULL;
    for (size_t i = 0u; i < tbl.bindings.size(); ++i) {
        if (tbl.bindings[i].table_index >= max_idx) {
            max_idx = tbl.bindings[i].table_index + 1ULL;
        }
    }
    return max_idx + 17ULL;
}

unique_ptr<BoundAggregateExpression> CloneAggregateNormalized(
    const BoundAggregateExpression &ba, bool strip_distinct, bool strip_order_by,
    bool strip_filter, vector<unique_ptr<Expression>> *override_children) {
    vector<unique_ptr<Expression>> children;
    if (override_children != nullptr) {
        children = std::move(*override_children);
    } else {
        children.reserve(ba.children.size());
        for (size_t i = 0u; i < ba.children.size(); ++i) {
            children.push_back(ba.children[i] ? ba.children[i]->Copy() : nullptr);
        }
    }
    unique_ptr<Expression> filter = (!strip_filter && ba.filter) ? ba.filter->Copy() : nullptr;
    unique_ptr<FunctionData> binfo = ba.bind_info ? ba.bind_info->Copy() : nullptr;
    const AggregateType atype =
        (strip_distinct || !ba.IsDistinct()) ? AggregateType::NON_DISTINCT : AggregateType::DISTINCT;
    unique_ptr<BoundAggregateExpression> out = make_uniq<BoundAggregateExpression>(
        ba.function, std::move(children), std::move(filter), std::move(binfo), atype);
    out->return_type = ba.return_type;
    if (!strip_order_by && ba.order_bys && !ba.order_bys->orders.empty()) {
        out->order_bys = ba.order_bys->Copy();
    }
    return out;
}

ExecExtendedAggSpec BuildExecExtSpecFromAgg(const BoundAggregateExpression &ba) {
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(ba, cls, true)) {
        throw NotImplementedException("Custom DISTINCT aggregate classification failed: " +
                                      cls.fail_reason);
    }
    ExecExtendedAggSpec sp;
    sp.agg_op = cls.agg_op;
    sp.is_extended_op = cls.is_extended_op;
    sp.is_distinct = cls.is_distinct;
    sp.is_first_any_value = cls.is_first_any_value;
    sp.has_filter = cls.has_filter;
    sp.has_order_arg = cls.has_order_arg;
    sp.is_quantile = cls.is_quantile;
    sp.order_col_is_non_binary_collation = cls.order_col_is_non_binary_collation;
    sp.order_col_idx = cls.ext_spec.order_col_idx;
    sp.quantile_q = cls.quantile_q;
    sp.quantile_desc = cls.quantile_desc;
    sp.ext_spec = cls.ext_spec;
    sp.is_m4_general_agg = cls.is_m4_general_agg;
    sp.string_agg_sep = cls.string_agg_sep;
    sp.string_agg_sep_is_null = cls.string_agg_sep_is_null;
    sp.preserve_null_elements = cls.preserve_null_elements;
    sp.multi_quantiles = cls.multi_quantiles;
    sp.multi_quantile_desc = cls.multi_quantile_desc;
    return sp;
}

DeviceColumn RunSingleCustomDistinctAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const DeviceColumn &dense_gid, uint64_t total_groups,
                                             bool is_ungrouped,
                                             const BoundAggregateExpression &ba) {
    const std::string lname = StringUtil::Lower(ba.function.name);
    const bool is_multi_count = (lname == "count" && ba.children.size() >= 2u);
    const bool is_two_arg_distinct =
        (lname == "corr" || lname == "covar_pop" || lname == "covar_samp" ||
         lname == "arg_min" || lname == "argmin" || lname == "min_by" ||
         lname == "arg_max" || lname == "argmax" || lname == "max_by" ||
         lname == "arg_min_null" || lname == "arg_max_null" ||
         lname == "regr_count" || lname == "regr_avgx" || lname == "regr_avgy" ||
         lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy" ||
         lname == "regr_slope" || lname == "regr_intercept" || lname == "regr_r2");
    const bool allow_null_arg0 = (lname == "arg_min_null" || lname == "arg_max_null");
    const size_t val_arg_count = is_multi_count ? ba.children.size() : (is_two_arg_distinct ? 2u : 1u);

    if (ba.children.size() < val_arg_count) {
        throw InternalException("Custom DISTINCT aggregate missing required child expression");
    }
    for (size_t i = 0u; i < val_arg_count; ++i) {
        if (!ba.children[i]) {
            throw InternalException("Null child expression in custom DISTINCT aggregate");
        }
        if (ba.children[i]->return_type.id() == LogicalTypeId::SQLNULL &&
            !(i == 0u && allow_null_arg0)) {
            return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
        }
    }

    const bool has_explicit_order =
        (ba.order_bys && !ba.order_bys->orders.empty() && !IsOrderInsensitiveAggName(lname));

    // Evaluate value column(s) and optional ORDER BY columns on full compacted input.
    std::vector<DeviceColumn> cols;
    cols.reserve(1u + val_arg_count);
    cols.push_back(ShareColumn(dense_gid));
    for (size_t i = 0u; i < val_arg_count; ++i) {
        CheckNonBinaryCollationOrThrow(*ba.children[i]);
        cols.push_back(
            EvaluateExprOnGpu(state, input, *ba.children[i], ExprLoweringSite::AGG_INPUT));
    }
    std::vector<DeviceColumn> ord_cols;
    std::vector<uint32_t> ord_flags;
    if (has_explicit_order) {
        ord_cols.reserve(ba.order_bys->orders.size());
        ord_flags.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            CheckNonBinaryCollationOrThrow(*ob.expression);
            ord_cols.push_back(
                EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::AGG_INPUT));
            uint32_t fl = (ob.type == OrderType::DESCENDING)
                              ? static_cast<uint32_t>(TENZZA_ORDER_DESC)
                              : static_cast<uint32_t>(TENZZA_ORDER_ASC);
            fl |= (ob.null_order == OrderByNullType::NULLS_FIRST)
                      ? static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST)
                      : static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
            ord_flags.push_back(fl);
        }
    }

    uint64_t cur_rows = input.row_count;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    auto compact_cols_by_ids = [&](const DeviceBuffer &d_ids, uint64_t next_rows) {
        for (size_t c = 0u; c < cols.size(); ++c) {
            cols[c] = GatherColumn(cols[c], d_ids.As<int32_t>(), next_rows, false, state.device_id);
        }
        for (size_t o = 0u; o < ord_cols.size(); ++o) {
            ord_cols[o] =
                GatherColumn(ord_cols[o], d_ids.As<int32_t>(), next_rows, false, state.device_id);
        }
        cur_rows = next_rows;
    };

    // 1. Apply per-aggregate FILTER (WHERE ...) predicate if present.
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
                                fcol.has_nulls ? fcol.valid_bits.As<uint64_t>() : nullptr,
                                cur_rows, d_ids.As<uint32_t>(), &next_n, state.device_id),
            "RunSingleCustomDistinctAgg:filter_select");
        state.RecordKernelLaunch(1ULL);
        if (next_n == 0ULL) {
            return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
        }
        if (next_n < cur_rows) {
            compact_cols_by_ids(d_ids, next_n);
        }
    }

    // 2. Strip rows where ANY required value argument is NULL (exact SQL aggregate NULL semantics;
    //    arg_min_null/arg_max_null keep NULL arg0 while skipping NULL arg1).
    for (size_t i = 0u; i < val_arg_count; ++i) {
        if (i == 0u && allow_null_arg0) {
            continue;
        }
        DeviceColumn &vc = cols[1u + i];
        if (!vc.has_nulls) {
            continue;
        }
        if (!vc.IsNativeNested() && (vc.IsStoreRef() || vc.IsTransientDict())) {
            EnsureFlatOnGpu(vc, state.device_id);
        }
        if (!vc.has_nulls || vc.valid_bits.Empty()) {
            continue;
        }
        DeviceBuffer d_ids(std::max<uint64_t>(1ULL, cur_rows) * sizeof(uint32_t), state.device_id);
        uint64_t next_n = 0ULL;
        CheckPrimStatus(
            papi.select_nonzero(nullptr, vc.valid_bits.As<uint64_t>(), cur_rows,
                                d_ids.As<uint32_t>(), &next_n, state.device_id),
            "RunSingleCustomDistinctAgg:notnull_select");
        state.RecordKernelLaunch(1ULL);
        if (next_n == 0ULL) {
            return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
        }
        if (next_n < cur_rows) {
            compact_cols_by_ids(d_ids, next_n);
        }
        cols[1u + i].has_nulls = false;
    }

    // 2.5. For order-sensitive DISTINCT aggregates (ARG_MIN/ARG_MAX/MODE with ORDER BY),
    //      pre-sort surviving rows by `ba.order_bys` so MIN(sorted_pos) per unique tuple
    //      preserves the exact earliest occurrence in ORDER BY order!
    //      When >16 ORDER BY keys are present, project to an exact CompositeKeyLayout rank first.
    if (has_explicit_order && cur_rows > 1ULL) {
        std::vector<DeviceColumn> prep_ord_cols;
        prep_ord_cols.reserve(ord_cols.size());
        for (size_t o = 0u; o < ord_cols.size(); ++o) {
            prep_ord_cols.push_back(PrepareDistinctSortKeyCol(state, ord_cols[o]));
        }
        std::vector<DeviceColumn> sort_cols;
        std::vector<TenzzaColumnView> sviews;
        std::vector<TenzzaSortKeySpec> sspecs;
        if (prep_ord_cols.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
            DeviceColumn comp_rank = RankCompositeKeys(state, prep_ord_cols, ord_flags);
            sort_cols.push_back(std::move(comp_rank));
            sviews.push_back(sort_cols.back().MakeView());
            TenzzaSortKeySpec sp;
            std::memset(&sp, 0, sizeof(sp));
            sp.col_idx = 0u;
            sp.order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
            sspecs.push_back(sp);
        } else {
            sort_cols = std::move(prep_ord_cols);
            sviews.reserve(sort_cols.size());
            sspecs.resize(sort_cols.size());
            for (size_t o = 0u; o < sort_cols.size(); ++o) {
                sviews.push_back(sort_cols[o].MakeView());
                std::memset(&sspecs[o], 0, sizeof(TenzzaSortKeySpec));
                sspecs[o].col_idx = static_cast<uint32_t>(o);
                sspecs[o].order_flags = ord_flags[o];
            }
        }
        TenzzaTableDesc stbl;
        std::memset(&stbl, 0, sizeof(stbl));
        stbl.num_cols = static_cast<uint32_t>(sviews.size());
        stbl.row_count = cur_rows;
        stbl.cols = sviews.data();

        TenzzaSortPlanDesc splan;
        std::memset(&splan, 0, sizeof(splan));
        splan.num_keys = static_cast<uint32_t>(sspecs.size());
        splan.stable_tiebreak = 1u;
        splan.keys = sspecs.data();

        DeviceBuffer d_perm(cur_rows * sizeof(uint32_t), state.device_id);
        uint64_t sorted_n = 0ULL;
        DispatchSortMultiKey(stbl, splan, d_perm.As<uint32_t>(), &sorted_n, state.device_id);
        state.RecordKernelLaunch(1ULL);
        ord_cols.clear();
        compact_cols_by_ids(d_perm, sorted_n);
    } else {
        ord_cols.clear();
    }

    // 3. Deduplicate `(dense_gid, val_0, ...)` on GPU via grouped_agg representative IDs
    //    (computing exact MIN(sorted_pos) when preserving explicit ORDER BY).
    std::vector<DeviceColumn> dedup_keys;
    if (is_ungrouped) {
        dedup_keys.reserve(val_arg_count);
        for (size_t i = 0u; i < val_arg_count; ++i) {
            dedup_keys.push_back(ShareColumn(cols[1u + i]));
        }
    } else {
        dedup_keys.reserve(cols.size());
        for (size_t c = 0u; c < cols.size(); ++c) {
            dedup_keys.push_back(ShareColumn(cols[c]));
        }
    }

    DeviceBuffer d_rep_ids;
    DeviceColumn dedup_ord_pos;
    uint64_t dedup_rows = 0ULL;
    if (!RunRepRowDedupInternal(state, dedup_keys, cur_rows, d_rep_ids, dedup_rows,
                                has_explicit_order ? &dedup_ord_pos : nullptr)) {
        throw NotImplementedException("GPU deduplication failed for custom DISTINCT aggregate");
    }
    const int32_t *rep_gather_ids =
        has_explicit_order ? dedup_ord_pos.data.As<int32_t>() : d_rep_ids.As<int32_t>();

    // 4a. Multi-argument COUNT(DISTINCT a, b, ...): count deduplicated rows per group ID.
    if (is_multi_count) {
        if (is_ungrouped) {
            return MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(dedup_rows)),
                                           ba.return_type, 1ULL, state.device_id);
        }
        DeviceColumn dedup_gid =
            GatherColumn(cols[0], d_rep_ids.As<int32_t>(), dedup_rows, false, state.device_id);
        const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
        TenzzaColumnView gid_view = dedup_gid.MakeView();
        TenzzaTableDesc tdesc;
        std::memset(&tdesc, 0, sizeof(tdesc));
        tdesc.num_cols = 1u;
        tdesc.row_count = dedup_rows;
        tdesc.cols = &gid_view;

        TenzzaAggKeySpec kspec;
        std::memset(&kspec, 0, sizeof(kspec));
        kspec.col_idx = 0u;
        TenzzaAggSpec aspec;
        std::memset(&aspec, 0, sizeof(aspec));
        aspec.agg_op = TENZZA_AGG_OP_COUNT_STAR;

        TenzzaAggPlanDesc plan;
        std::memset(&plan, 0, sizeof(plan));
        plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
        plan.num_keys = 1u;
        plan.num_aggs = 1u;
        plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
        plan.keys = &kspec;
        plan.aggs = &aspec;

        uint64_t cap = std::min<uint64_t>(total_groups, dedup_rows);
        if (cap < 1ULL) cap = 1ULL;
        DeviceColumn sub_gid = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap,
                                                    0ULL, true, state.device_id);
        DeviceColumn sub_cnt = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap,
                                                    0ULL, true, state.device_id);
        TenzzaColumnView out_k = sub_gid.MakeMutableView();
        TenzzaColumnView out_a = sub_cnt.MakeMutableView();
        TenzzaAggResultDesc res;
        std::memset(&res, 0, sizeof(res));
        res.capacity_groups = cap;
        res.out_key_cols = &out_k;
        res.out_agg_cols = &out_a;
        const int32_t rc = api.agg_eval(&tdesc, &plan, &res, state.device_id);
        if (rc != TENZZA_AGG_OK) {
            throw NotImplementedException(
                "GPU group count failed for multi-argument COUNT(DISTINCT)");
        }
        state.RecordKernelLaunch(1ULL);
        sub_gid.row_count = res.out_num_groups;
        sub_gid.has_nulls = (out_k.has_nulls != 0u);
        sub_cnt.row_count = res.out_num_groups;
        sub_cnt.has_nulls = (out_a.has_nulls != 0u);
        return AlignColumnByDenseGroupIdOnGpu(state, sub_gid, sub_cnt, total_groups, ba.return_type,
                                              true);
    }

    // 4b. Single/two-argument custom DISTINCT aggregate: run underlying non-DISTINCT GPU agg
    //     over the deduplicated `(dedup_gid, dedup_val0 [, dedup_val1])` table and align.
    const idx_t synth_tbl = PickSyntheticTableIndex(input);
    DeviceTable dedup_tbl;
    dedup_tbl.row_count = dedup_rows;
    dedup_tbl.device_id = state.device_id;

    ExecNode sub_node;
    sub_node.kind = ExecNodeKind::AGGREGATE;
    sub_node.has_grouping_sets = false;
    sub_node.has_agg_filters = false;
    sub_node.group_index = synth_tbl + 1ULL;
    sub_node.aggregate_index = synth_tbl + 2ULL;

    DeviceColumn dedup_gid_for_hll;
    if (!is_ungrouped) {
        DeviceColumn dedup_gid =
            GatherColumn(cols[0], rep_gather_ids, dedup_rows, false, state.device_id);
        dedup_gid.has_nulls = false;
        dedup_gid_for_hll = ShareColumn(dedup_gid);
        dedup_tbl.columns.push_back(std::move(dedup_gid));
        dedup_tbl.bindings.push_back(ColumnBinding(synth_tbl, 0));
        sub_node.groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(synth_tbl, 0)));
        sub_node.output_types.push_back(LogicalType::BIGINT);
        sub_node.output_bindings.push_back(ColumnBinding(sub_node.group_index, 0));
    } else {
        dedup_gid_for_hll = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT,
                                                    dedup_rows, state.device_id);
    }

    vector<unique_ptr<Expression>> new_children;
    new_children.reserve(ba.children.size());
    for (size_t i = 0u; i < val_arg_count; ++i) {
        DeviceColumn dval =
            GatherColumn(cols[1u + i], rep_gather_ids, dedup_rows, false, state.device_id);
        if (!(i == 0u && allow_null_arg0)) {
            dval.has_nulls = false;
        }
        const idx_t slot = static_cast<idx_t>(dedup_tbl.columns.size());
        dedup_tbl.columns.push_back(std::move(dval));
        dedup_tbl.bindings.push_back(ColumnBinding(synth_tbl, slot));
        new_children.push_back(make_uniq<BoundColumnRefExpression>(
            ba.children[i]->return_type, ColumnBinding(synth_tbl, slot)));
    }
    for (size_t i = val_arg_count; i < ba.children.size(); ++i) {
        new_children.push_back(ba.children[i] ? ba.children[i]->Copy() : nullptr);
    }
    unique_ptr<BoundAggregateExpression> clean_ba =
        CloneAggregateNormalized(ba, /*strip_distinct=*/true, /*strip_order_by=*/true,
                                 /*strip_filter=*/true, &new_children);
    if (has_explicit_order) {
        const idx_t ord_slot = static_cast<idx_t>(dedup_tbl.columns.size());
        dedup_tbl.columns.push_back(std::move(dedup_ord_pos));
        dedup_tbl.bindings.push_back(ColumnBinding(synth_tbl, ord_slot));
        unique_ptr<BoundOrderModifier> om = make_uniq<BoundOrderModifier>();
        om->orders.push_back(BoundOrderByNode(
            OrderType::ASCENDING, OrderByNullType::NULLS_LAST,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER,
                                                ColumnBinding(synth_tbl, ord_slot))));
        clean_ba->order_bys = std::move(om);
    }
    if (IsHllExtAggregate(*clean_ba)) {
        return RunSingleHllExtAggOnGpu(state, dedup_tbl, dedup_gid_for_hll, total_groups,
                                       is_ungrouped, *clean_ba);
    }
    ExecExtendedAggSpec sub_spec = BuildExecExtSpecFromAgg(*clean_ba);
    sub_spec.is_extended_op = true;

    sub_node.has_extended_aggs = true;
    sub_node.extended_agg_specs.push_back(sub_spec);
    sub_node.expressions.push_back(std::move(clean_ba));
    sub_node.output_types.push_back(ba.return_type);
    sub_node.output_bindings.push_back(ColumnBinding(sub_node.aggregate_index, 0));

    DeviceTable sub_out;
    if (NodeHasM4GeneralAggregates(sub_node)) {
        sub_out = ExecuteM4GeneralAggregateNode(state, sub_node, &dedup_tbl);
    } else {
        if (!TryExecuteExtendedOrGroupingSetsAggregate(state, sub_node, sub_out, &dedup_tbl)) {
            throw NotImplementedException("GPU execution failed for deduplicated DISTINCT agg");
        }
    }
    EnsureHostTableUploadedToGpu(state, sub_out);

    if (is_ungrouped) {
        if (sub_out.row_count != 1ULL || sub_out.columns.empty()) {
            return MakeEmptyAggDefaultColumnOnGpu(state, ba, 1ULL);
        }
        DeviceColumn out_col = std::move(sub_out.columns[0]);
        if (out_col.logical_type != ba.return_type) {
            out_col = CastColumnOnGpu(state, out_col, ba.return_type);
        }
        return out_col;
    }
    if (sub_out.columns.size() < 2u) {
        throw InternalException("Grouped deduplicated DISTINCT aggregate returned invalid schema");
    }
    return AlignColumnByDenseGroupIdOnGpu(state, sub_out.columns[0], sub_out.columns[1],
                                          total_groups, ba.return_type,
                                          IsZeroOnEmptyAggregate(ba));
}

void ExecuteCustomDistinctGroupingSet(ExecRuntimeState &state, const ExecNode &node,
                                      const DeviceTable &input,
                                      const std::vector<idx_t> &active_groups,
                                      std::vector<DeviceColumn> &out_keys,
                                      std::vector<DeviceColumn> &out_aggs,
                                      uint64_t &out_rows) {
    out_keys.clear();
    out_aggs.clear();
    out_rows = 0ULL;

    const size_t K = active_groups.size();
    const size_t A = node.expressions.size();
    const bool is_ungrouped = (K == 0u);

    // 0-row input: exact SQL semantics (1 row for ungrouped `()`, 0 rows for grouped).
    if (input.row_count == 0ULL) {
        if (!is_ungrouped) {
            return;
        }
        out_rows = 1ULL;
        out_aggs.reserve(A);
        for (size_t a = 0u; a < A; ++a) {
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            out_aggs.push_back(MakeEmptyAggDefaultColumnOnGpu(state, ba, 1ULL));
        }
        return;
    }

    // 1. Assign exact 0-based dense group IDs [0..M-1] and gather unique keys [0..K-1].
    std::vector<DeviceColumn> key_cols;
    key_cols.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        const idx_t gi = active_groups[k];
        CheckNonBinaryCollationOrThrow(*node.groups[gi]);
        key_cols.push_back(
            EvaluateExprOnGpu(state, input, *node.groups[gi], ExprLoweringSite::GROUP_BY_KEY));
    }

    DeviceColumn dense_gid;
    uint64_t total_groups = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, key_cols, input.row_count, dense_gid, out_keys,
                                  total_groups)) {
        throw NotImplementedException("Failed to assign dense GPU group IDs for DISTINCT agg");
    }
    out_rows = total_groups;
    out_aggs.resize(A);

    // 2. Partition aggregates into non-custom, custom-DISTINCT, and HLL/extended.
    std::vector<size_t> non_custom_indices;
    std::vector<size_t> custom_indices;
    std::vector<size_t> hll_ext_indices;
    non_custom_indices.reserve(A);
    custom_indices.reserve(A);
    hll_ext_indices.reserve(A);
    for (size_t a = 0u; a < A; ++a) {
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        if (IsCustomDistinctAggregate(ba)) {
            custom_indices.push_back(a);
        } else if (IsHllExtAggregate(ba)) {
            hll_ext_indices.push_back(a);
        } else {
            non_custom_indices.push_back(a);
        }
    }

    // 3. Execute all non-custom aggregates in one batch grouped by `dense_gid` (preserving
    //    all original column positions/bindings by placing `dense_gid` at the END).
    if (!non_custom_indices.empty()) {
        const idx_t synth_tbl = PickSyntheticTableIndex(input);
        DeviceTable base_in = ShareTable(input);
        if (!is_ungrouped) {
            base_in.columns.push_back(ShareColumn(dense_gid));
            base_in.bindings.push_back(ColumnBinding(synth_tbl, 0));
        }

        ExecNode base_node;
        base_node.kind = ExecNodeKind::AGGREGATE;
        base_node.group_index = node.group_index;
        base_node.aggregate_index = node.aggregate_index;
        base_node.has_grouping_sets = false;
        base_node.has_estimated_cardinality = true;
        base_node.estimated_cardinality = total_groups;

        if (!is_ungrouped) {
            base_node.groups.push_back(make_uniq<BoundColumnRefExpression>(
                LogicalType::BIGINT, ColumnBinding(synth_tbl, 0)));
            base_node.output_types.push_back(LogicalType::BIGINT);
            base_node.output_bindings.push_back(ColumnBinding(node.group_index, 0));
        }

        bool any_filter = false;
        for (size_t i = 0u; i < non_custom_indices.size(); ++i) {
            const size_t a = non_custom_indices[i];
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string lname = StringUtil::Lower(ba.function.name);
            const bool is_topk_minmax =
                ((lname == "min" || lname == "max") && ba.children.size() == 2u);
            const bool strip_dist =
                ba.IsDistinct() && IsIdempotentDistinctAggName(lname) && !is_topk_minmax;
            const bool strip_ord =
                (ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(lname));
            unique_ptr<BoundAggregateExpression> norm_ba =
                CloneAggregateNormalized(ba, strip_dist, strip_ord, /*strip_filter=*/false, nullptr);
            ExecExtendedAggSpec sp = BuildExecExtSpecFromAgg(*norm_ba);
            if (sp.has_filter) {
                any_filter = true;
            }
            base_node.extended_agg_specs.push_back(sp);
            base_node.expressions.push_back(std::move(norm_ba));
            base_node.output_types.push_back(ba.return_type);
            base_node.output_bindings.push_back(
                ColumnBinding(node.aggregate_index, static_cast<idx_t>(i)));
        }
        base_node.has_extended_aggs = true;
        base_node.has_agg_filters = any_filter;

        DeviceTable base_out;
        if (NodeHasM4GeneralAggregates(base_node)) {
            base_out = ExecuteM4GeneralAggregateNode(state, base_node, &base_in);
        } else {
            if (!TryExecuteExtendedOrGroupingSetsAggregate(state, base_node, base_out, &base_in)) {
                throw NotImplementedException(
                    "GPU execution failed for sibling non-custom aggregates");
            }
        }
        EnsureHostTableUploadedToGpu(state, base_out);

        for (size_t i = 0u; i < non_custom_indices.size(); ++i) {
            const size_t a = non_custom_indices[i];
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            if (is_ungrouped) {
                out_aggs[a] = std::move(base_out.columns[i]);
            } else {
                out_aggs[a] = AlignColumnByDenseGroupIdOnGpu(
                    state, base_out.columns[0], base_out.columns[1u + i], total_groups,
                    ba.return_type, IsZeroOnEmptyAggregate(ba));
            }
        }
    }

    // 4. Execute each custom-DISTINCT aggregate over deduplicated `(dense_gid, val)` on GPU.
    for (size_t ci = 0u; ci < custom_indices.size(); ++ci) {
        const size_t a = custom_indices[ci];
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        out_aggs[a] = RunSingleCustomDistinctAggOnGpu(state, input, dense_gid, total_groups,
                                                      is_ungrouped, ba);
    }

    // 5. Execute each HLL / PRODUCT / ENTROPY / ordered / DECIMAL multi-quantile aggregate on GPU.
    for (size_t hi = 0u; hi < hll_ext_indices.size(); ++hi) {
        const size_t a = hll_ext_indices[hi];
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        out_aggs[a] = RunSingleHllExtAggOnGpu(state, input, dense_gid, total_groups,
                                              is_ungrouped, ba);
    }
}

} // namespace

bool RunRepRowDedupOnGpu(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                         uint64_t num_rows, DeviceBuffer &d_rep_ids_out,
                         uint64_t &num_unique_out) {
    return RunRepRowDedupInternal(state, key_cols, num_rows, d_rep_ids_out, num_unique_out,
                                  nullptr);
}

bool AssignDenseGroupIdsOnGpu(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                              uint64_t num_rows, DeviceColumn &dense_gid_out,
                              std::vector<DeviceColumn> &unique_keys_out,
                              uint64_t &num_groups_out) {
    unique_keys_out.clear();
    num_groups_out = 0ULL;

    if (num_rows == 0ULL) {
        dense_gid_out = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL,
                                             false, state.device_id);
        unique_keys_out.reserve(key_cols.size());
        for (size_t k = 0u; k < key_cols.size(); ++k) {
            if (key_cols[k].logical_type.IsNested()) {
                unique_keys_out.push_back(
                    MakeAllNullColumnOnGpu(key_cols[k].logical_type, 0ULL, state.device_id));
            } else {
                unique_keys_out.push_back(AllocateDeviceColumn(
                    key_cols[k].logical_type, key_cols[k].dtype, 0ULL, 0ULL, true,
                    state.device_id));
            }
        }
        return true;
    }

    if (key_cols.empty()) {
        num_groups_out = 1ULL;
        dense_gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, num_rows,
                                                state.device_id);
        return true;
    }

    if (num_rows == 1ULL) {
        num_groups_out = 1ULL;
        dense_gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, 1ULL,
                                                state.device_id);
        unique_keys_out.reserve(key_cols.size());
        for (size_t k = 0u; k < key_cols.size(); ++k) {
            unique_keys_out.push_back(ShareColumn(key_cols[k]));
        }
        return true;
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasGroupedAgg() || !api.HasHashJoin() || !papi.HasCorePrimitives() ||
        num_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }

    std::vector<DeviceColumn> norm_cols;
    norm_cols.reserve(key_cols.size());
    for (size_t k = 0u; k < key_cols.size(); ++k) {
        norm_cols.push_back(NormalizeEqualityKeyColumn(state, key_cols[k]));
    }

    std::vector<DeviceColumn> agg_cols;
    if (norm_cols.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) {
        agg_cols.push_back(AssignCompositeGroupIdsHash(state, norm_cols));
    } else {
        agg_cols = std::move(norm_cols);
    }

    DeviceBuffer d_rep_ids;
    uint64_t num_groups = 0ULL;
    if (!RunRepRowDedupOnGpu(state, agg_cols, num_rows, d_rep_ids, num_groups)) {
        return false;
    }

    unique_keys_out.reserve(key_cols.size());
    for (size_t k = 0u; k < key_cols.size(); ++k) {
        unique_keys_out.push_back(
            GatherColumn(key_cols[k], d_rep_ids.As<int32_t>(), num_groups, false, state.device_id));
    }
    num_groups_out = num_groups;

    if (num_groups == 1ULL) {
        dense_gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, num_rows,
                                                state.device_id);
        return true;
    }

    // Build side = representative rows [0..num_groups-1], probe side = all rows [0..num_rows-1].
    const size_t K = agg_cols.size();
    std::vector<DeviceColumn> build_cols;
    build_cols.reserve(K);
    std::vector<TenzzaColumnView> build_views;
    build_views.reserve(K);
    std::vector<TenzzaColumnView> probe_views;
    probe_views.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        DeviceColumn bcol = GatherColumn(agg_cols[k], d_rep_ids.As<int32_t>(), num_groups, false,
                                         state.device_id);
        if (bcol.IsIndexedStoreRef() && !bcol.CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(bcol, state.device_id);
        }
        build_views.push_back(bcol.MakeViewAllowIndexed());
        build_cols.push_back(std::move(bcol));
        probe_views.push_back(agg_cols[k].MakeViewAllowIndexed());
    }

    TenzzaTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(K);
    build_desc.row_count = num_groups;
    build_desc.cols = &build_views[0];

    TenzzaTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(K);
    probe_desc.row_count = num_rows;
    probe_desc.cols = &probe_views[0];

    std::vector<TenzzaJoinKeySpec> jkeys(K);
    for (size_t k = 0u; k < K; ++k) {
        std::memset(&jkeys[k], 0, sizeof(TenzzaJoinKeySpec));
        jkeys[k].build_col_idx = static_cast<uint32_t>(k);
        jkeys[k].probe_col_idx = static_cast<uint32_t>(k);
        jkeys[k].is_not_distinct_from = 1u;
        jkeys[k].cmp_op = TENZZA_JOIN_CMP_EQ;
    }

    TenzzaJoinPlanDesc jplan;
    std::memset(&jplan, 0, sizeof(jplan));
    jplan.join_kind = TENZZA_JOIN_INNER;
    jplan.variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    jplan.num_keys = static_cast<uint32_t>(K);
    jplan.is_not_distinct_from_mask = (K < 32u) ? ((1u << K) - 1u) : 0xFFFFFFFFu;
    jplan.max_output_pairs = num_rows;
    jplan.keys = &jkeys[0];

    DeviceBuffer d_probe_ids(num_rows * sizeof(int32_t), state.device_id);
    DeviceBuffer d_build_ids(num_rows * sizeof(int32_t), state.device_id);
    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    jres.capacity_pairs = num_rows;
    jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
    jres.d_build_row_ids_out = d_build_ids.As<int32_t>();

    const int32_t jrc =
        api.join_core_eval(&build_desc, &probe_desc, &jplan, &jres, state.device_id);
    if (jrc == TENZZA_ERR_CANCELLED) {
        throw InterruptException();
    }
    if (jrc != TENZZA_JOIN_OK || jres.out_match_count != num_rows) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);

    DeviceColumn gids = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, num_rows, 0ULL,
                                             false, state.device_id);
    CheckPrimStatus(
        papi.device_memset(gids.data.Data(), 0, num_rows * sizeof(int64_t), state.device_id),
        "AssignDenseGroupIdsOnGpu:zero_gids");
    TenzzaColumnView wt_view;
    std::memset(&wt_view, 0, sizeof(wt_view));
    wt_view.d_data = d_build_ids.Data();
    wt_view.row_count = num_rows;
    wt_view.dtype = TENZZA_DTYPE_I32;
    wt_view.storage_kind = TENZZA_STORAGE_FLAT;
    TenzzaColumnView dst_view = gids.MakeMutableView();
    const int32_t src = papi.histogram_scatter(
        d_probe_ids.As<uint32_t>(), &wt_view, num_rows, static_cast<uint32_t>(num_rows), &dst_view,
        state.device_id);
    if (src != TENZZA_PRIM_OK) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);
    gids.has_nulls = false;
    dense_gid_out = std::move(gids);
    return true;
}

DeviceColumn AlignColumnByDenseGroupIdOnGpu(ExecRuntimeState &state,
                                            const DeviceColumn &sub_gid_col,
                                            const DeviceColumn &sub_val_col, uint64_t total_groups,
                                            const LogicalType &target_type,
                                            bool fill_zero_if_missing) {
    if (total_groups == 0ULL) {
        if (target_type.IsNested()) {
            return MakeAllNullColumnOnGpu(target_type, 0ULL, state.device_id);
        }
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(target_type, dt)) {
            dt = TENZZA_DTYPE_I64;
        }
        return AllocateDeviceColumn(target_type, dt, 0ULL, 0ULL, true, state.device_id);
    }

    const uint64_t m_sub = sub_gid_col.row_count;
    if (m_sub == 0ULL) {
        if (fill_zero_if_missing) {
            if (target_type.id() == LogicalTypeId::DOUBLE) {
                return MakeConstantColumnOnGpu(Value::DOUBLE(0.0), target_type, total_groups,
                                               state.device_id);
            }
            if (target_type.id() == LogicalTypeId::UINTEGER) {
                return MakeConstantColumnOnGpu(Value::UINTEGER(0u), target_type, total_groups,
                                               state.device_id);
            }
            return MakeConstantColumnOnGpu(Value::BIGINT(0LL), target_type, total_groups,
                                           state.device_id);
        }
        return MakeAllNullColumnOnGpu(target_type, total_groups, state.device_id);
    }
    if (total_groups > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        m_sub > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("AlignColumnByDenseGroupIdOnGpu exceeds 32-bit group limit");
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceColumn gid_u32 = CastColumnOnGpu(state, sub_gid_col, LogicalType::UINTEGER);
    EnsureFlatOnGpu(gid_u32, state.device_id);

    // Compute 1-based slot indices [1 .. m_sub] via inclusive prefix sum of ones.
    DeviceColumn ones =
        MakeConstantColumnOnGpu(Value::INTEGER(1), LogicalType::INTEGER, m_sub, state.device_id);
    DeviceColumn arange1 = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, m_sub, 0ULL,
                                                false, state.device_id);
    TenzzaColumnView ones_v = ones.MakeView();
    TenzzaColumnView arange1_v = arange1.MakeMutableView();
    CheckPrimStatus(papi.prefix_sum(&ones_v, nullptr, 0u, &arange1_v, state.device_id),
                    "AlignColumnByDenseGroupIdOnGpu:prefix_sum");
    state.RecordKernelLaunch(1ULL);

    // Scatter (r + 1) into slot_map[sub_gid[r]]; missing groups remain 0.
    DeviceColumn slot_map = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                                 total_groups, 0ULL, false, state.device_id);
    CheckPrimStatus(
        papi.device_memset(slot_map.data.Data(), 0, total_groups * sizeof(int64_t),
                           state.device_id),
        "AlignColumnByDenseGroupIdOnGpu:zero_slot_map");
    TenzzaColumnView wt_v = arange1.MakeView();
    TenzzaColumnView slot_v = slot_map.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(gid_u32.data.As<uint32_t>(), &wt_v, m_sub,
                                           static_cast<uint32_t>(total_groups), &slot_v,
                                           state.device_id),
                    "AlignColumnByDenseGroupIdOnGpu:scatter");
    state.RecordKernelLaunch(1ULL);

    // Convert 1-based slot_map -> 0-based gather_idx_i32 (missing groups become -1 -> NULL).
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TENZZA_DTYPE_I32;
    prog.num_inputs = 1u;
    prog.max_live_regs = 4u;
    InitExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
    InitExprInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64, 1LL);
    InitExprInstr(prog.instructions[2], TENZZA_EOP_SUBTRACT, 2u, 0u, 1u, TENZZA_DTYPE_I64);
    InitExprInstr(prog.instructions[3], TENZZA_EOP_CAST, 3u, 2u, 0u, TENZZA_DTYPE_I32);
    DeviceColumn gather_idx = RunCompiledProgramOnGpu(
        state, prog, std::vector<const DeviceColumn *>(1u, &slot_map), LogicalType::INTEGER);
    EnsureFlatOnGpu(gather_idx, state.device_id);

    DeviceColumn val_work = ShareColumn(sub_val_col);
    if (!val_work.IsNativeNested() && (val_work.IsStoreRef() || val_work.IsTransientDict())) {
        EnsureFlatOnGpu(val_work, state.device_id);
    }
    DeviceColumn aligned = GatherColumn(val_work, gather_idx.data.As<int32_t>(), total_groups,
                                        /*allow_negative_null=*/true, state.device_id);
    if (aligned.logical_type != target_type) {
        aligned = CastColumnOnGpu(state, aligned, target_type);
    }
    if (fill_zero_if_missing && aligned.has_nulls &&
        (aligned.dtype == TENZZA_DTYPE_I64 || aligned.dtype == TENZZA_DTYPE_F64 ||
         aligned.dtype == TENZZA_DTYPE_U32)) {
        const uint8_t zdt = static_cast<uint8_t>(aligned.dtype);
        TenzzaExprProgramDesc cprog;
        std::memset(&cprog, 0, sizeof(cprog));
        cprog.num_instructions = 3u;
        cprog.output_reg = 2u;
        cprog.output_dtype = zdt;
        cprog.num_inputs = 1u;
        cprog.max_live_regs = 3u;
        InitExprInstr(cprog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, zdt);
        InitExprInstr(cprog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, zdt, 0LL);
        InitExprInstr(cprog.instructions[2], TENZZA_EOP_COALESCE, 2u, 0u, 1u, zdt);
        aligned = RunCompiledProgramOnGpu(
            state, cprog, std::vector<const DeviceColumn *>(1u, &aligned), target_type);
    }
    return aligned;
}

bool TryExecuteCustomDistinctAggregateNode(ExecRuntimeState &state, const ExecNode &node,
                                           DeviceTable &out_table,
                                           DeviceTable *precomputed_input_or_null) {
    if (!NeedsCustomDistinctAggExec(node)) {
        return false;
    }
    CheckQueryCancelled(state.exec_ctx.client);

    if (TryExecuteFastNativeHllExtNode(state, node, out_table, precomputed_input_or_null)) {
        return true;
    }

    bool needs_full_path =
        ((node.has_grouping_sets ||
          node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) &&
         NodeHasM4GeneralAggregates(node));
    for (size_t a = 0u; !needs_full_path && a < node.expressions.size(); ++a) {
        if (node.expressions[a] &&
            node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            if (IsCustomDistinctAggregate(ba) || IsHllExtAggregate(ba)) {
                needs_full_path = true;
            }
        }
    }

    // Fast path: node only needs idempotent DISTINCT stripping and/or order-insensitive ORDER BY
    // stripping — rewrite expressions in-place and delegate straight to native GPU execution!
    if (!needs_full_path) {
        ExecNode rewritten;
        rewritten.kind = node.kind;
        rewritten.original_type = node.original_type;
        rewritten.table_index = node.table_index;
        rewritten.group_index = node.group_index;
        rewritten.aggregate_index = node.aggregate_index;
        rewritten.groupings_index = node.groupings_index;
        rewritten.output_bindings = node.output_bindings;
        rewritten.output_types = node.output_types;
        rewritten.children = node.children;
        rewritten.grouping_sets = node.grouping_sets;
        rewritten.grouping_functions = node.grouping_functions;
        rewritten.has_grouping_sets = node.has_grouping_sets;
        rewritten.has_agg_filters = node.has_agg_filters;
        rewritten.has_estimated_cardinality = node.has_estimated_cardinality;
        rewritten.estimated_cardinality = node.estimated_cardinality;
        rewritten.groups.reserve(node.groups.size());
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            rewritten.groups.push_back(node.groups[g]->Copy());
        }
        rewritten.expressions.reserve(node.expressions.size());
        rewritten.extended_agg_specs.reserve(node.expressions.size());
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string lname = StringUtil::Lower(ba.function.name);
            const bool is_topk_minmax =
                ((lname == "min" || lname == "max") && ba.children.size() == 2u);
            const bool strip_dist =
                ba.IsDistinct() && IsIdempotentDistinctAggName(lname) && !is_topk_minmax;
            const bool strip_ord =
                (ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(lname));
            unique_ptr<BoundAggregateExpression> norm_ba =
                CloneAggregateNormalized(ba, strip_dist, strip_ord, /*strip_filter=*/false, nullptr);
            rewritten.extended_agg_specs.push_back(BuildExecExtSpecFromAgg(*norm_ba));
            rewritten.expressions.push_back(std::move(norm_ba));
        }
        rewritten.has_extended_aggs = true;
        if (NodeHasM4GeneralAggregates(rewritten)) {
            out_table = ExecuteM4GeneralAggregateNode(state, rewritten, precomputed_input_or_null);
            return true;
        }
        if (!TryExecuteExtendedOrGroupingSetsAggregate(state, rewritten, out_table,
                                                       precomputed_input_or_null)) {
            throw NotImplementedException("Normalized DISTINCT/ORDER BY aggregate failed on GPU");
        }
        return true;
    }

    // Full path: materialize and compact input once, then run per-grouping-set GPU dedup + agg.
    DeviceTable input;
    if (precomputed_input_or_null != nullptr) {
        input = std::move(*precomputed_input_or_null);
    } else {
        input = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);

    const size_t G = node.groups.size();
    const size_t A = node.expressions.size();
    const size_t F = node.grouping_functions.size();

    if (!node.has_grouping_sets && G > 0u) {
        auto run_custom_part = [&](DeviceTable &part_in) -> DeviceTable {
            DeviceTable pout;
            if (!TryExecuteCustomDistinctAggregateNode(state, node, pout, &part_in)) {
                throw NotImplementedException("Partitioned custom DISTINCT aggregate slice failed");
            }
            return pout;
        };
        if (ops_detail::TryExecutePartitionedDistinctAggOnInput(state, node, input, nullptr,
                                                                run_custom_part, out_table)) {
            return true;
        }
    }

    if (!node.has_grouping_sets) {
        std::vector<idx_t> all_groups;
        all_groups.reserve(G);
        for (idx_t g = 0; g < G; ++g) {
            all_groups.push_back(g);
        }
        std::vector<DeviceColumn> out_keys;
        std::vector<DeviceColumn> out_aggs;
        uint64_t out_rows = 0ULL;
        ExecuteCustomDistinctGroupingSet(state, node, input, all_groups, out_keys, out_aggs,
                                         out_rows);
        if (out_rows == 0ULL) {
            out_table =
                MakeEmptyDistinctSchemaTable(node.output_types, node.output_bindings,
                                             state.device_id);
            return true;
        }
        out_table = DeviceTable();
        out_table.row_count = out_rows;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.reserve(G + A);
        for (size_t k = 0u; k < out_keys.size(); ++k) {
            out_table.columns.push_back(std::move(out_keys[k]));
        }
        for (size_t a = 0u; a < out_aggs.size(); ++a) {
            out_table.columns.push_back(std::move(out_aggs[a]));
        }
        return true;
    }

    // GROUPING SETS / ROLLUP / CUBE + GROUPING(...) bitmasks.
    vector<GroupingSet> eff_sets = node.grouping_sets;
    if (eff_sets.empty()) {
        GroupingSet full_set;
        for (idx_t g = 0; g < G; ++g) {
            full_set.insert(g);
        }
        eff_sets.push_back(std::move(full_set));
    }

    std::vector<DeviceTable> per_set_tables;
    per_set_tables.reserve(eff_sets.size());
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        const GroupingSet &gset = eff_sets[s];
        std::vector<idx_t> active_groups;
        active_groups.reserve(gset.size());
        std::unordered_map<idx_t, size_t> group_to_active_pos;
        group_to_active_pos.reserve(gset.size());
        for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
            group_to_active_pos[*it] = active_groups.size();
            active_groups.push_back(*it);
        }

        std::vector<DeviceColumn> sub_keys;
        std::vector<DeviceColumn> sub_aggs;
        uint64_t sub_rows = 0ULL;
        ExecuteCustomDistinctGroupingSet(state, node, input, active_groups, sub_keys, sub_aggs,
                                         sub_rows);
        if (sub_rows == 0ULL) {
            continue;
        }

        DeviceTable gs_tbl;
        gs_tbl.row_count = sub_rows;
        gs_tbl.device_id = state.device_id;
        gs_tbl.bindings = node.output_bindings;
        gs_tbl.columns.reserve(G + A + F);
        for (idx_t g = 0; g < G; ++g) {
            const LogicalType &gtype =
                (g < node.output_types.size()) ? node.output_types[g] : node.groups[g]->return_type;
            std::unordered_map<idx_t, size_t>::const_iterator pos_it = group_to_active_pos.find(g);
            if (pos_it != group_to_active_pos.end()) {
                gs_tbl.columns.push_back(std::move(sub_keys[pos_it->second]));
            } else {
                gs_tbl.columns.push_back(MakeAllNullColumnOnGpu(gtype, sub_rows, state.device_id));
            }
        }
        for (size_t a = 0u; a < A; ++a) {
            gs_tbl.columns.push_back(std::move(sub_aggs[a]));
        }
        for (size_t f = 0u; f < F; ++f) {
            const int64_t gval = ComputeGroupingFunctionValue(gset, node.grouping_functions[f]);
            const LogicalType &ftype = (G + A + f < node.output_types.size())
                                           ? node.output_types[G + A + f]
                                           : LogicalType::BIGINT;
            gs_tbl.columns.push_back(
                MakeConstantColumnOnGpu(Value::BIGINT(gval), ftype, sub_rows, state.device_id));
        }
        per_set_tables.push_back(std::move(gs_tbl));
    }

    out_table = ConcatDeviceTablesOnGpu(state, per_set_tables, node.output_types,
                                        node.output_bindings);
    return true;
}

} // namespace tenzza
} // namespace duckdb
