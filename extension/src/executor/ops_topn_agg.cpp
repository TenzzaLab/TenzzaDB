// SPDX-License-Identifier: Apache-2.0
// Fused bounded Top-N over Aggregate with singleton tie-break plateau resolution.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "executor/dag_cte_cache.hpp"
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

using namespace ops_detail;

namespace {

// Returns true iff `fn` is DuckDB's strictly monotonic, bijective integral decompression wrapper
// `__internal_decompress_integral_*(x, min_val) = x + min_val` over an unsigned integral child
// and a non-null constant offset. Preserves exact ASC/DESC ordering and NULL positions.
bool IsStrictMonotonicDecompressIntegral(const BoundFunctionExpression &fn) {
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) {
        return false;
    }
    if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &min_const = fn.children[1]->Cast<BoundConstantExpression>();
    if (min_const.value.IsNull()) {
        return false;
    }
    const std::string lname = StringUtil::Lower(fn.function.name);
    if (lname != "__internal_decompress_integral_smallint" &&
        lname != "__internal_decompress_integral_integer" &&
        lname != "__internal_decompress_integral_bigint" &&
        lname != "__internal_decompress_integral_hugeint" &&
        lname != "__internal_decompress_integral_usmallint" &&
        lname != "__internal_decompress_integral_uinteger" &&
        lname != "__internal_decompress_integral_ubigint" &&
        lname != "__internal_decompress_integral_uhugeint") {
        return false;
    }
    const LogicalTypeId in_id = fn.children[0]->return_type.id();
    return in_id == LogicalTypeId::UTINYINT || in_id == LogicalTypeId::USMALLINT ||
           in_id == LogicalTypeId::UINTEGER || in_id == LogicalTypeId::UBIGINT;
}

const Expression *PeelMonotonicOrderCast(const Expression *expr) {
    while (expr != nullptr) {
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = expr->Cast<BoundFunctionExpression>();
            if (IsStrictMonotonicDecompressIntegral(fn)) {
                expr = fn.children[0].get();
                continue;
            }
            break;
        }
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
            break;
        }
        const BoundCastExpression &ce = expr->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child) {
            break;
        }
        const LogicalTypeId sid = ce.child->return_type.id();
        const LogicalTypeId did = ce.return_type.id();
        const int srank = (sid == LogicalTypeId::TINYINT) ? 1
                        : (sid == LogicalTypeId::SMALLINT) ? 2
                        : (sid == LogicalTypeId::INTEGER) ? 4
                        : (sid == LogicalTypeId::BIGINT) ? 8
                        : (sid == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int drank = (did == LogicalTypeId::TINYINT) ? 1
                        : (did == LogicalTypeId::SMALLINT) ? 2
                        : (did == LogicalTypeId::INTEGER) ? 4
                        : (did == LogicalTypeId::BIGINT) ? 8
                        : (did == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int usrank = (sid == LogicalTypeId::UTINYINT) ? 1
                         : (sid == LogicalTypeId::USMALLINT) ? 2
                         : (sid == LogicalTypeId::UINTEGER) ? 4
                         : (sid == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        const int udrank = (did == LogicalTypeId::UTINYINT) ? 1
                         : (did == LogicalTypeId::USMALLINT) ? 2
                         : (did == LogicalTypeId::UINTEGER) ? 4
                         : (did == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        if ((srank > 0 && drank >= srank) || (usrank > 0 && udrank >= usrank) ||
            (usrank > 0 && drank > usrank) || (sid == did)) {
            expr = ce.child.get();
            continue;
        }
        break;
    }
    return expr;
}

bool ValuesOrderEqual(const Value &a, const Value &b) {
    if (a.IsNull() != b.IsNull()) {
        return false;
    }
    if (a.IsNull()) {
        return true;
    }
    if (a.type().id() == LogicalTypeId::DOUBLE) {
        const double da = DoubleValue::Get(a);
        const double db = DoubleValue::Get(b);
        if (std::isnan(da) && std::isnan(db)) {
            return true;
        }
        if (std::isnan(da) || std::isnan(db)) {
            return false;
        }
        return da == db;
    }
    if (a.type().id() == LogicalTypeId::FLOAT) {
        const float fa = FloatValue::Get(a);
        const float fb = FloatValue::Get(b);
        if (std::isnan(fa) && std::isnan(fb)) {
            return true;
        }
        if (std::isnan(fa) || std::isnan(fb)) {
            return false;
        }
        return fa == fb;
    }
    return a == b;
}

// Peels ONLY strictly injective, total-order-preserving casts (widening integers or exact
// identical LogicalType including DECIMAL width/scale and VARCHAR collation) and strictly
// monotonic integral decompression wrappers (`__internal_decompress_integral_*`).
const Expression *PeelStrictOrderPreservingCast(const Expression *expr) {
    while (expr != nullptr) {
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = expr->Cast<BoundFunctionExpression>();
            if (IsStrictMonotonicDecompressIntegral(fn)) {
                expr = fn.children[0].get();
                continue;
            }
            break;
        }
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
            break;
        }
        const BoundCastExpression &ce = expr->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child) {
            break;
        }
        const LogicalType &st = ce.child->return_type;
        const LogicalType &dt = ce.return_type;
        if (st == dt) {
            expr = ce.child.get();
            continue;
        }
        const LogicalTypeId sid = st.id();
        const LogicalTypeId did = dt.id();
        const int srank = (sid == LogicalTypeId::TINYINT) ? 1
                        : (sid == LogicalTypeId::SMALLINT) ? 2
                        : (sid == LogicalTypeId::INTEGER) ? 4
                        : (sid == LogicalTypeId::BIGINT) ? 8
                        : (sid == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int drank = (did == LogicalTypeId::TINYINT) ? 1
                        : (did == LogicalTypeId::SMALLINT) ? 2
                        : (did == LogicalTypeId::INTEGER) ? 4
                        : (did == LogicalTypeId::BIGINT) ? 8
                        : (did == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int usrank = (sid == LogicalTypeId::UTINYINT) ? 1
                         : (sid == LogicalTypeId::USMALLINT) ? 2
                         : (sid == LogicalTypeId::UINTEGER) ? 4
                         : (sid == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        const int udrank = (did == LogicalTypeId::UTINYINT) ? 1
                         : (did == LogicalTypeId::USMALLINT) ? 2
                         : (did == LogicalTypeId::UINTEGER) ? 4
                         : (did == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        if ((srank > 0 && drank >= srank) || (usrank > 0 && udrank >= usrank) ||
            (usrank > 0 && drank > usrank)) {
            expr = ce.child.get();
            continue;
        }
        break;
    }
    return expr;
}

uint64_t HashGroupKeyValue(const Value &v) {
    if (v.IsNull()) {
        return 0x9E3779B97F4A7C15ULL;
    }
    const LogicalTypeId tid = v.type().id();
    if (tid == LogicalTypeId::DOUBLE) {
        const double d = DoubleValue::Get(v);
        if (std::isnan(d)) {
            return 0x7FF8000000000000ULL;
        }
        if (d == 0.0) {
            return 0ULL;
        }
        uint64_t bits = 0ULL;
        std::memcpy(&bits, &d, sizeof(bits));
        return bits;
    }
    if (tid == LogicalTypeId::FLOAT) {
        const float f = FloatValue::Get(v);
        if (std::isnan(f)) {
            return 0x7FC00000ULL;
        }
        if (f == 0.0f) {
            return 0ULL;
        }
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        return static_cast<uint64_t>(bits);
    }
    if (tid == LogicalTypeId::VARCHAR) {
        return static_cast<uint64_t>(std::hash<std::string>()(StringValue::Get(v)));
    }
    return static_cast<uint64_t>(v.Hash());
}

struct GroupKeyTupleHash {
    size_t operator()(const std::vector<Value> &tuple) const {
        uint64_t h = 0x517CC1B727220A95ULL;
        for (size_t i = 0; i < tuple.size(); ++i) {
            const uint64_t eh = HashGroupKeyValue(tuple[i]);
            h ^= eh + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct GroupKeyTupleEqual {
    bool operator()(const std::vector<Value> &a, const std::vector<Value> &b) const {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!ValuesOrderEqual(a[i], b[i])) {
                return false;
            }
        }
        return true;
    }
};

struct SingletonSecOrderTarget {
    bool is_group_key;
    bool is_constant_one;
    size_t index;
    OrderType order_type;
    OrderByNullType null_order;

    SingletonSecOrderTarget()
        : is_group_key(false),
          is_constant_one(false),
          index(0u),
          order_type(OrderType::ASCENDING),
          null_order(OrderByNullType::NULLS_LAST) {}
};

bool IsSingleRowEvaluableAggFunction(const BoundAggregateExpression &agg,
                                     bool &is_count_star_out,
                                     bool &can_order_on_singleton_out) {
    is_count_star_out = false;
    can_order_on_singleton_out = false;
    if (agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
        return false;
    }
    const std::string lname = StringUtil::Lower(agg.function.name);
    if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
        if (agg.IsDistinct()) {
            return false;
        }
        is_count_star_out = true;
        can_order_on_singleton_out = true;
        return true;
    }
    if (lname == "count") {
        // Both COUNT(x) and COUNT(DISTINCT x) equal (x IS NOT NULL ? 1 : 0) on a 1-row group.
        return !agg.children.empty();
    }
    if (lname == "sum" || lname == "sum_no_overflow") {
        if (agg.IsDistinct() || agg.children.empty()) {
            return false;
        }
        can_order_on_singleton_out = true;
        return true;
    }
    if (lname == "avg") {
        if (agg.IsDistinct() || agg.children.empty()) {
            return false;
        }
        can_order_on_singleton_out = true;
        return true;
    }
    if (lname == "min" || lname == "max") {
        if (agg.children.empty()) {
            return false;
        }
        can_order_on_singleton_out = true;
        return true;
    }
    return false;
}

bool TryPrepareSingletonTieBreakPlan(const ExecNode &topn_node,
                                     const std::vector<const ExecNode *> &proj_chain,
                                     const ExecNode &agg_node, uint32_t order_agg_idx,
                                     std::vector<SingletonSecOrderTarget> &sec_targets_out) {
    sec_targets_out.clear();
    if (topn_node.orders.size() <= 1u || topn_node.orders.size() > TENZZA_SORT_MAX_KEYS) {
        return false;
    }
    if (topn_node.orders[0].type != OrderType::DESCENDING) {
        return false;
    }
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    if (num_keys == 0u || order_agg_idx >= num_aggs) {
        return false;
    }

    // Primary ordered aggregate must be unfiltered COUNT(*) (guaranteed >= 1 per group, == 1 iff
    // the group consists of exactly one surviving input row).
    if (!agg_node.expressions[order_agg_idx] ||
        agg_node.expressions[order_agg_idx]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const BoundAggregateExpression &pri_agg =
        agg_node.expressions[order_agg_idx]->Cast<BoundAggregateExpression>();
    bool pri_is_count_star = false;
    bool pri_orderable = false;
    if (!IsSingleRowEvaluableAggFunction(pri_agg, pri_is_count_star, pri_orderable) ||
        !pri_is_count_star || pri_agg.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    // Verify all aggregates on agg_node are unfiltered and exact on a 1-row singleton.
    std::vector<bool> agg_is_count_star(num_aggs, false);
    std::vector<bool> agg_orderable(num_aggs, false);
    for (size_t a = 0; a < num_aggs; ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        bool is_cs = false;
        bool can_ord = false;
        if (!IsSingleRowEvaluableAggFunction(agg, is_cs, can_ord)) {
            return false;
        }
        agg_is_count_star[a] = is_cs;
        agg_orderable[a] = can_ord;
    }

    // Map every secondary ORDER BY key through proj_chain to an output slot of agg_node.
    sec_targets_out.reserve(topn_node.orders.size() - 1u);
    for (size_t oi = 1u; oi < topn_node.orders.size(); ++oi) {
        const ExecOrderSpec &ord = topn_node.orders[oi];
        if (!ord.expression) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*ord.expression);
        const Expression *cur = PeelStrictOrderPreservingCast(ord.expression.get());
        for (size_t p = 0; p < proj_chain.size(); ++p) {
            const ExecNode *pn = proj_chain[p];
            const Expression *mapped = nullptr;
            if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
                for (size_t i = 0; i < pn->output_bindings.size() && i < pn->expressions.size();
                     ++i) {
                    if (pn->output_bindings[i] == cr.binding) {
                        mapped = pn->expressions[i].get();
                        break;
                    }
                }
            } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
                if (br.index < pn->expressions.size()) {
                    mapped = pn->expressions[br.index].get();
                }
            }
            if (!mapped) {
                return false;
            }
            cur = PeelStrictOrderPreservingCast(mapped);
        }

        size_t agg_slot = std::numeric_limits<size_t>::max();
        if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &ref = cur->Cast<BoundColumnRefExpression>();
            for (size_t s = 0; s < agg_node.output_bindings.size() && s < num_keys + num_aggs;
                 ++s) {
                if (agg_node.output_bindings[s] == ref.binding) {
                    agg_slot = s;
                    break;
                }
            }
        } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
            if (br.index < num_keys + num_aggs) {
                agg_slot = static_cast<size_t>(br.index);
            }
        }
        if (agg_slot == std::numeric_limits<size_t>::max()) {
            return false;
        }

        SingletonSecOrderTarget tgt;
        tgt.order_type = ord.type;
        tgt.null_order = ord.null_order;
        if (agg_slot < num_keys) {
            tgt.is_group_key = true;
            tgt.index = agg_slot;
        } else {
            const size_t aidx = agg_slot - num_keys;
            if (aidx >= num_aggs || !agg_orderable[aidx]) {
                return false;
            }
            tgt.is_group_key = false;
            tgt.is_constant_one = agg_is_count_star[aidx];
            tgt.index = aidx;
        }
        sec_targets_out.push_back(tgt);
    }
    return true;
}

bool TryBindSingletonSecSortColumn(const DeviceTable &work_table,
                                   const std::vector<PreparedAggItem> &items,
                                   const SingletonSecOrderTarget &tgt,
                                   DeviceColumn &col_out, bool &needs_f64_cast_out) {
    needs_f64_cast_out = false;
    if (tgt.is_group_key) {
        if (tgt.index >= work_table.columns.size()) {
            return false;
        }
        col_out = ShareColumn(work_table.columns[tgt.index]);
        return true;
    }
    if (tgt.index >= items.size()) {
        return false;
    }
    const PreparedAggItem &it = items[tgt.index];
    if (!it.has_value_col || it.value_col_idx >= work_table.columns.size()) {
        return false;
    }
    const DeviceColumn &val_col = work_table.columns[it.value_col_idx];
    if (it.agg_op == TENZZA_AGG_OP_MIN || it.agg_op == TENZZA_AGG_OP_MAX) {
        if (val_col.logical_type != it.return_type) {
            return false;
        }
        col_out = ShareColumn(val_col);
        return true;
    }
    if (it.agg_op == TENZZA_AGG_OP_SUM_I128) {
        const LogicalType &vt = val_col.logical_type;
        const LogicalType &rt = it.return_type;
        const bool int_widen = vt.IsIntegral() && rt.IsIntegral();
        const bool dec_same_scale =
            (vt.id() == LogicalTypeId::DECIMAL && rt.id() == LogicalTypeId::DECIMAL &&
             DecimalType::GetScale(vt) == DecimalType::GetScale(rt));
        if (!int_widen && !dec_same_scale) {
            return false;
        }
        col_out = ShareColumn(val_col);
        return true;
    }
    if (it.agg_op == TENZZA_AGG_OP_SUM_F64) {
        if (val_col.dtype == TENZZA_DTYPE_F64 ||
            (val_col.dtype == TENZZA_DTYPE_F32 && it.return_type.id() == LogicalTypeId::DOUBLE)) {
            col_out = ShareColumn(val_col);
            return true;
        }
        return false;
    }
    if (it.agg_op == TENZZA_AGG_OP_AVG) {
        if (it.return_type.id() != LogicalTypeId::DOUBLE) {
            return false;
        }
        const LogicalTypeId vid = val_col.logical_type.id();
        const bool lossless_to_f64 =
            (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
             vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::UTINYINT ||
             vid == LogicalTypeId::USMALLINT || vid == LogicalTypeId::UINTEGER ||
             vid == LogicalTypeId::FLOAT || vid == LogicalTypeId::DOUBLE);
        col_out = ShareColumn(val_col);
        needs_f64_cast_out = !lossless_to_f64;
        return true;
    }
    return false;
}

Value EvalSingleRowAggValue(const PreparedAggItem &item, const Value &input_val,
                            const LogicalType &target_type) {
    if (item.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
        Value one = Value::BIGINT(1LL);
        return (target_type == LogicalType::BIGINT) ? one : one.DefaultCastAs(target_type);
    }
    if (item.agg_op == TENZZA_AGG_OP_COUNT || item.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
        Value cnt = Value::BIGINT(input_val.IsNull() ? 0LL : 1LL);
        return (target_type == LogicalType::BIGINT) ? cnt : cnt.DefaultCastAs(target_type);
    }
    if (input_val.IsNull()) {
        return Value(target_type);
    }
    if (input_val.type() == target_type) {
        return input_val;
    }
    return input_val.DefaultCastAs(target_type);
}

// Exact Multi-Key Tie-Break Singleton Plateau Fast Path:
// When A7's COUNT(*) DESC candidate window hits a tie plateau at COUNT(*) == 1 (meaning strictly
// fewer than `need_top` multi-row groups exist in the entire table, and all remaining groups are
// 1-row singletons):
//   1. Extract all `ge2` groups with COUNT(*) >= 2 from `agg_out` and sum their total base rows
//      `sum_ge2_rows`. Verify `top_m = (need_top - ge2) + sum_ge2_rows <= 4096`.
//   2. Select exact Top-`top_m` surviving base rows ordered by secondary keys `orders[1..end]`
//      via GPU SortV2 Top-K (using its fast radix-histogram pre-filter).
//   3. Gather ONLY those `top_m <= 4096` base rows, skip rows matching any `ge2` key tuple,
//      take the first `need_top - ge2` true singleton rows, and emit exact 1-row aggregate values.
//   4. Combine the `ge2` groups + `need_singletons` rows (<= need_top rows), upload to GPU,
//      apply `proj_chain`, and finish with exact `ExecuteSortOrTopNOnTable`.
bool TryResolveSingletonTiePlateau(ExecRuntimeState &state, const ExecNode &topn_node,
                                   const std::vector<const ExecNode *> &proj_chain,
                                   const ExecNode &agg_node, uint32_t order_agg_idx,
                                   uint64_t need_top,
                                   const std::vector<SingletonSecOrderTarget> &sec_targets,
                                   const DeviceTable &agg_out,
                                   CapturedAggWorkTable &captured_work,
                                   DeviceTable &out_table) {
    const uint64_t kMaxSingletonTopM = 4096ULL;
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    if (!captured_work.valid || need_top == 0ULL || need_top > kMaxSingletonTopM ||
        agg_out.row_count == 0ULL || agg_out.columns.size() != num_keys + num_aggs ||
        captured_work.items.size() != num_aggs ||
        captured_work.work_table.columns.size() < num_keys ||
        captured_work.work_table.row_count == 0ULL) {
        return false;
    }

    const DeviceTable &work_table = captured_work.work_table;
    for (size_t k = 0; k < num_keys; ++k) {
        if (work_table.columns[k].logical_type != agg_out.columns[k].logical_type ||
            work_table.columns[k].IsIndexedStoreRef() || work_table.columns[k].IsNativeNested() ||
            work_table.columns[k].IsTransientDict()) {
            return false;
        }
    }

    // Step A: Scan agg_out's primary COUNT(*) column to count exact `ge2` multi-row groups and
    // verify `top_m = (need_top - ge2) + sum_ge2_rows <= 4096`.
    const DeviceColumn &pri_col = agg_out.columns[num_keys + order_agg_idx];
    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    uint64_t ge2 = 0ULL;
    uint64_t sum_ge2_rows = 0ULL;
    int64_t prev_cnt = std::numeric_limits<int64_t>::max();
    Vector cnt_vec(pri_col.logical_type);
    for (uint64_t off = 0ULL; off < agg_out.row_count; off += batch_cap) {
        const uint64_t batch = std::min<uint64_t>(batch_cap, agg_out.row_count - off);
        DownloadColumnToVector(pri_col, off, batch, state.device_id, cnt_vec);
        for (uint64_t i = 0ULL; i < batch; ++i) {
            const Value v = cnt_vec.GetValue(static_cast<idx_t>(i));
            if (v.IsNull()) {
                return false;
            }
            const int64_t c = v.GetValue<int64_t>();
            if (c < 1LL || c > prev_cnt) {
                return false;
            }
            prev_cnt = c;
            if (c >= 2LL) {
                ++ge2;
                const uint64_t cu = static_cast<uint64_t>(c);
                if (cu > kMaxSingletonTopM || sum_ge2_rows > kMaxSingletonTopM - cu) {
                    return false;
                }
                sum_ge2_rows += cu;
            }
        }
    }
    if (ge2 >= need_top) {
        return false;
    }
    const uint64_t need_singletons = need_top - ge2;
    if (need_singletons > kMaxSingletonTopM ||
        sum_ge2_rows > kMaxSingletonTopM - need_singletons) {
        return false;
    }
    const uint64_t top_m = need_singletons + sum_ge2_rows;

    // Bind secondary sort key columns on `work_table` BEFORE downloading `ge2` rows so any
    // unsupported secondary key bails out cleanly with zero wasted transfers.
    std::vector<DeviceColumn> raw_sec_cols;
    std::vector<uint8_t> sec_needs_f64_cast;
    std::vector<uint32_t> sec_order_flags;
    raw_sec_cols.reserve(sec_targets.size());
    sec_needs_f64_cast.reserve(sec_targets.size());
    sec_order_flags.reserve(sec_targets.size());
    for (size_t i = 0; i < sec_targets.size(); ++i) {
        const SingletonSecOrderTarget &tgt = sec_targets[i];
        if (tgt.is_constant_one) {
            continue;
        }
        DeviceColumn scol;
        bool need_f64 = false;
        if (!TryBindSingletonSecSortColumn(work_table, captured_work.items, tgt, scol, need_f64)) {
            return false;
        }
        uint32_t fl =
            (tgt.order_type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
        if (tgt.null_order == OrderByNullType::NULLS_LAST ||
            tgt.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TENZZA_ORDER_NULLS_LAST;
        } else {
            fl |= TENZZA_ORDER_NULLS_FIRST;
        }
        raw_sec_cols.push_back(std::move(scol));
        sec_needs_f64_cast.push_back(need_f64 ? 1u : 0u);
        sec_order_flags.push_back(fl);
    }

    // Download the `ge2` multi-row groups (if any) directly into `combined_coll` and populate
    // the exact host lookup set of `ge2` group key tuples.
    vector<LogicalType> agg_out_types;
    agg_out_types.reserve(agg_out.columns.size());
    for (size_t c = 0; c < agg_out.columns.size(); ++c) {
        agg_out_types.push_back(agg_out.columns[c].logical_type);
    }
    ColumnDataCollection combined_coll(state.exec_ctx.client, agg_out_types);
    ColumnDataAppendState combined_append;
    combined_coll.InitializeAppend(combined_append);

    std::unordered_set<std::vector<Value>, GroupKeyTupleHash, GroupKeyTupleEqual> ge2_keys;
    if (ge2 > 0ULL) {
        ge2_keys.reserve(static_cast<size_t>(ge2) * 2u + 8u);
        DataChunk ge2_chunk;
        ge2_chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_out_types);
        for (uint64_t off = 0ULL; off < ge2; off += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, ge2 - off);
            ge2_chunk.Reset();
            for (size_t c = 0; c < agg_out.columns.size(); ++c) {
                DownloadColumnToVector(agg_out.columns[c], off, batch, state.device_id,
                                          ge2_chunk.data[c]);
            }
            ge2_chunk.SetCardinality(static_cast<idx_t>(batch));
            for (idx_t r = 0; r < static_cast<idx_t>(batch); ++r) {
                std::vector<Value> gk;
                gk.reserve(num_keys);
                for (size_t k = 0; k < num_keys; ++k) {
                    gk.push_back(ge2_chunk.GetValue(static_cast<idx_t>(k), r));
                }
                ge2_keys.insert(std::move(gk));
            }
            combined_coll.Append(combined_append, ge2_chunk);
        }
        if (ge2_keys.size() != static_cast<size_t>(ge2)) {
            return false;
        }
    }

    // Step B: Select exact Top-`top_m` surviving base rows ordered by secondary keys on GPU.
    DeviceBuffer d_win_base_rids;
    uint64_t win_count = 0ULL;
    uint64_t total_surviving = work_table.row_count;
    DeviceBuffer d_surv_ids;
    bool filtered_subset = false;

    if (work_table.has_filter_bitmask) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        d_surv_ids.Allocate(work_table.row_count * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(papi.select_nonzero(nullptr, work_table.filter_bitmask.As<uint64_t>(),
                                           work_table.row_count, d_surv_ids.As<uint32_t>(),
                                           &total_surviving, state.device_id),
                       "TryResolveSingletonTiePlateau:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (total_surviving == 0ULL) {
            return false;
        }
        filtered_subset = (total_surviving < work_table.row_count);
    }

    if (raw_sec_cols.empty()) {
        // Every secondary key is constant COUNT(*) == 1 on singletons; take first `top_m` rows.
        win_count = std::min<uint64_t>(top_m, total_surviving);
        if (filtered_subset) {
            d_win_base_rids = std::move(d_surv_ids);
        } else {
            d_win_base_rids = MakeArangeI32OnGpu(0LL, win_count, state.device_id);
        }
    } else {
        bool any_sec_varchar_ref = false;
        for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
            if (raw_sec_cols[i].dtype == TENZZA_DTYPE_VARCHAR && raw_sec_cols[i].IsStoreRef()) {
                any_sec_varchar_ref = true;
                break;
            }
        }
        const bool use_zero_copy_masked_sort =
            filtered_subset && any_sec_varchar_ref && total_surviving > 10000000ULL &&
            raw_sec_cols.size() < TENZZA_SORT_MAX_KEYS;

        DeviceTable key_table;
        key_table.device_id = state.device_id;
        std::vector<TenzzaSortKeySpec> key_specs;
        key_specs.reserve(raw_sec_cols.size() + (use_zero_copy_masked_sort ? 1u : 0u));

        if (use_zero_copy_masked_sort) {
            key_table.row_count = work_table.row_count;
            // Convert packed filter_bitmask to a non-null U8 flag (1 = surviving, 0 = filtered)
            // DESC so all `total_surviving` rows strictly precede masked-out rows without
            // eagerly unpacking >4 GiB of compressed VARCHAR store-refs.
            DeviceColumn mask_holder = AllocateDeviceColumn(
                LogicalType::UTINYINT, TENZZA_DTYPE_U8, work_table.row_count, 0ULL, false,
                state.device_id);
            mask_holder.valid_bits = work_table.filter_bitmask.Share();
            mask_holder.has_nulls = true;

            TenzzaExprProgramDesc flag_prog;
            std::memset(&flag_prog, 0, sizeof(flag_prog));
            flag_prog.num_instructions = 5u;
            flag_prog.output_reg = 4u;
            flag_prog.output_dtype = TENZZA_DTYPE_U8;
            flag_prog.num_inputs = 1u;
            flag_prog.max_live_regs = 5u;
            flag_prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
            flag_prog.instructions[0].dst_reg = 0u;
            flag_prog.instructions[0].src0_reg = 0u;
            flag_prog.instructions[0].result_type = TENZZA_DTYPE_U8;
            flag_prog.instructions[1].opcode = TENZZA_EOP_IS_NOT_NULL;
            flag_prog.instructions[1].dst_reg = 1u;
            flag_prog.instructions[1].src0_reg = 0u;
            flag_prog.instructions[1].result_type = TENZZA_DTYPE_BOOL;
            flag_prog.instructions[2].opcode = TENZZA_EOP_CONSTANT;
            flag_prog.instructions[2].dst_reg = 2u;
            flag_prog.instructions[2].result_type = TENZZA_DTYPE_U8;
            flag_prog.instructions[2].imm_i64 = 1LL;
            flag_prog.instructions[3].opcode = TENZZA_EOP_CONSTANT;
            flag_prog.instructions[3].dst_reg = 3u;
            flag_prog.instructions[3].result_type = TENZZA_DTYPE_U8;
            flag_prog.instructions[3].imm_i64 = 0LL;
            flag_prog.instructions[4].opcode = TENZZA_EOP_CASE_WHEN;
            flag_prog.instructions[4].dst_reg = 4u;
            flag_prog.instructions[4].src0_reg = 1u;
            flag_prog.instructions[4].src1_reg = 2u;
            flag_prog.instructions[4].src2_reg = 3u;
            flag_prog.instructions[4].result_type = TENZZA_DTYPE_U8;
            std::vector<const DeviceColumn *> flag_in(1u, &mask_holder);
            DeviceColumn surv_flag =
                RunCompiledProgramOnGpu(state, flag_prog, flag_in, LogicalType::UTINYINT);

            TenzzaSortKeySpec ks0;
            std::memset(&ks0, 0, sizeof(ks0));
            ks0.col_idx = 0u;
            ks0.order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST;
            key_table.columns.push_back(std::move(surv_flag));
            key_specs.push_back(ks0);

            for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
                DeviceColumn kcol = (sec_needs_f64_cast[i] != 0u)
                                           ? CastColumnOnGpu(state, raw_sec_cols[i],
                                                             LogicalType::DOUBLE)
                                           : std::move(raw_sec_cols[i]);
                TenzzaSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                ks.order_flags = sec_order_flags[i];
                key_table.columns.push_back(std::move(kcol));
                key_specs.push_back(ks);
            }
        } else if (filtered_subset) {
            // Compact ONLY the secondary sort key columns to surviving rows so SortV2's fast
            // GPU Top-K radix-histogram pre-filter fires directly on secondary key 0.
            key_table.row_count = total_surviving;
            for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
                DeviceColumn compacted = GatherColumn(
                    raw_sec_cols[i], d_surv_ids.As<int32_t>(), total_surviving, false,
                    state.device_id);
                if (sec_needs_f64_cast[i] != 0u) {
                    compacted = CastColumnOnGpu(state, compacted, LogicalType::DOUBLE);
                }
                TenzzaSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                ks.order_flags = sec_order_flags[i];
                key_table.columns.push_back(std::move(compacted));
                key_specs.push_back(ks);
            }
        } else {
            key_table.row_count = work_table.row_count;
            for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
                DeviceColumn kcol = (sec_needs_f64_cast[i] != 0u)
                                           ? CastColumnOnGpu(state, raw_sec_cols[i],
                                                             LogicalType::DOUBLE)
                                           : std::move(raw_sec_cols[i]);
                TenzzaSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                ks.order_flags = sec_order_flags[i];
                key_table.columns.push_back(std::move(kcol));
                key_specs.push_back(ks);
            }
        }

        const uint64_t sort_limit = std::min<uint64_t>(top_m, total_surviving);
        std::vector<TenzzaColumnView> key_views;
        const TenzzaTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

        TenzzaSortPlanDesc plan;
        std::memset(&plan, 0, sizeof(plan));
        plan.num_keys = static_cast<uint32_t>(key_specs.size());
        plan.stable_tiebreak = 1u;
        plan.has_limit = 1u;
        plan.limit_k = sort_limit;
        plan.offset_m = 0ULL;
        plan.keys = &key_specs[0];

        DeviceBuffer d_topn_pos(sort_limit * sizeof(uint32_t), state.device_id);
        DispatchSortMultiKey(key_desc, plan, d_topn_pos.As<uint32_t>(), &win_count,
                               state.device_id);
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        state.RecordKernelLaunch(1ULL);

        if (win_count == 0ULL) {
            return false;
        }
        if (filtered_subset && !use_zero_copy_masked_sort) {
            d_win_base_rids.Allocate(win_count * sizeof(uint32_t), state.device_id);
            TenzzaColumnView surv_view;
            std::memset(&surv_view, 0, sizeof(surv_view));
            surv_view.d_data = d_surv_ids.Data();
            surv_view.row_count = total_surviving;
            surv_view.dtype = TENZZA_DTYPE_U32;
            surv_view.storage_kind = TENZZA_STORAGE_FLAT;

            TenzzaColumnView mapped_view;
            std::memset(&mapped_view, 0, sizeof(mapped_view));
            mapped_view.d_data = d_win_base_rids.Data();
            mapped_view.row_count = win_count;
            mapped_view.dtype = TENZZA_DTYPE_U32;
            mapped_view.storage_kind = TENZZA_STORAGE_FLAT;

            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(papi.gather(&surv_view, d_topn_pos.As<int32_t>(), win_count, 0u,
                                       &mapped_view, state.device_id),
                           "TryResolveSingletonTiePlateau:map_rids");
            state.RecordKernelLaunch(1ULL);
        } else {
            d_win_base_rids = std::move(d_topn_pos);
        }
    }

    if (win_count == 0ULL) {
        return false;
    }

    // Step C: Gather ONLY those `win_count` (<= top_m <= 4096) rows of `work_table` on GPU and
    // download to host; skip rows matching any `ge2` key tuple and collect exact `need_singletons`.
    DeviceTable win_tbl;
    win_tbl.row_count = win_count;
    win_tbl.device_id = state.device_id;
    win_tbl.columns.reserve(work_table.columns.size());
    vector<LogicalType> work_types;
    work_types.reserve(work_table.columns.size());
    for (size_t c = 0; c < work_table.columns.size(); ++c) {
        win_tbl.columns.push_back(GatherColumn(work_table.columns[c],
                                                  d_win_base_rids.As<int32_t>(), win_count, false,
                                                  state.device_id));
        work_types.push_back(work_table.columns[c].logical_type);
    }

    ColumnDataCollection win_coll(state.exec_ctx.client, work_types);
    DownloadTableToCollection(state.exec_ctx.client, win_tbl, state.device_id, win_coll);

    std::unordered_set<std::vector<Value>, GroupKeyTupleHash, GroupKeyTupleEqual> seen_singletons;
    seen_singletons.reserve(static_cast<size_t>(need_singletons) * 2u + 8u);

    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_out_types);
    idx_t out_row = 0;
    uint64_t picked_singletons = 0ULL;

    ColumnDataScanState scan_state;
    win_coll.InitializeScan(scan_state);
    DataChunk scan_chunk;
    win_coll.InitializeScanChunk(scan_chunk);
    while (picked_singletons < need_singletons && win_coll.Scan(scan_state, scan_chunk)) {
        const idx_t cnt = scan_chunk.size();
        for (idx_t r = 0; r < cnt && picked_singletons < need_singletons; ++r) {
            std::vector<Value> row_key;
            row_key.reserve(num_keys);
            for (size_t k = 0; k < num_keys; ++k) {
                row_key.push_back(scan_chunk.GetValue(static_cast<idx_t>(k), r));
            }
            if (!ge2_keys.empty() && ge2_keys.find(row_key) != ge2_keys.end()) {
                continue;
            }
            if (seen_singletons.find(row_key) != seen_singletons.end()) {
                // Defensive self-check: a duplicate singleton key indicates a contract mismatch.
                return false;
            }
            for (size_t k = 0; k < num_keys; ++k) {
                out_chunk.SetValue(static_cast<idx_t>(k), out_row, row_key[k]);
            }
            seen_singletons.insert(std::move(row_key));

            for (size_t a = 0; a < num_aggs; ++a) {
                const PreparedAggItem &it = captured_work.items[a];
                Value raw_in;
                if (it.has_value_col) {
                    raw_in = scan_chunk.GetValue(static_cast<idx_t>(it.value_col_idx), r);
                }
                const Value agg_val = EvalSingleRowAggValue(it, raw_in, agg_out_types[num_keys + a]);
                out_chunk.SetValue(static_cast<idx_t>(num_keys + a), out_row, agg_val);
            }
            ++out_row;
            ++picked_singletons;
            if (out_row == STANDARD_VECTOR_SIZE) {
                out_chunk.SetCardinality(out_row);
                combined_coll.Append(combined_append, out_chunk);
                out_chunk.Reset();
                out_row = 0;
            }
        }
    }
    if (out_row > 0) {
        out_chunk.SetCardinality(out_row);
        combined_coll.Append(combined_append, out_chunk);
    }

    if (win_count == top_m && picked_singletons < need_singletons) {
        return false;
    }
    if (combined_coll.Count() == 0) {
        return false;
    }

    // Step D: Release large input column refs, upload tiny combined `<= need_top` table to GPU,
    // apply `proj_chain`, and finish with exact `ExecuteSortOrTopNOnTable` (sorting `ge2` rows
    // among themselves and enforcing exact LIMIT/OFFSET and projection_map).
    const vector<ColumnBinding> agg_bindings = agg_out.bindings;
    captured_work = CapturedAggWorkTable();

    DeviceTable stage = UploadCollectionToTable(combined_coll, agg_bindings, state.device_id);
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
    }
    out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(stage));
    return true;
}


static const size_t kMaxHavingTopNProjDepth = 4u;
static const size_t kMaxHavingTopNInlinedNodes = 256u;

bool IsNodeCteCachedTopNAgg(const ExecRuntimeState &state, const ExecNode &node) {
    return state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(node) != nullptr;
}

void FlattenHavingAndExprs(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.type == ExpressionType::CONJUNCTION_AND) {
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (conj.children[i]) {
                    FlattenHavingAndExprs(*conj.children[i], out);
                }
            }
            return;
        }
    }
    out.push_back(&expr);
}

bool InlineSingleProjLayerTopNAgg(unique_ptr<Expression> &expr_ptr,
                                  const ExecNode &proj_node,
                                  size_t &budget) {
    if (!expr_ptr || budget == 0u) {
        return false;
    }
    --budget;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < proj_node.output_bindings.size() && i < proj_node.expressions.size();
             ++i) {
            if (proj_node.output_bindings[i] == cr.binding && proj_node.expressions[i]) {
                expr_ptr = proj_node.expressions[i]->Copy();
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx < proj_node.expressions.size() && proj_node.expressions[idx]) {
            expr_ptr = proj_node.expressions[idx]->Copy();
            return true;
        }
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineSingleProjLayerTopNAgg(child, proj_node, budget)) {
            ok = false;
        }
    });
    return ok;
}

bool NormalizeTableBoundRefsToColRefs(unique_ptr<Expression> &expr_ptr,
                                      const DeviceTable &tbl) {
    if (!expr_ptr) {
        return false;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= tbl.columns.size() || idx >= tbl.bindings.size()) {
            return false;
        }
        expr_ptr = make_uniq<BoundColumnRefExpression>(
            tbl.columns[static_cast<size_t>(idx)].logical_type,
            tbl.bindings[static_cast<size_t>(idx)]);
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !NormalizeTableBoundRefsToColRefs(child, tbl)) {
            ok = false;
        }
    });
    return ok;
}

void MarkUncondUpperProjRefs(const Expression &expr, const ExecNode &proj_node,
                             std::vector<uint8_t> &strict_used_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            for (size_t i = 0u; i < proj_node.output_bindings.size() && i < strict_used_out.size();
                 ++i) {
                if (proj_node.output_bindings[i] == cr.binding) {
                    strict_used_out[i] = 1u;
                    break;
                }
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < strict_used_out.size()) {
            strict_used_out[static_cast<size_t>(idx)] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION) {
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR &&
        expr.Cast<BoundOperatorExpression>().GetExpressionType() ==
            ExpressionType::OPERATOR_COALESCE) {
        return;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION &&
        StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name) == "nullif") {
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        MarkUncondUpperProjRefs(child, proj_node, strict_used_out);
    });
}

// Peels a single column expression through `upper_projs`, optional `having_filter` (projection_map),
// and `lower_projs` down to `agg_node` output slot index `[0, num_keys + num_aggs)`.
bool ResolveOrderExprToAggSlot(const Expression *expr,
                               const std::vector<const ExecNode *> &upper_projs,
                               const ExecNode *having_filter_or_null,
                               const std::vector<const ExecNode *> &lower_projs,
                               const ExecNode &agg_node, bool allow_monotonic_cast,
                               size_t &agg_slot_out) {
    const Expression *cur = allow_monotonic_cast ? PeelMonotonicOrderCast(expr) : expr;
    for (size_t p = 0u; p < upper_projs.size(); ++p) {
        const ExecNode *pn = upper_projs[p];
        const Expression *mapped = nullptr;
        if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
            for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
                if (pn->output_bindings[i] == cr.binding) {
                    mapped = pn->expressions[i].get();
                    break;
                }
            }
        } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
            if (br.index < pn->expressions.size()) {
                mapped = pn->expressions[br.index].get();
            }
        }
        if (!mapped) {
            return false;
        }
        cur = allow_monotonic_cast ? PeelMonotonicOrderCast(mapped) : mapped;
    }

    // If `having_filter_or_null` has a projection_map and `cur` is a BOUND_REF into the filter's
    // projected output, translate the index back to the filter child's slot index.
    bool translated_filter_ref = false;
    idx_t filter_child_slot = 0;
    if (having_filter_or_null != nullptr && !having_filter_or_null->projection_map.empty() &&
        cur != nullptr && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
        if (idx >= having_filter_or_null->projection_map.size()) {
            return false;
        }
        filter_child_slot = having_filter_or_null->projection_map[idx];
        translated_filter_ref = true;
    }

    for (size_t p = 0u; p < lower_projs.size(); ++p) {
        const ExecNode *pn = lower_projs[p];
        const Expression *mapped = nullptr;
        if (translated_filter_ref) {
            if (filter_child_slot < pn->expressions.size()) {
                mapped = pn->expressions[filter_child_slot].get();
            }
            translated_filter_ref = false;
        } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
            for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
                if (pn->output_bindings[i] == cr.binding) {
                    mapped = pn->expressions[i].get();
                    break;
                }
            }
        } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
            if (br.index < pn->expressions.size()) {
                mapped = pn->expressions[br.index].get();
            }
        }
        if (!mapped) {
            return false;
        }
        cur = allow_monotonic_cast ? PeelMonotonicOrderCast(mapped) : mapped;
    }

    const size_t total_slots = agg_node.groups.size() + agg_node.expressions.size();
    if (translated_filter_ref) {
        if (filter_child_slot < total_slots) {
            agg_slot_out = static_cast<size_t>(filter_child_slot);
            return true;
        }
        return false;
    }
    if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
        for (size_t s = 0u; s < total_slots && s < agg_node.output_bindings.size(); ++s) {
            if (agg_node.output_bindings[s] == cr.binding) {
                agg_slot_out = s;
                return true;
            }
        }
    } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
        if (br.index < total_slots) {
            agg_slot_out = static_cast<size_t>(br.index);
            return true;
        }
    }
    return false;
}

// Extracts `min_group_count` from `having_filter` across `0..4` `lower_projs` by delegating to
// the shared `ops_detail::ExtractHavingMinGroupCount` helper.
uint64_t ExtractHavingMinCountMultiProj(const ExecNode &agg_node,
                                        const std::vector<const ExecNode *> &lower_projs,
                                        const vector<unique_ptr<Expression>> &filter_exprs) {
    if (lower_projs.empty()) {
        return ops_detail::ExtractHavingMinGroupCount(agg_node, nullptr, filter_exprs);
    }
    if (lower_projs.size() == 1u) {
        return ops_detail::ExtractHavingMinGroupCount(agg_node, lower_projs[0], filter_exprs);
    }
    vector<unique_ptr<Expression>> inlined;
    inlined.reserve(filter_exprs.size());
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (!filter_exprs[i]) {
            continue;
        }
        unique_ptr<Expression> cp = filter_exprs[i]->Copy();
        size_t budget = kMaxHavingTopNInlinedNodes;
        bool ok = true;
        for (size_t p = 0u; p + 1u < lower_projs.size() && ok; ++p) {
            ok = InlineSingleProjLayerTopNAgg(cp, *lower_projs[p], budget);
        }
        if (ok) {
            inlined.push_back(std::move(cp));
        }
    }
    return ops_detail::ExtractHavingMinGroupCount(agg_node, lower_projs.back(), inlined);
}

// Returns true iff EVERY conjunct in `filter_exprs` is strictly subsumed by `COUNT(*) >= min_cnt`
// on a single unfiltered, non-distinct `COUNT(*)` aggregate (`count_star_agg_idx_out`).
// Used for Case A exactness split so zero residual predicates are dropped silently.
bool IsHavingStrictlySubsumedByCountStarMin(const ExecNode &agg_node,
                                            const std::vector<const ExecNode *> &lower_projs,
                                            const vector<unique_ptr<Expression>> &filter_exprs,
                                            uint64_t min_cnt,
                                            uint32_t &count_star_agg_idx_out) {
    count_star_agg_idx_out = std::numeric_limits<uint32_t>::max();
    if (filter_exprs.empty()) {
        return false;
    }
    std::vector<const Expression *> flat;
    flat.reserve(filter_exprs.size());
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (filter_exprs[i]) {
            FlattenHavingAndExprs(*filter_exprs[i], flat);
        }
    }
    if (flat.empty()) {
        return false;
    }

    auto peel_widening_int_cast = [](const Expression *e) -> const Expression * {
        for (int depth = 0; depth < 4 && e != nullptr; ++depth) {
            if (e->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
                break;
            }
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) {
                break;
            }
            const LogicalTypeId src_id = ce.child->return_type.id();
            const LogicalTypeId dst_id = ce.return_type.id();
            const bool safe_widen =
                (src_id == LogicalTypeId::BIGINT && dst_id == LogicalTypeId::HUGEINT) ||
                (src_id == LogicalTypeId::INTEGER &&
                 (dst_id == LogicalTypeId::BIGINT || dst_id == LogicalTypeId::HUGEINT));
            if (!safe_widen) {
                break;
            }
            e = ce.child.get();
        }
        return e;
    };

    const size_t num_keys = agg_node.groups.size();
    std::vector<const ExecNode *> empty_upper;
    uint32_t matched_idx = std::numeric_limits<uint32_t>::max();
    uint64_t max_implied = 0ULL;

    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
            return false;
        }
        const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            return false;
        }
        ExpressionType op = cmp.GetExpressionType();
        const Expression *col_side = nullptr;
        const BoundConstantExpression *ce = nullptr;
        if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            col_side = cmp.left.get();
            ce = &cmp.right->Cast<BoundConstantExpression>();
        } else if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            col_side = cmp.right.get();
            ce = &cmp.left->Cast<BoundConstantExpression>();
            op = FlipGpuComparisonType(op);
        } else {
            return false;
        }
        if (!ce || ce->value.IsNull()) {
            return false;
        }
        // Only `>=` and `>` can be strictly subsumed by `min_group_count` (`==` has upper bound!).
        if (op != ExpressionType::COMPARE_GREATERTHAN &&
            op != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return false;
        }

        const Expression *peeled_col = peel_widening_int_cast(col_side);
        size_t agg_slot = 0u;
        if (!ResolveOrderExprToAggSlot(peeled_col, empty_upper, nullptr, lower_projs, agg_node,
                                       false, agg_slot) ||
            agg_slot < num_keys) {
            return false;
        }
        const uint32_t aidx = static_cast<uint32_t>(agg_slot - num_keys);
        if (aidx >= agg_node.expressions.size() || !agg_node.expressions[aidx] ||
            agg_node.expressions[aidx]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[aidx]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        const bool is_pure_count_star =
            (lname == "count_star" || (lname == "count" && agg.children.empty())) &&
            !agg.IsDistinct() && !agg.filter;
        if (!is_pure_count_star) {
            return false;
        }

        const bool strict_gt = (op == ExpressionType::COMPARE_GREATERTHAN);
        uint64_t implied = 0ULL;
        const LogicalTypeId vid = ce->value.type().id();
        if (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
            vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::BIGINT) {
            const int64_t kv = ce->value.GetValue<int64_t>();
            if (strict_gt) {
                if (kv == std::numeric_limits<int64_t>::max()) {
                    return false;
                }
                implied = (kv <= 0LL) ? 1ULL : (static_cast<uint64_t>(kv) + 1ULL);
            } else {
                implied = (kv <= 1LL) ? 1ULL : static_cast<uint64_t>(kv);
            }
        } else if (vid == LogicalTypeId::UTINYINT || vid == LogicalTypeId::USMALLINT ||
                   vid == LogicalTypeId::UINTEGER || vid == LogicalTypeId::UBIGINT) {
            const uint64_t kv = ce->value.GetValue<uint64_t>();
            if (kv > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            if (strict_gt) {
                if (kv == static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    return false;
                }
                implied = kv + 1ULL;
            } else {
                implied = (kv <= 1ULL) ? 1ULL : kv;
            }
        } else if (vid == LogicalTypeId::HUGEINT) {
            const hugeint_t hv = HugeIntValue::Get(ce->value);
            int64_t kv = 0LL;
            if (!Hugeint::TryCast<int64_t>(hv, kv)) {
                return false;
            }
            if (strict_gt) {
                if (kv == std::numeric_limits<int64_t>::max()) {
                    return false;
                }
                implied = (kv <= 0LL) ? 1ULL : (static_cast<uint64_t>(kv) + 1ULL);
            } else {
                implied = (kv <= 1LL) ? 1ULL : static_cast<uint64_t>(kv);
            }
        } else {
            return false;
        }

        if (implied > max_implied) {
            max_implied = implied;
        }
        if (matched_idx == std::numeric_limits<uint32_t>::max()) {
            matched_idx = aidx;
        } else if (matched_idx != aidx) {
            return false;
        }
    }

    if (matched_idx == std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    if (max_implied > 1ULL && max_implied != min_cnt) {
        return false;
    }
    count_star_agg_idx_out = matched_idx;
    return true;
}

// Applies a HAVING FILTER node on a (small) table, handling projection_map cleanly.
DeviceTable ApplyHavingFilterOnTable(ExecRuntimeState &state, const ExecNode &having_filter,
                                     DeviceTable input) {
    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(having_filter.output_types, having_filter.output_bindings,
                                        state.device_id);
    }
    if (!having_filter.expressions.empty()) {
        EnsureHostTableUploadedToGpu(state, input);
        DeviceColumn pred = EvaluateConjunctionOnGpu(state, input, having_filter.expressions,
                                                     ExprLoweringSite::WHERE_FILTER);
        if (pred.IsStoreRef()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }
        if (pred.dtype != TENZZA_DTYPE_BOOL) {
            pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        }
        DeviceBuffer d_ids(input.row_count * sizeof(uint32_t), state.device_id);
        uint64_t surv = 0ULL;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(),
                                            pred.has_nulls ? pred.valid_bits.As<uint64_t>()
                                                           : nullptr,
                                            input.row_count, d_ids.As<uint32_t>(), &surv,
                                            state.device_id),
                        "ApplyHavingFilterOnTable:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surv == 0ULL) {
            return MakeEmptyTableFromSchema(having_filter.output_types,
                                            having_filter.output_bindings, state.device_id);
        }
        if (surv < input.row_count) {
            input = GatherTable(input, d_ids.As<int32_t>(), surv, false, state.device_id);
        }
    }
    if (having_filter.projection_map.empty()) {
        input.bindings = having_filter.output_bindings;
        return input;
    }
    DeviceTable mapped;
    mapped.row_count = input.row_count;
    mapped.device_id = state.device_id;
    mapped.bindings = having_filter.output_bindings;
    mapped.columns.reserve(having_filter.projection_map.size());
    for (size_t i = 0u; i < having_filter.projection_map.size(); ++i) {
        mapped.columns.push_back(ShareColumn(input.columns[having_filter.projection_map[i]]));
    }
    return mapped;
}

// Case B: Agg (`min_group_count = min_cnt`, `has_limit = false`) -> `lower_projs` -> lazy bitmask
// `HAVING` over the `G` aggregate groups -> `tenzza_sort_multi_key_expr_filtered` /
// `tenzza_sort_multi_key_filtered` with `limit_k`/`offset_m` directly over bitmasked agg groups ->
// late-gather & evaluate `upper_projs` ONLY for the `<= K` surviving winning groups!
bool ExecuteHavingResidualTopNFused(ExecRuntimeState &state, const ExecNode &topn_node,
                                    const std::vector<const ExecNode *> &upper_projs,
                                    const ExecNode &having_filter,
                                    const std::vector<const ExecNode *> &lower_projs,
                                    const ExecNode &agg_node, uint64_t min_cnt,
                                    DeviceTable &out_table) {
    if (topn_node.orders.size() > TENZZA_SORT_MAX_KEYS) {
        return false;
    }
    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;

    // Step 1: Run grouped aggregate with `min_group_count = min_cnt` and `has_limit = false` so
    // we NEVER prematurely drop groups before residual HAVING predicates are evaluated.
    GroupedAggExecOptions agg_opts;
    agg_opts.min_group_count = min_cnt;
    agg_opts.has_limit = false;

    DeviceTable stage = ExecuteAggregateNodeImpl(state, agg_node, &agg_opts);
    if (stage.row_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    }
    EnsureHostTableUploadedToGpu(state, stage);
    if (stage.has_filter_bitmask) {
        EnsureCompactedOnGpu(stage, state.device_id);
        if (stage.row_count == 0ULL) {
            out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                                 state.device_id);
            return true;
        }
    }

    // Step 2: Apply `lower_projs` (below HAVING, above AGGREGATE) over the `G` agg groups.
    for (size_t p = lower_projs.size(); p > 0u; --p) {
        stage = ApplyProjectionOnTable(state, *lower_projs[p - 1u], stage);
        EnsureHostTableUploadedToGpu(state, stage);
    }

    // Step 3: Evaluate HAVING predicates into a lazy 1-bit/group bitmask over `G` groups (ZERO
    // full-group compaction!).
    DeviceBuffer d_having_bits;
    bool has_having_mask = false;
    bool have_surv_cnt = false;
    uint64_t surv_groups = stage.row_count;
    if (!having_filter.expressions.empty()) {
        DeviceColumn pred = EvaluateConjunctionOnGpu(state, stage, having_filter.expressions,
                                                     ExprLoweringSite::WHERE_FILTER);
        if (pred.IsStoreRef()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }
        if (pred.dtype != TENZZA_DTYPE_BOOL) {
            pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        }
        d_having_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
        state.RecordKernelLaunch(1ULL);
        has_having_mask = true;
        have_surv_cnt = TryCountBitmaskSetBitsOnGpu(state, d_having_bits, stage.row_count,
                                                    surv_groups);
        if (have_surv_cnt && surv_groups == 0ULL) {
            out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                                 state.device_id);
            return true;
        }
    }

    // Lazily apply `having_filter.projection_map` via ShareColumn (zero GPU data copy!).
    DeviceTable post_having;
    post_having.row_count = stage.row_count;
    post_having.device_id = state.device_id;
    post_having.bindings = having_filter.output_bindings;
    if (having_filter.projection_map.empty()) {
        post_having.columns = std::move(stage.columns);
    } else {
        post_having.columns.reserve(having_filter.projection_map.size());
        for (size_t i = 0u; i < having_filter.projection_map.size(); ++i) {
            const idx_t src_c = having_filter.projection_map[i];
            if (src_c >= stage.columns.size()) {
                return false;
            }
            post_having.columns.push_back(ShareColumn(stage.columns[src_c]));
        }
    }

    // Helper fallback: compact `post_having` by `d_having_bits`, evaluate `upper_projs`, and run
    // standard `ExecuteSortOrTopNOnTable` (preserves exact SQL overflow/error semantics!).
    auto fallback_compacted_topn = [&]() -> bool {
        DeviceTable cur_tbl;
        if (has_having_mask) {
            const uint64_t alloc_n = have_surv_cnt ? surv_groups : post_having.row_count;
            DeviceBuffer d_surv(std::max<uint64_t>(1ULL, alloc_n) * sizeof(uint32_t),
                                state.device_id);
            uint64_t actual_surv = 0ULL;
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(papi.select_nonzero(nullptr, d_having_bits.As<uint64_t>(),
                                                post_having.row_count, d_surv.As<uint32_t>(),
                                                &actual_surv, state.device_id),
                            "ExecuteHavingResidualTopNFused:fallback_compact");
            state.RecordKernelLaunch(1ULL);
            if (actual_surv == 0ULL) {
                out_table = MakeEmptyTableFromSchema(
                    topn_node.output_types, topn_node.output_bindings, state.device_id);
                return true;
            }
            cur_tbl = GatherTable(post_having, d_surv.As<int32_t>(), actual_surv, false,
                                  state.device_id);
            cur_tbl.bindings = post_having.bindings;
        } else {
            cur_tbl = std::move(post_having);
        }
        for (size_t p = upper_projs.size(); p > 0u; --p) {
            cur_tbl = ApplyProjectionOnTable(state, *upper_projs[p - 1u], cur_tbl);
        }
        out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(cur_tbl));
        return true;
    };

    // Step 4: Check `upper_projs` safety & inline `upper_projs` into `topn_node.orders`.
    bool can_defer_upper_projs = true;
    bool has_throwing_upper_ord = false;
    if (!upper_projs.empty()) {
        std::vector<std::vector<uint8_t>> strict_ord(upper_projs.size());
        for (size_t p = 0u; p < upper_projs.size(); ++p) {
            strict_ord[p].assign(upper_projs[p]->expressions.size(), 0u);
        }
        for (size_t k = 0u; k < topn_node.orders.size(); ++k) {
            if (!topn_node.orders[k].expression) {
                can_defer_upper_projs = false;
                break;
            }
            MarkUncondUpperProjRefs(*topn_node.orders[k].expression, *upper_projs[0],
                                    strict_ord[0]);
        }
        for (size_t p = 0u; can_defer_upper_projs && p + 1u < upper_projs.size(); ++p) {
            for (size_t i = 0u; i < upper_projs[p]->expressions.size(); ++i) {
                if (strict_ord[p][i] != 0u && upper_projs[p]->expressions[i]) {
                    MarkUncondUpperProjRefs(*upper_projs[p]->expressions[i], *upper_projs[p + 1u],
                                            strict_ord[p + 1u]);
                }
            }
        }
        for (size_t p = 0u; can_defer_upper_projs && p < upper_projs.size(); ++p) {
            for (size_t i = 0u; i < upper_projs[p]->expressions.size(); ++i) {
                if (!upper_projs[p]->expressions[i]) {
                    can_defer_upper_projs = false;
                    break;
                }
                const Expression &pe = *upper_projs[p]->expressions[i];
                if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe)) {
                    can_defer_upper_projs = false;
                    break;
                }
                if (!pruner_helpers::IsNonThrowingPayloadExpr(pe)) {
                    if (strict_ord[p][i] == 0u) {
                        can_defer_upper_projs = false;
                        break;
                    }
                    has_throwing_upper_ord = true;
                }
            }
        }
    }
    if (!can_defer_upper_projs) {
        return fallback_compacted_topn();
    }

    vector<unique_ptr<Expression>> inlined_orders;
    inlined_orders.reserve(topn_node.orders.size());
    bool any_expr_ord = false;
    bool orders_ok = true;
    for (size_t k = 0u; k < topn_node.orders.size(); ++k) {
        if (!topn_node.orders[k].expression ||
            ExprContainsErrorFunction(*topn_node.orders[k].expression)) {
            orders_ok = false;
            break;
        }
        unique_ptr<Expression> cp = topn_node.orders[k].expression->Copy();
        size_t budget = kMaxHavingTopNInlinedNodes;
        for (size_t p = 0u; p < upper_projs.size() && orders_ok; ++p) {
            if (!InlineSingleProjLayerTopNAgg(cp, *upper_projs[p], budget)) {
                orders_ok = false;
            }
        }
        if (!orders_ok || !NormalizeTableBoundRefsToColRefs(cp, post_having) || cp->IsVolatile() ||
            cp->HasSubquery() || ExprContainsErrorFunction(*cp)) {
            orders_ok = false;
            break;
        }
        CheckNonBinaryCollationOrThrow(*cp);
        if (cp->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            any_expr_ord = true;
        } else {
            idx_t slot = 0;
            if (!post_having.FindColumnByBinding(cp->Cast<BoundColumnRefExpression>().binding,
                                                 slot) ||
                slot >= post_having.columns.size() ||
                post_having.columns[slot].logical_type != cp->return_type) {
                any_expr_ord = true;
            }
        }
        inlined_orders.push_back(std::move(cp));
    }
    if (!orders_ok) {
        return fallback_compacted_topn();
    }

    const uint64_t eff_groups = have_surv_cnt ? surv_groups : post_having.row_count;
    if (limit_k == 0ULL || (have_surv_cnt && offset_m >= surv_groups)) {
        if (has_throwing_upper_ord) {
            return fallback_compacted_topn();
        }
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    }

    const uint64_t out_cap =
        (offset_m >= eff_groups) ? 0ULL : std::min<uint64_t>(limit_k, eff_groups - offset_m);
    if (out_cap == 0ULL) {
        if (has_throwing_upper_ord) {
            return fallback_compacted_topn();
        }
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    }

    const uint64_t *d_mask_ptr = has_having_mask ? d_having_bits.As<uint64_t>() : nullptr;
    DeviceBuffer d_win_ids(std::max<uint64_t>(1ULL, out_cap) * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;
    bool sorted_ok = false;

    // Step 5a: Prefer `tenzza_sort_multi_key_expr_filtered` directly on bitmasked `post_having`
    // groups when any order key is an inline E3 expression (skips masked-out groups completely!).
    if (any_expr_ord && GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered() &&
        post_having.columns.size() <= 255u) {
        const size_t nkeys = inlined_orders.size();
        std::vector<TenzzaSortKeySpec> kspecs(nkeys);
        std::vector<LoweredExprProgram> progs(nkeys);
        std::vector<uint8_t> is_ek(nkeys, 0u);
        std::vector<uint8_t> col_in_expr(post_having.columns.size(), 0u);
        bool lower_ok = true;
        for (size_t k = 0u; k < nkeys && lower_ok; ++k) {
            std::memset(&kspecs[k], 0, sizeof(TenzzaSortKeySpec));
            uint32_t fl = (topn_node.orders[k].type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC
                                                                              : TENZZA_ORDER_ASC;
            if (topn_node.orders[k].null_order == OrderByNullType::NULLS_LAST ||
                topn_node.orders[k].null_order == OrderByNullType::ORDER_DEFAULT) {
                fl |= TENZZA_ORDER_NULLS_LAST;
            } else {
                fl |= TENZZA_ORDER_NULLS_FIRST;
            }
            kspecs[k].order_flags = fl;
            idx_t dslot = 0;
            if (inlined_orders[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                post_having.FindColumnByBinding(
                    inlined_orders[k]->Cast<BoundColumnRefExpression>().binding, dslot) &&
                dslot < post_having.columns.size() &&
                post_having.columns[dslot].logical_type == inlined_orders[k]->return_type) {
                kspecs[k].col_idx = static_cast<uint32_t>(dslot);
            } else {
                ExprLoweringOptions lopts;
                lopts.site = ExprLoweringSite::PROJECTION;
                LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(*inlined_orders[k],
                                                                            lopts);
                if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() ||
                    lp.program.collation_is_non_binary != 0u ||
                    lp.program.output_dtype == TENZZA_DTYPE_I128 ||
                    lp.program.output_dtype == TENZZA_DTYPE_VARCHAR ||
                    lp.program.num_instructions == 0u ||
                    lp.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
                    lower_ok = false;
                    break;
                }
                std::vector<uint8_t> remap(lp.inputs.size(), 0u);
                for (size_t i = 0u; i < lp.inputs.size(); ++i) {
                    idx_t cslot = 0;
                    if (lp.inputs[i].is_bound_ref) {
                        if (lp.inputs[i].ref_index >= post_having.columns.size()) {
                            lower_ok = false;
                            break;
                        }
                        cslot = lp.inputs[i].ref_index;
                    } else if (!post_having.FindColumnByBinding(lp.inputs[i].binding, cslot)) {
                        lower_ok = false;
                        break;
                    }
                    const DeviceColumn &ic = post_having.columns[cslot];
                    if (ic.dtype == TENZZA_DTYPE_I128 || ic.dtype == TENZZA_DTYPE_VARCHAR ||
                        ic.IsNativeNested()) {
                        lower_ok = false;
                        break;
                    }
                    remap[i] = static_cast<uint8_t>(cslot);
                    col_in_expr[cslot] = 1u;
                }
                for (uint16_t pc = 0u; lower_ok && pc < lp.program.num_instructions; ++pc) {
                    TenzzaExprInstr &ins = lp.program.instructions[pc];
                    if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) {
                        lower_ok = false;
                        break;
                    }
                    if (ins.opcode == TENZZA_EOP_COLUMN) {
                        if (ins.src0_reg >= remap.size()) {
                            lower_ok = false;
                            break;
                        }
                        ins.src0_reg = remap[ins.src0_reg];
                    }
                }
                if (lower_ok) {
                    lp.program.num_inputs = static_cast<uint8_t>(post_having.columns.size());
                    progs[k] = std::move(lp);
                    is_ek[k] = 1u;
                    kspecs[k].col_idx = 0u;
                }
            }
        }
        if (lower_ok) {
            bool views_ok = true;
            for (size_t c = 0u; c < post_having.columns.size(); ++c) {
                if (post_having.columns[c].IsNativeNested()) {
                    views_ok = false;
                    break;
                }
                if (col_in_expr[c] != 0u && (post_having.columns[c].IsTransientDict() ||
                                             post_having.columns[c].IsIndexedStoreRef())) {
                    EnsureFlatOnGpu(post_having.columns[c], state.device_id);
                }
            }
            if (views_ok) {
                std::vector<TenzzaColumnView> pviews;
                const TenzzaTableDesc pdesc =
                    BuildSortOrKeyTableDescFlexSafe(post_having, state.device_id, pviews);
                std::vector<const TenzzaExprProgramDesc *> pptrs(nkeys, nullptr);
                for (size_t k = 0u; k < nkeys; ++k) {
                    if (is_ek[k] != 0u) {
                        pptrs[k] = &progs[k].program;
                    }
                }
                TenzzaSortPlanDesc splan;
                std::memset(&splan, 0, sizeof(splan));
                splan.num_keys = static_cast<uint32_t>(nkeys);
                splan.stable_tiebreak = 1u;
                splan.has_limit = 1u;
                splan.limit_k = out_cap;
                splan.offset_m = offset_m;
                splan.keys = &kspecs[0];
                const int32_t rc = TryDispatchSortMultiKeyExprFiltered(
                    pdesc, splan, &pptrs[0], d_mask_ptr, d_win_ids.As<uint32_t>(), &out_count,
                    state.device_id);
                if (rc == TENZZA_ERR_CANCELLED) {
                    throw InterruptException();
                }
                if (rc == TENZZA_SORT_OK) {
                    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                    state.RecordKernelLaunch(1ULL);
                    sorted_ok = true;
                }
            }
        }
    }

    // Step 5b: Direct bitmask-filtered multi-key Top-N via `tenzza_sort_multi_key_filtered`
    // (avoids compacting all `G` groups & full sort even for VARCHAR / INT128 order keys!).
    const SortV2FilteredApi &fapi = GetSortV2FilteredApi();
    if (!sorted_ok && fapi.Available()) {
        DeviceTable key_table;
        key_table.row_count = post_having.row_count;
        key_table.device_id = state.device_id;
        std::vector<TenzzaSortKeySpec> kspecs;
        kspecs.reserve(inlined_orders.size());
        bool keys_ok = true;
        try {
            for (size_t k = 0u; k < inlined_orders.size(); ++k) {
                DeviceColumn kcol = EvaluateExprOnGpu(state, post_having, *inlined_orders[k],
                                                      ExprLoweringSite::PROJECTION);
                TenzzaSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                uint32_t fl = (topn_node.orders[k].type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC
                                                                                  : TENZZA_ORDER_ASC;
                if (topn_node.orders[k].null_order == OrderByNullType::NULLS_LAST ||
                    topn_node.orders[k].null_order == OrderByNullType::ORDER_DEFAULT) {
                    fl |= TENZZA_ORDER_NULLS_LAST;
                } else {
                    fl |= TENZZA_ORDER_NULLS_FIRST;
                }
                ks.order_flags = fl;
                key_table.columns.push_back(std::move(kcol));
                kspecs.push_back(ks);
            }
        } catch (const OutOfRangeException &) {
            keys_ok = false;
        } catch (const ConversionException &) {
            keys_ok = false;
        } catch (const InvalidInputException &) {
            keys_ok = false;
        }
        if (keys_ok) {
            std::vector<TenzzaColumnView> kviews;
            const TenzzaTableDesc kdesc =
                BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, kviews);
            TenzzaSortPlanDesc splan;
            std::memset(&splan, 0, sizeof(splan));
            splan.num_keys = static_cast<uint32_t>(kspecs.size());
            splan.stable_tiebreak = 1u;
            splan.has_limit = 1u;
            splan.limit_k = out_cap;
            splan.offset_m = offset_m;
            splan.keys = &kspecs[0];
            const int32_t rc = fapi.multi_key_filtered(
                &kdesc, &splan, d_mask_ptr, d_win_ids.As<uint32_t>(), &out_count, state.device_id);
            if (rc == TENZZA_ERR_CANCELLED) {
                throw InterruptException();
            }
            if (rc == TENZZA_SORT_OK) {
                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                state.RecordKernelLaunch(1ULL);
                sorted_ok = true;
            }
        }
    }

    if (!sorted_ok) {
        return fallback_compacted_topn();
    }
    if (out_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    }

    // Step 6: Late-gather & project ONLY the `<= K` surviving winning groups!
    if (upper_projs.empty()) {
        DeviceTable res;
        res.row_count = out_count;
        res.device_id = state.device_id;
        res.bindings = topn_node.output_bindings;
        if (topn_node.projection_map.empty()) {
            res.columns.reserve(post_having.columns.size());
            for (size_t c = 0u; c < post_having.columns.size(); ++c) {
                res.columns.push_back(GatherColumn(post_having.columns[c],
                                                   d_win_ids.As<int32_t>(), out_count, false,
                                                   state.device_id));
            }
        } else {
            res.columns.reserve(topn_node.projection_map.size());
            for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) {
                const idx_t src_c = topn_node.projection_map[i];
                res.columns.push_back(GatherColumn(post_having.columns[src_c],
                                                   d_win_ids.As<int32_t>(), out_count, false,
                                                   state.device_id));
            }
        }
        out_table = std::move(res);
        return true;
    }

    DeviceTable win_tbl = GatherTable(post_having, d_win_ids.As<int32_t>(), out_count, false,
                                      state.device_id);
    win_tbl.bindings = post_having.bindings;
    for (size_t p = upper_projs.size(); p > 0u; --p) {
        win_tbl = ApplyProjectionOnTable(state, *upper_projs[p - 1u], win_tbl);
    }
    if (topn_node.projection_map.empty()) {
        win_tbl.bindings = topn_node.output_bindings;
        out_table = std::move(win_tbl);
    } else {
        DeviceTable mapped;
        mapped.row_count = win_tbl.row_count;
        mapped.device_id = state.device_id;
        mapped.bindings = topn_node.output_bindings;
        mapped.columns.reserve(topn_node.projection_map.size());
        for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) {
            mapped.columns.push_back(ShareColumn(win_tbl.columns[topn_node.projection_map[i]]));
        }
        out_table = std::move(mapped);
    }
    return true;
}

} // namespace

namespace ops_detail {

// Detects TOP_N -> [PROJECTION...] -> [FILTER (HAVING)]? -> [PROJECTION...] -> AGGREGATE where the primary sort key is an aggregate output
// with NULLS_LAST (or ORDER_DEFAULT, or any null_order for non-nullable COUNT(*)/COUNT) and wires
// A7 (`plan.has_limit = 1`, `order_by_agg_idx`, `order_desc`, `limit_k`, `offset_m`) directly into
// `agg_eval`. Handles 0, 1, or 2+ pass-through PROJECTION layers (including DuckDB's
// CompressedMaterialization `__internal_decompress_*` wrappers) and both BOUND_COLUMN_REF / BOUND_REF.
// For multi-key tie-breaker `ORDER BY` (`orders.size() > 1`), requests an oversampled Top-K
// candidate window, verifies exact tie-boundary separation, and runs `SortV2` on the candidates.
bool TryExecuteTopNOverAggregate(ExecRuntimeState &state, const ExecNode &topn_node,
                                 DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (topn_node.kind != ExecNodeKind::TOP_N || !topn_node.has_limit ||
        topn_node.limit_val < 0LL || topn_node.orders.empty() || topn_node.children.size() != 1u ||
        !topn_node.children[0]) {
        return false;
    }
    // Preserve honest forced-variant execution for explicit SortV2 or non-A7 agg variants.
    if (state.forced_variant == "sort.v2_multi_key_gpu" ||
        state.forced_variant == "sort.v2_topn_gpu") {
        return false;
    }
    int32_t forced_agg = TENZZA_AGG_VARIANT_AUTO;
    if (TryParseForcedAggVariant(state.forced_variant, forced_agg) &&
        forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) {
        return false;
    }

    // Peel TOP_N -> [upper_projs]* -> [FILTER (HAVING)]? -> [lower_projs]* -> AGGREGATE.
    std::vector<const ExecNode *> upper_projs;
    const ExecNode *having_filter = nullptr;
    std::vector<const ExecNode *> lower_projs;
    const ExecNode *cur_node = topn_node.children[0].get();
    while (cur_node != nullptr && cur_node->kind == ExecNodeKind::PROJECTION &&
           upper_projs.size() < kMaxHavingTopNProjDepth) {
        if (cur_node->children.size() != 1u || !cur_node->children[0] ||
            IsNodeCteCachedTopNAgg(state, *cur_node)) {
            return false;
        }
        upper_projs.push_back(cur_node);
        cur_node = cur_node->children[0].get();
    }
    if (cur_node != nullptr && cur_node->kind == ExecNodeKind::FILTER) {
        if (cur_node->children.size() != 1u || !cur_node->children[0] ||
            IsNodeCteCachedTopNAgg(state, *cur_node)) {
            return false;
        }
        having_filter = cur_node;
        cur_node = cur_node->children[0].get();
        while (cur_node != nullptr && cur_node->kind == ExecNodeKind::PROJECTION &&
               lower_projs.size() < kMaxHavingTopNProjDepth) {
            if (cur_node->children.size() != 1u || !cur_node->children[0] ||
                IsNodeCteCachedTopNAgg(state, *cur_node)) {
                return false;
            }
            lower_projs.push_back(cur_node);
            cur_node = cur_node->children[0].get();
        }
    }
    const ExecNode *agg_node = cur_node;
    if (!agg_node || agg_node->kind != ExecNodeKind::AGGREGATE || agg_node->groups.empty() ||
        agg_node->has_extended_aggs || agg_node->has_grouping_sets ||
        agg_node->expressions.empty() ||
        agg_node->expressions.size() > TENZZA_AGG_MAX_AGGS ||
        IsNodeCteCachedTopNAgg(state, *agg_node)) {
        return false;
    }
    // Yield grouped DISTINCT aggregates with below-AGGREGATE computed VARCHAR projections
    // (or VARCHAR group/distinct keys under tight headroom) to TryExecutePartitionedTopNOverDistinctAgg
    // so wide string transforms run per bounded partition slice with zero store evictions.
    if (having_filter == nullptr && state.forced_variant.empty() && agg_node->children.size() == 1u &&
        agg_node->children[0]) {
        bool has_distinct_agg = false;
        bool touches_varchar = false;
        for (size_t a = 0u; a < agg_node->expressions.size(); ++a) {
            if (agg_node->expressions[a] &&
                agg_node->expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &ba =
                    agg_node->expressions[a]->Cast<BoundAggregateExpression>();
                if (ba.IsDistinct()) {
                    has_distinct_agg = true;
                }
                for (size_t c = 0u; !touches_varchar && c < ba.children.size(); ++c) {
                    if (ba.children[c] && ba.children[c]->return_type.id() == LogicalTypeId::VARCHAR) {
                        touches_varchar = true;
                    }
                }
            }
        }
        if (has_distinct_agg) {
            for (size_t k = 0u; !touches_varchar && k < agg_node->groups.size(); ++k) {
                if (agg_node->groups[k] &&
                    agg_node->groups[k]->return_type.id() == LogicalTypeId::VARCHAR) {
                    touches_varchar = true;
                }
            }
            bool has_below_vxform = false;
            const ExecNode *bc = agg_node->children[0].get();
            size_t bdepth = 0u;
            while (bc != nullptr && bc->kind == ExecNodeKind::PROJECTION && bdepth < 4u &&
                   bc->children.size() == 1u && bc->children[0]) {
                for (size_t i = 0u; !has_below_vxform && i < bc->expressions.size(); ++i) {
                    if (bc->expressions[i] &&
                        ExprHasComputedVarcharTransform(*bc->expressions[i], false,
                                                        state.disable_specializations)) {
                        has_below_vxform = true;
                    }
                }
                bc = bc->children[0].get();
                ++bdepth;
            }
            const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
            const bool tight_below_vxform =
                has_below_vxform &&
                (state.disable_specializations ||
                 (live_hr != std::numeric_limits<uint64_t>::max() && live_hr < (5120ULL << 20)));
            const bool tight_varchar =
                touches_varchar &&
                live_hr != std::numeric_limits<uint64_t>::max() &&
                live_hr < (3584ULL << 20);
            if (tight_below_vxform || tight_varchar) {
                return false;
            }
        }
    }

    uint64_t having_min_cnt = 0ULL;
    bool having_strictly_subsumed = false;
    uint32_t having_count_star_idx = std::numeric_limits<uint32_t>::max();
    if (having_filter != nullptr) {
        for (size_t fi = 0u; fi < having_filter->expressions.size(); ++fi) {
            if (!having_filter->expressions[fi]) {
                continue;
            }
            const Expression &fe = *having_filter->expressions[fi];
            CheckNonBinaryCollationOrThrow(fe);
            if (fe.IsVolatile() || fe.HasSubquery() || ExprContainsErrorFunction(fe)) {
                return false;
            }
        }
        having_min_cnt =
            ExtractHavingMinCountMultiProj(*agg_node, lower_projs, having_filter->expressions);
        having_strictly_subsumed =
            having_filter->expressions.empty() ||
            IsHavingStrictlySubsumedByCountStarMin(*agg_node, lower_projs,
                                                   having_filter->expressions, having_min_cnt,
                                                   having_count_star_idx);
    }

    const ExecOrderSpec &ord0 = topn_node.orders[0];
    if (!ord0.expression) {
        return false;
    }

    // Resolve ord0.expression through upper_projs -> [having_filter] -> lower_projs to agg_node.
    const size_t num_keys = agg_node->groups.size();
    uint32_t order_agg_idx = std::numeric_limits<uint32_t>::max();
    {
        size_t resolved_slot = 0u;
        if (ResolveOrderExprToAggSlot(ord0.expression.get(), upper_projs, having_filter,
                                      lower_projs, *agg_node, true, resolved_slot) &&
            resolved_slot >= num_keys) {
            order_agg_idx = static_cast<uint32_t>(resolved_slot - num_keys);
        }
    }

    // Exactness Split for `HAVING`:
    //   - Case A (single-pass bounded A7/F2-TopK with `min_group_count`): strictly valid when
    //     `having_filter == nullptr`, OR `having_filter->expressions.empty()`, OR every HAVING
    //     conjunct is strictly subsumed by `COUNT(*) >= min_cnt` AND `ord0` sorts DESC on that
    //     exact `COUNT(*)` (so qualifying groups form an exact contiguous prefix of A7's output,
    //     with tail `< min_cnt` rows stripped after A7).
    //   - Case B (residual HAVING predicates OR non-`COUNT(*) DESC` order): run agg with
    //     `min_group_count = having_min_cnt`, `has_limit = false` -> lazy bitmask HAVING over `G`
    //     groups -> `tenzza_sort_multi_key_expr_filtered` / `multi_key_filtered` -> late-gather
    //     ONLY the `<= K` winning groups!
    const bool having_case_a_exact =
        (having_filter == nullptr) || having_filter->expressions.empty() ||
        (having_strictly_subsumed && order_agg_idx == having_count_star_idx &&
         ord0.type == OrderType::DESCENDING);

    if (having_filter != nullptr && !having_case_a_exact) {
        if (forced_agg == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) {
            return false;
        }
        return ExecuteHavingResidualTopNFused(state, topn_node, upper_projs, *having_filter,
                                              lower_projs, *agg_node, having_min_cnt, out_table);
    }

    if (order_agg_idx == std::numeric_limits<uint32_t>::max()) {
        if (having_filter != nullptr && forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) {
            return ExecuteHavingResidualTopNFused(state, topn_node, upper_projs, *having_filter,
                                                  lower_projs, *agg_node, having_min_cnt,
                                                  out_table);
        }
        return false;
    }

    // COUNT(*) and COUNT(col) are strictly non-nullable, so NULLS_FIRST == NULLS_LAST.
    bool order_agg_never_null = false;
    if (agg_node->expressions[order_agg_idx] &&
        agg_node->expressions[order_agg_idx]->GetExpressionClass() ==
            ExpressionClass::BOUND_AGGREGATE) {
        const BoundAggregateExpression &oa =
            agg_node->expressions[order_agg_idx]->Cast<BoundAggregateExpression>();
        const std::string olname = StringUtil::Lower(oa.function.name);
        if (olname == "count_star" || olname == "count") {
            order_agg_never_null = true;
        }
    }
    // A7 always orders NULLS LAST; allow any null_order when the ordered aggregate is never NULL.
    if ((!order_agg_never_null && ord0.null_order != OrderByNullType::NULLS_LAST &&
         ord0.null_order != OrderByNullType::ORDER_DEFAULT) ||
        agg_node->expressions[order_agg_idx]->return_type.id() == LogicalTypeId::FLOAT) {
        if (having_filter != nullptr && forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) {
            return ExecuteHavingResidualTopNFused(state, topn_node, upper_projs, *having_filter,
                                                  lower_projs, *agg_node, having_min_cnt,
                                                  out_table);
        }
        return false;
    }

    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;
    if (limit_k == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    const bool multi_key = (topn_node.orders.size() > 1u);
    if (multi_key && (offset_m > 16384ULL || limit_k > 16384ULL)) {
        if (having_filter != nullptr && forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) {
            return ExecuteHavingResidualTopNFused(state, topn_node, upper_projs, *having_filter,
                                                  lower_projs, *agg_node, having_min_cnt,
                                                  out_table);
        }
        return false;
    }

    // Detect exact 2-key `(primary_agg, secondary_group_key)` tie-breaker supported natively by
    // A7 (`agg_bloom_topk.hip` via `plan._pad[0..1]`), avoiding 4x candidate oversampling and
    // redundant post-SortV2 / host tie-boundary syncs.
    bool sec_tiebreak_exact = false;
    uint8_t sec_tb_flags = 0u;
    uint8_t sec_tb_key_idx = 0u;
    if (topn_node.orders.size() == 2u && topn_node.orders[1].expression && num_keys <= 255u) {
        const ExecOrderSpec &ord1 = topn_node.orders[1];
        size_t resolved_k = num_keys;
        if (ResolveOrderExprToAggSlot(ord1.expression.get(), upper_projs, having_filter,
                                      lower_projs, *agg_node, false, resolved_k) &&
            resolved_k < num_keys && resolved_k < agg_node->output_types.size() &&
            ord1.expression->return_type == agg_node->output_types[resolved_k]) {
            TenzzaDType sec_dt = TENZZA_DTYPE_I64;
            if (TryMapLogicalTypeToBridgeDType(agg_node->output_types[resolved_k], sec_dt) &&
                sec_dt <= TENZZA_DTYPE_VARCHAR) {
                sec_tiebreak_exact = true;
                sec_tb_key_idx = static_cast<uint8_t>(resolved_k);
                sec_tb_flags = static_cast<uint8_t>(
                    0x01u | ((ord1.type == OrderType::DESCENDING) ? 0x02u : 0u) |
                    ((ord1.null_order == OrderByNullType::NULLS_FIRST) ? 0x04u : 0u));
            }
        }
    }

    GroupedAggExecOptions a7_opts;
    a7_opts.has_limit = true;
    a7_opts.order_by_agg_idx = order_agg_idx;
    a7_opts.order_desc = (ord0.type == OrderType::DESCENDING);
    a7_opts.min_group_count = having_min_cnt;
    const uint64_t need_top = limit_k + offset_m;
    const bool use_direct_a7_limit = !multi_key || sec_tiebreak_exact;
    const uint64_t cand_k =
        use_direct_a7_limit ? limit_k : std::max<uint64_t>(need_top + 256ULL, need_top * 4ULL);
    a7_opts.limit_k = cand_k;
    a7_opts.offset_m = use_direct_a7_limit ? offset_m : 0ULL;
    a7_opts.sec_tiebreak_flags = sec_tiebreak_exact ? sec_tb_flags : 0u;
    a7_opts.sec_tiebreak_key_idx = sec_tiebreak_exact ? sec_tb_key_idx : 0u;

    // Snapshot variant telemetry so if multi-key tie-boundary check falls back to full A4+SortV2,
    // we do not leave a stale agg.a7_bloom_topk entry in executed_variants.
    const std::vector<std::string> prev_variants = state.stats.executed_variants;
    const std::string prev_primary = state.stats.primary_variant;
    const std::string prev_family = state.stats.primary_operator_family;

    std::vector<SingletonSecOrderTarget> singleton_sec_targets;
    const bool singleton_eligible =
        (having_filter == nullptr) && !use_direct_a7_limit && multi_key && a7_opts.order_desc &&
        need_top > 0ULL && need_top <= 4096ULL &&
        TryPrepareSingletonTieBreakPlan(topn_node, upper_projs, *agg_node, order_agg_idx,
                                        singleton_sec_targets);
    CapturedAggWorkTable captured_work;
    DeviceTable agg_out = ExecuteAggregateNodeImpl(
        state, *agg_node, &a7_opts, singleton_eligible ? &captured_work : nullptr);
    if (agg_out.row_count == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    auto apply_post_agg_chain = [&](DeviceTable stage) -> DeviceTable {
        for (size_t p = lower_projs.size(); p > 0u; --p) {
            stage = ApplyProjectionOnTable(state, *lower_projs[p - 1u], stage);
        }
        if (having_filter != nullptr) {
            stage = ApplyHavingFilterOnTable(state, *having_filter, std::move(stage));
        }
        for (size_t p = upper_projs.size(); p > 0u; --p) {
            stage = ApplyProjectionOnTable(state, *upper_projs[p - 1u], stage);
        }
        return stage;
    };

    if (use_direct_a7_limit) {
        DeviceTable stage = apply_post_agg_chain(std::move(agg_out));
        if (stage.row_count == 0ULL) {
            out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        if (topn_node.projection_map.empty()) {
            stage.bindings = topn_node.output_bindings;
            out_table = std::move(stage);
        } else {
            out_table = DeviceTable();
            out_table.row_count = stage.row_count;
            out_table.device_id = state.device_id;
            out_table.bindings = topn_node.output_bindings;
            out_table.columns.reserve(topn_node.projection_map.size());
            for (size_t i = 0; i < topn_node.projection_map.size(); ++i) {
                out_table.columns.push_back(
                    ShareColumn(stage.columns[topn_node.projection_map[i]]));
            }
        }
        return true;
    }

    // Multi-key tie-breaker exactness check: if the candidate window filled up (`M == cand_k`)
    // AND the primary sort key at `cut_idx = need_top - 1` ties with `last_idx = M - 1`, a tie
    // plateau may extend past `cand_k`. When `having_min_cnt > 1` and `cut_val < having_min_cnt`,
    // all qualifying groups lie strictly before `need_top - 1` so no plateau can leak past `cand_k`.
    if (agg_out.row_count >= cand_k && need_top > 0ULL && need_top < agg_out.row_count) {
        const DeviceColumn &pri_col = agg_out.columns[num_keys + order_agg_idx];
        Vector v_cut(pri_col.logical_type);
        Vector v_last(pri_col.logical_type);
        DownloadColumnToVector(pri_col, need_top - 1ULL, 1ULL, state.device_id, v_cut);
        DownloadColumnToVector(pri_col, agg_out.row_count - 1ULL, 1ULL, state.device_id,
                                  v_last);
        const Value cut_val = v_cut.GetValue(0);
        const bool plateau_excluded_by_having =
            (having_filter != nullptr && having_min_cnt > 1ULL && !cut_val.IsNull() &&
             cut_val.GetValue<int64_t>() < static_cast<int64_t>(having_min_cnt));
        if (!plateau_excluded_by_having && ValuesOrderEqual(cut_val, v_last.GetValue(0))) {
            if (singleton_eligible && captured_work.valid) {
                if (!cut_val.IsNull() && cut_val.GetValue<int64_t>() == 1LL) {
                    if (TryResolveSingletonTiePlateau(state, topn_node, upper_projs, *agg_node,
                                                      order_agg_idx, need_top,
                                                      singleton_sec_targets, agg_out,
                                                      captured_work, out_table)) {
                        return true;
                    }
                }
            }
            captured_work = CapturedAggWorkTable();
            state.stats.executed_variants = prev_variants;
            state.stats.primary_variant = prev_primary;
            state.stats.primary_operator_family = prev_family;
            return false;
        }
    }
    captured_work = CapturedAggWorkTable();

    DeviceTable stage = apply_post_agg_chain(std::move(agg_out));
    if (stage.row_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    }
    out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(stage));
    return true;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
