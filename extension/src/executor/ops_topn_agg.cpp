// SPDX-License-Identifier: Apache-2.0
// Fused bounded Top-N over Aggregate with singleton tie-break plateau resolution and
// HAVING residual lazy-bitmask SortV2 Top-N late-materialization.
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/ops_internal.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

static const size_t kMaxHavingTopNProjDepth = 4u;
static const size_t kMaxHavingTopNInlinedNodes = 256u;

inline uint32_t BuildSortOrderFlags(const ExecOrderSpec &ord) {
    const uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
    return fl | ((ord.null_order == OrderByNullType::NULLS_LAST ||
                  ord.null_order == OrderByNullType::ORDER_DEFAULT)
                     ? TENZZA_ORDER_NULLS_LAST
                     : TENZZA_ORDER_NULLS_FIRST);
}

inline TenzzaSortPlanDesc BuildTopNSortPlanDesc(const std::vector<TenzzaSortKeySpec> &kspecs,
                                                uint64_t limit_k, uint64_t offset_m = 0ULL) {
    TenzzaSortPlanDesc plan; std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(kspecs.size()); plan.stable_tiebreak = 1u;
    plan.has_limit = 1u; plan.limit_k = limit_k; plan.offset_m = offset_m;
    plan.keys = kspecs.empty() ? nullptr : &kspecs[0]; return plan;
}

inline DeviceTable ApplyProjectionMapOrRebind(DeviceTable &&stage, const vector<idx_t> &proj_map,
                                              const vector<ColumnBinding> &out_bindings,
                                              int32_t device_id) {
    if (proj_map.empty()) { stage.bindings = out_bindings; return std::move(stage); }
    DeviceTable mapped; mapped.row_count = stage.row_count; mapped.device_id = device_id;
    mapped.bindings = out_bindings; mapped.columns.reserve(proj_map.size());
    for (size_t i = 0u; i < proj_map.size(); ++i) mapped.columns.push_back(ShareColumn(stage.columns[proj_map[i]]));
    return mapped;
}

inline DeviceTable ApplyProjChain(ExecRuntimeState &state,
                                  const std::vector<const ExecNode *> &projs, DeviceTable stage,
                                  bool upload_each = false) {
    for (size_t p = projs.size(); p > 0u; --p) {
        stage = ApplyProjectionOnTable(state, *projs[p - 1u], stage);
        if (upload_each) EnsureHostTableUploadedToGpu(state, stage);
    }
    return stage;
}

inline DeviceColumn EvalFilterPredBoolOnGpu(ExecRuntimeState &state, const DeviceTable &tbl,
                                            const vector<unique_ptr<Expression>> &exprs) {
    DeviceColumn pred = EvaluateConjunctionOnGpu(state, tbl, exprs, ExprLoweringSite::WHERE_FILTER);
    if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
    if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
    return pred;
}

bool IsStrictMonotonicDecompressIntegral(const BoundFunctionExpression &fn) {
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        fn.children[1]->Cast<BoundConstantExpression>().value.IsNull()) return false;
    const std::string c = CanonicalFuncName(fn);
    if (c.compare(0u, 31u, "__internal_decompress_integral_") != 0) return false;
    const std::string suf = c.substr(31u);
    if (suf != "smallint" && suf != "integer" && suf != "bigint" && suf != "hugeint" &&
        suf != "usmallint" && suf != "uinteger" && suf != "ubigint" && suf != "uhugeint") return false;
    const LogicalTypeId id = fn.children[0]->return_type.id();
    return id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

const Expression *PeelOrderCast(const Expression *expr, bool strict_exact_type) {
    auto rank = [](LogicalTypeId id, bool uns) -> int {
        if (!uns) {
            switch (id) {
            case LogicalTypeId::TINYINT: return 1; case LogicalTypeId::SMALLINT: return 2;
            case LogicalTypeId::INTEGER: return 4; case LogicalTypeId::BIGINT: return 8;
            case LogicalTypeId::HUGEINT: return 16; default: return 0;
            }
        }
        switch (id) {
        case LogicalTypeId::UTINYINT: return 1; case LogicalTypeId::USMALLINT: return 2;
        case LogicalTypeId::UINTEGER: return 4; case LogicalTypeId::UBIGINT: return 8;
        default: return 0;
        }
    };
    while (expr) {
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = expr->Cast<BoundFunctionExpression>();
            if (!IsStrictMonotonicDecompressIntegral(fn)) break;
            expr = fn.children[0].get(); continue;
        }
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_CAST) break;
        const auto &ce = expr->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child) break;
        const LogicalType &st = ce.child->return_type, &dt = ce.return_type;
        const int sr = rank(st.id(), false), dr = rank(dt.id(), false);
        const int usr = rank(st.id(), true), udr = rank(dt.id(), true);
        const bool same_ok = strict_exact_type ? (st == dt) : (st.id() == dt.id());
        if (!(same_ok || (sr > 0 && dr >= sr) || (usr > 0 && udr >= usr) || (usr > 0 && dr > usr))) break;
        expr = ce.child.get();
    }
    return expr;
}

bool ValuesOrderEqual(const Value &a, const Value &b) {
    if (a.IsNull() != b.IsNull()) return false;
    if (a.IsNull()) return true;
    if (a.type().id() == LogicalTypeId::DOUBLE) {
        const double da = DoubleValue::Get(a), db = DoubleValue::Get(b);
        return (std::isnan(da) && std::isnan(db)) || (!std::isnan(da) && !std::isnan(db) && da == db);
    }
    if (a.type().id() == LogicalTypeId::FLOAT) {
        const float fa = FloatValue::Get(a), fb = FloatValue::Get(b);
        return (std::isnan(fa) && std::isnan(fb)) || (!std::isnan(fa) && !std::isnan(fb) && fa == fb);
    }
    return a == b;
}

uint64_t HashGroupKeyValue(const Value &v) {
    if (v.IsNull()) return 0x9E3779B97F4A7C15ULL;
    const LogicalTypeId tid = v.type().id();
    if (tid == LogicalTypeId::DOUBLE) {
        const double d = DoubleValue::Get(v);
        if (std::isnan(d)) return 0x7FF8000000000000ULL;
        if (d == 0.0) return 0ULL;
        uint64_t bits = 0ULL;
        std::memcpy(&bits, &d, sizeof(bits));
        return bits;
    }
    if (tid == LogicalTypeId::FLOAT) {
        const float f = FloatValue::Get(v);
        if (std::isnan(f)) return 0x7FC00000ULL;
        if (f == 0.0f) return 0ULL;
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        return static_cast<uint64_t>(bits);
    }
    if (tid == LogicalTypeId::VARCHAR) return static_cast<uint64_t>(std::hash<std::string>()(StringValue::Get(v)));
    return static_cast<uint64_t>(v.Hash());
}

struct GroupKeyTupleHash {
    size_t operator()(const std::vector<Value> &tuple) const {
        uint64_t h = 0x517CC1B727220A95ULL;
        for (size_t i = 0u; i < tuple.size(); ++i) {
            h ^= HashGroupKeyValue(tuple[i]) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct GroupKeyTupleEqual {
    bool operator()(const std::vector<Value> &a, const std::vector<Value> &b) const {
        if (a.size() != b.size()) return false;
        for (size_t i = 0u; i < a.size(); ++i) {
            if (!ValuesOrderEqual(a[i], b[i])) return false;
        }
        return true;
    }
};

struct SingletonSecOrderTarget {
    bool is_group_key, is_constant_one;
    size_t index;
    OrderType order_type;
    OrderByNullType null_order;
    SingletonSecOrderTarget()
        : is_group_key(false), is_constant_one(false), index(0u),
          order_type(OrderType::ASCENDING), null_order(OrderByNullType::NULLS_LAST) {}
};

bool IsSingleRowEvaluableAggFunction(const BoundAggregateExpression &agg,
                                     bool &is_count_star_out, bool &can_order_out) {
    is_count_star_out = can_order_out = false;
    if (agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) return false;
    const std::string cname = CanonicalFuncName(agg);
    if (cname == "count_star" || (cname == "count" && agg.children.empty())) {
        if (agg.IsDistinct()) return false;
        is_count_star_out = can_order_out = true;
        return true;
    }
    if (cname == "count") return !agg.children.empty();
    if (cname == "sum" || cname == "sum_no_overflow" || cname == "avg") {
        if (agg.IsDistinct() || agg.children.empty()) return false;
        can_order_out = true;
        return true;
    }
    if (cname == "min" || cname == "max") {
        if (agg.children.empty()) return false;
        can_order_out = true;
        return true;
    }
    return false;
}

// Peels an expression through upper_projs -> [having_filter] -> lower_projs down to agg_node slot.
// cast_mode: 0 = none, 1 = monotonic cast, 2 = strict order-preserving cast.
bool ResolveOrderExprToAggSlot(const Expression *expr,
                               const std::vector<const ExecNode *> &upper_projs,
                               const ExecNode *having_filter_or_null,
                               const std::vector<const ExecNode *> &lower_projs,
                               const ExecNode &agg_node, int cast_mode, size_t &agg_slot_out) {
    auto peel = [&](const Expression *e) -> const Expression * {
        return (cast_mode == 0) ? e : PeelOrderCast(e, cast_mode == 2);
    };
    const Expression *cur = peel(expr);
    for (size_t p = 0u; p < upper_projs.size(); ++p) {
        size_t slot = 0u;
        if (!cur || !agg_sink_detail::ResolveExprColSlot(*cur, upper_projs[p]->output_bindings,
                                                         upper_projs[p]->expressions.size(), slot)) {
            return false;
        }
        cur = peel(upper_projs[p]->expressions[slot].get());
    }
    bool translated_filter_ref = false;
    idx_t filter_child_slot = 0;
    if (having_filter_or_null && !having_filter_or_null->projection_map.empty() && cur &&
        cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
        if (idx >= having_filter_or_null->projection_map.size()) return false;
        filter_child_slot = having_filter_or_null->projection_map[idx];
        translated_filter_ref = true;
    }
    for (size_t p = 0u; p < lower_projs.size(); ++p) {
        size_t slot = 0u;
        if (translated_filter_ref) {
            if (filter_child_slot >= lower_projs[p]->expressions.size()) return false;
            slot = static_cast<size_t>(filter_child_slot);
            translated_filter_ref = false;
        } else if (!cur || !agg_sink_detail::ResolveExprColSlot(
                               *cur, lower_projs[p]->output_bindings,
                               lower_projs[p]->expressions.size(), slot)) {
            return false;
        }
        cur = peel(lower_projs[p]->expressions[slot].get());
    }
    const size_t total_slots = agg_node.groups.size() + agg_node.expressions.size();
    if (translated_filter_ref) {
        if (filter_child_slot >= total_slots) return false;
        agg_slot_out = static_cast<size_t>(filter_child_slot);
        return true;
    }
    return cur != nullptr &&
           agg_sink_detail::ResolveExprColSlot(*cur, agg_node.output_bindings, total_slots,
                                               agg_slot_out);
}

bool TryPrepareSingletonTieBreakPlan(const ExecNode &topn_node,
                                     const std::vector<const ExecNode *> &proj_chain,
                                     const ExecNode &agg_node, uint32_t order_agg_idx,
                                     std::vector<SingletonSecOrderTarget> &sec_targets_out) {
    sec_targets_out.clear();
    const size_t num_keys = agg_node.groups.size(), num_aggs = agg_node.expressions.size();
    if (topn_node.orders.size() <= 1u || topn_node.orders.size() > TENZZA_SORT_MAX_KEYS ||
        topn_node.orders[0].type != OrderType::DESCENDING || num_keys == 0u ||
        order_agg_idx >= num_aggs) {
        return false;
    }
    std::vector<bool> agg_is_cs(num_aggs, false), agg_ord(num_aggs, false);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        bool cs = false, co = false;
        if (!IsSingleRowEvaluableAggFunction(agg_node.expressions[a]->Cast<BoundAggregateExpression>(),
                                             cs, co)) {
            return false;
        }
        agg_is_cs[a] = cs;
        agg_ord[a] = co;
    }
    if (!agg_is_cs[order_agg_idx] ||
        agg_node.expressions[order_agg_idx]->return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }
    std::vector<const ExecNode *> empty_lower;
    sec_targets_out.reserve(topn_node.orders.size() - 1u);
    for (size_t oi = 1u; oi < topn_node.orders.size(); ++oi) {
        const ExecOrderSpec &ord = topn_node.orders[oi];
        if (!ord.expression) return false;
        CheckNonBinaryCollationOrThrow(*ord.expression);
        size_t agg_slot = 0u;
        if (!ResolveOrderExprToAggSlot(ord.expression.get(), proj_chain, nullptr, empty_lower,
                                       agg_node, 2, agg_slot)) {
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
            if (aidx >= num_aggs || !agg_ord[aidx]) return false;
            tgt.is_constant_one = agg_is_cs[aidx];
            tgt.index = aidx;
        }
        sec_targets_out.push_back(tgt);
    }
    return true;
}

bool TryBindSingletonSecSortColumn(const DeviceTable &work_table,
                                   const std::vector<PreparedAggItem> &items,
                                   const SingletonSecOrderTarget &tgt, DeviceColumn &col_out,
                                   bool &needs_f64_cast_out) {
    needs_f64_cast_out = false;
    if (tgt.is_group_key) {
        if (tgt.index >= work_table.columns.size()) return false;
        col_out = ShareColumn(work_table.columns[tgt.index]);
        return true;
    }
    if (tgt.index >= items.size()) return false;
    const PreparedAggItem &it = items[tgt.index];
    if (!it.has_value_col || it.value_col_idx >= work_table.columns.size()) return false;
    const DeviceColumn &vcol = work_table.columns[it.value_col_idx];
    if (it.agg_op == TENZZA_AGG_OP_MIN || it.agg_op == TENZZA_AGG_OP_MAX) {
        if (vcol.logical_type != it.return_type) return false;
    } else if (it.agg_op == TENZZA_AGG_OP_SUM_I128) {
        const LogicalType &vt = vcol.logical_type, &rt = it.return_type;
        if (!(vt.IsIntegral() && rt.IsIntegral()) &&
            !(vt.id() == LogicalTypeId::DECIMAL && rt.id() == LogicalTypeId::DECIMAL &&
              DecimalType::GetScale(vt) == DecimalType::GetScale(rt))) {
            return false;
        }
    } else if (it.agg_op == TENZZA_AGG_OP_SUM_F64) {
        if (vcol.dtype != TENZZA_DTYPE_F64 &&
            !(vcol.dtype == TENZZA_DTYPE_F32 && it.return_type.id() == LogicalTypeId::DOUBLE)) {
            return false;
        }
    } else if (it.agg_op == TENZZA_AGG_OP_AVG) {
        if (it.return_type.id() != LogicalTypeId::DOUBLE) return false;
        const LogicalTypeId vid = vcol.logical_type.id();
        const bool lossless =
            (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
             vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::UTINYINT ||
             vid == LogicalTypeId::USMALLINT || vid == LogicalTypeId::UINTEGER ||
             vid == LogicalTypeId::FLOAT || vid == LogicalTypeId::DOUBLE);
        needs_f64_cast_out = !lossless;
    } else {
        return false;
    }
    col_out = ShareColumn(vcol);
    return true;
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
    if (input_val.IsNull()) return Value(target_type);
    return (input_val.type() == target_type) ? input_val : input_val.DefaultCastAs(target_type);
}

bool TryResolveSingletonTiePlateau(ExecRuntimeState &state, const ExecNode &topn_node,
                                   const std::vector<const ExecNode *> &proj_chain,
                                   const ExecNode &agg_node, uint32_t order_agg_idx,
                                   uint64_t need_top,
                                   const std::vector<SingletonSecOrderTarget> &sec_targets,
                                   const DeviceTable &agg_out, CapturedAggWorkTable &captured_work,
                                   DeviceTable &out_table) {
    const uint64_t kMaxSingletonTopM = 4096ULL;
    const size_t num_keys = agg_node.groups.size(), num_aggs = agg_node.expressions.size();
    if (!captured_work.valid || need_top == 0ULL || need_top > kMaxSingletonTopM ||
        agg_out.row_count == 0ULL || agg_out.columns.size() != num_keys + num_aggs ||
        captured_work.items.size() != num_aggs || captured_work.work_table.columns.size() < num_keys ||
        captured_work.work_table.row_count == 0ULL) {
        return false;
    }
    const DeviceTable &work_table = captured_work.work_table;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (work_table.columns[k].logical_type != agg_out.columns[k].logical_type ||
            work_table.columns[k].IsIndexedStoreRef() || work_table.columns[k].IsNativeNested() ||
            work_table.columns[k].IsTransientDict()) {
            return false;
        }
    }

    const DeviceColumn &pri_col = agg_out.columns[num_keys + order_agg_idx];
    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    uint64_t ge2 = 0ULL, sum_ge2_rows = 0ULL;
    int64_t prev_cnt = std::numeric_limits<int64_t>::max();
    Vector cnt_vec(pri_col.logical_type);
    for (uint64_t off = 0ULL; off < agg_out.row_count; off += batch_cap) {
        const uint64_t batch = std::min<uint64_t>(batch_cap, agg_out.row_count - off);
        DownloadColumnToVector(pri_col, off, batch, state.device_id, cnt_vec);
        for (uint64_t i = 0ULL; i < batch; ++i) {
            const Value v = cnt_vec.GetValue(static_cast<idx_t>(i));
            if (v.IsNull()) return false;
            const int64_t c = v.GetValue<int64_t>();
            if (c < 1LL || c > prev_cnt) return false;
            prev_cnt = c;
            if (c >= 2LL) {
                ++ge2;
                const uint64_t cu = static_cast<uint64_t>(c);
                if (cu > kMaxSingletonTopM || sum_ge2_rows > kMaxSingletonTopM - cu) return false;
                sum_ge2_rows += cu;
            }
        }
    }
    if (ge2 >= need_top) return false;
    const uint64_t need_singletons = need_top - ge2;
    if (need_singletons > kMaxSingletonTopM || sum_ge2_rows > kMaxSingletonTopM - need_singletons) return false;
    const uint64_t top_m = need_singletons + sum_ge2_rows;

    std::vector<DeviceColumn> raw_sec_cols;
    std::vector<uint8_t> sec_needs_f64;
    std::vector<uint32_t> sec_order_flags;
    for (size_t i = 0u; i < sec_targets.size(); ++i) {
        if (sec_targets[i].is_constant_one) continue;
        DeviceColumn scol;
        bool need_f64 = false;
        if (!TryBindSingletonSecSortColumn(work_table, captured_work.items, sec_targets[i], scol,
                                           need_f64)) {
            return false;
        }
        ExecOrderSpec dummy_ord;
        dummy_ord.type = sec_targets[i].order_type;
        dummy_ord.null_order = sec_targets[i].null_order;
        raw_sec_cols.push_back(std::move(scol));
        sec_needs_f64.push_back(need_f64 ? 1u : 0u);
        sec_order_flags.push_back(BuildSortOrderFlags(dummy_ord));
    }

    vector<LogicalType> agg_out_types;
    agg_out_types.reserve(agg_out.columns.size());
    for (size_t c = 0u; c < agg_out.columns.size(); ++c) agg_out_types.push_back(agg_out.columns[c].logical_type);
    ColumnDataCollection combined_coll(state.exec_ctx.client, agg_out_types);
    ColumnDataAppendState combined_append;
    combined_coll.InitializeAppend(combined_append);

    auto read_key_tuple = [&](const DataChunk &ch, idx_t r) -> std::vector<Value> {
        std::vector<Value> gk; gk.reserve(num_keys);
        for (size_t k = 0u; k < num_keys; ++k) gk.push_back(ch.GetValue(static_cast<idx_t>(k), r));
        return gk;
    };

    std::unordered_set<std::vector<Value>, GroupKeyTupleHash, GroupKeyTupleEqual> ge2_keys;
    if (ge2 > 0ULL) {
        ge2_keys.reserve(static_cast<size_t>(ge2) * 2u + 8u);
        DataChunk ge2_chunk; ge2_chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_out_types);
        for (uint64_t off = 0ULL; off < ge2; off += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, ge2 - off);
            ge2_chunk.Reset();
            for (size_t c = 0u; c < agg_out.columns.size(); ++c) {
                DownloadColumnToVector(agg_out.columns[c], off, batch, state.device_id, ge2_chunk.data[c]);
            }
            ge2_chunk.SetCardinality(static_cast<idx_t>(batch));
            for (idx_t r = 0; r < static_cast<idx_t>(batch); ++r) ge2_keys.insert(read_key_tuple(ge2_chunk, r));
            combined_coll.Append(combined_append, ge2_chunk);
        }
        if (ge2_keys.size() != static_cast<size_t>(ge2)) return false;
    }

    DeviceBuffer d_win_base_rids, d_surv_ids;
    uint64_t win_count = 0ULL, total_surviving = work_table.row_count;
    bool filtered_subset = false;
    if (work_table.has_filter_bitmask) {
        d_surv_ids.Allocate(work_table.row_count * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(
                            nullptr, work_table.filter_bitmask.As<uint64_t>(), work_table.row_count,
                            d_surv_ids.As<uint32_t>(), &total_surviving, state.device_id),
                        "TryResolveSingletonTiePlateau:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (total_surviving == 0ULL) return false;
        filtered_subset = (total_surviving < work_table.row_count);
    }

    if (raw_sec_cols.empty()) {
        win_count = std::min<uint64_t>(top_m, total_surviving);
        d_win_base_rids = filtered_subset ? std::move(d_surv_ids)
                                          : MakeArangeI32OnGpu(0LL, win_count, state.device_id);
    } else {
        bool any_sec_vref = false;
        for (size_t i = 0u; i < raw_sec_cols.size(); ++i) {
            if (raw_sec_cols[i].dtype == TENZZA_DTYPE_VARCHAR && raw_sec_cols[i].IsStoreRef()) {
                any_sec_vref = true;
                break;
            }
        }
        const bool use_masked_sort =
            filtered_subset && any_sec_vref && total_surviving > 10000000ULL &&
            raw_sec_cols.size() < TENZZA_SORT_MAX_KEYS;

        DeviceTable key_table;
        key_table.device_id = state.device_id;
        key_table.row_count =
            (filtered_subset && !use_masked_sort) ? total_surviving : work_table.row_count;
        std::vector<TenzzaSortKeySpec> key_specs;
        if (use_masked_sort) {
            DeviceColumn mask_holder = AllocateDeviceColumn(
                LogicalType::UTINYINT, TENZZA_DTYPE_U8, work_table.row_count, 0ULL, false, state.device_id);
            mask_holder.valid_bits = work_table.filter_bitmask.Share();
            mask_holder.has_nulls = true;
            fused_stage_op::ExprProgBuilder fb(1u, TENZZA_DTYPE_U8);
            fb.Col(0u, 0u, TENZZA_DTYPE_U8);
            fb.Emit(TENZZA_EOP_IS_NOT_NULL, 1u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
            fb.ConstI64(2u, TENZZA_DTYPE_U8, 1LL);
            fb.ConstI64(3u, TENZZA_DTYPE_U8, 0LL);
            fb.Emit(TENZZA_EOP_CASE_WHEN, 4u, 1u, 2u, 3u, TENZZA_DTYPE_U8);
            std::vector<const DeviceColumn *> fin(1u, &mask_holder);
            key_table.columns.push_back(RunCompiledProgramOnGpu(state, fb.prog, fin, LogicalType::UTINYINT));
            TenzzaSortKeySpec ks0;
            std::memset(&ks0, 0, sizeof(ks0));
            ks0.order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST;
            key_specs.push_back(ks0);
        }
        for (size_t i = 0u; i < raw_sec_cols.size(); ++i) {
            DeviceColumn kcol =
                (filtered_subset && !use_masked_sort)
                    ? GatherColumn(raw_sec_cols[i], d_surv_ids.As<int32_t>(), total_surviving, false,
                                   state.device_id)
                    : std::move(raw_sec_cols[i]);
            if (sec_needs_f64[i] != 0u) kcol = CastColumnOnGpu(state, kcol, LogicalType::DOUBLE);
            TenzzaSortKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
            ks.order_flags = sec_order_flags[i];
            key_table.columns.push_back(std::move(kcol));
            key_specs.push_back(ks);
        }

        const uint64_t sort_limit = std::min<uint64_t>(top_m, total_surviving);
        std::vector<TenzzaColumnView> key_views;
        const TenzzaTableDesc key_desc =
            BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);
        const TenzzaSortPlanDesc plan = BuildTopNSortPlanDesc(key_specs, sort_limit);

        DeviceBuffer d_topn_pos(sort_limit * sizeof(uint32_t), state.device_id);
        DispatchSortMultiKey(key_desc, plan, d_topn_pos.As<uint32_t>(), &win_count, state.device_id);
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        state.RecordKernelLaunch(1ULL);
        if (win_count == 0ULL) return false;
        if (filtered_subset && !use_masked_sort) {
            d_win_base_rids.Allocate(win_count * sizeof(uint32_t), state.device_id);
            TenzzaColumnView sv, mv;
            std::memset(&sv, 0, sizeof(sv));
            std::memset(&mv, 0, sizeof(mv));
            sv.d_data = d_surv_ids.Data(); sv.row_count = total_surviving; sv.dtype = TENZZA_DTYPE_U32;
            mv.d_data = d_win_base_rids.Data(); mv.row_count = win_count; mv.dtype = TENZZA_DTYPE_U32;
            CheckPrimStatus(GetPrimitivesApi().gather(&sv, d_topn_pos.As<int32_t>(), win_count, 0u,
                                                      &mv, state.device_id),
                            "TryResolveSingletonTiePlateau:map_rids");
            state.RecordKernelLaunch(1ULL);
        } else {
            d_win_base_rids = std::move(d_topn_pos);
        }
    }
    if (win_count == 0ULL) return false;

    DeviceTable win_tbl;
    win_tbl.row_count = win_count;
    win_tbl.device_id = state.device_id;
    vector<LogicalType> work_types;
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        win_tbl.columns.push_back(GatherColumn(work_table.columns[c], d_win_base_rids.As<int32_t>(),
                                               win_count, false, state.device_id));
        work_types.push_back(work_table.columns[c].logical_type);
    }
    ColumnDataCollection win_coll(state.exec_ctx.client, work_types);
    DownloadTableToCollection(state.exec_ctx.client, win_tbl, state.device_id, win_coll);

    std::unordered_set<std::vector<Value>, GroupKeyTupleHash, GroupKeyTupleEqual> seen_singletons;
    seen_singletons.reserve(static_cast<size_t>(need_singletons) * 2u + 8u);
    DataChunk out_chunk, scan_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_out_types);
    ColumnDataScanState scan_state;
    win_coll.InitializeScan(scan_state);
    win_coll.InitializeScanChunk(scan_chunk);
    idx_t out_row = 0;
    uint64_t picked = 0ULL;
    while (picked < need_singletons && win_coll.Scan(scan_state, scan_chunk)) {
        for (idx_t r = 0; r < scan_chunk.size() && picked < need_singletons; ++r) {
            std::vector<Value> row_key = read_key_tuple(scan_chunk, r);
            if (!ge2_keys.empty() && ge2_keys.find(row_key) != ge2_keys.end()) continue;
            if (seen_singletons.find(row_key) != seen_singletons.end()) return false;
            for (size_t k = 0u; k < num_keys; ++k) out_chunk.SetValue(static_cast<idx_t>(k), out_row, row_key[k]);
            seen_singletons.insert(std::move(row_key));
            for (size_t a = 0u; a < num_aggs; ++a) {
                const PreparedAggItem &it = captured_work.items[a];
                Value raw_in = it.has_value_col ? scan_chunk.GetValue(static_cast<idx_t>(it.value_col_idx), r) : Value();
                out_chunk.SetValue(static_cast<idx_t>(num_keys + a), out_row,
                                   EvalSingleRowAggValue(it, raw_in, agg_out_types[num_keys + a]));
            }
            if (++out_row == STANDARD_VECTOR_SIZE) {
                out_chunk.SetCardinality(out_row); combined_coll.Append(combined_append, out_chunk);
                out_chunk.Reset(); out_row = 0;
            }
            ++picked;
        }
    }
    if (out_row > 0) {
        out_chunk.SetCardinality(out_row);
        combined_coll.Append(combined_append, out_chunk);
    }
    if ((win_count == top_m && picked < need_singletons) || combined_coll.Count() == 0) return false;

    const vector<ColumnBinding> agg_bindings = agg_out.bindings;
    captured_work = CapturedAggWorkTable();
    DeviceTable stage = ApplyProjChain(state, proj_chain,
                                       UploadCollectionToTable(combined_coll, agg_bindings, state.device_id));
    out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(stage));
    return true;
}

inline bool IsNodeCteCachedTopNAgg(const ExecRuntimeState &state, const ExecNode &node) {
    return state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(node) != nullptr;
}

bool InlineSingleProjLayerTopNAgg(unique_ptr<Expression> &expr_ptr, const ExecNode &proj_node,
                                  size_t &budget) {
    if (!expr_ptr || budget == 0u) return false;
    --budget;
    size_t slot = 0u;
    if (agg_sink_detail::ResolveExprColSlot(*expr_ptr, proj_node.output_bindings,
                                            proj_node.expressions.size(), slot)) {
        if (!proj_node.expressions[slot]) return false;
        expr_ptr = proj_node.expressions[slot]->Copy();
        return true;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
        expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineSingleProjLayerTopNAgg(child, proj_node, budget)) ok = false;
    });
    return ok;
}

bool NormalizeTableBoundRefsToColRefs(unique_ptr<Expression> &expr_ptr, const DeviceTable &tbl) {
    if (!expr_ptr) return false;
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= tbl.columns.size() || idx >= tbl.bindings.size()) return false;
        expr_ptr = make_uniq<BoundColumnRefExpression>(
            tbl.columns[static_cast<size_t>(idx)].logical_type,
            tbl.bindings[static_cast<size_t>(idx)]);
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !NormalizeTableBoundRefsToColRefs(child, tbl)) ok = false;
    });
    return ok;
}

void MarkUncondUpperProjRefs(const Expression &expr, const ExecNode &proj_node,
                             std::vector<uint8_t> &strict_used_out) {
    size_t slot = 0u;
    if (agg_sink_detail::ResolveExprColSlot(expr, proj_node.output_bindings, strict_used_out.size(),
                                            slot)) {
        strict_used_out[slot] = 1u;
        return;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION ||
        (cls == ExpressionClass::BOUND_OPERATOR &&
         expr.Cast<BoundOperatorExpression>().GetExpressionType() == ExpressionType::OPERATOR_COALESCE) ||
        (cls == ExpressionClass::BOUND_FUNCTION &&
         CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "nullif")) {
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        MarkUncondUpperProjRefs(child, proj_node, strict_used_out);
    });
}

uint64_t ExtractHavingMinCountMultiProj(const ExecNode &agg_node,
                                        const std::vector<const ExecNode *> &lower_projs,
                                        const vector<unique_ptr<Expression>> &filter_exprs) {
    if (lower_projs.empty()) return ExtractHavingMinGroupCount(agg_node, nullptr, filter_exprs);
    if (lower_projs.size() == 1u) return ExtractHavingMinGroupCount(agg_node, lower_projs[0], filter_exprs);
    vector<unique_ptr<Expression>> inlined;
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (!filter_exprs[i]) continue;
        unique_ptr<Expression> cp = filter_exprs[i]->Copy();
        size_t budget = kMaxHavingTopNInlinedNodes;
        bool ok = true;
        for (size_t p = 0u; p + 1u < lower_projs.size() && ok; ++p) {
            ok = InlineSingleProjLayerTopNAgg(cp, *lower_projs[p], budget);
        }
        if (ok) inlined.push_back(std::move(cp));
    }
    return ExtractHavingMinGroupCount(agg_node, lower_projs.back(), inlined);
}

bool IsHavingStrictlySubsumedByCountStarMin(const ExecNode &agg_node,
                                            const std::vector<const ExecNode *> &lower_projs,
                                            const vector<unique_ptr<Expression>> &filter_exprs,
                                            uint64_t min_cnt, uint32_t &count_star_agg_idx_out) {
    count_star_agg_idx_out = std::numeric_limits<uint32_t>::max();
    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (filter_exprs[i]) FlattenConjunctionAndExprs(*filter_exprs[i], flat);
    }
    if (flat.empty()) return false;

    auto peel_widening_int = [](const Expression *e) -> const Expression * {
        for (int d = 0; d < 4 && e && e->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) break;
            const LogicalTypeId s = ce.child->return_type.id(), dst = ce.return_type.id();
            if (!((s == LogicalTypeId::BIGINT && dst == LogicalTypeId::HUGEINT) ||
                  (s == LogicalTypeId::INTEGER &&
                   (dst == LogicalTypeId::BIGINT || dst == LogicalTypeId::HUGEINT)))) {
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
        if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) return false;
        const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) return false;
        ExpressionType op = cmp.GetExpressionType();
        const Expression *col_side = nullptr, *const_side = nullptr;
        if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            col_side = cmp.left.get(); const_side = cmp.right.get();
        } else if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            col_side = cmp.right.get(); const_side = cmp.left.get();
            op = FlipGpuComparisonType(op);
        } else {
            return false;
        }
        if (op != ExpressionType::COMPARE_GREATERTHAN &&
            op != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return false;
        }
        size_t agg_slot = 0u;
        if (!ResolveOrderExprToAggSlot(peel_widening_int(col_side), empty_upper, nullptr,
                                       lower_projs, agg_node, 0, agg_slot) ||
            agg_slot < num_keys) {
            return false;
        }
        const uint32_t aidx = static_cast<uint32_t>(agg_slot - num_keys);
        if (aidx >= agg_node.expressions.size() || !agg_node.expressions[aidx] ||
            agg_node.expressions[aidx]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg = agg_node.expressions[aidx]->Cast<BoundAggregateExpression>();
        const std::string cname = CanonicalFuncName(agg);
        if (!((cname == "count_star" || (cname == "count" && agg.children.empty())) &&
              !agg.IsDistinct() && !agg.filter)) {
            return false;
        }
        int64_t kv = 0LL;
        bool is_null_kv = false;
        if (!fused_stage_op::TryExtractConstInt64Opt(nullptr, *const_side, is_null_kv, kv) || is_null_kv) {
            const Value &v = const_side->Cast<BoundConstantExpression>().value;
            if (v.IsNull() || v.type().id() != LogicalTypeId::HUGEINT ||
                !Hugeint::TryCast<int64_t>(HugeIntValue::Get(v), kv)) {
                return false;
            }
        }
        uint64_t implied = 1ULL;
        if (op == ExpressionType::COMPARE_GREATERTHAN) {
            if (kv == std::numeric_limits<int64_t>::max()) return false;
            implied = (kv <= 0LL) ? 1ULL : (static_cast<uint64_t>(kv) + 1ULL);
        } else {
            implied = (kv <= 1LL) ? 1ULL : static_cast<uint64_t>(kv);
        }
        max_implied = std::max(max_implied, implied);
        if (matched_idx == std::numeric_limits<uint32_t>::max()) matched_idx = aidx;
        else if (matched_idx != aidx) return false;
    }
    if (matched_idx == std::numeric_limits<uint32_t>::max() ||
        (max_implied > 1ULL && max_implied != min_cnt)) {
        return false;
    }
    count_star_agg_idx_out = matched_idx;
    return true;
}

DeviceTable ApplyHavingFilterOnTable(ExecRuntimeState &state, const ExecNode &having_filter,
                                     DeviceTable input) {
    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(having_filter.output_types, having_filter.output_bindings,
                                        state.device_id);
    }
    if (!having_filter.expressions.empty()) {
        EnsureHostTableUploadedToGpu(state, input);
        DeviceColumn pred = EvalFilterPredBoolOnGpu(state, input, having_filter.expressions);
        DeviceBuffer d_ids(input.row_count * sizeof(uint32_t), state.device_id);
        uint64_t surv = 0ULL;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(
                            pred.data.As<uint8_t>(),
                            pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                            input.row_count, d_ids.As<uint32_t>(), &surv, state.device_id),
                        "ApplyHavingFilterOnTable:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surv == 0ULL) {
            return MakeEmptyTableFromSchema(having_filter.output_types,
                                            having_filter.output_bindings, state.device_id);
        }
        if (surv < input.row_count) input = GatherTable(input, d_ids.As<int32_t>(), surv, false, state.device_id);
    }
    return ApplyProjectionMapOrRebind(std::move(input), having_filter.projection_map,
                                      having_filter.output_bindings, state.device_id);
}

bool ExecuteHavingResidualTopNFused(ExecRuntimeState &state, const ExecNode &topn_node,
                                    const std::vector<const ExecNode *> &upper_projs,
                                    const ExecNode &having_filter,
                                    const std::vector<const ExecNode *> &lower_projs,
                                    const ExecNode &agg_node, uint64_t min_cnt,
                                    DeviceTable &out_table) {
    if (topn_node.orders.size() > TENZZA_SORT_MAX_KEYS) return false;
    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m = (topn_node.has_offset && topn_node.offset_val > 0LL)
                                  ? static_cast<uint64_t>(topn_node.offset_val)
                                  : 0ULL;
    auto return_empty = [&]() -> bool {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    };

    GroupedAggExecOptions agg_opts;
    agg_opts.min_group_count = min_cnt;
    agg_opts.has_limit = false;
    DeviceTable stage = ExecuteAggregateNodeImpl(state, agg_node, &agg_opts);
    if (stage.row_count == 0ULL) return return_empty();
    EnsureHostTableUploadedToGpu(state, stage);
    if (stage.has_filter_bitmask) {
        EnsureCompactedOnGpu(stage, state.device_id);
        if (stage.row_count == 0ULL) return return_empty();
    }
    stage = ApplyProjChain(state, lower_projs, std::move(stage), true);

    DeviceBuffer d_having_bits;
    bool has_having_mask = false, have_surv_cnt = false;
    uint64_t surv_groups = stage.row_count;
    if (!having_filter.expressions.empty()) {
        DeviceColumn pred = EvalFilterPredBoolOnGpu(state, stage, having_filter.expressions);
        d_having_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
        state.RecordKernelLaunch(1ULL);
        has_having_mask = true;
        have_surv_cnt = TryCountBitmaskSetBitsOnGpu(state, d_having_bits, stage.row_count, surv_groups);
        if (have_surv_cnt && surv_groups == 0ULL) return return_empty();
    }

    for (size_t i = 0u; i < having_filter.projection_map.size(); ++i) {
        if (having_filter.projection_map[i] >= stage.columns.size()) return false;
    }
    DeviceTable post_having = ApplyProjectionMapOrRebind(
        std::move(stage), having_filter.projection_map, having_filter.output_bindings, state.device_id);

    auto fallback_compacted_topn = [&]() -> bool {
        DeviceTable cur_tbl;
        if (has_having_mask) {
            DeviceBuffer d_surv(
                std::max<uint64_t>(1ULL, have_surv_cnt ? surv_groups : post_having.row_count) *
                    sizeof(uint32_t),
                state.device_id);
            uint64_t actual_surv = 0ULL;
            CheckPrimStatus(GetPrimitivesApi().select_nonzero(
                                nullptr, d_having_bits.As<uint64_t>(), post_having.row_count,
                                d_surv.As<uint32_t>(), &actual_surv, state.device_id),
                            "ExecuteHavingResidualTopNFused:fallback_compact");
            state.RecordKernelLaunch(1ULL);
            if (actual_surv == 0ULL) return return_empty();
            cur_tbl = GatherTable(post_having, d_surv.As<int32_t>(), actual_surv, false, state.device_id);
            cur_tbl.bindings = post_having.bindings;
        } else {
            cur_tbl = std::move(post_having);
        }
        cur_tbl = ApplyProjChain(state, upper_projs, std::move(cur_tbl));
        out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(cur_tbl));
        return true;
    };

    bool can_defer_upper = true, has_throwing_upper_ord = false;
    if (!upper_projs.empty()) {
        std::vector<std::vector<uint8_t>> strict_ord(upper_projs.size());
        for (size_t p = 0u; p < upper_projs.size(); ++p) strict_ord[p].assign(upper_projs[p]->expressions.size(), 0u);
        for (size_t k = 0u; k < topn_node.orders.size(); ++k) {
            if (!topn_node.orders[k].expression) { can_defer_upper = false; break; }
            MarkUncondUpperProjRefs(*topn_node.orders[k].expression, *upper_projs[0], strict_ord[0]);
        }
        for (size_t p = 0u; can_defer_upper && p + 1u < upper_projs.size(); ++p) {
            for (size_t i = 0u; i < upper_projs[p]->expressions.size(); ++i) {
                if (strict_ord[p][i] != 0u && upper_projs[p]->expressions[i]) {
                    MarkUncondUpperProjRefs(*upper_projs[p]->expressions[i], *upper_projs[p + 1u],
                                            strict_ord[p + 1u]);
                }
            }
        }
        for (size_t p = 0u; can_defer_upper && p < upper_projs.size(); ++p) {
            for (size_t i = 0u; i < upper_projs[p]->expressions.size(); ++i) {
                if (!upper_projs[p]->expressions[i]) { can_defer_upper = false; break; }
                const Expression &pe = *upper_projs[p]->expressions[i];
                if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe)) {
                    can_defer_upper = false;
                    break;
                }
                if (!pruner_helpers::IsNonThrowingPayloadExpr(pe)) {
                    if (strict_ord[p][i] == 0u) { can_defer_upper = false; break; }
                    has_throwing_upper_ord = true;
                }
            }
        }
    }
    if (!can_defer_upper) return fallback_compacted_topn();

    vector<unique_ptr<Expression>> inlined_orders;
    bool any_expr_ord = false;
    for (size_t k = 0u; k < topn_node.orders.size(); ++k) {
        if (!topn_node.orders[k].expression || ExprContainsErrorFunction(*topn_node.orders[k].expression)) {
            return fallback_compacted_topn();
        }
        unique_ptr<Expression> cp = topn_node.orders[k].expression->Copy();
        size_t budget = kMaxHavingTopNInlinedNodes;
        for (size_t p = 0u; p < upper_projs.size(); ++p) {
            if (!InlineSingleProjLayerTopNAgg(cp, *upper_projs[p], budget)) return fallback_compacted_topn();
        }
        if (!NormalizeTableBoundRefsToColRefs(cp, post_having) || cp->IsVolatile() ||
            cp->HasSubquery() || ExprContainsErrorFunction(*cp)) {
            return fallback_compacted_topn();
        }
        CheckNonBinaryCollationOrThrow(*cp);
        idx_t slot = 0;
        if (cp->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            !post_having.FindColumnByBinding(cp->Cast<BoundColumnRefExpression>().binding, slot) ||
            slot >= post_having.columns.size() ||
            post_having.columns[slot].logical_type != cp->return_type) {
            any_expr_ord = true;
        }
        inlined_orders.push_back(std::move(cp));
    }

    const uint64_t eff_groups = have_surv_cnt ? surv_groups : post_having.row_count;
    const uint64_t out_cap = (limit_k == 0ULL || offset_m >= eff_groups)
                                 ? 0ULL
                                 : std::min<uint64_t>(limit_k, eff_groups - offset_m);
    if (out_cap == 0ULL) return has_throwing_upper_ord ? fallback_compacted_topn() : return_empty();

    const uint64_t *d_mask_ptr = has_having_mask ? d_having_bits.As<uint64_t>() : nullptr;
    DeviceBuffer d_win_ids(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;
    bool sorted_ok = false;

    auto check_sort_rc = [&](int32_t rc) -> bool {
        if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (rc != TENZZA_SORT_OK) return false;
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        state.RecordKernelLaunch(1ULL);
        return true;
    };

    if (any_expr_ord && GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered() &&
        post_having.columns.size() <= 255u) {
        const size_t nkeys = inlined_orders.size();
        std::vector<TenzzaSortKeySpec> kspecs(nkeys);
        std::vector<LoweredExprProgram> progs(nkeys);
        std::vector<uint8_t> is_ek(nkeys, 0u), col_in_expr(post_having.columns.size(), 0u);
        bool lower_ok = true;
        for (size_t k = 0u; k < nkeys && lower_ok; ++k) {
            std::memset(&kspecs[k], 0, sizeof(TenzzaSortKeySpec));
            kspecs[k].order_flags = BuildSortOrderFlags(topn_node.orders[k]);
            idx_t dslot = 0;
            if (inlined_orders[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                post_having.FindColumnByBinding(inlined_orders[k]->Cast<BoundColumnRefExpression>().binding, dslot) &&
                dslot < post_having.columns.size() &&
                post_having.columns[dslot].logical_type == inlined_orders[k]->return_type) {
                kspecs[k].col_idx = static_cast<uint32_t>(dslot);
                continue;
            }
            ExprLoweringOptions lopts; lopts.site = ExprLoweringSite::PROJECTION;
            LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(*inlined_orders[k], lopts);
            if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() ||
                lp.program.collation_is_non_binary || lp.program.output_dtype == TENZZA_DTYPE_I128 ||
                lp.program.output_dtype == TENZZA_DTYPE_VARCHAR || lp.program.num_instructions == 0u ||
                lp.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) { lower_ok = false; break; }
            std::vector<uint8_t> remap(lp.inputs.size(), 0u);
            for (size_t i = 0u; i < lp.inputs.size(); ++i) {
                idx_t cslot = 0;
                if (lp.inputs[i].is_bound_ref) {
                    if (lp.inputs[i].ref_index >= post_having.columns.size()) { lower_ok = false; break; }
                    cslot = lp.inputs[i].ref_index;
                } else if (!post_having.FindColumnByBinding(lp.inputs[i].binding, cslot)) { lower_ok = false; break; }
                const DeviceColumn &ic = post_having.columns[cslot];
                if (ic.dtype == TENZZA_DTYPE_I128 || ic.dtype == TENZZA_DTYPE_VARCHAR || ic.IsNativeNested()) { lower_ok = false; break; }
                remap[i] = static_cast<uint8_t>(cslot); col_in_expr[cslot] = 1u;
            }
            for (uint16_t pc = 0u; lower_ok && pc < lp.program.num_instructions; ++pc) {
                TenzzaExprInstr &ins = lp.program.instructions[pc];
                if (ins.opcode == TENZZA_EOP_STRING_PRED_REF || (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg >= remap.size())) {
                    lower_ok = false; break;
                }
                if (ins.opcode == TENZZA_EOP_COLUMN) ins.src0_reg = remap[ins.src0_reg];
            }
            if (lower_ok) {
                lp.program.num_inputs = static_cast<uint8_t>(post_having.columns.size());
                progs[k] = std::move(lp); is_ek[k] = 1u;
            }
        }
        bool views_ok = lower_ok;
        for (size_t c = 0u; views_ok && c < post_having.columns.size(); ++c) {
            if (post_having.columns[c].IsNativeNested()) views_ok = false;
            else if (col_in_expr[c] && (post_having.columns[c].IsTransientDict() || post_having.columns[c].IsIndexedStoreRef())) {
                EnsureFlatOnGpu(post_having.columns[c], state.device_id);
            }
        }
        if (views_ok) {
            std::vector<TenzzaColumnView> pviews;
            const TenzzaTableDesc pdesc = BuildSortOrKeyTableDescFlexSafe(post_having, state.device_id, pviews);
            std::vector<const TenzzaExprProgramDesc *> pptrs(nkeys, nullptr);
            for (size_t k = 0u; k < nkeys; ++k) if (is_ek[k]) pptrs[k] = &progs[k].program;
            const TenzzaSortPlanDesc splan = BuildTopNSortPlanDesc(kspecs, out_cap, offset_m);
            sorted_ok = check_sort_rc(TryDispatchSortMultiKeyExprFiltered(
                pdesc, splan, &pptrs[0], d_mask_ptr, d_win_ids.As<uint32_t>(), &out_count, state.device_id));
        }
    }

    const SortV2FilteredApi &fapi = GetSortV2FilteredApi();
    if (!sorted_ok && fapi.Available()) {
        DeviceTable key_table; key_table.row_count = post_having.row_count; key_table.device_id = state.device_id;
        std::vector<TenzzaSortKeySpec> kspecs;
        bool keys_ok = true;
        try {
            for (size_t k = 0u; k < inlined_orders.size(); ++k) {
                TenzzaSortKeySpec ks; std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                ks.order_flags = BuildSortOrderFlags(topn_node.orders[k]);
                key_table.columns.push_back(EvaluateExprOnGpu(state, post_having, *inlined_orders[k], ExprLoweringSite::PROJECTION));
                kspecs.push_back(ks);
            }
        } catch (const OutOfRangeException &) { keys_ok = false; }
        catch (const ConversionException &) { keys_ok = false; }
        catch (const InvalidInputException &) { keys_ok = false; }
        if (keys_ok) {
            std::vector<TenzzaColumnView> kviews;
            const TenzzaTableDesc kdesc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, kviews);
            const TenzzaSortPlanDesc splan = BuildTopNSortPlanDesc(kspecs, out_cap, offset_m);
            sorted_ok = check_sort_rc(fapi.multi_key_filtered(
                &kdesc, &splan, d_mask_ptr, d_win_ids.As<uint32_t>(), &out_count, state.device_id));
        }
    }
    if (!sorted_ok) return fallback_compacted_topn();
    if (out_count == 0ULL) return return_empty();

    if (upper_projs.empty()) {
        DeviceTable res;
        res.row_count = out_count;
        res.device_id = state.device_id;
        res.bindings = topn_node.output_bindings;
        const size_t nout =
            topn_node.projection_map.empty() ? post_having.columns.size() : topn_node.projection_map.size();
        res.columns.reserve(nout);
        for (size_t i = 0u; i < nout; ++i) {
            const idx_t sc =
                topn_node.projection_map.empty() ? static_cast<idx_t>(i) : topn_node.projection_map[i];
            res.columns.push_back(GatherColumn(post_having.columns[sc], d_win_ids.As<int32_t>(),
                                               out_count, false, state.device_id));
        }
        out_table = std::move(res);
        return true;
    }

    DeviceTable win_tbl = GatherTable(post_having, d_win_ids.As<int32_t>(), out_count, false, state.device_id);
    win_tbl.bindings = post_having.bindings;
    win_tbl = ApplyProjChain(state, upper_projs, std::move(win_tbl));
    out_table = ApplyProjectionMapOrRebind(std::move(win_tbl), topn_node.projection_map,
                                           topn_node.output_bindings, state.device_id);
    return true;
}

bool ShouldYieldDistinctTopNToPartitioned(ExecRuntimeState &state, const ExecNode &agg_node) {
    if (!state.forced_variant.empty() || agg_node.children.size() != 1u || !agg_node.children[0]) return false;
    bool has_dist = false, touches_v = false;
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct()) has_dist = true;
        for (size_t c = 0u; !touches_v && c < ba.children.size(); ++c) {
            if (ba.children[c] && ba.children[c]->return_type.id() == LogicalTypeId::VARCHAR) touches_v = true;
        }
    }
    if (!has_dist) return false;
    for (size_t k = 0u; !touches_v && k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] && agg_node.groups[k]->return_type.id() == LogicalTypeId::VARCHAR) touches_v = true;
    }
    const bool agg_tier1 = agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan);
    bool has_below_vx = false;
    const ExecNode *bc = agg_node.children[0].get();
    for (size_t bd = 0u; bc && bc->kind == ExecNodeKind::PROJECTION && bd < 4u &&
                         bc->children.size() == 1u && bc->children[0]; ++bd, bc = bc->children[0].get()) {
        for (size_t i = 0u; !has_below_vx && i < bc->expressions.size(); ++i) {
            if (bc->expressions[i] && ExprHasComputedVarcharTransform(*bc->expressions[i], false, agg_tier1)) has_below_vx = true;
        }
    }
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_known = (live_hr != std::numeric_limits<uint64_t>::max());
    return (has_below_vx && (agg_tier1 || (hr_known && live_hr < (5120ULL << 20)))) ||
           (touches_v && hr_known && live_hr < (3584ULL << 20));
}

} // namespace

namespace ops_detail {

bool TryExecuteTopNOverAggregate(ExecRuntimeState &state, const ExecNode &topn_node,
                                 DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &topn_node.phys_plan)) return false;
    if (topn_node.kind != ExecNodeKind::TOP_N || !topn_node.has_limit || topn_node.limit_val < 0LL ||
        topn_node.orders.empty() || topn_node.children.size() != 1u || !topn_node.children[0] ||
        state.forced_variant == "sort.v2_multi_key_gpu" ||
        state.forced_variant == "sort.v2_topn_gpu") {
        return false;
    }
    int32_t forced_agg = TENZZA_AGG_VARIANT_AUTO;
    if (TryParseForcedAggVariant(state.forced_variant, forced_agg) &&
        forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) {
        return false;
    }

    std::vector<const ExecNode *> upper_projs, lower_projs;
    const ExecNode *having_filter = nullptr;
    const ExecNode *cur_node = topn_node.children[0].get();
    auto peel_projs = [&](std::vector<const ExecNode *> &dst) -> bool {
        while (cur_node && cur_node->kind == ExecNodeKind::PROJECTION &&
               dst.size() < kMaxHavingTopNProjDepth) {
            if (cur_node->children.size() != 1u || !cur_node->children[0] ||
                IsNodeCteCachedTopNAgg(state, *cur_node)) {
                return false;
            }
            dst.push_back(cur_node);
            cur_node = cur_node->children[0].get();
        }
        return true;
    };
    if (!peel_projs(upper_projs)) return false;
    if (cur_node && cur_node->kind == ExecNodeKind::FILTER) {
        if (cur_node->children.size() != 1u || !cur_node->children[0] ||
            IsNodeCteCachedTopNAgg(state, *cur_node)) {
            return false;
        }
        having_filter = cur_node;
        cur_node = cur_node->children[0].get();
        if (!peel_projs(lower_projs)) return false;
    }
    const ExecNode *agg_node = cur_node;
    if (!agg_node || agg_node->kind != ExecNodeKind::AGGREGATE || agg_node->groups.empty() ||
        agg_node->has_extended_aggs || agg_node->has_grouping_sets ||
        agg_node->expressions.empty() || agg_node->expressions.size() > TENZZA_AGG_MAX_AGGS ||
        IsNodeCteCachedTopNAgg(state, *agg_node)) {
        return false;
    }

    if (!having_filter && ShouldYieldDistinctTopNToPartitioned(state, *agg_node)) return false;

    uint64_t having_min_cnt = 0ULL;
    bool having_subsumed = false;
    uint32_t having_cs_idx = std::numeric_limits<uint32_t>::max();
    if (having_filter) {
        for (size_t fi = 0u; fi < having_filter->expressions.size(); ++fi) {
            if (!having_filter->expressions[fi]) continue;
            const Expression &fe = *having_filter->expressions[fi];
            CheckNonBinaryCollationOrThrow(fe);
            if (fe.IsVolatile() || fe.HasSubquery() || ExprContainsErrorFunction(fe)) return false;
        }
        having_min_cnt = ExtractHavingMinCountMultiProj(*agg_node, lower_projs, having_filter->expressions);
        having_subsumed =
            having_filter->expressions.empty() ||
            IsHavingStrictlySubsumedByCountStarMin(*agg_node, lower_projs, having_filter->expressions,
                                                   having_min_cnt, having_cs_idx);
    }

    const ExecOrderSpec &ord0 = topn_node.orders[0];
    if (!ord0.expression) return false;
    const size_t num_keys = agg_node->groups.size();
    uint32_t order_agg_idx = std::numeric_limits<uint32_t>::max();
    size_t resolved_slot = 0u;
    if (ResolveOrderExprToAggSlot(ord0.expression.get(), upper_projs, having_filter, lower_projs,
                                  *agg_node, 1, resolved_slot) &&
        resolved_slot >= num_keys) {
        order_agg_idx = static_cast<uint32_t>(resolved_slot - num_keys);
    }

    auto try_residual_having = [&]() -> bool {
        if (having_filter && forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) {
            return ExecuteHavingResidualTopNFused(state, topn_node, upper_projs, *having_filter,
                                                  lower_projs, *agg_node, having_min_cnt, out_table);
        }
        return false;
    };

    const bool having_case_a_exact =
        !having_filter || having_filter->expressions.empty() ||
        (having_subsumed && order_agg_idx == having_cs_idx && ord0.type == OrderType::DESCENDING);
    if ((having_filter && !having_case_a_exact) || order_agg_idx == std::numeric_limits<uint32_t>::max()) {
        return try_residual_having();
    }

    bool order_agg_never_null = false;
    if (agg_node->expressions[order_agg_idx] &&
        agg_node->expressions[order_agg_idx]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
        const std::string oc =
            CanonicalFuncName(agg_node->expressions[order_agg_idx]->Cast<BoundAggregateExpression>());
        order_agg_never_null = (oc == "count_star" || oc == "count");
    }
    if ((!order_agg_never_null && ord0.null_order != OrderByNullType::NULLS_LAST &&
         ord0.null_order != OrderByNullType::ORDER_DEFAULT) ||
        agg_node->expressions[order_agg_idx]->return_type.id() == LogicalTypeId::FLOAT) {
        return try_residual_having();
    }

    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m = (topn_node.has_offset && topn_node.offset_val > 0LL)
                                  ? static_cast<uint64_t>(topn_node.offset_val)
                                  : 0ULL;
    auto return_empty = [&]() -> bool {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    };
    if (limit_k == 0ULL) return return_empty();

    const bool multi_key = (topn_node.orders.size() > 1u);
    if (multi_key && (offset_m > 16384ULL || limit_k > 16384ULL)) return try_residual_having();

    bool sec_tiebreak_exact = false;
    uint8_t sec_tb_flags = 0u, sec_tb_key_idx = 0u;
    if (topn_node.orders.size() == 2u && topn_node.orders[1].expression && num_keys <= 255u) {
        const ExecOrderSpec &ord1 = topn_node.orders[1];
        size_t rk = num_keys;
        TenzzaDType sec_dt = TENZZA_DTYPE_I64;
        if (ResolveOrderExprToAggSlot(ord1.expression.get(), upper_projs, having_filter, lower_projs,
                                      *agg_node, 0, rk) &&
            rk < num_keys && rk < agg_node->output_types.size() &&
            ord1.expression->return_type == agg_node->output_types[rk] &&
            TryMapLogicalTypeToBridgeDType(agg_node->output_types[rk], sec_dt) &&
            sec_dt <= TENZZA_DTYPE_VARCHAR) {
            sec_tiebreak_exact = true;
            sec_tb_key_idx = static_cast<uint8_t>(rk);
            sec_tb_flags = static_cast<uint8_t>(
                0x01u | ((ord1.type == OrderType::DESCENDING) ? 0x02u : 0u) |
                ((ord1.null_order == OrderByNullType::NULLS_FIRST) ? 0x04u : 0u));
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

    const std::vector<std::string> prev_variants = state.stats.executed_variants;
    const std::string prev_primary = state.stats.primary_variant;
    const std::string prev_family = state.stats.primary_operator_family;

    std::vector<SingletonSecOrderTarget> singleton_sec_targets;
    const bool singleton_eligible =
        !having_filter && !use_direct_a7_limit && multi_key && a7_opts.order_desc &&
        need_top > 0ULL && need_top <= 4096ULL &&
        TryPrepareSingletonTieBreakPlan(topn_node, upper_projs, *agg_node, order_agg_idx,
                                        singleton_sec_targets);
    CapturedAggWorkTable captured_work;
    DeviceTable agg_out = ExecuteAggregateNodeImpl(
        state, *agg_node, &a7_opts, singleton_eligible ? &captured_work : nullptr);
    if (agg_out.row_count == 0ULL) return return_empty();

    auto apply_post_agg_chain = [&](DeviceTable stage) -> DeviceTable {
        stage = ApplyProjChain(state, lower_projs, std::move(stage));
        if (having_filter) stage = ApplyHavingFilterOnTable(state, *having_filter, std::move(stage));
        return ApplyProjChain(state, upper_projs, std::move(stage));
    };

    if (use_direct_a7_limit) {
        DeviceTable stage = apply_post_agg_chain(std::move(agg_out));
        if (stage.row_count == 0ULL) return return_empty();
        out_table = ApplyProjectionMapOrRebind(std::move(stage), topn_node.projection_map,
                                               topn_node.output_bindings, state.device_id);
        return true;
    }

    if (agg_out.row_count >= cand_k && need_top > 0ULL && need_top < agg_out.row_count) {
        const DeviceColumn &pri_col = agg_out.columns[num_keys + order_agg_idx];
        Vector v_cut(pri_col.logical_type), v_last(pri_col.logical_type);
        DownloadColumnToVector(pri_col, need_top - 1ULL, 1ULL, state.device_id, v_cut);
        DownloadColumnToVector(pri_col, agg_out.row_count - 1ULL, 1ULL, state.device_id, v_last);
        const Value cut_val = v_cut.GetValue(0);
        const bool plateau_excluded =
            (having_filter && having_min_cnt > 1ULL && !cut_val.IsNull() &&
             cut_val.GetValue<int64_t>() < static_cast<int64_t>(having_min_cnt));
        if (!plateau_excluded && ValuesOrderEqual(cut_val, v_last.GetValue(0))) {
            if (singleton_eligible && captured_work.valid && !cut_val.IsNull() &&
                cut_val.GetValue<int64_t>() == 1LL &&
                TryResolveSingletonTiePlateau(state, topn_node, upper_projs, *agg_node,
                                              order_agg_idx, need_top, singleton_sec_targets,
                                              agg_out, captured_work, out_table)) {
                return true;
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
    if (stage.row_count == 0ULL) return return_empty();
    out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(stage));
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
