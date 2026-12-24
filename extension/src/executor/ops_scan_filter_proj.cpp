// SPDX-License-Identifier: Apache-2.0
// Thin cross-TU forwarders into `executor/operators/scan_source.{hpp,cpp}` plus HAVING COUNT
// lower-bound extraction and tiny host-batch projection (Slice S-4C2).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-08 violations; Tier-2 policy via PhysicalNodePlan/ExecutionTier.

#include "executor/ops_internal.hpp"
#include "executor/operators/scan_source.hpp"
#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

bool IsForcedGpuExprVariant(const std::string &fv) {
    return fv == "expr.e3_bytecode_vm" || fv == "expr.e4_microtile" || fv == "expr.tiny_alu" ||
           fv == "expr.e5_jit" || fv == "str.s2_flat";
}

bool ResolveDirectColSlotInBindings(const Expression &expr,
                                    const std::unordered_map<uint64_t, idx_t> &bind_map,
                                    size_t num_cols, idx_t &slot_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        auto it = bind_map.find(PackBindingKey(cr.binding));
        if (it == bind_map.end()) return false;
        slot_out = it->second;
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        slot_out = expr.Cast<BoundReferenceExpression>().index;
        return slot_out < num_cols;
    }
    return false;
}

} // namespace

namespace ops_detail {

uint64_t ExtractHavingMinGroupCount(const ExecNode &agg_node, const ExecNode *mid_proj_or_null,
                                    const vector<unique_ptr<Expression>> &filter_exprs) {
    if (agg_node.groups.empty() || agg_node.expressions.empty() || filter_exprs.empty()) return 0ULL;
    const size_t num_keys = agg_node.groups.size();
    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (filter_exprs[i]) FlattenAndExprsForPrune(*filter_exprs[i], flat);
    }
    auto peel_cast = [](const Expression *e) -> const Expression * {
        for (int d = 0; d < 4 && e && e->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) break;
            const LogicalTypeId s = ce.child->return_type.id(), t = ce.return_type.id();
            const bool ok =
                (s == LogicalTypeId::BIGINT &&
                 (t == LogicalTypeId::HUGEINT || t == LogicalTypeId::DOUBLE || t == LogicalTypeId::DECIMAL)) ||
                (s == LogicalTypeId::INTEGER &&
                 (t == LogicalTypeId::BIGINT || t == LogicalTypeId::HUGEINT || t == LogicalTypeId::DOUBLE));
            if (!ok) break;
            e = ce.child.get();
        }
        return e;
    };
    auto resolves_to_count = [&](const Expression *e) -> bool {
        e = peel_cast(e);
        if (!e) return false;
        if (mid_proj_or_null) {
            const Expression *mapped = nullptr;
            if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const ColumnBinding &b = e->Cast<BoundColumnRefExpression>().binding;
                for (size_t i = 0u; i < mid_proj_or_null->output_bindings.size() &&
                                    i < mid_proj_or_null->expressions.size(); ++i) {
                    if (mid_proj_or_null->output_bindings[i] == b) { mapped = mid_proj_or_null->expressions[i].get(); break; }
                }
            } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = e->Cast<BoundReferenceExpression>().index;
                if (idx < mid_proj_or_null->expressions.size()) mapped = mid_proj_or_null->expressions[idx].get();
            }
            e = peel_cast(mapped);
            if (!e) return false;
        }
        size_t agg_idx = agg_node.expressions.size();
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const ColumnBinding &b = e->Cast<BoundColumnRefExpression>().binding;
            for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
                if (num_keys + a < agg_node.output_bindings.size() &&
                    agg_node.output_bindings[num_keys + a] == b) { agg_idx = a; break; }
            }
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = e->Cast<BoundReferenceExpression>().index;
            if (idx >= num_keys && idx < num_keys + agg_node.expressions.size()) agg_idx = idx - num_keys;
        }
        if (agg_idx >= agg_node.expressions.size() || !agg_node.expressions[agg_idx] ||
            agg_node.expressions[agg_idx]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const std::string cname = CanonicalFuncName(agg_node.expressions[agg_idx]->Cast<BoundAggregateExpression>());
        return cname == "count_star" || cname == "count";
    };

    uint64_t best_lb = 0ULL;
    const uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) continue;
        const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) continue;
        ExpressionType op = cmp.GetExpressionType();
        const BoundConstantExpression *ce = nullptr;
        if (resolves_to_count(cmp.left.get()) && cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            ce = &cmp.right->Cast<BoundConstantExpression>();
        } else if (resolves_to_count(cmp.right.get()) && cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            op = FlipGpuComparisonType(op);
            ce = &cmp.left->Cast<BoundConstantExpression>();
        }
        if (!ce || ce->value.IsNull() ||
            (op != ExpressionType::COMPARE_GREATERTHAN &&
             op != ExpressionType::COMPARE_GREATERTHANOREQUALTO && op != ExpressionType::COMPARE_EQUAL)) continue;
        const bool gt = (op == ExpressionType::COMPARE_GREATERTHAN);
        uint64_t lb = 0ULL;
        const LogicalTypeId vid = ce->value.type().id();
        if (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
            vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::BIGINT) {
            const int64_t kv = ce->value.GetValue<int64_t>();
            if (kv >= 0LL) lb = gt ? ((static_cast<uint64_t>(kv) < kMaxI64) ? (static_cast<uint64_t>(kv) + 1ULL) : 0ULL) : static_cast<uint64_t>(kv);
        } else if (vid == LogicalTypeId::UTINYINT || vid == LogicalTypeId::USMALLINT ||
                   vid == LogicalTypeId::UINTEGER || vid == LogicalTypeId::UBIGINT) {
            const uint64_t kv = ce->value.GetValue<uint64_t>();
            if (kv <= kMaxI64) lb = gt ? ((kv < kMaxI64) ? (kv + 1ULL) : 0ULL) : kv;
        } else if (vid == LogicalTypeId::HUGEINT) {
            int64_t kv = 0LL;
            if (Hugeint::TryCast<int64_t>(HugeIntValue::Get(ce->value), kv) && kv >= 0LL) {
                lb = gt ? ((static_cast<uint64_t>(kv) < kMaxI64) ? (static_cast<uint64_t>(kv) + 1ULL) : 0ULL) : static_cast<uint64_t>(kv);
            }
        } else if (vid == LogicalTypeId::DOUBLE || vid == LogicalTypeId::FLOAT) {
            const double dv = ce->value.GetValue<double>();
            if (std::isfinite(dv) && dv > 0.0 && dv <= 4503599627370496.0) {
                lb = gt ? (static_cast<uint64_t>(std::floor(dv)) + 1ULL) : static_cast<uint64_t>(std::ceil(dv));
            }
        }
        if (lb > best_lb) best_lb = lb;
    }
    return best_lb;
}

bool RewriteExprForHostBatchSchema(unique_ptr<Expression> &expr_ptr,
                                   const vector<ColumnBinding> &in_bindings,
                                   const vector<LogicalType> &in_types,
                                   std::unordered_map<idx_t, idx_t> &col_to_in_slot,
                                   std::vector<idx_t> &used_input_cols) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        idx_t col_idx = 0;
        bool found = false;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
            for (idx_t i = 0; i < in_bindings.size(); ++i) {
                if (in_bindings[i] == cr.binding) { col_idx = i; found = true; break; }
            }
        } else {
            col_idx = expr_ptr->Cast<BoundReferenceExpression>().index;
            found = true;
        }
        if (!found || col_idx >= in_types.size() || in_types[col_idx] != expr_ptr->return_type) return false;
        auto it = col_to_in_slot.find(col_idx);
        idx_t slot = (it != col_to_in_slot.end()) ? it->second : static_cast<idx_t>(used_input_cols.size());
        if (it == col_to_in_slot.end()) { used_input_cols.push_back(col_idx); col_to_in_slot[col_idx] = slot; }
        expr_ptr = make_uniq<BoundReferenceExpression>(expr_ptr->return_type, slot);
        return true;
    }
    switch (cls) {
    case ExpressionClass::BOUND_CONSTANT:
    case ExpressionClass::BOUND_CAST:
    case ExpressionClass::BOUND_FUNCTION:
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_OPERATOR:
    case ExpressionClass::BOUND_BETWEEN:
    case ExpressionClass::BOUND_CASE: break;
    default: return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && ch && !RewriteExprForHostBatchSchema(ch, in_bindings, in_types, col_to_in_slot, used_input_cols)) {
            ok = false;
        }
    });
    return ok;
}

} // namespace ops_detail

bool TryExecuteHostProjectionOnCollection(ExecRuntimeState &state, const ExecNode &node,
                                          const ColumnDataCollection &in_coll,
                                          const vector<ColumnBinding> &in_bindings,
                                          ColumnDataCollection &out_collection) {
    if (IsForcedGpuExprVariant(state.forced_variant) ||
        out_collection.ColumnCount() != node.expressions.size() ||
        in_coll.ColumnCount() != in_bindings.size()) return false;
    const vector<LogicalType> &out_types = out_collection.Types();
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) return false;
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        if (out_types[i] != node.expressions[i]->return_type) return false;
    }
    if (in_coll.Count() == 0u) return true;

    const vector<LogicalType> &src_types = in_coll.Types();
    std::unordered_map<uint64_t, idx_t> bind_to_src;
    for (size_t i = 0u; i < in_bindings.size(); ++i) bind_to_src[PackBindingKey(in_bindings[i])] = i;

    std::vector<int64_t> pass_src(node.expressions.size(), -1LL);
    std::unordered_map<idx_t, idx_t> col_to_slot;
    std::vector<idx_t> used_cols;
    vector<unique_ptr<Expression>> rewritten;
    vector<LogicalType> eval_types;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        idx_t si = 0;
        if (ResolveDirectColSlotInBindings(*node.expressions[i], bind_to_src, src_types.size(), si) &&
            src_types[si] == out_types[i]) {
            pass_src[i] = static_cast<int64_t>(si);
            continue;
        }
        unique_ptr<Expression> cp = node.expressions[i]->Copy();
        if (!RewriteExprForHostBatchSchema(cp, in_bindings, src_types, col_to_slot, used_cols)) return false;
        eval_types.push_back(out_types[i]);
        rewritten.push_back(std::move(cp));
    }

    ColumnDataScanState scan_state;
    in_coll.InitializeScan(scan_state);
    DataChunk src_chunk;
    in_coll.InitializeScanChunk(src_chunk);
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    if (rewritten.empty()) {
        DataChunk out_chunk;
        out_chunk.InitializeEmpty(out_types);
        while (in_coll.Scan(scan_state, src_chunk)) {
            for (size_t i = 0u; i < node.expressions.size(); ++i) {
                out_chunk.data[i].Reference(src_chunk.data[static_cast<idx_t>(pass_src[i])]);
            }
            out_chunk.SetCardinality(src_chunk.size());
            out_collection.Append(append_state, out_chunk);
        }
        return true;
    }

    vector<LogicalType> used_types;
    for (size_t i = 0u; i < used_cols.size(); ++i) used_types.push_back(src_types[used_cols[i]]);
    ExpressionExecutor executor(state.exec_ctx.client);
    for (size_t i = 0u; i < rewritten.size(); ++i) executor.AddExpression(*rewritten[i]);
    DataChunk in_chunk, eval_chunk, combined;
    if (!used_types.empty()) in_chunk.InitializeEmpty(used_types);
    eval_chunk.Initialize(Allocator::Get(state.exec_ctx.client), eval_types);
    combined.InitializeEmpty(out_types);
    while (in_coll.Scan(scan_state, src_chunk)) {
        for (size_t i = 0u; i < used_cols.size(); ++i) in_chunk.data[i].Reference(src_chunk.data[used_cols[i]]);
        in_chunk.SetCardinality(src_chunk.size());
        eval_chunk.Reset();
        executor.Execute(in_chunk, eval_chunk);
        state.stats.host_projection_rows += in_chunk.size();
        size_t ep = 0u;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            combined.data[i].Reference(
                (pass_src[i] >= 0LL) ? src_chunk.data[static_cast<idx_t>(pass_src[i])] : eval_chunk.data[ep++]);
        }
        combined.SetCardinality(src_chunk.size());
        out_collection.Append(append_state, combined);
    }
    return true;
}

bool TryExecuteTinyHostProjectionToCollection(ExecRuntimeState &state, const ExecNode &node,
                                              const DeviceTable &input,
                                              ColumnDataCollection &out_collection) {
    if (IsHostBackedTable(input)) {
        shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
        return in_coll && TryExecuteHostProjectionOnCollection(state, node, *in_coll,
                                                               input.bindings, out_collection);
    }
    if (input.has_filter_bitmask || input.row_count == 0ULL ||
        input.row_count > static_cast<uint64_t>(STANDARD_VECTOR_SIZE) ||
        node.expressions.size() < 16u || IsForcedGpuExprVariant(state.forced_variant) ||
        out_collection.ColumnCount() != node.expressions.size()) return false;
    const vector<LogicalType> &out_types = out_collection.Types();
    size_t non_trivial = 0u;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) return false;
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        if (out_types[i] != node.expressions[i]->return_type) return false;
        const ExpressionClass cls = node.expressions[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) ++non_trivial;
    }
    if (non_trivial < 8u) return false;

    vector<LogicalType> in_types;
    for (size_t i = 0u; i < input.columns.size(); ++i) in_types.push_back(input.columns[i].logical_type);
    std::unordered_map<idx_t, idx_t> col_to_slot;
    std::vector<idx_t> used_cols;
    vector<unique_ptr<Expression>> rewritten;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        unique_ptr<Expression> cp = node.expressions[i]->Copy();
        if (!RewriteExprForHostBatchSchema(cp, input.bindings, in_types, col_to_slot, used_cols)) return false;
        rewritten.push_back(std::move(cp));
    }
    vector<LogicalType> used_types;
    for (size_t i = 0u; i < used_cols.size(); ++i) used_types.push_back(in_types[used_cols[i]]);
    DataChunk in_chunk;
    if (!used_types.empty()) {
        in_chunk.Initialize(Allocator::Get(state.exec_ctx.client), used_types);
        for (size_t i = 0u; i < used_cols.size(); ++i) {
            DownloadColumnToVector(input.columns[used_cols[i]], 0ULL, input.row_count,
                                   state.device_id, in_chunk.data[i]);
        }
    }
    in_chunk.SetCardinality(static_cast<idx_t>(input.row_count));
    ExpressionExecutor executor(state.exec_ctx.client);
    for (size_t i = 0u; i < rewritten.size(); ++i) executor.AddExpression(*rewritten[i]);
    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);
    executor.Execute(in_chunk, out_chunk);
    state.stats.host_projection_rows += in_chunk.size();
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);
    out_collection.Append(append_state, out_chunk);
    return true;
}

DeviceTable ExecuteScanNode(ExecRuntimeState &state, const ExecNode &node) {
    return scan_source_detail::ExecuteUnifiedScanNode(state, node);
}
DeviceTable ExecuteFilterNode(ExecRuntimeState &state, const ExecNode &node) {
    return scan_source_detail::ExecuteUnifiedFilterNode(state, node);
}
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input) {
    return scan_source_detail::ExecuteUnifiedProjectionNodeWithInput(state, node, std::move(input));
}
DeviceTable ExecuteProjectionNode(ExecRuntimeState &state, const ExecNode &node) {
    return scan_source_detail::ExecuteUnifiedProjectionNode(state, node);
}

} // namespace tenzza
} // namespace duckdb
