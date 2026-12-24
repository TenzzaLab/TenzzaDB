// SPDX-License-Identifier: Apache-2.0
// Standalone TzdbCpuPlan predicate extractor, storage-metadata evaluator,
// wide-row .tzdb fetcher, and zero-GPU-load LogicalTzdbCpuSource /
// PhysicalTzdbCpuSource operators (strict -std=c++11).

#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_cpu_plan_lower_internal.hpp"

#include "plan/func_alias_canonical.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_cpu_exec.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

// ============================================================================
// Fixed-Type & Comparison Helpers
// ============================================================================

bool IsCpuFixedPredType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return true;
    default: return false;
    }
}

bool ExtractIntConstant(const Value &v, int64_t &out) {
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: out = v.GetValue<int32_t>(); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::DATE: out = v.GetValue<date_t>().days; return true;
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: out = BigIntValue::Get(v); return true;
    default: return false;
    }
}

bool ExtractConstForType(const Value &val, const LogicalType &col_type, int64_t &out) {
    if (val.IsNull()) return false;
    try {
        const Value cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
        return ExtractIntConstant(cast_v, out);
    } catch (...) {
        return false;
    }
}

bool HasNonBinaryVarcharCollation(const LogicalType &t) {
    if (t.id() != LogicalTypeId::VARCHAR) return false;
    const string col = StringUtil::Lower(StringType::GetCollation(t));
    return !col.empty() && col != "binary";
}

// ============================================================================
// StorageIndex & Wide-Row Parallel Fetcher
// ============================================================================

StorageIndex TransformStorageIndex(const ColumnIndex &column_id) {
    vector<StorageIndex> children;
    children.reserve(column_id.ChildIndexCount());
    for (size_t i = 0; i < column_id.ChildIndexCount(); ++i) {
        children.push_back(TransformStorageIndex(column_id.GetChildIndex(i)));
    }
    return StorageIndex(column_id.GetPrimaryIndex(), std::move(children));
}

class WideFetchThreadPool {
public:
    explicit WideFetchThreadPool(size_t num_workers) : num_workers_(num_workers) {
        for (size_t i = 0u; i < num_workers_; ++i) {
            std::thread([this]() { WorkerLoop(); }).detach();
        }
    }

    size_t Size() const {
        return num_workers_;
    }

    void ParallelFor(size_t total, const std::function<void(size_t)> &fn) {
        if (total == 0u) return;
        if (total == 1u) {
            fn(0u);
            return;
        }
        Batch batch(total, &fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            batches_.push_back(&batch);
        }
        cv_.notify_all();
        for (;;) {
            const size_t idx = batch.next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= total) break;
            fn(idx);
            batch.done.fetch_add(1u, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (std::vector<Batch *>::iterator it = batches_.begin(); it != batches_.end(); ++it) {
                if (*it == &batch) {
                    batches_.erase(it);
                    break;
                }
            }
        }
        {
            std::unique_lock<std::mutex> dlk(batch.wait_mu);
            batch.wait_cv.wait(dlk, [&]() {
                return batch.done.load(std::memory_order_acquire) >= total &&
                       batch.active_workers.load(std::memory_order_acquire) == 0u;
            });
        }
    }

private:
    struct Batch {
        size_t total;
        std::atomic<size_t> next;
        std::atomic<size_t> done;
        std::atomic<size_t> active_workers;
        const std::function<void(size_t)> *fn;
        std::mutex wait_mu;
        std::condition_variable wait_cv;

        Batch(size_t t, const std::function<void(size_t)> *f)
            : total(t), next(0u), done(0u), active_workers(0u), fn(f) {}
    };

    void WorkerLoop() {
        for (;;) {
            Batch *b = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    for (size_t i = 0u; i < batches_.size(); ++i) {
                        if (batches_[i]->next.load(std::memory_order_relaxed) <
                            batches_[i]->total) {
                            return true;
                        }
                    }
                    return false;
                });
                for (size_t i = 0u; i < batches_.size(); ++i) {
                    Batch *cand = batches_[i];
                    if (cand->next.load(std::memory_order_relaxed) < cand->total) {
                        cand->active_workers.fetch_add(1u, std::memory_order_acq_rel);
                        b = cand;
                        break;
                    }
                }
            }
            if (!b) continue;
            for (;;) {
                const size_t idx = b->next.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= b->total) break;
                (*b->fn)(idx);
                b->done.fetch_add(1u, std::memory_order_release);
            }
            {
                std::lock_guard<std::mutex> dlk(b->wait_mu);
                b->active_workers.fetch_sub(1u, std::memory_order_release);
                b->wait_cv.notify_one();
            }
        }
    }

    size_t num_workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Batch *> batches_;
};

WideFetchThreadPool &GetWideFetchPool() {
    static WideFetchThreadPool *inst = new WideFetchThreadPool(8u);
    return *inst;
}

// ============================================================================
// Predicate Extraction Helpers (TzdbCpuExtractAllPredicates)
// ============================================================================

void AddPredDedup(std::vector<TzdbCpuPredItem> &preds, TzdbCpuPredItem item) {
    if (item.op == TENZZA_PRED_IN && item.in_count > 1) {
        std::sort(item.vals, item.vals + item.in_count);
        int32_t uniq = 1;
        for (int32_t i = 1; i < item.in_count; ++i) {
            if (item.vals[i] != item.vals[uniq - 1]) item.vals[uniq++] = item.vals[i];
        }
        item.in_count = uniq;
    }
    if (item.op == TENZZA_PRED_IN && item.in_count == 1) item.op = TENZZA_PRED_EQ;
    for (size_t i = 0; i < preds.size(); ++i) {
        const TzdbCpuPredItem &ex = preds[i];
        if (ex.scan_slot == item.scan_slot && ex.op == item.op && ex.in_count == item.in_count) {
            bool same = true;
            for (int32_t k = 0; k < item.in_count; ++k) {
                if (ex.vals[k] != item.vals[k]) {
                    same = false;
                    break;
                }
            }
            if (same) return;
        }
    }
    preds.push_back(item);
}

bool CollectTableOrEq(const TableFilter &tf, const LogicalType &col_type,
                      std::vector<int64_t> &vals, int depth) {
    if (depth > 16) return false;
    if (tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const auto &or_f = tf.Cast<ConjunctionOrFilter>();
        if (or_f.child_filters.empty()) return false;
        for (size_t i = 0; i < or_f.child_filters.size(); ++i) {
            if (!or_f.child_filters[i] ||
                !CollectTableOrEq(*or_f.child_filters[i], col_type, vals, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    if (cmp.comparison_type != ExpressionType::COMPARE_EQUAL) return false;
    int64_t v = 0;
    if (!ExtractConstForType(cmp.constant, col_type, v)) return false;
    if (vals.size() >= 8u) return false;
    vals.push_back(v);
    return true;
}

bool ExtractFixedTableFilter(const TableFilter &tf, idx_t slot, const LogicalType &col_type,
                             std::vector<TzdbCpuPredItem> &out_preds, bool &saw_value_pred,
                             int depth) {
    if (depth > 16) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) return true;
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &and_f = tf.Cast<ConjunctionAndFilter>();
        if (and_f.child_filters.empty()) return false;
        bool local_val_pred = false;
        bool saw_not_null = false;
        for (size_t i = 0; i < and_f.child_filters.size(); ++i) {
            if (!and_f.child_filters[i]) continue;
            if (and_f.child_filters[i]->filter_type == TableFilterType::IS_NOT_NULL) {
                saw_not_null = true;
                continue;
            }
            if (!ExtractFixedTableFilter(*and_f.child_filters[i], slot, col_type, out_preds,
                                         local_val_pred, depth + 1)) {
                return false;
            }
        }
        if (saw_not_null && !local_val_pred) return false;
        if (local_val_pred) saw_value_pred = true;
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cmp = tf.Cast<ConstantFilter>();
        int32_t op = 0;
        if (!tzdb_cpu_lower_detail::MapExprCmpToResOp(cmp.comparison_type, op)) return false;
        int64_t v = 0;
        if (!ExtractConstForType(cmp.constant, col_type, v)) return false;
        TzdbCpuPredItem item;
        item.scan_slot = slot;
        item.op = op;
        item.in_count = 1;
        item.vals[0] = v;
        AddPredDedup(out_preds, item);
        saw_value_pred = true;
        return true;
    }
    if (tf.filter_type == TableFilterType::IN_FILTER) {
        const auto &in_f = tf.Cast<InFilter>();
        if (in_f.values.empty() || in_f.values.size() > 8u) return false;
        TzdbCpuPredItem item;
        item.scan_slot = slot;
        item.op = TENZZA_PRED_IN;
        item.in_count = static_cast<int32_t>(in_f.values.size());
        for (size_t k = 0; k < in_f.values.size(); ++k) {
            if (!ExtractConstForType(in_f.values[k], col_type, item.vals[k])) return false;
        }
        AddPredDedup(out_preds, item);
        saw_value_pred = true;
        return true;
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        std::vector<int64_t> vals;
        if (!CollectTableOrEq(tf, col_type, vals, 0) || vals.empty()) return false;
        TzdbCpuPredItem item;
        item.scan_slot = slot;
        item.op = TENZZA_PRED_IN;
        item.in_count = static_cast<int32_t>(vals.size());
        for (size_t k = 0; k < vals.size(); ++k) {
            item.vals[k] = vals[k];
        }
        AddPredDedup(out_preds, item);
        saw_value_pred = true;
        return true;
    }
    return false;
}

bool TryExtractContainsPatternFromTf(const string &pattern, string &literal_out) {
    if (pattern.size() < 2u || pattern.front() != '%' || pattern.back() != '%') return false;
    const string inner = pattern.substr(1u, pattern.size() - 2u);
    if (inner.empty() || inner.size() > 64u) return false;
    for (size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '%' || inner[i] == '_') return false;
    }
    literal_out = inner;
    return true;
}

bool ExtractVarcharTableFilter(const TableFilter &tf, idx_t slot, bool allow_like,
                               TzdbCpuPredSet &out, bool &saw_val_pred, int depth) {
    if (depth > 16) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) return true;
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &and_f = tf.Cast<ConjunctionAndFilter>();
        if (and_f.child_filters.empty()) return false;
        bool local_val = false;
        bool saw_not_null = false;
        for (size_t i = 0; i < and_f.child_filters.size(); ++i) {
            if (!and_f.child_filters[i]) continue;
            if (and_f.child_filters[i]->filter_type == TableFilterType::IS_NOT_NULL) {
                saw_not_null = true;
                continue;
            }
            if (!ExtractVarcharTableFilter(*and_f.child_filters[i], slot, allow_like, out,
                                           local_val, depth + 1)) {
                return false;
            }
        }
        if (saw_not_null && !local_val) return false;
        if (local_val) saw_val_pred = true;
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cmp = tf.Cast<ConstantFilter>();
        if (cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL && !cmp.constant.IsNull() &&
            cmp.constant.type().id() == LogicalTypeId::VARCHAR &&
            StringValue::Get(cmp.constant).empty()) {
            if (out.has_nonempty_str && out.nonempty_str_slot != slot) return false;
            out.has_nonempty_str = true;
            out.nonempty_str_slot = slot;
            saw_val_pred = true;
            return true;
        }
        return false;
    }
    if (tf.filter_type == TableFilterType::EXPRESSION_FILTER) {
        if (!allow_like) return false;
        const auto &ef = tf.Cast<ExpressionFilter>();
        if (!ef.expr) return false;
        bool negated = false;
        const Expression *pred_expr = ef.expr.get();
        if (pred_expr->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
            const auto &op_expr = pred_expr->Cast<BoundOperatorExpression>();
            if (op_expr.GetExpressionType() != ExpressionType::OPERATOR_NOT ||
                op_expr.children.size() != 1u || !op_expr.children[0] ||
                op_expr.return_type.id() != LogicalTypeId::BOOLEAN) {
                return false;
            }
            negated = true;
            pred_expr = op_expr.children[0].get();
        }
        if (pred_expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
        const auto &fn = pred_expr->Cast<BoundFunctionExpression>();
        if (fn.return_type.id() != LogicalTypeId::BOOLEAN) return false;
        const string fname = CanonicalFuncName(fn);
        const bool is_contains = (fname == "contains");
        const bool is_like = (fname == "~~" || fname == "like_escape");
        const bool is_not_like = (fname == "!~~" || fname == "not_like_escape");
        if (!is_contains && !is_like && !is_not_like) return false;
        if (is_not_like) negated = !negated;
        if (fn.children.size() < 2u || fn.children.size() > 3u || !fn.children[0] ||
            !fn.children[1]) {
            return false;
        }
        if (fn.children.size() == 3u) {
            if (!fn.children[2] ||
                fn.children[2]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                return false;
            }
            const Value &esc = fn.children[2]->Cast<BoundConstantExpression>().value;
            if (!esc.IsNull() &&
                (esc.type().id() != LogicalTypeId::VARCHAR || !StringValue::Get(esc).empty())) {
                return false;
            }
        }
        if (fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF ||
            fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const auto &col_ref = fn.children[0]->Cast<BoundReferenceExpression>();
        const auto &lit_expr = fn.children[1]->Cast<BoundConstantExpression>();
        if (col_ref.index != 0u || col_ref.return_type.id() != LogicalTypeId::VARCHAR ||
            lit_expr.value.IsNull() || lit_expr.value.type().id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        string lit;
        if (is_contains) {
            lit = StringValue::Get(lit_expr.value);
            if (lit.empty() || lit.size() > 64u) return false;
        } else {
            if (!TryExtractContainsPatternFromTf(StringValue::Get(lit_expr.value), lit)) {
                return false;
            }
        }
        if (out.has_like) return false;
        out.has_like = true;
        out.like_slot = slot;
        out.like_negate = negated ? 1 : 0;
        out.like_lit.assign(reinterpret_cast<const uint8_t *>(lit.data()),
                            reinterpret_cast<const uint8_t *>(lit.data()) + lit.size());
        saw_val_pred = true;
        return true;
    }
    return false;
}

bool CollectClauseOrEq(const TzdbCpuPlan &plan, int32_t clause_idx, int32_t &col_idx_io,
                       std::vector<int64_t> &vals, int depth) {
    if (depth > 16 || clause_idx < 0 ||
        static_cast<size_t>(clause_idx) >= plan.filter_clauses.size()) {
        return false;
    }
    const TzdbCpuFilterClause &c = plan.filter_clauses[static_cast<size_t>(clause_idx)];
    if (c.kind == TzdbCpuFilterClauseKind::OR) {
        return CollectClauseOrEq(plan, c.left_index, col_idx_io, vals, depth + 1) &&
               CollectClauseOrEq(plan, c.right_index, col_idx_io, vals, depth + 1);
    }
    if (c.kind == TzdbCpuFilterClauseKind::COMPARE && c.compare_op == TENZZA_PRED_EQ) {
        if (c.column_index < 0 ||
            static_cast<size_t>(c.column_index) >= plan.filter_input_indices.size()) {
            return false;
        }
        if (col_idx_io < 0) {
            col_idx_io = c.column_index;
        } else if (col_idx_io != c.column_index) {
            return false;
        }
        const idx_t slot = plan.filter_input_indices[static_cast<size_t>(c.column_index)];
        if (slot >= plan.scan->output_types.size()) return false;
        const LogicalType &col_type = plan.scan->output_types[slot];
        if (!IsCpuFixedPredType(col_type)) return false;
        int64_t v = 0;
        if (!ExtractConstForType(c.constant, col_type, v) || vals.size() >= 8u) return false;
        vals.push_back(v);
        return true;
    }
    return false;
}

bool ExtractClauseTree(const TzdbCpuPlan &plan, int32_t clause_idx,
                       std::vector<TzdbCpuPredItem> &out_preds, int depth) {
    if (depth > 32 || clause_idx < 0 ||
        static_cast<size_t>(clause_idx) >= plan.filter_clauses.size()) {
        return false;
    }
    const TzdbCpuFilterClause &c = plan.filter_clauses[static_cast<size_t>(clause_idx)];
    if (c.kind == TzdbCpuFilterClauseKind::AND) {
        return ExtractClauseTree(plan, c.left_index, out_preds, depth + 1) &&
               ExtractClauseTree(plan, c.right_index, out_preds, depth + 1);
    }
    if (c.kind == TzdbCpuFilterClauseKind::COMPARE) {
        if (c.column_index < 0 ||
            static_cast<size_t>(c.column_index) >= plan.filter_input_indices.size()) {
            return false;
        }
        const idx_t slot = plan.filter_input_indices[static_cast<size_t>(c.column_index)];
        if (slot >= plan.scan->output_types.size() || slot >= plan.scan->column_ids.size() ||
            plan.scan->column_ids[slot].IsVirtualColumn()) {
            return false;
        }
        const LogicalType &col_type = plan.scan->output_types[slot];
        if (!IsCpuFixedPredType(col_type)) return false;
        int64_t v = 0;
        if (!ExtractConstForType(c.constant, col_type, v)) return false;
        TzdbCpuPredItem item;
        item.scan_slot = slot;
        item.op = c.compare_op;
        item.in_count = 1;
        item.vals[0] = v;
        AddPredDedup(out_preds, item);
        return true;
    }
    if (c.kind == TzdbCpuFilterClauseKind::IN) {
        if (c.column_index < 0 ||
            static_cast<size_t>(c.column_index) >= plan.filter_input_indices.size() ||
            c.in_values.empty() || c.in_values.size() > 8u) {
            return false;
        }
        const idx_t slot = plan.filter_input_indices[static_cast<size_t>(c.column_index)];
        if (slot >= plan.scan->output_types.size() || slot >= plan.scan->column_ids.size() ||
            plan.scan->column_ids[slot].IsVirtualColumn()) {
            return false;
        }
        const LogicalType &col_type = plan.scan->output_types[slot];
        if (!IsCpuFixedPredType(col_type)) return false;
        TzdbCpuPredItem item;
        item.scan_slot = slot;
        item.op = TENZZA_PRED_IN;
        item.in_count = static_cast<int32_t>(c.in_values.size());
        for (size_t k = 0; k < c.in_values.size(); ++k) {
            if (!ExtractConstForType(c.in_values[k], col_type, item.vals[k])) return false;
        }
        AddPredDedup(out_preds, item);
        return true;
    }
    if (c.kind == TzdbCpuFilterClauseKind::OR) {
        int32_t col_idx = -1;
        std::vector<int64_t> vals;
        if (!CollectClauseOrEq(plan, clause_idx, col_idx, vals, 0) || col_idx < 0 ||
            vals.empty()) {
            return false;
        }
        const idx_t slot = plan.filter_input_indices[static_cast<size_t>(col_idx)];
        if (slot >= plan.scan->column_ids.size() ||
            plan.scan->column_ids[slot].IsVirtualColumn()) {
            return false;
        }
        TzdbCpuPredItem item;
        item.scan_slot = slot;
        item.op = TENZZA_PRED_IN;
        item.in_count = static_cast<int32_t>(vals.size());
        for (size_t k = 0; k < vals.size(); ++k) {
            item.vals[k] = vals[k];
        }
        AddPredDedup(out_preds, item);
        return true;
    }
    return false;
}


// ============================================================================
// Clean Storage Metadata Helpers
// ============================================================================

bool TryGetExactCleanTableRowCount(ClientContext &context, const TzdbCpuPlan &plan,
                                   idx_t &row_count) {
    if (!plan.scan || !plan.scan->bind_data) return false;
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted) return false;
    auto &duck_table = bind.table.Cast<DuckTableEntry>();
    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, duck_table)) {
        if (LocalStorage::Get(DuckTransaction::Get(context, duck_table.catalog))
                .Find(duck_table.GetStorage())) {
            return false;
        }
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
        if (tz->rg_count() > 0u) AddStorageRgPruned(static_cast<int64_t>(tz->rg_count()));
        row_count = static_cast<idx_t>(tz->total_rows());
        return true;
    }
    if (!bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !duck_table.GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        return false;
    }
    auto &storage = duck_table.GetStorage();
    idx_t exact_rows = 0;
    const auto partitions = storage.GetPartitionStats(context);
    for (size_t i = 0; i < partitions.size(); ++i) {
        if (partitions[i].count_type != CountType::COUNT_EXACT) return false;
        exact_rows += partitions[i].count;
    }
    if (exact_rows != storage.GetTotalRows()) return false;
    row_count = exact_rows;
    return true;
}

const char *PlanKindOperatorFamily(const TzdbCpuPlan &plan) {
    if (plan.storage_metadata_only) return "storage_minmax";
    switch (plan.kind) {
    case TzdbCpuPlanKind::EMPTY_RESULT: return "empty_result";
    case TzdbCpuPlanKind::CONSTANT_ROW: return "constant_row";
    case TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN: return "tzdb_cpu_linear_agg";
    case TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN: return "tzdb_cpu_ungrouped_agg";
    case TzdbCpuPlanKind::GROUPED_AGGREGATE_SCAN: return "tzdb_cpu_grouped_agg";
    case TzdbCpuPlanKind::FILTERED_SCAN: return "tzdb_cpu_point_select";
    case TzdbCpuPlanKind::ORDERED_FILTERED_SCAN: return "tzdb_cpu_zonemap_topk";
    default: return "tzdb_cpu_exec";
    }
}

} // namespace

// ============================================================================
// Public Free Functions
// ============================================================================

StorageIndex TzdbCpuResolveStorageIndex(TableCatalogEntry &table, const ColumnIndex &column_id) {
    if (column_id.IsRowIdColumn() || column_id.IsVirtualColumn()) {
        throw InternalException("stored column resolution received a virtual column");
    }
    StorageIndex result = TransformStorageIndex(column_id);
    result.SetIndex(table.GetColumn(column_id.ToLogical()).StorageOid());
    return result;
}

bool FetchTzdbRowsFast(ClientContext &ctx, const TzdbTableHandle &tz,
                       const std::vector<uint64_t> &rids,
                       const std::vector<uint32_t> &col_ids,
                       const vector<LogicalType> &out_types, DataChunk &out,
                       std::string &err) {
    const idx_t out_n = static_cast<idx_t>(rids.size());
    if (out_n == 0) {
        out.SetCardinality(0);
        return true;
    }
    const size_t n_cols = col_ids.size();
    if (n_cols != out_types.size() || out.ColumnCount() != n_cols) {
        err = "FetchTzdbRowsFast output arity mismatch";
        return false;
    }

    const auto &tz_types = tz.duckdb_types();
    bool exact_types_match = (out_n <= STANDARD_VECTOR_SIZE);
    for (size_t c = 0u; c < n_cols; ++c) {
        if (col_ids[c] >= tz.num_cols()) {
            err = "FetchTzdbRowsFast column index out of range";
            return false;
        }
        if (exact_types_match &&
            (out.data[c].GetType() != tz_types[col_ids[c]] ||
             out_types[c] != tz_types[col_ids[c]])) {
            exact_types_match = false;
        }
    }

    const size_t hw = static_cast<size_t>(
        std::max<idx_t>(1, TaskScheduler::GetScheduler(ctx).NumberOfThreads()));
    const size_t workers =
        std::min<size_t>(GetWideFetchPool().Size() + 1u, std::min<size_t>(hw, n_cols / 8u));
    if (n_cols < 16u || rids.size() >= 32u || workers <= 1u) {
        if (exact_types_match) {
            if (!tz.FetchRowsByIds64(rids, col_ids, out, err) || out.size() != out_n) return false;
            return true;
        }
        DataChunk fetched;
        fetched.Initialize(ctx, out_types);
        if (!tz.FetchRowsByIds64(rids, col_ids, fetched, err) || fetched.size() != out_n) return false;
        for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
            VectorOperations::Copy(fetched.data[col], out.data[col], out_n, 0, 0);
        }
        out.SetCardinality(out_n);
        return true;
    }

    struct ColSlice {
        size_t begin_col;
        size_t end_col;
        std::vector<uint32_t> slice_cids;
        DataChunk slice_chunk;
        std::string slice_err;
        bool ok;
        ColSlice() : begin_col(0u), end_col(0u), ok(false) {}
    };
    std::vector<ColSlice> slices(workers);
    for (size_t w = 0u; w < workers; ++w) {
        const size_t b = (w * n_cols) / workers;
        const size_t e = ((w + 1u) * n_cols) / workers;
        slices[w].begin_col = b;
        slices[w].end_col = e;
        slices[w].slice_cids.assign(col_ids.begin() + static_cast<std::ptrdiff_t>(b),
                                    col_ids.begin() + static_cast<std::ptrdiff_t>(e));
    }

    std::atomic<bool> any_failed(false);
    GetWideFetchPool().ParallelFor(workers, [&](size_t w) {
        if (any_failed.load(std::memory_order_acquire)) return;
        ColSlice &sl = slices[w];
        if (sl.slice_cids.empty()) {
            sl.ok = true;
            return;
        }
        if (!tz.FetchRowsByIds64(rids, sl.slice_cids, sl.slice_chunk, sl.slice_err) ||
            sl.slice_chunk.size() != out_n) {
            sl.ok = false;
            any_failed.store(true, std::memory_order_release);
            return;
        }
        sl.ok = true;
    });

    for (size_t w = 0u; w < workers; ++w) {
        if (!slices[w].ok) {
            err = slices[w].slice_err.empty() ? "parallel tzdb wide-row fetch failed"
                                              : slices[w].slice_err;
            return false;
        }
    }

    for (size_t w = 0u; w < workers; ++w) {
        ColSlice &sl = slices[w];
        const size_t cnt = sl.end_col - sl.begin_col;
        for (size_t j = 0u; j < cnt; ++j) {
            VectorOperations::Copy(sl.slice_chunk.data[j], out.data[sl.begin_col + j], out_n, 0,
                                   0);
        }
    }
    out.SetCardinality(out_n);
    return true;
}

bool TzdbCpuExtractAllPredicates(const TzdbCpuPlan &plan, bool allow_like,
                                 size_t max_fixed_preds, TzdbCpuPredSet &out) {
    out = TzdbCpuPredSet();
    if (!plan.scan) return false;
    const TzdbCpuScanSpec &scan = *plan.scan;

    if (scan.table_filters) {
        for (auto it = scan.table_filters->filters.begin();
             it != scan.table_filters->filters.end(); ++it) {
            const idx_t slot = it->first;
            const TableFilter *tf = it->second.get();
            if (!tf) continue;
            if (tf->filter_type == TableFilterType::OPTIONAL_FILTER) continue;
            if (slot >= scan.output_types.size() || slot >= scan.column_ids.size() ||
                scan.column_ids[slot].IsVirtualColumn()) {
                return false;
            }
            const LogicalType &col_type = scan.output_types[slot];
            if (col_type.id() == LogicalTypeId::VARCHAR) {
                if (HasNonBinaryVarcharCollation(col_type)) return false;
                bool saw_v = false;
                if (!ExtractVarcharTableFilter(*tf, slot, allow_like, out, saw_v, 0)) return false;
            } else if (IsCpuFixedPredType(col_type)) {
                bool saw_val = false;
                if (!ExtractFixedTableFilter(*tf, slot, col_type, out.fixed_preds, saw_val, 0)) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }

    if (!plan.filter_clauses.empty()) {
        if (plan.filter_root_index < 0 ||
            static_cast<size_t>(plan.filter_root_index) >= plan.filter_clauses.size()) {
            return false;
        }
        if (!ExtractClauseTree(plan, plan.filter_root_index, out.fixed_preds, 0)) return false;
    } else if (plan.filter_root_index >= 0) {
        return false;
    }

    if (out.fixed_preds.size() > max_fixed_preds) return false;

    for (size_t i = 0; i < plan.string_filters.size(); ++i) {
        const TzdbCpuStringFilterSpec &sf = plan.string_filters[i];
        if (sf.input_index >= scan.output_types.size() ||
            sf.input_index >= scan.column_ids.size() ||
            scan.column_ids[sf.input_index].IsVirtualColumn() ||
            scan.output_types[sf.input_index].id() != LogicalTypeId::VARCHAR ||
            HasNonBinaryVarcharCollation(scan.output_types[sf.input_index])) {
            return false;
        }
        if (sf.kind == TzdbCpuStringPredKind::NE && !sf.negate && sf.literal.empty()) {
            if (out.has_nonempty_str && out.nonempty_str_slot != sf.input_index) return false;
            out.has_nonempty_str = true;
            out.nonempty_str_slot = sf.input_index;
            continue;
        }
        if (allow_like && sf.kind == TzdbCpuStringPredKind::LIKE_CONTAINS &&
            sf.literal.size() <= 64u) {
            if (out.has_like) return false;
            out.has_like = true;
            out.like_slot = sf.input_index;
            out.like_negate = sf.negate ? 1 : 0;
            out.like_lit = sf.literal;
            continue;
        }
        return false;
    }
    return true;
}


bool IsCleanStorageMetadataOnlyTzdbCpuPlan(ClientContext &context, const TzdbCpuPlan &plan,
                                           vector<Value> &out_values) {
    if (plan.kind == TzdbCpuPlanKind::EMPTY_RESULT) {
        out_values.clear();
        return true;
    }
    if (plan.kind == TzdbCpuPlanKind::CONSTANT_ROW) {
        if (plan.constant_values.size() != plan.types.size()) return false;
        if (&out_values != &plan.constant_values) {
            out_values = plan.constant_values;
        }
        return true;
    }
    out_values.clear();
    if (plan.kind != TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !IsTableFunctionName(plan.scan->function, "seq_scan") ||
        !plan.scan->projection_ids.empty() || plan.aggregates.empty() || plan.types.empty() ||
        plan.aggregate_output_indices.size() != plan.types.size() ||
        (plan.scan->table_filters && !plan.scan->table_filters->filters.empty()) ||
        !plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        !plan.string_filters.empty() || !plan.ungrouped_affine_outputs.empty()) {
        return false;
    }

    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        !IsTableCleanForGpuResidentCache(context, bind.table.Cast<DuckTableEntry>())) {
        return false;
    }
    const bool table_is_empty = (TenzzaGetTableTotalRows(context, bind.table) == 0ULL);

    for (size_t i = 0; i < plan.aggregates.size(); ++i) {
        const TzdbCpuAggregateSpec &agg = plan.aggregates[i];
        if (agg.kind == TzdbCpuAggKind::COUNT_STAR && agg.result_type == LogicalType::BIGINT) continue;
        if (agg.kind != TzdbCpuAggKind::MIN && agg.kind != TzdbCpuAggKind::MAX) return false;
        if (agg.input_index < 0) return false;
        const idx_t src = static_cast<idx_t>(agg.input_index);
        if (src >= plan.scan->column_ids.size() || src >= plan.scan->output_types.size() ||
            plan.scan->column_ids[src].IsRowIdColumn() ||
            plan.scan->column_ids[src].IsEmptyColumn() ||
            plan.scan->column_ids[src].IsVirtualColumn() ||
            agg.input_type != plan.scan->output_types[src] || agg.result_type != agg.input_type) {
            return false;
        }
        const LogicalTypeId tid = agg.input_type.id();
        if (tid == LogicalTypeId::VARCHAR) return false;
        if (!table_is_empty && (tid == LogicalTypeId::DECIMAL || tid == LogicalTypeId::DOUBLE ||
                                tid == LogicalTypeId::FLOAT)) {
            return false;
        }
    }
    for (size_t i = 0; i < plan.aggregate_output_indices.size(); ++i) {
        if (plan.aggregate_output_indices[i] >= plan.aggregates.size() ||
            plan.types[i] != plan.aggregates[plan.aggregate_output_indices[i]].result_type) {
            return false;
        }
    }

    idx_t row_count = 0;
    if (!TryGetExactCleanTableRowCount(context, plan, row_count)) return false;
    out_values.resize(plan.types.size());
    if (row_count == 0) {
        for (size_t i = 0; i < out_values.size(); ++i) {
            const TzdbCpuAggregateSpec &agg = plan.aggregates[plan.aggregate_output_indices[i]];
            if (agg.kind == TzdbCpuAggKind::COUNT_STAR) {
                out_values[i] = Value::BIGINT(0);
            } else {
                out_values[i] = Value(plan.types[i]);
            }
        }
        return true;
    }

    auto &table = bind.table.Cast<DuckTableEntry>();
    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, table)) {
        auto make_tzdb_minmax_value = [](const LogicalType &lt, int64_t iv, uint64_t uv,
                                         double dv, bool is_float, bool is_unsigned,
                                         Value &out_v) -> bool {
            if (is_float) {
                if (!std::isfinite(dv)) return false;
                if (lt.id() == LogicalTypeId::FLOAT) {
                    out_v = Value::FLOAT(static_cast<float>(dv));
                    return true;
                }
                if (lt.id() == LogicalTypeId::DOUBLE) {
                    out_v = Value::DOUBLE(dv);
                    return true;
                }
                return false;
            }
            if (is_unsigned) {
                switch (lt.id()) {
                case LogicalTypeId::BOOLEAN: out_v = Value::BOOLEAN(uv != 0ULL); return true;
                case LogicalTypeId::UTINYINT:
                    out_v = Value::UTINYINT(static_cast<uint8_t>(uv));
                    return true;
                case LogicalTypeId::USMALLINT:
                    out_v = Value::USMALLINT(static_cast<uint16_t>(uv));
                    return true;
                case LogicalTypeId::UINTEGER:
                    out_v = Value::UINTEGER(static_cast<uint32_t>(uv));
                    return true;
                case LogicalTypeId::UBIGINT: out_v = Value::UBIGINT(uv); return true;
                default: return false;
                }
            }
            switch (lt.id()) {
            case LogicalTypeId::TINYINT: out_v = Value::TINYINT(static_cast<int8_t>(iv)); return true;
            case LogicalTypeId::SMALLINT: out_v = Value::SMALLINT(static_cast<int16_t>(iv)); return true;
            case LogicalTypeId::INTEGER: out_v = Value::INTEGER(static_cast<int32_t>(iv)); return true;
            case LogicalTypeId::BIGINT: out_v = Value::BIGINT(iv); return true;
            case LogicalTypeId::DATE: {
                const date_t d(static_cast<int32_t>(iv));
                if (!Date::IsFinite(d)) return false;
                out_v = Value::DATE(d);
                return true;
            }
            case LogicalTypeId::TIMESTAMP: {
                const timestamp_t ts(iv);
                if (!Timestamp::IsFinite(ts)) return false;
                out_v = Value::TIMESTAMP(ts);
                return true;
            }
            case LogicalTypeId::TIMESTAMP_TZ: {
                const timestamp_tz_t ts(iv);
                if (!Timestamp::IsFinite(ts)) return false;
                out_v = Value::TIMESTAMPTZ(ts);
                return true;
            }
            case LogicalTypeId::TIMESTAMP_SEC:
                out_v = Value::TIMESTAMPSEC(timestamp_sec_t(iv));
                return true;
            case LogicalTypeId::TIMESTAMP_MS:
                out_v = Value::TIMESTAMPMS(timestamp_ms_t(iv));
                return true;
            case LogicalTypeId::TIMESTAMP_NS:
                out_v = Value::TIMESTAMPNS(timestamp_ns_t(iv));
                return true;
            case LogicalTypeId::DECIMAL: {
                const uint8_t w = DecimalType::GetWidth(lt);
                const uint8_t s = DecimalType::GetScale(lt);
                if (lt.InternalType() == PhysicalType::INT16) {
                    out_v = Value::DECIMAL(static_cast<int16_t>(iv), w, s);
                    return true;
                }
                if (lt.InternalType() == PhysicalType::INT32) {
                    out_v = Value::DECIMAL(static_cast<int32_t>(iv), w, s);
                    return true;
                }
                if (lt.InternalType() == PhysicalType::INT64) {
                    out_v = Value::DECIMAL(iv, w, s);
                    return true;
                }
                return false;
            }
            default: return false;
            }
        };

        std::unordered_map<idx_t, std::pair<Value, Value>> tz_minmax_cache;
        const uint32_t num_rgs = tz->rg_count();
        for (size_t output = 0; output < out_values.size(); ++output) {
            const TzdbCpuAggregateSpec &agg = plan.aggregates[plan.aggregate_output_indices[output]];
            if (agg.kind == TzdbCpuAggKind::COUNT_STAR) {
                out_values[output] = Value::BIGINT(NumericCast<int64_t>(row_count));
                continue;
            }
            const idx_t col_src = static_cast<idx_t>(agg.input_index);
            auto cache_it = tz_minmax_cache.find(col_src);
            if (cache_it == tz_minmax_cache.end()) {
                const idx_t raw_cidx = plan.scan->column_ids[col_src].GetPrimaryIndex();
                if (raw_cidx >= tz->num_cols()) {
                    out_values.clear();
                    return false;
                }
                const uint32_t cidx = static_cast<uint32_t>(raw_cidx);
                const TzdbColSchema &sc = tz->col_schema(cidx);
                if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.logical_type == TZDB_TYPE_HUGEINT) {
                    out_values.clear();
                    return false;
                }
                const bool is_float = IsTzdbFixedFloating(sc.logical_type);
                const bool is_unsigned = !is_float && !IsTzdbFixedSigned(sc.logical_type);
                bool have_nonnull = false;
                int64_t mn_i = 0LL, mx_i = 0LL;
                uint64_t mn_u = 0ULL, mx_u = 0ULL;
                double mn_f = 0.0, mx_f = 0.0;

                for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
                    const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
                    const TzdbRgZoneMap &zm = cd.zone_map;
                    if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                        zm.null_count >= cd.row_count) {
                        continue;
                    }
                    if (!zm.has_min_max) {
                        out_values.clear();
                        return false;
                    }
                    if (is_float) {
                        if (!zm.is_floating || !std::isfinite(zm.min_f64) ||
                            !std::isfinite(zm.max_f64) || zm.min_f64 > zm.max_f64) {
                            out_values.clear();
                            return false;
                        }
                        if (!have_nonnull) {
                            mn_f = zm.min_f64;
                            mx_f = zm.max_f64;
                            have_nonnull = true;
                        } else {
                            if (zm.min_f64 < mn_f) mn_f = zm.min_f64;
                            if (zm.max_f64 > mx_f) mx_f = zm.max_f64;
                        }
                    } else if (is_unsigned) {
                        if (zm.is_floating || !zm.is_unsigned) {
                            out_values.clear();
                            return false;
                        }
                        uint64_t rmn = 0ULL, rmx = 0ULL;
                        std::memcpy(&rmn, &zm.min_i64, 8u);
                        std::memcpy(&rmx, &zm.max_i64, 8u);
                        if (rmn > rmx) {
                            out_values.clear();
                            return false;
                        }
                        if (!have_nonnull) {
                            mn_u = rmn;
                            mx_u = rmx;
                            have_nonnull = true;
                        } else {
                            if (rmn < mn_u) mn_u = rmn;
                            if (rmx > mx_u) mx_u = rmx;
                        }
                    } else {
                        if (zm.is_floating || zm.is_unsigned || zm.min_i64 > zm.max_i64) {
                            out_values.clear();
                            return false;
                        }
                        if (!have_nonnull) {
                            mn_i = zm.min_i64;
                            mx_i = zm.max_i64;
                            have_nonnull = true;
                        } else {
                            if (zm.min_i64 < mn_i) mn_i = zm.min_i64;
                            if (zm.max_i64 > mx_i) mx_i = zm.max_i64;
                        }
                    }
                }

                Value min_val(plan.scan->output_types[col_src]);
                Value max_val(plan.scan->output_types[col_src]);
                if (have_nonnull) {
                    if (!make_tzdb_minmax_value(plan.scan->output_types[col_src], mn_i, mn_u, mn_f,
                                                is_float, is_unsigned, min_val) ||
                        !make_tzdb_minmax_value(plan.scan->output_types[col_src], mx_i, mx_u, mx_f,
                                                is_float, is_unsigned, max_val)) {
                        out_values.clear();
                        return false;
                    }
                }
                cache_it = tz_minmax_cache
                               .emplace(col_src,
                                        std::make_pair(std::move(min_val), std::move(max_val)))
                               .first;
            }
            const Value &stat_value = (agg.kind == TzdbCpuAggKind::MIN) ? cache_it->second.first
                                                                        : cache_it->second.second;
            try {
                out_values[output] = stat_value.IsNull()
                                         ? Value(plan.types[output])
                                         : stat_value.DefaultCastAs(plan.types[output]);
            } catch (...) {
                out_values.clear();
                return false;
            }
        }
        return true;
    }

    std::unordered_map<idx_t, std::pair<Value, Value>> col_minmax_cache;
    for (size_t output = 0; output < out_values.size(); ++output) {
        const TzdbCpuAggregateSpec &agg = plan.aggregates[plan.aggregate_output_indices[output]];
        if (agg.kind == TzdbCpuAggKind::COUNT_STAR) {
            out_values[output] = Value::BIGINT(NumericCast<int64_t>(row_count));
            continue;
        }
        const idx_t col_src = static_cast<idx_t>(agg.input_index);
        auto cache_it = col_minmax_cache.find(col_src);
        if (cache_it == col_minmax_cache.end()) {
            auto stats = table.GetStatistics(
                context, NumericCast<column_t>(plan.scan->column_ids[col_src].GetPrimaryIndex()));
            if (!stats || stats->GetStatsType() != StatisticsType::NUMERIC_STATS ||
                !stats->CanHaveNoNull() || !NumericStats::HasMinMax(*stats)) {
                out_values.clear();
                return false;
            }
            Value min_val;
            Value max_val;
            try {
                min_val = NumericStats::Min(*stats);
                max_val = NumericStats::Max(*stats);
            } catch (...) {
                out_values.clear();
                return false;
            }
            if (min_val.IsNull() || max_val.IsNull() || min_val > max_val) {
                out_values.clear();
                return false;
            }
            const LogicalTypeId col_tid = plan.scan->output_types[col_src].id();
            if (col_tid == LogicalTypeId::DATE) {
                const date_t mn = DateValue::Get(min_val);
                const date_t mx = DateValue::Get(max_val);
                if (!Date::IsFinite(mn) || !Date::IsFinite(mx) || mn > mx) {
                    out_values.clear();
                    return false;
                }
            } else if (col_tid == LogicalTypeId::TIMESTAMP ||
                       col_tid == LogicalTypeId::TIMESTAMP_TZ) {
                const timestamp_t mn = TimestampValue::Get(min_val);
                const timestamp_t mx = TimestampValue::Get(max_val);
                if (!Timestamp::IsFinite(mn) || !Timestamp::IsFinite(mx) || mn > mx) {
                    out_values.clear();
                    return false;
                }
            }
            cache_it = col_minmax_cache
                           .emplace(col_src, std::make_pair(std::move(min_val), std::move(max_val)))
                           .first;
        }
        const Value &stat_value = (agg.kind == TzdbCpuAggKind::MIN) ? cache_it->second.first
                                                                    : cache_it->second.second;
        try {
            out_values[output] = stat_value.DefaultCastAs(plan.types[output]);
        } catch (...) {
            out_values.clear();
            return false;
        }
    }
    return true;
}

// ============================================================================
// PhysicalTzdbCpuSource
// ============================================================================

PhysicalTzdbCpuSource::PhysicalTzdbCpuSource(vector<LogicalType> types_p,
                                             idx_t estimated_cardinality_p,
                                             shared_ptr<TzdbCpuPlan> cpu_plan_p,
                                             shared_ptr<TenzzaClientContextState> hook_state_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types_p),
                       estimated_cardinality_p),
      cpu_plan(std::move(cpu_plan_p)),
      hook_state(std::move(hook_state_p)) {}

PhysicalTzdbCpuSource::~PhysicalTzdbCpuSource() {}

string PhysicalTzdbCpuSource::GetName() const {
    return "TENZZA_TZDB_CPU_SOURCE";
}

InsertionOrderPreservingMap<string> PhysicalTzdbCpuSource::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    result["operator"] = GetName();
    if (cpu_plan) {
        result["family"] = PlanKindOperatorFamily(*cpu_plan);
        result["metadata_only"] = cpu_plan->storage_metadata_only ? "true" : "false";
    }
    return result;
}

unique_ptr<GlobalSourceState>
PhysicalTzdbCpuSource::GetGlobalSourceState(ClientContext & /*context*/) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    tenzza::ResetStorageStats();
    if (hook_state && cpu_plan) {
        hook_state->RecordTzdbCpuExecution(PlanKindOperatorFamily(*cpu_plan),
                                           cpu_plan->forced_variant);
    }
    return make_uniq<TzdbCpuSourceState>(hook_state);
}

SourceResultType PhysicalTzdbCpuSource::GetData(ExecutionContext &context, DataChunk &chunk,
                                                OperatorSourceInput &input) const {
    if (context.client.interrupted) throw InterruptException();
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    if (!cpu_plan) throw InternalException("PhysicalTzdbCpuSource missing TzdbCpuPlan");

    auto &state = input.global_state.Cast<TzdbCpuSourceState>();
    try {
        if (cpu_plan->kind == TzdbCpuPlanKind::EMPTY_RESULT) {
            chunk.SetCardinality(0);
            return SourceResultType::FINISHED;
        }
        if (cpu_plan->kind == TzdbCpuPlanKind::CONSTANT_ROW || cpu_plan->storage_metadata_only) {
            if (state.emitted) {
                chunk.SetCardinality(0);
                return SourceResultType::FINISHED;
            }
            state.emitted = true;
            vector<Value> row_vals;
            if (cpu_plan->storage_metadata_only) {
                if (!IsCleanStorageMetadataOnlyTzdbCpuPlan(context.client, *cpu_plan, row_vals) ||
                    row_vals.size() != chunk.ColumnCount()) {
                    throw InternalException("storage metadata evaluation failed at execution time");
                }
            } else {
                row_vals = cpu_plan->constant_values;
                if (row_vals.size() != chunk.ColumnCount()) {
                    throw InternalException("constant row output arity mismatch");
                }
            }
            chunk.SetCardinality(1);
            for (idx_t c = 0; c < chunk.ColumnCount(); ++c) {
                chunk.SetValue(c, 0, row_vals[c]);
            }
            return SourceResultType::FINISHED;
        }
        if (cpu_plan->cpu_small_tzdb_eligible) {
            SourceResultType cpu_res = SourceResultType::FINISHED;
            if (!TryExecuteSmallTzdbOnCpu(context, *cpu_plan, chunk, state, cpu_res)) {
                throw InternalException("compressed-domain CPU .tzdb execution failed");
            }
            return cpu_res;
        }
        throw InternalException("PhysicalTzdbCpuSource invoked with ineligible TzdbCpuPlan");
    } catch (const std::exception &ex) {
        if (hook_state) hook_state->RecordNativeError(ex.what());
        throw;
    }
}

// ============================================================================
// LogicalTzdbCpuSource
// ============================================================================

LogicalTzdbCpuSource::LogicalTzdbCpuSource(vector<ColumnBinding> output_bindings_p,
                                           vector<LogicalType> output_types_p,
                                           idx_t estimated_rows_p,
                                           shared_ptr<TzdbCpuPlan> cpu_plan_p,
                                           shared_ptr<TenzzaClientContextState> hook_state_p)
    : output_bindings(std::move(output_bindings_p)),
      output_types(std::move(output_types_p)),
      estimated_rows(estimated_rows_p),
      cpu_plan(std::move(cpu_plan_p)),
      hook_state(std::move(hook_state_p)) {
    types = output_types;
    has_estimated_cardinality = true;
    estimated_cardinality = estimated_rows;
}

PhysicalOperator &LogicalTzdbCpuSource::CreatePlan(ClientContext & /*context*/,
                                                   PhysicalPlanGenerator &planner) {
    return planner.Make<PhysicalTzdbCpuSource>(output_types, estimated_rows, cpu_plan, hook_state);
}

vector<ColumnBinding> LogicalTzdbCpuSource::GetColumnBindings() {
    return output_bindings;
}

void LogicalTzdbCpuSource::ResolveColumnBindings(ColumnBindingResolver & /*res*/,
                                                 vector<ColumnBinding> &bindings) {
    bindings = output_bindings;
}

vector<idx_t> LogicalTzdbCpuSource::GetTableIndex() const {
    vector<idx_t> result;
    for (size_t i = 0; i < output_bindings.size(); ++i) {
        if (std::find(result.begin(), result.end(), output_bindings[i].table_index) ==
            result.end()) {
            result.push_back(output_bindings[i].table_index);
        }
    }
    return result;
}

idx_t LogicalTzdbCpuSource::EstimateCardinality(ClientContext & /*context*/) {
    return estimated_rows;
}

string LogicalTzdbCpuSource::GetName() const {
    return "TENZZA_TZDB_CPU_SOURCE";
}

string LogicalTzdbCpuSource::GetExtensionName() const {
    return "tenzza";
}

InsertionOrderPreservingMap<string> LogicalTzdbCpuSource::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    if (cpu_plan) {
        result["family"] = PlanKindOperatorFamily(*cpu_plan);
        result["metadata_only"] = cpu_plan->storage_metadata_only ? "true" : "false";
    }
    SetParamsEstimatedCardinality(result);
    return result;
}

void LogicalTzdbCpuSource::ResolveTypes() {
    types = output_types;
}

bool PhysicalPlanContainsTzdbCpuSource(const PhysicalOperator &op) {
    if (dynamic_cast<const PhysicalTzdbCpuSource *>(&op) != nullptr) return true;
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            return PhysicalPlanContainsTzdbCpuSource(prepare.prepared->physical_plan->Root());
        }
        return false;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PhysicalPlanContainsTzdbCpuSource(op.Cast<PhysicalExecute>().plan);
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        if (PhysicalPlanContainsTzdbCpuSource(kids[i].get())) return true;
    }
    return false;
}

} // namespace tenzza
} // namespace duckdb
