// SPDX-License-Identifier: Apache-2.0
// Unified LogicalGpuFragment, PhysicalGpuFragmentSource (childless, native_physical_children == 0),
// and PhysicalGpuFragmentOperator (non-leaf sink/source ingesting DuckDB DataChunks).
// Strict -std=c++11.
#include "executor/physical_gpu_fragment.hpp"

#include "abi/ops_dispatch.hpp"
#include "common/config_flags.hpp"
#include "tenzza_execution_mode.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/fragment_subtree_multi_agg.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "executor/fragment_executor.hpp"
#include "storage/duckdb_storage_stats.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/executor.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_data.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/main/query_profiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool IsTruthyEnvValue(const char *raw) {
    if (!raw || raw[0] == '\0') {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const string lowered = StringUtil::Lower(string(raw));
    return lowered == "true" || lowered == "yes" || lowered == "on";
}

const char *OwnershipModeLabel(const shared_ptr<FragmentPlan> &plan, idx_t phys_children) {
    if (!plan) {
        return phys_children == 0 ? "leaf_source" : "streaming_operator";
    }
    switch (plan->ownership_mode) {
    case FragmentOwnershipMode::WHOLE_QUERY_ROOT:
        return "whole_query_root";
    case FragmentOwnershipMode::LEAF_SOURCE:
        return "leaf_source";
    case FragmentOwnershipMode::STREAMING_OPERATOR:
        return "streaming_operator";
    default:
        return "unknown";
    }
}

const char *BackendLabel(const shared_ptr<FragmentPlan> &plan) {
    if (!plan) {
        return "fast_gpu_native";
    }
    switch (plan->backend) {
    case FragmentExecutionBackend::FAST_GPU_NATIVE:
        return "fast_gpu_native";
    default:
        return "unknown";
    }
}

StorageBackendKind PlanStorageBackend(const shared_ptr<FragmentPlan> &plan,
                                      const shared_ptr<const FragmentLeafSourceSpec> &leaf_spec) {
    if (leaf_spec) {
        return leaf_spec->storage_backend;
    }
    if (plan && plan->root) {
        return plan->root->storage_backend;
    }
    return StorageBackendKind::DUCKDB;
}

uint64_t CombineHash(uint64_t seed, uint64_t h) {
    seed ^= h + 0x9E3779B97F4A7C15ULL + (seed << 6) + (seed >> 2);
    return seed;
}

uint64_t HashValueTuple(const std::vector<Value> &vals) {
    uint64_t seed = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint64_t vh = vals[i].IsNull() ? 0x517CC1B727220A95ULL
                                             : static_cast<uint64_t>(vals[i].Hash());
        seed = CombineHash(seed, vh);
    }
    return seed;
}

bool ValueTupleNotDistinct(const std::vector<Value> &a, const std::vector<Value> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!Value::NotDistinctFrom(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

bool ValueToInt128(const Value &v, __int128 &out) {
    if (v.IsNull()) {
        return false;
    }
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT:
        out = static_cast<__int128>(v.GetValue<int8_t>());
        return true;
    case LogicalTypeId::SMALLINT:
        out = static_cast<__int128>(v.GetValue<int16_t>());
        return true;
    case LogicalTypeId::INTEGER:
        out = static_cast<__int128>(v.GetValue<int32_t>());
        return true;
    case LogicalTypeId::BIGINT:
        out = static_cast<__int128>(v.GetValue<int64_t>());
        return true;
    case LogicalTypeId::UTINYINT:
        out = static_cast<__int128>(v.GetValue<uint8_t>());
        return true;
    case LogicalTypeId::USMALLINT:
        out = static_cast<__int128>(v.GetValue<uint16_t>());
        return true;
    case LogicalTypeId::UINTEGER:
        out = static_cast<__int128>(v.GetValue<uint32_t>());
        return true;
    case LogicalTypeId::UBIGINT:
        out = static_cast<__int128>(v.GetValue<uint64_t>());
        return true;
    case LogicalTypeId::HUGEINT: {
        const hugeint_t hv = v.GetValue<hugeint_t>();
        const unsigned __int128 u =
            (static_cast<unsigned __int128>(static_cast<uint64_t>(hv.upper)) << 64) |
            static_cast<unsigned __int128>(hv.lower);
        out = static_cast<__int128>(u);
        return true;
    }
    case LogicalTypeId::DECIMAL: {
        const PhysicalType phys = v.type().InternalType();
        if (phys == PhysicalType::INT16) {
            out = static_cast<__int128>(v.GetValueUnsafe<int16_t>());
            return true;
        }
        if (phys == PhysicalType::INT32) {
            out = static_cast<__int128>(v.GetValueUnsafe<int32_t>());
            return true;
        }
        if (phys == PhysicalType::INT64) {
            out = static_cast<__int128>(v.GetValueUnsafe<int64_t>());
            return true;
        }
        if (phys == PhysicalType::INT128) {
            const hugeint_t hv = v.GetValueUnsafe<hugeint_t>();
            const unsigned __int128 u =
                (static_cast<unsigned __int128>(static_cast<uint64_t>(hv.upper)) << 64) |
                static_cast<unsigned __int128>(hv.lower);
            out = static_cast<__int128>(u);
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

hugeint_t Int128ToHugeint(__int128 v) {
    const unsigned __int128 u = static_cast<unsigned __int128>(v);
    hugeint_t h;
    h.lower = static_cast<uint64_t>(u);
    h.upper = static_cast<int64_t>(u >> 64);
    return h;
}

Value Int128ToTypedValue(__int128 sum, const LogicalType &target_type) {
    switch (target_type.id()) {
    case LogicalTypeId::HUGEINT:
        return Value::HUGEINT(Int128ToHugeint(sum));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(static_cast<int64_t>(sum));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(static_cast<int32_t>(sum));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(static_cast<int16_t>(sum));
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(static_cast<int8_t>(sum));
    case LogicalTypeId::DOUBLE:
        return Value::DOUBLE(static_cast<double>(sum));
    case LogicalTypeId::FLOAT:
        return Value::FLOAT(static_cast<float>(sum));
    case LogicalTypeId::DECIMAL: {
        const uint8_t width = DecimalType::GetWidth(target_type);
        const uint8_t scale = DecimalType::GetScale(target_type);
        return Value::DECIMAL(Int128ToHugeint(sum), width, scale);
    }
    default:
        return Value::HUGEINT(Int128ToHugeint(sum)).DefaultCastAs(target_type);
    }
}

struct StreamingAggAccumulator {
    StreamingAggKind kind;
    LogicalType output_type;
    int64_t count;
    __int128 sum_i128;
    double sum_f64;
    bool use_f64;
    bool has_minmax;
    Value minmax_val;
    std::unordered_map<uint64_t, std::vector<Value>> distinct_buckets;

    StreamingAggAccumulator(StreamingAggKind k, const LogicalType &out_t)
        : kind(k),
          output_type(out_t),
          count(0),
          sum_i128(0),
          sum_f64(0.0),
          use_f64(out_t.id() == LogicalTypeId::DOUBLE || out_t.id() == LogicalTypeId::FLOAT),
          has_minmax(false) {}

    void Update(const Value &val) {
        if (kind == StreamingAggKind::COUNT_STAR) {
            ++count;
            return;
        }
        if (val.IsNull()) {
            return;
        }
        switch (kind) {
        case StreamingAggKind::COUNT_COL:
            ++count;
            break;
        case StreamingAggKind::COUNT_DISTINCT: {
            const uint64_t h = static_cast<uint64_t>(val.Hash());
            std::vector<Value> &bucket = distinct_buckets[h];
            for (size_t i = 0; i < bucket.size(); ++i) {
                if (Value::NotDistinctFrom(bucket[i], val)) {
                    return;
                }
            }
            bucket.push_back(val.Copy());
            ++count;
            break;
        }
        case StreamingAggKind::SUM: {
            ++count;
            if (!use_f64) {
                __int128 i128 = 0;
                if (ValueToInt128(val, i128)) {
                    sum_i128 += i128;
                } else {
                    use_f64 = true;
                    sum_f64 = static_cast<double>(sum_i128) + val.GetValue<double>();
                }
            } else {
                sum_f64 += val.GetValue<double>();
            }
            break;
        }
        case StreamingAggKind::AVG: {
            ++count;
            __int128 i128 = 0;
            if (ValueToInt128(val, i128)) {
                sum_f64 += static_cast<double>(i128);
            } else {
                sum_f64 += val.GetValue<double>();
            }
            break;
        }
        case StreamingAggKind::MIN:
            ++count;
            if (!has_minmax || val < minmax_val) {
                minmax_val = val.Copy();
                has_minmax = true;
            }
            break;
        case StreamingAggKind::MAX:
            ++count;
            if (!has_minmax || minmax_val < val) {
                minmax_val = val.Copy();
                has_minmax = true;
            }
            break;
        default:
            break;
        }
    }

    Value Finalize() const {
        switch (kind) {
        case StreamingAggKind::COUNT_STAR:
        case StreamingAggKind::COUNT_COL:
        case StreamingAggKind::COUNT_DISTINCT:
            return Value::BIGINT(count);
        case StreamingAggKind::SUM:
            if (count == 0) {
                return Value(output_type);
            }
            if (use_f64) {
                if (output_type.id() == LogicalTypeId::FLOAT) {
                    return Value::FLOAT(static_cast<float>(sum_f64));
                }
                return Value::DOUBLE(sum_f64);
            }
            return Int128ToTypedValue(sum_i128, output_type);
        case StreamingAggKind::AVG:
            if (count == 0) {
                return Value(output_type);
            }
            return Value::DOUBLE(sum_f64 / static_cast<double>(count));
        case StreamingAggKind::MIN:
        case StreamingAggKind::MAX:
            if (!has_minmax) {
                return Value(output_type);
            }
            if (minmax_val.type() == output_type) {
                return minmax_val.Copy();
            }
            return minmax_val.DefaultCastAs(output_type);
        default:
            return Value(output_type);
        }
    }
};

void ExecuteFilterStage(ClientContext &context, const ColumnDataCollection &input,
                        const FragmentStreamingStage &stage, ColumnDataCollection &output) {
    vector<unique_ptr<ExpressionExecutor>> pred_execs;
    pred_execs.reserve(stage.predicates.size());
    for (size_t p = 0; p < stage.predicates.size(); ++p) {
        pred_execs.push_back(make_uniq<ExpressionExecutor>(context, *stage.predicates[p]));
    }

    ColumnDataScanState scan_state;
    input.InitializeScan(scan_state);
    DataChunk in_chunk;
    input.InitializeScanChunk(in_chunk);

    DataChunk out_chunk;
    out_chunk.Initialize(context, stage.output_types);

    SelectionVector sel_a(STANDARD_VECTOR_SIZE);
    SelectionVector sel_b(STANDARD_VECTOR_SIZE);

    while (input.Scan(scan_state, in_chunk)) {
        idx_t count = in_chunk.size();
        if (count == 0) {
            continue;
        }
        SelectionVector *cur_sel = nullptr;
        SelectionVector *next_sel = &sel_a;
        for (size_t p = 0; p < pred_execs.size() && count > 0; ++p) {
            count = pred_execs[p]->SelectExpression(
                in_chunk, *next_sel, optional_ptr<SelectionVector>(cur_sel), count);
            cur_sel = next_sel;
            next_sel = (next_sel == &sel_a) ? &sel_b : &sel_a;
        }
        if (count == 0) {
            continue;
        }
        out_chunk.Reset();
        if (!stage.projection_map.empty()) {
            for (idx_t c = 0; c < stage.projection_map.size(); ++c) {
                const idx_t src_col = stage.projection_map[c];
                if (cur_sel) {
                    out_chunk.data[c].Slice(in_chunk.data[src_col], *cur_sel, count);
                } else {
                    out_chunk.data[c].Reference(in_chunk.data[src_col]);
                }
            }
        } else {
            for (idx_t c = 0; c < in_chunk.ColumnCount(); ++c) {
                if (cur_sel) {
                    out_chunk.data[c].Slice(in_chunk.data[c], *cur_sel, count);
                } else {
                    out_chunk.data[c].Reference(in_chunk.data[c]);
                }
            }
        }
        out_chunk.SetCardinality(count);
        out_chunk.Flatten();
        output.Append(out_chunk);
    }
}

void ExecuteProjectionStage(ClientContext &context, const ColumnDataCollection &input,
                            const FragmentStreamingStage &stage, ColumnDataCollection &output) {
    ExpressionExecutor exec(context, stage.projections);

    ColumnDataScanState scan_state;
    input.InitializeScan(scan_state);
    DataChunk in_chunk;
    input.InitializeScanChunk(in_chunk);

    DataChunk out_chunk;
    out_chunk.Initialize(context, stage.output_types);

    while (input.Scan(scan_state, in_chunk)) {
        if (in_chunk.size() == 0) {
            continue;
        }
        out_chunk.Reset();
        exec.Execute(in_chunk, out_chunk);
        out_chunk.Flatten();
        output.Append(out_chunk);
    }
}

void ExecuteLimitStage(ClientContext &context, const ColumnDataCollection &input,
                       const FragmentStreamingStage &stage, ColumnDataCollection &output) {
    const idx_t skip = stage.offset > 0 ? static_cast<idx_t>(stage.offset) : 0;
    const bool has_limit = stage.limit >= 0;
    const idx_t max_emit = has_limit ? static_cast<idx_t>(stage.limit) : 0;

    if (has_limit && max_emit == 0) {
        return;
    }

    ColumnDataScanState scan_state;
    input.InitializeScan(scan_state);
    DataChunk in_chunk;
    input.InitializeScanChunk(in_chunk);

    DataChunk out_chunk;
    out_chunk.Initialize(context, stage.output_types);

    idx_t seen = 0;
    idx_t emitted = 0;
    while (input.Scan(scan_state, in_chunk)) {
        const idx_t n = in_chunk.size();
        if (n == 0) {
            continue;
        }
        if (seen + n <= skip) {
            seen += n;
            continue;
        }
        const idx_t start = (seen < skip) ? (skip - seen) : 0;
        idx_t take = n - start;
        if (has_limit && emitted + take > max_emit) {
            take = max_emit - emitted;
        }
        seen += n;
        if (take == 0) {
            break;
        }
        out_chunk.Reset();
        if (start == 0 && take == n) {
            for (idx_t c = 0; c < in_chunk.ColumnCount(); ++c) {
                out_chunk.data[c].Reference(in_chunk.data[c]);
            }
            out_chunk.SetCardinality(take);
        } else {
            SelectionVector sel(take);
            for (idx_t i = 0; i < take; ++i) {
                sel.set_index(i, start + i);
            }
            for (idx_t c = 0; c < in_chunk.ColumnCount(); ++c) {
                out_chunk.data[c].Slice(in_chunk.data[c], sel, take);
            }
            out_chunk.SetCardinality(take);
        }
        out_chunk.Flatten();
        output.Append(out_chunk);
        emitted += take;
        if (has_limit && emitted >= max_emit) {
            break;
        }
    }
}

void ExecuteDistinctStage(ClientContext &context, const ColumnDataCollection &input,
                          const FragmentStreamingStage &stage, ColumnDataCollection &output) {
    const bool has_targets = !stage.distinct_targets.empty();
    unique_ptr<ExpressionExecutor> target_exec;
    vector<LogicalType> target_types;
    if (has_targets) {
        target_exec = make_uniq<ExpressionExecutor>(context, stage.distinct_targets);
        for (size_t i = 0; i < stage.distinct_targets.size(); ++i) {
            target_types.push_back(stage.distinct_targets[i]->return_type);
        }
    }

    ColumnDataScanState scan_state;
    input.InitializeScan(scan_state);
    DataChunk in_chunk;
    input.InitializeScanChunk(in_chunk);

    DataChunk key_chunk;
    if (has_targets) {
        key_chunk.Initialize(context, target_types);
    }

    std::vector<std::vector<Value>> seen_keys;
    std::unordered_map<uint64_t, std::vector<size_t>> hash_buckets;

    DataChunk out_chunk;
    out_chunk.Initialize(context, stage.output_types);
    SelectionVector keep_sel(STANDARD_VECTOR_SIZE);

    while (input.Scan(scan_state, in_chunk)) {
        const idx_t n = in_chunk.size();
        if (n == 0) {
            continue;
        }
        DataChunk *keys_src = &in_chunk;
        if (has_targets) {
            key_chunk.Reset();
            target_exec->Execute(in_chunk, key_chunk);
            keys_src = &key_chunk;
        }

        idx_t keep_count = 0;
        const idx_t key_cols = keys_src->ColumnCount();
        for (idx_t r = 0; r < n; ++r) {
            std::vector<Value> tuple;
            tuple.reserve(key_cols);
            for (idx_t c = 0; c < key_cols; ++c) {
                tuple.push_back(keys_src->GetValue(c, r));
            }
            const uint64_t h = HashValueTuple(tuple);
            std::vector<size_t> &bucket = hash_buckets[h];
            bool duplicate = false;
            for (size_t b = 0; b < bucket.size(); ++b) {
                if (ValueTupleNotDistinct(seen_keys[bucket[b]], tuple)) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                const size_t idx = seen_keys.size();
                seen_keys.push_back(std::move(tuple));
                bucket.push_back(idx);
                keep_sel.set_index(keep_count++, r);
            }
        }
        if (keep_count > 0) {
            out_chunk.Reset();
            for (idx_t c = 0; c < in_chunk.ColumnCount(); ++c) {
                out_chunk.data[c].Slice(in_chunk.data[c], keep_sel, keep_count);
            }
            out_chunk.SetCardinality(keep_count);
            out_chunk.Flatten();
            output.Append(out_chunk);
        }
    }
}

void ExecuteOrderOrTopNStage(ClientContext &context, const ColumnDataCollection &input,
                             const FragmentStreamingStage &stage, ColumnDataCollection &output) {
    const size_t num_orders = stage.orders.size();
    vector<LogicalType> key_types;
    key_types.reserve(num_orders);
    ExpressionExecutor key_exec(context);
    for (size_t i = 0; i < num_orders; ++i) {
        key_exec.AddExpression(*stage.orders[i].expression);
        key_types.push_back(stage.orders[i].expression->return_type);
    }

    ColumnDataScanState scan_state;
    input.InitializeScan(scan_state);
    DataChunk in_chunk;
    input.InitializeScanChunk(in_chunk);

    DataChunk key_chunk;
    if (num_orders > 0) {
        key_chunk.Initialize(context, key_types);
    }

    std::vector<std::vector<Value>> payload_rows;
    std::vector<std::vector<Value>> sort_keys;
    const idx_t in_cols = input.ColumnCount();
    const bool has_proj = !stage.order_projections.empty();
    const idx_t out_cols = has_proj ? stage.order_projections.size() : in_cols;

    while (input.Scan(scan_state, in_chunk)) {
        const idx_t n = in_chunk.size();
        if (n == 0) {
            continue;
        }
        if (num_orders > 0) {
            key_chunk.Reset();
            key_exec.Execute(in_chunk, key_chunk);
        }
        for (idx_t r = 0; r < n; ++r) {
            std::vector<Value> row;
            row.reserve(out_cols);
            for (idx_t c = 0; c < out_cols; ++c) {
                const idx_t src_c = has_proj ? stage.order_projections[c] : c;
                row.push_back(in_chunk.GetValue(src_c, r));
            }
            payload_rows.push_back(std::move(row));

            std::vector<Value> krow;
            krow.reserve(num_orders);
            for (size_t k = 0; k < num_orders; ++k) {
                krow.push_back(key_chunk.GetValue(static_cast<idx_t>(k), r));
            }
            sort_keys.push_back(std::move(krow));
        }
    }

    const size_t total = payload_rows.size();
    if (total == 0) {
        return;
    }

    std::vector<size_t> row_order(total);
    for (size_t i = 0; i < total; ++i) {
        row_order[i] = i;
    }

    struct OrderRowComparator {
        const std::vector<std::vector<Value>> &keys;
        const vector<BoundOrderByNode> &orders;

        OrderRowComparator(const std::vector<std::vector<Value>> &k,
                           const vector<BoundOrderByNode> &o)
            : keys(k), orders(o) {}

        bool operator()(size_t lhs, size_t rhs) const {
            for (size_t k = 0; k < orders.size(); ++k) {
                const Value &a = keys[lhs][k];
                const Value &b = keys[rhs][k];
                const bool a_null = a.IsNull();
                const bool b_null = b.IsNull();
                if (a_null || b_null) {
                    if (a_null && b_null) {
                        continue;
                    }
                    const bool nulls_first = orders[k].null_order == OrderByNullType::NULLS_FIRST;
                    return nulls_first ? a_null : b_null;
                }
                if (a == b) {
                    continue;
                }
                const bool desc = orders[k].type == OrderType::DESCENDING;
                return desc ? (b < a) : (a < b);
            }
            return false;
        }
    };

    if (num_orders > 0) {
        std::stable_sort(row_order.begin(), row_order.end(),
                         OrderRowComparator(sort_keys, stage.orders));
    }

    const size_t start = stage.offset > 0 ? static_cast<size_t>(stage.offset) : 0;
    if (start >= total) {
        return;
    }
    size_t end = total;
    if (stage.limit >= 0) {
        const size_t lim = static_cast<size_t>(stage.limit);
        if (lim < end - start) {
            end = start + lim;
        }
    }

    DataChunk out_chunk;
    out_chunk.Initialize(context, stage.output_types);
    for (size_t pos = start; pos < end;) {
        const idx_t batch = static_cast<idx_t>(
            std::min<size_t>(static_cast<size_t>(STANDARD_VECTOR_SIZE), end - pos));
        out_chunk.Reset();
        for (idx_t r = 0; r < batch; ++r) {
            const std::vector<Value> &row = payload_rows[row_order[pos + static_cast<size_t>(r)]];
            for (idx_t c = 0; c < out_cols; ++c) {
                out_chunk.SetValue(c, r, row[c]);
            }
        }
        out_chunk.SetCardinality(batch);
        output.Append(out_chunk);
        pos += static_cast<size_t>(batch);
    }
}

void ExecuteAggregateStage(ClientContext &context, const ColumnDataCollection &input,
                           const FragmentStreamingStage &stage, ColumnDataCollection &output) {
    const size_t num_groups = stage.group_exprs.size();
    const size_t num_aggs = stage.aggregates.size();

    unique_ptr<ExpressionExecutor> group_exec;
    vector<LogicalType> group_types;
    if (num_groups > 0) {
        group_exec = make_uniq<ExpressionExecutor>(context, stage.group_exprs);
        for (size_t g = 0; g < num_groups; ++g) {
            group_types.push_back(stage.group_exprs[g]->return_type);
        }
    }

    vector<unique_ptr<ExpressionExecutor>> agg_execs;
    vector<LogicalType> agg_in_types;
    agg_execs.reserve(num_aggs);
    agg_in_types.reserve(num_aggs);
    for (size_t a = 0; a < num_aggs; ++a) {
        if (stage.aggregates[a].input_expr) {
            agg_execs.push_back(
                make_uniq<ExpressionExecutor>(context, *stage.aggregates[a].input_expr));
            agg_in_types.push_back(stage.aggregates[a].input_expr->return_type);
        } else {
            agg_execs.push_back(unique_ptr<ExpressionExecutor>());
            agg_in_types.push_back(LogicalType::SQLNULL);
        }
    }

    struct GroupEntry {
        std::vector<Value> keys;
        std::vector<StreamingAggAccumulator> accs;
    };
    std::vector<GroupEntry> groups;
    std::unordered_map<uint64_t, std::vector<size_t>> hash_buckets;

    auto make_group_entry = [&](const std::vector<Value> &keys) -> size_t {
        const size_t idx = groups.size();
        groups.emplace_back();
        GroupEntry &entry = groups.back();
        entry.keys = keys;
        entry.accs.reserve(num_aggs);
        for (size_t a = 0; a < num_aggs; ++a) {
            entry.accs.emplace_back(stage.aggregates[a].kind, stage.aggregates[a].output_type);
        }
        return idx;
    };

    if (num_groups == 0) {
        std::vector<Value> empty_key;
        make_group_entry(empty_key);
    }

    ColumnDataScanState scan_state;
    input.InitializeScan(scan_state);
    DataChunk in_chunk;
    input.InitializeScanChunk(in_chunk);

    DataChunk group_chunk;
    if (num_groups > 0) {
        group_chunk.Initialize(context, group_types);
    }

    vector<unique_ptr<Vector>> agg_vecs;
    agg_vecs.reserve(num_aggs);
    for (size_t a = 0; a < num_aggs; ++a) {
        if (agg_execs[a]) {
            agg_vecs.push_back(make_uniq<Vector>(agg_in_types[a]));
        } else {
            agg_vecs.push_back(unique_ptr<Vector>());
        }
    }

    while (input.Scan(scan_state, in_chunk)) {
        const idx_t n = in_chunk.size();
        if (n == 0) {
            continue;
        }
        if (num_groups > 0) {
            group_chunk.Reset();
            group_exec->Execute(in_chunk, group_chunk);
        }
        for (size_t a = 0; a < num_aggs; ++a) {
            if (agg_execs[a]) {
                agg_vecs[a] = make_uniq<Vector>(agg_in_types[a]);
                agg_execs[a]->ExecuteExpression(in_chunk, *agg_vecs[a]);
            }
        }

        for (idx_t r = 0; r < n; ++r) {
            size_t group_idx = 0;
            if (num_groups > 0) {
                std::vector<Value> krow;
                krow.reserve(num_groups);
                for (size_t g = 0; g < num_groups; ++g) {
                    krow.push_back(group_chunk.GetValue(static_cast<idx_t>(g), r));
                }
                const uint64_t h = HashValueTuple(krow);
                std::vector<size_t> &bucket = hash_buckets[h];
                bool found = false;
                for (size_t b = 0; b < bucket.size(); ++b) {
                    if (ValueTupleNotDistinct(groups[bucket[b]].keys, krow)) {
                        group_idx = bucket[b];
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    group_idx = make_group_entry(krow);
                    bucket.push_back(group_idx);
                }
            }
            GroupEntry &entry = groups[group_idx];
            for (size_t a = 0; a < num_aggs; ++a) {
                if (stage.aggregates[a].kind == StreamingAggKind::COUNT_STAR) {
                    entry.accs[a].Update(Value());
                } else {
                    entry.accs[a].Update(agg_vecs[a]->GetValue(r));
                }
            }
        }
    }

    DataChunk out_chunk;
    out_chunk.Initialize(context, stage.output_types);
    const size_t total = groups.size();
    for (size_t pos = 0; pos < total;) {
        const idx_t batch = static_cast<idx_t>(
            std::min<size_t>(static_cast<size_t>(STANDARD_VECTOR_SIZE), total - pos));
        out_chunk.Reset();
        for (idx_t r = 0; r < batch; ++r) {
            const GroupEntry &entry = groups[pos + static_cast<size_t>(r)];
            for (size_t g = 0; g < num_groups; ++g) {
                out_chunk.SetValue(static_cast<idx_t>(g), r, entry.keys[g]);
            }
            for (size_t a = 0; a < num_aggs; ++a) {
                out_chunk.SetValue(static_cast<idx_t>(num_groups + a), r, entry.accs[a].Finalize());
            }
        }
        out_chunk.SetCardinality(batch);
        output.Append(out_chunk);
        pos += static_cast<size_t>(batch);
    }
}

void ExecuteStreamingStage(ClientContext &context, const ColumnDataCollection &input,
                           const FragmentStreamingStage &stage, ColumnDataCollection &output) {
    switch (stage.kind) {
    case StreamingStageKind::PASSTHROUGH: {
        ColumnDataScanState scan_state;
        input.InitializeScan(scan_state);
        DataChunk chunk;
        input.InitializeScanChunk(chunk);
        while (input.Scan(scan_state, chunk)) {
            if (chunk.size() > 0) {
                output.Append(chunk);
            }
        }
        break;
    }
    case StreamingStageKind::FILTER:
        ExecuteFilterStage(context, input, stage, output);
        break;
    case StreamingStageKind::PROJECTION:
        ExecuteProjectionStage(context, input, stage, output);
        break;
    case StreamingStageKind::AGGREGATE:
        ExecuteAggregateStage(context, input, stage, output);
        break;
    case StreamingStageKind::ORDER:
    case StreamingStageKind::TOP_N:
        ExecuteOrderOrTopNStage(context, input, stage, output);
        break;
    case StreamingStageKind::LIMIT:
        ExecuteLimitStage(context, input, stage, output);
        break;
    case StreamingStageKind::DISTINCT:
        ExecuteDistinctStage(context, input, stage, output);
        break;
    default:
        throw InternalException("Unsupported FragmentStreamingStage kind");
    }
}

void ExecuteStreamingStages(ClientContext &context, const ColumnDataCollection &input,
                            const vector<FragmentStreamingStage> &stages,
                            ColumnDataCollection &final_output) {
    if (stages.empty()) {
        ColumnDataScanState scan_state;
        input.InitializeScan(scan_state);
        DataChunk chunk;
        input.InitializeScanChunk(chunk);
        while (input.Scan(scan_state, chunk)) {
            if (chunk.size() > 0) {
                final_output.Append(chunk);
            }
        }
        return;
    }

    const ColumnDataCollection *current = &input;
    unique_ptr<ColumnDataCollection> intermediate;
    for (size_t i = 0; i < stages.size(); ++i) {
        const bool is_last = (i + 1 == stages.size());
        if (is_last) {
            ExecuteStreamingStage(context, *current, stages[i], final_output);
        } else {
            unique_ptr<ColumnDataCollection> next_buf =
                make_uniq<ColumnDataCollection>(context, stages[i].output_types);
            ExecuteStreamingStage(context, *current, stages[i], *next_buf);
            intermediate = std::move(next_buf);
            current = intermediate.get();
        }
    }
}

void ScanLeafSourceIntoCollection(ExecutionContext &exec_ctx,
                                  const FragmentLeafSourceSpec &leaf_spec,
                                  ColumnDataCollection &out_collection) {
    if (!leaf_spec.table_function.function) {
        throw InternalException("PhysicalGpuFragmentSource missing table scan function");
    }

    unique_ptr<GlobalTableFunctionState> global_state;
    unique_ptr<LocalTableFunctionState> local_state;

    TableFunctionInitInput init_input(leaf_spec.bind_data.get(), leaf_spec.column_ids,
                                      leaf_spec.projection_ids, leaf_spec.table_filters.get());
    if (leaf_spec.table_function.init_global) {
        global_state = leaf_spec.table_function.init_global(exec_ctx.client, init_input);
    }
    if (leaf_spec.table_function.init_local) {
        local_state =
            leaf_spec.table_function.init_local(exec_ctx, init_input, global_state.get());
    }

    DataChunk scan_chunk;
    scan_chunk.Initialize(exec_ctx.client, leaf_spec.scan_types);

    for (;;) {
        scan_chunk.Reset();
        TableFunctionInput tf_input(leaf_spec.bind_data.get(), local_state.get(),
                                    global_state.get());
        leaf_spec.table_function.function(exec_ctx.client, tf_input, scan_chunk);
        if (scan_chunk.size() == 0) {
            break;
        }
        scan_chunk.Flatten();
        out_collection.Append(scan_chunk);
    }
}

void ResolveStageExpressions(ColumnBindingResolver &res, FragmentStreamingStage &stage) {
    for (size_t i = 0; i < stage.predicates.size(); ++i) {
        res.VisitExpression(&stage.predicates[i]);
    }
    for (size_t i = 0; i < stage.projections.size(); ++i) {
        res.VisitExpression(&stage.projections[i]);
    }
    for (size_t i = 0; i < stage.group_exprs.size(); ++i) {
        res.VisitExpression(&stage.group_exprs[i]);
    }
    for (size_t i = 0; i < stage.aggregates.size(); ++i) {
        if (stage.aggregates[i].input_expr) {
            res.VisitExpression(&stage.aggregates[i].input_expr);
        }
    }
    for (size_t i = 0; i < stage.orders.size(); ++i) {
        res.VisitExpression(&stage.orders[i].expression);
    }
    for (size_t i = 0; i < stage.distinct_targets.size(); ++i) {
        res.VisitExpression(&stage.distinct_targets[i]);
    }
}

struct GpuFragmentLeafGlobalSourceState : public GlobalSourceState {
    GpuFragmentLeafGlobalSourceState(ClientContext &context, const vector<LogicalType> &types)
        : init_done(false), used_cpu_fallback(false), output(context, types) {}

    idx_t MaxThreads() override {
        return 1;
    }

    std::mutex init_mu;
    std::atomic<bool> init_done;
    std::exception_ptr init_error;
    bool used_cpu_fallback;
    ColumnDataCollection output;
    ColumnDataScanState scan_state;
};

struct GpuFragmentOperatorGlobalSinkState : public GlobalSinkState {
    GpuFragmentOperatorGlobalSinkState(ClientContext &context,
                                       const vector<LogicalType> &input_types,
                                       const vector<LogicalType> &output_types)
        : input_collection(context, input_types),
          output_collection(context, output_types),
          ingested_rows(0),
          finalized(false),
          used_cpu_fallback(false) {}

    std::mutex mu;
    ColumnDataCollection input_collection;
    ColumnDataCollection output_collection;
    idx_t ingested_rows;
    bool finalized;
    bool used_cpu_fallback;
};

struct GpuFragmentOperatorLocalSinkState : public LocalSinkState {
    GpuFragmentOperatorLocalSinkState(ClientContext &context,
                                      const vector<LogicalType> &input_types)
        : local_input(context, input_types) {}

    ColumnDataCollection local_input;
};

struct GpuFragmentOperatorGlobalSourceState : public GlobalSourceState {
    GpuFragmentOperatorGlobalSourceState() : scan_initialized(false) {}

    idx_t MaxThreads() override {
        return 1;
    }

    bool scan_initialized;
    ColumnDataScanState scan_state;
};

} // namespace

bool IsFragmentForceCpuFallbackEnabled() {
    if (IsTruthyEnvValue(std::getenv("FORCE_CPU_FALLBACK"))) {
        return true;
    }
    return IsTruthyEnvValue(std::getenv("TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK"));
}

// ============================================================================
// LogicalGpuFragment
// ============================================================================

LogicalGpuFragment::LogicalGpuFragment(vector<ColumnBinding> output_bindings_p,
                                       vector<LogicalType> output_types_p,
                                       idx_t estimated_rows_p,
                                       shared_ptr<FragmentPlan> fragment_plan_p,
                                       shared_ptr<FragmentLeafSourceSpec> leaf_spec_p,
                                       shared_ptr<TenzzaClientContextState> hook_state_p)
    : output_bindings(std::move(output_bindings_p)),
      output_types(std::move(output_types_p)),
      estimated_rows(estimated_rows_p),
      fragment_plan(std::move(fragment_plan_p)),
      leaf_spec(std::move(leaf_spec_p)),
      hook_state(std::move(hook_state_p)) {
    types = output_types;
    has_estimated_cardinality = true;
    estimated_cardinality = estimated_rows;
}

LogicalGpuFragment::LogicalGpuFragment(vector<ColumnBinding> output_bindings_p,
                                       vector<LogicalType> output_types_p,
                                       idx_t estimated_rows_p,
                                       shared_ptr<FragmentPlan> fragment_plan_p,
                                       shared_ptr<FragmentStreamingOpSpec> streaming_spec_p,
                                       unique_ptr<LogicalOperator> child_p,
                                       shared_ptr<TenzzaClientContextState> hook_state_p)
    : output_bindings(std::move(output_bindings_p)),
      output_types(std::move(output_types_p)),
      estimated_rows(estimated_rows_p),
      fragment_plan(std::move(fragment_plan_p)),
      streaming_spec(std::move(streaming_spec_p)),
      hook_state(std::move(hook_state_p)) {
    types = output_types;
    has_estimated_cardinality = true;
    estimated_cardinality = estimated_rows;
    if (child_p) {
        children.push_back(std::move(child_p));
    }
}

PhysicalOperator &LogicalGpuFragment::CreatePlan(ClientContext &context,
                                                 PhysicalPlanGenerator &planner) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    if (factory == nullptr) {
        throw InternalException("Tenzza PhysicalFragmentFactory not registered");
    }
    return factory->CreatePhysicalFragment(context, planner, *this);
}

vector<ColumnBinding> LogicalGpuFragment::GetColumnBindings() {
    return output_bindings;
}

void LogicalGpuFragment::ResolveColumnBindings(ColumnBindingResolver &res,
                                               vector<ColumnBinding> &bindings) {
    if (!children.empty()) {
        for (size_t i = 0; i < children.size(); ++i) {
            res.VisitOperator(*children[i]);
        }
        if (streaming_spec && !streaming_spec->stages.empty()) {
            ResolveStageExpressions(res, streaming_spec->stages[0]);
        }
    }
    bindings = output_bindings;
}

vector<idx_t> LogicalGpuFragment::GetTableIndex() const {
    vector<idx_t> result;
    for (size_t i = 0; i < output_bindings.size(); ++i) {
        if (std::find(result.begin(), result.end(), output_bindings[i].table_index) ==
            result.end()) {
            result.push_back(output_bindings[i].table_index);
        }
    }
    return result;
}

idx_t LogicalGpuFragment::EstimateCardinality(ClientContext & /*context*/) {
    return estimated_rows;
}

string LogicalGpuFragment::GetName() const {
    if (!children.empty()) {
        return "TENZZA_GPU_FRAGMENT_OPERATOR";
    }
    if (fragment_plan && fragment_plan->IsWholeQuery()) {
        return "TENZZA_GPU_FRAGMENT_ROOT";
    }
    return "TENZZA_GPU_FRAGMENT_SOURCE";
}

string LogicalGpuFragment::GetExtensionName() const {
    return "tenzza";
}

InsertionOrderPreservingMap<string> LogicalGpuFragment::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    result["mode"] = OwnershipModeLabel(fragment_plan, children.size());
    result["backend"] = BackendLabel(fragment_plan);
    result["children"] = std::to_string(children.size());
    if (fragment_plan) {
        result["nodes"] = std::to_string(fragment_plan->NodeCount());
        if (!fragment_plan->selected_variant.empty()) {
            result["variant"] = fragment_plan->selected_variant;
        }
    }
    if (!planning_telemetry.fired_rules.empty()) {
        std::string joined;
        for (size_t i = 0; i < planning_telemetry.fired_rules.size(); ++i) {
            if (i > 0) {
                joined.push_back(',');
            }
            joined += planning_telemetry.fired_rules[i];
        }
        result["fired_rules"] = joined;
    }
    if (!planning_telemetry.disabled_rules.empty()) {
        result["disabled_rules"] = planning_telemetry.disabled_rules;
    }
    if (planning_telemetry.planning_us > 0ULL) {
        result["planning_us"] = std::to_string(planning_telemetry.planning_us);
    }
    SetParamsEstimatedCardinality(result);
    return result;
}

void LogicalGpuFragment::ResolveTypes() {
    types = output_types;
}

// ============================================================================
// PhysicalGpuFragmentSource (Childless Source: native_physical_children == 0)
// ============================================================================

// Lightweight serial sink used for clean in-transaction DuckDB CPU fallback on GPU OOM.
class PhysicalFallbackCollectionSink : public PhysicalOperator {
public:
    PhysicalFallbackCollectionSink(PhysicalOperator &child_plan, ColumnDataCollection &target_p)
        : PhysicalOperator(PhysicalOperatorType::EXTENSION, child_plan.GetTypes(), 0),
          target(target_p) {
        children.push_back(child_plan);
    }

    bool IsSink() const override {
        return true;
    }
    bool ParallelSink() const override {
        return false;
    }
    bool IsSource() const override {
        return true;
    }
    bool ParallelSource() const override {
        return false;
    }

    SinkResultType Sink(ExecutionContext &context, DataChunk &chunk,
                        OperatorSinkInput & /*input*/) const override {
        if (context.client.interrupted) {
            throw InterruptException();
        }
        if (chunk.size() > 0) {
            target.Append(chunk);
        }
        return SinkResultType::NEED_MORE_INPUT;
    }
    SinkCombineResultType Combine(ExecutionContext & /*context*/,
                                  OperatorSinkCombineInput & /*input*/) const override {
        return SinkCombineResultType::FINISHED;
    }
    SinkFinalizeType Finalize(Pipeline & /*pipeline*/, Event & /*event*/,
                              ClientContext & /*context*/,
                              OperatorSinkFinalizeInput & /*input*/) const override {
        return SinkFinalizeType::READY;
    }
    SourceResultType GetData(ExecutionContext & /*context*/, DataChunk &chunk,
                             OperatorSourceInput & /*input*/) const override {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }

private:
    ColumnDataCollection &target;
};

struct ScopedFallbackProfilerGuard {
    ClientData &client_data;
    shared_ptr<QueryProfiler> saved;

    explicit ScopedFallbackProfilerGuard(ClientContext &ctx)
        : client_data(ClientData::Get(ctx)), saved(client_data.profiler) {
        client_data.profiler = make_shared_ptr<QueryProfiler>(ctx);
    }
    ~ScopedFallbackProfilerGuard() {
        client_data.profiler = saved;
    }
};

void ExecuteCpuFallbackPlan(ClientContext &context, unique_ptr<LogicalOperator> &logical_plan,
                            unique_ptr<PhysicalPlan> &cached_physical_plan, std::mutex &plan_mu,
                            ColumnDataCollection &out_collection) {
    if (context.interrupted) {
        throw InterruptException();
    }
    PhysicalOperator *root_op = nullptr;
    {
        std::lock_guard<std::mutex> lk(plan_mu);
        if (!cached_physical_plan) {
            if (!logical_plan) {
                throw InternalException("CPU fallback logical plan unavailable");
            }
            PhysicalPlanGenerator generator(context);
            cached_physical_plan = generator.Plan(std::move(logical_plan));
        }
        root_op = &cached_physical_plan->Root();
    }

    ScopedFallbackProfilerGuard profiler_guard(context);
    PhysicalFallbackCollectionSink sink(*root_op, out_collection);
    Executor fallback_exec(context);
    fallback_exec.Initialize(sink);
    try {
        while (!fallback_exec.ExecutionIsFinished()) {
            if (context.interrupted) {
                fallback_exec.CancelTasks();
                throw InterruptException();
            }
            const auto res = fallback_exec.ExecuteTask();
            if (res == PendingExecutionResult::EXECUTION_ERROR) {
                fallback_exec.ThrowException();
            }
            if (res == PendingExecutionResult::BLOCKED ||
                res == PendingExecutionResult::NO_TASKS_AVAILABLE) {
                fallback_exec.WaitForTask();
            }
        }
        if (fallback_exec.HasError()) {
            fallback_exec.ThrowException();
        }
    } catch (...) {
        fallback_exec.CancelTasks();
        fallback_exec.Reset();
        throw;
    }
    fallback_exec.Reset();
}

string FormatMs3(double ms) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.3f", ms);
    return string(buf);
}

PhysicalGpuFragmentSource::PhysicalGpuFragmentSource(
    vector<LogicalType> types_p, idx_t estimated_cardinality_p,
    shared_ptr<FragmentPlan> fragment_plan_p, shared_ptr<const FragmentLeafSourceSpec> leaf_spec_p,
    shared_ptr<TenzzaClientContextState> hook_state_p, ExecutionTier compiled_tier_p,
    std::string compiled_disabled_rules_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types_p),
                       estimated_cardinality_p),
      fragment_plan(std::move(fragment_plan_p)),
      leaf_spec(std::move(leaf_spec_p)),
      hook_state(std::move(hook_state_p)),
      compiled_tier(compiled_tier_p),
      compiled_disabled_rules(std::move(compiled_disabled_rules_p)) {
    if (fragment_plan) {
        fragment_plan->native_physical_children = 0;
    }
}

PhysicalGpuFragmentSource::~PhysicalGpuFragmentSource() {}

string PhysicalGpuFragmentSource::GetName() const {
    if (fragment_plan && fragment_plan->IsWholeQuery()) {
        return "TENZZA_GPU_FRAGMENT_ROOT";
    }
    return "TENZZA_GPU_FRAGMENT_SOURCE";
}

InsertionOrderPreservingMap<string> PhysicalGpuFragmentSource::ParamsToString() const {
    GpuFragmentRuntimeTelemetry tel;
    {
        std::lock_guard<std::mutex> lk(telemetry_mu);
        tel = runtime_telemetry;
    }
    InsertionOrderPreservingMap<string> result;
    result["operator"] = GetName();
    result["engine"] = (tel.oom_cpu_fallback || tel.used_cpu_fallback)
                           ? "TenzzaDB CPU Fallback"
                           : "TenzzaDB GPU";
    result["mode"] = OwnershipModeLabel(fragment_plan, 0);
    result["backend"] = BackendLabel(fragment_plan);
    result["children"] = "0";
    if (fragment_plan) {
        result["nodes"] = std::to_string(fragment_plan->NodeCount());
        const string &fam =
            !tel.executed_family.empty() ? tel.executed_family : fragment_plan->operator_family;
        if (!fam.empty()) {
            result["operator_family"] = fam;
        }
        const string &var =
            !tel.executed_variant.empty() ? tel.executed_variant : fragment_plan->selected_variant;
        if (!var.empty()) {
            result["variant"] = var;
        }
    }
    const string storage_label =
        !tel.storage_backend.empty()
            ? tel.storage_backend
            : string(StorageBackendKindToName(PlanStorageBackend(fragment_plan, leaf_spec)));
    result["storage"] = storage_label;
    if (tel.executed) {
        result["gpu_kernels"] = std::to_string(tel.gpu_kernels);
        result["gpu_time_ms"] = FormatMs3(tel.gpu_time_ms);
        if (tel.rg_pruned > 0 || tel.rg_loaded > 0) {
            result["rg_pruned"] = std::to_string(tel.rg_pruned);
            result["rg_loaded"] = std::to_string(tel.rg_loaded);
        }
        if (tel.peak_scratch_bytes > 0ULL) {
            result["peak_scratch_bytes"] = std::to_string(tel.peak_scratch_bytes);
        }
        if (tel.spill_bytes > 0ULL) {
            result["spill_bytes"] = std::to_string(tel.spill_bytes);
        }
        if (!tel.profile_compact_tree.empty()) {
            result["gpu_profile"] = tel.profile_compact_tree;
        }
        if (tel.oom_cpu_fallback) {
            result["oom_cpu_fallback"] = "true";
        }
    }
    return result;
}

InsertionOrderPreservingMap<string>
PhysicalGpuFragmentSource::ExtraSourceParams(GlobalSourceState & /*gstate*/,
                                             LocalSourceState & /*lstate*/) const {
    return ParamsToString();
}

unique_ptr<GlobalSourceState>
PhysicalGpuFragmentSource::GetGlobalSourceState(ClientContext &context) const {
    if (hook_state && IsNativeDisableSpecializationsThreadActive()) {
        hook_state->SetCallerDisableSpecializations(true);
    }
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    tenzza::ResetStorageStats();
    const StorageBackendKind backend_kind = PlanStorageBackend(fragment_plan, leaf_spec);
    tenzza::SetStorageBackend(StorageBackendKindToName(backend_kind));

    return make_uniq<GpuFragmentLeafGlobalSourceState>(context, types);
}

unique_ptr<LocalSourceState>
PhysicalGpuFragmentSource::GetLocalSourceState(ExecutionContext &context,
                                               GlobalSourceState &global_state) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    (void)context;
    (void)global_state;
    return make_uniq<LocalSourceState>();
}

SourceResultType PhysicalGpuFragmentSource::GetData(ExecutionContext &context, DataChunk &chunk,
                                                    OperatorSourceInput &input) const {
    if (context.client.interrupted) {
        throw InterruptException();
    }
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    auto &gstate = input.global_state.Cast<GpuFragmentLeafGlobalSourceState>();
    if (!gstate.init_done.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(gstate.init_mu);
        if (!gstate.init_done.load(std::memory_order_relaxed)) {
            try {
                if (context.client.interrupted) {
                    throw InterruptException();
                }
                const auto t0 = std::chrono::steady_clock::now();
                if (fragment_plan && fragment_plan->exec_root) {
                    ExecutionStats exec_stats;
                    bool oom_fallback_executed = false;
                    auto run_exec_once = [&]() {
                        gstate.output.Reset();
                        exec_stats = ExecutionStats();
                        ExecuteExecTreeOnGpu(context, *fragment_plan->exec_root,
                                                fragment_plan->forced_variant_id,
                                                fragment_plan->gpu_device_id, gstate.output,
                                                exec_stats, hook_state.get());
                    };
                    try {
                        try {
                            run_exec_once();
                        } catch (const OutOfMemoryException &) {
                            if (context.client.interrupted) {
                                throw InterruptException();
                            }
                            // Evict unpinned resident GPU cache entries once before failing over.
                            const uint64_t freed =
                                EvictGpuResidentCacheForOom(256ULL * 1024ULL * 1024ULL);
                            if (freed > 0ULL && !context.client.interrupted) {
                                run_exec_once();
                            } else if (context.client.interrupted) {
                                throw InterruptException();
                            } else {
                                throw;
                            }
                        }
                    } catch (const InterruptException &) {
                        throw;
                    } catch (const OutOfMemoryException &oom_ex) {
                        if (context.client.interrupted) {
                            throw InterruptException();
                        }
                        const TenzzaExecutionMode cur_mode = GetTenzzaExecutionMode(context.client);
                        const bool allow_cpu_fallback =
                            (cur_mode == TenzzaExecutionMode::AUTO &&
                             !IsTenzzaRequired(context.client) &&
                             fragment_plan->forced_variant_id.empty());
                        if (allow_cpu_fallback &&
                            (fragment_plan->cpu_fallback_logical_plan || cached_fallback_plan)) {
                            gstate.output.Reset();
                            ExecuteCpuFallbackPlan(context.client,
                                                   fragment_plan->cpu_fallback_logical_plan,
                                                   cached_fallback_plan, fallback_plan_mu,
                                                   gstate.output);
                            oom_fallback_executed = true;
                            gstate.used_cpu_fallback = true;
                            if (hook_state) {
                                hook_state->RecordCpuFallbackExecution();
                                hook_state->RecordSupportDecision(
                                    cur_mode, "duckdb",
                                    TenzzaSupportDecision(
                                        false, TenzzaSupportCode::MEMORY_ADMISSION_REJECTED,
                                        string("GPU_VRAM_OOM CPU fallback: ") + oom_ex.what()),
                                    0);
                                hook_state->RecordExecutionPath("duckdb_fallback",
                                                                "gpu_oom_cpu_fallback");
                                hook_state->RecordPhysicalVariant("cpu_fallback");
                            }
                        } else {
                            if (hook_state) {
                                const string raw(oom_ex.what());
                                const string err_msg =
                                    (raw.find("GPU_VRAM_OOM") != string::npos)
                                        ? raw
                                        : (string("GPU_VRAM_OOM: ") + raw);
                                hook_state->RecordSupportDecision(
                                    cur_mode, "none",
                                    TenzzaSupportDecision(false,
                                                        TenzzaSupportCode::MEMORY_ADMISSION_REJECTED,
                                                        err_msg),
                                    0);
                                hook_state->RecordNativeError(err_msg);
                            }
                            throw;
                        }
                    } catch (const std::exception &ex) {
                        if (context.client.interrupted) {
                            throw InterruptException();
                        }
                        if (hook_state) {
                            const string err_msg(ex.what());
                            if (err_msg.find("INELIGIBLE_FORCED_VARIANT") != string::npos ||
                                err_msg.find("UNKNOWN_PHYSICAL_VARIANT") != string::npos) {
                                hook_state->RecordForcedVariantFailure(
                                    GetTenzzaExecutionMode(context.client), err_msg, true);
                            } else {
                                hook_state->RecordNativeError(err_msg);
                            }
                        }
                        throw;
                    }
                    gstate.output.InitializeScan(gstate.scan_state);
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                  t0)
                            .count();
                    const string family =
                        oom_fallback_executed
                            ? string("gpu_oom_cpu_fallback")
                            : (exec_stats.primary_operator_family.empty()
                                   ? string("native_stage_graph")
                                   : exec_stats.primary_operator_family);
                    const string variant =
                        oom_fallback_executed
                            ? string("cpu_fallback")
                            : (exec_stats.primary_variant.empty() ? string("fast_gpu_native")
                                                                 : exec_stats.primary_variant);
                    if (!oom_fallback_executed && hook_state) {
                        string host_work;
                        if (exec_stats.host_scalar_rows || exec_stats.host_projection_rows || exec_stats.host_sort_rows) {
                            host_work = " [host_scalar_rows=" + std::to_string(exec_stats.host_scalar_rows) +
                                        " host_projection_rows=" + std::to_string(exec_stats.host_projection_rows) +
                                        " host_sort_rows=" + std::to_string(exec_stats.host_sort_rows) + "]";
                        }
                        hook_state->RecordFragmentExecution("fused", family, variant, std::move(host_work));
                    }
                    {
                        std::lock_guard<std::mutex> tlk(telemetry_mu);
                        runtime_telemetry.executed = true;
                        runtime_telemetry.oom_cpu_fallback = oom_fallback_executed;
                        runtime_telemetry.used_cpu_fallback = oom_fallback_executed;
                        runtime_telemetry.gpu_kernels =
                            oom_fallback_executed ? 0ULL : exec_stats.gpu_kernel_launches;
                        runtime_telemetry.gpu_time_ms = elapsed_ms;
                        runtime_telemetry.executed_family = family;
                        runtime_telemetry.executed_variant = variant;
                        runtime_telemetry.storage_backend =
                            StorageBackendKindToName(exec_stats.storage_backend);
                        runtime_telemetry.peak_scratch_bytes = exec_stats.peak_scratch_bytes;
                        runtime_telemetry.spill_bytes = exec_stats.spill_bytes;
                        runtime_telemetry.profile_compact_tree = exec_stats.profile_compact_tree;
                        if (stats_state) {
                            runtime_telemetry.rg_pruned =
                                stats_state->rg_pruned.load(std::memory_order_relaxed);
                            runtime_telemetry.rg_loaded =
                                stats_state->rg_loaded.load(std::memory_order_relaxed);
                        }
                    }
                    if (oom_fallback_executed && ShouldProfileQueryExecution(context.client)) {
                        GpuProfileSnapshot fb_snap;
                        fb_snap.valid = true;
                        fb_snap.total_ms = elapsed_ms;
                        TenzzaProfilerNodeRecord fb_node;
                        std::memset(&fb_node, 0, sizeof(fb_node));
                        fb_node.node_id = 1u;
                        fb_node.parent_node_id = 0u;
                        std::snprintf(fb_node.op_name, sizeof(fb_node.op_name), "%s",
                                      "CPU_FALLBACK");
                        std::snprintf(fb_node.chosen_variant, sizeof(fb_node.chosen_variant), "%s",
                                      "cpu_fallback");
                        std::snprintf(fb_node.fallback_or_miss_reason,
                                      sizeof(fb_node.fallback_or_miss_reason), "%s",
                                      "GPU_VRAM_OOM");
                        fb_node.host_ms = elapsed_ms;
                        fb_node.rows_out = static_cast<uint64_t>(gstate.output.Count());
                        fb_snap.nodes.push_back(fb_node);
                        fb_snap.json = FormatGpuProfileJson(fb_snap);
                        fb_snap.text = FormatGpuProfileText(fb_snap);
                        fb_snap.compact_tree = FormatGpuProfileCompactSummary(fb_snap);
                        if (hook_state) {
                            hook_state->SetLastProfile(fb_snap.json, fb_snap.text);
                        }
                        std::lock_guard<std::mutex> tlk(telemetry_mu);
                        runtime_telemetry.profile_compact_tree = fb_snap.compact_tree;
                    }
                } else if (fragment_plan && fragment_plan->subtree_multi_agg_spec) {
                    bool subtree_cpu_fb = false;
                    ExecuteFragmentSubtreeMultiAgg(context, *fragment_plan->subtree_multi_agg_spec,
                                                   gstate.output, subtree_cpu_fb, hook_state.get());
                    gstate.used_cpu_fallback = subtree_cpu_fb;
                    gstate.output.InitializeScan(gstate.scan_state);
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                  t0)
                            .count();
                    std::lock_guard<std::mutex> tlk(telemetry_mu);
                    runtime_telemetry.executed = true;
                    runtime_telemetry.used_cpu_fallback = subtree_cpu_fb;
                    runtime_telemetry.gpu_kernels = subtree_cpu_fb ? 0ULL : 1ULL;
                    runtime_telemetry.gpu_time_ms = elapsed_ms;
                    runtime_telemetry.executed_family =
                        subtree_cpu_fb ? string("subtree_cpu_fallback")
                                       : fragment_plan->operator_family;
                    runtime_telemetry.executed_variant =
                        subtree_cpu_fb ? string("cpu_fallback") : fragment_plan->selected_variant;
                    runtime_telemetry.storage_backend = "duckdb";
                    if (ShouldProfileQueryExecution(context.client)) {
                        GpuProfileSnapshot snap;
                        snap.valid = true;
                        snap.total_ms = elapsed_ms;
                        TenzzaProfilerNodeRecord nrec;
                        std::memset(&nrec, 0, sizeof(nrec));
                        nrec.node_id = 1u;
                        nrec.parent_node_id = 0u;
                        std::snprintf(nrec.op_name, sizeof(nrec.op_name), "%s", "SUBTREE_MULTI_AGG");
                        std::snprintf(nrec.chosen_variant, sizeof(nrec.chosen_variant), "%s",
                                      subtree_cpu_fb ? "cpu_fallback"
                                                     : fragment_plan->selected_variant.c_str());
                        if (subtree_cpu_fb) {
                            std::snprintf(nrec.fallback_or_miss_reason,
                                          sizeof(nrec.fallback_or_miss_reason), "%s",
                                          "subtree_cpu_fallback");
                        }
                        nrec.host_ms = elapsed_ms;
                        nrec.rows_out = static_cast<uint64_t>(gstate.output.Count());
                        if (stats_state) {
                            const int64_t pr = stats_state->rg_pruned.load(std::memory_order_relaxed);
                            const int64_t ld = stats_state->rg_loaded.load(std::memory_order_relaxed);
                            nrec.rg_pruned = pr > 0 ? static_cast<uint32_t>(pr) : 0u;
                            nrec.rg_total = (pr + ld) > 0 ? static_cast<uint32_t>(pr + ld) : 0u;
                        }
                        snap.nodes.push_back(nrec);
                        snap.json = FormatGpuProfileJson(snap);
                        snap.text = FormatGpuProfileText(snap);
                        snap.compact_tree = FormatGpuProfileCompactSummary(snap);
                        if (hook_state) {
                            hook_state->SetLastProfile(snap.json, snap.text);
                        }
                        runtime_telemetry.profile_compact_tree = snap.compact_tree;
                    }
                    if (stats_state) {
                        runtime_telemetry.rg_pruned =
                            stats_state->rg_pruned.load(std::memory_order_relaxed);
                        runtime_telemetry.rg_loaded =
                            stats_state->rg_loaded.load(std::memory_order_relaxed);
                    }
                } else if (leaf_spec) {
                    const bool force_cpu = IsFragmentForceCpuFallbackEnabled();
                    gstate.used_cpu_fallback = force_cpu;

                    ColumnDataCollection scanned(context.client, leaf_spec->scan_types);
                    ScanLeafSourceIntoCollection(context, *leaf_spec, scanned);
                    ExecuteStreamingStages(context.client, scanned, leaf_spec->stages,
                                           gstate.output);
                    gstate.output.InitializeScan(gstate.scan_state);
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                  t0)
                            .count();
                    {
                        std::lock_guard<std::mutex> tlk(telemetry_mu);
                        runtime_telemetry.executed = true;
                        runtime_telemetry.used_cpu_fallback = force_cpu;
                        runtime_telemetry.gpu_time_ms = elapsed_ms;
                        runtime_telemetry.storage_backend =
                            StorageBackendKindToName(leaf_spec->storage_backend);
                        if (ShouldProfileQueryExecution(context.client)) {
                            GpuProfileSnapshot snap;
                            snap.valid = true;
                            snap.total_ms = elapsed_ms;
                            TenzzaProfilerNodeRecord nrec;
                            std::memset(&nrec, 0, sizeof(nrec));
                            nrec.node_id = 1u;
                            nrec.parent_node_id = 0u;
                            std::snprintf(nrec.op_name, sizeof(nrec.op_name), "%s", "LEAF_SOURCE");
                            std::snprintf(nrec.chosen_variant, sizeof(nrec.chosen_variant), "%s",
                                          force_cpu ? "cpu_fallback" : "leaf_source");
                            nrec.host_ms = elapsed_ms;
                            nrec.rows_in = static_cast<uint64_t>(scanned.Count());
                            nrec.rows_out = static_cast<uint64_t>(gstate.output.Count());
                            snap.nodes.push_back(nrec);
                            snap.json = FormatGpuProfileJson(snap);
                            snap.text = FormatGpuProfileText(snap);
                            snap.compact_tree = FormatGpuProfileCompactSummary(snap);
                            if (hook_state) {
                                hook_state->SetLastProfile(snap.json, snap.text);
                            }
                            runtime_telemetry.profile_compact_tree = snap.compact_tree;
                        }
                    }

                    if (hook_state) {
                        if (force_cpu) {
                            hook_state->RecordCpuFallbackExecution();
                            const string fb_tier("duckdb_fallback");
                            const string fb_family("subtree_cpu_fallback");
                            hook_state->RecordExecutionPath(fb_tier, fb_family);
                        } else {
                            const TenzzaExecutionMode req_mode =
                                (fragment_plan && fragment_plan->IsWholeQuery())
                                    ? TenzzaExecutionMode::GPU
                                    : TenzzaExecutionMode::AUTO;
                            hook_state->RecordSupportDecision(
                                req_mode, "tenzza",
                                TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                                    "GPU fragment leaf source"),
                                0);
                            const string tier_name("fused");
                            const string family_name =
                                (fragment_plan && !fragment_plan->operator_family.empty())
                                    ? fragment_plan->operator_family
                                    : string("subtree_grouped_fixed_multi_agg");
                            const string variant_name =
                                (fragment_plan && !fragment_plan->selected_variant.empty())
                                    ? fragment_plan->selected_variant
                                    : KernelRegistry::Instance().DefaultVariantForLegacyFamily(family_name);
                            hook_state->RecordFragmentExecution(
                                tier_name, family_name,
                                variant_name.empty() ? family_name : variant_name, string());
                        }
                    }
                } else {
                    throw InternalException(
                        "PhysicalGpuFragmentSource missing native root and leaf spec");
                }
            } catch (...) {
                gstate.init_error = std::current_exception();
            }
            gstate.init_done.store(true, std::memory_order_release);
        }
    }
    if (gstate.init_error) {
        std::rethrow_exception(gstate.init_error);
    }
    if (context.client.interrupted) {
        throw InterruptException();
    }

    if (!gstate.output.Scan(gstate.scan_state, chunk) || chunk.size() == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    return SourceResultType::HAVE_MORE_OUTPUT;
}

// ============================================================================
// PhysicalGpuFragmentOperator (Non-Leaf Sink/Source: native_physical_children >= 1)
// ============================================================================

PhysicalGpuFragmentOperator::PhysicalGpuFragmentOperator(
    vector<LogicalType> types_p, idx_t estimated_cardinality_p,
    shared_ptr<FragmentPlan> fragment_plan_p,
    shared_ptr<const FragmentStreamingOpSpec> streaming_spec_p,
    shared_ptr<TenzzaClientContextState> hook_state_p, ExecutionTier compiled_tier_p,
    std::string compiled_disabled_rules_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types_p),
                       estimated_cardinality_p),
      fragment_plan(std::move(fragment_plan_p)),
      streaming_spec(std::move(streaming_spec_p)),
      hook_state(std::move(hook_state_p)),
      compiled_tier(compiled_tier_p),
      compiled_disabled_rules(std::move(compiled_disabled_rules_p)) {}

string PhysicalGpuFragmentOperator::GetName() const {
    return "TENZZA_GPU_FRAGMENT_OPERATOR";
}

InsertionOrderPreservingMap<string> PhysicalGpuFragmentOperator::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    result["operator"] = GetName();
    result["engine"] = "TenzzaDB GPU";
    result["mode"] = OwnershipModeLabel(fragment_plan, children.size());
    result["backend"] = BackendLabel(fragment_plan);
    result["children"] = std::to_string(children.size());
    if (fragment_plan) {
        result["nodes"] = std::to_string(fragment_plan->NodeCount());
        if (!fragment_plan->selected_variant.empty()) {
            result["variant"] = fragment_plan->selected_variant;
        }
    }
    return result;
}

InsertionOrderPreservingMap<string>
PhysicalGpuFragmentOperator::ExtraSourceParams(GlobalSourceState & /*gstate*/,
                                               LocalSourceState & /*lstate*/) const {
    return ParamsToString();
}

unique_ptr<GlobalSinkState>
PhysicalGpuFragmentOperator::GetGlobalSinkState(ClientContext &context) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    const vector<LogicalType> &in_types =
        (streaming_spec && !streaming_spec->input_types.empty())
            ? streaming_spec->input_types
            : (!children.empty() ? children[0].get().GetTypes() : types);
    return make_uniq<GpuFragmentOperatorGlobalSinkState>(context, in_types, types);
}

unique_ptr<LocalSinkState>
PhysicalGpuFragmentOperator::GetLocalSinkState(ExecutionContext &context) const {
    const vector<LogicalType> &in_types =
        (streaming_spec && !streaming_spec->input_types.empty())
            ? streaming_spec->input_types
            : (!children.empty() ? children[0].get().GetTypes() : types);
    return make_uniq<GpuFragmentOperatorLocalSinkState>(context.client, in_types);
}

SinkResultType PhysicalGpuFragmentOperator::Sink(ExecutionContext &context, DataChunk &chunk,
                                                 OperatorSinkInput &input) const {
    if (context.client.interrupted) {
        throw InterruptException();
    }
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    if (chunk.size() > 0) {
        auto &lstate = input.local_state.Cast<GpuFragmentOperatorLocalSinkState>();
        lstate.local_input.Append(chunk);
    }
    return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType PhysicalGpuFragmentOperator::Combine(ExecutionContext &context,
                                                           OperatorSinkCombineInput &input) const {
    if (context.client.interrupted) {
        throw InterruptException();
    }
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    auto &gstate = input.global_state.Cast<GpuFragmentOperatorGlobalSinkState>();
    auto &lstate = input.local_state.Cast<GpuFragmentOperatorLocalSinkState>();
    if (lstate.local_input.Count() > 0) {
        std::lock_guard<std::mutex> lk(gstate.mu);
        gstate.ingested_rows += lstate.local_input.Count();
        gstate.input_collection.Combine(lstate.local_input);
    }
    return SinkCombineResultType::FINISHED;
}

SinkFinalizeType PhysicalGpuFragmentOperator::Finalize(Pipeline & /*pipeline*/, Event & /*event*/,
                                                       ClientContext &context,
                                                       OperatorSinkFinalizeInput &input) const {
    if (context.interrupted) {
        throw InterruptException();
    }
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    auto &gstate = input.global_state.Cast<GpuFragmentOperatorGlobalSinkState>();
    const bool force_cpu = IsFragmentForceCpuFallbackEnabled();
    gstate.used_cpu_fallback = force_cpu;

    if (streaming_spec) {
        ExecuteStreamingStages(context, gstate.input_collection, streaming_spec->stages,
                               gstate.output_collection);
    } else {
        ColumnDataScanState scan_state;
        gstate.input_collection.InitializeScan(scan_state);
        DataChunk chunk;
        gstate.input_collection.InitializeScanChunk(chunk);
        while (gstate.input_collection.Scan(scan_state, chunk)) {
            if (chunk.size() > 0) {
                gstate.output_collection.Append(chunk);
            }
        }
    }
    gstate.finalized = true;

    const idx_t phys_children = children.size();
    if (fragment_plan) {
        fragment_plan->native_physical_children = phys_children;
    }
    if (hook_state) {
        if (force_cpu) {
            hook_state->RecordCpuFallbackExecution();
            hook_state->RecordSupportDecision(
                TenzzaExecutionMode::AUTO, "tenzza",
                TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                    "GPU streaming fragment CPU fallback"),
                phys_children);
            const string fb_tier("duckdb_fallback");
            const string fb_family("subtree_cpu_fallback");
            hook_state->RecordExecutionPath(fb_tier, fb_family);
        } else {
            hook_state->RecordSupportDecision(
                TenzzaExecutionMode::AUTO, "tenzza",
                TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                    "GPU streaming fragment operator"),
                phys_children);
            const string tier_name("fused");
            const string family_name =
                (fragment_plan && !fragment_plan->operator_family.empty())
                    ? fragment_plan->operator_family
                    : string("subtree_grouped_fixed_multi_agg");
            const string variant_name =
                (fragment_plan && !fragment_plan->selected_variant.empty())
                    ? fragment_plan->selected_variant
                    : KernelRegistry::Instance().DefaultVariantForLegacyFamily(family_name);
            hook_state->RecordFragmentExecution(
                tier_name, family_name,
                variant_name.empty() ? family_name : variant_name, string());
        }
    }
    return SinkFinalizeType::READY;
}

unique_ptr<GlobalSourceState>
PhysicalGpuFragmentOperator::GetGlobalSourceState(ClientContext & /*context*/) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    return make_uniq<GpuFragmentOperatorGlobalSourceState>();
}

SourceResultType PhysicalGpuFragmentOperator::GetData(ExecutionContext &context,
                                                      DataChunk &chunk,
                                                      OperatorSourceInput &input) const {
    if (context.client.interrupted) {
        throw InterruptException();
    }
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());

    auto &sstate = input.global_state.Cast<GpuFragmentOperatorGlobalSourceState>();
    auto &sink = sink_state->Cast<GpuFragmentOperatorGlobalSinkState>();
    if (!sstate.scan_initialized) {
        sink.output_collection.InitializeScan(sstate.scan_state);
        sstate.scan_initialized = true;
    }
    if (!sink.output_collection.Scan(sstate.scan_state, chunk) || chunk.size() == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    return SourceResultType::HAVE_MORE_OUTPUT;
}

// ============================================================================
// Default PhysicalFragmentFactory & Physical Plan Inspection Utilities
// ============================================================================

namespace {

bool WalkPhysicalForFragments(const PhysicalOperator &op, bool check_source, bool check_operator) {
    if (check_source && dynamic_cast<const PhysicalGpuFragmentSource *>(&op) != nullptr) {
        return true;
    }
    if (check_operator && dynamic_cast<const PhysicalGpuFragmentOperator *>(&op) != nullptr) {
        return true;
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            return WalkPhysicalForFragments(prepare.prepared->physical_plan->Root(), check_source,
                                            check_operator);
        }
        return false;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return WalkPhysicalForFragments(op.Cast<PhysicalExecute>().plan, check_source,
                                        check_operator);
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        if (WalkPhysicalForFragments(kids[i].get(), check_source, check_operator)) {
            return true;
        }
    }
    return false;
}

idx_t CountPhysicalChildrenImpl(const PhysicalOperator &op) {
    idx_t total = 0;
    if (const auto *frag_op = dynamic_cast<const PhysicalGpuFragmentOperator *>(&op)) {
        total += frag_op->NativePhysicalChildren();
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            return total + CountPhysicalChildrenImpl(prepare.prepared->physical_plan->Root());
        }
        return total;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return total + CountPhysicalChildrenImpl(op.Cast<PhysicalExecute>().plan);
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        total += CountPhysicalChildrenImpl(kids[i].get());
    }
    return total;
}

bool PlanContainsSubtreeMultiAggImpl(const PhysicalOperator &op) {
    if (const auto *src = dynamic_cast<const PhysicalGpuFragmentSource *>(&op)) {
        const auto &plan = src->GetFragmentPlan();
        if (plan && plan->subtree_multi_agg_spec) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            return PlanContainsSubtreeMultiAggImpl(prepare.prepared->physical_plan->Root());
        }
        return false;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PlanContainsSubtreeMultiAggImpl(op.Cast<PhysicalExecute>().plan);
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        if (PlanContainsSubtreeMultiAggImpl(kids[i].get())) {
            return true;
        }
    }
    return false;
}

shared_ptr<FragmentPlan> GetSourceFragmentPlanImpl(const PhysicalOperator &op) {
    if (const auto *src = dynamic_cast<const PhysicalGpuFragmentSource *>(&op)) {
        return src->GetFragmentPlan();
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            return GetSourceFragmentPlanImpl(prepare.prepared->physical_plan->Root());
        }
        return shared_ptr<FragmentPlan>();
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return GetSourceFragmentPlanImpl(op.Cast<PhysicalExecute>().plan);
    }
    return shared_ptr<FragmentPlan>();
}

bool PlanMatchesCompiledPolicyImpl(const PhysicalOperator &op, ExecutionTier current_tier,
                                   const std::string &current_disabled_rules) {
    if (const auto *src = dynamic_cast<const PhysicalGpuFragmentSource *>(&op)) {
        if (src->GetCompiledTier() != current_tier ||
            src->GetCompiledDisabledRules() != current_disabled_rules) {
            return false;
        }
    }
    if (const auto *frag_op = dynamic_cast<const PhysicalGpuFragmentOperator *>(&op)) {
        if (frag_op->GetCompiledTier() != current_tier ||
            frag_op->GetCompiledDisabledRules() != current_disabled_rules) {
            return false;
        }
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            return PlanMatchesCompiledPolicyImpl(prepare.prepared->physical_plan->Root(),
                                                 current_tier, current_disabled_rules);
        }
        return true;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PlanMatchesCompiledPolicyImpl(op.Cast<PhysicalExecute>().plan, current_tier,
                                             current_disabled_rules);
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        if (!PlanMatchesCompiledPolicyImpl(kids[i].get(), current_tier,
                                           current_disabled_rules)) {
            return false;
        }
    }
    return true;
}

class DefaultPhysicalFragmentFactory final : public PhysicalFragmentFactory {
public:
    PhysicalOperator &CreatePhysicalFragment(ClientContext &context,
                                             PhysicalPlanGenerator &planner,
                                             LogicalGpuFragment &logical_op) const override {
        EnsureAnalyticalKernelVariantsRegistered(KernelRegistry::Instance());
        const bool spec_disabled =
            IsTenzzaSpecializationsDisabled(context) ||
            (logical_op.GetHookState() &&
             logical_op.GetHookState()->IsCallerDisableSpecializationsActive());
        const ExecutionTier compiled_tier =
            spec_disabled ? ExecutionTier::Tier1Base : ExecutionTier::Tier2Spec;
        const std::string compiled_disabled_rules =
            FormatCanonicalDisabledRules(GetCanonicalDisabledRules(context));
        const shared_ptr<FragmentPlan> &plan = logical_op.GetFragmentPlan();
        if (logical_op.children.empty()) {
            if (plan) {
                plan->native_physical_children = 0;
            }
            return planner.Make<PhysicalGpuFragmentSource>(
                logical_op.GetOutputTypes(), logical_op.GetEstimatedRows(), plan,
                logical_op.GetLeafSpec(), logical_op.GetHookState(), compiled_tier,
                compiled_disabled_rules);
        }

        auto &op = planner.Make<PhysicalGpuFragmentOperator>(
            logical_op.GetOutputTypes(), logical_op.GetEstimatedRows(), plan,
            logical_op.GetStreamingSpec(), logical_op.GetHookState(), compiled_tier,
            compiled_disabled_rules);
        for (size_t i = 0; i < logical_op.children.size(); ++i) {
            auto &child_plan = planner.CreatePlan(*logical_op.children[i]);
            op.children.push_back(child_plan);
        }
        if (plan) {
            plan->native_physical_children = op.children.size();
        }
        return op;
    }

    bool PlanContainsGpuFragment(const PhysicalOperator &op) const override {
        return WalkPhysicalForFragments(op, true, true);
    }

    bool PlanContainsGpuFragmentSource(const PhysicalOperator &op) const override {
        return WalkPhysicalForFragments(op, true, false);
    }

    bool PlanContainsGpuFragmentOperator(const PhysicalOperator &op) const override {
        return WalkPhysicalForFragments(op, false, true);
    }

    idx_t CountPhysicalChildren(const PhysicalOperator &op) const override {
        return CountPhysicalChildrenImpl(op);
    }

    bool PlanContainsSubtreeMultiAgg(const PhysicalOperator &op) const override {
        return PlanContainsSubtreeMultiAggImpl(op);
    }

    shared_ptr<FragmentPlan> GetSourceFragmentPlan(const PhysicalOperator &op) const override {
        return GetSourceFragmentPlanImpl(op);
    }

    bool PlanMatchesCompiledPolicy(const PhysicalOperator &op, ExecutionTier current_tier,
                                   const std::string &current_disabled_rules) const override {
        return PlanMatchesCompiledPolicyImpl(op, current_tier, current_disabled_rules);
    }
};

} // namespace

void RegisterDefaultPhysicalFragmentFactory() {
    static const DefaultPhysicalFragmentFactory kDefaultFactory;
    RegisterPhysicalFragmentFactory(&kDefaultFactory);
}

bool PhysicalPlanContainsGpuFragment(const PhysicalOperator &op) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    return factory != nullptr ? factory->PlanContainsGpuFragment(op) : false;
}

bool PhysicalPlanContainsGpuFragmentSource(const PhysicalOperator &op) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    return factory != nullptr ? factory->PlanContainsGpuFragmentSource(op) : false;
}

bool PhysicalPlanContainsGpuFragmentOperator(const PhysicalOperator &op) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    return factory != nullptr ? factory->PlanContainsGpuFragmentOperator(op) : false;
}

idx_t CountGpuFragmentPhysicalChildren(const PhysicalOperator &op) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    return factory != nullptr ? factory->CountPhysicalChildren(op) : 0;
}

bool PhysicalPlanContainsGpuSubtreeMultiAgg(const PhysicalOperator &op) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    return factory != nullptr ? factory->PlanContainsSubtreeMultiAgg(op) : false;
}

shared_ptr<FragmentPlan> GetGpuFragmentPlanIfSource(const PhysicalOperator &op) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    return factory != nullptr ? factory->GetSourceFragmentPlan(op) : shared_ptr<FragmentPlan>();
}

bool PhysicalPlanMatchesFragmentPolicy(const PhysicalOperator &op, ExecutionTier current_tier,
                                       const std::string &current_disabled_rules) {
    const PhysicalFragmentFactory *factory = GetPhysicalFragmentFactory();
    return factory != nullptr
               ? factory->PlanMatchesCompiledPolicy(op, current_tier, current_disabled_rules)
               : true;
}

} // namespace tenzza
} // namespace duckdb
