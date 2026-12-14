// SPDX-License-Identifier: Apache-2.0
// Filter pruning, parallel scan workers, scan morsels, and filtered scan path.
#include "runtime/exec_internal.hpp"
#include "tqex/execution/row_group_pruner.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace duckdb {
namespace tqex {
namespace exec_detail {

constexpr idx_t ParallelChunkScan::BATCH_TARGET_ROWS;
constexpr idx_t ParallelChunkScan::BATCH_CAPACITY;

bool TryGetIntegralFilterValue(const Value &value, const LogicalType &type,
                               int64_t &result) {
    try {
        const auto cast_value = value.DefaultCastAs(type);
        switch (type.id()) {
        case LogicalTypeId::TINYINT:
            result = cast_value.GetValue<int8_t>();
            return true;
        case LogicalTypeId::SMALLINT:
            result = cast_value.GetValue<int16_t>();
            return true;
        case LogicalTypeId::INTEGER:
            result = cast_value.GetValue<int32_t>();
            return true;
        case LogicalTypeId::DATE:
            result = cast_value.GetValue<date_t>().days;
            return true;
        case LogicalTypeId::BIGINT:
            result = cast_value.GetValue<int64_t>();
            return true;
        default:
            return false;
        }
    } catch (...) {
        return false;
    }
}

bool TryGetExactFilterColumnRange(ClientContext &context, const NativePlan &plan,
                                  idx_t filter_input_index, int64_t &minimum,
                                  int64_t &maximum) {
    if (!plan.scan || !plan.scan->bind_data ||
        filter_input_index >= plan.filter_input_indices.size()) {
        return false;
    }
    const auto source = plan.filter_input_indices[filter_input_index];
    if (source >= plan.scan->column_ids.size() ||
        source >= plan.scan->output_types.size()) {
        return false;
    }
    const auto &column_id = plan.scan->column_ids[source];
    if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted) {
        return false;
    }
    auto &table = bind.table.Cast<DuckTableEntry>();
    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, table)) {
        if (LocalStorage::Get(DuckTransaction::Get(context, table.catalog))
                .Find(table.GetStorage())) {
            return false;
        }
        TableZoneMapSummary summary;
        if (!RowGroupPruner::ComputeTableZoneMapSummaryTzdb(
                *tz, column_id.GetPrimaryIndex(), plan.scan->output_types[source], summary) ||
            !summary.valid || !summary.has_minmax || !summary.can_have_no_null) {
            return false;
        }
        minimum = summary.min_val;
        maximum = summary.max_val;
        return minimum <= maximum;
    }
    if (!bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !table.GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        return false;
    }
    auto stats = table.GetStatistics(
        context, NumericCast<column_t>(column_id.GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats) ||
        !stats->CanHaveNoNull()) {
        return false;
    }
    return TryGetIntegralFilterValue(
               NumericStats::Min(*stats), plan.scan->output_types[source],
               minimum) &&
           TryGetIntegralFilterValue(
               NumericStats::Max(*stats), plan.scan->output_types[source],
               maximum) &&
           minimum <= maximum;
}

bool NativeFilterClauseCannotMatch(ClientContext &context,
                                   const NativePlan &plan,
                                   int32_t clause_index) {
    if (clause_index < 0 ||
        NumericCast<idx_t>(clause_index) >= plan.filter_clauses.size()) {
        return false;
    }
    const auto &clause = plan.filter_clauses[NumericCast<idx_t>(clause_index)];
    if (clause.kind == TQEX_FILTER_CLAUSE_AND) {
        return NativeFilterClauseCannotMatch(context, plan,
                                             clause.left_index) ||
               NativeFilterClauseCannotMatch(context, plan,
                                             clause.right_index);
    }
    if (clause.kind == TQEX_FILTER_CLAUSE_OR) {
        return NativeFilterClauseCannotMatch(context, plan,
                                             clause.left_index) &&
               NativeFilterClauseCannotMatch(context, plan,
                                             clause.right_index);
    }
    if (clause.kind != TQEX_FILTER_CLAUSE_COMPARE) {
        return false;
    }
    if (clause.scalar_type != TQEX_FILTER_SCALAR_INT32 &&
        clause.scalar_type != TQEX_FILTER_SCALAR_INT64 &&
        clause.scalar_type != TQEX_FILTER_SCALAR_DATE) {
        return false;
    }
    if (clause.column_index < 0 ||
        NumericCast<idx_t>(clause.column_index) >=
            plan.filter_input_indices.size()) {
        return false;
    }
    const auto source =
        plan.filter_input_indices[NumericCast<idx_t>(clause.column_index)];
    if (source >= plan.scan->output_types.size()) {
        return false;
    }
    int64_t constant = 0;
    int64_t minimum = 0;
    int64_t maximum = 0;
    if (!TryGetIntegralFilterValue(
            clause.scalar_value, plan.scan->output_types[source],
            constant) ||
        !TryGetExactFilterColumnRange(
            context, plan, NumericCast<idx_t>(clause.column_index),
            minimum, maximum)) {
        return false;
    }
    switch (clause.compare_kind) {
    case TQEX_FILTER_COMPARE_EQ:
        return constant < minimum || constant > maximum;
    case TQEX_FILTER_COMPARE_LT:
        return minimum >= constant;
    case TQEX_FILTER_COMPARE_LE:
        return minimum > constant;
    case TQEX_FILTER_COMPARE_GT:
        return maximum <= constant;
    case TQEX_FILTER_COMPARE_GE:
        return maximum < constant;
    default:
        return false;
    }
}

bool FilteredScanCanPruneToEmpty(ClientContext &context,
                                 const NativePlan &plan) {
    const bool pruned = plan.kind == NativePlanKind::FILTERED_SCAN && plan.scan &&
                        plan.filter_root_index >= 0 &&
                        plan.string_filters.empty() &&
                        NativeFilterClauseCannotMatch(context, plan,
                                                      plan.filter_root_index);
    if (pruned && plan.scan->bind_data && plan.scan->function.name == "seq_scan") {
        auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable() && !bind.table.deleted) {
            auto &duck_table = bind.table.Cast<DuckTableEntry>();
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, duck_table)) {
                SetStorageBackend("tzdb");
                SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
                if (tz->rg_count() > 0u) {
                    AddStorageRgPruned(static_cast<int64_t>(tz->rg_count()));
                }
            }
        }
    }
    return pruned;
}

bool TryGetExactTableRowCount(ClientContext &context, const NativePlan &plan,
                              idx_t &row_count) {
    if (!plan.scan || !plan.scan->bind_data) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted) {
        return false;
    }
    auto &duck_table = bind.table.Cast<DuckTableEntry>();
    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, duck_table)) {
        if (LocalStorage::Get(DuckTransaction::Get(context, duck_table.catalog))
                .Find(duck_table.GetStorage())) {
            return false;
        }
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
        if (tz->rg_count() > 0u) {
            AddStorageRgPruned(static_cast<int64_t>(tz->rg_count()));
        }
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
    for (const auto &partition : storage.GetPartitionStats(context)) {
        if (partition.count_type != CountType::COUNT_EXACT) {
            return false;
        }
        exact_rows += partition.count;
    }
    if (exact_rows != storage.GetTotalRows()) {
        return false;
    }
    row_count = exact_rows;
    return true;
}

bool TryGetUngroupedMinMaxStorageValues(ClientContext &context,
                                        const NativePlan &plan,
                                        vector<Value> &values) {
    values.clear();
    if (plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN ||
        !plan.scan || !plan.scan->bind_data ||
        !plan.scan->projection_ids.empty() ||
        plan.aggregates.empty() || plan.types.empty() ||
        plan.aggregate_output_indices.size() != plan.types.size() ||
        ScanFiltersPushed(plan) || plan.filter_program ||
        !plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        !plan.string_filters.empty() || !plan.string_transforms.empty() ||
        plan.string_case || !plan.expression_instructions.empty() ||
        !plan.expression_outputs.empty() || plan.expression_program ||
        plan.fused_expression_program ||
        !plan.ungrouped_affine_outputs.empty() ||
        !plan.varchar_dictionary_requests.empty()) {
        return false;
    }

    for (idx_t aggregate_index = 0; aggregate_index < plan.aggregates.size();
         ++aggregate_index) {
        const auto &aggregate = plan.aggregates[aggregate_index];
        if (aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR &&
            aggregate.result_type == LogicalType::BIGINT &&
            !aggregate.string_distinct && !aggregate.decimal_product_sum) {
            continue;
        }
        if ((aggregate.backend_spec.kind != TQEX_AGGREGATE_KIND_MIN &&
             aggregate.backend_spec.kind != TQEX_AGGREGATE_KIND_MAX) ||
            aggregate.backend_spec.input_index < 0 ||
            aggregate.string_distinct || aggregate.decimal_product_sum) {
            return false;
        }
        const auto aggregate_source =
            NumericCast<idx_t>(aggregate.backend_spec.input_index);
        if (aggregate_source >= plan.scan->column_ids.size() ||
            aggregate_source >= plan.scan->output_types.size() ||
            plan.scan->column_ids[aggregate_source].IsRowIdColumn() ||
            plan.scan->column_ids[aggregate_source].IsEmptyColumn() ||
            plan.scan->column_ids[aggregate_source].IsVirtualColumn() ||
            aggregate.input_type != plan.scan->output_types[aggregate_source] ||
            aggregate.result_type != aggregate.input_type) {
            return false;
        }
    }
    for (idx_t output = 0; output < plan.aggregate_output_indices.size();
         ++output) {
        if (plan.aggregate_output_indices[output] >= plan.aggregates.size() ||
            plan.types[output] !=
                plan.aggregates[plan.aggregate_output_indices[output]].result_type) {
            return false;
        }
    }

    idx_t row_count = 0;
    if (!TryGetExactTableRowCount(context, plan, row_count)) {
        values.clear();
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    values.resize(plan.types.size());
    if (row_count == 0) {
        for (idx_t output = 0; output < values.size(); ++output) {
            const auto &agg = plan.aggregates[plan.aggregate_output_indices[output]];
            if (agg.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                values[output] = Value::BIGINT(0);
            } else {
                values[output] = Value(plan.types[output]);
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
                case LogicalTypeId::BOOLEAN:
                    out_v = Value::BOOLEAN(uv != 0ULL);
                    return true;
                case LogicalTypeId::UTINYINT:
                    out_v = Value::UTINYINT(static_cast<uint8_t>(uv));
                    return true;
                case LogicalTypeId::USMALLINT:
                    out_v = Value::USMALLINT(static_cast<uint16_t>(uv));
                    return true;
                case LogicalTypeId::UINTEGER:
                    out_v = Value::UINTEGER(static_cast<uint32_t>(uv));
                    return true;
                case LogicalTypeId::UBIGINT:
                    out_v = Value::UBIGINT(uv);
                    return true;
                default:
                    return false;
                }
            }
            switch (lt.id()) {
            case LogicalTypeId::TINYINT:
                out_v = Value::TINYINT(static_cast<int8_t>(iv));
                return true;
            case LogicalTypeId::SMALLINT:
                out_v = Value::SMALLINT(static_cast<int16_t>(iv));
                return true;
            case LogicalTypeId::INTEGER:
                out_v = Value::INTEGER(static_cast<int32_t>(iv));
                return true;
            case LogicalTypeId::BIGINT:
                out_v = Value::BIGINT(iv);
                return true;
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
            case LogicalTypeId::TIMESTAMP_SEC: {
                const timestamp_sec_t ts(iv);
                out_v = Value::TIMESTAMPSEC(ts);
                return true;
            }
            case LogicalTypeId::TIMESTAMP_MS: {
                const timestamp_ms_t ts(iv);
                out_v = Value::TIMESTAMPMS(ts);
                return true;
            }
            case LogicalTypeId::TIMESTAMP_NS: {
                const timestamp_ns_t ts(iv);
                out_v = Value::TIMESTAMPNS(ts);
                return true;
            }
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
            default:
                return false;
            }
        };

        std::unordered_map<idx_t, std::pair<Value, Value> > tz_minmax_cache;
        const uint32_t num_rgs = tz->rg_count();
        for (idx_t output = 0; output < values.size(); ++output) {
            const auto aggregate_index = plan.aggregate_output_indices[output];
            const auto &aggregate = plan.aggregates[aggregate_index];
            if (aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                values[output] = Value::BIGINT(NumericCast<int64_t>(row_count));
                continue;
            }
            const auto col_src = NumericCast<idx_t>(aggregate.backend_spec.input_index);
            auto cache_it = tz_minmax_cache.find(col_src);
            if (cache_it == tz_minmax_cache.end()) {
                const idx_t raw_cidx = plan.scan->column_ids[col_src].GetPrimaryIndex();
                if (raw_cidx >= tz->num_cols()) {
                    values.clear();
                    return false;
                }
                const uint32_t cidx = static_cast<uint32_t>(raw_cidx);
                const TzdbColSchema &sc = tz->col_schema(cidx);
                if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.logical_type == TZDB_TYPE_HUGEINT) {
                    values.clear();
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
                        values.clear();
                        return false;
                    }
                    if (is_float) {
                        if (!zm.is_floating || !std::isfinite(zm.min_f64) ||
                            !std::isfinite(zm.max_f64) || zm.min_f64 > zm.max_f64) {
                            values.clear();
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
                            values.clear();
                            return false;
                        }
                        uint64_t rmn = 0ULL, rmx = 0ULL;
                        std::memcpy(&rmn, &zm.min_i64, 8u);
                        std::memcpy(&rmx, &zm.max_i64, 8u);
                        if (rmn > rmx) {
                            values.clear();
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
                            values.clear();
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
                        values.clear();
                        return false;
                    }
                }
                cache_it = tz_minmax_cache
                               .emplace(col_src,
                                        std::make_pair(std::move(min_val), std::move(max_val)))
                               .first;
            }
            const Value &stat_value = (aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_MIN)
                                          ? cache_it->second.first
                                          : cache_it->second.second;
            try {
                values[output] = stat_value.IsNull()
                                     ? Value(plan.types[output])
                                     : stat_value.DefaultCastAs(plan.types[output]);
            } catch (...) {
                values.clear();
                return false;
            }
        }
        return true;
    }

    std::unordered_map<idx_t, std::pair<Value, Value>> col_minmax_cache;
    for (idx_t output = 0; output < values.size(); ++output) {
        const auto aggregate_index = plan.aggregate_output_indices[output];
        const auto &aggregate = plan.aggregates[aggregate_index];
        if (aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            values[output] = Value::BIGINT(NumericCast<int64_t>(row_count));
            continue;
        }
        const auto col_src =
            NumericCast<idx_t>(aggregate.backend_spec.input_index);
        auto cache_it = col_minmax_cache.find(col_src);
        if (cache_it == col_minmax_cache.end()) {
            auto stats = table.GetStatistics(
                context, NumericCast<column_t>(
                             plan.scan->column_ids[col_src].GetPrimaryIndex()));
            if (!stats ||
                stats->GetStatsType() != StatisticsType::NUMERIC_STATS ||
                !stats->CanHaveNoNull() || !NumericStats::HasMinMax(*stats)) {
                values.clear();
                return false;
            }
            Value min_val;
            Value max_val;
            try {
                min_val = NumericStats::Min(*stats);
                max_val = NumericStats::Max(*stats);
            } catch (...) {
                values.clear();
                return false;
            }
            if (min_val.IsNull() || max_val.IsNull()) {
                values.clear();
                return false;
            }
            const LogicalTypeId col_type_id =
                plan.scan->output_types[col_src].id();
            if (col_type_id == LogicalTypeId::FLOAT ||
                col_type_id == LogicalTypeId::DOUBLE) {
                double min_d = 0.0;
                double max_d = 0.0;
                try {
                    if (col_type_id == LogicalTypeId::FLOAT) {
                        min_d = static_cast<double>(min_val.GetValue<float>());
                        max_d = static_cast<double>(max_val.GetValue<float>());
                    } else {
                        min_d = min_val.GetValue<double>();
                        max_d = max_val.GetValue<double>();
                    }
                } catch (...) {
                    values.clear();
                    return false;
                }
                if (!std::isfinite(min_d) || !std::isfinite(max_d) ||
                    min_d > max_d) {
                    values.clear();
                    return false;
                }
            } else {
                try {
                    if (min_val > max_val) {
                        values.clear();
                        return false;
                    }
                    if (col_type_id == LogicalTypeId::DATE) {
                        if (!Date::IsFinite(DateValue::Get(min_val)) ||
                            !Date::IsFinite(DateValue::Get(max_val))) {
                            values.clear();
                            return false;
                        }
                    } else if (col_type_id == LogicalTypeId::TIMESTAMP) {
                        if (!Timestamp::IsFinite(TimestampValue::Get(min_val)) ||
                            !Timestamp::IsFinite(TimestampValue::Get(max_val))) {
                            values.clear();
                            return false;
                        }
                    } else if (col_type_id == LogicalTypeId::TIMESTAMP_TZ) {
                        if (!Timestamp::IsFinite(TimestampTZValue::Get(min_val)) ||
                            !Timestamp::IsFinite(TimestampTZValue::Get(max_val))) {
                            values.clear();
                            return false;
                        }
                    }
                } catch (...) {
                    values.clear();
                    return false;
                }
            }
            cache_it = col_minmax_cache
                           .emplace(col_src, std::make_pair(std::move(min_val),
                                                            std::move(max_val)))
                           .first;
        }
        const Value &stat_value =
            aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_MIN
                ? cache_it->second.first
                : cache_it->second.second;
        try {
            values[output] = stat_value.DefaultCastAs(plan.types[output]);
        } catch (...) {
            values.clear();
            return false;
        }
    }
    return true;
}

bool ExactIntegralColumnDomain(
    ClientContext &context, const NativePlan &plan, idx_t source,
    int32_t expected_scalar_type, int64_t &minimum, int64_t &maximum,
    int32_t &nullable, string &reason) {
    if (!plan.scan || source >= plan.scan->output_types.size() ||
        source >= plan.scan->column_ids.size()) {
        reason = "STATS_SOURCE_OUT_OF_RANGE";
        return false;
    }
    const auto &column_id = plan.scan->column_ids[source];
    if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
        reason = "STATS_SOURCE_NOT_BASE_COLUMN";
        return false;
    }
    const auto &type = plan.scan->output_types[source];
    if ((expected_scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 &&
         type.InternalType() != PhysicalType::INT32) ||
        (expected_scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64 &&
         type.InternalType() != PhysicalType::INT64)) {
        reason = "STATS_PHYSICAL_TYPE_MISMATCH";
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    auto &table = bind.table.Cast<DuckTableEntry>();
    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, table)) {
        TableZoneMapSummary summary;
        if (!RowGroupPruner::ComputeTableZoneMapSummaryTzdb(
                *tz, column_id.GetPrimaryIndex(), type, summary) ||
            !summary.valid || !summary.has_minmax || !summary.can_have_no_null ||
            summary.min_val > summary.max_val) {
            reason = "STATS_NOT_EXACT_NUMERIC_DOMAIN";
            return false;
        }
        nullable = summary.can_have_null ? 1 : 0;
        minimum = summary.min_val;
        maximum = summary.max_val;
        return true;
    }
    auto stats = table.GetStatistics(
        context, NumericCast<column_t>(column_id.GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats) ||
        !stats->CanHaveNoNull()) {
        reason = "STATS_NOT_EXACT_NUMERIC_DOMAIN";
        return false;
    }
    nullable = stats->CanHaveNull() ? 1 : 0;
    const auto min_value = NumericStats::Min(*stats);
    const auto max_value = NumericStats::Max(*stats);
    try {
        if (expected_scalar_type ==
            TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32) {
            minimum = min_value.GetValue<int32_t>();
            maximum = max_value.GetValue<int32_t>();
        } else {
            minimum = min_value.GetValue<int64_t>();
            maximum = max_value.GetValue<int64_t>();
        }
    } catch (...) {
        reason = "STATS_VALUE_CONVERSION";
        return false;
    }
    if (minimum > maximum) {
        reason = "STATS_RANGE_INVALID";
        return false;
    }
    return true;
}

bool ExactIntegralColumnRange(
    ClientContext &context, const NativePlan &plan, idx_t source,
    int32_t expected_scalar_type, int64_t &minimum, int64_t &maximum,
    string &reason) {
    int32_t nullable = 0;
    if (!ExactIntegralColumnDomain(
            context, plan, source, expected_scalar_type, minimum, maximum,
            nullable, reason)) {
        return false;
    }
    if (nullable != 0) {
        reason = "STATS_NOT_EXACT_NONNULL";
        return false;
    }
    return true;
}

void RecordNumericFilterGraphProfile(const NativePlan &plan,
                                    TqexExecutionSourceState &state) {
    if (state.numeric_filter_graph_hits == 0) return;
    const auto all_hit = state.numeric_filter_graph_hits == state.numeric_filter_graph_attempts;
    state.hook_state_ref->RecordCudaGraph(
        plan.cuda_graph_policy, true, all_hit, all_hit, state.numeric_filter_graph_replays,
        all_hit ? "NUMERIC_FILTER_GRAPH_REPLAY" : "MIXED_NUMERIC_FILTER_GRAPH_REPLAY");
    if (state.resident_cache_entry) {
        idx_t bytes = state.resident_cache_entry->byte_size;
        for (const auto &cached : state.resident_cache_entry->batches) {
            if (cached.numeric_filter_graph) bytes += cached.numeric_filter_graph->Bytes();
        }
        state.hook_state_ref->RecordAggregateBatchCache(true, bytes);
    }
}

bool TryApplyResidentNumericFilterGraph(const NativePlan &plan,
                                       TqexExecutionSourceState &state,
                                       tqex_batch_state *batch,
                                       const vector<int32_t> &resident_slots,
                                       CachedResidentBatch *cached,
                                       bool publish_profile) {
    if (!cached || !state.resident_cache_hit || !state.resident_cache_entry ||
        cached->batch != batch || !plan.filter_program || plan.fused_expression_program ||
        plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        state.grouped_topn_pipeline_qualification.eligible) {
        return false;
    }
    // A cached input lease bounds all raw source storage. Repeated predicate
    // mappings conservatively repeat that bound, matching native alias charges.
    idx_t multiplicity = 1;
    for (auto source : plan.filter_input_indices) {
        if (source >= resident_slots.size()) return false;
        idx_t count = 0;
        for (auto other : plan.filter_input_indices) {
            if (other < resident_slots.size() && resident_slots[other] == resident_slots[source]) ++count;
        }
        multiplicity = std::max(multiplicity, count);
    }
    if (cached->byte_size > std::numeric_limits<idx_t>::max() / multiplicity) return false;
    ++state.numeric_filter_graph_attempts;
    const auto applied = TryApplyCachedNumericFilterGraph(
        plan, batch, resident_slots, cached->raw_column_count, cached->row_count,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(batch)), cached->byte_size * multiplicity,
        *state.varchar_dictionary_ledger, cached->numeric_filter_graph);
    if (applied) {
        ++state.numeric_filter_graph_hits;
        state.numeric_filter_graph_replays = std::max(
            state.numeric_filter_graph_replays, cached->numeric_filter_graph->replay_count);
    }
    if (publish_profile) RecordNumericFilterGraphProfile(plan, state);
    return applied;
}

void ApplyPreparedScalarPrograms(const NativePlan &plan,
                                 TqexExecutionSourceState &state,
                                 tqex_batch_state *batch,
                                 vector<int32_t> &resident_slots,
                                 CachedResidentBatch *cached,
                                 bool publish_filter_graph,
                                 bool apply_row_expressions) {
    if (!apply_row_expressions && plan.fused_expression_program) {
        throw InternalException("native prepared key producer cannot skip a fused predicate/expression program");
    }
    vector<int32_t> filter_slots;
    filter_slots.reserve(plan.filter_input_indices.size());
    for (auto index : plan.filter_input_indices) {
        if (index >= resident_slots.size() || resident_slots[index] < 0) {
            throw InternalException("native scalar program is missing filter input %llu", index);
        }
        filter_slots.push_back(resident_slots[index]);
    }

    vector<int32_t> expression_input_slots;
    if (apply_row_expressions) {
        expression_input_slots.reserve(plan.expression_input_indices.size());
        for (auto index : plan.expression_input_indices) {
            if (index >= resident_slots.size() || resident_slots[index] < 0) {
                throw InternalException("native scalar program is missing expression input %llu", index);
            }
            expression_input_slots.push_back(resident_slots[index]);
        }
    }

    if (plan.fused_expression_program) {
        auto output_slots = plan.aggregate_backend->ApplyFusedExpression(
            *plan.fused_expression_program, batch, filter_slots, expression_input_slots,
            plan.expression_output_indices.size());
        for (idx_t output = 0; output < output_slots.size(); ++output) {
            resident_slots[plan.expression_output_indices[output]] = output_slots[output];
        }
        return;
    }

    if (plan.filter_program && !TryApplyResidentNumericFilterGraph(
            plan, state, batch, resident_slots, cached, publish_filter_graph)) {
        plan.aggregate_backend->ApplyFilter(*plan.filter_program, batch, filter_slots);
    }
    // Pushed string predicates have already been executed by the table scan.
    // Re-running them would only repeat work and, when the raw column was
    // dropped above, would reference a slot that no longer exists.
    const auto apply_string_filters = !ScanFiltersPushed(plan);
    if (apply_string_filters &&
        plan.string_filter_programs.size() < plan.string_filters.size()) {
        state.EnsureDeferredProgramsPrepared(plan);
    }
    for (idx_t filter = 0;
         apply_string_filters && filter < plan.string_filter_programs.size();
         ++filter) {
        const auto &filter_spec = plan.string_filters[filter];
        const auto input_index = filter_spec.input_index;
        const auto *dictionary =
            CanApplyStringPredicateLut(filter_spec)
                ? state.WarmVarcharDictionaryRequest(input_index)
                : nullptr;
        if (dictionary) {
            (void)plan.aggregate_backend->ApplyStringFilterWithDictionary(
                *plan.string_filter_programs[filter],
                *dictionary->handle.Program(), batch,
                resident_slots[input_index],
                NativeVarcharPredicateLutCacheBytes());
        } else {
            plan.aggregate_backend->ApplyStringFilter(
                *plan.string_filter_programs[filter], batch,
                resident_slots[input_index]);
        }
    }
    if (plan.expression_program && apply_row_expressions) {
        auto output_slots = plan.aggregate_backend->ApplyExpression(
            *plan.expression_program, batch, expression_input_slots,
            plan.expression_output_indices.size());
        for (idx_t output = 0; output < output_slots.size(); ++output) {
            resident_slots[plan.expression_output_indices[output]] = output_slots[output];
        }
    }
}

void ApplyPreparedFiltersOnly(const NativePlan &plan,
                              TqexExecutionSourceState &state,
                              tqex_batch_state *batch,
                              vector<int32_t> &resident_slots,
                              CachedResidentBatch *cached,
                              bool publish_filter_graph) {
    // A required fused program owns both the predicate and date_trunc output;
    // execute it for the predicate side effect, then deliberately ignore its
    // derived slot. AUTO/OFF keep the filter program independent and avoid
    // materializing the minute column before the temporal one-shot.
    if (plan.fused_expression_program) {
        ApplyPreparedScalarPrograms(plan, state, batch, resident_slots, cached, publish_filter_graph);
        return;
    }
    if (!plan.string_filters.empty() ||
        !plan.string_filter_programs.empty()) {
        throw InternalException(
            "native temporal count-once predicate replay does not accept string filters");
    }
    vector<int32_t> filter_slots;
    filter_slots.reserve(plan.filter_input_indices.size());
    for (auto index : plan.filter_input_indices) {
        if (index >= resident_slots.size() || resident_slots[index] < 0) {
            throw InternalException(
                "native temporal count-once is missing filter input %llu",
                index);
        }
        filter_slots.push_back(resident_slots[index]);
    }
    if (plan.filter_program && !TryApplyResidentNumericFilterGraph(
            plan, state, batch, resident_slots, cached, publish_filter_graph)) {
        plan.aggregate_backend->ApplyFilter(
            *plan.filter_program, batch, filter_slots);
    }
}

int32_t GroupedFilterInt32Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_DATE) {
        return value.GetValue<date_t>().days;
    }
    return value.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>();
}

int64_t GroupedFilterInt64Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_TIMESTAMP) {
        return value.GetValue<timestamp_t>().value;
    }
    return value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
}

vector<tqex_filter_clause> BuildGroupedFilterClauses(const NativePlan &plan,
                                                     vector<NativeFilterClauseStorage> &storage) {
    vector<tqex_filter_clause> clauses(plan.filter_clauses.size());
    storage.resize(plan.filter_clauses.size());
    for (idx_t index = 0; index < plan.filter_clauses.size(); index++) {
        const auto &source = plan.filter_clauses[index];
        auto &target = clauses[index];
        auto &values = storage[index];
        target.kind = source.kind;
        target.column_index = source.column_index;
        target.compare_kind = source.compare_kind;
        target.scalar_type = source.scalar_type;
        target.left_index = source.left_index;
        target.right_index = source.right_index;
        if (source.kind == TQEX_FILTER_CLAUSE_COMPARE) {
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                values.int32_value = GroupedFilterInt32Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int32_value;
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                values.int64_value = GroupedFilterInt64Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int64_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                values.float32_value = source.scalar_value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
                target.scalar_value = &values.float32_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                values.float64_value = source.scalar_value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                target.scalar_value = &values.float64_value;
                break;
            default:
                throw InternalException("unsupported grouped native filter scalar type");
            }
        } else if (source.kind == TQEX_FILTER_CLAUSE_IN) {
            target.in_value_count = NumericCast<int64_t>(source.in_values.size());
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                for (auto &value : source.in_values) {
                    values.int32_values.push_back(GroupedFilterInt32Value(value, source.scalar_type));
                }
                target.in_values = values.int32_values.data();
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                for (auto &value : source.in_values) {
                    values.int64_values.push_back(GroupedFilterInt64Value(value, source.scalar_type));
                }
                target.in_values = values.int64_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                for (auto &value : source.in_values) {
                    values.float32_values.push_back(
                        value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>());
                }
                target.in_values = values.float32_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                for (auto &value : source.in_values) {
                    values.float64_values.push_back(
                        value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>());
                }
                target.in_values = values.float64_values.data();
                break;
            default:
                throw InternalException("unsupported grouped native IN filter scalar type");
            }
        }
    }
    return clauses;
}

ParallelChunkScan::ParallelChunkScan(ExecutionContext &context, const NativeScanSpec &scan,
 GlobalTableFunctionState *global_state,
 idx_t thread_count,
 LocalTableFunctionState *seed_local_state,
 bool own_raw_strings,
 const NativeOrderedSortKeySpec *prune_key,
 const Value *prune_bound, TableFilterSet *scan_filters,
 idx_t fold_slot, bool batch_filtered_strings,
 bool binary_nonempty_window)
 : context_(context), scan_(scan), global_state_(global_state),
 seed_local_state_(seed_local_state), scan_filters_(scan_filters ? scan_filters : scan.table_filters.get()), prune_key_(prune_key), prune_bound_(prune_bound ? *prune_bound : Value()) {
    fold_slot_ = fold_slot;
    binary_nonempty_window_ = binary_nonempty_window;
    bound_version_.store(prune_bound ? 1 : 0);
    if (!global_state_ || !scan_.function.function || thread_count < 2) {
        thread_count = 1;
    }
    own_strings_ = own_raw_strings &&
        std::any_of(scan_.output_types.begin(), scan_.output_types.end(),
                    [](const LogicalType &type) {
                        return type.id() == LogicalTypeId::VARCHAR;
                    });
    const bool has_varchar_output =
        std::any_of(scan_.output_types.begin(), scan_.output_types.end(),
                    [](const LogicalType &type) {
                        return type.id() == LogicalTypeId::VARCHAR;
                    });
    // Handing off one 2048-row block per scan call makes the consumer pay
    // a queue wakeup and a morsel append for every block. Numeric scans can
    // accumulate a larger batch locally and hand off 32K rows at a time.
    // The same batching is safe when every VARCHAR column is dictionary
    // coded or filter-only: the morsel never reads those raw vectors, so
    // the batch copies only the fixed-width columns and leaves the string
    // vectors empty. Raw-string scans keep their zero-copy hand-off.
    // This batching lets selective filtered grouped scans use the parallel
    // schedule without losing to the serial path, and removes the same
    // per-block cost from ordered scans and dictionary-coded grouping.
    batch_mode_ = !own_strings_;
    batch_strings_ = own_strings_ && batch_filtered_strings && !prune_key_ && fold_slot_ == DConstants::INVALID_INDEX;
    skip_batch_varchar_ = has_varchar_output;
    for (idx_t index = 0; index < thread_count + 2; index++) {
        auto chunk = make_uniq<DataChunk>();
        chunk->Initialize(context_.client, scan_.output_types);
        free_chunks_.push_back(std::move(chunk));
    }
    active_workers_ = thread_count;
    workers_.reserve(thread_count);
    for (idx_t index = 0; index < thread_count; index++) {
        const bool use_seed = index == 0 && seed_local_state_ != nullptr;
        workers_.emplace_back([this, use_seed]() { Worker(use_seed); });
    }
}

ParallelChunkScan::~ParallelChunkScan() {
    {
        std::lock_guard<std::mutex> guard(mutex_);
        stop_ = true;
    }
    cv_free_.notify_all();
    cv_ready_.notify_all();
    for (auto &worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void ParallelChunkScan::PublishBound(const Value &value) {
    if (value.IsNull()) return;
    std::lock_guard<std::mutex> guard(bound_mutex_);
    prune_bound_ = value;
    bound_version_.fetch_add(1, std::memory_order_release);
}

DataChunk *ParallelChunkScan::Next() {
    if (current_) {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            free_chunks_.push_back(std::move(current_));
        }
        cv_free_.notify_one();
    }
    std::unique_lock<std::mutex> guard(mutex_);
    cv_ready_.wait(guard, [this]() {
        return error_ || !ready_chunks_.empty() || active_workers_ == 0;
    });
    if (error_) {
        std::rethrow_exception(error_);
    }
    if (ready_chunks_.empty()) {
        return nullptr;
    }
    current_ = std::move(ready_chunks_.front());
    ready_chunks_.pop_front();
    return current_.get();
}

void ParallelChunkScan::AppendBatchChunk(DataChunk &batch, DataChunk &source) {
    const auto old_size = batch.size();
    const auto new_size = old_size + source.size();
    if (new_size > batch.GetCapacity()) {
        throw InternalException(
            "native parallel scan batch exceeds its capacity");
    }
    for (idx_t column = 0; column < batch.ColumnCount(); ++column) {
        if (skip_batch_varchar_ &&
            batch.data[column].GetType().id() ==
                LogicalTypeId::VARCHAR) {
            continue;
        }
        VectorOperations::Copy(source.data[column], batch.data[column],
                               source.size(), 0, old_size);
    }
    batch.SetCardinality(new_size);
}

void ParallelChunkScan::WorkerBatch(LocalTableFunctionState *local_state) {
    DataChunk scanned;
    scanned.Initialize(context_.client, scan_.output_types);
    const auto target_rows = prune_key_ ? idx_t(32) : BATCH_TARGET_ROWS;
    const auto capacity = prune_key_ ? target_rows + STANDARD_VECTOR_SIZE : BATCH_CAPACITY;
    auto make_batch = [&]() {
        auto batch = make_uniq<DataChunk>();
        batch->Initialize(context_.client, scan_.output_types);
        batch->SetCapacity(capacity);
        for (auto &column : batch->data) {
            if (skip_batch_varchar_ &&
                column.GetType().id() == LogicalTypeId::VARCHAR) {
                continue;
            }
            column.Resize(0, capacity);
        }
        return batch;
    };
    auto batch = make_batch();
    auto flush = [&]() {
        if (batch->size() == 0) {
            return;
        }
        bool wake = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            wake = ready_chunks_.empty();
            ready_chunks_.push_back(std::move(batch));
        }
        if (wake) {
            cv_ready_.notify_one();
        }
        batch = make_batch();
    };
    while (true) {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            if (stop_) {
                return;
            }
        }
        scanned.Reset();
        TableFunctionInput input(scan_.bind_data.get(), local_state,
                                 global_state_);
        scan_.function.function(context_.client, input, scanned);
        if (scanned.size() == 0) {
            break;
        }
        AppendBatchChunk(*batch, scanned);
        // With query-local Top-N feedback, a full batch can arrive too
        // late to prune the remaining row groups of a selective scan.
        if (batch->size() >= target_rows) {
            flush();
        }
    }
    flush();
    {
        std::lock_guard<std::mutex> guard(mutex_);
        active_workers_--;
    }
    cv_ready_.notify_all();
}

void ParallelChunkScan::Worker(bool use_seed) {
    unique_ptr<LocalTableFunctionState> owned_local_state;
    LocalTableFunctionState *local_state =
        use_seed ? seed_local_state_ : nullptr;
    try {
        if (!local_state && scan_.function.init_local) {
            TableFunctionInitInput input(
                scan_.bind_data.get(), scan_.column_ids,
                scan_.projection_ids, scan_filters_);
            owned_local_state =
                scan_.function.init_local(context_, input, global_state_);
            local_state = owned_local_state.get();
        }
        DataChunk scratch;
        unique_ptr<Vector> bound;
        string binary_bound_storage;
        string_t binary_bound;
        idx_t seen_bound = 0;
        SelectionVector keep(prune_key_ || fold_slot_ != DConstants::INVALID_INDEX ? STANDARD_VECTOR_SIZE : 0);
        if (own_strings_) {
            scratch.Initialize(context_.client, scan_.output_types);
        }
        if (batch_mode_) {
            WorkerBatch(local_state);
            return;
        }
        bool pending = false, exhausted = false;
        idx_t pending_bytes = 0;
        while (true) {
            unique_ptr<DataChunk> chunk;
            {
                std::unique_lock<std::mutex> guard(mutex_);
                cv_free_.wait(guard, [this]() {
                    return stop_ || !free_chunks_.empty();
                });
                if (stop_) {
                    return;
                }
                chunk = std::move(free_chunks_.front());
                free_chunks_.pop_front();
            }
            chunk->Reset();
            TableFunctionInput input(scan_.bind_data.get(),
                                     local_state, global_state_);
            // VARCHAR vectors usually reference storage pages (or another
            // scan-owned buffer) that the local state may recycle as soon
            // as this call returns. Copy those payloads into the handed-off
            // chunk so the consumer always sees immutable bytes. Numeric
            // scans keep the zero-copy path.
            //
            // This guards parallel raw-string transforms (e.g.
            // AVG(length(col)) and URL host extraction): without copying
            // scan-owned string buffers, recycled buffers corrupt averages
            // while leaving COUNT(*) intact. `own_raw_strings` stays false
            // for dictionary-coded or filter-only VARCHAR columns so those
            // queries keep the zero-copy path.
            DataChunk *scanned = chunk.get();
            if (batch_strings_) {
                constexpr idx_t byte_limit = 2 * 1024 * 1024;
                idx_t bytes = 0;
                while (!exhausted && chunk->size() < STANDARD_VECTOR_SIZE && bytes < byte_limit) {
                    if (!pending) {
                        scratch.Reset();
                        scan_.function.function(context_.client, input, scratch);
                        if (!scratch.size()) { exhausted = true; break; }
                        pending_bytes = 0;
                        for (auto &column : scratch.data) {
                            if (column.GetType().id() != LogicalTypeId::VARCHAR) continue;
                            UnifiedVectorFormat fmt;
                            column.ToUnifiedFormat(scratch.size(), fmt);
                            const auto strings = UnifiedVectorFormat::GetData<string_t>(fmt);
                            for (idx_t i = 0; i < scratch.size(); ++i) {
                                const auto row = fmt.sel->get_index(i);
                                if (fmt.validity.RowIsValid(row)) pending_bytes += strings[row].GetSize();
                            }
                        }
                    }
                    // Keep the scan vector live until its contents have been copied.
                    pending = true;
                    if (chunk->size() && (chunk->size() + scratch.size() > STANDARD_VECTOR_SIZE ||
                        bytes + pending_bytes > byte_limit)) break;
                    chunk->Append(scratch);
                    bytes += pending_bytes;
                    pending = false;
                }
            } else if (own_strings_) {
                for (;;) {
                    scratch.Reset();
                    scan_.function.function(context_.client, input, scratch);
                    if (!scratch.size()) break;
                    if (prune_key_ && bound_version_.load(std::memory_order_acquire) != seen_bound) {
                        std::lock_guard<std::mutex> lock(bound_mutex_);
                        if (binary_nonempty_window_) {
                            binary_bound_storage = StringValue::Get(prune_bound_);
                            binary_bound = string_t(binary_bound_storage.data(), binary_bound_storage.size());
                        } else {
                            bound = make_uniq<Vector>(prune_bound_);
                        }
                        seen_bound = bound_version_.load(std::memory_order_relaxed);
                    }
                    if (binary_nonempty_window_) {
                        const auto selected = SelectNonemptyPrefix(scratch, seen_bound ? &binary_bound : nullptr, keep);
                        if (!selected) continue;
                        scratch.Copy(*chunk, keep, selected);
                        break;
                    }
                    if (!bound) {
                        if (fold_slot_ != DConstants::INVALID_INDEX)
                            FoldRepeatedString(scratch, fold_slot_, keep);
                        scratch.Copy(*chunk);
                        break;
                    }
                    auto &key = scratch.data[prune_key_->source_index];
                    const auto n = prune_key_->order_type
                        ? VectorOperations::GreaterThanEquals(key, *bound, nullptr, scratch.size(), &keep, nullptr)
                        : VectorOperations::LessThanEquals(key, *bound, nullptr, scratch.size(), &keep, nullptr);
                    if (n) {
                        scratch.Copy(*chunk, keep, n);
                        break;
                    }
                }
                scanned = &scratch;
            } else {
                scan_.function.function(context_.client, input, *chunk);
                scanned = chunk.get();
            }
            if (scanned->size() == 0) {
                {
                    std::lock_guard<std::mutex> guard(mutex_);
                    free_chunks_.push_back(std::move(chunk));
                    active_workers_--;
                }
                cv_ready_.notify_all();
                return;
            }
            {
                std::lock_guard<std::mutex> guard(mutex_);
                // Waking the consumer for every 2048-row block costs a
                // syscall and a context switch per block. When the scan
                // outruns the consumer the queue is usually non-empty, so
                // only the empty->non-empty transition needs a wakeup; the
                // consumer drains the queue without sleeping in between.
                const bool was_empty = ready_chunks_.empty();
                ready_chunks_.push_back(std::move(chunk));
                if (!was_empty) {
                    continue;
                }
            }
            cv_ready_.notify_one();
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            if (!error_) {
                error_ = std::current_exception();
            }
            stop_ = true;
            active_workers_--;
        }
        cv_free_.notify_all();
        cv_ready_.notify_all();
    }
}

NativeScanMorsel::NativeScanMorsel(const NativePlan &plan_p,
 const TqexExecutionSourceState &state, bool keep_binary_window_raw)
 : plan(plan_p), row_count(0),
 target_rows(ResidentUngroupedScanTargetRows(plan)),
 keep_binary_window_raw(keep_binary_window_raw),
 columns(plan.scan->output_types.size()),
 omit_raw_varchar(plan.scan->output_types.size(), false) {
    for (auto &aggregate : plan.aggregates) {
        if (aggregate.backend_spec.input_index >= 0 &&
            NumericCast<idx_t>(aggregate.backend_spec.input_index) < columns.size()) {
            const auto index = NumericCast<idx_t>(aggregate.backend_spec.input_index);
            columns[index].Initialize(plan.scan->output_types[index].id(),
                                      aggregate.string_distinct
                                          ? TQEX_BATCH_SCALAR_STRING
                                          : aggregate.backend_spec.scalar_type);
        }
        if (aggregate.decimal_product_sum) {
            D_ASSERT(aggregate.decimal_rhs_input_index >= 0);
            const auto rhs_index =
                NumericCast<idx_t>(aggregate.decimal_rhs_input_index);
            D_ASSERT(rhs_index < columns.size());
            columns[rhs_index].Initialize(plan.scan->output_types[rhs_index].id(),
                                          TQEX_BATCH_SCALAR_INT64);
        }
    }
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        D_ASSERT(plan.linear_input_index < columns.size());
        int32_t batch_scalar_type = 0;
        if (plan.linear_input_scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT32) {
            batch_scalar_type = TQEX_BATCH_SCALAR_INT32;
        } else if (plan.linear_input_scalar_type ==
                   TQEX_LINEAR_AGGREGATE_SCALAR_INT64) {
            batch_scalar_type = TQEX_BATCH_SCALAR_INT64;
        } else {
            throw InternalException("unsupported linear aggregate input scalar type");
        }
        columns[plan.linear_input_index].Initialize(
            plan.scan->output_types[plan.linear_input_index].id(), batch_scalar_type);
    }
    if (plan.kind == NativePlanKind::FILTERED_SCAN) {
        D_ASSERT(plan.filtered_output_sources.size() == plan.types.size());
        for (idx_t output_index = 0; output_index < plan.filtered_output_sources.size();
             output_index++) {
            const auto scan_index = plan.filtered_output_sources[output_index];
            D_ASSERT(scan_index < columns.size());
            columns[scan_index].Initialize(
                plan.scan->output_types[scan_index].id(),
                BatchScalarTypeForLogical(plan.scan->output_types[scan_index]));
        }
    } else if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
        for (auto &key : plan.ordered_sort_keys) {
            D_ASSERT(key.source_index < columns.size());
            columns[key.source_index].Initialize(
                plan.scan->output_types[key.source_index].id(),
                BatchScalarTypeForLogical(plan.scan->output_types[key.source_index]));
        }
        for (auto output_index : plan.ordered_output_sources) {
            D_ASSERT(output_index < columns.size());
            columns[output_index].Initialize(
                plan.scan->output_types[output_index].id(),
                BatchScalarTypeForLogical(plan.scan->output_types[output_index]));
        }
    }
    for (const auto &request : plan.varchar_dictionary_requests) {
        if (request.scan_kind !=
                NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
            request.output_source >= columns.size() ||
            request.rowid_source >= columns.size()) {
            throw InternalException(
                "resident VARCHAR dictionary primary scan request is invalid");
        }
        columns[request.output_source].Initialize(
            LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
        columns[request.rowid_source].Initialize(
            LogicalTypeId::BIGINT, TQEX_BATCH_SCALAR_INT64);
    }
    for (idx_t input = 0; input < plan.filter_input_indices.size(); input++) {
        const auto index = plan.filter_input_indices[input];
        columns[index].Initialize(plan.scan->output_types[index].id(),
                                  plan.filter_input_scalar_types[input]);
    }
    for (idx_t input = 0; input < plan.expression_input_indices.size(); input++) {
        const auto index = plan.expression_input_indices[input];
        columns[index].Initialize(plan.scan->output_types[index].id(),
                                  plan.expression_input_scalar_types[input]);
    }
    for (auto &string_filter : plan.string_filters) {
        columns[string_filter.input_index].Initialize(LogicalTypeId::VARCHAR,
                                                      TQEX_BATCH_SCALAR_STRING);
    }
    for (const auto &request : plan.varchar_dictionary_requests) {
        if (!keep_binary_window_raw && state.CanOmitVarcharRaw(plan, request)) {
            omit_raw_varchar[request.output_source] = true;
        }
    }
    OmitPushedStringFilterOnlyColumns(plan, columns, omit_raw_varchar);
    if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
        plan.aggregate_backend.Metadata()->DeviceIndex() >= 0 &&
        !plan.varchar_dictionary_requests.empty()) {
        bool raw_strings = false;
        for (idx_t column = 0; column < columns.size(); ++column) {
            raw_strings |= columns[column].Active() &&
                columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING &&
                !omit_raw_varchar[column];
        }
        if (!raw_strings) {
            target_rows = NATIVE_SCAN_MORSEL_ROWS;
        }
    }
}

void NativeScanMorsel::Append(DataChunk &chunk) {
    for (idx_t column = 0; column < columns.size(); column++) {
        if (columns[column].Active() && !omit_raw_varchar[column]) {
            columns[column].Append(chunk.data[column], chunk.size());
        }
    }
    row_count += chunk.size();
}

Value NativeScanMorsel::ValueAt(idx_t column, idx_t row) const {
    D_ASSERT(column < columns.size());
    return columns[column].ValueAt(row, plan.scan->output_types[column]);
}

bool NativeScanMorsel::WouldExceedStringBudget(DataChunk &chunk) const {
    idx_t current_bytes = 0;
    idx_t incoming_bytes = 0;
    for (idx_t column = 0; column < columns.size(); column++) {
        if (!columns[column].Active() ||
            omit_raw_varchar[column] ||
            columns[column].ScalarType() != TQEX_BATCH_SCALAR_STRING) {
            continue;
        }
        current_bytes += columns[column].StringByteSize();
        UnifiedVectorFormat format;
        chunk.data[column].ToUnifiedFormat(chunk.size(), format);
        const auto strings = reinterpret_cast<const string_t *>(format.data);
        for (idx_t row = 0; row < chunk.size(); row++) {
            const auto source_index = format.sel->get_index(row);
            if (format.validity.RowIsValid(source_index)) {
                incoming_bytes += strings[source_index].GetSize();
            }
        }
    }
    if (incoming_bytes > NATIVE_STRING_MORSEL_BYTES) {
        throw OutOfMemoryException(
            "one DuckDB scan chunk contains %llu bytes of required strings, above the %llu-byte native morsel cap",
            incoming_bytes, NATIVE_STRING_MORSEL_BYTES);
    }
    return current_bytes + incoming_bytes > NATIVE_STRING_MORSEL_BYTES;
}

bool NativeScanMorsel::Full() const {
    return row_count >= target_rows;
}

bool NativeScanMorsel::Empty() const {
    return row_count == 0;
}

bool NativeScanMorsel::RequiresRawStrings() const {
    for (idx_t column = 0; column < columns.size(); column++) {
        if (columns[column].Active() && !omit_raw_varchar[column] &&
            columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
            return true;
        }
    }
    return false;
}

namespace {

// Evaluates plan.filter_clauses directly on host column buffers when zero-LibTorch planning
// deferred filter_program creation for a fast path that declined (e.g. >2048 matches in
// TryGpuPointSelect). Uses exact 3-valued SQL logic (0=FALSE, 1=TRUE, 2=UNKNOWN).
struct HostDeferredClause {
    int32_t kind = 0;
    idx_t scan_col = 0;
    int32_t compare_kind = 0;
    int32_t scalar_type = 0;
    int64_t i64_val = 0;
    double f64_val = 0.0;
    bool val_is_null = false;
    vector<int64_t> i64_in;
    vector<double> f64_in;
    bool in_has_null = false;
    int32_t left_index = -1;
    int32_t right_index = -1;
};

bool ExtractHostClauseScalar(const Value &v, int32_t scalar_type, int64_t &out_i64,
                             double &out_f64, bool &out_null) {
    if (v.IsNull()) {
        out_null = true;
        return true;
    }
    out_null = false;
    switch (scalar_type) {
    case TQEX_FILTER_SCALAR_INT32:
        out_i64 = v.GetValue<int32_t>();
        return true;
    case TQEX_FILTER_SCALAR_DATE:
        out_i64 = v.GetValue<date_t>().days;
        return true;
    case TQEX_FILTER_SCALAR_INT64:
        out_i64 = v.GetValue<int64_t>();
        return true;
    case TQEX_FILTER_SCALAR_TIMESTAMP:
        out_i64 = v.GetValue<timestamp_t>().value;
        return true;
    case TQEX_FILTER_SCALAR_FLOAT32:
        out_f64 = static_cast<double>(v.GetValue<float>());
        return true;
    case TQEX_FILTER_SCALAR_FLOAT64:
        out_f64 = v.GetValue<double>();
        return true;
    default:
        return false;
    }
}

uint8_t EvalHostDeferredClauseRow(const vector<HostDeferredClause> &clauses, int32_t idx,
                                  const vector<NativeHostColumnBuffer> &columns, idx_t row) {
    if (idx < 0 || NumericCast<idx_t>(idx) >= clauses.size()) {
        return 0u;
    }
    const auto &c = clauses[NumericCast<idx_t>(idx)];
    if (c.kind == TQEX_FILTER_CLAUSE_AND) {
        const uint8_t l = EvalHostDeferredClauseRow(clauses, c.left_index, columns, row);
        if (l == 0u) {
            return 0u;
        }
        const uint8_t r = EvalHostDeferredClauseRow(clauses, c.right_index, columns, row);
        if (r == 0u) {
            return 0u;
        }
        return (l == 1u && r == 1u) ? 1u : 2u;
    }
    if (c.kind == TQEX_FILTER_CLAUSE_OR) {
        const uint8_t l = EvalHostDeferredClauseRow(clauses, c.left_index, columns, row);
        if (l == 1u) {
            return 1u;
        }
        const uint8_t r = EvalHostDeferredClauseRow(clauses, c.right_index, columns, row);
        if (r == 1u) {
            return 1u;
        }
        return (l == 0u && r == 0u) ? 0u : 2u;
    }
    const auto &col = columns[c.scan_col];
    const uint8_t *valid = col.Validity();
    const bool is_null = (valid != nullptr && valid[row] == 0u);
    if (c.kind == TQEX_FILTER_CLAUSE_IS_NULL) {
        return is_null ? 1u : 0u;
    }
    if (c.kind == TQEX_FILTER_CLAUSE_IS_NOT_NULL) {
        return is_null ? 0u : 1u;
    }
    if (is_null) {
        return 2u;
    }
    const bool is_float = (c.scalar_type == TQEX_FILTER_SCALAR_FLOAT32 ||
                           c.scalar_type == TQEX_FILTER_SCALAR_FLOAT64);
    int64_t iv = 0;
    double fv = 0.0;
    if (col.ScalarType() == TQEX_BATCH_SCALAR_INT32) {
        iv = static_cast<const int32_t *>(col.Data())[row];
        if (is_float) {
            fv = static_cast<double>(iv);
        }
    } else if (col.ScalarType() == TQEX_BATCH_SCALAR_INT64) {
        iv = static_cast<const int64_t *>(col.Data())[row];
        if (is_float) {
            fv = static_cast<double>(iv);
        }
    } else if (col.ScalarType() == TQEX_BATCH_SCALAR_FLOAT32) {
        fv = static_cast<double>(static_cast<const float *>(col.Data())[row]);
    } else if (col.ScalarType() == TQEX_BATCH_SCALAR_FLOAT64) {
        fv = static_cast<const double *>(col.Data())[row];
    } else {
        return 0u;
    }

    if (c.kind == TQEX_FILTER_CLAUSE_COMPARE) {
        if (c.val_is_null) {
            return 2u;
        }
        bool matched = false;
        if (!is_float) {
            switch (c.compare_kind) {
            case TQEX_FILTER_COMPARE_EQ: matched = (iv == c.i64_val); break;
            case TQEX_FILTER_COMPARE_NE: matched = (iv != c.i64_val); break;
            case TQEX_FILTER_COMPARE_LT: matched = (iv < c.i64_val); break;
            case TQEX_FILTER_COMPARE_LE: matched = (iv <= c.i64_val); break;
            case TQEX_FILTER_COMPARE_GT: matched = (iv > c.i64_val); break;
            case TQEX_FILTER_COMPARE_GE: matched = (iv >= c.i64_val); break;
            default: return 0u;
            }
        } else {
            switch (c.compare_kind) {
            case TQEX_FILTER_COMPARE_EQ: matched = (fv == c.f64_val); break;
            case TQEX_FILTER_COMPARE_NE: matched = (fv != c.f64_val); break;
            case TQEX_FILTER_COMPARE_LT: matched = (fv < c.f64_val); break;
            case TQEX_FILTER_COMPARE_LE: matched = (fv <= c.f64_val); break;
            case TQEX_FILTER_COMPARE_GT: matched = (fv > c.f64_val); break;
            case TQEX_FILTER_COMPARE_GE: matched = (fv >= c.f64_val); break;
            default: return 0u;
            }
        }
        return matched ? 1u : 0u;
    }
    if (c.kind == TQEX_FILTER_CLAUSE_IN) {
        if (!is_float) {
            for (size_t i = 0; i < c.i64_in.size(); ++i) {
                if (iv == c.i64_in[i]) {
                    return 1u;
                }
            }
        } else {
            for (size_t i = 0; i < c.f64_in.size(); ++i) {
                if (fv == c.f64_in[i]) {
                    return 1u;
                }
            }
        }
        return c.in_has_null ? 2u : 0u;
    }
    return 0u;
}

void FilterDeferredClausesOnHost(const NativePlan &plan,
                                 const vector<NativeHostColumnBuffer> &columns,
                                 vector<int64_t> &selected_rows) {
    if (plan.filter_clauses.empty() || plan.filter_program || plan.fused_expression_program ||
        plan.filter_root_index < 0 || selected_rows.empty()) {
        return;
    }
    vector<HostDeferredClause> prepared(plan.filter_clauses.size());
    for (size_t i = 0; i < plan.filter_clauses.size(); ++i) {
        const auto &src = plan.filter_clauses[i];
        auto &dst = prepared[i];
        dst.kind = src.kind;
        dst.compare_kind = src.compare_kind;
        dst.scalar_type = src.scalar_type;
        dst.left_index = src.left_index;
        dst.right_index = src.right_index;
        if (src.kind != TQEX_FILTER_CLAUSE_AND && src.kind != TQEX_FILTER_CLAUSE_OR) {
            if (src.column_index < 0 ||
                NumericCast<idx_t>(src.column_index) >= plan.filter_input_indices.size()) {
                throw InternalException("deferred host filter clause column index out of range");
            }
            dst.scan_col = plan.filter_input_indices[NumericCast<idx_t>(src.column_index)];
            if (dst.scan_col >= columns.size()) {
                throw InternalException("deferred host filter scan column out of range");
            }
        }
        if (src.kind == TQEX_FILTER_CLAUSE_COMPARE) {
            if (!ExtractHostClauseScalar(src.scalar_value, src.scalar_type, dst.i64_val,
                                         dst.f64_val, dst.val_is_null)) {
                throw InternalException("unsupported scalar type in deferred host filter clause");
            }
        } else if (src.kind == TQEX_FILTER_CLAUSE_IN) {
            for (size_t k = 0; k < src.in_values.size(); ++k) {
                int64_t iv = 0;
                double fv = 0.0;
                bool is_n = false;
                if (!ExtractHostClauseScalar(src.in_values[k], src.scalar_type, iv, fv, is_n)) {
                    throw InternalException("unsupported IN scalar type in deferred host filter");
                }
                if (is_n) {
                    dst.in_has_null = true;
                } else if (src.scalar_type == TQEX_FILTER_SCALAR_FLOAT32 ||
                           src.scalar_type == TQEX_FILTER_SCALAR_FLOAT64) {
                    dst.f64_in.push_back(fv);
                } else {
                    dst.i64_in.push_back(iv);
                }
            }
        }
    }
    vector<int64_t> filtered;
    filtered.reserve(selected_rows.size());
    for (size_t i = 0; i < selected_rows.size(); ++i) {
        const idx_t row = NumericCast<idx_t>(selected_rows[i]);
        if (EvalHostDeferredClauseRow(prepared, plan.filter_root_index, columns, row) == 1u) {
            filtered.push_back(selected_rows[i]);
        }
    }
    selected_rows.swap(filtered);
}

} // namespace

void NativeScanMorsel::Flush(TqexExecutionSourceState &state) {
    if (Empty()) {
        return;
    }
    NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
    vector<int32_t> resident_slots(plan.runtime_input_count, -1);
    int32_t raw_column_count = 0;
    for (idx_t column = 0; column < columns.size(); column++) {
        if (columns[column].Active() && !omit_raw_varchar[column]) {
            if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                resident_slots[column] = plan.aggregate_backend->AddBatchStringColumn(
                    resident_batch.Get(), columns[column].StringOffsets(),
                    columns[column].StringBytes(), columns[column].StringByteLength(),
                    columns[column].Validity(), nullptr);
            } else {
                resident_slots[column] = plan.aggregate_backend->AddBatchColumn(
                    resident_batch.Get(), columns[column].Data(), columns[column].ScalarType(),
                    columns[column].Validity());
            }
            raw_column_count = std::max<int32_t>(
                raw_column_count, resident_slots[column] + 1);
        }
    }
    vector<int64_t> dictionary_string_bytes;
    dictionary_string_bytes.reserve(
        plan.varchar_dictionary_requests.size());
    for (const auto &request : plan.varchar_dictionary_requests) {
        dictionary_string_bytes.push_back(NumericCast<int64_t>(
            omit_raw_varchar[request.output_source]
                ? 0
                : columns[request.output_source].StringByteSize()));
    }
    idx_t dictionary_batch_bytes = row_count;
    for (idx_t column = 0; column < columns.size(); ++column) {
        if (columns[column].Active() && !omit_raw_varchar[column]) {
            dictionary_batch_bytes += columns[column].ResidentByteSize();
        }
    }
    bool dictionary_full_range_cache_backed = false;
    auto dictionary_live_reservations =
        state.PrepareVarcharDictionaryBatch(
            plan, resident_batch.Get(), resident_slots,
            NumericCast<int64_t>(row_count), dictionary_string_bytes,
            dictionary_batch_bytes, &dictionary_full_range_cache_backed);
    (void)dictionary_live_reservations;
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.linear_filter_fusion_selected) {
        D_ASSERT(state.linear_aggregate_program);
        plan.aggregate_backend->UpdateFilteredLinearFromBatch(
            *state.linear_aggregate_program, resident_batch.Get(),
            resident_slots[plan.linear_input_index]);
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
        return;
    }
    ApplyPreparedScalarPrograms(
        plan, state, resident_batch.Get(), resident_slots);
    if (plan.kind == NativePlanKind::FILTERED_SCAN) {
        auto selected_rows =
            plan.aggregate_backend->ExportBatchSelection(resident_batch.Get());
        FilterDeferredClausesOnHost(plan, columns, selected_rows);
        D_ASSERT(state.filtered_output_columns.size() ==
                 plan.filtered_output_sources.size());
        for (auto row_index : selected_rows) {
            const auto row = NumericCast<idx_t>(row_index);
            for (idx_t output_index = 0;
                 output_index < plan.filtered_output_sources.size(); output_index++) {
                const auto scan_index = plan.filtered_output_sources[output_index];
                state.filtered_output_columns[output_index].push_back(
                    columns[scan_index].ValueAt(row, plan.types[output_index]));
            }
        }
        if (state.resident_cache_build && CanUseFilteredResidentCache(plan) &&
            state.AdoptResidentBatch(
                resident_batch.Get(), std::move(resident_slots),
                dictionary_batch_bytes * 2, raw_column_count,
                NumericCast<int64_t>(row_count))) {
            resident_batch.Release();
            // Retain raw host values for selected-row export; predicates
            // and their result selections are recomputed on every replay.
            state.resident_cache_entry->batches.back().ordered_host_columns =
                make_shared_ptr<vector<NativeHostColumnBuffer>>(columns);
        }
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
        return;
    }
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        D_ASSERT(state.linear_aggregate_program);
        plan.aggregate_backend->UpdateLinearFromBatch(
            *state.linear_aggregate_program, resident_batch.Get(),
            resident_slots[plan.linear_input_index]);
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
        return;
    }
    state.UpdateUngroupedAggregates(
        plan, resident_batch.Get(), resident_slots);
    idx_t resident_byte_size = row_count;
    for (idx_t column = 0; column < columns.size(); ++column) {
        if (columns[column].Active() && !omit_raw_varchar[column]) {
            resident_byte_size += columns[column].ResidentByteSize();
        }
    }
    const bool resident_dictionary_hit =
        state.varchar_dictionary_hit_mode &&
        !state.varchar_dictionary_requests.empty();
    if ((state.CanAdoptResidentBatch(dictionary_full_range_cache_backed) ||
         resident_dictionary_hit) &&
        state.AdoptResidentBatch(resident_batch.Get(),
                                 std::move(resident_slots),
                                 resident_byte_size, raw_column_count,
                                 NumericCast<int64_t>(row_count))) {
        resident_batch.Release();
    }
    for (auto &column : columns) {
        column.Reset();
    }
    row_count = 0;
}

void NativeScanMorsel::FlushOrdered(TqexExecutionSourceState &state, Value *seed_bound) {
    if (Empty()) {
        return;
    }
    D_ASSERT(plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN);
    if (TryHostWindow(state, seed_bound)) return;
    NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
    vector<int32_t> resident_slots(plan.runtime_input_count, -1);
    for (idx_t column = 0; column < columns.size(); column++) {
        if (columns[column].Active() && !omit_raw_varchar[column]) {
            if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                resident_slots[column] = plan.aggregate_backend->AddBatchStringColumn(
                    resident_batch.Get(), columns[column].StringOffsets(),
                    columns[column].StringBytes(), columns[column].StringByteLength(),
                    columns[column].Validity(), nullptr);
            } else {
                resident_slots[column] = plan.aggregate_backend->AddBatchColumn(
                    resident_batch.Get(), columns[column].Data(), columns[column].ScalarType(),
                    columns[column].Validity());
            }
        }
    }
    vector<int64_t> dictionary_string_bytes;
    dictionary_string_bytes.reserve(
        plan.varchar_dictionary_requests.size());
    for (const auto &request : plan.varchar_dictionary_requests) {
        dictionary_string_bytes.push_back(NumericCast<int64_t>(
            omit_raw_varchar[request.output_source]
                ? 0
                : columns[request.output_source].StringByteSize()));
    }
    idx_t dictionary_batch_bytes = row_count;
    for (idx_t column = 0; column < columns.size(); ++column) {
        if (columns[column].Active() && !omit_raw_varchar[column]) {
            dictionary_batch_bytes += columns[column].ResidentByteSize();
        }
    }
    bool dictionary_full_range_cache_backed = false;
    auto dictionary_live_reservations =
        state.PrepareVarcharDictionaryBatch(
            plan, resident_batch.Get(), resident_slots,
            NumericCast<int64_t>(row_count), dictionary_string_bytes,
            dictionary_batch_bytes, &dictionary_full_range_cache_backed);
    (void)dictionary_live_reservations;
    int32_t raw_column_count = 0;
    for (auto slot : resident_slots) {
        raw_column_count = std::max(raw_column_count, slot + 1);
    }
    ApplyPreparedScalarPrograms(
        plan, state, resident_batch.Get(), resident_slots);

    if (CanUseOrderedPersistentTopN(plan)) {
        EnsureOrderedRowTopNProgram(plan, state, resident_slots);
        plan.aggregate_backend->UpdateRowTopN(
            *state.ordered_row_topn_program, resident_batch.Get());
        // Only retain immutable full-domain views. Their dictionary owners
        // and leases are pinned by the enclosing input-cache entry; this
        // reservation covers the selection and owned numeric input columns.
        if (state.resident_cache_build &&
            CanUseOrderedPersistentResidentCache(plan) &&
            dictionary_full_range_cache_backed &&
            dictionary_live_reservations.empty() &&
            state.AdoptResidentBatch(
                resident_batch.Get(), std::move(resident_slots),
                dictionary_batch_bytes, raw_column_count,
                NumericCast<int64_t>(row_count))) {
            state.resident_cache_entry->batches.back().dictionary_sidecars_retained = true;
            resident_batch.Release();
            if (state.resident_cache_entry->batches.size() == 1) {
                (void)TryPrepareRowTopNWindow(
                    plan, state.resident_cache_entry->batches.back(),
                    *state.varchar_dictionary_ledger);
            }
        }
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
        return;
    }

    vector<tqex_sort_batch_key_spec> sort_keys;
    sort_keys.reserve(plan.ordered_sort_keys.size());
    for (auto &key : plan.ordered_sort_keys) {
        if (key.source_index >= resident_slots.size() || resident_slots[key.source_index] < 0) {
            throw InternalException("native ordered scan sort key is not materialized");
        }
        sort_keys.push_back({resident_slots[key.source_index], SortScalarTypeForLogical(key.type),
                             key.order_type != 0 ? 1 : 0, key.null_order != 0 ? 1 : 0});
    }
    auto selected_rows =
        OrderedSortRowIndices(plan, resident_batch.Get(), sort_keys);
    for (auto row_index : selected_rows) {
        const auto row = NumericCast<idx_t>(row_index);
        for (idx_t index = 0; index < plan.ordered_sort_keys.size(); index++) {
            state.ordered_candidate_columns[index].AppendValue(
                ValueAt(plan.ordered_sort_keys[index].source_index, row));
        }
        for (idx_t output = 0; output < plan.ordered_output_sources.size(); output++) {
            const auto source_index = plan.ordered_output_sources[output];
            state.ordered_candidate_columns[plan.ordered_sort_keys.size() + output]
                .AppendValue(ValueAt(source_index, row));
        }
    }
    PruneOrderedCandidates(state, plan);
    ++state.ordered_candidate_runs;
    if (state.resident_cache_build && CanUseOrderedResidentCache(plan) &&
        (plan.varchar_dictionary_requests.empty() || dictionary_full_range_cache_backed) &&
        dictionary_live_reservations.empty()) {
        // Account for both GPU input and retained numeric host columns.
        // The dictionary views are already owned by the shared ledger.
        if (state.AdoptResidentBatch(resident_batch.Get(), std::move(resident_slots),
                dictionary_batch_bytes * 2, raw_column_count,
                NumericCast<int64_t>(row_count))) {
            resident_batch.Release();
            state.resident_cache_entry->batches.back().ordered_host_columns =
                make_shared_ptr<vector<NativeHostColumnBuffer>>(columns);
        }
    }

    for (auto &column : columns) {
        column.Reset();
    }
    row_count = 0;
}

bool NativeScanMorsel::CanUseHostWindow(const TqexExecutionSourceState &state) const {
    if ((!CanUseOrderedPersistentTopN(plan) && !CanUseLateFetchWindow(plan)) || !ScanFiltersPushed(plan) || state.resident_cache_hit ||
        state.resident_cache_build || plan.aggregate_backend.Metadata()->DeviceIndex()<0 ||
        (!keep_binary_window_raw && !state.CanReadRawVarchar(plan)) ||
        plan.filter_program || !plan.filter_clauses.empty() || plan.expression_program || plan.fused_expression_program ||
        (!plan.string_filters.empty() && !IsSingleBinaryNonemptyWindow(plan)) ||
        !plan.expression_instructions.empty() || plan.string_case || !plan.string_transforms.empty() ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size()>2 || OrderedWindowLimit(plan)>32)
        return false;
    for (const auto &key:plan.ordered_sort_keys) {
        const auto id=key.type.id();
        if (omit_raw_varchar[key.source_index] || (id!=LogicalTypeId::INTEGER && id!=LogicalTypeId::BIGINT &&
            id!=LogicalTypeId::TIMESTAMP && id!=LogicalTypeId::VARCHAR)) return false;
    }
    for (auto index:plan.ordered_output_sources) if (omit_raw_varchar[index]) return false;
    return plan.aggregate_backend.Metadata()->HostWindowAPI()!=nullptr;
}

bool NativeScanMorsel::TryHostWindow(TqexExecutionSourceState &state, Value *bound) {
    if (!CanUseHostWindow(state)) return false;
    plan.aggregate_backend.Wait();
    const auto api=plan.aggregate_backend.Metadata()->HostWindowAPI();
    const auto window=OrderedWindowLimit(plan);
    auto select=[&](const vector<NativeHostColumnBuffer> &inputs, idx_t n, bool merged) {
        tqex_host_window_key keys[2]{};
        for (idx_t i=0;i<plan.ordered_sort_keys.size();++i) {
            const auto &spec=plan.ordered_sort_keys[i]; const auto &col=inputs[merged?i:spec.source_index];
            const auto type=SortScalarTypeForLogical(spec.type);
            const bool str=type==TQEX_SORT_SCALAR_STRING;
            keys[i]={type,spec.order_type,spec.null_order,str?col.StringOffsets():col.Data(),col.Validity(),
                str?col.StringBytes():nullptr,str?col.StringByteLength():0};
        }
        vector<int64_t> rows(std::min(n,window)); char msg[256]{};
        if (api(keys,plan.ordered_sort_keys.size(),n,window,plan.aggregate_backend.Metadata()->DeviceIndex(),
            rows.data(),rows.size(),msg,sizeof(msg))) throw ExecutorException("ROCm host window failed: %s",msg);
        return rows;
    };
    auto append=[&](vector<NativeHostColumnBuffer> &target,const vector<NativeHostColumnBuffer> &inputs,
                     const vector<int64_t> &rows,bool merged) {
        for (idx_t i=0;i<target.size();++i) {
            const auto src=OrderedCandidateSourceIndex(plan,i);
            for (const auto row:rows) target[i].AppendValue(inputs[merged?i:src].ValueAt(row,plan.scan->output_types[src]));
        }
    };
    InitializeOrderedCandidateColumns(state,plan);
    const auto rows=select(columns,row_count,false);
    auto &candidates=state.ordered_candidate_columns;
    const auto prior=candidates.front().RowCount();
    append(candidates,columns,rows,false);
    if (prior) {
        const auto selected=select(candidates,prior+rows.size(),true);
        auto combined=std::move(candidates);
        candidates.clear();
        InitializeOrderedCandidateColumns(state,plan);
        append(candidates,combined,selected,true);
    }
    state.ordered_candidate_runs=1; // candidate columns always contain one merged sorted run
    if (bound && candidates.front().RowCount()==window)
        *bound=candidates.front().ValueAt(window-1,plan.ordered_sort_keys.front().type);
    for(auto &col:columns) col.Reset();
    row_count=0;
    return true;
}

SourceResultType ExecuteFilteredScanPath(ExecutionContext &context, DataChunk &chunk,
                                         OperatorSourceInput &input,
                                         const NativePlan *native_plan,
                                         TqexExecutionSourceState &state,
                                         const shared_ptr<TqexClientContextState> &hook_state) {
    if (state.filtered_scan_pruned_empty) {
        hook_state->RecordExecutionPath("fused", "storage_pruned_empty");
        state.filtered_scan_exhausted = true;
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    if (!state.tried_sparse_parallel_scan) {
        if (TryGpuPointSelect(context, *native_plan, state, chunk)) {
            hook_state->RecordExecutionPath("fused", "point_select_fixed");
            state.tried_sparse_parallel_scan = true;
            state.filtered_scan_exhausted = true;
            return SourceResultType::FINISHED;
        }
        state.tried_sparse_parallel_scan = true;
        if (TrySparseParallelScan(context, *native_plan, state)) {
            hook_state->RecordExecutionPath("fused", "streaming_sparse_filtered_scan");
            state.filtered_scan_exhausted = true;
        }
    }
    if (state.resident_cache_hit && !state.filtered_scan_exhausted) {
        for (auto &cached : state.resident_cache_entry->batches) {
            if (!cached.ordered_host_columns) {
                throw InternalException("filtered resident input has no host columns");
            }
            native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
            ApplyPreparedScalarPrograms(*native_plan, state, cached.batch,
                                        cached.resident_slots, &cached);
            auto selected =
                native_plan->aggregate_backend->ExportBatchSelection(cached.batch);
            FilterDeferredClausesOnHost(*native_plan, *cached.ordered_host_columns, selected);
            for (auto row : selected) {
                for (idx_t output = 0;
                     output < native_plan->filtered_output_sources.size(); ++output) {
                    const auto source = native_plan->filtered_output_sources[output];
                    state.filtered_output_columns[output].push_back(
                        (*cached.ordered_host_columns)[source].ValueAt(
                            NumericCast<idx_t>(row), native_plan->types[output]));
                }
            }
        }
        state.filtered_scan_exhausted = true;
    }
    auto pending_count = state.filtered_output_columns.empty()
                             ? idx_t(0)
                             : state.filtered_output_columns[0].size();
    while (state.filtered_output_offset >= pending_count &&
           !state.filtered_scan_exhausted) {
        for (auto &column : state.filtered_output_columns) {
            column.clear();
        }
        state.filtered_output_offset = 0;

        auto &local_state = input.local_state.Cast<TqexExecutionLocalSourceState>();
        const auto &scan = state.EffectivePrimaryScan(*native_plan->scan);
        DataChunk scan_chunk;
        scan_chunk.Initialize(context.client, scan.output_types);
        NativeScanMorsel morsel(*native_plan, state);
        while (!morsel.Full()) {
            scan_chunk.Reset();
            TableFunctionInput function_input(
                scan.bind_data.get(), local_state.scan_local_state.get(),
                state.scan_global_state.get());
            scan.function.function(context.client, function_input, scan_chunk);
            if (scan_chunk.size() == 0) {
                state.filtered_scan_exhausted = true;
                break;
            }
            if (morsel.WouldExceedStringBudget(scan_chunk)) {
                morsel.Flush(state);
            }
            morsel.Append(scan_chunk);
        }
        morsel.Flush(state);
        if (state.filtered_scan_exhausted) {
            state.CompleteResidentCacheBuild();
        }
        pending_count = state.filtered_output_columns.empty()
                            ? idx_t(0)
                            : state.filtered_output_columns[0].size();
    }
    if (state.filtered_output_offset >= pending_count) {
        return SourceResultType::FINISHED;
    }

    const auto output_count = MinValue<idx_t>(
        STANDARD_VECTOR_SIZE, pending_count - state.filtered_output_offset);
    chunk.SetCardinality(output_count);
    D_ASSERT(state.filtered_output_columns.size() == chunk.ColumnCount());
    for (idx_t output_index = 0; output_index < chunk.ColumnCount(); output_index++) {
        D_ASSERT(state.filtered_output_columns[output_index].size() == pending_count);
        for (idx_t row = 0; row < output_count; row++) {
            chunk.SetValue(
                output_index, row,
                state.filtered_output_columns[output_index]
                                             [state.filtered_output_offset + row]);
        }
    }
    state.filtered_output_offset += output_count;
    if (state.filtered_output_offset >= pending_count &&
        state.filtered_scan_exhausted) {
        return SourceResultType::FINISHED;
    }
    return SourceResultType::HAVE_MORE_OUTPUT;
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
