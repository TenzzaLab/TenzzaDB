// SPDX-License-Identifier: Apache-2.0
#include "tqex/physical_tqex_execution.hpp"

#include "tqex/native_aggregate_backend.hpp"
#include "tqex_optimizer_hook.hpp"

#include "duckdb/function/table_function.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>

namespace duckdb {
namespace tqex {

namespace {

constexpr idx_t NATIVE_RESIDENT_CACHE_BYTES = 4ULL * 1024ULL * 1024ULL * 1024ULL;

struct CachedResidentBatch {
    CachedResidentBatch(tqex_batch_state *batch_p, vector<int32_t> resident_slots_p,
                        idx_t byte_size_p)
        : batch(batch_p), resident_slots(std::move(resident_slots_p)),
          byte_size(byte_size_p) {
    }

    tqex_batch_state *batch = nullptr;
    vector<int32_t> resident_slots;
    idx_t byte_size = 0;
};

struct ResidentQ6CacheEntry {
    ResidentQ6CacheEntry(string key_p, shared_ptr<NativeAggregateBackend> backend_p,
                         weak_ptr<TqexClientContextState> owner_p)
        : key(std::move(key_p)), backend(std::move(backend_p)),
          owner(std::move(owner_p)) {
    }

    ~ResidentQ6CacheEntry() {
        Clear();
    }

    void Clear() {
        if (backend) {
            for (auto &item : batches) {
                backend->DestroyBatch(item.batch);
                item.batch = nullptr;
            }
        }
        batches.clear();
        byte_size = 0;
        complete = false;
    }

    string key;
    shared_ptr<NativeAggregateBackend> backend;
    weak_ptr<TqexClientContextState> owner;
    vector<CachedResidentBatch> batches;
    idx_t byte_size = 0;
    bool complete = false;
};

idx_t OrderedWindowLimit(const NativePlan &plan) {
    if (plan.ordered_limit < 0) {
        throw InternalException("ordered filtered scan requires a LIMIT");
    }
    const auto limit = NumericCast<idx_t>(plan.ordered_limit);
    const auto offset = plan.ordered_offset < 0 ? idx_t(0) : NumericCast<idx_t>(plan.ordered_offset);
    return limit + offset;
}

int32_t SortScalarTypeForLogical(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return TQEX_SORT_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
        return TQEX_SORT_SCALAR_INT64;
    case LogicalTypeId::FLOAT:
        return TQEX_SORT_SCALAR_FLOAT32;
    case LogicalTypeId::DOUBLE:
        return TQEX_SORT_SCALAR_FLOAT64;
    case LogicalTypeId::VARCHAR:
        return TQEX_SORT_SCALAR_STRING;
    default:
        throw InternalException("unsupported ordered scan sort key type");
    }
}

mutex resident_q6_cache_lock;
// Deliberately raw: CUDA tensors must be released while their owning
// connection/backend is alive. A process-static smart pointer can run after
// the CUDA caching allocator has shut down and crash on program exit.
ResidentQ6CacheEntry *resident_q6_cache = nullptr;

void DestroyResidentQ6Cache() {
    delete resident_q6_cache;
    resident_q6_cache = nullptr;
}

bool IsQ6ResidentCacheShape(const NativePlan &plan) {
    return plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
           plan.scan && plan.aggregate_backend && plan.aggregates.size() == 1 &&
           plan.aggregates[0].decimal_product_sum && !plan.filter_clauses.empty() &&
           plan.filter_program && plan.expression_instructions.empty() &&
           plan.string_filters.empty();
}

bool CanUseQ6ResidentCache(ClientContext &context, const NativePlan &plan) {
    if (!IsQ6ResidentCacheShape(plan) || !context.transaction.IsAutoCommit() ||
        plan.scan->function.name != "seq_scan" || !plan.scan->bind_data) {
        return false;
    }
    auto &bind_data = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind_data.table.ParentCatalog().GetAttached().IsReadOnly();
}

string Q6ResidentCacheKey(const NativePlan &plan) {
    auto &bind_data = plan.scan->bind_data->Cast<TableScanBindData>();
    string key = std::to_string(reinterpret_cast<uintptr_t>(&bind_data.table));
    key += "|device=" + std::to_string(plan.aggregate_backend->DeviceIndex());
    key += "|library=" + plan.aggregate_backend->Path();
    for (idx_t index = 0; index < plan.scan->column_ids.size(); index++) {
        key += "|column=" +
               std::to_string(plan.scan->column_ids[index].GetPrimaryIndex());
        if (index < plan.scan->output_types.size()) {
            key += ":" + plan.scan->output_types[index].ToString();
        }
    }
    vector<int32_t> active_scalar_types(plan.scan->output_types.size(), -1);
    const auto &aggregate = plan.aggregates[0];
    if (aggregate.backend_spec.input_index >= 0) {
        active_scalar_types[NumericCast<idx_t>(aggregate.backend_spec.input_index)] =
            aggregate.backend_spec.scalar_type;
    }
    if (aggregate.decimal_rhs_input_index >= 0) {
        active_scalar_types[NumericCast<idx_t>(aggregate.decimal_rhs_input_index)] =
            TQEX_BATCH_SCALAR_INT64;
    }
    for (idx_t index = 0; index < plan.filter_input_indices.size(); index++) {
        active_scalar_types[plan.filter_input_indices[index]] =
            plan.filter_input_scalar_types[index];
    }
    for (idx_t index = 0; index < active_scalar_types.size(); index++) {
        if (active_scalar_types[index] >= 0) {
            key += "|active=" + std::to_string(index) + ":" +
                   std::to_string(active_scalar_types[index]);
        }
    }
    return key;
}

class NativeHostColumnBuffer;
bool TryMapBatchScalarType(const LogicalType &type, int32_t &scalar_type);

class TqexExecutionSourceState : public GlobalSourceState {
public:
    TqexExecutionSourceState(ClientContext &context, const NativePlan &plan,
                             const shared_ptr<TqexClientContextState> &hook_state)
        : emitted(false), aggregate_backend(plan.aggregate_backend), aggregate_state(nullptr) {
        hook_state->RecordNativeQueryExecution();
        hook_state->RecordFusionDecision(
            plan.fusion_policy,
            static_cast<bool>(plan.fused_expression_program) ||
                plan.linear_filter_fusion_selected);
        if (CanUseQ6ResidentCache(context, plan)) {
            resident_cache_guard = unique_lock<mutex>(resident_q6_cache_lock);
            const auto cache_key = Q6ResidentCacheKey(plan);
            auto cache_owner = resident_q6_cache ? resident_q6_cache->owner.lock() : nullptr;
            const bool cache_matches =
                resident_q6_cache && resident_q6_cache->complete && cache_owner &&
                cache_owner.get() == hook_state.get() &&
                resident_q6_cache->key == cache_key;
            if (cache_matches) {
                resident_cache_entry = resident_q6_cache;
                resident_cache_hit = true;
            } else {
                DestroyResidentQ6Cache();
                resident_q6_cache = new ResidentQ6CacheEntry(
                    cache_key, plan.aggregate_backend, hook_state);
                resident_cache_entry = resident_q6_cache;
                resident_cache_build = true;
            }
        }
        if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN ||
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN ||
            plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN ||
            plan.kind == NativePlanKind::FILTERED_SCAN ||
            plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
            auto &scan = *plan.scan;
            if (!resident_cache_hit && scan.function.init_global) {
                TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids,
                                             scan.projection_ids, scan.table_filters.get());
                scan_global_state = scan.function.init_global(context, input);
            }
        }
        if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            vector<tqex_aggregate_spec> specs;
            specs.reserve(plan.aggregates.size());
            for (auto &aggregate : plan.aggregates) {
                auto backend_spec = aggregate.backend_spec;
                if (aggregate.string_distinct || aggregate.decimal_product_sum) {
                    // Keep the standard result vector aligned with the SQL
                    // aggregate list. The placeholder is never updated and is
                    // replaced by the specialized resident state at finalize.
                    backend_spec.kind = TQEX_AGGREGATE_KIND_COUNT_STAR;
                    backend_spec.input_index = -1;
                }
                string_distinct_programs.push_back(
                    aggregate.string_distinct
                        ? plan.aggregate_backend->CreateStringDistinct()
                        : nullptr);
                decimal_product_sum_programs.push_back(
                    aggregate.decimal_product_sum
                        ? plan.aggregate_backend->CreateDecimalProductSum(
                              aggregate.decimal_spec)
                        : nullptr);
                specs.push_back(backend_spec);
            }
            aggregate_state = plan.aggregate_backend->Create(specs);
        } else if (plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            vector<tqex_grouped_aggregate_spec> specs;
            specs.reserve(plan.grouped_numeric_aggregate_output_indices.size());
            for (auto output_index : plan.grouped_numeric_aggregate_output_indices) {
                if (output_index >= plan.grouped_aggregates.size() ||
                    plan.grouped_aggregates[output_index].string_min) {
                    throw InternalException(
                        "native grouped numeric aggregate mapping is invalid");
                }
                specs.push_back(
                    plan.grouped_aggregates[output_index].backend_spec);
            }
            grouped_state = plan.requires_group_key_encoding
                                ? plan.aggregate_backend->CreateGroupedBounded(
                                      specs,
                                      std::min<int64_t>(1024,
                                                        plan.grouped_group_count),
                                      plan.grouped_group_count,
                                      plan.grouped_group_key_scalar_type)
                                : plan.aggregate_backend->CreateGroupedAggregate(
                                      specs, plan.grouped_group_count,
                                      plan.grouped_group_key_scalar_type);
            grouped_string_min_programs.resize(plan.grouped_aggregates.size());
            grouped_string_min_results.resize(plan.grouped_aggregates.size());
            for (idx_t aggregate_index = 0;
                 aggregate_index < plan.grouped_aggregates.size();
                 aggregate_index++) {
                if (plan.grouped_aggregates[aggregate_index].string_min) {
                    grouped_string_min_programs[aggregate_index] =
                        plan.aggregate_backend->CreateGroupedStringMin(
                            plan.grouped_group_count);
                }
            }
            if (plan.requires_group_key_encoding) {
                if (plan.grouped_keys.size() > 1) {
                    vector<int32_t> scalar_types;
                    scalar_types.reserve(plan.grouped_keys.size());
                    for (auto &key : plan.grouped_keys) {
                        scalar_types.push_back(key.encoder_scalar_type);
                    }
                    grouped_composite_group_key_program =
                        plan.aggregate_backend->CreateCompositeGroupKey(scalar_types);
                } else {
                    grouped_group_key_program = plan.aggregate_backend->CreateGroupKey(
                        plan.grouped_group_key_encoder_scalar_type);
                }
            }
            grouped_filter_program = plan.filter_program;
            grouped_string_filter_programs = plan.string_filter_programs;
        } else if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            if (plan.linear_filter_fusion_selected) {
                linear_aggregate_program =
                    plan.aggregate_backend->CreateFilteredLinearAggregate(
                        plan.linear_aggregate_specs, plan.linear_input_scalar_type,
                        plan.linear_filter_compare_kind,
                        plan.linear_filter_int64_value,
                        plan.linear_filter_double_value);
            } else {
                linear_aggregate_program = plan.aggregate_backend->CreateLinearAggregate(
                    plan.linear_aggregate_specs, plan.linear_input_scalar_type);
            }
        } else if (plan.kind == NativePlanKind::FILTERED_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            filtered_output_columns.resize(plan.types.size());
        } else if (plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE) {
            D_ASSERT(plan.aggregate_backend);
            D_ASSERT(plan.join);
            joined_string_bool_programs.reserve(plan.joined_string_bools.size());
            for (auto &string_bool : plan.joined_string_bools) {
                tqex_string_predicate predicate {};
                predicate.kind = string_bool.predicate.kind;
                predicate.like_kind = string_bool.predicate.like_kind;
                predicate.negate = string_bool.predicate.negate;
                predicate.literal.bytes = string_bool.predicate.literal.data();
                predicate.literal.byte_length =
                    NumericCast<int64_t>(string_bool.predicate.literal.size());
                joined_string_bool_programs.push_back(
                    plan.aggregate_backend->CreateStringFilter(predicate));
            }
            joined_decimal_programs.reserve(plan.joined_decimal_aggregates.size());
            joined_decimal_results.resize(plan.joined_decimal_aggregates.size());
            for (auto &aggregate : plan.joined_decimal_aggregates) {
                tqex_decimal_affine_product_sum_spec affine_spec {};
                affine_spec.lhs_width = aggregate.decimal_spec.lhs_width;
                affine_spec.lhs_scale = aggregate.decimal_spec.lhs_scale;
                affine_spec.rhs_width = aggregate.decimal_spec.rhs_width;
                affine_spec.rhs_scale = aggregate.decimal_spec.rhs_scale;
                affine_spec.rhs_multiplier = aggregate.rhs_multiplier;
                affine_spec.rhs_offset = aggregate.rhs_offset;
                affine_spec.product_width = aggregate.decimal_spec.product_width;
                affine_spec.product_scale = aggregate.decimal_spec.product_scale;
                affine_spec.aggregate_width = aggregate.decimal_spec.aggregate_width;
                affine_spec.aggregate_scale = aggregate.decimal_spec.aggregate_scale;
                affine_spec.predicate_bool_slot = -1;
                joined_decimal_programs.push_back(
                    plan.aggregate_backend->CreateDecimalAffineProductSum(affine_spec));
            }
        }
    }

    ~TqexExecutionSourceState() override {
        if (aggregate_state && aggregate_backend) {
            aggregate_backend->Destroy(aggregate_state);
        }
        if (joined_build_batch && aggregate_backend) {
            aggregate_backend->DestroyBatch(joined_build_batch);
            joined_build_batch = nullptr;
        }
        if (resident_cache_build && resident_cache_entry &&
            !resident_cache_entry->complete &&
            resident_q6_cache == resident_cache_entry) {
            DestroyResidentQ6Cache();
            resident_cache_entry = nullptr;
        }
    }

    bool AdoptResidentBatch(tqex_batch_state *batch, vector<int32_t> resident_slots,
                            idx_t byte_size) {
        if (!resident_cache_build || resident_cache_disabled || !resident_cache_entry ||
            !batch) {
            return false;
        }
        if (resident_cache_entry->byte_size > NATIVE_RESIDENT_CACHE_BYTES ||
            byte_size > NATIVE_RESIDENT_CACHE_BYTES - resident_cache_entry->byte_size) {
            resident_cache_disabled = true;
            resident_cache_entry->Clear();
            return false;
        }
        resident_cache_entry->byte_size += byte_size;
        resident_cache_entry->batches.emplace_back(batch, std::move(resident_slots),
                                                   byte_size);
        return true;
    }

    void CompleteResidentCacheBuild() {
        if (!resident_cache_build) {
            return;
        }
        if (resident_cache_disabled || !resident_cache_entry ||
            resident_cache_entry->batches.empty()) {
            if (resident_q6_cache == resident_cache_entry) {
                DestroyResidentQ6Cache();
            }
            resident_cache_entry = nullptr;
        } else {
            resident_cache_entry->complete = true;
        }
        resident_cache_build = false;
    }

    bool emitted;
    unique_ptr<GlobalTableFunctionState> scan_global_state;
    shared_ptr<NativeAggregateBackend> aggregate_backend;
    tqex_aggregate_state *aggregate_state;
    shared_ptr<NativeGroupedAggregateProgram> grouped_state;
    vector<shared_ptr<NativeGroupedStringMinProgram>> grouped_string_min_programs;
    vector<NativeSelectedGroupedStrings> grouped_string_min_results;
    shared_ptr<NativeGroupKeyProgram> grouped_group_key_program;
    shared_ptr<NativeCompositeGroupKeyProgram> grouped_composite_group_key_program;
    shared_ptr<NativeFilterProgram> grouped_filter_program;
    vector<shared_ptr<NativeStringProgram>> grouped_string_filter_programs;
    bool grouped_prepared = false;
    bool grouped_finished = false;
    idx_t grouped_finalized_group_count = 0;
    vector<int64_t> grouped_group_values;
    NativeDenseStringKeys grouped_string_group_values;
    idx_t grouped_string_output_count = 0;
    vector<NativeDenseCompositeComponent> grouped_composite_group_values;
    idx_t grouped_composite_output_count = 0;
    idx_t grouped_encoded_output_count = 0;
    int64_t grouped_null_group_id = -1;
    vector<tqex_grouped_aggregate_result> grouped_results;
    vector<int64_t> grouped_sort_indices;
    idx_t grouped_output_offset = 0;
    vector<NativeHostColumnBuffer> grouped_order_candidate_columns;
    vector<tqex_aggregate_result> aggregate_results;
    vector<shared_ptr<NativeStringDistinctProgram>> string_distinct_programs;
    vector<shared_ptr<NativeDecimalProductSumProgram>> decimal_product_sum_programs;
    shared_ptr<NativeLinearAggregateProgram> linear_aggregate_program;
    vector<tqex_linear_aggregate_result> linear_aggregate_results;
    bool filtered_scan_exhausted = false;
    idx_t filtered_output_offset = 0;
    vector<vector<Value>> filtered_output_columns;
    bool ordered_scan_exhausted = false;
    bool ordered_scan_prepared = false;
    idx_t ordered_output_offset = 0;
    vector<int64_t> ordered_sorted_indices;
    vector<NativeHostColumnBuffer> ordered_candidate_columns;
    tqex_batch_state *joined_build_batch = nullptr;
    vector<int32_t> joined_build_slots;
    vector<shared_ptr<NativeStringProgram>> joined_string_bool_programs;
    vector<shared_ptr<NativeDecimalAffineProductSumProgram>> joined_decimal_programs;
    vector<tqex_decimal_affine_product_sum_result> joined_decimal_results;
    unique_lock<mutex> resident_cache_guard;
    ResidentQ6CacheEntry *resident_cache_entry = nullptr;
    bool resident_cache_hit = false;
    bool resident_cache_build = false;
    bool resident_cache_disabled = false;
};

class TqexExecutionLocalSourceState : public LocalSourceState {
public:
    TqexExecutionLocalSourceState(ExecutionContext &context,
                                  TqexExecutionSourceState &global_state,
                                  const NativePlan &plan) {
        if ((plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
             !global_state.resident_cache_hit) ||
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN ||
            plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN ||
            plan.kind == NativePlanKind::FILTERED_SCAN ||
            plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
            auto &scan = *plan.scan;
            if (scan.function.init_local) {
                TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids,
                                             scan.projection_ids, scan.table_filters.get());
                scan_local_state = scan.function.init_local(context, input,
                                                            global_state.scan_global_state.get());
            }
        }
    }

    unique_ptr<LocalTableFunctionState> scan_local_state;
};

class NativeBatchGuard {
public:
    NativeBatchGuard(shared_ptr<NativeAggregateBackend> backend_p, idx_t row_count)
        : backend(std::move(backend_p)), batch(backend->CreateBatch(row_count)) {
    }

    ~NativeBatchGuard() {
        backend->DestroyBatch(batch);
    }

    tqex_batch_state *Get() const {
        return batch;
    }

    tqex_batch_state *Release() {
        auto result = batch;
        batch = nullptr;
        return result;
    }

private:
    shared_ptr<NativeAggregateBackend> backend;
    tqex_batch_state *batch;
};

struct NativeBatchOwnership {
    shared_ptr<NativeAggregateBackend> backend;
    tqex_batch_state *batch = nullptr;

    ~NativeBatchOwnership() {
        if (backend && batch) {
            backend->DestroyBatch(batch);
        }
    }
};

void ApplyPreparedScalarPrograms(const NativePlan &plan, tqex_batch_state *batch,
                                 vector<int32_t> &resident_slots) {
    vector<int32_t> filter_slots;
    filter_slots.reserve(plan.filter_input_indices.size());
    for (auto index : plan.filter_input_indices) {
        if (index >= resident_slots.size() || resident_slots[index] < 0) {
            throw InternalException("native scalar program is missing filter input %llu", index);
        }
        filter_slots.push_back(resident_slots[index]);
    }

    vector<int32_t> expression_input_slots;
    expression_input_slots.reserve(plan.expression_input_indices.size());
    for (auto index : plan.expression_input_indices) {
        if (index >= resident_slots.size() || resident_slots[index] < 0) {
            throw InternalException("native scalar program is missing expression input %llu", index);
        }
        expression_input_slots.push_back(resident_slots[index]);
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

    if (plan.filter_program) {
        plan.aggregate_backend->ApplyFilter(*plan.filter_program, batch, filter_slots);
    }
    for (idx_t filter = 0; filter < plan.string_filter_programs.size(); ++filter) {
        const auto input_index = plan.string_filters[filter].input_index;
        plan.aggregate_backend->ApplyStringFilter(
            *plan.string_filter_programs[filter], batch, resident_slots[input_index]);
    }
    if (plan.expression_program) {
        auto output_slots = plan.aggregate_backend->ApplyExpression(
            *plan.expression_program, batch, expression_input_slots,
            plan.expression_output_indices.size());
        for (idx_t output = 0; output < output_slots.size(); ++output) {
            resident_slots[plan.expression_output_indices[output]] = output_slots[output];
        }
    }
}

void ApplyPreparedStringTransforms(const NativePlan &plan,
                                   tqex_batch_state *batch,
                                   vector<int32_t> &resident_slots) {
    if (plan.string_transforms.size() !=
        plan.string_transform_programs.size()) {
        throw InternalException(
            "native string transform spec/program arity is inconsistent");
    }
    for (idx_t transform_index = 0;
         transform_index < plan.string_transforms.size(); transform_index++) {
        const auto &transform = plan.string_transforms[transform_index];
        const auto &program = plan.string_transform_programs[transform_index];
        if (!program || program->Kind() != transform.kind ||
            program->OutputScalarType() != transform.output_scalar_type) {
            throw InternalException(
                "native resident string transform program contract is invalid");
        }
        if (transform.input_index >= resident_slots.size() ||
            resident_slots[transform.input_index] < 0) {
            throw InternalException(
                "native resident string transform input %llu is unavailable in %llu runtime slots (slot=%d)",
                transform.input_index, resident_slots.size(),
                transform.input_index < resident_slots.size()
                    ? resident_slots[transform.input_index]
                    : -1);
        }
        if (transform.output_index >= resident_slots.size() ||
            resident_slots[transform.output_index] >= 0) {
            throw InternalException(
                "native resident string transform output slot is already occupied");
        }
        resident_slots[transform.output_index] =
            plan.aggregate_backend->EvaluateStringTransformBatch(
                *program, batch, resident_slots[transform.input_index]);
    }
}

constexpr idx_t NATIVE_SCAN_MORSEL_ROWS = 2ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_STRING_MORSEL_BYTES = 64ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_JOIN_BUILD_MAX_ROWS = 4ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS = 4096;
constexpr idx_t NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS = 4096;

bool PlanRequiresStringColumns(const NativePlan &plan) {
    if (!plan.string_transforms.empty()) {
        return true;
    }
    for (auto &key : plan.grouped_keys) {
        if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    if (plan.requires_group_key_encoding &&
        plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    if (!plan.string_filters.empty()) {
        return true;
    }
    for (auto &key : plan.ordered_sort_keys) {
        if (key.type.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    for (auto output_index : plan.ordered_output_sources) {
        if (output_index < plan.scan->output_types.size() &&
            plan.scan->output_types[output_index].id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    for (auto &aggregate : plan.aggregates) {
        if (aggregate.string_distinct) {
            return true;
        }
    }
    for (auto &aggregate : plan.grouped_aggregates) {
        if (aggregate.string_min) {
            return true;
        }
    }
    for (idx_t output_index = 0; output_index < plan.filtered_output_sources.size();
         output_index++) {
        if (output_index < plan.types.size() &&
            plan.types[output_index].id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    return false;
}

idx_t GroupedScanTargetRows(const NativePlan &plan) {
    if (plan.requires_group_key_encoding) {
        if (!plan.grouped_keys.empty()) {
            for (auto &key : plan.grouped_keys) {
                if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
                    return NATIVE_SCAN_MORSEL_ROWS;
                }
            }
        } else if (plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
            return NATIVE_SCAN_MORSEL_ROWS;
        }
    }
    return PlanRequiresStringColumns(plan) ? 64ULL * 1024ULL
                                           : NATIVE_SCAN_MORSEL_ROWS;
}

bool TryMapBatchScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        scalar_type = TQEX_BATCH_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        scalar_type = TQEX_BATCH_SCALAR_INT64;
        return true;
    case LogicalTypeId::FLOAT:
        scalar_type = TQEX_BATCH_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        scalar_type = TQEX_BATCH_SCALAR_FLOAT64;
        return true;
    case LogicalTypeId::VARCHAR:
        scalar_type = TQEX_BATCH_SCALAR_STRING;
        return true;
    default:
        return false;
    }
}

struct NativeFilterClauseStorage {
    int32_t int32_value = 0;
    int64_t int64_value = 0;
    float float32_value = 0;
    double float64_value = 0;
    vector<int32_t> int32_values;
    vector<int64_t> int64_values;
    vector<float> float32_values;
    vector<double> float64_values;
};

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

class NativeHostColumnBuffer {
public:
    NativeHostColumnBuffer()
        : active(false), scalar_type(0), logical_type(LogicalTypeId::INVALID),
          row_count(0), all_valid(true) {
    }

    void Initialize(LogicalTypeId logical_type_p, int32_t scalar_type_p,
                    idx_t reserve_rows = NATIVE_SCAN_MORSEL_ROWS) {
        if (active) {
            if (scalar_type != scalar_type_p || logical_type != logical_type_p) {
                throw InternalException("native scan column has conflicting scalar layouts");
            }
            return;
        }
        active = true;
        logical_type = logical_type_p;
        scalar_type = scalar_type_p;
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
            int32_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_INT64:
            int64_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_FLOAT32:
            float32_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_FLOAT64:
            float64_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_STRING:
            string_offsets.reserve(reserve_rows + 1);
            string_offsets.push_back(0);
            break;
        default:
            throw InternalException("unsupported native scan morsel scalar type");
        }
    }

    bool Active() const {
        return active;
    }

    void Append(Vector &input, idx_t count) {
        UnifiedVectorFormat format;
        input.ToUnifiedFormat(count, format);
        const bool identity = !format.sel->IsSet();
        switch (logical_type) {
        case LogicalTypeId::TINYINT:
            AppendConverted<int8_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::SMALLINT:
            AppendConverted<int16_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::DATE:
            AppendValues<int32_t>(format, count, identity, int32_values);
            break;
        case LogicalTypeId::UTINYINT:
            AppendConverted<uint8_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::USMALLINT:
            AppendConverted<uint16_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::UINTEGER:
            AppendConverted<uint32_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_TZ:
        case LogicalTypeId::DECIMAL:
            AppendValues<int64_t>(format, count, identity, int64_values);
            break;
        case LogicalTypeId::UBIGINT:
            AppendConverted<uint64_t, int64_t>(format, count, int64_values);
            break;
        case LogicalTypeId::FLOAT:
            AppendValues<float>(format, count, identity, float32_values);
            break;
        case LogicalTypeId::DOUBLE:
            AppendValues<double>(format, count, identity, float64_values);
            break;
        case LogicalTypeId::VARCHAR:
            AppendStrings(format, count);
            break;
        default:
            throw InternalException("unsupported native scan morsel input type");
        }
        const bool chunk_all_valid = identity && format.validity.CheckAllValid(count);
        if (chunk_all_valid && all_valid) {
            row_count += count;
            return;
        }
        if (all_valid) {
            validity.assign(row_count, uint8_t(1));
            all_valid = false;
        }
        if (chunk_all_valid) {
            validity.insert(validity.end(), count, uint8_t(1));
        } else {
            validity.reserve(validity.size() + count);
            for (idx_t row = 0; row < count; row++) {
                const auto source_index = format.sel->get_index(row);
                validity.push_back(format.validity.RowIsValid(source_index) ? 1 : 0);
            }
        }
        row_count += count;
    }

    void AppendValue(const Value &value) {
        const bool value_is_valid = !value.IsNull();
        switch (logical_type) {
        case LogicalTypeId::TINYINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<int8_t>()) : 0);
            break;
        case LogicalTypeId::SMALLINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<int16_t>()) : 0);
            break;
        case LogicalTypeId::INTEGER:
            int32_values.push_back(value_is_valid ? value.GetValue<int32_t>() : 0);
            break;
        case LogicalTypeId::DATE:
            int32_values.push_back(value_is_valid ? value.GetValue<date_t>().days : 0);
            break;
        case LogicalTypeId::UTINYINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<uint8_t>()) : 0);
            break;
        case LogicalTypeId::USMALLINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<uint16_t>()) : 0);
            break;
        case LogicalTypeId::UINTEGER:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<uint32_t>()) : 0);
            break;
        case LogicalTypeId::BIGINT:
            int64_values.push_back(value_is_valid ? value.GetValue<int64_t>() : 0);
            break;
        case LogicalTypeId::TIMESTAMP:
            int64_values.push_back(value_is_valid ? value.GetValue<timestamp_t>().value : 0);
            break;
        case LogicalTypeId::TIMESTAMP_TZ:
            int64_values.push_back(value_is_valid ? value.GetValue<timestamp_tz_t>().value : 0);
            break;
        case LogicalTypeId::DECIMAL:
            int64_values.push_back(value_is_valid ? value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>() : 0);
            break;
        case LogicalTypeId::UBIGINT:
            int64_values.push_back(value_is_valid ? NumericCast<int64_t>(value.GetValue<uint64_t>()) : 0);
            break;
        case LogicalTypeId::FLOAT:
            float32_values.push_back(value_is_valid ? value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>() : 0.0f);
            break;
        case LogicalTypeId::DOUBLE:
            float64_values.push_back(value_is_valid ? value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>() : 0.0);
            break;
        case LogicalTypeId::VARCHAR: {
            if (value_is_valid) {
                const auto string_value = value.GetValue<string>();
                const auto pointer = reinterpret_cast<const uint8_t *>(string_value.data());
                string_bytes.insert(string_bytes.end(), pointer,
                                    pointer + string_value.size());
            }
            string_offsets.push_back(NumericCast<int64_t>(string_bytes.size()));
            break;
        }
        default:
            throw InternalException("unsupported native scan morsel output type");
        }

        if (value_is_valid && all_valid) {
            row_count++;
            return;
        }
        if (all_valid) {
            validity.assign(row_count, uint8_t(1));
            all_valid = false;
        }
        validity.push_back(value_is_valid ? 1 : 0);
        row_count++;
    }

    const void *Data() const {
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
            return int32_values.data();
        case TQEX_BATCH_SCALAR_INT64:
            return int64_values.data();
        case TQEX_BATCH_SCALAR_FLOAT32:
            return float32_values.data();
        case TQEX_BATCH_SCALAR_FLOAT64:
            return float64_values.data();
        default:
            throw InternalException("unsupported native scan morsel scalar type");
        }
    }

    const uint8_t *Validity() const {
        return all_valid ? nullptr : validity.data();
    }

    int32_t ScalarType() const {
        return scalar_type;
    }

    const int64_t *StringOffsets() const {
        return string_offsets.data();
    }

    const uint8_t *StringBytes() const {
        return string_bytes.data();
    }

    int64_t StringByteLength() const {
        return NumericCast<int64_t>(string_bytes.size());
    }

    idx_t StringByteSize() const {
        return string_bytes.size();
    }

    idx_t RowCount() const {
        return row_count;
    }

    idx_t ResidentByteSize() const {
        idx_t data_bytes = 0;
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
        case TQEX_BATCH_SCALAR_FLOAT32:
            data_bytes = row_count * sizeof(int32_t);
            break;
        case TQEX_BATCH_SCALAR_INT64:
        case TQEX_BATCH_SCALAR_FLOAT64:
            data_bytes = row_count * sizeof(int64_t);
            break;
        case TQEX_BATCH_SCALAR_STRING:
            data_bytes = (row_count + 1) * sizeof(int64_t) + string_bytes.size();
            break;
        default:
            throw InternalException("unsupported resident cache scalar type");
        }
        // NativeBatch materializes a dense boolean validity tensor even when
        // DuckDB reports an all-valid vector.
        return data_bytes + row_count * sizeof(uint8_t);
    }

    Value ValueAt(idx_t row, const LogicalType &type) const {
        if (row >= row_count) {
            throw InternalException("native scan morsel row index is out of range");
        }
        if (!all_valid && validity[row] == 0) {
            return Value(type);
        }
        switch (type.id()) {
        case LogicalTypeId::TINYINT:
            return Value::TINYINT(NumericCast<int8_t>(int32_values[row]));
        case LogicalTypeId::SMALLINT:
            return Value::SMALLINT(NumericCast<int16_t>(int32_values[row]));
        case LogicalTypeId::INTEGER:
            return Value::INTEGER(int32_values[row]);
        case LogicalTypeId::UTINYINT:
            return Value::UTINYINT(NumericCast<uint8_t>(int32_values[row]));
        case LogicalTypeId::USMALLINT:
            return Value::USMALLINT(NumericCast<uint16_t>(int32_values[row]));
        case LogicalTypeId::UINTEGER:
            return Value::UINTEGER(NumericCast<uint32_t>(int32_values[row]));
        case LogicalTypeId::BIGINT:
            return Value::BIGINT(int64_values[row]);
        case LogicalTypeId::UBIGINT:
            return Value::UBIGINT(NumericCast<uint64_t>(int64_values[row]));
        case LogicalTypeId::FLOAT:
            return Value::FLOAT(float32_values[row]);
        case LogicalTypeId::DOUBLE:
            return Value::DOUBLE(float64_values[row]);
        case LogicalTypeId::DATE:
            return Value::DATE(date_t(int32_values[row]));
        case LogicalTypeId::TIMESTAMP:
            return Value::TIMESTAMP(timestamp_t(int64_values[row]));
        case LogicalTypeId::TIMESTAMP_TZ:
            return Value::TIMESTAMPTZ(timestamp_tz_t(int64_values[row]));
        case LogicalTypeId::DECIMAL:
            return Value::DECIMAL(int64_values[row], DecimalType::GetWidth(type),
                                  DecimalType::GetScale(type));
        case LogicalTypeId::VARCHAR: {
            const auto start = string_offsets[row];
            const auto end = string_offsets[row + 1];
            return Value(string(reinterpret_cast<const char *>(string_bytes.data() + start),
                                NumericCast<idx_t>(end - start)));
        }
        default:
            throw InternalException("unsupported filtered scan output type");
        }
    }

    void Reset() {
        int32_values.clear();
        int64_values.clear();
        float32_values.clear();
        float64_values.clear();
        string_offsets.clear();
        string_offsets.push_back(0);
        string_bytes.clear();
        validity.clear();
        row_count = 0;
        all_valid = true;
    }

private:
    template <class T>
    void AppendValues(const UnifiedVectorFormat &format, idx_t count, bool identity,
                      vector<T> &destination) {
        const auto source = reinterpret_cast<const T *>(format.data);
        if (identity) {
            destination.insert(destination.end(), source, source + count);
            return;
        }
        destination.reserve(destination.size() + count);
        for (idx_t row = 0; row < count; row++) {
            destination.push_back(source[format.sel->get_index(row)]);
        }
    }

    template <class SOURCE, class TARGET>
    void AppendConverted(const UnifiedVectorFormat &format, idx_t count,
                         vector<TARGET> &destination) {
        const auto source = reinterpret_cast<const SOURCE *>(format.data);
        destination.reserve(destination.size() + count);
        for (idx_t row = 0; row < count; row++) {
            destination.push_back(static_cast<TARGET>(source[format.sel->get_index(row)]));
        }
    }

    void AppendStrings(const UnifiedVectorFormat &format, idx_t count) {
        const auto source = reinterpret_cast<const string_t *>(format.data);
        for (idx_t row = 0; row < count; row++) {
            const auto source_index = format.sel->get_index(row);
            if (format.validity.RowIsValid(source_index)) {
                const auto &value = source[source_index];
                const auto pointer = reinterpret_cast<const uint8_t *>(value.GetData());
                string_bytes.insert(string_bytes.end(), pointer, pointer + value.GetSize());
            }
            string_offsets.push_back(NumericCast<int64_t>(string_bytes.size()));
        }
    }

    bool active;
    int32_t scalar_type;
    LogicalTypeId logical_type;
    vector<int32_t> int32_values;
    vector<int64_t> int64_values;
    vector<float> float32_values;
    vector<double> float64_values;
    vector<int64_t> string_offsets;
    vector<uint8_t> string_bytes;
    vector<uint8_t> validity;
    idx_t row_count;
    bool all_valid;
};

int32_t BatchScalarTypeForLogical(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
        return TQEX_BATCH_SCALAR_INT64;
    case LogicalTypeId::FLOAT:
        return TQEX_BATCH_SCALAR_FLOAT32;
    case LogicalTypeId::DOUBLE:
        return TQEX_BATCH_SCALAR_FLOAT64;
    case LogicalTypeId::VARCHAR:
        return TQEX_BATCH_SCALAR_STRING;
    default:
        throw InternalException("unsupported native batch logical type");
    }
}

struct NativeScanRuntimeState {
    unique_ptr<GlobalTableFunctionState> global_state;
    unique_ptr<LocalTableFunctionState> local_state;
};

NativeScanRuntimeState CreateNativeScanRuntimeState(ExecutionContext &context,
                                                    const NativeScanSpec &scan) {
    NativeScanRuntimeState result;
    if (scan.function.init_global) {
        TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids, scan.projection_ids,
                                     scan.table_filters.get());
        result.global_state = scan.function.init_global(context.client, input);
    }
    if (scan.function.init_local) {
        TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids, scan.projection_ids,
                                     scan.table_filters.get());
        result.local_state = scan.function.init_local(context, input, result.global_state.get());
    }
    return result;
}

class NativeJoinMorsel {
public:
    NativeJoinMorsel(const NativeScanSpec &scan_p, const vector<idx_t> &active_sources_p,
                     idx_t target_rows_p)
        : scan(scan_p), row_count(0), target_rows(target_rows_p),
          columns(scan_p.output_types.size()) {
        for (auto source_index : active_sources_p) {
            if (source_index >= columns.size()) {
                continue;
            }
            columns[source_index].Initialize(scan.output_types[source_index].id(),
                                             BatchScalarTypeForLogical(
                                                 scan.output_types[source_index]));
        }
    }

    void Append(DataChunk &chunk) {
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active()) {
                columns[column].Append(chunk.data[column], chunk.size());
            }
        }
        row_count += chunk.size();
    }

    bool WouldExceedStringBudget(DataChunk &chunk) const {
        idx_t current_bytes = 0;
        idx_t incoming_bytes = 0;
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active() ||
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

    bool Full() const {
        return row_count >= target_rows;
    }

    bool Empty() const {
        return row_count == 0;
    }

    idx_t RowCount() const {
        return row_count;
    }

    vector<int32_t> PopulateBatch(tqex_batch_state *batch,
                                  const shared_ptr<NativeAggregateBackend> &backend) const {
        vector<int32_t> slots(scan.output_types.size(), -1);
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active()) {
                continue;
            }
            if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                slots[column] = backend->AddBatchStringColumn(
                    batch, columns[column].StringOffsets(), columns[column].StringBytes(),
                    columns[column].StringByteLength(), columns[column].Validity(), nullptr);
            } else {
                slots[column] = backend->AddBatchColumn(batch, columns[column].Data(),
                                                        columns[column].ScalarType(),
                                                        columns[column].Validity());
            }
        }
        return slots;
    }

    void Reset() {
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

private:
    const NativeScanSpec &scan;
    idx_t row_count;
    idx_t target_rows;
    vector<NativeHostColumnBuffer> columns;
};

idx_t OrderedCandidateSourceIndex(const NativePlan &plan, idx_t candidate_index) {
    if (candidate_index < plan.ordered_sort_keys.size()) {
        return plan.ordered_sort_keys[candidate_index].source_index;
    }
    const auto output_index = candidate_index - plan.ordered_sort_keys.size();
    D_ASSERT(output_index < plan.ordered_output_sources.size());
    return plan.ordered_output_sources[output_index];
}

void InitializeOrderedCandidateColumns(TqexExecutionSourceState &state,
                                       const NativePlan &plan) {
    if (!state.ordered_candidate_columns.empty()) {
        return;
    }
    const auto candidate_column_count =
        plan.ordered_sort_keys.size() + plan.ordered_output_sources.size();
    const auto reserve_rows = OrderedWindowLimit(plan);
    state.ordered_candidate_columns.resize(candidate_column_count);
    for (idx_t candidate_index = 0; candidate_index < candidate_column_count;
         candidate_index++) {
        const auto source_index = OrderedCandidateSourceIndex(plan, candidate_index);
        const auto &type = plan.scan->output_types[source_index];
        state.ordered_candidate_columns[candidate_index].Initialize(
            type.id(), BatchScalarTypeForLogical(type), reserve_rows);
    }
}

void PruneOrderedCandidates(TqexExecutionSourceState &state, const NativePlan &plan) {
    if (state.ordered_candidate_columns.empty()) {
        return;
    }
    const auto candidate_count = state.ordered_candidate_columns[0].RowCount();
    const auto window_limit = OrderedWindowLimit(plan);
    if (candidate_count <= window_limit) {
        return;
    }
    for (auto &column : state.ordered_candidate_columns) {
        D_ASSERT(column.RowCount() == candidate_count);
    }

    NativeBatchGuard sort_batch(plan.aggregate_backend, candidate_count);
    vector<tqex_sort_batch_key_spec> sort_keys;
    sort_keys.reserve(plan.ordered_sort_keys.size());
    for (idx_t index = 0; index < plan.ordered_sort_keys.size(); index++) {
        auto &candidate_column = state.ordered_candidate_columns[index];
        int32_t slot = -1;
        if (candidate_column.ScalarType() == TQEX_BATCH_SCALAR_STRING) {
            slot = plan.aggregate_backend->AddBatchStringColumn(
                sort_batch.Get(), candidate_column.StringOffsets(),
                candidate_column.StringBytes(), candidate_column.StringByteLength(),
                candidate_column.Validity(), nullptr);
        } else {
            slot = plan.aggregate_backend->AddBatchColumn(
                sort_batch.Get(), candidate_column.Data(), candidate_column.ScalarType(),
                candidate_column.Validity());
        }
        const auto &key_spec = plan.ordered_sort_keys[index];
        sort_keys.push_back({slot, SortScalarTypeForLogical(key_spec.type),
                             key_spec.order_type != 0 ? 1 : 0,
                             key_spec.null_order != 0 ? 1 : 0});
    }
    const auto retained_rows = plan.aggregate_backend->SortRowIndicesBatch(
        sort_batch.Get(), sort_keys, NumericCast<int64_t>(window_limit), 0);

    vector<NativeHostColumnBuffer> pruned_columns(state.ordered_candidate_columns.size());
    for (idx_t candidate_index = 0;
         candidate_index < state.ordered_candidate_columns.size(); candidate_index++) {
        const auto source_index = OrderedCandidateSourceIndex(plan, candidate_index);
        const auto &type = plan.scan->output_types[source_index];
        pruned_columns[candidate_index].Initialize(
            type.id(), BatchScalarTypeForLogical(type), window_limit);
        for (auto row_index : retained_rows) {
            pruned_columns[candidate_index].AppendValue(
                state.ordered_candidate_columns[candidate_index].ValueAt(
                    NumericCast<idx_t>(row_index), type));
        }
    }
    state.ordered_candidate_columns = std::move(pruned_columns);
}

StorageIndex TransformLateFetchStorageIndex(const ColumnIndex &column_id) {
    vector<StorageIndex> children;
    children.reserve(column_id.ChildIndexCount());
    for (auto &child : column_id.GetChildIndexes()) {
        children.push_back(TransformLateFetchStorageIndex(child));
    }
    return StorageIndex(column_id.GetPrimaryIndex(), std::move(children));
}

StorageIndex ResolveLateFetchStorageIndex(TableCatalogEntry &table,
                                          const ColumnIndex &column_id) {
    if (column_id.IsRowIdColumn() || column_id.IsVirtualColumn()) {
        throw InternalException(
            "late-materialized output must resolve to a stored table column");
    }
    auto result = TransformLateFetchStorageIndex(column_id);
    result.SetIndex(table.GetColumn(column_id.ToLogical()).StorageOid());
    return result;
}

void FetchLateMaterializedRows(ExecutionContext &context, DataChunk &output,
                               const NativePlan &plan,
                               const vector<int64_t> &ordered_rowids) {
    if (!plan.ordered_late_materialized || !plan.ordered_fetch_scan ||
        plan.ordered_fetch_output_sources.size() != plan.types.size()) {
        throw InternalException("late-materialized ordered fetch metadata is incomplete");
    }
    if (ordered_rowids.size() > STANDARD_VECTOR_SIZE) {
        throw InternalException(
            "late-materialized ordered fetch exceeds one output vector");
    }

    auto &scan = *plan.ordered_fetch_scan;
    if (!scan.bind_data) {
        throw InternalException("late-materialized fetch scan is not bound");
    }
    auto &bind_data = scan.bind_data->Cast<TableScanBindData>();
    if (!bind_data.table.IsDuckTable()) {
        throw InternalException("late-materialized fetch requires DuckDB table storage");
    }
    auto &duck_table = bind_data.table.Cast<DuckTableEntry>();
    auto &storage = duck_table.GetStorage();

    vector<StorageIndex> storage_columns;
    storage_columns.reserve(plan.ordered_fetch_output_sources.size());
    for (idx_t output_index = 0;
         output_index < plan.ordered_fetch_output_sources.size(); output_index++) {
        const auto source_index = plan.ordered_fetch_output_sources[output_index];
        if (source_index >= scan.column_ids.size() ||
            source_index >= scan.output_types.size() ||
            scan.output_types[source_index] != plan.types[output_index]) {
            throw InternalException(
                "late-materialized fetch output does not match its stored column");
        }
        storage_columns.push_back(
            ResolveLateFetchStorageIndex(bind_data.table, scan.column_ids[source_index]));
    }

    auto &transaction = DuckTransaction::Get(context.client, duck_table.catalog);
    auto &local_storage = LocalStorage::Get(transaction);
    ColumnFetchState persistent_fetch_state;
    ColumnFetchState local_fetch_state;
    Vector rowid_vector(LogicalType::ROW_TYPE, 1);
    auto rowid_data = FlatVector::GetData<row_t>(rowid_vector);
    DataChunk fetched_row;
    fetched_row.Initialize(context.client, plan.types);

    output.SetCardinality(ordered_rowids.size());
    for (idx_t output_row = 0; output_row < ordered_rowids.size(); output_row++) {
        const auto rowid = NumericCast<row_t>(ordered_rowids[output_row]);
        if (rowid < 0) {
            throw InternalException("late-materialized fetch received a negative rowid");
        }
        rowid_data[0] = rowid;
        fetched_row.Reset();
        if (rowid >= MAX_ROW_ID) {
            local_storage.FetchChunk(storage, rowid_vector, 1, storage_columns,
                                     fetched_row, local_fetch_state);
        } else {
            storage.Fetch(transaction, fetched_row, storage_columns, rowid_vector, 1,
                          persistent_fetch_state);
        }
        if (fetched_row.size() != 1) {
            throw InternalException(
                "late-materialized rowid was not visible in the query transaction");
        }
        for (idx_t column = 0; column < plan.types.size(); column++) {
            output.SetValue(column, output_row, fetched_row.GetValue(column, 0));
        }
    }
}

class NativeScanMorsel {
public:
    explicit NativeScanMorsel(const NativePlan &plan_p)
        : plan(plan_p), row_count(0),
          target_rows(PlanRequiresStringColumns(plan) ? 64ULL * 1024ULL
                                                      : NATIVE_SCAN_MORSEL_ROWS),
          columns(plan.scan->output_types.size()) {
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
    }

    void Append(DataChunk &chunk) {
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active()) {
                columns[column].Append(chunk.data[column], chunk.size());
            }
        }
        row_count += chunk.size();
    }

    Value ValueAt(idx_t column, idx_t row) const {
        D_ASSERT(column < columns.size());
        return columns[column].ValueAt(row, plan.scan->output_types[column]);
    }

    bool WouldExceedStringBudget(DataChunk &chunk) const {
        idx_t current_bytes = 0;
        idx_t incoming_bytes = 0;
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active() ||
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

    bool Full() const {
        return row_count >= target_rows;
    }

    bool Empty() const {
        return row_count == 0;
    }

    void Flush(TqexExecutionSourceState &state) {
        if (Empty()) {
            return;
        }
        NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
        vector<int32_t> resident_slots(plan.runtime_input_count, -1);
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active()) {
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
        ApplyPreparedScalarPrograms(plan, resident_batch.Get(), resident_slots);
        if (plan.kind == NativePlanKind::FILTERED_SCAN) {
            auto selected_rows =
                plan.aggregate_backend->ExportBatchSelection(resident_batch.Get());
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
        vector<bool> updated(plan.runtime_input_count, false);
        bool count_star = false;
        for (idx_t aggregate_index = 0; aggregate_index < plan.aggregates.size();
             aggregate_index++) {
            auto &aggregate = plan.aggregates[aggregate_index];
            const auto input_index = aggregate.backend_spec.input_index;
            if (aggregate.decimal_product_sum) {
                D_ASSERT(input_index >= 0 && aggregate.decimal_rhs_input_index >= 0);
                D_ASSERT(aggregate_index < state.decimal_product_sum_programs.size());
                D_ASSERT(state.decimal_product_sum_programs[aggregate_index]);
                const auto lhs_index = NumericCast<idx_t>(input_index);
                const auto rhs_index =
                    NumericCast<idx_t>(aggregate.decimal_rhs_input_index);
                plan.aggregate_backend->UpdateDecimalProductSumFromBatch(
                    *state.decimal_product_sum_programs[aggregate_index],
                    resident_batch.Get(), resident_slots[lhs_index],
                    resident_slots[rhs_index]);
                continue;
            }
            if (aggregate.string_distinct) {
                D_ASSERT(input_index >= 0);
                D_ASSERT(aggregate_index < state.string_distinct_programs.size());
                D_ASSERT(state.string_distinct_programs[aggregate_index]);
                const auto index = NumericCast<idx_t>(input_index);
                plan.aggregate_backend->UpdateStringDistinct(
                    *state.string_distinct_programs[aggregate_index], resident_batch.Get(),
                    resident_slots[index]);
                continue;
            }
            if (input_index < 0) {
                count_star = true;
                continue;
            }
            const auto index = NumericCast<idx_t>(input_index);
            if (!updated[index]) {
                plan.aggregate_backend->UpdateFromBatch(
                    state.aggregate_state, input_index, resident_batch.Get(), resident_slots[index]);
                updated[index] = true;
            }
        }
        if (count_star) {
            plan.aggregate_backend->UpdateFromBatch(state.aggregate_state, -1,
                                                    resident_batch.Get(), -1);
        }
        idx_t resident_byte_size = 0;
        for (auto &column : columns) {
            if (column.Active()) {
                resident_byte_size += column.ResidentByteSize();
            }
        }
        if (state.AdoptResidentBatch(resident_batch.Get(), std::move(resident_slots),
                                     resident_byte_size)) {
            resident_batch.Release();
        }
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

    void FlushOrdered(TqexExecutionSourceState &state) {
        if (Empty()) {
            return;
        }
        D_ASSERT(plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN);
        NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
        vector<int32_t> resident_slots(plan.runtime_input_count, -1);
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active()) {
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
        ApplyPreparedScalarPrograms(plan, resident_batch.Get(), resident_slots);

        vector<tqex_sort_batch_key_spec> sort_keys;
        sort_keys.reserve(plan.ordered_sort_keys.size());
        for (auto &key : plan.ordered_sort_keys) {
            if (key.source_index >= resident_slots.size() || resident_slots[key.source_index] < 0) {
                throw InternalException("native ordered scan sort key is not materialized");
            }
            sort_keys.push_back({resident_slots[key.source_index], SortScalarTypeForLogical(key.type),
                                 key.order_type != 0 ? 1 : 0, key.null_order != 0 ? 1 : 0});
        }
        const auto window_limit = OrderedWindowLimit(plan);
        auto selected_rows = plan.aggregate_backend->SortRowIndicesBatch(
            resident_batch.Get(), sort_keys, NumericCast<int64_t>(window_limit), 0);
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

        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

private:
    const NativePlan &plan;
    idx_t row_count;
    idx_t target_rows;
    vector<NativeHostColumnBuffer> columns;
};

class NativeGroupedScanMorsel {
public:
    explicit NativeGroupedScanMorsel(const NativePlan &plan_p)
        : plan(plan_p), row_count(0),
          target_rows(GroupedScanTargetRows(plan)),
          columns(plan.scan->output_types.size()) {
        if (plan.requires_group_key_encoding && !plan.grouped_keys.empty()) {
            for (auto &key : plan.grouped_keys) {
                D_ASSERT(key.runtime_source_index < plan.runtime_input_count);
                if (key.runtime_source_index < columns.size()) {
                    columns[key.runtime_source_index].Initialize(
                        key.logical_type.id(),
                        BatchScalarTypeForLogical(key.logical_type));
                }
            }
        } else {
            D_ASSERT(plan.grouped_group_key_input_index < columns.size());
            columns[plan.grouped_group_key_input_index].Initialize(
                plan.grouped_group_key_type.id(),
                plan.requires_group_key_encoding
                    ? BatchScalarTypeForLogical(plan.grouped_group_key_type)
                    : plan.grouped_group_key_scalar_type);
        }
        for (auto &aggregate : plan.grouped_aggregates) {
            if (aggregate.string_min) {
                if (aggregate.runtime_input_index >= columns.size() ||
                    plan.scan->output_types[aggregate.runtime_input_index]
                            .id() != LogicalTypeId::VARCHAR) {
                    throw InternalException(
                        "native grouped string MIN input is not a direct VARCHAR scan column");
                }
                columns[aggregate.runtime_input_index].Initialize(
                    LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
                continue;
            }
            if (aggregate.backend_spec.input_index >= 0 &&
                NumericCast<idx_t>(aggregate.backend_spec.input_index) < columns.size()) {
                const auto index = NumericCast<idx_t>(aggregate.backend_spec.input_index);
                columns[index].Initialize(plan.scan->output_types[index].id(),
                                          aggregate.backend_spec.scalar_type);
            }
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
        for (auto &transform : plan.string_transforms) {
            if (transform.input_index >= columns.size() ||
                transform.output_index < columns.size() ||
                transform.output_index >= plan.runtime_input_count ||
                plan.scan->output_types[transform.input_index].id() !=
                    LogicalTypeId::VARCHAR) {
                throw InternalException(
                    "native grouped string transform runtime mapping is invalid");
            }
            columns[transform.input_index].Initialize(
                LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
        }
    }

    void Append(DataChunk &chunk) {
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active()) {
                columns[column].Append(chunk.data[column], chunk.size());
            }
        }
        row_count += chunk.size();
    }

    bool WouldExceedStringBudget(DataChunk &chunk) const {
        idx_t current_bytes = 0;
        idx_t incoming_bytes = 0;
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active() ||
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

    bool Full() const {
        return row_count >= target_rows;
    }

    bool Empty() const {
        return row_count == 0;
    }

    void Flush(TqexExecutionSourceState &state) {
        if (Empty()) {
            return;
        }
        D_ASSERT(state.grouped_state);
        NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
        vector<int32_t> resident_slots(plan.runtime_input_count, -1);
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active()) {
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
        ApplyPreparedScalarPrograms(plan, resident_batch.Get(), resident_slots);
        ApplyPreparedStringTransforms(plan, resident_batch.Get(), resident_slots);
        vector<bool> updated(plan.runtime_input_count, false);
        bool count_star = false;
        if (plan.grouped_group_key_input_index >= resident_slots.size() ||
            resident_slots[plan.grouped_group_key_input_index] < 0) {
            throw InternalException(
                "native grouped resident group-key slot is unavailable");
        }
        int32_t group_slot = resident_slots[plan.grouped_group_key_input_index];
        int64_t active_group_count = -1;
        if (plan.requires_group_key_encoding) {
            if (plan.grouped_keys.size() > 1) {
                if (!state.grouped_composite_group_key_program) {
                    throw InternalException(
                        "native grouped top-n requires a composite group key encoding program");
                }
                vector<int32_t> key_slots;
                key_slots.reserve(plan.grouped_keys.size());
                for (auto &key : plan.grouped_keys) {
                    const auto slot = resident_slots[key.runtime_source_index];
                    if (slot < 0) {
                        throw InternalException(
                            "native grouped top-n composite key slot is unavailable");
                    }
                    key_slots.push_back(slot);
                }
                group_slot = plan.aggregate_backend->EncodeCompositeGroupKeyBatch(
                    *state.grouped_composite_group_key_program,
                    resident_batch.Get(), key_slots);
                active_group_count = plan.aggregate_backend->ActiveGroupCount(
                    *state.grouped_composite_group_key_program);
            } else {
                if (!state.grouped_group_key_program) {
                    throw InternalException(
                        "native grouped top-n requires a group key encoding program");
                }
                group_slot = plan.aggregate_backend->EncodeGroupKeyBatch(
                    *state.grouped_group_key_program, resident_batch.Get(), group_slot);
                active_group_count = plan.aggregate_backend->ActiveGroupCount(
                    *state.grouped_group_key_program);
            }
            if (active_group_count < 0 ||
                active_group_count > plan.grouped_group_count) {
                throw InternalException(
                    "native grouped morsel active group count exceeds its configured maximum");
            }
            plan.aggregate_backend->ReserveGroupedAggregate(
                *state.grouped_state, active_group_count);
            for (auto &program : state.grouped_string_min_programs) {
                if (program) {
                    plan.aggregate_backend->ReserveGroupedStringMin(
                        *program, active_group_count);
                }
            }
        }
        for (idx_t aggregate_index = 0;
             aggregate_index < plan.grouped_aggregates.size();
             aggregate_index++) {
            const auto &aggregate = plan.grouped_aggregates[aggregate_index];
            if (!aggregate.string_min) {
                continue;
            }
            if (aggregate_index >= state.grouped_string_min_programs.size() ||
                !state.grouped_string_min_programs[aggregate_index] ||
                aggregate.runtime_input_index >= resident_slots.size() ||
                resident_slots[aggregate.runtime_input_index] < 0) {
                throw InternalException(
                    "native grouped string MIN resident input is unavailable");
            }
            plan.aggregate_backend->UpdateGroupedStringMinFromBatch(
                *state.grouped_string_min_programs[aggregate_index],
                resident_batch.Get(), group_slot,
                resident_slots[aggregate.runtime_input_index]);
        }
        for (auto output_index :
             plan.grouped_numeric_aggregate_output_indices) {
            if (output_index >= plan.grouped_aggregates.size()) {
                throw InternalException(
                    "native grouped numeric aggregate mapping is out of range");
            }
            const auto &aggregate = plan.grouped_aggregates[output_index];
            const auto input_index = aggregate.backend_spec.input_index;
            if (input_index < 0) {
                count_star = true;
                continue;
            }
            const auto index = NumericCast<idx_t>(input_index);
            if (index >= updated.size() || index >= resident_slots.size() ||
                resident_slots[index] < 0) {
                throw InternalException(
                    "native grouped numeric aggregate resident input is unavailable");
            }
            if (!updated[index]) {
                plan.aggregate_backend->UpdateGroupedFromBatch(
                    *state.grouped_state, input_index, resident_batch.Get(),
                    group_slot, resident_slots[index]);
                updated[index] = true;
            }
        }
        if (count_star) {
            plan.aggregate_backend->UpdateGroupedFromBatch(
                *state.grouped_state, -1, resident_batch.Get(), group_slot, -1);
        }
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

private:
    const NativePlan &plan;
    idx_t row_count;
    idx_t target_rows;
    vector<NativeHostColumnBuffer> columns;
};

idx_t GroupedKeyCount(const NativePlan &plan) {
    return plan.grouped_keys.empty() ? 1 : plan.grouped_keys.size();
}

const LogicalType &GroupedKeyType(const NativePlan &plan, idx_t key_index) {
    if (!plan.grouped_keys.empty()) {
        if (key_index >= plan.grouped_keys.size()) {
            throw InternalException("native grouped key index is out of range");
        }
        return plan.grouped_keys[key_index].logical_type;
    }
    if (key_index != 0) {
        throw InternalException("native grouped key index is out of range");
    }
    return plan.grouped_group_key_type;
}

Value GroupedKeyValue(const LogicalType &type, int64_t group_id) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(group_id));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(group_id));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(group_id));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(group_id);
    case LogicalTypeId::UTINYINT:
        return Value::UTINYINT(NumericCast<uint8_t>(group_id));
    case LogicalTypeId::USMALLINT:
        return Value::USMALLINT(NumericCast<uint16_t>(group_id));
    case LogicalTypeId::UINTEGER:
        return Value::UINTEGER(NumericCast<uint32_t>(group_id));
    case LogicalTypeId::UBIGINT:
        return Value::UBIGINT(NumericCast<uint64_t>(group_id));
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(group_id)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(group_id));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(group_id));
    default:
        throw InternalException("unsupported grouped key output type");
    }
}

Value GroupedCompositeKeyValue(
    const NativeGroupedKeySpec &key,
    const NativeDenseCompositeComponent &component, idx_t row_index,
    idx_t row_count) {
    if (component.dense_ids.size() != row_count ||
        component.validity.size() != row_count || row_index >= row_count ||
        component.scalar_type != key.encoder_scalar_type) {
        throw InternalException(
            "native grouped composite component does not match its output window");
    }
    const auto validity = component.validity[row_index];
    if (validity != 0 && validity != 1) {
        throw InternalException(
            "native grouped composite component validity is not boolean");
    }
    if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
        if (!component.values.empty() ||
            component.offsets.size() != row_count + 1) {
            throw InternalException(
                "native grouped composite VARCHAR component is not packed");
        }
        const auto start = component.offsets[row_index];
        const auto end = component.offsets[row_index + 1];
        if (start < 0 || end < start ||
            NumericCast<uint64_t>(end) >
                NumericCast<uint64_t>(component.bytes.size())) {
            throw InternalException(
                "native grouped composite VARCHAR offsets are out of range");
        }
        if (validity == 0) {
            if (start != end) {
                throw InternalException(
                    "native grouped composite VARCHAR NULL payload is not empty");
            }
            return Value(key.logical_type);
        }
        string value;
        if (end > start) {
            value.assign(
                reinterpret_cast<const char *>(component.bytes.data() + start),
                NumericCast<idx_t>(end - start));
        }
        return Value(std::move(value));
    }
    if (component.values.size() != row_count || !component.offsets.empty() ||
        !component.bytes.empty()) {
        throw InternalException(
            "native grouped composite numeric component is not dense");
    }
    if (validity == 0) {
        if (component.values[row_index] != 0) {
            throw InternalException(
                "native grouped composite numeric NULL is not canonical zero");
        }
        return Value(key.logical_type);
    }
    return GroupedKeyValue(key.logical_type, component.values[row_index]);
}

Value GroupedStringKeyValue(const NativeDenseStringKeys &group_values,
                            idx_t row_index, idx_t group_count) {
    if (group_values.offsets.size() != group_count + 1) {
        throw InternalException(
            "native grouped string-key offsets do not match the finalized group count");
    }
    const auto start = group_values.offsets[row_index];
    const auto end = group_values.offsets[row_index + 1];
    if (start < 0 || end < start ||
        NumericCast<uint64_t>(end) > NumericCast<uint64_t>(group_values.bytes.size())) {
        throw InternalException("native grouped string-key offsets are out of range");
    }
    string value;
    if (end > start) {
        value.assign(
            reinterpret_cast<const char *>(group_values.bytes.data() + start),
            NumericCast<idx_t>(end - start));
    }
    return Value(std::move(value));
}

NativeDenseStringKeys ExportSelectedDenseStringKeys(
    const NativeAggregateBackend &backend, const NativeGroupKeyProgram &program,
    const vector<int64_t> &selected_dense_ids, idx_t active_group_count,
    int64_t null_group_id) {
    NativeDenseStringKeys result;
    result.null_group_id = null_group_id;
    if (selected_dense_ids.empty()) {
        return result;
    }

    vector<pair<int64_t, idx_t>> requests;
    requests.reserve(selected_dense_ids.size());
    for (idx_t output_index = 0; output_index < selected_dense_ids.size();
         output_index++) {
        const auto dense_id = selected_dense_ids[output_index];
        if (dense_id < 0 ||
            NumericCast<uint64_t>(dense_id) >=
                NumericCast<uint64_t>(active_group_count)) {
            throw InternalException(
                "native grouped string output dense id is out of range");
        }
        requests.emplace_back(dense_id, output_index);
    }
    std::sort(requests.begin(), requests.end());
    for (idx_t index = 1; index < requests.size(); index++) {
        if (requests[index - 1].first == requests[index].first) {
            throw InternalException(
                "native grouped string output contains a duplicate dense id");
        }
    }

    struct ExportLocation {
        idx_t range_index;
        idx_t key_index;
    };
    vector<ExportLocation> locations(selected_dense_ids.size());
    vector<NativeDenseStringKeys> ranges;
    constexpr int64_t SELECTED_STRING_MAX_BYTES = 64 * 1024 * 1024;
    int64_t selected_byte_count = 0;
    idx_t request_index = 0;
    while (request_index < requests.size()) {
        const auto range_begin = request_index;
        request_index++;
        while (request_index < requests.size() &&
               requests[request_index].first ==
                   requests[request_index - 1].first + 1) {
            request_index++;
        }
        const auto range_start = requests[range_begin].first;
        const auto range_count = request_index - range_begin;
        auto exported = backend.ExportDenseStringKeys(
            program, range_start, NumericCast<int64_t>(range_count));
        if (exported.null_group_id != null_group_id ||
            exported.offsets.size() != range_count + 1) {
            throw InternalException(
                "native grouped string range export is inconsistent");
        }
        const auto range_byte_count =
            NumericCast<int64_t>(exported.bytes.size());
        if (range_byte_count >
            SELECTED_STRING_MAX_BYTES - selected_byte_count) {
            throw InternalException(
                "native grouped string selected window exceeds the 64 MiB export limit");
        }
        selected_byte_count += range_byte_count;
        const auto range_index = ranges.size();
        for (idx_t index = range_begin; index < request_index; index++) {
            const auto key_index = NumericCast<idx_t>(
                requests[index].first - range_start);
            locations[requests[index].second] = {range_index, key_index};
        }
        ranges.push_back(std::move(exported));
    }

    result.offsets.reserve(selected_dense_ids.size() + 1);
    for (idx_t output_index = 0; output_index < locations.size();
         output_index++) {
        const auto &location = locations[output_index];
        if (location.range_index >= ranges.size()) {
            throw InternalException(
                "native grouped string output range is out of range");
        }
        const auto &range = ranges[location.range_index];
        if (location.key_index + 1 >= range.offsets.size()) {
            throw InternalException(
                "native grouped string output key is out of range");
        }
        const auto start = range.offsets[location.key_index];
        const auto end = range.offsets[location.key_index + 1];
        if (start < 0 || end < start ||
            NumericCast<uint64_t>(end) >
                NumericCast<uint64_t>(range.bytes.size())) {
            throw InternalException(
                "native grouped string output offsets are out of range");
        }
        const auto byte_count = NumericCast<idx_t>(end - start);
        if (byte_count > result.bytes.max_size() - result.bytes.size()) {
            throw InternalException(
                "native grouped string output exceeds host capacity");
        }
        result.bytes.insert(
            result.bytes.end(), range.bytes.begin() + NumericCast<idx_t>(start),
            range.bytes.begin() + NumericCast<idx_t>(end));
        result.offsets.push_back(NumericCast<int64_t>(result.bytes.size()));
    }
    return result;
}

vector<int64_t> ExportSelectedDenseNumericKeys(
    const NativeAggregateBackend &backend, const NativeGroupKeyProgram &program,
    const vector<int64_t> &selected_dense_ids, idx_t active_group_count) {
    vector<int64_t> result(selected_dense_ids.size());
    if (selected_dense_ids.empty()) {
        return result;
    }
    vector<pair<int64_t, idx_t>> requests;
    requests.reserve(selected_dense_ids.size());
    for (idx_t output_index = 0; output_index < selected_dense_ids.size();
         output_index++) {
        const auto dense_id = selected_dense_ids[output_index];
        if (dense_id < 0 ||
            NumericCast<uint64_t>(dense_id) >=
                NumericCast<uint64_t>(active_group_count)) {
            throw InternalException(
                "native grouped numeric output dense id is out of range");
        }
        requests.emplace_back(dense_id, output_index);
    }
    std::sort(requests.begin(), requests.end());
    for (idx_t index = 1; index < requests.size(); index++) {
        if (requests[index - 1].first == requests[index].first) {
            throw InternalException(
                "native grouped numeric output contains a duplicate dense id");
        }
    }
    idx_t request_index = 0;
    while (request_index < requests.size()) {
        const auto range_begin = request_index;
        request_index++;
        while (request_index < requests.size() &&
               requests[request_index].first ==
                   requests[request_index - 1].first + 1) {
            request_index++;
        }
        const auto range_start = requests[range_begin].first;
        const auto range_count = request_index - range_begin;
        const auto exported = backend.ExportDenseKeys(
            program, range_start, NumericCast<int64_t>(range_count));
        if (exported.size() != range_count) {
            throw InternalException(
                "native grouped numeric range export is incomplete");
        }
        for (idx_t index = range_begin; index < request_index; index++) {
            const auto key_index = NumericCast<idx_t>(
                requests[index].first - range_start);
            result[requests[index].second] = exported[key_index];
        }
    }
    return result;
}

vector<NativeDenseCompositeComponent> ExportSelectedDenseCompositeKeys(
    const NativeAggregateBackend &backend,
    const NativeCompositeGroupKeyProgram &program,
    const vector<NativeGroupedKeySpec> &grouped_keys,
    const vector<int64_t> &selected_dense_ids, idx_t active_group_count) {
    if (selected_dense_ids.size() >
        NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
        throw InternalException(
            "native grouped composite output exceeds its 4096-row safety cap");
    }
    for (auto dense_id : selected_dense_ids) {
        if (dense_id < 0 ||
            NumericCast<uint64_t>(dense_id) >=
                NumericCast<uint64_t>(active_group_count)) {
            throw InternalException(
                "native grouped composite output dense id is out of range");
        }
    }
    vector<NativeDenseCompositeComponent> result;
    result.reserve(grouped_keys.size());
    for (idx_t component_index = 0; component_index < grouped_keys.size();
         ++component_index) {
        auto component = backend.ExportSelectedDenseCompositeComponent(
            program, NumericCast<int32_t>(component_index), selected_dense_ids);
        if (component.scalar_type !=
                grouped_keys[component_index].encoder_scalar_type ||
            component.dense_ids != selected_dense_ids ||
            component.validity.size() != selected_dense_ids.size()) {
            throw InternalException(
                "native grouped composite selected export is inconsistent");
        }
        if (grouped_keys[component_index].logical_type.id() ==
            LogicalTypeId::VARCHAR) {
            if (!component.values.empty() ||
                component.offsets.size() != selected_dense_ids.size() + 1 ||
                component.offsets.back() !=
                    NumericCast<int64_t>(component.bytes.size())) {
                throw InternalException(
                    "native grouped composite VARCHAR export is incomplete");
            }
        } else if (component.values.size() != selected_dense_ids.size() ||
                   !component.offsets.empty() || !component.bytes.empty()) {
            throw InternalException(
                "native grouped composite numeric export is incomplete");
        }
        result.push_back(std::move(component));
    }
    return result;
}

Value AggregateResultValue(const NativeAggregateSpec &spec,
                           const tqex_aggregate_result &result) {
    if (result.is_null) {
        return Value(spec.result_type);
    }
    switch (spec.result_type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(result.int64_value));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(result.int64_value));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(result.int64_value));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(result.int64_value);
    case LogicalTypeId::HUGEINT:
        if (result.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128) {
            throw InternalException("native HUGEINT aggregate result is not INT128");
        }
        return Value::HUGEINT(hugeint_t(result.int128_upper, result.int128_lower));
    case LogicalTypeId::DECIMAL:
        if (result.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128 ||
            spec.result_type.InternalType() != PhysicalType::INT128) {
            throw InternalException("native DECIMAL aggregate result is not INT128");
        }
        return Value::DECIMAL(
            hugeint_t(result.int128_upper, result.int128_lower),
            DecimalType::GetWidth(spec.result_type),
            DecimalType::GetScale(spec.result_type));
    case LogicalTypeId::FLOAT:
        return Value::FLOAT(static_cast<float>(result.double_value));
    case LogicalTypeId::DOUBLE:
        return Value::DOUBLE(result.double_value);
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(result.int64_value)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(result.int64_value));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(result.int64_value));
    default:
        throw InternalException("unsupported native aggregate result type");
    }
}

Value GroupedAggregateResultValue(const NativeGroupedAggregateSpec &spec,
                                  const tqex_grouped_aggregate_result &result) {
    if (result.is_null) {
        return Value(spec.result_type);
    }
    switch (spec.result_type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(result.int64_value));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(result.int64_value));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(result.int64_value));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(result.int64_value);
    case LogicalTypeId::HUGEINT:
        if (result.value_kind != TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
            throw InternalException("native HUGEINT grouped aggregate result is not INT128");
        }
        return Value::HUGEINT(hugeint_t(result.int128_upper, result.int128_lower));
    case LogicalTypeId::DECIMAL:
        if (result.value_kind != TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128 ||
            spec.result_type.InternalType() != PhysicalType::INT128) {
            throw InternalException("native DECIMAL grouped aggregate result is not INT128");
        }
        return Value::DECIMAL(hugeint_t(result.int128_upper, result.int128_lower),
                              DecimalType::GetWidth(spec.result_type),
                              DecimalType::GetScale(spec.result_type));
    case LogicalTypeId::FLOAT:
        return Value::FLOAT(static_cast<float>(result.double_value));
    case LogicalTypeId::DOUBLE:
        return Value::DOUBLE(result.double_value);
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(result.int64_value)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(result.int64_value));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(result.int64_value));
    default:
        throw InternalException("unsupported native grouped aggregate result type");
    }
}

LogicalType GroupedOutputSourceType(const NativePlan &plan, idx_t source) {
    const auto key_count = GroupedKeyCount(plan);
    if (source < key_count) {
        return GroupedKeyType(plan, source);
    }
    const auto aggregate_index = source - key_count;
    if (aggregate_index >= plan.grouped_aggregates.size()) {
        throw InternalException("native grouped output source is out of range");
    }
    return plan.grouped_aggregates[aggregate_index].result_type;
}

idx_t GroupedNumericStateIndex(const NativePlan &plan,
                               idx_t sql_aggregate_index) {
    for (idx_t numeric_index = 0;
         numeric_index <
             plan.grouped_numeric_aggregate_output_indices.size();
         numeric_index++) {
        if (plan.grouped_numeric_aggregate_output_indices[numeric_index] ==
            sql_aggregate_index) {
            return numeric_index;
        }
    }
    throw InternalException(
        "native grouped SQL aggregate has no numeric backend mapping");
}

Value GroupedStringAggregateValue(
    const NativeSelectedGroupedStrings &result, idx_t row_index,
    int64_t expected_group_id) {
    const auto row_count = result.group_ids.size();
    if (row_index >= row_count || result.validity.size() != row_count ||
        result.offsets.size() != row_count + 1 ||
        result.group_ids[row_index] != expected_group_id) {
        throw InternalException(
            "native grouped string MIN selected result layout is invalid");
    }
    if (result.validity[row_index] == 0) {
        return Value(LogicalType::VARCHAR);
    }
    if (result.validity[row_index] != 1) {
        throw InternalException(
            "native grouped string MIN validity is not boolean");
    }
    const auto start = result.offsets[row_index];
    const auto end = result.offsets[row_index + 1];
    if (start < 0 || end < start ||
        NumericCast<uint64_t>(end) >
            NumericCast<uint64_t>(result.bytes.size())) {
        throw InternalException(
            "native grouped string MIN offsets are out of range");
    }
    string value;
    if (end > start) {
        value.assign(
            reinterpret_cast<const char *>(result.bytes.data() + start),
            NumericCast<idx_t>(end - start));
    }
    return Value(std::move(value));
}

Value GroupedOutputSourceValue(const NativePlan &plan, idx_t source, idx_t row_index,
                               const vector<int64_t> &group_values,
                               const NativeDenseStringKeys &string_group_values,
                               const vector<NativeDenseCompositeComponent> &composite_group_values,
                               const vector<NativeSelectedGroupedStrings> &string_aggregate_results,
                               const vector<tqex_grouped_aggregate_result> &results,
                               idx_t group_count, idx_t key_output_row_index,
                               idx_t key_output_row_count, idx_t result_row_index,
                               idx_t result_group_count, int64_t null_group_id) {
    if (row_index >= group_count) {
        throw InternalException("native grouped output row is out of range");
    }
    const auto key_count = GroupedKeyCount(plan);
    if (source < key_count) {
        if (key_count > 1) {
            if (source >= composite_group_values.size()) {
                throw InternalException(
                    "native grouped composite output component is unavailable");
            }
            return GroupedCompositeKeyValue(
                plan.grouped_keys[source], composite_group_values[source],
                key_output_row_index, key_output_row_count);
        }
        const auto &key_type = GroupedKeyType(plan, 0);
        if (key_type.id() == LogicalTypeId::VARCHAR) {
            if (key_output_row_index >= key_output_row_count) {
                throw InternalException(
                    "native grouped string output row is out of range");
            }
            if (null_group_id >= 0 &&
                NumericCast<int64_t>(row_index) == null_group_id) {
                return Value(key_type);
            }
            return GroupedStringKeyValue(string_group_values,
                                         key_output_row_index,
                                         key_output_row_count);
        }
        if (null_group_id >= 0 && NumericCast<int64_t>(row_index) == null_group_id) {
            return Value(key_type);
        }
        const auto group_value_index = plan.requires_group_key_encoding
                                           ? key_output_row_index
                                           : row_index;
        if (group_value_index >= group_values.size()) {
            throw InternalException("native numeric grouped output row is out of range");
        }
        return GroupedKeyValue(key_type, group_values[group_value_index]);
    }
    const auto aggregate_index = source - key_count;
    if (aggregate_index >= plan.grouped_aggregates.size()) {
        throw InternalException("native grouped output source is out of range");
    }
    const auto &aggregate = plan.grouped_aggregates[aggregate_index];
    if (aggregate.string_min) {
        if (aggregate_index >= string_aggregate_results.size()) {
            throw InternalException(
                "native grouped string MIN result is unavailable");
        }
        return GroupedStringAggregateValue(
            string_aggregate_results[aggregate_index], result_row_index,
            NumericCast<int64_t>(row_index));
    }
    if (result_row_index >= result_group_count) {
        throw InternalException("native grouped aggregate result row is out of range");
    }
    const auto numeric_index =
        GroupedNumericStateIndex(plan, aggregate_index);
    const auto result_index =
        numeric_index * result_group_count + result_row_index;
    if (result_index >= results.size()) {
        throw InternalException("native grouped aggregate result index is out of range");
    }
    return GroupedAggregateResultValue(aggregate, results[result_index]);
}

void InitializeGroupedCandidateColumns(TqexExecutionSourceState &state, const NativePlan &plan,
                                      idx_t row_count) {
    if (!state.grouped_order_candidate_columns.empty()) {
        return;
    }
    state.grouped_order_candidate_columns.resize(plan.grouped_order_sources.size());
    for (idx_t source_index = 0; source_index < plan.grouped_order_sources.size();
         source_index++) {
        const auto source = plan.grouped_order_sources[source_index];
        const auto type = GroupedOutputSourceType(plan, source);
        int32_t scalar_type = 0;
        if (!TryMapBatchScalarType(type, scalar_type)) {
            throw InternalException("native grouped ORDER BY source type is not supported");
        }
        state.grouped_order_candidate_columns[source_index].Initialize(type.id(), scalar_type,
                                                                      row_count);
    }
}

Value LinearAggregateResultValue(const LogicalType &type,
                                 const tqex_linear_aggregate_result &result) {
    if (result.is_null) {
        return Value(type);
    }
    if (type.id() != LogicalTypeId::HUGEINT ||
        result.value_kind != TQEX_LINEAR_AGGREGATE_VALUE_KIND_INT128) {
        throw InternalException("native linear aggregate result type is not HUGEINT/INT128");
    }
    return Value::HUGEINT(hugeint_t(result.int128_upper, result.int128_lower));
}

Value DecimalAffineResultValue(const LogicalType &type,
                               const tqex_decimal_affine_product_sum_result &result) {
    if (result.is_null) {
        return Value(type);
    }
    if (type.InternalType() != PhysicalType::INT128) {
        throw InternalException("native decimal affine aggregate result is not INT128");
    }
    return Value::DECIMAL(hugeint_t(result.int128_upper, result.int128_lower),
                          DecimalType::GetWidth(type), DecimalType::GetScale(type));
}

Value PostAggregateRatioValue(const NativePostAggregateRatioSpec &spec,
                              const vector<tqex_decimal_affine_product_sum_result> &results) {
    if (spec.numerator_index >= results.size() || spec.denominator_index >= results.size()) {
        throw InternalException("native post aggregate ratio references an invalid aggregate slot");
    }
    const auto &numerator = results[spec.numerator_index];
    const auto &denominator = results[spec.denominator_index];
    if (numerator.is_null || denominator.is_null) {
        return Value(spec.result_type);
    }
    long double numerator_raw = 0;
    long double denominator_raw = 0;
    if (!Hugeint::TryCast(hugeint_t(numerator.int128_upper, numerator.int128_lower),
                          numerator_raw) ||
        !Hugeint::TryCast(hugeint_t(denominator.int128_upper, denominator.int128_lower),
                          denominator_raw)) {
        throw InternalException("native Q14 ratio cannot convert its DECIMAL carrier");
    }
    if (denominator_raw == 0.0L) {
        return Value(spec.result_type);
    }
    auto value = Value::DOUBLE(static_cast<double>(spec.multiplier * numerator_raw /
                                                  denominator_raw));
    if (spec.result_type.id() != LogicalTypeId::DOUBLE) {
        value = value.DefaultCastAs(spec.result_type);
    }
    return value;
}

} // namespace

void ClearTqexResidentCache(const TqexClientContextState *owner) {
    lock_guard<mutex> guard(resident_q6_cache_lock);
    if (!resident_q6_cache) {
        return;
    }
    auto cache_owner = resident_q6_cache->owner.lock();
    if (!cache_owner || cache_owner.get() == owner) {
        DestroyResidentQ6Cache();
    }
}

PhysicalTqexExecution::PhysicalTqexExecution(vector<LogicalType> types,
                                             idx_t estimated_cardinality,
                                             unique_ptr<NativePlan> native_plan_p,
                                             shared_ptr<TqexClientContextState> hook_state_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types), estimated_cardinality),
      native_plan(std::move(native_plan_p)), hook_state(std::move(hook_state_p)) {
}

string PhysicalTqexExecution::GetName() const {
    return "TQEX_EXECUTION";
}

unique_ptr<GlobalSourceState> PhysicalTqexExecution::GetGlobalSourceState(ClientContext &context) const {
    try {
        return make_uniq<TqexExecutionSourceState>(context, *native_plan, hook_state);
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    }
}

unique_ptr<LocalSourceState> PhysicalTqexExecution::GetLocalSourceState(
    ExecutionContext &context, GlobalSourceState &global_state) const {
    try {
        return make_uniq<TqexExecutionLocalSourceState>(
            context, global_state.Cast<TqexExecutionSourceState>(), *native_plan);
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    }
}

SourceResultType PhysicalTqexExecution::GetData(ExecutionContext &context, DataChunk &chunk,
                                                OperatorSourceInput &input) const {
    auto &state = input.global_state.Cast<TqexExecutionSourceState>();
    try {
        if (native_plan->kind != NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            native_plan->kind != NativePlanKind::FILTERED_SCAN) {
            if (state.emitted) {
                return SourceResultType::FINISHED;
            }
            state.emitted = true;
        }
        if (native_plan->kind == NativePlanKind::EMPTY_RESULT) {
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::FILTERED_SCAN) {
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
                auto &scan = *native_plan->scan;
                DataChunk scan_chunk;
                scan_chunk.Initialize(context.client, scan.output_types);
                NativeScanMorsel morsel(*native_plan);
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
        if (native_plan->kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN) {
            idx_t scan_time_ns = 0;
            idx_t append_time_ns = 0;
            idx_t compute_time_ns = 0;
            if (state.resident_cache_hit) {
                D_ASSERT(state.resident_cache_entry);
                D_ASSERT(IsQ6ResidentCacheShape(*native_plan));
                auto phase_start = std::chrono::steady_clock::now();
                auto &aggregate = native_plan->aggregates[0];
                const auto lhs_index = NumericCast<idx_t>(aggregate.backend_spec.input_index);
                const auto rhs_index =
                    NumericCast<idx_t>(aggregate.decimal_rhs_input_index);
                for (auto &cached : state.resident_cache_entry->batches) {
                    native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                    ApplyPreparedScalarPrograms(*native_plan, cached.batch,
                                                cached.resident_slots);
                    native_plan->aggregate_backend->UpdateDecimalProductSumFromBatch(
                        *state.decimal_product_sum_programs[0], cached.batch,
                        cached.resident_slots[lhs_index], cached.resident_slots[rhs_index]);
                }
                compute_time_ns = NumericCast<idx_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - phase_start)
                        .count());
            } else {
                auto &local_state = input.local_state.Cast<TqexExecutionLocalSourceState>();
                auto &scan = *native_plan->scan;
                DataChunk scan_chunk;
                scan_chunk.Initialize(context.client, scan.output_types);
                NativeScanMorsel morsel(*native_plan);
                while (true) {
                    scan_chunk.Reset();
                    TableFunctionInput function_input(
                        scan.bind_data.get(), local_state.scan_local_state.get(),
                        state.scan_global_state.get());
                    auto phase_start = std::chrono::steady_clock::now();
                    scan.function.function(context.client, function_input, scan_chunk);
                    scan_time_ns += NumericCast<idx_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - phase_start)
                            .count());
                    if (scan_chunk.size() == 0) {
                        break;
                    }
                    phase_start = std::chrono::steady_clock::now();
                    if (morsel.WouldExceedStringBudget(scan_chunk)) {
                        append_time_ns += NumericCast<idx_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - phase_start)
                                .count());
                        phase_start = std::chrono::steady_clock::now();
                        morsel.Flush(state);
                        compute_time_ns += NumericCast<idx_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - phase_start)
                                .count());
                        phase_start = std::chrono::steady_clock::now();
                    }
                    morsel.Append(scan_chunk);
                    append_time_ns += NumericCast<idx_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - phase_start)
                            .count());
                    if (morsel.Full()) {
                        phase_start = std::chrono::steady_clock::now();
                        morsel.Flush(state);
                        compute_time_ns += NumericCast<idx_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - phase_start)
                                .count());
                    }
                }
                auto phase_start = std::chrono::steady_clock::now();
                morsel.Flush(state);
                compute_time_ns += NumericCast<idx_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - phase_start)
                        .count());
            }
            auto phase_start = std::chrono::steady_clock::now();
            state.aggregate_results = native_plan->aggregate_backend->Finalize(
                state.aggregate_state, native_plan->aggregates.size());
            compute_time_ns += NumericCast<idx_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - phase_start)
                    .count());
            hook_state->RecordNativeProfile(scan_time_ns, append_time_ns,
                                            compute_time_ns);
            for (idx_t aggregate_index = 0;
                 aggregate_index < native_plan->aggregates.size(); aggregate_index++) {
                auto &result = state.aggregate_results[aggregate_index];
                if (native_plan->aggregates[aggregate_index].string_distinct) {
                    D_ASSERT(aggregate_index < state.string_distinct_programs.size());
                    result = {};
                    result.status = 0;
                    result.is_null = 0;
                    result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                    result.int64_value = native_plan->aggregate_backend->FinalizeStringDistinct(
                        *state.string_distinct_programs[aggregate_index]);
                } else if (native_plan->aggregates[aggregate_index].decimal_product_sum) {
                    D_ASSERT(aggregate_index < state.decimal_product_sum_programs.size());
                    const auto decimal_result =
                        native_plan->aggregate_backend->FinalizeDecimalProductSum(
                            *state.decimal_product_sum_programs[aggregate_index]);
                    result = {};
                    result.status = decimal_result.status;
                    result.is_null = decimal_result.is_null;
                    result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                    result.int128_lower = decimal_result.int128_lower;
                    result.int128_upper = decimal_result.int128_upper;
                }
            }
            chunk.SetCardinality(1);
            D_ASSERT(native_plan->aggregate_output_indices.size() == chunk.ColumnCount());
            for (idx_t output_index = 0; output_index < native_plan->aggregate_output_indices.size();
                 output_index++) {
                const auto aggregate_index = native_plan->aggregate_output_indices[output_index];
                D_ASSERT(aggregate_index < native_plan->aggregates.size());
                auto output_spec = native_plan->aggregates[aggregate_index];
                output_spec.result_type = native_plan->types[output_index];
                chunk.SetValue(output_index, 0,
                               AggregateResultValue(output_spec,
                                                    state.aggregate_results[aggregate_index]));
            }
            state.CompleteResidentCacheBuild();
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
            auto &local_state = input.local_state.Cast<TqexExecutionLocalSourceState>();
            auto &scan = *native_plan->scan;
            DataChunk scan_chunk;
            scan_chunk.Initialize(context.client, scan.output_types);
            NativeScanMorsel morsel(*native_plan);
            while (true) {
                scan_chunk.Reset();
                TableFunctionInput function_input(scan.bind_data.get(),
                                                  local_state.scan_local_state.get(),
                                                  state.scan_global_state.get());
                scan.function.function(context.client, function_input, scan_chunk);
                if (scan_chunk.size() == 0) {
                    break;
                }
                morsel.Append(scan_chunk);
                if (morsel.Full()) {
                    morsel.Flush(state);
                }
            }
            morsel.Flush(state);
            state.linear_aggregate_results = native_plan->aggregate_backend->FinalizeLinear(
                *state.linear_aggregate_program,
                native_plan->linear_aggregate_specs.size());
            D_ASSERT(state.linear_aggregate_results.size() == chunk.ColumnCount());
            D_ASSERT(native_plan->types.size() == chunk.ColumnCount());
            chunk.SetCardinality(1);
            for (idx_t output_index = 0; output_index < chunk.ColumnCount(); output_index++) {
                chunk.SetValue(output_index, 0,
                               LinearAggregateResultValue(
                                   native_plan->types[output_index],
                                   state.linear_aggregate_results[output_index]));
            }
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE) {
            D_ASSERT(native_plan->join);
            D_ASSERT(native_plan->aggregate_backend);
            auto append_sources = [](vector<idx_t> &destination,
                                     const vector<idx_t> &sources) {
                for (auto source : sources) {
                    if (std::find(destination.begin(), destination.end(), source) ==
                        destination.end()) {
                        destination.push_back(source);
                    }
                }
            };
            auto slots_for_sources = [](const vector<int32_t> &resident_slots,
                                        const vector<idx_t> &sources,
                                        const char *label) {
                vector<int32_t> slots;
                slots.reserve(sources.size());
                for (auto source : sources) {
                    if (source >= resident_slots.size() || resident_slots[source] < 0) {
                        throw InternalException("native Q14 %s source is not resident", label);
                    }
                    slots.push_back(resident_slots[source]);
                }
                return slots;
            };

            vector<idx_t> build_sources;
            append_sources(build_sources, native_plan->join->build_key_sources);
            append_sources(build_sources, native_plan->join->build_payload_sources);
            auto &build_scan = *native_plan->join->build_scan;
            auto build_runtime = CreateNativeScanRuntimeState(context, build_scan);
            NativeJoinMorsel build_morsel(build_scan, build_sources,
                                          NATIVE_JOIN_BUILD_MAX_ROWS);
            DataChunk build_chunk;
            build_chunk.Initialize(context.client, build_scan.output_types);
            while (true) {
                build_chunk.Reset();
                TableFunctionInput function_input(build_scan.bind_data.get(),
                                                  build_runtime.local_state.get(),
                                                  build_runtime.global_state.get());
                build_scan.function.function(context.client, function_input, build_chunk);
                if (build_chunk.size() == 0) {
                    break;
                }
                if (build_morsel.RowCount() > NATIVE_JOIN_BUILD_MAX_ROWS - build_chunk.size()) {
                    throw OutOfMemoryException(
                        "native Q14 build side exceeds the %llu-row safety cap",
                        NATIVE_JOIN_BUILD_MAX_ROWS);
                }
                if (build_morsel.WouldExceedStringBudget(build_chunk) &&
                    !build_morsel.Empty()) {
                    throw OutOfMemoryException(
                        "native Q14 build side exceeds the %llu-byte string safety cap",
                        NATIVE_STRING_MORSEL_BYTES);
                }
                build_morsel.Append(build_chunk);
            }
            if (!build_morsel.Empty()) {
                NativeBatchGuard build_batch(native_plan->aggregate_backend,
                                             build_morsel.RowCount());
                state.joined_build_slots = build_morsel.PopulateBatch(
                    build_batch.Get(), native_plan->aggregate_backend);
                state.joined_build_batch = build_batch.Release();
            }

            vector<idx_t> probe_sources;
            append_sources(probe_sources, native_plan->join->probe_key_sources);
            append_sources(probe_sources, native_plan->join->probe_payload_sources);
            append_sources(probe_sources, native_plan->filter_input_indices);
            auto process_probe_morsel = [&](NativeJoinMorsel &probe_morsel) {
                if (probe_morsel.Empty() || !state.joined_build_batch) {
                    probe_morsel.Reset();
                    return;
                }
                NativeBatchGuard probe_batch(native_plan->aggregate_backend,
                                             probe_morsel.RowCount());
                auto probe_resident_slots = probe_morsel.PopulateBatch(
                    probe_batch.Get(), native_plan->aggregate_backend);
                ApplyPreparedScalarPrograms(*native_plan, probe_batch.Get(),
                                            probe_resident_slots);
                const auto build_key_slots = slots_for_sources(
                    state.joined_build_slots, native_plan->join->build_key_sources,
                    "build key");
                const auto build_payload_slots = slots_for_sources(
                    state.joined_build_slots, native_plan->join->build_payload_sources,
                    "build payload");
                const auto probe_key_slots = slots_for_sources(
                    probe_resident_slots, native_plan->join->probe_key_sources,
                    "probe key");
                const auto probe_payload_slots = slots_for_sources(
                    probe_resident_slots, native_plan->join->probe_payload_sources,
                    "probe payload");
                NativeBatchOwnership joined_batch;
                joined_batch.backend = native_plan->aggregate_backend;
                joined_batch.batch = native_plan->aggregate_backend->ExecuteHashJoinBatchProject(
                    state.joined_build_batch, build_key_slots, build_payload_slots,
                    probe_batch.Get(), probe_key_slots, probe_payload_slots);

                vector<int32_t> predicate_slots;
                predicate_slots.reserve(native_plan->joined_string_bools.size());
                for (idx_t predicate_index = 0;
                     predicate_index < native_plan->joined_string_bools.size();
                     predicate_index++) {
                    const auto joined_input =
                        native_plan->joined_string_bools[predicate_index].joined_input_index;
                    predicate_slots.push_back(
                        native_plan->aggregate_backend->ApplyStringFilterAppendBool(
                            *state.joined_string_bool_programs[predicate_index],
                            joined_batch.batch, NumericCast<int32_t>(joined_input)));
                }
                for (idx_t aggregate_index = 0;
                     aggregate_index < native_plan->joined_decimal_aggregates.size();
                     aggregate_index++) {
                    const auto &aggregate =
                        native_plan->joined_decimal_aggregates[aggregate_index];
                    int32_t predicate_slot = -1;
                    if (aggregate.predicate_bool_index >= 0) {
                        const auto predicate_index =
                            NumericCast<idx_t>(aggregate.predicate_bool_index);
                        if (predicate_index >= predicate_slots.size()) {
                            throw InternalException(
                                "native Q14 aggregate predicate slot is out of range");
                        }
                        predicate_slot = predicate_slots[predicate_index];
                    }
                    native_plan->aggregate_backend->UpdateDecimalAffineProductSumFromBatch(
                        *state.joined_decimal_programs[aggregate_index], joined_batch.batch,
                        NumericCast<int32_t>(aggregate.lhs_input_index),
                        NumericCast<int32_t>(aggregate.rhs_input_index), predicate_slot);
                }
                probe_morsel.Reset();
            };

            if (state.joined_build_batch) {
                auto &probe_scan = *native_plan->join->probe_scan;
                auto probe_runtime = CreateNativeScanRuntimeState(context, probe_scan);
                NativeJoinMorsel probe_morsel(probe_scan, probe_sources,
                                              NATIVE_SCAN_MORSEL_ROWS);
                DataChunk probe_chunk;
                probe_chunk.Initialize(context.client, probe_scan.output_types);
                while (true) {
                    probe_chunk.Reset();
                    TableFunctionInput function_input(probe_scan.bind_data.get(),
                                                      probe_runtime.local_state.get(),
                                                      probe_runtime.global_state.get());
                    probe_scan.function.function(context.client, function_input, probe_chunk);
                    if (probe_chunk.size() == 0) {
                        break;
                    }
                    if (probe_morsel.WouldExceedStringBudget(probe_chunk)) {
                        process_probe_morsel(probe_morsel);
                    }
                    probe_morsel.Append(probe_chunk);
                    if (probe_morsel.Full()) {
                        process_probe_morsel(probe_morsel);
                    }
                }
                process_probe_morsel(probe_morsel);
            }

            for (idx_t aggregate_index = 0;
                 aggregate_index < state.joined_decimal_programs.size(); aggregate_index++) {
                state.joined_decimal_results[aggregate_index] =
                    native_plan->aggregate_backend->FinalizeDecimalAffineProductSum(
                        *state.joined_decimal_programs[aggregate_index]);
            }
            if (native_plan->post_aggregate_ratios.size() != chunk.ColumnCount()) {
                throw InternalException(
                    "native Q14 ratio output arity differs from the physical output");
            }
            chunk.SetCardinality(1);
            for (idx_t output_index = 0;
                 output_index < native_plan->post_aggregate_ratios.size(); output_index++) {
                chunk.SetValue(output_index, 0,
                               PostAggregateRatioValue(
                                   native_plan->post_aggregate_ratios[output_index],
                                   state.joined_decimal_results));
            }
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
            if (state.ordered_scan_exhausted) {
                return SourceResultType::FINISHED;
            }
            InitializeOrderedCandidateColumns(state, *native_plan);
            if (!state.ordered_scan_prepared) {
                auto &local_state = input.local_state.Cast<TqexExecutionLocalSourceState>();
                auto &scan = *native_plan->scan;
                DataChunk scan_chunk;
                scan_chunk.Initialize(context.client, scan.output_types);
                NativeScanMorsel morsel(*native_plan);
                while (true) {
                    scan_chunk.Reset();
                    TableFunctionInput function_input(scan.bind_data.get(),
                                                      local_state.scan_local_state.get(),
                                                      state.scan_global_state.get());
                    scan.function.function(context.client, function_input, scan_chunk);
                    if (scan_chunk.size() == 0) {
                        break;
                    }
                    if (morsel.WouldExceedStringBudget(scan_chunk)) {
                        morsel.FlushOrdered(state);
                    }
                    morsel.Append(scan_chunk);
                    if (morsel.Full()) {
                        morsel.FlushOrdered(state);
                    }
                }
                morsel.FlushOrdered(state);

                const auto candidate_count = state.ordered_candidate_columns.empty()
                                                 ? idx_t(0)
                                                 : state.ordered_candidate_columns[0].RowCount();
                for (auto &column : state.ordered_candidate_columns) {
                    D_ASSERT(column.RowCount() == candidate_count);
                }
                state.ordered_sorted_indices.clear();
                state.ordered_output_offset = 0;
                if (candidate_count > 0) {
                    NativeBatchGuard sort_batch(native_plan->aggregate_backend, candidate_count);
                    vector<tqex_sort_batch_key_spec> sort_keys;
                    sort_keys.reserve(native_plan->ordered_sort_keys.size());
                    for (idx_t index = 0; index < native_plan->ordered_sort_keys.size(); index++) {
                        auto &candidate_column = state.ordered_candidate_columns[index];
                        int32_t slot = -1;
                        if (candidate_column.ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                            slot = native_plan->aggregate_backend->AddBatchStringColumn(
                                sort_batch.Get(), candidate_column.StringOffsets(),
                                candidate_column.StringBytes(),
                                candidate_column.StringByteLength(), candidate_column.Validity(),
                                nullptr);
                        } else {
                            slot = native_plan->aggregate_backend->AddBatchColumn(
                                sort_batch.Get(), candidate_column.Data(),
                                candidate_column.ScalarType(), candidate_column.Validity());
                        }
                        const auto &key_spec = native_plan->ordered_sort_keys[index];
                        sort_keys.push_back({slot, SortScalarTypeForLogical(key_spec.type),
                                             key_spec.order_type != 0 ? 1 : 0,
                                             key_spec.null_order != 0 ? 1 : 0});
                    }
                    state.ordered_sorted_indices = native_plan->aggregate_backend->SortRowIndicesBatch(
                        sort_batch.Get(), sort_keys, NumericCast<int64_t>(OrderedWindowLimit(*native_plan)),
                        0);
                    state.ordered_output_offset = NumericCast<idx_t>(
                        std::min<int64_t>(std::max<int64_t>(native_plan->ordered_offset, 0),
                                          NumericCast<int64_t>(state.ordered_sorted_indices.size())));
                }
                state.ordered_scan_prepared = true;
            }
            if (state.ordered_output_offset >= state.ordered_sorted_indices.size()) {
                state.ordered_scan_exhausted = true;
                return SourceResultType::FINISHED;
            }
            const auto output_count =
                MinValue<idx_t>(STANDARD_VECTOR_SIZE,
                                state.ordered_sorted_indices.size() - state.ordered_output_offset);
            if (native_plan->ordered_late_materialized) {
                if (native_plan->ordered_output_sources.size() != 1) {
                    throw InternalException(
                        "late-materialized ordered scan must retain exactly one rowid payload");
                }
                const auto rowid_candidate_index = native_plan->ordered_sort_keys.size();
                const auto rowid_source = native_plan->ordered_output_sources[0];
                if (rowid_source >= native_plan->scan->output_types.size()) {
                    throw InternalException(
                        "late-materialized ordered rowid source is out of range");
                }
                vector<int64_t> ordered_rowids;
                ordered_rowids.reserve(output_count);
                for (idx_t row = 0; row < output_count; row++) {
                    const auto sorted_index = NumericCast<idx_t>(
                        state.ordered_sorted_indices[state.ordered_output_offset + row]);
                    auto value = state.ordered_candidate_columns[rowid_candidate_index]
                                     .ValueAt(sorted_index,
                                              native_plan->scan->output_types[rowid_source]);
                    if (value.IsNull()) {
                        throw InternalException(
                            "late-materialized ordered scan produced a NULL rowid");
                    }
                    ordered_rowids.push_back(value.GetValue<int64_t>());
                }
                FetchLateMaterializedRows(context, chunk, *native_plan, ordered_rowids);
            } else {
                chunk.SetCardinality(output_count);
                D_ASSERT(native_plan->ordered_output_sources.size() == chunk.ColumnCount());
                for (idx_t row = 0; row < output_count; row++) {
                    const auto sorted_index =
                        state.ordered_sorted_indices[state.ordered_output_offset + row];
                    for (idx_t output_index = 0;
                         output_index < native_plan->ordered_output_sources.size(); output_index++) {
                        const auto candidate_index =
                            native_plan->ordered_sort_keys.size() + output_index;
                        chunk.SetValue(
                            output_index, row,
                            state.ordered_candidate_columns[candidate_index].ValueAt(
                                sorted_index, native_plan->types[output_index]));
                    }
                }
            }
            state.ordered_output_offset += output_count;
            if (state.ordered_output_offset >= state.ordered_sorted_indices.size()) {
                state.ordered_scan_exhausted = true;
                return SourceResultType::FINISHED;
            }
            return SourceResultType::HAVE_MORE_OUTPUT;
        }
        if (native_plan->kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            if (state.grouped_finished) {
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared) {
                auto &local_state = input.local_state.Cast<TqexExecutionLocalSourceState>();
                auto &scan = *native_plan->scan;
                DataChunk scan_chunk;
                scan_chunk.Initialize(context.client, scan.output_types);
                NativeGroupedScanMorsel morsel(*native_plan);
                while (true) {
                    scan_chunk.Reset();
                    TableFunctionInput function_input(scan.bind_data.get(),
                                                      local_state.scan_local_state.get(),
                                                      state.scan_global_state.get());
                    scan.function.function(context.client, function_input, scan_chunk);
                    if (scan_chunk.size() == 0) {
                        break;
                    }
                    if (morsel.WouldExceedStringBudget(scan_chunk)) {
                        morsel.Flush(state);
                    }
                    morsel.Append(scan_chunk);
                    if (morsel.Full()) {
                        morsel.Flush(state);
                    }
                }
                morsel.Flush(state);

                const auto aggregate_count = native_plan->grouped_aggregates.size();
                const auto numeric_aggregate_count =
                    native_plan->grouped_numeric_aggregate_output_indices.size();
                idx_t finalized_group_count =
                    NumericCast<idx_t>(native_plan->grouped_group_count);
                if (native_plan->requires_group_key_encoding) {
                    int64_t active_group_count = 0;
                    const bool composite_group_key =
                        native_plan->grouped_keys.size() > 1;
                    if (composite_group_key) {
                        if (!state.grouped_composite_group_key_program) {
                            throw InternalException(
                                "native grouped top-n has no composite group-key encoder");
                        }
                        active_group_count =
                            native_plan->aggregate_backend->ActiveGroupCount(
                                *state.grouped_composite_group_key_program);
                    } else {
                        if (!state.grouped_group_key_program) {
                            throw InternalException(
                                "native grouped top-n has no group-key encoder");
                        }
                        active_group_count =
                            native_plan->aggregate_backend->ActiveGroupCount(
                                *state.grouped_group_key_program);
                    }
                    if (active_group_count < 0 ||
                        active_group_count > native_plan->grouped_group_count) {
                        throw InternalException(
                            "native grouped top-n active group count exceeds its capacity");
                    }
                    finalized_group_count = NumericCast<idx_t>(active_group_count);
                    if (composite_group_key) {
                        state.grouped_group_values.clear();
                        state.grouped_string_group_values =
                            NativeDenseStringKeys();
                        state.grouped_null_group_id = -1;
                    } else if (native_plan->grouped_group_key_type.id() ==
                        LogicalTypeId::VARCHAR) {
                        state.grouped_group_values.clear();
                        state.grouped_null_group_id =
                            native_plan->aggregate_backend->NullGroupId(
                                *state.grouped_group_key_program);
                    } else {
                        state.grouped_group_values.clear();
                        state.grouped_string_group_values = NativeDenseStringKeys();
                        state.grouped_null_group_id =
                            native_plan->aggregate_backend->NullGroupId(
                                *state.grouped_group_key_program);
                    }
                    if (state.grouped_null_group_id < -1 ||
                        state.grouped_null_group_id >= active_group_count) {
                        throw InternalException(
                            "native grouped top-n NULL group id exceeds active groups");
                    }
                } else {
                    state.grouped_null_group_id = -1;
                    state.grouped_string_group_values = NativeDenseStringKeys();
                    state.grouped_string_output_count = 0;
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                    state.grouped_group_values.resize(finalized_group_count);
                    for (idx_t group_index = 0; group_index < finalized_group_count;
                         group_index++) {
                        state.grouped_group_values[group_index] =
                            NumericCast<int64_t>(group_index);
                    }
                }
                state.grouped_sort_indices.clear();
                state.grouped_output_offset = 0;
                state.grouped_order_candidate_columns.clear();
                if (native_plan->requires_group_key_encoding) {
                    state.grouped_finalized_group_count = finalized_group_count;
                    const auto key_count = GroupedKeyCount(*native_plan);
                    const bool unordered_limit =
                        native_plan->grouped_unordered_limit;
                    idx_t order_source = 0;
                    if (unordered_limit) {
                        if (!native_plan->grouped_order_sources.empty() ||
                            !native_plan->grouped_order_descending.empty() ||
                            !native_plan->grouped_order_nulls_first.empty() ||
                            native_plan->grouped_filtered_topn) {
                            throw InternalException(
                                "native grouped unordered LIMIT admission is inconsistent");
                        }
                    } else {
                        if (native_plan->grouped_order_sources.size() != 1) {
                            throw InternalException(
                                "native encoded grouped top-n ORDER BY admission was not enforced");
                        }
                        order_source = native_plan->grouped_order_sources[0];
                    }
                    if (native_plan->grouped_limit == 0 ||
                        native_plan->grouped_offset >=
                            NumericCast<int64_t>(finalized_group_count)) {
                        state.grouped_sort_indices.clear();
                        state.grouped_results.clear();
                    } else {
                        if (unordered_limit) {
                            const auto available =
                                NumericCast<int64_t>(finalized_group_count) -
                                native_plan->grouped_offset;
                            const auto selected_count = std::min<int64_t>(
                                native_plan->grouped_limit, available);
                            state.grouped_sort_indices.reserve(
                                NumericCast<idx_t>(selected_count));
                            for (int64_t selected = 0;
                                 selected < selected_count; selected++) {
                                state.grouped_sort_indices.push_back(
                                    native_plan->grouped_offset + selected);
                            }
                        } else if (native_plan->grouped_filtered_topn) {
                            if (order_source !=
                                key_count +
                                    native_plan
                                        ->grouped_order_avg_aggregate_index) {
                                throw InternalException(
                                    "native grouped filtered Top-N order mapping is inconsistent");
                            }
                            const auto having_aggregate_index =
                                NumericCast<int32_t>(GroupedNumericStateIndex(
                                    *native_plan,
                                    native_plan
                                        ->grouped_having_count_aggregate_index));
                            const auto order_aggregate_index =
                                NumericCast<int32_t>(GroupedNumericStateIndex(
                                    *native_plan,
                                    native_plan
                                        ->grouped_order_avg_aggregate_index));
                            state.grouped_sort_indices =
                                native_plan->aggregate_backend
                                    ->SelectGroupedFilteredTopN(
                                        *state.grouped_state,
                                        having_aggregate_index,
                                        order_aggregate_index,
                                        native_plan
                                                ->grouped_order_descending[0] !=
                                            0,
                                        native_plan
                                                ->grouped_order_nulls_first[0] !=
                                            0,
                                        native_plan
                                            ->grouped_having_count_greater_than,
                                        NumericCast<int64_t>(
                                            finalized_group_count),
                                        native_plan->grouped_limit,
                                        native_plan->grouped_offset);
                        } else if (order_source < key_count) {
                            if (key_count != 1 ||
                                native_plan->grouped_group_key_type.id() ==
                                    LogicalTypeId::VARCHAR ||
                                !state.grouped_group_key_program) {
                                throw InternalException(
                                    "native fixed-width group-key ordering admission was not enforced");
                            }
                            state.grouped_sort_indices =
                                native_plan->aggregate_backend->SelectGroupKeyTopN(
                                    *state.grouped_group_key_program,
                                    native_plan->grouped_order_descending[0] != 0,
                                    native_plan->grouped_order_nulls_first[0] != 0,
                                    native_plan->grouped_limit,
                                    native_plan->grouped_offset);
                        } else {
                            const auto order_sql_aggregate_index =
                                order_source - key_count;
                            const auto order_aggregate_index =
                                NumericCast<int32_t>(GroupedNumericStateIndex(
                                    *native_plan,
                                    order_sql_aggregate_index));
                            state.grouped_sort_indices =
                                native_plan->aggregate_backend->SelectGroupedTopN(
                                    *state.grouped_state, order_aggregate_index,
                                    native_plan->grouped_order_descending[0] != 0,
                                    native_plan->grouped_order_nulls_first[0] != 0,
                                    NumericCast<int64_t>(finalized_group_count),
                                    native_plan->grouped_limit,
                                    native_plan->grouped_offset);
                        }
                        if (numeric_aggregate_count > 0) {
                            state.grouped_results =
                                native_plan->aggregate_backend
                                    ->FinalizeGroupedSelected(
                                        *state.grouped_state,
                                        state.grouped_sort_indices);
                        } else {
                            state.grouped_results.clear();
                        }
                    }
                    const auto selected_count = state.grouped_sort_indices.size();
                    for (idx_t aggregate_index = 0;
                         aggregate_index < aggregate_count;
                         aggregate_index++) {
                        if (!native_plan->grouped_aggregates[aggregate_index]
                                 .string_min) {
                            continue;
                        }
                        if (aggregate_index >=
                                state.grouped_string_min_programs.size() ||
                            !state.grouped_string_min_programs[aggregate_index]) {
                            throw InternalException(
                                "native grouped string MIN program is unavailable at finalize");
                        }
                        state.grouped_string_min_results[aggregate_index] =
                            native_plan->aggregate_backend
                                ->FinalizeGroupedStringMinSelected(
                                    *state.grouped_string_min_programs[aggregate_index],
                                    state.grouped_sort_indices);
                    }
                    if (state.grouped_results.size() !=
                        selected_count * numeric_aggregate_count) {
                        throw InternalException(
                            "native selected grouped finalize result arity is inconsistent");
                    }
                    for (idx_t aggregate_index = 0;
                         aggregate_index < numeric_aggregate_count;
                         aggregate_index++) {
                        for (idx_t selected_index = 0;
                             selected_index < selected_count; selected_index++) {
                            const auto &selected_result = state.grouped_results[
                                aggregate_index * selected_count + selected_index];
                            if (selected_result.spec_index !=
                                    NumericCast<int32_t>(aggregate_index) ||
                                selected_result.group_index !=
                                    state.grouped_sort_indices[selected_index]) {
                                throw InternalException(
                                    "native selected grouped finalize identity is inconsistent");
                            }
                        }
                    }
                    state.grouped_encoded_output_count = selected_count;
                } else {
                    state.grouped_results =
                        native_plan->aggregate_backend->FinalizeGrouped(
                            *state.grouped_state,
                            finalized_group_count * numeric_aggregate_count);
                    vector<idx_t> retained_groups;
                    retained_groups.reserve(finalized_group_count);
                    for (idx_t group_index = 0; group_index < finalized_group_count;
                         group_index++) {
                        if (numeric_aggregate_count == 0) {
                            continue;
                        }
                        const auto &first_result = state.grouped_results[group_index];
                        if (!first_result.is_null && first_result.int64_value != 0) {
                            retained_groups.push_back(group_index);
                        }
                    }
                    vector<int64_t> compact_group_values;
                    compact_group_values.reserve(retained_groups.size());
                    for (auto group_index : retained_groups) {
                        compact_group_values.push_back(
                            state.grouped_group_values[group_index]);
                    }
                    vector<tqex_grouped_aggregate_result> compact_results;
                    compact_results.reserve(retained_groups.size() * numeric_aggregate_count);
                    for (idx_t aggregate_index = 0;
                         aggregate_index < numeric_aggregate_count;
                         aggregate_index++) {
                        for (auto group_index : retained_groups) {
                            compact_results.push_back(
                                state.grouped_results[aggregate_index * finalized_group_count +
                                                      group_index]);
                        }
                    }
                    state.grouped_group_values = std::move(compact_group_values);
                    state.grouped_results = std::move(compact_results);
                    finalized_group_count = state.grouped_group_values.size();
                    state.grouped_finalized_group_count = finalized_group_count;
                    state.grouped_encoded_output_count = 0;
                    if (finalized_group_count > 0) {
                        NativeBatchGuard sort_batch(native_plan->aggregate_backend,
                                                    finalized_group_count);
                        vector<tqex_sort_batch_key_spec> sort_keys;
                        sort_keys.reserve(native_plan->grouped_order_sources.size());
                        state.grouped_order_candidate_columns.resize(
                            native_plan->grouped_order_sources.size());
                        for (idx_t order_index = 0;
                             order_index < native_plan->grouped_order_sources.size();
                             order_index++) {
                            const auto source = native_plan->grouped_order_sources[order_index];
                            const auto type = GroupedOutputSourceType(*native_plan, source);
                            auto &candidate =
                                state.grouped_order_candidate_columns[order_index];
                            candidate.Initialize(type.id(), BatchScalarTypeForLogical(type),
                                                 finalized_group_count);
                            for (idx_t row_index = 0; row_index < finalized_group_count;
                                 row_index++) {
                                candidate.AppendValue(GroupedOutputSourceValue(
                                    *native_plan, source, row_index,
                                    state.grouped_group_values,
                                    state.grouped_string_group_values,
                                    state.grouped_composite_group_values,
                                    state.grouped_string_min_results,
                                    state.grouped_results,
                                    state.grouped_finalized_group_count,
                                    0, 0, row_index,
                                    state.grouped_finalized_group_count,
                                    state.grouped_null_group_id));
                            }
                            int32_t slot = -1;
                            if (candidate.ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                                slot = native_plan->aggregate_backend->AddBatchStringColumn(
                                    sort_batch.Get(), candidate.StringOffsets(),
                                    candidate.StringBytes(), candidate.StringByteLength(),
                                    candidate.Validity(), nullptr);
                            } else {
                                slot = native_plan->aggregate_backend->AddBatchColumn(
                                    sort_batch.Get(), candidate.Data(), candidate.ScalarType(),
                                    candidate.Validity());
                            }
                            tqex_sort_batch_key_spec key {};
                            key.slot = slot;
                            key.scalar_type = SortScalarTypeForLogical(type);
                            key.descending =
                                native_plan->grouped_order_descending[order_index];
                            key.nulls_first =
                                native_plan->grouped_order_nulls_first[order_index];
                            sort_keys.push_back(key);
                        }
                        state.grouped_sort_indices =
                            native_plan->aggregate_backend->SortRowIndicesBatch(
                                sort_batch.Get(), sort_keys, native_plan->grouped_limit,
                                native_plan->grouped_offset);
                    }
                }
                if (native_plan->requires_group_key_encoding &&
                    native_plan->grouped_keys.size() > 1) {
                    if (state.grouped_sort_indices.size() >
                        NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
                        throw InternalException(
                            "native grouped composite output exceeds its 4096-row safety cap");
                    }
                    state.grouped_composite_group_values =
                        ExportSelectedDenseCompositeKeys(
                            *native_plan->aggregate_backend,
                            *state.grouped_composite_group_key_program,
                            native_plan->grouped_keys,
                            state.grouped_sort_indices,
                            state.grouped_finalized_group_count);
                    state.grouped_composite_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_encoded_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_string_group_values =
                        NativeDenseStringKeys();
                    state.grouped_string_output_count = 0;
                } else if (native_plan->requires_group_key_encoding &&
                           native_plan->grouped_group_key_type.id() ==
                               LogicalTypeId::VARCHAR) {
                    if (state.grouped_sort_indices.size() >
                        NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS) {
                        throw InternalException(
                            "native grouped VARCHAR output exceeds its 4096-row safety cap");
                    }
                    state.grouped_string_group_values =
                        ExportSelectedDenseStringKeys(
                            *native_plan->aggregate_backend,
                            *state.grouped_group_key_program,
                            state.grouped_sort_indices,
                            state.grouped_finalized_group_count,
                            state.grouped_null_group_id);
                    state.grouped_string_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_encoded_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                } else if (native_plan->requires_group_key_encoding) {
                    state.grouped_group_values =
                        ExportSelectedDenseNumericKeys(
                            *native_plan->aggregate_backend,
                            *state.grouped_group_key_program,
                            state.grouped_sort_indices,
                            state.grouped_finalized_group_count);
                    state.grouped_encoded_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_string_group_values =
                        NativeDenseStringKeys();
                    state.grouped_string_output_count = 0;
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                } else {
                    state.grouped_string_output_count = 0;
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                    state.grouped_encoded_output_count = 0;
                }
                state.grouped_prepared = true;
            }
            if (state.grouped_output_offset >= state.grouped_sort_indices.size()) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            const auto output_count =
                MinValue<idx_t>(STANDARD_VECTOR_SIZE,
                                state.grouped_sort_indices.size() - state.grouped_output_offset);
            chunk.SetCardinality(output_count);
            D_ASSERT(native_plan->grouped_output_sources.size() == chunk.ColumnCount());
            for (idx_t row = 0; row < output_count; row++) {
                const auto sorted_index =
                    state.grouped_sort_indices[state.grouped_output_offset + row];
                for (idx_t output_index = 0;
                     output_index < native_plan->grouped_output_sources.size(); output_index++) {
                    chunk.SetValue(
                        output_index, row,
                        GroupedOutputSourceValue(
                            *native_plan,
                            native_plan->grouped_output_sources[output_index],
                            NumericCast<idx_t>(sorted_index),
                            state.grouped_group_values,
                            state.grouped_string_group_values,
                            state.grouped_composite_group_values,
                            state.grouped_string_min_results,
                            state.grouped_results,
                            state.grouped_finalized_group_count,
                            state.grouped_output_offset + row,
                            state.grouped_encoded_output_count,
                            native_plan->requires_group_key_encoding
                                ? state.grouped_output_offset + row
                                : NumericCast<idx_t>(sorted_index),
                            native_plan->requires_group_key_encoding
                                ? state.grouped_encoded_output_count
                                : state.grouped_finalized_group_count,
                            state.grouped_null_group_id));
                }
            }
            state.grouped_output_offset += output_count;
            if (state.grouped_output_offset >= state.grouped_sort_indices.size()) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            return SourceResultType::HAVE_MORE_OUTPUT;
        }
        D_ASSERT(native_plan->kind == NativePlanKind::CONSTANT_ROW);
        D_ASSERT(native_plan->values.size() == chunk.ColumnCount());
        chunk.SetCardinality(1);
        for (idx_t column = 0; column < native_plan->values.size(); column++) {
            chunk.SetValue(column, 0, native_plan->values[column]);
        }
        return SourceResultType::FINISHED;
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    } catch (...) {
        hook_state->RecordNativeError("unknown native query execution error");
        throw;
    }
}

bool PhysicalTqexExecution::IsSource() const {
    return true;
}

InsertionOrderPreservingMap<string> PhysicalTqexExecution::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    result["mode"] = "whole_query";
    result["children"] = "0";
    return result;
}

} // namespace tqex
} // namespace duckdb
