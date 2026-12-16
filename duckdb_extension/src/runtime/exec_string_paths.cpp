// SPDX-License-Identifier: Apache-2.0
// Varchar dictionary builders, string transforms, and case evaluation paths.
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

bool IsExpectedVarcharDictionaryBudgetRejection(const string &message) {
    const auto contains = [&](const char *needle) {
        return message.find(needle) != string::npos;
    };
    return (contains("string dictionary live payload ") &&
            contains(" exceeds max_live_payload_bytes ")) ||
           contains("string dictionary row count exceeds max_rows") ||
           contains("string dictionary input bytes exceed max_string_bytes") ||
           contains("string dictionary FINALIZE estimate exceeds state bounds") ||
           contains("finalize expected_row_count_at_eof is outside max_rows") ||
           contains("string dictionary category count exceeds its bound") ||
           contains("string dictionary category bytes exceed max_string_bytes") ||
           contains("final string dictionary payload exceeds max_live_payload_bytes");
}

bool CanApplyStringPredicateLut(const NativeStringFilterSpec &filter) {
    if (filter.kind == TQEX_STRING_PREDICATE_EQ ||
        filter.kind == TQEX_STRING_PREDICATE_NE) {
        return true;
    }
    if (filter.kind != TQEX_STRING_PREDICATE_LIKE) {
        return false;
    }
    switch (filter.like_kind) {
    case TQEX_STRING_LIKE_EXACT:
    case TQEX_STRING_LIKE_PREFIX:
    case TQEX_STRING_LIKE_SUFFIX:
    case TQEX_STRING_LIKE_CONTAINS:
    case TQEX_STRING_LIKE_ORDERED_SEGMENTS:
        return true;
    default:
        return false;
    }
}

void ApplyPreparedStringTransforms(const NativePlan &plan,
                                   TqexExecutionSourceState &state,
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
        const auto *warm_dictionary =
            state.WarmVarcharDictionaryRequest(transform.input_index);
        // A request that is still building has no usable handle yet. The
        // build run keeps the raw VARCHAR payload, so evaluate the transform
        // from raw bytes; later runs attach the finished dictionary and can
        // use its category LUT.
        //
        // AVG(length(...)) and URL host-extract transforms hit this on their
        // first warmup: calling the dictionary LUT evaluator with an unfinished
        // handle failed with "LUT unavailable and raw payload unavailable".
        // The handle check keeps the build run on raw bytes and lets later
        // runs switch to the category LUT.
        const bool dictionary_ready =
            warm_dictionary && warm_dictionary->handle.Valid();
        const auto category_length =
            transform.kind ==
                TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH &&
            dictionary_ready &&
            warm_dictionary->request.category_transform_only &&
            !warm_dictionary->request.requires_raw_varchar;
        const auto dictionary_transform = dictionary_ready &&
            (transform.kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH ||
             transform.kind == TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT);
        if (dictionary_transform) {
            auto evaluated =
                plan.aggregate_backend
                    ->EvaluateStringTransformDictionaryBatch(
                        *program, *warm_dictionary->handle.Program(), batch,
                        resident_slots[transform.input_index],
                        NativeVarcharTransformLutCacheBytes());
            if (category_length && !evaluated.used_dictionary_lut) {
                throw ExecutorException(
                    "warm authoritative UTF8 length transform did not use its category LUT");
            }
            resident_slots[transform.output_index] =
                evaluated.output_slot;
        } else {
            resident_slots[transform.output_index] =
                plan.aggregate_backend->EvaluateStringTransformBatch(
                    *program, batch,
                    resident_slots[transform.input_index]);
        }
    }
}

void ApplyPreparedStringCase(const NativePlan &plan,
                             TqexExecutionSourceState &state,
                             tqex_batch_state *batch,
                             vector<int32_t> &resident_slots,
                             shared_ptr<NativeExactCodeDomain> *order_domain,
                             CachedResidentBatch *cached) {
    if (order_domain) {
        order_domain->reset();
    }
    if (static_cast<bool>(plan.string_case) !=
        static_cast<bool>(plan.string_case_program)) {
        throw InternalException(
            "native string CASE spec/program state is inconsistent");
    }
    if (!plan.string_case) {
        return;
    }
    const auto &spec = *plan.string_case;
    if (spec.condition_output_index == DConstants::INVALID_INDEX) {
        throw InternalException(
            "generalized string CASE cannot execute via legacy ApplyPreparedStringCase");
    }
    const idx_t inputs[] = {spec.cond_left_input_index,
                            spec.cond_right_input_index,
                            spec.source_input_index,
                            spec.condition_output_index};
    for (auto input : inputs) {
        if (input >= resident_slots.size() || resident_slots[input] < 0) {
            throw InternalException(
                "native string CASE logical input %llu has no resident physical slot",
                input);
        }
    }
    if (spec.output_index >= resident_slots.size() ||
        resident_slots[spec.output_index] >= 0) {
        throw InternalException(
            "native string CASE logical output slot is invalid or occupied");
    }
    if (state.grouped_string_case_dictionary_enabled) {
        const auto *runtime = state.WarmVarcharDictionaryRequest(
            spec.source_input_index);
        if (!runtime || !runtime->handle.Valid() ||
            !runtime->request.category_case_only ||
            !state.CanOmitVarcharRaw(plan, runtime->request)) {
            throw InternalException(
                "warm dictionary CASE lost its authoritative source");
        }
        if (!state.grouped_string_case_dictionary_result) {
            if (cached && state.resident_cache_hit && state.resident_cache_entry &&
                state.resident_cache_entry->complete && state.resident_cache_entry->batches.size() == 1 &&
                cached == &state.resident_cache_entry->batches[0] && cached->batch == batch) {
                string category_cache_reason;
                // The alias returned by the helper owns the payload lease and
                // matching source registry handle, not just native tensors.
                state.grouped_string_case_dictionary_result = TryGetCachedStringCaseCategoryPayload(
                    plan.aggregate_backend, *plan.string_case_program, runtime->handle,
                    state.resident_cache_entry->pinned_dictionaries, batch,
                    resident_slots[spec.source_input_index], *state.varchar_dictionary_ledger,
                    cached->string_case_category_cache, category_cache_reason);
            }
            if (!state.grouped_string_case_dictionary_result) {
                // Cold execution and an optional cache admission miss retain
                // the established query-local preparation/error behavior.
                state.grouped_string_case_dictionary_result =
                    plan.aggregate_backend->PrepareStringCaseDictionaryResult(
                        *plan.string_case_program, runtime->handle.Program(),
                        batch, resident_slots[spec.source_input_index], "",
                        NativeStringCaseDictionaryResultBytes());
            }
        }
        resident_slots[spec.output_index] =
            plan.aggregate_backend->ApplyStringCaseDictionaryCodes(
                *state.grouped_string_case_dictionary_result, batch,
                resident_slots[spec.condition_output_index],
                resident_slots[spec.source_input_index],
                state.grouped_multi_key_count_once_enabled && !plan.grouped_unordered_limit &&
                    state.multi_key_count_once_qualification.shape.distinct_value_source == DConstants::INVALID_INDEX
                    ? order_domain : nullptr);
        return;
    }
    // Cold and older-library execution retains the established exact raw
    // VARCHAR CASE. Preserve the logical-to-physical appended-slot mapping.
    resident_slots[spec.output_index] =
        plan.aggregate_backend->EvaluateStringCaseBatch(
            *plan.string_case_program, batch,
            resident_slots[spec.cond_left_input_index],
            resident_slots[spec.cond_right_input_index],
            resident_slots[spec.source_input_index]);
}

bool HasLengthOnlyCategoryTransforms(const NativePlan &plan) {
    if (plan.string_transforms.empty()) {
        return false;
    }
    for (const auto &transform : plan.string_transforms) {
        if (transform.kind !=
            TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) {
            return false;
        }
        const auto request = std::find_if(
            plan.varchar_dictionary_requests.begin(),
            plan.varchar_dictionary_requests.end(),
            [&](const NativeVarcharDictionaryRequest &candidate) {
                return candidate.scan_kind ==
                           NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                       candidate.output_source == transform.input_index &&
                       candidate.category_transform_only &&
                       !candidate.requires_raw_varchar;
            });
        if (request == plan.varchar_dictionary_requests.end()) {
            return false;
        }
    }
    return true;
}

bool PlanRequiresStringColumns(const NativePlan &plan) {
    if (plan.string_case) {
        return true;
    }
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

bool ColumnNeededOutsidePushedStringFilters(const NativePlan &plan,
                                            idx_t column) {
    if (plan.grouped_group_key_input_index == column) {
        return true;
    }
    if (plan.requires_group_key_encoding) {
        for (const auto &key : plan.grouped_keys) {
            if (key.runtime_source_index == column) {
                return true;
            }
        }
    }
    for (const auto &aggregate : plan.aggregates) {
        if (aggregate.backend_spec.input_index >= 0 &&
            NumericCast<idx_t>(aggregate.backend_spec.input_index) == column) {
            return true;
        }
        if (aggregate.decimal_rhs_input_index >= 0 &&
            NumericCast<idx_t>(aggregate.decimal_rhs_input_index) == column) {
            return true;
        }
    }
    for (const auto &aggregate : plan.grouped_aggregates) {
        if (aggregate.runtime_input_index == column) {
            return true;
        }
        if (aggregate.backend_spec.input_index >= 0 &&
            NumericCast<idx_t>(aggregate.backend_spec.input_index) == column) {
            return true;
        }
    }
    for (auto input : plan.expression_input_indices) {
        if (input == column) {
            return true;
        }
    }
    for (const auto &transform : plan.string_transforms) {
        if (transform.input_index == column) {
            return true;
        }
    }
    if (plan.string_case) {
        const auto &string_case = *plan.string_case;
        if (string_case.cond_left_input_index == column ||
            string_case.cond_right_input_index == column ||
            string_case.source_input_index == column) {
            return true;
        }
    }
    for (const auto &key : plan.ordered_sort_keys) {
        if (key.source_index == column) {
            return true;
        }
    }
    for (auto source : plan.ordered_output_sources) {
        if (source == column) {
            return true;
        }
    }
    for (auto source : plan.filtered_output_sources) {
        if (source == column) {
            return true;
        }
    }
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.linear_input_index == column) {
        return true;
    }
    return false;
}

bool ColumnHasPushedStringFilter(const NativePlan &plan, idx_t column) {
    for (const auto &filter : plan.string_filters) {
        if (filter.input_index == column) {
            return true;
        }
    }
    return false;
}

void OmitPushedStringFilterOnlyColumns(const NativePlan &plan,
                                       vector<NativeHostColumnBuffer> &columns,
                                       vector<bool> &omit_raw_varchar) {
    if (!ScanFiltersPushed(plan)) {
        return;
    }
    for (idx_t column = 0; column < columns.size(); ++column) {
        if (!columns[column].Active() ||
            columns[column].ScalarType() != TQEX_BATCH_SCALAR_STRING) {
            continue;
        }
        if (ColumnHasPushedStringFilter(plan, column) &&
            !ColumnNeededOutsidePushedStringFilters(plan, column)) {
            omit_raw_varchar[column] = true;
        }
    }
}

idx_t SelectNonemptyPrefix(DataChunk &chunk, const string_t *bound,
                                  SelectionVector &keep) {
    UnifiedVectorFormat format;
    chunk.data[0].ToUnifiedFormat(chunk.size(), format);
    const auto *values = UnifiedVectorFormat::GetData<string_t>(format);
    idx_t result = 0;
    for (idx_t i = 0; i < chunk.size(); ++i) {
        const auto index = format.sel->get_index(i);
        const auto &value = values[index];
        if (format.validity.RowIsValid(index) && value.GetSize() && (!bound || value < *bound))
            keep.set_index(result++, i);
    }
    return result;
}

bool IsSingleBinaryNonemptyWindow(const NativePlan &plan) {
    const auto &scan = *plan.scan;
    if (plan.ordered_late_materialized || plan.ordered_sort_keys.size() != 1 ||
        plan.ordered_output_sources.size() != 1 || plan.ordered_output_sources[0] != 0 ||
        scan.output_types.empty() || scan.output_types[0] != LogicalType::VARCHAR ||
        !StringType::GetCollation(scan.output_types[0]).empty() ||
        !scan.projection_ids.empty() || scan.function.name != "seq_scan" ||
        !scan.table_filters || scan.table_filters->filters.size() != 1 ||
        plan.string_filters.size() != 1) return false;
    const auto &key = plan.ordered_sort_keys[0];
    const auto &filter = plan.string_filters[0];
    const auto &entry = *scan.table_filters->filters.begin();
    if (key.source_index != 0 || key.order_type || key.null_order ||
        filter.input_index != 0 || filter.negate || !filter.literal.empty() ||
        filter.kind != TQEX_STRING_PREDICATE_NE || entry.first != 0) return false;
    const auto is_nonempty = [](const TableFilter &candidate) {
        if (candidate.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
        const auto &cmp = candidate.Cast<ConstantFilter>();
        return cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL &&
               cmp.constant.type() == LogicalType::VARCHAR && !cmp.constant.IsNull() &&
               cmp.constant.GetValue<string>().empty();
    };
    if (entry.second->filter_type != TableFilterType::CONJUNCTION_AND)
        return is_nonempty(*entry.second);
    bool saw_comparison = false;
    for (const auto &child : entry.second->Cast<ConjunctionAndFilter>().child_filters) {
        // DuckDB can attach its own optional Top-N bound. This executor
        // sources its bound from the native window.
        if (child->filter_type == TableFilterType::OPTIONAL_FILTER) continue;
        if (!is_nonempty(*child)) return false;
        saw_comparison = true;
    }
    return saw_comparison;
}

idx_t FoldableStringDistinctSlot(const NativePlan &p, const TqexExecutionSourceState &s) {
    if (p.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN || p.aggregates.size() != 1 ||
        !p.aggregates[0].string_distinct || p.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        s.resident_cache_hit || s.resident_cache_build || s.resident_cache_entry ||
        s.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::OFF ||
        p.filter_root_index >= 0 || !p.filter_clauses.empty() || !p.string_filters.empty() ||
        ScanFiltersPushed(p) || !p.expression_outputs.empty() || !p.string_transforms.empty() || p.string_case)
        return DConstants::INVALID_INDEX;
    const auto slot = p.aggregates[0].backend_spec.input_index;
    if (slot < 0 || idx_t(slot) >= p.scan->output_types.size() ||
        p.scan->output_types[slot].id() != LogicalTypeId::VARCHAR)
        return DConstants::INVALID_INDEX;
    return idx_t(slot);
}

void FoldRepeatedString(DataChunk &chunk, idx_t slot, SelectionVector &keep) {
    const idx_t n = chunk.size();
    if (n < 8) return;
    UnifiedVectorFormat f;
    chunk.data[slot].ToUnifiedFormat(n, f);
    const auto *values = UnifiedVectorFormat::GetData<string_t>(f);
    const auto first = f.sel->get_index(0);
    const bool valid = f.validity.RowIsValid(first);
    auto duplicate = [&](idx_t row) {
        const auto i = f.sel->get_index(row);
        return valid ? f.validity.RowIsValid(i) && values[first] == values[i] : !f.validity.RowIsValid(i);
    };
    // Sampling decides only whether folding is worthwhile, never equality.
    if (!duplicate(n / 4) && !duplicate(n / 2) && !duplicate(3 * n / 4)) return;
    keep.set_index(0, 0);
    idx_t count = 1;
    for (idx_t row = 1; row < n; ++row) {
        if (!duplicate(row)) keep.set_index(count++, row);
    }
    chunk.Slice(keep, count);
}

bool TqexExecutionSourceState::VarcharDictionaryHandleMatches(
 const NativePlan &plan, const ResidentVarcharDictionaryHandle &handle) {
    const auto domain = handle.Backend()->StringDictionaryDomainInfo(*handle.Program());
    return handle.Backend()->ModuleIdentity() == plan.aggregate_backend.Metadata()->ModuleIdentity() &&
           handle.Backend()->Path() == plan.aggregate_backend.Metadata()->Path() &&
           domain.id == handle.DictionaryId() &&
           domain.cardinality == handle.Cardinality() &&
           domain.semantics == handle.Semantics() &&
           domain.device_index == handle.DeviceIndex() &&
           domain.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
           domain.device_index == plan.aggregate_backend.Metadata()->DeviceIndex();
}

void TqexExecutionSourceState::InitializeVarcharDictionaryRequests(ClientContext &context,
 const NativePlan &plan) {
    varchar_dictionary_policy =
        GetResidentVarcharDictionaryPolicy(context);
    hook_state_ref->RecordResidentVarcharDictionaryPolicy(
        varchar_dictionary_policy);
    if (varchar_dictionary_policy ==
        ResidentVarcharDictionaryPolicy::OFF) {
        return;
    }
    if (plan.varchar_dictionary_requests.empty()) {
        return;
    }
    if (!plan.scan || !plan.scan->bind_data ||
        !plan.aggregate_backend) {
        if (varchar_dictionary_policy ==
            ResidentVarcharDictionaryPolicy::REQUIRED) {
            ThrowResidentVarcharDictionaryAdmissionUnavailable(
                ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                "native plan omits the direct scan/backend required by the dictionary cache");
        }
        return;
    }
    varchar_dictionary_registry =
        hook_state_ref->GetOrCreateResidentVarcharDictionaryRegistry();
    varchar_dictionary_ledger =
        hook_state_ref->GetOrCreateResidentCacheLedger();
    varchar_dictionary_registry->BeginQuery();

    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    bool all_hit = true;
    for (const auto &request : plan.varchar_dictionary_requests) {
        unique_ptr<NativeVarcharDictionaryExecutionRequest> runtime(
            new NativeVarcharDictionaryExecutionRequest(request));
        if (request.scan_kind !=
                NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
            request.stage_id != NATIVE_STAGE_INVALID_ID ||
            request.output_source >= plan.scan->output_types.size() ||
            request.rowid_source >= plan.scan->output_types.size() ||
            request.output_source >= plan.scan->column_ids.size() ||
            request.rowid_source >= plan.scan->column_ids.size() ||
            plan.scan->output_types[request.output_source].id() !=
                LogicalTypeId::VARCHAR ||
            plan.scan->output_types[request.rowid_source] !=
                LogicalType::ROW_TYPE ||
            plan.scan->column_ids[request.output_source] !=
                request.physical_column ||
            !plan.scan->column_ids[request.rowid_source]
                 .IsRowIdColumn()) {
            varchar_dictionary_registry->RecordAdmissionUnavailable(
                ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT);
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                    "dictionary request schema or physical ROWID provenance is invalid");
            }
            all_hit = false;
            varchar_dictionary_requests.push_back(std::move(runtime));
            continue;
        }
        auto key = TryMakeResidentVarcharDictionaryKey(
            context, bind.table, request.physical_column,
            plan.scan->output_types[request.output_source],
            request.bound_collation,
            plan.scan->function.name == "seq_scan",
            plan.aggregate_backend.Metadata()->DeviceIndex(),
            plan.aggregate_backend.Metadata()->ModuleIdentity(),
            plan.aggregate_backend.Metadata()->Path());
        if (!key.eligible) {
            const auto *dictionary_trace =
                std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
            if (dictionary_trace &&
                std::strcmp(dictionary_trace, "1") == 0) {
                std::fprintf(
                    stderr,
                    "TQEX_VARCHAR_DICTIONARY_TRACE phase=ineligible "
                    "source=%llu reason=%s detail=%s\n",
                    static_cast<unsigned long long>(
                        request.output_source),
                    ResidentVarcharDictionaryReasonName(key.reason),
                    key.detail.c_str());
            }
            varchar_dictionary_registry->RecordAdmissionUnavailable(
                key.reason);
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    key.reason, key.detail);
            }
            all_hit = false;
            varchar_dictionary_requests.push_back(std::move(runtime));
            continue;
        }
        runtime->eligible = true;
        runtime->key = std::move(key.key);
        runtime->handle =
            varchar_dictionary_registry->Acquire(runtime->key, 0);
        if (!runtime->handle.Valid()) {
            all_hit = false;
        } else if (!VarcharDictionaryHandleMatches(plan, runtime->handle)) {
            varchar_dictionary_registry->RecordAdmissionUnavailable(
                ResidentVarcharDictionaryReason::BUILD_FAILED);
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUILD_FAILED,
                    "resident handle/domain validation failed before execution");
            }
            runtime->handle = ResidentVarcharDictionaryHandle();
            all_hit = false;
        }
        varchar_dictionary_requests.push_back(std::move(runtime));
    }
    varchar_dictionary_hit_mode =
        all_hit && !varchar_dictionary_requests.empty();
    prefer_owned_text_count = varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::AUTO &&
                              (CanPreferOwnedTextCount(plan) || plan.aggregate_backend.full.valid());
    if (varchar_dictionary_hit_mode || prefer_owned_text_count) {
        return;
    }
    if (ScanFiltersPushed(plan)) {
        // A pushed filter narrows the rows seen by the scan. Reusing an
        // existing full-domain dictionary is still exact, but building a
        // new one here would publish a partial domain and corrupt later
        // queries, so stop after the cache lookup.
        //
        // This hit-only rule lets a filtered query reuse a VARCHAR
        // dictionary warmed by an earlier full scan without publishing a
        // partial domain. Without a hit it keeps the raw scan path.
        return;
    }

    InitializeVarcharDictionaryBuilders(plan);
}

void TqexExecutionSourceState::InitializeVarcharDictionaryBuilders(const NativePlan &plan) {
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    const auto physical_rows = TqexGetTableTotalRows(bind.table);
    if (physical_rows >
        NumericCast<idx_t>(NativeVarcharDictionaryMaxRows())) {
        varchar_dictionary_registry->RecordAdmissionUnavailable(
            ResidentVarcharDictionaryReason::BUDGET_REJECTED,
            NativeVarcharDictionaryReservationBytes());
        if (varchar_dictionary_policy ==
            ResidentVarcharDictionaryPolicy::REQUIRED) {
            ThrowResidentVarcharDictionaryAdmissionUnavailable(
                ResidentVarcharDictionaryReason::BUDGET_REJECTED,
                "base table exceeds the 10M-row dictionary admission cap");
        }
        return;
    }
    for (auto &runtime : varchar_dictionary_requests) {
        if (!runtime->eligible || runtime->handle.Valid()) {
            continue;
        }
        runtime->build_lease = varchar_dictionary_registry->BeginBuild(
            runtime->key,
            NativeVarcharDictionaryReservationBytes(), 0);
        if (!runtime->build_lease.Valid()) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    runtime->build_lease.Reason(),
                    "per-column 512 MiB dictionary reservation was rejected");
            }
            continue;
        }
        if (!runtime->build_lease.IsOwner()) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                auto waited = runtime->build_lease.Wait();
                const auto reason = runtime->build_lease.Reason();
                if (!waited.Valid()) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        reason,
                        "single-flight dictionary build did not publish a handle");
                }
                if (!VarcharDictionaryHandleMatches(plan, waited)) {
                    varchar_dictionary_registry->RecordAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED);
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED,
                        "single-flight dictionary handle/domain validation failed");
                }
                runtime->handle = std::move(waited);
            }
            continue;
        }
        try {
            runtime->builder =
                plan.aggregate_backend->CreateStringDictionary(
                    NativeVarcharDictionaryMaxRows(),
                    NativeVarcharDictionaryMaxRows(),
                    NativeVarcharDictionaryMaxStringBytes(),
                    NumericCast<int64_t>(
                        runtime->build_lease.ReservedBytes()));
        } catch (const std::exception &exception) {
            HandleVarcharDictionaryBuildFailure(
                *runtime, exception.what());
        } catch (...) {
            HandleVarcharDictionaryBuildFailure(
                *runtime, "dictionary builder creation failed");
        }
    }
    bool all_ready = !varchar_dictionary_requests.empty();
    for (const auto &runtime : varchar_dictionary_requests) {
        all_ready = all_ready && runtime->eligible &&
                    runtime->handle.Valid();
    }
    varchar_dictionary_hit_mode = all_ready;
    const auto *dictionary_trace =
        std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
    if (dictionary_trace && std::strcmp(dictionary_trace, "1") == 0) {
        std::fprintf(
            stderr,
            "TQEX_VARCHAR_DICTIONARY_TRACE phase=init rows=%llu "
            "requests=%llu hit=%d\n",
            static_cast<unsigned long long>(physical_rows),
            static_cast<unsigned long long>(
                varchar_dictionary_requests.size()),
            int(varchar_dictionary_hit_mode));
        for (const auto &runtime : varchar_dictionary_requests) {
            std::fprintf(
                stderr,
                "TQEX_VARCHAR_DICTIONARY_TRACE request source=%llu "
                "eligible=%d handle=%d builder=%d scanned=%lld "
                "selected=%d raw=%d category=%d\n",
                static_cast<unsigned long long>(runtime->request.output_source),
                int(runtime->eligible), int(runtime->handle.Valid()),
                int(runtime->builder != nullptr),
                static_cast<long long>(runtime->scanned_rows),
                int(runtime->request.selected_decode_only),
                int(runtime->request.requires_raw_varchar),
                int(runtime->request.category_transform_only));
        }
    }
}

bool TqexExecutionSourceState::CanOmitVarcharRaw(
 const NativePlan &plan,
 const NativeVarcharDictionaryRequest &request) const {
    if (!varchar_dictionary_hit_mode || request.requires_raw_varchar) {
        return false;
    }
    for (const auto &aggregate : plan.grouped_aggregates) {
        if (aggregate.string_min &&
            aggregate.runtime_input_index == request.output_source &&
            (!plan.aggregate_backend ||
             !plan.aggregate_backend.Metadata()->SupportsGroupedStringMinDictionary())) {
            return false;
        }
    }
    if (request.category_case_only &&
        (!plan.aggregate_backend ||
         !plan.aggregate_backend
              ->SupportsStringCaseDictionaryResult())) {
        return false;
    }
    if (request.grouped_dictionary_key &&
        !plan.grouped_dictionary_count_once_eligible &&
        !plan.grouped_dictionary_distinct_once_eligible &&
        (!plan.aggregate_backend ||
         !plan.aggregate_backend.Metadata()
              ->SupportsCompositeDictionaryCodeExport())) {
        return false;
    }
    if (plan.ordered_persistent_topn_eligible &&
        request.selected_decode_only &&
        (!plan.aggregate_backend ||
         !plan.aggregate_backend
              ->SupportsRowTopNDictionaryBinding())) {
        return false;
    }
    return true;
}

bool TqexExecutionSourceState::CanUseStringCaseDictionary(const NativePlan &plan) const {
    if (!plan.string_case || !plan.string_case_program ||
        !plan.aggregate_backend ||
        !plan.aggregate_backend
             ->SupportsStringCaseDictionaryResult()) {
        return false;
    }
    const auto *runtime = WarmVarcharDictionaryRequest(
        plan.string_case->source_input_index);
    return runtime && runtime->request.category_case_only &&
           CanOmitVarcharRaw(plan, runtime->request);
}

bool TqexExecutionSourceState::CanUseDirectGroupedDictionaryKeys(const NativePlan &plan) const {
    if (!plan.aggregate_backend ||
        !plan.aggregate_backend.Metadata()
             ->SupportsCompositeDictionaryCodeExport()) {
        return false;
    }
    bool found = false;
    for (const auto &key : plan.grouped_keys) {
        if (key.dictionary_kind !=
            NativeGroupedKeySpec::DictionaryKind::DIRECT) {
            continue;
        }
        found = true;
        const auto *runtime = WarmVarcharDictionaryRequest(
            key.dictionary_source_index);
        if (!runtime || !runtime->request.grouped_dictionary_key ||
            !CanOmitVarcharRaw(plan, runtime->request)) {
            return false;
        }
    }
    return found;
}

bool TqexExecutionSourceState::DictionaryCodedGroupKeysAvailable(const NativePlan &plan) const {
    if (!varchar_dictionary_hit_mode || !plan.requires_group_key_encoding) {
        return false;
    }
    bool found = false;
    for (const auto &key : plan.grouped_keys) {
        if (key.logical_type.id() != LogicalTypeId::VARCHAR) {
            continue;
        }
        found = true;
        if (key.dictionary_kind !=
                NativeGroupedKeySpec::DictionaryKind::DIRECT ||
            !WarmVarcharDictionaryRequest(key.dictionary_source_index)) {
            return false;
        }
    }
    if (plan.grouped_keys.empty() &&
        plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
        found = true;
        if (!WarmVarcharDictionaryRequest(
                plan.grouped_group_key_input_index)) {
            return false;
        }
    }
    return found;
}

vector<ResidentVarcharDictionaryHandle>
TqexExecutionSourceState::PinnedVarcharDictionaries() const {
    vector<ResidentVarcharDictionaryHandle> result;
    result.reserve(varchar_dictionary_requests.size());
    for (const auto &runtime : varchar_dictionary_requests) {
        if (runtime && runtime->handle.Valid()) {
            result.push_back(runtime->handle);
        }
    }
    return result;
}

const NativeVarcharDictionaryExecutionRequest *
TqexExecutionSourceState::WarmVarcharDictionaryRequest(idx_t output_source) const {
    if (!varchar_dictionary_hit_mode) {
        return nullptr;
    }
    for (const auto &runtime : varchar_dictionary_requests) {
        if (runtime && runtime->handle.Valid() &&
            runtime->request.scan_kind ==
                NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
            runtime->request.output_source == output_source) {
            return runtime.get();
        }
    }
    return nullptr;
}

vector<ResidentQueryLiveReservation> TqexExecutionSourceState::PrepareVarcharDictionaryBatch(
 const NativePlan &plan, tqex_batch_state *batch,
 vector<int32_t> &resident_slots, int64_t row_count,
 const vector<int64_t> &request_string_bytes,
 idx_t current_unreserved_query_live_bytes,
 bool *all_full_range_cache_backed) {
    vector<ResidentQueryLiveReservation> reservations;
    if (all_full_range_cache_backed) {
        *all_full_range_cache_backed =
            varchar_dictionary_hit_mode &&
            !varchar_dictionary_requests.empty();
    }
    if (varchar_dictionary_requests.empty()) {
        return reservations;
    }
    if (request_string_bytes.size() !=
        varchar_dictionary_requests.size()) {
        throw InternalException(
            "resident VARCHAR dictionary string-byte metadata arity differs");
    }
    if (!varchar_dictionary_hit_mode) {
        if (all_full_range_cache_backed) {
            *all_full_range_cache_backed = false;
        }
        for (idx_t index = 0;
             index < varchar_dictionary_requests.size(); ++index) {
            auto &runtime = *varchar_dictionary_requests[index];
            if (!runtime.builder) {
                continue;
            }
            const auto rowid_slot =
                resident_slots[runtime.request.rowid_source];
            const auto string_slot =
                resident_slots[runtime.request.output_source];
            if (rowid_slot < 0 || string_slot < 0) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                        "dictionary build slots are unavailable");
                }
                throw InternalException(
                    "resident VARCHAR dictionary build slot is unavailable");
            }
            if (!varchar_dictionary_ledger->CanAdmitQueryLive(
                    current_unreserved_query_live_bytes)) {
                runtime.build_lease.Abort(
                    ResidentVarcharDictionaryReason::BUDGET_REJECTED);
                runtime.builder.reset();
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUDGET_REJECTED,
                        "active raw morsel violates the shared 6 GiB live ledger");
                }
                continue;
            }
            try {
                plan.aggregate_backend->UpdateStringDictionaryFromBatch(
                    *runtime.builder, batch, rowid_slot, string_slot);
            } catch (const std::exception &exception) {
                HandleVarcharDictionaryBuildFailure(
                    runtime, exception.what());
                continue;
            } catch (...) {
                HandleVarcharDictionaryBuildFailure(
                    runtime, "dictionary update failed");
                continue;
            }
            if (row_count >
                std::numeric_limits<int64_t>::max() -
                    runtime.scanned_rows) {
                throw OutOfRangeException(
                    "resident VARCHAR dictionary scanned-row count overflow");
            }
            runtime.scanned_rows += row_count;
        }
        return reservations;
    }

    for (idx_t index = 0;
         index < varchar_dictionary_requests.size(); ++index) {
        auto &runtime = *varchar_dictionary_requests[index];
        const auto rowid_slot = resident_slots[runtime.request.rowid_source];
        const auto code_only = CanOmitVarcharRaw(plan, runtime.request);
        const auto string_slot =
            code_only
                ? -1
                : resident_slots[runtime.request.output_source];
        if (!runtime.handle.Valid() || rowid_slot < 0 ||
            (!code_only && string_slot < 0)) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                    "dictionary hit schema is invalid before batch consumption");
            }
            throw ExecutorException(
                "resident VARCHAR dictionary hit schema validation failed before batch consumption");
        }
        const auto required = plan.aggregate_backend
                                  ->EstimateStringDictionaryLivePayload(
                                      *runtime.handle.Program(),
                                      TQEX_STRING_DICTIONARY_WORKSPACE_ATTACH,
                                      row_count,
                                      request_string_bytes[index]);
        if (required <= 0) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUILD_FAILED,
                    "attach preflight returned an invalid payload");
            }
            throw ExecutorException(
                "resident VARCHAR dictionary attach preflight returned an invalid payload");
        }
        const auto metrics = runtime.handle.Backend()
                                 ->StringDictionaryMetrics(
                                     *runtime.handle.Program());
        if (metrics.current_live_payload_bytes <= 0 ||
            required < metrics.current_live_payload_bytes) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUILD_FAILED,
                    "attach estimate is below the ledger-owned dictionary payload");
            }
            throw ExecutorException(
                "resident VARCHAR dictionary attach estimate is below its ledger-owned payload");
        }
        const auto workspace_and_codes =
            required - metrics.current_live_payload_bytes;
        if (workspace_and_codes <= 0) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUILD_FAILED,
                    "attach requires no materialized payload");
            }
            throw ExecutorException(
                "resident VARCHAR dictionary attach requires no materialized payload");
        }
        auto reservation =
            varchar_dictionary_ledger->TryReserveQueryLive(
                NumericCast<idx_t>(workspace_and_codes),
                current_unreserved_query_live_bytes);
        if (!reservation.Valid()) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUDGET_REJECTED,
                    "dictionary attach violates the shared 6 GiB live ledger");
            }
            throw OutOfMemoryException(
                "resident VARCHAR dictionary attach violates the shared 6 GiB live ledger");
        }
        const auto attached = plan.aggregate_backend
                                  ->AttachStringDictionaryToBatch(
                                      *runtime.handle.Program(), batch,
                                      rowid_slot, string_slot, required);
        if (all_full_range_cache_backed &&
            (metrics.row_count != row_count ||
             attached.materialized_payload_bytes != 0 ||
             !attached.cache_backed_views)) {
            *all_full_range_cache_backed = false;
        }
        if (attached.string_slot < 0 ||
            runtime.request.output_source >= resident_slots.size()) {
            throw ExecutorException(
                "resident VARCHAR dictionary attach returned an invalid string slot");
        }
        resident_slots[runtime.request.output_source] =
            attached.string_slot;
        if (attached.materialized_payload_bytes < 0 ||
            NumericCast<idx_t>(attached.materialized_payload_bytes) >
                reservation.Bytes()) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUILD_FAILED,
                    "attach payload differs from its query-live reservation");
            }
            throw ExecutorException(
                "resident VARCHAR dictionary attach payload differs from its ledger reservation");
        }
        if (attached.materialized_payload_bytes == 0) {
            reservation.Reset();
        } else {
            if (!reservation.Shrink(NumericCast<idx_t>(
                    attached.materialized_payload_bytes))) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED,
                        "attach payload differs from its query-live reservation");
                }
                throw ExecutorException(
                    "resident VARCHAR dictionary attach payload differs from its ledger reservation");
            }
            reservations.push_back(std::move(reservation));
        }
    }
    return reservations;
}

void TqexExecutionSourceState::CompleteVarcharDictionaryBuilds(const NativePlan &plan) {
    if (varchar_dictionary_hit_mode) {
        return;
    }
    for (auto &runtime : varchar_dictionary_requests) {
        if (!runtime->builder || !runtime->build_lease.Valid() ||
            !runtime->build_lease.IsOwner()) {
            continue;
        }
        try {
            plan.aggregate_backend->FinalizeStringDictionary(
                *runtime->builder, runtime->scanned_rows);
            const auto domain =
                plan.aggregate_backend->StringDictionaryDomainInfo(
                    *runtime->builder);
            const auto metrics =
                plan.aggregate_backend->StringDictionaryMetrics(
                    *runtime->builder);
            if (domain.id == 0 || domain.cardinality < 0 ||
                domain.semantics !=
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
                domain.device_index !=
                    plan.aggregate_backend.Metadata()->DeviceIndex() ||
                metrics.row_count != runtime->scanned_rows ||
                metrics.current_live_payload_bytes <= 0 ||
                NumericCast<idx_t>(
                    metrics.current_live_payload_bytes) >
                    NativeVarcharDictionaryResidentCapBytes()) {
                throw ExecutorException(
                    "resident VARCHAR dictionary final publication metadata is invalid");
            }
            ResidentVarcharDictionaryPublication publication;
            publication.backend = plan.aggregate_backend;
            publication.program = runtime->builder;
            publication.dictionary_id = domain.id;
            publication.cardinality = domain.cardinality;
            publication.semantics = domain.semantics;
            publication.device_index = domain.device_index;
            publication.resident_bytes = NumericCast<idx_t>(
                metrics.current_live_payload_bytes);
            if (!runtime->build_lease.Publish(std::move(publication))) {
                throw ExecutorException(
                    "resident VARCHAR dictionary atomic publication failed");
            }
            const auto *dictionary_trace =
                std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
            if (dictionary_trace &&
                std::strcmp(dictionary_trace, "1") == 0) {
                std::fprintf(
                    stderr,
                    "TQEX_VARCHAR_DICTIONARY_TRACE phase=build source=%llu "
                    "scanned=%lld cardinality=%lld bytes=%lld\n",
                    static_cast<unsigned long long>(
                        runtime->request.output_source),
                    static_cast<long long>(runtime->scanned_rows),
                    static_cast<long long>(domain.cardinality),
                    static_cast<long long>(
                        metrics.current_live_payload_bytes));
            }
        } catch (const std::exception &exception) {
            HandleVarcharDictionaryBuildFailure(
                *runtime, exception.what());
            continue;
        } catch (...) {
            HandleVarcharDictionaryBuildFailure(
                *runtime,
                "dictionary finalization or publication failed");
            continue;
        }
        runtime->builder.reset();
    }
}

void TqexExecutionSourceState::HandleVarcharDictionaryBuildFailure(
 NativeVarcharDictionaryExecutionRequest &runtime,
 const string &detail) {
    const auto expected_budget =
        IsExpectedVarcharDictionaryBudgetRejection(detail);
    const auto reason =
        expected_budget
            ? ResidentVarcharDictionaryReason::BUDGET_REJECTED
            : ResidentVarcharDictionaryReason::BUILD_FAILED;
    runtime.build_lease.Abort(reason);
    runtime.builder.reset();
    const auto *dictionary_trace =
        std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
    if (dictionary_trace && std::strcmp(dictionary_trace, "1") == 0) {
        std::fprintf(
            stderr,
            "TQEX_VARCHAR_DICTIONARY_TRACE phase=failure source=%llu "
            "scanned=%lld reason=%s detail=%s\n",
            static_cast<unsigned long long>(runtime.request.output_source),
            static_cast<long long>(runtime.scanned_rows),
            ResidentVarcharDictionaryReasonName(reason), detail.c_str());
    }
    if (!expected_budget ||
        varchar_dictionary_policy ==
            ResidentVarcharDictionaryPolicy::REQUIRED) {
        ThrowResidentVarcharDictionaryAdmissionUnavailable(
            reason, detail);
    }
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
