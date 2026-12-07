// SPDX-License-Identifier: Apache-2.0
// C ABI bridge for batch-project and persistent hash join operators.
#include "c_abi_bridge_internal.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <string>

namespace duckdb {
namespace tqex {

namespace {

struct NativeBatchOwnership {
    const NativeAggregateBackend *backend = nullptr;
    tqex_batch_state *batch = nullptr;

    ~NativeBatchOwnership() {
        if (backend && batch) {
            backend->DestroyBatch(batch);
        }
    }

    tqex_batch_state *Release() {
        auto *owned_batch = batch;
        batch = nullptr;
        return owned_batch;
    }
};

void ValidatePersistentHashJoinBatch(
    const tqex_batch_state *batch, int32_t expected_device,
    int32_t (*column_count_fn)(const tqex_batch_state *),
    int32_t (*device_index_fn)(const tqex_batch_state *),
    const vector<int32_t> &slots, const char *description) {
    if (!batch) {
        throw InvalidInputException("TQEX persistent hash join " + string(description) +
                                    " batch must not be null");
    }
    const auto batch_device = device_index_fn(batch);
    if (batch_device != expected_device) {
        throw InvalidInputException(
            "TQEX persistent hash join " + string(description) +
            " batch device does not match the backend device");
    }
    const auto column_count = column_count_fn(batch);
    if (column_count < 0) {
        throw ExecutorException("TQEX persistent hash join " + string(description) +
                                " batch returned an invalid column count");
    }
    for (const auto slot : slots) {
        if (slot < 0 || slot >= column_count) {
            throw InvalidInputException(
                "TQEX persistent hash join " + string(description) +
                " slot is outside the resident batch schema");
        }
    }
}

int32_t PersistentHashJoinExpectedOutputColumns(
    int32_t join_kind, bool include_row_ids, idx_t probe_payload_count,
    int64_t build_payload_count) {
    int64_t result = include_row_ids ? 2 : 0;
    result += NumericCast<int64_t>(probe_payload_count);
    if (join_kind == TQEX_HASH_JOIN_KIND_INNER ||
        join_kind == TQEX_HASH_JOIN_KIND_LEFT) {
        result += build_payload_count;
    }
    return NumericCast<int32_t>(result);
}

} // namespace

tqex_batch_state *NativeAggregateBackend::ExecuteHashJoinBatchProject(
    const tqex_batch_state *build_batch, const vector<int32_t> &build_key_slots,
    const vector<int32_t> &build_payload_slots, const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots, const vector<int32_t> &probe_payload_slots) const {
    auto hash_join_execute_batch_project_fn = RequireFeature(
        syms->hash_join_execute_batch_project, "hash join batch project", "projection");
    tqex_hash_join_result result {};
    NativeBatchOwnership result_batch_guard;
    result_batch_guard.backend = this;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (hash_join_execute_batch_project_fn(
            build_batch, build_key_slots.empty() ? nullptr : build_key_slots.data(),
            NumericCast<int64_t>(build_key_slots.size()),
            build_payload_slots.empty() ? nullptr : build_payload_slots.data(),
            NumericCast<int64_t>(build_payload_slots.size()), probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()),
            probe_payload_slots.empty() ? nullptr : probe_payload_slots.data(),
            NumericCast<int64_t>(probe_payload_slots.size()), &result_batch_guard.batch, &result,
            error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown hash join projection failure";
        throw ExecutorException("TQEX native hash join batch project failed: " + detail);
    }
    if (result.status != 0) {
        const string detail = result.error[0] ? string(result.error)
                                              : "unknown hash join projection result failure";
        throw ExecutorException("TQEX native hash join batch project failed: " + detail);
    }
    if (!result_batch_guard.batch) {
        throw ExecutorException("TQEX native hash join batch project failed: returned batch was null");
    }
    return result_batch_guard.Release();
}

shared_ptr<NativePersistentHashJoinProgram>
NativeAggregateBackend::CreatePersistentHashJoin(
    const vector<int32_t> &key_scalar_types, int32_t join_kind,
    bool probe_is_left, bool include_row_ids, int64_t initial_build_capacity,
    int64_t max_build_rows) const {
    auto state_create_fn = RequireFeature(
        syms->hash_join_state_create, "persistent hash join", "state creation");
    auto state_destroy_fn = RequireFeature(
        syms->hash_join_state_destroy, "persistent hash join", "state destruction");
    tqex_hash_join_state *state = nullptr;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    const auto status = state_create_fn(
        key_scalar_types.empty() ? nullptr : key_scalar_types.data(),
        NumericCast<int64_t>(key_scalar_types.size()), join_kind,
        probe_is_left ? 1 : 0, initial_build_capacity, max_build_rows,
        device_index, &state, error.data(), error.size());
    if (status != 0 || !state) {
        if (state) {
            state_destroy_fn(state);
        }
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join state creation failure";
        throw ExecutorException(
            "TQEX persistent hash join state creation failed: " + detail);
    }
    std::unique_ptr<tqex_hash_join_state, CAbiBridgeSymbols::HashJoinStateDestroyFunction> state_guard(
        state, state_destroy_fn);
    auto program = shared_ptr<NativePersistentHashJoinProgram>(
        new NativePersistentHashJoinProgram(
            state_destroy_fn, state, key_scalar_types, join_kind, probe_is_left,
            include_row_ids, device_index));
    state_guard.release();
    return program;
}

shared_ptr<NativePersistentHashJoinProgram>
NativeAggregateBackend::CreatePersistentHashJoinBounded(
    const vector<int32_t> &key_scalar_types, int32_t join_kind,
    bool probe_is_left, bool include_row_ids, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes) const {
    auto state_create_fn = RequireFeature(
        syms->hash_join_state_create_bounded, "bounded persistent hash join",
        "state creation");
    auto state_destroy_fn = RequireFeature(
        syms->hash_join_state_destroy, "bounded persistent hash join",
        "state destruction");
    tqex_hash_join_state *state = nullptr;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    const auto status = state_create_fn(
        key_scalar_types.empty() ? nullptr : key_scalar_types.data(),
        NumericCast<int64_t>(key_scalar_types.size()), join_kind,
        probe_is_left ? 1 : 0, initial_build_capacity, max_build_rows,
        max_resident_payload_bytes, device_index, &state, error.data(),
        error.size());
    if (status != 0 || !state) {
        if (state) {
            state_destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded persistent hash join state creation failure";
        throw ExecutorException(
            "TQEX bounded persistent hash join state creation failed: " +
            detail);
    }
    std::unique_ptr<tqex_hash_join_state, CAbiBridgeSymbols::HashJoinStateDestroyFunction>
        state_guard(state, state_destroy_fn);
    auto program = shared_ptr<NativePersistentHashJoinProgram>(
        new NativePersistentHashJoinProgram(
            state_destroy_fn, state, key_scalar_types, join_kind,
            probe_is_left, include_row_ids, device_index));
    state_guard.release();
    return program;
}

shared_ptr<NativePersistentHashJoinProgram>
NativeAggregateBackend::CreatePersistentHashJoinBuildOutputBounded(
    const vector<int32_t> &key_scalar_types, int32_t join_kind,
    bool probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes) const {
    auto state_create_fn = RequireFeature(
        syms->hash_join_state_create_build_output_bounded,
        "build-output persistent hash join", "state creation");
    auto state_destroy_fn = RequireFeature(
        syms->hash_join_state_destroy, "build-output persistent hash join",
        "state destruction");
    if (join_kind != TQEX_HASH_JOIN_KIND_SEMI || probe_is_left) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join requires SEMI with probe_is_left=false");
    }
    tqex_hash_join_state *state = nullptr;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    const auto status = state_create_fn(
        key_scalar_types.empty() ? nullptr : key_scalar_types.data(),
        NumericCast<int64_t>(key_scalar_types.size()), join_kind, 0,
        initial_build_capacity, max_build_rows, max_resident_payload_bytes,
        device_index, &state, error.data(), error.size());
    if (status != 0 || !state) {
        if (state) {
            state_destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown build-output persistent hash join state creation failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join state creation failed: " +
            detail);
    }
    std::unique_ptr<tqex_hash_join_state, CAbiBridgeSymbols::HashJoinStateDestroyFunction>
        state_guard(state, state_destroy_fn);
    auto program = shared_ptr<NativePersistentHashJoinProgram>(
        new NativePersistentHashJoinProgram(
            state_destroy_fn, state, key_scalar_types, join_kind,
            probe_is_left, false, device_index));
    state_guard.release();
    return program;
}

void NativeAggregateBackend::BuildUpdatePersistentHashJoin(
    NativePersistentHashJoinProgram &program,
    const tqex_batch_state *build_batch,
    const vector<int32_t> &build_key_slots,
    const vector<int32_t> &build_payload_slots) const {
    auto build_update_fn = RequireFeature(
        syms->hash_join_state_build_update_batch, "persistent hash join", "build update");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "persistent hash join batch metadata", "build validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "persistent hash join batch metadata", "build validation");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    if (program.build_finalized) {
        throw InvalidInputException(
            "TQEX persistent hash join build was already finalized");
    }
    if (build_key_slots.size() != program.key_scalar_types.size()) {
        throw InvalidInputException(
            "TQEX persistent hash join build key count does not match the state schema");
    }
    if (program.build_payload_count >= 0 &&
        program.build_payload_count != NumericCast<int64_t>(build_payload_slots.size())) {
        throw InvalidInputException(
            "TQEX persistent hash join build payload count changed between morsels");
    }
    vector<int32_t> referenced_slots = build_key_slots;
    referenced_slots.insert(referenced_slots.end(), build_payload_slots.begin(),
                            build_payload_slots.end());
    ValidatePersistentHashJoinBatch(
        build_batch, device_index, column_count_fn, device_index_fn,
        referenced_slots, "build");

    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (build_update_fn(
            program.state, build_batch,
            build_key_slots.empty() ? nullptr : build_key_slots.data(),
            NumericCast<int64_t>(build_key_slots.size()),
            build_payload_slots.empty() ? nullptr : build_payload_slots.data(),
            NumericCast<int64_t>(build_payload_slots.size()), error.data(),
            error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join build update failure";
        throw ExecutorException(
            "TQEX persistent hash join build update failed: " + detail);
    }
    program.build_payload_count = NumericCast<int64_t>(build_payload_slots.size());

    const auto build_rows = PersistentHashJoinBuildRowCount(program);
    const auto allocated_capacity = PersistentHashJoinAllocatedBuildCapacity(program);
    if (allocated_capacity < build_rows) {
        throw ExecutorException(
            "TQEX persistent hash join reported build capacity below its row count");
    }
    PersistentHashJoinIndexRunCount(program);
}

void NativeAggregateBackend::FinalizePersistentHashJoinBuild(
    NativePersistentHashJoinProgram &program) const {
    auto finalize_build_fn = RequireFeature(
        syms->hash_join_state_finalize_build, "persistent hash join", "build finalization");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    if (program.build_payload_count < 0) {
        throw InvalidInputException(
            "TQEX persistent hash join build finalization requires a schema update");
    }
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (finalize_build_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join build finalization failure";
        throw ExecutorException(
            "TQEX persistent hash join build finalization failed: " + detail);
    }
    program.build_finalized = true;
}

NativePersistentHashJoinProbeResult
NativeAggregateBackend::ProbePersistentHashJoinBatchProject(
    const NativePersistentHashJoinProgram &program,
    const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots,
    const vector<int32_t> &probe_payload_slots,
    int32_t probe_row_id_slot) const {
    auto probe_fn = RequireFeature(
        syms->hash_join_state_probe_batch_project, "persistent hash join", "probe projection");
    auto row_count_fn = RequireFeature(
        batch_row_count, "persistent hash join batch metadata", "result validation");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "persistent hash join batch metadata", "probe validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "persistent hash join batch metadata", "probe validation");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    if (!program.build_finalized || program.build_payload_count < 0) {
        throw InvalidInputException(
            "TQEX persistent hash join build must be finalized before probing");
    }
    if (probe_key_slots.size() != program.key_scalar_types.size()) {
        throw InvalidInputException(
            "TQEX persistent hash join probe key count does not match the state schema");
    }
    if (!program.include_row_ids && probe_row_id_slot != -1) {
        throw InvalidInputException(
            "TQEX persistent hash join probe row-id slot requires row-id output");
    }
    vector<int32_t> referenced_slots = probe_key_slots;
    referenced_slots.insert(referenced_slots.end(), probe_payload_slots.begin(),
                            probe_payload_slots.end());
    if (probe_row_id_slot >= 0) {
        referenced_slots.push_back(probe_row_id_slot);
    }
    ValidatePersistentHashJoinBatch(
        probe_batch, device_index, column_count_fn, device_index_fn,
        referenced_slots, "probe");

    NativeBatchOwnership result_batch_guard;
    result_batch_guard.backend = this;
    tqex_hash_join_result counters {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (probe_fn(
            program.state, probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()),
            probe_payload_slots.empty() ? nullptr : probe_payload_slots.data(),
            NumericCast<int64_t>(probe_payload_slots.size()),
            program.include_row_ids ? 1 : 0, probe_row_id_slot,
            &result_batch_guard.batch, &counters, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join probe failure";
        throw ExecutorException(
            "TQEX persistent hash join probe projection failed: " + detail);
    }
    if (counters.status != 0) {
        const string detail = counters.error[0]
                                  ? string(counters.error)
                                  : "unknown persistent hash join probe result failure";
        throw ExecutorException(
            "TQEX persistent hash join probe projection failed: " + detail);
    }
    if (!result_batch_guard.batch) {
        throw ExecutorException(
            "TQEX persistent hash join probe projection returned a null batch");
    }

    const auto result_row_count = row_count_fn(result_batch_guard.batch);
    const auto result_column_count = column_count_fn(result_batch_guard.batch);
    const auto result_device = device_index_fn(result_batch_guard.batch);
    const auto expected_column_count = PersistentHashJoinExpectedOutputColumns(
        program.join_kind, program.include_row_ids, probe_payload_slots.size(),
        program.build_payload_count);
    const auto build_row_count = PersistentHashJoinBuildRowCount(program);
    if (counters.join_kind != program.join_kind || counters.output_count < 0 ||
        counters.matched_build_count < 0 ||
        counters.matched_build_count > build_row_count ||
        counters.unmatched_build_count !=
            build_row_count - counters.matched_build_count ||
        counters.marker_count != 0) {
        throw ExecutorException(
            "TQEX persistent hash join probe returned invalid counters");
    }
    if (result_row_count != counters.output_count ||
        result_column_count != expected_column_count || result_device != device_index) {
        throw ExecutorException(
            "TQEX persistent hash join probe returned an invalid resident batch schema");
    }

    NativePersistentHashJoinProbeResult result;
    result.batch = result_batch_guard.Release();
    result.counters = counters;
    return result;
}

NativePersistentHashJoinProbeResult
NativeAggregateBackend::ProbePersistentHashJoinBatchProjectBounded(
    const NativePersistentHashJoinProgram &program,
    const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots,
    const vector<int32_t> &probe_payload_slots,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes, int32_t probe_row_id_slot) const {
    auto probe_fn = RequireFeature(
        syms->hash_join_state_probe_batch_project_bounded,
        "bounded persistent hash join", "probe projection");
    auto row_count_fn = RequireFeature(
        batch_row_count, "bounded persistent hash join batch metadata",
        "result validation");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "bounded persistent hash join batch metadata",
        "probe validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "bounded persistent hash join batch metadata",
        "probe validation");
    if (program.device_index != device_index || !program.build_finalized ||
        program.build_payload_count < 0 ||
        probe_key_slots.size() != program.key_scalar_types.size() ||
        (!program.include_row_ids && probe_row_id_slot != -1) ||
        max_output_rows < 0 || max_output_payload_bytes < 0 ||
        max_live_payload_bytes <= 0) {
        throw InvalidInputException(
            "TQEX bounded persistent hash join probe contract is invalid");
    }
    vector<int32_t> referenced_slots = probe_key_slots;
    referenced_slots.insert(referenced_slots.end(),
                            probe_payload_slots.begin(),
                            probe_payload_slots.end());
    if (probe_row_id_slot >= 0) {
        referenced_slots.push_back(probe_row_id_slot);
    }
    ValidatePersistentHashJoinBatch(
        probe_batch, device_index, column_count_fn, device_index_fn,
        referenced_slots, "bounded probe");

    NativeBatchOwnership result_batch_guard;
    result_batch_guard.backend = this;
    tqex_hash_join_result counters {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (probe_fn(
            program.state, probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()),
            probe_payload_slots.empty() ? nullptr
                                        : probe_payload_slots.data(),
            NumericCast<int64_t>(probe_payload_slots.size()),
            program.include_row_ids ? 1 : 0, probe_row_id_slot,
            max_output_rows, max_output_payload_bytes,
            max_live_payload_bytes, &result_batch_guard.batch, &counters,
            error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded persistent hash join probe failure";
        throw ExecutorException(
            "TQEX bounded persistent hash join probe projection failed: " +
            detail);
    }
    if (counters.status != 0 || !result_batch_guard.batch) {
        const string detail = counters.error[0]
                                  ? string(counters.error)
                                  : "bounded persistent hash join returned an invalid result";
        throw ExecutorException(
            "TQEX bounded persistent hash join probe projection failed: " +
            detail);
    }
    const auto result_row_count = row_count_fn(result_batch_guard.batch);
    const auto result_column_count = column_count_fn(result_batch_guard.batch);
    const auto result_device = device_index_fn(result_batch_guard.batch);
    const auto expected_column_count = PersistentHashJoinExpectedOutputColumns(
        program.join_kind, program.include_row_ids,
        probe_payload_slots.size(), program.build_payload_count);
    const auto build_row_count = PersistentHashJoinBuildRowCount(program);
    if (counters.join_kind != program.join_kind ||
        counters.output_count < 0 ||
        counters.output_count > max_output_rows ||
        counters.matched_build_count < 0 ||
        counters.matched_build_count > build_row_count ||
        counters.unmatched_build_count !=
            build_row_count - counters.matched_build_count ||
        counters.marker_count != 0 ||
        result_row_count != counters.output_count ||
        result_column_count != expected_column_count ||
        result_device != device_index) {
        throw ExecutorException(
            "TQEX bounded persistent hash join returned invalid counters or batch schema");
    }
    NativePersistentHashJoinProbeResult result;
    result.batch = result_batch_guard.Release();
    result.counters = counters;
    return result;
}

tqex_hash_join_result
NativeAggregateBackend::AccumulatePersistentHashJoinBuildMatches(
    NativePersistentHashJoinProgram &program,
    const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots, int64_t max_probe_rows,
    int64_t max_live_payload_bytes) const {
    auto accumulate_fn = RequireFeature(
        syms->hash_join_state_accumulate_build_matches,
        "build-output persistent hash join", "probe accumulation");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "build-output persistent hash join batch metadata",
        "probe validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "build-output persistent hash join batch metadata",
        "probe validation");
    if (program.device_index != device_index || !program.build_finalized ||
        program.build_matches_finalized ||
        program.join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
        program.probe_is_left || program.build_payload_count != 1 ||
        probe_key_slots.size() != program.key_scalar_types.size() ||
        max_probe_rows < 0 || max_live_payload_bytes <= 0) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join accumulation contract is invalid");
    }
    ValidatePersistentHashJoinBatch(
        probe_batch, device_index, column_count_fn, device_index_fn,
        probe_key_slots, "build-output probe");

    tqex_hash_join_result result {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (accumulate_fn(
            program.state, probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()), max_probe_rows,
            max_live_payload_bytes, &result, error.data(), error.size()) != 0 ||
        result.status != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : result.error[0]
                                        ? string(result.error)
                                        : "unknown build-output match accumulation failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join accumulation failed: " +
            detail);
    }
    const auto build_rows = PersistentHashJoinBuildRowCount(program);
    if (result.join_kind != program.join_kind || result.output_count != 0 ||
        result.matched_build_count != 0 ||
        result.unmatched_build_count != 0 ||
        result.marker_count != build_rows) {
        throw ExecutorException(
            "TQEX build-output persistent hash join accumulation returned invalid counters");
    }
    return result;
}

tqex_hash_join_result
NativeAggregateBackend::FinalizePersistentHashJoinBuildMatches(
    NativePersistentHashJoinProgram &program) const {
    auto finalize_fn = RequireFeature(
        syms->hash_join_state_finalize_build_matches,
        "build-output persistent hash join", "match finalization");
    if (program.device_index != device_index || !program.build_finalized ||
        program.join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
        program.probe_is_left || program.build_payload_count != 1) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join match finalization contract is invalid");
    }
    tqex_hash_join_result result {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, &result, error.data(), error.size()) != 0 ||
        result.status != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : result.error[0]
                                        ? string(result.error)
                                        : "unknown build-output match finalization failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join match finalization failed: " +
            detail);
    }
    const auto build_rows = PersistentHashJoinBuildRowCount(program);
    if (result.join_kind != program.join_kind || result.output_count < 0 ||
        result.output_count != result.matched_build_count ||
        result.matched_build_count > build_rows ||
        result.unmatched_build_count !=
            build_rows - result.matched_build_count ||
        result.marker_count != build_rows) {
        throw ExecutorException(
            "TQEX build-output persistent hash join match finalization returned invalid counters");
    }
    program.build_matches_finalized = true;
    return result;
}

NativePersistentHashJoinMatchedBuildWindow
NativeAggregateBackend::ProjectPersistentHashJoinMatchedBuildWindow(
    const NativePersistentHashJoinProgram &program, int64_t window_offset,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes) const {
    auto project_fn = RequireFeature(
        syms->hash_join_state_project_matched_build_window,
        "build-output persistent hash join", "matched build projection");
    auto row_count_fn = RequireFeature(
        batch_row_count, "build-output persistent hash join batch metadata",
        "result validation");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "build-output persistent hash join batch metadata",
        "result validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "build-output persistent hash join batch metadata",
        "result validation");
    if (program.device_index != device_index ||
        !program.build_matches_finalized ||
        program.join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
        program.probe_is_left || program.build_payload_count != 1 ||
        window_offset < 0 || max_output_rows < 0 ||
        max_output_payload_bytes < 0 || max_live_payload_bytes <= 0) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join window contract is invalid");
    }
    NativeBatchOwnership batch_guard;
    batch_guard.backend = this;
    NativePersistentHashJoinMatchedBuildWindow result;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (project_fn(
            program.state, window_offset, max_output_rows,
            max_output_payload_bytes, max_live_payload_bytes,
            &batch_guard.batch, &result.matched_build_total,
            &result.window_row_count, &result.next_window_offset,
            error.data(), error.size()) != 0 || !batch_guard.batch) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown matched build window projection failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join window projection failed: " +
            detail);
    }
    if (result.matched_build_total < 0 || result.window_row_count < 0 ||
        result.window_row_count > max_output_rows ||
        result.next_window_offset !=
            window_offset + result.window_row_count ||
        result.next_window_offset > result.matched_build_total ||
        row_count_fn(batch_guard.batch) != result.window_row_count ||
        column_count_fn(batch_guard.batch) != 1 ||
        device_index_fn(batch_guard.batch) != device_index) {
        throw ExecutorException(
            "TQEX build-output persistent hash join window returned invalid metadata or batch schema");
    }
    result.batch = batch_guard.Release();
    return result;
}

int64_t NativeAggregateBackend::PersistentHashJoinBuildRowCount(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        syms->hash_join_state_build_row_count, "persistent hash join", "build row count");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX persistent hash join returned an invalid build row count");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinAllocatedBuildCapacity(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        syms->hash_join_state_allocated_build_capacity, "persistent hash join",
        "allocated build capacity");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX persistent hash join returned an invalid allocated build capacity");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinIndexRunCount(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        syms->hash_join_state_index_run_count, "persistent hash join", "index run count");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX persistent hash join returned an invalid index run count");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinCurrentPayloadBytes(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        syms->hash_join_state_current_payload_bytes, "bounded persistent hash join",
        "current logical payload bytes");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded persistent hash join returned invalid current payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinPeakPayloadBytes(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        syms->hash_join_state_peak_payload_bytes, "bounded persistent hash join",
        "peak logical payload bytes");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded persistent hash join returned invalid peak payload bytes");
    }
    return count;
}

} // namespace tqex
} // namespace duckdb
