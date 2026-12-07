// SPDX-License-Identifier: Apache-2.0
// C ABI bridge for sort, row Top-N, filter, expression, and fused expression operators.
#include "c_abi_bridge_internal.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <utility>

namespace duckdb {
namespace tqex {

vector<int64_t> NativeAggregateBackend::SortRowIndices(const vector<tqex_sort_key_spec> &keys,
                                                      int64_t row_count, int64_t limit,
                                                      int64_t offset) const {
    auto sort_row_indices_fn = RequireFeature(syms->sort_row_indices, "sort", "row ordering");
    vector<int64_t> row_indices;
    const auto output_count = row_count <= 0 || offset >= row_count
                                  ? 0
                                  : (limit < 0 ? row_count - offset
                                               : std::min(limit, row_count - offset));
    row_indices.resize(NumericCast<size_t>(output_count));
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (sort_row_indices_fn(keys.empty() ? nullptr : keys.data(),
                            NumericCast<int64_t>(keys.size()), row_count, limit, offset,
                            device_index, row_indices.data(),
                            NumericCast<int64_t>(row_indices.size()), &row_indices_count,
                            error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown sort failure";
        throw ExecutorException("TQEX native sort failed: " + detail);
    }
    row_indices.resize(NumericCast<size_t>(row_indices_count));
    return row_indices;
}

vector<int64_t> NativeAggregateBackend::SortRowIndicesBatch(
    const tqex_batch_state *batch, const vector<tqex_sort_batch_key_spec> &keys,
    int64_t limit, int64_t offset) const {
    auto sort_row_indices_batch_fn =
        RequireFeature(syms->sort_row_indices_batch, "sort", "resident row ordering");
    auto batch_row_count_fn = RequireFeature(batch_row_count, "batch row counts", "resident sort");
    vector<int64_t> row_indices;
    int64_t row_count = 0;
    if (batch) {
        row_count = batch_row_count_fn(batch);
    }
    const auto output_count = row_count <= 0 || offset >= row_count
                                  ? 0
                                  : (limit < 0 ? row_count - offset
                                               : std::min(limit, row_count - offset));
    row_indices.resize(NumericCast<size_t>(output_count));
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (sort_row_indices_batch_fn(batch, keys.empty() ? nullptr : keys.data(),
                                  NumericCast<int64_t>(keys.size()), limit, offset,
                                  row_indices.data(), NumericCast<int64_t>(row_indices.size()),
                                  &row_indices_count, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown resident sort failure";
        throw ExecutorException("TQEX native resident sort failed: " + detail);
    }
    row_indices.resize(NumericCast<size_t>(row_indices_count));
    return row_indices;
}

vector<int64_t> NativeAggregateBackend::BoundedSortRowIndicesBatch(
    const tqex_batch_state *batch,
    const vector<tqex_sort_batch_key_spec> &keys, int64_t limit,
    int64_t offset) const {
    auto bounded_sort_row_indices_batch_fn = RequireFeature(
        syms->bounded_sort_row_indices_batch, "sort", "bounded resident row ordering");
    const auto output_capacity =
        limit > 0 && limit <= static_cast<int64_t>(TQEX_BOUNDED_TOPN_MAX_WINDOW)
            ? limit
            : 0;
    vector<int64_t> row_indices(NumericCast<size_t>(output_capacity));
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (bounded_sort_row_indices_batch_fn(
            batch, keys.empty() ? nullptr : keys.data(),
            NumericCast<int64_t>(keys.size()), limit, offset,
            row_indices.data(), NumericCast<int64_t>(row_indices.size()),
            &row_indices_count, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded resident sort failure";
        throw ExecutorException("TQEX native bounded resident sort failed: " + detail);
    }
    if (row_indices_count < 0 || row_indices_count > output_capacity) {
        throw ExecutorException(
            "TQEX native bounded resident sort returned an invalid row count");
    }
    row_indices.resize(NumericCast<size_t>(row_indices_count));
    return row_indices;
}

shared_ptr<NativeRowTopNProgram> NativeAggregateBackend::CreateRowTopN(
    const vector<tqex_sort_batch_key_spec> &keys,
    const vector<tqex_row_topn_column_spec> &payloads, int64_t limit,
    int64_t offset, int64_t max_input_rows,
    int64_t max_live_payload_bytes) const {
    using CreateFn = int32_t (*)(
        const tqex_sort_batch_key_spec *, int64_t,
        const tqex_row_topn_column_spec *, int64_t, int64_t, int64_t,
        int64_t, int64_t, int32_t, tqex_row_topn_state **, char *, size_t);
    using DestroyFn = void (*)(tqex_row_topn_state *);
    auto create = LoadSymbol<CreateFn>(handle, "tqex_row_topn_state_create");
    auto destroy = LoadSymbol<DestroyFn>(handle, "tqex_row_topn_state_destroy");
    tqex_row_topn_state *state = nullptr;
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    if (create(keys.data(), NumericCast<int64_t>(keys.size()), payloads.data(),
               NumericCast<int64_t>(payloads.size()), limit, offset,
               max_input_rows, max_live_payload_bytes, device_index, &state,
               error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent row Top-N creation failure";
        throw ExecutorException("TQEX persistent row Top-N creation failed: " + detail);
    }
    return shared_ptr<NativeRowTopNProgram>(
        new NativeRowTopNProgram(destroy, state, payloads));
}

bool NativeAggregateBackend::SupportsRowTopNDictionaryBinding() const {
    return syms->row_topn_bind_dictionary != nullptr;
}

void NativeAggregateBackend::BindRowTopNDictionary(
    NativeRowTopNProgram &program, int32_t slot,
    const shared_ptr<NativeStringDictionaryProgram> &dictionary) const {
    auto bind = RequireFeature(
        syms->row_topn_bind_dictionary, "row Top-N dictionary binding", "binding");
    if (!program.state || !dictionary || !dictionary->state) {
        throw InvalidInputException(
            "TQEX row Top-N dictionary binding received an invalid program");
    }
    for (const auto &existing : program.dictionary_bindings) {
        if (existing.slot != slot) {
            continue;
        }
        if (existing.dictionary.get() == dictionary.get()) {
            return;
        }
        throw InvalidInputException(
            "TQEX row Top-N dictionary slot is already bound to another dictionary");
    }

    program.dictionary_bindings.push_back(
        NativeRowTopNDictionaryBinding {slot, dictionary});
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    if (bind(program.state, slot, dictionary->state, error.data(),
             error.size()) != 0) {
        program.dictionary_bindings.pop_back();
        const string detail =
            error[0] ? string(error.data())
                     : "unknown row Top-N dictionary binding failure";
        throw ExecutorException(
            "TQEX row Top-N dictionary binding failed: " + detail);
    }
}

void NativeAggregateBackend::UpdateRowTopN(
    const NativeRowTopNProgram &program, const tqex_batch_state *batch) const {
    using UpdateFn = int32_t (*)(tqex_row_topn_state *, const tqex_batch_state *,
                                 char *, size_t);
    auto update = LoadSymbol<UpdateFn>(handle, "tqex_row_topn_state_update");
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    if (update(program.state, batch, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent row Top-N update failure";
        throw ExecutorException("TQEX persistent row Top-N update failed: " + detail);
    }
}

vector<NativeRowTopNOutputColumn> NativeAggregateBackend::FinalizeRowTopN(
    const NativeRowTopNProgram &program, int64_t &row_count) const {
    using FinalizeFn = int32_t (*)(const tqex_row_topn_state *,
                                   tqex_row_topn_output_column *, int64_t,
                                   int64_t *, char *, size_t);
    auto finalize = LoadSymbol<FinalizeFn>(handle, "tqex_row_topn_state_finalize");
    vector<tqex_row_topn_output_column> outputs(program.payloads.size());
    for (idx_t index = 0; index < outputs.size(); ++index) {
        outputs[index].scalar_type = program.payloads[index].scalar_type;
    }
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    row_count = 0;
    if (finalize(program.state, outputs.data(), NumericCast<int64_t>(outputs.size()),
                 &row_count, error.data(), error.size()) != 0) {
        throw ExecutorException("TQEX persistent row Top-N sizing failed: " +
                                string(error.data()));
    }
    vector<NativeRowTopNOutputColumn> result(outputs.size());
    for (idx_t index = 0; index < outputs.size(); ++index) {
        result[index].scalar_type = outputs[index].scalar_type;
        result[index].validity.resize(NumericCast<idx_t>(row_count));
        outputs[index].validity = result[index].validity.data();
        outputs[index].validity_capacity = row_count;
        if (outputs[index].scalar_type == TQEX_SORT_SCALAR_STRING) {
            result[index].offsets.resize(NumericCast<idx_t>(row_count + 1));
            result[index].bytes.resize(
                NumericCast<idx_t>(outputs[index].required_string_bytes));
            outputs[index].string_offsets = result[index].offsets.data();
            outputs[index].string_offsets_capacity = row_count + 1;
            outputs[index].string_bytes = result[index].bytes.empty()
                                              ? nullptr
                                              : result[index].bytes.data();
            outputs[index].string_bytes_capacity =
                outputs[index].required_string_bytes;
        } else if (outputs[index].scalar_type == TQEX_SORT_SCALAR_INT64) {
            result[index].numeric_values.resize(NumericCast<idx_t>(row_count));
            outputs[index].values = result[index].numeric_values.data();
            outputs[index].values_capacity = row_count;
        } else {
            throw ExecutorException("TQEX persistent row Top-N output type is unsupported");
        }
    }
    if (finalize(program.state, outputs.data(), NumericCast<int64_t>(outputs.size()),
                 &row_count, error.data(), error.size()) != 0) {
        throw ExecutorException("TQEX persistent row Top-N finalize failed: " +
                                string(error.data()));
    }
    return result;
}

shared_ptr<NativeFilterProgram> NativeAggregateBackend::CreateFilter(
    const vector<tqex_filter_clause> &clauses, int32_t root_index) {
    auto filter_create_fn = RequireFeature(syms->filter_create, "filter", "creation");
    auto filter_destroy_fn = RequireFeature(filter_destroy, "filter", "destruction");
    tqex_filter_state *state = nullptr;
    std::array<char, TQEX_FILTER_C_API_ERROR_CAPACITY> error {};
    if (filter_create_fn(clauses.data(), NumericCast<int64_t>(clauses.size()), root_index,
                         device_index, &state, error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown filter creation failure";
        throw ExecutorException("TQEX native filter creation failed: " + detail);
    }
    return shared_ptr<NativeFilterProgram>(new NativeFilterProgram(filter_destroy_fn, state));
}

void NativeAggregateBackend::ApplyFilter(const NativeFilterProgram &filter,
                                         tqex_batch_state *batch,
                                         const vector<int32_t> &column_slots) const {
    auto filter_evaluate_batch_fn =
        RequireFeature(syms->filter_evaluate_batch, "filter", "evaluation");
    std::array<char, TQEX_FILTER_C_API_ERROR_CAPACITY> error {};
    if (filter_evaluate_batch_fn(filter.state, batch, column_slots.data(),
                                 NumericCast<int64_t>(column_slots.size()), error.data(),
                                 error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown filter evaluation failure";
        throw ExecutorException("TQEX native filter evaluation failed: " + detail);
    }
}

void NativeAggregateBackend::DestroyFilter(tqex_filter_state *filter) const {
    if (filter) {
        RequireFeature(filter_destroy, "filter", "destruction")(filter);
    }
}

shared_ptr<NativeExpressionProgram> NativeAggregateBackend::CreateExpression(
    const vector<tqex_expression_instruction> &instructions,
    const vector<tqex_expression_output_spec> &outputs) {
    auto expression_create_fn = RequireFeature(syms->expression_create, "expression", "creation");
    auto expression_destroy_fn = RequireFeature(syms->expression_destroy, "expression", "destruction");
    tqex_expression_program *program = nullptr;
    std::array<char, TQEX_EXPRESSION_C_API_ERROR_CAPACITY> error {};
    if (expression_create_fn(instructions.data(), NumericCast<int64_t>(instructions.size()),
                             outputs.data(), NumericCast<int64_t>(outputs.size()), &program,
                             error.data(), error.size()) != 0 || !program) {
        const string detail = error[0] ? string(error.data()) : "unknown expression creation failure";
        throw ExecutorException("TQEX native expression creation failed: " + detail);
    }
    return shared_ptr<NativeExpressionProgram>(
        new NativeExpressionProgram(expression_destroy_fn, program));
}

vector<int32_t> NativeAggregateBackend::ApplyExpression(
    const NativeExpressionProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &input_slots, idx_t output_count) const {
    auto expression_evaluate_batch_fn =
        RequireFeature(syms->expression_evaluate_batch, "expression", "evaluation");
    vector<int32_t> output_slots(output_count, -1);
    std::array<char, TQEX_EXPRESSION_C_API_ERROR_CAPACITY> error {};
    if (expression_evaluate_batch_fn(program.program, batch, input_slots.data(),
                                     NumericCast<int64_t>(input_slots.size()),
                                     output_slots.data(),
                                     NumericCast<int64_t>(output_slots.size()), error.data(),
                                     error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown expression evaluation failure";
        throw ExecutorException("TQEX native expression evaluation failed: " + detail);
    }
    return output_slots;
}

shared_ptr<NativeFusedExpressionProgram> NativeAggregateBackend::TryCreateFusedExpression(
    const vector<tqex_filter_clause> &filter_clauses, int32_t filter_root_index,
    const vector<tqex_expression_instruction> &expression_instructions,
    const vector<tqex_expression_output_spec> &expression_outputs, string &error) const {
    error.clear();
    if (!syms->fused_expression_version || !syms->fused_expression_create ||
        !syms->fused_expression_evaluate_batch || !syms->fused_expression_destroy) {
        error = "fused expression C API is unavailable";
        return nullptr;
    }
    tqex_fused_expression_program *program = nullptr;
    std::array<char, TQEX_FUSED_EXPRESSION_C_API_ERROR_CAPACITY> native_error {};
    const auto *filter_data = filter_clauses.empty() ? nullptr : filter_clauses.data();
    const auto *instruction_data =
        expression_instructions.empty() ? nullptr : expression_instructions.data();
    const auto *output_data = expression_outputs.empty() ? nullptr : expression_outputs.data();
    if (syms->fused_expression_create(
            filter_data, NumericCast<int64_t>(filter_clauses.size()), filter_root_index,
            instruction_data, NumericCast<int64_t>(expression_instructions.size()),
            output_data, NumericCast<int64_t>(expression_outputs.size()), &program,
            native_error.data(), native_error.size()) != 0 || !program) {
        error = native_error[0] ? string(native_error.data())
                                : "unknown fused expression creation failure";
        return nullptr;
    }
    return shared_ptr<NativeFusedExpressionProgram>(
        new NativeFusedExpressionProgram(syms->fused_expression_destroy, program));
}

vector<int32_t> NativeAggregateBackend::ApplyFusedExpression(
    const NativeFusedExpressionProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &filter_input_slots,
    const vector<int32_t> &expression_input_slots, idx_t output_count) const {
    vector<int32_t> output_slots(output_count, -1);
    std::array<char, TQEX_FUSED_EXPRESSION_C_API_ERROR_CAPACITY> error {};
    const auto *filter_slots = filter_input_slots.empty() ? nullptr : filter_input_slots.data();
    const auto *expression_slots =
        expression_input_slots.empty() ? nullptr : expression_input_slots.data();
    auto *outputs = output_slots.empty() ? nullptr : output_slots.data();
    if (syms->fused_expression_evaluate_batch(
            program.program, batch, filter_slots,
            NumericCast<int64_t>(filter_input_slots.size()), expression_slots,
            NumericCast<int64_t>(expression_input_slots.size()), outputs,
            NumericCast<int64_t>(output_slots.size()), error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown fused expression evaluation failure";
        throw ExecutorException("TQEX fused WHERE/SELECT evaluation failed: " + detail);
    }
    return output_slots;
}

} // namespace tqex
} // namespace duckdb
