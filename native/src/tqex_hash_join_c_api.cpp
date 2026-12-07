#include "tqex_hash_join_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct LoadedKey {
    int32_t scalar_type = 0;
    at::Tensor values;
    at::Tensor validity;
};

struct JoinInput {
    std::vector<LoadedKey> keys;
    at::Tensor row_hashes;
    at::Tensor selection_mask;
    at::Tensor valid_rows;
    int64_t row_count = 0;
    at::Device device = at::Device(at::kCPU);
};

struct MatchProjection {
    at::Tensor build_rows;
    at::Tensor probe_rows;
    at::Tensor build_has_match;
    int64_t output_count = 0;
};

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

void ResetResult(tqex_hash_join_result *result) {
    result->status = 0;
    result->join_kind = 0;
    result->output_count = 0;
    result->matched_build_count = 0;
    result->unmatched_build_count = 0;
    result->marker_count = 0;
    result->error[0] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
}

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_HASH_JOIN_SCALAR_INT32:
        return at::kInt;
    case TQEX_HASH_JOIN_SCALAR_INT64:
        return at::kLong;
    case TQEX_HASH_JOIN_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_HASH_JOIN_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported hash join scalar type");
    }
}

at::Device ResolveDevice(int32_t device_index) {
    if (device_index == -1) {
        return at::Device(at::kCPU);
    }
    if (device_index < -1) {
        throw std::invalid_argument("device index must be -1 for CPU or non-negative for CUDA");
    }
    return at::Device(at::kCUDA, device_index);
}

int32_t ToJoinKind(int32_t join_kind) {
    switch (join_kind) {
    case TQEX_HASH_JOIN_KIND_INNER:
    case TQEX_HASH_JOIN_KIND_LEFT:
    case TQEX_HASH_JOIN_KIND_SEMI:
    case TQEX_HASH_JOIN_KIND_ANTI:
        return join_kind;
    default:
        throw std::invalid_argument("unsupported hash join kind");
    }
}

LoadedKey LoadKey(const tqex_hash_join_key_spec &spec, int64_t row_count, const at::Device &device) {
    LoadedKey loaded;
    loaded.scalar_type = spec.scalar_type;
    if (row_count == 0) {
        loaded.values = at::empty({0}, at::TensorOptions().dtype(ToAtenScalarType(spec.scalar_type)).device(device));
        loaded.validity = at::empty({0}, at::TensorOptions().dtype(at::kBool).device(device));
        return loaded;
    }
    if (!spec.values) {
        throw std::invalid_argument("join key values must not be null when row_count is non-zero");
    }
    auto cpu_values = at::from_blob(
        const_cast<void *>(spec.values), {row_count},
        at::TensorOptions().dtype(ToAtenScalarType(spec.scalar_type)).device(at::kCPU));
    loaded.values = device.is_cpu() ? cpu_values : cpu_values.to(device);
    if (spec.validity) {
        auto cpu_validity = at::from_blob(
            const_cast<uint8_t *>(spec.validity), {row_count},
            at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        auto device_validity = device.is_cpu() ? cpu_validity : cpu_validity.to(device);
        loaded.validity = device_validity.to(at::kBool);
    } else {
        loaded.validity = at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    return loaded;
}

at::Tensor NormalizeForHash(const at::Tensor &values, int32_t scalar_type) {
    if (values.numel() == 0) {
        return values.to(at::kLong);
    }
    switch (scalar_type) {
    case TQEX_HASH_JOIN_SCALAR_INT32:
    case TQEX_HASH_JOIN_SCALAR_INT64:
        return values.to(at::kLong);
    case TQEX_HASH_JOIN_SCALAR_FLOAT32: {
        auto normalized = values.clone();
        normalized.masked_fill_(normalized.eq(0), 0);
        return normalized.view(at::kInt).to(at::kLong);
    }
    case TQEX_HASH_JOIN_SCALAR_FLOAT64: {
        auto normalized = values.clone();
        normalized.masked_fill_(normalized.eq(0), 0);
        return normalized.view(at::kLong);
    }
    default:
        throw std::invalid_argument("unsupported hash join scalar type");
    }
}

at::Tensor CombineHash(const at::Tensor &lhs, const at::Tensor &rhs) {
    constexpr int64_t HASH_MULTIPLIER = 1099511628211LL;
    return lhs * at::Scalar(HASH_MULTIPLIER) + rhs;
}

struct HashPartition {
    at::Tensor rows;
    at::Tensor hashes;
    at::Tensor run_starts;
    at::Tensor run_lengths;
};

constexpr int64_t HASH_JOIN_BUILD_BLOCK_ROWS = 1024;
constexpr int64_t HASH_JOIN_PROBE_BLOCK_ROWS = 1024;

HashPartition PartitionRowsByHash(const at::Tensor &rows, const at::Tensor &hashes) {
    HashPartition partition;
    partition.rows = rows;
    partition.hashes = hashes;
    if (rows.numel() == 0) {
        partition.run_starts = at::empty({0}, at::TensorOptions().dtype(at::kLong).device(rows.device()));
        partition.run_lengths = at::empty({0}, at::TensorOptions().dtype(at::kLong).device(rows.device()));
        return partition;
    }

    auto order = at::argsort(hashes, true, -1, false);
    partition.rows = at::index_select(rows, 0, order);
    partition.hashes = at::index_select(hashes, 0, order);

    auto change = at::ones({partition.hashes.numel()},
                           at::TensorOptions().dtype(at::kBool).device(partition.hashes.device()));
    if (partition.hashes.numel() > 1) {
        change.slice(0, 1).copy_(partition.hashes.slice(0, 1).ne(
            partition.hashes.slice(0, 0, partition.hashes.numel() - 1)));
    }
    partition.run_starts = change.nonzero().reshape({-1});
    auto run_ids = change.to(at::kLong).cumsum(0) - 1;
    auto run_count = partition.run_starts.numel();
    partition.run_lengths = at::zeros({run_count},
                                      at::TensorOptions().dtype(at::kLong).device(rows.device()));
    partition.run_lengths.index_add_(0, run_ids, at::ones_like(run_ids));
    return partition;
}

JoinInput LoadPlanKeys(const tqex_hash_join_key_spec *specs, int64_t key_count, int64_t row_count,
                       const at::Device &device) {
    if (key_count <= 0) {
        throw std::invalid_argument("join key count must be positive");
    }
    if (!specs) {
        throw std::invalid_argument("join keys must not be null when key_count is non-zero");
    }

    JoinInput loaded;
    loaded.keys.reserve(static_cast<size_t>(key_count));
    loaded.row_count = row_count;
    loaded.device = device;
    loaded.selection_mask = at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    loaded.valid_rows = at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device));
    auto valid_mask = loaded.selection_mask.clone();

    for (int64_t index = 0; index < key_count; index++) {
        loaded.keys.push_back(LoadKey(specs[index], row_count, device));
        valid_mask = at::logical_and(valid_mask, loaded.keys.back().validity);
        auto key_hash = NormalizeForHash(loaded.keys.back().values, loaded.keys.back().scalar_type);
        if (index == 0) {
            loaded.row_hashes = key_hash;
        } else {
            loaded.row_hashes = CombineHash(loaded.row_hashes, key_hash);
        }
    }

    loaded.valid_rows = valid_mask.nonzero().reshape({-1});

    return loaded;
}

JoinInput LoadResidentPlanKeys(const tqex_batch_state *batch, const int32_t *key_slots, int64_t key_count) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (key_count <= 0) {
        throw std::invalid_argument("join key count must be positive");
    }
    if (!key_slots) {
        throw std::invalid_argument("resident join key slots must not be null when key_count is non-zero");
    }

    JoinInput loaded;
    loaded.keys.reserve(static_cast<size_t>(key_count));
    loaded.row_count = batch->row_count;
    loaded.device = batch->device;
    loaded.selection_mask = batch->selection.clone();
    auto valid_mask = loaded.selection_mask.clone();

    for (int64_t index = 0; index < key_count; index++) {
        const auto slot = key_slots[index];
        if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
            throw std::out_of_range("resident join key slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(slot)];
        if (column.values.device() != batch->device || column.validity.device() != batch->device) {
            throw std::invalid_argument("resident batch column device differs from batch device");
        }
        loaded.keys.push_back(LoadedKey {column.scalar_type, column.values, column.validity});
        valid_mask = at::logical_and(valid_mask, column.validity);
        auto key_hash = NormalizeForHash(column.values, column.scalar_type);
        if (index == 0) {
            loaded.row_hashes = key_hash;
        } else {
            loaded.row_hashes = CombineHash(loaded.row_hashes, key_hash);
        }
    }

    loaded.valid_rows = valid_mask.nonzero().reshape({-1});
    return loaded;
}

at::Tensor ExactMatchMask(const std::vector<LoadedKey> &build_keys, const std::vector<LoadedKey> &probe_keys,
                          const at::Tensor &build_rows, const at::Tensor &probe_rows) {
    if (build_rows.numel() == 0 || probe_rows.numel() == 0) {
        return at::empty({build_rows.numel(), probe_rows.numel()},
                         at::TensorOptions().dtype(at::kBool).device(build_rows.device()));
    }
    at::Tensor match_mask;
    for (size_t index = 0; index < build_keys.size(); index++) {
        auto build_values = at::index_select(build_keys[index].values, 0, build_rows);
        auto probe_values = at::index_select(probe_keys[index].values, 0, probe_rows);
        auto eq = build_values.unsqueeze(1).eq(probe_values.unsqueeze(0));
        if (index == 0) {
            match_mask = eq;
        } else {
            match_mask = at::logical_and(match_mask, eq);
        }
    }
    return match_mask;
}

void CopyTensorToBuffer(const at::Tensor &tensor, int64_t *destination) {
    if (!destination || tensor.numel() == 0) {
        return;
    }
    auto cpu_tensor = tensor.to(at::kCPU).contiguous();
    std::memcpy(destination, cpu_tensor.data_ptr<int64_t>(),
                static_cast<size_t>(tensor.numel()) * sizeof(int64_t));
}

void CopyMarkersToBuffer(const at::Tensor &tensor, uint8_t *destination) {
    if (!destination || tensor.numel() == 0) {
        return;
    }
    auto cpu_tensor = tensor.to(at::kCPU).contiguous();
    std::memcpy(destination, cpu_tensor.data_ptr<uint8_t>(),
                static_cast<size_t>(tensor.numel()) * sizeof(uint8_t));
}

at::Tensor EmptyLong(const at::Device &device) {
    return at::zeros({0}, at::TensorOptions().dtype(at::kLong).device(device));
}

at::Tensor EmptyByte(const at::Device &device) {
    return at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device));
}

const TqexBatchColumn &RequireResidentColumn(const tqex_batch_state *batch, int32_t slot) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
        throw std::out_of_range("resident payload slot is out of range");
    }
    return batch->columns[static_cast<size_t>(slot)];
}

std::pair<at::Tensor, at::Tensor> GatherStringRows(const at::Tensor &starts, const at::Tensor &lengths,
                                                   const at::Tensor &bytes) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return {at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(starts.device())),
                EmptyByte(starts.device())};
    }
    const auto total = lengths.sum().item<int64_t>();
    auto offsets = at::cat({at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(starts.device())),
                            at::cumsum(lengths, 0)},
                           0);
    if (total == 0) {
        return {offsets, EmptyByte(starts.device())};
    }
    auto row_ids = at::repeat_interleave(
        at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(starts.device())), lengths);
    auto prefix = at::cumsum(lengths, 0) - lengths;
    auto within_row = at::arange(total, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    within_row = within_row - at::repeat_interleave(prefix, lengths);
    auto source_positions = starts.index_select(0, row_ids) + within_row;
    auto gathered_bytes = bytes.index_select(0, source_positions);
    return {offsets, gathered_bytes};
}

TqexBatchColumn ProjectNumericColumn(const TqexBatchColumn &column, const at::Tensor &rows) {
    TqexBatchColumn projected;
    projected.scalar_type = column.scalar_type;
    if (rows.numel() == 0) {
        projected.values = at::empty({0}, column.values.options());
        projected.validity = at::empty({0}, column.validity.defined() ? column.validity.options()
                                                                      : at::TensorOptions().dtype(at::kBool).device(rows.device()));
        return projected;
    }
    projected.values = column.values.index_select(0, rows);
    projected.validity = column.validity.defined() ? column.validity.index_select(0, rows)
                                                   : at::ones({rows.numel()}, at::TensorOptions().dtype(at::kBool).device(rows.device()));
    return projected;
}

TqexBatchColumn ProjectStringColumn(const TqexBatchColumn &column, const at::Tensor &rows) {
    TqexBatchColumn projected;
    projected.scalar_type = TQEX_BATCH_SCALAR_STRING;
    if (rows.numel() == 0) {
        projected.offsets = at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(rows.device()));
        projected.bytes = EmptyByte(rows.device());
        projected.validity = at::empty({0}, at::TensorOptions().dtype(at::kBool).device(rows.device()));
        if (column.dictionary_codes.defined()) {
            TqexPropagateDictionaryDomain(
                column, projected,
                at::empty({0}, column.dictionary_codes.options()));
        }
        return projected;
    }
    auto starts = column.offsets.index_select(0, rows);
    auto lengths = column.offsets.index_select(0, rows + 1) - starts;
    auto gathered = GatherStringRows(starts, lengths, column.bytes);
    projected.offsets = std::move(gathered.first);
    projected.bytes = std::move(gathered.second);
    projected.validity = column.validity.defined() ? column.validity.index_select(0, rows)
                                                   : at::ones({rows.numel()}, at::TensorOptions().dtype(at::kBool).device(rows.device()));
    if (column.dictionary_codes.defined()) {
        TqexPropagateDictionaryDomain(
            column, projected,
            column.dictionary_codes.index_select(0, rows));
    }
    return projected;
}

std::unique_ptr<tqex_batch_state> CreateResidentBatch(int64_t row_count, const at::Device &device) {
    auto device_index = device.is_cpu() ? -1 : device.index();
    auto batch = std::make_unique<tqex_batch_state>(row_count, device_index, device);
    batch->selection = at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    return batch;
}

void AppendProjectedNumericColumn(tqex_batch_state &result_batch, const TqexBatchColumn &source,
                                  const at::Tensor &rows) {
    result_batch.columns.push_back(ProjectNumericColumn(source, rows));
}

void AppendProjectedStringColumn(tqex_batch_state &result_batch, const TqexBatchColumn &source,
                                 const at::Tensor &rows) {
    result_batch.columns.push_back(ProjectStringColumn(source, rows));
}

std::unique_ptr<tqex_batch_state> BuildProjectedJoinBatch(const tqex_batch_state *build_batch,
                                                          const int32_t *build_payload_slots,
                                                          int64_t build_payload_count,
                                                          const tqex_batch_state *probe_batch,
                                                          const int32_t *probe_payload_slots,
                                                          int64_t probe_payload_count,
                                                          const at::Tensor &build_rows,
                                                          const at::Tensor &probe_rows) {
    auto result_batch = CreateResidentBatch(build_rows.numel(), build_batch->device);
    for (int64_t index = 0; index < build_payload_count; ++index) {
        const auto &column = RequireResidentColumn(build_batch, build_payload_slots[index]);
        if (column.scalar_type == TQEX_BATCH_SCALAR_STRING) {
            AppendProjectedStringColumn(*result_batch, column, build_rows);
        } else {
            AppendProjectedNumericColumn(*result_batch, column, build_rows);
        }
    }
    for (int64_t index = 0; index < probe_payload_count; ++index) {
        const auto &column = RequireResidentColumn(probe_batch, probe_payload_slots[index]);
        if (column.scalar_type == TQEX_BATCH_SCALAR_STRING) {
            AppendProjectedStringColumn(*result_batch, column, probe_rows);
        } else {
            AppendProjectedNumericColumn(*result_batch, column, probe_rows);
        }
    }
    return result_batch;
}

int32_t ExecuteJoinCore(const JoinInput &build_input, const JoinInput &probe_input, int32_t join_kind,
                        int64_t *build_row_indices, int64_t build_row_indices_capacity,
                        int64_t *probe_row_indices, int64_t probe_row_indices_capacity,
                        uint8_t *match_markers, int64_t match_markers_capacity, tqex_hash_join_result *result) {
    if (build_input.device != probe_input.device) {
        throw std::invalid_argument("build and probe resident batch devices must match");
    }

    auto build_valid_rows = build_input.valid_rows;
    auto probe_valid_rows = probe_input.valid_rows;
    auto build_hash = build_input.row_hashes.index_select(0, build_valid_rows);
    auto probe_hash = probe_input.row_hashes.index_select(0, probe_valid_rows);

    auto build_partition = PartitionRowsByHash(build_valid_rows, build_hash);
    auto probe_partition = PartitionRowsByHash(probe_valid_rows, probe_hash);

    auto build_pair_counts = at::zeros({build_input.row_count},
                                       at::TensorOptions().dtype(at::kLong).device(build_input.device));

    auto build_run_starts_cpu = build_partition.run_starts.to(at::kCPU).contiguous();
    auto build_run_lengths_cpu = build_partition.run_lengths.to(at::kCPU).contiguous();
    auto build_run_hashes_cpu = build_partition.hashes.index_select(0, build_partition.run_starts).to(at::kCPU).contiguous();
    auto probe_run_starts_cpu = probe_partition.run_starts.to(at::kCPU).contiguous();
    auto probe_run_lengths_cpu = probe_partition.run_lengths.to(at::kCPU).contiguous();
    auto probe_run_hashes_cpu = probe_partition.hashes.index_select(0, probe_partition.run_starts).to(at::kCPU).contiguous();

    auto for_each_group_pair = [&](const auto &callback) {
        const auto build_group_count = build_run_starts_cpu.numel();
        const auto probe_group_count = probe_run_starts_cpu.numel();
        const auto *build_start_ptr = build_run_starts_cpu.data_ptr<int64_t>();
        const auto *build_count_ptr = build_run_lengths_cpu.data_ptr<int64_t>();
        const auto *build_hash_ptr = build_run_hashes_cpu.data_ptr<int64_t>();
        const auto *probe_start_ptr = probe_run_starts_cpu.data_ptr<int64_t>();
        const auto *probe_count_ptr = probe_run_lengths_cpu.data_ptr<int64_t>();
        const auto *probe_hash_ptr = probe_run_hashes_cpu.data_ptr<int64_t>();

        int64_t probe_group = 0;
        for (int64_t build_group = 0; build_group < build_group_count; ++build_group) {
            const auto build_hash_value = build_hash_ptr[build_group];
            while (probe_group < probe_group_count && probe_hash_ptr[probe_group] < build_hash_value) {
                ++probe_group;
            }
            if (probe_group >= probe_group_count || probe_hash_ptr[probe_group] != build_hash_value) {
                continue;
            }

            const auto build_start = build_start_ptr[build_group];
            const auto build_count = build_count_ptr[build_group];
            const auto probe_start = probe_start_ptr[probe_group];
            const auto probe_count = probe_count_ptr[probe_group];
            auto build_rows_group = build_partition.rows.narrow(0, build_start, build_count);
            auto probe_rows_group = probe_partition.rows.narrow(0, probe_start, probe_count);

            for (int64_t build_start_offset = 0; build_start_offset < build_count;
                 build_start_offset += HASH_JOIN_BUILD_BLOCK_ROWS) {
                const auto build_block_count = std::min(HASH_JOIN_BUILD_BLOCK_ROWS, build_count - build_start_offset);
                auto build_rows_block = build_rows_group.narrow(0, build_start_offset, build_block_count);
                for (int64_t probe_start_offset = 0; probe_start_offset < probe_count;
                     probe_start_offset += HASH_JOIN_PROBE_BLOCK_ROWS) {
                    const auto probe_block_count =
                        std::min(HASH_JOIN_PROBE_BLOCK_ROWS, probe_count - probe_start_offset);
                    auto probe_rows_block = probe_rows_group.narrow(0, probe_start_offset, probe_block_count);
                    auto exact_mask =
                        ExactMatchMask(build_input.keys, probe_input.keys, build_rows_block, probe_rows_block);
                    callback(build_rows_block, probe_rows_block, exact_mask);
                }
            }
        }
    };

    for_each_group_pair([&](const at::Tensor &build_rows_block, const at::Tensor &, const at::Tensor &match_mask) {
        auto match_counts = match_mask.to(at::kLong).sum(1);
        build_pair_counts.index_add_(0, build_rows_block, match_counts);
    });

    auto build_has_match = build_pair_counts.gt(0);
    result->matched_build_count = build_has_match.to(at::kLong).sum().item<int64_t>();
    result->unmatched_build_count =
        build_input.selection_mask.to(at::kLong).sum().item<int64_t>() - result->matched_build_count;

    if (match_markers) {
        if (match_markers_capacity < build_input.row_count) {
            throw std::invalid_argument("match_markers_capacity is too small");
        }
        auto cpu_markers = build_has_match.to(at::kByte).contiguous();
        CopyMarkersToBuffer(cpu_markers, match_markers);
        result->marker_count = build_input.row_count;
    }

    int64_t output_count = 0;
    at::Tensor emit_counts;
    switch (join_kind) {
    case TQEX_HASH_JOIN_KIND_INNER:
        emit_counts = build_pair_counts;
        output_count = build_pair_counts.sum().item<int64_t>();
        break;
    case TQEX_HASH_JOIN_KIND_LEFT:
        emit_counts = at::where(
            build_input.selection_mask,
            at::where(build_has_match, build_pair_counts, at::ones_like(build_pair_counts)),
            at::zeros_like(build_pair_counts));
        output_count = emit_counts.sum().item<int64_t>();
        break;
    case TQEX_HASH_JOIN_KIND_SEMI: {
        auto semi_mask = build_input.selection_mask.logical_and(build_has_match);
        output_count = semi_mask.sum().item<int64_t>();
        if (output_count > build_row_indices_capacity) {
            throw std::invalid_argument("build_row_indices_capacity is too small");
        }
        if (output_count > 0 && !build_row_indices) {
            throw std::invalid_argument("build_row_indices must not be null when output is non-empty");
        }
        if (output_count > 0) {
            auto selected = semi_mask.nonzero().reshape({-1});
            CopyTensorToBuffer(selected, build_row_indices);
        }
        result->output_count = output_count;
        return 0;
    }
    case TQEX_HASH_JOIN_KIND_ANTI: {
        auto anti_mask = build_input.selection_mask.logical_and(build_has_match.logical_not());
        output_count = anti_mask.sum().item<int64_t>();
        if (output_count > build_row_indices_capacity) {
            throw std::invalid_argument("build_row_indices_capacity is too small");
        }
        if (output_count > 0 && !build_row_indices) {
            throw std::invalid_argument("build_row_indices must not be null when output is non-empty");
        }
        if (output_count > 0) {
            auto selected = anti_mask.nonzero().reshape({-1});
            CopyTensorToBuffer(selected, build_row_indices);
        }
        result->output_count = output_count;
        return 0;
    }
    default:
        throw std::invalid_argument("unsupported hash join kind");
    }

    if (output_count > build_row_indices_capacity) {
        throw std::invalid_argument("build_row_indices_capacity is too small");
    }
    if (output_count > probe_row_indices_capacity) {
        throw std::invalid_argument("probe_row_indices_capacity is too small");
    }
    if (output_count > 0 && (!build_row_indices || !probe_row_indices)) {
        throw std::invalid_argument("output row index buffers must not be null when output is non-empty");
    }

    if (output_count == 0) {
        result->output_count = 0;
        return 0;
    }

    auto row_offsets = at::cumsum(emit_counts, 0) - emit_counts;
    auto build_output = at::empty({output_count}, at::TensorOptions().dtype(at::kLong).device(build_input.device));
    auto probe_output = at::empty({output_count}, at::TensorOptions().dtype(at::kLong).device(build_input.device));
    if (join_kind == TQEX_HASH_JOIN_KIND_LEFT) {
        probe_output.fill_(-1);
    }

    auto build_cursor = at::zeros({build_input.row_count},
                                  at::TensorOptions().dtype(at::kLong).device(build_input.device));

    for_each_group_pair([&](const at::Tensor &build_rows_block, const at::Tensor &probe_rows_block,
                            const at::Tensor &match_mask) {
        auto match_coords = match_mask.nonzero();
        if (match_coords.numel() == 0) {
            return;
        }
        auto matched_build_local = match_coords.select(1, 0);
        auto matched_probe_local = match_coords.select(1, 1);
        auto row_rank = match_mask.to(at::kLong).cumsum(1) - 1;
        auto matched_build_rows = build_rows_block.index_select(0, matched_build_local);
        auto matched_probe_rows = probe_rows_block.index_select(0, matched_probe_local);
        auto matched_ranks = row_rank.index_select(0, matched_build_local)
                                  .gather(1, matched_probe_local.unsqueeze(1))
                                  .reshape({-1});
        auto current_cursor = build_cursor.index_select(0, matched_build_rows);
        auto matched_positions = row_offsets.index_select(0, matched_build_rows) + current_cursor + matched_ranks;
        build_output.index_copy_(0, matched_positions, matched_build_rows);
        probe_output.index_copy_(0, matched_positions, matched_probe_rows);
        auto match_counts = match_mask.to(at::kLong).sum(1);
        build_cursor.index_add_(0, build_rows_block, match_counts);
    });

    if (join_kind == TQEX_HASH_JOIN_KIND_LEFT) {
        auto unmatched_rows = build_input.selection_mask.logical_and(build_has_match.logical_not()).nonzero().reshape({-1});
        if (unmatched_rows.numel() > 0) {
            auto unmatched_positions = row_offsets.index_select(0, unmatched_rows);
            build_output.index_copy_(0, unmatched_positions, unmatched_rows);
        }
    }

    CopyTensorToBuffer(build_output, build_row_indices);
    CopyTensorToBuffer(probe_output, probe_row_indices);
    result->output_count = output_count;
    return 0;
}

MatchProjection ExecuteInnerJoinProjectionCore(const JoinInput &build_input, const JoinInput &probe_input,
                                               tqex_hash_join_result *result) {
    if (build_input.device != probe_input.device) {
        throw std::invalid_argument("build and probe resident batch devices must match");
    }

    auto build_valid_rows = build_input.valid_rows;
    auto probe_valid_rows = probe_input.valid_rows;
    auto build_hash = build_input.row_hashes.index_select(0, build_valid_rows);
    auto probe_hash = probe_input.row_hashes.index_select(0, probe_valid_rows);

    auto build_partition = PartitionRowsByHash(build_valid_rows, build_hash);
    auto probe_partition = PartitionRowsByHash(probe_valid_rows, probe_hash);

    auto build_pair_counts = at::zeros({build_input.row_count},
                                       at::TensorOptions().dtype(at::kLong).device(build_input.device));

    auto build_run_starts_cpu = build_partition.run_starts.to(at::kCPU).contiguous();
    auto build_run_lengths_cpu = build_partition.run_lengths.to(at::kCPU).contiguous();
    auto build_run_hashes_cpu = build_partition.hashes.index_select(0, build_partition.run_starts).to(at::kCPU).contiguous();
    auto probe_run_starts_cpu = probe_partition.run_starts.to(at::kCPU).contiguous();
    auto probe_run_lengths_cpu = probe_partition.run_lengths.to(at::kCPU).contiguous();
    auto probe_run_hashes_cpu = probe_partition.hashes.index_select(0, probe_partition.run_starts).to(at::kCPU).contiguous();

    auto for_each_group_pair = [&](const auto &callback) {
        const auto build_group_count = build_run_starts_cpu.numel();
        const auto probe_group_count = probe_run_starts_cpu.numel();
        const auto *build_start_ptr = build_run_starts_cpu.data_ptr<int64_t>();
        const auto *build_count_ptr = build_run_lengths_cpu.data_ptr<int64_t>();
        const auto *build_hash_ptr = build_run_hashes_cpu.data_ptr<int64_t>();
        const auto *probe_start_ptr = probe_run_starts_cpu.data_ptr<int64_t>();
        const auto *probe_count_ptr = probe_run_lengths_cpu.data_ptr<int64_t>();
        const auto *probe_hash_ptr = probe_run_hashes_cpu.data_ptr<int64_t>();

        int64_t probe_group = 0;
        for (int64_t build_group = 0; build_group < build_group_count; ++build_group) {
            const auto build_hash_value = build_hash_ptr[build_group];
            while (probe_group < probe_group_count && probe_hash_ptr[probe_group] < build_hash_value) {
                ++probe_group;
            }
            if (probe_group >= probe_group_count || probe_hash_ptr[probe_group] != build_hash_value) {
                continue;
            }

            const auto build_start = build_start_ptr[build_group];
            const auto build_count = build_count_ptr[build_group];
            const auto probe_start = probe_start_ptr[probe_group];
            const auto probe_count = probe_count_ptr[probe_group];
            auto build_rows_group = build_partition.rows.narrow(0, build_start, build_count);
            auto probe_rows_group = probe_partition.rows.narrow(0, probe_start, probe_count);

            for (int64_t build_start_offset = 0; build_start_offset < build_count;
                 build_start_offset += HASH_JOIN_BUILD_BLOCK_ROWS) {
                const auto build_block_count = std::min(HASH_JOIN_BUILD_BLOCK_ROWS, build_count - build_start_offset);
                auto build_rows_block = build_rows_group.narrow(0, build_start_offset, build_block_count);
                for (int64_t probe_start_offset = 0; probe_start_offset < probe_count;
                     probe_start_offset += HASH_JOIN_PROBE_BLOCK_ROWS) {
                    const auto probe_block_count =
                        std::min(HASH_JOIN_PROBE_BLOCK_ROWS, probe_count - probe_start_offset);
                    auto probe_rows_block = probe_rows_group.narrow(0, probe_start_offset, probe_block_count);
                    auto exact_mask =
                        ExactMatchMask(build_input.keys, probe_input.keys, build_rows_block, probe_rows_block);
                    callback(build_rows_block, probe_rows_block, exact_mask);
                }
            }
        }
    };

    for_each_group_pair([&](const at::Tensor &build_rows_block, const at::Tensor &, const at::Tensor &match_mask) {
        auto match_counts = match_mask.to(at::kLong).sum(1);
        build_pair_counts.index_add_(0, build_rows_block, match_counts);
    });

    auto build_has_match = build_pair_counts.gt(0);
    result->matched_build_count = build_has_match.to(at::kLong).sum().item<int64_t>();
    result->unmatched_build_count =
        build_input.selection_mask.to(at::kLong).sum().item<int64_t>() - result->matched_build_count;

    auto emit_counts = build_pair_counts;
    auto output_count = emit_counts.sum().item<int64_t>();
    result->output_count = output_count;

    if (output_count == 0) {
        return MatchProjection {EmptyLong(build_input.device), EmptyLong(build_input.device), build_has_match, 0};
    }

    auto row_offsets = at::cumsum(emit_counts, 0) - emit_counts;
    auto build_output = at::empty({output_count}, at::TensorOptions().dtype(at::kLong).device(build_input.device));
    auto probe_output = at::empty({output_count}, at::TensorOptions().dtype(at::kLong).device(build_input.device));
    auto build_cursor = at::zeros({build_input.row_count},
                                  at::TensorOptions().dtype(at::kLong).device(build_input.device));

    for_each_group_pair([&](const at::Tensor &build_rows_block, const at::Tensor &probe_rows_block,
                            const at::Tensor &match_mask) {
        auto match_coords = match_mask.nonzero();
        if (match_coords.numel() == 0) {
            return;
        }
        auto matched_build_local = match_coords.select(1, 0);
        auto matched_probe_local = match_coords.select(1, 1);
        auto row_rank = match_mask.to(at::kLong).cumsum(1) - 1;
        auto matched_build_rows = build_rows_block.index_select(0, matched_build_local);
        auto matched_probe_rows = probe_rows_block.index_select(0, matched_probe_local);
        auto matched_ranks = row_rank.index_select(0, matched_build_local)
                                  .gather(1, matched_probe_local.unsqueeze(1))
                                  .reshape({-1});
        auto current_cursor = build_cursor.index_select(0, matched_build_rows);
        auto matched_positions = row_offsets.index_select(0, matched_build_rows) + current_cursor + matched_ranks;
        build_output.index_copy_(0, matched_positions, matched_build_rows);
        probe_output.index_copy_(0, matched_positions, matched_probe_rows);
        auto match_counts = match_mask.to(at::kLong).sum(1);
        build_cursor.index_add_(0, build_rows_block, match_counts);
    });

    return MatchProjection {std::move(build_output), std::move(probe_output), build_has_match, output_count};
}

} // namespace

extern "C" uint32_t tqex_hash_join_c_api_version(void) {
    return TQEX_HASH_JOIN_C_API_VERSION;
}

extern "C" int32_t tqex_hash_join_backend_available(int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native hash join backend error");
        return 0;
    }
}

extern "C" int32_t tqex_hash_join_execute(
    const tqex_hash_join_key_spec *build_keys, int64_t build_key_count, int64_t build_row_count,
    const tqex_hash_join_key_spec *probe_keys, int64_t probe_key_count, int64_t probe_row_count,
    int32_t join_kind, int32_t device_index, int64_t *build_row_indices,
    int64_t build_row_indices_capacity, int64_t *probe_row_indices, int64_t probe_row_indices_capacity,
    uint8_t *match_markers, int64_t match_markers_capacity, tqex_hash_join_result *result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        ResetResult(result);
    }
    try {
        if (!result) {
            throw std::invalid_argument("result must not be null");
        }
        result->join_kind = ToJoinKind(join_kind);
        if (build_key_count <= 0 || probe_key_count <= 0) {
            throw std::invalid_argument("join key count must be positive");
        }
        if (build_key_count != probe_key_count) {
            throw std::invalid_argument("build and probe key counts must match");
        }
        if (build_row_count < 0 || probe_row_count < 0) {
            throw std::invalid_argument("row counts must be non-negative");
        }
        if (!build_keys || !probe_keys) {
            throw std::invalid_argument("join keys must not be null");
        }
        if (build_row_indices_capacity < 0 || probe_row_indices_capacity < 0 || match_markers_capacity < 0) {
            throw std::invalid_argument("output capacities must be non-negative");
        }
        const auto device = ResolveDevice(device_index);
        auto build_loaded = LoadPlanKeys(build_keys, build_key_count, build_row_count, device);
        auto probe_loaded = LoadPlanKeys(probe_keys, probe_key_count, probe_row_count, device);
        for (int64_t index = 0; index < build_key_count; index++) {
            if (build_loaded.keys[static_cast<size_t>(index)].scalar_type !=
                probe_loaded.keys[static_cast<size_t>(index)].scalar_type) {
                throw std::invalid_argument("build and probe scalar types must match for each key");
            }
        }
        return ExecuteJoinCore(build_loaded, probe_loaded, result->join_kind, build_row_indices,
                               build_row_indices_capacity, probe_row_indices, probe_row_indices_capacity,
                               match_markers, match_markers_capacity, result);
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY, ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native hash join error");
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY, "unknown native hash join error");
        }
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_execute_batch(
    const tqex_batch_state *build_batch, const int32_t *build_key_slots, int64_t build_key_count,
    const tqex_batch_state *probe_batch, const int32_t *probe_key_slots, int64_t probe_key_count,
    int32_t join_kind, int64_t *build_row_indices, int64_t build_row_indices_capacity,
    int64_t *probe_row_indices, int64_t probe_row_indices_capacity, uint8_t *match_markers,
    int64_t match_markers_capacity, tqex_hash_join_result *result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        ResetResult(result);
    }
    try {
        if (!result) {
            throw std::invalid_argument("result must not be null");
        }
        result->join_kind = ToJoinKind(join_kind);
        if (build_key_count <= 0 || probe_key_count <= 0) {
            throw std::invalid_argument("join key count must be positive");
        }
        if (build_key_count != probe_key_count) {
            throw std::invalid_argument("build and probe key counts must match");
        }
        if (!build_batch || !probe_batch) {
            throw std::invalid_argument("resident build and probe batches must not be null");
        }
        if (build_batch->device != probe_batch->device) {
            throw std::invalid_argument("build and probe resident batch devices must match");
        }
        if (build_row_indices_capacity < 0 || probe_row_indices_capacity < 0 || match_markers_capacity < 0) {
            throw std::invalid_argument("output capacities must be non-negative");
        }

        auto build_loaded = LoadResidentPlanKeys(build_batch, build_key_slots, build_key_count);
        auto probe_loaded = LoadResidentPlanKeys(probe_batch, probe_key_slots, probe_key_count);
        for (int64_t index = 0; index < build_key_count; index++) {
            if (build_loaded.keys[static_cast<size_t>(index)].scalar_type !=
                probe_loaded.keys[static_cast<size_t>(index)].scalar_type) {
                throw std::invalid_argument("build and probe scalar types must match for each key");
            }
        }
        return ExecuteJoinCore(build_loaded, probe_loaded, result->join_kind, build_row_indices,
                               build_row_indices_capacity, probe_row_indices, probe_row_indices_capacity,
                               match_markers, match_markers_capacity, result);
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY, ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident hash join error");
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY, "unknown resident hash join error");
        }
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_execute_batch_project(
    const tqex_batch_state *build_batch, const int32_t *build_key_slots, int64_t build_key_count,
    const int32_t *build_payload_slots, int64_t build_payload_count,
    const tqex_batch_state *probe_batch, const int32_t *probe_key_slots, int64_t probe_key_count,
    const int32_t *probe_payload_slots, int64_t probe_payload_count, tqex_batch_state **result_batch,
    tqex_hash_join_result *result, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        ResetResult(result);
    }
    if (result_batch) {
        *result_batch = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument("result must not be null");
        }
        if (!result_batch) {
            throw std::invalid_argument("result batch output must not be null");
        }
        if (build_key_count <= 0 || probe_key_count <= 0) {
            throw std::invalid_argument("join key count must be positive");
        }
        if (build_key_count != probe_key_count) {
            throw std::invalid_argument("build and probe key counts must match");
        }
        if (!build_batch || !probe_batch) {
            throw std::invalid_argument("resident build and probe batches must not be null");
        }
        if (!build_key_slots || !probe_key_slots) {
            throw std::invalid_argument("resident join key slots must not be null");
        }
        if ((build_payload_count > 0 && !build_payload_slots) || (probe_payload_count > 0 && !probe_payload_slots)) {
            throw std::invalid_argument("resident payload slots must not be null when payload count is positive");
        }
        if (build_batch->device != probe_batch->device) {
            throw std::invalid_argument("build and probe resident batch devices must match");
        }

        auto build_loaded = LoadResidentPlanKeys(build_batch, build_key_slots, build_key_count);
        auto probe_loaded = LoadResidentPlanKeys(probe_batch, probe_key_slots, probe_key_count);
        for (int64_t index = 0; index < build_key_count; index++) {
            if (build_loaded.keys[static_cast<size_t>(index)].scalar_type !=
                probe_loaded.keys[static_cast<size_t>(index)].scalar_type) {
                throw std::invalid_argument("build and probe scalar types must match for each key");
            }
        }

        result->join_kind = TQEX_HASH_JOIN_KIND_INNER;
        auto matches = ExecuteInnerJoinProjectionCore(build_loaded, probe_loaded, result);
        auto projected_batch = BuildProjectedJoinBatch(build_batch, build_payload_slots, build_payload_count,
                                                       probe_batch, probe_payload_slots, probe_payload_count,
                                                       matches.build_rows, matches.probe_rows);
        *result_batch = projected_batch.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY, ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident hash join error");
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY, "unknown resident hash join error");
        }
        return 1;
    }
}

// TQEX_PERSISTENT_HASH_JOIN_BEGIN

struct TqexPersistentColumnArena {
    int32_t scalar_type = 0;
    int64_t row_count = 0;
    int64_t row_capacity = 0;
    int64_t byte_count = 0;
    int64_t byte_capacity = 0;
    at::Tensor values;
    at::Tensor validity;
    at::Tensor offsets;
    at::Tensor bytes;
};

struct TqexPersistentIndexRun {
    at::Tensor hashes;
    at::Tensor build_rows;
    at::Tensor existence_hashes;
    at::Tensor existence_rows;
    at::Tensor existence_group_starts;
    at::Tensor existence_group_lengths;
    int64_t row_count = 0;
    int64_t existence_count = 0;
};

struct tqex_hash_join_state {
    at::Device device = at::Device(at::kCPU);
    int32_t device_index = -1;
    int32_t join_kind = TQEX_HASH_JOIN_KIND_INNER;
    int32_t probe_is_left = 1;
    std::vector<int32_t> key_scalar_types;
    std::vector<TqexPersistentColumnArena> build_keys;
    std::vector<TqexPersistentColumnArena> build_payloads;
    std::vector<TqexPersistentIndexRun> index_levels;
    at::Tensor build_unique_dense_rows;
    at::Tensor build_unique_sorted_keys;
    at::Tensor build_unique_sorted_rows;
    at::Tensor accumulated_build_matches;
    at::Tensor matched_build_rows_cache;
    int64_t build_unique_dense_min_key = 0;
    int64_t build_unique_dense_max_key = 0;
    int64_t max_dense_key_range = 0;
    int64_t build_row_count = 0;
    int64_t build_capacity = 0;
    int64_t max_build_rows = 0;
    int64_t max_resident_payload_bytes =
        std::numeric_limits<int64_t>::max();
    mutable std::atomic<int64_t> peak_resident_payload_bytes {0};
    bool bounded_payload = false;
    bool build_unique = false;
    bool build_output_existence = false;
    bool payload_schema_initialized = false;
    bool build_finalized = false;
    bool build_matches_finalized = false;
    bool mutation_in_progress = false;
    bool poisoned = false;
    int32_t build_unique_index_kind =
        TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_NONE;
};

namespace {

constexpr int32_t kPersistentHashJoinMaxCpuThreads = 8;
constexpr int64_t kPersistentHashJoinMinimumCapacity = 16;
constexpr int64_t kPersistentExistenceProbeTiles[] = {65536, 16384, 4096};
constexpr int64_t kPersistentExistenceSmallHashRange = 64;
constexpr int64_t kPersistentExistenceCollisionBuildBlockRows = 256;

int64_t CheckedPayloadAdd(int64_t left, int64_t right) {
    if (left < 0 || right < 0 ||
        left > std::numeric_limits<int64_t>::max() - right) {
        throw std::overflow_error(
            "persistent hash join logical payload byte count overflow");
    }
    return left + right;
}

int64_t CheckedPayloadMultiply(int64_t count, int64_t width) {
    if (count < 0 || width < 0 ||
        (count != 0 && width > std::numeric_limits<int64_t>::max() / count)) {
        throw std::overflow_error(
            "persistent hash join logical payload byte count overflow");
    }
    return count * width;
}

int64_t TensorLogicalPayloadBytes(const at::Tensor &tensor) {
    if (!tensor.defined()) {
        return 0;
    }
    return CheckedPayloadMultiply(tensor.numel(), tensor.element_size());
}

int64_t PersistentStateLogicalPayloadBytes(
    const tqex_hash_join_state *state) {
    if (!state) {
        return -1;
    }
    int64_t bytes = 0;
    const auto add_arena = [&](const TqexPersistentColumnArena &arena) {
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(arena.values));
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(arena.validity));
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(arena.offsets));
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(arena.bytes));
    };
    for (const auto &arena : state->build_keys) {
        add_arena(arena);
    }
    for (const auto &arena : state->build_payloads) {
        add_arena(arena);
    }
    for (const auto &run : state->index_levels) {
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(run.hashes));
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(run.build_rows));
        bytes = CheckedPayloadAdd(
            bytes, TensorLogicalPayloadBytes(run.existence_hashes));
        bytes = CheckedPayloadAdd(
            bytes, TensorLogicalPayloadBytes(run.existence_rows));
        bytes = CheckedPayloadAdd(
            bytes,
            TensorLogicalPayloadBytes(run.existence_group_starts));
        bytes = CheckedPayloadAdd(
            bytes,
            TensorLogicalPayloadBytes(run.existence_group_lengths));
    }
    bytes = CheckedPayloadAdd(
        bytes, TensorLogicalPayloadBytes(state->build_unique_dense_rows));
    bytes = CheckedPayloadAdd(
        bytes, TensorLogicalPayloadBytes(state->build_unique_sorted_keys));
    bytes = CheckedPayloadAdd(
        bytes, TensorLogicalPayloadBytes(state->build_unique_sorted_rows));
    bytes = CheckedPayloadAdd(
        bytes, TensorLogicalPayloadBytes(state->accumulated_build_matches));
    bytes = CheckedPayloadAdd(
        bytes, TensorLogicalPayloadBytes(state->matched_build_rows_cache));
    return bytes;
}

void RecordPersistentPeakPayload(const tqex_hash_join_state *state,
                                 int64_t requested_bytes) {
    auto observed = state->peak_resident_payload_bytes.load(
        std::memory_order_relaxed);
    while (observed < requested_bytes &&
           !state->peak_resident_payload_bytes.compare_exchange_weak(
               observed, requested_bytes, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
}

void PreflightPersistentPayload(const tqex_hash_join_state *state,
                                int64_t requested_bytes,
                                const char *operation) {
    if (!state || requested_bytes < 0) {
        throw std::invalid_argument(
            "persistent hash join payload preflight is invalid");
    }
    if (requested_bytes > state->max_resident_payload_bytes) {
        throw std::length_error(
            std::string("persistent hash join ") + operation +
            " logical tensor payload requested=" +
            std::to_string(requested_bytes) + " budget=" +
            std::to_string(state->max_resident_payload_bytes));
    }
    RecordPersistentPeakPayload(state, requested_bytes);
}

void RecordPersistentCurrentPayload(const tqex_hash_join_state *state) {
    const auto current = PersistentStateLogicalPayloadBytes(state);
    PreflightPersistentPayload(state, current, "state");
}

struct PersistentProbeInput {
    std::vector<LoadedKey> keys;
    at::Tensor selection;
    at::Tensor valid_rows;
    at::Tensor row_hashes;
};

struct PersistentProbeBudget {
    int64_t max_output_rows = std::numeric_limits<int64_t>::max();
    int64_t max_output_payload_bytes = std::numeric_limits<int64_t>::max();
    int64_t max_live_payload_bytes = std::numeric_limits<int64_t>::max();
    int64_t candidate_rows = 0;
    int64_t base_live_payload_bytes = 0;
};

struct PersistentMatches {
    at::Tensor build_rows;
    at::Tensor probe_rows;
    at::Tensor probe_has_match;
    at::Tensor build_has_match;
};

int64_t ResidentBatchLogicalPayloadBytes(const tqex_batch_state *batch) {
    if (!batch) {
        return 0;
    }
    int64_t bytes = TensorLogicalPayloadBytes(batch->selection);
    for (const auto &column : batch->columns) {
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(column.values));
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(column.validity));
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(column.offsets));
        bytes = CheckedPayloadAdd(bytes,
                                  TensorLogicalPayloadBytes(column.bytes));
        bytes = CheckedPayloadAdd(
            bytes, TensorLogicalPayloadBytes(column.dictionary_codes));
    }
    return bytes;
}

void PreflightPersistentProbePayload(const tqex_hash_join_state *state,
                                     PersistentProbeBudget *budget,
                                     int64_t requested_bytes,
                                     const char *operation) {
    if (!budget) {
        return;
    }
    if (requested_bytes < 0 ||
        requested_bytes > budget->max_live_payload_bytes) {
        throw std::length_error(
            std::string("persistent hash join ") + operation +
            " logical tensor payload requested=" +
            std::to_string(requested_bytes) + " budget=" +
            std::to_string(budget->max_live_payload_bytes));
    }
    RecordPersistentPeakPayload(state, requested_bytes);
}

int32_t PersistentConfiguredCpuThreadCap() {
    const auto configured = std::getenv("TQEX_MAX_CPU_THREADS");
    if (!configured || !configured[0]) {
        return kPersistentHashJoinMaxCpuThreads;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 1) {
        return kPersistentHashJoinMaxCpuThreads;
    }
    return static_cast<int32_t>(
        std::min<long>(parsed, kPersistentHashJoinMaxCpuThreads));
}

bool PersistentFailAfterAppendForTesting() {
    const auto configured =
        std::getenv("TQEX_TEST_HASH_JOIN_FAIL_AFTER_APPEND");
    return configured && std::strcmp(configured, "1") == 0;
}

bool PersistentFailBeforeBuildMatchPublishForTesting() {
    const auto configured =
        std::getenv("TQEX_TEST_HASH_JOIN_FAIL_BEFORE_BUILD_MATCH_PUBLISH");
    return configured && std::strcmp(configured, "1") == 0;
}

int64_t PersistentExistenceMaxTileRowsForTesting() {
    const auto configured = std::getenv(
        "TQEX_TEST_HASH_JOIN_EXISTENCE_MAX_TILE_ROWS");
    if (!configured || !configured[0]) {
        return kPersistentExistenceProbeTiles[0];
    }
    char *end = nullptr;
    const auto parsed = std::strtoll(configured, &end, 10);
    if (!end || *end != '\0') {
        throw std::invalid_argument(
            "persistent existence test tile must be 4096, 16384, or 65536");
    }
    for (const auto candidate : kPersistentExistenceProbeTiles) {
        if (parsed == candidate) {
            return parsed;
        }
    }
    throw std::invalid_argument(
        "persistent existence test tile must be 4096, 16384, or 65536");
}

void EnsurePersistentCpuThreadCap() {
    const auto configured = PersistentConfiguredCpuThreadCap();
    const auto current = at::get_num_threads();
    const auto target = std::min(current, configured);
    if (current > target) {
        at::set_num_threads(target);
    }
    TqexInitializeInteropThreadCapOnce();
    if (at::get_num_interop_threads() > kPersistentHashJoinMaxCpuThreads) {
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX cap");
    }
}

bool IsPersistentKeyType(int32_t scalar_type) {
    return scalar_type == TQEX_HASH_JOIN_SCALAR_INT32 ||
           scalar_type == TQEX_HASH_JOIN_SCALAR_INT64;
}

bool IsPersistentPayloadType(int32_t scalar_type) {
    return scalar_type >= TQEX_BATCH_SCALAR_INT32 &&
           scalar_type <= TQEX_BATCH_SCALAR_STRING;
}

at::ScalarType PersistentAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_BATCH_SCALAR_INT32:
        return at::kInt;
    case TQEX_BATCH_SCALAR_INT64:
        return at::kLong;
    case TQEX_BATCH_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_BATCH_SCALAR_FLOAT64:
        return at::kDouble;
    case TQEX_BATCH_SCALAR_BOOL:
        return at::kBool;
    default:
        throw std::invalid_argument("persistent payload scalar type is unsupported");
    }
}

int64_t PersistentScalarWidth(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_BATCH_SCALAR_INT32:
    case TQEX_BATCH_SCALAR_FLOAT32:
        return 4;
    case TQEX_BATCH_SCALAR_INT64:
    case TQEX_BATCH_SCALAR_FLOAT64:
        return 8;
    case TQEX_BATCH_SCALAR_BOOL:
        return 1;
    default:
        throw std::invalid_argument(
            "persistent fixed-width payload scalar type is unsupported");
    }
}

int64_t PersistentArenaCapacityBytes(int32_t scalar_type,
                                     int64_t row_capacity,
                                     int64_t byte_capacity) {
    if (scalar_type == TQEX_BATCH_SCALAR_STRING) {
        auto bytes = CheckedPayloadMultiply(row_capacity, 9);
        bytes = CheckedPayloadAdd(bytes, 8);
        return CheckedPayloadAdd(bytes, byte_capacity);
    }
    return CheckedPayloadMultiply(
        row_capacity, CheckedPayloadAdd(PersistentScalarWidth(scalar_type), 1));
}

int64_t GeometricCapacity(int64_t current, int64_t required, int64_t maximum) {
    if (current < 0 || required < 0 || maximum <= 0 || required > maximum) {
        throw std::overflow_error(
            "persistent hash join arena exceeds its bounded capacity");
    }
    if (current >= required) {
        return current;
    }
    auto capacity = std::max<int64_t>(current, 1);
    capacity = std::max<int64_t>(
        capacity, std::min(kPersistentHashJoinMinimumCapacity, maximum));
    while (capacity < required) {
        if (capacity > maximum / 2) {
            capacity = maximum;
            break;
        }
        capacity *= 2;
    }
    if (capacity < required || capacity > maximum) {
        throw std::overflow_error(
            "persistent hash join arena capacity exceeds signed 64-bit range");
    }
    return capacity;
}

void PreflightPersistentBuildUpdate(
    const tqex_hash_join_state *state,
    const tqex_batch_state *build_batch,
    const std::vector<const TqexBatchColumn *> &payload_columns,
    int64_t append_count) {
    if (!state->bounded_payload) {
        return;
    }
    const auto valid_key_shape = !state->key_scalar_types.empty() &&
                                 state->key_scalar_types.size() <= 8;
    if (!valid_key_shape || payload_columns.size() > 8) {
        throw std::invalid_argument(
            "bounded persistent hash join requires 1..8 keys and 0..8 build payloads");
    }
    if (state->build_output_existence &&
        (payload_columns.size() != 1 ||
         payload_columns[0]->scalar_type != TQEX_BATCH_SCALAR_STRING)) {
        throw std::invalid_argument(
            "build-output persistent hash join requires one VARCHAR build payload");
    }
    if (!build_batch || append_count < 0 ||
        append_count > build_batch->row_count) {
        throw std::invalid_argument(
            "bounded persistent hash join append count is invalid");
    }
    const auto required_rows = CheckedPayloadAdd(
        state->build_row_count, append_count);
    const auto future_capacity = GeometricCapacity(
        state->build_capacity, required_rows, state->max_build_rows);
    auto requested = PersistentStateLogicalPayloadBytes(state);
    int64_t projected_row_bytes = 0;
    for (const auto scalar_type : state->key_scalar_types) {
        requested = CheckedPayloadAdd(
            requested,
            PersistentArenaCapacityBytes(scalar_type, future_capacity, 0));
        projected_row_bytes = CheckedPayloadAdd(
            projected_row_bytes,
            CheckedPayloadAdd(
                PersistentScalarWidth(scalar_type),
                state->build_unique ? 2 : 17));
    }
    for (size_t index = 0; index < payload_columns.size(); ++index) {
        const auto *column = payload_columns[index];
        if (!column || !IsPersistentPayloadType(column->scalar_type)) {
            throw std::invalid_argument(
                "bounded persistent hash join build payload type is unsupported");
        }
        int64_t future_byte_capacity = 0;
        if (column->scalar_type == TQEX_BATCH_SCALAR_STRING) {
            int64_t current_byte_count = 0;
            int64_t current_byte_capacity = 0;
            if (state->payload_schema_initialized) {
                current_byte_count = state->build_payloads[index].byte_count;
                current_byte_capacity =
                    state->build_payloads[index].byte_capacity;
            }
            const auto required_string_bytes = CheckedPayloadAdd(
                current_byte_count, column->bytes.numel());
            future_byte_capacity = GeometricCapacity(
                current_byte_capacity, required_string_bytes,
                std::numeric_limits<int64_t>::max());
            projected_row_bytes = CheckedPayloadAdd(projected_row_bytes, 33);
            requested = CheckedPayloadAdd(
                requested,
                CheckedPayloadMultiply(column->bytes.numel(), 40));
        } else {
            projected_row_bytes = CheckedPayloadAdd(
                projected_row_bytes,
                CheckedPayloadAdd(PersistentScalarWidth(column->scalar_type),
                                  1));
        }
        requested = CheckedPayloadAdd(
            requested,
            PersistentArenaCapacityBytes(
                column->scalar_type, future_capacity, future_byte_capacity));
    }

    // Conservative simultaneously-live upper bound: current state plus future
    // typed arenas (covering growth overlap), projected selected columns,
    // binary-carry index creation/merge/sort workspaces, and selection tensors.
    // The 160 bytes per future generic indexed row cover all retained run
    // tensors and their cat/order/exact-key temporaries. Build-unique states do
    // not construct generic runs during update; their exact sort/direct-map
    // workspace is preflighted at finalize. String gather expansion is charged
    // separately at 40 bytes per input byte. Host containers and allocator
    // metadata remain outside this logical ATen payload contract.
    requested = CheckedPayloadAdd(
        requested, CheckedPayloadMultiply(append_count, projected_row_bytes));
    if (!state->build_unique) {
        requested = CheckedPayloadAdd(
            requested, CheckedPayloadMultiply(required_rows, 160));
    }
    requested = CheckedPayloadAdd(
        requested,
        CheckedPayloadMultiply(build_batch->row_count, 16));
    requested = CheckedPayloadAdd(requested, 4096);
    if (state->build_output_existence) {
        // Reserve the exact persistent match bitmap and worst-case finalized
        // INT64 row-id cache in this build-update preflight as well. Finalize
        // repeats the check against the then-current exact state payload.
        requested = CheckedPayloadAdd(
            requested, CheckedPayloadMultiply(required_rows, 9));
    }
    PreflightPersistentPayload(state, requested, "build update");
}

TqexPersistentColumnArena CreatePersistentArena(
    int32_t scalar_type, int64_t row_capacity, const at::Device &device) {
    if (!IsPersistentPayloadType(scalar_type)) {
        throw std::invalid_argument("persistent column scalar type is unsupported");
    }
    TqexPersistentColumnArena arena;
    arena.scalar_type = scalar_type;
    arena.row_capacity = row_capacity;
    arena.validity = at::empty(
        {row_capacity}, at::TensorOptions().dtype(at::kBool).device(device));
    if (scalar_type == TQEX_BATCH_SCALAR_STRING) {
        arena.offsets = at::zeros(
            {row_capacity + 1},
            at::TensorOptions().dtype(at::kLong).device(device));
        arena.bytes = at::empty(
            {0}, at::TensorOptions().dtype(at::kByte).device(device));
    } else {
        arena.values = at::empty(
            {row_capacity},
            at::TensorOptions().dtype(PersistentAtenScalarType(scalar_type)).device(device));
    }
    return arena;
}

void GrowPersistentArenaRows(TqexPersistentColumnArena &arena,
                             int64_t new_capacity, const at::Device &device) {
    if (new_capacity < arena.row_count || new_capacity < arena.row_capacity) {
        throw std::invalid_argument("persistent hash join arena cannot shrink");
    }
    if (new_capacity == arena.row_capacity) {
        return;
    }
    auto grown_validity = at::empty(
        {new_capacity}, at::TensorOptions().dtype(at::kBool).device(device));
    if (arena.row_count > 0) {
        grown_validity.narrow(0, 0, arena.row_count)
            .copy_(arena.validity.narrow(0, 0, arena.row_count));
    }
    arena.validity = std::move(grown_validity);
    if (arena.scalar_type == TQEX_BATCH_SCALAR_STRING) {
        auto grown_offsets = at::empty(
            {new_capacity + 1},
            at::TensorOptions().dtype(at::kLong).device(device));
        grown_offsets.narrow(0, 0, arena.row_count + 1)
            .copy_(arena.offsets.narrow(0, 0, arena.row_count + 1));
        arena.offsets = std::move(grown_offsets);
    } else {
        auto grown_values = at::empty(
            {new_capacity},
            at::TensorOptions()
                .dtype(PersistentAtenScalarType(arena.scalar_type))
                .device(device));
        if (arena.row_count > 0) {
            grown_values.narrow(0, 0, arena.row_count)
                .copy_(arena.values.narrow(0, 0, arena.row_count));
        }
        arena.values = std::move(grown_values);
    }
    arena.row_capacity = new_capacity;
}

void EnsurePersistentByteCapacity(TqexPersistentColumnArena &arena,
                                  int64_t required_bytes,
                                  const at::Device &device) {
    if (arena.scalar_type != TQEX_BATCH_SCALAR_STRING) {
        throw std::invalid_argument("byte capacity is only valid for string arenas");
    }
    if (required_bytes <= arena.byte_capacity) {
        return;
    }
    const auto new_capacity = GeometricCapacity(
        arena.byte_capacity, required_bytes, std::numeric_limits<int64_t>::max());
    auto grown = at::empty(
        {new_capacity}, at::TensorOptions().dtype(at::kByte).device(device));
    if (arena.byte_count > 0) {
        grown.narrow(0, 0, arena.byte_count)
            .copy_(arena.bytes.narrow(0, 0, arena.byte_count));
    }
    arena.bytes = std::move(grown);
    arena.byte_capacity = new_capacity;
}

const TqexBatchColumn &RequirePersistentColumn(
    const tqex_batch_state *batch, int32_t slot, const char *purpose) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
        throw std::out_of_range(std::string(purpose) + " slot is out of range");
    }
    return batch->columns[static_cast<size_t>(slot)];
}

void ValidatePersistentColumn(const TqexBatchColumn &column,
                              int32_t expected_scalar_type,
                              int64_t row_count,
                              const at::Device &device,
                              const char *purpose) {
    if (column.scalar_type != expected_scalar_type) {
        throw std::invalid_argument(std::string(purpose) +
                                    " scalar type differs from persistent state");
    }
    if (!column.validity.defined() || column.validity.device() != device ||
        column.validity.numel() != row_count) {
        throw std::invalid_argument(std::string(purpose) +
                                    " validity, device, or row count is inconsistent");
    }
    if (expected_scalar_type == TQEX_BATCH_SCALAR_STRING) {
        if (!column.offsets.defined() || !column.bytes.defined() ||
            column.offsets.device() != device || column.bytes.device() != device ||
            column.offsets.numel() != row_count + 1) {
            throw std::invalid_argument(std::string(purpose) +
                                        " string storage is inconsistent");
        }
        return;
    }
    if (!column.values.defined() || column.values.device() != device ||
        column.values.numel() != row_count ||
        column.values.scalar_type() != PersistentAtenScalarType(expected_scalar_type)) {
        throw std::invalid_argument(std::string(purpose) +
                                    " values, device, or row count is inconsistent");
    }
}

at::Tensor PersistentSelectedRows(const tqex_batch_state *batch) {
    if (!batch || !batch->selection.defined() ||
        batch->selection.device() != batch->device ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument("resident batch selection is inconsistent");
    }
    return batch->selection.to(at::kBool).nonzero().reshape({-1});
}

std::pair<at::Tensor, at::Tensor> GatherPersistentStringRows(
    const at::Tensor &offsets, const at::Tensor &bytes,
    const at::Tensor &rows, const at::Tensor *include_rows = nullptr) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(rows.device());
    const auto byte_options =
        at::TensorOptions().dtype(at::kByte).device(rows.device());
    if (rows.numel() == 0) {
        return {at::zeros({1}, long_options), at::empty({0}, byte_options)};
    }
    auto starts = offsets.index_select(0, rows);
    auto lengths = offsets.index_select(0, rows + 1) - starts;
    if (include_rows) {
        if (include_rows->numel() != rows.numel() ||
            include_rows->device() != rows.device()) {
            throw std::invalid_argument(
                "persistent string projection mask is inconsistent");
        }
        lengths = at::where(include_rows->to(at::kBool), lengths,
                            at::zeros_like(lengths));
    }
    auto output_offsets = at::cat(
        {at::zeros({1}, long_options), at::cumsum(lengths, 0)}, 0);
    auto row_ids = at::repeat_interleave(
        at::arange(rows.numel(), long_options), lengths);
    const auto output_byte_count = row_ids.numel();
    if (output_byte_count == 0) {
        return {std::move(output_offsets), at::empty({0}, byte_options)};
    }
    auto prefix = at::cumsum(lengths, 0) - lengths;
    auto within = at::arange(output_byte_count, long_options) -
                  at::repeat_interleave(prefix, lengths);
    auto positions = starts.index_select(0, row_ids) + within;
    return {std::move(output_offsets), bytes.index_select(0, positions)};
}

TqexBatchColumn ProjectPersistentColumn(const TqexBatchColumn &column,
                                        const at::Tensor &rows) {
    TqexBatchColumn projected;
    projected.scalar_type = column.scalar_type;
    if (column.scalar_type == TQEX_BATCH_SCALAR_STRING) {
        auto gathered = GatherPersistentStringRows(column.offsets, column.bytes, rows);
        projected.offsets = std::move(gathered.first);
        projected.bytes = std::move(gathered.second);
        // Dictionary codes are batch-local and cannot be carried across build
        // morsels safely; persistent projections retain exact raw bytes only.
    } else {
        projected.values = column.values.index_select(0, rows);
    }
    projected.validity = column.validity.index_select(0, rows).to(at::kBool);
    return projected;
}

TqexBatchColumn ProjectPersistentArena(
    const TqexPersistentColumnArena &arena, const at::Tensor &rows,
    const at::Tensor &row_validity, const at::Device &device) {
    TqexBatchColumn projected;
    projected.scalar_type = arena.scalar_type;
    if (rows.numel() == 0) {
        projected.validity = at::empty(
            {0}, at::TensorOptions().dtype(at::kBool).device(device));
        if (arena.scalar_type == TQEX_BATCH_SCALAR_STRING) {
            projected.offsets = at::zeros(
                {1}, at::TensorOptions().dtype(at::kLong).device(device));
            projected.bytes = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(device));
        } else {
            projected.values = at::empty(
                {0}, at::TensorOptions()
                         .dtype(PersistentAtenScalarType(arena.scalar_type))
                         .device(device));
        }
        return projected;
    }
    if (arena.row_count == 0) {
        projected.validity = at::zeros(
            {rows.numel()}, at::TensorOptions().dtype(at::kBool).device(device));
        if (arena.scalar_type == TQEX_BATCH_SCALAR_STRING) {
            projected.offsets = at::zeros(
                {rows.numel() + 1},
                at::TensorOptions().dtype(at::kLong).device(device));
            projected.bytes = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(device));
        } else {
            projected.values = at::zeros(
                {rows.numel()}, at::TensorOptions()
                                  .dtype(PersistentAtenScalarType(arena.scalar_type))
                                  .device(device));
        }
        return projected;
    }
    auto safe_rows = rows.clamp_min(0);
    if (arena.scalar_type == TQEX_BATCH_SCALAR_STRING) {
        auto gathered = GatherPersistentStringRows(
            arena.offsets, arena.bytes, safe_rows, &row_validity);
        projected.offsets = std::move(gathered.first);
        projected.bytes = std::move(gathered.second);
    } else {
        projected.values = arena.values.index_select(0, safe_rows);
    }
    projected.validity = arena.validity.index_select(0, safe_rows).to(at::kBool) &
                         row_validity.to(at::kBool);
    return projected;
}

void AppendProjectedColumn(TqexPersistentColumnArena &arena,
                           const TqexBatchColumn &projected,
                           const at::Device &device) {
    const auto append_count = projected.validity.numel();
    if (arena.row_count > arena.row_capacity - append_count) {
        throw std::overflow_error("persistent column row arena is too small");
    }
    const auto old_count = arena.row_count;
    if (append_count > 0) {
        arena.validity.narrow(0, old_count, append_count)
            .copy_(projected.validity);
    }
    if (arena.scalar_type == TQEX_BATCH_SCALAR_STRING) {
        const auto append_bytes = projected.bytes.numel();
        if (append_bytes > std::numeric_limits<int64_t>::max() - arena.byte_count) {
            throw std::overflow_error(
                "persistent string payload exceeds signed 64-bit range");
        }
        const auto required_bytes = arena.byte_count + append_bytes;
        EnsurePersistentByteCapacity(arena, required_bytes, device);
        if (append_count > 0) {
            arena.offsets.narrow(0, old_count + 1, append_count)
                .copy_(projected.offsets.narrow(0, 1, append_count) +
                       arena.byte_count);
        }
        if (append_bytes > 0) {
            arena.bytes.narrow(0, arena.byte_count, append_bytes)
                .copy_(projected.bytes);
        }
        arena.byte_count = required_bytes;
    } else if (append_count > 0) {
        arena.values.narrow(0, old_count, append_count)
            .copy_(projected.values);
    }
    arena.row_count += append_count;
}

TqexPersistentIndexRun MakePersistentIndexRun(
    const tqex_hash_join_state *state, at::Tensor hashes,
    at::Tensor build_rows) {
    if (hashes.numel() != build_rows.numel()) {
        throw std::invalid_argument("persistent hash run columns differ in length");
    }
    TqexPersistentIndexRun run;
    run.row_count = hashes.numel();
    if (run.row_count == 0) {
        run.hashes = std::move(hashes);
        run.build_rows = std::move(build_rows);
        run.existence_hashes = run.hashes;
        run.existence_rows = run.build_rows;
        run.existence_group_starts = run.build_rows;
        run.existence_group_lengths = run.build_rows;
        return run;
    }
    // This is the resident ATen translation of old TQEX Index: keep a sorted
    // build lookup, binary-search it during probe, preserve the prefix order
    // of duplicates, and always exact-check keys after candidate lookup.
    auto order = at::arange(
        run.row_count,
        at::TensorOptions().dtype(at::kLong).device(hashes.device()));
    for (size_t reverse = state->build_keys.size(); reverse > 0; --reverse) {
        const auto &values = state->build_keys[reverse - 1].values;
        auto ordered_values =
            values.index_select(0, build_rows).index_select(0, order);
        order = order.index_select(
            0, at::argsort(ordered_values, true, -1, false));
    }
    order = order.index_select(
        0, at::argsort(hashes.index_select(0, order), true, -1, false));
    run.hashes = hashes.index_select(0, order);
    run.build_rows = build_rows.index_select(0, order);

    auto group_start = at::ones(
        {run.row_count},
        at::TensorOptions().dtype(at::kBool).device(hashes.device()));
    if (run.row_count > 1) {
        auto changed = run.hashes.slice(0, 1).ne(
            run.hashes.slice(0, 0, run.row_count - 1));
        for (const auto &arena : state->build_keys) {
            auto ordered_values =
                arena.values.index_select(0, run.build_rows);
            changed |= ordered_values.slice(0, 1).ne(
                ordered_values.slice(0, 0, run.row_count - 1));
        }
        group_start.slice(0, 1).copy_(changed);
    }
    run.existence_group_starts = group_start.nonzero().reshape({-1});
    run.existence_count = run.existence_group_starts.numel();
    auto group_ids = group_start.to(at::kLong).cumsum(0) - 1;
    run.existence_group_lengths = at::zeros(
        {run.existence_count},
        at::TensorOptions().dtype(at::kLong).device(hashes.device()));
    run.existence_group_lengths.index_add_(
        0, group_ids, at::ones_like(group_ids));
    run.existence_hashes =
        run.hashes.index_select(0, run.existence_group_starts);
    run.existence_rows =
        run.build_rows.index_select(0, run.existence_group_starts);
    return run;
}

TqexPersistentIndexRun MergePersistentIndexRuns(
    const tqex_hash_join_state *state,
    const TqexPersistentIndexRun &older,
    const TqexPersistentIndexRun &newer) {
    if (older.row_count == 0) {
        return newer;
    }
    if (newer.row_count == 0) {
        return older;
    }
    return MakePersistentIndexRun(
        state,
        at::cat({older.hashes, newer.hashes}, 0),
        at::cat({older.build_rows, newer.build_rows}, 0));
}

void InsertPersistentIndexRun(tqex_hash_join_state *state,
                              TqexPersistentIndexRun run) {
    if (run.row_count == 0) {
        return;
    }
    auto carry = std::move(run);
    for (size_t level = 0;; ++level) {
        if (level >= state->index_levels.size()) {
            state->index_levels.push_back(std::move(carry));
            return;
        }
        auto &slot = state->index_levels[level];
        if (slot.row_count == 0) {
            slot = std::move(carry);
            return;
        }
        carry = MergePersistentIndexRuns(state, slot, carry);
        slot = TqexPersistentIndexRun {};
    }
}

void GrowPersistentBuildArenas(tqex_hash_join_state *state,
                               int64_t required_count) {
    if (required_count <= state->build_capacity) {
        return;
    }
    const auto new_capacity = GeometricCapacity(
        state->build_capacity, required_count, state->max_build_rows);
    for (auto &arena : state->build_keys) {
        GrowPersistentArenaRows(arena, new_capacity, state->device);
    }
    for (auto &arena : state->build_payloads) {
        GrowPersistentArenaRows(arena, new_capacity, state->device);
    }
    state->build_capacity = new_capacity;
}

void PersistentBuildUpdate(
    tqex_hash_join_state *state, const tqex_batch_state *build_batch,
    const int32_t *build_key_slots, int64_t build_key_count,
    const int32_t *build_payload_slots, int64_t build_payload_count) {
    if (!state || !build_batch) {
        throw std::invalid_argument(
            "persistent hash join state and build batch must not be null");
    }
    EnsurePersistentCpuThreadCap();
    if (state->build_finalized) {
        throw std::invalid_argument(
            "persistent hash join build has already been finalized");
    }
    if (state->poisoned) {
        throw std::runtime_error(
            "persistent hash join state is poisoned by a failed build update");
    }
    if (build_batch->device != state->device) {
        throw std::invalid_argument(
            "persistent hash join build batch device differs from state");
    }
    if (build_key_count != static_cast<int64_t>(state->key_scalar_types.size()) ||
        !build_key_slots) {
        throw std::invalid_argument(
            "persistent build key count differs from state");
    }
    if (build_payload_count < 0 ||
        (build_payload_count > 0 && !build_payload_slots)) {
        throw std::invalid_argument(
            "persistent build payload slots are inconsistent");
    }

    std::vector<const TqexBatchColumn *> key_columns;
    key_columns.reserve(static_cast<size_t>(build_key_count));
    for (int64_t index = 0; index < build_key_count; ++index) {
        const auto &column = RequirePersistentColumn(
            build_batch, build_key_slots[index], "persistent build key");
        ValidatePersistentColumn(
            column, state->key_scalar_types[static_cast<size_t>(index)],
            build_batch->row_count, state->device, "persistent build key");
        key_columns.push_back(&column);
    }

    std::vector<const TqexBatchColumn *> payload_columns;
    payload_columns.reserve(static_cast<size_t>(build_payload_count));
    for (int64_t index = 0; index < build_payload_count; ++index) {
        const auto &column = RequirePersistentColumn(
            build_batch, build_payload_slots[index], "persistent build payload");
        if (!IsPersistentPayloadType(column.scalar_type)) {
            throw std::invalid_argument(
                "persistent build payload scalar type is unsupported");
        }
        ValidatePersistentColumn(column, column.scalar_type,
                                 build_batch->row_count, state->device,
                                 "persistent build payload");
        payload_columns.push_back(&column);
    }
    if (state->payload_schema_initialized) {
        if (build_payload_count !=
            static_cast<int64_t>(state->build_payloads.size())) {
            throw std::invalid_argument(
                "persistent build payload count differs from the first morsel");
        }
        for (int64_t index = 0; index < build_payload_count; ++index) {
            if (payload_columns[static_cast<size_t>(index)]->scalar_type !=
                state->build_payloads[static_cast<size_t>(index)].scalar_type) {
                throw std::invalid_argument(
                    "persistent build payload schema differs from the first morsel");
            }
        }
    }

    if (state->bounded_payload) {
        auto selection_preflight = PersistentStateLogicalPayloadBytes(state);
        selection_preflight = CheckedPayloadAdd(
            selection_preflight,
            CheckedPayloadMultiply(build_batch->row_count, 16));
        PreflightPersistentPayload(state, selection_preflight,
                                   "build selection");
    }

    auto selected_rows = PersistentSelectedRows(build_batch);
    const auto append_count = selected_rows.numel();
    if (append_count > state->max_build_rows - state->build_row_count) {
        throw std::overflow_error(
            "persistent hash join maximum build row count exceeded");
    }
    const auto required_count = state->build_row_count + append_count;
    PreflightPersistentBuildUpdate(state, build_batch, payload_columns,
                                   append_count);

    std::vector<TqexBatchColumn> projected_keys;
    projected_keys.reserve(key_columns.size());
    at::Tensor valid;
    if (!state->build_unique) {
        valid = at::ones(
            {append_count},
            at::TensorOptions().dtype(at::kBool).device(state->device));
    }
    at::Tensor hashes;
    for (size_t index = 0; index < key_columns.size(); ++index) {
        projected_keys.push_back(
            ProjectPersistentColumn(*key_columns[index], selected_rows));
        if (!state->build_unique) {
            valid &= projected_keys.back().validity;
            auto component_hash =
                NormalizeForHash(projected_keys.back().values,
                                 state->key_scalar_types[index]);
            hashes = index == 0 ? component_hash
                                : CombineHash(hashes, component_hash);
        }
    }

    std::vector<TqexBatchColumn> projected_payloads;
    projected_payloads.reserve(payload_columns.size());
    for (const auto *column : payload_columns) {
        projected_payloads.push_back(
            ProjectPersistentColumn(*column, selected_rows));
    }

    state->mutation_in_progress = true;
    if (!state->payload_schema_initialized) {
        state->build_payloads.reserve(static_cast<size_t>(build_payload_count));
        for (const auto *column : payload_columns) {
            state->build_payloads.push_back(CreatePersistentArena(
                column->scalar_type, state->build_capacity, state->device));
        }
        state->payload_schema_initialized = true;
    }
    GrowPersistentBuildArenas(state, required_count);

    const auto old_count = state->build_row_count;
    for (size_t index = 0; index < projected_keys.size(); ++index) {
        AppendProjectedColumn(state->build_keys[index],
                              projected_keys[index], state->device);
    }
    for (size_t index = 0; index < projected_payloads.size(); ++index) {
        AppendProjectedColumn(state->build_payloads[index],
                              projected_payloads[index], state->device);
    }
    state->build_row_count = required_count;

    if (PersistentFailAfterAppendForTesting()) {
        throw std::runtime_error(
            "injected persistent hash join failure after arena append");
    }

    if (!state->build_unique) {
        auto valid_positions = valid.nonzero().reshape({-1});
        auto run = MakePersistentIndexRun(
            state, hashes.index_select(0, valid_positions),
            valid_positions + old_count);
        InsertPersistentIndexRun(state, std::move(run));
    }
    RecordPersistentCurrentPayload(state);
    state->mutation_in_progress = false;
}

struct PreparedPersistentBuildUniqueIndex {
    int32_t kind = TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_NONE;
    int64_t dense_min_key = 0;
    int64_t dense_max_key = 0;
    at::Tensor dense_rows;
    at::Tensor sorted_keys;
    at::Tensor sorted_rows;
};

PreparedPersistentBuildUniqueIndex PreparePersistentBuildUniqueIndex(
    const tqex_hash_join_state *state) {
    if (!state || !state->build_unique || state->build_keys.size() != 1) {
        throw std::invalid_argument(
            "build-unique finalize requires one build key");
    }
    const auto &key = state->build_keys[0];
    auto workspace_payload = PersistentStateLogicalPayloadBytes(state);
    workspace_payload = CheckedPayloadAdd(
        workspace_payload,
        CheckedPayloadMultiply(state->build_row_count, 64));
    workspace_payload = CheckedPayloadAdd(workspace_payload, 4096);
    PreflightPersistentPayload(
        state, workspace_payload, "build-unique index finalize");

    auto valid_rows = key.validity.narrow(0, 0, state->build_row_count)
                          .to(at::kBool)
                          .nonzero()
                          .reshape({-1});
    auto valid_values = key.values.narrow(0, 0, state->build_row_count)
                            .index_select(0, valid_rows);

    PreparedPersistentBuildUniqueIndex prepared;
    if (valid_values.numel() == 0) {
        prepared.kind = TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_SORTED;
        prepared.sorted_keys = std::move(valid_values);
        prepared.sorted_rows = std::move(valid_rows);
        return prepared;
    }

    const auto minimum = valid_values.min().item<int64_t>();
    const auto maximum = valid_values.max().item<int64_t>();
    const auto wide_range = static_cast<__int128>(maximum) -
                            static_cast<__int128>(minimum) + 1;
    const auto dense_cap = static_cast<__int128>(state->max_dense_key_range);
    if (wide_range > 0 && wide_range <= dense_cap) {
        const auto dense_range = static_cast<int64_t>(wide_range);
        auto dense_payload = CheckedPayloadAdd(
            workspace_payload,
            CheckedPayloadMultiply(dense_range, 16));
        if (dense_payload <= state->max_resident_payload_bytes) {
            auto offsets = valid_values.to(at::kLong) - minimum;
            auto counts = at::zeros(
                {dense_range},
                at::TensorOptions().dtype(at::kLong).device(state->device));
            counts.index_add_(0, offsets, at::ones_like(offsets));
            if (counts.gt(1).any().item<bool>()) {
                throw std::invalid_argument(
                    "build-unique hash join received duplicate valid build keys");
            }
            auto dense_rows = at::full(
                {dense_range}, -1,
                at::TensorOptions().dtype(at::kLong).device(state->device));
            dense_rows.index_copy_(0, offsets, valid_rows);
            prepared.kind = TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_DENSE;
            prepared.dense_min_key = minimum;
            prepared.dense_max_key = maximum;
            prepared.dense_rows = std::move(dense_rows);
            RecordPersistentPeakPayload(state, dense_payload);
            return prepared;
        }
    }

    auto order = at::argsort(valid_values, true, -1, false);
    auto sorted_keys = valid_values.index_select(0, order);
    auto sorted_rows = valid_rows.index_select(0, order);
    if (sorted_keys.numel() > 1 &&
        sorted_keys.slice(0, 1)
            .eq(sorted_keys.slice(0, 0, sorted_keys.numel() - 1))
            .any()
            .item<bool>()) {
        throw std::invalid_argument(
            "build-unique hash join received duplicate valid build keys");
    }
    prepared.kind = TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_SORTED;
    prepared.sorted_keys = std::move(sorted_keys);
    prepared.sorted_rows = std::move(sorted_rows);
    return prepared;
}

PersistentProbeInput LoadPersistentProbeInput(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count) {
    if (!state || !probe_batch) {
        throw std::invalid_argument(
            "persistent hash join state and probe batch must not be null");
    }
    EnsurePersistentCpuThreadCap();
    if (state->poisoned) {
        throw std::runtime_error(
            "persistent hash join state is poisoned by a failed build update");
    }
    if (!state->build_finalized) {
        throw std::invalid_argument(
            "persistent hash join build must be finalized before probing");
    }
    if (probe_batch->device != state->device) {
        throw std::invalid_argument(
            "persistent hash join probe batch device differs from state");
    }
    if (probe_key_count != static_cast<int64_t>(state->key_scalar_types.size()) ||
        !probe_key_slots) {
        throw std::invalid_argument(
            "persistent probe key count differs from state");
    }

    PersistentProbeInput input;
    input.keys.reserve(static_cast<size_t>(probe_key_count));
    input.selection = probe_batch->selection.to(at::kBool);
    auto valid = input.selection.clone();
    for (int64_t index = 0; index < probe_key_count; ++index) {
        const auto &column = RequirePersistentColumn(
            probe_batch, probe_key_slots[index], "persistent probe key");
        ValidatePersistentColumn(
            column, state->key_scalar_types[static_cast<size_t>(index)],
            probe_batch->row_count, state->device, "persistent probe key");
        input.keys.push_back(
            LoadedKey {column.scalar_type, column.values, column.validity.to(at::kBool)});
        valid &= input.keys.back().validity;
        if (!state->build_unique) {
            auto component_hash = NormalizeForHash(
                input.keys.back().values, input.keys.back().scalar_type);
            input.row_hashes = index == 0
                                   ? component_hash
                                   : CombineHash(input.row_hashes,
                                                 component_hash);
        }
    }
    input.valid_rows = valid.nonzero().reshape({-1});
    return input;
}

at::Tensor StablePersistentOrder(const at::Tensor &values,
                                 const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    return order.index_select(
        0, at::argsort(values.index_select(0, order), true, -1, false));
}

void SortPersistentPairsProbeMajor(at::Tensor &build_rows,
                                   at::Tensor &probe_rows) {
    if (build_rows.numel() <= 1) {
        return;
    }
    auto order = at::arange(
        build_rows.numel(),
        at::TensorOptions().dtype(at::kLong).device(build_rows.device()));
    order = StablePersistentOrder(build_rows, order);
    order = StablePersistentOrder(probe_rows, order);
    build_rows = build_rows.index_select(0, order);
    probe_rows = probe_rows.index_select(0, order);
}

at::Tensor ExactPersistentCandidateMask(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    const at::Tensor &candidate_build_rows,
    const at::Tensor &candidate_probe_rows) {
    auto exact = at::ones(
        {candidate_build_rows.numel()},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    for (size_t key_index = 0;
         key_index < state->build_keys.size(); ++key_index) {
        const auto &arena = state->build_keys[key_index];
        exact &= arena.values.index_select(0, candidate_build_rows)
                     .eq(probe.keys[key_index].values.index_select(
                         0, candidate_probe_rows));
    }
    return exact;
}

PersistentMatches MatchPersistentBuildUniqueProbe(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    int64_t probe_row_count, PersistentProbeBudget *budget) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    if (state->build_unique_index_kind !=
            TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_DENSE &&
        state->build_unique_index_kind !=
            TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_SORTED) {
        throw std::invalid_argument(
            "build-unique hash join index is not finalized");
    }
    if (budget) {
        auto requested = budget->base_live_payload_bytes;
        requested = CheckedPayloadAdd(
            requested, CheckedPayloadMultiply(probe.valid_rows.numel(), 64));
        PreflightPersistentProbePayload(
            state, budget, requested, "build-unique probe lookup");
    }

    auto query_values = probe.keys[0].values.index_select(0, probe.valid_rows);
    at::Tensor lookup_rows;
    at::Tensor matched;
    if (state->build_unique_index_kind ==
        TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_DENSE) {
        auto in_range = query_values.ge(state->build_unique_dense_min_key) &
                        query_values.le(state->build_unique_dense_max_key);
        auto long_queries = query_values.to(at::kLong);
        auto safe_values = at::where(
            in_range, long_queries,
            at::full_like(long_queries,
                          state->build_unique_dense_min_key));
        auto offsets = safe_values - state->build_unique_dense_min_key;
        lookup_rows = state->build_unique_dense_rows.index_select(0, offsets);
        matched = in_range & lookup_rows.ge(0);
    } else if (state->build_unique_sorted_keys.numel() == 0) {
        lookup_rows = at::full(
            {probe.valid_rows.numel()}, -1, long_options);
        matched = at::zeros({probe.valid_rows.numel()}, bool_options);
    } else {
        auto positions = at::searchsorted(
            state->build_unique_sorted_keys, query_values);
        auto in_range = positions.lt(state->build_unique_sorted_keys.numel());
        auto safe_positions = positions.clamp_max(
            state->build_unique_sorted_keys.numel() - 1);
        matched = in_range &
                  state->build_unique_sorted_keys
                      .index_select(0, safe_positions)
                      .eq(query_values);
        lookup_rows = state->build_unique_sorted_rows.index_select(
            0, safe_positions);
        lookup_rows = at::where(
            matched, lookup_rows, at::full_like(lookup_rows, -1));
    }

    auto matched_positions = matched.nonzero().reshape({-1});
    auto probe_rows = probe.valid_rows.index_select(0, matched_positions);
    auto build_rows = lookup_rows.index_select(0, matched_positions);
    auto probe_has_match = at::zeros({probe_row_count}, bool_options);
    auto build_has_match = at::zeros({state->build_row_count}, bool_options);
    if (probe_rows.numel() > 0) {
        probe_has_match.index_fill_(0, probe_rows, true);
        build_has_match.index_fill_(0, build_rows, true);
    }
    return PersistentMatches {
        std::move(build_rows), std::move(probe_rows),
        std::move(probe_has_match), std::move(build_has_match)};
}

PersistentMatches MatchPersistentProbePairs(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    int64_t probe_row_count, PersistentProbeBudget *budget) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    std::vector<at::Tensor> build_pieces;
    std::vector<at::Tensor> probe_pieces;
    auto probe_has_match = at::zeros({probe_row_count}, bool_options);
    auto build_has_match =
        at::zeros({state->build_row_count}, bool_options);
    auto query_hashes = probe.row_hashes.index_select(0, probe.valid_rows);

    for (const auto &run : state->index_levels) {
        if (run.row_count == 0 || query_hashes.numel() == 0) {
            continue;
        }
        auto lower = at::searchsorted(run.hashes, query_hashes);
        auto upper = at::searchsorted(run.hashes, query_hashes, false, true);
        auto lengths = upper - lower;
        if (budget) {
            // This scalar control D2H happens before repeat_interleave so an
            // adversarial multiplicity cannot allocate its candidate vectors.
            // No key, row-id, or payload tensor is copied to the host.
            const auto candidate_count =
                lengths.sum().item<int64_t>();
            budget->candidate_rows = CheckedPayloadAdd(
                budget->candidate_rows, candidate_count);
            auto requested = budget->base_live_payload_bytes;
            requested = CheckedPayloadAdd(
                requested,
                CheckedPayloadMultiply(budget->candidate_rows, 192));
            PreflightPersistentProbePayload(
                state, budget, requested, "probe candidate expansion");
        }
        auto candidate_probe_rows =
            at::repeat_interleave(probe.valid_rows, lengths);
        const auto candidate_count = candidate_probe_rows.numel();
        if (candidate_count == 0) {
            continue;
        }
        auto prefixes = at::cumsum(lengths, 0) - lengths;
        auto run_positions =
            at::repeat_interleave(lower - prefixes, lengths) +
            at::arange(candidate_count, long_options);
        auto candidate_build_rows =
            run.build_rows.index_select(0, run_positions);

        auto exact = ExactPersistentCandidateMask(
            state, probe, candidate_build_rows, candidate_probe_rows);
        auto exact_positions = exact.nonzero().reshape({-1});
        if (exact_positions.numel() == 0) {
            continue;
        }
        auto exact_build =
            candidate_build_rows.index_select(0, exact_positions);
        auto exact_probe =
            candidate_probe_rows.index_select(0, exact_positions);
        probe_has_match.index_fill_(0, exact_probe, true);
        build_has_match.index_fill_(0, exact_build, true);
        build_pieces.push_back(std::move(exact_build));
        probe_pieces.push_back(std::move(exact_probe));
    }

    auto build_rows = build_pieces.empty()
                          ? at::empty({0}, long_options)
                          : at::cat(build_pieces, 0);
    auto probe_rows = probe_pieces.empty()
                          ? at::empty({0}, long_options)
                          : at::cat(probe_pieces, 0);
    SortPersistentPairsProbeMajor(build_rows, probe_rows);
    return PersistentMatches {std::move(build_rows), std::move(probe_rows),
                              std::move(probe_has_match),
                              std::move(build_has_match)};
}

int64_t PersistentProbeExistencePayloadBytes(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    int64_t probe_row_count, const PersistentProbeBudget &budget,
    int64_t probe_tile_rows) {
    if (probe_tile_rows <= 0) {
        throw std::invalid_argument(
            "persistent existence probe tile must be positive");
    }
    const auto chunk_rows = std::min<int64_t>(
        probe.valid_rows.numel(), probe_tile_rows);
    const auto small_candidates = CheckedPayloadMultiply(
        chunk_rows, kPersistentExistenceSmallHashRange);
    const auto collision_cells = CheckedPayloadMultiply(
        chunk_rows, kPersistentExistenceCollisionBuildBlockRows);

    // Conservatively cover the simultaneously-live existence bitmaps, one
    // probe chunk, the <=64-candidate exact path, the collision fallback
    // matrix, and one run's matched-group expansion. The constants include all
    // INT64 indices and temporary BOOL comparisons used by the current ATen
    // implementation; only one run/chunk/block is processed at a time.
    auto requested = budget.base_live_payload_bytes;
    requested = CheckedPayloadAdd(
        requested, CheckedPayloadMultiply(probe_row_count, 16));
    requested = CheckedPayloadAdd(
        requested, CheckedPayloadMultiply(state->build_row_count, 96));
    requested = CheckedPayloadAdd(
        requested, CheckedPayloadMultiply(chunk_rows, 256));
    requested = CheckedPayloadAdd(
        requested, CheckedPayloadMultiply(small_candidates, 128));
    requested = CheckedPayloadAdd(
        requested, CheckedPayloadMultiply(collision_cells, 4));
    requested = CheckedPayloadAdd(requested, 4096);
    return requested;
}

int64_t SelectPersistentProbeExistenceTileRows(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    int64_t probe_row_count, PersistentProbeBudget *budget) {
    const auto max_tile = PersistentExistenceMaxTileRowsForTesting();
    if (!budget) {
        return std::min<int64_t>(4096, max_tile);
    }

    int64_t minimum_requested = -1;
    for (const auto candidate : kPersistentExistenceProbeTiles) {
        if (candidate > max_tile) {
            continue;
        }
        const auto requested = PersistentProbeExistencePayloadBytes(
            state, probe, probe_row_count, *budget, candidate);
        minimum_requested = requested;
        if (requested <= budget->max_live_payload_bytes) {
            PreflightPersistentProbePayload(
                state, budget, requested, "probe existence match");
            return candidate;
        }
    }
    PreflightPersistentProbePayload(
        state, budget, minimum_requested, "probe existence match");
    throw std::logic_error(
        "persistent existence minimum probe tile preflight did not fail");
}

PersistentMatches MatchPersistentProbeExistence(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    int64_t probe_row_count, PersistentProbeBudget *budget) {
    const auto probe_tile_rows = SelectPersistentProbeExistenceTileRows(
        state, probe, probe_row_count, budget);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    auto probe_has_match = at::zeros({probe_row_count}, bool_options);
    auto build_has_match =
        at::zeros({state->build_row_count}, bool_options);

    for (const auto &run : state->index_levels) {
        if (run.existence_count == 0 || probe.valid_rows.numel() == 0) {
            continue;
        }
        auto existence_hit = at::zeros({run.existence_count}, bool_options);
        for (int64_t probe_base = 0;
             probe_base < probe.valid_rows.numel();
             probe_base += probe_tile_rows) {
            const auto probe_count = std::min(
                probe_tile_rows, probe.valid_rows.numel() - probe_base);
            auto query_rows =
                probe.valid_rows.narrow(0, probe_base, probe_count);
            auto query_hashes =
                probe.row_hashes.index_select(0, query_rows);
            auto lower = at::searchsorted(run.existence_hashes, query_hashes);
            auto upper = at::searchsorted(
                run.existence_hashes, query_hashes, false, true);
            auto lengths = upper - lower;

            auto small_positions =
                lengths.le(kPersistentExistenceSmallHashRange)
                    .nonzero().reshape({-1});
            if (small_positions.numel() > 0) {
                auto small_rows =
                    query_rows.index_select(0, small_positions);
                auto small_lower = lower.index_select(0, small_positions);
                auto small_lengths = lengths.index_select(0, small_positions);
                auto candidate_probe_rows =
                    at::repeat_interleave(small_rows, small_lengths);
                const auto candidate_count = candidate_probe_rows.numel();
                if (candidate_count > 0) {
                    auto prefixes = at::cumsum(small_lengths, 0) - small_lengths;
                    auto existence_positions =
                        at::repeat_interleave(small_lower - prefixes,
                                              small_lengths) +
                        at::arange(candidate_count, long_options);
                    auto candidate_build_rows =
                        run.existence_rows.index_select(
                            0, existence_positions);
                    auto exact = ExactPersistentCandidateMask(
                        state, probe, candidate_build_rows,
                        candidate_probe_rows);
                    auto exact_positions = exact.nonzero().reshape({-1});
                    if (exact_positions.numel() > 0) {
                        probe_has_match.index_fill_(
                            0, candidate_probe_rows.index_select(
                                   0, exact_positions),
                            true);
                        existence_hit.index_fill_(
                            0, existence_positions.index_select(
                                   0, exact_positions),
                            true);
                    }
                }
            }

            auto large_positions =
                lengths.gt(kPersistentExistenceSmallHashRange)
                    .nonzero().reshape({-1});
            if (large_positions.numel() == 0) {
                continue;
            }
            auto large_rows = query_rows.index_select(0, large_positions);
            auto large_hashes =
                probe.row_hashes.index_select(0, large_rows);
            for (int64_t build_base = 0;
                 build_base < run.existence_count;
                 build_base += kPersistentExistenceCollisionBuildBlockRows) {
                const auto build_count = std::min(
                    kPersistentExistenceCollisionBuildBlockRows,
                    run.existence_count - build_base);
                auto block_rows =
                    run.existence_rows.narrow(0, build_base, build_count);
                auto exact = large_hashes.unsqueeze(1).eq(
                    run.existence_hashes
                        .narrow(0, build_base, build_count)
                        .unsqueeze(0));
                for (size_t key_index = 0;
                     key_index < state->build_keys.size(); ++key_index) {
                    exact &= probe.keys[key_index].values
                                 .index_select(0, large_rows)
                                 .unsqueeze(1)
                                 .eq(state->build_keys[key_index].values
                                         .index_select(0, block_rows)
                                         .unsqueeze(0));
                }
                auto matched_queries =
                    exact.any(1).nonzero().reshape({-1});
                if (matched_queries.numel() > 0) {
                    probe_has_match.index_fill_(
                        0, large_rows.index_select(0, matched_queries), true);
                }
                auto matched_build =
                    exact.any(0).nonzero().reshape({-1});
                if (matched_build.numel() > 0) {
                    existence_hit.index_fill_(
                        0, matched_build + build_base, true);
                }
            }
        }

        auto hit_groups = existence_hit.nonzero().reshape({-1});
        if (hit_groups.numel() == 0) {
            continue;
        }
        auto starts =
            run.existence_group_starts.index_select(0, hit_groups);
        auto lengths =
            run.existence_group_lengths.index_select(0, hit_groups);
        auto group_ids = at::repeat_interleave(
            at::arange(hit_groups.numel(), long_options), lengths);
        const auto matched_row_count = group_ids.numel();
        auto prefixes = at::cumsum(lengths, 0) - lengths;
        auto run_positions =
            at::repeat_interleave(starts - prefixes, lengths) +
            at::arange(matched_row_count, long_options);
        build_has_match.index_fill_(
            0, run.build_rows.index_select(0, run_positions), true);
    }

    return PersistentMatches {
        at::empty({0}, long_options), at::empty({0}, long_options),
        std::move(probe_has_match), std::move(build_has_match)};
}

PersistentMatches MatchPersistentProbe(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    int64_t probe_row_count, PersistentProbeBudget *budget) {
    if (budget && state->join_kind != TQEX_HASH_JOIN_KIND_INNER &&
        state->join_kind != TQEX_HASH_JOIN_KIND_LEFT &&
        state->join_kind != TQEX_HASH_JOIN_KIND_SEMI &&
        state->join_kind != TQEX_HASH_JOIN_KIND_ANTI) {
        throw std::invalid_argument(
            "bounded persistent probe supports INNER, LEFT, SEMI, or ANTI only");
    }
    if (state->build_unique) {
        return MatchPersistentBuildUniqueProbe(
            state, probe, probe_row_count, budget);
    }
    if (state->join_kind == TQEX_HASH_JOIN_KIND_SEMI ||
        state->join_kind == TQEX_HASH_JOIN_KIND_ANTI) {
        return MatchPersistentProbeExistence(
            state, probe, probe_row_count, budget);
    }
    return MatchPersistentProbePairs(state, probe, probe_row_count, budget);
}

std::pair<at::Tensor, at::Tensor> SelectPersistentJoinOutputRows(
    const tqex_hash_join_state *state, const PersistentProbeInput &probe,
    PersistentMatches &matches) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    switch (state->join_kind) {
    case TQEX_HASH_JOIN_KIND_INNER:
        return {matches.probe_rows, matches.build_rows};
    case TQEX_HASH_JOIN_KIND_LEFT: {
        auto unmatched_probe =
            (probe.selection & ~matches.probe_has_match).nonzero().reshape({-1});
        auto unmatched_build = at::full(
            {unmatched_probe.numel()}, -1, long_options);
        auto output_probe = at::cat({matches.probe_rows, unmatched_probe}, 0);
        auto output_build = at::cat({matches.build_rows, unmatched_build}, 0);
        SortPersistentPairsProbeMajor(output_build, output_probe);
        return {std::move(output_probe), std::move(output_build)};
    }
    case TQEX_HASH_JOIN_KIND_SEMI: {
        auto output_probe =
            (probe.selection & matches.probe_has_match).nonzero().reshape({-1});
        auto output_build = at::full(
            {output_probe.numel()}, -1, long_options);
        return {std::move(output_probe), std::move(output_build)};
    }
    case TQEX_HASH_JOIN_KIND_ANTI: {
        auto output_probe =
            (probe.selection & ~matches.probe_has_match).nonzero().reshape({-1});
        auto output_build = at::full(
            {output_probe.numel()}, -1, long_options);
        return {std::move(output_probe), std::move(output_build)};
    }
    default:
        throw std::invalid_argument("unsupported persistent hash join kind");
    }
}

TqexBatchColumn MakePersistentRowIdColumn(at::Tensor values,
                                          at::Tensor validity) {
    TqexBatchColumn column;
    column.scalar_type = TQEX_BATCH_SCALAR_INT64;
    column.values = std::move(values);
    column.validity = std::move(validity);
    return column;
}

int64_t SelectedPersistentStringBytes(const at::Tensor &offsets,
                                      const at::Tensor &rows,
                                      const at::Tensor *include_rows = nullptr) {
    if (rows.numel() == 0) {
        return 0;
    }
    auto safe_rows = include_rows ? rows.clamp_min(0) : rows;
    auto starts = offsets.index_select(0, safe_rows);
    auto lengths = offsets.index_select(0, safe_rows + 1) - starts;
    if (include_rows) {
        if (include_rows->numel() != rows.numel() ||
            include_rows->device() != rows.device()) {
            throw std::invalid_argument(
                "persistent string payload estimate mask is inconsistent");
        }
        lengths = at::where(include_rows->to(at::kBool), lengths,
                            at::zeros_like(lengths));
    }
    return lengths.sum().item<int64_t>();
}

struct PersistentProbeOutputPayloadEstimate {
    int64_t payload_bytes = 0;
    int64_t string_bytes = 0;
    int64_t string_columns = 0;
    int64_t fixed_columns = 0;
};

PersistentProbeOutputPayloadEstimate PersistentProbeOutputPayloadBytes(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    int32_t include_row_ids, const at::Tensor &output_probe_rows,
    const at::Tensor &output_build_rows) {
    const auto row_count = output_probe_rows.numel();
    PersistentProbeOutputPayloadEstimate estimate;
    auto &bytes = estimate.payload_bytes;
    bytes = row_count; // NativeBatch selection.
    if (include_row_ids != 0) {
        bytes = CheckedPayloadAdd(
            bytes, CheckedPayloadMultiply(row_count, 18));
        estimate.fixed_columns = CheckedPayloadAdd(
            estimate.fixed_columns, 2);
    }
    for (int64_t index = 0; index < probe_payload_count; ++index) {
        const auto &column = RequirePersistentColumn(
            probe_batch, probe_payload_slots[index],
            "bounded persistent probe payload");
        if (column.scalar_type == TQEX_BATCH_SCALAR_STRING) {
            estimate.string_columns++;
            bytes = CheckedPayloadAdd(
                bytes, CheckedPayloadMultiply(row_count, 9));
            bytes = CheckedPayloadAdd(bytes, 8);
            const auto selected_bytes = SelectedPersistentStringBytes(
                column.offsets, output_probe_rows);
            estimate.string_bytes = CheckedPayloadAdd(
                estimate.string_bytes, selected_bytes);
            bytes = CheckedPayloadAdd(bytes, selected_bytes);
        } else {
            estimate.fixed_columns++;
            bytes = CheckedPayloadAdd(
                bytes, CheckedPayloadMultiply(
                           row_count,
                           PersistentScalarWidth(column.scalar_type) + 1));
        }
    }
    if (state->join_kind == TQEX_HASH_JOIN_KIND_INNER ||
        state->join_kind == TQEX_HASH_JOIN_KIND_LEFT) {
        for (const auto &arena : state->build_payloads) {
            if (arena.scalar_type == TQEX_BATCH_SCALAR_STRING) {
                estimate.string_columns++;
                bytes = CheckedPayloadAdd(
                    bytes, CheckedPayloadMultiply(row_count, 9));
                bytes = CheckedPayloadAdd(bytes, 8);
                auto build_validity = output_build_rows.ge(0);
                const auto selected_bytes = SelectedPersistentStringBytes(
                    arena.offsets, output_build_rows, &build_validity);
                estimate.string_bytes = CheckedPayloadAdd(
                    estimate.string_bytes, selected_bytes);
                bytes = CheckedPayloadAdd(bytes, selected_bytes);
            } else {
                estimate.fixed_columns++;
                bytes = CheckedPayloadAdd(
                    bytes, CheckedPayloadMultiply(
                               row_count,
                               PersistentScalarWidth(arena.scalar_type) + 1));
            }
        }
    }
    return estimate;
}

std::unique_ptr<tqex_batch_state> BuildPersistentProbeOutput(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    int32_t include_row_ids, int32_t probe_row_id_slot,
    const at::Tensor &output_probe_rows, const at::Tensor &output_build_rows) {
    if (probe_payload_count < 0 ||
        (probe_payload_count > 0 && !probe_payload_slots)) {
        throw std::invalid_argument(
            "persistent probe payload slots are inconsistent");
    }
    if ((include_row_ids != 0 && include_row_ids != 1)) {
        throw std::invalid_argument(
            "persistent include_row_ids must be a boolean flag");
    }
    if (probe_row_id_slot < -1) {
        throw std::invalid_argument(
            "persistent probe row-id slot must be -1 or non-negative");
    }
    if (include_row_ids == 0 && probe_row_id_slot != -1) {
        throw std::invalid_argument(
            "persistent probe row-id slot requires include_row_ids");
    }

    std::vector<const TqexBatchColumn *> probe_payloads;
    probe_payloads.reserve(static_cast<size_t>(probe_payload_count));
    for (int64_t index = 0; index < probe_payload_count; ++index) {
        const auto &column = RequirePersistentColumn(
            probe_batch, probe_payload_slots[index], "persistent probe payload");
        if (!IsPersistentPayloadType(column.scalar_type)) {
            throw std::invalid_argument(
                "persistent probe payload scalar type is unsupported");
        }
        ValidatePersistentColumn(column, column.scalar_type,
                                 probe_batch->row_count, state->device,
                                 "persistent probe payload");
        probe_payloads.push_back(&column);
    }

    auto output = CreateResidentBatch(output_probe_rows.numel(), state->device);
    if (include_row_ids != 0) {
        at::Tensor probe_ids;
        at::Tensor probe_id_validity;
        if (probe_row_id_slot == -1) {
            probe_ids = output_probe_rows.clone();
            probe_id_validity = at::ones(
                {output_probe_rows.numel()},
                at::TensorOptions().dtype(at::kBool).device(state->device));
        } else {
            const auto &row_id_column = RequirePersistentColumn(
                probe_batch, probe_row_id_slot, "persistent probe row-id");
            if (!IsPersistentKeyType(row_id_column.scalar_type)) {
                throw std::invalid_argument(
                    "persistent probe row-id scalar type must be INT32 or INT64");
            }
            ValidatePersistentColumn(row_id_column, row_id_column.scalar_type,
                                     probe_batch->row_count, state->device,
                                     "persistent probe row-id");
            probe_ids = row_id_column.values.index_select(0, output_probe_rows)
                            .to(at::kLong);
            probe_id_validity = row_id_column.validity
                                    .index_select(0, output_probe_rows)
                                    .to(at::kBool);
        }
        output->columns.push_back(MakePersistentRowIdColumn(
            std::move(probe_ids), std::move(probe_id_validity)));

        auto build_id_validity = output_build_rows.ge(0);
        output->columns.push_back(MakePersistentRowIdColumn(
            output_build_rows.clone(), std::move(build_id_validity)));
    }

    for (const auto *column : probe_payloads) {
        output->columns.push_back(
            ProjectPersistentColumn(*column, output_probe_rows));
    }
    if (state->join_kind == TQEX_HASH_JOIN_KIND_INNER ||
        state->join_kind == TQEX_HASH_JOIN_KIND_LEFT) {
        auto build_validity = output_build_rows.ge(0);
        for (const auto &arena : state->build_payloads) {
            output->columns.push_back(ProjectPersistentArena(
                arena, output_build_rows, build_validity, state->device));
        }
    }
    return output;
}

std::unique_ptr<tqex_batch_state> ProbePersistentJoin(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    int32_t include_row_ids, int32_t probe_row_id_slot,
    tqex_hash_join_result *result, PersistentProbeBudget *budget) {
    if (state && state->build_output_existence) {
        throw std::invalid_argument(
            "build-output persistent states require accumulate/finalize/window APIs");
    }
    if (budget) {
        if (probe_payload_count < 0 || probe_payload_count > 8 ||
            (probe_payload_count > 0 && !probe_payload_slots) ||
            state->build_payloads.size() > 8) {
            throw std::invalid_argument(
                "bounded persistent probe requires 0..8 payloads per side");
        }
        for (int64_t index = 0; index < probe_payload_count; ++index) {
            const auto &column = RequirePersistentColumn(
                probe_batch, probe_payload_slots[index],
                "bounded persistent probe payload");
            if (!IsPersistentPayloadType(column.scalar_type)) {
                throw std::invalid_argument(
                    "bounded persistent probe payload type is unsupported");
            }
            ValidatePersistentColumn(
                column, column.scalar_type, probe_batch->row_count,
                state->device, "bounded persistent probe payload");
        }
        auto requested = PersistentStateLogicalPayloadBytes(state);
        requested = CheckedPayloadAdd(
            requested, ResidentBatchLogicalPayloadBytes(probe_batch));
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(
                probe_batch->row_count,
                CheckedPayloadAdd(
                    80,
                    CheckedPayloadMultiply(
                        static_cast<int64_t>(state->key_scalar_types.size()),
                        16))));
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(state->build_row_count, 9));
        budget->base_live_payload_bytes = requested;
        PreflightPersistentProbePayload(
            state, budget, requested, "probe input");
    }
    auto probe = LoadPersistentProbeInput(
        state, probe_batch, probe_key_slots, probe_key_count);
    auto matches = MatchPersistentProbe(
        state, probe, probe_batch->row_count, budget);
    if (budget && (state->join_kind == TQEX_HASH_JOIN_KIND_LEFT ||
                   state->join_kind == TQEX_HASH_JOIN_KIND_ANTI)) {
        // LEFT and ANTI both select unmatched probe rows. Account for the
        // unmatched mask/ids before allocating them; LEFT additionally retains
        // exact pairs and performs stable probe-major ordering.
        const auto selected_probe_count =
            probe.selection.sum().item<int64_t>();
        const auto matched_probe_count =
            matches.probe_has_match.sum().item<int64_t>();
        if (matched_probe_count < 0 ||
            matched_probe_count > selected_probe_count) {
            throw std::runtime_error(
                "bounded persistent LEFT match count is invalid");
        }
        const auto unmatched_probe_count =
            selected_probe_count - matched_probe_count;
        const auto output_count =
            state->join_kind == TQEX_HASH_JOIN_KIND_LEFT
                ? CheckedPayloadAdd(
                      matches.probe_rows.numel(), unmatched_probe_count)
                : unmatched_probe_count;
        if (output_count > budget->max_output_rows) {
            throw std::length_error(
                "persistent hash join output rows requested=" +
                std::to_string(output_count) + " budget=" +
                std::to_string(budget->max_output_rows));
        }
        auto selection_preflight = budget->base_live_payload_bytes;
        selection_preflight = CheckedPayloadAdd(
            selection_preflight,
            CheckedPayloadMultiply(budget->candidate_rows, 192));
        selection_preflight = CheckedPayloadAdd(
            selection_preflight,
            CheckedPayloadMultiply(probe_batch->row_count, 4));
        selection_preflight = CheckedPayloadAdd(
            selection_preflight,
            CheckedPayloadMultiply(unmatched_probe_count, 24));
        selection_preflight = CheckedPayloadAdd(
            selection_preflight,
            CheckedPayloadMultiply(output_count, 160));
        PreflightPersistentProbePayload(
            state, budget, selection_preflight,
            state->join_kind == TQEX_HASH_JOIN_KIND_LEFT
                ? "LEFT output selection"
                : "ANTI output selection");
    }
    auto output_rows = SelectPersistentJoinOutputRows(state, probe, matches);

    if (budget) {
        const auto output_count = output_rows.first.numel();
        if (output_count > budget->max_output_rows) {
            throw std::length_error(
                "persistent hash join output rows requested=" +
                std::to_string(output_count) + " budget=" +
                std::to_string(budget->max_output_rows));
        }
        const auto build_payload_count =
            state->join_kind == TQEX_HASH_JOIN_KIND_INNER ||
                    state->join_kind == TQEX_HASH_JOIN_KIND_LEFT
                ? static_cast<int64_t>(state->build_payloads.size())
                : 0;
        auto gather_preflight = budget->base_live_payload_bytes;
        gather_preflight = CheckedPayloadAdd(
            gather_preflight,
            CheckedPayloadMultiply(
                output_count,
                CheckedPayloadAdd(
                    80,
                    CheckedPayloadMultiply(
                        probe_payload_count +
                            build_payload_count,
                        24))));
        gather_preflight = CheckedPayloadAdd(
            gather_preflight,
            CheckedPayloadMultiply(budget->candidate_rows, 192));
        PreflightPersistentProbePayload(
            state, budget, gather_preflight,
            "probe VARCHAR byte preflight");
        const auto output_payload = PersistentProbeOutputPayloadBytes(
            state, probe_batch, probe_payload_slots, probe_payload_count,
            include_row_ids, output_rows.first, output_rows.second);
        if (output_payload.payload_bytes >
            budget->max_output_payload_bytes) {
            throw std::length_error(
                "persistent hash join output payload requested=" +
                std::to_string(output_payload.payload_bytes) + " budget=" +
                std::to_string(budget->max_output_payload_bytes));
        }
        auto requested = budget->base_live_payload_bytes;
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(budget->candidate_rows, 192));
        requested = CheckedPayloadAdd(
            requested, output_payload.payload_bytes);
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(output_payload.string_bytes, 40));
        const auto per_string_row_tensors = CheckedPayloadAdd(
            CheckedPayloadMultiply(output_count, 40), 8);
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(
                per_string_row_tensors,
                output_payload.string_columns));
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(
                CheckedPayloadMultiply(output_count, 16),
                output_payload.fixed_columns));
        PreflightPersistentProbePayload(
            state, budget, requested, "probe projection");
    }

    const auto matched_build_count =
        matches.build_has_match.nonzero().numel();
    result->join_kind = state->join_kind;
    result->output_count = output_rows.first.numel();
    result->matched_build_count = matched_build_count;
    result->unmatched_build_count =
        state->build_row_count - matched_build_count;
    result->marker_count = 0;

    return BuildPersistentProbeOutput(
        state, probe_batch, probe_payload_slots, probe_payload_count,
        include_row_ids, probe_row_id_slot, output_rows.first,
        output_rows.second);
}

} // namespace

// TQEX_PERSISTENT_HASH_JOIN_END

extern "C" int32_t tqex_hash_join_state_create(
    const int32_t *key_scalar_types, int64_t key_count, int32_t join_kind,
    int32_t probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int32_t device_index,
    tqex_hash_join_state **state, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument(
                "persistent hash join state output must not be null");
        }
        if (key_count < 1 || key_count > 8) {
            throw std::invalid_argument(
                "persistent hash join key count must be between 1 and 8");
        }
        if (!key_scalar_types) {
            throw std::invalid_argument(
                "persistent hash join key scalar types must not be null");
        }
        const auto normalized_join_kind = ToJoinKind(join_kind);
        if (probe_is_left != 0 && probe_is_left != 1) {
            throw std::invalid_argument(
                "persistent probe_is_left must be a boolean flag");
        }
        if (normalized_join_kind != TQEX_HASH_JOIN_KIND_INNER &&
            probe_is_left == 0) {
            throw std::invalid_argument(
                "persistent LEFT, SEMI, and ANTI require probe-left orientation");
        }
        if (max_build_rows <= 0) {
            throw std::invalid_argument(
                "persistent maximum build row count must be positive");
        }
        if (max_build_rows == std::numeric_limits<int64_t>::max()) {
            throw std::overflow_error(
                "persistent maximum build row count leaves no room for arena sentinels");
        }
        if (initial_build_capacity < 0 ||
            initial_build_capacity > max_build_rows) {
            throw std::invalid_argument(
                "persistent initial build capacity must be between zero and the maximum");
        }
        EnsurePersistentCpuThreadCap();
        const auto device = ResolveDevice(device_index);
        auto created = std::make_unique<tqex_hash_join_state>();
        created->device = device;
        created->device_index = device_index;
        created->join_kind = normalized_join_kind;
        created->probe_is_left = probe_is_left;
        created->build_capacity = initial_build_capacity;
        created->max_build_rows = max_build_rows;
        created->key_scalar_types.reserve(static_cast<size_t>(key_count));
        created->build_keys.reserve(static_cast<size_t>(key_count));
        for (int64_t index = 0; index < key_count; ++index) {
            const auto scalar_type = key_scalar_types[index];
            if (!IsPersistentKeyType(scalar_type)) {
                throw std::invalid_argument(
                    "persistent hash join keys must be INT32 or INT64");
            }
            created->key_scalar_types.push_back(scalar_type);
            created->build_keys.push_back(CreatePersistentArena(
                scalar_type, initial_build_capacity, device));
        }
        RecordPersistentCurrentPayload(created.get());
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown persistent hash join creation error");
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_create_bounded(
    const int32_t *key_scalar_types, int64_t key_count, int32_t join_kind,
    int32_t probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes,
    int32_t device_index, tqex_hash_join_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        const auto normalized_join_kind = ToJoinKind(join_kind);
        if (!state || !key_scalar_types || key_count < 1 || key_count > 8 ||
            (normalized_join_kind != TQEX_HASH_JOIN_KIND_INNER &&
             normalized_join_kind != TQEX_HASH_JOIN_KIND_LEFT &&
             normalized_join_kind != TQEX_HASH_JOIN_KIND_SEMI &&
             normalized_join_kind != TQEX_HASH_JOIN_KIND_ANTI) ||
            (normalized_join_kind != TQEX_HASH_JOIN_KIND_INNER &&
             probe_is_left != 1)) {
            throw std::invalid_argument(
                "bounded persistent hash join requires INNER or probe-left LEFT/SEMI/ANTI and 1..8 keys");
        }
        if (max_resident_payload_bytes <= 0) {
            throw std::invalid_argument(
                "bounded persistent hash join payload budget must be positive");
        }
        int64_t initial_payload = 0;
        for (int64_t index = 0; index < key_count; ++index) {
            const auto scalar_type = key_scalar_types[index];
            if (!IsPersistentKeyType(scalar_type)) {
                throw std::invalid_argument(
                    "bounded persistent hash join keys must be INT32 or INT64");
            }
            initial_payload = CheckedPayloadAdd(
                initial_payload,
                PersistentArenaCapacityBytes(
                    scalar_type, initial_build_capacity, 0));
        }
        if (initial_payload > max_resident_payload_bytes) {
            throw std::length_error(
                "bounded persistent hash join creation logical tensor payload requested=" +
                std::to_string(initial_payload) + " budget=" +
                std::to_string(max_resident_payload_bytes));
        }
        const auto status = tqex_hash_join_state_create(
            key_scalar_types, key_count, join_kind, probe_is_left,
            initial_build_capacity, max_build_rows, device_index, state,
            error, error_capacity);
        if (status != 0) {
            return status;
        }
        (*state)->max_resident_payload_bytes = max_resident_payload_bytes;
        (*state)->bounded_payload = true;
        RecordPersistentCurrentPayload(*state);
        return 0;
    } catch (const std::exception &exception) {
        if (state && *state) {
            delete *state;
            *state = nullptr;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        if (state && *state) {
            delete *state;
            *state = nullptr;
        }
        CopyError(error, error_capacity,
                  "unknown bounded persistent hash join creation error");
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_create_build_unique_bounded(
    int32_t key_scalar_type, int32_t join_kind, int32_t probe_is_left,
    int64_t initial_build_capacity, int64_t max_build_rows,
    int64_t max_resident_payload_bytes, int64_t max_dense_key_range,
    int32_t device_index, tqex_hash_join_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state || !IsPersistentKeyType(key_scalar_type) ||
            max_dense_key_range < 0) {
            throw std::invalid_argument(
                "build-unique persistent hash join requires one INT32/INT64 key and a non-negative dense range cap");
        }
        const int32_t key_scalar_types[] = {key_scalar_type};
        const auto status = tqex_hash_join_state_create_bounded(
            key_scalar_types, 1, join_kind, probe_is_left,
            initial_build_capacity, max_build_rows,
            max_resident_payload_bytes, device_index, state, error,
            error_capacity);
        if (status != 0) {
            return status;
        }
        (*state)->build_unique = true;
        (*state)->max_dense_key_range = max_dense_key_range;
        return 0;
    } catch (const std::exception &exception) {
        if (state && *state) {
            delete *state;
            *state = nullptr;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        if (state && *state) {
            delete *state;
            *state = nullptr;
        }
        CopyError(error, error_capacity,
                  "unknown build-unique persistent hash join creation error");
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_create_build_output_bounded(
    const int32_t *key_scalar_types, int64_t key_count, int32_t join_kind,
    int32_t probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes,
    int32_t device_index, tqex_hash_join_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state || !key_scalar_types || key_count < 1 || key_count > 8 ||
            ToJoinKind(join_kind) != TQEX_HASH_JOIN_KIND_SEMI ||
            probe_is_left != 0) {
            throw std::invalid_argument(
                "build-output persistent hash join requires SEMI, probe_is_left=0, and 1..8 keys");
        }
        if (max_resident_payload_bytes <= 0) {
            throw std::invalid_argument(
                "build-output persistent hash join payload budget must be positive");
        }
        int64_t initial_payload = 0;
        for (int64_t index = 0; index < key_count; ++index) {
            const auto scalar_type = key_scalar_types[index];
            if (!IsPersistentKeyType(scalar_type)) {
                throw std::invalid_argument(
                    "build-output persistent hash join keys must be INT32 or INT64");
            }
            const auto width =
                scalar_type == TQEX_HASH_JOIN_SCALAR_INT32 ? 4 : 8;
            initial_payload = CheckedPayloadAdd(
                initial_payload,
                CheckedPayloadMultiply(initial_build_capacity, width + 1));
        }
        if (initial_payload > max_resident_payload_bytes) {
            throw std::length_error(
                "build-output persistent hash join creation logical tensor payload requested=" +
                std::to_string(initial_payload) + " budget=" +
                std::to_string(max_resident_payload_bytes));
        }

        // Reuse the v6 arena construction path with INNER only while the state
        // is private, then publish the additive SEMI/build-output phase mode.
        const auto status = tqex_hash_join_state_create(
            key_scalar_types, key_count, TQEX_HASH_JOIN_KIND_INNER, 0,
            initial_build_capacity, max_build_rows, device_index, state,
            error, error_capacity);
        if (status != 0) {
            return status;
        }
        (*state)->join_kind = TQEX_HASH_JOIN_KIND_SEMI;
        (*state)->probe_is_left = 0;
        (*state)->max_resident_payload_bytes = max_resident_payload_bytes;
        (*state)->bounded_payload = true;
        (*state)->build_output_existence = true;
        RecordPersistentCurrentPayload(*state);
        return 0;
    } catch (const std::exception &exception) {
        if (state && *state) {
            delete *state;
            *state = nullptr;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        if (state && *state) {
            delete *state;
            *state = nullptr;
        }
        CopyError(error, error_capacity,
                  "unknown build-output persistent hash join creation error");
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_build_update_batch(
    tqex_hash_join_state *state, const tqex_batch_state *build_batch,
    const int32_t *build_key_slots, int64_t build_key_count,
    const int32_t *build_payload_slots, int64_t build_payload_count,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        PersistentBuildUpdate(state, build_batch, build_key_slots,
                              build_key_count, build_payload_slots,
                              build_payload_count);
        return 0;
    } catch (const std::exception &exception) {
        if (state && state->mutation_in_progress) {
            state->mutation_in_progress = false;
            state->poisoned = true;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        if (state && state->mutation_in_progress) {
            state->mutation_in_progress = false;
            state->poisoned = true;
        }
        CopyError(error, error_capacity,
                  "unknown persistent hash join build update error");
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_finalize_build(
    tqex_hash_join_state *state, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument(
                "persistent hash join state must not be null");
        }
        if (state->poisoned) {
            throw std::runtime_error(
                "persistent hash join state is poisoned by a failed build update");
        }
        if (!state->payload_schema_initialized) {
            throw std::invalid_argument(
                "persistent hash join finalize requires at least one build schema update");
        }
        if (state->build_finalized) {
            return 0;
        }
        PreparedPersistentBuildUniqueIndex build_unique_index;
        if (state->build_unique) {
            build_unique_index = PreparePersistentBuildUniqueIndex(state);
        }
        at::Tensor build_matches;
        if (state->build_output_existence) {
            auto requested = PersistentStateLogicalPayloadBytes(state);
            requested = CheckedPayloadAdd(requested, state->build_row_count);
            PreflightPersistentPayload(
                state, requested, "build-match bitmap finalize");
            build_matches = at::zeros(
                {state->build_row_count},
                at::TensorOptions().dtype(at::kBool).device(state->device));
        }
        if (state->build_output_existence) {
            state->accumulated_build_matches = std::move(build_matches);
            RecordPersistentCurrentPayload(state);
        }
        if (state->build_unique) {
            state->build_unique_index_kind = build_unique_index.kind;
            state->build_unique_dense_min_key =
                build_unique_index.dense_min_key;
            state->build_unique_dense_max_key =
                build_unique_index.dense_max_key;
            state->build_unique_dense_rows =
                std::move(build_unique_index.dense_rows);
            state->build_unique_sorted_keys =
                std::move(build_unique_index.sorted_keys);
            state->build_unique_sorted_rows =
                std::move(build_unique_index.sorted_rows);
            RecordPersistentCurrentPayload(state);
        }
        state->build_finalized = true;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown persistent hash join finalize error");
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_probe_batch_project(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    int32_t include_row_ids, int32_t probe_row_id_slot,
    tqex_batch_state **result_batch, tqex_hash_join_result *result,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        ResetResult(result);
    }
    if (result_batch) {
        *result_batch = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument(
                "persistent hash join result must not be null");
        }
        if (!result_batch) {
            throw std::invalid_argument(
                "persistent hash join result batch output must not be null");
        }
        auto output = ProbePersistentJoin(
            state, probe_batch, probe_key_slots, probe_key_count,
            probe_payload_slots, probe_payload_count, include_row_ids,
            probe_row_id_slot, result, nullptr);
        *result_batch = output.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown persistent hash join probe error");
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      "unknown persistent hash join probe error");
        }
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_probe_batch_project_bounded(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    int32_t include_row_ids, int32_t probe_row_id_slot,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes, tqex_batch_state **result_batch,
    tqex_hash_join_result *result, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        ResetResult(result);
    }
    if (result_batch) {
        *result_batch = nullptr;
    }
    try {
        if (!state || !state->bounded_payload || !probe_batch || !result ||
            !result_batch ||
            max_output_rows < 0 || max_output_payload_bytes < 0 ||
            max_live_payload_bytes <= 0) {
            throw std::invalid_argument(
                "bounded persistent probe state, batch, outputs, and budgets are invalid");
        }
        PersistentProbeBudget budget;
        budget.max_output_rows = max_output_rows;
        budget.max_output_payload_bytes = max_output_payload_bytes;
        budget.max_live_payload_bytes = max_live_payload_bytes;
        auto output = ProbePersistentJoin(
            state, probe_batch, probe_key_slots, probe_key_count,
            probe_payload_slots, probe_payload_count, include_row_ids,
            probe_row_id_slot, result, &budget);
        *result_batch = output.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown bounded persistent hash join probe error");
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      "unknown bounded persistent hash join probe error");
        }
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_accumulate_build_matches(
    tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count,
    int64_t max_probe_rows, int64_t max_live_payload_bytes,
    tqex_hash_join_result *result, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        ResetResult(result);
    }
    try {
        if (!state || !probe_batch || !result ||
            !state->build_output_existence ||
            state->join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
            state->probe_is_left != 0) {
            throw std::invalid_argument(
                "build-output match accumulation requires a SEMI build-output state, probe batch, and result");
        }
        EnsurePersistentCpuThreadCap();
        if (!state->build_finalized ||
            !state->accumulated_build_matches.defined()) {
            throw std::invalid_argument(
                "build-output match accumulation requires a finalized build");
        }
        if (state->build_matches_finalized) {
            throw std::invalid_argument(
                "build-output matches have already been finalized");
        }
        if (max_probe_rows < 0 || max_live_payload_bytes <= 0) {
            throw std::invalid_argument(
                "build-output probe row/live budgets are invalid");
        }
        if (probe_batch->row_count > max_probe_rows) {
            throw std::length_error(
                "build-output probe rows requested=" +
                std::to_string(probe_batch->row_count) + " budget=" +
                std::to_string(max_probe_rows));
        }

        PersistentProbeBudget budget;
        budget.max_live_payload_bytes = max_live_payload_bytes;
        auto requested = PersistentStateLogicalPayloadBytes(state);
        requested = CheckedPayloadAdd(
            requested, ResidentBatchLogicalPayloadBytes(probe_batch));
        const auto per_probe = CheckedPayloadAdd(
            96,
            CheckedPayloadMultiply(
                static_cast<int64_t>(state->key_scalar_types.size()), 16));
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(probe_batch->row_count, per_probe));
        requested = CheckedPayloadAdd(
            requested,
            CheckedPayloadMultiply(state->build_row_count, 64));
        budget.base_live_payload_bytes = requested;
        PreflightPersistentProbePayload(
            state, &budget, requested, "build-output probe accumulation");

        auto probe = LoadPersistentProbeInput(
            state, probe_batch, probe_key_slots, probe_key_count);
        auto matches = MatchPersistentProbeExistence(
            state, probe, probe_batch->row_count, &budget);
        auto accumulated =
            state->accumulated_build_matches | matches.build_has_match;

        if (PersistentFailBeforeBuildMatchPublishForTesting()) {
            throw std::runtime_error(
                "injected failure before build-match bitmap publish");
        }

        // Publish a fully prepared independent tensor by move replacement.
        // No fallible in-place copy can leave a partially updated bitmap.
        state->accumulated_build_matches = std::move(accumulated);
        result->join_kind = TQEX_HASH_JOIN_KIND_SEMI;
        result->output_count = 0;
        result->matched_build_count = 0;
        result->unmatched_build_count = 0;
        result->marker_count = state->build_row_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown build-output match accumulation error");
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      "unknown build-output match accumulation error");
        }
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_finalize_build_matches(
    tqex_hash_join_state *state, tqex_hash_join_result *result,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        ResetResult(result);
    }
    try {
        if (!state || !result || !state->build_output_existence ||
            state->join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
            state->probe_is_left != 0) {
            throw std::invalid_argument(
                "build-output match finalize requires a SEMI build-output state and result");
        }
        EnsurePersistentCpuThreadCap();
        if (!state->build_finalized ||
            !state->accumulated_build_matches.defined()) {
            throw std::invalid_argument(
                "build-output match finalize requires a finalized build");
        }
        if (!state->build_matches_finalized) {
            auto requested = PersistentStateLogicalPayloadBytes(state);
            requested = CheckedPayloadAdd(
                requested,
                CheckedPayloadMultiply(state->build_row_count, 8));
            PreflightPersistentPayload(
                state, requested, "matched build-row cache finalize");
            auto matched_rows =
                state->accumulated_build_matches.nonzero().reshape({-1});
            state->matched_build_rows_cache = std::move(matched_rows);
            RecordPersistentCurrentPayload(state);
            state->build_matches_finalized = true;
        }
        const auto matched_count = state->matched_build_rows_cache.numel();
        result->join_kind = TQEX_HASH_JOIN_KIND_SEMI;
        result->output_count = matched_count;
        result->matched_build_count = matched_count;
        result->unmatched_build_count =
            state->build_row_count - matched_count;
        result->marker_count = state->build_row_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown build-output match finalize error");
        if (result) {
            result->status = 1;
            CopyError(result->error, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY,
                      "unknown build-output match finalize error");
        }
        return 1;
    }
}

extern "C" int32_t tqex_hash_join_state_project_matched_build_window(
    const tqex_hash_join_state *state, int64_t window_offset,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes, tqex_batch_state **result_batch,
    int64_t *matched_build_total, int64_t *window_row_count,
    int64_t *next_window_offset, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result_batch) {
        *result_batch = nullptr;
    }
    if (matched_build_total) {
        *matched_build_total = 0;
    }
    if (window_row_count) {
        *window_row_count = 0;
    }
    if (next_window_offset) {
        *next_window_offset = 0;
    }
    try {
        if (!state || !result_batch || !matched_build_total ||
            !window_row_count || !next_window_offset ||
            !state->build_output_existence ||
            !state->build_matches_finalized ||
            !state->matched_build_rows_cache.defined()) {
            throw std::invalid_argument(
                "matched build window requires a finalized build-output state and outputs");
        }
        EnsurePersistentCpuThreadCap();
        if (state->build_payloads.size() != 1 ||
            state->build_payloads[0].scalar_type !=
                TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument(
                "matched build window requires one persisted VARCHAR payload");
        }
        if (window_offset < 0 || max_output_rows < 0 ||
            max_output_payload_bytes < 0 || max_live_payload_bytes <= 0) {
            throw std::invalid_argument(
                "matched build window offset or budgets are invalid");
        }
        const auto total = state->matched_build_rows_cache.numel();
        if (window_offset > total) {
            throw std::out_of_range(
                "matched build window offset exceeds the total");
        }
        const auto count =
            std::min(max_output_rows, total - window_offset);

        PersistentProbeBudget budget;
        budget.max_live_payload_bytes = max_live_payload_bytes;
        auto metadata_live = PersistentStateLogicalPayloadBytes(state);
        metadata_live = CheckedPayloadAdd(
            metadata_live, CheckedPayloadMultiply(count, 64));
        budget.base_live_payload_bytes = metadata_live;
        PreflightPersistentProbePayload(
            state, &budget, metadata_live, "matched build window metadata");

        auto rows = state->matched_build_rows_cache.narrow(
            0, window_offset, count);
        const auto &payload = state->build_payloads[0];
        const auto string_bytes =
            SelectedPersistentStringBytes(payload.offsets, rows);
        auto output_payload_bytes = CheckedPayloadAdd(
            CheckedPayloadMultiply(count, 10), 8);
        output_payload_bytes = CheckedPayloadAdd(
            output_payload_bytes, string_bytes);
        if (output_payload_bytes > max_output_payload_bytes) {
            throw std::length_error(
                "matched build window output payload requested=" +
                std::to_string(output_payload_bytes) + " budget=" +
                std::to_string(max_output_payload_bytes));
        }
        auto projection_live = metadata_live;
        projection_live = CheckedPayloadAdd(
            projection_live, output_payload_bytes);
        projection_live = CheckedPayloadAdd(
            projection_live,
            CheckedPayloadMultiply(string_bytes, 40));
        projection_live = CheckedPayloadAdd(
            projection_live, CheckedPayloadMultiply(count, 40));
        PreflightPersistentProbePayload(
            state, &budget, projection_live,
            "matched build window projection");

        auto output = CreateResidentBatch(count, state->device);
        auto row_validity = at::ones(
            {count},
            at::TensorOptions().dtype(at::kBool).device(state->device));
        output->columns.push_back(ProjectPersistentArena(
            payload, rows, row_validity, state->device));

        *matched_build_total = total;
        *window_row_count = count;
        *next_window_offset = window_offset + count;
        *result_batch = output.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown matched build window projection error");
        return 1;
    }
}

extern "C" int64_t tqex_hash_join_state_build_row_count(
    const tqex_hash_join_state *state) {
    return state ? state->build_row_count : -1;
}

extern "C" int64_t tqex_hash_join_state_allocated_build_capacity(
    const tqex_hash_join_state *state) {
    return state ? state->build_capacity : -1;
}

extern "C" int64_t tqex_hash_join_state_index_run_count(
    const tqex_hash_join_state *state) {
    if (!state) {
        return -1;
    }
    int64_t count = 0;
    for (const auto &run : state->index_levels) {
        count += run.row_count > 0 ? 1 : 0;
    }
    return count;
}

extern "C" int32_t tqex_hash_join_state_build_unique_index_kind(
    const tqex_hash_join_state *state) {
    return state ? state->build_unique_index_kind : -1;
}

extern "C" int64_t tqex_hash_join_state_current_payload_bytes(
    const tqex_hash_join_state *state) {
    try {
        return PersistentStateLogicalPayloadBytes(state);
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t tqex_hash_join_state_peak_payload_bytes(
    const tqex_hash_join_state *state) {
    return state ? state->peak_resident_payload_bytes.load(
                       std::memory_order_relaxed)
                 : -1;
}

extern "C" void tqex_hash_join_state_destroy(tqex_hash_join_state *state) {
    delete state;
}
