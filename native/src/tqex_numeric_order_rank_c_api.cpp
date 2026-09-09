// SPDX-License-Identifier: Apache-2.0
#include "tqex_numeric_order_rank_internal.hpp"
#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/Parallel.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static_assert(sizeof(tqex_numeric_order_rank_metadata) == 64,
              "numeric rank metadata v1 must be 64 bytes");

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto count = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), count);
    destination[count] = '\0';
}

template <class Function>
int32_t Boundary(char *error, size_t error_capacity, Function &&function) {
    CopyError(error, error_capacity, "");
    try {
        function();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, exception.what());
    } catch (...) {
        CopyError(error, error_capacity, "NUMERIC_RANK_UNKNOWN_ERROR");
    }
    return 1;
}

int64_t SourceWidth(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_BATCH_SCALAR_INT32:
        return 4;
    case TQEX_BATCH_SCALAR_INT64:
        return 8;
    default:
        throw std::invalid_argument("NUMERIC_RANK_UNSUPPORTED_TYPE");
    }
}

void ValidateRowCount(int64_t row_count) {
    // This small fixed ceiling also proves every following byte calculation
    // and conversion of unique inverse indices to INT32 cannot overflow.
    if (row_count < 0 || row_count > TQEX_NUMERIC_ORDER_RANK_MAX_ROWS) {
        throw std::invalid_argument("NUMERIC_RANK_ROW_LIMIT");
    }
}

int64_t OwnedBytes(int64_t row_count) {
    ValidateRowCount(row_count);
    return row_count * int64_t {sizeof(int32_t)};
}

int64_t BuildEstimate(int64_t row_count) {
    ValidateRowCount(row_count);
    // Includes rank output, valid row indices, selected values, unique values,
    // inverse indices, their INT32 conversion and a logical workspace margin.
    // This is not an allocator measurement or a hard CUB workspace bound.
    return int64_t {65536} + row_count * int64_t {128};
}

const TqexBatchColumn &ValidateSource(const tqex_batch_state *batch,
                                     int32_t source_slot) {
    if (!batch || source_slot < 0 ||
        static_cast<size_t>(source_slot) >= batch->columns.size()) {
        throw std::invalid_argument("NUMERIC_RANK_INVALID_SOURCE");
    }
    ValidateRowCount(batch->row_count);
    const auto &column = batch->columns[static_cast<size_t>(source_slot)];
    const auto width = SourceWidth(column.scalar_type);
    const auto scalar_type = width == 4 ? at::kInt : at::kLong;
    const auto device_matches = batch->device_index == -1
        ? batch->device.is_cpu()
        : batch->device_index >= 0 && batch->device.is_cuda() &&
          batch->device.index() == batch->device_index;
    const auto layout_matches = [&](const at::Tensor &tensor,
                                     at::ScalarType type) {
        return tensor.defined() && tensor.layout() == at::kStrided &&
               tensor.device() == batch->device &&
               tensor.scalar_type() == type && tensor.dim() == 1 &&
               tensor.numel() == batch->row_count && tensor.is_contiguous();
    };
    if (!device_matches || !layout_matches(column.values, scalar_type) ||
        !layout_matches(column.validity, at::kBool)) {
        throw std::invalid_argument("NUMERIC_RANK_INVALID_LAYOUT");
    }
    return column;
}

struct TensorIdentity {
    explicit TensorIdentity(const at::Tensor &tensor)
        : impl(tensor.unsafeGetTensorImpl()),
          storage(tensor.storage().unsafeGetStorageImpl()),
          data(tensor.const_data_ptr()), offset(tensor.storage_offset()),
          sizes(tensor.sizes().vec()), strides(tensor.strides().vec()),
          device(tensor.device()), dtype(tensor.scalar_type()),
          layout(tensor.layout()) {
    }

    bool Matches(const at::Tensor &tensor) const {
        return tensor.defined() && tensor.unsafeGetTensorImpl() == impl &&
               tensor.layout() == layout && tensor.device() == device &&
               tensor.scalar_type() == dtype &&
               tensor.storage().unsafeGetStorageImpl() == storage &&
               tensor.const_data_ptr() == data &&
               tensor.storage_offset() == offset &&
               tensor.sizes().equals(sizes) && tensor.strides().equals(strides);
    }

    const void *impl;
    const void *storage;
    const void *data;
    int64_t offset;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    at::Device device;
    at::ScalarType dtype;
    at::Layout layout;
};

} // namespace

struct tqex_numeric_order_rank {
    tqex_numeric_order_rank(const TqexBatchColumn &source,
                            int64_t row_count, int32_t device_index)
        : source_values(source.values), source_validity(source.validity),
          values_identity(source_values), validity_identity(source_validity) {
        metadata.struct_size = sizeof(metadata);
        metadata.abi_version = TQEX_NUMERIC_ORDER_RANK_C_API_VERSION;
        metadata.semantics = TQEX_NUMERIC_ORDER_RANK_SEMANTICS_SIGNED_EXACT_ASC_V1;
        metadata.source_scalar_type = source.scalar_type;
        metadata.device_index = device_index;
        metadata.row_count = row_count;
        metadata.source_logical_bytes =
            row_count * (SourceWidth(source.scalar_type) + 1);
        metadata.build_estimated_tensor_bytes = BuildEstimate(row_count);
    }

    // These aliases pin the complete source and prohibit address recycling
    // while matching. No API mutates them or the completed rank tensor.
    at::Tensor source_values;
    at::Tensor source_validity;
    TensorIdentity values_identity;
    TensorIdentity validity_identity;
    at::Tensor ranks;
    tqex_numeric_order_rank_metadata metadata {};
};

namespace {

bool MatchesSource(const tqex_numeric_order_rank &rank,
                   const tqex_batch_state &batch,
                   const TqexBatchColumn &column) {
    return rank.metadata.row_count == batch.row_count &&
           rank.metadata.device_index == batch.device_index &&
           rank.metadata.source_scalar_type == column.scalar_type &&
           rank.values_identity.Matches(column.values) &&
           rank.validity_identity.Matches(column.validity);
}

} // namespace

const at::Tensor &TqexNumericOrderRankTensor(
    const tqex_numeric_order_rank *rank, const tqex_batch_state *batch,
    int32_t source_slot, int64_t &cardinality) {
    cardinality = 0;
    const auto &source = ValidateSource(batch, source_slot);
    if (!rank || !MatchesSource(*rank, *batch, source)) {
        throw std::invalid_argument("NUMERIC_RANK_SOURCE_MISMATCH");
    }
    cardinality = rank->metadata.cardinality;
    return rank->ranks;
}

extern "C" uint32_t tqex_numeric_order_rank_c_api_version(void) {
    return TQEX_NUMERIC_ORDER_RANK_C_API_VERSION;
}

extern "C" int32_t tqex_numeric_order_rank_estimate(
    int64_t row_count, int32_t source_scalar_type,
    int64_t *owned_tensor_bytes, int64_t *build_estimated_tensor_bytes,
    char *error, size_t error_capacity) {
    if (owned_tensor_bytes) {
        *owned_tensor_bytes = 0;
    }
    if (build_estimated_tensor_bytes) {
        *build_estimated_tensor_bytes = 0;
    }
    return Boundary(error, error_capacity, [&]() {
        if (!owned_tensor_bytes || !build_estimated_tensor_bytes) {
            throw std::invalid_argument("NUMERIC_RANK_INVALID_OUTPUT");
        }
        (void)SourceWidth(source_scalar_type);
        const auto owned = OwnedBytes(row_count);
        const auto estimate = BuildEstimate(row_count);
        *owned_tensor_bytes = owned;
        *build_estimated_tensor_bytes = estimate;
    });
}

extern "C" int32_t tqex_numeric_order_rank_create(
    const tqex_batch_state *batch, int32_t source_slot,
    int64_t max_owned_tensor_bytes, int64_t max_build_estimated_tensor_bytes,
    tqex_numeric_order_rank **result, char *error, size_t error_capacity) {
    if (result) {
        *result = nullptr;
    }
    return Boundary(error, error_capacity, [&]() {
        if (!result) {
            throw std::invalid_argument("NUMERIC_RANK_INVALID_OUTPUT");
        }
        const auto &source = ValidateSource(batch, source_slot);
        const auto owned_bytes = OwnedBytes(batch->row_count);
        if (max_owned_tensor_bytes < owned_bytes) {
            throw std::runtime_error("NUMERIC_RANK_RESIDENT_BUDGET");
        }
        if (max_build_estimated_tensor_bytes < BuildEstimate(batch->row_count)) {
            throw std::runtime_error("NUMERIC_RANK_BUILD_BUDGET");
        }
        if (at::get_num_threads() > 8) {
            at::set_num_threads(8);
        }
        TqexInitializeInteropThreadCapOnce();
        auto created = std::make_unique<tqex_numeric_order_rank>(
            source, batch->row_count, batch->device_index);
        created->ranks = at::zeros(
            {batch->row_count}, source.values.options().dtype(at::kInt));
        auto valid_rows = at::nonzero(source.validity).reshape({-1});
        if (valid_rows.numel() > 0) {
            auto values = source.values.index_select(0, valid_rows);
            auto unique = at::_unique2(values, true, true, false);
            created->metadata.cardinality = std::get<0>(unique).numel();
            created->ranks.index_copy_(
                0, valid_rows, std::get<1>(unique).to(at::kInt));
        }
        created->metadata.owned_tensor_bytes =
            created->ranks.numel() * created->ranks.element_size();
        if (created->metadata.owned_tensor_bytes != owned_bytes) {
            throw std::runtime_error("NUMERIC_RANK_INVALID_OUTPUT_LAYOUT");
        }
        *result = created.release();
    });
}

extern "C" int32_t tqex_numeric_order_rank_get_metadata(
    const tqex_numeric_order_rank *rank,
    tqex_numeric_order_rank_metadata *metadata, size_t metadata_capacity,
    char *error, size_t error_capacity) {
    return Boundary(error, error_capacity, [&]() {
        if (!rank || !metadata || metadata_capacity < sizeof(*metadata)) {
            throw std::invalid_argument("NUMERIC_RANK_INVALID_METADATA_OUTPUT");
        }
        *metadata = rank->metadata;
    });
}

extern "C" int32_t tqex_numeric_order_rank_matches_batch(
    const tqex_numeric_order_rank *rank, const tqex_batch_state *batch,
    int32_t source_slot, int32_t *matches, char *error, size_t error_capacity) {
    if (matches) {
        *matches = 0;
    }
    return Boundary(error, error_capacity, [&]() {
        if (!rank || !matches) {
            throw std::invalid_argument("NUMERIC_RANK_INVALID_MATCH_ARGUMENT");
        }
        const auto &source = ValidateSource(batch, source_slot);
        *matches = MatchesSource(*rank, *batch, source) ? 1 : 0;
    });
}

extern "C" void tqex_numeric_order_rank_destroy(tqex_numeric_order_rank *rank) {
    delete rank;
}
