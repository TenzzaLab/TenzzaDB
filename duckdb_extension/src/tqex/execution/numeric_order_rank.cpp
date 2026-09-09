// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/numeric_order_rank.hpp"

#include "duckdb/common/dl.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include <array>
#include <memory>
#include <utility>

namespace duckdb {
namespace tqex {

static_assert(sizeof(tqex_numeric_order_rank_metadata) == 64,
              "numeric order rank v1 metadata size differs");

namespace {

struct NumericOrderRankFunctions {
    decltype(&tqex_numeric_order_rank_estimate) estimate = nullptr;
    decltype(&tqex_numeric_order_rank_create) create = nullptr;
    decltype(&tqex_numeric_order_rank_get_metadata) metadata = nullptr;
    decltype(&tqex_numeric_order_rank_matches_batch) matches = nullptr;
    decltype(&tqex_numeric_order_rank_destroy) destroy = nullptr;

    bool Load(void *handle, string &error) {
        const auto version = reinterpret_cast<decltype(&tqex_numeric_order_rank_c_api_version)>(
            dlsym(handle, "tqex_numeric_order_rank_c_api_version"));
        estimate = reinterpret_cast<decltype(estimate)>(dlsym(handle, "tqex_numeric_order_rank_estimate"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_numeric_order_rank_create"));
        metadata = reinterpret_cast<decltype(metadata)>(dlsym(handle, "tqex_numeric_order_rank_get_metadata"));
        matches = reinterpret_cast<decltype(matches)>(dlsym(handle, "tqex_numeric_order_rank_matches_batch"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_numeric_order_rank_destroy"));
        // Do not build unused sidecars when an older library lacks the consumer.
        const auto consumer = dlsym(handle, "tqex_multi_key_count_once_export_ordered_with_numeric_ranks");
        if (!version || version() != TQEX_NUMERIC_ORDER_RANK_C_API_VERSION ||
            !estimate || !create || !metadata || !matches || !destroy || !consumer) {
            error = "NUMERIC_RANK_CAPABILITY_UNAVAILABLE";
            return false;
        }
        return true;
    }
};

bool ValidEstimate(int64_t rows, int32_t scalar_type, int64_t owned, int64_t build) {
    return rows >= 0 && rows <= TQEX_NUMERIC_ORDER_RANK_MAX_ROWS &&
           (scalar_type == TQEX_BATCH_SCALAR_INT32 || scalar_type == TQEX_BATCH_SCALAR_INT64) &&
           owned == rows * 4 && build == 65536 + rows * 128;
}

} // namespace

NativeNumericOrderRankProgram::NativeNumericOrderRankProgram(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_numeric_order_rank *state_p,
    decltype(&tqex_numeric_order_rank_matches_batch) matches_p,
    decltype(&tqex_numeric_order_rank_destroy) destroy_p,
    const tqex_numeric_order_rank_metadata &metadata_p)
    : backend(std::move(backend_p)), state(state_p), matches(matches_p),
      destroy(destroy_p), metadata(metadata_p) {}

NativeNumericOrderRankProgram::~NativeNumericOrderRankProgram() {
    destroy(state);
}

int64_t NativeNumericOrderRankProgram::ReservedBytes() const {
    return metadata.owned_tensor_bytes;
}

const tqex_numeric_order_rank_metadata &NativeNumericOrderRankProgram::Metadata() const {
    return metadata;
}

bool NativeNumericOrderRankProgram::Matches(const tqex_batch_state *batch, int32_t source_slot) const {
    std::array<char, 256> error {};
    int32_t result = 0;
    if (matches(state, batch, source_slot, &result, error.data(), error.size()) != 0 ||
        (result != 0 && result != 1)) {
        throw ExecutorException("NUMERIC_RANK_MATCH_FAILED: " + string(error.data()));
    }
    return result != 0;
}

bool NativeAggregateBackend::TryEstimateNumericOrderRank(
    int64_t row_count, int32_t scalar_type, int64_t &owned_bytes,
    int64_t &build_estimated_bytes, string &error) const {
    owned_bytes = 0;
    build_estimated_bytes = 0;
    error.clear();
    NumericOrderRankFunctions functions;
    if (!functions.Load(handle, error)) {
        return false;
    }
    std::array<char, 256> message {};
    int64_t owned = 0;
    int64_t build = 0;
    if (functions.estimate(row_count, scalar_type, &owned, &build,
                           message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "NUMERIC_RANK_ESTIMATE_FAILED";
        return false;
    }
    if (!ValidEstimate(row_count, scalar_type, owned, build)) {
        error = "NUMERIC_RANK_INVALID_ESTIMATE";
        return false;
    }
    owned_bytes = owned;
    build_estimated_bytes = build;
    return true;
}

shared_ptr<NativeNumericOrderRankProgram> NativeAggregateBackend::TryCreateNumericOrderRank(
    const tqex_batch_state *batch, int32_t source_slot, int64_t owned_budget,
    int64_t build_estimated_budget, string &error) {
    error.clear();
    NumericOrderRankFunctions functions;
    if (!functions.Load(handle, error)) {
        return nullptr;
    }
    if (!batch || !batch_row_count || source_slot < 0) {
        error = "NUMERIC_RANK_INVALID_SOURCE";
        return nullptr;
    }
    std::array<char, 256> message {};
    tqex_numeric_order_rank *raw = nullptr;
    const auto status = functions.create(batch, source_slot, owned_budget,
        build_estimated_budget, &raw, message.data(), message.size());
    std::unique_ptr<tqex_numeric_order_rank, decltype(functions.destroy)> guard(raw, functions.destroy);
    if (status != 0 || !raw) {
        error = message[0] ? string(message.data()) : "NUMERIC_RANK_CREATE_FAILED";
        return nullptr;
    }
    tqex_numeric_order_rank_metadata metadata {};
    if (functions.metadata(raw, &metadata, sizeof(metadata), message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "NUMERIC_RANK_METADATA_FAILED";
        return nullptr;
    }
    if (metadata.struct_size != sizeof(metadata) ||
        metadata.abi_version != TQEX_NUMERIC_ORDER_RANK_C_API_VERSION ||
        metadata.semantics != TQEX_NUMERIC_ORDER_RANK_SEMANTICS_SIGNED_EXACT_ASC_V1 ||
        metadata.reserved != 0 || metadata.device_index != device_index ||
        metadata.row_count != batch_row_count(batch) ||
        !ValidEstimate(metadata.row_count, metadata.source_scalar_type,
                       metadata.owned_tensor_bytes, metadata.build_estimated_tensor_bytes) ||
        metadata.cardinality < 0 || metadata.cardinality > metadata.row_count ||
        metadata.source_logical_bytes != metadata.row_count *
            (metadata.source_scalar_type == TQEX_BATCH_SCALAR_INT32 ? 5 : 9) ||
        metadata.owned_tensor_bytes > owned_budget ||
        metadata.build_estimated_tensor_bytes > build_estimated_budget) {
        error = "NUMERIC_RANK_INVALID_METADATA";
        return nullptr;
    }
    int32_t matches = 0;
    if (functions.matches(raw, batch, source_slot, &matches, message.data(), message.size()) != 0 ||
        matches != 1) {
        error = message[0] ? string(message.data()) : "NUMERIC_RANK_SOURCE_MISMATCH";
        return nullptr;
    }
    auto program = make_shared_ptr<NativeNumericOrderRankProgram>(
        shared_from_this(), raw, functions.matches, functions.destroy, metadata);
    guard.release();
    return program;
}

} // namespace tqex
} // namespace duckdb
