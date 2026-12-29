// SPDX-License-Identifier: Apache-2.0
// RAII ABI bridge for compressed-domain weighted extraction over resident
// LOCAL_DICT VARCHAR columns (single-shot and streaming chunked modes) and
// dictionary-coded VARCHAR_DICT_REF / VARCHAR_DICT_TRANSIENT columns.
// Strict -std=c++11; SC-12 pure (ZERO executor/ or optimizer/ includes).
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/engine_loader.hpp"
#include "tenzza_storage_api.h"

#include <cstdint>

namespace duckdb {
namespace tenzza {

// RAII owner for opaque handles returned by tenzza_storage_local_dict_weights_prepare.
// Always invokes destroy(handle_) whenever handle_ != nullptr (even when out_rows == 0,
// which allocates a non-null handle on the Metal backend).
class ScopedLocalDictWeightsHandle {
public:
    ScopedLocalDictWeightsHandle() : api_(nullptr), handle_(nullptr) {}
    ScopedLocalDictWeightsHandle(const TenzzaLocalDictWeightsAPI *api, void *handle)
        : api_(api), handle_(handle) {}

    ~ScopedLocalDictWeightsHandle() noexcept { Reset(); }

    ScopedLocalDictWeightsHandle(ScopedLocalDictWeightsHandle &&other) noexcept
        : api_(other.api_), handle_(other.handle_) {
        other.api_ = nullptr;
        other.handle_ = nullptr;
    }

    ScopedLocalDictWeightsHandle &operator=(ScopedLocalDictWeightsHandle &&other) noexcept {
        if (this != &other) {
            Reset();
            api_ = other.api_;
            handle_ = other.handle_;
            other.api_ = nullptr;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ScopedLocalDictWeightsHandle(const ScopedLocalDictWeightsHandle &) = delete;
    ScopedLocalDictWeightsHandle &operator=(const ScopedLocalDictWeightsHandle &) = delete;

    void Reset() noexcept {
        if (handle_ != nullptr && api_ != nullptr && api_->destroy != nullptr) {
            api_->destroy(handle_);
        }
        handle_ = nullptr;
        api_ = nullptr;
    }

    void *Get() const { return handle_; }
    const TenzzaLocalDictWeightsAPI *Api() const { return api_; }
    explicit operator bool() const { return handle_ != nullptr && api_ != nullptr; }

private:
    const TenzzaLocalDictWeightsAPI *api_;
    void *handle_;
};

// Materialized compressed-domain chunk: unique VARCHAR entries + positive BIGINT weights.
struct WeightedDomainChunk {
    DeviceColumn values;
    DeviceColumn weights;
    uint64_t row_count;
    bool has_nulls;

    WeightedDomainChunk() : row_count(0ULL), has_nulls(false) {}
};

// Prepares a resident LOCAL_DICT VARCHAR_NATIVE_REF column for weighted domain extraction.
// When `allow_streaming` is true, requests streaming chunked extraction capped at
// `stream_chunk_bytes` (default 384 MiB) when full flat materialization exceeds headroom.
bool PrepareLocalDictWeightsOnGpu(const DeviceColumn &src_col,
                                  const uint64_t *d_filter_bitmask_or_null,
                                  uint64_t row_count,
                                  uint64_t max_entries_cap,
                                  bool allow_streaming,
                                  uint64_t stream_chunk_bytes,
                                  TenzzaLocalDictWeightsPlan &plan_out,
                                  ScopedLocalDictWeightsHandle &handle_out,
                                  int32_t device_id);

// Materializes a single-shot prepared LOCAL_DICT weighted domain (plan._pad[0] == 0).
// Defensively populates d_varchar_offsets[out_rows] = out_bytes for cross-backend parity.
bool MaterializeLocalDictWeightsSingleShotOnGpu(const ScopedLocalDictWeightsHandle &handle,
                                                const TenzzaLocalDictWeightsPlan &plan,
                                                const LogicalType &logical_type,
                                                int32_t device_id,
                                                WeightedDomainChunk &out);

// Queries and materializes the next streaming chunk (plan._pad[0] == 1).
// Returns 0 with `out` populated, 1 at EOF, or <0 on error.
int32_t NextLocalDictWeightsStreamChunkOnGpu(const ScopedLocalDictWeightsHandle &handle,
                                             const LogicalType &logical_type,
                                             int32_t device_id,
                                             WeightedDomainChunk &out);

// Extracts weighted domain (unique VARCHAR values + BIGINT weights) for a dictionary-coded
// VARCHAR_DICT_REF or VARCHAR_DICT_TRANSIENT column via GPU U32 code COUNT(*) histogram
// (M <= max_dict_card and effective_rows > 4 * M).
bool ExtractDictCodedWeightedDomainOnGpu(const DeviceColumn &src_col,
                                         const uint64_t *d_filter_bitmask_or_null,
                                         uint64_t effective_rows,
                                         uint32_t max_dict_card,
                                         int32_t device_id,
                                         WeightedDomainChunk &out);

} // namespace tenzza
} // namespace duckdb
