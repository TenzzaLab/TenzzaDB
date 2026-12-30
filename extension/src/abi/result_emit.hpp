// SPDX-License-Identifier: Apache-2.0
// Fast Pinned D2H DataChunk result materialization using tenzza_memcpy_d2h_pinned_batch
// and SC-18c capped direct DuckDB DictionaryVector emission cursor, with cooperative
// cancellation checkpoints and automatic fallback to DownloadTableToCollection for tiny
// (<4096 rows), masked, StoreRef, or nested result tables.
// Strict -std=c++11; ZERO executor/ or optimizer/ includes.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/gpu_morsel.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class ColumnDataCollection;

namespace tenzza {

// SC-18c Direct DuckDB DictionaryVector Result Emission Cursor (defined in abi/result_emit.cpp)
struct DictVectorEmitTelemetry {
    uint64_t dict_vector_cols_emitted, dict_vector_overcap_fallbacks;
    DictVectorEmitTelemetry() : dict_vector_cols_emitted(0ULL), dict_vector_overcap_fallbacks(0ULL) {}
};

class ScopedDictVectorEmitObserver {
public:
    explicit ScopedDictVectorEmitObserver(DictVectorEmitTelemetry *target);
    ~ScopedDictVectorEmitObserver();
    ScopedDictVectorEmitObserver(const ScopedDictVectorEmitObserver &) = delete;
    ScopedDictVectorEmitObserver &operator=(const ScopedDictVectorEmitObserver &) = delete;
private:
    DictVectorEmitTelemetry *prev_;
};

struct DirectDictColumnCache {
    bool is_dict_emitted, needs_null_slot;
    uint32_t dict_cardinality, dict_size, null_slot;
    std::string dict_id;
    unique_ptr<Vector> dict_vec;
    std::vector<uint32_t> slab_codes;
    DirectDictColumnCache()
        : is_dict_emitted(false), needs_null_slot(false), dict_cardinality(0u), dict_size(0u), null_slot(0u) {}
    DirectDictColumnCache(DirectDictColumnCache &&) noexcept = default;
    DirectDictColumnCache &operator=(DirectDictColumnCache &&) noexcept = default;
    DirectDictColumnCache(const DirectDictColumnCache &) = delete;
    DirectDictColumnCache &operator=(const DirectDictColumnCache &) = delete;
};

struct DirectResultEmitCursor {
    bool active, use_fast_pinned;
    DeviceId device_id;
    uint64_t cancel_token_handle, total_rows, slab_base_row, slab_row_count, slab_local_pos, fallback_row_pos;
    uint32_t chunk_counter;
    DeviceTable table;
    std::vector<DeviceColumn> materialized_overrides;
    std::vector<uint8_t> has_override;
    vector<LogicalType> out_types;
    std::vector<DirectDictColumnCache> dict_caches;
    std::vector<HostColumnSlab> slabs;
    DirectResultEmitCursor()
        : active(false), use_fast_pinned(false), device_id(kDefaultDeviceId), cancel_token_handle(0ULL),
          total_rows(0ULL), slab_base_row(0ULL), slab_row_count(0ULL), slab_local_pos(0ULL),
          fallback_row_pos(0ULL), chunk_counter(0u) {}
    DirectResultEmitCursor(DirectResultEmitCursor &&) noexcept = default;
    DirectResultEmitCursor &operator=(DirectResultEmitCursor &&) noexcept = default;
    DirectResultEmitCursor(const DirectResultEmitCursor &) = delete;
    DirectResultEmitCursor &operator=(const DirectResultEmitCursor &) = delete;
    void Reset() { *this = DirectResultEmitCursor(); }
};

void InitializeDirectResultEmitCursor(ClientContext &ctx, DeviceTable &&table, DeviceId device_id,
                                      uint64_t cancel_token_handle, const vector<LogicalType> &out_types,
                                      DirectResultEmitCursor &cursor_out, DictVectorEmitTelemetry *telemetry_opt = nullptr);
bool EmitDeviceTableMorselToDataChunk(ClientContext &ctx, DirectResultEmitCursor &cursor, DataChunk &out_chunk);

class ScopedDirectEmitCursorTarget {
public:
    ScopedDirectEmitCursorTarget(DirectResultEmitCursor *cursor_target, bool *active_flag);
    ~ScopedDirectEmitCursorTarget();
    ScopedDirectEmitCursorTarget(const ScopedDirectEmitCursorTarget &) = delete;
    ScopedDirectEmitCursorTarget &operator=(const ScopedDirectEmitCursorTarget &) = delete;
private:
    DirectResultEmitCursor *prev_cursor_;
    bool *prev_active_;
};

// Transfers a GPU DeviceTable into a DuckDB ColumnDataCollection, accelerating large
// (>= 4096 rows) flat fixed-width and VARCHAR tables via tenzza_memcpy_d2h_pinned_batch
// and checking cancel_token_handle cooperatively between slabs/chunks.
void FastDownloadTableToCollection(ClientContext &ctx,
                                   const DeviceTable &src,
                                   int32_t device_id,
                                   uint64_t cancel_token_handle,
                                   ColumnDataCollection &out_collection);

} // namespace tenzza
} // namespace duckdb
