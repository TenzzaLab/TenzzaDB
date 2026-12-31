// SPDX-License-Identifier: Apache-2.0
// Fast Pinned D2H DataChunk result materialization using tenzza_memcpy_d2h_pinned_batch,
// polymorphic per-column SC-18c capped direct DuckDB DictionaryVector emission cursor,
// and lazy 64K-slab streaming over filter_bitmask / StoreRef / DeferredLineage tables.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes.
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
#include <utility>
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

enum class ResultEmitColumnMode : uint8_t {
    FLAT_PINNED = 0,
    DICT_TRANSIENT = 1,
    DICT_STORE_REF = 2,
    SLAB_MATERIALIZE = 3,
    SQLNULL = 4,
    NATIVE_NESTED = 5,
    FALLBACK_DIRECT = 6
};

struct DirectDictColumnCache {
    bool is_dict_emitted, needs_null_slot;
    uint32_t dict_cardinality, dict_size, null_slot;
    std::string dict_id;
    unique_ptr<Vector> dict_vec;
    std::vector<uint32_t> slab_codes;
    DeviceColumn prelifted_slab0;
    DirectDictColumnCache()
        : is_dict_emitted(false), needs_null_slot(false), dict_cardinality(0u), dict_size(0u), null_slot(0u) {}
    DirectDictColumnCache(DirectDictColumnCache &&) noexcept = default;
    DirectDictColumnCache &operator=(DirectDictColumnCache &&) noexcept = default;
    DirectDictColumnCache(const DirectDictColumnCache &) = delete;
    DirectDictColumnCache &operator=(const DirectDictColumnCache &) = delete;
};

// Move-only RAII guard pinning resident GpuColumnStore StoreRef columns across lazy
// 64K-slab DirectResultEmitCursor pulls (unpins deterministically on EOF, Reset, or destruction).
class DirectEmitStorePinGuard {
public:
    DirectEmitStorePinGuard();
    ~DirectEmitStorePinGuard() noexcept;
    DirectEmitStorePinGuard(DirectEmitStorePinGuard &&other) noexcept;
    DirectEmitStorePinGuard &operator=(DirectEmitStorePinGuard &&other) noexcept;
    DirectEmitStorePinGuard(const DirectEmitStorePinGuard &) = delete;
    DirectEmitStorePinGuard &operator=(const DirectEmitStorePinGuard &) = delete;

    void PinTableStoreRefs(const DeviceTable &table);
    void Reset() noexcept;

private:
    std::vector<std::pair<uint64_t, uint32_t>> pinned_cols_;
};

struct DirectResultEmitCursor {
    bool active, use_fast_pinned, has_filter_ids;
    DeviceId device_id;
    uint64_t cancel_token_handle, total_rows, slab_base_row, slab_row_count, slab_local_pos, fallback_row_pos;
    uint32_t chunk_counter;
    // Declared BEFORE table/dict_caches so destruction releases GPU buffers prior to unpinning StoreRefs.
    DirectEmitStorePinGuard store_pin_guard;
    DeviceTable table;
    DeviceBuffer filter_row_ids;
    std::vector<ResultEmitColumnMode> col_modes;
    vector<idx_t> slab_mat_cols;
    vector<LogicalType> out_types;
    std::vector<DirectDictColumnCache> dict_caches;
    std::vector<HostColumnSlab> slabs;
    DirectResultEmitCursor()
        : active(false), use_fast_pinned(false), has_filter_ids(false), device_id(kDefaultDeviceId),
          cancel_token_handle(0ULL), total_rows(0ULL), slab_base_row(0ULL), slab_row_count(0ULL),
          slab_local_pos(0ULL), fallback_row_pos(0ULL), chunk_counter(0u) {}
    DirectResultEmitCursor(DirectResultEmitCursor &&) noexcept = default;
    DirectResultEmitCursor &operator=(DirectResultEmitCursor &&) noexcept = default;
    DirectResultEmitCursor(const DirectResultEmitCursor &) = delete;
    DirectResultEmitCursor &operator=(const DirectResultEmitCursor &) = delete;
    void Reset() {
        active = false;
        use_fast_pinned = false;
        has_filter_ids = false;
        device_id = kDefaultDeviceId;
        cancel_token_handle = 0ULL;
        total_rows = 0ULL;
        slab_base_row = 0ULL;
        slab_row_count = 0ULL;
        slab_local_pos = 0ULL;
        fallback_row_pos = 0ULL;
        chunk_counter = 0u;
        slabs.clear();
        dict_caches.clear();
        out_types.clear();
        slab_mat_cols.clear();
        col_modes.clear();
        filter_row_ids.Reset();
        table = DeviceTable();
        store_pin_guard.Reset();
    }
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

// Transfers a GPU DeviceTable into a DuckDB ColumnDataCollection (or hands off a live
// streaming DirectResultEmitCursor when ScopedDirectEmitCursorTarget is active),
// streaming 64K-row slabs over flat, StoreRef, DeferredLineage, and filtered tables.
void FastDownloadTableToCollection(ClientContext &ctx,
                                   const DeviceTable &src,
                                   int32_t device_id,
                                   uint64_t cancel_token_handle,
                                   ColumnDataCollection &out_collection);

} // namespace tenzza
} // namespace duckdb
