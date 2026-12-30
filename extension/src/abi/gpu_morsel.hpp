// SPDX-License-Identifier: Apache-2.0
// Phase-4 multi-GPU ready morsel data structures & per-query stream-scoped RAII
// device buffer (`StreamScopedDeviceBuf`, `ColumnSlice`, `GpuMorsel`).
// Strict -std=c++11; ZERO includes of optimizer/; ZERO global mutable statics.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_types.h"

#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

// Phase-4 multi-GPU device identifier slot (single-GPU execution uses 0).
typedef int32_t DeviceId;
static const DeviceId kDefaultDeviceId = 0;

// Move-only extension-side stream-safe RAII wrapper over `DeviceBuffer`.
// Synchronizes strictly its bound query stream-ring slot prior to releasing VRAM
// (zero default-stream or whole-device stalls).
class StreamScopedDeviceBuf {
public:
    StreamScopedDeviceBuf()
        : buf_(),
          stream_ring_handle_(0ULL),
          stream_slot_(0u),
          cancel_token_handle_(0ULL),
          device_id_(kDefaultDeviceId) {}

    StreamScopedDeviceBuf(DeviceBuffer &&buf_p,
                          uint64_t ring_handle_p,
                          uint32_t slot_p,
                          uint64_t cancel_token_p,
                          DeviceId device_id_p)
        : buf_(std::move(buf_p)),
          stream_ring_handle_(ring_handle_p),
          stream_slot_(slot_p),
          cancel_token_handle_(cancel_token_p),
          device_id_(device_id_p) {}

    ~StreamScopedDeviceBuf() {
        ReleaseAsync();
    }

    StreamScopedDeviceBuf(const StreamScopedDeviceBuf &) = delete;
    StreamScopedDeviceBuf &operator=(const StreamScopedDeviceBuf &) = delete;

    StreamScopedDeviceBuf(StreamScopedDeviceBuf &&other) noexcept
        : buf_(std::move(other.buf_)),
          stream_ring_handle_(other.stream_ring_handle_),
          stream_slot_(other.stream_slot_),
          cancel_token_handle_(other.cancel_token_handle_),
          device_id_(other.device_id_) {
        other.stream_ring_handle_ = 0ULL;
        other.stream_slot_ = 0u;
        other.cancel_token_handle_ = 0ULL;
        other.device_id_ = kDefaultDeviceId;
    }

    StreamScopedDeviceBuf &operator=(StreamScopedDeviceBuf &&other) noexcept {
        if (this != &other) {
            ReleaseAsync();
            buf_ = std::move(other.buf_);
            stream_ring_handle_ = other.stream_ring_handle_;
            stream_slot_ = other.stream_slot_;
            cancel_token_handle_ = other.cancel_token_handle_;
            device_id_ = other.device_id_;
            other.stream_ring_handle_ = 0ULL;
            other.stream_slot_ = 0u;
            other.cancel_token_handle_ = 0ULL;
            other.device_id_ = kDefaultDeviceId;
        }
        return *this;
    }

    // Rebinds the stream-ring slot; if a live buffer is already bound to a different
    // ring or slot, synchronizes the previous slot first to prevent async UAF.
    void BindStreamRing(uint64_t ring_handle, uint32_t slot, uint64_t cancel_token = 0ULL) {
        if (stream_ring_handle_ != 0ULL && !buf_.Empty() &&
            (stream_ring_handle_ != ring_handle || stream_slot_ != slot) &&
            IsPrimitivesEngineLoadedNow()) {
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            if (papi.stream_ring_record_and_wait != nullptr) {
                (void)papi.stream_ring_record_and_wait(stream_ring_handle_, stream_slot_,
                                                       cancel_token_handle_);
            }
        }
        stream_ring_handle_ = ring_handle;
        stream_slot_ = slot;
        cancel_token_handle_ = cancel_token;
    }

    // Synchronizes the currently bound stream slot and resets `buf_` WITHOUT detaching
    // `stream_ring_handle_`, `stream_slot_`, or `cancel_token_handle_` (reuse-safe).
    void SyncAndResetBuffer() noexcept {
        if (stream_ring_handle_ != 0ULL && !buf_.Empty() && IsPrimitivesEngineLoadedNow()) {
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            if (papi.stream_ring_record_and_wait != nullptr) {
                (void)papi.stream_ring_record_and_wait(stream_ring_handle_, stream_slot_,
                                                       cancel_token_handle_);
            }
        }
        buf_.Reset();
    }

    // Synchronizes this query's bound stream-ring slot, frees the buffer, and detaches
    // the ring handle (used on destruction, move-assignment, and abort drain).
    void ReleaseAsync() noexcept {
        SyncAndResetBuffer();
        stream_ring_handle_ = 0ULL;
        stream_slot_ = 0u;
        cancel_token_handle_ = 0ULL;
    }

    bool Valid() const { return !buf_.Empty(); }
    bool Empty() const { return buf_.Empty(); }
    void *Data() const { return buf_.Data(); }

    template <typename T>
    T *As() const {
        return buf_.As<T>();
    }

    uint64_t SizeBytes() const { return buf_.SizeBytes(); }
    DeviceId GetDeviceId() const { return device_id_; }
    uint64_t CancelTokenHandle() const { return cancel_token_handle_; }

    DeviceBuffer &Buffer() { return buf_; }
    const DeviceBuffer &Buffer() const { return buf_; }

private:
    DeviceBuffer buf_;
    uint64_t stream_ring_handle_;
    uint32_t stream_slot_;
    uint64_t cancel_token_handle_;
    DeviceId device_id_;
};

// Zero-copy slice view over a `DeviceColumn` preserving compressed/dictionary storage
// kinds (`FIXED_COMP_REF`, `VARCHAR_NATIVE_REF`, `VARCHAR_DICT_REF`,
// `VARCHAR_DICT_TRANSIENT`, or `FLAT`).
struct ColumnSlice {
    DeviceColumn column;
    uint64_t row_offset;
    uint64_t row_count;
    DeviceId device_id;

    ColumnSlice() : column(), row_offset(0ULL), row_count(0ULL), device_id(kDefaultDeviceId) {}

    ColumnSlice(ColumnSlice &&other) noexcept
        : column(std::move(other.column)),
          row_offset(other.row_offset),
          row_count(other.row_count),
          device_id(other.device_id) {
        other.row_offset = 0ULL;
        other.row_count = 0ULL;
        other.device_id = kDefaultDeviceId;
    }

    ColumnSlice &operator=(ColumnSlice &&other) noexcept {
        if (this != &other) {
            column = std::move(other.column);
            row_offset = other.row_offset;
            row_count = other.row_count;
            device_id = other.device_id;
            other.row_offset = 0ULL;
            other.row_count = 0ULL;
            other.device_id = kDefaultDeviceId;
        }
        return *this;
    }

    ColumnSlice(const ColumnSlice &) = delete;
    ColumnSlice &operator=(const ColumnSlice &) = delete;

    bool IsFlat() const { return column.IsFlat(); }
};

// Streaming GPU execution morsel bound to a specific `DeviceId` and per-query stream slot.
struct GpuMorsel {
    uint64_t morsel_id;
    DeviceId device_id;
    TenzzaStream stream;
    uint32_t stream_slot;
    uint64_t row_offset;
    uint64_t row_count;
    bool is_single_resident_morsel;
    std::vector<ColumnSlice> columns;
    vector<ColumnBinding> bindings;
    StreamScopedDeviceBuf row_ids;
    StreamScopedDeviceBuf filter_bitmask;
    bool has_row_ids;
    bool has_filter_bitmask;
    uint64_t surviving_rows;

    GpuMorsel()
        : morsel_id(0ULL),
          device_id(kDefaultDeviceId),
          stream(nullptr),
          stream_slot(0u),
          row_offset(0ULL),
          row_count(0ULL),
          is_single_resident_morsel(false),
          has_row_ids(false),
          has_filter_bitmask(false),
          surviving_rows(0ULL) {}

    GpuMorsel(GpuMorsel &&other) noexcept
        : morsel_id(other.morsel_id),
          device_id(other.device_id),
          stream(other.stream),
          stream_slot(other.stream_slot),
          row_offset(other.row_offset),
          row_count(other.row_count),
          is_single_resident_morsel(other.is_single_resident_morsel),
          columns(std::move(other.columns)),
          bindings(std::move(other.bindings)),
          row_ids(std::move(other.row_ids)),
          filter_bitmask(std::move(other.filter_bitmask)),
          has_row_ids(other.has_row_ids),
          has_filter_bitmask(other.has_filter_bitmask),
          surviving_rows(other.surviving_rows) {
        other.morsel_id = 0ULL;
        other.stream = nullptr;
        other.row_count = 0ULL;
        other.has_row_ids = false;
        other.has_filter_bitmask = false;
        other.surviving_rows = 0ULL;
    }

    GpuMorsel &operator=(GpuMorsel &&other) noexcept {
        if (this != &other) {
            row_ids.ReleaseAsync();
            filter_bitmask.ReleaseAsync();
            has_row_ids = false;
            has_filter_bitmask = false;
            morsel_id = other.morsel_id;
            device_id = other.device_id;
            stream = other.stream;
            stream_slot = other.stream_slot;
            row_offset = other.row_offset;
            row_count = other.row_count;
            is_single_resident_morsel = other.is_single_resident_morsel;
            columns = std::move(other.columns);
            bindings = std::move(other.bindings);
            row_ids = std::move(other.row_ids);
            filter_bitmask = std::move(other.filter_bitmask);
            has_row_ids = other.has_row_ids;
            has_filter_bitmask = other.has_filter_bitmask;
            surviving_rows = other.surviving_rows;
            other.morsel_id = 0ULL;
            other.stream = nullptr;
            other.row_count = 0ULL;
            other.has_row_ids = false;
            other.has_filter_bitmask = false;
            other.surviving_rows = 0ULL;
        }
        return *this;
    }

    GpuMorsel(const GpuMorsel &) = delete;
    GpuMorsel &operator=(const GpuMorsel &) = delete;

    void BindStreamRing(uint64_t ring_handle, uint32_t slot, uint64_t cancel_token = 0ULL) {
        stream_slot = slot;
        row_ids.BindStreamRing(ring_handle, slot, cancel_token);
        filter_bitmask.BindStreamRing(ring_handle, slot, cancel_token);
    }
};

// Converts a `GpuMorsel` into an owned `DeviceTable` on `device_id`, preserving filter
// bitmasks or compacting via surviving row IDs when only row IDs are present.
inline DeviceTable ConvertMorselToDeviceTable(GpuMorsel &&morsel,
                                              DeviceId device_id,
                                              const vector<ColumnBinding> *fallback_bindings) {
    const int32_t dev = static_cast<int32_t>(device_id);
    DeviceTable tbl;
    tbl.device_id = dev;
    tbl.bindings = (!morsel.bindings.empty() || !fallback_bindings)
                       ? std::move(morsel.bindings)
                       : *fallback_bindings;
    tbl.columns.reserve(morsel.columns.size());
    if ((morsel.has_filter_bitmask || morsel.has_row_ids) && morsel.surviving_rows == 0ULL) {
        tbl.row_count = 0ULL;
        for (size_t c = 0u; c < morsel.columns.size(); ++c) {
            const DeviceColumn &src = morsel.columns[c].column;
            tbl.columns.push_back(
                AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, dev));
        }
        return tbl;
    }
    tbl.row_count = morsel.row_count;
    for (size_t c = 0u; c < morsel.columns.size(); ++c) {
        tbl.columns.push_back(std::move(morsel.columns[c].column));
    }
    if (morsel.has_filter_bitmask && !morsel.filter_bitmask.Empty()) {
        tbl.has_filter_bitmask = true;
        tbl.filter_bitmask = morsel.filter_bitmask.Buffer().Share();
        if (morsel.surviving_rows <= morsel.row_count) {
            tbl.has_filter_surviving_count = true;
            tbl.filter_surviving_count = morsel.surviving_rows;
        }
        if (morsel.has_row_ids && !morsel.row_ids.Empty()) {
            tbl.filter_surviving_row_ids = morsel.row_ids.Buffer().Share();
        }
    } else if (morsel.has_row_ids && !morsel.row_ids.Empty()) {
        DeviceTable compacted;
        compacted.row_count = morsel.surviving_rows;
        compacted.device_id = dev;
        compacted.bindings = std::move(tbl.bindings);
        compacted.columns.reserve(tbl.columns.size());
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            compacted.columns.push_back(GatherColumn(
                tbl.columns[c], morsel.row_ids.As<int32_t>(), morsel.surviving_rows, false, dev));
        }
        return compacted;
    }
    return tbl;
}

} // namespace tenzza
} // namespace duckdb
