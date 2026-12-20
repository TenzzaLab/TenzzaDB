// SPDX-License-Identifier: Apache-2.0
// Host/device-safe zero-copy DeviceColumn & DeviceTable containers.
// Shares resident compressed GPU column references or flat ScratchArenaPool/owned buffers.
// NEVER includes prim_compat.hpp (safe for host C++20/C++23 TUs).
#pragma once

#include "tenzza_primitives_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tenzza::runtime::table {

inline size_t DTypeByteWidth(TenzzaDType dtype) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 8u;
    case TENZZA_DTYPE_I128:
        return 16u;
    case TENZZA_DTYPE_VARCHAR:
    default:
        return 0u;
    }
}

// Non-owning or ref-counted device buffer handle (out-of-lock release via custom deleter).
struct DeviceBuffer {
    void *ptr = nullptr;
    size_t bytes = 0u;
    std::shared_ptr<void> owner;

    static DeviceBuffer Borrowed(void *p, size_t n) {
        DeviceBuffer b;
        b.ptr = p;
        b.bytes = n;
        return b;
    }

    static DeviceBuffer Owned(std::shared_ptr<void> handle, size_t n) {
        DeviceBuffer b;
        b.ptr = handle.get();
        b.bytes = n;
        b.owner = std::move(handle);
        return b;
    }

    bool empty() const { return ptr == nullptr || bytes == 0u; }
};

struct DeviceColumn {
    std::string name;
    TenzzaDType dtype = TENZZA_DTYPE_I64;
    TenzzaColumnStorageKind storage_kind = TENZZA_STORAGE_FLAT;
    uint64_t row_count = 0u;
    uint64_t byte_count = 0u;
    bool has_nulls = false;

    // Flat device storage buffers (borrowed from ScratchArenaPool or ref-counted owned).
    DeviceBuffer data;
    DeviceBuffer offsets;
    DeviceBuffer lengths;
    DeviceBuffer valid_bits;

    // Zero-copy resident column store reference (when storage_kind != TENZZA_STORAGE_FLAT).
    uint64_t ref_table_hash = 0u;
    uint64_t ref_table_rows = 0u;
    uint32_t ref_col_idx = 0xFFFFFFFFu;
    std::shared_ptr<const void> resident_pin;

    TenzzaColumnView ToView() const {
        TenzzaColumnView v{};
        v.d_data = data.ptr;
        v.d_offs = static_cast<uint32_t *>(offsets.ptr);
        v.d_lens = static_cast<uint32_t *>(lengths.ptr);
        v.d_valid_bits = static_cast<uint64_t *>(valid_bits.ptr);
        v.row_count = row_count;
        v.byte_count = byte_count;
        v.dtype = static_cast<int32_t>(dtype);
        v.storage_kind = static_cast<int32_t>(storage_kind);
        v.has_nulls = has_nulls ? 1u : 0u;
        v.store_table_hash = ref_table_hash;
        v.store_table_rows = ref_table_rows;
        v.store_col_idx = ref_col_idx;
        return v;
    }
};

struct DeviceTable {
    uint64_t row_count = 0u;
    std::vector<DeviceColumn> columns;

    void AddColumn(DeviceColumn col) {
        if (columns.empty()) {
            row_count = col.row_count;
        }
        columns.push_back(std::move(col));
    }

    size_t ColumnCount() const { return columns.size(); }

    void FillViews(std::vector<TenzzaColumnView> &out) const {
        out.clear();
        out.reserve(columns.size());
        for (const auto &c : columns) {
            out.push_back(c.ToView());
        }
    }
};

} // namespace tenzza::runtime::table
