// SPDX-License-Identifier: Apache-2.0
// Host/device-safe zero-copy TcrColumn & TcrTable containers.
// Shares resident compressed GPU column references or flat ScratchArenaPool/owned buffers.
// NEVER includes tcr_prim_compat.hpp (safe for host C++20/C++23 TUs).
#pragma once

#include "include/tqex_tcr_primitives_c_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tqex_tcr {

inline size_t TcrDTypeByteWidth(TqexTcrDType dtype) {
    switch (dtype) {
    case TQEX_TCR_I8:
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL:
        return 1u;
    case TQEX_TCR_I16:
    case TQEX_TCR_U16:
        return 2u;
    case TQEX_TCR_I32:
    case TQEX_TCR_U32:
    case TQEX_TCR_F32:
        return 4u;
    case TQEX_TCR_I64:
    case TQEX_TCR_U64:
    case TQEX_TCR_F64:
        return 8u;
    case TQEX_TCR_I128:
        return 16u;
    case TQEX_TCR_VARCHAR:
    default:
        return 0u;
    }
}

// Non-owning or ref-counted device buffer handle (out-of-lock release via custom deleter).
struct TcrBuffer {
    void *ptr = nullptr;
    size_t bytes = 0u;
    std::shared_ptr<void> owner;

    static TcrBuffer Borrowed(void *p, size_t n) {
        TcrBuffer b;
        b.ptr = p;
        b.bytes = n;
        return b;
    }

    static TcrBuffer Owned(std::shared_ptr<void> handle, size_t n) {
        TcrBuffer b;
        b.ptr = handle.get();
        b.bytes = n;
        b.owner = std::move(handle);
        return b;
    }

    bool empty() const { return ptr == nullptr || bytes == 0u; }
};

struct TcrColumn {
    std::string name;
    TqexTcrDType dtype = TQEX_TCR_I64;
    TqexTcrStorageKind storage_kind = TQEX_TCR_STORAGE_FLAT;
    uint64_t row_count = 0u;
    uint64_t byte_count = 0u;
    bool has_nulls = false;

    // Flat device storage buffers (borrowed from ScratchArenaPool or ref-counted owned).
    TcrBuffer data;
    TcrBuffer offsets;
    TcrBuffer lengths;
    TcrBuffer valid_bits;

    // Zero-copy resident column store reference (when storage_kind != TQEX_TCR_STORAGE_FLAT).
    uint64_t ref_table_hash = 0u;
    uint64_t ref_table_rows = 0u;
    uint32_t ref_col_idx = 0xFFFFFFFFu;
    std::shared_ptr<const void> resident_pin;

    TqexTcrColumnView ToView() const {
        TqexTcrColumnView v{};
        v.data = data.ptr;
        v.offsets = static_cast<uint32_t *>(offsets.ptr);
        v.lengths = static_cast<uint32_t *>(lengths.ptr);
        v.valid_bits = static_cast<uint64_t *>(valid_bits.ptr);
        v.row_count = row_count;
        v.byte_count = byte_count;
        v.dtype = static_cast<int32_t>(dtype);
        v.storage_kind = static_cast<int32_t>(storage_kind);
        v.has_nulls = has_nulls ? 1u : 0u;
        v.ref_table_hash = ref_table_hash;
        v.ref_table_rows = ref_table_rows;
        v.ref_col_idx = ref_col_idx;
        return v;
    }
};

struct TcrTable {
    uint64_t row_count = 0u;
    std::vector<TcrColumn> columns;

    void AddColumn(TcrColumn col) {
        if (columns.empty()) {
            row_count = col.row_count;
        }
        columns.push_back(std::move(col));
    }

    size_t ColumnCount() const { return columns.size(); }

    void FillViews(std::vector<TqexTcrColumnView> &out) const {
        out.clear();
        out.reserve(columns.size());
        for (const auto &c : columns) {
            out.push_back(c.ToView());
        }
    }
};

} // namespace tqex_tcr
