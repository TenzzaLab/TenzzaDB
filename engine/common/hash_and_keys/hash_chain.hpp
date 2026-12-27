// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once
#include <cstdint>
#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
#include "common/hash_and_keys/hash_primitives.hpp"
#include "tenzza_types.h"
#endif

namespace tenzza {
namespace common {
namespace hash {
// Continuation of a wide, left-associated DuckDB tuple hash. The previous
// result is already hashed and must only occur as the first U64 argument.
constexpr uint8_t kTupleHashPrefix = 7u;
constexpr uint8_t kTupleHashSequence = 8u;
constexpr uint32_t kTupleHashInputs = 32u;

#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
// LIST and MAP use offsets into a column of hashes, one hash per child
// value (a MAP entry is a STRUCT). Fixed arrays can use their native stride.
struct SequenceHashes {
    const uint64_t *values = nullptr;
    const uint32_t *offsets = nullptr;
    const uint64_t *valid = nullptr;
    uint64_t count = 0;
    uint32_t stride = 0;

    bool Bind(const TenzzaColumnView &col) {
        if (col.d_indexed_row_ids || (col.has_nulls && !col.d_valid_bits)) return false;
        valid = col.d_valid_bits;
        if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR && col.dtype == TENZZA_DTYPE_FIXED_VECTOR) {
            stride = col.fixed_vec_dim;
            if (!stride || col.fixed_vec_elem_dtype != TENZZA_DTYPE_U64 ||
                col.row_count > UINT64_MAX / stride) return false;
            count = col.row_count * stride;
            values = static_cast<const uint64_t *>(col.d_data);
        } else {
            if (col.storage_kind != TENZZA_STORAGE_NESTED_LIST || col.dtype != TENZZA_DTYPE_LIST ||
                !col.d_offs || col.nested_num_children != 1u || !col.nested_children) return false;
            const auto &child = col.nested_children[0];
            if (child.storage_kind != TENZZA_STORAGE_FLAT || child.dtype != TENZZA_DTYPE_U64 ||
                child.d_indexed_row_ids || child.has_nulls) return false;
            offsets = col.d_offs;
            count = child.row_count;
            values = static_cast<const uint64_t *>(child.d_data);
        }
        return !count || values;
    }

    // DuckDB ListLoopHash / ArrayLoopHash. An empty or NULL sequence
    // initializes the first tuple slot and leaves a prior hash unchanged.
    // A valid sequence continues that hash one child at a time.
    template <class Cancelled>
    TENZZA_DEV bool Fold(uint64_t row, bool first, uint64_t &hash, Cancelled cancelled) const {
        if (valid && !(valid[row >> 6u] & (1ULL << (row & 63u)))) {
            if (first) hash = kDuckDbNullHash;
            return true;
        }
        uint64_t begin = stride ? row * stride : offsets[row];
        const uint64_t end = stride ? begin + stride : offsets[row + 1u];
        if (begin > end || end > count) return false;
        if (first) hash = begin < end ? values[begin++] : kDuckDbNullHash;
        for (; begin < end; ++begin) {
            if ((begin & 1023u) == 1023u && cancelled()) return false;
            hash = DuckDbCombineHash64(hash, values[begin]);
        }
        return true;
    }
};
#endif
} // namespace hash
} // namespace common
} // namespace tenzza
