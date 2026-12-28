// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Private U8 equality mode of the elementwise primitive. The first U64
// contains the number of matches. The remaining words are an LSB-first
// mask accepted directly by tenzza_prim_select_nonzero.
#pragma once

#include "tenzza_primitives_api.h"
#include <cstdint>

namespace tenzza {
namespace common {
namespace partition_mask {

constexpr int32_t kPackEqualU8 = 0x504d0001;

inline uint64_t WordCount(uint64_t rows) {
    return 1u + (rows >> 6u) + static_cast<uint64_t>((rows & 63u) != 0u);
}

inline bool Overlaps(const void *input, uint64_t input_bytes, const void *output, uint64_t output_bytes) {
    if (!input_bytes) return false;
    const auto a = reinterpret_cast<uintptr_t>(input);
    const auto b = reinterpret_cast<uintptr_t>(output);
    return a <= b ? b - a < input_bytes : a - b < output_bytes;
}

inline bool Valid(const TenzzaColumnView *src, int64_t key, const TenzzaColumnView *dst) {
    if (!src || !dst || key < 0 || key > UINT8_MAX || src->row_count > INT32_MAX) return false;
    if (src->storage_kind != TENZZA_STORAGE_FLAT || dst->storage_kind != TENZZA_STORAGE_FLAT ||
        src->dtype != TENZZA_DTYPE_U8 || dst->dtype != TENZZA_DTYPE_U64 ||
        src->d_indexed_row_ids || dst->d_indexed_row_ids ||
        (src->row_count && !src->d_data) || (src->has_nulls && !src->d_valid_bits) ||
        dst->row_count != WordCount(src->row_count) || !dst->d_data || dst->d_valid_bits || dst->has_nulls ||
        reinterpret_cast<uintptr_t>(dst->d_data) % alignof(uint64_t) != 0u ||
        reinterpret_cast<uintptr_t>(src->d_valid_bits) % alignof(uint64_t) != 0u) return false;
    const uint64_t bytes = dst->row_count * sizeof(uint64_t);
    return !Overlaps(src->d_data, src->row_count, dst->d_data, bytes) &&
           (!src->d_valid_bits || !Overlaps(src->d_valid_bits, bytes - sizeof(uint64_t), dst->d_data, bytes));
}

} // namespace partition_mask
} // namespace common
} // namespace tenzza
