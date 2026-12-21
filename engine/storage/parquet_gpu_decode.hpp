// SPDX-License-Identifier: Apache-2.0
// Portable CUDA/ROCm GPU-native Parquet inner page decoder declarations & POD helpers.
#pragma once

#include "tenzza_storage_api.h"
#include "tenzza_types.h"
#include "tenzza_version.h"

#include <cstddef>
#include <cstdint>

namespace tenzza::storage::parquet_gpu {

constexpr uint32_t kNullRowSentinel = 0xFFFFFFFFu;
constexpr uint16_t kPageFlagHasNulls = 1u << 0;
constexpr uint16_t kPageFlagIsV2Def = 1u << 1;
constexpr uint16_t kPageFlagIsFlba = 1u << 2;
constexpr uint16_t kPageFlagKnownMask = kPageFlagHasNulls | kPageFlagIsV2Def | kPageFlagIsFlba;
constexpr uint32_t kColFlagEmitDictCodesOnly = 1u << 0;

struct DecodeControl {
    int32_t status;
    uint32_t _pad;
    uint64_t null_count;
};

static_assert(sizeof(DecodeControl) == 16u, "DecodeControl must be 16 bytes");

__host__ __device__ inline uint32_t DtypeByteWidth(int32_t dtype) {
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
    default:
        return 0u;
    }
}

__host__ __device__ inline bool IsIntegerDtype(int32_t dtype) {
    return dtype == TENZZA_DTYPE_I8 || dtype == TENZZA_DTYPE_I16 || dtype == TENZZA_DTYPE_I32 ||
           dtype == TENZZA_DTYPE_I64 || dtype == TENZZA_DTYPE_U8 || dtype == TENZZA_DTYPE_U16 ||
           dtype == TENZZA_DTYPE_U32 || dtype == TENZZA_DTYPE_U64;
}

__host__ __device__ inline bool IsFixedDtype(int32_t dtype) {
    return DtypeByteWidth(dtype) != 0u;
}

__host__ __device__ inline uint32_t EffectivePhysicalWidth(uint16_t physical_byte_width,
                                                           int32_t dst_dtype) {
    if (physical_byte_width != 0u) return static_cast<uint32_t>(physical_byte_width);
    return DtypeByteWidth(dst_dtype);
}

__host__ __device__ inline bool IsSupportedByteStreamSplitWidth(uint32_t width) {
    return width == 2u || width == 4u || width == 8u || width == 16u;
}

} // namespace tenzza::storage::parquet_gpu
