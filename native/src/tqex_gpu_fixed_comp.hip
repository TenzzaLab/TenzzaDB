// SPDX-License-Identifier: Apache-2.0
// Native compressed fixed-width column upload & 2-tier GPU execution engine.
// Compile-time foundation stub (CUDA & AMD ROCm HIP portable, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

int StoreUploadFixedComp(ColKey /*key*/, const TqexFixedCompSegInput * /*segs*/,
                         uint32_t /*num_segs*/, uint64_t /*total_rows*/,
                         int32_t /*src_width_bytes*/, int32_t /*is_signed*/,
                         int32_t /*has_null*/) {
    return -1;
}

int StoreUploadSparseRgFixed(uint64_t /*table_hash*/, uint64_t /*row_count*/,
                             uint32_t /*col_idx*/, uint32_t /*rg_idx*/,
                             uint64_t /*rg_start*/, uint32_t /*rg_count*/,
                             const TqexFixedCompSegInput * /*segs*/, uint32_t /*num_segs*/,
                             int32_t /*src_width_bytes*/, int32_t /*is_signed*/,
                             int32_t /*has_null*/) {
    return -1;
}

} // namespace tqex_gpu_store_internal
