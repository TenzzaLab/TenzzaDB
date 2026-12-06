// SPDX-License-Identifier: Apache-2.0
// Sparse per-RowGroup VRAM slice lookup, upload & mixed compressed GPU operators.
// Compile-time foundation stub (CUDA & AMD ROCm HIP portable, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

int32_t StoreHasSparseRg(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                         uint32_t rg_idx) {
    auto slice = Store().FindSparseRg(SparseRgKey{table_hash, row_count, col_idx, rg_idx});
    return slice ? static_cast<int32_t>(slice->layout) : static_cast<int32_t>(COL_ABSENT);
}

int StoreUploadSparseRgVarchar(uint64_t /*table_hash*/, uint64_t /*row_count*/,
                               uint32_t /*col_idx*/, uint32_t /*rg_idx*/,
                               uint64_t /*rg_start*/, uint32_t /*rg_count*/,
                               const TqexVarcharNativeSegInput * /*segs*/, uint32_t /*num_segs*/,
                               int32_t /*has_null*/) {
    return -1;
}

int ResSparseSelectiveGrouped(const ResSelectiveGroupSpec * /*spec*/,
                              const uint32_t * /*rg_ids*/, uint32_t /*num_rgs*/,
                              ResSelectiveGroupEmitFn /*emit*/, void * /*user_ctx*/) {
    return -1;
}

int ResSparseContainsGrouped(const ResContainsGroupSpec * /*spec*/,
                             const uint32_t * /*rg_ids*/, uint32_t /*num_rgs*/,
                             ResContainsGroupEmitFn /*emit*/, void * /*user_ctx*/) {
    return -1;
}

int ResSparseFilteredTopN(const ResFilteredTopNSpec * /*spec*/,
                          const uint32_t * /*rg_ids*/, uint32_t /*num_rgs*/,
                          uint32_t * /*out_row_ids*/, uint32_t * /*out_count*/,
                          uint32_t /*emit_str_col_idx*/, ResTopNStrEmitFn /*str_emit*/,
                          void * /*str_ctx*/) {
    return -1;
}

} // namespace tqex_gpu_store_internal
