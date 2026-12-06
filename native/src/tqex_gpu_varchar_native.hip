// SPDX-License-Identifier: Apache-2.0
// Native compressed VARCHAR column upload & register-only FSST/LocalDict GPU engine.
// Compile-time foundation stub (CUDA & AMD ROCm HIP portable, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

int StoreUploadVarcharNativeComp(ColKey /*key*/, const TqexVarcharNativeSegInput * /*segs*/,
                                 uint32_t /*num_segs*/, uint64_t /*total_rows*/,
                                 int32_t /*has_null*/) {
    return -1;
}

} // namespace tqex_gpu_store_internal
