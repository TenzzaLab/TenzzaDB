// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_gpu_compat.hpp"

#include <cstdint>

struct TqexRocmInt128Input {
    const int64_t *limbs[4];
};

struct TqexRocmInt128Output {
    int64_t *limbs[4];
};

hipError_t TqexRocmAddInt128Limbs(
    TqexRocmInt128Input current, TqexRocmInt128Input batch,
    TqexRocmInt128Output output, int64_t count, int64_t high_min, int64_t high_max,
    int32_t *overflow, hipStream_t stream, const int64_t *signed_batch = nullptr,
    const int64_t *group_ids = nullptr);

hipError_t TqexRocmWriteInt128Groups(
    TqexRocmInt128Input updated, TqexRocmInt128Output state,
    const int64_t *group_ids, int64_t count, hipStream_t stream);
