// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

struct TqexRocmDistinctPairs {
    const int64_t *groups;
    const int64_t *values;
    std::size_t rows;
};

hipError_t TqexRocmMergeSortedPairs(
    void *scratch, std::size_t &scratch_bytes,
    TqexRocmDistinctPairs left, TqexRocmDistinctPairs right,
    int64_t *merged, int64_t *unique, int64_t *unique_count, hipStream_t stream);
