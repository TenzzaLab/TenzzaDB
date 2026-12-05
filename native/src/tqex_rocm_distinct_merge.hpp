// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_gpu_compat.hpp"

#include <cstddef>
#include <cstdint>

struct TqexRocmDistinctPairs {
    const int64_t *groups;
    const int64_t *values;
    std::size_t rows;
};

hipError_t TqexRocmSortUniquePairs(void *scratch, std::size_t &bytes, TqexRocmDistinctPairs in,
    unsigned group_bits, int64_t *tmp, int64_t *sorted, int64_t *out, int64_t *count, hipStream_t stream);

struct TqexRocmPairRun {
    const int64_t *primary, *secondary, *ids;
    std::size_t rows;
};
hipError_t TqexRocmMergePairRuns(void *scratch, std::size_t &size, TqexRocmPairRun left,
                                 TqexRocmPairRun right, int64_t *primary, int64_t *secondary,
                                 int64_t *ids, hipStream_t stream);

hipError_t TqexRocmMergeSortedPairs(
    void *scratch, std::size_t &scratch_bytes,
    TqexRocmDistinctPairs left, TqexRocmDistinctPairs right,
    int64_t *merged, int64_t *unique, int64_t *unique_count, hipStream_t stream);
