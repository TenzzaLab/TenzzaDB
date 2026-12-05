// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_distinct_merge.hpp"

#ifdef TQEX_GPU_BACKEND_ROCM
#include <rocprim/device/device_merge.hpp>
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_select.hpp>
#include <rocprim/iterator/zip_iterator.hpp>
#else
#include <cub/device/device_merge.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#endif

#include <algorithm>

namespace {
#ifdef TQEX_GPU_BACKEND_ROCM
struct PairLess {
    template <class L, class R>
    __host__ __device__ bool operator()(const L &left, const R &right) const {
        const auto group = rocprim::get<0>(left);
        const auto other_group = rocprim::get<0>(right);
        return group < other_group ||
               (group == other_group && rocprim::get<1>(left) < rocprim::get<1>(right));
    }
};

struct PairEqual {
    template <class L, class R>
    __host__ __device__ bool operator()(const L &left, const R &right) const {
        return rocprim::get<0>(left) == rocprim::get<0>(right) &&
               rocprim::get<1>(left) == rocprim::get<1>(right);
    }
};

template <class T>
auto ZipPairs(T *groups, T *values) {
    return rocprim::make_zip_iterator(rocprim::make_tuple(groups, values));
}
#else
struct PairLess {
    template <class L, class R>
    __host__ __device__ bool operator()(const L &left, const R &right) const {
        const auto group = thrust::get<0>(left);
        const auto other_group = thrust::get<0>(right);
        return group < other_group ||
               (group == other_group && thrust::get<1>(left) < thrust::get<1>(right));
    }
};

template <class T>
auto ZipPairs(T *groups, T *values) {
    return thrust::make_zip_iterator(thrust::make_tuple(groups, values));
}
#endif
} // namespace

hipError_t TqexRocmSortUniquePairs(void *scratch, std::size_t &bytes, TqexRocmDistinctPairs in,
    unsigned group_bits, int64_t *tmp, int64_t *sorted, int64_t *out, int64_t *count, hipStream_t stream) {
    const auto n = in.rows;
    auto a = bytes, b = bytes, c = bytes;
#ifdef TQEX_GPU_BACKEND_ROCM
    auto status = rocprim::radix_sort_pairs(scratch, a, in.values, tmp + n, in.groups, tmp, n, 0, 64, stream);
    if (status != hipSuccess) return status;
    // Stable primary sort only needs the bits of the validated dense group ids.
    status = rocprim::radix_sort_pairs(scratch, b, tmp, sorted, tmp+n, sorted+n, n, 0, group_bits, stream);
    if (status != hipSuccess) return status;
    status = rocprim::unique(scratch, c, ZipPairs(sorted, sorted+n), ZipPairs(out, out+n), count, n, PairEqual{}, stream);
#else
    auto status = cub::DeviceRadixSort::SortPairs(scratch, a, in.values, tmp + n, in.groups, tmp, n, 0, 64, stream);
    if (status != hipSuccess) return status;
    status = cub::DeviceRadixSort::SortPairs(scratch, b, tmp, sorted, tmp + n, sorted + n, n, 0, group_bits, stream);
    if (status != hipSuccess) return status;
    status = cub::DeviceSelect::Unique(scratch, c, ZipPairs(sorted, sorted + n), ZipPairs(out, out + n), count, n, stream);
#endif
    if (!scratch) bytes = std::max({a, b, c});
    return status;
}

hipError_t TqexRocmMergePairRuns(void *scratch, std::size_t &size, TqexRocmPairRun left,
                                 TqexRocmPairRun right, int64_t *primary, int64_t *secondary,
                                 int64_t *ids, hipStream_t stream) {
#ifdef TQEX_GPU_BACKEND_ROCM
    auto a = rocprim::make_zip_iterator(rocprim::make_tuple(left.primary, left.secondary, left.ids));
    auto b = rocprim::make_zip_iterator(rocprim::make_tuple(right.primary, right.secondary, right.ids));
    auto out = rocprim::make_zip_iterator(rocprim::make_tuple(primary, secondary, ids));
    return rocprim::merge(scratch, size, a, b, out, left.rows, right.rows, PairLess{}, stream);
#else
    auto a = thrust::make_zip_iterator(thrust::make_tuple(left.primary, left.secondary, left.ids));
    auto b = thrust::make_zip_iterator(thrust::make_tuple(right.primary, right.secondary, right.ids));
    auto out = thrust::make_zip_iterator(thrust::make_tuple(primary, secondary, ids));
    return cub::DeviceMerge::MergeKeys(scratch, size, a, static_cast<int64_t>(left.rows), b,
                                       static_cast<int64_t>(right.rows), out, PairLess{}, stream);
#endif
}

hipError_t TqexRocmMergeSortedPairs(
    void *scratch, std::size_t &scratch_bytes,
    TqexRocmDistinctPairs left, TqexRocmDistinctPairs right,
    int64_t *merged, int64_t *unique, int64_t *unique_count, hipStream_t stream) {
    const auto rows = left.rows + right.rows;
    const auto left_keys = ZipPairs(left.groups, left.values);
    const auto right_keys = ZipPairs(right.groups, right.values);
    const auto merged_keys = ZipPairs(merged, merged + rows);
    const auto unique_keys = ZipPairs(unique, unique + rows);

    auto merge_bytes = scratch_bytes;
#ifdef TQEX_GPU_BACKEND_ROCM
    auto status = rocprim::merge(scratch, merge_bytes, left_keys, right_keys, merged_keys,
                                 left.rows, right.rows, PairLess{}, stream);
    if (status != hipSuccess) {
        return status;
    }
    auto unique_bytes = scratch_bytes;
    status = rocprim::unique(scratch, unique_bytes, merged_keys, unique_keys, unique_count,
                             rows, PairEqual{}, stream);
#else
    auto status = cub::DeviceMerge::MergeKeys(scratch, merge_bytes, left_keys,
                                              static_cast<int64_t>(left.rows), right_keys,
                                              static_cast<int64_t>(right.rows), merged_keys,
                                              PairLess{}, stream);
    if (status != hipSuccess) {
        return status;
    }
    auto unique_bytes = scratch_bytes;
    status = cub::DeviceSelect::Unique(scratch, unique_bytes, merged_keys, unique_keys,
                                       unique_count, rows, stream);
#endif
    if (!scratch) {
        scratch_bytes = std::max(merge_bytes, unique_bytes);
    }
    return status;
}
