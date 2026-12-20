// SPDX-License-Identifier: Apache-2.0
// Device-TU-only portable CUB (CUDA) / rocPRIM (AMD ROCm HIP) primitive wrapper.
// NEVER include from host .cpp translation units (protected by hard #error guard).
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#error "prim_compat.hpp is device-TU-only; never include from host .cpp!"
#endif

#pragma once

#include "runtime/gpu_compat.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <rocprim/iterator/counting_iterator.hpp>
#include <rocprim/rocprim.hpp>
#else
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#endif

namespace tenzza::runtime::prim {

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
template <typename T>
using CountingIterator = rocprim::counting_iterator<T>;
#else
template <typename T>
using CountingIterator = thrust::counting_iterator<T>;
#endif

// ---------------------------------------------------------------------------
// DuckDB 1.3.0 Canonical Total-Order Key Transforms (NaN > +Inf, -0.0 == +0.0)
// ---------------------------------------------------------------------------

__host__ __device__ inline uint32_t FloatToCanonicalOrderKey(float v) {
    uint32_t bits = 0u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    bits = __float_as_uint(v);
#else
    std::memcpy(&bits, &v, sizeof(bits));
#endif
    const bool is_nan = ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
    if (is_nan) {
        return 0xFFFFFFFFu; // Canonical quiet NaN sorts strictly greater than +Inf
    }
    if ((bits & 0x7FFFFFFFu) == 0u) {
        bits = 0u; // Canonicalize -0.0f -> +0.0f
    }
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__host__ __device__ inline float CanonicalOrderKeyToFloat(uint32_t key) {
    if (key == 0xFFFFFFFFu) {
        uint32_t qnan = 0x7FC00000u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __uint_as_float(qnan);
#else
        float out = 0.0f;
        std::memcpy(&out, &qnan, sizeof(out));
        return out;
#endif
    }
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    const uint32_t bits = key ^ mask;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

__host__ __device__ inline uint64_t DoubleToCanonicalOrderKey(double v) {
    uint64_t bits = 0ULL;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    bits = static_cast<uint64_t>(__double_as_longlong(v));
#else
    std::memcpy(&bits, &v, sizeof(bits));
#endif
    const bool is_nan =
        ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
        ((bits & 0x000FFFFFFFFFFFFFULL) != 0ULL);
    if (is_nan) {
        return 0xFFFFFFFFFFFFFFFFULL; // Canonical quiet NaN sorts strictly greater than +Inf
    }
    if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
        bits = 0ULL; // Canonicalize -0.0 -> +0.0
    }
    const uint64_t mask = (bits & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL
                                                          : 0x8000000000000000ULL;
    return bits ^ mask;
}

__host__ __device__ inline double CanonicalOrderKeyToDouble(uint64_t key) {
    if (key == 0xFFFFFFFFFFFFFFFFULL) {
        uint64_t qnan = 0x7FF8000000000000ULL;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __longlong_as_double(static_cast<long long>(qnan));
#else
        double out = 0.0;
        std::memcpy(&out, &qnan, sizeof(out));
        return out;
#endif
    }
    const uint64_t mask = (key & 0x8000000000000000ULL) ? 0x8000000000000000ULL
                                                        : 0xFFFFFFFFFFFFFFFFULL;
    const uint64_t bits = key ^ mask;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __longlong_as_double(static_cast<long long>(bits));
#else
    double out = 0.0;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

__host__ __device__ inline bool BitmaskRowValid(const uint64_t *valid_bits, uint64_t row) {
    if (!valid_bits) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

// ---------------------------------------------------------------------------
// Portable Device-Wide Collective Wrappers (CUB <-> rocPRIM)
// ---------------------------------------------------------------------------

template <typename InputIt, typename OutputIt>
inline hipError_t InclusiveSum(void *d_temp, size_t &temp_bytes, InputIt d_in, OutputIt d_out,
                               size_t num_items, hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::inclusive_scan(d_temp, temp_bytes, d_in, d_out, num_items,
                                   rocprim::plus<>{}, stream);
#else
    return cub::DeviceScan::InclusiveSum(d_temp, temp_bytes, d_in, d_out, num_items, stream);
#endif
}

template <typename InputIt, typename OutputIt>
inline hipError_t ExclusiveSum(void *d_temp, size_t &temp_bytes, InputIt d_in, OutputIt d_out,
                               size_t num_items, hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::exclusive_scan(d_temp, temp_bytes, d_in, d_out,
                                   typename std::iterator_traits<OutputIt>::value_type{},
                                   num_items, rocprim::plus<>{}, stream);
#else
    return cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_in, d_out, num_items, stream);
#endif
}

// Portable key equality functor compatible with CUDA 12, CUDA 13 (CCCL 3.0), and ROCm HIP.
struct EqualOp {
    template <typename T, typename U>
    __host__ __device__ inline bool operator()(const T &a, const U &b) const {
        return a == b;
    }
};

template <typename KeysIt, typename InputIt, typename OutputIt, typename ScanOp>
inline hipError_t InclusiveScanByKey(void *d_temp, size_t &temp_bytes, KeysIt d_keys,
                                     InputIt d_in, OutputIt d_out, ScanOp scan_op,
                                     size_t num_items, hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::inclusive_scan_by_key(d_temp, temp_bytes, d_keys, d_in, d_out, num_items,
                                          scan_op, rocprim::equal_to<>{}, stream);
#else
    return cub::DeviceScan::InclusiveScanByKey(d_temp, temp_bytes, d_keys, d_in, d_out, scan_op,
                                               num_items, EqualOp{}, stream);
#endif
}

template <typename KeysIt, typename InputIt, typename OutputIt, typename InitT, typename ScanOp>
inline hipError_t ExclusiveScanByKey(void *d_temp, size_t &temp_bytes, KeysIt d_keys,
                                     InputIt d_in, OutputIt d_out, InitT init_val, ScanOp scan_op,
                                     size_t num_items, hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::exclusive_scan_by_key(d_temp, temp_bytes, d_keys, d_in, d_out, init_val,
                                          num_items, scan_op, rocprim::equal_to<>{}, stream);
#else
    return cub::DeviceScan::ExclusiveScanByKey(d_temp, temp_bytes, d_keys, d_in, d_out, scan_op,
                                               init_val, num_items, EqualOp{}, stream);
#endif
}

template <typename InputIt, typename FlagIt, typename OutputIt, typename NumSelectedIt>
inline hipError_t SelectFlagged(void *d_temp, size_t &temp_bytes, InputIt d_in, FlagIt d_flags,
                                OutputIt d_out, NumSelectedIt d_num_selected, size_t num_items,
                                hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::select(d_temp, temp_bytes, d_in, d_flags, d_out, d_num_selected, num_items,
                           stream);
#else
    return cub::DeviceSelect::Flagged(d_temp, temp_bytes, d_in, d_flags, d_out, d_num_selected,
                                      num_items, stream);
#endif
}

template <typename KeyT>
inline hipError_t RadixSortKeys(void *d_temp, size_t &temp_bytes, const KeyT *d_keys_in,
                                KeyT *d_keys_out, size_t num_items, bool descending,
                                hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (descending) {
        return rocprim::radix_sort_keys_desc(d_temp, temp_bytes, d_keys_in, d_keys_out, num_items,
                                             0u, static_cast<unsigned int>(sizeof(KeyT) * 8u),
                                             stream);
    }
    return rocprim::radix_sort_keys(d_temp, temp_bytes, d_keys_in, d_keys_out, num_items, 0u,
                                    static_cast<unsigned int>(sizeof(KeyT) * 8u), stream);
#else
    if (descending) {
        return cub::DeviceRadixSort::SortKeysDescending(
            d_temp, temp_bytes, d_keys_in, d_keys_out, num_items, 0,
            static_cast<int>(sizeof(KeyT) * 8u), stream);
    }
    return cub::DeviceRadixSort::SortKeys(d_temp, temp_bytes, d_keys_in, d_keys_out, num_items, 0,
                                          static_cast<int>(sizeof(KeyT) * 8u), stream);
#endif
}

template <typename KeyT, typename ValueT>
inline hipError_t RadixSortPairsBits(void *d_temp, size_t &temp_bytes, const KeyT *d_keys_in,
                                     KeyT *d_keys_out, const ValueT *d_vals_in, ValueT *d_vals_out,
                                     size_t num_items, bool descending, unsigned int end_bit,
                                     hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (descending) {
        return rocprim::radix_sort_pairs_desc(
            d_temp, temp_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_items, 0u, end_bit,
            stream);
    }
    return rocprim::radix_sort_pairs(d_temp, temp_bytes, d_keys_in, d_keys_out, d_vals_in,
                                     d_vals_out, num_items, 0u, end_bit, stream);
#else
    if (descending) {
        return cub::DeviceRadixSort::SortPairsDescending(
            d_temp, temp_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_items, 0,
            static_cast<int>(end_bit), stream);
    }
    return cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_keys_in, d_keys_out, d_vals_in,
                                           d_vals_out, num_items, 0, static_cast<int>(end_bit), stream);
#endif
}

template <typename KeyT, typename ValueT>
inline hipError_t RadixSortPairs(void *d_temp, size_t &temp_bytes, const KeyT *d_keys_in,
                                 KeyT *d_keys_out, const ValueT *d_vals_in, ValueT *d_vals_out,
                                 size_t num_items, bool descending, hipStream_t stream) {
    return RadixSortPairsBits(d_temp, temp_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out,
                              num_items, descending, static_cast<unsigned int>(sizeof(KeyT) * 8u),
                              stream);
}

template <typename KeyIt, typename ValIt, typename CompareOp>
inline hipError_t MergeSortPairs(void *d_temp, size_t &temp_bytes, KeyIt d_keys, ValIt d_vals,
                                 size_t num_items, CompareOp compare_op, hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::merge_sort(d_temp, temp_bytes, d_keys, d_keys, d_vals, d_vals, num_items,
                               compare_op, stream);
#else
    return cub::DeviceMergeSort::SortPairs(d_temp, temp_bytes, d_keys, d_vals, num_items,
                                           compare_op, stream);
#endif
}

template <typename InputIt, typename UniqueOutIt, typename CountsOutIt, typename NumRunsOutIt>
inline hipError_t RunLengthEncode(void *d_temp, size_t &temp_bytes, InputIt d_in,
                                  UniqueOutIt d_unique_out, CountsOutIt d_counts_out,
                                  NumRunsOutIt d_num_runs_out, size_t num_items,
                                  hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::run_length_encode(d_temp, temp_bytes, d_in, num_items, d_unique_out,
                                      d_counts_out, d_num_runs_out, stream);
#else
    return cub::DeviceRunLengthEncode::Encode(d_temp, temp_bytes, d_in, d_unique_out, d_counts_out,
                                              d_num_runs_out, num_items, stream);
#endif
}

template <typename KeysInIt, typename UniqueOutIt, typename ValsInIt, typename AggOutIt,
          typename NumRunsOutIt, typename ReductionOp>
inline hipError_t ReduceByKey(void *d_temp, size_t &temp_bytes, KeysInIt d_keys_in,
                              UniqueOutIt d_unique_out, ValsInIt d_vals_in, AggOutIt d_agg_out,
                              NumRunsOutIt d_num_runs_out, ReductionOp reduction_op,
                              size_t num_items, hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::reduce_by_key(d_temp, temp_bytes, d_keys_in, d_vals_in, num_items,
                                  d_unique_out, d_agg_out, d_num_runs_out, reduction_op,
                                  rocprim::equal_to<>{}, stream);
#else
    return cub::DeviceReduce::ReduceByKey(d_temp, temp_bytes, d_keys_in, d_unique_out, d_vals_in,
                                          d_agg_out, d_num_runs_out, reduction_op, num_items,
                                          stream);
#endif
}

} // namespace tenzza::runtime::prim
