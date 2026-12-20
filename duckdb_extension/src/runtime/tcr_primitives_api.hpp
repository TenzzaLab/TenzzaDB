// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym bridge for zero-LibTorch native GPU TCR primitives,
// device buffer management helpers, and batched GPU block decompression codecs
// inside libtqex_rocm_fast.so (strict -std=c++11).
#pragma once

#include "tqex_gpu_codec_c_api.h"
#include "tqex_tcr_primitives_c_api.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace duckdb {
namespace tqex {

typedef uint32_t (*TqexTcrPrimitivesAbiVersionFn)(void);
typedef int32_t (*TqexTcrGatherFn)(const TqexTcrColumnView *, const int32_t *, uint64_t, uint8_t,
                                   TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrSelectNonzeroFn)(const uint8_t *, const uint64_t *, uint64_t, uint32_t *,
                                          uint64_t *, int32_t);
typedef int32_t (*TqexTcrPrefixSumFn)(const TqexTcrColumnView *, const uint8_t *, uint8_t,
                                      TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrRadixSortFn)(const TqexTcrColumnView *, const uint32_t *, uint32_t,
                                      TqexTcrColumnView *, uint32_t *, int32_t);
typedef int32_t (*TqexTcrMergeSortFn)(const TqexTcrColumnView *, const uint32_t *, uint32_t,
                                      TqexTcrColumnView *, uint32_t *, int32_t);
typedef int32_t (*TqexTcrRleUniqueFn)(const TqexTcrColumnView *, TqexTcrColumnView *, uint32_t *,
                                      uint64_t *, int32_t);
typedef int32_t (*TqexTcrBinarySearchFn)(const TqexTcrColumnView *, const TqexTcrColumnView *,
                                         int32_t, uint32_t *, int32_t);
typedef int32_t (*TqexTcrRepeatInterleaveFn)(const TqexTcrColumnView *, const uint32_t *, uint64_t,
                                             TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrReduceByKeyFn)(const TqexTcrColumnView *, const TqexTcrColumnView *,
                                        int32_t, TqexTcrColumnView *, TqexTcrColumnView *,
                                        uint64_t *, int32_t);
typedef int32_t (*TqexTcrHistogramScatterFn)(const uint32_t *, const TqexTcrColumnView *, uint64_t,
                                             uint32_t, TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrElementwiseWhereFn)(int32_t, const uint8_t *, const TqexTcrColumnView *,
                                             const TqexTcrColumnView *, int64_t, int64_t,
                                             TqexTcrColumnView *, int32_t);

typedef int32_t (*TqexTcrDeviceAllocFn)(uint64_t, void **, int32_t);
typedef int32_t (*TqexTcrDeviceFreeFn)(void *, int32_t);
typedef int32_t (*TqexTcrMemcpyH2DFn)(void *, const void *, uint64_t, int32_t);
typedef int32_t (*TqexTcrMemcpyD2HFn)(void *, const void *, uint64_t, int32_t);
typedef int32_t (*TqexTcrDeviceMemsetFn)(void *, int32_t, uint64_t, int32_t);
typedef int32_t (*TqexTcrDeviceSyncFn)(int32_t);
typedef int32_t (*TqexTcrDeviceVramStatsFn)(uint64_t *, uint64_t *);
typedef int32_t (*TqexTcrFillSpansU32Fn)(const uint32_t *, const uint32_t *, const uint32_t *,
                                         uint32_t, uint64_t, uint32_t *, int32_t);
typedef int32_t (*TqexTcrPackBoolToBitmaskFn)(const uint8_t *, const uint64_t *, const uint64_t *,
                                              uint64_t, uint64_t *, uint8_t, int32_t);
typedef int32_t (*TqexTcrComposeRowIdsFn)(const int32_t *, uint64_t, const int32_t *, uint64_t,
                                          uint8_t, int32_t *, int32_t);

typedef uint32_t (*TqexGpuCodecProbeFn)(void);
typedef int32_t (*TqexGpuDecompressBatchFn)(const TqexGpuCodecPageDesc *, uint32_t,
                                            const uint8_t *, size_t, uint8_t *, size_t, uint32_t,
                                            void *, uint32_t *, int32_t *);

struct TcrPrimitivesApiTable {
    bool library_loaded;
    std::string library_path;
    uint32_t abi_version;

    TqexTcrPrimitivesAbiVersionFn abi_version_fn;
    TqexTcrGatherFn gather;
    TqexTcrSelectNonzeroFn select_nonzero;
    TqexTcrPrefixSumFn prefix_sum;
    TqexTcrRadixSortFn radix_sort;
    TqexTcrMergeSortFn merge_sort;
    TqexTcrRleUniqueFn rle_unique;
    TqexTcrBinarySearchFn binary_search;
    TqexTcrRepeatInterleaveFn repeat_interleave;
    TqexTcrReduceByKeyFn reduce_by_key;
    TqexTcrHistogramScatterFn histogram_scatter;
    TqexTcrElementwiseWhereFn elementwise_where;

    TqexTcrDeviceAllocFn device_alloc;
    TqexTcrDeviceFreeFn device_free;
    TqexTcrMemcpyH2DFn memcpy_h2d;
    TqexTcrMemcpyD2HFn memcpy_d2h;
    decltype(&tqex_tcr_memcpy_d2h_batch_v1) memcpy_d2h_batch;
    TqexTcrDeviceMemsetFn device_memset;
    TqexTcrDeviceSyncFn device_sync;
    TqexTcrDeviceVramStatsFn device_vram_stats;
    TqexTcrFillSpansU32Fn fill_spans_u32;
    TqexTcrPackBoolToBitmaskFn pack_bool_to_bitmask;
    TqexTcrComposeRowIdsFn compose_row_ids_v1;
    decltype(&tqex_tcr_acquire_base128_v1) acquire_base128;
    decltype(&tqex_tcr_retire_base128_v1) retire_base128;

    TqexGpuCodecProbeFn gpu_codec_probe;
    TqexGpuDecompressBatchFn gpu_decompress_batch;

    TcrPrimitivesApiTable()
        : library_loaded(false),
          abi_version(0),
          abi_version_fn(nullptr),
          gather(nullptr),
          select_nonzero(nullptr),
          prefix_sum(nullptr),
          radix_sort(nullptr),
          merge_sort(nullptr),
          rle_unique(nullptr),
          binary_search(nullptr),
          repeat_interleave(nullptr),
          reduce_by_key(nullptr),
          histogram_scatter(nullptr),
          elementwise_where(nullptr),
          device_alloc(nullptr),
          device_free(nullptr),
          memcpy_h2d(nullptr),
          memcpy_d2h(nullptr),
          memcpy_d2h_batch(nullptr),
          device_memset(nullptr),
          device_sync(nullptr),
          device_vram_stats(nullptr),
          fill_spans_u32(nullptr),
          pack_bool_to_bitmask(nullptr),
          compose_row_ids_v1(nullptr),
          acquire_base128(nullptr),
          retire_base128(nullptr),
          gpu_codec_probe(nullptr),
          gpu_decompress_batch(nullptr) {}

    bool HasDeviceMemoryApi() const {
        return library_loaded && device_alloc != nullptr && device_free != nullptr &&
               memcpy_h2d != nullptr && memcpy_d2h != nullptr && device_memset != nullptr &&
               device_sync != nullptr;
    }

    bool HasCorePrimitives() const {
        return HasDeviceMemoryApi() && gather != nullptr && select_nonzero != nullptr &&
               prefix_sum != nullptr && radix_sort != nullptr && merge_sort != nullptr &&
               rle_unique != nullptr && binary_search != nullptr &&
               repeat_interleave != nullptr && reduce_by_key != nullptr &&
               histogram_scatter != nullptr && elementwise_where != nullptr;
    }

    bool HasGpuCodecApi() const {
        return library_loaded && gpu_codec_probe != nullptr && gpu_decompress_batch != nullptr;
    }
};

// Lazily resolves TCR primitives, device helpers, and GPU codec symbols from libtqex_rocm_fast.so.
// Never opens or references libtqex_libtorch.so.
const TcrPrimitivesApiTable &GetTcrPrimitivesApi();

// Resets and re-probes the lazy dlsym cache (for unit tests).
void ReloadTcrPrimitivesApiForTesting();

} // namespace tqex
} // namespace duckdb
