// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym bridge for native GPU primitives, device buffer management
// helpers, and batched GPU block decompression codecs inside libtenzza_engine.{so,dylib}
// (strict -std=c++11).
#pragma once

#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

typedef uint32_t (*TenzzaPrimAbiVersionFn)(void);
typedef int32_t (*TenzzaPrimGatherFn)(const TenzzaColumnView *, const int32_t *, uint64_t, uint8_t,
                                      TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimSelectNonzeroFn)(const uint8_t *, const uint64_t *, uint64_t,
                                             uint32_t *, uint64_t *, int32_t);
typedef int32_t (*TenzzaPrimPrefixSumFn)(const TenzzaColumnView *, const uint8_t *, uint8_t,
                                         TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimRadixSortFn)(const TenzzaColumnView *, const uint32_t *, uint32_t,
                                         TenzzaColumnView *, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimMergeSortFn)(const TenzzaColumnView *, const uint32_t *, uint32_t,
                                         TenzzaColumnView *, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimRleUniqueFn)(const TenzzaColumnView *, TenzzaColumnView *, uint32_t *,
                                         uint64_t *, int32_t);
typedef int32_t (*TenzzaPrimBinarySearchFn)(const TenzzaColumnView *, const TenzzaColumnView *,
                                            int32_t, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimRepeatInterleaveFn)(const TenzzaColumnView *, const uint32_t *,
                                                uint64_t, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimReduceByKeyFn)(const TenzzaColumnView *, const TenzzaColumnView *,
                                           int32_t, TenzzaColumnView *, TenzzaColumnView *,
                                           uint64_t *, int32_t);
typedef int32_t (*TenzzaPrimHistogramScatterFn)(const uint32_t *, const TenzzaColumnView *,
                                                uint64_t, uint32_t, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimElementwiseWhereFn)(int32_t, const uint8_t *, const TenzzaColumnView *,
                                                const TenzzaColumnView *, int64_t, int64_t,
                                                TenzzaColumnView *, int32_t);

typedef int32_t (*TenzzaDeviceAllocFn)(uint64_t, void **, int32_t);
typedef int32_t (*TenzzaDeviceFreeFn)(void *, int32_t);
typedef int32_t (*TenzzaMemcpyH2DFn)(void *, const void *, uint64_t, int32_t);
typedef int32_t (*TenzzaMemcpyD2HFn)(void *, const void *, uint64_t, int32_t);
typedef int32_t (*TenzzaDeviceMemsetFn)(void *, int32_t, uint64_t, int32_t);
typedef int32_t (*TenzzaDeviceSyncFn)(int32_t);
typedef int32_t (*TenzzaDeviceVramStatsFn)(uint64_t *, uint64_t *);
typedef int32_t (*TenzzaPrimFillSpansU32Fn)(const uint32_t *, const uint32_t *, const uint32_t *,
                                            uint32_t, uint64_t, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimPackBoolToBitmaskFn)(const uint8_t *, const uint64_t *,
                                                 const uint64_t *, uint64_t, uint64_t *, uint8_t,
                                                 int32_t);
typedef int32_t (*TenzzaPrimComposeRowIdsFn)(const int32_t *, uint64_t, const int32_t *, uint64_t,
                                             uint8_t, int32_t *, int32_t);

typedef uint32_t (*TenzzaCodecProbeFn)(void);
typedef int32_t (*TenzzaCodecDecompressBatchFn)(const TenzzaCodecPageDesc *, uint32_t,
                                                const uint8_t *, size_t, uint8_t *, size_t,
                                                uint32_t, TenzzaStream, uint32_t *, int32_t *);

struct PrimitivesApiTable {
    bool library_loaded;
    std::string library_path;
    uint32_t abi_version;

    TenzzaPrimAbiVersionFn abi_version_fn;
    TenzzaPrimGatherFn gather;
    TenzzaPrimSelectNonzeroFn select_nonzero;
    TenzzaPrimPrefixSumFn prefix_sum;
    TenzzaPrimRadixSortFn radix_sort;
    TenzzaPrimMergeSortFn merge_sort;
    TenzzaPrimRleUniqueFn rle_unique;
    TenzzaPrimBinarySearchFn binary_search;
    TenzzaPrimRepeatInterleaveFn repeat_interleave;
    TenzzaPrimReduceByKeyFn reduce_by_key;
    TenzzaPrimHistogramScatterFn histogram_scatter;
    TenzzaPrimElementwiseWhereFn elementwise_where;

    TenzzaDeviceAllocFn device_alloc;
    TenzzaDeviceFreeFn device_free;
    TenzzaMemcpyH2DFn memcpy_h2d;
    TenzzaMemcpyD2HFn memcpy_d2h;
    decltype(&tenzza_memcpy_d2h_batch) memcpy_d2h_batch;
    TenzzaDeviceMemsetFn device_memset;
    TenzzaDeviceSyncFn device_sync;
    TenzzaDeviceVramStatsFn device_vram_stats;
    TenzzaPrimFillSpansU32Fn fill_spans_u32;
    TenzzaPrimPackBoolToBitmaskFn pack_bool_to_bitmask;
    TenzzaPrimComposeRowIdsFn compose_row_ids;
    decltype(&tenzza_base128_acquire) acquire_base128;
    decltype(&tenzza_base128_retire) retire_base128;

    TenzzaCodecProbeFn gpu_codec_probe;
    TenzzaCodecDecompressBatchFn gpu_decompress_batch;

    PrimitivesApiTable()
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
          compose_row_ids(nullptr),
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

// Lock-free atomic check: true iff libtenzza_engine was already loaded via this loader.
// NEVER triggers dlopen.
bool IsPrimitivesEngineLoadedNow();

// Lazily resolves primitives, device helpers, and GPU codec symbols from libtenzza_engine.{so,dylib}.
const PrimitivesApiTable &GetPrimitivesApi();

// Resets and re-probes the lazy dlsym cache (for unit tests).
void ReloadPrimitivesApiForTesting();

} // namespace tenzza
} // namespace duckdb
