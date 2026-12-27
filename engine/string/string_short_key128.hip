// SPDX-License-Identifier: Apache-2.0
// Order-preserving 15-byte ShortStrKey128 inline GPU string key packer.
// Supports FLAT, VARCHAR_DICT_REF, VARCHAR_DICT_TRANSIENT, and VARCHAR_NATIVE_REF
// (including LocalDict and streaming FSST) with optional filter bitmask.
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe, zero <cub>/<rocprim>).

#include "tenzza_string_api.h"
#include "common/fusion_and_vm/fusion_axes.hpp"
#include "string/string_extended_ops_common.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tenzza::string::short_key128 {
namespace {

using tenzza::common::fusion::kShortStrMaxBytes;
using tenzza::common::fusion::MakeShortStrNull;
using tenzza::common::fusion::PackShortStrKey128;
using tenzza::common::fusion::ShortStrKey128;
using tenzza::string::ext::BlockVNativeSegCache;
using tenzza::string::ext::DefaultStreamFence;
using tenzza::string::ext::ExtFsstCursor;
using tenzza::string::ext::ExtStrInputDev;
using tenzza::string::ext::ExtStrRowRawOrFsst;
using tenzza::string::ext::GpuColEntry;
using tenzza::string::ext::GridBlocksFor;
using tenzza::string::ext::HipFail;
using tenzza::string::ext::kBlockThreads;
using tenzza::string::ext::kInVNativeFsst;
using tenzza::string::ext::kInVNativeNoFsst;
using tenzza::string::ext::kScratchAlign;
using tenzza::string::ext::LoadBlockVNativeSegCache;
using tenzza::string::ext::ReadExtStrRowSpanCachedDev;
using tenzza::string::ext::ResolveStringInput;
using tenzza::string::ext::ValidateDevice;

template <bool kIsVNative>
__launch_bounds__(256, 2)
__global__ void PackShortKey128Kernel(ExtStrInputDev in,
                                      const int32_t *__restrict__ d_ext_row_ids,
                                      const uint64_t *__restrict__ d_filter_bits,
                                      uint64_t row_count,
                                      uint64_t *__restrict__ d_out_hi,
                                      uint64_t *__restrict__ d_out_lo,
                                      uint32_t *__restrict__ d_exceeded) {
    __shared__ BlockVNativeSegCache s_cache;
    __shared__ uint32_t s_exceeded;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_exceeded = 0u;
    __syncthreads();

    uint32_t local_exceeded = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const ShortStrKey128 kNullKey = MakeShortStrNull();

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const BlockVNativeSegCache *cache_ptr = nullptr;
        if constexpr (kIsVNative) {
            if (d_ext_row_ids == nullptr) {
                LoadBlockVNativeSegCache(in, block_row, row_count, s_cache);
                cache_ptr = &s_cache;
            }
        }

        const uint64_t row = block_row + tid;
        if (row < row_count) {
            bool active = (d_filter_bits == nullptr) ||
                          tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            uint64_t eff_row = row;
            if (active && d_ext_row_ids != nullptr) {
                const int32_t mapped = d_ext_row_ids[row];
                if (mapped < 0) {
                    active = false;
                } else {
                    eff_row = static_cast<uint64_t>(mapped);
                }
            }
            if (!active) {
                d_out_hi[row] = kNullKey.hi;
                d_out_lo[row] = kNullKey.lo;
            } else {
                ExtStrRowRawOrFsst sp{};
                const bool valid = ReadExtStrRowSpanCachedDev(in, eff_row, cache_ptr, sp);
                if (!valid) {
                    d_out_hi[row] = kNullKey.hi;
                    d_out_lo[row] = kNullKey.lo;
                } else if (sp.is_fsst != 0u) {
                    uint8_t dec[16];
                    uint32_t len = 0u;
                    ExtFsstCursor cur{};
                    uint8_t b = 0u;
                    bool too_long = false;
                    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                        if (len < kShortStrMaxBytes) {
                            dec[len++] = b;
                        } else {
                            too_long = true;
                            break;
                        }
                    }
                    if (too_long) {
                        local_exceeded = 1u;
                        d_out_hi[row] = 0ULL;
                        d_out_lo[row] = 0ULL;
                    } else {
                        ShortStrKey128 key{};
                        (void)PackShortStrKey128(dec, len, true, key);
                        d_out_hi[row] = key.hi;
                        d_out_lo[row] = key.lo;
                    }
                } else if (sp.len > kShortStrMaxBytes) {
                    local_exceeded = 1u;
                    d_out_hi[row] = 0ULL;
                    d_out_lo[row] = 0ULL;
                } else {
                    ShortStrKey128 key{};
                    (void)PackShortStrKey128(sp.ptr, sp.len, true, key);
                    d_out_hi[row] = key.hi;
                    d_out_lo[row] = key.lo;
                }
            }
        }
        if constexpr (kIsVNative) {
            if (d_ext_row_ids == nullptr) __syncthreads();
        }
    }

    if (local_exceeded != 0u) atomicOr(&s_exceeded, 1u);
    __syncthreads();
    if (tid == 0u && s_exceeded != 0u) atomicOr(d_exceeded, 1u);
}

} // namespace
} // namespace tenzza::string::short_key128

extern "C" int32_t tenzza_string_pack_short_key128(const TenzzaColumnView *str_col,
                                                   const uint64_t *d_filter_bits_or_null,
                                                   uint64_t *d_out_hi,
                                                   uint64_t *d_out_lo,
                                                   uint8_t *h_all_short_out,
                                                   int32_t device_id) {
    using namespace tenzza::string::short_key128;
    if (!str_col || !h_all_short_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    if (str_col->row_count == 0ULL) {
        *h_all_short_out = 1u;
        return TENZZA_STRING_OK;
    }
    if (!d_out_hi || !d_out_lo) return TENZZA_STRING_ERR_INVALID_ARG;

    if ((str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
         str_col->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) &&
        device_id != 0) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    TenzzaColumnView col_resolve = *str_col;
    if (col_resolve.d_indexed_row_ids != nullptr) {
        if (col_resolve.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            col_resolve.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            if (col_resolve.store_table_rows != 0ULL) {
                col_resolve.row_count = col_resolve.store_table_rows;
            }
        } else if (col_resolve.storage_kind == TENZZA_STORAGE_FLAT) {
            if (col_resolve.store_table_rows != 0ULL) {
                col_resolve.row_count = col_resolve.store_table_rows;
            } else if (col_resolve.row_count == 1ULL) {
                return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            }
        }
    }
    ExtStrInputDev in_dev{};
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    const int32_t rrc = ResolveStringInput(col_resolve, in_dev, pinned);
    if (rrc != TENZZA_STRING_OK) return rrc;

    const uint64_t row_count = str_col->row_count;
    // TransientDict already applies d_indexed_row_ids inside ReadExtStrRowSpanCachedDev.
    const int32_t *d_ext_row_ids =
        (str_col->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)
            ? str_col->d_indexed_row_ids
            : nullptr;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    tenzza::string::ext::StreamSyncGuard sync_guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    sync_guard.dirty = true;

    auto *d_exceeded = reinterpret_cast<uint32_t *>(sc.d_base());
    if (HipFail(hipMemsetAsync(d_exceeded, 0, sizeof(uint32_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(row_count);
    const bool is_vnative = (in_dev.kind == kInVNativeNoFsst || in_dev.kind == kInVNativeFsst);
    if (is_vnative) {
        PackShortKey128Kernel<true><<<grid, kBlockThreads, 0, stream>>>(
            in_dev, d_ext_row_ids, d_filter_bits_or_null, row_count, d_out_hi, d_out_lo,
            d_exceeded);
    } else {
        PackShortKey128Kernel<false><<<grid, kBlockThreads, 0, stream>>>(
            in_dev, d_ext_row_ids, d_filter_bits_or_null, row_count, d_out_hi, d_out_lo,
            d_exceeded);
    }
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *h_exceeded = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_exceeded, d_exceeded, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    sync_guard.dirty = false;
    *h_all_short_out = (*h_exceeded == 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}
