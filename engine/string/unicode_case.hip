// SPDX-License-Identifier: Apache-2.0
// Full 2-Pass Variable-Length Unicode UPPER/LOWER GPU Operator (Tier-1 General).
// Consumes FLAT, VARCHAR_NATIVE_REF (incl. LocalDict & streaming FSST),
// VARCHAR_DICT_REF, and VARCHAR_DICT_TRANSIENT with zero host round-trips:
//   Pass 1: Exact UTF-8 output byte length per row + validity bitmask + total bytes.
//   Scan:   CUB (CUDA) / rocPRIM (ROCm) GPU prefix sum -> exact dst_out->d_offs[0..N].
//   Pass 2: Exact UTF-8 byte write directly into tenzza_device_alloc'd dst_out->d_data.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "string/unicode_case.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/prim_compat.hpp"
#include "storage/vnative_dict_view.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::string::ucase {
namespace {

using namespace tenzza::string::ext;

constexpr uint32_t kUcaseFlagCancel = 4u;

struct UnicodeCaseMeta {
    uint32_t flags[2]; // flags[0]: any_null; flags[1]: kExtFlagOvf | kExtFlagUnsup | kUcaseFlagCancel
    unsigned long long total_bytes;
};
static_assert(sizeof(UnicodeCaseMeta) == 16u, "unexpected UnicodeCaseMeta layout");

// Permissive UTF-8 case measure/write matching DuckDB caseconvert.cpp: valid UTF-8 codepoints
// undergo exact full-Unicode utf8proc case conversion; malformed bytes pass through 1:1 unchanged
// so invalid UTF-8 never forces a whole-column host spill!
template <bool ToUpper>
__device__ __forceinline__ bool MeasureUtf8CasePermissiveSpan(const uint8_t *sp, uint32_t len,
                                                              uint32_t &out_len, bool &ovf_out) {
    ovf_out = false;
    uint64_t acc = 0ULL;
    uint32_t i = 0u;
    while (i < len) {
        const uint8_t b0 = sp[i];
        if (b0 < 0x80u) {
            ++acc;
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1u < len && (sp[i + 1u] & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                                static_cast<uint32_t>(sp[i + 1u] & 0x3Fu);
            const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
            acc += static_cast<uint64_t>(tenzza::string::utf8_case::Utf8CodepointBytes(mapped));
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2u < len &&
                   (sp[i + 1u] & 0xC0u) == 0x80u && (sp[i + 2u] & 0xC0u) == 0x80u &&
                   !(b0 == 0xE0u && sp[i + 1u] < 0xA0u) && !(b0 == 0xEDu && sp[i + 1u] >= 0xA0u)) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                (static_cast<uint32_t>(sp[i + 1u] & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(sp[i + 2u] & 0x3Fu);
            const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
            acc += static_cast<uint64_t>(tenzza::string::utf8_case::Utf8CodepointBytes(mapped));
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3u < len &&
                   (sp[i + 1u] & 0xC0u) == 0x80u && (sp[i + 2u] & 0xC0u) == 0x80u &&
                   (sp[i + 3u] & 0xC0u) == 0x80u && !(b0 == 0xF0u && sp[i + 1u] < 0x90u) &&
                   !(b0 == 0xF4u && sp[i + 1u] >= 0x90u)) {
            acc += 4ULL;
            i += 4u;
        } else {
            // Invalid UTF-8 byte: pass through 1 byte verbatim (zero spill).
            ++acc;
            ++i;
        }
        if (acc > kMaxU32) {
            ovf_out = true;
            out_len = 0u;
            return false;
        }
    }
    out_len = static_cast<uint32_t>(acc);
    return true;
}

template <bool ToUpper>
__device__ __forceinline__ void CopyUtf8CasePermissiveSpan(uint8_t *dp, const uint8_t *sp,
                                                           uint32_t len) {
    uint32_t i = 0u, di = 0u;
    while (i < len) {
        const uint8_t b0 = sp[i];
        if (b0 < 0x80u) {
            if constexpr (ToUpper) {
                dp[di++] = (b0 >= 'a' && b0 <= 'z') ? static_cast<uint8_t>(b0 ^ 0x20u) : b0;
            } else {
                dp[di++] = (b0 >= 'A' && b0 <= 'Z') ? static_cast<uint8_t>(b0 | 0x20u) : b0;
            }
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1u < len && (sp[i + 1u] & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                                static_cast<uint32_t>(sp[i + 1u] & 0x3Fu);
            const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
            di += tenzza::string::utf8_case::WriteUtf8Codepoint(dp + di, mapped);
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2u < len &&
                   (sp[i + 1u] & 0xC0u) == 0x80u && (sp[i + 2u] & 0xC0u) == 0x80u &&
                   !(b0 == 0xE0u && sp[i + 1u] < 0xA0u) && !(b0 == 0xEDu && sp[i + 1u] >= 0xA0u)) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                (static_cast<uint32_t>(sp[i + 1u] & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(sp[i + 2u] & 0x3Fu);
            const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
            di += tenzza::string::utf8_case::WriteUtf8Codepoint(dp + di, mapped);
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3u < len &&
                   (sp[i + 1u] & 0xC0u) == 0x80u && (sp[i + 2u] & 0xC0u) == 0x80u &&
                   (sp[i + 3u] & 0xC0u) == 0x80u && !(b0 == 0xF0u && sp[i + 1u] < 0x90u) &&
                   !(b0 == 0xF4u && sp[i + 1u] >= 0x90u)) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                                (static_cast<uint32_t>(sp[i + 1u] & 0x3Fu) << 12u) |
                                (static_cast<uint32_t>(sp[i + 2u] & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(sp[i + 3u] & 0x3Fu);
            const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
            di += tenzza::string::utf8_case::WriteUtf8Codepoint(dp + di, mapped);
            i += 4u;
        } else {
            dp[di++] = b0;
            ++i;
        }
    }
}

template <bool ToUpper, bool HasFsst>
__global__ void UnicodeCasePass1Kernel(ExtStrInputDev src, uint64_t row_count,
                                       const uint64_t *__restrict__ d_filter_bits,
                                       const volatile uint32_t *__restrict__ d_abort_flag,
                                       uint32_t *__restrict__ d_row_len,
                                       uint32_t *__restrict__ dst_offsets,
                                       uint64_t *__restrict__ dst_valid,
                                       uint32_t *__restrict__ d_flags,
                                       unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kUcaseFlagCancel;
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
                vf = 0u;
                out_len = 0u;
            } else {
                vf = 1u;
                if (sp.len > 0u) {
                    if constexpr (HasFsst) {
                        if (sp.is_fsst != 0u) {
                            bool row_ovf = false;
                            if (!MeasureUtf8CaseFsst<ToUpper>(sp, out_len, row_ovf)) {
                                if (row_ovf) {
                                    l_err |= kExtFlagOvf;
                                    out_len = 0u;
                                } else {
                                    const uint64_t dlen =
                                        ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                                    if (dlen > static_cast<uint64_t>(kFsstStackBufBytes)) {
                                        l_err |= kExtFlagUnsup;
                                        out_len = 0u;
                                    } else {
                                        uint8_t sbuf[kFsstStackBufBytes];
                                        const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                            sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens,
                                            sbuf, 0u);
                                        if (!MeasureUtf8CasePermissiveSpan<ToUpper>(
                                                sbuf, dec_n, out_len, row_ovf)) {
                                            l_err |= kExtFlagOvf;
                                            out_len = 0u;
                                        }
                                    }
                                }
                            }
                        } else if (sp.len > 0xA0000000u) {
                            l_err |= kExtFlagOvf;
                            out_len = 0u;
                        } else if (!tenzza::string::utf8_case::MeasureUtf8CaseSpan<ToUpper>(
                                       sp.ptr, sp.len, out_len)) {
                            bool row_ovf = false;
                            if (!MeasureUtf8CasePermissiveSpan<ToUpper>(
                                    sp.ptr, sp.len, out_len, row_ovf)) {
                                l_err |= kExtFlagOvf;
                                out_len = 0u;
                            }
                        }
                    } else if (sp.len > 0xA0000000u) {
                        l_err |= kExtFlagOvf;
                        out_len = 0u;
                    } else if (!tenzza::string::utf8_case::MeasureUtf8CaseSpan<ToUpper>(
                                   sp.ptr, sp.len, out_len)) {
                        bool row_ovf = false;
                        if (!MeasureUtf8CasePermissiveSpan<ToUpper>(
                                sp.ptr, sp.len, out_len, row_ovf)) {
                            l_err |= kExtFlagOvf;
                            out_len = 0u;
                        }
                    }
                }
                tbytes += static_cast<uint64_t>(out_len);
            }
            d_row_len[row] = out_len;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }

    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

template <bool ToUpper, bool HasFsst>
__global__ void UnicodeCasePass2Kernel(ExtStrInputDev src, uint64_t row_count,
                                       const volatile uint32_t *__restrict__ d_abort_flag,
                                       const uint32_t *__restrict__ d_offsets,
                                       const uint32_t *__restrict__ d_row_len,
                                       uint8_t *__restrict__ dst_data,
                                       uint32_t *__restrict__ d_cancel_out) {
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;

    const uint32_t tid = threadIdx.x;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            if (tid == 0u) atomicOr(d_cancel_out, 1u);
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        if (row < row_count) {
            const uint32_t out_len = d_row_len[row];
            if (out_len > 0u) {
                ExtStrRowRawOrFsst sp{};
                if (ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp) && sp.len > 0u) {
                    uint8_t *dp = dst_data + d_offsets[row];
                    if constexpr (HasFsst) {
                        if (sp.is_fsst != 0u) {
                            uint32_t check_len = 0u;
                            bool row_ovf = false;
                            if (MeasureUtf8CaseFsst<ToUpper>(sp, check_len, row_ovf)) {
                                CopyUtf8CaseFsst<ToUpper>(dp, sp);
                            } else {
                                uint8_t sbuf[kFsstStackBufBytes];
                                const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                    sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, sbuf, 0u);
                                CopyUtf8CasePermissiveSpan<ToUpper>(dp, sbuf, dec_n);
                            }
                        } else {
                            CopyUtf8CasePermissiveSpan<ToUpper>(dp, sp.ptr, sp.len);
                        }
                    } else {
                        CopyUtf8CasePermissiveSpan<ToUpper>(dp, sp.ptr, sp.len);
                    }
                }
            }
        }
    }
}

template <bool ToUpper>
int32_t LaunchUnicodeCase2Pass(const ExtStrInputDev &src_dev, uint64_t rows,
                               const uint64_t *d_filter_bits, TenzzaColumnView *dst_out,
                               int32_t device_id) {
    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedDeviceBuf b_offsets(device_id);
    ScopedDeviceBuf b_lengths(device_id);
    ScopedDeviceBuf b_valid(device_id);
    ScopedDeviceBuf b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, scan_temp, 1u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<UnicodeCaseMeta>(1u);
    uint32_t *d_cancel_flag = ba.Alloc<uint32_t>(1u);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_cancel_flag || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    auto *d_row_len = static_cast<uint32_t *>(b_lengths.ptr);
    auto *d_offsets = static_cast<uint32_t *>(b_offsets.ptr);
    auto *d_valid = static_cast<uint64_t *>(b_valid.ptr);
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    const uint32_t grid = GridBlocksFor(rows);
    const bool has_fsst = (src_dev.kind == kInVNativeFsst);

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemsetAsync(d_cancel_flag, 0, sizeof(uint32_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (has_fsst) {
        UnicodeCasePass1Kernel<ToUpper, true><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, rows, d_filter_bits, d_abort, d_row_len, d_offsets, d_valid, d_meta->flags,
            &d_meta->total_bytes);
    } else {
        UnicodeCasePass1Kernel<ToUpper, false><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, rows, d_filter_bits, d_abort, d_row_len, d_offsets, d_valid, d_meta->flags,
            &d_meta->total_bytes);
    }

    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<UnicodeCaseMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_row_len, d_offsets + 1,
                                                    scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if ((hm->flags[1] & kUcaseFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if ((hm->flags[1] & kExtFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (has_fsst) {
            UnicodeCasePass2Kernel<ToUpper, true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, rows, d_abort, d_offsets, d_row_len, static_cast<uint8_t *>(b_data.ptr),
                d_cancel_flag);
        } else {
            UnicodeCasePass2Kernel<ToUpper, false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, rows, d_abort, d_offsets, d_row_len, static_cast<uint8_t *>(b_data.ptr),
                d_cancel_flag);
        }
        auto *h_cancel = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cancel, d_cancel_flag, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (*h_cancel != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (any_null != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

template <bool ToUpper, bool Write>
__device__ __forceinline__ bool ConvertDictFsst(ExtStrRowRawOrFsst span, const uint32_t *widths,
                                                const uint64_t *folded, uint8_t *dst, uint32_t &length) {
    uint32_t pos = 0u;
    uint64_t produced = 0ULL;
    while (pos < span.len) {
        const uint8_t code = span.ptr[pos];
        uint32_t width;
        uint64_t word = 0ULL;
        if (code == 255u) {
            if (span.len - pos < 2u) return false;
            word = span.ptr[pos + 1u];
            if (word >= 128u) break;
            if constexpr (Write) word = FoldAsciiWord8<ToUpper>(word);
            width = 1u;
            pos += 2u;
        } else {
            width = widths[code];
            if (!width) break;
            if constexpr (Write) word = folded[code];
            ++pos;
        }
        if constexpr (Write) {
            uint8_t *target = dst + produced;
            if (width == 8u) {
                __builtin_memcpy(target, &word, 8u);
            } else {
                if (width & 4u) {
                    __builtin_memcpy(target, &word, 4u);
                    target += 4u;
                    word >>= 32u;
                }
                if (width & 2u) {
                    __builtin_memcpy(target, &word, 2u);
                    target += 2u;
                    word >>= 16u;
                }
                if (width & 1u) *target = static_cast<uint8_t>(word);
            }
        }
        produced += width;
    }
    if (pos < span.len) {
        span.ptr += pos;
        span.len -= pos;
        if constexpr (Write) {
            CopyUtf8CaseFsst<ToUpper>(dst + produced, span);
        } else {
            uint32_t suffix = 0u;
            bool overflow = false;
            if (!MeasureUtf8CaseFsst<ToUpper>(span, suffix, overflow)) return false;
            produced += suffix;
        }
    }
    if constexpr (!Write) length = static_cast<uint32_t>(produced);
    return produced <= kMaxU32;
}

template <bool ToUpper, bool Write>
__global__ void DictCaseKernel(tenzza::storage::internal::VNativeColView source,
                               const uint32_t *prefix, uint32_t count, uint32_t *lengths,
                               unsigned long long *meta, const uint32_t *offsets, uint8_t *data) {
    __shared__ uint32_t widths[256];
    __shared__ uint64_t folded[Write ? 256 : 1];
    const bool shared_table = source.num_segs == 1u && source.d_fsst_syms && source.d_fsst_slens &&
                              tenzza::storage::VNativeDictSegView::FromColView(
                                  source, source.d_segs[0]).HasGlobalFsstTables();
    if (shared_table) {
        const auto table = tenzza::storage::VNativeDictSegView::FromColView(source, source.d_segs[0]);
        for (uint32_t code = threadIdx.x; code < 255u; code += blockDim.x) {
            const uint32_t width = table.fsst_slens[code];
            uint64_t word = 0ULL;
            if (width && width <= 8u) {
                word = table.fsst_syms[code] & (~0ULL >> ((8u - width) * 8u));
            }
            widths[code] = width <= 8u && !(word & 0x8080808080808080ULL) ? width : 0u;
            if constexpr (Write) folded[code] = FoldAsciiWord8<ToUpper>(word & 0x7F7F7F7F7F7F7F7FULL);
        }
        __syncthreads();
    }
    unsigned long long bytes = 0;
    for (uint32_t id = blockIdx.x * blockDim.x + threadIdx.x; id < count;
         id += gridDim.x * blockDim.x) {
        uint32_t seg = 0, end = source.num_segs;
        while (seg + 1 < end) {
            const uint32_t mid = seg + (end - seg) / 2;
            if (prefix[mid] <= id) seg = mid;
            else end = mid;
        }
        const auto dict = tenzza::storage::VNativeDictSegView::FromColView(source, source.d_segs[seg]);
        const auto raw = dict.ReadEntryRaw(id - prefix[seg] + 1u);
        ExtStrRowRawOrFsst span{};
        span.ptr = raw.ptr;
        span.len = raw.len;
        span.is_fsst = raw.is_fsst;
        span.fsst_syms = dict.fsst_syms;
        span.fsst_slens = dict.fsst_slens;
        if constexpr (Write) {
            if (!span.len) continue;
            if (span.is_fsst && shared_table) {
                uint32_t unused = 0u;
                ConvertDictFsst<ToUpper, true>(span, widths, folded, data + offsets[id], unused);
            } else if (span.is_fsst) CopyUtf8CaseFsst<ToUpper>(data + offsets[id], span);
            else CopyUtf8CaseSpanFast<ToUpper>(data + offsets[id], span.ptr, span.len);
        } else {
            uint32_t len = 0;
            bool overflow = false;
            bool valid = !raw.is_null && (!span.len || span.ptr);
            if (valid && span.len && span.is_fsst && shared_table) {
                valid = ConvertDictFsst<ToUpper, false>(span, widths, folded, nullptr, len);
            } else if (valid && span.len) {
                valid = span.is_fsst ? dict.HasGlobalFsstTables() && MeasureUtf8CaseFsst<ToUpper>(span, len, overflow)
                                     : tenzza::string::utf8_case::MeasureUtf8CaseSpan<ToUpper>(span.ptr, span.len, len);
            }
            if (!valid) {
                atomicExch(meta + 1, 1ULL);
                len = 0;
            }
            lengths[id] = len;
            bytes += len;
        }
    }
    if constexpr (!Write) {
        __shared__ uint64_t sums[kBlockThreads];
        BlockAccumBytes(sums, bytes, meta);
        if (!blockIdx.x && !threadIdx.x) lengths[count] = 0;
    }
}

} // namespace

void LaunchDictCase(tenzza::storage::internal::VNativeColView source, const uint32_t *prefix,
                    uint32_t count, bool upper, uint32_t *lengths, unsigned long long *meta,
                    const uint32_t *offsets, uint8_t *data, hipStream_t stream) {
    const uint32_t grid = ext::GridBlocksFor(count);
    auto launch = [&]<bool Upper, bool Write>() {
        DictCaseKernel<Upper, Write><<<grid, ext::kBlockThreads, 0, stream>>>(
            source, prefix, count, lengths, meta, offsets, data);
    };
    if (upper) {
        if (data) launch.operator()<true, true>();
        else launch.operator()<true, false>();
    } else {
        if (data) launch.operator()<false, true>();
        else launch.operator()<false, false>();
    }
}
} // namespace tenzza::string::ucase

extern "C" int32_t tenzza_string_unicode_case_2pass(const TenzzaColumnView *src_col,
                                                    uint8_t to_upper, TenzzaColumnView *dst_out,
                                                    int32_t device_id) {
    using namespace tenzza::string::ext;
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    if (!src_col) return TENZZA_STRING_ERR_INVALID_ARG;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative_opt;
    std::shared_ptr<GpuVarcharDictCol> vdict_opt;
    ExtStrInputDev src_dev{};
    const int32_t res_rc = ResolveStringInput(*src_col, src_dev, pinned, &vnative_opt, &vdict_opt);
    if (res_rc != TENZZA_STRING_OK) return res_rc;

    const uint64_t rows = src_dev.row_count;
    if (rows == 0ULL) return TENZZA_STRING_OK;
    if (rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    const auto *d_filter_bits = reinterpret_cast<const uint64_t *>(src_col->_reserved_m2);
    if (to_upper != 0u) {
        return tenzza::string::ucase::LaunchUnicodeCase2Pass<true>(src_dev, rows, d_filter_bits,
                                                                   dst_out, device_id);
    }
    return tenzza::string::ucase::LaunchUnicodeCase2Pass<false>(src_dev, rows, d_filter_bits,
                                                                dst_out, device_id);
}
