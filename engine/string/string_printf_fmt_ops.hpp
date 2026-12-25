// SPDX-License-Identifier: Apache-2.0
// GPU Single-Arg Formatted Specifier Formatter for PRINTF and FORMAT:
//   - Width, fill char, align (<, >, ^), zero-pad (0), sign (+, space), alt (#), precision (.N)
//   - Integer bases: d/i, u, x, X, o, b (exact printf unsigned-hex vs fmt signed-hex semantics)
//   - Floating point: f, F, e, E, g, G with exact IEEE-754 decimal rounding (Dragon4 bigint)
//   - String width & precision (UTF-8 codepoint width)
// Portable NVIDIA CUDA & AMD ROCm HIP.
#pragma once

#include "common/text_and_format/float_format.hpp"
#include "common/text_and_format/printf_and_cast_rules.hpp"
#include "string/string_extended_ops_common.hpp"
#include "runtime/duckdb_semantics.hpp"

#include <cmath>

namespace tenzza::string::ext {
namespace r8_printf_fmt {

using FmtSpecDesc = tenzza::common::text::printf_cast::FmtSpecDesc;
using BigUIntDev = tenzza::common::text::printf_cast::BigUInt;

__device__ __forceinline__ int32_t ExtractExactDoubleDigitsDev(double v, bool fixed_mode,
                                                               int32_t req_param, uint8_t *digs,
                                                               int32_t max_digs, int32_t &exp10_out,
                                                               bool &unsup) {
    return tenzza::common::text::printf_cast::ExtractExactDoubleDigits(
        v, fixed_mode, req_param, digs, max_digs, exp10_out, unsup);
}

__device__ __forceinline__ uint64_t GrisuMul64Dev(uint64_t lhs, uint64_t rhs) {
    return tenzza::common::text::flt::GrisuMul(lhs, rhs);
}

__device__ __forceinline__ bool TryGrisuFixedDigitsDev(double v, bool fixed_mode,
                                                       int32_t req_param, uint8_t *digs,
                                                       int32_t max_digs, int32_t &nd_out,
                                                       int32_t &exp10_out) {
    return tenzza::common::text::printf_cast::TryGrisuFixedDigits(
        v, fixed_mode, req_param, digs, max_digs, nd_out, exp10_out);
}

__device__ __forceinline__ uint32_t WritePaddedDev(const uint8_t *prefix, uint32_t pfx_len,
                                                   const uint8_t *body, uint32_t body_len,
                                                   uint32_t display_w, const FmtSpecDesc &sp,
                                                   bool is_num, uint8_t *dst_or_null) {
    return tenzza::common::text::printf_cast::WritePadded(
        prefix, pfx_len, body, body_len, display_w, sp, is_num, dst_or_null);
}

__device__ __forceinline__ uint32_t FormatIntArgDev(uint64_t raw_u64, bool is_signed_type,
                                                    const FmtSpecDesc &sp, uint8_t *dst_or_null) {
    return tenzza::common::text::printf_cast::FormatIntArg(raw_u64, is_signed_type, sp, dst_or_null);
}

__device__ __forceinline__ uint32_t FormatFloatArgDev(double v, const FmtSpecDesc &sp,
                                                      uint8_t *dst_or_null, bool &unsup) {
    return tenzza::common::text::printf_cast::FormatFloatArg(v, sp, dst_or_null, unsup);
}

__device__ __forceinline__ uint32_t FormatStrArgDev(const uint8_t *p, uint32_t len,
                                                    const FmtSpecDesc &sp, uint8_t *dst_or_null,
                                                    bool &unsup) {
    return tenzza::common::text::printf_cast::FormatStrArg(p, len, sp, dst_or_null, unsup);
}

__device__ __forceinline__ uint64_t ReadNumAsU64Dev(const void *d_data, uint8_t dtype, uint64_t r,
                                                    bool &is_signed_out, bool &is_float_out,
                                                    double &fval_out) {
    is_signed_out = false;
    is_float_out = false;
    fval_out = 0.0;
    switch (dtype) {
    case TENZZA_DTYPE_I8: is_signed_out = true; return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(d_data)[r]));
    case TENZZA_DTYPE_I16: is_signed_out = true; return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(d_data)[r]));
    case TENZZA_DTYPE_I32: is_signed_out = true; return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(d_data)[r]));
    case TENZZA_DTYPE_I64: is_signed_out = true; return static_cast<uint64_t>(static_cast<const int64_t *>(d_data)[r]);
    case TENZZA_DTYPE_U8: return static_cast<uint64_t>(static_cast<const uint8_t *>(d_data)[r]);
    case TENZZA_DTYPE_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(d_data)[r]);
    case TENZZA_DTYPE_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(d_data)[r]);
    case TENZZA_DTYPE_U64: return static_cast<const uint64_t *>(d_data)[r];
    case TENZZA_DTYPE_F32: is_float_out = true; fval_out = static_cast<double>(static_cast<const float *>(d_data)[r]); return 0ULL;
    case TENZZA_DTYPE_F64: is_float_out = true; fval_out = static_cast<const double *>(d_data)[r]; return 0ULL;
    default: return 0ULL;
    }
}

__global__ void PrintfFmtNumMeasureKernel(const void *d_data, const uint64_t *d_valid,
                                          uint64_t src_rows, uint8_t dtype, FmtSpecDesc sp,
                                          const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            if (!active || d_data == nullptr || !tenzza::runtime::prim::BitmaskRowValid(d_valid, sr)) {
                l_null = 1u;
            } else {
                vf = 1u;
                bool is_s = false, is_f = false, unsup = false;
                double fv = 0.0;
                const uint64_t u = ReadNumAsU64Dev(d_data, dtype, sr, is_s, is_f, fv);
                if (is_f) out_len = FormatFloatArgDev(fv, sp, nullptr, unsup);
                else out_len = FormatIntArgDev(u, is_s, sp, nullptr);
                if (unsup) l_err |= kExtFlagUnsup;
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void PrintfFmtNumWriteKernel(const void *d_data, uint64_t src_rows, uint8_t dtype,
                                        FmtSpecDesc sp, const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                        uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
        bool is_s = false, is_f = false, unsup = false;
        double fv = 0.0;
        const uint64_t u = ReadNumAsU64Dev(d_data, dtype, sr, is_s, is_f, fv);
        uint8_t *dst = dst_chars + dst_offsets[row];
        if (is_f) (void)FormatFloatArgDev(fv, sp, dst, unsup);
        else (void)FormatIntArgDev(u, is_s, sp, dst);
    }
}

template <bool SrcFsst>
__global__ void PrintfFmtStrMeasureKernel(ExtStrInputDev src, FmtSpecDesc sp_desc,
                                          const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                } else {
                    bool unsup = false;
                    out_len = FormatStrArgDev(ptr, slen, sp_desc, nullptr, unsup);
                    if (unsup) l_err |= kExtFlagUnsup;
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void PrintfFmtStrWriteKernel(ExtStrInputDev src, FmtSpecDesc sp_desc,
                                        const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                        uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                            SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    bool unsup = false;
                    (void)FormatStrArgDev(ptr, slen, sp_desc, dst_chars + dst_offsets[row], unsup);
                }
            }
        }
    }
}

inline int32_t EvalPrintfFmtHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                 const char *h_desc, uint32_t desc_len, uint8_t sep_is_null,
                                 TenzzaColumnView *dst_out, int32_t device_id) {
    if (!inputs || num_inputs == 0u || !h_desc || desc_len < sizeof(FmtSpecDesc)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    FmtSpecDesc sp_desc{};
    std::memcpy(&sp_desc, h_desc, sizeof(sp_desc));
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    const TenzzaColumnView &in0 = inputs[0];
    const bool is_str = (in0.dtype == TENZZA_DTYPE_VARCHAR);
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    ExtStrInputDev src_str{};
    uint64_t nrows = in0.row_count;
    if (is_str) {
        const int32_t src_rc = ResolveStringInput(in0, src_str, pinned);
        if (src_rc != TENZZA_STRING_OK) return src_rc;
        nrows = src_str.row_count;
    } else if (in0.storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (has_fv && fr > nrows) nrows = fr;
    if (in0.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;

    const size_t scan_count = static_cast<size_t>(nrows);
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    ScopedDeviceBuf b_offs(device_id), b_lens(device_id), b_valid(device_id), b_data(device_id);
    if (!b_offs.Alloc((nrows + 1ULL) * sizeof(uint32_t)) ||
        !b_lens.Alloc(nrows * sizeof(uint32_t)) ||
        !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
                        AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (!d_meta || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    if (is_str) {
        if (src_str.kind == kInVNativeFsst) {
            PrintfFmtStrMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_str, sp_desc, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            PrintfFmtStrMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_str, sp_desc, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    } else {
        PrintfFmtNumMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            in0.d_data, in0.d_valid_bits, in0.row_count, static_cast<uint8_t>(in0.dtype), sp_desc,
            d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(), b_valid.As<uint64_t>(),
            d_meta->flags, &d_meta->total_bytes);
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (is_str) {
            if (src_str.kind == kInVNativeFsst) {
                PrintfFmtStrWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_str, sp_desc, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
            } else {
                PrintfFmtStrWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_str, sp_desc, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
            }
        } else {
            PrintfFmtNumWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                in0.d_data, in0.row_count, static_cast<uint8_t>(in0.dtype), sp_desc,
                b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = b_offs.As<uint32_t>(); b_offs.Release();
    dst_out->d_lens = b_lens.As<uint32_t>(); b_lens.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

} // namespace r8_printf_fmt
} // namespace tenzza::string::ext
