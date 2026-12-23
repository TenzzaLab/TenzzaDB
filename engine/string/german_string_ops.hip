// SPDX-License-Identifier: Apache-2.0
// GPU kernels and internal C++ builder API for TenzzaGermanStr16 unified 16-byte string views.
// Handles FLAT (offsets+chars), VARCHAR_DICT, and VARCHAR_NATIVE_REF (uncompressed/local-dict)
// in one coalesced 128-bit-store pass, cleanly declining FSST segments via out_supported=false.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "string/german_string.hpp"

#include <cstdint>

namespace tenzza::string::german {
namespace {

constexpr uint32_t kGermanBlockThreads = 256u;
constexpr uint32_t kGermanMaxGridBlocks = 65535u;

inline uint32_t GermanGridFor(uint64_t n) {
    if (n == 0ULL) return 0u;
    const uint64_t b = (n + kGermanBlockThreads - 1ULL) / kGermanBlockThreads;
    return static_cast<uint32_t>(b > kGermanMaxGridBlocks ? kGermanMaxGridBlocks : b);
}

__device__ __forceinline__ bool GermanFlatRowValid(const uint64_t *valid_bits, uint8_t has_nulls,
                                                   uint64_t row) {
    if (has_nulls == 0u || valid_bits == nullptr) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__global__ void CheckVNativeGermanSupportedKernel(
    const tenzza::storage::internal::VarcharNativeSegDesc *d_segs, uint32_t num_segs,
    uint32_t *d_unsupported_flag) {
    for (uint32_t s = blockIdx.x * kGermanBlockThreads + threadIdx.x; s < num_segs;
         s += gridDim.x * kGermanBlockThreads) {
        if (d_segs[s].encoding == TENZZA_VNATIVE_SEG_FSST ||
            d_segs[s].encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
            atomicOr(d_unsupported_flag, 1u);
            return;
        }
    }
}

struct VNativeBuildCursor {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint64_t row_start = 0ULL;
    uint64_t row_end = 0ULL;
};

__device__ __forceinline__ tenzza::tl::VarcharNativeRowSpan ReadFlexForGermanDev(
    const tenzza::storage::internal::FlexStrColDev &flex, uint64_t row_id,
    VNativeBuildCursor &cur) {
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    if (flex.kind == 1) {
        uint64_t eff_row = row_id;
        if (flex.d_row_ids != nullptr) {
            const int32_t mapped = flex.d_row_ids[row_id];
            if (mapped < 0) {
                tenzza::tl::VarcharNativeRowSpan nul{};
                nul.is_null = 1u;
                return nul;
            }
            eff_row = static_cast<uint64_t>(mapped);
        }
        if (cur.seg_idx == 0xFFFFFFFFu || eff_row < cur.row_start || eff_row >= cur.row_end) {
            uint32_t r_tmp = 0u;
            const uint32_t sidx =
                tenzza::storage::internal::FindVNativeSegDev(flex.vn, eff_row, r_tmp);
            if (sidx == 0xFFFFFFFFu) {
                tenzza::tl::VarcharNativeRowSpan nul{};
                nul.is_null = 1u;
                return nul;
            }
            const auto &seg = flex.vn.d_segs[sidx];
            cur.seg_idx = sidx;
            cur.row_start = seg.row_start;
            cur.row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
        }
        return tenzza::storage::internal::ReadVNativeSegRowDev(
            flex.vn, cur.seg_idx, static_cast<uint32_t>(eff_row - cur.row_start), sym, slen);
    }
    return tenzza::storage::internal::ReadFlexStrRowDev(flex, row_id, sym, slen);
}

__global__ void BuildGermanStringViewFromFlexKernel(GermanStrBuildInputDev src, uint64_t num_rows,
                                                    TenzzaGermanStr16 *__restrict__ d_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kGermanBlockThreads;
    VNativeBuildCursor cur{};
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kGermanBlockThreads + threadIdx.x;
         slot < num_rows; slot += stride) {
        const uint64_t row =
            (src.d_compact_to_row != nullptr) ? static_cast<uint64_t>(src.d_compact_to_row[slot]) : slot;
        if (src.source_kind == 0) {
            if (!GermanFlatRowValid(src.d_valid_bits, src.has_nulls, row)) {
                StoreGermanStr16(d_out, slot, MakeGermanStrNull());
                continue;
            }
            const uint32_t off = src.d_offsets[row];
            const uint32_t len =
                (src.d_lengths != nullptr) ? src.d_lengths[row] : (src.d_offsets[row + 1u] - off);
            const uint8_t *ptr = (len > 0u && src.d_chars != nullptr) ? (src.d_chars + off) : nullptr;
            StoreGermanStr16(d_out, slot, MakeGermanStr16(ptr, len));
        } else {
            const auto sp = ReadFlexForGermanDev(src.flex, row, cur);
            if (sp.is_null != 0u || sp.is_fsst != 0u || sp.len == kGermanStrNullLen) {
                StoreGermanStr16(d_out, slot, MakeGermanStrNull());
            } else {
                StoreGermanStr16(d_out, slot, MakeGermanStr16(sp.ptr, sp.len));
            }
        }
    }
}

} // namespace

hipError_t BuildGermanStringView(const GermanStrBuildInputDev &src, uint64_t num_rows,
                                 TenzzaGermanStr16 *d_out, bool &out_supported,
                                 hipStream_t stream, uint32_t *d_scratch_flag_or_null) {
    out_supported = false;
    if (num_rows == 0ULL) {
        out_supported = true;
        return hipSuccess;
    }
    if (d_out == nullptr) {
        return hipSuccess;
    }
    if (src.source_kind == 0) {
        if (src.d_offsets == nullptr) {
            return hipSuccess;
        }
        out_supported = true;
        BuildGermanStringViewFromFlexKernel<<<GermanGridFor(num_rows), kGermanBlockThreads, 0, stream>>>(
            src, num_rows, d_out);
        return hipGetLastError();
    }
    if (src.flex.kind == 2) {
        if (src.flex.d_dict_codes == nullptr) {
            return hipSuccess;
        }
        out_supported = true;
        BuildGermanStringViewFromFlexKernel<<<GermanGridFor(num_rows), kGermanBlockThreads, 0, stream>>>(
            src, num_rows, d_out);
        return hipGetLastError();
    }
    if (src.flex.kind == 1) {
        if (src.flex.vn.num_segs == 0u || src.flex.vn.d_segs == nullptr) {
            return hipSuccess;
        }
        uint32_t *d_flag = d_scratch_flag_or_null;
        bool owned_flag = false;
        if (d_flag == nullptr) {
            const hipError_t aerr = hipMalloc(&d_flag, sizeof(uint32_t));
            if (aerr != hipSuccess || d_flag == nullptr) {
                (void)hipGetLastError();
                return (aerr != hipSuccess) ? aerr : hipErrorOutOfMemory;
            }
            owned_flag = true;
        }
        auto cleanup = [&]() {
            if (owned_flag && d_flag != nullptr) {
                (void)hipFree(d_flag);
                d_flag = nullptr;
            }
        };
        hipError_t err = hipMemsetAsync(d_flag, 0, sizeof(uint32_t), stream);
        if (err != hipSuccess) {
            cleanup();
            return err;
        }
        const uint32_t chk_grid = GermanGridFor(src.flex.vn.num_segs);
        CheckVNativeGermanSupportedKernel<<<chk_grid, kGermanBlockThreads, 0, stream>>>(
            src.flex.vn.d_segs, src.flex.vn.num_segs, d_flag);
        err = hipGetLastError();
        if (err != hipSuccess) {
            cleanup();
            return err;
        }
        uint32_t h_unsupported = 0u;
        err = hipMemcpyAsync(&h_unsupported, d_flag, sizeof(uint32_t), hipMemcpyDeviceToHost, stream);
        if (err == hipSuccess) {
            err = hipStreamSynchronize(stream);
        }
        cleanup();
        if (err != hipSuccess) {
            return err;
        }
        if (h_unsupported != 0u) {
            out_supported = false;
            return hipSuccess;
        }
        out_supported = true;
        BuildGermanStringViewFromFlexKernel<<<GermanGridFor(num_rows), kGermanBlockThreads, 0, stream>>>(
            src, num_rows, d_out);
        return hipGetLastError();
    }
    return hipSuccess;
}

hipError_t BuildGermanStringViewFromFlex(const tenzza::storage::internal::FlexStrColDev &flex,
                                         uint64_t num_rows, TenzzaGermanStr16 *d_out,
                                         bool &out_supported, hipStream_t stream,
                                         const uint32_t *d_compact_to_row,
                                         uint32_t *d_scratch_flag_or_null) {
    GermanStrBuildInputDev src{};
    src.source_kind = 1;
    src.d_compact_to_row = d_compact_to_row;
    src.flex = flex;
    return BuildGermanStringView(src, num_rows, d_out, out_supported, stream,
                                 d_scratch_flag_or_null);
}

hipError_t BuildGermanStringViewFromFlat(const uint8_t *d_chars, const uint32_t *d_offsets,
                                         const uint32_t *d_lengths, const uint64_t *d_valid_bits,
                                         uint8_t has_nulls, uint64_t num_rows,
                                         TenzzaGermanStr16 *d_out, hipStream_t stream,
                                         const uint32_t *d_compact_to_row) {
    GermanStrBuildInputDev src{};
    src.source_kind = 0;
    src.has_nulls = has_nulls;
    src.d_chars = d_chars;
    src.d_offsets = d_offsets;
    src.d_lengths = d_lengths;
    src.d_valid_bits = d_valid_bits;
    src.d_compact_to_row = d_compact_to_row;
    bool supported = false;
    return BuildGermanStringView(src, num_rows, d_out, supported, stream, nullptr);
}

} // namespace tenzza::string::german
