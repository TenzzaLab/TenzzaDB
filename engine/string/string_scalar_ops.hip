// SPDX-License-Identifier: Apache-2.0
// Dynamic Scalar GPU String & Math Operators (CUDA & AMD ROCm HIP portable):
//   - Dynamic LIKE / NOT LIKE / ILIKE / NOT ILIKE (with optional ESCAPE column)
//   - Dynamic SPLIT_PART(str, delim, idx), REPLACE(str, from, to), TRIM/LTRIM/RTRIM(str[, chars])
//   - UTF-8 LPAD / RPAD, TRANSLATE, ASCII, UNICODE, CHR
//   - RFC 1321 MD5 hex and DuckDB HashBytes (HASH(VARCHAR))
//   - IEEE-754 DOUBLE math functions (LOG2, CBRT, SIN, COS, TAN, ASIN, ACOS, ATAN, ATAN2, DEGREES, RADIANS)

#include "string/string_extended_ops_common.hpp"

#include <cmath>

namespace tenzza::string::ext {
namespace {

constexpr uint32_t kScalarFsstStackBuf = 2048u;
constexpr uint32_t kScalarFlagRangeErr = 4u;
constexpr uint32_t kScalarFlagInvalidInput = 8u;
constexpr uint32_t kScalarFlagSyntaxErr = 16u;
constexpr int64_t kScalarI64Max = 9223372036854775807LL;
constexpr uint64_t kDuckDbNullHash = 0xbf58476d1ce4e5b9ULL;
constexpr double kDuckDbPi = 3.14159265358979323846;

struct ScalarOpMeta {
    uint32_t flags[2]; // [0]: any NULL, [1]: ovf/unsup/range/invalid/syntax
    unsigned long long total_bytes;
};
static_assert(sizeof(ScalarOpMeta) == 16u, "unexpected scalar op metadata layout");

inline bool FinishScalarMeasure(hipStream_t stream, void *temp, size_t temp_bytes,
                                const uint32_t *lengths, uint32_t *offsets, size_t rows,
                                const ScalarOpMeta *device, ScalarOpMeta *host) {
    return !HipFail(hipGetLastError()) &&
           !HipFail(tenzza::runtime::prim::InclusiveSum(temp, temp_bytes, lengths, offsets + 1,
                                                        rows, stream)) &&
           !HipFail(hipMemcpyAsync(host, device, sizeof(*host), hipMemcpyDeviceToHost, stream)) &&
           !HipFail(hipStreamSynchronize(stream));
}

inline int32_t MapScalarErrorFlags(uint32_t err_flags, TenzzaColumnView *dst_out) {
    if ((err_flags & kScalarFlagSyntaxErr) != 0u) {
        dst_out->has_nulls = 4u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((err_flags & kScalarFlagInvalidInput) != 0u) {
        dst_out->has_nulls = 3u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((err_flags & kScalarFlagRangeErr) != 0u) {
        dst_out->has_nulls = 2u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((err_flags & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((err_flags & kExtFlagOvf) != 0u) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    return TENZZA_STRING_OK;
}

struct ScalarIntInputDev {
    const void *d_data = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    uint64_t row_count = 0ULL;
    uint8_t dtype = TENZZA_DTYPE_I64;
    uint8_t const_null = 0u;
    uint8_t _pad[6]{};
};

inline int32_t ResolveScalarIntInput(const TenzzaColumnView &col, ScalarIntInputDev &out) {
    out = ScalarIntInputDev{};
    if (col.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
    const int32_t dt = col.dtype;
    if (dt != TENZZA_DTYPE_I8 && dt != TENZZA_DTYPE_I16 && dt != TENZZA_DTYPE_I32 &&
        dt != TENZZA_DTYPE_I64 && dt != TENZZA_DTYPE_U8 && dt != TENZZA_DTYPE_U16 &&
        dt != TENZZA_DTYPE_U32 && dt != TENZZA_DTYPE_U64) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    out.row_count = col.row_count;
    out.dtype = static_cast<uint8_t>(dt);
    if (col.row_count == 1ULL && col.has_nulls != 0u && !col.d_data && !col.d_valid_bits) {
        out.const_null = 1u;
        return TENZZA_STRING_OK;
    }
    if (col.row_count > 0ULL && !col.d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    out.d_data = col.d_data;
    out.d_valid_bits = col.d_valid_bits;
    return TENZZA_STRING_OK;
}

__device__ __forceinline__ bool ReadScalarIntRowDev(const ScalarIntInputDev &in, uint64_t row,
                                                    int64_t &val_out, bool &u64_hi_out) {
    u64_hi_out = false;
    val_out = 0LL;
    if (in.const_null != 0u || in.row_count == 0ULL) return false;
    const uint64_t r = (in.row_count == 1ULL) ? 0ULL : row;
    if (!tenzza::runtime::prim::BitmaskRowValid(in.d_valid_bits, r)) return false;
    switch (in.dtype) {
    case TENZZA_DTYPE_I8:
        val_out = static_cast<int64_t>(static_cast<const int8_t *>(in.d_data)[r]);
        return true;
    case TENZZA_DTYPE_I16:
        val_out = static_cast<int64_t>(static_cast<const int16_t *>(in.d_data)[r]);
        return true;
    case TENZZA_DTYPE_I32:
        val_out = static_cast<int64_t>(static_cast<const int32_t *>(in.d_data)[r]);
        return true;
    case TENZZA_DTYPE_I64:
        val_out = static_cast<const int64_t *>(in.d_data)[r];
        return true;
    case TENZZA_DTYPE_U8:
        val_out = static_cast<int64_t>(static_cast<const uint8_t *>(in.d_data)[r]);
        return true;
    case TENZZA_DTYPE_U16:
        val_out = static_cast<int64_t>(static_cast<const uint16_t *>(in.d_data)[r]);
        return true;
    case TENZZA_DTYPE_U32:
        val_out = static_cast<int64_t>(static_cast<const uint32_t *>(in.d_data)[r]);
        return true;
    case TENZZA_DTYPE_U64: {
        const uint64_t uv = static_cast<const uint64_t *>(in.d_data)[r];
        if (uv > static_cast<uint64_t>(kScalarI64Max)) {
            u64_hi_out = true;
            val_out = kScalarI64Max;
        } else {
            val_out = static_cast<int64_t>(uv);
        }
        return true;
    }
    default:
        return false;
    }
}

struct ScalarF64InputDev {
    const double *d_data = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    uint64_t row_count = 0ULL;
    uint8_t const_null = 0u;
    uint8_t _pad[7]{};
};

inline int32_t ResolveScalarF64Input(const TenzzaColumnView &col, ScalarF64InputDev &out) {
    out = ScalarF64InputDev{};
    if (col.storage_kind != TENZZA_STORAGE_FLAT || col.dtype != TENZZA_DTYPE_F64) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    out.row_count = col.row_count;
    if (col.row_count == 1ULL && col.has_nulls != 0u && !col.d_data && !col.d_valid_bits) {
        out.const_null = 1u;
        return TENZZA_STRING_OK;
    }
    if (col.row_count > 0ULL && !col.d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    out.d_data = static_cast<const double *>(col.d_data);
    out.d_valid_bits = col.d_valid_bits;
    return TENZZA_STRING_OK;
}

__device__ __forceinline__ bool ReadScalarF64RowDev(const ScalarF64InputDev &in, uint64_t row,
                                                    double &val_out) {
    val_out = 0.0;
    if (in.const_null != 0u || in.row_count == 0ULL) return false;
    const uint64_t r = (in.row_count == 1ULL) ? 0ULL : row;
    if (!tenzza::runtime::prim::BitmaskRowValid(in.d_valid_bits, r)) return false;
    val_out = in.d_data[r];
    return true;
}

__device__ __forceinline__ bool DecodeScalarRawOrFsstDev(const ExtStrRowRawOrFsst &sp,
                                                         uint8_t *stack_buf, uint32_t stack_cap,
                                                         const uint8_t *&ptr_out,
                                                         uint32_t &len_out) {
    if (!sp.is_fsst) {
        ptr_out = sp.ptr;
        len_out = sp.len;
        return true;
    }
    const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
    if (dlen == 0ULL) {
        ptr_out = nullptr;
        len_out = 0u;
        return true;
    }
    if (stack_buf == nullptr || dlen > static_cast<uint64_t>(stack_cap)) {
        ptr_out = nullptr;
        len_out = 0u;
        return false;
    }
    len_out = tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens,
                                           stack_buf, 0u);
    ptr_out = stack_buf;
    return true;
}

__device__ __forceinline__ uint8_t AsciiToLowerByteDev(uint8_t b) {
    return (b >= static_cast<uint8_t>('A') && b <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(b + 32u)
               : b;
}

__device__ __forceinline__ bool DecodeUtf8CpStrictDev(const uint8_t *p, uint32_t i, uint32_t len,
                                                      uint32_t &cp_out, uint32_t &cp_len_out) {
    cp_out = 0u;
    cp_len_out = 1u;
    if (i >= len || p == nullptr) return false;
    const uint8_t b0 = p[i];
    if (b0 < 0x80u) {
        cp_out = static_cast<uint32_t>(b0);
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) return false;
        const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6u) |
                            static_cast<uint32_t>(p[i + 1u] & 0x3Fu);
        if (cp < 0x80u) return false;
        cp_out = cp;
        cp_len_out = 2u;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (i + 2u >= len || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u) {
            return false;
        }
        const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12u) |
                            ((static_cast<uint32_t>(p[i + 1u] & 0x3Fu)) << 6u) |
                            static_cast<uint32_t>(p[i + 2u] & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        cp_out = cp;
        cp_len_out = 3u;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (i + 3u >= len || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u ||
            (p[i + 3u] & 0xC0u) != 0x80u) {
            return false;
        }
        const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u)) << 18u) |
                            ((static_cast<uint32_t>(p[i + 1u] & 0x3Fu)) << 12u) |
                            ((static_cast<uint32_t>(p[i + 2u] & 0x3Fu)) << 6u) |
                            static_cast<uint32_t>(p[i + 3u] & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return false;
        cp_out = cp;
        cp_len_out = 4u;
        return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t DecodeUtf8CpLooseDev(const uint8_t *p, uint32_t i, uint32_t len,
                                                         uint32_t &cp_len_out) {
    uint32_t cp = 0u;
    if (DecodeUtf8CpStrictDev(p, i, len, cp, cp_len_out)) return cp;
    cp_len_out = 1u;
    return (i < len && p != nullptr) ? static_cast<uint32_t>(p[i]) : 0u;
}

__device__ __forceinline__ bool EncodeUtf8CpDev(int64_t cp, uint8_t out[4], uint32_t &len_out) {
    if (cp < 0LL || cp > 0x10FFFFLL || (cp >= 0xD800LL && cp <= 0xDFFFLL)) {
        len_out = 0u;
        return false;
    }
    const uint32_t u = static_cast<uint32_t>(cp);
    if (u <= 0x7Fu) {
        out[0] = static_cast<uint8_t>(u);
        len_out = 1u;
    } else if (u <= 0x7FFu) {
        out[0] = static_cast<uint8_t>(0xC0u | (u >> 6u));
        out[1] = static_cast<uint8_t>(0x80u | (u & 0x3Fu));
        len_out = 2u;
    } else if (u <= 0xFFFFu) {
        out[0] = static_cast<uint8_t>(0xE0u | (u >> 12u));
        out[1] = static_cast<uint8_t>(0x80u | ((u >> 6u) & 0x3Fu));
        out[2] = static_cast<uint8_t>(0x80u | (u & 0x3Fu));
        len_out = 3u;
    } else {
        out[0] = static_cast<uint8_t>(0xF0u | (u >> 18u));
        out[1] = static_cast<uint8_t>(0x80u | ((u >> 12u) & 0x3Fu));
        out[2] = static_cast<uint8_t>(0x80u | ((u >> 6u) & 0x3Fu));
        out[3] = static_cast<uint8_t>(0x80u | (u & 0x3Fu));
        len_out = 4u;
    }
    return true;
}

// Exact 17 Unicode UTF8PROC_CATEGORY_ZS whitespace codepoints verified against utf8proc_data.cpp.
__device__ __forceinline__ bool IsUnicodeZsCpDev(uint32_t cp) {
    if (cp == 0x0020u || cp == 0x00A0u || cp == 0x1680u || cp == 0x202Fu || cp == 0x205Fu ||
        cp == 0x3000u) {
        return true;
    }
    return (cp >= 0x2000u && cp <= 0x200Au);
}

// ---------------------------------------------------------------------------
// 1. Dynamic LIKE / NOT LIKE / ILIKE / NOT ILIKE (+ optional ESCAPE column)
// ---------------------------------------------------------------------------

// Returns: 0 = no match, 1 = match, -1 = syntax error (trailing escape), -2 = non-ASCII ILIKE
__device__ __forceinline__ int MatchSqlLikeDev(const uint8_t *s, uint32_t slen, const uint8_t *p,
                                               uint32_t plen, bool has_escape, uint8_t esc,
                                               bool case_insensitive) {
    if (case_insensitive) {
        if (has_escape && esc >= 0x80u) return -2;
        for (uint32_t i = 0u; i < slen; ++i) {
            if (s[i] >= 0x80u) return -2;
        }
        for (uint32_t i = 0u; i < plen; ++i) {
            if (p[i] >= 0x80u) return -2;
        }
    }

    uint32_t si = 0u;
    uint32_t pi = 0u;
    uint32_t star_p = 0xFFFFFFFFu;
    uint32_t star_s = 0u;

    while (si < slen) {
        if (pi < plen) {
            const uint8_t pc = case_insensitive ? AsciiToLowerByteDev(p[pi]) : p[pi];
            if (has_escape && pc == esc) {
                ++pi;
                if (pi == plen) return -1;
                const uint8_t lit = case_insensitive ? AsciiToLowerByteDev(p[pi]) : p[pi];
                const uint8_t sc = case_insensitive ? AsciiToLowerByteDev(s[si]) : s[si];
                if (sc == lit) {
                    ++pi;
                    ++si;
                    continue;
                }
            } else if (pc == static_cast<uint8_t>('%')) {
                while (pi < plen && p[pi] == static_cast<uint8_t>('%')) ++pi;
                if (pi == plen) return 1;
                star_p = pi;
                star_s = si;
                continue;
            } else if (pc == static_cast<uint8_t>('_')) {
                ++pi;
                ++si;
                if (!case_insensitive) {
                    while (si < slen && (s[si] & 0xC0u) == 0x80u) ++si;
                }
                continue;
            } else {
                const uint8_t sc = case_insensitive ? AsciiToLowerByteDev(s[si]) : s[si];
                if (sc == pc) {
                    ++pi;
                    ++si;
                    continue;
                }
            }
        }
        if (star_p != 0xFFFFFFFFu) {
            ++star_s;
            si = star_s;
            pi = star_p;
            continue;
        }
        return 0;
    }
    while (pi < plen && p[pi] == static_cast<uint8_t>('%')) ++pi;
    return (pi == plen) ? 1 : 0;
}

template <bool AnyFsst>
__global__ void DynamicLike2ColKernel(ExtStrInputDev hay, ExtStrInputDev pat, ExtStrInputDev esc,
                                      uint8_t has_esc_col, uint8_t case_insensitive,
                                      uint8_t negated, const uint64_t *__restrict__ d_filter_bits,
                                      uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_hay_cache;
    __shared__ BlockVNativeSegCache s_pat_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    const bool cache_hay = (hay.row_count > 1ULL);
    const bool cache_pat = (pat.row_count > 1ULL);

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_hay) LoadBlockVNativeSegCache(hay, br, row_count, s_hay_cache);
        if (cache_pat) LoadBlockVNativeSegCache(pat, br, row_count, s_pat_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                ExtStrRowRawOrFsst hsp{};
                ExtStrRowRawOrFsst psp{};
                ExtStrRowRawOrFsst esp{};
                const bool h_ok = ReadExtStrRowSpanCachedDev(
                    hay, row, cache_hay ? &s_hay_cache : nullptr, hsp);
                const bool p_ok = h_ok && ReadExtStrRowSpanCachedDev(
                                              pat, row, cache_pat ? &s_pat_cache : nullptr, psp);
                const bool e_ok = p_ok && (!has_esc_col || ReadExtStrRowSpanDev(esc, row, esp));
                if (!e_ok) {
                    l_null = 1u;
                    dst_bool[row] = 0u;
                } else {
                    vf = 1u;
                    uint8_t hbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    uint8_t pbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    uint8_t ebuf[AnyFsst ? 16u : 1u];
                    const uint8_t *hptr = nullptr;
                    const uint8_t *pptr = nullptr;
                    const uint8_t *eptr = nullptr;
                    uint32_t hlen = 0u;
                    uint32_t plen = 0u;
                    uint32_t elen = 0u;
                    const bool dh = DecodeScalarRawOrFsstDev(
                        hsp, AnyFsst ? hbuf : nullptr, AnyFsst ? kScalarFsstStackBuf : 0u,
                        hptr, hlen);
                    const bool dp = dh && DecodeScalarRawOrFsstDev(
                                              psp, AnyFsst ? pbuf : nullptr,
                                              AnyFsst ? kScalarFsstStackBuf : 0u, pptr, plen);
                    bool de = dp;
                    if (dp && has_esc_col) {
                        de = DecodeScalarRawOrFsstDev(esp, AnyFsst ? ebuf : nullptr,
                                                      AnyFsst ? 16u : 0u, eptr, elen);
                    }
                    if (!de) {
                        l_err |= kExtFlagUnsup;
                        dst_bool[row] = 0u;
                    } else if (has_esc_col && elen > 1u) {
                        l_err |= kScalarFlagSyntaxErr;
                        dst_bool[row] = 0u;
                    } else {
                        const bool use_esc = (has_esc_col != 0u);
                        const uint8_t esc_ch = (use_esc && elen == 1u) ? eptr[0] : 0u;
                        const int mr = MatchSqlLikeDev(hptr, hlen, pptr, plen, use_esc, esc_ch,
                                                       case_insensitive != 0u);
                        if (mr == -1) {
                            l_err |= kScalarFlagSyntaxErr;
                            dst_bool[row] = 0u;
                        } else if (mr == -2) {
                            l_err |= kExtFlagUnsup;
                            dst_bool[row] = 0u;
                        } else {
                            dst_bool[row] =
                                (negated != 0u) ? static_cast<uint8_t>(1 - mr)
                                                : static_cast<uint8_t>(mr);
                        }
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// 2. Dynamic SPLIT_PART(str, delim, idx) Kernels
// ---------------------------------------------------------------------------

template <bool AnyFsst>
__global__ void DynamicSplitPartMeasureKernel(ExtStrInputDev src, ExtStrInputDev delim,
                                              ScalarIntInputDev idx_col, uint8_t coalesce_null,
                                              const uint64_t *__restrict__ d_filter_bits,
                                              uint64_t row_count, uint32_t *__restrict__ d_rel_off,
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

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst ssp{};
                ExtStrRowRawOrFsst dsp{};
                int64_t part_idx = 0LL;
                bool u_hi = false;
                const bool s_ok = ReadExtStrRowSpanCachedDev(
                    src, row, cache_src ? &s_src_cache : nullptr, ssp);
                const bool d_ok = ReadExtStrRowSpanDev(delim, row, dsp);
                const bool i_ok = ReadScalarIntRowDev(idx_col, row, part_idx, u_hi);
                if (!coalesce_null) {
                    if (!s_ok || !d_ok || !i_ok) {
                        l_null = 1u;
                    } else {
                        vf = 1u;
                    }
                } else {
                    vf = 1u;
                }
                if (vf != 0u && s_ok && i_ok) {
                    if (!d_ok) {
                        // COALESCE(string_split(s, NULL)[idx], ''): returns s iff idx in {1, -1}.
                        if (!u_hi && (part_idx == 1LL || part_idx == -1LL)) {
                            const uint64_t sl =
                                ssp.is_fsst ? ExtFsstMeasureLen64(ssp.ptr, ssp.len, ssp.fsst_slens)
                                            : static_cast<uint64_t>(ssp.len);
                            if (sl > kMaxU32) {
                                l_err |= kExtFlagOvf;
                            } else {
                                out_len = static_cast<uint32_t>(sl);
                            }
                        }
                    } else if (!u_hi && part_idx != 0LL) {
                        uint8_t dbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                        const uint8_t *dptr = nullptr;
                        uint32_t dlen = 0u;
                        if (!DecodeScalarRawOrFsstDev(dsp, AnyFsst ? dbuf : nullptr,
                                                      AnyFsst ? kScalarFsstStackBuf : 0u, dptr,
                                                      dlen)) {
                            l_err |= kExtFlagUnsup;
                        } else {
                            bool unsup = false;
                            bool ovf = false;
                            ComputeSplitPartRowDev<AnyFsst>(ssp, dptr, dlen, part_idx, rel_off,
                                                            out_len, unsup, ovf);
                            if (unsup) l_err |= kExtFlagUnsup;
                            if (ovf) l_err |= kExtFlagOvf;
                        }
                    }
                }
            }
            d_rel_off[row] = rel_off;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void DynamicSliceRowCopyKernel(ExtStrInputDev src,
                                          const uint32_t *__restrict__ d_rel_off,
                                          const uint32_t *__restrict__ dst_offsets,
                                          const uint32_t *__restrict__ d_row_len,
                                          uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        CopyExtStrRowSliceDev(src, row, d_rel_off[row], len, dst_chars + dst_offsets[row]);
    }
}

// ---------------------------------------------------------------------------
// 3. Dynamic REPLACE(str, from, to) Kernels
// ---------------------------------------------------------------------------

template <bool AnyFsst>
__global__ void DynamicReplaceMeasureKernel(ExtStrInputDev src, ExtStrInputDev from_c,
                                            ExtStrInputDev to_c,
                                            const uint64_t *__restrict__ d_filter_bits,
                                            uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                            uint32_t *__restrict__ dst_offsets,
                                            uint64_t *__restrict__ dst_valid,
                                            uint32_t *__restrict__ d_flags,
                                            unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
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
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst ssp{};
                ExtStrRowRawOrFsst fsp{};
                ExtStrRowRawOrFsst tsp{};
                const bool s_ok = ReadExtStrRowSpanCachedDev(
                    src, row, cache_src ? &s_src_cache : nullptr, ssp);
                const bool f_ok = s_ok && ReadExtStrRowSpanDev(from_c, row, fsp);
                const bool t_ok = f_ok && ReadExtStrRowSpanDev(to_c, row, tsp);
                if (!t_ok) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    const uint64_t tlen64 =
                        tsp.is_fsst ? ExtFsstMeasureLen64(tsp.ptr, tsp.len, tsp.fsst_slens)
                                    : static_cast<uint64_t>(tsp.len);
                    uint8_t fbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    const uint8_t *fptr = nullptr;
                    uint32_t flen = 0u;
                    if (tlen64 > kMaxU32) {
                        l_err |= kExtFlagOvf;
                    } else if (tsp.is_fsst && tlen64 > static_cast<uint64_t>(kScalarFsstStackBuf)) {
                        l_err |= kExtFlagUnsup;
                    } else if (!DecodeScalarRawOrFsstDev(fsp, AnyFsst ? fbuf : nullptr,
                                                         AnyFsst ? kScalarFsstStackBuf : 0u, fptr,
                                                         flen)) {
                        l_err |= kExtFlagUnsup;
                    } else {
                        bool unsup = false;
                        if (!MeasureReplaceRowDev<AnyFsst>(ssp, fptr, flen,
                                                           static_cast<uint32_t>(tlen64), out_len,
                                                           unsup)) {
                            l_err |= kExtFlagOvf;
                        } else if (unsup) {
                            l_err |= kExtFlagUnsup;
                        }
                    }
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

template <bool AnyFsst>
__global__ void DynamicReplaceCopyKernel(ExtStrInputDev src, ExtStrInputDev from_c,
                                         ExtStrInputDev to_c,
                                         const uint32_t *__restrict__ dst_offsets,
                                         const uint32_t *__restrict__ d_row_len,
                                         uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t out_len = d_row_len[row];
        if (out_len == 0u) continue;
        ExtStrRowRawOrFsst ssp{};
        ExtStrRowRawOrFsst fsp{};
        ExtStrRowRawOrFsst tsp{};
        if (!ReadExtStrRowSpanDev(src, row, ssp) || !ReadExtStrRowSpanDev(from_c, row, fsp) ||
            !ReadExtStrRowSpanDev(to_c, row, tsp)) {
            continue;
        }
        uint8_t fbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
        uint8_t tbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
        const uint8_t *fptr = nullptr;
        const uint8_t *tptr = nullptr;
        uint32_t flen = 0u;
        uint32_t tlen = 0u;
        if (!DecodeScalarRawOrFsstDev(fsp, AnyFsst ? fbuf : nullptr,
                                      AnyFsst ? kScalarFsstStackBuf : 0u, fptr, flen) ||
            !DecodeScalarRawOrFsstDev(tsp, AnyFsst ? tbuf : nullptr,
                                      AnyFsst ? kScalarFsstStackBuf : 0u, tptr, tlen)) {
            continue;
        }
        CopyReplaceRowDev<AnyFsst>(dst_chars + dst_offsets[row], ssp, fptr, flen, tptr, tlen);
    }
}

// ---------------------------------------------------------------------------
// 4. Dynamic TRIM / LTRIM / RTRIM (1-arg Unicode Zs or 2-arg UTF-8 chars)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool IsCpInUtf8SetDev(uint32_t cp, const uint8_t *cptr, uint32_t clen) {
    for (uint32_t i = 0u; i < clen;) {
        uint32_t step = 1u;
        const uint32_t c = DecodeUtf8CpLooseDev(cptr, i, clen, step);
        if (c == cp) return true;
        i += step;
    }
    return false;
}

__device__ __forceinline__ void ComputeTrimSpanDev(const uint8_t *s, uint32_t slen,
                                                   const uint8_t *cptr, uint32_t clen,
                                                   bool has_chars, bool do_left, bool do_right,
                                                   uint32_t &rel_off, uint32_t &out_len) {
    rel_off = 0u;
    out_len = slen;
    if (slen == 0u) return;

    if (has_chars) {
        if (clen == 0u) return;
        bool chars_ascii = true;
        uint64_t mask_lo = 0ULL;
        uint64_t mask_hi = 0ULL;
        for (uint32_t i = 0u; i < clen; ++i) {
            const uint8_t b = cptr[i];
            if (b >= 0x80u) {
                chars_ascii = false;
                break;
            }
            if (b < 64u) mask_lo |= (1ULL << b);
            else mask_hi |= (1ULL << (b - 64u));
        }
        if (chars_ascii) {
            auto in_mask = [&](uint8_t b) -> bool {
                if (b >= 0x80u) return false;
                return (b < 64u) ? (((mask_lo >> b) & 1ULL) != 0ULL)
                                 : (((mask_hi >> (b - 64u)) & 1ULL) != 0ULL);
            };
            uint32_t begin = 0u;
            uint32_t end = slen;
            if (do_left) {
                while (begin < end && in_mask(s[begin])) ++begin;
            }
            if (do_right) {
                while (end > begin && in_mask(s[end - 1u])) --end;
            }
            rel_off = begin;
            out_len = end - begin;
            return;
        }
        uint32_t begin = 0u;
        if (do_left) {
            while (begin < slen) {
                uint32_t step = 1u;
                const uint32_t cp = DecodeUtf8CpLooseDev(s, begin, slen, step);
                if (!IsCpInUtf8SetDev(cp, cptr, clen)) break;
                begin += step;
            }
        }
        uint32_t end = slen;
        if (do_right) {
            end = begin;
            for (uint32_t next = begin; next < slen;) {
                uint32_t step = 1u;
                const uint32_t cp = DecodeUtf8CpLooseDev(s, next, slen, step);
                next += step;
                if (!IsCpInUtf8SetDev(cp, cptr, clen)) end = next;
            }
        }
        rel_off = begin;
        out_len = end - begin;
        return;
    }

    // 1-arg TRIM: trim UTF8PROC_CATEGORY_ZS whitespace (matches DuckDB TrimOperator).
    uint32_t begin = 0u;
    if (do_left) {
        while (begin < slen) {
            uint32_t step = 1u;
            const uint32_t cp = DecodeUtf8CpLooseDev(s, begin, slen, step);
            if (!IsUnicodeZsCpDev(cp)) break;
            begin += step;
        }
    }
    uint32_t end = slen;
    if (do_right) {
        end = begin;
        for (uint32_t next = begin; next < slen;) {
            uint32_t step = 1u;
            const uint32_t cp = DecodeUtf8CpLooseDev(s, next, slen, step);
            next += step;
            if (!IsUnicodeZsCpDev(cp)) end = next;
        }
    }
    rel_off = begin;
    out_len = end - begin;
}

template <bool AnyFsst>
__global__ void DynamicTrimMeasureKernel(ExtStrInputDev src, ExtStrInputDev chars_col,
                                         uint8_t has_chars, uint8_t side_flags,
                                         const uint64_t *__restrict__ d_filter_bits,
                                         uint64_t row_count, uint32_t *__restrict__ d_rel_off,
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

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const bool do_left = (side_flags & 1u) != 0u;
    const bool do_right = (side_flags & 2u) != 0u;

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst ssp{};
                ExtStrRowRawOrFsst csp{};
                const bool s_ok = ReadExtStrRowSpanCachedDev(
                    src, row, cache_src ? &s_src_cache : nullptr, ssp);
                const bool c_ok = s_ok && (!has_chars || ReadExtStrRowSpanDev(chars_col, row, csp));
                if (!c_ok) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    uint8_t sbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    uint8_t cbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    const uint8_t *sptr = nullptr;
                    const uint8_t *cptr = nullptr;
                    uint32_t slen = 0u;
                    uint32_t clen = 0u;
                    const bool ds = DecodeScalarRawOrFsstDev(
                        ssp, AnyFsst ? sbuf : nullptr, AnyFsst ? kScalarFsstStackBuf : 0u,
                        sptr, slen);
                    const bool dc = ds && (!has_chars ||
                                           DecodeScalarRawOrFsstDev(
                                               csp, AnyFsst ? cbuf : nullptr,
                                               AnyFsst ? kScalarFsstStackBuf : 0u, cptr, clen));
                    if (!dc) {
                        l_err |= kExtFlagUnsup;
                    } else {
                        ComputeTrimSpanDev(sptr, slen, cptr, clen, has_chars != 0u, do_left,
                                           do_right, rel_off, out_len);
                    }
                }
            }
            d_rel_off[row] = rel_off;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// 5. UTF-8 LPAD / RPAD Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ void PadCountUtf8Dev(uint64_t target_cps, const uint8_t *p,
                                                uint32_t len, uint32_t &bytes_out,
                                                uint64_t &cps_out) {
    uint32_t nb = 0u;
    uint64_t nc = 0ULL;
    while (nc < target_cps && nb < len) {
        uint32_t step = 1u;
        (void)DecodeUtf8CpLooseDev(p, nb, len, step);
        nb += step;
        ++nc;
    }
    bytes_out = nb;
    cps_out = nc;
}

__device__ __forceinline__ bool MeasurePadRowDev(const uint8_t *s, uint32_t slen, int64_t req_len,
                                                 bool u_hi, const uint8_t *p, uint32_t plen,
                                                 uint32_t &out_len, uint32_t &err_out) {
    out_len = 0u;
    if (!u_hi && req_len <= 0LL) return true;
    const uint64_t target_cps = u_hi ? static_cast<uint64_t>(kScalarI64Max)
                                     : static_cast<uint64_t>(req_len);
    uint32_t str_bytes = 0u;
    uint64_t str_cps = 0ULL;
    PadCountUtf8Dev(target_cps, s, slen, str_bytes, str_cps);
    const uint64_t need_cps = target_cps - str_cps;
    if (need_cps == 0ULL) {
        out_len = str_bytes;
        return true;
    }
    if (plen == 0u) {
        err_out |= kScalarFlagInvalidInput;
        return false;
    }
    uint64_t pad_cps = 0ULL;
    for (uint32_t i = 0u; i < plen;) {
        uint32_t step = 1u;
        (void)DecodeUtf8CpLooseDev(p, i, plen, step);
        i += step;
        ++pad_cps;
    }
    const uint64_t full_reps = need_cps / pad_cps;
    const uint64_t rem_cps = need_cps % pad_cps;
    uint32_t rem_bytes = 0u;
    uint64_t ignored_cps = 0ULL;
    PadCountUtf8Dev(rem_cps, p, plen, rem_bytes, ignored_cps);
    if (full_reps > kMaxU32 / static_cast<uint64_t>(plen)) {
        err_out |= kExtFlagOvf;
        return false;
    }
    const uint64_t pad_bytes = full_reps * static_cast<uint64_t>(plen) +
                               static_cast<uint64_t>(rem_bytes);
    if (pad_bytes > kMaxU32 - static_cast<uint64_t>(str_bytes)) {
        err_out |= kExtFlagOvf;
        return false;
    }
    out_len = str_bytes + static_cast<uint32_t>(pad_bytes);
    return true;
}

__device__ __forceinline__ void WritePadRowDev(uint8_t *dst, const uint8_t *s, uint32_t slen,
                                               int64_t req_len, bool u_hi, const uint8_t *p,
                                               uint32_t plen, bool is_rpad) {
    if (!u_hi && req_len <= 0LL) return;
    const uint64_t target_cps = u_hi ? static_cast<uint64_t>(kScalarI64Max)
                                     : static_cast<uint64_t>(req_len);
    uint32_t str_bytes = 0u;
    uint64_t str_cps = 0ULL;
    PadCountUtf8Dev(target_cps, s, slen, str_bytes, str_cps);
    const uint64_t need_cps = target_cps - str_cps;
    auto write_pad = [&](uint8_t *&dp) {
        if (need_cps == 0ULL || plen == 0u) return;
        uint64_t pad_cps = 0ULL;
        for (uint32_t i = 0u; i < plen;) {
            uint32_t step = 1u;
            (void)DecodeUtf8CpLooseDev(p, i, plen, step);
            i += step;
            ++pad_cps;
        }
        const uint64_t full_reps = need_cps / pad_cps;
        const uint64_t rem_cps = need_cps % pad_cps;
        uint32_t rem_bytes = 0u;
        uint64_t ignored_cps = 0ULL;
        PadCountUtf8Dev(rem_cps, p, plen, rem_bytes, ignored_cps);
        for (uint64_t r = 0ULL; r < full_reps; ++r) {
            CopyBytesSimple(dp, p, plen);
            dp += plen;
        }
        if (rem_bytes > 0u) {
            CopyBytesSimple(dp, p, rem_bytes);
            dp += rem_bytes;
        }
    };
    uint8_t *dp = dst;
    if (is_rpad) {
        if (str_bytes > 0u) {
            CopyBytesSimple(dp, s, str_bytes);
            dp += str_bytes;
        }
        write_pad(dp);
    } else {
        write_pad(dp);
        if (str_bytes > 0u) CopyBytesSimple(dp, s, str_bytes);
    }
}

template <bool AnyFsst>
__global__ void DynamicPadMeasureKernel(ExtStrInputDev src, ScalarIntInputDev len_col,
                                        ExtStrInputDev pad_col,
                                        const uint64_t *__restrict__ d_filter_bits,
                                        uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                        uint32_t *__restrict__ dst_offsets,
                                        uint64_t *__restrict__ dst_valid,
                                        uint32_t *__restrict__ d_flags,
                                        unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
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
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst ssp{};
                ExtStrRowRawOrFsst psp{};
                int64_t req_len = 0LL;
                bool u_hi = false;
                const bool s_ok = ReadExtStrRowSpanCachedDev(
                    src, row, cache_src ? &s_src_cache : nullptr, ssp);
                const bool l_ok = s_ok && ReadScalarIntRowDev(len_col, row, req_len, u_hi);
                const bool p_ok = l_ok && ReadExtStrRowSpanDev(pad_col, row, psp);
                if (!p_ok) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    uint8_t sbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    uint8_t pbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    const uint8_t *sptr = nullptr;
                    const uint8_t *pptr = nullptr;
                    uint32_t slen = 0u;
                    uint32_t plen = 0u;
                    if (!DecodeScalarRawOrFsstDev(ssp, AnyFsst ? sbuf : nullptr,
                                                  AnyFsst ? kScalarFsstStackBuf : 0u, sptr, slen) ||
                        !DecodeScalarRawOrFsstDev(psp, AnyFsst ? pbuf : nullptr,
                                                  AnyFsst ? kScalarFsstStackBuf : 0u, pptr, plen)) {
                        l_err |= kExtFlagUnsup;
                    } else {
                        (void)MeasurePadRowDev(sptr, slen, req_len, u_hi, pptr, plen, out_len,
                                               l_err);
                    }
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

template <bool AnyFsst>
__global__ void DynamicPadCopyKernel(ExtStrInputDev src, ScalarIntInputDev len_col,
                                     ExtStrInputDev pad_col, uint8_t is_rpad,
                                     const uint32_t *__restrict__ dst_offsets,
                                     const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                     uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t out_len = d_row_len[row];
        if (out_len == 0u) continue;
        ExtStrRowRawOrFsst ssp{};
        ExtStrRowRawOrFsst psp{};
        int64_t req_len = 0LL;
        bool u_hi = false;
        if (!ReadExtStrRowSpanDev(src, row, ssp) ||
            !ReadScalarIntRowDev(len_col, row, req_len, u_hi) ||
            !ReadExtStrRowSpanDev(pad_col, row, psp)) {
            continue;
        }
        uint8_t sbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
        uint8_t pbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
        const uint8_t *sptr = nullptr;
        const uint8_t *pptr = nullptr;
        uint32_t slen = 0u;
        uint32_t plen = 0u;
        if (!DecodeScalarRawOrFsstDev(ssp, AnyFsst ? sbuf : nullptr,
                                      AnyFsst ? kScalarFsstStackBuf : 0u, sptr, slen) ||
            !DecodeScalarRawOrFsstDev(psp, AnyFsst ? pbuf : nullptr,
                                      AnyFsst ? kScalarFsstStackBuf : 0u, pptr, plen)) {
            continue;
        }
        WritePadRowDev(dst_chars + dst_offsets[row], sptr, slen, req_len, u_hi, pptr, plen,
                       is_rpad != 0u);
    }
}

// ---------------------------------------------------------------------------
// 6. UTF-8 TRANSLATE(str, from, to) Kernels
// ---------------------------------------------------------------------------

// Returns: 0 = unchanged, 1 = replace with rep_ptr[0..rep_len-1], 2 = delete.
__device__ __forceinline__ uint8_t TranslateLookupUtf8Dev(uint32_t cp, const uint8_t *fp,
                                                          uint32_t flen, const uint8_t *tp,
                                                          uint32_t tlen, const uint8_t *&rep_ptr,
                                                          uint32_t &rep_len) {
    uint32_t fi = 0u;
    uint32_t ti = 0u;
    while (fi < flen) {
        uint32_t fstep = 1u;
        const uint32_t fcp = DecodeUtf8CpLooseDev(fp, fi, flen, fstep);
        uint32_t tstep = 0u;
        if (ti < tlen) {
            (void)DecodeUtf8CpLooseDev(tp, ti, tlen, tstep);
        }
        if (fcp == cp) {
            if (tstep > 0u) {
                rep_ptr = tp + ti;
                rep_len = tstep;
                return 1u;
            }
            return 2u;
        }
        fi += fstep;
        ti += tstep;
    }
    return 0u;
}

__device__ __forceinline__ bool TranslateAsciiFastCheckDev(const uint8_t *fp, uint32_t flen,
                                                           const uint8_t *tp, uint32_t tlen,
                                                           int16_t amap[128]) {
    for (uint32_t i = 0u; i < flen; ++i) {
        if (fp[i] >= 0x80u) return false;
    }
    for (uint32_t i = 0u; i < tlen; ++i) {
        if (tp[i] >= 0x80u) return false;
    }
    for (uint32_t i = 0u; i < 128u; ++i) amap[i] = -2;
    for (uint32_t i = 0u; i < flen; ++i) {
        const uint8_t fc = fp[i];
        if (amap[fc] == -2) {
            amap[fc] = (i < tlen) ? static_cast<int16_t>(tp[i]) : static_cast<int16_t>(-1);
        }
    }
    return true;
}

template <bool AnyFsst>
__global__ void DynamicTranslateMeasureKernel(ExtStrInputDev src, ExtStrInputDev from_c,
                                              ExtStrInputDev to_c,
                                              const uint64_t *__restrict__ d_filter_bits,
                                              uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                              uint32_t *__restrict__ dst_offsets,
                                              uint64_t *__restrict__ dst_valid,
                                              uint32_t *__restrict__ d_flags,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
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
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst ssp{};
                ExtStrRowRawOrFsst fsp{};
                ExtStrRowRawOrFsst tsp{};
                const bool s_ok = ReadExtStrRowSpanCachedDev(
                    src, row, cache_src ? &s_src_cache : nullptr, ssp);
                const bool f_ok = s_ok && ReadExtStrRowSpanDev(from_c, row, fsp);
                const bool t_ok = f_ok && ReadExtStrRowSpanDev(to_c, row, tsp);
                if (!t_ok) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    uint8_t sbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    uint8_t fbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    uint8_t tbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
                    const uint8_t *sptr = nullptr;
                    const uint8_t *fptr = nullptr;
                    const uint8_t *tptr = nullptr;
                    uint32_t slen = 0u;
                    uint32_t flen = 0u;
                    uint32_t tlen = 0u;
                    if (!DecodeScalarRawOrFsstDev(ssp, AnyFsst ? sbuf : nullptr,
                                                  AnyFsst ? kScalarFsstStackBuf : 0u, sptr, slen) ||
                        !DecodeScalarRawOrFsstDev(fsp, AnyFsst ? fbuf : nullptr,
                                                  AnyFsst ? kScalarFsstStackBuf : 0u, fptr, flen) ||
                        !DecodeScalarRawOrFsstDev(tsp, AnyFsst ? tbuf : nullptr,
                                                  AnyFsst ? kScalarFsstStackBuf : 0u, tptr, tlen)) {
                        l_err |= kExtFlagUnsup;
                    } else if (flen == 0u || slen == 0u) {
                        out_len = slen;
                    } else {
                        int16_t amap[128];
                        uint64_t acc = 0ULL;
                        if (TranslateAsciiFastCheckDev(fptr, flen, tptr, tlen, amap)) {
                            for (uint32_t i = 0u; i < slen; ++i) {
                                const uint8_t b = sptr[i];
                                if (b >= 0x80u || amap[b] != -1) ++acc;
                            }
                        } else {
                            for (uint32_t i = 0u; i < slen;) {
                                uint32_t step = 1u;
                                const uint32_t cp = DecodeUtf8CpLooseDev(sptr, i, slen, step);
                                const uint8_t *rptr = nullptr;
                                uint32_t rlen = 0u;
                                const uint8_t act =
                                    TranslateLookupUtf8Dev(cp, fptr, flen, tptr, tlen, rptr, rlen);
                                if (act == 0u) acc += static_cast<uint64_t>(step);
                                else if (act == 1u) acc += static_cast<uint64_t>(rlen);
                                i += step;
                            }
                        }
                        if (acc > kMaxU32) l_err |= kExtFlagOvf;
                        else out_len = static_cast<uint32_t>(acc);
                    }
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

template <bool AnyFsst>
__global__ void DynamicTranslateCopyKernel(ExtStrInputDev src, ExtStrInputDev from_c,
                                           ExtStrInputDev to_c,
                                           const uint32_t *__restrict__ dst_offsets,
                                           const uint32_t *__restrict__ d_row_len,
                                           uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t out_len = d_row_len[row];
        if (out_len == 0u) continue;
        ExtStrRowRawOrFsst ssp{};
        ExtStrRowRawOrFsst fsp{};
        ExtStrRowRawOrFsst tsp{};
        if (!ReadExtStrRowSpanDev(src, row, ssp) || !ReadExtStrRowSpanDev(from_c, row, fsp) ||
            !ReadExtStrRowSpanDev(to_c, row, tsp)) {
            continue;
        }
        uint8_t sbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
        uint8_t fbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
        uint8_t tbuf[AnyFsst ? kScalarFsstStackBuf : 1u];
        const uint8_t *sptr = nullptr;
        const uint8_t *fptr = nullptr;
        const uint8_t *tptr = nullptr;
        uint32_t slen = 0u;
        uint32_t flen = 0u;
        uint32_t tlen = 0u;
        if (!DecodeScalarRawOrFsstDev(ssp, AnyFsst ? sbuf : nullptr,
                                      AnyFsst ? kScalarFsstStackBuf : 0u, sptr, slen) ||
            !DecodeScalarRawOrFsstDev(fsp, AnyFsst ? fbuf : nullptr,
                                      AnyFsst ? kScalarFsstStackBuf : 0u, fptr, flen) ||
            !DecodeScalarRawOrFsstDev(tsp, AnyFsst ? tbuf : nullptr,
                                      AnyFsst ? kScalarFsstStackBuf : 0u, tptr, tlen)) {
            continue;
        }
        uint8_t *dp = dst_chars + dst_offsets[row];
        if (flen == 0u) {
            CopyBytesSimple(dp, sptr, slen);
            continue;
        }
        int16_t amap[128];
        if (TranslateAsciiFastCheckDev(fptr, flen, tptr, tlen, amap)) {
            for (uint32_t i = 0u; i < slen; ++i) {
                const uint8_t b = sptr[i];
                if (b >= 0x80u) {
                    *dp++ = b;
                } else {
                    const int16_t m = amap[b];
                    if (m == -2) *dp++ = b;
                    else if (m >= 0) *dp++ = static_cast<uint8_t>(m);
                }
            }
        } else {
            for (uint32_t i = 0u; i < slen;) {
                uint32_t step = 1u;
                const uint32_t cp = DecodeUtf8CpLooseDev(sptr, i, slen, step);
                const uint8_t *rptr = nullptr;
                uint32_t rlen = 0u;
                const uint8_t act = TranslateLookupUtf8Dev(cp, fptr, flen, tptr, tlen, rptr, rlen);
                if (act == 0u) {
                    CopyBytesSimple(dp, sptr + i, step);
                    dp += step;
                } else if (act == 1u) {
                    CopyBytesSimple(dp, rptr, rlen);
                    dp += rlen;
                }
                i += step;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. ASCII, UNICODE, CHR, RFC 1321 MD5, and DuckDB HASH(VARCHAR) Kernels
// ---------------------------------------------------------------------------

__global__ void DynamicAsciiUnicodeKernel(ExtStrInputDev src, uint8_t is_unicode,
                                          const uint64_t *__restrict__ d_filter_bits,
                                          uint64_t row_count, int32_t *__restrict__ dst_i32,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    const bool cache_src = (src.row_count > 1ULL);

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
                dst_i32[row] = 0;
            } else {
                ExtStrRowRawOrFsst sp{};
                if (!ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                    l_null = 1u;
                    dst_i32[row] = 0;
                } else {
                    vf = 1u;
                    uint8_t head[4]{};
                    uint32_t hlen = 0u;
                    if (!sp.is_fsst) {
                        hlen = (sp.len < 4u) ? sp.len : 4u;
                        for (uint32_t k = 0u; k < hlen; ++k) head[k] = sp.ptr[k];
                    } else {
                        ExtFsstCursor cur{};
                        uint8_t b = 0u;
                        while (hlen < 4u &&
                               cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                            head[hlen++] = b;
                        }
                    }
                    if (hlen == 0u) {
                        dst_i32[row] = is_unicode ? -1 : 0;
                    } else if (head[0] < 0x80u) {
                        dst_i32[row] = static_cast<int32_t>(head[0]);
                    } else {
                        uint32_t cp = 0u;
                        uint32_t cplen = 1u;
                        if (DecodeUtf8CpStrictDev(head, 0u, hlen, cp, cplen)) {
                            dst_i32[row] = static_cast<int32_t>(cp);
                        } else if (is_unicode) {
                            dst_i32[row] = -1;
                        } else {
                            l_err |= kExtFlagUnsup;
                            dst_i32[row] = 0;
                        }
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void DynamicChrMeasureKernel(ScalarIntInputDev cp_col,
                                        const uint64_t *__restrict__ d_filter_bits,
                                        uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                        uint32_t *__restrict__ dst_offsets,
                                        uint64_t *__restrict__ dst_valid,
                                        uint32_t *__restrict__ d_flags,
                                        unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                int64_t cp = 0LL;
                bool u_hi = false;
                if (!ReadScalarIntRowDev(cp_col, row, cp, u_hi)) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    uint8_t tmp[4]{};
                    if (u_hi || !EncodeUtf8CpDev(cp, tmp, out_len)) {
                        l_err |= kScalarFlagInvalidInput;
                        out_len = 0u;
                    }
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

__global__ void DynamicChrCopyKernel(ScalarIntInputDev cp_col,
                                     const uint32_t *__restrict__ dst_offsets,
                                     const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                     uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        int64_t cp = 0LL;
        bool u_hi = false;
        if (!ReadScalarIntRowDev(cp_col, row, cp, u_hi) || u_hi) continue;
        uint8_t tmp[4]{};
        uint32_t elen = 0u;
        if (EncodeUtf8CpDev(cp, tmp, elen)) {
            uint8_t *dp = dst_chars + dst_offsets[row];
            for (uint32_t k = 0u; k < elen; ++k) dp[k] = tmp[k];
        }
    }
}

__device__ __constant__ static const uint32_t kMd5KDev[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au,
    0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
    0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u,
    0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
    0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
    0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
    0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u,
    0xffeff47du, 0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
    0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u,
};
__device__ __constant__ static const uint8_t kMd5SDev[16] = {
    7u, 12u, 17u, 22u, 5u, 9u, 14u, 20u, 4u, 11u, 16u, 23u, 6u, 10u, 15u, 21u,
};

// RFC 1321 MD5 device implementation (streaming raw + FSST, zero unaligned UB).
struct Md5DevState {
    uint32_t st[4];
    uint8_t blk[64];
    uint32_t filled;
    uint64_t total_len;

    __device__ __forceinline__ void Init() {
        st[0] = 0x67452301u;
        st[1] = 0xefcdab89u;
        st[2] = 0x98badcfeu;
        st[3] = 0x10325476u;
        filled = 0u;
        total_len = 0ULL;
    }

    __device__ __forceinline__ static uint32_t RotL(uint32_t x, uint32_t s) {
        return (x << s) | (x >> (32u - s));
    }

    __device__ __forceinline__ void TransformBlock(const uint8_t *b64) {
        uint32_t m[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t off = i << 2u;
            m[i] = static_cast<uint32_t>(b64[off]) |
                   (static_cast<uint32_t>(b64[off + 1u]) << 8u) |
                   (static_cast<uint32_t>(b64[off + 2u]) << 16u) |
                   (static_cast<uint32_t>(b64[off + 3u]) << 24u);
        }
        uint32_t a = st[0];
        uint32_t b = st[1];
        uint32_t c = st[2];
        uint32_t d = st[3];
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t f = 0u;
            uint32_t g = 0u;
            if (i < 16u) {
                f = d ^ (b & (c ^ d));
                g = i;
            } else if (i < 32u) {
                f = c ^ (d & (b ^ c));
                g = (5u * i + 1u) & 15u;
            } else if (i < 48u) {
                f = b ^ c ^ d;
                g = (3u * i + 5u) & 15u;
            } else {
                f = c ^ (b | ~d);
                g = (7u * i) & 15u;
            }
            const uint32_t sh = kMd5SDev[((i >> 4u) << 2u) | (i & 3u)];
            const uint32_t nxt = b + RotL(a + f + kMd5KDev[i] + m[g], sh);
            a = d;
            d = c;
            c = b;
            b = nxt;
        }
        st[0] += a;
        st[1] += b;
        st[2] += c;
        st[3] += d;
    }

    __device__ __forceinline__ void UpdateByte(uint8_t b) {
        blk[filled++] = b;
        ++total_len;
        if (filled == 64u) {
            TransformBlock(blk);
            filled = 0u;
        }
    }

    __device__ __forceinline__ void UpdateRaw(const uint8_t *p, uint32_t len) {
        uint32_t pos = 0u;
        total_len += static_cast<uint64_t>(len);
        if (filled > 0u) {
            while (pos < len && filled < 64u) blk[filled++] = p[pos++];
            if (filled == 64u) {
                TransformBlock(blk);
                filled = 0u;
            }
        }
        while (pos + 64u <= len) {
            TransformBlock(p + pos);
            pos += 64u;
        }
        while (pos < len) blk[filled++] = p[pos++];
    }

    __device__ __forceinline__ void FinishHex32(uint8_t *out32) {
        const uint64_t bit_len = total_len << 3u;
        blk[filled++] = 0x80u;
        if (filled > 56u) {
            while (filled < 64u) blk[filled++] = 0u;
            TransformBlock(blk);
            filled = 0u;
        }
        while (filled < 56u) blk[filled++] = 0u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            blk[56u + k] = static_cast<uint8_t>((bit_len >> (k << 3u)) & 0xFFULL);
        }
        TransformBlock(blk);
        const char *hex = "0123456789abcdef";
        for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t v = st[w];
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint8_t byte_v = static_cast<uint8_t>((v >> (b << 3u)) & 0xFFu);
                const uint32_t o = (w << 3u) + (b << 1u);
                out32[o] = static_cast<uint8_t>(hex[byte_v >> 4u]);
                out32[o + 1u] = static_cast<uint8_t>(hex[byte_v & 0x0Fu]);
            }
        }
    }
};

__global__ void DynamicMd5MeasureKernel(ExtStrInputDev src,
                                        const uint64_t *__restrict__ d_filter_bits,
                                        uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                        uint32_t *__restrict__ dst_offsets,
                                        uint64_t *__restrict__ dst_valid,
                                        uint32_t *__restrict__ d_flags,
                                        unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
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
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst sp{};
                if (!ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    out_len = 32u;
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void DynamicMd5WriteKernel(ExtStrInputDev src,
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
        if (row < row_count && d_row_len[row] == 32u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                Md5DevState md5;
                md5.Init();
                if (!sp.is_fsst) {
                    if (sp.len > 0u) md5.UpdateRaw(sp.ptr, sp.len);
                } else {
                    ExtFsstCursor cur{};
                    uint8_t b = 0u;
                    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                        md5.UpdateByte(b);
                    }
                }
                md5.FinishHex32(dst_chars + dst_offsets[row]);
            }
        }
    }
}

__device__ __forceinline__ uint64_t DuckDbMurmurHash64Dev(uint64_t x) {
    x ^= x >> 32u;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32u;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32u;
    return x;
}

__device__ __forceinline__ uint64_t DuckDbHashBytesSpanDev(const ExtStrRowRawOrFsst &sp) {
    if (!sp.is_fsst) {
        const uint64_t len = static_cast<uint64_t>(sp.len);
        uint64_t h = 0xe17a1465ULL ^ (len * 0xc6a4a7935bd1e995ULL);
        uint32_t pos = 0u;
        for (; pos + 8u <= sp.len; pos += 8u) {
            uint64_t w = 0ULL;
            for (uint32_t k = 0u; k < 8u; ++k) {
                w |= static_cast<uint64_t>(sp.ptr[pos + k]) << (k << 3u);
            }
            h ^= w;
            h *= 0xd6e8feb86659fd93ULL;
        }
        const uint32_t rem = sp.len - pos;
        if (rem > 0u) {
            uint64_t hr = 0ULL;
            for (uint32_t k = 0u; k < rem; ++k) {
                hr |= static_cast<uint64_t>(sp.ptr[pos + k]) << (k << 3u);
            }
            h ^= hr;
            h *= 0xd6e8feb86659fd93ULL;
        }
        return DuckDbMurmurHash64Dev(h);
    }
    const uint64_t len = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
    uint64_t h = 0xe17a1465ULL ^ (len * 0xc6a4a7935bd1e995ULL);
    ExtFsstCursor cur{};
    uint64_t acc = 0ULL;
    uint32_t shift = 0u;
    uint8_t b = 0u;
    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
        acc |= static_cast<uint64_t>(b) << shift;
        shift += 8u;
        if (shift == 64u) {
            h ^= acc;
            h *= 0xd6e8feb86659fd93ULL;
            acc = 0ULL;
            shift = 0u;
        }
    }
    if (shift > 0u) {
        h ^= acc;
        h *= 0xd6e8feb86659fd93ULL;
    }
    return DuckDbMurmurHash64Dev(h);
}

__global__ void DynamicHashStrKernel(ExtStrInputDev src,
                                     const uint64_t *__restrict__ d_filter_bits,
                                     uint64_t row_count, uint64_t *__restrict__ dst_u64,
                                     uint64_t *__restrict__ dst_valid,
                                     uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    const bool cache_src = (src.row_count > 1ULL);

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
                dst_u64[row] = 0ULL;
            } else {
                vf = 1u;
                ExtStrRowRawOrFsst sp{};
                if (!ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                    dst_u64[row] = kDuckDbNullHash;
                } else {
                    dst_u64[row] = DuckDbHashBytesSpanDev(sp);
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
}

// ---------------------------------------------------------------------------
// 8. IEEE-754 DOUBLE Math Kernels (LOG2, CBRT, TRIG, DEGREES, RADIANS, ATAN2)
// ---------------------------------------------------------------------------

__global__ void DynamicMathUnaryF64Kernel(ScalarF64InputDev src, uint32_t math_op,
                                          const uint64_t *__restrict__ d_filter_bits,
                                          uint64_t row_count, double *__restrict__ dst_f64,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            double x = 0.0;
            if (!active || !ReadScalarF64RowDev(src, row, x)) {
                l_null = 1u;
                dst_f64[row] = 0.0;
            } else {
                vf = 1u;
                const bool is_nan = tenzza::runtime::semantics::IsNaNF64(x);
                const bool is_fin =
                    ((tenzza::runtime::semantics::DoubleToBits(x) & 0x7FF0000000000000ULL) !=
                     0x7FF0000000000000ULL);
                double res = 0.0;
                switch (math_op) {
                case 1u: // LOG2
                    if (!is_nan && x <= 0.0) l_err |= kScalarFlagRangeErr;
                    else res = log2(x);
                    break;
                case 2u: // CBRT
                    res = cbrt(x);
                    break;
                case 3u: // SIN
                    if (is_nan) res = x;
                    else if (!is_fin) l_err |= kScalarFlagRangeErr;
                    else res = sin(x);
                    break;
                case 4u: // COS
                    if (is_nan) res = x;
                    else if (!is_fin) l_err |= kScalarFlagRangeErr;
                    else res = cos(x);
                    break;
                case 5u: // TAN
                    if (is_nan) res = x;
                    else if (!is_fin) l_err |= kScalarFlagRangeErr;
                    else res = tan(x);
                    break;
                case 6u: // ASIN
                    if (is_nan) res = x;
                    else if (!is_fin) l_err |= kScalarFlagRangeErr;
                    else if (x < -1.0 || x > 1.0) l_err |= kScalarFlagInvalidInput;
                    else res = asin(x);
                    break;
                case 7u: // ACOS
                    if (is_nan) res = x;
                    else if (!is_fin) l_err |= kScalarFlagRangeErr;
                    else if (x < -1.0 || x > 1.0) l_err |= kScalarFlagInvalidInput;
                    else res = acos(x);
                    break;
                case 8u: // ATAN
                    res = atan(x);
                    break;
                case 9u: // DEGREES
                    res = x * (180.0 / kDuckDbPi);
                    break;
                case 10u: // RADIANS
                    res = x * (kDuckDbPi / 180.0);
                    break;
                default:
                    l_err |= kExtFlagUnsup;
                    break;
                }
                dst_f64[row] = res;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void DynamicMathBinaryF64Kernel(ScalarF64InputDev lhs, ScalarF64InputDev rhs,
                                           uint32_t math_op,
                                           const uint64_t *__restrict__ d_filter_bits,
                                           uint64_t row_count, double *__restrict__ dst_f64,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            double a = 0.0;
            double b = 0.0;
            if (!active || !ReadScalarF64RowDev(lhs, row, a) ||
                !ReadScalarF64RowDev(rhs, row, b)) {
                l_null = 1u;
                dst_f64[row] = 0.0;
            } else {
                vf = 1u;
                if (math_op == 1u) {
                    dst_f64[row] = atan2(a, b);
                } else if (math_op == 2u) {
                    const bool a_nan = tenzza::runtime::semantics::IsNaNF64(a);
                    const bool b_nan = tenzza::runtime::semantics::IsNaNF64(b);
                    if ((!a_nan && a <= 0.0) || (!b_nan && b <= 0.0)) {
                        l_err |= kScalarFlagRangeErr;
                        dst_f64[row] = 0.0;
                    } else {
                        const double div = log10(a);
                        if (!a_nan && div == 0.0) {
                            l_err |= kScalarFlagRangeErr;
                            dst_f64[row] = 0.0;
                        } else {
                            dst_f64[row] = log10(b) / div;
                        }
                    }
                } else {
                    l_err |= kExtFlagUnsup;
                    dst_f64[row] = 0.0;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

} // namespace

// ---------------------------------------------------------------------------
// Host Dispatcher for Extended Dynamic Scalar & String Modes (20..38)
// ---------------------------------------------------------------------------

int32_t EvalDynamicScalarStringOpHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                      uint8_t mode, const char * /*h_sep_or_null*/,
                                      uint32_t sep_len, uint8_t sep_is_null,
                                      TenzzaColumnView *dst_out, int32_t device_id) {
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;

    int32_t out_dtype = TENZZA_DTYPE_VARCHAR;
    if (mode == TENZZA_STR_DYN_LIKE_2COL || mode == TENZZA_STR_DYN_NOT_LIKE_2COL ||
        mode == TENZZA_STR_DYN_ILIKE_2COL || mode == TENZZA_STR_DYN_NOT_ILIKE_2COL) {
        out_dtype = TENZZA_DTYPE_BOOL;
    } else if (mode == TENZZA_STR_DYN_ASCII || mode == TENZZA_STR_DYN_UNICODE) {
        out_dtype = TENZZA_DTYPE_I32;
    } else if (mode == TENZZA_STR_DYN_HASH_STR) {
        out_dtype = TENZZA_DTYPE_U64;
    } else if (mode == TENZZA_STR_DYN_MATH_UNARY_F64 || mode == TENZZA_STR_DYN_MATH_BINARY_F64) {
        out_dtype = TENZZA_DTYPE_F64;
    } else if (mode == TENZZA_STR_DYN_SPLIT_PART || mode == TENZZA_STR_DYN_REPLACE ||
               mode == TENZZA_STR_DYN_TRIM || mode == TENZZA_STR_DYN_LTRIM ||
               mode == TENZZA_STR_DYN_RTRIM || mode == TENZZA_STR_DYN_LPAD ||
               mode == TENZZA_STR_DYN_RPAD || mode == TENZZA_STR_DYN_TRANSLATE ||
               mode == TENZZA_STR_DYN_CHR || mode == TENZZA_STR_DYN_MD5) {
        out_dtype = TENZZA_DTYPE_VARCHAR;
    } else {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    ResetOutView(dst_out, out_dtype);

    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool has_filter_view = (sep_is_null != 0u);
    if (has_filter_view && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_inputs = has_filter_view ? (num_inputs - 1u) : num_inputs;
    const uint64_t *d_filter_bits = nullptr;
    uint64_t filter_rows = 0ULL;
    if (has_filter_view) {
        d_filter_bits = inputs[num_inputs - 1u].d_valid_bits;
        filter_rows = inputs[num_inputs - 1u].row_count;
    }

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    // Note: Wait for default stream via arena fence inside a shared fixed-output launcher.
    auto run_fixed_output = [&](uint64_t total_rows, uint64_t elem_bytes,
                                auto &&launch_fn) -> int32_t {
        const uint64_t valid_words = NumBitmaskWords(total_rows);
        ScopedDeviceBuf b_data(device_id);
        ScopedDeviceBuf b_valid(device_id);
        if (!b_data.Alloc(total_rows * elem_bytes) ||
            !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<ScalarOpMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        launch_fn(GridBlocksFor(total_rows), stream, b_data, b_valid, d_meta);
        auto *hm = reinterpret_cast<ScalarOpMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        const int32_t erc = MapScalarErrorFlags(hm->flags[1], dst_out);
        if (erc != TENZZA_STRING_OK) return erc;
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = total_rows;
        return TENZZA_STRING_OK;
    };

    // -----------------------------------------------------------------------
    // Branch M: IEEE-754 DOUBLE Math Ops (Unary / Binary)
    // -----------------------------------------------------------------------
    if (mode == TENZZA_STR_DYN_MATH_UNARY_F64 || mode == TENZZA_STR_DYN_MATH_BINARY_F64) {
        const bool is_bin = (mode == TENZZA_STR_DYN_MATH_BINARY_F64);
        if (op_inputs != (is_bin ? 2u : 1u)) return TENZZA_STRING_ERR_INVALID_ARG;
        ScalarF64InputDev in0{};
        ScalarF64InputDev in1{};
        int32_t r0 = ResolveScalarF64Input(inputs[0], in0);
        if (r0 != TENZZA_STRING_OK) return r0;
        uint64_t total_rows = in0.row_count;
        bool any_zero = (in0.row_count == 0ULL);
        if (is_bin) {
            int32_t r1 = ResolveScalarF64Input(inputs[1], in1);
            if (r1 != TENZZA_STRING_OK) return r1;
            if (in1.row_count == 0ULL) any_zero = true;
            if (in1.row_count > total_rows) total_rows = in1.row_count;
        }
        if (has_filter_view && filter_rows > total_rows) total_rows = filter_rows;
        if (any_zero || total_rows == 0ULL) return TENZZA_STRING_OK;
        if ((in0.row_count != total_rows && in0.row_count != 1ULL) ||
            (is_bin && in1.row_count != total_rows && in1.row_count != 1ULL) ||
            (has_filter_view && d_filter_bits != nullptr && filter_rows != total_rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        return run_fixed_output(
            total_rows, sizeof(double),
            [&](uint32_t grid, hipStream_t stream, ScopedDeviceBuf &b_data,
                ScopedDeviceBuf &b_valid, ScalarOpMeta *d_meta) {
                if (!is_bin) {
                    DynamicMathUnaryF64Kernel<<<grid, kBlockThreads, 0, stream>>>(
                        in0, sep_len, d_filter_bits, total_rows, b_data.As<double>(),
                        b_valid.As<uint64_t>(), d_meta->flags);
                } else {
                    DynamicMathBinaryF64Kernel<<<grid, kBlockThreads, 0, stream>>>(
                        in0, in1, sep_len, d_filter_bits, total_rows, b_data.As<double>(),
                        b_valid.As<uint64_t>(), d_meta->flags);
                }
            });
    }

    // -----------------------------------------------------------------------
    // Branch V: Variable-Length VARCHAR Output Ops (CHR, MD5, SPLIT_PART, REPLACE, TRIM, LPAD/RPAD, TRANSLATE)
    // -----------------------------------------------------------------------
    const bool is_chr = (mode == TENZZA_STR_DYN_CHR);
    const bool is_trim =
        (mode == TENZZA_STR_DYN_TRIM || mode == TENZZA_STR_DYN_LTRIM ||
         mode == TENZZA_STR_DYN_RTRIM);
    const bool is_pad = (mode == TENZZA_STR_DYN_LPAD || mode == TENZZA_STR_DYN_RPAD);
    const bool needs_rel_off = (mode == TENZZA_STR_DYN_SPLIT_PART || is_trim);

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    ExtStrInputDev src_dev{};
    ExtStrInputDev str1_dev{};
    ExtStrInputDev str2_dev{};
    ScalarIntInputDev int1_dev{};
    bool has_src = !is_chr;
    bool has_str1 = false;
    bool has_str2 = false;
    bool has_int1 = false;
    uint64_t total_rows = 0ULL;
    bool any_zero = false;

    if (is_chr) {
        if (op_inputs != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        has_int1 = true;
        const int32_t crc = ResolveScalarIntInput(inputs[0], int1_dev);
        if (crc != TENZZA_STRING_OK) return crc;
        total_rows = int1_dev.row_count;
        any_zero = (int1_dev.row_count == 0ULL);
    } else {
        const int32_t s_rc = ResolveStringInput(inputs[0], src_dev, pinned);
        if (s_rc != TENZZA_STRING_OK) return s_rc;
        total_rows = src_dev.row_count;
        any_zero = (src_dev.row_count == 0ULL);
    }

    // -----------------------------------------------------------------------
    // Branch F: Fixed-Width Output String Ops (LIKE/ILIKE, ASCII, UNICODE, HASH_STR)
    // -----------------------------------------------------------------------
    if (out_dtype != TENZZA_DTYPE_VARCHAR) {
        const bool is_like =
            (mode == TENZZA_STR_DYN_LIKE_2COL || mode == TENZZA_STR_DYN_NOT_LIKE_2COL ||
             mode == TENZZA_STR_DYN_ILIKE_2COL || mode == TENZZA_STR_DYN_NOT_ILIKE_2COL);
        ExtStrInputDev pat_dev{};
        ExtStrInputDev esc_dev{};
        uint8_t has_esc_col = 0u;
        if (is_like) {
            if (op_inputs != 2u && op_inputs != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
            const int32_t prc = ResolveStringInput(inputs[1], pat_dev, pinned);
            if (prc != TENZZA_STRING_OK) return prc;
            if (pat_dev.row_count == 0ULL) any_zero = true;
            if (pat_dev.row_count > total_rows) total_rows = pat_dev.row_count;
            if (op_inputs == 3u) {
                has_esc_col = 1u;
                const int32_t erc = ResolveStringInput(inputs[2], esc_dev, pinned);
                if (erc != TENZZA_STRING_OK) return erc;
                if (esc_dev.row_count == 0ULL) any_zero = true;
                if (esc_dev.row_count > total_rows) total_rows = esc_dev.row_count;
            }
        } else if (op_inputs != 1u) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (has_filter_view && filter_rows > total_rows) total_rows = filter_rows;
        if (any_zero || total_rows == 0ULL) return TENZZA_STRING_OK;
        if ((src_dev.row_count != total_rows && src_dev.row_count != 1ULL) ||
            (is_like && pat_dev.row_count != total_rows && pat_dev.row_count != 1ULL) ||
            (has_esc_col != 0u && esc_dev.row_count != total_rows && esc_dev.row_count != 1ULL) ||
            (has_filter_view && d_filter_bits != nullptr && filter_rows != total_rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        const uint64_t elem_bytes =
            (out_dtype == TENZZA_DTYPE_U64) ? sizeof(uint64_t)
                                            : ((out_dtype == TENZZA_DTYPE_I32) ? sizeof(int32_t) : 1ULL);
        return run_fixed_output(
            total_rows, elem_bytes,
            [&](uint32_t grid, hipStream_t stream, ScopedDeviceBuf &b_data,
                ScopedDeviceBuf &b_valid, ScalarOpMeta *d_meta) {
                if (is_like) {
                    const uint8_t is_ci = (mode == TENZZA_STR_DYN_ILIKE_2COL ||
                                           mode == TENZZA_STR_DYN_NOT_ILIKE_2COL)
                                              ? 1u
                                              : 0u;
                    const uint8_t is_neg = (mode == TENZZA_STR_DYN_NOT_LIKE_2COL ||
                                            mode == TENZZA_STR_DYN_NOT_ILIKE_2COL)
                                               ? 1u
                                               : 0u;
                    const bool any_fsst = (src_dev.kind == kInVNativeFsst) ||
                                          (pat_dev.kind == kInVNativeFsst) ||
                                          (has_esc_col != 0u && esc_dev.kind == kInVNativeFsst);
                    if (!any_fsst) {
                        DynamicLike2ColKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                            src_dev, pat_dev, esc_dev, has_esc_col, is_ci, is_neg, d_filter_bits,
                            total_rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(),
                            d_meta->flags);
                    } else {
                        DynamicLike2ColKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                            src_dev, pat_dev, esc_dev, has_esc_col, is_ci, is_neg, d_filter_bits,
                            total_rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(),
                            d_meta->flags);
                    }
                } else if (mode == TENZZA_STR_DYN_ASCII || mode == TENZZA_STR_DYN_UNICODE) {
                    DynamicAsciiUnicodeKernel<<<grid, kBlockThreads, 0, stream>>>(
                        src_dev, (mode == TENZZA_STR_DYN_UNICODE) ? 1u : 0u, d_filter_bits,
                        total_rows, b_data.As<int32_t>(), b_valid.As<uint64_t>(), d_meta->flags);
                } else {
                    DynamicHashStrKernel<<<grid, kBlockThreads, 0, stream>>>(
                        src_dev, d_filter_bits, total_rows, b_data.As<uint64_t>(),
                        b_valid.As<uint64_t>(), d_meta->flags);
                }
            });
    }

    if (is_chr || mode == TENZZA_STR_DYN_MD5) {
        if (op_inputs != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    } else if (is_trim) {
        if (op_inputs != 1u && op_inputs != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        if (op_inputs == 2u) {
            has_str1 = true;
            const int32_t rc1 = ResolveStringInput(inputs[1], str1_dev, pinned);
            if (rc1 != TENZZA_STRING_OK) return rc1;
            if (str1_dev.row_count == 0ULL) any_zero = true;
            if (str1_dev.row_count > total_rows) total_rows = str1_dev.row_count;
        }
    } else if (mode == TENZZA_STR_DYN_SPLIT_PART) {
        if (op_inputs != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        has_str1 = true;
        has_int1 = true;
        const int32_t rc1 = ResolveStringInput(inputs[1], str1_dev, pinned);
        const int32_t rc2 = (rc1 == TENZZA_STRING_OK) ? ResolveScalarIntInput(inputs[2], int1_dev) : rc1;
        if (rc2 != TENZZA_STRING_OK) return rc2;
        if (str1_dev.row_count == 0ULL || int1_dev.row_count == 0ULL) any_zero = true;
        if (str1_dev.row_count > total_rows) total_rows = str1_dev.row_count;
        if (int1_dev.row_count > total_rows) total_rows = int1_dev.row_count;
    } else if (is_pad) {
        if (op_inputs != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        has_int1 = true;
        has_str2 = true;
        const int32_t rc1 = ResolveScalarIntInput(inputs[1], int1_dev);
        const int32_t rc2 = (rc1 == TENZZA_STRING_OK) ? ResolveStringInput(inputs[2], str2_dev, pinned) : rc1;
        if (rc2 != TENZZA_STRING_OK) return rc2;
        if (int1_dev.row_count == 0ULL || str2_dev.row_count == 0ULL) any_zero = true;
        if (int1_dev.row_count > total_rows) total_rows = int1_dev.row_count;
        if (str2_dev.row_count > total_rows) total_rows = str2_dev.row_count;
    } else {
        if (op_inputs != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        has_str1 = true;
        has_str2 = true;
        const int32_t rc1 = ResolveStringInput(inputs[1], str1_dev, pinned);
        const int32_t rc2 = (rc1 == TENZZA_STRING_OK) ? ResolveStringInput(inputs[2], str2_dev, pinned) : rc1;
        if (rc2 != TENZZA_STRING_OK) return rc2;
        if (str1_dev.row_count == 0ULL || str2_dev.row_count == 0ULL) any_zero = true;
        if (str1_dev.row_count > total_rows) total_rows = str1_dev.row_count;
        if (str2_dev.row_count > total_rows) total_rows = str2_dev.row_count;
    }

    if (has_filter_view && filter_rows > total_rows) total_rows = filter_rows;
    if (any_zero || total_rows == 0ULL) return TENZZA_STRING_OK;
    if ((has_src && src_dev.row_count != total_rows && src_dev.row_count != 1ULL) ||
        (has_str1 && str1_dev.row_count != total_rows && str1_dev.row_count != 1ULL) ||
        (has_str2 && str2_dev.row_count != total_rows && str2_dev.row_count != 1ULL) ||
        (has_int1 && int1_dev.row_count != total_rows && int1_dev.row_count != 1ULL) ||
        (has_filter_view && d_filter_bits != nullptr && filter_rows != total_rows)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (total_rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    const uint64_t valid_words = NumBitmaskWords(total_rows);
    ScopedDeviceBuf b_offsets(device_id);
    ScopedDeviceBuf b_lengths(device_id);
    ScopedDeviceBuf b_valid(device_id);
    ScopedDeviceBuf b_data(device_id);
    if (!b_offsets.Alloc((total_rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(total_rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    const size_t scan_count = static_cast<size_t>(total_rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    size_t need = kScratchAlign;
    if ((needs_rel_off && !AddAligned(need, static_cast<size_t>(total_rows), sizeof(uint32_t))) ||
        !AddAligned(need, scan_temp, 1u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<ScalarOpMeta>(1u);
    uint32_t *d_rel_off =
        needs_rel_off ? ba.Alloc<uint32_t>(static_cast<size_t>(total_rows)) : nullptr;
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || (needs_rel_off && !d_rel_off) || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(total_rows);
    const bool any_fsst = (has_src && src_dev.kind == kInVNativeFsst) ||
                          (has_str1 && str1_dev.kind == kInVNativeFsst) ||
                          (has_str2 && str2_dev.kind == kInVNativeFsst);

    if (is_chr) {
        DynamicChrMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            int1_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(), b_offsets.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else if (mode == TENZZA_STR_DYN_MD5) {
        DynamicMd5MeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(), b_offsets.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else if (mode == TENZZA_STR_DYN_SPLIT_PART) {
        const uint8_t coal = (sep_len != 0u) ? 1u : 0u;
        if (!any_fsst) {
            DynamicSplitPartMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, int1_dev, coal, d_filter_bits, total_rows, d_rel_off,
                b_lengths.As<uint32_t>(), b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(),
                d_meta->flags, &d_meta->total_bytes);
        } else {
            DynamicSplitPartMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, int1_dev, coal, d_filter_bits, total_rows, d_rel_off,
                b_lengths.As<uint32_t>(), b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(),
                d_meta->flags, &d_meta->total_bytes);
        }
    } else if (mode == TENZZA_STR_DYN_REPLACE) {
        if (!any_fsst) {
            DynamicReplaceMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, str2_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(),
                b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags,
                &d_meta->total_bytes);
        } else {
            DynamicReplaceMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, str2_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(),
                b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags,
                &d_meta->total_bytes);
        }
    } else if (is_trim) {
        const uint8_t side_flags = (mode == TENZZA_STR_DYN_LTRIM)
                                       ? 1u
                                       : ((mode == TENZZA_STR_DYN_RTRIM) ? 2u : 3u);
        if (!any_fsst) {
            DynamicTrimMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, has_str1 ? 1u : 0u, side_flags, d_filter_bits, total_rows,
                d_rel_off, b_lengths.As<uint32_t>(), b_offsets.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            DynamicTrimMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, has_str1 ? 1u : 0u, side_flags, d_filter_bits, total_rows,
                d_rel_off, b_lengths.As<uint32_t>(), b_offsets.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    } else if (is_pad) {
        if (!any_fsst) {
            DynamicPadMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, int1_dev, str2_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(),
                b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags,
                &d_meta->total_bytes);
        } else {
            DynamicPadMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, int1_dev, str2_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(),
                b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags,
                &d_meta->total_bytes);
        }
    } else {
        if (!any_fsst) {
            DynamicTranslateMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, str2_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(),
                b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags,
                &d_meta->total_bytes);
        } else {
            DynamicTranslateMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, str1_dev, str2_dev, d_filter_bits, total_rows, b_lengths.As<uint32_t>(),
                b_offsets.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags,
                &d_meta->total_bytes);
        }
    }

    auto *hm = reinterpret_cast<ScalarOpMeta *>(sc.h_meta());
    if (!FinishScalarMeasure(stream, d_temp, temp_alloc, b_lengths.As<uint32_t>(),
                             b_offsets.As<uint32_t>(), scan_count, d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const int32_t erc = MapScalarErrorFlags(hm->flags[1], dst_out);
    if (erc != TENZZA_STRING_OK) return erc;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    if (total_bytes > 0ULL) {
        guard.dirty = true;
        if (is_chr) {
            DynamicChrCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                int1_dev, b_offsets.As<uint32_t>(), b_lengths.As<uint32_t>(), total_rows,
                b_data.As<uint8_t>());
        } else if (mode == TENZZA_STR_DYN_MD5) {
            DynamicMd5WriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, b_offsets.As<uint32_t>(), b_lengths.As<uint32_t>(), total_rows,
                b_data.As<uint8_t>());
        } else if (needs_rel_off) {
            DynamicSliceRowCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_rel_off, b_offsets.As<uint32_t>(), b_lengths.As<uint32_t>(), total_rows,
                b_data.As<uint8_t>());
        } else if (mode == TENZZA_STR_DYN_REPLACE) {
            if (!any_fsst) {
                DynamicReplaceCopyKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, str1_dev, str2_dev, b_offsets.As<uint32_t>(), b_lengths.As<uint32_t>(),
                    total_rows, b_data.As<uint8_t>());
            } else {
                DynamicReplaceCopyKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, str1_dev, str2_dev, b_offsets.As<uint32_t>(), b_lengths.As<uint32_t>(),
                    total_rows, b_data.As<uint8_t>());
            }
        } else if (is_pad) {
            const uint8_t is_rpad = (mode == TENZZA_STR_DYN_RPAD) ? 1u : 0u;
            if (!any_fsst) {
                DynamicPadCopyKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, int1_dev, str2_dev, is_rpad, b_offsets.As<uint32_t>(),
                    b_lengths.As<uint32_t>(), total_rows, b_data.As<uint8_t>());
            } else {
                DynamicPadCopyKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, int1_dev, str2_dev, is_rpad, b_offsets.As<uint32_t>(),
                    b_lengths.As<uint32_t>(), total_rows, b_data.As<uint8_t>());
            }
        } else {
            if (!any_fsst) {
                DynamicTranslateCopyKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, str1_dev, str2_dev, b_offsets.As<uint32_t>(), b_lengths.As<uint32_t>(),
                    total_rows, b_data.As<uint8_t>());
            } else {
                DynamicTranslateCopyKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, str1_dev, str2_dev, b_offsets.As<uint32_t>(), b_lengths.As<uint32_t>(),
                    total_rows, b_data.As<uint8_t>());
            }
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = total_rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

} // namespace tenzza::string::ext
