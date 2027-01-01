// SPDX-License-Identifier: Apache-2.0
// Dynamic Multi-Column & Variable-Arg GPU String Operators (CUDA & AMD ROCm HIP portable):
//   - 2-column CONTAINS, STRPOS/INSTR/POSITION, PREFIX/STARTS_WITH, SUFFIX/ENDS_WITH
//   - Dynamic SUBSTRING(str, start[, len]), LEFT(str, n), RIGHT(str, n) (UTF-8 codepoints)
//   - UTF-8 aware REVERSE(str) and dynamic REPEAT(str, count)
// Supports FLAT, VARCHAR_NATIVE_REF (LocalDict + inline FSST + uncompressed),
// VARCHAR_DICT_REF (GlobalDict), VARCHAR_DICT_TRANSIENT, 1-row scalar broadcast,
// and optional row filter bitmasks so masked-out rows perform zero string work.

#include "string/string_extended_ops_common.hpp"
#include "common/text_and_format/substring.hpp"

namespace tenzza::string::ext {
namespace {

constexpr uint32_t kDynFsstStackBuf = 2048u;
constexpr uint32_t kDynFlagRangeErr = 4u;
constexpr int64_t kSubstrMaxBound = 4294967295LL;
constexpr int64_t kSubstrMinBound = -4294967296LL;
constexpr int64_t kDynI64Max = 9223372036854775807LL;
constexpr int64_t kDynI64Min = (-kDynI64Max - 1LL);

struct DynStringMeasureMeta {
    uint32_t flags[2]; // [0]: any NULL, [1]: bit0=ovf, bit1=fsst_unsup, bit2=range_err
    unsigned long long total_bytes;
};
static_assert(sizeof(DynStringMeasureMeta) == 16u, "unexpected dynamic string metadata layout");

inline bool FinishDynStringMeasure(hipStream_t stream, void *temp, size_t temp_bytes,
                                   const uint32_t *lengths, uint32_t *offsets, size_t rows,
                                   const DynStringMeasureMeta *device,
                                   DynStringMeasureMeta *host) {
    return !HipFail(hipGetLastError()) &&
           !HipFail(tenzza::runtime::prim::InclusiveSum(temp, temp_bytes, lengths, offsets + 1,
                                                        rows, stream)) &&
           !HipFail(hipMemcpyAsync(host, device, sizeof(*host), hipMemcpyDeviceToHost, stream)) &&
           !HipFail(hipStreamSynchronize(stream));
}

struct DynIntInputDev {
    const void *d_data = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    uint64_t row_count = 0ULL;
    uint8_t dtype = TENZZA_DTYPE_I64;
    uint8_t const_null = 0u;
    uint8_t _pad[6]{};
};

inline int32_t ResolveIntInput(const TenzzaColumnView &col, DynIntInputDev &out) {
    out = DynIntInputDev{};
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

__device__ __forceinline__ bool ReadDynIntRowDev(const DynIntInputDev &in, uint64_t row,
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
        if (uv > static_cast<uint64_t>(kDynI64Max)) {
            u64_hi_out = true;
            val_out = kDynI64Max;
        } else {
            val_out = static_cast<int64_t>(uv);
        }
        return true;
    }
    default:
        return false;
    }
}

__device__ __forceinline__ bool DecodeRawOrFsstToBufDev(const ExtStrRowRawOrFsst &sp,
                                                        uint8_t *stack_buf, uint32_t stack_cap,
                                                        const uint8_t *&ptr_out, uint32_t &len_out) {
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

__device__ __forceinline__ uint64_t DynReadU64(const uint8_t *p) {
    uint64_t w = 0ULL;
    __builtin_memcpy(&w, p, 8u);
    return w;
}

__device__ __forceinline__ uint64_t DynSwarEqZeroMask(uint64_t x) {
    return ~(((x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x | 0x7F7F7F7F7F7F7F7FULL);
}

__device__ __forceinline__ int64_t FindNeedleBytePosDev(const uint8_t *hptr, uint32_t hlen,
                                                        const uint8_t *nptr, uint32_t nlen) {
    if (nlen == 0u) return 0LL;
    if (nlen > hlen) return -1LL;
    const uint8_t n0 = nptr[0];
    const uint32_t limit = hlen - nlen;
    const uint64_t splat0 = static_cast<uint64_t>(n0) * 0x0101010101010101ULL;
    const uint32_t scan_end = limit + 1u;
    if (nlen == 1u) {
        uint32_t pos = 0u;
        while (pos + 8u <= scan_end) {
            const uint64_t m = DynSwarEqZeroMask(DynReadU64(hptr + pos) ^ splat0);
            if (m != 0ULL) {
                return static_cast<int64_t>(
                    pos + (static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1) >> 3u));
            }
            pos += 8u;
        }
        for (; pos <= limit; ++pos) {
            if (hptr[pos] == n0) return static_cast<int64_t>(pos);
        }
        return -1LL;
    }
    const uint8_t nlast = nptr[nlen - 1u];
    const uint32_t mid_len = nlen - 2u;
    uint32_t pos = 0u;
    while (pos + 8u <= scan_end) {
        uint64_t m = DynSwarEqZeroMask(DynReadU64(hptr + pos) ^ splat0);
        while (m != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
            m &= (m - 1ULL);
            const uint32_t cand = pos + (bit >> 3u);
            if (hptr[cand + nlen - 1u] == nlast &&
                (mid_len == 0u || BytesEqDev(hptr + cand + 1u, nptr + 1u, mid_len))) {
                return static_cast<int64_t>(cand);
            }
        }
        pos += 8u;
    }
    for (; pos <= limit; ++pos) {
        if (hptr[pos] == n0 && hptr[pos + nlen - 1u] == nlast &&
            (mid_len == 0u || BytesEqDev(hptr + pos + 1u, nptr + 1u, mid_len))) {
            return static_cast<int64_t>(pos);
        }
    }
    return -1LL;
}

__device__ __forceinline__ int64_t CountUtf8CodepointsDev(const uint8_t *p, uint32_t len) {
    uint32_t cp = 0u;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t w = DynReadU64(p + i);
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            cp += 8u;
        } else {
            const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
            cp += 8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
        }
        i += 8u;
    }
    for (; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) ++cp;
    }
    return static_cast<int64_t>(cp);
}

__device__ __forceinline__ uint32_t DynAdvanceUtf8ForwardSwar(const uint8_t *p, uint32_t len,
                                                              uint32_t pos, uint32_t need) {
    while (need > 0u && pos + 8u <= len) {
        const uint64_t w = DynReadU64(p + pos);
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            if (need >= 8u) {
                need -= 8u;
                pos += 8u;
            } else {
                pos += need;
                need = 0u;
                break;
            }
        } else {
            const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
            const uint32_t cps =
                8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
            if (need >= cps) {
                need -= cps;
                pos += 8u;
            } else {
                break;
            }
        }
    }
    while (pos < len) {
        if ((p[pos] & 0xC0u) != 0x80u) {
            if (need == 0u) return pos;
            --need;
        }
        ++pos;
    }
    return len;
}

__device__ __forceinline__ uint32_t DynAdvanceUtf8BackwardSwar(const uint8_t *p, uint32_t pos,
                                                               uint32_t need, uint32_t &rem_out) {
    while (need > 0u && pos >= 8u) {
        const uint64_t w = DynReadU64(p + (pos - 8u));
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            if (need >= 8u) {
                need -= 8u;
                pos -= 8u;
            } else {
                pos -= need;
                need = 0u;
                break;
            }
        } else {
            const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
            const uint32_t cps =
                8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
            if (need > cps) {
                need -= cps;
                pos -= 8u;
            } else {
                break;
            }
        }
    }
    while (need > 0u && pos > 0u) {
        --pos;
        if ((p[pos] & 0xC0u) != 0x80u) {
            --need;
        }
    }
    rem_out = need;
    return pos;
}

__device__ __forceinline__ void ComputeSubstringSpanDev(const uint8_t *p, uint32_t len,
                                                        int64_t offset, int64_t req_len,
                                                        bool has_len, uint32_t &rel_off,
                                                        uint32_t &out_len, bool &range_err) {
    rel_off = 0u;
    out_len = 0u;
    const int64_t eff_len = has_len ? req_len : kSubstrMaxBound;
    if (offset < kSubstrMinBound || offset > kSubstrMaxBound ||
        eff_len < kSubstrMinBound || eff_len > kSubstrMaxBound) {
        range_err = true;
        return;
    }
    if (eff_len == 0LL || len == 0u) return;

    if (offset < 0LL) {
        const int64_t neg_off = -offset;
        int64_t start_from_right = 0LL;
        int64_t end_from_right = 0LL;
        if (eff_len < 0LL) {
            start_from_right = neg_off - eff_len;
            end_from_right = neg_off;
        } else {
            start_from_right = neg_off;
            end_from_right = neg_off - eff_len;
        }
        uint32_t end_pos = len;
        if (end_from_right > 0LL) {
            if (static_cast<uint64_t>(end_from_right) >= static_cast<uint64_t>(len)) return;
            uint32_t rem_e = 0u;
            end_pos = DynAdvanceUtf8BackwardSwar(p, len, static_cast<uint32_t>(end_from_right),
                                                 rem_e);
            if (rem_e > 0u || end_pos == 0u) return;
        }
        const int64_t span_cps =
            (end_from_right > 0LL) ? (start_from_right - end_from_right) : start_from_right;
        if (span_cps <= 0LL) return;
        uint32_t start_pos = 0u;
        if (static_cast<uint64_t>(span_cps) < static_cast<uint64_t>(end_pos)) {
            uint32_t rem_s = 0u;
            start_pos =
                DynAdvanceUtf8BackwardSwar(p, end_pos, static_cast<uint32_t>(span_cps), rem_s);
        }
        if (end_pos <= start_pos) return;
        rel_off = start_pos;
        out_len = end_pos - start_pos;
        return;
    }

    const int64_t off_m1 = offset - 1LL;
    int64_t start_cp = 0LL;
    int64_t end_cp = 0LL;
    if (eff_len < 0LL) {
        const int64_t s = off_m1 + eff_len;
        start_cp = (s > 0LL) ? s : 0LL;
        end_cp = off_m1;
    } else {
        start_cp = (off_m1 > 0LL) ? off_m1 : 0LL;
        end_cp = off_m1 + eff_len;
    }
    if (end_cp <= 0LL || end_cp <= start_cp) return;
    if (static_cast<uint64_t>(start_cp) >= static_cast<uint64_t>(len)) return;
    const uint32_t start_pos =
        (start_cp == 0LL) ? 0u : DynAdvanceUtf8ForwardSwar(p, len, 0u, static_cast<uint32_t>(start_cp));
    if (start_pos >= len) return;
    const uint64_t take = static_cast<uint64_t>(end_cp - start_cp);
    const uint32_t end_pos =
        (take >= static_cast<uint64_t>(len - start_pos))
            ? len
            : DynAdvanceUtf8ForwardSwar(p, len, start_pos, static_cast<uint32_t>(take));
    if (end_pos <= start_pos) return;
    rel_off = start_pos;
    out_len = end_pos - start_pos;
}

__device__ __forceinline__ void ComputeLeftRightSpanDev(const uint8_t *p, uint32_t len,
                                                        int64_t pos, bool u64_hi, bool is_right,
                                                        uint32_t &rel_off, uint32_t &out_len,
                                                        bool &range_err) {
    rel_off = 0u;
    out_len = 0u;
    if (!is_right) {
        if (u64_hi || pos > kSubstrMaxBound) {
            range_err = true;
            return;
        }
        if (len == 0u || pos == 0LL) return;
        if (pos > 0LL) {
            const uint64_t keep = static_cast<uint64_t>(pos);
            out_len = (keep >= static_cast<uint64_t>(len))
                          ? len
                          : DynAdvanceUtf8ForwardSwar(p, len, 0u, static_cast<uint32_t>(keep));
            return;
        }
        const uint64_t drop = static_cast<uint64_t>(-(pos + 1LL)) + 1ULL;
        if (drop >= static_cast<uint64_t>(len)) return;
        uint32_t rem = 0u;
        const uint32_t end_b =
            DynAdvanceUtf8BackwardSwar(p, len, static_cast<uint32_t>(drop), rem);
        if (rem == 0u && end_b > 0u) out_len = end_b;
        return;
    }

    if (len == 0u || (!u64_hi && pos == 0LL)) return;
    if (u64_hi || pos > 0LL) {
        if (u64_hi || static_cast<uint64_t>(pos) >= static_cast<uint64_t>(len)) {
            out_len = len;
            return;
        }
        uint32_t rem = 0u;
        const uint32_t beg = DynAdvanceUtf8BackwardSwar(p, len, static_cast<uint32_t>(pos), rem);
        rel_off = beg;
        out_len = len - beg;
        return;
    }
    if (pos == kDynI64Min) return;
    const uint64_t drop = static_cast<uint64_t>(-pos);
    if (drop >= static_cast<uint64_t>(len)) return;
    const uint32_t beg = DynAdvanceUtf8ForwardSwar(p, len, 0u, static_cast<uint32_t>(drop));
    if (beg < len) {
        rel_off = beg;
        out_len = len - beg;
    }
}

// Full-Unicode grapheme reversal & R7 extended dynamic GPU kernels are included
// below once shared dynamic helpers (DynIntInputDev, DynamicSliceCopyKernel, etc.) are defined.

// ---------------------------------------------------------------------------
// 1. 2-Column String Predicates & Position (CONTAINS / STRPOS / PREFIX / SUFFIX)
// ---------------------------------------------------------------------------

constexpr uint32_t kDynLongRowThresh = 256u;
constexpr uint32_t kDynLongQueueCap = 65536u;
constexpr uint32_t kDynCopyTileBytes = 4096u;
constexpr uint32_t kDynCopySmemRows = 512u;

template <bool HayFsst, bool NdlFsst>
__global__ void DynamicBinaryStrPredKernel(ExtStrInputDev hay, ExtStrInputDev ndl,
                                           const uint64_t *__restrict__ d_filter_bits,
                                           uint8_t mode, uint64_t row_count,
                                           uint8_t *__restrict__ dst_bool,
                                           int64_t *__restrict__ dst_i64,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags,
                                           uint32_t *__restrict__ d_long_rows,
                                           uint32_t *__restrict__ d_long_cnt) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_hay_cache;
    __shared__ BlockVNativeSegCache s_ndl_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    const bool cache_hay = (hay.row_count > 1ULL);
    const bool cache_ndl = (ndl.row_count > 1ULL);

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_hay) LoadBlockVNativeSegCache(hay, br, row_count, s_hay_cache);
        if (cache_ndl) LoadBlockVNativeSegCache(ndl, br, row_count, s_ndl_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
                if (dst_bool) dst_bool[row] = 0u;
                if (dst_i64) dst_i64[row] = 0LL;
            } else {
                ExtStrRowRawOrFsst hsp{};
                ExtStrRowRawOrFsst nsp{};
                const bool h_ok = ReadExtStrRowSpanCachedDev(
                    hay, row, cache_hay ? &s_hay_cache : nullptr, hsp);
                const bool n_ok = h_ok && ReadExtStrRowSpanCachedDev(
                                              ndl, row, cache_ndl ? &s_ndl_cache : nullptr, nsp);
                if (!h_ok || !n_ok) {
                    l_null = 1u;
                    if (dst_bool) dst_bool[row] = 0u;
                    if (dst_i64) dst_i64[row] = 0LL;
                } else {
                    vf = 1u;
                    uint8_t hbuf_arr[HayFsst ? kDynFsstStackBuf : 1u];
                    uint8_t nbuf_arr[NdlFsst ? kDynFsstStackBuf : 1u];
                    const uint8_t *hptr = nullptr;
                    const uint8_t *nptr = nullptr;
                    uint32_t hlen = 0u;
                    uint32_t nlen = 0u;
                    const bool dn_ok = DecodeRawOrFsstToBufDev(
                        nsp, NdlFsst ? nbuf_arr : nullptr, NdlFsst ? kDynFsstStackBuf : 0u,
                        nptr, nlen);
                    if (!dn_ok) {
                        l_unsup = 1u;
                        if (dst_bool) dst_bool[row] = 0u;
                        if (dst_i64) dst_i64[row] = 0LL;
                    } else if (nlen == 0u) {
                        // Empty needle: CONTAINS/PREFIX/SUFFIX -> true, STRPOS -> 1.
                        if (dst_bool) dst_bool[row] = 1u;
                        if (dst_i64) dst_i64[row] = 1LL;
                    } else {
                        const bool dh_ok = DecodeRawOrFsstToBufDev(
                            hsp, HayFsst ? hbuf_arr : nullptr, HayFsst ? kDynFsstStackBuf : 0u,
                            hptr, hlen);
                        if (!dh_ok) {
                            l_unsup = 1u;
                            if (dst_bool) dst_bool[row] = 0u;
                            if (dst_i64) dst_i64[row] = 0LL;
                        } else {
                            const bool can_defer =
                                (!hsp.is_fsst && !nsp.is_fsst && d_long_rows != nullptr &&
                                 d_long_cnt != nullptr && nlen <= hlen &&
                                 (((mode == TENZZA_STR_DYN_CONTAINS_2COL ||
                                    mode == TENZZA_STR_DYN_STRPOS_2COL) &&
                                   hlen >= kDynLongRowThresh) ||
                                  ((mode == TENZZA_STR_DYN_PREFIX_2COL ||
                                    mode == TENZZA_STR_DYN_SUFFIX_2COL) &&
                                   nlen >= kDynLongRowThresh)));
                            bool deferred = false;
                            if (can_defer) {
                                const uint32_t q = atomicAdd(d_long_cnt, 1u);
                                if (q < kDynLongQueueCap) {
                                    d_long_rows[q] = static_cast<uint32_t>(row);
                                    if (dst_bool) dst_bool[row] = 0u;
                                    if (dst_i64) dst_i64[row] = 0LL;
                                    deferred = true;
                                }
                            }
                            if (!deferred) {
                                if (mode == TENZZA_STR_DYN_PREFIX_2COL) {
                                    dst_bool[row] =
                                        (nlen <= hlen && BytesEqDev(hptr, nptr, nlen)) ? 1u : 0u;
                                } else if (mode == TENZZA_STR_DYN_SUFFIX_2COL) {
                                    dst_bool[row] =
                                        (nlen <= hlen &&
                                         BytesEqDev(hptr + (hlen - nlen), nptr, nlen))
                                            ? 1u
                                            : 0u;
                                } else if (mode == TENZZA_STR_DYN_CONTAINS_2COL) {
                                    dst_bool[row] =
                                        (FindNeedleBytePosDev(hptr, hlen, nptr, nlen) >= 0LL)
                                            ? 1u
                                            : 0u;
                                } else {
                                    const int64_t mpos =
                                        FindNeedleBytePosDev(hptr, hlen, nptr, nlen);
                                    dst_i64[row] =
                                        (mpos < 0LL)
                                            ? 0LL
                                            : (CountUtf8CodepointsDev(
                                                   hptr, static_cast<uint32_t>(mpos)) +
                                               1LL);
                                }
                            }
                        }
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_unsup) atomicOr(&d_flags[1], kExtFlagUnsup);
}

// CTA-cooperative 8-byte SWAR predicate/STRPOS kernel for queued long outlier rows (>= 256B).
// Returns immediately on cycle 1 when *d_long_cnt == 0 (zero extra host sync).
__global__ void DynamicBinaryStrPredLongCtaKernel(
    ExtStrInputDev hay, ExtStrInputDev ndl, uint8_t mode, const uint32_t *__restrict__ d_long_rows,
    const uint32_t *__restrict__ d_long_cnt, uint8_t *__restrict__ dst_bool,
    int64_t *__restrict__ dst_i64) {
    const uint32_t raw_cnt = *d_long_cnt;
    if (raw_cnt == 0u) return;
    const uint32_t n_long = (raw_cnt < kDynLongQueueCap) ? raw_cnt : kDynLongQueueCap;

    __shared__ uint32_t s_min_pos;
    __shared__ uint32_t s_cp[kBlockThreads];
    const uint32_t tid = threadIdx.x;

    for (uint32_t q = blockIdx.x; q < n_long; q += gridDim.x) {
        const uint64_t row = static_cast<uint64_t>(d_long_rows[q]);
        ExtStrRowRawOrFsst hsp{}, nsp{};
        const bool ok = ReadExtStrRowSpanDev(hay, row, hsp) && ReadExtStrRowSpanDev(ndl, row, nsp);
        if (!ok || hsp.is_fsst || nsp.is_fsst) continue;
        const uint8_t *hptr = hsp.ptr;
        const uint8_t *nptr = nsp.ptr;
        const uint32_t hlen = hsp.len;
        const uint32_t nlen = nsp.len;
        if (nlen == 0u || nlen > hlen) continue;

        if (mode == TENZZA_STR_DYN_PREFIX_2COL || mode == TENZZA_STR_DYN_SUFFIX_2COL) {
            if (tid == 0u) s_min_pos = 0u;
            __syncthreads();
            const uint8_t *hp = (mode == TENZZA_STR_DYN_SUFFIX_2COL) ? (hptr + (hlen - nlen)) : hptr;
            uint32_t diff = 0u;
            const uint32_t body8 = nlen & ~7u;
            for (uint32_t j = tid * 8u; j < body8; j += kBlockThreads * 8u) {
                if (DynReadU64(hp + j) != DynReadU64(nptr + j)) {
                    diff = 1u;
                    break;
                }
            }
            if (diff == 0u) {
                for (uint32_t j = body8 + tid; j < nlen; j += kBlockThreads) {
                    if (hp[j] != nptr[j]) {
                        diff = 1u;
                        break;
                    }
                }
            }
            if (diff != 0u) atomicOr(&s_min_pos, 1u);
            __syncthreads();
            if (tid == 0u && dst_bool != nullptr) dst_bool[row] = (s_min_pos == 0u) ? 1u : 0u;
            __syncthreads();
            continue;
        }

        if (tid == 0u) s_min_pos = 0xFFFFFFFFu;
        __syncthreads();
        const uint32_t scan_end = hlen - nlen + 1u;
        const uint8_t n0 = nptr[0];
        const uint8_t nlast = nptr[nlen - 1u];
        const uint32_t mid_len = (nlen >= 2u) ? (nlen - 2u) : 0u;
        const uint64_t splat0 = static_cast<uint64_t>(n0) * 0x0101010101010101ULL;
        constexpr uint32_t kChunkStride = kBlockThreads * 8u;
        uint32_t hit = 0xFFFFFFFFu;

        for (uint32_t base = 0u; base < scan_end; base += kChunkStride) {
            const uint32_t p0 = base + tid * 8u;
            uint32_t my_hit = 0xFFFFFFFFu;
            if (p0 < scan_end) {
                if (p0 + 8u <= scan_end) {
                    uint64_t m = DynSwarEqZeroMask(DynReadU64(hptr + p0) ^ splat0);
                    while (m != 0ULL) {
                        const uint32_t bit =
                            static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                        m &= (m - 1ULL);
                        const uint32_t cand = p0 + (bit >> 3u);
                        if (nlen == 1u ||
                            (hptr[cand + nlen - 1u] == nlast &&
                             (mid_len == 0u || BytesEqDev(hptr + cand + 1u, nptr + 1u, mid_len)))) {
                            my_hit = cand;
                            break;
                        }
                    }
                } else {
                    for (uint32_t cand = p0; cand < scan_end; ++cand) {
                        if (hptr[cand] == n0 &&
                            (nlen == 1u ||
                             (hptr[cand + nlen - 1u] == nlast &&
                              (mid_len == 0u || BytesEqDev(hptr + cand + 1u, nptr + 1u, mid_len))))) {
                            my_hit = cand;
                            break;
                        }
                    }
                }
            }
            if (my_hit != 0xFFFFFFFFu) atomicMin(&s_min_pos, my_hit);
            __syncthreads();
            const uint32_t cur_min = s_min_pos;
            __syncthreads();
            if (cur_min != 0xFFFFFFFFu) {
                hit = cur_min;
                break;
            }
        }
        if (mode == TENZZA_STR_DYN_CONTAINS_2COL) {
            if (tid == 0u && dst_bool != nullptr) dst_bool[row] = (hit != 0xFFFFFFFFu) ? 1u : 0u;
            __syncthreads();
        } else {
            if (hit == 0xFFFFFFFFu) {
                if (tid == 0u && dst_i64 != nullptr) dst_i64[row] = 0LL;
                __syncthreads();
            } else {
                uint32_t lcp = 0u;
                const uint32_t body8 = hit & ~7u;
                for (uint32_t off = tid * 8u; off < body8; off += kBlockThreads * 8u) {
                    const uint64_t w = DynReadU64(hptr + off);
                    if ((w & 0x8080808080808080ULL) == 0ULL) {
                        lcp += 8u;
                    } else {
                        const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
                        lcp += 8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
                    }
                }
                for (uint32_t off = body8 + tid; off < hit; off += kBlockThreads) {
                    if ((hptr[off] & 0xC0u) != 0x80u) ++lcp;
                }
                s_cp[tid] = lcp;
                __syncthreads();
                for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
                    if (tid < s) s_cp[tid] += s_cp[tid + s];
                    __syncthreads();
                }
                if (tid == 0u && dst_i64 != nullptr) {
                    dst_i64[row] = static_cast<int64_t>(s_cp[0]) + 1LL;
                }
                __syncthreads();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Dynamic SUBSTRING / LEFT / RIGHT Kernels
// ---------------------------------------------------------------------------

template <bool SrcFsst>
__global__ void DynamicSliceMeasureKernel(ExtStrInputDev src, DynIntInputDev arg1,
                                          DynIntInputDev arg2, uint8_t has_arg2, uint8_t mode, bool clamp_start,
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
                ExtStrRowRawOrFsst sp{};
                int64_t v1 = 0LL;
                int64_t v2 = 0LL;
                bool u1_hi = false;
                bool u2_hi = false;
                const bool s_ok = ReadExtStrRowSpanCachedDev(
                    src, row, cache_src ? &s_src_cache : nullptr, sp);
                const bool a1_ok = s_ok && ReadDynIntRowDev(arg1, row, v1, u1_hi);
                const bool a2_ok =
                    a1_ok && (!has_arg2 || ReadDynIntRowDev(arg2, row, v2, u2_hi));
                if (!a2_ok) {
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
                        bool r_err = false;
                        if (mode == TENZZA_STR_DYN_SUBSTRING_UTF8) {
                            if (u1_hi || (has_arg2 && u2_hi)) {
                                r_err = true;
                            } else {
                                if (clamp_start) {
                                    v1 = tenzza::common::text::ClampAsciiCursor(slen, v1, v2);
                                }
                                ComputeSubstringSpanDev(ptr, slen, v1, v2, has_arg2 != 0u, rel_off,
                                                        out_len, r_err);
                            }
                        } else {
                            ComputeLeftRightSpanDev(ptr, slen, v1, u1_hi,
                                                    mode == TENZZA_STR_DYN_RIGHT_UTF8, rel_off,
                                                    out_len, r_err);
                        }
                        if (r_err) l_err |= kDynFlagRangeErr;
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

__global__ void DynamicSliceCopyKernel(ExtStrInputDev src, const uint32_t *__restrict__ d_rel_off,
                                       const uint32_t *__restrict__ dst_offsets,
                                       const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                       uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        CopyExtStrRowSliceDev(src, row, d_rel_off[row], len, dst_chars + dst_offsets[row]);
    }
}

__device__ __forceinline__ uint64_t DynBucketizeDstRow(const uint32_t *dst_offsets,
                                                       uint64_t lo_row, uint64_t hi_row,
                                                       uint32_t byte_pos) {
    uint64_t lo = lo_row;
    uint64_t hi = hi_row + 1ULL;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (dst_offsets[mid] <= byte_pos) lo = mid + 1ULL;
        else hi = mid;
    }
    return (lo > lo_row) ? (lo - 1ULL) : lo_row;
}

__device__ __forceinline__ void DynCoopCopyBytesBulk(uint8_t *__restrict__ dst,
                                                     const uint8_t *__restrict__ src, uint32_t len,
                                                     uint32_t tid) {
    if (len < 32u) {
        for (uint32_t i = tid; i < len; i += kBlockThreads) dst[i] = src[i];
        return;
    }
    const uint32_t head =
        static_cast<uint32_t>((8u - (reinterpret_cast<uintptr_t>(dst) & 7u)) & 7u);
    if (tid < head) dst[tid] = src[tid];
    const uint32_t rem = len - head;
    const uint32_t body_bytes = rem & ~7u;
    for (uint32_t off = tid * 8u; off < body_bytes; off += kBlockThreads * 8u) {
        uint64_t w8 = 0ULL;
        __builtin_memcpy(&w8, src + head + off, 8u);
        *reinterpret_cast<uint64_t *>(dst + head + off) = w8;
    }
    const uint32_t tail_off = head + body_bytes;
    const uint32_t tail_len = len - tail_off;
    if (tid < tail_len) dst[tail_off + tid] = src[tail_off + tid];
}

__global__ void DynamicSliceCopyByteTiledKernel(
    ExtStrInputDev src, const uint32_t *__restrict__ d_rel_off,
    const uint32_t *__restrict__ dst_offsets, const uint32_t *__restrict__ d_row_len,
    uint64_t row_count, uint64_t total_bytes, uint8_t *__restrict__ dst_chars) {
    __shared__ uint64_t s_row_lo;
    __shared__ uint64_t s_row_hi;
    __shared__ uint32_t s_dst_off[kDynCopySmemRows + 1u];
    __shared__ uint32_t s_long_idx[32];
    __shared__ uint32_t s_long_cnt;
    __shared__ uint32_t s_long_ovf;

    if (row_count == 0ULL || total_bytes == 0ULL) return;
    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles =
        (total_bytes + static_cast<uint64_t>(kDynCopyTileBytes) - 1ULL) / kDynCopyTileBytes;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * static_cast<uint64_t>(kDynCopyTileBytes);
        const uint64_t tile_b1 =
            (static_cast<uint64_t>(kDynCopyTileBytes) < total_bytes - tile_b0)
                ? (tile_b0 + static_cast<uint64_t>(kDynCopyTileBytes))
                : total_bytes;

        __syncthreads();
        if (tid == 0u) {
            s_row_lo = DynBucketizeDstRow(dst_offsets, 0ULL, row_count - 1ULL,
                                          static_cast<uint32_t>(tile_b0));
        } else if (tid == 1u) {
            s_row_hi = DynBucketizeDstRow(dst_offsets, 0ULL, row_count - 1ULL,
                                          static_cast<uint32_t>(tile_b1 - 1ULL));
        }
        __syncthreads();

        const uint64_t r_lo = s_row_lo;
        const uint64_t r_hi = s_row_hi;
        if (r_lo >= row_count || r_hi >= row_count || r_lo > r_hi) continue;

        const uint64_t tile_rows = r_hi - r_lo + 1ULL;
        const uint32_t tb0_u32 = static_cast<uint32_t>(tile_b0);
        const uint32_t tb1_u32 = static_cast<uint32_t>(tile_b1);
        if (tile_rows == 1ULL) {
            const uint32_t d0 = dst_offsets[r_lo];
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanDev(src, r_lo, sp)) {
                if (!sp.is_fsst) {
                    const uint32_t src_off = d_rel_off[r_lo] + (tb0_u32 - d0);
                    DynCoopCopyBytesBulk(dst_chars + tile_b0, sp.ptr + src_off,
                                         static_cast<uint32_t>(tile_b1 - tile_b0), tid);
                } else if (tid == 0u && d0 >= tb0_u32 && d0 < tb1_u32) {
                    CopyExtStrRowSliceDev(src, r_lo, d_rel_off[r_lo], d_row_len[r_lo],
                                          dst_chars + d0);
                }
            }
            continue;
        }

        if (tile_rows > 2048ULL) {
            for (uint64_t pos = tile_b0 + static_cast<uint64_t>(tid) * 16ULL; pos < tile_b1;
                 pos += static_cast<uint64_t>(kBlockThreads) * 16ULL) {
                const uint64_t chunk_end = (pos + 16ULL < tile_b1) ? (pos + 16ULL) : tile_b1;
                uint64_t cur_p = pos;
                while (cur_p < chunk_end) {
                    const uint64_t r = DynBucketizeDstRow(
                        dst_offsets, r_lo, r_hi, static_cast<uint32_t>(cur_p));
                    const uint32_t d0 = dst_offsets[r];
                    const uint32_t d1 = dst_offsets[r + 1ULL];
                    const uint32_t seg_end =
                        (static_cast<uint64_t>(d1) < chunk_end) ? d1 : static_cast<uint32_t>(chunk_end);
                    if (seg_end <= static_cast<uint32_t>(cur_p)) break;
                    ExtStrRowRawOrFsst sp{};
                    if (ReadExtStrRowSpanDev(src, r, sp)) {
                        if (!sp.is_fsst) {
                            const uint32_t clen = seg_end - static_cast<uint32_t>(cur_p);
                            CopyBytesSimple(
                                dst_chars + cur_p,
                                sp.ptr + d_rel_off[r] + (static_cast<uint32_t>(cur_p) - d0), clen);
                        } else if (static_cast<uint32_t>(cur_p) == d0) {
                            CopyExtStrRowSliceDev(src, r, d_rel_off[r], d_row_len[r], dst_chars + d0);
                        }
                    }
                    cur_p = static_cast<uint64_t>(seg_end);
                }
            }
            continue;
        }

        for (uint64_t rb = r_lo; rb <= r_hi; rb += kDynCopySmemRows) {
            const uint32_t batch_rows = static_cast<uint32_t>(
                (static_cast<uint64_t>(kDynCopySmemRows) < (r_hi - rb + 1ULL))
                    ? static_cast<uint64_t>(kDynCopySmemRows)
                    : (r_hi - rb + 1ULL));
            for (uint32_t i = tid; i <= batch_rows; i += kBlockThreads) {
                s_dst_off[i] = dst_offsets[rb + static_cast<uint64_t>(i)];
            }
            if (tid == 0u) {
                s_long_cnt = 0u;
                s_long_ovf = 0u;
            }
            __syncthreads();

            for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                const uint32_t d0 = s_dst_off[i];
                const uint32_t d1 = s_dst_off[i + 1u];
                const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                if (out_lo >= out_hi) continue;
                const uint32_t len = out_hi - out_lo;
                if (len >= kDynLongRowThresh) {
                    const uint32_t lpos = atomicAdd(&s_long_cnt, 1u);
                    if (lpos < 32u) s_long_idx[lpos] = i;
                    else atomicOr(&s_long_ovf, 1u);
                } else {
                    const uint64_t r = rb + static_cast<uint64_t>(i);
                    ExtStrRowRawOrFsst sp{};
                    if (ReadExtStrRowSpanDev(src, r, sp)) {
                        if (!sp.is_fsst) {
                            CopyBytesSimple(dst_chars + out_lo,
                                            sp.ptr + d_rel_off[r] + (out_lo - d0), len);
                        } else if (d0 >= tb0_u32 && d0 < tb1_u32) {
                            CopyExtStrRowSliceDev(src, r, d_rel_off[r], d_row_len[r], dst_chars + d0);
                        }
                    }
                }
            }
            __syncthreads();

            const uint32_t n_long = s_long_cnt;
            if (n_long > 0u) {
                auto do_long = [&](uint32_t i) {
                    const uint32_t d0 = s_dst_off[i];
                    const uint32_t d1 = s_dst_off[i + 1u];
                    const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                    const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                    if (out_lo >= out_hi || (out_hi - out_lo) < kDynLongRowThresh) return;
                    const uint64_t r = rb + static_cast<uint64_t>(i);
                    ExtStrRowRawOrFsst sp{};
                    if (ReadExtStrRowSpanDev(src, r, sp)) {
                        if (!sp.is_fsst) {
                            DynCoopCopyBytesBulk(dst_chars + out_lo,
                                                 sp.ptr + d_rel_off[r] + (out_lo - d0),
                                                 out_hi - out_lo, tid);
                        } else if (tid == 0u && d0 >= tb0_u32 && d0 < tb1_u32) {
                            CopyExtStrRowSliceDev(src, r, d_rel_off[r], d_row_len[r],
                                                  dst_chars + d0);
                        }
                    }
                };
                if (s_long_ovf == 0u) {
                    for (uint32_t k = 0u; k < n_long; ++k) do_long(s_long_idx[k]);
                } else {
                    for (uint32_t i = 0u; i < batch_rows; ++i) do_long(i);
                }
            }
            __syncthreads();
        }
    }
}

} // namespace
} // namespace tenzza::string::ext

#include "string/string_grapheme_ops.hpp"
#include "string/string_hash_encode_ops.hpp"
#include "string/string_glob_ops.hpp"
#include "string/string_decompress_path_ops.hpp"
#include "string/string_math_ext_ops.hpp"
#include "string/string_slice_and_encode_ext.hpp"
#include "string/string_similarity_ops.hpp"
#include "string/string_regex_unicode_ops.hpp"
#include "string/string_printf_fmt_ops.hpp"
#include "string/string_temporal_ext_ops.hpp"
#include "string/string_cast_ext_ops.hpp"

namespace tenzza::string::ext {
namespace {

// ---------------------------------------------------------------------------
// 3. Full-Unicode Grapheme-Aware REVERSE Kernel
// ---------------------------------------------------------------------------

template <bool SrcFsst>
__global__ void DynamicReverseMeasureKernel(ExtStrInputDev src,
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
                ExtStrRowRawOrFsst sp{};
                if (!ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    const uint64_t slen =
                        sp.is_fsst ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens)
                                   : static_cast<uint64_t>(sp.len);
                    if (slen > kMaxU32) {
                        l_err |= kExtFlagOvf;
                    } else if (sp.is_fsst && slen > static_cast<uint64_t>(kFsstStackBufBytes)) {
                        l_err |= kExtFlagUnsup;
                    } else {
                        out_len = static_cast<uint32_t>(slen);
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

template <bool SrcFsst>
__global__ void DynamicReverseCopyKernel(ExtStrInputDev src,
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
        if (row < row_count) {
            const uint32_t len = d_row_len[row];
            if (len > 0u) {
                ExtStrRowRawOrFsst sp{};
                if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                    uint8_t *dp = dst_chars + dst_offsets[row];
                    if (!sp.is_fsst) {
                        r7_grapheme::ReverseGraphemeStringDev(sp.ptr, len, dp);
                    } else if constexpr (SrcFsst) {
                        uint8_t sbuf[kFsstStackBufBytes];
                        const uint32_t dec_len = tenzza::tl::FsstDecompressTo(
                            sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, sbuf, 0u);
                        r7_grapheme::ReverseGraphemeStringDev(sbuf, dec_len, dp);
                    }
                }
            }
        }
    }
}

template <bool SrcFsst>
__global__ void DynamicReverseUnsupMaskKernel(ExtStrInputDev src,
                                              const uint64_t *__restrict__ d_filter_bits,
                                              uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                              uint32_t *__restrict__ d_flags) {
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_ovf = 0u;
    const bool cache_src = (src.row_count > 1ULL);

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        if (row < row_count) {
            uint8_t unsup = 0u;
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (active) {
                ExtStrRowRawOrFsst sp{};
                if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                    const uint64_t slen =
                        sp.is_fsst ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens)
                                   : static_cast<uint64_t>(sp.len);
                    if (slen > kMaxU32) {
                        l_ovf = 1u;
                    } else if (sp.is_fsst && slen > static_cast<uint64_t>(kFsstStackBufBytes)) {
                        unsup = 1u;
                    }
                }
            }
            dst_bool[row] = unsup;
        }
    }
    if (l_ovf) atomicOr(&d_flags[1], kExtFlagOvf);
}

// ---------------------------------------------------------------------------
// 4. Dynamic REPEAT(str, count) Kernels
// ---------------------------------------------------------------------------

__global__ void DynamicRepeatMeasureKernel(ExtStrInputDev src, DynIntInputDev cnt_col,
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
    uint32_t l_ovf = 0u;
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
                int64_t cnt = 0LL;
                bool u_hi = false;
                const bool s_ok = ReadExtStrRowSpanCachedDev(
                    src, row, cache_src ? &s_src_cache : nullptr, sp);
                const bool c_ok = s_ok && ReadDynIntRowDev(cnt_col, row, cnt, u_hi);
                if (!c_ok) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    const uint64_t slen =
                        sp.is_fsst ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens)
                                   : static_cast<uint64_t>(sp.len);
                    if (slen == 0ULL || (!u_hi && cnt <= 0LL)) {
                        out_len = 0u;
                    } else if (u_hi || static_cast<uint64_t>(cnt) > kMaxU32 ||
                               slen > kMaxU32 / static_cast<uint64_t>(cnt)) {
                        l_ovf = 1u;
                    } else {
                        out_len = static_cast<uint32_t>(slen * static_cast<uint64_t>(cnt));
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
    if (l_ovf) atomicOr(&d_flags[1], kExtFlagOvf);
}

__global__ void DynamicRepeatCopyKernel(ExtStrInputDev src,
                                        const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                        uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t out_len = d_row_len[row];
        if (out_len == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadExtStrRowSpanDev(src, row, sp)) continue;
        uint8_t *dp = dst_chars + dst_offsets[row];
        const uint32_t slen = CopyExtStrRowSpanDev(sp, dp);
        if (slen == 0u || slen >= out_len) continue;
        for (uint32_t off = slen; off < out_len; off += slen) {
            const uint32_t chunk = (out_len - off < slen) ? (out_len - off) : slen;
            CopyBytesSimple(dp + off, dp, chunk);
        }
    }
}

__device__ __forceinline__ bool CheckedAddI64Dyn(int64_t a, int64_t b, int64_t &out) {
    if ((b > 0LL && a > kDynI64Max - b) || (b < 0LL && a < kDynI64Min - b)) return false;
    out = a + b;
    return true;
}

__device__ __forceinline__ bool CheckedMulI64Dyn(int64_t a, int64_t b, int64_t &out) {
    if (a == 0LL || b == 0LL) {
        out = 0LL;
        return true;
    }
    if ((a == -1LL && b == kDynI64Min) || (b == -1LL && a == kDynI64Min)) return false;
    const __int128 prod = static_cast<__int128>(a) * static_cast<__int128>(b);
    if (prod < static_cast<__int128>(kDynI64Min) || prod > static_cast<__int128>(kDynI64Max)) {
        return false;
    }
    out = static_cast<int64_t>(prod);
    return true;
}

__global__ void DynamicIntervalEpochKernel(const TenzzaI128 *__restrict__ src_iv,
                                           const uint64_t *__restrict__ src_valid,
                                           uint64_t src_rows,
                                           const uint64_t *__restrict__ filter_bits,
                                           uint32_t kind, uint64_t row_count,
                                           void *__restrict__ dst_out,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t r = br + threadIdx.x;
        uint8_t vf = 0u;
        if (r < row_count) {
            const uint64_t sr = (src_rows == 1ULL) ? 0ULL : r;
            const bool pass =
                (filter_bits == nullptr) || tenzza::runtime::prim::BitmaskRowValid(filter_bits, r);
            if (pass && src_iv != nullptr &&
                tenzza::runtime::prim::BitmaskRowValid(src_valid, sr)) {
                const TenzzaI128 bits = src_iv[sr];
                const int64_t upper = static_cast<int64_t>(static_cast<uint64_t>(bits.hi) >> 32u);
                const int64_t months = (bits.hi < 0LL) ? (upper - 4294967296LL) : upper;
                const int64_t days =
                    static_cast<int64_t>(static_cast<uint32_t>(bits.hi)) - 2147483648LL;
                const int64_t micros = (bits.lo >= (1ULL << 63u))
                                           ? static_cast<int64_t>(bits.lo - (1ULL << 63u))
                                           : (kDynI64Min + static_cast<int64_t>(bits.lo));
                if (kind == 1u) {
                    const int64_t years = months / 12LL;
                    const int64_t tdays = 365LL * years + 30LL * (months % 12LL) + days;
                    const int64_t sec = tdays * 86400LL + years * 21600LL;
                    static_cast<double *>(dst_out)[r] =
                        static_cast<double>(sec) + static_cast<double>(micros) / 1000000.0;
                    vf = 1u;
                } else if (kind == 2u) {
                    int64_t mm = 0LL, md = 0LL, tot = micros / 1000LL;
                    if (!CheckedMulI64Dyn(months, 2592000000LL, mm) ||
                        !CheckedMulI64Dyn(days, 86400000LL, md) ||
                        !CheckedAddI64Dyn(tot, mm, tot) || !CheckedAddI64Dyn(tot, md, tot)) {
                        l_err |= kDynFlagRangeErr;
                        static_cast<int64_t *>(dst_out)[r] = 0LL;
                    } else {
                        static_cast<int64_t *>(dst_out)[r] = tot;
                        vf = 1u;
                    }
                } else {
                    int64_t um = 0LL, ud = 0LL, tot = micros;
                    if (!CheckedMulI64Dyn(months, 2592000000000LL, um) ||
                        !CheckedMulI64Dyn(days, 86400000000LL, ud) ||
                        !CheckedAddI64Dyn(tot, um, tot) || !CheckedAddI64Dyn(tot, ud, tot)) {
                        l_err |= kDynFlagRangeErr;
                        static_cast<int64_t *>(dst_out)[r] = 0LL;
                    } else if (kind == 4u) {
                        int64_t ns = 0LL;
                        if (!CheckedMulI64Dyn(tot, 1000LL, ns)) {
                            l_err |= kDynFlagRangeErr;
                            static_cast<int64_t *>(dst_out)[r] = 0LL;
                        } else {
                            static_cast<int64_t *>(dst_out)[r] = ns;
                            vf = 1u;
                        }
                    } else {
                        static_cast<int64_t *>(dst_out)[r] = tot;
                        vf = 1u;
                    }
                }
            } else {
                if (kind == 1u) {
                    static_cast<double *>(dst_out)[r] = 0.0;
                } else {
                    static_cast<int64_t *>(dst_out)[r] = 0LL;
                }
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void DynamicPackMicrosToIntervalKernel(const int64_t *__restrict__ src_us,
                                                  const uint64_t *__restrict__ src_valid,
                                                  uint64_t src_rows,
                                                  const uint64_t *__restrict__ filter_bits,
                                                  uint64_t row_count,
                                                  TenzzaI128 *__restrict__ dst_out,
                                                  uint64_t *__restrict__ dst_valid,
                                                  uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t l_null = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t r = br + threadIdx.x;
        uint8_t vf = 0u;
        if (r < row_count) {
            const uint64_t sr = (src_rows == 1ULL) ? 0ULL : r;
            const bool pass =
                (filter_bits == nullptr) || tenzza::runtime::prim::BitmaskRowValid(filter_bits, r);
            if (pass && src_us != nullptr &&
                tenzza::runtime::prim::BitmaskRowValid(src_valid, sr)) {
                const int64_t delta_us = src_us[sr];
                const int64_t days = delta_us / 86400000000LL;
                const int64_t rem_us = delta_us % 86400000000LL;
                TenzzaI128 packed{};
                packed.lo = static_cast<uint64_t>(rem_us) ^ (1ULL << 63u);
                packed.hi = days + 2147483648LL;
                dst_out[r] = packed;
                vf = 1u;
            } else {
                dst_out[r] = TenzzaI128{0ULL, 0LL};
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
}

} // namespace

int32_t EvalDynamicScalarStringOpHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                      uint8_t mode, const char *h_sep_or_null, uint32_t sep_len,
                                      uint8_t sep_is_null, TenzzaColumnView *dst_out,
                                      int32_t device_id);

int32_t EvalDynamicStringOpHost(const TenzzaColumnView *inputs, uint32_t num_inputs, uint8_t mode,
                                const char *h_sep_or_null, uint32_t sep_len, uint8_t sep_is_null,
                                TenzzaColumnView *dst_out, int32_t device_id) {
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (mode == TENZZA_STR_DYN_INTERVAL_EPOCH || mode == TENZZA_STR_DYN_TS_DIFF_INTERVAL) {
        const int32_t out_dt =
            (mode == TENZZA_STR_DYN_TS_DIFF_INTERVAL)
                ? TENZZA_DTYPE_I128
                : ((sep_len == 1u) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64);
        ResetOutView(dst_out, out_dt);
        if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
        const bool has_fv = (sep_is_null != 0u);
        if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
        if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
        const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
        const TenzzaColumnView &in0 = inputs[0];
        const int32_t exp_in_dt =
            (mode == TENZZA_STR_DYN_INTERVAL_EPOCH) ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_I64;
        if (in0.storage_kind != TENZZA_STORAGE_FLAT || in0.dtype != exp_in_dt) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (mode == TENZZA_STR_DYN_INTERVAL_EPOCH && (sep_len < 1u || sep_len > 4u)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        const int32_t drc0 = ValidateDevice(device_id);
        if (drc0 != TENZZA_STRING_OK) return drc0;
        uint64_t nrows = in0.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (in0.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;
        if ((in0.row_count != nrows && in0.row_count != 1ULL) ||
            (has_fv && d_fb != nullptr && fr != nrows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        const size_t elem_sz =
            (mode == TENZZA_STR_DYN_TS_DIFF_INTERVAL) ? sizeof(TenzzaI128) : sizeof(int64_t);
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * elem_sz) ||
            !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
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
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        if (mode == TENZZA_STR_DYN_INTERVAL_EPOCH) {
            DynamicIntervalEpochKernel<<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const TenzzaI128 *>(in0.d_data), in0.d_valid_bits, in0.row_count, d_fb,
                sep_len, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            DynamicPackMicrosToIntervalKernel<<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const int64_t *>(in0.d_data), in0.d_valid_bits, in0.row_count, d_fb,
                nrows, b_data.As<TenzzaI128>(), b_valid.As<uint64_t>(), d_meta->flags);
        }
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kDynFlagRangeErr) != 0u) {
            dst_out->has_nulls = 2u;
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }
    if (mode >= TENZZA_STR_DYN_LENGTH_GRAPHEME) {
        if (mode <= TENZZA_STR_DYN_SUBSTRING_GRAPHEME) {
            return r7_grapheme::EvalGraphemeOpsHost(inputs, num_inputs, mode, sep_is_null,
                                                    dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_DECOMPRESS_STRING || mode == TENZZA_STR_DYN_PARSE_PATH ||
            mode == TENZZA_STR_DYN_STRIP_ACCENTS || mode == TENZZA_STR_DYN_STRPTIME) {
            return r7_decomp_path::EvalDecompPathAccentsStrptimeHost(
                inputs, num_inputs, mode, h_sep_or_null, sep_len, sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_GLOB || mode == TENZZA_STR_DYN_SPLIT_LENGTH ||
            mode == TENZZA_STR_DYN_SPLIT_CONTAINS || mode == TENZZA_STR_DYN_SPLIT_EXTRACT ||
            mode == TENZZA_STR_DYN_CONCAT_WS_DYN || mode == TENZZA_STR_DYN_GREATEST_LEAST_STR) {
            return r7_glob_split::EvalGlobSplitConcatOpsHost(inputs, num_inputs, mode, sep_len,
                                                             sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_HASH_MULTI || mode == TENZZA_STR_DYN_SHA256 ||
            mode == TENZZA_STR_DYN_MD5_NUMBER || mode == TENZZA_STR_DYN_HEX ||
            mode == TENZZA_STR_DYN_UNHEX || mode == TENZZA_STR_DYN_BASE64_ENC ||
            mode == TENZZA_STR_DYN_BASE64_DEC || mode == TENZZA_STR_DYN_BIN ||
            mode == TENZZA_STR_DYN_URL_ENCODE || mode == TENZZA_STR_DYN_URL_DECODE ||
            mode == TENZZA_STR_DYN_DECODE_UTF8) {
            return r7_hash_enc::EvalHashAndEncodeOpsHost(inputs, num_inputs, mode, h_sep_or_null,
                                                         sep_len, sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_MATH_EXT) {
            return r7_math_ext::EvalMathExtOpsHost(inputs, num_inputs, h_sep_or_null, sep_len,
                                                   sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_ARRAY_SLICE_STR || mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR ||
            mode == TENZZA_STR_DYN_SPLIT_POSITION || mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP ||
            mode == TENZZA_STR_DYN_REGEXP_ESCAPE || mode == TENZZA_STR_DYN_TO_BASE ||
            mode == TENZZA_STR_DYN_SHA1 || mode == TENZZA_STR_DYN_UNBIN) {
            return r8_slice_enc::EvalSlicePathEncodeExtHost(inputs, num_inputs, mode, sep_len,
                                                            sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_SIMILARITY) {
            return r8_similarity::EvalSimilarityOpsHost(inputs, num_inputs, sep_len, sep_is_null,
                                                        dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_REGEXP_UNICODE) {
            return r8_regex_uni::EvalUnicodeRegexOpsHost(inputs, num_inputs, h_sep_or_null, sep_len,
                                                         sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_PRINTF_FMT) {
            return r8_printf_fmt::EvalPrintfFmtHost(inputs, num_inputs, h_sep_or_null, sep_len,
                                                    sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_TEMPORAL_EXT) {
            return r8_temporal::EvalTemporalExtOpsHost(inputs, num_inputs, h_sep_or_null, sep_len,
                                                       sep_is_null, dst_out, device_id);
        }
        if (mode == TENZZA_STR_DYN_CAST_EXT) {
            return r8_cast_ext::EvalCastExtOpsHost(inputs, num_inputs, h_sep_or_null, sep_len,
                                                   sep_is_null, dst_out, device_id);
        }
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    if (mode >= TENZZA_STR_DYN_LIKE_2COL) {
        return EvalDynamicScalarStringOpHost(inputs, num_inputs, mode, h_sep_or_null, sep_len,
                                             sep_is_null, dst_out, device_id);
    }

    int32_t out_dtype = TENZZA_DTYPE_VARCHAR;
    if (mode == TENZZA_STR_DYN_CONTAINS_2COL || mode == TENZZA_STR_DYN_PREFIX_2COL ||
        mode == TENZZA_STR_DYN_SUFFIX_2COL || mode == TENZZA_STR_DYN_REVERSE_UNSUP_MASK) {
        out_dtype = TENZZA_DTYPE_BOOL;
    } else if (mode == TENZZA_STR_DYN_STRPOS_2COL) {
        out_dtype = TENZZA_DTYPE_I64;
    } else if (mode == TENZZA_STR_DYN_SUBSTRING_UTF8 || mode == TENZZA_STR_DYN_LEFT_UTF8 ||
               mode == TENZZA_STR_DYN_RIGHT_UTF8 || mode == TENZZA_STR_DYN_REVERSE ||
               mode == TENZZA_STR_DYN_REPEAT) {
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

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    ExtStrInputDev src_dev{};
    const int32_t s_rc = ResolveStringInput(inputs[0], src_dev, pinned);
    if (s_rc != TENZZA_STRING_OK) return s_rc;

    uint64_t total_rows = src_dev.row_count;
    bool any_zero = (src_dev.row_count == 0ULL);

    // -----------------------------------------------------------------------
    // Branch A0: Per-Row REVERSE Unsupported Mask (BOOL, no NULLs)
    // -----------------------------------------------------------------------
    if (mode == TENZZA_STR_DYN_REVERSE_UNSUP_MASK) {
        if (op_inputs != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        if (has_filter_view && filter_rows > 0ULL && filter_rows > total_rows) {
            total_rows = filter_rows;
        }
        if (any_zero || total_rows == 0ULL) return TENZZA_STRING_OK;
        if ((src_dev.row_count != total_rows && src_dev.row_count != 1ULL) ||
            (has_filter_view && d_filter_bits != nullptr && filter_rows != total_rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        ScopedDeviceBuf b_data(device_id);
        if (!b_data.Alloc(total_rows)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        const size_t need = kScratchAlign;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(total_rows);
        if (src_dev.kind != kInVNativeFsst) {
            DynamicReverseUnsupMaskKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_filter_bits, total_rows, b_data.As<uint8_t>(), d_meta->flags);
        } else {
            DynamicReverseUnsupMaskKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_filter_bits, total_rows, b_data.As<uint8_t>(), d_meta->flags);
        }
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kExtFlagOvf) != 0u) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        dst_out->d_data = b_data.Release();
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
        dst_out->row_count = total_rows;
        dst_out->byte_count = 0ULL;
        return TENZZA_STRING_OK;
    }

    // -----------------------------------------------------------------------
    // Branch A: 2-Column String Predicates & STRPOS (BOOL / I64 output)
    // -----------------------------------------------------------------------
    if (mode == TENZZA_STR_DYN_CONTAINS_2COL || mode == TENZZA_STR_DYN_STRPOS_2COL ||
        mode == TENZZA_STR_DYN_PREFIX_2COL || mode == TENZZA_STR_DYN_SUFFIX_2COL) {
        if (op_inputs != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        ExtStrInputDev ndl_dev{};
        const int32_t n_rc = ResolveStringInput(inputs[1], ndl_dev, pinned);
        if (n_rc != TENZZA_STRING_OK) return n_rc;
        if (ndl_dev.row_count == 0ULL) any_zero = true;
        if (ndl_dev.row_count > total_rows) total_rows = ndl_dev.row_count;
        if (has_filter_view && filter_rows > 0ULL && filter_rows > total_rows) {
            total_rows = filter_rows;
        }
        if (any_zero || total_rows == 0ULL) return TENZZA_STRING_OK;
        if ((src_dev.row_count != total_rows && src_dev.row_count != 1ULL) ||
            (ndl_dev.row_count != total_rows && ndl_dev.row_count != 1ULL) ||
            (has_filter_view && d_filter_bits != nullptr && filter_rows != total_rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }

        const uint64_t valid_words = NumBitmaskWords(total_rows);
        const uint64_t elem_bytes = (out_dtype == TENZZA_DTYPE_I64) ? sizeof(int64_t) : 1ULL;
        ScopedDeviceBuf b_data(device_id);
        ScopedDeviceBuf b_valid(device_id);
        if (!b_data.Alloc(total_rows * elem_bytes) ||
            !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }

        size_t need = kScratchAlign * 2u;
        if (!AddAligned(need, static_cast<size_t>(kDynLongQueueCap), sizeof(uint32_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        auto *d_long_cnt = ba.Alloc<uint32_t>(1u);
        auto *d_long_rows = ba.Alloc<uint32_t>(kDynLongQueueCap);
        if (!d_meta || !d_long_cnt || !d_long_rows) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
            HipFail(hipMemsetAsync(d_long_cnt, 0, sizeof(uint32_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(total_rows);
        uint8_t *dst_b = (out_dtype == TENZZA_DTYPE_BOOL) ? b_data.As<uint8_t>() : nullptr;
        int64_t *dst_i = (out_dtype == TENZZA_DTYPE_I64) ? b_data.As<int64_t>() : nullptr;
        const bool hay_fsst = (src_dev.kind == kInVNativeFsst);
        const bool ndl_fsst = (ndl_dev.kind == kInVNativeFsst);
        if (!hay_fsst && !ndl_fsst) {
            DynamicBinaryStrPredKernel<false, false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, ndl_dev, d_filter_bits, mode, total_rows, dst_b, dst_i,
                b_valid.As<uint64_t>(), d_meta->flags, d_long_rows, d_long_cnt);
        } else if (hay_fsst && !ndl_fsst) {
            DynamicBinaryStrPredKernel<true, false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, ndl_dev, d_filter_bits, mode, total_rows, dst_b, dst_i,
                b_valid.As<uint64_t>(), d_meta->flags, d_long_rows, d_long_cnt);
        } else if (!hay_fsst && ndl_fsst) {
            DynamicBinaryStrPredKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, ndl_dev, d_filter_bits, mode, total_rows, dst_b, dst_i,
                b_valid.As<uint64_t>(), d_meta->flags, d_long_rows, d_long_cnt);
        } else {
            DynamicBinaryStrPredKernel<true, true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, ndl_dev, d_filter_bits, mode, total_rows, dst_b, dst_i,
                b_valid.As<uint64_t>(), d_meta->flags, d_long_rows, d_long_cnt);
        }
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        DynamicBinaryStrPredLongCtaKernel<<<256u, kBlockThreads, 0, stream>>>(
            src_dev, ndl_dev, mode, d_long_rows, d_long_cnt, dst_b, dst_i);

        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;

        if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        } else {
            dst_out->d_valid_bits = nullptr;
            dst_out->has_nulls = 0u;
        }
        dst_out->row_count = total_rows;
        dst_out->byte_count = 0ULL;
        return TENZZA_STRING_OK;
    }

    // -----------------------------------------------------------------------
    // Branch B: Variable-Length VARCHAR Outputs (SUBSTRING / LEFT / RIGHT / REVERSE / REPEAT)
    // -----------------------------------------------------------------------
    DynIntInputDev arg1_dev{};
    DynIntInputDev arg2_dev{};
    uint8_t has_arg2 = 0u;
    const bool is_slice_op =
        (mode == TENZZA_STR_DYN_SUBSTRING_UTF8 || mode == TENZZA_STR_DYN_LEFT_UTF8 ||
         mode == TENZZA_STR_DYN_RIGHT_UTF8);
    if (mode == TENZZA_STR_DYN_REVERSE) {
        if (op_inputs != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    } else if (mode == TENZZA_STR_DYN_SUBSTRING_UTF8) {
        if (op_inputs != 2u && op_inputs != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        const int32_t a1_rc = ResolveIntInput(inputs[1], arg1_dev);
        if (a1_rc != TENZZA_STRING_OK) return a1_rc;
        if (arg1_dev.row_count == 0ULL) any_zero = true;
        if (arg1_dev.row_count > total_rows) total_rows = arg1_dev.row_count;
        if (op_inputs == 3u) {
            has_arg2 = 1u;
            const int32_t a2_rc = ResolveIntInput(inputs[2], arg2_dev);
            if (a2_rc != TENZZA_STRING_OK) return a2_rc;
            if (arg2_dev.row_count == 0ULL) any_zero = true;
            if (arg2_dev.row_count > total_rows) total_rows = arg2_dev.row_count;
        }
    } else {
        // LEFT / RIGHT / REPEAT
        if (op_inputs != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        const int32_t a1_rc = ResolveIntInput(inputs[1], arg1_dev);
        if (a1_rc != TENZZA_STRING_OK) return a1_rc;
        if (arg1_dev.row_count == 0ULL) any_zero = true;
        if (arg1_dev.row_count > total_rows) total_rows = arg1_dev.row_count;
    }

    if (has_filter_view && filter_rows > 0ULL && filter_rows > total_rows) {
        total_rows = filter_rows;
    }
    if (any_zero || total_rows == 0ULL) return TENZZA_STRING_OK;
    if ((src_dev.row_count != total_rows && src_dev.row_count != 1ULL) ||
        (mode != TENZZA_STR_DYN_REVERSE && arg1_dev.row_count != total_rows &&
         arg1_dev.row_count != 1ULL) ||
        (has_arg2 != 0u && arg2_dev.row_count != total_rows && arg2_dev.row_count != 1ULL) ||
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
    if ((is_slice_op && !AddAligned(need, static_cast<size_t>(total_rows), sizeof(uint32_t))) ||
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
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    uint32_t *d_rel_off = is_slice_op ? ba.Alloc<uint32_t>(static_cast<size_t>(total_rows)) : nullptr;
    auto *d_row_len = b_lengths.As<uint32_t>();
    auto *d_offsets = b_offsets.As<uint32_t>();
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || (is_slice_op && !d_rel_off) || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(total_rows);
    const bool src_fsst = (src_dev.kind == kInVNativeFsst);
    if (is_slice_op) {
        const bool clamp_start = mode == TENZZA_STR_DYN_SUBSTRING_UTF8 &&
                                 sep_len == 1u && h_sep_or_null && h_sep_or_null[0] != 0;
        if (!src_fsst) {
            DynamicSliceMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, arg1_dev, arg2_dev, has_arg2, mode, clamp_start, d_filter_bits, total_rows, d_rel_off,
                d_row_len, d_offsets, b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            DynamicSliceMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, arg1_dev, arg2_dev, has_arg2, mode, clamp_start, d_filter_bits, total_rows, d_rel_off,
                d_row_len, d_offsets, b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    } else if (mode == TENZZA_STR_DYN_REVERSE) {
        if (!src_fsst) {
            DynamicReverseMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_filter_bits, total_rows, d_row_len, d_offsets, b_valid.As<uint64_t>(),
                d_meta->flags, &d_meta->total_bytes);
        } else {
            DynamicReverseMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_filter_bits, total_rows, d_row_len, d_offsets, b_valid.As<uint64_t>(),
                d_meta->flags, &d_meta->total_bytes);
        }
    } else {
        DynamicRepeatMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            src_dev, arg1_dev, d_filter_bits, total_rows, d_row_len, d_offsets,
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    }

    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (!FinishDynStringMeasure(stream, d_temp, temp_alloc, d_row_len, d_offsets, scan_count,
                                d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if ((hm->flags[1] & kDynFlagRangeErr) != 0u) {
        dst_out->has_nulls = 2u; // Signal explicit substring out-of-range error to caller.
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if ((hm->flags[1] & kExtFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    if (total_bytes > 0ULL) {
        guard.dirty = true;
        if (is_slice_op) {
            const uint64_t n_tiles =
                (total_bytes + static_cast<uint64_t>(kDynCopyTileBytes) - 1ULL) / kDynCopyTileBytes;
            const uint32_t tgrid = static_cast<uint32_t>(
                n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
            DynamicSliceCopyByteTiledKernel<<<tgrid, kBlockThreads, 0, stream>>>(
                src_dev, d_rel_off, d_offsets, d_row_len, total_rows, total_bytes,
                b_data.As<uint8_t>());
        } else if (mode == TENZZA_STR_DYN_REVERSE) {
            if (!src_fsst) {
                DynamicReverseCopyKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_offsets, d_row_len, total_rows, b_data.As<uint8_t>());
            } else {
                DynamicReverseCopyKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_offsets, d_row_len, total_rows, b_data.As<uint8_t>());
            }
        } else {
            DynamicRepeatCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_offsets, d_row_len, total_rows, b_data.As<uint8_t>());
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
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = total_rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

} // namespace tenzza::string::ext
