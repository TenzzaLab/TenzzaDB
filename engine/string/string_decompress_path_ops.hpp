// SPDX-License-Identifier: Apache-2.0
// The temporal handling and synchronization changes are licensed under LicenseRef-MITNAR-1.0.
// GPU __internal_decompress_string, PARSE_{DIRNAME,DIRPATH,FILENAME}, STRIP_ACCENTS,
// and STRPTIME / TRY_STRPTIME (CUDA & AMD ROCm HIP portable).
#pragma once

#include "common/text_and_format/temporal_parsing.hpp"
#include "string/string_extended_ops_common.hpp"
#define TENZZA_DICT_TRANSFORMS_CORE_ONLY 1
#include "string/string_dict_transforms.hpp"
#undef TENZZA_DICT_TRANSFORMS_CORE_ONLY
#include "string/unicode_strip_accents_lut.hpp"
#include "runtime/duckdb_semantics.hpp"

namespace tenzza::string::ext {
namespace r7_decomp_path {

// ---------------------------------------------------------------------------
// 1. __internal_decompress_string (exact DuckDB CompressedMaterialization)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t DecompressStringRowDev(const void *d_data, uint8_t dtype,
                                                           uint8_t is_biased_u128, uint64_t r,
                                                           uint8_t *dst_or_null) {
    if (dtype == TENZZA_DTYPE_U8) {
        const uint8_t v = static_cast<const uint8_t *>(d_data)[r];
        if (v == 0u) return 0u;
        if (dst_or_null) dst_or_null[0] = static_cast<uint8_t>(v - 1u);
        return 1u;
    }
    uint8_t raw[16]{};
    uint32_t width = 0u;
    if (dtype == TENZZA_DTYPE_U16) {
        const uint16_t v = static_cast<const uint16_t *>(d_data)[r];
        raw[0] = static_cast<uint8_t>(v & 0xFFu);
        raw[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        width = 2u;
    } else if (dtype == TENZZA_DTYPE_U32) {
        const uint32_t v = static_cast<const uint32_t *>(d_data)[r];
        for (uint32_t i = 0u; i < 4u; ++i) raw[i] = static_cast<uint8_t>((v >> (i << 3u)) & 0xFFu);
        width = 4u;
    } else if (dtype == TENZZA_DTYPE_U64) {
        const uint64_t v = static_cast<const uint64_t *>(d_data)[r];
        for (uint32_t i = 0u; i < 8u; ++i) raw[i] = static_cast<uint8_t>((v >> (i << 3u)) & 0xFFu);
        width = 8u;
    } else if (dtype == TENZZA_DTYPE_I128) {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(d_data)[r];
        const uint64_t lo = v.lo;
        // DuckDB compress_string stores HUGEINT raw little-endian bytes (no sign flip).
        // Tenzza stores UHUGEINT biased (hi ^ (1ULL << 63)), so unbias only when is_biased_u128 != 0.
        const uint64_t hi = static_cast<uint64_t>(v.hi) ^ (is_biased_u128 ? (1ULL << 63u) : 0ULL);
        for (uint32_t i = 0u; i < 8u; ++i) {
            raw[i] = static_cast<uint8_t>((lo >> (i << 3u)) & 0xFFu);
            raw[8u + i] = static_cast<uint8_t>((hi >> (i << 3u)) & 0xFFu);
        }
        width = 16u;
    } else {
        return 0u;
    }
    const uint32_t len = (raw[0] < width) ? static_cast<uint32_t>(raw[0]) : (width - 1u);
    if (dst_or_null) {
        for (uint32_t i = 0u; i < len; ++i) {
            dst_or_null[i] = raw[width - 1u - i];
        }
    }
    return len;
}

__global__ void DecompressStringMeasureKernel(const void *d_data, const uint64_t *d_valid,
                                              uint64_t src_rows, uint8_t dtype,
                                              uint8_t is_biased_u128,
                                              const uint64_t *d_filter_bits, uint64_t row_count,
                                              uint32_t *d_row_len, uint32_t *dst_offsets,
                                              uint64_t *dst_valid, uint32_t *d_flags,
                                              unsigned long long *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active || d_data == nullptr || !tenzza::runtime::prim::BitmaskRowValid(d_valid, sr)) {
                l_null = 1u;
            } else {
                vf = 1u;
                out_len = DecompressStringRowDev(d_data, dtype, is_biased_u128, sr, nullptr);
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void DecompressStringWriteKernel(const void *d_data, uint64_t src_rows, uint8_t dtype,
                                            uint8_t is_biased_u128, const uint32_t *dst_offsets,
                                            const uint32_t *d_row_len, uint64_t row_count,
                                            uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
        (void)DecompressStringRowDev(d_data, dtype, is_biased_u128, sr,
                                     dst_chars + dst_offsets[row]);
    }
}

// ---------------------------------------------------------------------------
// 2. PARSE_DIRNAME / PARSE_DIRPATH / PARSE_FILENAME (both_slash / forward / backslash)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool IsPathSepDev(uint8_t c, uint32_t sep_kind) {
    // sep_kind: 0=both_slash ('/' or '\\'), 1=forward_slash ('/'), 2=backslash ('\\')
    if (sep_kind == 1u) return c == '/';
    if (sep_kind == 2u) return c == '\\';
    return c == '/' || c == '\\';
}

__device__ __forceinline__ void ComputeParsePathSpanDev(const uint8_t *p, uint32_t len,
                                                        uint32_t submode, uint32_t &rel_off,
                                                        uint32_t &out_len) {
    // submode[1:0]: 0=dirname, 1=dirpath, 2=filename, 3=filename(trim_ext=true)
    // submode[3:2]: 0=both_slash, 1=forward_slash, 2=backslash
    const uint32_t op = submode & 3u;
    const uint32_t sep_kind = (submode >> 2u) & 3u;
    rel_off = 0u;
    out_len = 0u;
    if (len == 0u) return;
    if (op == 0u) {
        if (IsPathSepDev(p[0], sep_kind)) {
            rel_off = 0u;
            out_len = 1u;
            return;
        }
        for (uint32_t i = 0u; i < len; ++i) {
            if (IsPathSepDev(p[i], sep_kind)) {
                rel_off = 0u;
                out_len = i;
                return;
            }
        }
        return;
    }
    uint32_t last_sep = 0xFFFFFFFFu;
    for (uint32_t i = len; i > 0u; --i) {
        if (IsPathSepDev(p[i - 1u], sep_kind)) {
            last_sep = i - 1u;
            break;
        }
    }
    if (op == 1u) {
        if (last_sep == 0xFFFFFFFFu) return;
        if (last_sep == 0u && len == 1u) {
            rel_off = 0u;
            out_len = 1u;
            return;
        }
        rel_off = 0u;
        out_len = last_sep;
        return;
    }
    // filename (op 2 or 3)
    const uint32_t fstart = (last_sep == 0xFFFFFFFFu) ? 0u : (last_sep + 1u);
    uint32_t flen = len - fstart;
    if (op == 3u && flen > 0u) {
        for (uint32_t i = flen; i > 0u; --i) {
            if (p[fstart + i - 1u] == '.') {
                flen = i - 1u;
                break;
            }
        }
    }
    rel_off = fstart;
    out_len = flen;
}

template <bool SrcFsst>
__global__ void ParsePathMeasureKernel(ExtStrInputDev src, uint32_t submode,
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
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u, out_len = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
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
                    ComputeParsePathSpanDev(ptr, slen, submode, rel_off, out_len);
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
// 3. STRIP_ACCENTS (ASCII fast path + full-Unicode LUT)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t Utf8CpByteLenDev(uint32_t cp) {
    if (cp < 0x80u) return 1u;
    if (cp < 0x800u) return 2u;
    if (cp < 0x10000u) return 3u;
    return 4u;
}

__device__ __forceinline__ uint32_t WriteUtf8CpDev(uint32_t cp, uint8_t *dst) {
    if (cp < 0x80u) {
        dst[0] = static_cast<uint8_t>(cp);
        return 1u;
    }
    if (cp < 0x800u) {
        dst[0] = static_cast<uint8_t>(0xC0u | (cp >> 6u));
        dst[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        dst[0] = static_cast<uint8_t>(0xE0u | (cp >> 12u));
        dst[1] = static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu));
        dst[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    dst[0] = static_cast<uint8_t>(0xF0u | (cp >> 18u));
    dst[1] = static_cast<uint8_t>(0x80u | ((cp >> 12u) & 0x3Fu));
    dst[2] = static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu));
    dst[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
    return 4u;
}

__device__ __forceinline__ bool CanStartHangulComposeDev(uint32_t cp) {
    return (cp >= 0x1100u && cp <= 0x1112u) ||
           (cp >= 0xAC00u && cp <= 0xD7A3u && ((cp - 0xAC00u) % 28u) == 0u);
}

__device__ __forceinline__ uint32_t StripAccentsSpanDev(const ExtStrRowRawOrFsst &sp,
                                                        uint8_t *dst_or_null) {
    if (!sp.is_fsst) {
        bool all_ascii = true;
        for (uint32_t i = 0u; i < sp.len; ++i) {
            if ((sp.ptr[i] & 0x80u) != 0u) { all_ascii = false; break; }
        }
        if (all_ascii) {
            if (dst_or_null && sp.len > 0u) CopyBytesSimple(dst_or_null, sp.ptr, sp.len);
            return sp.len;
        }
    }
    uint32_t out = 0u;
    bool has_pend = false;
    uint32_t pend_cp = 0u;
    auto emit_cp = [&](uint32_t cp) {
        if (dst_or_null) out += WriteUtf8CpDev(cp, dst_or_null + out);
        else out += Utf8CpByteLenDev(cp);
    };
    auto flush_pend = [&]() {
        if (has_pend) {
            emit_cp(pend_cp);
            has_pend = false;
        }
    };
    auto feed_cp = [&](uint32_t cp) {
        bool dummy = false;
        const uint32_t mapped = tenzza::string::strip_accents::StripAccentCpDev(cp, dummy);
        if (mapped == 0u) return;
        if (has_pend) {
            if (pend_cp >= 0x1100u && pend_cp <= 0x1112u && mapped >= 0x1161u &&
                mapped <= 0x1175u) {
                pend_cp = 0xAC00u + ((pend_cp - 0x1100u) * 21u + (mapped - 0x1161u)) * 28u;
                return;
            }
            if (pend_cp >= 0xAC00u && pend_cp <= 0xD7A3u && ((pend_cp - 0xAC00u) % 28u) == 0u &&
                mapped >= 0x11A8u && mapped <= 0x11C2u) {
                emit_cp(pend_cp + (mapped - 0x11A7u));
                has_pend = false;
                return;
            }
            emit_cp(pend_cp);
            if (CanStartHangulComposeDev(mapped)) {
                pend_cp = mapped;
            } else {
                emit_cp(mapped);
                has_pend = false;
            }
        } else if (CanStartHangulComposeDev(mapped)) {
            pend_cp = mapped;
            has_pend = true;
        } else {
            emit_cp(mapped);
        }
    };

    if (!sp.is_fsst) {
        uint32_t pos = 0u;
        while (pos < sp.len) {
            const uint8_t b0 = sp.ptr[pos];
            if (b0 < 0x80u) {
                flush_pend();
                if (dst_or_null) dst_or_null[out] = b0;
                ++out;
                ++pos;
                continue;
            }
            uint32_t sz = 0u;
            const int32_t cp = r7_grapheme::DecodeUtf8GraphemeCpDev(sp.ptr, pos, sp.len, sz);
            if (cp < 0) {
                flush_pend();
                if (dst_or_null) dst_or_null[out] = b0;
                ++out;
                ++pos;
                continue;
            }
            feed_cp(static_cast<uint32_t>(cp));
            pos += sz;
        }
    } else {
        ExtFsstCursor cur{};
        uint8_t win[4];
        uint32_t wlen = 0u;
        bool eof = false;
        auto refill = [&]() {
            while (!eof && wlen < 4u) {
                uint8_t b = 0u;
                if (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                    win[wlen++] = b;
                } else {
                    eof = true;
                }
            }
        };
        auto consume = [&](uint32_t n) {
            for (uint32_t k = n; k < wlen; ++k) win[k - n] = win[k];
            wlen -= n;
        };
        refill();
        while (wlen > 0u) {
            const uint8_t b0 = win[0];
            if (b0 < 0x80u) {
                flush_pend();
                if (dst_or_null) dst_or_null[out] = b0;
                ++out;
                consume(1u);
                refill();
                continue;
            }
            uint32_t sz = 0u;
            const int32_t cp = r7_grapheme::DecodeUtf8GraphemeCpDev(win, 0u, wlen, sz);
            if (cp < 0) {
                flush_pend();
                if (dst_or_null) dst_or_null[out] = b0;
                ++out;
                consume(1u);
            } else {
                feed_cp(static_cast<uint32_t>(cp));
                consume(sz);
            }
            refill();
        }
    }
    flush_pend();
    return out;
}

template <bool SrcFsst>
__global__ void StripAccentsMeasureKernel(ExtStrInputDev src,
                                          const uint64_t *__restrict__ d_filter_bits,
                                          uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    (void)SrcFsst;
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
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                out_len = StripAccentsSpanDev(sp, nullptr);
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

template <bool SrcFsst>
__global__ void StripAccentsWriteKernel(ExtStrInputDev src,
                                        const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                        uint8_t *__restrict__ dst_chars) {
    (void)SrcFsst;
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
                (void)StripAccentsSpanDev(sp, dst_chars + dst_offsets[row]);
            }
        }
    }
}

__global__ void DictStripAccentsMeasureKernel(DictPushdownDev dp,
                                              uint32_t *__restrict__ d_entry_len,
                                              uint32_t *__restrict__ d_entry_off,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        ExtStrRowRawOrFsst sp{};
        uint32_t olen = 0u;
        if (ReadDictEntrySpanDev(dp, eid, sp)) olen = StripAccentsSpanDev(sp, nullptr);
        d_entry_len[eid] = olen;
        l_bytes += olen;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void DictStripAccentsWriteKernel(DictPushdownDev dp,
                                            const uint32_t *__restrict__ d_entry_len,
                                            const uint32_t *__restrict__ d_entry_off,
                                            uint8_t *__restrict__ d_entry_bytes) {
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        if (d_entry_len[eid] == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (ReadDictEntrySpanDev(dp, eid, sp)) {
            (void)StripAccentsSpanDev(sp, d_entry_bytes + d_entry_off[eid]);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. STRPTIME / TRY_STRPTIME (constant format string compiled to GPU parser)
// ---------------------------------------------------------------------------

namespace time_parse = tenzza::common::text::temporal;

struct StrptimeDictOp {
    time_parse::StrpProg prog;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, int64_t &out_v,
                                               uint8_t &err_m) const {
        // 1-symbol FSST leading-byte early reject for numeric-leading formats (e.g. %Y-%m-%d):
        // rejects non-date strings like URLs after reading 1 FSST symbol instead of full decode.
        if (sp.is_fsst != 0u && prog.num_toks > 0u) {
            const uint8_t k0 = prog.toks[0].kind;
            const bool num0 = (k0 >= time_parse::kSpYear4 && k0 <= time_parse::kSpNanos) || k0 == time_parse::kSpDoy ||
                              k0 == time_parse::kSpWday06 || k0 == time_parse::kSpWday17;
            if (num0) {
                ExtFsstCursor cur{};
                uint8_t b = 0u;
                bool got = false;
                while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                    if (!time_parse::IsAsciiSpace(b)) { got = true; break; }
                }
                if (!got || !((b >= '0' && b <= '9') || b == '-' || b == 'i' || b == 'I' ||
                              b == 'e' || b == 'E')) {
                    if (prog.try_mode == 0u) err_m |= static_cast<uint8_t>(kDynFlagRangeErr);
                    return false;
                }
            }
        }
        uint8_t sbuf[512];
        const uint8_t *ptr = nullptr;
        uint32_t slen = 0u;
        if (!DecodeRawOrFsstToBufDev(sp, sbuf, 512u, ptr, slen)) {
            err_m |= kDictEntryStateOvf;
            return false;
        }
        if (time_parse::ParseStrptimeRow(prog, ptr, slen, out_v)) return true;
        if (prog.try_mode == 0u) err_m |= static_cast<uint8_t>(kDynFlagRangeErr);
        return false;
    }
};

template <bool SrcFsst>
__global__ void StrptimeKernel(ExtStrInputDev src, time_parse::StrpProg prog,
                               const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
                               int64_t *__restrict__ dst_i64, uint64_t *__restrict__ dst_valid,
                               uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        int64_t ts_v = 0LL;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                uint8_t sbuf[SrcFsst ? kDynFsstStackBuf : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kDynFsstStackBuf : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else if (time_parse::ParseStrptimeRow(prog, ptr, slen, ts_v)) {
                    vf = 1u;
                } else if (prog.try_mode != 0u) {
                    l_null = 1u;
                } else {
                    l_err |= kDynFlagRangeErr;
                    l_null = 1u;
                }
            }
            dst_i64[row] = ts_v;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

inline int32_t EvalDecompPathAccentsStrptimeHost(const TenzzaColumnView *inputs,
                                                 uint32_t num_inputs, uint8_t mode,
                                                 const char *h_sep_or_null, uint32_t sep_len,
                                                 uint8_t sep_is_null, TenzzaColumnView *dst_out,
                                                 int32_t device_id) {
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    // 1. __internal_decompress_string
    if (mode == TENZZA_STR_DYN_DECOMPRESS_STRING) {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        const TenzzaColumnView &in0 = inputs[0];
        if (in0.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
        if (in0.dtype != TENZZA_DTYPE_U8 && in0.dtype != TENZZA_DTYPE_U16 &&
            in0.dtype != TENZZA_DTYPE_U32 && in0.dtype != TENZZA_DTYPE_U64 &&
            in0.dtype != TENZZA_DTYPE_I128) {
            return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        }
        uint64_t nrows = in0.row_count;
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
        const uint8_t biased = (sep_len != 0u) ? 1u : 0u;
        DecompressStringMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            in0.d_data, in0.d_valid_bits, in0.row_count, static_cast<uint8_t>(in0.dtype), biased,
            d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(), b_valid.As<uint64_t>(),
            d_meta->flags, &d_meta->total_bytes);
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                    b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        if (total_bytes > 0ULL) {
            if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            guard.dirty = true;
            DecompressStringWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                in0.d_data, in0.row_count, static_cast<uint8_t>(in0.dtype), biased,
                b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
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

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
    std::shared_ptr<GpuVarcharDictCol> vdict;
    ExtStrInputDev src{};
    const int32_t s_rc = ResolveStringInput(inputs[0], src, pinned, &vnative, &vdict);
    if (s_rc != TENZZA_STRING_OK) return s_rc;
    uint64_t nrows = src.row_count;
    if (has_fv && fr > nrows) nrows = fr;
    const bool has_fsst = (src.kind == kInVNativeFsst);

    // 2. STRPTIME / TRY_STRPTIME / TRY(STRPTIME)
    if (mode == TENZZA_STR_DYN_STRPTIME) {
        const uint64_t flags = dst_out->_reserved_m2;
        ResetOutView(dst_out, TENZZA_DTYPE_I64);
        time_parse::StrpProg prog{};
        if (!time_parse::CompileStrptimeFormat(h_sep_or_null, sep_len, flags, prog)) {
            return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        }
        if (src.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;
        uint32_t dict_err = 0u;
        const int32_t drc_dict = TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
            src, vnative, vdict, d_fb, nrows, StrptimeDictOp{prog}, dict_err, dst_out, device_id);
        if (drc_dict != kDictPushdownFallback) {
            if (drc_dict != TENZZA_STRING_OK) return drc_dict;
            if ((dict_err & kDynFlagRangeErr) != 0u) {
                dst_out->has_nulls = 3u;
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            if ((dict_err & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            return TENZZA_STRING_OK;
        }
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * sizeof(int64_t)) ||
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
        if (has_fsst) {
            StrptimeKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, prog, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            StrptimeKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, prog, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        }
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kDynFlagRangeErr) != 0u) {
            dst_out->has_nulls = 3u;
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    // 3. PARSE_PATH (dirname/dirpath/filename) & STRIP_ACCENTS
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    if (src.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;
    const bool is_path = (mode == TENZZA_STR_DYN_PARSE_PATH);
    if (!is_path && src.row_count == nrows) {
        DefaultStreamFence fence_d;
        auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (sc_d && sc_d.Ensure(kScratchAlign, kScratchAlign, device_id) &&
            fence_d.Wait(sc_d.stream())) {
            hipStream_t st_d = sc_d.stream();
            DictPushdownHost dph(device_id);
            ScopedDeviceBuf b_elen(device_id), b_eoff(device_id), b_etot(device_id),
                b_escan(device_id), b_ebytes(device_id);
            StreamSyncGuard guard_d(st_d);
            if (PrepareDictPushdownHost(src, vnative, vdict, nrows, true, device_id, st_d, dph,
                                        true)) {
                const uint32_t n_ent = dph.dev.total_entries;
                size_t escan_b = 0u;
                unsigned long long h_etot = 0ULL;
                guard_d.dirty = true;
                if (b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
                    b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
                    b_etot.Alloc(sizeof(unsigned long long)) &&
                    !HipFail(hipMemsetAsync(b_etot.ptr, 0, sizeof(unsigned long long), st_d)) &&
                    !HipFail(tenzza::runtime::prim::InclusiveSum(
                        nullptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1, n_ent,
                        st_d)) &&
                    b_escan.Alloc(escan_b)) {
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    DictStripAccentsMeasureKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                        dph.dev, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>(),
                        b_etot.As<unsigned long long>());
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(tenzza::runtime::prim::InclusiveSum(
                            b_escan.ptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1,
                            n_ent, st_d)) &&
                        !HipFail(hipMemcpyAsync(&h_etot, b_etot.ptr, sizeof(unsigned long long),
                                                hipMemcpyDeviceToHost, st_d)) &&
                        !HipFail(hipStreamSynchronize(st_d))) {
                        guard_d.dirty = false;
                        const uint64_t db = static_cast<uint64_t>(h_etot);
                        if (db <= MaxDictMaterializeBytes(device_id) && db <= kMaxExtOutBytes) {
                            bool ok_w = true;
                            if (db > 0ULL) {
                                if (!b_ebytes.Alloc(db)) {
                                    ok_w = false;
                                } else {
                                    guard_d.dirty = true;
                                    DictStripAccentsWriteKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                                        dph.dev, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>(),
                                        b_ebytes.As<uint8_t>());
                                    if (HipFail(hipGetLastError()) ||
                                        HipFail(hipStreamSynchronize(st_d))) {
                                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                                    }
                                    guard_d.dirty = false;
                                }
                            }
                            if (ok_w) {
                                return BroadcastDictVarcharCoreOutput(
                                    dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_elen.As<uint32_t>(), d_fb, nrows, dst_out, device_id, st_d);
                            }
                        }
                    }
                }
            }
        }
    }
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
                        (is_path ? AlignUp(scan_count * sizeof(uint32_t)) : 0u) +
                        AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    uint32_t *d_rel = is_path ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (!d_meta || (is_path && !d_rel) || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    if (is_path) {
        if (has_fsst) {
            ParsePathMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, sep_len, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            ParsePathMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, sep_len, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    } else {
        if (has_fsst) {
            StripAccentsMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            StripAccentsMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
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
        if (is_path) {
            DynamicSliceCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, d_rel, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
        } else if (has_fsst) {
            StripAccentsWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
        } else {
            StripAccentsWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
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

} // namespace r7_decomp_path
} // namespace tenzza::string::ext
