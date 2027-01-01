// SPDX-License-Identifier: Apache-2.0
// Zero-GPU CPU reference `.tzdb` (`TZDB0001`) outer & inner block decoders.
#include "tenzza_storage_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tenzza::storage::tzdb {
namespace {

// ============================================================================
// CPU Reference Decompression Helpers (Zero GPU Dependency)
// ============================================================================

inline uint16_t CpuReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) |
                                 (static_cast<uint32_t>(p[1]) << 8u));
}

int32_t CpuDecodeSnappy(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    uint32_t sp = 0u;
    uint32_t dp = 0u;
    uint32_t declared = 0u;
    uint32_t shift = 0u;
    bool ok_var = false;
    while (sp < src_len && shift <= 28u) {
        const uint8_t b = src[sp++];
        if (shift == 28u && (b & 0xF0u) != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        declared |= static_cast<uint32_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            ok_var = true;
            break;
        }
        shift += 7u;
    }
    if (!ok_var || declared < dst_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    if (declared > dst_len) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;

    while (sp < src_len) {
        const uint8_t tag = src[sp++];
        const uint32_t tt = tag & 3u;
        if (tt == 0u) {
            const uint32_t code = tag >> 2u;
            uint64_t lit = 0u;
            if (code < 60u) {
                lit = code + 1u;
            } else {
                const uint32_t extra = code - 59u;
                if (extra > src_len - sp) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                for (uint32_t i = 0u; i < extra; ++i) {
                    lit |= static_cast<uint64_t>(src[sp++]) << (i * 8u);
                }
                lit += 1u;
            }
            if (lit > static_cast<uint64_t>(src_len - sp)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (lit > static_cast<uint64_t>(dst_len - dp)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            std::memcpy(dst + dp, src + sp, static_cast<size_t>(lit));
            sp += static_cast<uint32_t>(lit);
            dp += static_cast<uint32_t>(lit);
        } else {
            uint32_t clen = 0u;
            uint32_t off = 0u;
            if (tt == 1u) {
                if (sp >= src_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                clen = ((tag >> 2u) & 7u) + 4u;
                off = (static_cast<uint32_t>(tag & 0xE0u) << 3u) | src[sp++];
            } else if (tt == 2u) {
                if (src_len - sp < 2u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                clen = (tag >> 2u) + 1u;
                off = CpuReadU16Le(src + sp);
                sp += 2u;
            } else {
                if (src_len - sp < 4u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                clen = (tag >> 2u) + 1u;
                off = tzdb_read_u32_le(src + sp);
                sp += 4u;
            }
            if (off == 0u || off > dp) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (clen > dst_len - dp) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            const uint32_t csrc = dp - off;
            for (uint32_t k = 0u; k < clen; ++k) dst[dp + k] = dst[csrc + k];
            dp += clen;
        }
    }
    return (sp == src_len && dp == dst_len) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
}

int32_t CpuDecodeLz4Raw(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    uint32_t sp = 0u;
    uint32_t dp = 0u;
    while (sp < src_len) {
        const uint8_t tok = src[sp++];
        uint64_t lit = tok >> 4u;
        if (lit == 15u) {
            for (;;) {
                if (sp >= src_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                lit += ex;
                if (lit > static_cast<uint64_t>(src_len - sp)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                if (ex != 255u) break;
            }
        }
        if (lit > static_cast<uint64_t>(src_len - sp)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        if (lit > static_cast<uint64_t>(dst_len - dp)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        if (lit > 0u) {
            std::memcpy(dst + dp, src + sp, static_cast<size_t>(lit));
            sp += static_cast<uint32_t>(lit);
            dp += static_cast<uint32_t>(lit);
        }
        if (sp == src_len) break;
        if (src_len - sp < 2u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t off = CpuReadU16Le(src + sp);
        sp += 2u;
        if (off == 0u || off > dp) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        uint64_t mlen = static_cast<uint64_t>(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            for (;;) {
                if (sp >= src_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                mlen += ex;
                if (mlen > static_cast<uint64_t>(dst_len - dp)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                if (ex != 255u) break;
            }
        }
        if (mlen > static_cast<uint64_t>(dst_len - dp)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        const uint32_t msrc = dp - off;
        for (uint32_t k = 0u; k < static_cast<uint32_t>(mlen); ++k) dst[dp + k] = dst[msrc + k];
        dp += static_cast<uint32_t>(mlen);
    }
    return (sp == src_len && dp == dst_len) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
}

int32_t CpuDecodeRans32(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    if (dst_len == 0u) {
        return (src_len == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    if (src_len < TZDB_RANS32_HEADER_BYTES) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    const uint32_t raw_size = tzdb_read_u32_le(src);
    if (raw_size > dst_len) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    if (raw_size < dst_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

    uint16_t freq[256];
    uint16_t cdf[257];
    uint8_t sym_lut[TZDB_RANS32_M];
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        freq[s] = CpuReadU16Le(src + 4u + (s << 1u));
        cdf[s] = static_cast<uint16_t>(acc);
        for (uint32_t k = 0u; k < freq[s] && (acc + k) < TZDB_RANS32_M; ++k) {
            sym_lut[acc + k] = static_cast<uint8_t>(s);
        }
        acc += freq[s];
    }
    cdf[256] = static_cast<uint16_t>(acc);
    if (acc != TZDB_RANS32_M) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

    uint32_t states[TZDB_RANS32_LANES];
    uint32_t lane_off[TZDB_RANS32_LANES + 1u];
    uint64_t total_words = 0ULL;
    for (uint32_t k = 0u; k < TZDB_RANS32_LANES; ++k) {
        states[k] = tzdb_read_u32_le(src + 516u + (k << 2u));
        if (states[k] < TZDB_RANS32_L) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t cnt = tzdb_read_u32_le(src + 644u + (k << 2u));
        if (total_words > 0xFFFFFFFFULL - cnt) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        lane_off[k] = static_cast<uint32_t>(total_words);
        total_words += cnt;
    }
    lane_off[TZDB_RANS32_LANES] = static_cast<uint32_t>(total_words);
    if (static_cast<uint64_t>(TZDB_RANS32_HEADER_BYTES) + (total_words << 1u) !=
        static_cast<uint64_t>(src_len)) {
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }

    const uint8_t *words_base = src + TZDB_RANS32_HEADER_BYTES;
    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        uint32_t st = states[lane];
        uint32_t wpos = lane_off[lane];
        const uint32_t wend = lane_off[lane + 1u];
        for (uint32_t pos = lane; pos < dst_len; pos += TZDB_RANS32_LANES) {
            const uint32_t slot = st & (TZDB_RANS32_M - 1u);
            const uint8_t sym = sym_lut[slot];
            dst[pos] = sym;
            st = static_cast<uint32_t>(freq[sym]) * (st >> TZDB_RANS32_LOG_M) +
                 (slot - static_cast<uint32_t>(cdf[sym]));
            if (st < TZDB_RANS32_L) {
                if (wpos >= wend) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t w = CpuReadU16Le(words_base + (wpos << 1u));
                ++wpos;
                st = (st << 16u) | w;
            }
        }
        if (st != TZDB_RANS32_L || wpos != wend) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    return TENZZA_CODEC_OK;
}

inline void CpuWriteValidMask(uint64_t *dst_valid_bits, uint32_t row_count, uint8_t validity_mode,
                              const uint8_t *src_valid_bytes) {
    if (!dst_valid_bits || row_count == 0u) return;
    const uint32_t words = (row_count + 63u) / 64u;
    if (validity_mode == TZDB_VAL_ALL_VALID) {
        for (uint32_t w = 0u; w < words; ++w) dst_valid_bits[w] = 0xFFFFFFFFFFFFFFFFULL;
        const uint32_t tail = row_count & 63u;
        if (tail != 0u) dst_valid_bits[words - 1u] = (1ULL << tail) - 1ULL;
    } else if (validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
    } else if (src_valid_bytes != nullptr) {
        std::memcpy(dst_valid_bits, src_valid_bytes, static_cast<size_t>(words) * 8u);
    }
}


} // namespace
} // namespace tenzza::storage::tzdb

// ============================================================================
// Exported C API Implementation: Zero-GPU CPU Reference Decoders
// ============================================================================

extern "C" int32_t tenzza_cpu_block_decompress(int32_t codec, const uint8_t *src,
                                                uint32_t src_bytes, uint8_t *dst,
                                                uint32_t expected_dst_bytes,
                                                uint32_t *out_actual_bytes) {
    using namespace tenzza::storage::tzdb;
    if (out_actual_bytes) *out_actual_bytes = 0u;
    if ((src_bytes > 0u && !src) || (expected_dst_bytes > 0u && !dst)) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }

    int32_t rc = TENZZA_CODEC_OK;
    if (codec == TENZZA_CODEC_NONE) {
        if (src_bytes != expected_dst_bytes) {
            return (src_bytes > expected_dst_bytes) ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW
                                                    : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (src_bytes > 0u) std::memcpy(dst, src, src_bytes);
    } else if (codec == TENZZA_CODEC_SNAPPY) {
        rc = CpuDecodeSnappy(src, src_bytes, dst, expected_dst_bytes);
    } else if (codec == TENZZA_CODEC_LZ4_RAW) {
        rc = CpuDecodeLz4Raw(src, src_bytes, dst, expected_dst_bytes);
    } else if (codec == TENZZA_CODEC_RANS_32) {
        rc = CpuDecodeRans32(src, src_bytes, dst, expected_dst_bytes);
    } else if (codec == TENZZA_CODEC_LZ4_RANS) {
        if (expected_dst_bytes == 0u) {
            rc = (src_bytes == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else if (src_bytes < TZDB_RANS32_HEADER_BYTES) {
            rc = TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else {
            const uint32_t rans_raw = tzdb_read_u32_le(src);
            const uint64_t max_lz4 =
                static_cast<uint64_t>(expected_dst_bytes) + (expected_dst_bytes / 255u) + 32u;
            if (rans_raw < 4u) {
                rc = TENZZA_CODEC_ERR_CORRUPT_INPUT;
            } else if (rans_raw > max_lz4) {
                rc = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            } else {
                std::vector<uint8_t> tmp(rans_raw);
                rc = CpuDecodeRans32(src, src_bytes, tmp.data(), rans_raw);
                if (rc == TENZZA_CODEC_OK) {
                    const uint32_t lz4_len = tzdb_read_u32_le(tmp.data());
                    if (lz4_len != rans_raw - 4u) {
                        rc = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    } else {
                        rc = CpuDecodeLz4Raw(tmp.data() + 4u, lz4_len, dst, expected_dst_bytes);
                    }
                }
            }
        }
    } else {
        return TENZZA_CODEC_ERR_UNSUPPORTED;
    }

    if (rc == TENZZA_CODEC_OK && out_actual_bytes) *out_actual_bytes = expected_dst_bytes;
    return rc;
}

extern "C" int32_t tenzza_cpu_tzdb_decompress_outer(uint8_t outer_codec, const uint8_t *src,
                                                     uint32_t src_bytes, uint8_t *dst,
                                                     uint32_t expected_uncompressed_bytes) {
    using namespace tenzza::storage::tzdb;
    if (expected_uncompressed_bytes == 0u) {
        return (src_bytes == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    if (!src || !dst) return TENZZA_CODEC_ERR_INVALID_ARG;

    if (outer_codec == TENZZA_CODEC_NONE) {
        if (src_bytes != expected_uncompressed_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(dst, src, src_bytes);
        return TENZZA_CODEC_OK;
    }

    if (src_bytes < sizeof(TzdbOuterFrameHeader)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    TzdbOuterFrameHeader fhdr{};
    std::memcpy(&fhdr, src, sizeof(fhdr));
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        fhdr.uncompressed_bytes != expected_uncompressed_bytes) {
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }

    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > src_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

    const uint8_t *pay_base = src + hdr_total;
    const uint64_t pay_avail = static_cast<uint64_t>(src_bytes) - hdr_total;
    uint32_t dst_pos = 0u;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        TzdbOuterBlockDesc bd{};
        std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const int32_t rc = tenzza_cpu_block_decompress(
            static_cast<int32_t>(bd.codec), pay_base + bd.payload_offset, bd.compressed_bytes,
            dst + dst_pos, bd.uncompressed_bytes, nullptr);
        if (rc != TENZZA_CODEC_OK) return rc;
        dst_pos += bd.uncompressed_bytes;
    }
    return (dst_pos == expected_uncompressed_bytes) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
}

extern "C" int32_t tenzza_cpu_tzdb_decode_fixed_chunk(const TzdbFixedDecodeChunkDesc *desc,
                                                       const uint8_t *src_chunk, void *dst_values,
                                                       uint64_t *dst_valid_bits) {
    using namespace tenzza::storage::tzdb;
    if (!desc) return TENZZA_CODEC_ERR_INVALID_ARG;
    const uint32_t eb = desc->elem_bytes;
    if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (desc->row_count == 0u) return TENZZA_CODEC_OK;
    if (!dst_values) return TENZZA_CODEC_ERR_INVALID_ARG;

    auto *out = reinterpret_cast<uint8_t *>(dst_values);
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(out, 0, static_cast<size_t>(desc->row_count) * eb);
        CpuWriteValidMask(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TENZZA_CODEC_OK;
    }
    if (!src_chunk && desc->compressed_bytes > 0u) return TENZZA_CODEC_ERR_INVALID_ARG;

    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TENZZA_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        const int32_t outer_rc = tenzza_cpu_tzdb_decompress_outer(
            desc->outer_codec, src_chunk, desc->compressed_bytes, inner.data(),
            desc->uncompressed_bytes);
        if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
        in = inner.data();
    }

    const uint32_t in_len = desc->uncompressed_bytes;
    const uint32_t vbytes =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
    if (vbytes > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    const uint8_t *vptr = (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
    CpuWriteValidMask(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
    if (desc->inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (eb == 16u) ? 16u : 8u;
        if (in_len < need + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            std::memcpy(out + static_cast<size_t>(r) * eb, in, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RAW_FIXED) {
        TzdbInnerRawFixedHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t need = sizeof(hdr) + static_cast<uint64_t>(desc->row_count) * eb;
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || need + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        std::memcpy(out, in + sizeof(hdr), static_cast<size_t>(desc->row_count) * eb);
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RLE) {
        TzdbInnerRleHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t vals_padded =
            tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_runs) * static_cast<uint64_t>(eb), 4u);
        const uint64_t need = sizeof(hdr) + vals_padded + static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.num_runs == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            need + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vals = in + sizeof(hdr);
        const uint8_t *lens = vals + vals_padded;
        uint32_t row = 0u;
        for (uint32_t run = 0u; run < hdr.num_runs; ++run) {
            const uint32_t rlen = tzdb_read_u32_le(lens + static_cast<size_t>(run) * 4u);
            if (rlen == 0u || rlen > desc->row_count - row) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            const uint8_t *vp = vals + static_cast<size_t>(run) * eb;
            for (uint32_t k = 0u; k < rlen; ++k) {
                std::memcpy(out + static_cast<size_t>(row + k) * eb, vp, eb);
            }
            row += rlen;
        }
        return (row == desc->row_count) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    if (desc->inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(desc->row_count, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t base_u64 = 0ULL;
        std::memcpy(&base_u64, &hdr.base_val, 8u);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint64_t val = base_u64 + tzdb_unpack_u64(packed, r, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DELTA_FOR_BP) {
        TzdbInnerDeltaForBpHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t nd = (desc->row_count > 1u) ? (desc->row_count - 1u) : 0u;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t acc = 0ULL, min_d = 0ULL;
        std::memcpy(&acc, &hdr.first_val, 8u);
        std::memcpy(&min_d, &hdr.min_delta, 8u);
        std::memcpy(out, &acc, eb);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 1u; r < desc->row_count; ++r) {
            acc += min_d + tzdb_unpack_u64(packed, r - 1u, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(desc->row_count, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, hdr.bit_width);
            if (code >= hdr.num_dict) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb, dvals + static_cast<size_t>(code) * eb, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t planes_bytes =
            static_cast<uint64_t>(hdr.active_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + planes_bytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *planes = in + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            if (eb > 8u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            uint64_t acc = hdr.base_val;
            std::memcpy(out, &acc, eb);
            for (uint32_t r = 1u; r < desc->row_count; ++r) {
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * desc->row_count + r])
                          << (b * 8u);
                }
                const uint64_t sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                acc += sdelta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
            }
        } else if (eb == 16u) {
            std::memset(out, 0, static_cast<size_t>(desc->row_count) * 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                const uint8_t *pb = planes + static_cast<size_t>(b) * desc->row_count;
                for (uint32_t r = 0u; r < desc->row_count; ++r) {
                    out[static_cast<size_t>(r) * 16u + b] = pb[r];
                }
            }
        } else {
            for (uint32_t r = 0u; r < desc->row_count; ++r) {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    delta |= static_cast<uint64_t>(
                                 planes[static_cast<size_t>(b) * desc->row_count + r])
                             << (b * 8u);
                }
                const uint64_t val = hdr.base_val + delta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
            }
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes =
            static_cast<uint64_t>(hdr.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_dict == 0u || hdr.num_dict > 65536u || hdr.num_rows != desc->row_count ||
            hdr.elem_bytes != eb || (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dict_padded + cbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *cplanes = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            uint32_t code = static_cast<uint32_t>(cplanes[r]);
            if (hdr.code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cplanes[static_cast<size_t>(desc->row_count) + r])
                        << 8u;
            }
            if (code >= hdr.num_dict) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb, dvals + static_cast<size_t>(code) * eb,
                        eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_ALP) {
        if (eb != 4u && eb != 8u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerAlpHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            hdr.exp_e > TZDB_ALP_MAX_EXP || hdr.fac_f > TZDB_ALP_MAX_EXP ||
            hdr.num_exceptions > hdr.num_rows || hdr.sub_mode > TZDB_ALP_SUBMODE_DELTA_FOR_BP) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint32_t count =
            (hdr.sub_mode == TZDB_ALP_SUBMODE_FOR_BP)
                ? hdr.num_rows
                : ((hdr.num_rows > 1u) ? (hdr.num_rows - 1u) : 0u);
        if (hdr.packed_bytes != tzdb_bitpack_bytes_u64(count, hdr.bit_width)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint64_t off_packed = sizeof(hdr);
        const uint64_t off_exc_pos = off_packed + tzdb_align_up_u64(hdr.packed_bytes, 8u);
        const uint64_t off_exc_vals =
            off_exc_pos + tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_exceptions) * 4ULL, 8u);
        const uint64_t data_end =
            off_exc_vals + static_cast<uint64_t>(hdr.num_exceptions) * static_cast<uint64_t>(eb);
        const uint64_t need_total =
            (vbytes > 0u) ? (tzdb_align_up_u64(data_end, 8u) + vbytes) : data_end;
        if (need_total > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

        const uint8_t *packed = in + off_packed;
        uint64_t base_u = 0ULL;
        std::memcpy(&base_u, &hdr.base_val, 8u);
        auto store_alp = [&](uint32_t r, int64_t enc) {
            if (eb == 4u) {
                const float fv = tzdb_alp_decode_f32(enc, hdr.exp_e, hdr.fac_f);
                std::memcpy(out + static_cast<size_t>(r) * 4u, &fv, 4u);
            } else {
                const double dv = tzdb_alp_decode_f64(enc, hdr.exp_e, hdr.fac_f);
                std::memcpy(out + static_cast<size_t>(r) * 8u, &dv, 8u);
            }
        };
        if (hdr.sub_mode == TZDB_ALP_SUBMODE_FOR_BP) {
            for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
                const uint64_t enc_u = base_u + tzdb_unpack_u64(packed, r, hdr.bit_width);
                store_alp(r, static_cast<int64_t>(enc_u));
            }
        } else {
            uint64_t min_d_u = 0ULL;
            std::memcpy(&min_d_u, &hdr.min_delta, 8u);
            uint64_t acc = base_u;
            store_alp(0u, static_cast<int64_t>(acc));
            for (uint32_t r = 1u; r < hdr.num_rows; ++r) {
                acc += min_d_u + tzdb_unpack_u64(packed, r - 1u, hdr.bit_width);
                store_alp(r, static_cast<int64_t>(acc));
            }
        }
        const uint8_t *exc_pos = in + off_exc_pos;
        const uint8_t *exc_vals = in + off_exc_vals;
        for (uint32_t e = 0u; e < hdr.num_exceptions; ++e) {
            const uint32_t pos = tzdb_read_u32_le(exc_pos + static_cast<size_t>(e) * 4u);
            if (pos >= hdr.num_rows) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(pos) * eb,
                        exc_vals + static_cast<size_t>(e) * eb, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_FIXED_128_DELTA) {
        if (eb != 16u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerFixed128DeltaHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != desc->row_count || hdr.sub_mode > TZDB_F128_SUBMODE_DICT_BS) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint64_t data_end =
            static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(hdr.payload_bytes);
        const uint64_t need_total =
            (vbytes > 0u) ? (tzdb_align_up_u64(data_end, 8u) + vbytes) : data_end;
        if (need_total > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

        const uint8_t *pay = in + sizeof(hdr);
        const uint64_t scale = (hdr.scale_factor > 1ULL) ? hdr.scale_factor : 1ULL;
        auto write_128 = [&](uint32_t r, uint64_t delta) {
            const uint64_t ds = (scale > 1ULL) ? (delta * scale) : delta;
            const uint64_t lo = hdr.base_lo + ds;
            const uint64_t hi = hdr.base_hi + ((lo < hdr.base_lo) ? 1ULL : 0ULL);
            uint8_t *dst = out + static_cast<size_t>(r) * 16u;
            std::memcpy(dst, &lo, 8u);
            std::memcpy(dst + 8u, &hi, 8u);
        };

        if (hdr.sub_mode == TZDB_F128_SUBMODE_FOR_BP) {
            if (hdr.param0 > 64u ||
                tzdb_bitpack_bytes_u64(hdr.num_rows, hdr.param0) > hdr.payload_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
                write_128(r, tzdb_unpack_u64(pay, r, hdr.param0));
            }
            return TENZZA_CODEC_OK;
        }
        if (hdr.sub_mode == TZDB_F128_SUBMODE_DELTA_FOR_BP) {
            const uint32_t nd = (hdr.num_rows > 1u) ? (hdr.num_rows - 1u) : 0u;
            if (hdr.param0 > 64u ||
                16ULL + static_cast<uint64_t>(tzdb_bitpack_bytes_u64(nd, hdr.param0)) >
                    hdr.payload_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            uint64_t acc = tzdb_read_u64_le(pay);
            const uint64_t min_step = tzdb_read_u64_le(pay + 8u);
            const uint8_t *packed = pay + 16u;
            write_128(0u, acc);
            for (uint32_t r = 1u; r < hdr.num_rows; ++r) {
                acc += min_step + tzdb_unpack_u64(packed, r - 1u, hdr.param0);
                write_128(r, acc);
            }
            return TENZZA_CODEC_OK;
        }
        if (hdr.sub_mode == TZDB_F128_SUBMODE_BYTE_SPLIT) {
            const uint32_t ab = hdr.param0;
            if (ab == 0u || ab > 8u ||
                static_cast<uint64_t>(ab) * static_cast<uint64_t>(hdr.num_rows) >
                    hdr.payload_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < ab; ++b) {
                    delta |= static_cast<uint64_t>(pay[static_cast<size_t>(b) * hdr.num_rows + r])
                             << (b * 8u);
                }
                write_128(r, delta);
            }
            return TENZZA_CODEC_OK;
        }
        if (hdr.sub_mode == TZDB_F128_SUBMODE_DICT_BS) {
            const uint32_t nd = hdr.param0;
            const uint32_t cb = hdr.param1;
            const uint64_t dict_bytes = static_cast<uint64_t>(nd) * 8ULL;
            const uint64_t code_bytes =
                static_cast<uint64_t>(cb) * static_cast<uint64_t>(hdr.num_rows);
            if (nd == 0u || nd > 65536u || (cb != 1u && cb != 2u) ||
                dict_bytes + code_bytes > hdr.payload_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            const uint8_t *cplanes = pay + dict_bytes;
            for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
                uint32_t code = static_cast<uint32_t>(cplanes[r]);
                if (cb >= 2u) {
                    code |= static_cast<uint32_t>(cplanes[static_cast<size_t>(hdr.num_rows) + r])
                            << 8u;
                }
                if (code >= nd) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                write_128(r, tzdb_read_u64_le(pay + static_cast<size_t>(code) * 8u));
            }
            return TENZZA_CODEC_OK;
        }
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    return TENZZA_CODEC_ERR_UNSUPPORTED;
}

extern "C" int32_t tenzza_cpu_tzdb_decode_varchar_chunk(const TzdbVarcharDecodeChunkDesc *desc,
                                                         const uint8_t *src_chunk,
                                                         uint32_t *dst_offsets,
                                                         uint8_t *dst_bytes, size_t dst_bytes_cap,
                                                         uint64_t *dst_valid_bits,
                                                         size_t *out_total_bytes) {
    using namespace tenzza::storage::tzdb;
    if (!desc || !dst_offsets || !out_total_bytes) return TENZZA_CODEC_ERR_INVALID_ARG;
    *out_total_bytes = 0u;

    if (desc->row_count == 0u) {
        dst_offsets[0] = 0u;
        return TENZZA_CODEC_OK;
    }

    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_offsets, 0, (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        CpuWriteValidMask(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TENZZA_CODEC_OK;
    }

    if (!src_chunk && desc->compressed_bytes > 0u) return TENZZA_CODEC_ERR_INVALID_ARG;
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TENZZA_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        const int32_t outer_rc = tenzza_cpu_tzdb_decompress_outer(
            desc->outer_codec, src_chunk, desc->compressed_bytes, inner.data(),
            desc->uncompressed_bytes);
        if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;

    if (desc->inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharConstHeader hdr{};
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != desc->row_count || sizeof(hdr) + hdr.str_len + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vptr = (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        const auto *vwords = reinterpret_cast<const uint64_t *>(vptr);
        size_t need_bytes = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid) need_bytes += hdr.str_len;
        }
        *out_total_bytes = need_bytes;
        if (need_bytes > 0u && (!dst_bytes || dst_bytes_cap < need_bytes)) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        CpuWriteValidMask(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid && hdr.str_len > 0u) {
                std::memcpy(dst_bytes + pos, in + sizeof(hdr), hdr.str_len);
                pos += hdr.str_len;
            }
            dst_offsets[r + 1u] = pos;
        }
        return TENZZA_CODEC_OK;
    }

    if (desc->inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharRawHeader hdr{};
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t off_bytes =
            sizeof(hdr) + (static_cast<uint64_t>(desc->row_count) + 1ULL) * 4ULL;
        if (hdr.num_rows != desc->row_count || off_bytes + hdr.total_bytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        *out_total_bytes = hdr.total_bytes;
        if (hdr.total_bytes > 0u && (!dst_bytes || dst_bytes_cap < hdr.total_bytes)) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        std::memcpy(dst_offsets, in + sizeof(hdr),
                    (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        if (hdr.total_bytes > 0u) {
            std::memcpy(dst_bytes, in + off_bytes, hdr.total_bytes);
        }
        const uint8_t *vptr = (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        CpuWriteValidMask(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        return TENZZA_CODEC_OK;
    }

    if (desc->inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharFcDictHeader fh{};
        std::memcpy(&fh, in, sizeof(fh));
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const size_t off_ro = sizeof(fh);
        const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
        const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
        const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(desc->row_count, fh.bit_width)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }

        // Reconstruct dictionary entries on CPU.
        std::vector<uint8_t> dict_buf(fh.total_dict_bytes);
        std::vector<uint32_t> dict_off(fh.dict_entries + 1u, 0u);
        const uint8_t *fc = in + off_fc;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t e_begin = g * fh.restart_interval;
            const uint32_t e_end =
                std::min<uint32_t>(e_begin + fh.restart_interval, fh.dict_entries);
            uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
            uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
            if (fpos > fh.fc_stream_bytes || opos > fh.total_dict_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            uint32_t prev_off = 0u;
            uint32_t prev_len = 0u;
            for (uint32_t e = e_begin; e < e_end; ++e) {
                if (fpos + 2u > fh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t lcp = fc[fpos++];
                uint32_t slen = fc[fpos++];
                if (slen == 255u) {
                    if (fpos + 4u > fh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    slen = tzdb_read_u32_le(fc + fpos);
                    fpos += 4u;
                }
                if (lcp > prev_len || slen > fh.fc_stream_bytes - fpos) {
                    return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                }
                const uint32_t flen = lcp + slen;
                if (flen > fh.total_dict_bytes - opos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                dict_off[e] = opos;
                if (lcp > 0u) std::memcpy(dict_buf.data() + opos, dict_buf.data() + prev_off, lcp);
                if (slen > 0u) std::memcpy(dict_buf.data() + opos + lcp, fc + fpos, slen);
                prev_off = opos;
                prev_len = flen;
                fpos += slen;
                opos += flen;
                dict_off[e + 1u] = opos;
            }
        }

        const uint8_t *packed = in + off_codes;
        size_t need_bytes = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code >= fh.dict_entries) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need_bytes += (dict_off[code + 1u] - dict_off[code]);
        }
        *out_total_bytes = need_bytes;
        if (need_bytes > 0u && (!dst_bytes || dst_bytes_cap < need_bytes)) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }

        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t d0 = dict_off[code];
                const uint32_t dlen = dict_off[code + 1u] - d0;
                if (dlen > 0u) {
                    std::memcpy(dst_bytes + pos, dict_buf.data() + d0, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TENZZA_CODEC_OK;
    }

    if (desc->inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        TzdbInnerVarcharDictSubstreamHeader sh{};
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (sh.num_rows != desc->row_count || sh.dict_entries == 0u ||
            (sh.code_bytes < 1u || sh.code_bytes > 3u)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }

        const size_t off_ends = sizeof(sh);
        std::vector<uint32_t> dict_ends(sh.dict_entries, 0u);
        std::vector<uint8_t> fc_dict_buf;
        const uint8_t *db = nullptr;
        const uint8_t *cp = nullptr;
        bool is_backwards = (sh.bytes_backwards != 0u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint32_t exp_ends_bytes = ng * 8u;
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            fc_dict_buf.resize(sh.total_dict_bytes);
            const uint8_t *fc = in + off_fc;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    if (lcp > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos, fc_dict_buf.data() + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos + lcp, fc + fpos, slen);
                    }
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                    dict_ends[e] = opos;
                }
            }
            db = fc_dict_buf.empty() ? nullptr : fc_dict_buf.data();
            cp = in + off_codes;
            is_backwards = false;
        } else {
            const uint32_t exp_ends_bytes =
                (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
            const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
            if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            if (sh.ends_mode == 0u) {
                std::memcpy(dict_ends.data(), in + off_ends,
                            static_cast<size_t>(sh.dict_entries) * sizeof(uint32_t));
            } else {
                uint32_t acc = 0u;
                for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                    const uint32_t ln = static_cast<uint32_t>(
                        CpuReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                    if (ln > sh.total_dict_bytes - acc) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    acc += ln;
                    dict_ends[e] = acc;
                }
            }
            db = in + off_bytes;
            cp = in + off_codes;
        }
        if (dict_ends[0] != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            if (dict_ends[e] < dict_ends[e - 1u] || dict_ends[e] > sh.total_dict_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
        }

        auto read_code = [&](uint32_t r) -> uint32_t {
            uint32_t c = static_cast<uint32_t>(cp[r]);
            if (sh.code_bytes >= 2u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) + r]) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) * 2u + r])
                     << 16u;
            }
            return c;
        };

        size_t need_bytes = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code >= sh.dict_entries) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need_bytes += (dict_ends[code] - dict_ends[code - 1u]);
        }
        *out_total_bytes = need_bytes;
        if (need_bytes > 0u && (!dst_bytes || dst_bytes_cap < need_bytes)) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t e0 = dict_ends[code - 1u];
                const uint32_t e1 = dict_ends[code];
                const uint32_t dlen = e1 - e0;
                if (dlen > 0u) {
                    const uint8_t *sp =
                        is_backwards ? (db + (sh.total_dict_bytes - e1)) : (db + e0);
                    std::memcpy(dst_bytes + pos, sp, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_VARCHAR_FSST) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        TzdbInnerVarcharFsstHeader hdr{};
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != desc->row_count || hdr.num_symbols > 255u ||
            (hdr.raw_len_bytes != 1u && hdr.raw_len_bytes != 2u && hdr.raw_len_bytes != 4u) ||
            (hdr.num_symbols == 0u ? (hdr.comp_len_bytes != 0u)
                                   : (hdr.comp_len_bytes != 1u && hdr.comp_len_bytes != 2u &&
                                      hdr.comp_len_bytes != 4u))) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint64_t off_prefix = sizeof(hdr);
        const uint64_t off_sym = off_prefix + tzdb_align_up_u64(hdr.prefix_len, 8u);
        const uint64_t off_rlens =
            off_sym + ((hdr.num_symbols > 0u) ? static_cast<uint64_t>(TZDB_FSST_TABLE_BYTES) : 0ULL);
        const uint64_t off_clens =
            off_rlens +
            tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_rows) * hdr.raw_len_bytes, 8u);
        const uint64_t off_pay =
            off_clens +
            ((hdr.num_symbols > 0u)
                 ? tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_rows) * hdr.comp_len_bytes, 8u)
                 : 0ULL);
        const uint64_t data_end = off_pay + static_cast<uint64_t>(hdr.total_comp_bytes);
        const uint64_t need_total =
            (vbytes > 0u) ? (tzdb_align_up_u64(data_end, 8u) + vbytes) : data_end;
        if (need_total > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

        *out_total_bytes = hdr.total_raw_bytes;
        if (hdr.total_raw_bytes > 0u && (!dst_bytes || dst_bytes_cap < hdr.total_raw_bytes)) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        const uint8_t *vptr =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        CpuWriteValidMask(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);

        const uint8_t *prefix_ptr = in + off_prefix;
        const uint8_t *sym_lens = (hdr.num_symbols > 0u) ? (in + off_sym) : nullptr;
        const uint8_t *sym_bytes = (hdr.num_symbols > 0u) ? (in + off_sym + 256u) : nullptr;
        const uint8_t *rlens_ptr = in + off_rlens;
        const uint8_t *clens_ptr = (hdr.num_symbols > 0u) ? (in + off_clens) : nullptr;
        const uint8_t *pay = in + off_pay;
        const uint64_t *vwords = reinterpret_cast<const uint64_t *>(vptr);

        auto read_len = [](const uint8_t *p, uint32_t idx, uint8_t w) -> uint32_t {
            if (w == 1u) return static_cast<uint32_t>(p[idx]);
            if (w == 2u) return static_cast<uint32_t>(CpuReadU16Le(p + static_cast<size_t>(idx) * 2u));
            return tzdb_read_u32_le(p + static_cast<size_t>(idx) * 4u);
        };

        uint32_t out_pos = 0u;
        uint32_t cpos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
            const uint32_t rlen = read_len(rlens_ptr, r, hdr.raw_len_bytes);
            const bool valid =
                (desc->validity_mode != TZDB_VAL_BITMASK) ||
                (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (!valid) {
                if (rlen != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                if (hdr.num_symbols > 0u) {
                    const uint32_t clen = read_len(clens_ptr, r, hdr.comp_len_bytes);
                    if (clen > hdr.total_comp_bytes - cpos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    cpos += clen;
                }
                dst_offsets[r + 1u] = out_pos;
                continue;
            }
            if (rlen < hdr.prefix_len || rlen > hdr.total_raw_bytes - out_pos) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            if (hdr.prefix_len > 0u) {
                std::memcpy(dst_bytes + out_pos, prefix_ptr, hdr.prefix_len);
            }
            uint32_t cur = out_pos + hdr.prefix_len;
            const uint32_t row_end = out_pos + rlen;
            if (hdr.num_symbols == 0u) {
                const uint32_t slen = rlen - hdr.prefix_len;
                if (slen > hdr.total_comp_bytes - cpos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                if (slen > 0u) {
                    std::memcpy(dst_bytes + cur, pay + cpos, slen);
                }
                cpos += slen;
                cur += slen;
            } else {
                const uint32_t clen = read_len(clens_ptr, r, hdr.comp_len_bytes);
                if (clen > hdr.total_comp_bytes - cpos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t cend = cpos + clen;
                uint32_t p = cpos;
                while (p < cend) {
                    const uint8_t code = pay[p++];
                    if (code == TZDB_FSST_ESCAPE_CODE) {
                        if (p >= cend || cur >= row_end) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        dst_bytes[cur++] = pay[p++];
                    } else {
                        if (code >= hdr.num_symbols) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        const uint32_t sl = static_cast<uint32_t>(sym_lens[code]);
                        if (sl == 0u || sl > 8u || sl > row_end - cur) {
                            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        }
                        std::memcpy(dst_bytes + cur, sym_bytes + static_cast<size_t>(code) * 8u, sl);
                        cur += sl;
                    }
                }
                cpos = cend;
            }
            if (cur != row_end) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            out_pos = row_end;
            dst_offsets[r + 1u] = out_pos;
        }
        if (out_pos != hdr.total_raw_bytes || cpos != hdr.total_comp_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        return TENZZA_CODEC_OK;
    }

    return TENZZA_CODEC_ERR_UNSUPPORTED;
}
