// SPDX-License-Identifier: Apache-2.0
// Sharded micro-block point cache, PointOuterBlockReader, and O(1) inner/block-wise extractors.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {
namespace tzdb_detail {

// O(1) point-row extraction from an outer-decompressed inner fixed chunk.
// Returns true if handled directly without full-RG materialization; false to use general decoder.
bool TryPointExtractFixedInner(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                               const uint8_t *in, size_t in_len, uint32_t ir,
                               uint8_t *out_val, bool &out_valid) {
    const uint32_t eb = sc.type_width;
    const uint32_t n = cd.row_count;
    if (ir >= n) return false;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    const uint32_t vbytes = (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
    if (vbytes > in_len) return false;
    if (vbytes > 0u) {
        const uint64_t *vbits = reinterpret_cast<const uint64_t *>(in + (in_len - vbytes));
        if (!BitValid(vbits, ir)) {
            out_valid = false;
            return true;
        }
    }
    out_valid = true;

    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t dbytes = (eb == 16u) ? 16u : 8u;
        if (in_len < dbytes) return false;
        std::memcpy(out_val, in, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED) {
        const size_t hsz = sizeof(TzdbInnerRawFixedHeader);
        if (hsz + static_cast<size_t>(n) * eb + vbytes > in_len) return false;
        std::memcpy(out_val, in + hsz + static_cast<size_t>(ir) * eb, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        const uint8_t *planes = in + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            if (eb > 8u) return false;
            uint64_t ssum = 0ULL;
            if (ir > 0u) {
                if (hdr.active_bytes == 1u) {
                    const uint8_t *p0 = planes;
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        const uint64_t zz = static_cast<uint64_t>(p0[r]);
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                } else if (hdr.active_bytes == 2u) {
                    const uint8_t *p0 = planes;
                    const uint8_t *p1 = planes + n;
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                            (static_cast<uint64_t>(p1[r]) << 8u);
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                } else if (hdr.active_bytes == 4u) {
                    const uint8_t *p0 = planes;
                    const uint8_t *p1 = planes + n;
                    const uint8_t *p2 = planes + static_cast<size_t>(n) * 2u;
                    const uint8_t *p3 = planes + static_cast<size_t>(n) * 3u;
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                            (static_cast<uint64_t>(p1[r]) << 8u) |
                                            (static_cast<uint64_t>(p2[r]) << 16u) |
                                            (static_cast<uint64_t>(p3[r]) << 24u);
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                } else {
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        uint64_t zz = 0ULL;
                        for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                            zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + r])
                                  << (b * 8u);
                        }
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                }
            }
            const uint64_t val = hdr.base_val + ssum * scale_factor;
            std::memcpy(out_val, &val, eb);
            return true;
        }
        if (eb == 16u) {
            std::memset(out_val, 0, 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                out_val[b] = planes[static_cast<size_t>(b) * n + ir];
            }
            return true;
        }
        uint64_t delta = 0ULL;
        for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
            delta |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + ir]) << (b * 8u);
        }
        const uint64_t val = hdr.base_val + delta * scale_factor;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) * n;
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dpadded + cbytes + vbytes > in_len) {
            return false;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *cp = dvals + dpadded;
        uint32_t code = static_cast<uint32_t>(cp[ir]);
        if (hdr.code_bytes >= 2u) {
            code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + ir]) << 8u;
        }
        if (code >= hdr.num_dict) return false;
        std::memcpy(out_val, dvals + static_cast<size_t>(code) * eb, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, hdr.bit_width);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        uint64_t base_u = 0ULL;
        std::memcpy(&base_u, &hdr.base_val, 8u);
        uint64_t delta = 0ULL;
        const uint32_t bw = hdr.bit_width;
        if (bw > 0u) {
            const uint8_t *packed = in + sizeof(hdr);
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            if (bw <= 32u) {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
                uint32_t w0 = 0u;
                std::memcpy(&w0, packed + static_cast<size_t>(wi) * 4u, 4u);
                uint64_t v = static_cast<uint64_t>(w0 >> sh);
                if (sh + bw > 32u) {
                    uint32_t w1 = 0u;
                    std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 4u, 4u);
                    v |= static_cast<uint64_t>(w1) << (32u - sh);
                }
                const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            } else {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 6u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 63ULL);
                uint64_t w0 = 0ULL;
                std::memcpy(&w0, packed + static_cast<size_t>(wi) * 8u, 8u);
                uint64_t v = (w0 >> sh);
                if (sh + bw > 64u) {
                    uint64_t w1 = 0ULL;
                    std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 8u, 8u);
                    v |= (w1 << (64u - sh));
                }
                const uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            }
        }
        const uint64_t val = base_u + delta;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
        TzdbInnerDeltaForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes || eb > 8u) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t nd = (n > 1u) ? (n - 1u) : 0u;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, hdr.bit_width);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        uint64_t first_u = 0ULL;
        uint64_t min_d_u = 0ULL;
        std::memcpy(&first_u, &hdr.first_val, 8u);
        std::memcpy(&min_d_u, &hdr.min_delta, 8u);
        uint64_t diff_sum = 0ULL;
        const uint32_t bw = hdr.bit_width;
        if (ir > 0u && bw > 0u) {
            const uint8_t *packed = in + sizeof(hdr);
            if (bw <= 32u) {
                const uint32_t nwords = pbytes / 4u;
                const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
                uint64_t bitbuf = 0ULL;
                uint32_t avail = 0u;
                uint32_t widx = 0u;
                for (uint32_t k = 0u; k < ir; ++k) {
                    if (avail < bw) {
                        uint32_t w = 0u;
                        if (widx < nwords) {
                            std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                            ++widx;
                        }
                        bitbuf |= static_cast<uint64_t>(w) << avail;
                        avail += 32u;
                    }
                    diff_sum += (bitbuf & mask);
                    bitbuf >>= bw;
                    avail -= bw;
                }
            } else {
                const uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
                for (uint32_t k = 0u; k < ir; ++k) {
                    const uint64_t bp = static_cast<uint64_t>(k) * bw;
                    const uint32_t wi = static_cast<uint32_t>(bp >> 6u);
                    const uint32_t sh = static_cast<uint32_t>(bp & 63ULL);
                    uint64_t w0 = 0ULL;
                    std::memcpy(&w0, packed + static_cast<size_t>(wi) * 8u, 8u);
                    uint64_t v = w0 >> sh;
                    if (sh + bw > 64u) {
                        uint64_t w1 = 0ULL;
                        std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 8u, 8u);
                        v |= (w1 << (64u - sh));
                    }
                    diff_sum += (v & mask);
                }
            }
        }
        const uint64_t val = first_u + static_cast<uint64_t>(ir) * min_d_u + diff_sum;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RLE) {
        TzdbInnerRleHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t vpadded = tzdb_align_up_u32(hdr.num_runs * eb, 4u);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.num_runs == 0u ||
            sizeof(hdr) + vpadded + static_cast<size_t>(hdr.num_runs) * 4u + vbytes > in_len) {
            return false;
        }
        const uint8_t *rv = in + sizeof(hdr);
        const uint32_t *rl = reinterpret_cast<const uint32_t *>(rv + vpadded);
        uint32_t acc = 0u;
        for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
            const uint32_t len = rl[r];
            if (ir < acc + len) {
                std::memcpy(out_val, rv + static_cast<size_t>(r) * eb, eb);
                return true;
            }
            acc += len;
        }
        return false;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return false;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        const uint32_t code = tzdb_unpack_u32(packed, ir, hdr.bit_width);
        if (code >= hdr.num_dict) return false;
        std::memcpy(out_val, dvals + static_cast<size_t>(code) * eb, eb);
        return true;
    }
    return false;
}

// Counts 2-bit selector code == 3 entries preceding row `ir` in VARCHAR_REF_MASK.
uint32_t CountRefMaskExceptionsBefore(const uint8_t *sel, uint32_t ir) {
    uint32_t count = 0u;
    const uint32_t full_words = ir >> 5u;
    for (uint32_t w = 0u; w < full_words; ++w) {
        uint64_t word = 0ULL;
        std::memcpy(&word, sel + static_cast<size_t>(w) * 8u, 8u);
        const uint64_t both_ones = word & (word >> 1u) & 0x5555555555555555ULL;
        count += static_cast<uint32_t>(TzdbPopcount64(both_ones));
    }
    for (uint32_t r = full_words << 5u; r < ir; ++r) {
        if (((sel[r >> 2u] >> ((r & 3u) * 2u)) & 3u) == 3u) {
            ++count;
        }
    }
    return count;
}

namespace {

// Helper: O(1) (<=16 step) extraction of entry `code` from a Front-Coded restart stream.
bool ExtractFcEntryPoint(const uint8_t *fc, uint32_t fc_bytes, const uint8_t *ro_ptr,
                         uint32_t dict_entries, uint32_t restart_interval, uint32_t code,
                         std::string &scratch_out) {
    if (code == 0u || code >= dict_entries || restart_interval == 0u) return false;
    const uint32_t g = code / restart_interval;
    const uint32_t e_begin = g * restart_interval;
    uint32_t fpos = tzdb_read_u32_le(ro_ptr + static_cast<size_t>(g) * 4u);
    if (fpos > fc_bytes) return false;
    scratch_out.clear();
    for (uint32_t e = e_begin; e <= code; ++e) {
        if (fpos + 2u > fc_bytes) return false;
        const uint32_t lcp = fc[fpos++];
        uint32_t slen = fc[fpos++];
        if (slen == 255u) {
            if (fpos + 4u > fc_bytes) return false;
            slen = tzdb_read_u32_le(fc + fpos);
            fpos += 4u;
        }
        if (lcp > scratch_out.size() || slen > fc_bytes - fpos) return false;
        scratch_out.resize(lcp);
        if (slen > 0u) {
            scratch_out.append(reinterpret_cast<const char *>(fc + fpos), slen);
        }
        fpos += slen;
    }
    return true;
}

} // namespace

// O(1) point-row extraction from an outer-decompressed inner VARCHAR chunk.
bool TryPointExtractVarcharInner(const TzdbChunkDesc &cd, const uint8_t *in, size_t in_len,
                                 uint32_t ir, const uint8_t *&out_ptr, uint32_t &out_len,
                                 bool &out_valid, std::string &scratch_out) {
    const uint32_t n = cd.row_count;
    if (ir >= n) return false;
    out_ptr = nullptr;
    out_len = 0u;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return false;
        TzdbInnerVarcharConstHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != n || sizeof(hdr) + hdr.str_len + vbytes > in_len) return false;
        if (vbytes > 0u) {
            const uint64_t *vbits = reinterpret_cast<const uint64_t *>(in + (in_len - vbytes));
            if (!BitValid(vbits, ir)) {
                out_valid = false;
                return true;
            }
        }
        out_valid = true;
        out_ptr = (hdr.str_len > 0u) ? (in + sizeof(hdr)) : nullptr;
        out_len = hdr.str_len;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return false;
        TzdbInnerVarcharRawHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        const size_t off_bytes = (static_cast<size_t>(n) + 1u) * 4u;
        if (hdr.num_rows != n || sizeof(hdr) + off_bytes + hdr.total_bytes + vbytes > in_len) {
            return false;
        }
        if (vbytes > 0u) {
            const uint64_t *vbits = reinterpret_cast<const uint64_t *>(in + (in_len - vbytes));
            if (!BitValid(vbits, ir)) {
                out_valid = false;
                return true;
            }
        }
        uint32_t b0 = 0u, b1 = 0u;
        std::memcpy(&b0, in + sizeof(hdr) + static_cast<size_t>(ir) * 4u, 4u);
        std::memcpy(&b1, in + sizeof(hdr) + static_cast<size_t>(ir + 1u) * 4u, 4u);
        if (b0 > b1 || b1 > hdr.total_bytes) return false;
        out_valid = true;
        out_len = b1 - b0;
        out_ptr = (out_len > 0u) ? (in + sizeof(hdr) + off_bytes + b0) : nullptr;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
        TzdbInnerVarcharFcDictHeader fh;
        std::memcpy(&fh, in, sizeof(fh));
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) return false;
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const size_t off_ro = sizeof(fh);
        const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
        const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
        const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(n, fh.bit_width)) {
            return false;
        }
        const uint32_t code = tzdb_unpack_u32(in + off_codes, ir, fh.bit_width);
        if (code >= fh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        if (!ExtractFcEntryPoint(in + off_fc, fh.fc_stream_bytes, in + off_ro, fh.dict_entries,
                                 fh.restart_interval, code, scratch_out)) {
            return false;
        }
        out_valid = true;
        out_len = static_cast<uint32_t>(scratch_out.size());
        out_ptr = (out_len > 0u) ? reinterpret_cast<const uint8_t *>(scratch_out.data()) : nullptr;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes = static_cast<uint64_t>(sh.code_bytes) * n;
        if (sh.num_rows != n || sh.dict_entries == 0u || sh.code_bytes < 1u || sh.code_bytes > 3u) {
            return false;
        }
        const size_t off_ends = sizeof(sh);
        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != ng * 8u ||
                off_codes + codes_bytes > in_len) {
                return false;
            }
            const uint8_t *cp = in + off_codes;
            uint32_t code = static_cast<uint32_t>(cp[ir]);
            if (sh.code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + ir]) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) * 2u + ir]) << 16u;
            }
            if (code >= sh.dict_entries) return false;
            if (code == 0u) {
                out_valid = false;
                return true;
            }
            if (!ExtractFcEntryPoint(in + off_fc, sh.fc_stream_bytes, in + off_ends,
                                     sh.dict_entries, TZDB_FC_RESTART_INTERVAL, code,
                                     scratch_out)) {
                return false;
            }
            out_valid = true;
            out_len = static_cast<uint32_t>(scratch_out.size());
            out_ptr =
                (out_len > 0u) ? reinterpret_cast<const uint8_t *>(scratch_out.data()) : nullptr;
            return true;
        }
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
            off_codes + codes_bytes > in_len) {
            return false;
        }
        const uint8_t *cp = in + off_codes;
        uint32_t code = static_cast<uint32_t>(cp[ir]);
        if (sh.code_bytes >= 2u) {
            code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + ir]) << 8u;
        }
        if (sh.code_bytes >= 3u) {
            code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) * 2u + ir]) << 16u;
        }
        if (code >= sh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        uint32_t e0 = 0u, e1 = 0u;
        if (sh.ends_mode == 0u) {
            std::memcpy(&e0, in + off_ends + static_cast<size_t>(code - 1u) * 4u, 4u);
            std::memcpy(&e1, in + off_ends + static_cast<size_t>(code) * 4u, 4u);
        } else {
            const uint16_t *lens = reinterpret_cast<const uint16_t *>(in + off_ends);
            uint32_t acc = 0u;
            for (uint32_t e = 0u; e < code; ++e) acc += static_cast<uint32_t>(lens[e]);
            e0 = acc;
            e1 = acc + static_cast<uint32_t>(lens[code]);
        }
        if (e0 > e1 || e1 > sh.total_dict_bytes) return false;
        out_valid = true;
        out_len = e1 - e0;
        if (out_len > 0u) {
            const uint8_t *db = in + off_bytes;
            out_ptr = (sh.bytes_backwards != 0u) ? (db + (sh.total_dict_bytes - e1)) : (db + e0);
        }
        return true;
    }
    return false;
}

// ============================================================================
// Sharded Bounded Micro-Block Point Cache & Selective Outer-Block Point Reader
// ============================================================================

namespace {

struct PointFrameKey {
    uint64_t table_hash;
    uint32_t col_idx;
    uint32_t rg_idx;

    bool operator==(const PointFrameKey &o) const {
        return table_hash == o.table_hash && col_idx == o.col_idx && rg_idx == o.rg_idx;
    }
};

struct PointFrameKeyHash {
    size_t operator()(const PointFrameKey &k) const {
        uint64_t h = k.table_hash ^ (static_cast<uint64_t>(k.col_idx) << 32u) ^
                     static_cast<uint64_t>(k.rg_idx);
        return static_cast<size_t>(tzdb_mix64(h));
    }
};

struct PointBlockKey {
    uint64_t table_hash;
    uint32_t col_idx;
    uint32_t rg_idx;
    uint32_t blk_idx;

    bool operator==(const PointBlockKey &o) const {
        return table_hash == o.table_hash && col_idx == o.col_idx && rg_idx == o.rg_idx &&
               blk_idx == o.blk_idx;
    }
};

struct PointBlockKeyHash {
    size_t operator()(const PointBlockKey &k) const {
        uint64_t h = k.table_hash ^
                     (static_cast<uint64_t>(k.col_idx) * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(k.rg_idx) * 0xBF58476D1CE4E5B9ULL) ^
                     (static_cast<uint64_t>(k.blk_idx) * 0x94D049BB133111EBULL);
        return static_cast<size_t>(tzdb_mix64(h));
    }
};

class ShardedPointBlockCache {
public:
    static const size_t kNumShards = 32u;
    static const size_t kMaxBytesPerShard = 16ULL << 20; // 512 MiB total across 32 shards
    static const size_t kMaxFramesPerShard = 4096u;

    std::shared_ptr<const PointFrameMeta> GetFrame(uint64_t th, uint32_t col, uint32_t rg) {
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointFrameKey key{th, col, rg};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.frame_map.find(key);
        if (it == sh.frame_map.end()) {
            return std::shared_ptr<const PointFrameMeta>();
        }
        sh.frame_lru.splice(sh.frame_lru.begin(), sh.frame_lru, it->second);
        return it->second->second;
    }

    void PutFrame(uint64_t th, uint32_t col, uint32_t rg,
                  const std::shared_ptr<const PointFrameMeta> &fm) {
        if (!fm) return;
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointFrameKey key{th, col, rg};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.frame_map.find(key);
        if (it != sh.frame_map.end()) {
            sh.frame_lru.splice(sh.frame_lru.begin(), sh.frame_lru, it->second);
            return;
        }
        while (sh.frame_lru.size() >= kMaxFramesPerShard && !sh.frame_lru.empty()) {
            sh.frame_map.erase(sh.frame_lru.back().first);
            sh.frame_lru.pop_back();
        }
        sh.frame_lru.push_front(std::make_pair(key, fm));
        sh.frame_map[key] = sh.frame_lru.begin();
    }

    std::shared_ptr<const RawPodBuf<uint8_t>> GetBlock(uint64_t th, uint32_t col, uint32_t rg,
                                                       uint32_t blk) {
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointBlockKey key{th, col, rg, blk};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.block_map.find(key);
        if (it == sh.block_map.end()) {
            return std::shared_ptr<const RawPodBuf<uint8_t>>();
        }
        sh.block_lru.splice(sh.block_lru.begin(), sh.block_lru, it->second);
        return it->second->second;
    }

    void PutBlock(uint64_t th, uint32_t col, uint32_t rg, uint32_t blk,
                  const std::shared_ptr<const RawPodBuf<uint8_t>> &buf) {
        if (!buf) return;
        const size_t entry_bytes = buf->size();
        if (entry_bytes > (kMaxBytesPerShard >> 2u)) return;
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointBlockKey key{th, col, rg, blk};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.block_map.find(key);
        if (it != sh.block_map.end()) {
            sh.block_lru.splice(sh.block_lru.begin(), sh.block_lru, it->second);
            return;
        }
        while (sh.block_bytes + entry_bytes > kMaxBytesPerShard && !sh.block_lru.empty()) {
            const auto &back = sh.block_lru.back();
            sh.block_bytes -= back.second ? back.second->size() : 0u;
            sh.block_map.erase(back.first);
            sh.block_lru.pop_back();
        }
        sh.block_lru.push_front(std::make_pair(key, buf));
        sh.block_map[key] = sh.block_lru.begin();
        sh.block_bytes += entry_bytes;
    }

    void Clear() {
        for (size_t i = 0u; i < kNumShards; ++i) {
            std::lock_guard<std::mutex> lk(shards_[i].mu);
            shards_[i].frame_map.clear();
            shards_[i].frame_lru.clear();
            shards_[i].block_map.clear();
            shards_[i].block_lru.clear();
            shards_[i].block_bytes = 0u;
        }
    }

private:
    static inline size_t ShardIdx(uint32_t col, uint32_t rg) {
        return static_cast<size_t>(((col * 2654435761u) ^ (rg * 2246822519u)) &
                                   static_cast<uint32_t>(kNumShards - 1u));
    }

    struct Shard {
        std::mutex mu;
        std::list<std::pair<PointFrameKey, std::shared_ptr<const PointFrameMeta>>> frame_lru;
        std::unordered_map<
            PointFrameKey,
            std::list<std::pair<PointFrameKey, std::shared_ptr<const PointFrameMeta>>>::iterator,
            PointFrameKeyHash>
            frame_map;
        std::list<std::pair<PointBlockKey, std::shared_ptr<const RawPodBuf<uint8_t>>>> block_lru;
        std::unordered_map<
            PointBlockKey,
            std::list<std::pair<PointBlockKey,
                                std::shared_ptr<const RawPodBuf<uint8_t>>>>::iterator,
            PointBlockKeyHash>
            block_map;
        size_t block_bytes;

        Shard() : block_bytes(0u) {}
    };

    Shard shards_[kNumShards];
};

inline ShardedPointBlockCache &PointBlockCacheInstance() {
    static ShardedPointBlockCache *inst = new ShardedPointBlockCache();
    return *inst;
}

} // namespace

void ClearPointBlockCache() {
    PointBlockCacheInstance().Clear();
}

PointOuterBlockReader::PointOuterBlockReader()
    : fd_(-1), file_size_(0ULL), table_hash_(0ULL), col_idx_(0u), rg_idx_(0u), ready_(false) {
    std::memset(&cd_, 0, sizeof(cd_));
}

bool PointOuterBlockReader::Init(int fd, uint64_t file_size, uint64_t table_hash, uint32_t col_idx,
                                 uint32_t rg_idx, const TzdbChunkDesc &cd, std::string &err,
                                 bool &io_failed) {
    ready_ = false;
    io_failed = false;
    if (fd < 0 || cd.outer_codec == TENZZA_CODEC_NONE || cd.uncompressed_bytes == 0u ||
        cd.compressed_bytes < sizeof(TzdbOuterFrameHeader)) {
        return false;
    }
    if (cd.file_offset > file_size ||
        static_cast<uint64_t>(cd.compressed_bytes) > file_size - cd.file_offset) {
        err = "tzdb chunk file offset out of bounds";
        io_failed = true;
        return false;
    }
    fd_ = fd;
    file_size_ = file_size;
    table_hash_ = table_hash;
    col_idx_ = col_idx;
    rg_idx_ = rg_idx;
    cd_ = cd;

    ShardedPointBlockCache &cache = PointBlockCacheInstance();
    fm_ = cache.GetFrame(table_hash_, col_idx_, rg_idx_);
    if (!fm_) {
        uint8_t stack_hdr[4096];
        const uint32_t prefix_len = std::min<uint32_t>(cd.compressed_bytes, 4096u);
        if (!PreadAll(fd_, stack_hdr, prefix_len, cd.file_offset, err)) {
            io_failed = true;
            return false;
        }
        TzdbOuterFrameHeader fhdr;
        std::memcpy(&fhdr, stack_hdr, sizeof(fhdr));
        if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
            fhdr.uncompressed_bytes != cd.uncompressed_bytes) {
            return false;
        }
        const uint64_t hdr_total64 =
            sizeof(TzdbOuterFrameHeader) +
            static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        if (hdr_total64 > cd.compressed_bytes) {
            return false;
        }
        const uint32_t hdr_total = static_cast<uint32_t>(hdr_total64);
        const uint8_t *hdr_ptr = stack_hdr;
        if (hdr_total > prefix_len) {
            RawPodBuf<uint8_t> &scratch = GetThreadLocalZstdCtx().point_comp_scratch;
            scratch.resize_uninit(hdr_total);
            if (!PreadAll(fd_, scratch.data(), hdr_total, cd.file_offset, err)) {
                io_failed = true;
                return false;
            }
            hdr_ptr = scratch.data();
        }

        auto meta = std::make_shared<PointFrameMeta>();
        meta->hdr_total = hdr_total;
        meta->uncompressed_bytes = cd.uncompressed_bytes;
        meta->bdescs.resize(fhdr.num_blocks);
        meta->blk_dst_offs.resize(static_cast<size_t>(fhdr.num_blocks) + 1u);
        std::memcpy(meta->bdescs.data(), hdr_ptr + sizeof(fhdr),
                    static_cast<size_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc));
        const uint64_t pay_avail = static_cast<uint64_t>(cd.compressed_bytes) - hdr_total;
        uint32_t dst_pos = 0u;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            const TzdbOuterBlockDesc &bd = meta->bdescs[b];
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                bd.uncompressed_bytes > cd.uncompressed_bytes - dst_pos) {
                return false;
            }
            meta->blk_dst_offs[b] = dst_pos;
            dst_pos += bd.uncompressed_bytes;
        }
        if (dst_pos != cd.uncompressed_bytes) {
            return false;
        }
        meta->blk_dst_offs[fhdr.num_blocks] = dst_pos;
        cache.PutFrame(table_hash_, col_idx_, rg_idx_, meta);
        fm_ = std::move(meta);
    }

    local_blks_.assign(fm_->bdescs.size(), std::shared_ptr<const RawPodBuf<uint8_t>>());
    ready_ = true;
    return true;
}

const uint8_t *PointOuterBlockReader::GetBlock(uint32_t blk_idx, std::string &err,
                                               bool &io_failed) {
    if (!ready_ || blk_idx >= fm_->bdescs.size()) return nullptr;
    if (local_blks_[blk_idx]) {
        return local_blks_[blk_idx]->data();
    }
    ShardedPointBlockCache &cache = PointBlockCacheInstance();
    auto cached = cache.GetBlock(table_hash_, col_idx_, rg_idx_, blk_idx);
    if (cached) {
        local_blks_[blk_idx] = cached;
        return cached->data();
    }

    const TzdbOuterBlockDesc &bd = fm_->bdescs[blk_idx];
    const uint64_t blk_file_off =
        cd_.file_offset + static_cast<uint64_t>(fm_->hdr_total) + bd.payload_offset;
    auto blk_buf = std::make_shared<RawPodBuf<uint8_t>>();
    blk_buf->resize_uninit(bd.uncompressed_bytes);
    if (bd.uncompressed_bytes > 0u) {
        if (bd.codec == TENZZA_CODEC_NONE) {
            if (bd.compressed_bytes != bd.uncompressed_bytes) {
                err = "tzdb outer raw micro-block size mismatch";
                io_failed = true;
                return nullptr;
            }
            if (!PreadAll(fd_, blk_buf->data(), bd.compressed_bytes, blk_file_off, err)) {
                io_failed = true;
                return nullptr;
            }
        } else {
            RawPodBuf<uint8_t> &comp = GetThreadLocalZstdCtx().point_comp_scratch;
            comp.resize_uninit(bd.compressed_bytes);
            if (!PreadAll(fd_, comp.data(), bd.compressed_bytes, blk_file_off, err)) {
                io_failed = true;
                return nullptr;
            }
            const int32_t rc = FallbackCpuBlockDecompress(
                static_cast<int32_t>(bd.codec), comp.data(), bd.compressed_bytes,
                blk_buf->data(), bd.uncompressed_bytes);
            if (rc != TENZZA_CODEC_OK) {
                err = "tzdb selective block decompress failed with status " +
                      std::to_string(rc);
                io_failed = true;
                return nullptr;
            }
        }
    }
    cache.PutBlock(table_hash_, col_idx_, rg_idx_, blk_idx, blk_buf);
    local_blks_[blk_idx] = blk_buf;
    return blk_buf->data();
}

uint32_t PointOuterBlockReader::FindBlockForOffset(uint32_t off) const {
    const auto &offs = fm_->blk_dst_offs;
    auto it = std::upper_bound(offs.begin(), offs.end(), off);
    return static_cast<uint32_t>((it - offs.begin()) - 1);
}

bool PointOuterBlockReader::ReadRange(uint32_t off, uint32_t len, uint8_t *dst, std::string &err,
                                      bool &io_failed) {
    if (!ready_ || off > fm_->uncompressed_bytes || len > fm_->uncompressed_bytes - off) {
        return false;
    }
    if (len == 0u) return true;
    uint32_t blk = FindBlockForOffset(off);
    uint32_t rem = len;
    uint32_t cur = off;
    uint8_t *out = dst;
    while (rem > 0u && blk < fm_->bdescs.size()) {
        const uint32_t b_start = fm_->blk_dst_offs[blk];
        const uint32_t b_end = fm_->blk_dst_offs[blk + 1u];
        const uint32_t in_blk = cur - b_start;
        const uint32_t avail = b_end - cur;
        const uint32_t take = (rem < avail) ? rem : avail;
        const uint8_t *bp = GetBlock(blk, err, io_failed);
        if (!bp) return false;
        std::memcpy(out, bp + in_blk, take);
        out += take;
        cur += take;
        rem -= take;
        ++blk;
    }
    return rem == 0u;
}

bool PointOuterBlockReader::ReadByte(uint32_t off, uint8_t &out_b, std::string &err,
                                     bool &io_failed) {
    if (!ready_ || off >= fm_->uncompressed_bytes) return false;
    const uint32_t blk = FindBlockForOffset(off);
    const uint8_t *bp = GetBlock(blk, err, io_failed);
    if (!bp) return false;
    out_b = bp[off - fm_->blk_dst_offs[blk]];
    return true;
}

bool PointOuterBlockReader::SumU16LensPrefix(uint32_t off_ends, uint32_t code, uint32_t &out_e0,
                                             uint32_t &out_e1, std::string &err, bool &io_failed) {
    const uint64_t need_end64 =
        static_cast<uint64_t>(off_ends) + (static_cast<uint64_t>(code) + 1ULL) * 2ULL;
    if (!ready_ || need_end64 > fm_->uncompressed_bytes) return false;
    const uint32_t need_end = static_cast<uint32_t>(need_end64);
    const uint32_t b0 = FindBlockForOffset(off_ends);
    if (need_end <= fm_->blk_dst_offs[b0 + 1u]) {
        const uint8_t *bp = GetBlock(b0, err, io_failed);
        if (!bp) return false;
        const uint8_t *lp = bp + (off_ends - fm_->blk_dst_offs[b0]);
        uint32_t acc = 0u;
        if ((reinterpret_cast<uintptr_t>(lp) & 1u) == 0u) {
            const uint16_t *lens = reinterpret_cast<const uint16_t *>(lp);
            for (uint32_t e = 0u; e < code; ++e) {
                acc += static_cast<uint32_t>(lens[e]);
            }
            out_e0 = acc;
            out_e1 = acc + static_cast<uint32_t>(lens[code]);
        } else {
            for (uint32_t e = 0u; e < code; ++e) {
                uint16_t lv = 0u;
                std::memcpy(&lv, lp + static_cast<size_t>(e) * 2u, 2u);
                acc += static_cast<uint32_t>(lv);
            }
            uint16_t cur_lv = 0u;
            std::memcpy(&cur_lv, lp + static_cast<size_t>(code) * 2u, 2u);
            out_e0 = acc;
            out_e1 = acc + static_cast<uint32_t>(cur_lv);
        }
        return true;
    }
    // Multi-block uint16_t prefix sum across only the blocks covering [0..code].
    uint32_t acc = 0u;
    uint32_t e = 0u;
    uint32_t cur_off = off_ends;
    while (e < code) {
        const uint32_t blk = FindBlockForOffset(cur_off);
        const uint32_t b_start = fm_->blk_dst_offs[blk];
        const uint32_t b_end = fm_->blk_dst_offs[blk + 1u];
        const uint32_t avail_bytes = b_end - cur_off;
        if (avail_bytes >= 2u) {
            const uint32_t whole = std::min<uint32_t>(code - e, avail_bytes >> 1u);
            const uint8_t *bp = GetBlock(blk, err, io_failed);
            if (!bp) return false;
            const uint8_t *lp = bp + (cur_off - b_start);
            if ((reinterpret_cast<uintptr_t>(lp) & 1u) == 0u) {
                const uint16_t *lens = reinterpret_cast<const uint16_t *>(lp);
                for (uint32_t k = 0u; k < whole; ++k) {
                    acc += static_cast<uint32_t>(lens[k]);
                }
            } else {
                for (uint32_t k = 0u; k < whole; ++k) {
                    uint16_t lv = 0u;
                    std::memcpy(&lv, lp + static_cast<size_t>(k) * 2u, 2u);
                    acc += static_cast<uint32_t>(lv);
                }
            }
            e += whole;
            cur_off += whole * 2u;
        } else {
            uint8_t raw2[2];
            if (!ReadRange(cur_off, 2u, raw2, err, io_failed)) return false;
            uint16_t lv = 0u;
            std::memcpy(&lv, raw2, 2u);
            acc += static_cast<uint32_t>(lv);
            ++e;
            cur_off += 2u;
        }
    }
    uint8_t cur_raw[2];
    if (!ReadRange(cur_off, 2u, cur_raw, err, io_failed)) return false;
    uint16_t cur_lv = 0u;
    std::memcpy(&cur_lv, cur_raw, 2u);
    out_e0 = acc;
    out_e1 = acc + static_cast<uint32_t>(cur_lv);
    return true;
}

bool TryPointExtractFixedBlockWise(PointOuterBlockReader &br, const TzdbChunkDesc &cd,
                                   const TzdbColSchema &sc, uint32_t ir, uint8_t *out_val,
                                   bool &out_valid, std::string &err, bool &io_failed) {
    io_failed = false;
    const uint32_t eb = sc.type_width;
    const uint32_t n = cd.row_count;
    const uint32_t in_len = br.uncompressed_bytes();
    if (!br.ready() || ir >= n) return false;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    const uint32_t vbytes =
        (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
    if (vbytes > in_len) return false;
    if (vbytes > 0u) {
        uint8_t vb = 0u;
        if (!br.ReadByte((in_len - vbytes) + (ir >> 3u), vb, err, io_failed)) return false;
        if (((vb >> (ir & 7u)) & 1u) == 0u) {
            out_valid = false;
            return true;
        }
    }
    out_valid = true;

    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t dbytes = (eb == 16u) ? 16u : 8u;
        if (in_len < dbytes) return false;
        return br.ReadRange(0u, eb, out_val, err, io_failed);
    }
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED) {
        const uint64_t hsz = sizeof(TzdbInnerRawFixedHeader);
        if (hsz + static_cast<uint64_t>(n) * eb + vbytes > in_len) return false;
        return br.ReadRange(static_cast<uint32_t>(hsz + static_cast<uint64_t>(ir) * eb), eb,
                            out_val, err, io_failed);
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            return false;
        }
        const uint32_t pbase = static_cast<uint32_t>(sizeof(hdr));
        if (eb == 16u) {
            std::memset(out_val, 0, 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                if (!br.ReadByte(pbase + b * n + ir, out_val[b], err, io_failed)) return false;
            }
            return true;
        }
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        uint64_t delta = 0ULL;
        for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
            uint8_t byte_v = 0u;
            if (!br.ReadByte(pbase + b * n + ir, byte_v, err, io_failed)) return false;
            delta |= static_cast<uint64_t>(byte_v) << (b * 8u);
        }
        const uint64_t val = hdr.base_val + delta * scale_factor;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) * n;
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dpadded + cbytes + vbytes > in_len) {
            return false;
        }
        const uint32_t off_codes = static_cast<uint32_t>(sizeof(hdr)) + dpadded;
        uint8_t c0 = 0u;
        if (!br.ReadByte(off_codes + ir, c0, err, io_failed)) return false;
        uint32_t code = static_cast<uint32_t>(c0);
        if (hdr.code_bytes >= 2u) {
            uint8_t c1 = 0u;
            if (!br.ReadByte(off_codes + n + ir, c1, err, io_failed)) return false;
            code |= static_cast<uint32_t>(c1) << 8u;
        }
        if (code >= hdr.num_dict) return false;
        return br.ReadRange(static_cast<uint32_t>(sizeof(hdr)) + code * eb, eb, out_val, err,
                            io_failed);
    }
    if (cd.inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, hdr.bit_width);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        uint64_t base_u = 0ULL;
        std::memcpy(&base_u, &hdr.base_val, 8u);
        uint64_t delta = 0ULL;
        const uint32_t bw = hdr.bit_width;
        if (bw > 0u) {
            const uint32_t off_packed = static_cast<uint32_t>(sizeof(hdr));
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            if (bw <= 32u) {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
                uint32_t w0 = 0u;
                if (!br.ReadRange(off_packed + wi * 4u, 4u, reinterpret_cast<uint8_t *>(&w0), err,
                                  io_failed)) {
                    return false;
                }
                uint64_t v = static_cast<uint64_t>(w0 >> sh);
                if (sh + bw > 32u) {
                    uint32_t w1 = 0u;
                    if (!br.ReadRange(off_packed + (wi + 1u) * 4u, 4u,
                                      reinterpret_cast<uint8_t *>(&w1), err, io_failed)) {
                        return false;
                    }
                    v |= static_cast<uint64_t>(w1) << (32u - sh);
                }
                const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            } else {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 6u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 63ULL);
                uint64_t w0 = 0ULL;
                if (!br.ReadRange(off_packed + wi * 8u, 8u, reinterpret_cast<uint8_t *>(&w0), err,
                                  io_failed)) {
                    return false;
                }
                uint64_t v = (w0 >> sh);
                if (sh + bw > 64u) {
                    uint64_t w1 = 0ULL;
                    if (!br.ReadRange(off_packed + (wi + 1u) * 8u, 8u,
                                      reinterpret_cast<uint8_t *>(&w1), err, io_failed)) {
                        return false;
                    }
                    v |= (w1 << (64u - sh));
                }
                const uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            }
        }
        const uint64_t val = base_u + delta;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return false;
        }
        uint32_t code = 0u;
        const uint32_t bw = hdr.bit_width;
        if (bw > 0u) {
            const uint32_t off_packed = static_cast<uint32_t>(sizeof(hdr)) + dict_padded;
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
            uint32_t w0 = 0u;
            if (!br.ReadRange(off_packed + wi * 4u, 4u, reinterpret_cast<uint8_t *>(&w0), err,
                              io_failed)) {
                return false;
            }
            uint64_t v = static_cast<uint64_t>(w0 >> sh);
            if (sh + bw > 32u) {
                uint32_t w1 = 0u;
                if (!br.ReadRange(off_packed + (wi + 1u) * 4u, 4u,
                                  reinterpret_cast<uint8_t *>(&w1), err, io_failed)) {
                    return false;
                }
                v |= static_cast<uint64_t>(w1) << (32u - sh);
            }
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            code = static_cast<uint32_t>(v & mask);
        }
        if (code >= hdr.num_dict) return false;
        return br.ReadRange(static_cast<uint32_t>(sizeof(hdr)) + code * eb, eb, out_val, err,
                            io_failed);
    }
    return false;
}

namespace {

bool ExtractFcEntryBlockWise(PointOuterBlockReader &br, uint32_t off_ro, uint32_t off_fc,
                             uint32_t fc_stream_bytes, uint32_t dict_entries,
                             uint32_t restart_interval, uint32_t code,
                             std::vector<uint8_t> &out_str_buf, std::string &err,
                             bool &io_failed) {
    if (code == 0u || code >= dict_entries || restart_interval == 0u) return false;
    const uint32_t g = code / restart_interval;
    const uint32_t e_begin = g * restart_interval;
    uint8_t ro4[4] = {0u, 0u, 0u, 0u};
    if (!br.ReadRange(off_ro + g * 4u, 4u, ro4, err, io_failed)) return false;
    uint32_t fpos = tzdb_read_u32_le(ro4);
    if (fpos > fc_stream_bytes) return false;
    out_str_buf.clear();
    for (uint32_t e = e_begin; e <= code; ++e) {
        if (fpos + 2u > fc_stream_bytes) return false;
        uint8_t hdr2[2] = {0u, 0u};
        if (!br.ReadRange(off_fc + fpos, 2u, hdr2, err, io_failed)) return false;
        fpos += 2u;
        const uint32_t lcp = hdr2[0];
        uint32_t slen = hdr2[1];
        if (slen == 255u) {
            if (fpos + 4u > fc_stream_bytes) return false;
            uint8_t ext4[4] = {0u, 0u, 0u, 0u};
            if (!br.ReadRange(off_fc + fpos, 4u, ext4, err, io_failed)) return false;
            slen = tzdb_read_u32_le(ext4);
            fpos += 4u;
        }
        if (lcp > out_str_buf.size() || slen > fc_stream_bytes - fpos) return false;
        out_str_buf.resize(lcp);
        if (slen > 0u) {
            out_str_buf.resize(lcp + slen);
            if (!br.ReadRange(off_fc + fpos, slen, out_str_buf.data() + lcp, err, io_failed)) {
                return false;
            }
        }
        fpos += slen;
    }
    return true;
}

} // namespace

bool TryPointExtractVarcharBlockWise(PointOuterBlockReader &br, const TzdbChunkDesc &cd,
                                     uint32_t ir, std::vector<uint8_t> &out_str_buf,
                                     uint32_t &out_len, bool &out_valid, std::string &err,
                                     bool &io_failed) {
    io_failed = false;
    out_len = 0u;
    const uint32_t n = cd.row_count;
    const uint32_t in_len = br.uncompressed_bytes();
    if (!br.ready() || ir >= n) return false;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return false;
        TzdbInnerVarcharConstHeader hdr;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        if (hdr.num_rows != n || sizeof(hdr) + hdr.str_len + vbytes > in_len) return false;
        if (vbytes > 0u) {
            uint8_t vb = 0u;
            if (!br.ReadByte((in_len - vbytes) + (ir >> 3u), vb, err, io_failed)) return false;
            if (((vb >> (ir & 7u)) & 1u) == 0u) {
                out_valid = false;
                return true;
            }
        }
        out_valid = true;
        out_len = hdr.str_len;
        if (out_len > 0u) {
            if (out_str_buf.size() < out_len) out_str_buf.resize(out_len);
            if (!br.ReadRange(static_cast<uint32_t>(sizeof(hdr)), out_len, out_str_buf.data(), err,
                              io_failed)) {
                return false;
            }
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return false;
        TzdbInnerVarcharRawHeader hdr;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint64_t off_bytes = (static_cast<uint64_t>(n) + 1ULL) * 4ULL;
        if (hdr.num_rows != n || sizeof(hdr) + off_bytes + hdr.total_bytes + vbytes > in_len) {
            return false;
        }
        if (vbytes > 0u) {
            uint8_t vb = 0u;
            if (!br.ReadByte((in_len - vbytes) + (ir >> 3u), vb, err, io_failed)) return false;
            if (((vb >> (ir & 7u)) & 1u) == 0u) {
                out_valid = false;
                return true;
            }
        }
        uint32_t offs2[2] = {0u, 0u};
        if (!br.ReadRange(static_cast<uint32_t>(sizeof(hdr)) + ir * 4u, 8u,
                          reinterpret_cast<uint8_t *>(offs2), err, io_failed)) {
            return false;
        }
        if (offs2[0] > offs2[1] || offs2[1] > hdr.total_bytes) return false;
        out_valid = true;
        out_len = offs2[1] - offs2[0];
        if (out_len > 0u) {
            if (out_str_buf.size() < out_len) out_str_buf.resize(out_len);
            const uint32_t data_off =
                static_cast<uint32_t>(sizeof(hdr) + off_bytes) + offs2[0];
            if (!br.ReadRange(data_off, out_len, out_str_buf.data(), err, io_failed)) {
                return false;
            }
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
        TzdbInnerVarcharFcDictHeader fh;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(fh)),
                          reinterpret_cast<uint8_t *>(&fh), err, io_failed)) {
            return false;
        }
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) return false;
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const uint64_t off_ro64 = sizeof(fh);
        const uint64_t off_roo64 = off_ro64 + static_cast<uint64_t>(ng) * 4ULL;
        const uint64_t off_fc64 = off_roo64 + static_cast<uint64_t>(ng) * 4ULL;
        const uint64_t off_codes64 = off_fc64 + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes64 + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(n, fh.bit_width)) {
            return false;
        }
        uint32_t code = 0u;
        const uint32_t bw = fh.bit_width;
        if (bw > 0u) {
            const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
            uint32_t w0 = 0u;
            if (!br.ReadRange(off_codes + wi * 4u, 4u, reinterpret_cast<uint8_t *>(&w0), err,
                              io_failed)) {
                return false;
            }
            uint64_t v = static_cast<uint64_t>(w0 >> sh);
            if (sh + bw > 32u) {
                uint32_t w1 = 0u;
                if (!br.ReadRange(off_codes + (wi + 1u) * 4u, 4u, reinterpret_cast<uint8_t *>(&w1),
                                  err, io_failed)) {
                    return false;
                }
                v |= static_cast<uint64_t>(w1) << (32u - sh);
            }
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            code = static_cast<uint32_t>(v & mask);
        }
        if (code >= fh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        if (!ExtractFcEntryBlockWise(br, static_cast<uint32_t>(off_ro64),
                                     static_cast<uint32_t>(off_fc64), fh.fc_stream_bytes,
                                     fh.dict_entries, fh.restart_interval, code, out_str_buf, err,
                                     io_failed)) {
            return false;
        }
        out_valid = true;
        out_len = static_cast<uint32_t>(out_str_buf.size());
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
        TzdbInnerVarcharDictSubstreamHeader sh;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(sh)),
                          reinterpret_cast<uint8_t *>(&sh), err, io_failed)) {
            return false;
        }
        if (sh.num_rows != n || sh.dict_entries == 0u || sh.code_bytes < 1u ||
            sh.code_bytes > 3u) {
            return false;
        }
        const uint32_t off_ends = static_cast<uint32_t>(sizeof(sh));
        const uint64_t codes_bytes = static_cast<uint64_t>(sh.code_bytes) * n;
        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint64_t off_fc64 = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const uint64_t off_codes64 = off_fc64 + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != ng * 8u ||
                off_codes64 + codes_bytes > in_len) {
                return false;
            }
            const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
            uint8_t c0 = 0u;
            if (!br.ReadByte(off_codes + ir, c0, err, io_failed)) return false;
            uint32_t code = static_cast<uint32_t>(c0);
            if (sh.code_bytes >= 2u) {
                uint8_t c1 = 0u;
                if (!br.ReadByte(off_codes + n + ir, c1, err, io_failed)) return false;
                code |= static_cast<uint32_t>(c1) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                uint8_t c2 = 0u;
                if (!br.ReadByte(off_codes + n * 2u + ir, c2, err, io_failed)) return false;
                code |= static_cast<uint32_t>(c2) << 16u;
            }
            if (code >= sh.dict_entries) return false;
            if (code == 0u) {
                out_valid = false;
                return true;
            }
            if (!ExtractFcEntryBlockWise(br, off_ends, static_cast<uint32_t>(off_fc64),
                                         sh.fc_stream_bytes, sh.dict_entries,
                                         TZDB_FC_RESTART_INTERVAL, code, out_str_buf, err,
                                         io_failed)) {
                return false;
            }
            out_valid = true;
            out_len = static_cast<uint32_t>(out_str_buf.size());
            return true;
        }
        if (sh.ends_mode != 0u && sh.ends_mode != 1u) {
            return false;
        }
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const uint64_t off_bytes64 = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t off_codes64 = off_bytes64 + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
        if (sh.ends_bytes != exp_ends_bytes || off_codes64 + codes_bytes > in_len) {
            return false;
        }
        const uint32_t off_bytes = static_cast<uint32_t>(off_bytes64);
        const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
        uint8_t c0 = 0u;
        if (!br.ReadByte(off_codes + ir, c0, err, io_failed)) return false;
        uint32_t code = static_cast<uint32_t>(c0);
        if (sh.code_bytes >= 2u) {
            uint8_t c1 = 0u;
            if (!br.ReadByte(off_codes + n + ir, c1, err, io_failed)) return false;
            code |= static_cast<uint32_t>(c1) << 8u;
        }
        if (sh.code_bytes >= 3u) {
            uint8_t c2 = 0u;
            if (!br.ReadByte(off_codes + n * 2u + ir, c2, err, io_failed)) return false;
            code |= static_cast<uint32_t>(c2) << 16u;
        }
        if (code >= sh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        uint32_t e0 = 0u, e1 = 0u;
        if (sh.ends_mode == 0u) {
            uint32_t ends2[2] = {0u, 0u};
            if (!br.ReadRange(off_ends + (code - 1u) * 4u, 8u,
                              reinterpret_cast<uint8_t *>(ends2), err, io_failed)) {
                return false;
            }
            e0 = ends2[0];
            e1 = ends2[1];
        } else {
            if (!br.SumU16LensPrefix(off_ends, code, e0, e1, err, io_failed)) {
                return false;
            }
        }
        if (e0 > e1 || e1 > sh.total_dict_bytes) return false;
        out_valid = true;
        out_len = e1 - e0;
        if (out_len > 0u) {
            if (out_str_buf.size() < out_len) out_str_buf.resize(out_len);
            const uint32_t str_off =
                off_bytes + ((sh.bytes_backwards != 0u) ? (sh.total_dict_bytes - e1) : e0);
            if (!br.ReadRange(str_off, out_len, out_str_buf.data(), err, io_failed)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

} // namespace tzdb_detail
} // namespace tenzza
} // namespace duckdb
