// SPDX-License-Identifier: Apache-2.0
// Incremental RG column flattener, constant chunk emitters, stripe flusher, and footer writer.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"
#include "storage/tzdb_subpage.hpp"
#include <array>

namespace duckdb {
namespace tenzza {
namespace tzdb_detail {

namespace {

inline void ClearValidRange(std::vector<uint64_t> &valid_bits, uint32_t start, uint32_t count) {
    if (count == 0u) return;
    uint32_t pos = start;
    const uint32_t end = start + count;
    const uint32_t head_bit = pos & 63u;
    if (head_bit != 0u) {
        const uint32_t rem = 64u - head_bit;
        const uint32_t take = (count < rem) ? count : rem;
        const uint64_t mask = (take == 64u) ? ~0ULL : (((1ULL << take) - 1ULL) << head_bit);
        valid_bits[pos >> 6u] &= ~mask;
        pos += take;
    }
    while (pos + 64u <= end) {
        valid_bits[pos >> 6u] = 0ULL;
        pos += 64u;
    }
    if (pos < end) {
        const uint32_t tail = end - pos;
        const uint64_t mask = (1ULL << tail) - 1ULL;
        valid_bits[pos >> 6u] &= ~mask;
    }
}

inline void FillFixedValue(uint8_t *dst, uint32_t count, uint32_t eb, const uint8_t *val) {
    if (count == 0u) return;
    if (eb == 1u) {
        std::memset(dst, val[0], count);
    } else if (eb == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, val, 2u);
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * 2u, &v, 2u);
        }
    } else if (eb == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, val, 4u);
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * 4u, &v, 4u);
        }
    } else if (eb == 8u) {
        uint64_t v = 0ULL;
        std::memcpy(&v, val, 8u);
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * 8u, &v, 8u);
        }
    } else {
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * eb, val, eb);
        }
    }
}

inline bool FixedBytesEqualAll(const uint8_t *src, idx_t cnt, uint32_t eb, const uint8_t *ref) {
    if (eb == 1u) {
        const uint8_t v = ref[0];
        for (idx_t r = 0; r < cnt; ++r) {
            if (src[r] != v) return false;
        }
        return true;
    }
    if (eb == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, ref, 2u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint16_t cur = 0u;
            std::memcpy(&cur, src + static_cast<size_t>(r) * 2u, 2u);
            if (cur != v) return false;
        }
        return true;
    }
    if (eb == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, ref, 4u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint32_t cur = 0u;
            std::memcpy(&cur, src + static_cast<size_t>(r) * 4u, 4u);
            if (cur != v) return false;
        }
        return true;
    }
    if (eb == 8u) {
        uint64_t v = 0ULL;
        std::memcpy(&v, ref, 8u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint64_t cur = 0ULL;
            std::memcpy(&cur, src + static_cast<size_t>(r) * 8u, 8u);
            if (cur != v) return false;
        }
        return true;
    }
    if (eb == 16u) {
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        std::memcpy(&lo, ref, 8u);
        std::memcpy(&hi, ref + 8u, 8u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint64_t clo = 0ULL;
            uint64_t chi = 0ULL;
            std::memcpy(&clo, src + static_cast<size_t>(r) * 16u, 8u);
            std::memcpy(&chi, src + static_cast<size_t>(r) * 16u + 8u, 8u);
            if (clo != lo || chi != hi) return false;
        }
        return true;
    }
    for (idx_t r = 0; r < cnt; ++r) {
        if (std::memcmp(src + static_cast<size_t>(r) * eb, ref, eb) != 0) return false;
    }
    return true;
}

} // namespace

// Zero-GPU O(1) emitter for all-NULL or all-valid constant fixed-width RG chunks.
// Bit-exact match with GPU encoder wire format, ZoneMap, and Bloom64.
void EmitConstantFixedChunk(const FlattenedColumn &fc, const TzdbColSchema &schema,
                            uint64_t row_start, uint32_t row_count,
                            std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                            TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    if (out_subpage) std::memset(out_subpage, 0, sizeof(*out_subpage));
    out_desc.row_start = row_start;
    out_desc.row_count = row_count;
    out_desc.inner_codec = TZDB_INNER_CONSTANT;
    out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    out_desc.extra_u32_0 = 0u;
    const uint32_t eb = schema.type_width;
    out_desc.extra_u32_1 = eb;

    const bool is_signed = IsTzdbFixedSigned(schema.logical_type);
    const bool is_floating = IsTzdbFixedFloating(schema.logical_type);
    const bool is_signed_int = is_signed && !is_floating;
    out_desc.zone_map.is_floating = is_floating ? 1u : 0u;
    out_desc.zone_map.is_unsigned = (!is_signed && !is_floating && eb <= 8u) ? 1u : 0u;

    if (fc.all_null) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_desc.zone_map.null_count = static_cast<uint64_t>(row_count);
        out_desc.zone_map.distinct_count = 0ULL;
        out_desc.zone_map.bloom64 = 0ULL;
        out_desc.zone_map.has_min_max = 0u;
        if (out_agg && eb <= 8u) {
            out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
            if (is_floating) out_agg->flags |= TZDB_RG_AGG_FLAG_SUM_F64;
        }
        out_bytes.clear();
        if (out_subpage) {
            InitWholeRgSubPageEntry(row_count, 0u, TZDB_INNER_CONSTANT, *out_subpage);
        }
        return;
    }

    out_desc.validity_mode = TZDB_VAL_ALL_VALID;
    out_desc.zone_map.null_count = 0ULL;
    out_desc.zone_map.distinct_count = 1ULL;

    if (eb == 16u) {
        const uint64_t h = tzdb_hash_bytes64(fc.const_fixed_val, 16u);
        out_desc.zone_map.bloom64 = tzdb_bloom64_mask(h);
        uint64_t lo = 0ULL;
        int64_t hi = 0;
        std::memcpy(&lo, fc.const_fixed_val, 8u);
        std::memcpy(&hi, fc.const_fixed_val + 8u, 8u);
        const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
        if (hi == expected_hi) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = static_cast<int64_t>(lo);
            out_desc.zone_map.max_i64 = static_cast<int64_t>(lo);
        }
    } else {
        const uint64_t raw_u64 = LoadFixedRawU64Host(fc.const_fixed_val, eb, 0u, is_signed_int);
        out_desc.zone_map.bloom64 = tzdb_bloom64_mask(tzdb_mix64(raw_u64));
        if (is_floating) {
            double dv = 0.0;
            if (eb == 4u) {
                float fv = 0.0f;
                std::memcpy(&fv, fc.const_fixed_val, 4u);
                dv = static_cast<double>(fv);
            } else {
                std::memcpy(&dv, fc.const_fixed_val, 8u);
            }
            if (!std::isnan(dv)) {
                out_desc.zone_map.has_min_max = 1u;
                out_desc.zone_map.min_f64 = dv;
                out_desc.zone_map.max_f64 = dv;
                if (out_agg) {
                    out_agg->min_count = row_count;
                    out_agg->max_count = row_count;
                    out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
                    if (std::isfinite(dv)) {
                        const double total_f64 = dv * static_cast<double>(row_count);
                        std::memcpy(&out_agg->sum_lo, &total_f64, 8u);
                        out_agg->sum_hi = 0LL;
                        out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64);
                    }
                }
            }
        } else if (is_signed_int) {
            const int64_t sv = static_cast<int64_t>(raw_u64);
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = sv;
            out_desc.zone_map.max_i64 = sv;
            if (out_agg) {
                MulSigned64xU32To128(sv, row_count, out_agg->sum_lo, out_agg->sum_hi);
                out_agg->min_count = row_count;
                out_agg->max_count = row_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        } else {
            out_desc.zone_map.has_min_max = 1u;
            std::memcpy(&out_desc.zone_map.min_i64, &raw_u64, 8u);
            std::memcpy(&out_desc.zone_map.max_i64, &raw_u64, 8u);
            if (out_agg) {
                uint64_t lo = 0ULL, hi = 0ULL;
                MulUnsigned64xU32To128(raw_u64, row_count, lo, hi);
                out_agg->sum_lo = lo;
                out_agg->sum_hi = static_cast<int64_t>(hi);
                out_agg->min_count = row_count;
                out_agg->max_count = row_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        }
    }

    const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
    out_bytes.assign(data_bytes, 0u);
    std::memcpy(out_bytes.data(), fc.const_fixed_val, eb);
    out_desc.uncompressed_bytes = data_bytes;
    out_desc.compressed_bytes = data_bytes;
    if (out_subpage) {
        InitWholeRgSubPageEntry(row_count, data_bytes, TZDB_INNER_CONSTANT, *out_subpage);
    }
}

// Zero-GPU O(1) emitter for all-NULL or all-valid constant VARCHAR RG chunks (including all-"").
// Bit-exact match with GPU encoder wire format, ZoneMap, and Bloom64.
void EmitConstantVarcharChunk(const FlattenedColumn &fc, uint64_t row_start, uint32_t row_count,
                              std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                              TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    if (out_subpage) std::memset(out_subpage, 0, sizeof(*out_subpage));
    out_desc.row_start = row_start;
    out_desc.row_count = row_count;
    out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
    out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);

    if (fc.all_null) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_desc.extra_u32_0 = 1u;
        out_desc.extra_u32_1 = 0u;
        out_desc.zone_map.null_count = static_cast<uint64_t>(row_count);
        out_desc.zone_map.distinct_count = 0ULL;
        out_desc.zone_map.bloom64 = 0ULL;
        out_desc.zone_map.has_min_max = 0u;
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
        if (out_agg) out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
        out_bytes.clear();
        if (out_subpage) {
            InitWholeRgSubPageEntry(row_count, 0u, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        }
        return;
    }

    const uint32_t slen = static_cast<uint32_t>(fc.const_str_val.size());
    const uint8_t *sp =
        (slen > 0u) ? reinterpret_cast<const uint8_t *>(fc.const_str_val.data()) : nullptr;
    const uint64_t h = tzdb_hash_bytes64(sp, slen);
    const uint64_t p8 = tzdb_str_prefix8_be(sp, slen);

    out_desc.validity_mode = TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = 2u;
    out_desc.extra_u32_1 = slen;
    out_desc.zone_map.null_count = 0ULL;
    out_desc.zone_map.distinct_count = 1ULL;
    out_desc.zone_map.bloom64 = tzdb_bloom64_mask(h);
    out_desc.zone_map.has_min_max = 1u;
    out_desc.zone_map.min_str8 = p8;
    out_desc.zone_map.max_str8 = p8;
    if (BytesAreAllAscii(sp, slen)) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    }
    if (out_agg) {
        out_agg->min_count = row_count;
        out_agg->max_count = row_count;
        out_agg->empty_str_count = (slen == 0u) ? row_count : 0u;
        out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
    }

    TzdbInnerVarcharConstHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = row_count;
    hdr.str_len = slen;
    hdr.flags = 0u;
    hdr.reserved = 0u;

    const uint32_t data_sz = static_cast<uint32_t>(sizeof(hdr)) + slen;
    out_bytes.resize(data_sz);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    if (slen > 0u) {
        std::memcpy(out_bytes.data() + sizeof(hdr), sp, slen);
    }
    out_desc.uncompressed_bytes = data_sz;
    out_desc.compressed_bytes = data_sz;
    if (out_subpage) {
        InitWholeRgSubPageEntry(row_count, data_sz, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
    }
}

void InitFlattenedColumn(FlattenedColumn &col, const TzdbColSchema &schema,
                         uint32_t rg_target_rows) {
    col.is_varchar = (schema.logical_type == TZDB_TYPE_VARCHAR);
    col.elem_bytes = schema.type_width;
    col.reserve_rows = (rg_target_rows > 0u) ? rg_target_rows : kDefaultRgRows;
    col.materialized = false;
    col.seen_valid = false;
    col.has_null = false;
    col.all_null = false;
    col.all_constant = false;
    col.row_cursor = 0u;
    col.null_count = 0u;
    std::memset(col.const_fixed_val, 0, sizeof(col.const_fixed_val));
    col.const_str_val.clear();
    col.fixed_bytes.clear();
    col.str_offsets.clear();
    col.str_bytes.clear();
    col.valid_bits.clear();
}

void ResetFlattenedColumnKeepingCapacity(FlattenedColumn &col) {
    col.materialized = false;
    col.seen_valid = false;
    col.has_null = false;
    col.all_null = false;
    col.all_constant = false;
    col.row_cursor = 0u;
    col.null_count = 0u;
    std::memset(col.const_fixed_val, 0, sizeof(col.const_fixed_val));
    col.const_str_val.clear();
    col.fixed_bytes.clear();
    col.str_offsets.clear();
    col.str_bytes.clear();
    col.valid_bits.clear();
}

namespace {

inline void EnsureColValidBits(FlattenedColumn &col, uint32_t total_rows_needed) {
    const uint32_t need_words = (total_rows_needed + 63u) / 64u;
    if (!col.has_null) {
        col.has_null = true;
        col.valid_bits.assign(need_words, 0xFFFFFFFFFFFFFFFFULL);
    } else if (col.valid_bits.size() < need_words) {
        col.valid_bits.resize(need_words, 0xFFFFFFFFFFFFFFFFULL);
    }
}

inline void EnsureColStrBytesCap(FlattenedColumn &col, size_t need_bytes) {
    if (need_bytes > col.str_bytes.capacity()) {
        const size_t cap = col.str_bytes.capacity();
        const size_t grown = (cap == 0u)
                                 ? std::max<size_t>(need_bytes, static_cast<size_t>(65536u))
                                 : std::max<size_t>(need_bytes, cap + (cap >> 1u) + 65536u);
        col.str_bytes.reserve(grown);
    }
}

inline bool StrEqualsRef(const string_t &s, const char *ref_ptr, uint32_t ref_len) {
    const uint32_t slen = static_cast<uint32_t>(s.GetSize());
    return slen == ref_len && (slen == 0u || std::memcmp(s.GetData(), ref_ptr, slen) == 0);
}

void MaterializeFixedCol(FlattenedColumn &col, uint32_t new_total_rows) {
    if (col.materialized) return;
    col.materialized = true;
    const size_t eb = static_cast<size_t>(col.elem_bytes);
    const size_t cap_rows = std::max<size_t>(col.reserve_rows, new_total_rows);
    if (col.fixed_bytes.capacity() < cap_rows * eb) {
        col.fixed_bytes.reserve(cap_rows * eb);
    }
    col.fixed_bytes.resize(static_cast<size_t>(col.row_cursor) * eb);
    if (col.row_cursor == 0u) {
        return;
    }
    if (!col.seen_valid) {
        std::memset(col.fixed_bytes.data(), 0, static_cast<size_t>(col.row_cursor) * eb);
        EnsureColValidBits(col, new_total_rows);
        ClearValidRange(col.valid_bits, 0u, col.row_cursor);
    } else {
        FillFixedValue(col.fixed_bytes.data(), col.row_cursor, col.elem_bytes, col.const_fixed_val);
    }
}

void MaterializeVarcharCol(FlattenedColumn &col, uint32_t new_total_rows, size_t extra_bytes_hint) {
    if (col.materialized) return;
    col.materialized = true;
    const size_t cap_offs = std::max<size_t>(col.reserve_rows, new_total_rows) + 1u;
    if (col.str_offsets.capacity() < cap_offs) {
        col.str_offsets.reserve(cap_offs);
    }
    if (col.row_cursor == 0u) {
        col.str_offsets.assign_zero(1u);
        col.str_bytes.clear();
        if (extra_bytes_hint > 0u) {
            EnsureColStrBytesCap(col, extra_bytes_hint);
        }
        col.const_str_val.clear();
        return;
    }
    if (!col.seen_valid) {
        col.str_offsets.assign_zero(static_cast<size_t>(col.row_cursor) + 1u);
        col.str_bytes.clear();
        if (extra_bytes_hint > 0u) {
            EnsureColStrBytesCap(col, extra_bytes_hint);
        }
        EnsureColValidBits(col, new_total_rows);
        ClearValidRange(col.valid_bits, 0u, col.row_cursor);
        col.const_str_val.clear();
        return;
    }
    const uint32_t clen = static_cast<uint32_t>(col.const_str_val.size());
    if (clen == 0u) {
        col.str_offsets.assign_zero(static_cast<size_t>(col.row_cursor) + 1u);
        col.str_bytes.clear();
        if (extra_bytes_hint > 0u) {
            EnsureColStrBytesCap(col, extra_bytes_hint);
        }
    } else {
        const size_t prev_bytes = static_cast<size_t>(col.row_cursor) * static_cast<size_t>(clen);
        EnsureColStrBytesCap(col, prev_bytes + extra_bytes_hint);
        col.str_bytes.resize(prev_bytes);
        col.str_offsets.resize(static_cast<size_t>(col.row_cursor) + 1u);
        col.str_offsets[0] = 0u;
        const char *cptr = col.const_str_val.data();
        uint32_t bpos = 0u;
        for (uint32_t r = 0u; r < col.row_cursor; ++r) {
            std::memcpy(col.str_bytes.data() + bpos, cptr, clen);
            bpos += clen;
            col.str_offsets[r + 1u] = bpos;
        }
    }
    col.const_str_val.clear();
}

inline void GatherFixedSelectedAllValid(uint8_t *dst, const uint8_t *src, const SelectionVector *sel,
                                        idx_t cnt, uint32_t eb) {
    const sel_t *sd = sel ? sel->data() : nullptr;
    if (!sd) {
        std::memcpy(dst, src, static_cast<size_t>(cnt) * eb);
        return;
    }
    if (eb == 1u) {
        for (idx_t r = 0; r < cnt; ++r) {
            dst[r] = src[sd[r]];
        }
    } else if (eb == 2u) {
        uint16_t *d = reinterpret_cast<uint16_t *>(dst);
        const uint16_t *s = reinterpret_cast<const uint16_t *>(src);
        for (idx_t r = 0; r < cnt; ++r) {
            d[r] = s[sd[r]];
        }
    } else if (eb == 4u) {
        uint32_t *d = reinterpret_cast<uint32_t *>(dst);
        const uint32_t *s = reinterpret_cast<const uint32_t *>(src);
        for (idx_t r = 0; r < cnt; ++r) {
            d[r] = s[sd[r]];
        }
    } else if (eb == 8u) {
        uint64_t *d = reinterpret_cast<uint64_t *>(dst);
        const uint64_t *s = reinterpret_cast<const uint64_t *>(src);
        for (idx_t r = 0; r < cnt; ++r) {
            d[r] = s[sd[r]];
        }
    } else {
        for (idx_t r = 0; r < cnt; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * eb,
                        src + static_cast<size_t>(sd[r]) * eb, eb);
        }
    }
}

inline void AppendFlatNullBitsFast(FlattenedColumn &col, const ValidityMask &val, idx_t cnt,
                                   uint32_t new_total) {
    if (val.AllValid()) return;
    const uint64_t *vwords = reinterpret_cast<const uint64_t *>(val.GetData());
    if (!vwords) return;
    const idx_t n_full = cnt >> 6u;
    for (idx_t w = 0; w < n_full; ++w) {
        uint64_t inv = ~vwords[w];
        if (inv == 0ULL) continue;
        EnsureColValidBits(col, new_total);
        const uint32_t base = col.row_cursor + static_cast<uint32_t>(w << 6u);
        while (inv != 0ULL) {
            const uint32_t b = TzdbCtz64(inv);
            const uint32_t gr = base + b;
            col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
            ++col.null_count;
            inv &= (inv - 1ULL);
        }
    }
    const idx_t tail_start = n_full << 6u;
    if (tail_start < cnt) {
        const idx_t rem = cnt - tail_start;
        const uint64_t tail_mask = (1ULL << rem) - 1ULL;
        uint64_t inv = (~vwords[n_full]) & tail_mask;
        if (inv != 0ULL) {
            EnsureColValidBits(col, new_total);
            const uint32_t base = col.row_cursor + static_cast<uint32_t>(tail_start);
            while (inv != 0ULL) {
                const uint32_t b = TzdbCtz64(inv);
                const uint32_t gr = base + b;
                col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                ++col.null_count;
                inv &= (inv - 1ULL);
            }
        }
    }
}

} // namespace

void AppendFixedVectorToCol(FlattenedColumn &col, Vector &vec, idx_t cnt) {
    if (cnt == 0u) return;
    const uint32_t cnt32 = static_cast<uint32_t>(cnt);
    const uint32_t new_total = col.row_cursor + cnt32;
    const uint32_t eb = col.elem_bytes;
    const VectorType vtype = vec.GetVectorType();

    if (vtype == VectorType::FLAT_VECTOR) {
        const uint8_t *src = FlatVector::GetData<uint8_t>(vec);
        auto &val = FlatVector::Validity(vec);
        const bool all_valid = val.AllValid();
        if (!col.materialized) {
            if (all_valid) {
                if (col.row_cursor == 0u) {
                    if (FixedBytesEqualAll(src, cnt, eb, src)) {
                        std::memcpy(col.const_fixed_val, src, eb);
                        col.seen_valid = true;
                        col.row_cursor = new_total;
                        return;
                    }
                } else if (col.seen_valid &&
                           FixedBytesEqualAll(src, cnt, eb, col.const_fixed_val)) {
                    col.row_cursor = new_total;
                    return;
                }
            } else {
                const idx_t valid_cnt = val.CountValid(cnt);
                if (valid_cnt == 0u) {
                    if (!col.seen_valid) {
                        col.null_count += cnt32;
                        col.row_cursor = new_total;
                        return;
                    }
                } else if (valid_cnt == cnt) {
                    if (col.row_cursor == 0u) {
                        if (FixedBytesEqualAll(src, cnt, eb, src)) {
                            std::memcpy(col.const_fixed_val, src, eb);
                            col.seen_valid = true;
                            col.row_cursor = new_total;
                            return;
                        }
                    } else if (col.seen_valid &&
                               FixedBytesEqualAll(src, cnt, eb, col.const_fixed_val)) {
                        col.row_cursor = new_total;
                        return;
                    }
                }
            }
            MaterializeFixedCol(col, new_total);
        }

        // Direct uninitialized append avoids vector::resize() zero-initialization before memcpy.
        col.fixed_bytes.append_raw(src, static_cast<size_t>(cnt32) * eb);
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        if (!all_valid) {
            AppendFlatNullBitsFast(col, val, cnt, new_total);
        }
        col.row_cursor = new_total;
        return;
    }

    if (vtype == VectorType::CONSTANT_VECTOR) {
        if (ConstantVector::IsNull(vec)) {
            if (!col.materialized && !col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
            MaterializeFixedCol(col, new_total);
            const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
            col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
            std::memset(col.fixed_bytes.data() + old_bytes, 0, static_cast<size_t>(cnt32) * eb);
            EnsureColValidBits(col, new_total);
            ClearValidRange(col.valid_bits, col.row_cursor, cnt32);
            col.null_count += cnt32;
            col.row_cursor = new_total;
            return;
        }
        const uint8_t *src = ConstantVector::GetData<uint8_t>(vec);
        if (!col.materialized) {
            if (col.row_cursor == 0u) {
                std::memcpy(col.const_fixed_val, src, eb);
                col.seen_valid = true;
                col.row_cursor = new_total;
                return;
            }
            if (col.seen_valid && std::memcmp(col.const_fixed_val, src, eb) == 0) {
                col.row_cursor = new_total;
                return;
            }
            MaterializeFixedCol(col, new_total);
        }
        const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
        col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        FillFixedValue(col.fixed_bytes.data() + old_bytes, cnt32, eb, src);
        col.row_cursor = new_total;
        return;
    }

    // Fast path for flat-backed DICTIONARY_VECTOR (common from Parquet dictionary pages):
    // skips ToUnifiedFormat overhead and uses typed gather when all_valid.
    if (vtype == VectorType::DICTIONARY_VECTOR &&
        DictionaryVector::Child(vec).GetVectorType() == VectorType::FLAT_VECTOR &&
        col.materialized) {
        Vector &child = DictionaryVector::Child(vec);
        const auto &sel = DictionaryVector::SelVector(vec);
        const uint8_t *src = FlatVector::GetData<uint8_t>(child);
        auto &val = FlatVector::Validity(child);
        const bool all_valid = val.AllValid();
        const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
        col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        uint8_t *dst = col.fixed_bytes.data() + old_bytes;
        if (all_valid) {
            GatherFixedSelectedAllValid(dst, src, &sel, cnt, eb);
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const idx_t sidx = sel.get_index(r);
                if (!val.RowIsValid(sidx)) {
                    EnsureColValidBits(col, new_total);
                    const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                    col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                    std::memset(dst + static_cast<size_t>(r) * eb, 0, eb);
                    ++col.null_count;
                } else {
                    std::memcpy(dst + static_cast<size_t>(r) * eb,
                                src + static_cast<size_t>(sidx) * eb, eb);
                }
            }
        }
        col.row_cursor = new_total;
        return;
    }

    UnifiedVectorFormat vdata;
    vec.ToUnifiedFormat(cnt, vdata);
    const uint8_t *src = UnifiedVectorFormat::GetData<uint8_t>(vdata);
    const bool all_valid = vdata.validity.AllValid();
    if (!col.materialized) {
        bool chunk_any_valid = false;
        bool chunk_any_null = false;
        bool chunk_all_same = true;
        const uint8_t *chunk_first_ptr = nullptr;
        for (idx_t r = 0; r < cnt; ++r) {
            const idx_t sidx = vdata.sel->get_index(r);
            if (!all_valid && !vdata.validity.RowIsValid(sidx)) {
                chunk_any_null = true;
                if (chunk_any_valid) break;
            } else {
                if (chunk_any_null) {
                    chunk_any_valid = true;
                    break;
                }
                const uint8_t *vp = src + static_cast<size_t>(sidx) * eb;
                if (!chunk_any_valid) {
                    chunk_any_valid = true;
                    chunk_first_ptr = vp;
                    if (col.row_cursor > 0u &&
                        (!col.seen_valid || std::memcmp(col.const_fixed_val, vp, eb) != 0)) {
                        chunk_all_same = false;
                        break;
                    }
                } else if (std::memcmp(chunk_first_ptr, vp, eb) != 0) {
                    chunk_all_same = false;
                    break;
                }
            }
        }
        if (!chunk_any_valid) {
            if (!col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
        } else if (!chunk_any_null && chunk_all_same) {
            if (col.row_cursor == 0u) {
                std::memcpy(col.const_fixed_val, chunk_first_ptr, eb);
                col.seen_valid = true;
            }
            col.row_cursor = new_total;
            return;
        }
        MaterializeFixedCol(col, new_total);
    }

    const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
    col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
    if (col.has_null) {
        EnsureColValidBits(col, new_total);
    }
    uint8_t *dst = col.fixed_bytes.data() + old_bytes;
    if (all_valid) {
        GatherFixedSelectedAllValid(dst, src, vdata.sel, cnt, eb);
    } else {
        for (idx_t r = 0; r < cnt; ++r) {
            const idx_t sidx = vdata.sel->get_index(r);
            if (!vdata.validity.RowIsValid(sidx)) {
                EnsureColValidBits(col, new_total);
                const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                std::memset(dst + static_cast<size_t>(r) * eb, 0, eb);
                ++col.null_count;
            } else {
                std::memcpy(dst + static_cast<size_t>(r) * eb,
                            src + static_cast<size_t>(sidx) * eb, eb);
            }
        }
    }
    col.row_cursor = new_total;
}

void AppendVarcharVectorToCol(FlattenedColumn &col, Vector &vec, idx_t cnt) {
    if (cnt == 0u) return;
    const uint32_t cnt32 = static_cast<uint32_t>(cnt);
    const uint32_t new_total = col.row_cursor + cnt32;
    const VectorType vtype = vec.GetVectorType();

    if (vtype == VectorType::FLAT_VECTOR) {
        const string_t *strs = FlatVector::GetData<string_t>(vec);
        auto &val = FlatVector::Validity(vec);
        const bool all_valid = val.AllValid();
        if (!col.materialized) {
            if (all_valid) {
                if (col.row_cursor == 0u) {
                    const uint32_t rlen = static_cast<uint32_t>(strs[0].GetSize());
                    const char *rptr = strs[0].GetData();
                    if (rlen <= 0xFFFFFFE0u &&
                        static_cast<uint64_t>(new_total) * rlen <= kMaxLocalVarcharRgBytes) {
                        bool all_eq = true;
                        for (idx_t r = 1; r < cnt; ++r) {
                            if (!StrEqualsRef(strs[r], rptr, rlen)) {
                                all_eq = false;
                                break;
                            }
                        }
                        if (all_eq) {
                            if (rlen > 0u) {
                                col.const_str_val.assign(rptr, rlen);
                            }
                            col.seen_valid = true;
                            col.row_cursor = new_total;
                            return;
                        }
                    }
                } else if (col.seen_valid) {
                    const uint32_t rlen = static_cast<uint32_t>(col.const_str_val.size());
                    const char *rptr = col.const_str_val.data();
                    if (static_cast<uint64_t>(new_total) * rlen <= kMaxLocalVarcharRgBytes) {
                        bool all_eq = true;
                        for (idx_t r = 0; r < cnt; ++r) {
                            if (!StrEqualsRef(strs[r], rptr, rlen)) {
                                all_eq = false;
                                break;
                            }
                        }
                        if (all_eq) {
                            col.row_cursor = new_total;
                            return;
                        }
                    }
                }
            } else {
                bool chunk_any_valid = false;
                bool chunk_any_null = false;
                bool chunk_all_same = true;
                const char *first_ptr = nullptr;
                uint32_t first_len = 0u;
                for (idx_t r = 0; r < cnt; ++r) {
                    if (!val.RowIsValid(r)) {
                        chunk_any_null = true;
                        if (chunk_any_valid) break;
                    } else {
                        if (chunk_any_null) {
                            chunk_any_valid = true;
                            break;
                        }
                        const uint32_t slen = static_cast<uint32_t>(strs[r].GetSize());
                        const char *sptr = strs[r].GetData();
                        if (!chunk_any_valid) {
                            chunk_any_valid = true;
                            first_ptr = sptr;
                            first_len = slen;
                            if (first_len > 0xFFFFFFE0u ||
                                static_cast<uint64_t>(new_total) * first_len >
                                    kMaxLocalVarcharRgBytes) {
                                chunk_all_same = false;
                                break;
                            }
                            if (col.row_cursor > 0u &&
                                (!col.seen_valid ||
                                 !StrEqualsRef(strs[r], col.const_str_val.data(),
                                               static_cast<uint32_t>(col.const_str_val.size())))) {
                                chunk_all_same = false;
                                break;
                            }
                        } else if (!StrEqualsRef(strs[r], first_ptr, first_len)) {
                            chunk_all_same = false;
                            break;
                        }
                    }
                }
                if (!chunk_any_valid) {
                    if (!col.seen_valid) {
                        col.null_count += cnt32;
                        col.row_cursor = new_total;
                        return;
                    }
                } else if (!chunk_any_null && chunk_all_same) {
                    if (col.row_cursor == 0u) {
                        if (first_len > 0u) {
                            col.const_str_val.assign(first_ptr, first_len);
                        }
                        col.seen_valid = true;
                    }
                    col.row_cursor = new_total;
                    return;
                }
            }
        }

        size_t chunk_bytes = 0u;
        if (all_valid) {
            for (idx_t r = 0; r < cnt; ++r) {
                chunk_bytes += strs[r].GetSize();
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                if (val.RowIsValid(r)) {
                    chunk_bytes += strs[r].GetSize();
                }
            }
        }
        if (!col.materialized) {
            MaterializeVarcharCol(col, new_total, chunk_bytes);
        }
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        const size_t old_bytes = col.str_bytes.size();
        EnsureColStrBytesCap(col, old_bytes + chunk_bytes);
        col.str_bytes.resize(old_bytes + chunk_bytes);
        col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);

        uint32_t bcur = static_cast<uint32_t>(old_bytes);
        uint8_t *dst_b = col.str_bytes.empty() ? nullptr : col.str_bytes.data();
        uint32_t *dst_o = col.str_offsets.data();
        if (all_valid) {
            for (idx_t r = 0; r < cnt; ++r) {
                const uint32_t slen = static_cast<uint32_t>(strs[r].GetSize());
                if (slen > 0u) {
                    std::memcpy(dst_b + bcur, strs[r].GetData(), slen);
                    bcur += slen;
                }
                dst_o[col.row_cursor + static_cast<uint32_t>(r) + 1u] = bcur;
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                if (!val.RowIsValid(r)) {
                    EnsureColValidBits(col, new_total);
                    col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                    ++col.null_count;
                } else {
                    const uint32_t slen = static_cast<uint32_t>(strs[r].GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, strs[r].GetData(), slen);
                        bcur += slen;
                    }
                }
                dst_o[gr + 1u] = bcur;
            }
        }
        col.row_cursor = new_total;
        return;
    }

    if (vtype == VectorType::CONSTANT_VECTOR) {
        if (ConstantVector::IsNull(vec)) {
            if (!col.materialized && !col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
            if (!col.materialized) {
                MaterializeVarcharCol(col, new_total, 0u);
            }
            EnsureColValidBits(col, new_total);
            ClearValidRange(col.valid_bits, col.row_cursor, cnt32);
            const uint32_t bcur = static_cast<uint32_t>(col.str_bytes.size());
            col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);
            for (uint32_t r = 0u; r < cnt32; ++r) {
                col.str_offsets[col.row_cursor + r + 1u] = bcur;
            }
            col.null_count += cnt32;
            col.row_cursor = new_total;
            return;
        }
        const string_t &s = *ConstantVector::GetData<string_t>(vec);
        const uint32_t slen = static_cast<uint32_t>(s.GetSize());
        const char *sptr = s.GetData();
        if (!col.materialized) {
            if (col.row_cursor == 0u) {
                if (slen <= 0xFFFFFFE0u &&
                    static_cast<uint64_t>(new_total) * slen <= kMaxLocalVarcharRgBytes) {
                    if (slen > 0u) {
                        col.const_str_val.assign(sptr, slen);
                    }
                    col.seen_valid = true;
                    col.row_cursor = new_total;
                    return;
                }
            } else if (col.seen_valid && slen == col.const_str_val.size() &&
                       (slen == 0u || std::memcmp(sptr, col.const_str_val.data(), slen) == 0) &&
                       static_cast<uint64_t>(new_total) * slen <= kMaxLocalVarcharRgBytes) {
                col.row_cursor = new_total;
                return;
            }
            MaterializeVarcharCol(col, new_total, static_cast<size_t>(cnt32) * slen);
        }
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        const size_t old_bytes = col.str_bytes.size();
        const size_t add_bytes = static_cast<size_t>(cnt32) * slen;
        if (add_bytes > 0u) {
            EnsureColStrBytesCap(col, old_bytes + add_bytes);
            col.str_bytes.resize(old_bytes + add_bytes);
        }
        col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);
        uint32_t bcur = static_cast<uint32_t>(old_bytes);
        for (uint32_t r = 0u; r < cnt32; ++r) {
            if (slen > 0u) {
                std::memcpy(col.str_bytes.data() + bcur, sptr, slen);
                bcur += slen;
            }
            col.str_offsets[col.row_cursor + r + 1u] = bcur;
        }
        col.row_cursor = new_total;
        return;
    }

    // Fast path for flat-backed DICTIONARY_VECTOR VARCHAR (avoids ToUnifiedFormat & validity checks
    // on the common all-valid materialized dictionary path).
    if (vtype == VectorType::DICTIONARY_VECTOR &&
        DictionaryVector::Child(vec).GetVectorType() == VectorType::FLAT_VECTOR &&
        col.materialized) {
        Vector &child = DictionaryVector::Child(vec);
        const auto &sel = DictionaryVector::SelVector(vec);
        const sel_t *sd = sel.data();
        const string_t *strs = FlatVector::GetData<string_t>(child);
        auto &val = FlatVector::Validity(child);
        const bool all_valid = val.AllValid();
        size_t chunk_bytes = 0u;
        if (all_valid) {
            if (sd) {
                for (idx_t r = 0; r < cnt; ++r) {
                    chunk_bytes += strs[sd[r]].GetSize();
                }
            } else {
                for (idx_t r = 0; r < cnt; ++r) {
                    chunk_bytes += strs[r].GetSize();
                }
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const idx_t sidx = sd ? static_cast<idx_t>(sd[r]) : r;
                if (val.RowIsValid(sidx)) chunk_bytes += strs[sidx].GetSize();
            }
        }
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        const size_t old_bytes = col.str_bytes.size();
        EnsureColStrBytesCap(col, old_bytes + chunk_bytes);
        col.str_bytes.resize(old_bytes + chunk_bytes);
        col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);

        uint32_t bcur = static_cast<uint32_t>(old_bytes);
        uint8_t *dst_b = col.str_bytes.empty() ? nullptr : col.str_bytes.data();
        uint32_t *dst_o = col.str_offsets.data() + col.row_cursor + 1u;
        if (all_valid) {
            if (sd) {
                for (idx_t r = 0; r < cnt; ++r) {
                    const string_t &s = strs[sd[r]];
                    const uint32_t slen = static_cast<uint32_t>(s.GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, s.GetData(), slen);
                        bcur += slen;
                    }
                    dst_o[r] = bcur;
                }
            } else {
                for (idx_t r = 0; r < cnt; ++r) {
                    const string_t &s = strs[r];
                    const uint32_t slen = static_cast<uint32_t>(s.GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, s.GetData(), slen);
                        bcur += slen;
                    }
                    dst_o[r] = bcur;
                }
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                const idx_t sidx = sd ? static_cast<idx_t>(sd[r]) : r;
                if (!val.RowIsValid(sidx)) {
                    EnsureColValidBits(col, new_total);
                    col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                    ++col.null_count;
                } else {
                    const uint32_t slen = static_cast<uint32_t>(strs[sidx].GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, strs[sidx].GetData(), slen);
                        bcur += slen;
                    }
                }
                dst_o[r] = bcur;
            }
        }
        col.row_cursor = new_total;
        return;
    }

    UnifiedVectorFormat vdata;
    vec.ToUnifiedFormat(cnt, vdata);
    const string_t *strs = UnifiedVectorFormat::GetData<string_t>(vdata);
    const bool all_valid = vdata.validity.AllValid();
    if (!col.materialized) {
        bool chunk_any_valid = false;
        bool chunk_any_null = false;
        bool chunk_all_same = true;
        const char *first_ptr = nullptr;
        uint32_t first_len = 0u;
        for (idx_t r = 0; r < cnt; ++r) {
            const idx_t sidx = vdata.sel->get_index(r);
            if (!all_valid && !vdata.validity.RowIsValid(sidx)) {
                chunk_any_null = true;
                if (chunk_any_valid) break;
            } else {
                if (chunk_any_null) {
                    chunk_any_valid = true;
                    break;
                }
                const uint32_t slen = static_cast<uint32_t>(strs[sidx].GetSize());
                const char *sptr = strs[sidx].GetData();
                if (!chunk_any_valid) {
                    chunk_any_valid = true;
                    first_ptr = sptr;
                    first_len = slen;
                    if (first_len > 0xFFFFFFE0u ||
                        static_cast<uint64_t>(new_total) * first_len > kMaxLocalVarcharRgBytes) {
                        chunk_all_same = false;
                        break;
                    }
                    if (col.row_cursor > 0u &&
                        (!col.seen_valid ||
                         !StrEqualsRef(strs[sidx], col.const_str_val.data(),
                                       static_cast<uint32_t>(col.const_str_val.size())))) {
                        chunk_all_same = false;
                        break;
                    }
                } else if (!StrEqualsRef(strs[sidx], first_ptr, first_len)) {
                    chunk_all_same = false;
                    break;
                }
            }
        }
        if (!chunk_any_valid) {
            if (!col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
        } else if (!chunk_any_null && chunk_all_same) {
            if (col.row_cursor == 0u) {
                if (first_len > 0u) {
                    col.const_str_val.assign(first_ptr, first_len);
                }
                col.seen_valid = true;
            }
            col.row_cursor = new_total;
            return;
        }
    }

    size_t chunk_bytes = 0u;
    for (idx_t r = 0; r < cnt; ++r) {
        const idx_t sidx = vdata.sel->get_index(r);
        if (all_valid || vdata.validity.RowIsValid(sidx)) {
            chunk_bytes += strs[sidx].GetSize();
        }
    }
    if (!col.materialized) {
        MaterializeVarcharCol(col, new_total, chunk_bytes);
    }
    if (col.has_null) {
        EnsureColValidBits(col, new_total);
    }
    const size_t old_bytes = col.str_bytes.size();
    EnsureColStrBytesCap(col, old_bytes + chunk_bytes);
    col.str_bytes.resize(old_bytes + chunk_bytes);
    col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);

    uint32_t bcur = static_cast<uint32_t>(old_bytes);
    uint8_t *dst_b = col.str_bytes.empty() ? nullptr : col.str_bytes.data();
    uint32_t *dst_o = col.str_offsets.data();
    if (all_valid) {
        for (idx_t r = 0; r < cnt; ++r) {
            const string_t &s = strs[vdata.sel->get_index(r)];
            const uint32_t slen = static_cast<uint32_t>(s.GetSize());
            if (slen > 0u) {
                std::memcpy(dst_b + bcur, s.GetData(), slen);
                bcur += slen;
            }
            dst_o[col.row_cursor + static_cast<uint32_t>(r) + 1u] = bcur;
        }
    } else {
        for (idx_t r = 0; r < cnt; ++r) {
            const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
            const idx_t sidx = vdata.sel->get_index(r);
            if (!vdata.validity.RowIsValid(sidx)) {
                EnsureColValidBits(col, new_total);
                col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                ++col.null_count;
            } else {
                const uint32_t slen = static_cast<uint32_t>(strs[sidx].GetSize());
                if (slen > 0u) {
                    std::memcpy(dst_b + bcur, strs[sidx].GetData(), slen);
                    bcur += slen;
                }
            }
            dst_o[gr + 1u] = bcur;
        }
    }
    col.row_cursor = new_total;
}

void FinalizeFlattenedColumn(FlattenedColumn &col) {
    if (col.row_cursor == 0u) return;
    if (!col.materialized) {
        if (!col.seen_valid) {
            col.all_null = true;
            col.has_null = true;
        } else {
            col.all_constant = true;
            col.has_null = false;
        }
        return;
    }
    if (col.null_count == col.row_cursor) {
        col.all_null = true;
        col.has_null = true;
        return;
    }
    if (col.has_null) {
        const uint32_t vwords = (col.row_cursor + 63u) / 64u;
        col.valid_bits.resize(vwords);
        const uint32_t tail = col.row_cursor & 63u;
        if (tail != 0u && vwords > 0u) {
            col.valid_bits[vwords - 1u] &= (1ULL << tail) - 1ULL;
        }
    }
}

// ============================================================================
// Stripe Column-Contiguous Flush, Footer Serialization & Superblock
// ============================================================================

namespace {

struct PendingSubPageV2Meta {
    std::vector<std::array<TzdbSubPageStatsEntry, TZDB_SUBPAGES_PER_RG>> chunk_stats;
    std::vector<std::array<TzdbSubPageResetEntry, TZDB_SUBPAGES_PER_RG>> chunk_resets;
    std::vector<uint8_t> chunk_has_resets;
};

struct PendingSubPageV2Registry {
    std::mutex mu;
    std::unordered_map<int, PendingSubPageV2Meta> by_fd;
};

PendingSubPageV2Registry &GetPendingSubPageV2Registry() {
    static PendingSubPageV2Registry *reg = new PendingSubPageV2Registry();
    return *reg;
}

} // namespace

// Flushes one stripe column-contiguously to `fd` using up to 16 parallel pwrite threads.
bool FlushStripeToFile(int fd, ActiveStripeBuffer &stripe, uint64_t &file_cursor,
                       std::vector<TzdbStripeDesc> &all_stripes,
                       std::vector<TzdbChunkDesc> &all_chunks,
                       std::vector<TzdbRgAggStats> &all_agg_stats, bool emit_agg_stats,
                       std::string &err, std::vector<TzdbRgSkipIndexData> *all_skip_idx,
                       bool emit_skip_index, std::vector<TzdbRgSubPageEntry> *all_subpages,
                       bool emit_subpage_index) {
    if (stripe.num_rgs == 0u) {
        return true;
    }
    const uint32_t num_cols = static_cast<uint32_t>(stripe.col_chunks.size());
    const uint64_t stripe_start = tzdb_align_up_u64(file_cursor, TZDB_BLOCK_ALIGN);
    uint64_t cur = stripe_start;

    struct ColWritePlan {
        uint32_t col_idx;
        uint64_t base_offset;
        uint64_t total_bytes;
    };
    std::vector<ColWritePlan> write_plans(num_cols);

    const uint32_t first_chunk_idx = static_cast<uint32_t>(all_chunks.size());

    // Sub-Page v2: compute compact per-sub-page stats & 16-way reset points (and reframe
    // DELTA_FOR_BP / ZigZag BYTE_SPLIT under the <= +2% per-RG gate) BEFORE offset layout.
    std::vector<std::array<TzdbSubPageStatsEntry, TZDB_SUBPAGES_PER_RG>> stripe_sp_stats;
    std::vector<std::array<TzdbSubPageResetEntry, TZDB_SUBPAGES_PER_RG>> stripe_sp_resets;
    std::vector<uint8_t> stripe_sp_has_resets;
    if (emit_subpage_index && all_subpages != nullptr) {
        const size_t total_sc = static_cast<size_t>(num_cols) * stripe.num_rgs;
        stripe_sp_stats.resize(total_sc);
        stripe_sp_resets.resize(total_sc);
        stripe_sp_has_resets.assign(total_sc, 0u);

        auto process_col = [&](size_t c, bool ref_pass) {
            for (uint32_t r = 0u; r < stripe.num_rgs; ++r) {
                EncodedChunkItem &item = stripe.col_chunks[c][r];
                const bool is_ref =
                    (item.desc.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                     item.desc.inner_codec == TZDB_INNER_VARCHAR_REF_MASK);
                if (is_ref != ref_pass) continue;
                const TzdbChunkDesc *ref_d = nullptr;
                const std::vector<uint8_t> *ref_b = nullptr;
                if (item.desc.inner_codec == TZDB_INNER_FIXED_REF_DELTA &&
                    item.desc.extra_u32_0 < c) {
                    const EncodedChunkItem &rc = stripe.col_chunks[item.desc.extra_u32_0][r];
                    ref_d = &rc.desc;
                    ref_b = &rc.bytes;
                }
                const size_t idx = c * stripe.num_rgs + r;
                bool hr = false;
                ReframeAndComputeChunkSubPageV2(item.desc, item.bytes, item.subpage, ref_d, ref_b,
                                                stripe_sp_stats[idx].data(),
                                                stripe_sp_resets[idx].data(), hr);
                stripe_sp_has_resets[idx] = hr ? 1u : 0u;
            }
        };
        if (num_cols >= 4u) {
            TzdbDecompPool().ParallelFor(num_cols, [&](size_t c) { process_col(c, false); });
            TzdbDecompPool().ParallelFor(num_cols, [&](size_t c) { process_col(c, true); });
        } else {
            for (size_t c = 0u; c < num_cols; ++c) process_col(c, false);
            for (size_t c = 0u; c < num_cols; ++c) process_col(c, true);
        }

        PendingSubPageV2Registry &reg = GetPendingSubPageV2Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        if (first_chunk_idx == 0u) reg.by_fd.erase(fd);
        PendingSubPageV2Meta &pm = reg.by_fd[fd];
        pm.chunk_stats.reserve(pm.chunk_stats.size() + total_sc);
        pm.chunk_resets.reserve(pm.chunk_resets.size() + total_sc);
        pm.chunk_has_resets.reserve(pm.chunk_has_resets.size() + total_sc);
        pm.chunk_stats.insert(pm.chunk_stats.end(), stripe_sp_stats.begin(), stripe_sp_stats.end());
        pm.chunk_resets.insert(pm.chunk_resets.end(), stripe_sp_resets.begin(), stripe_sp_resets.end());
        pm.chunk_has_resets.insert(pm.chunk_has_resets.end(), stripe_sp_has_resets.begin(),
                                   stripe_sp_has_resets.end());
    } else if (first_chunk_idx == 0u) {
        PendingSubPageV2Registry &reg = GetPendingSubPageV2Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.by_fd.erase(fd);
    }
    all_chunks.reserve(all_chunks.size() + static_cast<size_t>(num_cols) * stripe.num_rgs);
    if (emit_agg_stats) {
        all_agg_stats.reserve(all_agg_stats.size() +
                              static_cast<size_t>(num_cols) * stripe.num_rgs);
    }
    if (emit_skip_index && all_skip_idx != nullptr) {
        all_skip_idx->reserve(all_skip_idx->size() +
                              static_cast<size_t>(num_cols) * stripe.num_rgs);
    }
    if (emit_subpage_index && all_subpages != nullptr) {
        all_subpages->reserve(all_subpages->size() +
                              static_cast<size_t>(num_cols) * stripe.num_rgs);
    }

    for (uint32_t c = 0u; c < num_cols; ++c) {
        cur = tzdb_align_up_u64(cur, TZDB_BLOCK_ALIGN);
        write_plans[c].col_idx = c;
        write_plans[c].base_offset = cur;
        uint64_t col_bytes = 0ULL;
        for (uint32_t r = 0u; r < stripe.num_rgs; ++r) {
            EncodedChunkItem &item = stripe.col_chunks[c][r];
            item.desc.stripe_idx = stripe.stripe_idx;
            item.desc.col_idx = c;
            item.desc.rg_idx = stripe.first_rg_idx + r;
            item.desc.file_offset = cur;
            cur += item.desc.compressed_bytes;
            col_bytes += item.desc.compressed_bytes;
            all_chunks.push_back(item.desc);
            if (emit_agg_stats) {
                all_agg_stats.push_back(item.agg);
            }
            if (emit_skip_index && all_skip_idx != nullptr) {
                all_skip_idx->push_back(std::move(item.skip_idx));
            }
            if (emit_subpage_index && all_subpages != nullptr) {
                all_subpages->push_back(item.subpage);
            }
        }
        write_plans[c].total_bytes = col_bytes;
    }

    const uint64_t stripe_end = tzdb_align_up_u64(cur, TZDB_BLOCK_ALIGN);

    // Parallel column writes via pwrite (each column writes a disjoint 4 KiB-aligned byte range).
    size_t non_empty_cols = 0u;
    for (uint32_t c = 0u; c < num_cols; ++c) {
        if (write_plans[c].total_bytes > 0ULL) {
            ++non_empty_cols;
        }
    }
    const size_t max_pw = std::min<size_t>(
        4u, std::min<size_t>(kMaxPwriteThreads, GetEffectiveCpuBudget()));
    const size_t n_threads = std::min<size_t>(
        max_pw, std::min<size_t>(static_cast<size_t>(num_cols), non_empty_cols));
    std::atomic<uint32_t> next_col(0u);
    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;

    auto write_worker = [&]() {
        RawPodBuf<uint8_t> &stage = GetThreadLocalZstdCtx().write_stage_buf;
        for (;;) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t c = next_col.fetch_add(1u, std::memory_order_relaxed);
            if (c >= num_cols) return;
            const ColWritePlan &wp = write_plans[c];
            if (wp.total_bytes == 0ULL) continue;

            // Coalesce into <= 8 MiB contiguous pwrite buffers to minimize syscall overhead.
            const uint32_t num_rgs = stripe.num_rgs;
            uint64_t dst_off = wp.base_offset;
            size_t stage_used = 0u;
            static const size_t kStageFlushBytes = 8u * 1024u * 1024u;
            stage.resize_uninit(
                static_cast<size_t>(std::min<uint64_t>(wp.total_bytes, kStageFlushBytes)));

            for (uint32_t r = 0u; r < num_rgs; ++r) {
                const std::vector<uint8_t> &cb = stripe.col_chunks[c][r].bytes;
                if (cb.empty()) continue;
                if (cb.size() >= kStageFlushBytes) {
                    if (stage_used > 0u) {
                        std::string lerr;
                        if (!PwriteAll(fd, stage.data(), stage_used, dst_off, lerr)) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = lerr;
                            }
                            return;
                        }
                        dst_off += stage_used;
                        stage_used = 0u;
                    }
                    std::string lerr;
                    if (!PwriteAll(fd, cb.data(), cb.size(), dst_off, lerr)) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = lerr;
                        }
                        return;
                    }
                    dst_off += cb.size();
                } else {
                    if (stage_used + cb.size() > stage.size()) {
                        std::string lerr;
                        if (!PwriteAll(fd, stage.data(), stage_used, dst_off, lerr)) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = lerr;
                            }
                            return;
                        }
                        dst_off += stage_used;
                        stage_used = 0u;
                        if (cb.size() > stage.size()) {
                            stage.resize(cb.size());
                        }
                    }
                    std::memcpy(stage.data() + stage_used, cb.data(), cb.size());
                    stage_used += cb.size();
                }
            }
            if (stage_used > 0u) {
                std::string lerr;
                if (!PwriteAll(fd, stage.data(), stage_used, dst_off, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            }
        }
    };

    if (n_threads > 0u) {
        if (n_threads == 1u) {
            write_worker();
        } else {
            TzdbIoPool().ParallelFor(n_threads, [&](size_t) { write_worker(); });
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }

    // Zero-pad alignment gap at end of stripe so O_DIRECT reads never hit sparse tail issues.
    if (stripe_end > cur) {
        const size_t pad = static_cast<size_t>(stripe_end - cur);
        std::vector<uint8_t> zeros(pad, 0u);
        if (!PwriteAll(fd, zeros.data(), pad, cur, err)) {
            return false;
        }
    }

#if defined(__linux__)
    // Start asynchronous NVMe writeback for this finished stripe while next stripe encodes.
    (void)::sync_file_range(fd, static_cast<off64_t>(stripe_start),
                            static_cast<off64_t>(stripe_end - stripe_start),
                            SYNC_FILE_RANGE_WRITE);
#endif

    TzdbStripeDesc sd;
    std::memset(&sd, 0, sizeof(sd));
    sd.row_start = stripe.row_start;
    sd.stripe_file_offset = stripe_start;
    sd.stripe_bytes = stripe_end - stripe_start;
    sd.row_count = stripe.row_count;
    sd.first_chunk_idx = first_chunk_idx;
    sd.num_rgs_in_stripe = stripe.num_rgs;
    all_stripes.push_back(sd);

    file_cursor = stripe_end;
    // Free compressed chunk payload memory immediately after flush.
    stripe.col_chunks.clear();
    stripe.total_compressed_bytes = 0ULL;
    stripe.num_rgs = 0u;
    stripe.row_count = 0u;
    return true;
}

bool SerializeAndWriteFooter(int fd, uint64_t meta_start_offset,
                             const std::vector<TzdbColSchema> &col_schemas,
                             const std::vector<TzdbStripeDesc> &stripes,
                             const std::vector<TzdbChunkDesc> &chunks,
                             const std::vector<TzdbRgAggStats> &agg_stats, uint64_t total_rows,
                             uint32_t outer_codec_pref, uint64_t &out_footer_offset,
                             uint8_t &out_footer_codec, uint64_t &out_footer_comp_bytes,
                             uint64_t &out_footer_uncomp_bytes, std::string &err,
                             const std::vector<TzdbRgSkipIndexData> *skip_idx,
                             const std::vector<TzdbRgSubPageEntry> *subpages) {
    const uint32_t num_cols = static_cast<uint32_t>(col_schemas.size());
    const uint32_t num_stripes = static_cast<uint32_t>(stripes.size());
    uint64_t total_rgs_64 = 0ULL;
    for (size_t s = 0u; s < stripes.size(); ++s) {
        total_rgs_64 += stripes[s].num_rgs_in_stripe;
    }
    if (total_rgs_64 > 0xFFFFFFFFULL ||
        static_cast<uint64_t>(num_cols) * total_rgs_64 != static_cast<uint64_t>(chunks.size())) {
        err = "SerializeAndWriteFooter: chunk count does not equal num_cols * total_rgs";
        return false;
    }
    const uint32_t total_rgs = static_cast<uint32_t>(total_rgs_64);
    const bool has_agg = (!chunks.empty() && agg_stats.size() == chunks.size());
    const bool has_skip = (skip_idx != nullptr && skip_idx->size() == chunks.size());
    const bool has_subpage = (subpages != nullptr && subpages->size() == chunks.size());

    // Retrieve any staged Sub-Page v2 stats & reset points collected during FlushStripeToFile.
    PendingSubPageV2Meta pending_sp_v2;
    bool has_sp_stats = false;
    {
        PendingSubPageV2Registry &reg = GetPendingSubPageV2Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        std::unordered_map<int, PendingSubPageV2Meta>::iterator pit = reg.by_fd.find(fd);
        if (pit != reg.by_fd.end()) {
            if (has_subpage && total_rgs > 0u && pit->second.chunk_stats.size() == chunks.size()) {
                pending_sp_v2 = std::move(pit->second);
                has_sp_stats = true;
            }
            reg.by_fd.erase(pit);
        }
    }

    const uint64_t col_chunks_raw_bytes =
        static_cast<uint64_t>(total_rgs) * sizeof(TzdbChunkDesc);
    const uint64_t col_agg_raw_bytes =
        has_agg ? (static_cast<uint64_t>(total_rgs) * sizeof(TzdbRgAggStats)) : 0ULL;
    const uint64_t col_subpage_raw_bytes =
        has_subpage ? (static_cast<uint64_t>(total_rgs) * sizeof(TzdbRgSubPageEntry)) : 0ULL;
    if (col_chunks_raw_bytes > 0xFFFFFFFFULL || col_agg_raw_bytes > 0xFFFFFFFFULL ||
        col_subpage_raw_bytes > 0xFFFFFFFFULL) {
        err = "SerializeAndWriteFooter: per-column metadata blob exceeds 32-bit size limit";
        return false;
    }

    // Transpose chunk descriptors (and optional RG agg stats) once at write time into
    // column-major RG order so cold readers load only queried columns with zero transpose.
    std::vector<std::vector<TzdbChunkDesc>> col_chunks(num_cols);
    std::vector<std::vector<TzdbRgAggStats>> col_aggs;
    std::vector<std::vector<TzdbRgSkipIndexData>> col_skips;
    std::vector<std::vector<TzdbRgSubPageEntry>> col_subpages;
    std::vector<std::vector<TzdbSubPageStatsEntry>> col_sp_stats;
    std::vector<std::vector<TzdbSubPageResetEntry>> col_sp_resets;
    std::vector<uint8_t> col_has_sp_resets(num_cols, 0u);
    if (has_agg) {
        col_aggs.resize(num_cols);
    }
    if (has_skip) {
        col_skips.resize(num_cols);
    }
    if (has_subpage) {
        col_subpages.resize(num_cols);
    }
    if (has_sp_stats) {
        col_sp_stats.resize(num_cols);
        col_sp_resets.resize(num_cols);
    }
    for (uint32_t c = 0u; c < num_cols; ++c) {
        col_chunks[c].resize(total_rgs);
        if (has_agg) {
            col_aggs[c].resize(total_rgs);
        }
        if (has_skip) {
            col_skips[c].resize(total_rgs);
        }
        if (has_subpage) {
            col_subpages[c].resize(total_rgs);
        }
        if (has_sp_stats) {
            col_sp_stats[c].resize(static_cast<size_t>(total_rgs) * TZDB_SUBPAGES_PER_RG);
            col_sp_resets[c].resize(static_cast<size_t>(total_rgs) * TZDB_SUBPAGES_PER_RG);
        }
    }
    std::vector<uint64_t> col_comp_bytes(num_cols, 0ULL);
    std::vector<uint8_t> col_has_ref(num_cols, 0u);
    std::vector<uint32_t> rg_row_counts(total_rgs, 0u);

    uint32_t rg_base = 0u;
    for (size_t s = 0u; s < stripes.size(); ++s) {
        const TzdbStripeDesc &sd = stripes[s];
        const uint64_t expected_end =
            static_cast<uint64_t>(sd.first_chunk_idx) +
            static_cast<uint64_t>(num_cols) * static_cast<uint64_t>(sd.num_rgs_in_stripe);
        if (expected_end > chunks.size()) {
            err = "SerializeAndWriteFooter: stripe chunk index range out of bounds";
            return false;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            for (uint32_t r = 0u; r < sd.num_rgs_in_stripe; ++r) {
                const uint32_t raw_idx = sd.first_chunk_idx + c * sd.num_rgs_in_stripe + r;
                const uint32_t global_rg = rg_base + r;
                const TzdbChunkDesc &cd = chunks[raw_idx];
                col_chunks[c][global_rg] = cd;
                col_comp_bytes[c] += static_cast<uint64_t>(cd.compressed_bytes);
                if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                    cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                    col_has_ref[c] = 1u;
                }
                if (c == 0u) {
                    rg_row_counts[global_rg] = cd.row_count;
                }
                if (has_agg) {
                    col_aggs[c][global_rg] = agg_stats[raw_idx];
                }
                if (has_skip) {
                    col_skips[c][global_rg] = (*skip_idx)[raw_idx];
                }
                if (has_subpage) {
                    col_subpages[c][global_rg] = (*subpages)[raw_idx];
                }
                if (has_sp_stats) {
                    const size_t dst_base = static_cast<size_t>(global_rg) * TZDB_SUBPAGES_PER_RG;
                    std::memcpy(col_sp_stats[c].data() + dst_base,
                                pending_sp_v2.chunk_stats[raw_idx].data(),
                                sizeof(TzdbSubPageStatsEntry) * TZDB_SUBPAGES_PER_RG);
                    std::memcpy(col_sp_resets[c].data() + dst_base,
                                pending_sp_v2.chunk_resets[raw_idx].data(),
                                sizeof(TzdbSubPageResetEntry) * TZDB_SUBPAGES_PER_RG);
                    if (pending_sp_v2.chunk_has_resets[raw_idx] != 0u) {
                        col_has_sp_resets[c] = 1u;
                    }
                }
            }
        }
        rg_base += sd.num_rgs_in_stripe;
    }

    // Compress each column's metadata blob independently with fast LZ4_RAW (or raw NONE when
    // uncompressed output is explicitly requested) so lazy per-column loads decompress in ~25 us
    // with zero Zstd context init and zero GPU library dependency.
    const uint32_t meta_codec_pref =
        (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE) ? TENZZA_TZDB_OUTER_PREF_NONE
                                                        : TENZZA_TZDB_OUTER_PREF_LZ4_RAW;
    std::vector<std::vector<uint8_t>> chunk_blobs(num_cols);
    std::vector<uint8_t> chunk_blob_codecs(num_cols, static_cast<uint8_t>(TENZZA_CODEC_NONE));
    std::vector<std::vector<uint8_t>> agg_blobs;
    std::vector<uint8_t> agg_blob_codecs;
    if (has_agg) {
        agg_blobs.resize(num_cols);
        agg_blob_codecs.assign(num_cols, static_cast<uint8_t>(TENZZA_CODEC_NONE));
    }
    std::vector<TzdbColSkipIndexEntry> col_skip_entries;
    std::vector<std::vector<uint8_t>> skip_bloom_blobs;
    std::vector<std::vector<uint8_t>> skip_trigram_blobs;
    if (has_skip) {
        col_skip_entries.resize(num_cols);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            std::memset(&col_skip_entries[c], 0, sizeof(TzdbColSkipIndexEntry));
        }
        skip_bloom_blobs.resize(num_cols);
        skip_trigram_blobs.resize(num_cols);
    }
    std::vector<TzdbSubPageColDirEntry> col_subpage_dirs;
    std::vector<std::vector<uint8_t>> subpage_blobs;
    if (has_subpage) {
        col_subpage_dirs.resize(num_cols);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            std::memset(&col_subpage_dirs[c], 0, sizeof(TzdbSubPageColDirEntry));
            col_subpage_dirs[c].num_rgs = total_rgs;
            col_subpage_dirs[c].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        }
        subpage_blobs.resize(num_cols);
    }
    std::vector<TzdbSubPageStatsColDirEntry> col_sp_stats_dirs;
    std::vector<std::vector<uint8_t>> sp_stats_blobs;
    std::vector<std::vector<uint8_t>> sp_resets_blobs;
    if (has_sp_stats) {
        col_sp_stats_dirs.resize(num_cols);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            std::memset(&col_sp_stats_dirs[c], 0, sizeof(TzdbSubPageStatsColDirEntry));
            col_sp_stats_dirs[c].num_rgs = total_rgs;
        }
        sp_stats_blobs.resize(num_cols);
        sp_resets_blobs.resize(num_cols);
    }

    if (total_rgs > 0u && num_cols > 0u) {
        std::atomic<bool> skip_failed(false);
        std::mutex skip_err_mu;
        std::string skip_first_err;
        auto compress_col_meta = [&](size_t c) {
            const uint32_t raw_c_len = static_cast<uint32_t>(col_chunks_raw_bytes);
            const uint8_t *raw_c_ptr = reinterpret_cast<const uint8_t *>(col_chunks[c].data());
            std::vector<uint32_t> sub_ends(1u, raw_c_len);
            CompressOuterSubstreamsCpu(raw_c_ptr, raw_c_len, sub_ends, meta_codec_pref,
                                       chunk_blobs[c], chunk_blob_codecs[c]);
            if (has_agg) {
                const uint32_t raw_a_len = static_cast<uint32_t>(col_agg_raw_bytes);
                const uint8_t *raw_a_ptr = reinterpret_cast<const uint8_t *>(col_aggs[c].data());
                std::vector<uint32_t> agg_ends(1u, raw_a_len);
                CompressOuterSubstreamsCpu(raw_a_ptr, raw_a_len, agg_ends, meta_codec_pref,
                                           agg_blobs[c], agg_blob_codecs[c]);
            }
            if (has_skip && !skip_failed.load(std::memory_order_acquire)) {
                std::string lerr;
                const bool is_vc = (col_schemas[c].logical_type == TZDB_TYPE_VARCHAR);
                if (!SerializeColumnSkipIndexBlobs(col_skips[c], is_vc, meta_codec_pref,
                                                   col_skip_entries[c], skip_bloom_blobs[c],
                                                   skip_trigram_blobs[c], lerr)) {
                    if (!skip_failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(skip_err_mu);
                        skip_first_err = lerr;
                    }
                }
            }
            if (has_subpage && !skip_failed.load(std::memory_order_acquire)) {
                std::string lerr;
                if (!SerializeColumnSubPageBlob(col_subpages[c], meta_codec_pref,
                                                col_subpage_dirs[c], subpage_blobs[c], lerr)) {
                    if (!skip_failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(skip_err_mu);
                        skip_first_err = lerr;
                    }
                }
            }
            if (has_sp_stats && !skip_failed.load(std::memory_order_acquire)) {
                std::string lerr;
                if (!SerializeColumnSubPageStatsBlobs(
                        col_sp_stats[c], col_sp_resets[c], col_has_sp_resets[c] != 0u, total_rgs,
                        meta_codec_pref, col_sp_stats_dirs[c], sp_stats_blobs[c],
                        sp_resets_blobs[c], lerr)) {
                    if (!skip_failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(skip_err_mu);
                        skip_first_err = lerr;
                    }
                }
            }
        };
        if (num_cols >= 8u && total_rgs >= 16u) {
            TzdbDecompPool().ParallelFor(num_cols, compress_col_meta);
        } else {
            for (size_t c = 0u; c < num_cols; ++c) {
                compress_col_meta(c);
            }
        }
        if (skip_failed.load(std::memory_order_acquire)) {
            err = skip_first_err;
            return false;
        }
    }

    // Write per-column metadata blobs contiguously starting at meta_start_offset, zero-padded to
    // the 4 KiB-aligned Base Footer offset.
    std::vector<TzdbColFooterEntry> col_entries(num_cols);
    uint64_t cur = meta_start_offset;
    for (uint32_t c = 0u; c < num_cols; ++c) {
        TzdbColFooterEntry &ce = col_entries[c];
        std::memset(&ce, 0, sizeof(ce));
        ce.col_compressed_bytes = col_comp_bytes[c];
        ce.num_rgs = total_rgs;
        ce.col_has_ref_chunks = col_has_ref[c];
        ce.chunks_outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        ce.agg_outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);

        if (total_rgs > 0u) {
            cur = tzdb_align_up_u64(cur, 8u);
            if (chunk_blobs[c].size() > 0xFFFFFFFFULL) {
                err = "SerializeAndWriteFooter: compressed column chunk blob exceeds 32-bit size";
                return false;
            }
            ce.chunks_file_offset = cur;
            ce.chunks_compressed_bytes = static_cast<uint32_t>(chunk_blobs[c].size());
            ce.chunks_uncompressed_bytes = static_cast<uint32_t>(col_chunks_raw_bytes);
            ce.chunks_outer_codec = chunk_blob_codecs[c];
            cur += chunk_blobs[c].size();

            if (has_agg) {
                cur = tzdb_align_up_u64(cur, 8u);
                if (agg_blobs[c].size() > 0xFFFFFFFFULL) {
                    err = "SerializeAndWriteFooter: compressed column agg blob exceeds 32-bit size";
                    return false;
                }
                ce.agg_file_offset = cur;
                ce.agg_compressed_bytes = static_cast<uint32_t>(agg_blobs[c].size());
                ce.agg_uncompressed_bytes = static_cast<uint32_t>(col_agg_raw_bytes);
                ce.agg_outer_codec = agg_blob_codecs[c];
                cur += agg_blobs[c].size();
            }

            if (has_skip) {
                TzdbColSkipIndexEntry &se = col_skip_entries[c];
                if (!skip_bloom_blobs[c].empty()) {
                    cur = tzdb_align_up_u64(cur, 8u);
                    se.bloom_blob_offset = cur;
                    cur += skip_bloom_blobs[c].size();
                }
                if (!skip_trigram_blobs[c].empty()) {
                    cur = tzdb_align_up_u64(cur, 8u);
                    se.trigram_blob_offset = cur;
                    cur += skip_trigram_blobs[c].size();
                }
            }

            if (has_subpage && !subpage_blobs[c].empty()) {
                cur = tzdb_align_up_u64(cur, 8u);
                col_subpage_dirs[c].subpages_file_offset = cur;
                cur += subpage_blobs[c].size();
            }
            if (has_sp_stats) {
                if (!sp_stats_blobs[c].empty()) {
                    cur = tzdb_align_up_u64(cur, 8u);
                    col_sp_stats_dirs[c].stats_file_offset = cur;
                    cur += sp_stats_blobs[c].size();
                }
                if (!sp_resets_blobs[c].empty()) {
                    cur = tzdb_align_up_u64(cur, 8u);
                    col_sp_stats_dirs[c].resets_file_offset = cur;
                    cur += sp_resets_blobs[c].size();
                }
            }
        }
    }

    const uint64_t footer_offset = tzdb_align_up_u64(cur, TZDB_BLOCK_ALIGN);
    if (footer_offset > meta_start_offset) {
        const size_t meta_total_bytes = static_cast<size_t>(footer_offset - meta_start_offset);
        std::vector<uint8_t> meta_buf(meta_total_bytes, 0u);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const TzdbColFooterEntry &ce = col_entries[c];
            if (ce.chunks_compressed_bytes > 0u) {
                std::memcpy(
                    meta_buf.data() + static_cast<size_t>(ce.chunks_file_offset - meta_start_offset),
                    chunk_blobs[c].data(), ce.chunks_compressed_bytes);
            }
            if (ce.agg_compressed_bytes > 0u) {
                std::memcpy(
                    meta_buf.data() + static_cast<size_t>(ce.agg_file_offset - meta_start_offset),
                    agg_blobs[c].data(), ce.agg_compressed_bytes);
            }
            if (has_skip) {
                const TzdbColSkipIndexEntry &se = col_skip_entries[c];
                if (se.bloom_compressed_bytes > 0u) {
                    std::memcpy(meta_buf.data() +
                                    static_cast<size_t>(se.bloom_blob_offset - meta_start_offset),
                                skip_bloom_blobs[c].data(), se.bloom_compressed_bytes);
                }
                if (se.trigram_compressed_bytes > 0u) {
                    std::memcpy(meta_buf.data() +
                                    static_cast<size_t>(se.trigram_blob_offset - meta_start_offset),
                                skip_trigram_blobs[c].data(), se.trigram_compressed_bytes);
                }
            }
            if (has_subpage) {
                const TzdbSubPageColDirEntry &sd = col_subpage_dirs[c];
                if (sd.subpages_compressed_bytes > 0u) {
                    std::memcpy(meta_buf.data() +
                                    static_cast<size_t>(sd.subpages_file_offset - meta_start_offset),
                                subpage_blobs[c].data(), sd.subpages_compressed_bytes);
                }
            }
            if (has_sp_stats) {
                const TzdbSubPageStatsColDirEntry &ssd = col_sp_stats_dirs[c];
                if (ssd.stats_compressed_bytes > 0u) {
                    std::memcpy(meta_buf.data() +
                                    static_cast<size_t>(ssd.stats_file_offset - meta_start_offset),
                                sp_stats_blobs[c].data(), ssd.stats_compressed_bytes);
                }
                if (ssd.resets_compressed_bytes > 0u) {
                    std::memcpy(meta_buf.data() +
                                    static_cast<size_t>(ssd.resets_file_offset - meta_start_offset),
                                sp_resets_blobs[c].data(), ssd.resets_compressed_bytes);
                }
            }
        }
        if (!PwriteAll(fd, meta_buf.data(), meta_buf.size(), meta_start_offset, err)) {
            return false;
        }
    }

    // Build compact column-indexed Base Footer at footer_offset.
    TzdbFooterHeader fh;
    std::memset(&fh, 0, sizeof(fh));
    fh.magic = TZDB_FOOTER_MAGIC;
    fh.version = TZDB_FORMAT_VERSION;
    fh.num_cols = num_cols;
    fh.num_stripes = num_stripes;
    fh.num_chunks = static_cast<uint32_t>(chunks.size());
    fh.flags = TZDB_FOOTER_FLAG_COL_INDEXED | (has_agg ? TZDB_FOOTER_FLAG_RG_AGG_STATS : 0u) |
               (has_skip ? TZDB_FOOTER_FLAG_SKIP_INDEX : 0u) |
               (has_subpage ? TZDB_FOOTER_FLAG_SUBPAGE_INDEX : 0u) |
               ((has_sp_stats && num_cols > 0u) ? TZDB_FOOTER_FLAG_SUBPAGE_STATS : 0u);
    fh.total_rows = total_rows;

    const size_t cols_bytes = col_schemas.size() * sizeof(TzdbColSchema);
    const size_t stripes_bytes = stripes.size() * sizeof(TzdbStripeDesc);
    const size_t col_entries_bytes = col_entries.size() * sizeof(TzdbColFooterEntry);
    const size_t rg_counts_bytes = rg_row_counts.size() * sizeof(uint32_t);
    const size_t skip_entries_bytes =
        has_skip ? (col_skip_entries.size() * sizeof(TzdbColSkipIndexEntry)) : 0u;
    const size_t subpage_entries_bytes =
        has_subpage ? (col_subpage_dirs.size() * sizeof(TzdbSubPageColDirEntry)) : 0u;
    const size_t raw_size = sizeof(TzdbFooterHeader) + cols_bytes + stripes_bytes +
                            col_entries_bytes + rg_counts_bytes + skip_entries_bytes +
                            subpage_entries_bytes;

    std::vector<uint8_t> raw_footer(raw_size);
    size_t pos = 0u;
    std::memcpy(raw_footer.data() + pos, &fh, sizeof(fh));
    pos += sizeof(fh);
    if (cols_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, col_schemas.data(), cols_bytes);
        pos += cols_bytes;
    }
    if (stripes_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, stripes.data(), stripes_bytes);
        pos += stripes_bytes;
    }
    if (col_entries_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, col_entries.data(), col_entries_bytes);
        pos += col_entries_bytes;
    }
    if (rg_counts_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, rg_row_counts.data(), rg_counts_bytes);
        pos += rg_counts_bytes;
    }
    if (skip_entries_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, col_skip_entries.data(), skip_entries_bytes);
        pos += skip_entries_bytes;
    }
    if (subpage_entries_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, col_subpage_dirs.data(), subpage_entries_bytes);
        pos += subpage_entries_bytes;
    }

    out_footer_offset = footer_offset;
    out_footer_uncomp_bytes = static_cast<uint64_t>(raw_size);
    out_footer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    out_footer_comp_bytes = static_cast<uint64_t>(raw_size);

    const uint8_t *write_ptr = raw_footer.data();
    size_t write_len = raw_size;
    std::vector<uint8_t> comp_buf;

    // Keep compact Base Footers (<= 64 KiB) uncompressed so cold Open() performs a single small
    // pread with zero decompression and zero secondary allocation; compress larger Base Footers
    // with fast LZ4_RAW.
    if (meta_codec_pref != TENZZA_TZDB_OUTER_PREF_NONE && raw_size > 65536u &&
        raw_size <= 0xFFFFFFFFu) {
        uint8_t codec_used = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        std::vector<uint32_t> sub_ends(1u, static_cast<uint32_t>(raw_size));
        CompressOuterSubstreamsCpu(raw_footer.data(), static_cast<uint32_t>(raw_size), sub_ends,
                                   meta_codec_pref, comp_buf, codec_used);
        if (codec_used != TENZZA_CODEC_NONE && !comp_buf.empty() && comp_buf.size() < raw_size) {
            out_footer_codec = codec_used;
            out_footer_comp_bytes = static_cast<uint64_t>(comp_buf.size());
            write_ptr = comp_buf.data();
            write_len = comp_buf.size();
        }
    }

    if (!PwriteAll(fd, write_ptr, write_len, footer_offset, err)) {
        return false;
    }

    // Append post-footer self-describing TZDB_SEC_SUBPAGE_STATS directory (8B-aligned) while
    // keeping Base Footer [footer_offset .. footer_offset + out_footer_comp_bytes) untouched.
    if (has_sp_stats && num_cols > 0u) {
        const uint64_t footer_end = footer_offset + static_cast<uint64_t>(write_len);
        const uint64_t ext_off = tzdb_align_up_u64(footer_end, 8u);
        const size_t pad_len = static_cast<size_t>(ext_off - footer_end);
        const size_t pay_bytes =
            static_cast<size_t>(num_cols) * sizeof(TzdbSubPageStatsColDirEntry);
        TzdbExtSectionHeader eh;
        std::memset(&eh, 0, sizeof(eh));
        eh.magic = TZDB_EXT_SEC_MAGIC;
        eh.version = TZDB_EXT_SEC_VERSION;
        eh.section_id = TZDB_SEC_SUBPAGE_STATS;
        eh.entry_count = num_cols;
        eh.payload_bytes = static_cast<uint32_t>(pay_bytes);
        eh.flags = 0u;
        eh.crc64 = tzdb_crc64(col_sp_stats_dirs.data(), pay_bytes);

        std::vector<uint8_t> ext_buf(pad_len + sizeof(eh) + pay_bytes, 0u);
        std::memcpy(ext_buf.data() + pad_len, &eh, sizeof(eh));
        std::memcpy(ext_buf.data() + pad_len + sizeof(eh), col_sp_stats_dirs.data(), pay_bytes);
        if (!PwriteAll(fd, ext_buf.data(), ext_buf.size(), footer_end, err)) {
            return false;
        }
    }
    return true;
}

void PopulateSuperblock(TzdbSuperblock &sb, uint32_t num_cols, uint32_t num_stripes,
                        uint64_t total_rows, uint64_t footer_offset, uint64_t footer_comp_bytes,
                        uint64_t footer_uncomp_bytes, uint32_t footer_outer_codec,
                        uint32_t num_chunks) {
    std::memset(&sb, 0, sizeof(sb));
    std::memcpy(sb.magic, TZDB_MAGIC_STR, TZDB_MAGIC_BYTES);
    sb.version = TZDB_FORMAT_VERSION;
    sb.flags = 0u;
    sb.num_cols = num_cols;
    sb.num_stripes = num_stripes;
    sb.total_rows = total_rows;
    sb.footer_offset = footer_offset;
    sb.footer_compressed_bytes = footer_comp_bytes;
    sb.footer_uncompressed_bytes = footer_uncomp_bytes;
    sb.footer_outer_codec = footer_outer_codec;
    sb.num_chunks = num_chunks;
    sb.superblock_crc64 = tzdb_crc64(&sb, 64u);
}

} // namespace tzdb_detail

// ============================================================================
// Sub-Page v2 Blob Serializer & Random-Access Reset-Point CPU Decoders
// ============================================================================

namespace {

inline void StoreElemLe(uint8_t *dst, uint32_t eb, uint64_t v) {
    if (eb == 1u) { dst[0] = static_cast<uint8_t>(v & 0xFFULL); }
    else if (eb == 2u) { const uint16_t t = static_cast<uint16_t>(v & 0xFFFFULL); std::memcpy(dst, &t, 2u); }
    else if (eb == 4u) { const uint32_t t = static_cast<uint32_t>(v & 0xFFFFFFFFULL); std::memcpy(dst, &t, 4u); }
    else if (eb == 8u) { std::memcpy(dst, &v, 8u); }
}

inline void SliceValidBits(const uint8_t *rg_vb, uint32_t r0, uint32_t cnt, std::vector<uint64_t> &out) {
    out.clear();
    if (!rg_vb || cnt == 0u) return;
    const uint32_t words = (cnt + 63u) / 64u;
    out.assign(words, 0ULL);
    if ((r0 & 63u) == 0u) {
        std::memcpy(out.data(), rg_vb + (r0 >> 3u), static_cast<size_t>(words) * 8u);
        const uint32_t tail = cnt & 63u;
        if (tail != 0u && words > 0u) out[words - 1u] &= (1ULL << tail) - 1ULL;
    } else {
        for (uint32_t r = 0u; r < cnt; ++r) {
            const uint64_t w = tzdb_read_u64_le(rg_vb + static_cast<size_t>((r0 + r) >> 6u) * 8u);
            if (((w >> ((r0 + r) & 63u)) & 1ULL) != 0ULL) out[r >> 6u] |= (1ULL << (r & 63u));
        }
    }
}

} // namespace

bool SerializeColumnSubPageStatsBlobs(
    const std::vector<TzdbSubPageStatsEntry> &stats_entries,
    const std::vector<TzdbSubPageResetEntry> &reset_entries, bool emit_resets,
    uint32_t num_rgs, uint32_t meta_codec_pref, TzdbSubPageStatsColDirEntry &out_dir,
    std::vector<uint8_t> &out_stats_blob, std::vector<uint8_t> &out_resets_blob,
    std::string &err) {
    std::memset(&out_dir, 0, sizeof(out_dir));
    out_stats_blob.clear();
    out_resets_blob.clear();
    out_dir.num_rgs = num_rgs;
    out_dir.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    if (num_rgs == 0u) return true;
    const uint64_t sraw64 = static_cast<uint64_t>(stats_entries.size()) * sizeof(TzdbSubPageStatsEntry);
    if (sraw64 > 0xFFFFFFFFULL) { err = "sub-page stats blob exceeds 32-bit limit"; return false; }
    uint8_t sc = static_cast<uint8_t>(TENZZA_CODEC_NONE), rc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    if (sraw64 > 0ULL) {
        const uint32_t sraw = static_cast<uint32_t>(sraw64);
        std::vector<uint32_t> se(1u, sraw);
        tzdb_detail::CompressOuterSubstreamsCpu(reinterpret_cast<const uint8_t *>(stats_entries.data()), sraw, se, meta_codec_pref, out_stats_blob, sc);
        out_dir.stats_compressed_bytes = static_cast<uint32_t>(out_stats_blob.size());
        out_dir.stats_uncompressed_bytes = sraw;
        out_dir.stats_flags |= TZDB_SPS_COL_FLAG_HAS_STATS;
    }
    if (emit_resets && !reset_entries.empty()) {
        const uint64_t rraw64 = static_cast<uint64_t>(reset_entries.size()) * sizeof(TzdbSubPageResetEntry);
        if (rraw64 > 0xFFFFFFFFULL) { err = "sub-page resets blob exceeds 32-bit limit"; return false; }
        const uint32_t rraw = static_cast<uint32_t>(rraw64);
        std::vector<uint32_t> re(1u, rraw);
        tzdb_detail::CompressOuterSubstreamsCpu(reinterpret_cast<const uint8_t *>(reset_entries.data()), rraw, re, meta_codec_pref, out_resets_blob, rc);
        if (sc != rc) {
            if (sc == TENZZA_CODEC_NONE) {
                out_resets_blob.assign(reinterpret_cast<const uint8_t *>(reset_entries.data()),
                                       reinterpret_cast<const uint8_t *>(reset_entries.data()) + rraw);
                rc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            } else {
                out_stats_blob.assign(reinterpret_cast<const uint8_t *>(stats_entries.data()),
                                      reinterpret_cast<const uint8_t *>(stats_entries.data()) + out_dir.stats_uncompressed_bytes);
                out_dir.stats_compressed_bytes = out_dir.stats_uncompressed_bytes;
                sc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            }
        }
        out_dir.resets_compressed_bytes = static_cast<uint32_t>(out_resets_blob.size());
        out_dir.resets_uncompressed_bytes = rraw;
        out_dir.stats_flags |= TZDB_SPS_COL_FLAG_HAS_RESETS;
    }
    out_dir.outer_codec = (out_dir.stats_flags & TZDB_SPS_COL_FLAG_HAS_STATS) ? sc : rc;
    return true;
}

bool DecodeFixedSubPageV2Cpu(const TzdbChunkDesc &cd, const uint8_t *inner, uint32_t inner_len,
                             const TzdbSubPageResetEntry &reset, uint32_t sp_row_start,
                             uint32_t sp_rows, const uint8_t *ref_sp_values,
                             const uint64_t *ref_sp_valid_bits, uint8_t *out_values,
                             std::vector<uint64_t> &out_valid_bits, std::string &err) {
    (void)ref_sp_valid_bits;
    out_valid_bits.clear();
    if (sp_rows == 0u) return true;
    const uint32_t n = cd.row_count;
    if (sp_row_start + sp_rows > n) { err = "DecodeFixedSubPageV2Cpu: row range OOB"; return false; }
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) { out_valid_bits.assign((sp_rows + 63u) / 64u, 0ULL); return true; }
    if (!inner || inner_len == 0u) { err = "DecodeFixedSubPageV2Cpu: empty inner"; return false; }
    const bool need_v = (cd.validity_mode == TZDB_VAL_BITMASK);
    const uint32_t vbytes = need_v ? tzdb_valid_bitmask_bytes(n) : 0u;
    auto extract_v = [&](uint32_t dend) -> bool {
        if (!need_v) return true;
        const uint32_t voff = tzdb_align_up_u32(dend, 8u);
        if (voff > inner_len || vbytes > inner_len - voff) { err = "DecodeFixedSubPageV2Cpu: truncated validity"; return false; }
        SliceValidBits(inner + voff, sp_row_start, sp_rows, out_valid_bits);
        return true;
    };
    switch (static_cast<TzdbInnerCodec>(cd.inner_codec)) {
    case TZDB_INNER_CONSTANT: {
        const uint32_t eb = cd.extra_u32_1, db = (eb == 16u) ? 16u : 8u;
        if (db > inner_len || !extract_v(db)) return false;
        for (uint32_t r = 0u; r < sp_rows; ++r) std::memcpy(out_values + static_cast<size_t>(r) * eb, inner, eb);
        return true;
    }
    case TZDB_INNER_RAW_FIXED: {
        if (inner_len < sizeof(TzdbInnerRawFixedHeader)) return false;
        TzdbInnerRawFixedHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint64_t dend = sizeof(h) + static_cast<uint64_t>(n) * h.elem_bytes;
        if (dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        std::memcpy(out_values, inner + sizeof(h) + static_cast<size_t>(sp_row_start) * h.elem_bytes, static_cast<size_t>(sp_rows) * h.elem_bytes);
        return true;
    }
    case TZDB_INNER_FOR_BP: {
        if (inner_len < sizeof(TzdbInnerForBpHeader)) return false;
        TzdbInnerForBpHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint64_t dend = sizeof(h) + tzdb_bitpack_bytes_u64(n, h.bit_width);
        if (dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        const uint8_t *pk = inner + sizeof(h);
        const uint64_t base_u = static_cast<uint64_t>(h.base_val);
        for (uint32_t r = 0u; r < sp_rows; ++r) {
            StoreElemLe(out_values + static_cast<size_t>(r) * h.elem_bytes, h.elem_bytes,
                        base_u + tzdb_unpack_u64(pk, sp_row_start + r, h.bit_width));
        }
        return true;
    }
    case TZDB_INNER_DELTA_FOR_BP: {
        if (inner_len < sizeof(TzdbInnerDeltaForBpHeader)) return false;
        TzdbInnerDeltaForBpHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint32_t nd = (n > 1u) ? (n - 1u) : 0u;
        const uint64_t dend = sizeof(h) + tzdb_bitpack_bytes_u64(nd, h.bit_width);
        if (dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        const uint8_t *pk = inner + sizeof(h);
        const uint64_t min_du = static_cast<uint64_t>(h.min_delta);
        uint64_t cur = 0ULL;
        if (reset.reset_kind == TZDB_SP_RESET_DELTA_FOR_BP && reset.sp_row_start == sp_row_start) {
            cur = reset.seed_u64;
        } else {
            uint64_t s = 0ULL;
            for (uint32_t k = 0u; k < sp_row_start; ++k) s += tzdb_unpack_u64(pk, k, h.bit_width);
            cur = static_cast<uint64_t>(h.first_val) + static_cast<uint64_t>(sp_row_start) * min_du + s;
        }
        for (uint32_t r = 0u; r < sp_rows; ++r) {
            StoreElemLe(out_values + static_cast<size_t>(r) * h.elem_bytes, h.elem_bytes, cur);
            if (r + 1u < sp_rows && sp_row_start + r < nd) cur += min_du + tzdb_unpack_u64(pk, sp_row_start + r, h.bit_width);
        }
        return true;
    }
    case TZDB_INNER_BYTE_SPLIT: {
        if (inner_len < sizeof(TzdbInnerByteSplitHeader)) return false;
        TzdbInnerByteSplitHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint64_t dend = sizeof(h) + static_cast<uint64_t>(h.active_bytes) * n;
        if (dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        const uint8_t *pl = inner + sizeof(h);
        const uint64_t sc = ((h.flags & TZDB_BS_FLAG_SCALED) != 0u && h.scale_factor > 1ULL) ? h.scale_factor : 1ULL;
        if ((h.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            uint64_t acc = h.base_val;
            if (reset.reset_kind == TZDB_SP_RESET_ZIGZAG_BS && reset.sp_row_start == sp_row_start) {
                acc = reset.seed_u64;
            } else {
                for (uint32_t r = 1u; r <= sp_row_start; ++r) {
                    uint64_t zz = 0ULL;
                    for (uint32_t b = 0u; b < h.active_bytes; ++b) zz |= static_cast<uint64_t>(pl[static_cast<size_t>(b) * n + r]) << (b * 8u);
                    acc += ((zz >> 1u) ^ (0ULL - (zz & 1ULL))) * sc;
                }
            }
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                if (r > 0u) {
                    uint64_t zz = 0ULL;
                    for (uint32_t b = 0u; b < h.active_bytes; ++b) zz |= static_cast<uint64_t>(pl[static_cast<size_t>(b) * n + (sp_row_start + r)]) << (b * 8u);
                    acc += ((zz >> 1u) ^ (0ULL - (zz & 1ULL))) * sc;
                }
                StoreElemLe(out_values + static_cast<size_t>(r) * h.elem_bytes, h.elem_bytes, acc);
            }
        } else {
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                uint64_t d = 0ULL;
                for (uint32_t b = 0u; b < h.active_bytes; ++b) d |= static_cast<uint64_t>(pl[static_cast<size_t>(b) * n + (sp_row_start + r)]) << (b * 8u);
                StoreElemLe(out_values + static_cast<size_t>(r) * h.elem_bytes, h.elem_bytes, h.base_val + d * sc);
            }
        }
        return true;
    }
    case TZDB_INNER_RLE: {
        if (inner_len < sizeof(TzdbInnerRleHeader)) return false;
        TzdbInnerRleHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint32_t eb = h.elem_bytes;
        const uint64_t loff = sizeof(h) + tzdb_align_up_u32(h.num_runs * eb, 4u);
        const uint64_t dend = loff + static_cast<uint64_t>(h.num_runs) * 4ULL;
        if (h.num_runs == 0u || dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        const uint8_t *rv = inner + sizeof(h), *rl = inner + loff;
        uint32_t ri = 0u, ioff = 0u;
        if (reset.reset_kind == TZDB_SP_RESET_RLE && reset.sp_row_start == sp_row_start && reset.aux_u32_0 < h.num_runs) {
            ri = reset.aux_u32_0; ioff = reset.aux_u32_1;
        } else {
            uint32_t pos = 0u;
            while (ri + 1u < h.num_runs) {
                const uint32_t rlv = tzdb_read_u32_le(rl + static_cast<size_t>(ri) * 4u);
                if (pos + rlv > sp_row_start) break;
                pos += rlv; ++ri;
            }
            ioff = sp_row_start - pos;
        }
        uint32_t done = 0u;
        while (done < sp_rows && ri < h.num_runs) {
            const uint32_t rlen = tzdb_read_u32_le(rl + static_cast<size_t>(ri) * 4u);
            const uint32_t take = std::min<uint32_t>(sp_rows - done, (rlen > ioff) ? (rlen - ioff) : 0u);
            const uint8_t *vp = rv + static_cast<size_t>(ri) * eb;
            for (uint32_t k = 0u; k < take; ++k) std::memcpy(out_values + static_cast<size_t>(done + k) * eb, vp, eb);
            done += take; ioff = 0u; ++ri;
        }
        return done == sp_rows;
    }
    case TZDB_INNER_DICT_BP: {
        if (inner_len < sizeof(TzdbInnerDictBpHeader)) return false;
        TzdbInnerDictBpHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint32_t eb = h.elem_bytes;
        const uint64_t cs = sizeof(h) + tzdb_align_up_u64(static_cast<uint64_t>(h.num_dict) * eb, 4u);
        const uint64_t dend = cs + tzdb_bitpack_bytes_u32(n, h.bit_width);
        if (dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        const uint8_t *dv = inner + sizeof(h), *pk = inner + cs;
        for (uint32_t r = 0u; r < sp_rows; ++r) {
            const uint32_t c = tzdb_unpack_u32(pk, sp_row_start + r, h.bit_width);
            if (c >= h.num_dict) return false;
            std::memcpy(out_values + static_cast<size_t>(r) * eb, dv + static_cast<size_t>(c) * eb, eb);
        }
        return true;
    }
    case TZDB_INNER_DICT_BYTE_SPLIT: {
        if (inner_len < sizeof(TzdbInnerDictBsHeader)) return false;
        TzdbInnerDictBsHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint32_t eb = h.elem_bytes;
        const uint64_t cs = sizeof(h) + tzdb_align_up_u64(static_cast<uint64_t>(h.num_dict) * eb, 8u);
        const uint64_t dend = cs + static_cast<uint64_t>(h.code_bytes) * n;
        if (dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        const uint8_t *dv = inner + sizeof(h), *cp = inner + cs;
        for (uint32_t r = 0u; r < sp_rows; ++r) {
            uint32_t c = cp[sp_row_start + r];
            if (h.code_bytes >= 2u) c |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + sp_row_start + r]) << 8u;
            if (c >= h.num_dict) return false;
            std::memcpy(out_values + static_cast<size_t>(r) * eb, dv + static_cast<size_t>(c) * eb, eb);
        }
        return true;
    }
    case TZDB_INNER_FIXED_REF_DELTA: {
        if (!ref_sp_values || inner_len < sizeof(TzdbInnerFixedRefDeltaHeader)) return false;
        TzdbInnerFixedRefDeltaHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint32_t eb = h.elem_bytes;
        const uint64_t dend = sizeof(h) + static_cast<uint64_t>(h.residual_bytes);
        if ((eb != 4u && eb != 8u) || dend > inner_len || !extract_v(static_cast<uint32_t>(dend))) return false;
        TzdbChunkDesc rcd; std::memset(&rcd, 0, sizeof(rcd));
        rcd.row_count = n; rcd.inner_codec = h.residual_codec; rcd.validity_mode = h.residual_val_mode; rcd.extra_u32_1 = eb;
        TzdbSubPageResetEntry rr; std::memset(&rr, 0, sizeof(rr));
        if (reset.reset_kind == TZDB_SP_RESET_FIXED_REF && reset.sp_row_start == sp_row_start) {
            const uint8_t rk = static_cast<uint8_t>((reset.aux_u32_1 >> 8u) & 0xFFu);
            rr.sp_row_start = sp_row_start; rr.reset_kind = rk;
            if (rk == TZDB_SP_RESET_RLE) { rr.aux_u32_0 = static_cast<uint32_t>(reset.seed_u64); rr.aux_u32_1 = static_cast<uint32_t>(reset.seed_u64 >> 32u); }
            else rr.seed_u64 = reset.seed_u64;
        }
        std::vector<uint8_t> rvals(static_cast<size_t>(sp_rows) * eb);
        std::vector<uint64_t> rvb;
        if (!DecodeFixedSubPageV2Cpu(rcd, inner + sizeof(h), h.residual_bytes, rr, sp_row_start, sp_rows, nullptr, nullptr, rvals.data(), rvb, err)) return false;
        if (eb == 4u) {
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                const uint32_t s = tzdb_read_u32_le(ref_sp_values + static_cast<size_t>(r) * 4u) + tzdb_read_u32_le(rvals.data() + static_cast<size_t>(r) * 4u);
                std::memcpy(out_values + static_cast<size_t>(r) * 4u, &s, 4u);
            }
        } else {
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                const uint64_t s = tzdb_read_u64_le(ref_sp_values + static_cast<size_t>(r) * 8u) + tzdb_read_u64_le(rvals.data() + static_cast<size_t>(r) * 8u);
                std::memcpy(out_values + static_cast<size_t>(r) * 8u, &s, 8u);
            }
        }
        return true;
    }
    default:
        err = "DecodeFixedSubPageV2Cpu: unsupported inner codec";
        return false;
    }
}

bool DecodeVarcharRefMaskSubPageV2Cpu(const TzdbChunkDesc &cd, const uint8_t *inner,
                                      uint32_t inner_len, const TzdbSubPageResetEntry &reset,
                                      uint32_t sp_row_start, uint32_t sp_rows,
                                      const std::vector<uint32_t> &ref_sp_offsets,
                                      const std::vector<uint8_t> &ref_sp_bytes,
                                      const std::vector<uint64_t> &ref_sp_valid_bits,
                                      std::vector<uint32_t> &out_offsets,
                                      std::vector<uint8_t> &out_bytes,
                                      std::vector<uint64_t> &out_valid_bits, std::string &err) {
    (void)ref_sp_valid_bits;
    out_offsets.clear(); out_bytes.clear(); out_valid_bits.clear();
    if (cd.inner_codec != TZDB_INNER_VARCHAR_REF_MASK || inner_len < sizeof(TzdbInnerVarcharRefMaskHeader)) {
        err = "DecodeVarcharRefMaskSubPageV2Cpu: invalid chunk"; return false;
    }
    TzdbInnerVarcharRefMaskHeader h; std::memcpy(&h, inner, sizeof(h));
    const uint32_t n = cd.row_count, sel_pad = tzdb_align_up_u32((n + 3u) / 4u, 8u);
    if (h.num_rows != n || sp_row_start + sp_rows > n ||
        sizeof(h) + sel_pad + h.exc_inner_bytes > inner_len ||
        ref_sp_offsets.size() < static_cast<size_t>(sp_rows) + 1u) {
        err = "DecodeVarcharRefMaskSubPageV2Cpu: bounds invalid"; return false;
    }
    const uint8_t *sel = inner + sizeof(h);
    uint32_t exc_pos = (reset.reset_kind == TZDB_SP_RESET_VARCHAR_REF && reset.sp_row_start == sp_row_start)
                           ? reset.aux_u32_1
                           : tzdb_detail::CountRefMaskExceptionsBefore(sel, sp_row_start);
    std::vector<uint32_t> exc_offs; std::vector<uint8_t> exc_bytes; std::vector<uint64_t> exc_vb;
    if (h.num_exceptions > 0u) {
        TzdbChunkDesc ecd; std::memset(&ecd, 0, sizeof(ecd));
        ecd.row_count = h.num_exceptions; ecd.inner_codec = h.exc_inner_codec;
        ecd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE); ecd.validity_mode = h.exc_val_mode;
        ecd.uncompressed_bytes = h.exc_inner_bytes; ecd.compressed_bytes = h.exc_inner_bytes;
        if (!DecodeTzdbVarcharChunkCpu(ecd, inner + sizeof(h) + sel_pad, exc_offs, exc_bytes, exc_vb, err, false)) return false;
    }
    out_offsets.resize(static_cast<size_t>(sp_rows) + 1u, 0u);
    bool has_null = false;
    for (uint32_t r = 0u; r < sp_rows; ++r) {
        const uint32_t gr = sp_row_start + r;
        const uint8_t code = (sel[gr >> 2u] >> ((gr & 3u) * 2u)) & 3u;
        if (code == 0u) {
            if (!has_null) { has_null = true; out_valid_bits.assign((sp_rows + 63u) / 64u, 0xFFFFFFFFFFFFFFFFULL); }
            out_valid_bits[r >> 6u] &= ~(1ULL << (r & 63u));
        } else if (code == 1u) {
            const uint32_t ro0 = ref_sp_offsets[r], ro1 = ref_sp_offsets[r + 1u];
            if (ro1 > ro0 && ro1 <= ref_sp_bytes.size()) out_bytes.insert(out_bytes.end(), ref_sp_bytes.data() + ro0, ref_sp_bytes.data() + ro1);
        } else if (code == 3u) {
            if (exc_pos + 1u >= exc_offs.size()) { err = "DecodeVarcharRefMaskSubPageV2Cpu: exc OOB"; return false; }
            const uint32_t eo0 = exc_offs[exc_pos], eo1 = exc_offs[exc_pos + 1u];
            ++exc_pos;
            if (eo1 > eo0 && eo1 <= exc_bytes.size()) out_bytes.insert(out_bytes.end(), exc_bytes.data() + eo0, exc_bytes.data() + eo1);
        }
        out_offsets[r + 1u] = static_cast<uint32_t>(out_bytes.size());
    }
    if (has_null) {
        const uint32_t tail = sp_rows & 63u;
        if (tail != 0u && !out_valid_bits.empty()) out_valid_bits.back() &= (1ULL << tail) - 1ULL;
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
