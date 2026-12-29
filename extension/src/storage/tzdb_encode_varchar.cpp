// SPDX-License-Identifier: Apache-2.0
// CPU fallback/fast VARCHAR RG encoders and cross-column ref-delta/ref-mask encoders for `.tzdb`.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {
namespace tzdb_detail {

void EncodeVarcharRgCpuFallback(const TzdbVarcharEncodeInput &in, std::vector<uint8_t> &out_bytes,
                                TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg,
                                TzdbRgSubPageEntry *out_subpage, bool emit_subpage_index) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    if (out_subpage) std::memset(out_subpage, 0, sizeof(*out_subpage));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool has_valid = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max();
    uint64_t max_p8 = 0ULL;
    uint32_t empty_cnt = 0u;
    for (uint32_t r = 0u; r < in.row_count; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        if (!valid) {
            ++null_count;
            continue;
        }
        const uint32_t b0 = in.offsets[r];
        const uint32_t blen = in.offsets[r + 1u] - b0;
        if (blen == 0u) ++empty_cnt;
        const uint8_t *sp = (blen > 0u) ? (in.bytes + b0) : nullptr;
        bloom = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(sp, blen));
        const uint64_t p8 = tzdb_str_prefix8_be(sp, blen);
        if (!has_valid) {
            min_p8 = p8;
            max_p8 = p8;
            has_valid = true;
        } else {
            if (p8 < min_p8) min_p8 = p8;
            if (p8 > max_p8) max_p8 = p8;
        }
    }
    if (out_agg) {
        out_agg->empty_str_count = empty_cnt;
        out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
    }
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        out_desc.zone_map.min_str8 = min_p8;
        out_desc.zone_map.max_str8 = max_p8;
    }

    if (!has_valid && in.row_count > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        if (out_subpage) {
            InitWholeRgSubPageEntry(in.row_count, 0u, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        }
        return;
    }

    const bool need_vbits = (null_count > 0ULL);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;
    TzdbInnerVarcharRawHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = in.row_count;
    hdr.total_bytes = in.bytes_len;

    const size_t off_bytes = (static_cast<size_t>(in.row_count) + 1u) * sizeof(uint32_t);
    const uint32_t data_bytes =
        static_cast<uint32_t>(sizeof(hdr) + off_bytes + static_cast<size_t>(in.bytes_len));
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;

    out_bytes.assign(total, 0u);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    std::memcpy(out_bytes.data() + sizeof(hdr), in.offsets, off_bytes);
    if (in.bytes_len > 0u) {
        std::memcpy(out_bytes.data() + sizeof(hdr) + off_bytes, in.bytes, in.bytes_len);
    }
    if (need_vbits) {
        std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
    }

    out_desc.inner_codec = TZDB_INNER_VARCHAR_RAW;
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = in.row_count + 1u;
    out_desc.extra_u32_1 = in.bytes_len;
    out_desc.uncompressed_bytes = total;
    out_desc.compressed_bytes = total;
    if (out_subpage) {
        if (emit_subpage_index) {
            BuildTzdbSubPageEntryForUncompressedInner(
                out_desc, out_bytes.empty() ? nullptr : out_bytes.data(), total, *out_subpage);
        } else {
            InitWholeRgSubPageEntry(in.row_count, total, TZDB_INNER_VARCHAR_RAW, *out_subpage);
        }
    }
}

namespace {

// tzdb_hash_bytes64 once per unique entry so ZoneMap bloom bits are 100% bit-identical).
inline uint64_t FastDedupHashBytes64(const uint8_t *p, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        h = (h ^ w) * 0x9E3779B185EBCA87ULL;
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0ULL;
        std::memcpy(&tail, p + i, len - i);
        h = (h ^ tail) * 0x9E3779B185EBCA87ULL;
    }
    return tzdb_mix64(h);
}

// Single-pass fused dedup hash + big-endian prefix8 + ASCII high-bit accumulator: eliminates
// redundant second scan over string bytes on every unique dictionary entry.
inline uint64_t FastDedupHashPrefixAscii64(const uint8_t *p, uint32_t len, uint64_t &out_p8,
                                           uint64_t &io_ascii_or) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    if (len >= 8u) {
        uint64_t w0 = 0ULL;
        std::memcpy(&w0, p, 8u);
#if defined(__GNUC__) || defined(__clang__)
        out_p8 = __builtin_bswap64(w0);
#else
        out_p8 = tzdb_str_prefix8_be(p, 8u);
#endif
        uint64_t asc = w0;
        h = (h ^ w0) * 0x9E3779B185EBCA87ULL;
        uint32_t i = 8u;
        while (i + 8u <= len) {
            uint64_t w = 0ULL;
            std::memcpy(&w, p + i, 8u);
            asc |= w;
            h = (h ^ w) * 0x9E3779B185EBCA87ULL;
            i += 8u;
        }
        if (i < len) {
            uint64_t tail = 0ULL;
            std::memcpy(&tail, p + i, len - i);
            asc |= tail;
            h = (h ^ tail) * 0x9E3779B185EBCA87ULL;
        }
        io_ascii_or |= asc;
    } else {
        uint64_t tail = 0ULL;
        std::memcpy(&tail, p, len);
#if defined(__GNUC__) || defined(__clang__)
        out_p8 = __builtin_bswap64(tail);
#else
        out_p8 = tzdb_str_prefix8_be(p, len);
#endif
        io_ascii_or |= tail;
        h = (h ^ tail) * 0x9E3779B185EBCA87ULL;
    }
    return tzdb_mix64(h);
}

inline bool UniqueStrRefLessAt(const UniqueStrRef &a, const UniqueStrRef &b, const uint8_t *bytes,
                               uint32_t cmp_off) {
    if (a.prefix8 != b.prefix8) return a.prefix8 < b.prefix8;
    const uint32_t common = (a.len < b.len) ? a.len : b.len;
    if (common > cmp_off) {
        const int cmp =
            std::memcmp(bytes + a.off + cmp_off, bytes + b.off + cmp_off, common - cmp_off);
        if (cmp != 0) return cmp < 0;
    }
    return a.len < b.len;
}

void SortUniqueStrRangeAt(UniqueStrRef *arr, uint32_t b0, uint32_t b1, const uint8_t *bytes,
                          uint32_t base_off) {
    const uint32_t cnt = b1 - b0;
    if (cnt <= 1u) return;
    const uint32_t cmp_off = base_off + 8u;
    if (cnt <= 24u) {
        for (uint32_t i = b0 + 1u; i < b1; ++i) {
            UniqueStrRef key = arr[i];
            uint32_t j = i;
            while (j > b0 && UniqueStrRefLessAt(key, arr[j - 1u], bytes, cmp_off)) {
                arr[j] = arr[j - 1u];
                --j;
            }
            arr[j] = key;
        }
        return;
    }
    std::sort(arr + b0, arr + b1, [&](const UniqueStrRef &a, const UniqueStrRef &b) {
        return UniqueStrRefLessAt(a, b, bytes, cmp_off);
    });
}

void RadixSortUniqueStrRefsRange(UniqueStrRef *uniques, UniqueStrRef *dst_u, const uint8_t *bytes,
                                 uint32_t s0, uint32_t s1, uint32_t base_off, uint32_t depth,
                                 bool need_reload) {
    const uint32_t cnt = s1 - s0;
    if (cnt <= 1u) return;

    uint64_t bmin = std::numeric_limits<uint64_t>::max();
    uint64_t bmax = 0ULL;
    uint32_t min_len = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = s0; i < s1; ++i) {
        UniqueStrRef &u = uniques[i];
        if (need_reload) {
            u.prefix8 = TzdbStrPrefix8At(bytes + u.off, u.len, base_off);
        }
        if (u.prefix8 < bmin) bmin = u.prefix8;
        if (u.prefix8 > bmax) bmax = u.prefix8;
        if (u.len < min_len) min_len = u.len;
    }

    // Skip shared 8-byte common prefix hops (exact across all entries in [s0, s1)).
    uint32_t hops = 0u;
    while (bmin == bmax && min_len >= base_off + 8u && hops < 6u) {
        base_off += 8u;
        ++hops;
        bmin = std::numeric_limits<uint64_t>::max();
        bmax = 0ULL;
        for (uint32_t i = s0; i < s1; ++i) {
            UniqueStrRef &u = uniques[i];
            u.prefix8 = TzdbStrPrefix8At(bytes + u.off, u.len, base_off);
            if (u.prefix8 < bmin) bmin = u.prefix8;
            if (u.prefix8 > bmax) bmax = u.prefix8;
        }
    }

    const uint64_t diff = bmin ^ bmax;
    if (diff == 0ULL || cnt <= 64u || depth >= 6u) {
        SortUniqueStrRangeAt(uniques, s0, s1, bytes, base_off);
        return;
    }

    uint32_t shift = 56u;
    while (shift > 0u && ((diff >> shift) & 0xFFu) == 0u) {
        shift -= 8u;
    }
    const uint32_t byte_in_word = (56u - shift) / 8u;

    uint32_t curs[256];
    std::memset(curs, 0, sizeof(curs));
    for (uint32_t i = s0; i < s1; ++i) {
        ++curs[(uniques[i].prefix8 >> shift) & 0xFFu];
    }
    uint32_t offsets[257];
    offsets[0] = s0;
    for (uint32_t b = 0u; b < 256u; ++b) {
        offsets[b + 1u] = offsets[b] + curs[b];
        curs[b] = offsets[b];
    }
    for (uint32_t i = s0; i < s1; ++i) {
        const uint32_t b = static_cast<uint32_t>((uniques[i].prefix8 >> shift) & 0xFFu);
        dst_u[curs[b]++] = uniques[i];
    }
    std::memcpy(uniques + s0, dst_u + s0, static_cast<size_t>(cnt) * sizeof(UniqueStrRef));

    const uint32_t next_base = base_off + byte_in_word + 1u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t b0 = offsets[b];
        const uint32_t b1 = offsets[b + 1u];
        const uint32_t bcnt = b1 - b0;
        if (bcnt <= 1u) continue;
        if (b > 0u) {
            // Non-zero byte guarantees every entry in [b0, b1) has len >= next_base.
            if (bcnt > 64u && depth + 1u < 6u) {
                RadixSortUniqueStrRefsRange(uniques, dst_u, bytes, b0, b1, next_base, depth + 1u,
                                            true);
            } else if (bcnt > 16u) {
                for (uint32_t i = b0; i < b1; ++i) {
                    uniques[i].prefix8 =
                        TzdbStrPrefix8At(bytes + uniques[i].off, uniques[i].len, next_base);
                }
                SortUniqueStrRangeAt(uniques, b0, b1, bytes, next_base);
            } else {
                SortUniqueStrRangeAt(uniques, b0, b1, bytes, base_off);
            }
        } else {
            SortUniqueStrRangeAt(uniques, b0, b1, bytes, base_off);
        }
    }
}

// Exact depth-6 MSB radix + shifted inline uint64_t prefix8 string sort for dictionary entries.
// Advances past shared prefixes in 8-byte hops so cache-local sorting compares inline uint64_t
// words in 1 CPU cycle instead of chasing pointers into `bytes` with memcmp.
void SortUniqueStrRefsRadix(std::vector<UniqueStrRef> &uniques,
                            std::vector<UniqueStrRef> &tmp, const uint8_t *bytes,
                            bool has_non_empty) {
    const uint32_t num_u = static_cast<uint32_t>(uniques.size());
    if (num_u <= 1u) return;

    if (num_u < 256u || !has_non_empty) {
        SortUniqueStrRangeAt(uniques.data(), 0u, num_u, bytes, 0u);
        return;
    }

    // Move empty string (len == 0, at most one unique) to slot 0 so [start..num_u) are all non-empty.
    uint32_t start = 0u;
    for (uint32_t i = 0u; i < num_u; ++i) {
        if (uniques[i].len == 0u) {
            if (i != 0u) std::swap(uniques[0], uniques[i]);
            start = 1u;
            break;
        }
    }
    if (num_u - start <= 1u) return;

    tmp.resize(num_u);
    RadixSortUniqueStrRefsRange(uniques.data(), tmp.data(), bytes, start, num_u, 0u, 0u, false);
}

} // namespace

void EncodeVarcharRgFastCpu(const TzdbVarcharEncodeInput &in, uint32_t outer_codec_pref,
                            std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                            TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage,
                            bool emit_subpage_index) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    if (out_subpage) std::memset(out_subpage, 0, sizeof(*out_subpage));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);

    const uint32_t n = in.row_count;
    if (n == 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_VALID;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
        out_bytes.clear();
        if (out_agg) out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
        if (out_subpage) {
            InitWholeRgSubPageEntry(0u, 0u, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        }
        return;
    }

    // Upfront 256-row cardinality pre-sample sizes the open-addressing hash table accurately:
    // low-cardinality columns stay L1d-hot (4096 slots = 32 KiB) while high-cardinality wide
    // string columns allocate directly at target capacity with ZERO rehash passes!
    uint32_t max_ht_cap = 256u;
    while (max_ht_cap < n * 2u) max_ht_cap <<= 1u;
    uint32_t ht_cap = std::min<uint32_t>(max_ht_cap, 4096u);
    if (n >= 2048u && in.bytes_len >= 65536u) {
        uint64_t samp_ht[512];
        uint8_t samp_used[512];
        std::memset(samp_used, 0, sizeof(samp_used));
        const uint32_t stride = n / 256u;
        uint32_t s_seen = 0u;
        uint32_t s_uniq = 0u;
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint32_t r = k * stride;
            if (in.has_null != 0u && !BitValid(in.valid_bits, r)) continue;
            const uint32_t b0 = in.offsets[r];
            const uint32_t blen = in.offsets[r + 1u] - b0;
            const uint64_t sh =
                (blen > 0u) ? FastDedupHashBytes64(in.bytes + b0, blen) : 0x517CC1B727220A95ULL;
            ++s_seen;
            uint32_t sl = static_cast<uint32_t>(sh) & 511u;
            for (uint32_t p = 0u; p < 32u; ++p) {
                if (!samp_used[sl]) {
                    samp_used[sl] = 1u;
                    samp_ht[sl] = sh;
                    ++s_uniq;
                    break;
                }
                if (samp_ht[sl] == sh) break;
                sl = (sl + 1u) & 511u;
            }
        }
        if (s_seen > 0u && s_uniq > 8u) {
            // Smooth estimate for distinct count -> size directly to avoid multi-pass rehashes.
            const uint64_t est_u =
                (s_uniq * 2u >= s_seen)
                    ? static_cast<uint64_t>(n)
                    : (static_cast<uint64_t>(s_uniq) * static_cast<uint64_t>(n)) /
                          static_cast<uint64_t>(s_seen);
            uint32_t want = 4096u;
            while (want < max_ht_cap && static_cast<uint64_t>(want) * 2ULL < est_u * 3ULL) {
                want <<= 1u;
            }
            ht_cap = std::min<uint32_t>(max_ht_cap, want);
        }
    }

    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    if (tl.str_ht_packed.size() < max_ht_cap) {
        tl.str_ht_packed.assign(max_ht_cap, 0ULL);
        tl.str_gen = 0u;
    }
    auto bump_gen = [&]() -> uint64_t {
        ++tl.str_gen;
        if (tl.str_gen == 0u) {
            std::memset(tl.str_ht_packed.data(), 0, tl.str_ht_packed.size() * sizeof(uint64_t));
            tl.str_gen = 1u;
        }
        return static_cast<uint64_t>(tl.str_gen) << 48u;
    };
    uint64_t gen_hi = bump_gen();
    uint64_t *ht_packed = tl.str_ht_packed.data();
    tl.row_reps.resize(n);
    uint32_t *row_rep = tl.row_reps.data();

    std::vector<UniqueStrRef> &uniques = tl.uniques;
    uniques.clear();
    std::vector<uint64_t> &uniq_hashes = tl.str_uniq_hashes;
    uniq_hashes.clear();
    if (uniques.capacity() < ht_cap / 2u) {
        uniques.reserve(ht_cap / 2u);
        uniq_hashes.reserve(ht_cap / 2u);
    }

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool bloom_sat = false;
    uint64_t ascii_or = 0ULL;
    bool has_valid = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max();
    uint64_t max_p8 = 0ULL;
    bool has_non_empty = false;
    uint64_t total_dict_bytes = 0ULL;
    uint32_t max_str_len = 0u;
    uint32_t empty_cnt = 0u;
    uint32_t empty_uid = 0xFFFFFFFFu;
    bool dict_aborted = false;
    const uint32_t abort_limit =
        (n >= 1024u) ? static_cast<uint32_t>((static_cast<uint64_t>(n) * 85ULL) / 100ULL) : n;

    auto add_bloom_str = [&](const uint8_t *sp, uint32_t slen) {
        if (bloom_sat) return;
        const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(sp, slen));
        if (nb != bloom) {
            bloom = nb;
            if (TzdbPopcount64(bloom) >= 60u) {
                bloom = ~0ULL;
                bloom_sat = true;
            }
        }
    };

    auto grow_ht_if_needed = [&](uint32_t cur_r) {
        if (ht_cap < max_ht_cap && uniques.size() * 3u >= ht_cap * 2u) {
            // Grow 4x when filling early (<25% of rows) to eliminate repeated rehash passes.
            ht_cap <<= ((cur_r < (n >> 2u)) ? 2u : 1u);
            if (ht_cap > max_ht_cap) ht_cap = max_ht_cap;
            gen_hi = bump_gen();
            const uint32_t mask = ht_cap - 1u;
            for (uint32_t uid = 0u; uid < static_cast<uint32_t>(uniques.size()); ++uid) {
                if (uniques[uid].len == 0u) continue;
                const uint64_t uh = uniq_hashes[uid];
                const uint64_t gen_tag = gen_hi | ((uh >> 32u) & 0xFFFFULL) << 32u;
                uint32_t slot = static_cast<uint32_t>(uh) & mask;
                while ((ht_packed[slot] & 0xFFFF000000000000ULL) == gen_hi) {
                    slot = (slot + 1u) & mask;
                }
                ht_packed[slot] = gen_tag | static_cast<uint64_t>(uid);
            }
        }
    };

    uint32_t prev_uid = 0xFFFFFFFFu;
    uint32_t prev_off = 0u;
    uint32_t prev_len = 0u;

    for (uint32_t r = 0u; r < n; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        if (!valid) {
            ++null_count;
            row_rep[r] = 0xFFFFFFFFu;
            continue;
        }
        const uint32_t b0 = in.offsets[r];
        const uint32_t blen = in.offsets[r + 1u] - b0;
        if (blen == 0u) {
            if (out_agg) ++empty_cnt;
            if (!has_valid) {
                min_p8 = 0ULL;
                max_p8 = 0ULL;
                has_valid = true;
            } else {
                min_p8 = 0ULL;
            }
            if (!dict_aborted) {
                if (empty_uid == 0xFFFFFFFFu) {
                    const uint32_t new_id = static_cast<uint32_t>(uniques.size());
                    if (new_id >= abort_limit) {
                        dict_aborted = true;
                        add_bloom_str(nullptr, 0u);
                    } else {
                        empty_uid = new_id;
                        uniques.push_back(UniqueStrRef{0ULL, b0, 0u, new_id});
                        uniq_hashes.push_back(0ULL);
                        row_rep[r] = new_id;
                    }
                } else {
                    row_rep[r] = empty_uid;
                }
            } else {
                add_bloom_str(nullptr, 0u);
            }
            continue;
        }

        const uint8_t *sp = in.bytes + b0;
        // Adjacent-duplicate fast path: skips prefix8, hashing, and hash-table probe completely!
        if (!dict_aborted && prev_uid != 0xFFFFFFFFu && blen == prev_len &&
            std::memcmp(sp, in.bytes + prev_off, blen) == 0) {
            row_rep[r] = prev_uid;
            continue;
        }

        if (!dict_aborted) {
            uint64_t p8 = 0ULL;
            uint64_t local_asc = 0ULL;
            const uint64_t h = FastDedupHashPrefixAscii64(sp, blen, p8, local_asc);
            if (!has_valid) {
                min_p8 = p8;
                max_p8 = p8;
                has_valid = true;
            } else {
                if (p8 < min_p8) min_p8 = p8;
                if (p8 > max_p8) max_p8 = p8;
            }
            has_non_empty = true;

            const uint64_t gen_tag = gen_hi | (((h >> 32u) & 0xFFFFULL) << 32u);
            const uint64_t gen_tag_hi = gen_tag >> 32u;
            const uint32_t mask = ht_cap - 1u;
            uint32_t slot = static_cast<uint32_t>(h) & mask;
            for (;;) {
                const uint64_t entry = ht_packed[slot];
                if ((entry & 0xFFFF000000000000ULL) != gen_hi) {
                    const uint32_t new_id = static_cast<uint32_t>(uniques.size());
                    if (new_id >= abort_limit) {
                        dict_aborted = true;
                        prev_uid = 0xFFFFFFFFu;
                        add_bloom_str(sp, blen);
                        ascii_or |= local_asc;
                        break;
                    }
                    ht_packed[slot] = gen_tag | static_cast<uint64_t>(new_id);
                    uniques.push_back(UniqueStrRef{p8, b0, blen, new_id});
                    uniq_hashes.push_back(h);
                    row_rep[r] = new_id;
                    prev_uid = new_id;
                    prev_off = b0;
                    prev_len = blen;
                    total_dict_bytes += blen;
                    if (blen > max_str_len) max_str_len = blen;
                    ascii_or |= local_asc;
                    grow_ht_if_needed(r);
                    break;
                }
                if ((entry >> 32u) == gen_tag_hi) {
                    const uint32_t uid = static_cast<uint32_t>(entry & 0xFFFFFFFFULL);
                    const UniqueStrRef &u = uniques[uid];
                    if (u.len == blen && u.prefix8 == p8 &&
                        (blen <= 8u ||
                         std::memcmp(in.bytes + u.off + 8u, sp + 8u, blen - 8u) == 0)) {
                        row_rep[r] = uid;
                        prev_uid = uid;
                        prev_off = u.off;
                        prev_len = blen;
                        break;
                    }
                }
                slot = (slot + 1u) & mask;
            }
        } else {
            const uint64_t p8 = TzdbStrPrefix8At(sp, blen, 0u);
            if (!has_valid) {
                min_p8 = p8;
                max_p8 = p8;
                has_valid = true;
            } else {
                if (p8 < min_p8) min_p8 = p8;
                if (p8 > max_p8) max_p8 = p8;
            }
            has_non_empty = true;
            add_bloom_str(sp, blen);
            if ((ascii_or & 0x8080808080808080ULL) == 0ULL) {
                ascii_or |= AccumAsciiMaskBytes(sp, blen);
            }
        }
    }

    // Add collected unique entries into ZoneMap bloom64 (stops early once saturated).
    for (size_t ui = 0u; ui < uniques.size() && !bloom_sat; ++ui) {
        const UniqueStrRef &u = uniques[ui];
        const uint8_t *sp = (u.len > 0u) ? (in.bytes + u.off) : nullptr;
        add_bloom_str(sp, u.len);
    }

    if (out_agg) {
        out_agg->empty_str_count = empty_cnt;
        out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
    }

    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if ((ascii_or & 0x8080808080808080ULL) == 0ULL) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    }
    if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        out_desc.zone_map.min_str8 = min_p8;
        out_desc.zone_map.max_str8 = max_p8;
    }

    if (!has_valid) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        if (out_subpage) {
            InitWholeRgSubPageEntry(n, 0u, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        }
        return;
    }

    RawPodBuf<uint8_t> &inner = tl.inner_buf;

    // Single unique string -> TZDB_INNER_VARCHAR_CONSTANT.
    if (!dict_aborted && uniques.size() == 1u) {
        const bool need_vbits = (null_count > 0ULL);
        const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
        const UniqueStrRef &u = uniques[0];
        TzdbInnerVarcharConstHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = n;
        hdr.str_len = u.len;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + u.len;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        if (u.len > 0u) std::memcpy(inner.data() + sizeof(hdr), in.bytes + u.off, u.len);
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_desc.extra_u32_0 = 2u;
        out_desc.extra_u32_1 = u.len;
        out_desc.zone_map.distinct_count = 1u;
        out_desc.uncompressed_bytes = total;
        std::vector<uint32_t> sub_ends(1u, total);
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                   out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        if (out_subpage) {
            InitWholeRgSubPageEntry(n, out_desc.compressed_bytes, TZDB_INNER_VARCHAR_CONSTANT,
                                    *out_subpage);
        }
        return;
    }

    // High-uniqueness columns (>85% unique) -> VARCHAR_RAW with substream-aligned Zstd/LZ4.
    if (dict_aborted || total_dict_bytes > 0x7FFFFFFFULL) {
        const bool need_vbits = (null_count > 0ULL);
        const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
        TzdbInnerVarcharRawHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = n;
        hdr.total_bytes = in.bytes_len;
        const size_t off_bytes = (static_cast<size_t>(n) + 1u) * sizeof(uint32_t);
        const uint32_t data_bytes =
            static_cast<uint32_t>(sizeof(hdr) + off_bytes + static_cast<size_t>(in.bytes_len));
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        std::memcpy(inner.data() + sizeof(hdr), in.offsets, off_bytes);
        if (in.bytes_len > 0u) {
            std::memcpy(inner.data() + sizeof(hdr) + off_bytes, in.bytes, in.bytes_len);
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        std::vector<uint32_t> sub_ends;
        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr) + off_bytes));
        sub_ends.push_back(total);
        out_desc.inner_codec = TZDB_INNER_VARCHAR_RAW;
        out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_desc.extra_u32_0 = n + 1u;
        out_desc.extra_u32_1 = in.bytes_len;
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                               out_desc, emit_subpage_index, out_bytes,
                                               out_desc.outer_codec, out_subpage);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    // Sorted Dictionary: exact 2-level MSB radix + shifted inline uint64_t prefix8 sort.
    const uint32_t num_u = static_cast<uint32_t>(uniques.size());
    SortUniqueStrRefsRadix(uniques, tl.uniques_tmp, in.bytes, has_non_empty);

    tl.uid_to_code.resize(num_u);
    uint32_t *uid_to_code = tl.uid_to_code.data();
    uint32_t empty_code = TZDB_NO_EMPTY_CODE;
    for (uint32_t i = 0u; i < num_u; ++i) {
        const uint32_t code = i + 1u;
        uid_to_code[uniques[i].uniq_idx] = code;
        if (uniques[i].len == 0u) empty_code = code;
    }

    const uint32_t dict_entries = num_u + 1u;
    const uint32_t code_bytes = (dict_entries <= 256u) ? 1u : ((dict_entries <= 65536u) ? 2u : 3u);
    const uint32_t dict_bytes_u32 = static_cast<uint32_t>(total_dict_bytes);
    const uint32_t codes_total = code_bytes * n;

    // Emit sorted raw backwards dictionary (ends_mode = 1 for uint16 lens, bytes_backwards = 1):
    // sorting puts shared prefixes adjacent so 512 KiB Zstd LZ77 achieves within ~2-4% of
    // Front-Coding compression while GPU decode stays pure D2D memcpy + parallel hash (no serial
    // per-group Front-Coded string reconstruction kernel on GPU). Reader retains full ends_mode==2
    // backwards compatibility.
    const bool use_fc_dict = false;
    const uint32_t fc_num_groups = 0u;
    const uint32_t fc_stream_bytes = 0u;

    uint32_t ends_bytes = 0u;
    uint32_t ends_padded = 0u;
    uint32_t dict_payload_padded = 0u;
    TzdbInnerVarcharDictSubstreamHeader sh;
    std::memset(&sh, 0, sizeof(sh));
    sh.num_rows = n;
    sh.dict_entries = dict_entries;
    sh.total_dict_bytes = dict_bytes_u32;
    sh.empty_code = empty_code;
    sh.code_bytes = code_bytes;
    sh.has_null = (null_count > 0ULL) ? 1u : 0u;

    if (use_fc_dict) {
        ends_bytes = fc_num_groups * 8u;
        ends_padded = tzdb_align_up_u32(ends_bytes, 8u);
        dict_payload_padded = tzdb_align_up_u32(fc_stream_bytes, 8u);
        sh.ends_bytes = ends_bytes;
        sh.bytes_backwards = 2u;
        sh.ends_mode = 2u;
        sh.fc_stream_bytes = fc_stream_bytes;
    } else {
        const uint8_t ends_mode = (max_str_len <= 65535u) ? 1u : 0u;
        ends_bytes = (ends_mode == 1u) ? (dict_entries * 2u) : (dict_entries * 4u);
        ends_padded = tzdb_align_up_u32(ends_bytes, 8u);
        dict_payload_padded = tzdb_align_up_u32(dict_bytes_u32, 8u);
        sh.ends_bytes = ends_bytes;
        sh.bytes_backwards = 1u;
        sh.ends_mode = ends_mode;
        sh.fc_stream_bytes = 0u;
    }

    const uint32_t total = static_cast<uint32_t>(sizeof(TzdbInnerVarcharDictSubstreamHeader)) +
                           ends_padded + dict_payload_padded + codes_total;
    inner.resize(total);
    std::memcpy(inner.data(), &sh, sizeof(sh));
    uint8_t *ends_ptr = inner.data() + sizeof(sh);
    uint8_t *dict_ptr = ends_ptr + ends_padded;
    uint8_t *codes_ptr = dict_ptr + dict_payload_padded;

    if (ends_padded > ends_bytes) {
        std::memset(ends_ptr + ends_bytes, 0, ends_padded - ends_bytes);
    }

    if (use_fc_dict) {
        const size_t ro_bytes = static_cast<size_t>(fc_num_groups) * 4u;
        std::memcpy(ends_ptr, tl.fc_ro.data(), ro_bytes);
        std::memcpy(ends_ptr + ro_bytes, tl.fc_roo.data(), ro_bytes);
        if (fc_stream_bytes > 0u) {
            std::memcpy(dict_ptr, tl.fc_buf.data(), fc_stream_bytes);
        }
        if (dict_payload_padded > fc_stream_bytes) {
            std::memset(dict_ptr + fc_stream_bytes, 0, dict_payload_padded - fc_stream_bytes);
        }
    } else {
        if (dict_payload_padded > dict_bytes_u32) {
            std::memset(dict_ptr + dict_bytes_u32, 0, dict_payload_padded - dict_bytes_u32);
        }
        uint32_t cum = 0u;
        if (sh.ends_mode == 1u) {
            uint16_t *lens = reinterpret_cast<uint16_t *>(ends_ptr);
            lens[0] = 0u;
            for (uint32_t i = 0u; i < num_u; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                if (i + 4u < num_u) {
                    __builtin_prefetch(in.bytes + uniques[i + 4u].off, 0, 0);
                }
#endif
                const uint32_t len = uniques[i].len;
                lens[i + 1u] = static_cast<uint16_t>(len);
                cum += len;
                if (len > 0u) {
                    std::memcpy(dict_ptr + (dict_bytes_u32 - cum), in.bytes + uniques[i].off, len);
                }
            }
        } else {
            uint32_t *ends = reinterpret_cast<uint32_t *>(ends_ptr);
            ends[0] = 0u;
            for (uint32_t i = 0u; i < num_u; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                if (i + 4u < num_u) {
                    __builtin_prefetch(in.bytes + uniques[i + 4u].off, 0, 0);
                }
#endif
                const uint32_t len = uniques[i].len;
                cum += len;
                ends[i + 1u] = cum;
                if (len > 0u) {
                    std::memcpy(dict_ptr + (dict_bytes_u32 - cum), in.bytes + uniques[i].off, len);
                }
            }
        }
    }

    if (null_count == 0ULL) {
        if (code_bytes == 1u) {
            for (uint32_t r = 0u; r < n; ++r) {
                codes_ptr[r] = static_cast<uint8_t>(uid_to_code[row_rep[r]]);
            }
        } else if (code_bytes == 2u) {
            uint8_t *p0 = codes_ptr;
            uint8_t *p1 = codes_ptr + n;
            uint8_t tile0[64];
            uint8_t tile1[64];
            for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                const uint32_t take = std::min<uint32_t>(64u, n - r0);
                for (uint32_t i = 0u; i < take; ++i) {
                    const uint32_t c = uid_to_code[row_rep[r0 + i]];
                    tile0[i] = static_cast<uint8_t>(c & 0xFFu);
                    tile1[i] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
                }
                std::memcpy(p0 + r0, tile0, take);
                std::memcpy(p1 + r0, tile1, take);
            }
        } else {
            uint8_t *p0 = codes_ptr;
            uint8_t *p1 = codes_ptr + n;
            uint8_t *p2 = codes_ptr + static_cast<size_t>(n) * 2u;
            uint8_t tile0[64];
            uint8_t tile1[64];
            uint8_t tile2[64];
            for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                const uint32_t take = std::min<uint32_t>(64u, n - r0);
                for (uint32_t i = 0u; i < take; ++i) {
                    const uint32_t c = uid_to_code[row_rep[r0 + i]];
                    tile0[i] = static_cast<uint8_t>(c & 0xFFu);
                    tile1[i] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
                    tile2[i] = static_cast<uint8_t>((c >> 16u) & 0xFFu);
                }
                std::memcpy(p0 + r0, tile0, take);
                std::memcpy(p1 + r0, tile1, take);
                std::memcpy(p2 + r0, tile2, take);
            }
        }
    } else if (code_bytes == 1u) {
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            codes_ptr[r] = (uid == 0xFFFFFFFFu) ? 0u : static_cast<uint8_t>(uid_to_code[uid]);
        }
    } else if (code_bytes == 2u) {
        uint8_t *p0 = codes_ptr;
        uint8_t *p1 = codes_ptr + n;
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            const uint32_t c = (uid == 0xFFFFFFFFu) ? 0u : uid_to_code[uid];
            p0[r] = static_cast<uint8_t>(c & 0xFFu);
            p1[r] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
        }
    } else {
        uint8_t *p0 = codes_ptr;
        uint8_t *p1 = codes_ptr + n;
        uint8_t *p2 = codes_ptr + static_cast<size_t>(n) * 2u;
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            const uint32_t c = (uid == 0xFFFFFFFFu) ? 0u : uid_to_code[uid];
            p0[r] = static_cast<uint8_t>(c & 0xFFu);
            p1[r] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
            p2[r] = static_cast<uint8_t>((c >> 16u) & 0xFFu);
        }
    }

    // Substream-aligned 128 KiB outer boundaries: [hdr+ends], [dict/fc_stream], [code planes]
    std::vector<uint32_t> sub_ends;
    const uint32_t off_bytes = static_cast<uint32_t>(sizeof(sh)) + ends_padded;
    const uint32_t off_codes = off_bytes + dict_payload_padded;
    sub_ends.push_back(off_bytes);
    if (dict_payload_padded > 0u) sub_ends.push_back(off_codes);
    for (uint32_t b = 0u; b < code_bytes; ++b) {
        sub_ends.push_back(off_codes + (b + 1u) * n);
    }

    out_desc.inner_codec = TZDB_INNER_VARCHAR_DICT_SUBSTREAM;
    out_desc.validity_mode = (null_count > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = dict_entries;
    out_desc.extra_u32_1 = dict_bytes_u32;
    out_desc.zone_map.distinct_count = num_u;
    out_desc.uncompressed_bytes = total;
    CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                           out_desc, emit_subpage_index, out_bytes,
                                           out_desc.outer_codec, out_subpage);
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
}

// ============================================================================
// Cross-Column Fixed Ref-Delta & VARCHAR Ref-Mask Encoders
// ============================================================================

// General depth-1 same-width cross-column fixed residual selector (microsecond sample probe
// with 16-sample early reject and zero-division bitmask precheck).
int SelectFixedRefDeltaTarget(const std::vector<FlattenedColumn> &cols,
                              const std::vector<TzdbColSchema> &schemas, uint32_t c,
                              uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col) {
    if (rg_rows < 256u || c == 0u) return -1;
    const TzdbColSchema &sc = schemas[c];
    const uint32_t eb = sc.type_width;
    if ((eb != 4u && eb != 8u) || IsTzdbFixedFloating(sc.logical_type)) return -1;
    const FlattenedColumn &fc = cols[c];
    if (fc.all_null || fc.all_constant) return -1;

    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
    const uint8_t *cdata = fc.fixed_bytes.data();
    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;

    // 64-row hash-jittered sample to discover the best strictly-earlier non-ref base column of identical width.
    const uint32_t kSamples = 64u;
    const uint32_t stride = rg_rows / kSamples;
    uint32_t s_rows[64];
    uint64_t s_cvals[64];
    uint32_t n_samp = 0u;
    uint64_t c_min_u = std::numeric_limits<uint64_t>::max();
    uint64_t c_max_u = 0ULL;
    int64_t c_min_s = std::numeric_limits<int64_t>::max();
    int64_t c_max_s = std::numeric_limits<int64_t>::min();
    uint32_t c_scale_1e6 = 1u;
    for (uint32_t i = 0u; i < kSamples; ++i) {
        const uint32_t jitter = ((i * 2654435761u) >> 24u) % (stride > 0u ? stride : 1u);
        const uint32_t r = (i * stride + jitter) % rg_rows;
        if (c_has_null && !BitValid(c_vbits, r)) continue;
        const uint64_t cv = LoadFixedU64Cpu(cdata + static_cast<size_t>(r) * eb, eb, is_signed);
        s_rows[n_samp] = r;
        s_cvals[n_samp] = cv;
        if (n_samp > 0u && c_scale_1e6 != 0u) {
            const uint64_t ad = (cv >= s_cvals[0]) ? (cv - s_cvals[0]) : (s_cvals[0] - cv);
            if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) c_scale_1e6 = 0u;
        }
        if (is_signed) {
            const int64_t sv = static_cast<int64_t>(cv);
            if (sv < c_min_s) c_min_s = sv;
            if (sv > c_max_s) c_max_s = sv;
        } else {
            if (cv < c_min_u) c_min_u = cv;
            if (cv > c_max_u) c_max_u = cv;
        }
        ++n_samp;
    }
    if (n_samp < 32u) return -1;

    const uint64_t c_range = is_signed ? (static_cast<uint64_t>(c_max_s) - static_cast<uint64_t>(c_min_s))
                                       : (c_max_u - c_min_u);
    const uint64_t c_range_eff = c_scale_1e6 ? (c_range / 1000000ULL) : c_range;
    const uint32_t c_bytes_eff = ActiveBytesForMaxU64(c_range_eff, eb);
    if (c_bytes_eff <= 1u) return -1;

    int best_ref = -1;
    uint32_t best_score = 0u; // higher = better savings
    for (uint32_t ref = 0u; ref < c; ++ref) {
        if (is_ref_col[ref] != 0u) continue;
        const TzdbColSchema &rsc = schemas[ref];
        if (rsc.type_width != eb || IsTzdbFixedFloating(rsc.logical_type)) continue;
        const FlattenedColumn &rfc = cols[ref];
        if (rfc.all_null || rfc.all_constant || rfc.has_null) continue;
        const uint8_t *rdata = rfc.fixed_bytes.data();

        uint32_t eq_cnt = 0u;
        uint32_t const_diff_cnt = 0u;
        int64_t first_d = 0LL;
        int64_t min_d = std::numeric_limits<int64_t>::max();
        int64_t max_d = std::numeric_limits<int64_t>::min();
        uint32_t d_scale_1e6 = 1u;
        bool early_rejected = false;
        for (uint32_t i = 0u; i < n_samp; ++i) {
            const uint32_t r = s_rows[i];
            const uint64_t rv = LoadFixedU64Cpu(rdata + static_cast<size_t>(r) * eb, eb, is_signed);
            uint64_t diff_u = s_cvals[i] - rv;
            int64_t d = (eb == 4u) ? static_cast<int64_t>(static_cast<int32_t>(diff_u & 0xFFFFFFFFULL))
                                   : static_cast<int64_t>(diff_u);
            if (d == 0LL) ++eq_cnt;
            if (i == 0u) {
                first_d = d;
                const_diff_cnt = 1u;
            } else {
                if (d == first_d) ++const_diff_cnt;
                if (d_scale_1e6 != 0u) {
                    const uint64_t ad = (d >= first_d)
                                            ? (static_cast<uint64_t>(d) - static_cast<uint64_t>(first_d))
                                            : (static_cast<uint64_t>(first_d) - static_cast<uint64_t>(d));
                    if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) d_scale_1e6 = 0u;
                }
            }
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
            if (i == 15u && n_samp >= 32u) {
                // Fast 16-sample early reject for uncorrelated column pairs (skips 75% of random loads).
                const uint64_t pr = static_cast<uint64_t>(max_d) - static_cast<uint64_t>(min_d);
                const uint32_t pb = ActiveBytesForMaxU64(d_scale_1e6 ? (pr / 1000000ULL) : pr, eb);
                if (const_diff_cnt < 4u && eq_cnt < 2u && pb + 1u >= c_bytes_eff) {
                    early_rejected = true;
                    break;
                }
            }
        }
        if (early_rejected) continue;
        const uint64_t d_range = static_cast<uint64_t>(max_d) - static_cast<uint64_t>(min_d);
        const uint64_t d_range_eff = d_scale_1e6 ? (d_range / 1000000ULL) : d_range;
        const uint32_t d_bytes_eff = ActiveBytesForMaxU64(d_range_eff, eb);

        uint32_t score = 0u;
        if (const_diff_cnt * 100u >= n_samp * 75u) {
            score = 1000u + const_diff_cnt;
        } else if (eq_cnt * 100u >= n_samp * 50u) {
            score = 500u + eq_cnt;
        } else if (d_bytes_eff + 1u < c_bytes_eff) {
            score = 200u + (c_bytes_eff - d_bytes_eff) * 50u;
        }
        if (score > best_score) {
            best_score = score;
            best_ref = static_cast<int>(ref);
        }
    }
    return best_ref;
}

bool EncodeFixedRefDeltaWithTarget(const std::vector<FlattenedColumn> &cols,
                                   const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                   uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                   std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                   TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage) {
    const TzdbColSchema &sc = schemas[c];
    const uint32_t eb = sc.type_width;
    const FlattenedColumn &fc = cols[c];
    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
    const uint8_t *cdata = fc.fixed_bytes.data();
    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint8_t *rdata = cols[ref_idx].fixed_bytes.data();

    // Compute exact modular residual array + exact original column ZoneMap (& optional AggStats).
    const bool want_agg = (out_agg != nullptr);
    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    RawPodBuf<uint8_t> &res_raw = tl.ref_scratch0;
    if (c_has_null) {
        res_raw.assign_zero(static_cast<size_t>(rg_rows) * eb);
    } else {
        res_raw.resize_uninit(static_cast<size_t>(rg_rows) * eb);
    }
    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool bloom_sat = false;
    bool has_valid = false;
    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max();
    uint64_t max_u64 = 0ULL;
    uint64_t sum_lo = 0ULL;
    int64_t sum_hi = 0LL;
    uint32_t min_count = 0u;
    uint32_t max_count = 0u;
    uint32_t c_zero_cnt = 0u;
    uint32_t res_zero_cnt = 0u;
    uint32_t res_const_cnt = 0u;
    int64_t res_first_d = 0LL;
    int64_t res_min_d = std::numeric_limits<int64_t>::max();
    int64_t res_max_d = std::numeric_limits<int64_t>::min();
    uint32_t res_d_scale_1e6 = 1u;
    uint32_t c_full_scale_1e6 = 1u;
    uint64_t c_first_val = 0ULL;
    bool res_has_first = false;

    for (uint32_t r = 0u; r < rg_rows; ++r) {
        if (c_has_null && !BitValid(c_vbits, r)) {
            ++null_count;
            continue;
        }
        const uint8_t *cvp = cdata + static_cast<size_t>(r) * eb;
        const uint8_t *rvp = rdata + static_cast<size_t>(r) * eb;
        const uint64_t raw = LoadFixedU64Cpu(cvp, eb, is_signed);
        if (raw == 0ULL) ++c_zero_cnt;
        if (!bloom_sat) {
            const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_mix64(raw));
            if (nb != bloom) {
                bloom = nb;
                if (TzdbPopcount64(bloom) >= 60u) {
                    bloom = ~0ULL;
                    bloom_sat = true;
                }
            }
        }
        if (is_signed) {
            const int64_t sv = static_cast<int64_t>(raw);
            if (want_agg) AddSignedTo128(sum_lo, sum_hi, sv);
            if (!has_valid) {
                min_i64 = max_i64 = sv;
                min_count = max_count = 1u;
                c_first_val = raw;
                has_valid = true;
            } else {
                if (c_full_scale_1e6 != 0u) {
                    const uint64_t ad = (raw >= c_first_val) ? (raw - c_first_val) : (c_first_val - raw);
                    if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) c_full_scale_1e6 = 0u;
                }
                if (want_agg) {
                    if (sv < min_i64) { min_i64 = sv; min_count = 1u; }
                    else if (sv == min_i64) { ++min_count; }
                    if (sv > max_i64) { max_i64 = sv; max_count = 1u; }
                    else if (sv == max_i64) { ++max_count; }
                } else {
                    if (sv < min_i64) min_i64 = sv;
                    if (sv > max_i64) max_i64 = sv;
                }
            }
        } else {
            if (want_agg) AddUnsignedTo128(sum_lo, sum_hi, raw);
            if (!has_valid) {
                min_u64 = max_u64 = raw;
                min_count = max_count = 1u;
                c_first_val = raw;
                has_valid = true;
            } else {
                if (c_full_scale_1e6 != 0u) {
                    const uint64_t ad = (raw >= c_first_val) ? (raw - c_first_val) : (c_first_val - raw);
                    if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) c_full_scale_1e6 = 0u;
                }
                if (want_agg) {
                    if (raw < min_u64) { min_u64 = raw; min_count = 1u; }
                    else if (raw == min_u64) { ++min_count; }
                    if (raw > max_u64) { max_u64 = raw; max_count = 1u; }
                    else if (raw == max_u64) { ++max_count; }
                } else {
                    if (raw < min_u64) min_u64 = raw;
                    if (raw > max_u64) max_u64 = raw;
                }
            }
        }
        int64_t ds = 0LL;
        if (eb == 4u) {
            uint32_t cv32 = 0u, rv32 = 0u;
            std::memcpy(&cv32, cvp, 4u);
            std::memcpy(&rv32, rvp, 4u);
            const uint32_t diff32 = cv32 - rv32;
            if (diff32 == 0u) ++res_zero_cnt;
            ds = static_cast<int64_t>(static_cast<int32_t>(diff32));
            std::memcpy(res_raw.data() + static_cast<size_t>(r) * 4u, &diff32, 4u);
        } else {
            uint64_t cv64 = 0ULL, rv64 = 0ULL;
            std::memcpy(&cv64, cvp, 8u);
            std::memcpy(&rv64, rvp, 8u);
            const uint64_t diff64 = cv64 - rv64;
            if (diff64 == 0ULL) ++res_zero_cnt;
            ds = static_cast<int64_t>(diff64);
            std::memcpy(res_raw.data() + static_cast<size_t>(r) * 8u, &diff64, 8u);
        }
        if (!res_has_first) {
            res_first_d = ds;
            res_min_d = res_max_d = ds;
            res_const_cnt = 1u;
            res_has_first = true;
        } else {
            if (ds == res_first_d) ++res_const_cnt;
            if (res_d_scale_1e6 != 0u) {
                const uint64_t ad = (ds >= res_first_d)
                                        ? (static_cast<uint64_t>(ds) - static_cast<uint64_t>(res_first_d))
                                        : (static_cast<uint64_t>(res_first_d) - static_cast<uint64_t>(ds));
                if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) res_d_scale_1e6 = 0u;
            }
            if (ds < res_min_d) res_min_d = ds;
            if (ds > res_max_d) res_max_d = ds;
        }
    }
    if (!has_valid) return false;

    const uint64_t full_c_range =
        is_signed ? (static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64))
                  : (max_u64 - min_u64);
    const uint32_t full_c_bytes =
        ActiveBytesForMaxU64(c_full_scale_1e6 ? (full_c_range / 1000000ULL) : full_c_range, eb);
    const uint64_t full_d_range =
        static_cast<uint64_t>(res_max_d) - static_cast<uint64_t>(res_min_d);
    const uint32_t full_d_bytes =
        ActiveBytesForMaxU64(res_d_scale_1e6 ? (full_d_range / 1000000ULL) : full_d_range, eb);
    const bool strong_const_diff =
        (res_const_cnt * 100ULL >= static_cast<uint64_t>(rg_rows) * 75ULL);
    const bool strong_zero_collapse =
        (res_zero_cnt * 100ULL >= static_cast<uint64_t>(rg_rows) * 65ULL) &&
        (res_zero_cnt > c_zero_cnt) &&
        ((res_zero_cnt - c_zero_cnt) * 100ULL >= static_cast<uint64_t>(rg_rows) * 35ULL);
    const bool strong_width_shrink = (full_d_bytes + 1u < full_c_bytes);
    if (!strong_const_diff && !strong_zero_collapse && !strong_width_shrink) {
        return false;
    }

    // Encode residual using standard inner encoders (outer NONE here; single outer pass below).
    TzdbFixedEncodeInput res_in;
    std::memset(&res_in, 0, sizeof(res_in));
    res_in.data = res_raw.data();
    res_in.valid_bits = nullptr;
    res_in.row_start = 0ULL;
    res_in.row_count = rg_rows;
    res_in.elem_bytes = eb;
    res_in.logical_type = (eb == 4u) ? TZDB_TYPE_INT32 : TZDB_TYPE_INT64;
    res_in.is_signed = 1u;
    res_in.is_floating = 0u;
    res_in.has_null = 0u;

    std::vector<uint8_t> res_inner;
    TzdbChunkDesc res_desc;
    EncodeFixedRgFastCpu(res_in, TENZZA_TZDB_OUTER_PREF_NONE, res_inner, res_desc, nullptr);
    if (res_desc.inner_codec == TZDB_INNER_RAW_FIXED || res_inner.empty() ||
        (!strong_zero_collapse && !strong_const_diff &&
         static_cast<uint64_t>(res_inner.size()) * 100ULL >=
             static_cast<uint64_t>(rg_rows) * static_cast<uint64_t>(full_c_bytes) * 70ULL)) {
        return false;
    }

    const bool need_vbits = (null_count > 0ULL);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(rg_rows) : 0u;
    TzdbInnerFixedRefDeltaHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = rg_rows;
    hdr.elem_bytes = eb;
    hdr.ref_col_idx = ref_idx;
    hdr.residual_bytes = static_cast<uint32_t>(res_inner.size());
    hdr.residual_codec = res_desc.inner_codec;
    hdr.residual_val_mode = TZDB_VAL_ALL_VALID;

    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + hdr.residual_bytes;
    const uint32_t total =
        need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    RawPodBuf<uint8_t> &inner = tl.ref_scratch1;
    inner.resize_uninit(total);
    if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
        std::memset(inner.data() + data_bytes, 0, tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
    }
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + sizeof(hdr), res_inner.data(), res_inner.size());
    if (need_vbits) {
        std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), c_vbits, vbytes);
    }

    std::memset(&out_desc, 0, sizeof(out_desc));
    out_desc.row_start = 0ULL;
    out_desc.row_count = rg_rows;
    out_desc.inner_codec = TZDB_INNER_FIXED_REF_DELTA;
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = ref_idx;
    out_desc.extra_u32_1 = eb;
    out_desc.uncompressed_bytes = total;
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    out_desc.zone_map.has_min_max = 1u;
    if (is_signed) {
        out_desc.zone_map.min_i64 = min_i64;
        out_desc.zone_map.max_i64 = max_i64;
    } else {
        out_desc.zone_map.is_unsigned = 1u;
        std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u);
        std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u);
    }

    if (out_agg) {
        std::memset(out_agg, 0, sizeof(*out_agg));
        out_agg->sum_lo = sum_lo;
        out_agg->sum_hi = sum_hi;
        out_agg->min_count = min_count;
        out_agg->max_count = max_count;
        out_agg->ref_col_idx = ref_idx;
        out_agg->flags =
            TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT | TZDB_RG_AGG_FLAG_HAS_REF_COL;
    }

    std::vector<uint32_t> sub_ends;
    sub_ends.push_back(data_bytes);
    if (need_vbits) sub_ends.push_back(total);
    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                               out_desc.outer_codec);
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    if (out_subpage) {
        InitWholeRgSubPageEntry(rg_rows, out_desc.compressed_bytes, TZDB_INNER_FIXED_REF_DELTA,
                                *out_subpage);
    }
    return true;
}

bool TryEncodeFixedRefDeltaFastCpu(const std::vector<FlattenedColumn> &cols,
                                   const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                   uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col,
                                   uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                   TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg,
                                   TzdbRgSubPageEntry *out_subpage) {
    const int best_ref = SelectFixedRefDeltaTarget(cols, schemas, c, rg_rows, is_ref_col);
    if (best_ref < 0) return false;
    return EncodeFixedRefDeltaWithTarget(cols, schemas, c, static_cast<uint32_t>(best_ref),
                                         rg_rows, outer_codec_pref, out_bytes, out_desc, out_agg,
                                         out_subpage);
}

// General depth-1 cross-column VARCHAR equality/empty-mask selector & encoder.
int SelectVarcharRefMaskTarget(const std::vector<FlattenedColumn> &cols,
                               const std::vector<TzdbColSchema> &schemas, uint32_t c,
                               uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col) {
    if (rg_rows < 256u || c == 0u) return -1;
    const FlattenedColumn &fc = cols[c];
    if (fc.all_null || fc.all_constant || fc.str_bytes.size() < 32768u) return -1;

    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint32_t *c_offs = fc.str_offsets.data();
    const uint8_t *c_bytes = fc.str_bytes.data();

    const uint32_t kSamples = 64u;
    const uint32_t stride = rg_rows / kSamples;
    int best_ref = -1;
    uint64_t best_saved = 0ULL;

    for (uint32_t ref = 0u; ref < c; ++ref) {
        if (is_ref_col[ref] != 0u || schemas[ref].logical_type != TZDB_TYPE_VARCHAR) continue;
        const FlattenedColumn &rfc = cols[ref];
        if (rfc.all_null || rfc.all_constant) continue;
        const bool r_has_null = rfc.has_null;
        const uint64_t *r_vbits = r_has_null ? rfc.valid_bits.data() : nullptr;
        const uint32_t *r_offs = rfc.str_offsets.data();
        const uint8_t *r_bytes = rfc.str_bytes.empty() ? nullptr : rfc.str_bytes.data();

        uint64_t samp_bytes = 0ULL;
        uint64_t eq_ref_bytes = 0ULL;
        uint32_t match_or_empty = 0u;
        bool early_rejected = false;
        for (uint32_t i = 0u; i < kSamples; ++i) {
            const uint32_t r = i * stride;
            if (r >= rg_rows) break;
            const bool vc = !c_has_null || BitValid(c_vbits, r);
            if (!vc) {
                ++match_or_empty;
                continue;
            }
            const uint32_t cl0 = c_offs[r];
            const uint32_t clen = c_offs[r + 1u] - cl0;
            samp_bytes += clen;
            if (clen == 0u) {
                ++match_or_empty;
                continue;
            }
            const bool vr = !r_has_null || BitValid(r_vbits, r);
            if (vr) {
                const uint32_t rl0 = r_offs[r];
                const uint32_t rlen = r_offs[r + 1u] - rl0;
                if (rlen == clen && std::memcmp(c_bytes + cl0, r_bytes + rl0, clen) == 0) {
                    eq_ref_bytes += clen;
                    ++match_or_empty;
                }
            }
            if (i == 31u && eq_ref_bytes == 0ULL && match_or_empty == 0u) {
                // Impossible to reach match_or_empty >= 32 across remaining 32 samples if eq_ref==0
                // and already 0/32 matches; skip remaining half!
                early_rejected = true;
                break;
            }
        }
        if (early_rejected) continue;
        if (samp_bytes > 0ULL && eq_ref_bytes * 100ULL >= samp_bytes * 35ULL &&
            match_or_empty >= 32u && eq_ref_bytes > best_saved) {
            best_saved = eq_ref_bytes;
            best_ref = static_cast<int>(ref);
        }
    }
    return best_ref;
}

bool EncodeVarcharRefMaskWithTarget(const std::vector<FlattenedColumn> &cols, uint32_t c,
                                    uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                    std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                    TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage) {
    const FlattenedColumn &fc = cols[c];
    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint32_t *c_offs = fc.str_offsets.data();
    const uint8_t *c_bytes = fc.str_bytes.data();

    const FlattenedColumn &rfc = cols[ref_idx];
    const bool r_has_null = rfc.has_null;
    const uint64_t *r_vbits = r_has_null ? rfc.valid_bits.data() : nullptr;
    const uint32_t *r_offs = rfc.str_offsets.data();
    const uint8_t *r_bytes = rfc.str_bytes.empty() ? nullptr : rfc.str_bytes.data();

    const uint32_t sel_bytes = (rg_rows + 3u) / 4u;
    const uint32_t sel_padded = tzdb_align_up_u32(sel_bytes, 8u);
    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    RawPodBuf<uint8_t> &sel = tl.ref_scratch0;
    sel.assign_zero(sel_padded);
    std::vector<uint32_t> exc_offs;
    exc_offs.reserve(rg_rows / 4u + 16u);
    exc_offs.push_back(0u);
    RawPodBuf<uint8_t> &exc_bytes = tl.ref_scratch1;
    exc_bytes.clear();
    exc_bytes.reserve(fc.str_bytes.size() / 2u);

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool bloom_sat = false;
    uint64_t ascii_or = 0ULL;
    bool has_valid = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max();
    uint64_t max_p8 = 0ULL;
    uint32_t empty_cnt = 0u;

    for (uint32_t r = 0u; r < rg_rows; ++r) {
        const bool vc = !c_has_null || BitValid(c_vbits, r);
        uint8_t code = 0u;
        if (!vc) {
            ++null_count;
            code = 0u;
        } else {
            const uint32_t cl0 = c_offs[r];
            const uint32_t clen = c_offs[r + 1u] - cl0;
            const uint8_t *cp = (clen > 0u) ? (c_bytes + cl0) : nullptr;
            if (clen == 0u && out_agg) ++empty_cnt;
            if (clen > 0u && (ascii_or & 0x8080808080808080ULL) == 0ULL) {
                ascii_or |= AccumAsciiMaskBytes(cp, clen);
            }
            if (!bloom_sat) {
                const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(cp, clen));
                if (nb != bloom) {
                    bloom = nb;
                    if (TzdbPopcount64(bloom) >= 60u) {
                        bloom = ~0ULL;
                        bloom_sat = true;
                    }
                }
            }
            const uint64_t p8 = (clen > 0u) ? TzdbStrPrefix8At(cp, clen, 0u) : 0ULL;
            if (!has_valid) {
                min_p8 = max_p8 = p8;
                has_valid = true;
            } else {
                if (p8 < min_p8) min_p8 = p8;
                if (p8 > max_p8) max_p8 = p8;
            }
            const bool vr = !r_has_null || BitValid(r_vbits, r);
            if (vr) {
                const uint32_t rl0 = r_offs[r];
                const uint32_t rlen = r_offs[r + 1u] - rl0;
                if (rlen == clen && (clen == 0u || std::memcmp(cp, r_bytes + rl0, clen) == 0)) {
                    code = 1u;
                }
            }
            if (code == 0u) {
                if (clen == 0u) {
                    code = 2u;
                } else {
                    code = 3u;
                    exc_bytes.append_raw(cp, clen);
                    exc_offs.push_back(static_cast<uint32_t>(exc_bytes.size()));
                }
            }
        }
        sel[r >> 2u] |= static_cast<uint8_t>(code << ((r & 3u) * 2u));
    }

    if (!has_valid || exc_bytes.size() * 100ULL > fc.str_bytes.size() * 68ULL) {
        return false;
    }

    const uint32_t num_exc = static_cast<uint32_t>(exc_offs.size()) - 1u;
    std::vector<uint8_t> exc_inner;
    TzdbChunkDesc exc_desc;
    std::memset(&exc_desc, 0, sizeof(exc_desc));
    exc_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
    exc_desc.validity_mode = TZDB_VAL_ALL_VALID;
    if (num_exc > 0u) {
        TzdbVarcharEncodeInput ein;
        std::memset(&ein, 0, sizeof(ein));
        ein.offsets = exc_offs.data();
        ein.bytes = exc_bytes.empty() ? nullptr : exc_bytes.data();
        ein.valid_bits = nullptr;
        ein.row_start = 0ULL;
        ein.row_count = num_exc;
        ein.bytes_len = static_cast<uint32_t>(exc_bytes.size());
        ein.has_null = 0u;
        EncodeVarcharRgFastCpu(ein, TENZZA_TZDB_OUTER_PREF_NONE, exc_inner, exc_desc, nullptr);
    }

    TzdbInnerVarcharRefMaskHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = rg_rows;
    hdr.ref_col_idx = ref_idx;
    hdr.num_exceptions = num_exc;
    hdr.exc_inner_bytes = static_cast<uint32_t>(exc_inner.size());
    hdr.total_raw_bytes = static_cast<uint32_t>(fc.str_bytes.size());
    hdr.exc_inner_codec = exc_desc.inner_codec;
    hdr.exc_val_mode = exc_desc.validity_mode;

    const uint32_t total =
        static_cast<uint32_t>(sizeof(hdr)) + sel_padded + hdr.exc_inner_bytes;
    RawPodBuf<uint8_t> &inner = tl.inner_buf;
    inner.resize_uninit(total);
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + sizeof(hdr), sel.data(), sel_padded);
    if (!exc_inner.empty()) {
        std::memcpy(inner.data() + sizeof(hdr) + sel_padded, exc_inner.data(), exc_inner.size());
    }

    std::memset(&out_desc, 0, sizeof(out_desc));
    out_desc.row_start = 0ULL;
    out_desc.row_count = rg_rows;
    out_desc.inner_codec = TZDB_INNER_VARCHAR_REF_MASK;
    out_desc.validity_mode = (null_count > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = rg_rows + 1u;
    out_desc.extra_u32_1 = static_cast<uint32_t>(fc.str_bytes.size());
    out_desc.uncompressed_bytes = total;
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    out_desc.zone_map.has_min_max = 1u;
    out_desc.zone_map.min_str8 = min_p8;
    out_desc.zone_map.max_str8 = max_p8;
    if ((ascii_or & 0x8080808080808080ULL) == 0ULL) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    }

    if (out_agg) {
        std::memset(out_agg, 0, sizeof(*out_agg));
        out_agg->empty_str_count = empty_cnt;
        out_agg->ref_col_idx = ref_idx;
        out_agg->flags = TZDB_RG_AGG_FLAG_HAS_EXT_CNT | TZDB_RG_AGG_FLAG_HAS_REF_COL;
    }

    std::vector<uint32_t> sub_ends;
    sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + sel_padded);
    if (hdr.exc_inner_bytes > 0u) sub_ends.push_back(total);
    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                               out_desc.outer_codec);
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    if (out_subpage) {
        InitWholeRgSubPageEntry(rg_rows, out_desc.compressed_bytes, TZDB_INNER_VARCHAR_REF_MASK,
                                *out_subpage);
    }
    return true;
}

bool TryEncodeVarcharRefMaskFastCpu(const std::vector<FlattenedColumn> &cols,
                                    const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                    uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col,
                                    uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                    TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg,
                                    TzdbRgSubPageEntry *out_subpage) {
    const int best_ref = SelectVarcharRefMaskTarget(cols, schemas, c, rg_rows, is_ref_col);
    if (best_ref < 0) return false;
    return EncodeVarcharRefMaskWithTarget(cols, c, static_cast<uint32_t>(best_ref), rg_rows,
                                          outer_codec_pref, out_bytes, out_desc, out_agg,
                                          out_subpage);
}

} // namespace tzdb_detail
} // namespace tenzza
} // namespace duckdb
