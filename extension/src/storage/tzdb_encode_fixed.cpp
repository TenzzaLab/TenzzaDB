// SPDX-License-Identifier: Apache-2.0
// Outer substream compressor and CPU fallback/fast fixed-width RG encoders for `.tzdb`.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {
namespace tzdb_detail {

namespace {

inline bool IsStandardOrSmallScale(uint64_t g) {
    if (g <= 1ULL) return false;
    if (g <= 65536ULL) return true;
    while ((g & 1ULL) == 0ULL) g >>= 1u;
    while ((g % 3ULL) == 0ULL) g /= 3ULL;
    while ((g % 5ULL) == 0ULL) g /= 5ULL;
    return g == 1ULL;
}

inline uint64_t FastGcdU64(uint64_t a, uint64_t b) {
    if (a == 0ULL) return b;
    if (b == 0ULL) return a;
    const uint32_t shift = TzdbCtz64(a | b);
    a >>= TzdbCtz64(a);
    do {
        b >>= TzdbCtz64(b);
        if (a > b) {
            const uint64_t t = a;
            a = b;
            b = t;
        }
        b -= a;
    } while (b != 0ULL);
    return a << shift;
}

inline bool Less128(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi, bool is_signed) {
    if (a_hi != b_hi) {
        return is_signed ? (static_cast<int64_t>(a_hi) < static_cast<int64_t>(b_hi))
                         : (a_hi < b_hi);
    }
    return a_lo < b_lo;
}

inline void Sub128(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi, uint64_t &out_lo,
                   uint64_t &out_hi) {
    const uint64_t borrow = (a_lo < b_lo) ? 1ULL : 0ULL;
    out_lo = a_lo - b_lo;
    out_hi = a_hi - b_hi - borrow;
}

inline int GetEffectiveZstdLevel(uint32_t outer_codec_pref, int tier = 0) {
    const int base_lvl = GetTzdbZstdLevel();
    static const bool has_env = []() {
        const char *env = std::getenv("BENCH_TENZZA_ZSTD_LEVEL");
        return (env && env[0] != '\0');
    }();
    if (!has_env && (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_ZSTD ||
                     outer_codec_pref == TENZZA_TZDB_OUTER_PREF_AUTO)) {
        return (tier >= 2) ? 11 : ((tier == 1) ? 6 : 3);
    }
    return base_lvl;
}

inline int ClassifyWindow512Entropy(const uint8_t *s) {
    uint16_t hist[256];
    std::memset(hist, 0, sizeof(hist));
    uint32_t m4_tab[256];
    std::memset(m4_tab, 0, sizeof(m4_tab));
    uint32_t match4 = 0u;
    for (uint32_t i = 0u; i < 508u; i += 2u) {
        ++hist[s[i]];
        ++hist[s[i + 1u]];
        uint32_t w = 0u;
        std::memcpy(&w, s + i, 4u);
        if (w == 0u) {
            ++match4;
        } else {
            const uint32_t slot = (w * 2654435761u) >> 24u;
            if (m4_tab[slot] == w) {
                ++match4;
            } else {
                m4_tab[slot] = w;
            }
        }
    }
    ++hist[s[508]];
    ++hist[s[509]];
    ++hist[s[510]];
    ++hist[s[511]];
    if (match4 >= 4u) return 1;
    uint32_t distinct = 0u;
    uint32_t sum_sq = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t c = hist[b];
        if (c > 0u) {
            ++distinct;
            sum_sq += c * c;
        }
    }
    if (distinct < 196u || sum_sq >= 1950u) return 1;
    if (distinct >= 232u && sum_sq < 1550u && match4 == 0u) return -1;
    return 0;
}

inline int FastBlockCompressibilityClass(const uint8_t *src_p, uint32_t rlen) {
    const int c1 = ClassifyWindow512Entropy(src_p);
    if (c1 > 0) return 1;
    const int c2 = ClassifyWindow512Entropy(src_p + (rlen >> 1u) - 256u);
    if (c2 > 0) return 1;
    if (c1 < 0 && c2 < 0) return -1;
    return 0;
}

inline void PackForBitsU64(const uint64_t *vals, uint32_t n, uint32_t bw, uint8_t *dst) {
    if (bw == 0u || n == 0u) return;
    if (bw <= 32u) {
        const size_t words =
            static_cast<size_t>((static_cast<uint64_t>(n) * static_cast<uint64_t>(bw) + 31ULL) /
                                32ULL);
        uint32_t *w = reinterpret_cast<uint32_t *>(dst);
        std::memset(w, 0, words * 4u);
        for (uint32_t r = 0u; r < n; ++r) {
            const uint64_t bit_pos = static_cast<uint64_t>(r) * bw;
            const size_t wi = static_cast<size_t>(bit_pos >> 5u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
            const uint32_t v = static_cast<uint32_t>(vals[r]);
            w[wi] |= (v << sh);
            if (sh + bw > 32u) {
                w[wi + 1u] |= (v >> (32u - sh));
            }
        }
    } else {
        const size_t words =
            static_cast<size_t>((static_cast<uint64_t>(n) * static_cast<uint64_t>(bw) + 63ULL) /
                                64ULL);
        uint64_t *w = reinterpret_cast<uint64_t *>(dst);
        std::memset(w, 0, words * 8u);
        for (uint32_t r = 0u; r < n; ++r) {
            const uint64_t bit_pos = static_cast<uint64_t>(r) * bw;
            const size_t wi = static_cast<size_t>(bit_pos >> 6u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 63ULL);
            const uint64_t v = vals[r];
            w[wi] |= (v << sh);
            if (sh + bw > 64u) {
                w[wi + 1u] |= (v >> (64u - sh));
            }
        }
    }
}

inline uint64_t CanonicalFixedKeyU64(const uint8_t *vp, uint32_t eb, bool is_signed_int,
                                     bool is_floating) {
    if (is_floating) {
        if (eb == 4u) {
            float fv = 0.0f;
            std::memcpy(&fv, vp, 4u);
            if (fv == 0.0f) return 0ULL;
            uint32_t b = 0u;
            std::memcpy(&b, vp, 4u);
            return static_cast<uint64_t>(b);
        }
        double dv = 0.0;
        std::memcpy(&dv, vp, 8u);
        if (dv == 0.0) return 0ULL;
        uint64_t b = 0ULL;
        std::memcpy(&b, vp, 8u);
        return b;
    }
    return LoadFixedU64Cpu(vp, eb, is_signed_int);
}

// Exact unsorted UNIQUE verifier (invoked ONLY when sample had 0 collisions and adjacent
// runs == valid_count; aborts on the very first duplicate with zero false positives).
bool CheckExactUniqueFixed(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits,
                           uint32_t n, uint32_t eb, bool is_signed_int, bool is_floating,
                           uint64_t valid_count) {
    if (valid_count <= 1ULL) return true;
    uint32_t cap = 64u;
    while (static_cast<uint64_t>(cap) < valid_count * 2ULL) cap <<= 1u;
    const uint32_t mask = cap - 1u;
    if (eb <= 8u) {
        std::vector<uint64_t> ht(cap, 0ULL);
        std::vector<uint8_t> used(cap, 0u);
        for (uint32_t r = 0u; r < n; ++r) {
            if (need_vbits && !BitValid(valid_bits, r)) continue;
            const uint64_t k =
                CanonicalFixedKeyU64(data + static_cast<size_t>(r) * eb, eb, is_signed_int,
                                     is_floating);
            uint32_t sl = static_cast<uint32_t>(tzdb_mix64(k)) & mask;
            for (;;) {
                if (!used[sl]) {
                    used[sl] = 1u;
                    ht[sl] = k;
                    break;
                }
                if (ht[sl] == k) return false;
                sl = (sl + 1u) & mask;
            }
        }
        return true;
    }
    std::vector<uint32_t> ht(cap, 0xFFFFFFFFu);
    for (uint32_t r = 0u; r < n; ++r) {
        if (need_vbits && !BitValid(valid_bits, r)) continue;
        const uint8_t *vp = data + static_cast<size_t>(r) * 16u;
        uint32_t sl = static_cast<uint32_t>(tzdb_hash_bytes64(vp, 16u)) & mask;
        for (;;) {
            const uint32_t prev = ht[sl];
            if (prev == 0xFFFFFFFFu) {
                ht[sl] = r;
                break;
            }
            if (std::memcmp(data + static_cast<size_t>(prev) * 16u, vp, 16u) == 0) {
                return false;
            }
            sl = (sl + 1u) & mask;
        }
    }
    return true;
}

template <typename T>
void FillRleTyped(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits, uint32_t n,
                  const uint8_t first_val_bytes[16], uint8_t *rv_out, uint32_t *rl_out,
                  uint32_t &out_runs) {
    const T *sv = reinterpret_cast<const T *>(data);
    T *dv = reinterpret_cast<T *>(rv_out);
    T cur_v;
    std::memcpy(&cur_v, first_val_bytes, sizeof(T));
    uint32_t run_i = 0u;
    uint32_t run_start = 0u;
    if (!need_vbits) {
        cur_v = sv[0];
        for (uint32_t r = 1u; r < n; ++r) {
            if (sv[r] != cur_v) {
                dv[run_i] = cur_v;
                rl_out[run_i] = r - run_start;
                ++run_i;
                run_start = r;
                cur_v = sv[r];
            }
        }
    } else {
        for (uint32_t r = 0u; r < n; ++r) {
            if (!BitValid(valid_bits, r)) continue;
            const T v = sv[r];
            if (r > 0u && v != cur_v) {
                dv[run_i] = cur_v;
                rl_out[run_i] = r - run_start;
                ++run_i;
                run_start = r;
                cur_v = v;
            }
        }
    }
    dv[run_i] = cur_v;
    rl_out[run_i] = n - run_start;
    out_runs = run_i + 1u;
}

void BuildRleInner(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits, uint32_t n,
                   uint32_t eb, uint32_t num_runs, const uint8_t first_val_bytes[16],
                   std::vector<uint8_t> &inner_out, std::vector<uint32_t> &sub_ends_out) {
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    TzdbInnerRleHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_runs = num_runs;
    hdr.elem_bytes = eb;
    hdr.num_rows = n;
    const uint32_t vals_padded = tzdb_align_up_u32(num_runs * eb, 4u);
    const uint32_t lens_bytes = num_runs * 4u;
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + vals_padded + lens_bytes;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    uint8_t *rv = inner_out.data() + sizeof(hdr);
    uint32_t *rl = reinterpret_cast<uint32_t *>(rv + vals_padded);
    uint32_t written_runs = 0u;
    if (eb == 1u) FillRleTyped<uint8_t>(data, valid_bits, need_vbits, n, first_val_bytes, rv, rl, written_runs);
    else if (eb == 2u) FillRleTyped<uint16_t>(data, valid_bits, need_vbits, n, first_val_bytes, rv, rl, written_runs);
    else if (eb == 4u) FillRleTyped<uint32_t>(data, valid_bits, need_vbits, n, first_val_bytes, rv, rl, written_runs);
    else if (eb == 8u) FillRleTyped<uint64_t>(data, valid_bits, need_vbits, n, first_val_bytes, rv, rl, written_runs);
    else {
        uint8_t cur_v[16];
        std::memcpy(cur_v, first_val_bytes, eb);
        uint32_t run_i = 0u;
        uint32_t run_start = 0u;
        for (uint32_t r = 0u; r < n; ++r) {
            if (need_vbits && !BitValid(valid_bits, r)) continue;
            const uint8_t *vp = data + static_cast<size_t>(r) * eb;
            if (r > 0u && std::memcmp(vp, cur_v, eb) != 0) {
                std::memcpy(rv + static_cast<size_t>(run_i) * eb, cur_v, eb);
                rl[run_i] = r - run_start;
                ++run_i;
                run_start = r;
                std::memcpy(cur_v, vp, eb);
            }
        }
        std::memcpy(rv + static_cast<size_t>(run_i) * eb, cur_v, eb);
        rl[run_i] = n - run_start;
        written_runs = run_i + 1u;
    }
    (void)written_runs;
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    sub_ends_out.clear();
    sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + vals_padded);
    sub_ends_out.push_back(total);
}

void BuildForBpInner(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits, uint32_t n,
                     uint32_t eb, bool is_signed_int, uint64_t base_u, uint32_t for_bits,
                     ThreadLocalZstdCtx &tl, std::vector<uint8_t> &inner_out,
                     std::vector<uint32_t> &sub_ends_out) {
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    TzdbInnerForBpHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    std::memcpy(&hdr.base_val, &base_u, 8u);
    hdr.bit_width = for_bits;
    hdr.num_rows = n;
    hdr.elem_bytes = eb;
    hdr.flags = is_signed_int ? 0u : 1u;
    const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, for_bits);
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    if (for_bits > 0u) {
        tl.fixed_deltas.resize(n);
        uint64_t *deltas = tl.fixed_deltas.data();
        for (uint32_t r = 0u; r < n; ++r) {
            if (!need_vbits || BitValid(valid_bits, r)) {
                deltas[r] =
                    LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int) -
                    base_u;
            } else {
                deltas[r] = 0ULL;
            }
        }
        PackForBitsU64(deltas, n, for_bits, inner_out.data() + sizeof(hdr));
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    sub_ends_out.clear();
    sub_ends_out.push_back(total);
}

void BuildDeltaForBpInner(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits,
                          uint32_t n, uint32_t eb, bool is_signed_int, uint64_t first_valid_raw,
                          int64_t min_step_s, uint32_t delta_bits, ThreadLocalZstdCtx &tl,
                          std::vector<uint8_t> &inner_out, std::vector<uint32_t> &sub_ends_out) {
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    const uint32_t nd = (n > 1u) ? (n - 1u) : 0u;
    TzdbInnerDeltaForBpHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    std::memcpy(&hdr.first_val, &first_valid_raw, 8u);
    hdr.min_delta = min_step_s;
    hdr.bit_width = delta_bits;
    hdr.num_rows = n;
    hdr.elem_bytes = eb;
    hdr.flags = is_signed_int ? 0u : 1u;
    const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, delta_bits);
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    if (delta_bits > 0u && nd > 0u) {
        tl.fixed_deltas.resize(nd);
        uint64_t *diffs = tl.fixed_deltas.data();
        const uint64_t min_step_u = static_cast<uint64_t>(min_step_s);
        uint64_t prev = first_valid_raw;
        for (uint32_t r = 1u; r < n; ++r) {
            if (!need_vbits || BitValid(valid_bits, r)) {
                const uint64_t cur =
                    LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                diffs[r - 1u] = (cur - prev) - min_step_u;
                prev = cur;
            } else {
                // Carry forward prev_valid across NULL slot -> step is 0.
                diffs[r - 1u] = 0ULL - min_step_u;
            }
        }
        PackForBitsU64(diffs, nd, delta_bits, inner_out.data() + sizeof(hdr));
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    sub_ends_out.clear();
    sub_ends_out.push_back(total);
}

void BuildZigZagByteSplitInner(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits,
                               uint32_t n, uint32_t eb, bool is_signed_int,
                               uint64_t first_valid_raw, uint32_t zz_bytes, uint64_t chosen_scale,
                               std::vector<uint8_t> &inner_out,
                               std::vector<uint32_t> &sub_ends_out) {
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    const bool use_scale = (chosen_scale > 1ULL);
    TzdbInnerByteSplitHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.base_val = first_valid_raw;
    hdr.num_rows = n;
    hdr.elem_bytes = eb;
    hdr.active_bytes = zz_bytes;
    hdr.flags = TZDB_BS_FLAG_ZIGZAG_DELTA | (use_scale ? TZDB_BS_FLAG_SCALED : 0u);
    hdr.scale_factor = use_scale ? chosen_scale : 0ULL;
    const uint32_t pbytes = zz_bytes * n;
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    uint8_t *planes = inner_out.data() + sizeof(hdr);
    uint64_t prev = first_valid_raw;
    const int64_t s_div = static_cast<int64_t>(chosen_scale);
    for (uint32_t r = 1u; r < n; ++r) {
        uint64_t zz = 0ULL;
        if (!need_vbits || BitValid(valid_bits, r)) {
            const uint64_t cur =
                LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
            int64_t d = static_cast<int64_t>(cur - prev);
            if (use_scale) d /= s_div;
            zz = (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
            prev = cur;
        }
        for (uint32_t b = 0u; b < zz_bytes; ++b) {
            planes[static_cast<size_t>(b) * n + r] = static_cast<uint8_t>((zz >> (b * 8u)) & 0xFFu);
        }
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    sub_ends_out.clear();
    for (uint32_t b = 0u; b < zz_bytes; ++b) {
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
    }
    if (need_vbits) sub_ends_out.push_back(total);
}

template <typename T, bool kSigned>
void TransposeTiledNonNull(const uint8_t *data, uint32_t n, uint64_t base_u, uint32_t ab,
                           uint8_t *planes) {
    const T *vals = reinterpret_cast<const T *>(data);
    uint8_t tile[8][64];
    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
        const uint32_t take = std::min<uint32_t>(64u, n - r0);
        for (uint32_t i = 0u; i < take; ++i) {
            const uint64_t raw =
                kSigned ? static_cast<uint64_t>(static_cast<int64_t>(vals[r0 + i]))
                        : static_cast<uint64_t>(vals[r0 + i]);
            const uint64_t delta = raw - base_u;
            for (uint32_t b = 0u; b < ab; ++b) {
                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
            }
        }
        for (uint32_t b = 0u; b < ab; ++b) {
            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
        }
    }
}

void BuildForByteSplitInner(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits,
                            uint32_t n, uint32_t eb, bool is_signed_int, uint64_t base_u,
                            uint32_t eff_for_bytes, uint64_t chosen_scale, bool carry_nulls,
                            std::vector<uint8_t> &inner_out, std::vector<uint32_t> &sub_ends_out) {
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    const bool use_scale = (chosen_scale > 1ULL);
    TzdbInnerByteSplitHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.base_val = base_u;
    hdr.num_rows = n;
    hdr.elem_bytes = eb;
    hdr.active_bytes = eff_for_bytes;
    hdr.flags = use_scale ? TZDB_BS_FLAG_SCALED : 0u;
    hdr.scale_factor = use_scale ? chosen_scale : 0ULL;
    const uint32_t pbytes = eff_for_bytes * n;
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    uint8_t *planes = inner_out.data() + sizeof(hdr);
    uint64_t prev_d = 0ULL;
    if (use_scale) {
        for (uint32_t r = 0u; r < n; ++r) {
            uint64_t delta = carry_nulls ? prev_d : 0ULL;
            if (!need_vbits || BitValid(valid_bits, r)) {
                delta = (LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int) -
                         base_u) /
                        chosen_scale;
                prev_d = delta;
            }
            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                planes[static_cast<size_t>(b) * n + r] =
                    static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
            }
        }
    } else if (!need_vbits && (eb == 2u || eb == 4u || eb == 8u)) {
        if (eb == 2u) {
            if (is_signed_int) TransposeTiledNonNull<int16_t, true>(data, n, base_u, eff_for_bytes, planes);
            else TransposeTiledNonNull<uint16_t, false>(data, n, base_u, eff_for_bytes, planes);
        } else if (eb == 4u) {
            if (is_signed_int) TransposeTiledNonNull<int32_t, true>(data, n, base_u, eff_for_bytes, planes);
            else TransposeTiledNonNull<uint32_t, false>(data, n, base_u, eff_for_bytes, planes);
        } else {
            TransposeTiledNonNull<uint64_t, false>(data, n, base_u, eff_for_bytes, planes);
        }
    } else {
        for (uint32_t r = 0u; r < n; ++r) {
            uint64_t delta = carry_nulls ? prev_d : 0ULL;
            if (!need_vbits || BitValid(valid_bits, r)) {
                delta = LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int) -
                        base_u;
                prev_d = delta;
            }
            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                planes[static_cast<size_t>(b) * n + r] =
                    static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
            }
        }
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    sub_ends_out.clear();
    for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
    }
    if (need_vbits) sub_ends_out.push_back(total);
}

void BuildRawByteSplitInner(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits,
                            uint32_t n, uint32_t eb, std::vector<uint8_t> &inner_out,
                            std::vector<uint32_t> &sub_ends_out) {
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    TzdbInnerByteSplitHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.base_val = 0ULL;
    hdr.num_rows = n;
    hdr.elem_bytes = eb;
    hdr.active_bytes = eb;
    hdr.flags = 0u;
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + eb * n;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    uint8_t *planes = inner_out.data() + sizeof(hdr);
    for (uint32_t r = 0u; r < n; ++r) {
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        for (uint32_t b = 0u; b < eb; ++b) {
            planes[static_cast<size_t>(b) * n + r] = vp[b];
        }
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    sub_ends_out.clear();
    for (uint32_t b = 0u; b < eb; ++b) {
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
    }
    if (need_vbits) sub_ends_out.push_back(total);
}

// Fast-CPU DICT_BYTE_SPLIT builder for integers (eb<=8) and IEEE-754 floats/doubles (raw bits).
bool TryBuildDictByteSplitU64(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits,
                              uint32_t n, uint32_t eb, bool is_signed_int, bool is_floating,
                              uint64_t fill_u, uint32_t max_win_nd, uint32_t sample_uniq,
                              uint32_t ref_bytes_per_row, ThreadLocalZstdCtx &tl,
                              std::vector<uint8_t> &inner_out, std::vector<uint32_t> &sub_ends_out,
                              uint32_t &out_nd) {
    out_nd = 0u;
    if (max_win_nd == 0u || n == 0u) return false;
    uint32_t max_ht_cap = 1024u;
    while (max_ht_cap < max_win_nd * 2u && max_ht_cap < 131072u) max_ht_cap <<= 1u;
    uint32_t ht_cap = 2048u;
    while (ht_cap < sample_uniq * 4u && ht_cap < max_ht_cap) ht_cap <<= 1u;
    if (ht_cap > max_ht_cap) ht_cap = max_ht_cap;

    if (tl.fixed_ht.size() < max_ht_cap) {
        tl.fixed_ht.assign(max_ht_cap, FixedHtSlot{0ULL, 0u, 0u});
        tl.fixed_gen = 0u;
    }
    auto bump_fgen = [&]() -> uint32_t {
        ++tl.fixed_gen;
        if (tl.fixed_gen == 0u) {
            std::memset(tl.fixed_ht.data(), 0, tl.fixed_ht.size() * sizeof(FixedHtSlot));
            tl.fixed_gen = 1u;
        }
        return tl.fixed_gen;
    };
    uint32_t gen = bump_fgen();
    FixedHtSlot *ht = tl.fixed_ht.data();

    std::vector<uint64_t> &dict_vals = tl.fixed_dict_vals;
    dict_vals.clear();
    tl.fixed_codes.resize_uninit(n);
    uint16_t *codes = tl.fixed_codes.data();
    bool dict_ok = true;
    uint64_t prev_v = 0ULL;
    uint16_t prev_code = 0u;
    bool has_prev = false;

    auto rehash_ht = [&](uint32_t new_cap) {
        ht_cap = new_cap;
        gen = bump_fgen();
        const uint32_t mask = ht_cap - 1u;
        for (uint32_t d = 0u; d < static_cast<uint32_t>(dict_vals.size()); ++d) {
            const uint64_t dv = dict_vals[d];
            uint32_t sl = static_cast<uint32_t>(tzdb_mix64(dv)) & mask;
            while (ht[sl].gen == gen) sl = (sl + 1u) & mask;
            ht[sl].gen = gen;
            ht[sl].key = dv;
            ht[sl].code = d;
        }
    };

    for (uint32_t r = 0u; r < n; ++r) {
        uint64_t v = fill_u;
        if (!need_vbits || BitValid(valid_bits, r)) {
            if (is_floating) {
                v = 0ULL;
                std::memcpy(&v, data + static_cast<size_t>(r) * eb, eb);
            } else if (eb == 4u) {
                v = is_signed_int
                        ? static_cast<uint64_t>(
                              static_cast<int64_t>(reinterpret_cast<const int32_t *>(data)[r]))
                        : static_cast<uint64_t>(reinterpret_cast<const uint32_t *>(data)[r]);
            } else if (eb == 8u) {
                v = reinterpret_cast<const uint64_t *>(data)[r];
            } else if (eb == 2u) {
                v = is_signed_int
                        ? static_cast<uint64_t>(
                              static_cast<int64_t>(reinterpret_cast<const int16_t *>(data)[r]))
                        : static_cast<uint64_t>(reinterpret_cast<const uint16_t *>(data)[r]);
            } else {
                v = LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
            }
        }
        if (has_prev && v == prev_v) {
            codes[r] = prev_code;
            continue;
        }
        const uint32_t mask = ht_cap - 1u;
        uint32_t slot = static_cast<uint32_t>(tzdb_mix64(v)) & mask;
        uint32_t found = 0xFFFFFFFFu;
        for (uint32_t p = 0u; p < 512u; ++p) {
            FixedHtSlot &e = ht[slot];
            if (e.gen != gen) {
                if (dict_vals.size() >= max_win_nd) {
                    dict_ok = false;
                    break;
                }
                found = static_cast<uint32_t>(dict_vals.size());
                dict_vals.push_back(v);
                e.gen = gen;
                e.key = v;
                e.code = found;
                if (ht_cap < max_ht_cap && dict_vals.size() * 2u >= ht_cap) {
                    uint32_t ncap = ht_cap << ((r < (n >> 2u)) ? 2u : 1u);
                    if (ncap > max_ht_cap) ncap = max_ht_cap;
                    rehash_ht(ncap);
                }
                break;
            }
            if (e.key == v) {
                found = e.code;
                break;
            }
            slot = (slot + 1u) & mask;
        }
        if (!dict_ok || found == 0xFFFFFFFFu) {
            dict_ok = false;
            break;
        }
        codes[r] = static_cast<uint16_t>(found);
        prev_v = v;
        prev_code = static_cast<uint16_t>(found);
        has_prev = true;
    }
    if (!dict_ok || dict_vals.empty()) return false;

    const uint32_t nd = static_cast<uint32_t>(dict_vals.size());
    out_nd = nd;
    const uint32_t cbytes_per_row = (nd <= 256u) ? 1u : 2u;
    const uint64_t dict_cost =
        static_cast<uint64_t>(nd) * eb + static_cast<uint64_t>(cbytes_per_row) * n;
    const uint64_t ref_cost = static_cast<uint64_t>(ref_bytes_per_row) * n;
    if (dict_cost * 100ULL >= ref_cost * 95ULL) return false;

    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    TzdbInnerDictBsHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_dict = nd;
    hdr.elem_bytes = eb;
    hdr.code_bytes = cbytes_per_row;
    hdr.num_rows = n;
    const uint32_t dict_padded = tzdb_align_up_u32(nd * eb, 8u);
    const uint32_t code_total = cbytes_per_row * n;
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + dict_padded + code_total;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    uint8_t *dv_out = inner_out.data() + sizeof(hdr);
    for (uint32_t d = 0u; d < nd; ++d) {
        std::memcpy(dv_out + static_cast<size_t>(d) * eb, &dict_vals[d], eb);
    }
    uint8_t *cp0 = dv_out + dict_padded;
    sub_ends_out.clear();
    if (cbytes_per_row == 1u) {
        for (uint32_t r = 0u; r < n; ++r) cp0[r] = static_cast<uint8_t>(codes[r]);
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
        sub_ends_out.push_back(total);
    } else {
        uint8_t *cp1 = cp0 + n;
        for (uint32_t r = 0u; r < n; ++r) {
            cp0[r] = static_cast<uint8_t>(codes[r] & 0xFFu);
            cp1[r] = static_cast<uint8_t>((codes[r] >> 8u) & 0xFFu);
        }
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded + n);
        sub_ends_out.push_back(total);
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    return true;
}

// Fast-CPU DICT_BYTE_SPLIT builder for wide 16-byte columns (UUID / DECIMAL128 / HUGEINT).
bool TryBuildDictByteSplit16(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits,
                             uint32_t n, const uint8_t first_val_bytes[16], uint32_t max_win_nd,
                             std::vector<uint8_t> &inner_out, std::vector<uint32_t> &sub_ends_out,
                             uint32_t &out_nd) {
    out_nd = 0u;
    if (max_win_nd == 0u || n == 0u) return false;
    uint32_t cap = 1024u;
    while (cap < max_win_nd * 2u && cap < 131072u) cap <<= 1u;
    const uint32_t mask = cap - 1u;
    std::vector<uint32_t> ht(cap, 0xFFFFFFFFu);
    std::vector<uint8_t> dict_raw;
    dict_raw.reserve(std::min<uint32_t>(max_win_nd, 4096u) * 16u);
    std::vector<uint16_t> codes(n, 0u);
    uint32_t nd = 0u;

    for (uint32_t r = 0u; r < n; ++r) {
        const uint8_t *vp =
            (!need_vbits || BitValid(valid_bits, r)) ? (data + static_cast<size_t>(r) * 16u)
                                                     : first_val_bytes;
        uint32_t sl = static_cast<uint32_t>(tzdb_hash_bytes64(vp, 16u)) & mask;
        uint32_t found = 0xFFFFFFFFu;
        for (uint32_t p = 0u; p < 512u; ++p) {
            const uint32_t d = ht[sl];
            if (d == 0xFFFFFFFFu) {
                if (nd >= max_win_nd) return false;
                found = nd++;
                dict_raw.insert(dict_raw.end(), vp, vp + 16u);
                ht[sl] = found;
                break;
            }
            if (std::memcmp(dict_raw.data() + static_cast<size_t>(d) * 16u, vp, 16u) == 0) {
                found = d;
                break;
            }
            sl = (sl + 1u) & mask;
        }
        if (found == 0xFFFFFFFFu) return false;
        codes[r] = static_cast<uint16_t>(found);
    }
    if (nd == 0u) return false;
    out_nd = nd;
    const uint32_t cb = (nd <= 256u) ? 1u : 2u;
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    TzdbInnerDictBsHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_dict = nd;
    hdr.elem_bytes = 16u;
    hdr.code_bytes = cb;
    hdr.num_rows = n;
    const uint32_t dict_padded = tzdb_align_up_u32(nd * 16u, 8u);
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + dict_padded + cb * n;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    std::memcpy(inner_out.data() + sizeof(hdr), dict_raw.data(), dict_raw.size());
    uint8_t *cp0 = inner_out.data() + sizeof(hdr) + dict_padded;
    sub_ends_out.clear();
    if (cb == 1u) {
        for (uint32_t r = 0u; r < n; ++r) cp0[r] = static_cast<uint8_t>(codes[r]);
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
        sub_ends_out.push_back(total);
    } else {
        uint8_t *cp1 = cp0 + n;
        for (uint32_t r = 0u; r < n; ++r) {
            cp0[r] = static_cast<uint8_t>(codes[r] & 0xFFu);
            cp1[r] = static_cast<uint8_t>((codes[r] >> 8u) & 0xFFu);
        }
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
        sub_ends_out.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded + n);
        sub_ends_out.push_back(total);
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_bytes, 8u), valid_bits, vbytes);
    }
    return true;
}

// Bit-exact ALP single-value encoder test (handles -0.0, NaN, +/-inf, subnormals cleanly).
inline bool TryAlpEncodeOne(const uint8_t *vp, uint32_t eb, uint32_t exp_e, uint32_t fac_f,
                            int64_t &out_enc) {
    double dv = 0.0;
    float fv = 0.0f;
    if (eb == 4u) {
        std::memcpy(&fv, vp, 4u);
        dv = static_cast<double>(fv);
    } else {
        std::memcpy(&dv, vp, 8u);
    }
    if (!std::isfinite(dv)) return false;
    double scaled = dv;
    if (exp_e > 0u) scaled *= tzdb_alp_pow10_f64(exp_e);
    if (fac_f > 0u) scaled /= tzdb_alp_pow10_f64(fac_f);
    const double max_exact = (eb == 4u) ? 8388607.0 : 4503599627370495.0;
    if (!std::isfinite(scaled) || std::fabs(scaled) > max_exact) return false;
    const int64_t enc = static_cast<int64_t>(std::llround(scaled));
    if (eb == 4u) {
        const float dec = tzdb_alp_decode_f32(enc, exp_e, fac_f);
        if (std::memcmp(&dec, &fv, 4u) != 0) return false;
    } else {
        const double dec = tzdb_alp_decode_f64(enc, exp_e, fac_f);
        if (std::memcmp(&dec, &dv, 8u) != 0) return false;
    }
    out_enc = enc;
    return true;
}

// Adaptive Lossless Floating-Point (ALP) inner encoder with FOR_BP / DELTA_FOR_BP + exact patches.
bool TryBuildAlpInner(const uint8_t *data, const uint64_t *valid_bits, bool need_vbits, uint32_t n,
                      uint32_t eb, ThreadLocalZstdCtx &tl, std::vector<uint8_t> &inner_out,
                      std::vector<uint32_t> &sub_ends_out) {
    if ((eb != 4u && eb != 8u) || n < 16u) return false;

    // Collect up to 256 hash-jittered valid sample rows (avoids power-of-2 periodic aliasing).
    uint32_t samp_rows[256];
    uint32_t nsamp = 0u;
    const uint32_t stride = (n >= 256u) ? (n / 256u) : 1u;
    for (uint32_t k = 0u; k < 256u && k < n; ++k) {
        const uint32_t jitter = (stride > 1u) ? (((k * 2654435761u) >> 24u) % stride) : 0u;
        const uint32_t r = (k * stride + jitter) % n;
        if (!need_vbits || BitValid(valid_bits, r)) {
            samp_rows[nsamp++] = r;
        }
    }
    if (nsamp < 8u) return false;

    const uint32_t max_e = (eb == 4u) ? 9u : 16u;
    const uint32_t max_f = (eb == 4u) ? 7u : 12u;
    uint32_t best_e = 0u;
    uint32_t best_f = 0u;
    double best_bpr = static_cast<double>(eb) * 0.90;
    bool found_pair = false;

    auto eval_pair = [&](uint32_t e, uint32_t f) {
        uint32_t exc = 0u;
        bool has_ok = false;
        int64_t lo = 0LL, hi = 0LL;
        for (uint32_t i = 0u; i < nsamp; ++i) {
            int64_t enc = 0LL;
            if (TryAlpEncodeOne(data + static_cast<size_t>(samp_rows[i]) * eb, eb, e, f, enc)) {
                if (!has_ok) {
                    lo = hi = enc;
                    has_ok = true;
                } else {
                    if (enc < lo) lo = enc;
                    if (enc > hi) hi = enc;
                }
            } else {
                ++exc;
                if (exc * 100u > nsamp * 30u) return;
            }
        }
        if (!has_ok) return;
        const uint64_t span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
        const uint32_t bw = tzdb_bits_required_u64(span);
        const double bpr =
            static_cast<double>(bw) * 0.125 +
            (static_cast<double>(exc) / static_cast<double>(nsamp)) * static_cast<double>(4u + eb);
        if (bpr < best_bpr) {
            best_bpr = bpr;
            best_e = e;
            best_f = f;
            found_pair = true;
        }
    };

    for (uint32_t e = 0u; e <= max_e; ++e) eval_pair(e, 0u);
    for (uint32_t f = 1u; f <= max_f; ++f) eval_pair(0u, f);
    if (!found_pair) return false;

    // Full pass with (best_e, best_f).
    std::vector<int64_t> enc_vals(n, 0LL);
    std::vector<uint8_t> is_ok(n, 0u);
    std::vector<uint32_t> exc_pos;
    std::vector<uint8_t> exc_vals;
    exc_pos.reserve(n / 16u + 16u);
    exc_vals.reserve((n / 16u + 16u) * eb);

    bool has_ok = false;
    int64_t first_ok = 0LL;
    int64_t min_enc = 0LL;
    int64_t max_enc = 0LL;
    int64_t prev_ok = 0LL;
    int64_t min_step = 0LL;
    int64_t max_step = 0LL;
    bool has_step = false;
    bool saw_null_or_exc = false;
    const uint32_t max_exc_allowed = std::max<uint32_t>(16u, (n * 35u) / 100u);

    for (uint32_t r = 0u; r < n; ++r) {
        if (need_vbits && !BitValid(valid_bits, r)) {
            saw_null_or_exc = true;
            continue;
        }
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        int64_t enc = 0LL;
        if (TryAlpEncodeOne(vp, eb, best_e, best_f, enc)) {
            is_ok[r] = 1u;
            enc_vals[r] = enc;
            if (!has_ok) {
                first_ok = min_enc = max_enc = prev_ok = enc;
                has_ok = true;
            } else {
                if (enc < min_enc) min_enc = enc;
                if (enc > max_enc) max_enc = enc;
                const int64_t step = enc - prev_ok;
                if (!has_step) {
                    min_step = max_step = step;
                    has_step = true;
                } else {
                    if (step < min_step) min_step = step;
                    if (step > max_step) max_step = step;
                }
                prev_ok = enc;
            }
        } else {
            saw_null_or_exc = true;
            if (exc_pos.size() >= max_exc_allowed) return false;
            exc_pos.push_back(r);
            exc_vals.insert(exc_vals.end(), vp, vp + eb);
        }
    }
    if (!has_ok) return false;

    const uint64_t for_span = static_cast<uint64_t>(max_enc) - static_cast<uint64_t>(min_enc);
    const uint32_t for_bw = tzdb_bits_required_u64(for_span);

    bool use_delta = false;
    uint32_t delta_bw = 64u;
    if (n > 1u && for_span <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        if (!has_step) {
            min_step = max_step = 0LL;
        } else if (saw_null_or_exc) {
            if (0LL < min_step) min_step = 0LL;
            if (0LL > max_step) max_step = 0LL;
        }
        const uint64_t dspan = static_cast<uint64_t>(max_step) - static_cast<uint64_t>(min_step);
        delta_bw = tzdb_bits_required_u64(dspan);
        if (delta_bw < for_bw) use_delta = true;
    }

    const uint32_t sub_mode = use_delta ? TZDB_ALP_SUBMODE_DELTA_FOR_BP : TZDB_ALP_SUBMODE_FOR_BP;
    const uint32_t bw = use_delta ? delta_bw : for_bw;
    const uint32_t pack_cnt = use_delta ? (n - 1u) : n;
    const uint32_t pbytes = tzdb_bitpack_bytes_u64(pack_cnt, bw);
    const uint32_t nexc = static_cast<uint32_t>(exc_pos.size());
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;

    const uint32_t off_packed = static_cast<uint32_t>(sizeof(TzdbInnerAlpHeader));
    const uint32_t off_exc_pos = off_packed + tzdb_align_up_u32(pbytes, 8u);
    const uint32_t off_exc_vals = off_exc_pos + tzdb_align_up_u32(nexc * 4u, 8u);
    const uint32_t data_end = off_exc_vals + nexc * eb;
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_end, 8u) + vbytes) : data_end;

    TzdbInnerAlpHeader hdr; std::memset(&hdr, 0, sizeof(hdr));
    hdr.base_val = use_delta ? first_ok : min_enc; hdr.min_delta = use_delta ? min_step : 0LL;
    hdr.num_rows = n; hdr.elem_bytes = eb; hdr.bit_width = bw; hdr.num_exceptions = nexc;
    hdr.packed_bytes = pbytes; hdr.exp_e = static_cast<uint8_t>(best_e);
    hdr.fac_f = static_cast<uint8_t>(best_f); hdr.sub_mode = static_cast<uint8_t>(sub_mode);

    inner_out.assign(total, 0u);
    std::memcpy(inner_out.data(), &hdr, sizeof(hdr));
    if (bw > 0u && pack_cnt > 0u) {
        tl.fixed_deltas.resize(pack_cnt);
        uint64_t *tmp = tl.fixed_deltas.data();
        if (!use_delta) {
            const uint64_t base_u = static_cast<uint64_t>(min_enc);
            for (uint32_t r = 0u; r < n; ++r) {
                tmp[r] = is_ok[r] ? (static_cast<uint64_t>(enc_vals[r]) - base_u) : 0ULL;
            }
        } else {
            const uint64_t min_su = static_cast<uint64_t>(min_step);
            int64_t prev = first_ok;
            for (uint32_t r = 1u; r < n; ++r) {
                if (is_ok[r]) {
                    const uint64_t step =
                        static_cast<uint64_t>(enc_vals[r]) - static_cast<uint64_t>(prev);
                    tmp[r - 1u] = step - min_su;
                    prev = enc_vals[r];
                } else {
                    tmp[r - 1u] = 0ULL - min_su;
                }
            }
        }
        PackForBitsU64(tmp, pack_cnt, bw, inner_out.data() + off_packed);
    }
    if (nexc > 0u) {
        std::memcpy(inner_out.data() + off_exc_pos, exc_pos.data(),
                    static_cast<size_t>(nexc) * 4u);
        std::memcpy(inner_out.data() + off_exc_vals, exc_vals.data(),
                    static_cast<size_t>(nexc) * eb);
    }
    if (need_vbits) {
        std::memcpy(inner_out.data() + tzdb_align_up_u32(data_end, 8u), valid_bits, vbytes);
    }
    sub_ends_out.clear();
    sub_ends_out.push_back(off_exc_pos);
    if (nexc > 0u) {
        sub_ends_out.push_back(off_exc_vals);
        sub_ends_out.push_back(need_vbits ? tzdb_align_up_u32(data_end, 8u) : data_end);
    }
    if (need_vbits) sub_ends_out.push_back(total);
    return true;
}

struct FixedCandidate {
    std::vector<uint8_t> comp;
    std::vector<uint8_t> inner;
    std::vector<uint32_t> sub_ends;
    uint8_t inner_codec;
    uint8_t outer_codec;
    uint32_t uncomp_bytes;
    bool valid;

    FixedCandidate()
        : inner_codec(0u), outer_codec(0u), uncomp_bytes(0u), valid(false) {}
};

void ConsiderFixedCandidate(FixedCandidate &best, std::vector<uint8_t> &cand_inner,
                            std::vector<uint32_t> &cand_sub_ends, uint8_t inner_codec,
                            uint32_t outer_codec_pref, bool keep_inner) {
    if (cand_inner.empty()) return;
    std::vector<uint8_t> comp;
    uint8_t ocodec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    CompressOuterSubstreamsCpu(cand_inner.data(), static_cast<uint32_t>(cand_inner.size()),
                               cand_sub_ends, outer_codec_pref, comp, ocodec);
    if (!best.valid || comp.size() < best.comp.size()) {
        best.comp.swap(comp);
        best.inner_codec = inner_codec;
        best.outer_codec = ocodec;
        best.uncomp_bytes = static_cast<uint32_t>(cand_inner.size());
        best.valid = true;
        if (keep_inner) {
            best.inner.swap(cand_inner);
            best.sub_ends.swap(cand_sub_ends);
        }
    }
}

void FinalizeFixedBest(const FixedCandidate &best, uint32_t n, uint32_t outer_codec_pref,
                       bool emit_subpage_index, std::vector<uint8_t> &out_bytes,
                       TzdbChunkDesc &out_desc, TzdbRgSubPageEntry *out_subpage) {
    out_desc.inner_codec = best.inner_codec;
    out_desc.outer_codec = best.outer_codec;
    out_desc.uncompressed_bytes = best.uncomp_bytes;
    if (emit_subpage_index && out_subpage && !best.inner.empty() &&
        best.inner_codec != TZDB_INNER_RLE && best.inner_codec != TZDB_INNER_ALP &&
        best.inner_codec != TZDB_INNER_FIXED_128_DELTA) {
        CompressOuterSubstreamsWithSubPagesCpu(best.inner.data(), best.uncomp_bytes, best.sub_ends,
                                               outer_codec_pref, out_desc, true, out_bytes,
                                               out_desc.outer_codec, out_subpage);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }
    out_bytes = best.comp;
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    if (out_subpage) {
        InitWholeRgSubPageEntry(n, out_desc.compressed_bytes, out_desc.inner_codec, *out_subpage);
    }
}

// Fast typed zero-division single-pass scanner for non-null integer fixed columns.
template <typename T, bool kSigned, bool kComputeAgg>
void ScanNonNullFixedTyped(const uint8_t *data, uint32_t n, uint32_t sample_stride,
                           uint8_t first_val_bytes[16], bool &has_valid, bool &all_same,
                           uint64_t &bloom, uint64_t &running_gcd, int64_t &min_i64,
                           int64_t &max_i64, uint64_t &min_u64, uint64_t &max_u64,
                           uint64_t &sum_lo, int64_t &sum_hi, uint32_t &min_count,
                           uint32_t &max_count, bool &has_num_mm, uint32_t &num_runs,
                           uint64_t &max_zz_delta, int64_t &min_step_s, int64_t &max_step_s,
                           bool &is_sorted_asc, bool &is_sorted_desc, bool &is_strict_asc,
                           bool &is_strict_desc, uint64_t sample_ht[2048],
                           uint8_t sample_used[2048], uint32_t &sample_seen,
                           uint32_t &sample_uniq, bool &sample_overflow) {
    if (n == 0u) return;
    const T *vals = reinterpret_cast<const T *>(data);
    const T first_t = vals[0];
    std::memcpy(first_val_bytes, &first_t, sizeof(T));
    has_valid = true;
    has_num_mm = true;
    all_same = true;
    num_runs = 1u;
    min_count = 0u;
    max_count = 0u;

    const uint64_t first_raw =
        kSigned ? static_cast<uint64_t>(static_cast<int64_t>(first_t))
                : static_cast<uint64_t>(first_t);
    int64_t lo_s = kSigned ? static_cast<int64_t>(first_t) : 0LL;
    int64_t hi_s = lo_s;
    uint64_t lo_u = kSigned ? 0ULL : static_cast<uint64_t>(first_t);
    uint64_t hi_u = lo_u;
    uint64_t cur_bloom = 0ULL;
    bool bloom_sat = false;
    uint64_t cur_sum_lo = 0ULL;
    int64_t cur_sum_hi = 0LL;
    uint32_t cur_min_cnt = 0u;
    uint32_t cur_max_cnt = 0u;
    uint32_t cur_runs = 1u;
    uint64_t cur_gcd = (sizeof(T) >= 4u) ? 0ULL : 1ULL;
    uint64_t cur_max_zz = 0ULL;
    int64_t cur_min_step = std::numeric_limits<int64_t>::max();
    int64_t cur_max_step = std::numeric_limits<int64_t>::min();
    bool s_asc = true;
    bool s_desc = true;
    bool st_asc = true;
    bool st_desc = true;
    T prev_t = first_t;
    uint64_t prev_raw = first_raw;
    const bool do_sample = (sizeof(T) >= 2u);
    uint32_t next_sample = 0u;

    for (uint32_t r = 0u; r < n; ++r) {
        const T v = vals[r];
        const uint64_t raw =
            kSigned ? static_cast<uint64_t>(static_cast<int64_t>(v))
                    : static_cast<uint64_t>(v);
        if (r > 0u) {
            if (v != prev_t) {
                ++cur_runs;
                all_same = false;
                if (v < prev_t) {
                    s_asc = false;
                    st_asc = false;
                } else {
                    s_desc = false;
                    st_desc = false;
                }
            } else {
                st_asc = false;
                st_desc = false;
            }
            if (sizeof(T) >= 2u) {
                const int64_t d = static_cast<int64_t>(raw - prev_raw);
                if (d < cur_min_step) cur_min_step = d;
                if (d > cur_max_step) cur_max_step = d;
                const uint64_t zz =
                    (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
                if (zz > cur_max_zz) cur_max_zz = zz;
            }
        }
        if (!bloom_sat) {
            const uint64_t nb = tzdb_bloom64_add_hash(cur_bloom, tzdb_mix64(raw));
            if (nb != cur_bloom) {
                cur_bloom = nb;
                if (TzdbPopcount64(cur_bloom) >= 60u) {
                    cur_bloom = ~0ULL;
                    bloom_sat = true;
                }
            }
        }
        if (sizeof(T) >= 4u && cur_gcd != 1ULL && v != first_t) {
            uint64_t adiff = 0ULL;
            if (kSigned) {
                const int64_t sv = static_cast<int64_t>(v);
                const int64_t fsv = static_cast<int64_t>(first_t);
                adiff = (sv >= fsv)
                            ? (static_cast<uint64_t>(sv) - static_cast<uint64_t>(fsv))
                            : (static_cast<uint64_t>(fsv) - static_cast<uint64_t>(sv));
            } else {
                const uint64_t uv = static_cast<uint64_t>(v);
                const uint64_t fuv = static_cast<uint64_t>(first_t);
                adiff = (uv >= fuv) ? (uv - fuv) : (fuv - uv);
            }
            if (cur_gcd == 0ULL) {
                cur_gcd = adiff;
            } else if ((adiff % cur_gcd) != 0ULL) {
                cur_gcd = FastGcdU64(cur_gcd, adiff);
            }
        }

        if (kSigned) {
            const int64_t sv = static_cast<int64_t>(v);
            if (kComputeAgg) {
                AddSignedTo128(cur_sum_lo, cur_sum_hi, sv);
                if (sv < lo_s) { lo_s = sv; cur_min_cnt = 1u; } else if (sv == lo_s) ++cur_min_cnt;
                if (sv > hi_s) { hi_s = sv; cur_max_cnt = 1u; } else if (sv == hi_s) ++cur_max_cnt;
            } else { if (sv < lo_s) lo_s = sv; if (sv > hi_s) hi_s = sv; }
        } else {
            const uint64_t uv = static_cast<uint64_t>(v);
            if (kComputeAgg) {
                AddUnsignedTo128(cur_sum_lo, cur_sum_hi, uv);
                if (uv < lo_u) { lo_u = uv; cur_min_cnt = 1u; } else if (uv == lo_u) ++cur_min_cnt;
                if (uv > hi_u) { hi_u = uv; cur_max_cnt = 1u; } else if (uv == hi_u) ++cur_max_cnt;
            } else { if (uv < lo_u) lo_u = uv; if (uv > hi_u) hi_u = uv; }
        }

        prev_t = v;
        prev_raw = raw;

        if (do_sample && r == next_sample && sample_seen < 1024u) {
            next_sample += sample_stride;
            ++sample_seen;
            uint32_t slot = static_cast<uint32_t>(tzdb_mix64(raw)) & 2047u;
            bool inserted_or_found = false;
            for (uint32_t p = 0u; p < 64u; ++p) {
                if (!sample_used[slot]) {
                    sample_used[slot] = 1u;
                    sample_ht[slot] = raw;
                    ++sample_uniq;
                    inserted_or_found = true;
                    break;
                }
                if (sample_ht[slot] == raw) {
                    inserted_or_found = true;
                    break;
                }
                slot = (slot + 1u) & 2047u;
            }
            if (!inserted_or_found) sample_overflow = true;
        }
    }

    bloom = cur_bloom; running_gcd = (cur_gcd > 1ULL) ? cur_gcd : 1ULL;
    min_i64 = lo_s; max_i64 = hi_s; min_u64 = lo_u; max_u64 = hi_u;
    sum_lo = cur_sum_lo; sum_hi = cur_sum_hi; min_count = cur_min_cnt; max_count = cur_max_cnt;
    num_runs = cur_runs; max_zz_delta = cur_max_zz;
    min_step_s = (n > 1u) ? cur_min_step : 0LL; max_step_s = (n > 1u) ? cur_max_step : 0LL;
    is_sorted_asc = s_asc; is_sorted_desc = s_desc; is_strict_asc = st_asc; is_strict_desc = st_desc;
}

} // namespace

// ============================================================================
// CPU Fallback Fixed Encoder (Exact ZoneMap + Bloom64 + Sort/Unique Metadata)
// ============================================================================

void EncodeFixedRgCpuFallback(const TzdbFixedEncodeInput &in, std::vector<uint8_t> &out_bytes,
                              TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg,
                              TzdbRgSubPageEntry *out_subpage, bool emit_subpage_index) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    if (out_subpage) std::memset(out_subpage, 0, sizeof(*out_subpage));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    out_desc.extra_u32_1 = in.elem_bytes;

    const uint8_t *data = static_cast<const uint8_t *>(in.data);
    const uint32_t eb = in.elem_bytes;
    const bool is_signed_int = (in.is_signed != 0u) && (in.is_floating == 0u);
    uint64_t null_count = 0ULL, bloom = 0ULL, sum_lo = 0ULL;
    int64_t sum_hi = 0LL, min_i64 = std::numeric_limits<int64_t>::max(), max_i64 = std::numeric_limits<int64_t>::min();
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max(), max_u64 = 0ULL;
    double min_f64 = std::numeric_limits<double>::infinity(), max_f64 = -std::numeric_limits<double>::infinity(), sum_f64 = 0.0;
    bool has_valid = false, all_same = true, has_float_mm = false, hugeint_fits_i64 = (eb == 16u);
    bool float_non_finite = false, has_num_mm = false;
    bool is_sorted_asc = true, is_sorted_desc = true, is_strict_asc = true, is_strict_desc = true;
    uint32_t min_count = 0u, max_count = 0u, num_valid_runs = 0u;
    uint64_t prev_raw = 0ULL, prev_128_lo = 0ULL, prev_128_hi = 0ULL;
    double prev_f64 = 0.0;
    uint8_t first_val_bytes[16];
    std::memset(first_val_bytes, 0, sizeof(first_val_bytes));

    for (uint32_t r = 0u; r < in.row_count; ++r) {
        if (in.has_null != 0u && !BitValid(in.valid_bits, r)) { ++null_count; continue; }
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        const bool was_first = !has_valid;
        if (was_first) { std::memcpy(first_val_bytes, vp, eb); has_valid = true; num_valid_runs = 1u; }
        else if (all_same && std::memcmp(first_val_bytes, vp, eb) != 0) all_same = false;

        if (eb == 16u) {
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(vp, 16u));
            uint64_t lo = 0ULL, hi_u = 0ULL;
            std::memcpy(&lo, vp, 8u); std::memcpy(&hi_u, vp + 8u, 8u);
            if (!was_first) {
                if (lo != prev_128_lo || hi_u != prev_128_hi) {
                    ++num_valid_runs;
                    if (Less128(lo, hi_u, prev_128_lo, prev_128_hi, in.is_signed != 0u)) is_sorted_asc = is_strict_asc = false;
                    else is_sorted_desc = is_strict_desc = false;
                } else is_strict_asc = is_strict_desc = false;
            }
            prev_128_lo = lo; prev_128_hi = hi_u;
            if (static_cast<int64_t>(hi_u) != ((static_cast<int64_t>(lo) < 0) ? -1LL : 0LL)) hugeint_fits_i64 = false;
            else if (hugeint_fits_i64) {
                const int64_t sv = static_cast<int64_t>(lo);
                if (sv < min_i64) min_i64 = sv;
                if (sv > max_i64) max_i64 = sv;
            }
        } else {
            const uint64_t raw_u64 = LoadFixedRawU64Host(data, eb, r, is_signed_int);
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_mix64(raw_u64));
            if (in.is_floating != 0u) {
                double dv = 0.0;
                if (eb == 4u) { float fv = 0.0f; std::memcpy(&fv, vp, 4u); dv = static_cast<double>(fv); }
                else std::memcpy(&dv, vp, 8u);
                if (std::isnan(dv)) { is_sorted_asc = is_sorted_desc = is_strict_asc = is_strict_desc = false; if (!was_first) ++num_valid_runs; }
                else if (!was_first) {
                    if (dv != prev_f64) { ++num_valid_runs; if (dv < prev_f64) is_sorted_asc = is_strict_asc = false; else is_sorted_desc = is_strict_desc = false; }
                    else is_strict_asc = is_strict_desc = false;
                }
                prev_f64 = dv;
                if (!std::isfinite(dv)) float_non_finite = true; else sum_f64 += dv;
                if (!std::isnan(dv)) {
                    if (!has_float_mm) { min_f64 = max_f64 = dv; min_count = max_count = 1u; has_float_mm = true; }
                    else {
                        if (dv < min_f64) { min_f64 = dv; min_count = 1u; } else if (dv == min_f64) ++min_count;
                        if (dv > max_f64) { max_f64 = dv; max_count = 1u; } else if (dv == max_f64) ++max_count;
                    }
                }
            } else if (is_signed_int) {
                const int64_t sv = static_cast<int64_t>(raw_u64);
                if (!was_first) {
                    const int64_t ps = static_cast<int64_t>(prev_raw);
                    if (sv != ps) { ++num_valid_runs; if (sv < ps) is_sorted_asc = is_strict_asc = false; else is_sorted_desc = is_strict_desc = false; }
                    else is_strict_asc = is_strict_desc = false;
                }
                prev_raw = raw_u64;
                AddSignedTo128(sum_lo, sum_hi, sv);
                if (!has_num_mm) { min_i64 = max_i64 = sv; min_count = max_count = 1u; has_num_mm = true; }
                else {
                    if (sv < min_i64) { min_i64 = sv; min_count = 1u; } else if (sv == min_i64) ++min_count;
                    if (sv > max_i64) { max_i64 = sv; max_count = 1u; } else if (sv == max_i64) ++max_count;
                }
            } else {
                if (!was_first) {
                    if (raw_u64 != prev_raw) { ++num_valid_runs; if (raw_u64 < prev_raw) is_sorted_asc = is_strict_asc = false; else is_sorted_desc = is_strict_desc = false; }
                    else is_strict_asc = is_strict_desc = false;
                }
                prev_raw = raw_u64;
                AddUnsignedTo128(sum_lo, sum_hi, raw_u64);
                if (!has_num_mm) { min_u64 = max_u64 = raw_u64; min_count = max_count = 1u; has_num_mm = true; }
                else {
                    if (raw_u64 < min_u64) { min_u64 = raw_u64; min_count = 1u; } else if (raw_u64 == min_u64) ++min_count;
                    if (raw_u64 > max_u64) { max_u64 = raw_u64; max_count = 1u; } else if (raw_u64 == max_u64) ++max_count;
                }
            }
        }
    }

    if (out_agg && eb <= 8u) {
        if (in.is_floating != 0u) {
            if (!float_non_finite) { std::memcpy(&out_agg->sum_lo, &sum_f64, 8u); out_agg->sum_hi = 0LL; out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64); }
            if (has_float_mm || !has_valid) { out_agg->min_count = min_count; out_agg->max_count = max_count; out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT; }
        } else {
            out_agg->sum_lo = sum_lo; out_agg->sum_hi = sum_hi; out_agg->min_count = min_count; out_agg->max_count = max_count;
            out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
        }
    }
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (!has_valid && in.row_count > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL; out_desc.inner_codec = TZDB_INNER_CONSTANT;
        out_bytes.clear();
        if (out_subpage) InitWholeRgSubPageEntry(in.row_count, 0u, TZDB_INNER_CONSTANT, *out_subpage);
        return;
    }
    const uint64_t valid_count = static_cast<uint64_t>(in.row_count) - null_count;
    if (has_valid) {
        if (is_sorted_asc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_ASC;
        if (is_sorted_desc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_DESC;
        if (valid_count == 1ULL || is_strict_asc || is_strict_desc) { out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE; out_desc.zone_map.distinct_count = valid_count; }
        else if (all_same) out_desc.zone_map.distinct_count = 1ULL;
        else out_desc.zone_map.distinct_count = std::min<uint64_t>(valid_count, static_cast<uint64_t>(num_valid_runs));
        if (in.is_floating != 0u) {
            out_desc.zone_map.is_floating = 1u;
            if (has_float_mm) { out_desc.zone_map.has_min_max = 1u; out_desc.zone_map.min_f64 = min_f64; out_desc.zone_map.max_f64 = max_f64; }
        } else if (eb == 16u) {
            if (hugeint_fits_i64) { out_desc.zone_map.has_min_max = 1u; out_desc.zone_map.min_i64 = min_i64; out_desc.zone_map.max_i64 = max_i64; }
        } else if (is_signed_int) {
            out_desc.zone_map.has_min_max = 1u; out_desc.zone_map.min_i64 = min_i64; out_desc.zone_map.max_i64 = max_i64;
        } else {
            out_desc.zone_map.has_min_max = 1u; out_desc.zone_map.is_unsigned = 1u;
            std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u); std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u);
        }
    }
    const bool need_vbits = (null_count > 0ULL);
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;
    if (has_valid && all_same && in.row_count > 0u) {
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
        const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), first_val_bytes, eb);
        if (need_vbits) std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
    } else {
        out_desc.inner_codec = TZDB_INNER_RAW_FIXED;
        TzdbInnerRawFixedHeader hdr; std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = in.row_count; hdr.elem_bytes = eb;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + in.row_count * eb;
        const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
        if (in.row_count > 0u) std::memcpy(out_bytes.data() + sizeof(hdr), data, static_cast<size_t>(in.row_count) * eb);
        if (need_vbits) std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
    }
    out_desc.uncompressed_bytes = static_cast<uint32_t>(out_bytes.size());
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    if (out_subpage) {
        if (emit_subpage_index) BuildTzdbSubPageEntryForUncompressedInner(out_desc, out_bytes.empty() ? nullptr : out_bytes.data(), out_desc.uncompressed_bytes, *out_subpage);
        else InitWholeRgSubPageEntry(in.row_count, out_desc.compressed_bytes, out_desc.inner_codec, *out_subpage);
    }
}

// ============================================================================
// Outer Substream Compressor (Substream-Aligned Zstd / LZ4 Framing)
// ============================================================================

void CompressOuterSubstreamsCpu(const uint8_t *inner, uint32_t inner_len,
                                const std::vector<uint32_t> &substream_ends,
                                uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                uint8_t &out_outer_codec) {
    out_outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    if (inner_len == 0u) {
        out_bytes.clear();
        return;
    }
    if (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE || inner_len < 256u) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    const bool use_zstd = (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_AUTO ||
                           outer_codec_pref == TENZZA_TZDB_OUTER_PREF_ZSTD);
    const uint8_t target_codec =
        use_zstd ? static_cast<uint8_t>(TENZZA_CODEC_ZSTD) : static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);

    constexpr uint32_t kTzdbZstdBlockBytes = 2097152u; // 2 MiB (matches windowLog=21)
    const bool large_zstd = use_zstd && (inner_len >= 262144u);
    const uint32_t max_blk_bytes = large_zstd ? kTzdbZstdBlockBytes : TZDB_MICROBLOCK_BYTES;
    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    std::vector<std::pair<uint32_t, uint32_t>> &ranges = tl.comp_ranges;
    ranges.clear();
    uint32_t cur = 0u;
    for (size_t si = 0u; si < substream_ends.size(); ++si) {
        uint32_t end = substream_ends[si];
        if (end > inner_len) end = inner_len;
        while (cur < end) {
            const uint32_t blk = std::min<uint32_t>(max_blk_bytes, end - cur);
            ranges.push_back(std::make_pair(cur, blk));
            cur += blk;
        }
    }
    while (cur < inner_len) {
        const uint32_t blk = std::min<uint32_t>(max_blk_bytes, inner_len - cur);
        ranges.push_back(std::make_pair(cur, blk));
        cur += blk;
    }

    const uint32_t num_blocks = static_cast<uint32_t>(ranges.size());
    if (num_blocks == 0u) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    const size_t hdr_total =
        sizeof(TzdbOuterFrameHeader) + static_cast<size_t>(num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total + 32u >= inner_len) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    duckdb_zstd::ZSTD_CCtx *cctx_large = nullptr;
    duckdb_zstd::ZSTD_CCtx *cctx_small = nullptr;
    duckdb_zstd::ZSTD_CCtx *probe_cctx = nullptr;
    if (use_zstd) {
        const int small_lvl = GetEffectiveZstdLevel(outer_codec_pref, large_zstd ? 1 : 0);
        const int large_lvl = GetEffectiveZstdLevel(outer_codec_pref, 2);
        if (large_zstd) {
            cctx_large = tl.EnsureCCtx(large_lvl, 21);
        }
        cctx_small = tl.EnsureSmallCCtx(small_lvl);
        probe_cctx = tl.EnsureProbeCCtx();
    }

    RawPodBuf<uint8_t> &scratch = tl.comp_scratch;
    const size_t max_blk_comp =
        use_zstd ? duckdb_zstd::ZSTD_compressBound(max_blk_bytes)
                 : static_cast<size_t>(duckdb_lz4::LZ4_compressBound(max_blk_bytes));
    if (scratch.size() < max_blk_comp + 64u) scratch.resize_uninit(max_blk_comp + 64u);

    auto try_compress_block = [&](const uint8_t *src_p, uint32_t rlen, uint8_t *dst_p,
                                  size_t dst_cap, uint32_t &out_clen, uint8_t &out_codec) -> bool {
        out_clen = rlen;
        out_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        if (rlen < 128u) return false;
        if (use_zstd) {
            duckdb_zstd::ZSTD_CCtx *cctx =
                (large_zstd && rlen > TZDB_MICROBLOCK_BYTES) ? cctx_large : cctx_small;
            if (!cctx) return false;
            if (rlen >= 65536u && !(large_zstd && rlen >= 524288u && num_blocks <= 2u)) {
                const int cls = FastBlockCompressibilityClass(src_p, rlen);
                if (cls < 0) {
                    return false;
                }
                if (cls == 0 && probe_cctx) {
                    constexpr uint32_t kProbeBytes = 4096u;
                    const size_t p1 = duckdb_zstd::ZSTD_compress2(
                        probe_cctx, scratch.data(), scratch.size(), src_p, kProbeBytes);
                    if (duckdb_zstd::ZSTD_isError(p1) || p1 * 100u > kProbeBytes * 99u) {
                        const uint8_t *mid_p = src_p + (rlen >> 1u) - (kProbeBytes >> 1u);
                        const size_t p2 = duckdb_zstd::ZSTD_compress2(
                            probe_cctx, scratch.data(), scratch.size(), mid_p, kProbeBytes);
                        if (duckdb_zstd::ZSTD_isError(p2) || p2 * 100u > kProbeBytes * 99u) {
                            return false;
                        }
                    }
                }
            }
            const size_t zrc = duckdb_zstd::ZSTD_compress2(cctx, dst_p, dst_cap, src_p, rlen);
            if (!duckdb_zstd::ZSTD_isError(zrc) && zrc + 16u < static_cast<size_t>(rlen) &&
                zrc * 100u <= static_cast<size_t>(rlen) * 96u) {
                out_clen = static_cast<uint32_t>(zrc);
                out_codec = target_codec;
                return true;
            }
            return false;
        }
        const int lrc = duckdb_lz4::LZ4_compress_default(
            reinterpret_cast<const char *>(src_p), reinterpret_cast<char *>(dst_p),
            static_cast<int>(rlen), static_cast<int>(dst_cap));
        if (lrc > 0 && static_cast<uint32_t>(lrc) + 16u < rlen &&
            static_cast<size_t>(lrc) * 100u <= static_cast<size_t>(rlen) * 96u) {
            out_clen = static_cast<uint32_t>(lrc);
            out_codec = target_codec;
            return true;
        }
        return false;
    };

    if (num_blocks == 1u) {
        const uint32_t off = ranges[0].first;
        const uint32_t rlen = ranges[0].second;
        uint32_t clen = rlen;
        uint8_t bcodec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        const bool ok = try_compress_block(inner + off, rlen, scratch.data(), scratch.size(), clen,
                                           bcodec);
        const size_t framed_total = hdr_total + static_cast<size_t>(clen);
        if (!ok || framed_total + 32u >= inner_len ||
            framed_total * 100u > static_cast<size_t>(inner_len) * 96u) {
            out_bytes.assign(inner, inner + inner_len);
            return;
        }
        TzdbOuterFrameHeader fhdr; std::memset(&fhdr, 0, sizeof(fhdr));
        fhdr.magic = TZDB_OUTER_FRAME_MAGIC; fhdr.num_blocks = 1u;
        fhdr.uncompressed_bytes = inner_len; fhdr.block_size = max_blk_bytes;
        TzdbOuterBlockDesc bd; std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = 0u; bd.compressed_bytes = clen; bd.uncompressed_bytes = rlen; bd.codec = bcodec;
        out_bytes.clear(); out_bytes.reserve(framed_total);
        const uint8_t *fhdr_p = reinterpret_cast<const uint8_t *>(&fhdr);
        const uint8_t *bd_p = reinterpret_cast<const uint8_t *>(&bd);
        out_bytes.insert(out_bytes.end(), fhdr_p, fhdr_p + sizeof(fhdr));
        out_bytes.insert(out_bytes.end(), bd_p, bd_p + sizeof(bd));
        out_bytes.insert(out_bytes.end(), scratch.data(), scratch.data() + clen);
        out_outer_codec = target_codec;
        return;
    }

    std::vector<TzdbOuterBlockDesc> &bdescs = tl.comp_bdescs;
    bdescs.resize(num_blocks);
    RawPodBuf<uint8_t> &payload = tl.comp_payload;
    payload.clear();
    if (payload.capacity() < static_cast<size_t>(inner_len) + max_blk_comp + 64u) {
        payload.reserve(static_cast<size_t>(inner_len) + max_blk_comp + 64u);
    }

    bool any_compressed = false;
    size_t pay_size = 0u;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        const uint32_t off = ranges[b].first;
        const uint32_t rlen = ranges[b].second;
        const uint8_t *src_p = inner + off;

        const size_t blk_cap = std::max<size_t>(max_blk_comp, static_cast<size_t>(rlen)) + 64u;
        payload.resize_uninit(pay_size + blk_cap);

        uint32_t clen = rlen;
        uint8_t bcodec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        if (try_compress_block(src_p, rlen, payload.data() + pay_size, blk_cap, clen, bcodec)) {
            any_compressed = true;
        } else {
            std::memcpy(payload.data() + pay_size, src_p, rlen);
            clen = rlen;
        }

        TzdbOuterBlockDesc &bd = bdescs[b];
        std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = static_cast<uint32_t>(pay_size);
        bd.compressed_bytes = clen;
        bd.uncompressed_bytes = rlen;
        bd.codec = bcodec;
        pay_size += clen;
    }
    payload.resize_uninit(pay_size);

    const size_t framed_total = hdr_total + pay_size;
    if (!any_compressed || framed_total + 32u >= inner_len ||
        framed_total * 100u > static_cast<size_t>(inner_len) * 95u) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    TzdbOuterFrameHeader fhdr;
    std::memset(&fhdr, 0, sizeof(fhdr));
    fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
    fhdr.num_blocks = num_blocks;
    fhdr.uncompressed_bytes = inner_len;
    fhdr.block_size = max_blk_bytes;

    out_bytes.clear();
    out_bytes.reserve(framed_total);
    const uint8_t *fhdr_p = reinterpret_cast<const uint8_t *>(&fhdr);
    const uint8_t *bdescs_p = reinterpret_cast<const uint8_t *>(bdescs.data());
    out_bytes.insert(out_bytes.end(), fhdr_p, fhdr_p + sizeof(fhdr));
    out_bytes.insert(out_bytes.end(), bdescs_p,
                     bdescs_p + static_cast<size_t>(num_blocks) * sizeof(TzdbOuterBlockDesc));
    if (pay_size > 0u) {
        out_bytes.insert(out_bytes.end(), payload.data(), payload.data() + pay_size);
    }
    out_outer_codec = target_codec;
}

// ============================================================================
// Fast vNext CPU Fixed RG Encoder
//   - 128-bit anchored delta (DECIMAL128 / HUGEINT / UUID)
//   - Lossless ALP + DICT_BYTE_SPLIT for FLOAT / DOUBLE
//   - Exact bit-width FOR_BP / DELTA_FOR_BP, nullable carry-forward delta & RLE
//   - Arbitrary GCD + extended scales, uint32_t RLE runs (> 65535)
//   - Single-pass SORTED_ASC / SORTED_DESC / UNIQUE & distinct_count metadata
// ============================================================================

void EncodeFixedRgFastCpu(const TzdbFixedEncodeInput &in, uint32_t outer_codec_pref,
                          std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                          TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage,
                          bool emit_subpage_index) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    if (out_subpage) std::memset(out_subpage, 0, sizeof(*out_subpage));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    out_desc.extra_u32_1 = in.elem_bytes;

    const uint8_t *data = static_cast<const uint8_t *>(in.data);
    const uint32_t n = in.row_count;
    const uint32_t eb = in.elem_bytes;
    const bool is_signed_int = (in.is_signed != 0u) && (in.is_floating == 0u);

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool has_valid = false;
    bool all_same = true;
    uint8_t first_val_bytes[16];
    std::memset(first_val_bytes, 0, sizeof(first_val_bytes));

    int64_t min_i64 = std::numeric_limits<int64_t>::max(), max_i64 = std::numeric_limits<int64_t>::min(), sum_hi = 0LL;
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max(), max_u64 = 0ULL, sum_lo = 0ULL;
    uint64_t min128_lo = 0ULL, min128_hi = 0ULL, max128_lo = 0ULL, max128_hi = 0ULL;
    double min_f64 = std::numeric_limits<double>::infinity(), max_f64 = -std::numeric_limits<double>::infinity(), sum_f64 = 0.0;
    bool has_float_mm = false, saw_nan = false, hugeint_fits_i64 = (eb == 16u), float_non_finite = false, has_num_mm = false;
    uint32_t min_count = 0u, max_count = 0u;

    uint64_t running_gcd = ((eb == 4u || eb == 8u) && in.is_floating == 0u) ? 0ULL : 1ULL;
    uint64_t first_valid_raw = 0ULL;
    uint32_t num_valid_runs = 0u;
    uint64_t prev_raw = 0ULL;
    double prev_f64 = 0.0;
    uint64_t prev_128_lo = 0ULL, prev_128_hi = 0ULL;
    uint8_t prev_valid_bytes[16];
    std::memset(prev_valid_bytes, 0, sizeof(prev_valid_bytes));
    uint64_t max_zz_delta = 0ULL;
    int64_t min_step_s = std::numeric_limits<int64_t>::max();
    int64_t max_step_s = std::numeric_limits<int64_t>::min();
    bool has_valid_step = false;
    bool is_sorted_asc = true;
    bool is_sorted_desc = true;
    bool is_strict_asc = true;
    bool is_strict_desc = true;

    uint64_t sample_ht[2048];
    uint8_t sample_used[2048];
    if (eb >= 2u) {
        std::memset(sample_used, 0, sizeof(sample_used));
    }
    const uint32_t sample_stride = (n >= 1024u) ? (n / 1024u) : 1u;
    uint32_t sample_seen = 0u;
    uint32_t sample_uniq = 0u;
    bool sample_overflow = false;

    const bool want_agg = (out_agg != nullptr);
    if (in.has_null == 0u && in.is_floating == 0u &&
        (eb == 1u || eb == 2u || eb == 4u || eb == 8u)) {
#define TENZZA_DISPATCH_SCAN_TYPED(T, SGN)                                                        \
    do {                                                                                          \
        if (want_agg) {                                                                           \
            ScanNonNullFixedTyped<T, SGN, true>(                                                  \
                data, n, sample_stride, first_val_bytes, has_valid, all_same, bloom,              \
                running_gcd, min_i64, max_i64, min_u64, max_u64, sum_lo, sum_hi, min_count,       \
                max_count, has_num_mm, num_valid_runs, max_zz_delta, min_step_s, max_step_s,      \
                is_sorted_asc, is_sorted_desc, is_strict_asc, is_strict_desc, sample_ht,          \
                sample_used, sample_seen, sample_uniq, sample_overflow);                          \
        } else {                                                                                  \
            ScanNonNullFixedTyped<T, SGN, false>(                                                 \
                data, n, sample_stride, first_val_bytes, has_valid, all_same, bloom,              \
                running_gcd, min_i64, max_i64, min_u64, max_u64, sum_lo, sum_hi, min_count,       \
                max_count, has_num_mm, num_valid_runs, max_zz_delta, min_step_s, max_step_s,      \
                is_sorted_asc, is_sorted_desc, is_strict_asc, is_strict_desc, sample_ht,          \
                sample_used, sample_seen, sample_uniq, sample_overflow);                          \
        }                                                                                         \
    } while (0)
        if (eb == 1u) {
            if (is_signed_int) { TENZZA_DISPATCH_SCAN_TYPED(int8_t, true); }
            else { TENZZA_DISPATCH_SCAN_TYPED(uint8_t, false); }
        } else if (eb == 2u) {
            if (is_signed_int) { TENZZA_DISPATCH_SCAN_TYPED(int16_t, true); }
            else { TENZZA_DISPATCH_SCAN_TYPED(uint16_t, false); }
        } else if (eb == 4u) {
            if (is_signed_int) { TENZZA_DISPATCH_SCAN_TYPED(int32_t, true); }
            else { TENZZA_DISPATCH_SCAN_TYPED(uint32_t, false); }
        } else {
            if (is_signed_int) { TENZZA_DISPATCH_SCAN_TYPED(int64_t, true); }
            else { TENZZA_DISPATCH_SCAN_TYPED(uint64_t, false); }
        }
#undef TENZZA_DISPATCH_SCAN_TYPED
        if (has_valid) {
            first_valid_raw = LoadFixedU64Cpu(first_val_bytes, eb, is_signed_int);
            has_valid_step = (n > 1u);
        }
    } else {
        uint32_t next_sample = 0u;
        bool bloom_sat = false;
        auto add_bloom_hash = [&](uint64_t h) {
            const uint64_t nb = tzdb_bloom64_add_hash(bloom, h);
            if (nb != bloom) {
                bloom = nb;
                if (TzdbPopcount64(bloom) >= 60u) {
                    bloom = ~0ULL;
                    bloom_sat = true;
                }
            }
        };
        auto add_sample_key = [&](uint64_t k) {
            ++sample_seen;
            uint32_t slot = static_cast<uint32_t>(tzdb_mix64(k)) & 2047u;
            bool done = false;
            for (uint32_t p = 0u; p < 64u; ++p) {
                if (!sample_used[slot]) {
                    sample_used[slot] = 1u;
                    sample_ht[slot] = k;
                    ++sample_uniq;
                    done = true;
                    break;
                }
                if (sample_ht[slot] == k) {
                    done = true;
                    break;
                }
                slot = (slot + 1u) & 2047u;
            }
            if (!done) sample_overflow = true;
        };

        for (uint32_t r = 0u; r < n; ++r) {
            const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
            if (!valid) {
                ++null_count;
                continue;
            }
            const uint8_t *vp = data + static_cast<size_t>(r) * eb;
            const bool was_first = !has_valid;
            if (was_first) {
                std::memcpy(first_val_bytes, vp, eb);
                std::memcpy(prev_valid_bytes, vp, eb);
                has_valid = true;
                num_valid_runs = 1u;
            } else {
                if (all_same && std::memcmp(first_val_bytes, vp, eb) != 0) all_same = false;
                if (std::memcmp(vp, prev_valid_bytes, eb) != 0) {
                    ++num_valid_runs;
                    std::memcpy(prev_valid_bytes, vp, eb);
                }
            }

            if (eb == 16u) {
                const uint64_t h16 = tzdb_hash_bytes64(vp, 16u);
                if (!bloom_sat) add_bloom_hash(h16);
                uint64_t lo = 0ULL;
                uint64_t hi_u = 0ULL;
                std::memcpy(&lo, vp, 8u);
                std::memcpy(&hi_u, vp + 8u, 8u);
                if (was_first) {
                    min128_lo = max128_lo = prev_128_lo = lo;
                    min128_hi = max128_hi = prev_128_hi = hi_u;
                } else {
                    if (Less128(lo, hi_u, min128_lo, min128_hi, in.is_signed != 0u)) {
                        min128_lo = lo;
                        min128_hi = hi_u;
                    }
                    if (Less128(max128_lo, max128_hi, lo, hi_u, in.is_signed != 0u)) {
                        max128_lo = lo;
                        max128_hi = hi_u;
                    }
                    if (lo != prev_128_lo || hi_u != prev_128_hi) {
                        if (Less128(lo, hi_u, prev_128_lo, prev_128_hi, in.is_signed != 0u)) {
                            is_sorted_asc = is_strict_asc = false;
                        } else {
                            is_sorted_desc = is_strict_desc = false;
                        }
                    } else {
                        is_strict_asc = is_strict_desc = false;
                    }
                    prev_128_lo = lo;
                    prev_128_hi = hi_u;
                }
                const int64_t hi = static_cast<int64_t>(hi_u);
                const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
                if (hi != expected_hi) {
                    hugeint_fits_i64 = false;
                } else if (hugeint_fits_i64) {
                    const int64_t sv = static_cast<int64_t>(lo);
                    if (sv < min_i64) min_i64 = sv;
                    if (sv > max_i64) max_i64 = sv;
                }
                if (r >= next_sample && sample_seen < 1024u) {
                    next_sample = r + sample_stride;
                    add_sample_key(h16);
                }
            } else if (in.is_floating != 0u) {
                double dv = 0.0;
                uint64_t raw_bits = 0ULL;
                std::memcpy(&raw_bits, vp, eb);
                if (eb == 4u) {
                    float fv = 0.0f;
                    std::memcpy(&fv, vp, 4u);
                    dv = static_cast<double>(fv);
                } else {
                    std::memcpy(&dv, vp, 8u);
                }
                if (want_agg) {
                    if (!std::isfinite(dv)) float_non_finite = true;
                    else sum_f64 += dv;
                }
                if (std::isnan(dv)) {
                    saw_nan = true;
                    is_sorted_asc = is_sorted_desc = is_strict_asc = is_strict_desc = false;
                } else {
                    if (!was_first) {
                        if (dv != prev_f64) {
                            if (dv < prev_f64) { is_sorted_asc = is_strict_asc = false; }
                            else if (dv > prev_f64) { is_sorted_desc = is_strict_desc = false; }
                        } else {
                            is_strict_asc = is_strict_desc = false;
                        }
                    }
                    prev_f64 = dv;
                    if (!has_float_mm) {
                        min_f64 = max_f64 = dv;
                        min_count = max_count = 1u;
                        has_float_mm = true;
                    } else if (want_agg) {
                        if (dv < min_f64) { min_f64 = dv; min_count = 1u; }
                        else if (dv == min_f64) { ++min_count; }
                        if (dv > max_f64) { max_f64 = dv; max_count = 1u; }
                        else if (dv == max_f64) { ++max_count; }
                    } else {
                        if (dv < min_f64) min_f64 = dv;
                        if (dv > max_f64) max_f64 = dv;
                    }
                }
                if (!bloom_sat) add_bloom_hash(tzdb_mix64(raw_bits));
                if (r >= next_sample && sample_seen < 1024u) {
                    next_sample = r + sample_stride;
                    add_sample_key(raw_bits);
                }
            } else {
                const uint64_t raw = LoadFixedU64Cpu(vp, eb, is_signed_int);
                if (!bloom_sat) add_bloom_hash(tzdb_mix64(raw));
                if (was_first) {
                    first_valid_raw = raw;
                    prev_raw = raw;
                } else {
                    if ((eb == 4u || eb == 8u) && running_gcd != 1ULL && raw != first_valid_raw) {
                        uint64_t adiff = 0ULL;
                        if (is_signed_int) {
                            const int64_t sv = static_cast<int64_t>(raw);
                            const int64_t fsv = static_cast<int64_t>(first_valid_raw);
                            adiff = (sv >= fsv)
                                        ? (static_cast<uint64_t>(sv) - static_cast<uint64_t>(fsv))
                                        : (static_cast<uint64_t>(fsv) - static_cast<uint64_t>(sv));
                        } else {
                            adiff = (raw >= first_valid_raw) ? (raw - first_valid_raw)
                                                             : (first_valid_raw - raw);
                        }
                        if (running_gcd == 0ULL) running_gcd = adiff;
                        else if ((adiff % running_gcd) != 0ULL) running_gcd = FastGcdU64(running_gcd, adiff);
                    }
                    if (is_signed_int) {
                        const int64_t sv = static_cast<int64_t>(raw);
                        const int64_t ps = static_cast<int64_t>(prev_raw);
                        if (sv != ps) {
                            if (sv < ps) { is_sorted_asc = is_strict_asc = false; }
                            else { is_sorted_desc = is_strict_desc = false; }
                        } else {
                            is_strict_asc = is_strict_desc = false;
                        }
                    } else {
                        if (raw != prev_raw) {
                            if (raw < prev_raw) { is_sorted_asc = is_strict_asc = false; }
                            else { is_sorted_desc = is_strict_desc = false; }
                        } else {
                            is_strict_asc = is_strict_desc = false;
                        }
                    }
                    if (eb >= 2u) {
                        const int64_t d = static_cast<int64_t>(raw - prev_raw);
                        if (!has_valid_step) {
                            min_step_s = max_step_s = d;
                            has_valid_step = true;
                        } else {
                            if (d < min_step_s) min_step_s = d;
                            if (d > max_step_s) max_step_s = d;
                        }
                        const uint64_t zz =
                            (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
                        if (zz > max_zz_delta) max_zz_delta = zz;
                    }
                    prev_raw = raw;
                }
                if (is_signed_int) {
                    const int64_t sv = static_cast<int64_t>(raw);
                    if (want_agg) AddSignedTo128(sum_lo, sum_hi, sv);
                    if (!has_num_mm) {
                        min_i64 = max_i64 = sv;
                        min_count = max_count = 1u;
                        has_num_mm = true;
                    } else if (want_agg) {
                        if (sv < min_i64) { min_i64 = sv; min_count = 1u; }
                        else if (sv == min_i64) { ++min_count; }
                        if (sv > max_i64) { max_i64 = sv; max_count = 1u; }
                        else if (sv == max_i64) { ++max_count; }
                    } else {
                        if (sv < min_i64) min_i64 = sv;
                        if (sv > max_i64) max_i64 = sv;
                    }
                } else {
                    if (want_agg) AddUnsignedTo128(sum_lo, sum_hi, raw);
                    if (!has_num_mm) {
                        min_u64 = max_u64 = raw;
                        min_count = max_count = 1u;
                        has_num_mm = true;
                    } else if (want_agg) {
                        if (raw < min_u64) { min_u64 = raw; min_count = 1u; }
                        else if (raw == min_u64) { ++min_count; }
                        if (raw > max_u64) { max_u64 = raw; max_count = 1u; }
                        else if (raw == max_u64) { ++max_count; }
                    } else {
                        if (raw < min_u64) min_u64 = raw;
                        if (raw > max_u64) max_u64 = raw;
                    }
                }
                if (eb >= 2u && r >= next_sample && sample_seen < 1024u) {
                    next_sample = r + sample_stride;
                    add_sample_key(raw);
                }
            }
        }
        if (running_gcd == 0ULL) running_gcd = 1ULL;
    }

    if (out_agg && eb <= 8u) {
        if (in.is_floating != 0u) {
            if (!float_non_finite) { std::memcpy(&out_agg->sum_lo, &sum_f64, 8u); out_agg->sum_hi = 0LL; out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64); }
            if (has_float_mm || !has_valid) { out_agg->min_count = min_count; out_agg->max_count = max_count; out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT; }
        } else {
            out_agg->sum_lo = sum_lo; out_agg->sum_hi = sum_hi; out_agg->min_count = min_count; out_agg->max_count = max_count;
            out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
        }
    }
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (eb == 16u) {
        if (has_valid && hugeint_fits_i64) { out_desc.zone_map.has_min_max = 1u; out_desc.zone_map.min_i64 = min_i64; out_desc.zone_map.max_i64 = max_i64; }
    } else if (in.is_floating != 0u) {
        if (has_float_mm) { out_desc.zone_map.has_min_max = 1u; out_desc.zone_map.is_floating = 1u; out_desc.zone_map.min_f64 = min_f64; out_desc.zone_map.max_f64 = max_f64; }
    } else if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        if (is_signed_int) { out_desc.zone_map.min_i64 = min_i64; out_desc.zone_map.max_i64 = max_i64; }
        else { out_desc.zone_map.is_unsigned = 1u; std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u); std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u); }
    }

    if (!has_valid && n > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        if (out_subpage) {
            InitWholeRgSubPageEntry(n, 0u, TZDB_INNER_CONSTANT, *out_subpage);
        }
        return;
    }

    const bool need_vbits = (null_count > 0ULL);
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
    const uint64_t valid_count = static_cast<uint64_t>(n) - null_count;

    // Populate single-pass SORTED_ASC / SORTED_DESC / UNIQUE & distinct_count metadata.
    bool is_unique_exact = false;
    if (has_valid) {
        if (is_sorted_asc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_ASC;
        if (is_sorted_desc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_DESC;
        if (valid_count == 1ULL || is_strict_asc || is_strict_desc) {
            is_unique_exact = true;
        } else if (!all_same && !saw_nan && num_valid_runs == valid_count &&
                   ((sample_seen == valid_count && sample_uniq == valid_count && !sample_overflow &&
                     in.is_floating == 0u && eb <= 8u) ||
                    (sample_seen >= 32u && sample_uniq == sample_seen && !sample_overflow &&
                     CheckExactUniqueFixed(data, in.valid_bits, need_vbits, n, eb, is_signed_int,
                                           in.is_floating != 0u, valid_count)))) {
            is_unique_exact = true;
        }
        if (is_unique_exact) {
            out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE;
            out_desc.zone_map.distinct_count = valid_count;
        } else if (all_same) {
            out_desc.zone_map.distinct_count = 1ULL;
        } else if (is_sorted_asc || is_sorted_desc) {
            out_desc.zone_map.distinct_count = static_cast<uint64_t>(num_valid_runs);
        } else if (sample_seen == valid_count && !sample_overflow && eb >= 2u &&
                   in.is_floating == 0u && eb <= 8u) {
            out_desc.zone_map.distinct_count = static_cast<uint64_t>(sample_uniq);
        } else {
            uint64_t ub = std::min<uint64_t>(valid_count, static_cast<uint64_t>(num_valid_runs));
            if (eb <= 8u && in.is_floating == 0u) {
                const uint64_t ru =
                    is_signed_int
                        ? (static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64))
                        : (max_u64 - min_u64);
                if (ru < ub) ub = ru + 1ULL;
            }
            out_desc.zone_map.distinct_count = ub;
        }
    }

    if (has_valid && all_same && n > 0u) {
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        out_desc.zone_map.distinct_count = 1ULL;
        const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
        const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), first_val_bytes, eb);
        if (need_vbits) std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        out_desc.uncompressed_bytes = total; out_desc.compressed_bytes = total;
        if (out_subpage) InitWholeRgSubPageEntry(n, total, TZDB_INNER_CONSTANT, *out_subpage);
        return;
    }

    if (n == 0u) {
        EncodeFixedRgCpuFallback(in, out_bytes, out_desc, out_agg, out_subpage, emit_subpage_index);
        return;
    }

    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    FixedCandidate best;
    std::vector<uint8_t> cand_inner;
    std::vector<uint32_t> cand_sub;
    const bool keep_inner = emit_subpage_index && (out_subpage != nullptr);

    // 1. General integer codecs (eb <= 8, non-floating)
    if (eb <= 8u && in.is_floating == 0u) {
        const uint64_t base_u = is_signed_int ? static_cast<uint64_t>(min_i64) : min_u64;
        const uint64_t range_u =
            is_signed_int ? (static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64))
                          : (max_u64 - min_u64);
        const uint32_t for_bits = tzdb_bits_required_u64(range_u);
        const uint32_t for_bytes = ActiveBytesForMaxU64(range_u, eb);
        const uint64_t scale_factor =
            (running_gcd > 1ULL && IsStandardOrSmallScale(running_gcd)) ? running_gcd : 1ULL;
        const uint64_t scaled_range_u =
            (scale_factor > 1ULL) ? (range_u / scale_factor) : range_u;
        const uint32_t eff_for_bytes = ActiveBytesForMaxU64(scaled_range_u, eb);
        const bool use_scale_for = (scale_factor > 1ULL && eff_for_bytes < for_bytes);
        const uint64_t chosen_for_scale = use_scale_for ? scale_factor : 1ULL;

        const bool delta_safe =
            (eb >= 2u && n > 1u &&
             range_u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
        int64_t eff_min_step = has_valid_step ? min_step_s : 0LL;
        int64_t eff_max_step = has_valid_step ? max_step_s : 0LL;
        if (need_vbits) {
            if (0LL < eff_min_step) eff_min_step = 0LL;
            if (0LL > eff_max_step) eff_max_step = 0LL;
        }
        const uint64_t delta_span_u =
            delta_safe ? (static_cast<uint64_t>(eff_max_step) - static_cast<uint64_t>(eff_min_step))
                       : ~0ULL;
        const uint32_t delta_bits = delta_safe ? tzdb_bits_required_u64(delta_span_u) : 64u;

        // 1a. Fast early-out RLE only when runs are very sparse (<1024 runs).
        const uint64_t rle_raw = static_cast<uint64_t>(num_valid_runs) * (eb + 4u);
        const uint64_t for_est_raw =
            std::max<uint64_t>(1ULL, (static_cast<uint64_t>(n) * for_bits + 7ULL) / 8ULL);
        const bool rle_candidate =
            (static_cast<uint64_t>(num_valid_runs) * 100ULL <= static_cast<uint64_t>(n) * 65ULL &&
             rle_raw * 100ULL <= static_cast<uint64_t>(n) * eb * 98ULL);
        if (rle_candidate && num_valid_runs < 1024u && rle_raw * 100ULL <= for_est_raw * 35ULL) {
            BuildRleInner(data, in.valid_bits, need_vbits, n, eb, num_valid_runs, first_val_bytes,
                          cand_inner, cand_sub);
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_RLE, outer_codec_pref,
                                   false);
            FinalizeFixedBest(best, n, outer_codec_pref, emit_subpage_index, out_bytes, out_desc,
                              out_subpage);
            return;
        }

        // 1b. Very narrow bit-widths (eb == 1 or for_bits <= 6): FOR_BP (+ DELTA_FOR_BP if tighter).
        if (eb == 1u || for_bits <= 6u) {
            BuildForBpInner(data, in.valid_bits, need_vbits, n, eb, is_signed_int, base_u, for_bits,
                            tl, cand_inner, cand_sub);
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_FOR_BP, outer_codec_pref,
                                   keep_inner);
            if (delta_safe && delta_bits < for_bits) {
                BuildDeltaForBpInner(data, in.valid_bits, need_vbits, n, eb, is_signed_int,
                                     first_valid_raw, eff_min_step, delta_bits, tl, cand_inner,
                                     cand_sub);
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_DELTA_FOR_BP,
                                       outer_codec_pref, keep_inner);
            }
            if (rle_candidate) {
                BuildRleInner(data, in.valid_bits, need_vbits, n, eb, num_valid_runs,
                              first_val_bytes, cand_inner, cand_sub);
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_RLE, outer_codec_pref,
                                       false);
            }
            FinalizeFixedBest(best, n, outer_codec_pref, emit_subpage_index, out_bytes, out_desc,
                              out_subpage);
            return;
        }

        // 1c. High-skew columns -> DICT_BYTE_SPLIT.
        uint32_t max_win_nd = 0u;
        if (eff_for_bytes == 2u) {
            const uint64_t num = static_cast<uint64_t>(n) * 90ULL;
            max_win_nd = static_cast<uint32_t>(
                std::min<uint64_t>(256ULL, (num > 0ULL) ? ((num - 1ULL) / (100ULL * eb)) : 0ULL));
        } else if (eff_for_bytes >= 3u) {
            const uint64_t coeff = static_cast<uint64_t>(eff_for_bytes) * 95ULL - 200ULL;
            const uint64_t num = static_cast<uint64_t>(n) * coeff;
            max_win_nd = static_cast<uint32_t>(
                std::min<uint64_t>(65536ULL, (num > 0ULL) ? ((num - 1ULL) / (100ULL * eb)) : 0ULL));
            if (max_win_nd < 256u) {
                const uint64_t num1 = static_cast<uint64_t>(n) *
                                      (static_cast<uint64_t>(eff_for_bytes) * 95ULL - 100ULL);
                max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(
                    256ULL, (num1 > 0ULL) ? ((num1 - 1ULL) / (100ULL * eb)) : 0ULL));
            }
        }
        const bool dict_sample_ok =
            (eff_for_bytes >= 6u && eb == 8u) ? (sample_uniq < sample_seen)
                                              : (sample_uniq * 10u < sample_seen * 9u);
        if (max_win_nd > 0u && sample_seen > 0u && sample_uniq <= max_win_nd && dict_sample_ok) {
            uint32_t nd = 0u;
            if (TryBuildDictByteSplitU64(data, in.valid_bits, need_vbits, n, eb, is_signed_int,
                                         false, base_u, max_win_nd, sample_uniq, eff_for_bytes, tl,
                                         cand_inner, cand_sub, nd)) {
                out_desc.zone_map.distinct_count = nd;
                if (nd == valid_count) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE;
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_DICT_BYTE_SPLIT,
                                       outer_codec_pref, keep_inner);
                if (nd <= 4096u && eff_for_bytes >= 4u && best.valid) {
                    FinalizeFixedBest(best, n, outer_codec_pref, emit_subpage_index, out_bytes,
                                      out_desc, out_subpage);
                    return;
                }
            } else if (nd > 0u) {
                out_desc.zone_map.distinct_count = nd;
            }
        }

        // 1d. Scaled or unscaled ZigZag-Delta BYTE_SPLIT (works on nullable columns too!).
        bool emitted_zz = false;
        if (delta_safe) {
            const uint64_t zz_scale = (scale_factor > 1ULL) ? scale_factor : 1ULL;
            uint64_t eff_max_zz = max_zz_delta;
            if (zz_scale > 1ULL) {
                const uint64_t max_d_abs = (max_zz_delta + 1ULL) >> 1u;
                eff_max_zz = (max_d_abs / zz_scale) << 1u;
            }
            const uint32_t zz_bytes = ActiveBytesForMaxU64(eff_max_zz, eb);
            if (zz_bytes < eff_for_bytes || (zz_scale > 1ULL && zz_bytes <= eff_for_bytes)) {
                BuildZigZagByteSplitInner(data, in.valid_bits, need_vbits, n, eb, is_signed_int,
                                          first_valid_raw, zz_bytes, zz_scale, cand_inner,
                                          cand_sub);
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_BYTE_SPLIT,
                                       outer_codec_pref, keep_inner);
                emitted_zz = true;
            }
        }

        // 1e. Exact bit-width DELTA_FOR_BP (nullable carry-forward) when tighter than FOR.
        if (delta_safe && delta_bits < for_bits && delta_bits <= 62u &&
            (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE ||
             (delta_bits < eff_for_bytes * 8u &&
              (!emitted_zz || !best.valid || best.comp.size() * 4u > n)))) {
            BuildDeltaForBpInner(data, in.valid_bits, need_vbits, n, eb, is_signed_int,
                                 first_valid_raw, eff_min_step, delta_bits, tl, cand_inner,
                                 cand_sub);
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_DELTA_FOR_BP,
                                   outer_codec_pref, keep_inner);
        }

        // 1f. General FOR + Byte-Split (with optional arbitrary GCD scaling & clustered NULL carry).
        if (!best.valid || !emitted_zz || best.comp.size() > static_cast<size_t>(eff_for_bytes) * n / 4u) {
            const bool carry_nulls = need_vbits && (num_valid_runs * 2u < n);
            BuildForByteSplitInner(data, in.valid_bits, need_vbits, n, eb, is_signed_int, base_u,
                                   eff_for_bytes, chosen_for_scale, carry_nulls, cand_inner,
                                   cand_sub);
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_BYTE_SPLIT,
                                   outer_codec_pref, keep_inner);
        }

        // 1g. Exact bit-width FOR_BP across 1..62 bits whenever it can beat BYTE_SPLIT
        //     under BOTH CODEC 'none' and CODEC 'zstd'/'lz4'!
        if (!use_scale_for && for_bits >= 7u && for_bits <= 62u &&
            for_bits < eff_for_bytes * 8u) {
            const uint32_t for_raw_total =
                static_cast<uint32_t>(sizeof(TzdbInnerForBpHeader)) +
                tzdb_bitpack_bytes_u64(n, for_bits) + (need_vbits ? (vbytes + 8u) : 0u);
            const bool test_for_bp =
                (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE) || !best.valid ||
                (for_raw_total < best.comp.size()) ||
                (for_bits <= 24u && (eff_for_bytes * 8u - for_bits) >= 2u &&
                 best.comp.size() * 100u > static_cast<size_t>(for_raw_total) * 85u);
            if (test_for_bp) {
                BuildForBpInner(data, in.valid_bits, need_vbits, n, eb, is_signed_int, base_u,
                                for_bits, tl, cand_inner, cand_sub);
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_FOR_BP,
                                       outer_codec_pref, keep_inner);
            }
        }

        // 1h. Moderate-run RLE tournament.
        if (rle_candidate) {
            BuildRleInner(data, in.valid_bits, need_vbits, n, eb, num_valid_runs, first_val_bytes,
                          cand_inner, cand_sub);
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_RLE, outer_codec_pref,
                                   false);
        }

        // 1i. Contiguous RAW_FIXED + large-window Zstd for wide high-entropy repeating values
        //     (>65536 uniques where byte-splitting destroys cross-row multi-byte LZ matches).
        const bool want_raw_zstd =
            (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_ZSTD ||
             outer_codec_pref == TENZZA_TZDB_OUTER_PREF_AUTO) &&
            eb == 8u && eff_for_bytes >= 6u && n >= 32768u &&
            (!best.valid || best.comp.size() * 100u > static_cast<size_t>(n) * eb * 80u);
        if (want_raw_zstd) {
            TzdbInnerRawFixedHeader rh;
            std::memset(&rh, 0, sizeof(rh));
            rh.num_rows = n; rh.elem_bytes = eb;
            const uint32_t db = static_cast<uint32_t>(sizeof(rh)) + n * eb;
            const uint32_t tot = need_vbits ? (tzdb_align_up_u32(db, 8u) + vbytes) : db;
            cand_inner.assign(tot, 0u);
            std::memcpy(cand_inner.data(), &rh, sizeof(rh));
            std::memcpy(cand_inner.data() + sizeof(rh), data, static_cast<size_t>(n) * eb);
            if (need_vbits) std::memcpy(cand_inner.data() + tzdb_align_up_u32(db, 8u), in.valid_bits, vbytes);
            cand_sub.assign(1u, tot);
            std::vector<uint8_t> raw_comp;
            uint8_t raw_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            CompressOuterSubstreamsCpu(cand_inner.data(), tot, cand_sub, outer_codec_pref, raw_comp, raw_oc);
            if (raw_oc != TENZZA_CODEC_NONE &&
                (!best.valid || raw_comp.size() * 100u < best.comp.size() * 95u)) {
                best.comp.swap(raw_comp); best.inner_codec = TZDB_INNER_RAW_FIXED;
                best.outer_codec = raw_oc; best.uncomp_bytes = tot; best.valid = true;
                if (keep_inner) { best.inner.swap(cand_inner); best.sub_ends.swap(cand_sub); }
            }
        }

        FinalizeFixedBest(best, n, outer_codec_pref, emit_subpage_index, out_bytes, out_desc,
                          out_subpage);
        return;
    }

    // 2. FLOAT / DOUBLE (eb == 4 or 8): ALP + DICT_BYTE_SPLIT + RLE + BYTE_SPLIT tournament
    if (in.is_floating != 0u && (eb == 4u || eb == 8u)) {
        if (TryBuildAlpInner(data, in.valid_bits, need_vbits, n, eb, tl, cand_inner, cand_sub)) {
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_ALP, outer_codec_pref, false);
        }
        const uint64_t coeff = static_cast<uint64_t>(eb) * 95ULL - 200ULL;
        uint32_t max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(65536ULL, (static_cast<uint64_t>(n) * coeff) / (100ULL * eb)));
        if (max_win_nd < 256u) {
            max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(256ULL, (static_cast<uint64_t>(n) * (static_cast<uint64_t>(eb) * 95ULL - 100ULL)) / (100ULL * eb)));
        }
        if (max_win_nd > 0u && sample_seen > 0u && sample_uniq <= max_win_nd && sample_uniq * 10u < sample_seen * 9u) {
            uint64_t fill_bits = 0ULL;
            std::memcpy(&fill_bits, first_val_bytes, eb);
            uint32_t nd = 0u;
            if (TryBuildDictByteSplitU64(data, in.valid_bits, need_vbits, n, eb, false, true, fill_bits, max_win_nd, sample_uniq, eb, tl, cand_inner, cand_sub, nd)) {
                out_desc.zone_map.distinct_count = nd;
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_DICT_BYTE_SPLIT, outer_codec_pref, keep_inner);
            }
        }
        if (static_cast<uint64_t>(num_valid_runs) * 100ULL <= static_cast<uint64_t>(n) * 65ULL) {
            BuildRleInner(data, in.valid_bits, need_vbits, n, eb, num_valid_runs, first_val_bytes, cand_inner, cand_sub);
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_RLE, outer_codec_pref, false);
        }
        BuildRawByteSplitInner(data, in.valid_bits, need_vbits, n, eb, cand_inner, cand_sub);
        ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_BYTE_SPLIT, outer_codec_pref, keep_inner);
        FinalizeFixedBest(best, n, outer_codec_pref, emit_subpage_index, out_bytes, out_desc, out_subpage);
        return;
    }

    // 3. DECIMAL128 / HUGEINT / UUID (eb == 16): 128-bit anchored delta + DICT_BS + RLE + BS
    if (eb == 16u) {
        uint64_t span_lo = 0ULL, span_hi = 0ULL;
        Sub128(max128_lo, max128_hi, min128_lo, min128_hi, span_lo, span_hi);
        if (span_hi == 0ULL) {
            tl.fixed_deltas.resize(n);
            uint64_t *deltas = tl.fixed_deltas.data();
            uint64_t gcd128 = 0ULL;
            for (uint32_t r = 0u; r < n; ++r) {
                if (need_vbits && !BitValid(in.valid_bits, r)) { deltas[r] = 0ULL; continue; }
                const uint8_t *vp = data + static_cast<size_t>(r) * 16u;
                uint64_t lo = 0ULL, hi = 0ULL, dlo = 0ULL, dhi = 0ULL;
                std::memcpy(&lo, vp, 8u); std::memcpy(&hi, vp + 8u, 8u);
                Sub128(lo, hi, min128_lo, min128_hi, dlo, dhi);
                deltas[r] = dlo;
                if (dlo != 0ULL && gcd128 != 1ULL) gcd128 = (gcd128 == 0ULL) ? dlo : (((dlo % gcd128) == 0ULL) ? gcd128 : FastGcdU64(gcd128, dlo));
            }
            const uint64_t scale128 = (gcd128 > 1ULL) ? gcd128 : 1ULL;
            const uint64_t s_span = (scale128 > 1ULL) ? (span_lo / scale128) : span_lo;
            const uint32_t s_bw = tzdb_bits_required_u64(s_span);
            const uint32_t s_ab = ActiveBytesForMaxU64(s_span, 8u);

            std::vector<uint64_t> sdeltas(n, 0ULL);
            uint64_t first_sd = 0ULL, prev_sd = 0ULL;
            int64_t min_st = 0LL, max_st = 0LL;
            bool got_first_sd = false, has_st = false;
            for (uint32_t r = 0u; r < n; ++r) {
                if (need_vbits && !BitValid(in.valid_bits, r)) { sdeltas[r] = 0ULL; continue; }
                const uint64_t sd = (scale128 > 1ULL) ? (deltas[r] / scale128) : deltas[r];
                sdeltas[r] = sd;
                if (!got_first_sd) { first_sd = prev_sd = sd; got_first_sd = true; }
                else {
                    const int64_t st = static_cast<int64_t>(sd - prev_sd);
                    if (!has_st) { min_st = max_st = st; has_st = true; }
                    else { if (st < min_st) min_st = st; if (st > max_st) max_st = st; }
                    prev_sd = sd;
                }
            }
            auto alloc_f128 = [&](uint8_t sub_mode, uint32_t p0, uint32_t p1, uint32_t pbytes) -> uint8_t * {
                const uint32_t dend = static_cast<uint32_t>(sizeof(TzdbInnerFixed128DeltaHeader)) + pbytes;
                const uint32_t total = need_vbits ? (tzdb_align_up_u32(dend, 8u) + vbytes) : dend;
                TzdbInnerFixed128DeltaHeader hdr; std::memset(&hdr, 0, sizeof(hdr));
                hdr.base_lo = min128_lo; hdr.base_hi = min128_hi;
                hdr.scale_factor = (scale128 > 1ULL) ? scale128 : 0ULL;
                hdr.num_rows = n; hdr.payload_bytes = pbytes;
                hdr.param0 = p0; hdr.param1 = p1; hdr.sub_mode = sub_mode;
                cand_inner.assign(total, 0u);
                std::memcpy(cand_inner.data(), &hdr, sizeof(hdr));
                if (need_vbits) std::memcpy(cand_inner.data() + tzdb_align_up_u32(dend, 8u), in.valid_bits, vbytes);
                return cand_inner.data() + sizeof(hdr);
            };

            // 3a. FIXED_128_DELTA FOR_BP
            {
                const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, s_bw);
                uint8_t *pay = alloc_f128(TZDB_F128_SUBMODE_FOR_BP, s_bw, 0u, pbytes);
                if (s_bw > 0u) PackForBitsU64(sdeltas.data(), n, s_bw, pay);
                cand_sub.assign(1u, static_cast<uint32_t>(cand_inner.size()));
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_FIXED_128_DELTA, outer_codec_pref, false);
            }
            // 3b. FIXED_128_DELTA DELTA_FOR_BP
            if (n > 1u && s_span <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                if (!has_st) min_st = max_st = 0LL;
                if (need_vbits) { if (0LL < min_st) min_st = 0LL; if (0LL > max_st) max_st = 0LL; }
                const uint32_t dbw = tzdb_bits_required_u64(static_cast<uint64_t>(max_st) - static_cast<uint64_t>(min_st));
                if (dbw < s_bw) {
                    const uint32_t nd = n - 1u;
                    uint8_t *pay = alloc_f128(TZDB_F128_SUBMODE_DELTA_FOR_BP, dbw, 0u, 16u + tzdb_bitpack_bytes_u64(nd, dbw));
                    const uint64_t min_st_u = static_cast<uint64_t>(min_st);
                    std::memcpy(pay, &first_sd, 8u); std::memcpy(pay + 8u, &min_st_u, 8u);
                    if (dbw > 0u) {
                        std::vector<uint64_t> steps(nd, 0ULL);
                        uint64_t p = first_sd;
                        for (uint32_t r = 1u; r < n; ++r) {
                            if (!need_vbits || BitValid(in.valid_bits, r)) { steps[r - 1u] = (sdeltas[r] - p) - min_st_u; p = sdeltas[r]; }
                            else steps[r - 1u] = 0ULL - min_st_u;
                        }
                        PackForBitsU64(steps.data(), nd, dbw, pay + 16u);
                    }
                    cand_sub.assign(1u, static_cast<uint32_t>(cand_inner.size()));
                    ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_FIXED_128_DELTA, outer_codec_pref, false);
                }
            }
            // 3c. FIXED_128_DELTA BYTE_SPLIT
            if (outer_codec_pref != TENZZA_TZDB_OUTER_PREF_NONE) {
                uint8_t *planes = alloc_f128(TZDB_F128_SUBMODE_BYTE_SPLIT, s_ab, 0u, s_ab * n);
                for (uint32_t r = 0u; r < n; ++r) {
                    const uint64_t sd = sdeltas[r];
                    for (uint32_t b = 0u; b < s_ab; ++b) planes[static_cast<size_t>(b) * n + r] = static_cast<uint8_t>((sd >> (b * 8u)) & 0xFFu);
                }
                cand_sub.clear();
                for (uint32_t b = 0u; b < s_ab; ++b) cand_sub.push_back(static_cast<uint32_t>(sizeof(TzdbInnerFixed128DeltaHeader)) + (b + 1u) * n);
                if (need_vbits) cand_sub.push_back(static_cast<uint32_t>(cand_inner.size()));
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_FIXED_128_DELTA, outer_codec_pref, false);
            }
            // 3d. FIXED_128_DELTA DICT_BS
            if (s_ab >= 2u && sample_seen > 0u && sample_uniq * 10u < sample_seen * 9u) {
                const uint32_t max_nd = std::min<uint32_t>(65536u, std::max<uint32_t>(256u, n / 4u));
                uint32_t cap = 1024u; while (cap < max_nd * 2u && cap < 131072u) cap <<= 1u;
                const uint32_t mask = cap - 1u;
                std::vector<uint64_t> ht_k(cap, 0ULL), dvals;
                std::vector<uint32_t> ht_v(cap, 0xFFFFFFFFu);
                std::vector<uint16_t> codes(n, 0u);
                bool ok = true;
                for (uint32_t r = 0u; r < n; ++r) {
                    const uint64_t v = sdeltas[r];
                    uint32_t sl = static_cast<uint32_t>(tzdb_mix64(v)) & mask, found = 0xFFFFFFFFu;
                    for (uint32_t p = 0u; p < 512u; ++p) {
                        if (ht_v[sl] == 0xFFFFFFFFu) { if (dvals.size() >= max_nd) { ok = false; break; } found = static_cast<uint32_t>(dvals.size()); dvals.push_back(v); ht_k[sl] = v; ht_v[sl] = found; break; }
                        if (ht_k[sl] == v) { found = ht_v[sl]; break; }
                        sl = (sl + 1u) & mask;
                    }
                    if (!ok || found == 0xFFFFFFFFu) { ok = false; break; }
                    codes[r] = static_cast<uint16_t>(found);
                }
                if (ok && !dvals.empty()) {
                    const uint32_t nd = static_cast<uint32_t>(dvals.size()), cb = (nd <= 256u) ? 1u : 2u, dbytes = nd * 8u;
                    out_desc.zone_map.distinct_count = nd;
                    uint8_t *pay = alloc_f128(TZDB_F128_SUBMODE_DICT_BS, nd, cb, dbytes + cb * n);
                    std::memcpy(pay, dvals.data(), dbytes);
                    uint8_t *cp0 = pay + dbytes;
                    cand_sub.clear();
                    cand_sub.push_back(static_cast<uint32_t>(sizeof(TzdbInnerFixed128DeltaHeader)) + dbytes);
                    if (cb == 1u) {
                        for (uint32_t r = 0u; r < n; ++r) cp0[r] = static_cast<uint8_t>(codes[r]);
                        cand_sub.push_back(static_cast<uint32_t>(cand_inner.size()));
                    } else {
                        uint8_t *cp1 = cp0 + n;
                        for (uint32_t r = 0u; r < n; ++r) { cp0[r] = static_cast<uint8_t>(codes[r] & 0xFFu); cp1[r] = static_cast<uint8_t>((codes[r] >> 8u) & 0xFFu); }
                        cand_sub.push_back(static_cast<uint32_t>(sizeof(TzdbInnerFixed128DeltaHeader)) + dbytes + n);
                        cand_sub.push_back(static_cast<uint32_t>(cand_inner.size()));
                    }
                    ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_FIXED_128_DELTA, outer_codec_pref, false);
                }
            }
        } else if (sample_seen > 0u && sample_uniq * 10u < sample_seen * 9u) {
            const uint32_t max_nd = std::min<uint32_t>(65536u, std::max<uint32_t>(256u, n / 2u));
            uint32_t nd = 0u;
            if (TryBuildDictByteSplit16(data, in.valid_bits, need_vbits, n, first_val_bytes, max_nd, cand_inner, cand_sub, nd)) {
                out_desc.zone_map.distinct_count = nd;
                ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_DICT_BYTE_SPLIT, outer_codec_pref, keep_inner);
            }
        }
        if (static_cast<uint64_t>(num_valid_runs) * 100ULL <= static_cast<uint64_t>(n) * 65ULL) {
            BuildRleInner(data, in.valid_bits, need_vbits, n, eb, num_valid_runs, first_val_bytes, cand_inner, cand_sub);
            ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_RLE, outer_codec_pref, false);
        }
        BuildRawByteSplitInner(data, in.valid_bits, need_vbits, n, eb, cand_inner, cand_sub);
        ConsiderFixedCandidate(best, cand_inner, cand_sub, TZDB_INNER_BYTE_SPLIT, outer_codec_pref, keep_inner);
        FinalizeFixedBest(best, n, outer_codec_pref, emit_subpage_index, out_bytes, out_desc, out_subpage);
        return;
    }

    EncodeFixedRgCpuFallback(in, out_bytes, out_desc, out_agg, out_subpage, emit_subpage_index);
}

} // namespace tzdb_detail
} // namespace tenzza
} // namespace duckdb
