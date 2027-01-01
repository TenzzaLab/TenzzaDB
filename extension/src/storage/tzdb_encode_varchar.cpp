// SPDX-License-Identifier: Apache-2.0
// CPU fallback/fast VARCHAR RG encoders and cross-column ref-delta/ref-mask encoders for `.tzdb`.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {
namespace tzdb_detail {

namespace {

inline int CompareStrBytesLex(const uint8_t *a, uint32_t alen, const uint8_t *b, uint32_t blen) {
    const uint32_t m = (alen < blen) ? alen : blen;
    if (m > 0u) {
        const int c = std::memcmp(a, b, m);
        if (c != 0) return c;
    }
    if (alen < blen) return -1;
    if (alen > blen) return 1;
    return 0;
}

inline uint64_t FastGcdRefU64(uint64_t a, uint64_t b) {
    if (a == 0ULL) return b;
    if (b == 0ULL) return a;
    const uint32_t shift = TzdbCtz64(a | b);
    a >>= TzdbCtz64(a);
    do {
        b >>= TzdbCtz64(b);
        if (a > b) { const uint64_t t = a; a = b; b = t; }
        b -= a;
    } while (b != 0ULL);
    return a << shift;
}

inline void PackCodesU32(const uint32_t *codes, uint32_t n, uint32_t bw, uint8_t *dst) {
    if (bw == 0u || n == 0u) return;
    const size_t words =
        static_cast<size_t>((static_cast<uint64_t>(n) * static_cast<uint64_t>(bw) + 31ULL) / 32ULL);
    uint32_t *w = reinterpret_cast<uint32_t *>(dst);
    std::memset(w, 0, words * 4u);
    for (uint32_t r = 0u; r < n; ++r) {
        const uint64_t bit_pos = static_cast<uint64_t>(r) * bw;
        const size_t wi = static_cast<size_t>(bit_pos >> 5u);
        const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
        const uint32_t v = codes[r];
        w[wi] |= (v << sh);
        if (sh + bw > 32u) w[wi + 1u] |= (v >> (32u - sh));
    }
}

void BuildFrontCodedDict(const std::vector<UniqueStrRef> &uniques, const uint8_t *bytes,
                         uint32_t dict_entries, std::vector<uint8_t> &fc_buf,
                         std::vector<uint32_t> &fc_ro, std::vector<uint32_t> &fc_roo) {
    const uint32_t ng =
        (dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
    fc_ro.resize(ng);
    fc_roo.resize(ng);
    fc_buf.clear();
    uint32_t out_cursor = 0u;
    const uint8_t *prev_ptr = nullptr;
    uint32_t prev_len = 0u;
    for (uint32_t e = 0u; e < dict_entries; ++e) {
        if ((e % TZDB_FC_RESTART_INTERVAL) == 0u) {
            const uint32_t g = e / TZDB_FC_RESTART_INTERVAL;
            fc_ro[g] = static_cast<uint32_t>(fc_buf.size());
            fc_roo[g] = out_cursor;
            prev_ptr = nullptr;
            prev_len = 0u;
        }
        const uint8_t *cur_ptr = nullptr;
        uint32_t cur_len = 0u;
        if (e > 0u) {
            const UniqueStrRef &u = uniques[e - 1u];
            cur_ptr = (u.len > 0u) ? (bytes + u.off) : nullptr;
            cur_len = u.len;
        }
        uint32_t lcp = 0u;
        if (prev_ptr != nullptr && cur_ptr != nullptr) {
            const uint32_t max_lcp = std::min<uint32_t>(255u, std::min<uint32_t>(prev_len, cur_len));
            while (lcp < max_lcp && prev_ptr[lcp] == cur_ptr[lcp]) ++lcp;
        }
        const uint32_t slen = cur_len - lcp;
        fc_buf.push_back(static_cast<uint8_t>(lcp));
        if (slen < 255u) {
            fc_buf.push_back(static_cast<uint8_t>(slen));
        } else {
            fc_buf.push_back(255u);
            fc_buf.push_back(static_cast<uint8_t>(slen & 0xFFu));
            fc_buf.push_back(static_cast<uint8_t>((slen >> 8u) & 0xFFu));
            fc_buf.push_back(static_cast<uint8_t>((slen >> 16u) & 0xFFu));
            fc_buf.push_back(static_cast<uint8_t>((slen >> 24u) & 0xFFu));
        }
        if (slen > 0u) {
            fc_buf.insert(fc_buf.end(), cur_ptr + lcp, cur_ptr + cur_len);
        }
        prev_ptr = cur_ptr;
        prev_len = cur_len;
        out_cursor += cur_len;
    }
}

// GPU-friendly 255-symbol FSST symbol table + common-prefix stripping for high-card VARCHAR.
struct FsstTable {
    uint8_t sym_lens[256];
    uint8_t sym_bytes[2048];
    uint16_t num_symbols;
    uint16_t fb_off[257];
    uint8_t fb_codes[256];

    FsstTable() : num_symbols(0u) {
        std::memset(sym_lens, 0, sizeof(sym_lens));
        std::memset(sym_bytes, 0, sizeof(sym_bytes));
        std::memset(fb_off, 0, sizeof(fb_off));
        std::memset(fb_codes, 0, sizeof(fb_codes));
    }

    void BuildIndex() {
        uint16_t cnt[256];
        std::memset(cnt, 0, sizeof(cnt));
        for (uint16_t c = 0u; c < num_symbols; ++c) {
            if (sym_lens[c] > 0u) ++cnt[sym_bytes[c * 8u]];
        }
        fb_off[0] = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) fb_off[b + 1u] = fb_off[b] + cnt[b];
        uint16_t cur[256];
        std::memcpy(cur, fb_off, sizeof(cur));
        // Insert longest symbols first so first match is always longest prefix match!
        for (uint32_t len = 8u; len >= 1u; --len) {
            for (uint16_t c = 0u; c < num_symbols; ++c) {
                if (sym_lens[c] == len) {
                    const uint8_t b0 = sym_bytes[c * 8u];
                    fb_codes[cur[b0]++] = static_cast<uint8_t>(c);
                }
            }
        }
    }

    inline uint16_t FindLongest(const uint8_t *p, uint32_t rem, uint32_t &out_len) const {
        const uint8_t b0 = p[0];
        const uint16_t i0 = fb_off[b0];
        const uint16_t i1 = fb_off[b0 + 1u];
        for (uint16_t i = i0; i < i1; ++i) {
            const uint8_t c = fb_codes[i];
            const uint32_t sl = sym_lens[c];
            if (sl <= rem) {
                const uint8_t *sb = sym_bytes + static_cast<size_t>(c) * 8u;
                bool eq = true;
                for (uint32_t k = 1u; k < sl; ++k) {
                    if (p[k] != sb[k]) { eq = false; break; }
                }
                if (eq) {
                    out_len = sl;
                    return c;
                }
            }
        }
        out_len = 1u;
        return 255u;
    }
};

struct FsstCand {
    uint64_t val;
    uint64_t gain;
    uint8_t len;
};

void TrainFsstTable(const std::vector<uint32_t> &samp_offs, const std::vector<uint8_t> &samp_bytes,
                    FsstTable &tbl) {
    tbl = FsstTable();
    const uint32_t ns = static_cast<uint32_t>(samp_offs.size()) > 0u
                            ? (static_cast<uint32_t>(samp_offs.size()) - 1u)
                            : 0u;
    if (ns == 0u || samp_bytes.size() < 64u) return;

    // Seed round 0: top 1-byte and 2-byte symbols by gain.
    uint32_t c1[256];
    std::memset(c1, 0, sizeof(c1));
    std::vector<uint32_t> c2(65536u, 0u);
    for (uint32_t s = 0u; s < ns; ++s) {
        const uint32_t b0 = samp_offs[s], b1 = samp_offs[s + 1u];
        for (uint32_t p = b0; p < b1; ++p) {
            ++c1[samp_bytes[p]];
            if (p + 1u < b1) {
                ++c2[(static_cast<uint32_t>(samp_bytes[p]) << 8u) | samp_bytes[p + 1u]];
            }
        }
    }
    std::vector<FsstCand> cands;
    cands.reserve(1024u);
    for (uint32_t b = 0u; b < 256u; ++b) {
        if (c1[b] >= 2u) cands.push_back(FsstCand{static_cast<uint64_t>(b), c1[b], 1u});
    }
    for (uint32_t k = 0u; k < 65536u; ++k) {
        if (c2[k] >= 4u) {
            const uint64_t v = ((k >> 8u) & 0xFFULL) | ((k & 0xFFULL) << 8u);
            cands.push_back(FsstCand{v, static_cast<uint64_t>(c2[k]) * 2ULL, 2u});
        }
    }
    auto install_cands = [&](std::vector<FsstCand> &vec) {
        std::sort(vec.begin(), vec.end(), [](const FsstCand &a, const FsstCand &b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            if (a.len != b.len) return a.len > b.len;
            return a.val < b.val;
        });
        tbl = FsstTable();
        uint64_t seen_k[512];
        uint8_t seen_l[512];
        uint8_t seen_u[512];
        std::memset(seen_u, 0, sizeof(seen_u));
        for (size_t i = 0u; i < vec.size() && tbl.num_symbols < 255u; ++i) {
            const FsstCand &cand = vec[i];
            if (cand.len == 0u || cand.len > 8u) continue;
            uint32_t sl = static_cast<uint32_t>(tzdb_mix64(cand.val ^ (static_cast<uint64_t>(cand.len) << 56u))) & 511u;
            bool dup = false;
            while (seen_u[sl]) {
                if (seen_k[sl] == cand.val && seen_l[sl] == cand.len) { dup = true; break; }
                sl = (sl + 1u) & 511u;
            }
            if (dup) continue;
            seen_u[sl] = 1u; seen_k[sl] = cand.val; seen_l[sl] = cand.len;
            const uint16_t id = tbl.num_symbols++;
            tbl.sym_lens[id] = cand.len;
            std::memcpy(tbl.sym_bytes + static_cast<size_t>(id) * 8u, &cand.val, cand.len);
        }
        tbl.BuildIndex();
    };
    install_cands(cands);
    if (tbl.num_symbols == 0u) return;

    // 3 refinement rounds merging frequent adjacent symbols up to length 8.
    uint32_t pair_k[8192];
    uint32_t pair_c[8192];
    uint16_t pair_g[8192];
    uint16_t gen = 0u;
    std::memset(pair_g, 0, sizeof(pair_g));
    uint32_t cnt1[512];

    for (uint32_t round = 0u; round < 3u; ++round) {
        std::memset(cnt1, 0, sizeof(cnt1));
        ++gen;
        if (gen == 0u) { std::memset(pair_g, 0, sizeof(pair_g)); gen = 1u; }
        std::vector<uint32_t> active_slots;
        active_slots.reserve(2048u);

        for (uint32_t s = 0u; s < ns; ++s) {
            const uint32_t b0 = samp_offs[s], b1 = samp_offs[s + 1u];
            uint32_t p = b0;
            uint32_t prev_tok = 0xFFFFFFFFu;
            while (p < b1) {
                uint32_t mlen = 1u;
                const uint16_t code = tbl.FindLongest(samp_bytes.data() + p, b1 - p, mlen);
                const uint32_t tok = (code == 255u) ? (256u + samp_bytes[p]) : static_cast<uint32_t>(code);
                ++cnt1[tok];
                if (prev_tok != 0xFFFFFFFFu) {
                    const uint32_t pk = (prev_tok << 10u) | tok;
                    uint32_t sl = static_cast<uint32_t>(tzdb_mix64(pk)) & 8191u;
                    for (uint32_t pr = 0u; pr < 32u; ++pr) {
                        if (pair_g[sl] != gen) {
                            pair_g[sl] = gen; pair_k[sl] = pk; pair_c[sl] = 1u;
                            active_slots.push_back(sl);
                            break;
                        }
                        if (pair_k[sl] == pk) { ++pair_c[sl]; break; }
                        sl = (sl + 1u) & 8191u;
                    }
                }
                prev_tok = tok;
                p += mlen;
            }
        }
        auto tok_len = [&](uint32_t t) -> uint8_t {
            return (t >= 256u) ? 1u : tbl.sym_lens[t];
        };
        auto tok_val = [&](uint32_t t) -> uint64_t {
            if (t >= 256u) return static_cast<uint64_t>(t - 256u);
            uint64_t v = 0ULL;
            std::memcpy(&v, tbl.sym_bytes + static_cast<size_t>(t) * 8u, tbl.sym_lens[t]);
            return v;
        };
        cands.clear();
        for (uint32_t t = 0u; t < 512u; ++t) {
            if (cnt1[t] > 0u) {
                const uint8_t tl_len = tok_len(t);
                if (tl_len > 0u) {
                    cands.push_back(FsstCand{tok_val(t), static_cast<uint64_t>(cnt1[t]) * tl_len, tl_len});
                }
            }
        }
        for (size_t i = 0u; i < active_slots.size(); ++i) {
            const uint32_t sl = active_slots[i];
            if (pair_c[sl] < 3u) continue;
            const uint32_t ta = pair_k[sl] >> 10u;
            const uint32_t tb = pair_k[sl] & 1023u;
            const uint8_t la = tok_len(ta), lb = tok_len(tb);
            if (la == 0u || lb == 0u || static_cast<uint32_t>(la) + lb > 8u) continue;
            const uint64_t va = tok_val(ta), vb = tok_val(tb);
            const uint64_t merged = va | (vb << (la * 8u));
            const uint8_t mlen = static_cast<uint8_t>(la + lb);
            cands.push_back(FsstCand{merged, static_cast<uint64_t>(pair_c[sl]) * mlen, mlen});
        }
        install_cands(cands);
    }
}

void WriteCompactLens(const std::vector<uint32_t> &lens, uint8_t w, uint8_t *dst) {
    const uint32_t n = static_cast<uint32_t>(lens.size());
    if (w == 1u) {
        for (uint32_t i = 0u; i < n; ++i) dst[i] = static_cast<uint8_t>(lens[i]);
    } else if (w == 2u) {
        for (uint32_t i = 0u; i < n; ++i) {
            const uint16_t v = static_cast<uint16_t>(lens[i]);
            std::memcpy(dst + static_cast<size_t>(i) * 2u, &v, 2u);
        }
    } else {
        std::memcpy(dst, lens.data(), static_cast<size_t>(n) * 4u);
    }
}

bool TryBuildVarcharFsst(const TzdbVarcharEncodeInput &in, uint64_t null_count,
                         uint32_t outer_codec_pref, std::vector<uint8_t> &out_comp,
                         uint8_t &out_outer_codec, uint32_t &out_uncomp_bytes) {
    const uint32_t n = in.row_count;
    const uint64_t valid_cnt = static_cast<uint64_t>(n) - null_count;
    // Preserve VARCHAR_RAW_SPLIT 16-subpage pruning for short high-cardinality IDs (<48B avg).
    if (n < 16u || valid_cnt == 0ULL ||
        static_cast<uint64_t>(in.bytes_len) < valid_cnt * 48ULL) {
        return false;
    }
    const bool need_vbits = (null_count > 0ULL);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;

    // 1. Common prefix discovery + max_raw_len across all valid rows.
    const uint8_t *prefix_ptr = nullptr;
    uint32_t prefix_len = 0u;
    bool got_prefix = false;
    uint32_t max_raw_len = 0u;
    uint32_t total_raw_bytes = 0u;
    std::vector<uint32_t> raw_lens(n, 0u);
    for (uint32_t r = 0u; r < n; ++r) {
        if (need_vbits && !BitValid(in.valid_bits, r)) {
            raw_lens[r] = 0u;
            continue;
        }
        const uint32_t b0 = in.offsets[r];
        const uint32_t blen = in.offsets[r + 1u] - b0;
        raw_lens[r] = blen;
        total_raw_bytes += blen;
        if (blen > max_raw_len) max_raw_len = blen;
        if (!got_prefix) {
            prefix_ptr = (blen > 0u) ? (in.bytes + b0) : nullptr;
            prefix_len = std::min<uint32_t>(blen, 256u);
            got_prefix = true;
        } else if (prefix_len > 0u) {
            if (blen < prefix_len) prefix_len = blen;
            const uint8_t *sp = in.bytes + b0;
            uint32_t k = 0u;
            while (k < prefix_len && prefix_ptr[k] == sp[k]) ++k;
            prefix_len = k;
        }
    }
    if (!got_prefix) return false;
    const uint8_t rlen_w = (max_raw_len <= 255u) ? 1u : ((max_raw_len <= 65535u) ? 2u : 4u);

    auto pack_and_compress = [&](bool use_syms, const FsstTable &tbl,
                                 const std::vector<uint32_t> &comp_lens, uint8_t clen_w,
                                 const std::vector<uint8_t> &pay, std::vector<uint8_t> &c_out,
                                 uint8_t &oc_out, uint32_t &uncomp_out) {
        const uint32_t off_prefix = static_cast<uint32_t>(sizeof(TzdbInnerVarcharFsstHeader));
        const uint32_t off_sym = off_prefix + tzdb_align_up_u32(prefix_len, 8u);
        const uint32_t off_rlens = off_sym + (use_syms ? TZDB_FSST_TABLE_BYTES : 0u);
        const uint32_t off_clens = off_rlens + tzdb_align_up_u32(n * rlen_w, 8u);
        const uint32_t off_pay = off_clens + (use_syms ? tzdb_align_up_u32(n * clen_w, 8u) : 0u);
        const uint32_t data_end = off_pay + static_cast<uint32_t>(pay.size());
        const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_end, 8u) + vbytes) : data_end;

        TzdbInnerVarcharFsstHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = n;
        hdr.total_raw_bytes = total_raw_bytes;
        hdr.total_comp_bytes = static_cast<uint32_t>(pay.size());
        hdr.prefix_len = prefix_len;
        hdr.num_symbols = use_syms ? tbl.num_symbols : 0u;
        hdr.raw_len_bytes = rlen_w;
        hdr.comp_len_bytes = use_syms ? clen_w : 0u;

        std::vector<uint8_t> inner(total, 0u);
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        if (prefix_len > 0u) std::memcpy(inner.data() + off_prefix, prefix_ptr, prefix_len);
        if (use_syms) {
            std::memcpy(inner.data() + off_sym, tbl.sym_lens, 256u);
            std::memcpy(inner.data() + off_sym + 256u, tbl.sym_bytes, 2048u);
        }
        WriteCompactLens(raw_lens, rlen_w, inner.data() + off_rlens);
        if (use_syms) WriteCompactLens(comp_lens, clen_w, inner.data() + off_clens);
        if (!pay.empty()) std::memcpy(inner.data() + off_pay, pay.data(), pay.size());
        if (need_vbits) std::memcpy(inner.data() + tzdb_align_up_u32(data_end, 8u), in.valid_bits, vbytes);

        std::vector<uint32_t> sub_ends;
        sub_ends.push_back(off_rlens);
        sub_ends.push_back(off_clens);
        if (use_syms) sub_ends.push_back(off_pay);
        sub_ends.push_back(need_vbits ? tzdb_align_up_u32(data_end, 8u) : data_end);
        if (need_vbits) sub_ends.push_back(total);
        uncomp_out = total;
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, c_out, oc_out);
    };

    bool have_best = false;
    FsstTable empty_tbl;
    std::vector<uint32_t> empty_clens;

    // 2. Prefix-only + compact raw_lens candidate (beats VARCHAR_RAW offsets even on short strings).
    {
        std::vector<uint8_t> suf_pay;
        suf_pay.reserve(total_raw_bytes);
        for (uint32_t r = 0u; r < n; ++r) {
            if (need_vbits && !BitValid(in.valid_bits, r)) continue;
            const uint32_t blen = raw_lens[r];
            if (blen > prefix_len) {
                const uint8_t *sp = in.bytes + in.offsets[r] + prefix_len;
                suf_pay.insert(suf_pay.end(), sp, sp + (blen - prefix_len));
            }
        }
        pack_and_compress(false, empty_tbl, empty_clens, 0u, suf_pay, out_comp, out_outer_codec,
                          out_uncomp_bytes);
        have_best = true;
    }

    // 3. Train & encode 255-symbol FSST when total suffix bytes >= 4096.
    const uint64_t total_suf_bytes =
        (total_raw_bytes > prefix_len * (n - null_count))
            ? (static_cast<uint64_t>(total_raw_bytes) - static_cast<uint64_t>(prefix_len) * (n - null_count))
            : 0ULL;
    if (total_suf_bytes >= 4096ULL) {
        std::vector<uint32_t> samp_offs;
        std::vector<uint8_t> samp_bytes;
        samp_offs.push_back(0u);
        samp_bytes.reserve(16384u);
        const uint32_t stride = std::max<uint32_t>(1u, n / 1024u);
        for (uint32_t r = 0u; r < n && samp_bytes.size() < 16384u; r += stride) {
            if (need_vbits && !BitValid(in.valid_bits, r)) continue;
            const uint32_t slen = raw_lens[r] - prefix_len;
            if (slen == 0u) continue;
            const uint32_t take = std::min<uint32_t>(slen, 16384u - static_cast<uint32_t>(samp_bytes.size()));
            const uint8_t *sp = in.bytes + in.offsets[r] + prefix_len;
            samp_bytes.insert(samp_bytes.end(), sp, sp + take);
            samp_offs.push_back(static_cast<uint32_t>(samp_bytes.size()));
        }
        FsstTable tbl;
        TrainFsstTable(samp_offs, samp_bytes, tbl);
        if (tbl.num_symbols > 0u) {
            std::vector<uint32_t> comp_lens(n, 0u);
            std::vector<uint8_t> comp_pay;
            comp_pay.reserve(static_cast<size_t>(total_suf_bytes));
            uint32_t max_clen = 0u;
            for (uint32_t r = 0u; r < n; ++r) {
                if (need_vbits && !BitValid(in.valid_bits, r)) {
                    comp_lens[r] = 0u;
                    continue;
                }
                const uint32_t slen = raw_lens[r] - prefix_len;
                const uint8_t *sp = in.bytes + in.offsets[r] + prefix_len;
                const size_t c0 = comp_pay.size();
                uint32_t p = 0u;
                while (p < slen) {
                    uint32_t mlen = 1u;
                    const uint16_t code = tbl.FindLongest(sp + p, slen - p, mlen);
                    if (code == 255u) {
                        comp_pay.push_back(static_cast<uint8_t>(TZDB_FSST_ESCAPE_CODE));
                        comp_pay.push_back(sp[p]);
                    } else {
                        comp_pay.push_back(static_cast<uint8_t>(code));
                    }
                    p += mlen;
                }
                const uint32_t cl = static_cast<uint32_t>(comp_pay.size() - c0);
                comp_lens[r] = cl;
                if (cl > max_clen) max_clen = cl;
            }
            if (comp_pay.size() < total_suf_bytes) {
                const uint8_t clen_w = (max_clen <= 255u) ? 1u : ((max_clen <= 65535u) ? 2u : 4u);
                std::vector<uint8_t> fsst_comp;
                uint8_t fsst_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                uint32_t fsst_uncomp = 0u;
                pack_and_compress(true, tbl, comp_lens, clen_w, comp_pay, fsst_comp, fsst_oc,
                                  fsst_uncomp);
                if (!have_best || fsst_comp.size() < out_comp.size()) {
                    out_comp.swap(fsst_comp);
                    out_outer_codec = fsst_oc;
                    out_uncomp_bytes = fsst_uncomp;
                    have_best = true;
                }
            }
        }
    }
    return have_best;
}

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
    uint64_t bmin = std::numeric_limits<uint64_t>::max(), bmax = 0ULL;
    uint32_t min_len = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = s0; i < s1; ++i) {
        UniqueStrRef &u = uniques[i];
        if (need_reload) u.prefix8 = TzdbStrPrefix8At(bytes + u.off, u.len, base_off);
        if (u.prefix8 < bmin) bmin = u.prefix8;
        if (u.prefix8 > bmax) bmax = u.prefix8;
        if (u.len < min_len) min_len = u.len;
    }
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
    while (shift > 0u && ((diff >> shift) & 0xFFu) == 0u) shift -= 8u;
    const uint32_t byte_in_word = (56u - shift) / 8u;
    uint32_t curs[256];
    std::memset(curs, 0, sizeof(curs));
    for (uint32_t i = s0; i < s1; ++i) ++curs[(uniques[i].prefix8 >> shift) & 0xFFu];
    uint32_t offsets[257];
    offsets[0] = s0;
    for (uint32_t b = 0u; b < 256u; ++b) { offsets[b + 1u] = offsets[b] + curs[b]; curs[b] = offsets[b]; }
    for (uint32_t i = s0; i < s1; ++i) {
        const uint32_t b = static_cast<uint32_t>((uniques[i].prefix8 >> shift) & 0xFFu);
        dst_u[curs[b]++] = uniques[i];
    }
    std::memcpy(uniques + s0, dst_u + s0, static_cast<size_t>(cnt) * sizeof(UniqueStrRef));
    const uint32_t next_base = base_off + byte_in_word + 1u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t b0 = offsets[b], b1 = offsets[b + 1u], bcnt = b1 - b0;
        if (bcnt <= 1u) continue;
        if (b > 0u) {
            if (bcnt > 64u && depth + 1u < 6u) {
                RadixSortUniqueStrRefsRange(uniques, dst_u, bytes, b0, b1, next_base, depth + 1u, true);
            } else if (bcnt > 16u) {
                for (uint32_t i = b0; i < b1; ++i) {
                    uniques[i].prefix8 = TzdbStrPrefix8At(bytes + uniques[i].off, uniques[i].len, next_base);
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

void SortUniqueStrRefsRadix(std::vector<UniqueStrRef> &uniques,
                            std::vector<UniqueStrRef> &tmp, const uint8_t *bytes,
                            bool has_non_empty) {
    const uint32_t num_u = static_cast<uint32_t>(uniques.size());
    if (num_u <= 1u) return;
    if (num_u < 256u || !has_non_empty) {
        SortUniqueStrRangeAt(uniques.data(), 0u, num_u, bytes, 0u);
        return;
    }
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

bool CheckExactUniqueVarchar(const TzdbVarcharEncodeInput &in, uint64_t valid_count) {
    if (valid_count <= 1ULL) return true;
    uint32_t cap = 64u;
    while (static_cast<uint64_t>(cap) < valid_count * 2ULL) cap <<= 1u;
    const uint32_t mask = cap - 1u;
    std::vector<uint32_t> ht(cap, 0xFFFFFFFFu);
    for (uint32_t r = 0u; r < in.row_count; ++r) {
        if (in.has_null != 0u && !BitValid(in.valid_bits, r)) continue;
        const uint32_t b0 = in.offsets[r], blen = in.offsets[r + 1u] - b0;
        const uint8_t *sp = (blen > 0u) ? (in.bytes + b0) : nullptr;
        const uint64_t h = (blen > 0u) ? FastDedupHashBytes64(sp, blen) : 0x517CC1B727220A95ULL;
        uint32_t sl = static_cast<uint32_t>(h) & mask;
        for (;;) {
            const uint32_t prev = ht[sl];
            if (prev == 0xFFFFFFFFu) { ht[sl] = r; break; }
            const uint32_t p0 = in.offsets[prev], plen = in.offsets[prev + 1u] - p0;
            if (plen == blen && (blen == 0u || std::memcmp(in.bytes + p0, sp, blen) == 0)) {
                return false;
            }
            sl = (sl + 1u) & mask;
        }
    }
    return true;
}

} // namespace

void EncodeVarcharRgCpuFallback(const TzdbVarcharEncodeInput &in, std::vector<uint8_t> &out_bytes,
                                TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg,
                                TzdbRgSubPageEntry *out_subpage, bool emit_subpage_index) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    if (out_subpage) std::memset(out_subpage, 0, sizeof(*out_subpage));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);

    uint64_t null_count = 0ULL, bloom = 0ULL, ascii_or = 0ULL;
    bool has_valid = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max(), max_p8 = 0ULL;
    uint32_t empty_cnt = 0u, num_valid_runs = 0u, prev_off = 0u, prev_len = 0u;
    bool is_sorted_asc = true, is_sorted_desc = true, is_strict_asc = true, is_strict_desc = true;

    for (uint32_t r = 0u; r < in.row_count; ++r) {
        if (in.has_null != 0u && !BitValid(in.valid_bits, r)) { ++null_count; continue; }
        const uint32_t b0 = in.offsets[r], blen = in.offsets[r + 1u] - b0;
        if (blen == 0u) ++empty_cnt;
        const uint8_t *sp = (blen > 0u) ? (in.bytes + b0) : nullptr;
        if (blen > 0u && (ascii_or & 0x8080808080808080ULL) == 0ULL) ascii_or |= AccumAsciiMaskBytes(sp, blen);
        bloom = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(sp, blen));
        const uint64_t p8 = tzdb_str_prefix8_be(sp, blen);
        if (!has_valid) {
            min_p8 = max_p8 = p8;
            has_valid = true;
            num_valid_runs = 1u;
        } else {
            if (p8 < min_p8) min_p8 = p8;
            if (p8 > max_p8) max_p8 = p8;
            const uint8_t *pp = (prev_len > 0u) ? (in.bytes + prev_off) : nullptr;
            const int cmp = CompareStrBytesLex(sp, blen, pp, prev_len);
            if (cmp != 0) {
                ++num_valid_runs;
                if (cmp < 0) { is_sorted_asc = is_strict_asc = false; }
                else { is_sorted_desc = is_strict_desc = false; }
            } else {
                is_strict_asc = is_strict_desc = false;
            }
        }
        prev_off = b0;
        prev_len = blen;
    }
    if (out_agg) { out_agg->empty_str_count = empty_cnt; out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT; }
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if ((ascii_or & 0x8080808080808080ULL) == 0ULL) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    if (has_valid) {
        const uint64_t valid_count = static_cast<uint64_t>(in.row_count) - null_count;
        out_desc.zone_map.has_min_max = 1u;
        out_desc.zone_map.min_str8 = min_p8;
        out_desc.zone_map.max_str8 = max_p8;
        if (is_sorted_asc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_ASC;
        if (is_sorted_desc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_DESC;
        if (valid_count == 1ULL || is_strict_asc || is_strict_desc) {
            out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE;
            out_desc.zone_map.distinct_count = valid_count;
        } else {
            out_desc.zone_map.distinct_count = std::min<uint64_t>(valid_count, num_valid_runs);
        }
    }
    if (!has_valid && in.row_count > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_bytes.clear();
        if (out_subpage) InitWholeRgSubPageEntry(in.row_count, 0u, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        return;
    }

    const bool need_vbits = (null_count > 0ULL);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;
    TzdbInnerVarcharRawHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = in.row_count;
    hdr.total_bytes = in.bytes_len;
    const size_t off_bytes = (static_cast<size_t>(in.row_count) + 1u) * sizeof(uint32_t);
    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr) + off_bytes + in.bytes_len);
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    out_bytes.assign(total, 0u);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    std::memcpy(out_bytes.data() + sizeof(hdr), in.offsets, off_bytes);
    if (in.bytes_len > 0u) std::memcpy(out_bytes.data() + sizeof(hdr) + off_bytes, in.bytes, in.bytes_len);
    if (need_vbits) std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
    out_desc.inner_codec = TZDB_INNER_VARCHAR_RAW;
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = in.row_count + 1u;
    out_desc.extra_u32_1 = in.bytes_len;
    out_desc.uncompressed_bytes = total;
    out_desc.compressed_bytes = total;
    if (out_subpage) {
        if (emit_subpage_index) BuildTzdbSubPageEntryForUncompressedInner(out_desc, out_bytes.empty() ? nullptr : out_bytes.data(), total, *out_subpage);
        else InitWholeRgSubPageEntry(in.row_count, total, TZDB_INNER_VARCHAR_RAW, *out_subpage);
    }
}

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
        if (out_subpage) InitWholeRgSubPageEntry(0u, 0u, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        return;
    }

    uint32_t max_ht_cap = 256u;
    while (max_ht_cap < n * 2u) max_ht_cap <<= 1u;
    uint32_t ht_cap = std::min<uint32_t>(max_ht_cap, 4096u);
    if (n >= 2048u && in.bytes_len >= 65536u) {
        uint64_t samp_ht[512];
        uint8_t samp_used[512];
        std::memset(samp_used, 0, sizeof(samp_used));
        const uint32_t stride = n / 256u;
        uint32_t s_seen = 0u, s_uniq = 0u;
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint32_t r = k * stride;
            if (in.has_null != 0u && !BitValid(in.valid_bits, r)) continue;
            const uint32_t b0 = in.offsets[r], blen = in.offsets[r + 1u] - b0;
            const uint64_t sh = (blen > 0u) ? FastDedupHashBytes64(in.bytes + b0, blen) : 0x517CC1B727220A95ULL;
            ++s_seen;
            uint32_t sl = static_cast<uint32_t>(sh) & 511u;
            for (uint32_t p = 0u; p < 32u; ++p) {
                if (!samp_used[sl]) { samp_used[sl] = 1u; samp_ht[sl] = sh; ++s_uniq; break; }
                if (samp_ht[sl] == sh) break;
                sl = (sl + 1u) & 511u;
            }
        }
        if (s_seen > 0u && s_uniq > 8u) {
            const uint64_t est_u = (s_uniq * 2u >= s_seen) ? static_cast<uint64_t>(n)
                                                           : (static_cast<uint64_t>(s_uniq) * n) / s_seen;
            uint32_t want = 4096u;
            while (want < max_ht_cap && static_cast<uint64_t>(want) * 2ULL < est_u * 3ULL) want <<= 1u;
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

    uint64_t null_count = 0ULL, bloom = 0ULL, ascii_or = 0ULL, total_dict_bytes = 0ULL;
    bool bloom_sat = false, has_valid = false, has_non_empty = false, dict_aborted = false, saw_dup = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max(), max_p8 = 0ULL;
    uint32_t max_str_len = 0u, empty_cnt = 0u, empty_uid = 0xFFFFFFFFu;
    uint32_t prev_v_off = 0u, prev_v_len = 0u, num_valid_runs = 0u;
    bool is_sorted_asc = true, is_sorted_desc = true, is_strict_asc = true, is_strict_desc = true;
    const uint32_t abort_limit =
        (n >= 1024u) ? static_cast<uint32_t>((static_cast<uint64_t>(n) * 85ULL) / 100ULL) : n;

    auto add_bloom_str = [&](const uint8_t *sp, uint32_t slen) {
        if (bloom_sat) return;
        const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(sp, slen));
        if (nb != bloom) {
            bloom = nb;
            if (TzdbPopcount64(bloom) >= 60u) { bloom = ~0ULL; bloom_sat = true; }
        }
    };
    auto update_order = [&](uint32_t b0, uint32_t blen) {
        if (!has_valid) {
            num_valid_runs = 1u;
        } else {
            const uint8_t *sp = (blen > 0u) ? (in.bytes + b0) : nullptr;
            const uint8_t *pp = (prev_v_len > 0u) ? (in.bytes + prev_v_off) : nullptr;
            if (is_sorted_asc || is_sorted_desc) {
                const int cmp = CompareStrBytesLex(sp, blen, pp, prev_v_len);
                if (cmp != 0) {
                    ++num_valid_runs;
                    if (cmp < 0) { is_sorted_asc = is_strict_asc = false; }
                    else { is_sorted_desc = is_strict_desc = false; }
                } else {
                    is_strict_asc = is_strict_desc = false;
                }
            } else if (blen != prev_v_len || (blen > 0u && std::memcmp(sp, pp, blen) != 0)) {
                ++num_valid_runs;
            }
        }
        prev_v_off = b0;
        prev_v_len = blen;
    };
    auto grow_ht_if_needed = [&](uint32_t cur_r) {
        if (ht_cap < max_ht_cap && uniques.size() * 3u >= ht_cap * 2u) {
            ht_cap <<= ((cur_r < (n >> 2u)) ? 2u : 1u);
            if (ht_cap > max_ht_cap) ht_cap = max_ht_cap;
            gen_hi = bump_gen();
            const uint32_t mask = ht_cap - 1u;
            for (uint32_t uid = 0u; uid < static_cast<uint32_t>(uniques.size()); ++uid) {
                if (uniques[uid].len == 0u) continue;
                const uint64_t uh = uniq_hashes[uid];
                const uint64_t gen_tag = gen_hi | (((uh >> 32u) & 0xFFFFULL) << 32u);
                uint32_t slot = static_cast<uint32_t>(uh) & mask;
                while ((ht_packed[slot] & 0xFFFF000000000000ULL) == gen_hi) slot = (slot + 1u) & mask;
                ht_packed[slot] = gen_tag | static_cast<uint64_t>(uid);
            }
        }
    };

    uint32_t prev_uid = 0xFFFFFFFFu, prev_off = 0u, prev_len = 0u;
    for (uint32_t r = 0u; r < n; ++r) {
        if (in.has_null != 0u && !BitValid(in.valid_bits, r)) {
            ++null_count;
            row_rep[r] = 0xFFFFFFFFu;
            continue;
        }
        const uint32_t b0 = in.offsets[r], blen = in.offsets[r + 1u] - b0;
        update_order(b0, blen);
        if (blen == 0u) {
            if (out_agg) ++empty_cnt;
            if (!has_valid) { min_p8 = max_p8 = 0ULL; has_valid = true; }
            else min_p8 = 0ULL;
            if (!dict_aborted) {
                if (empty_uid == 0xFFFFFFFFu) {
                    const uint32_t new_id = static_cast<uint32_t>(uniques.size());
                    if (new_id >= abort_limit) { dict_aborted = true; add_bloom_str(nullptr, 0u); }
                    else { empty_uid = new_id; uniques.push_back(UniqueStrRef{0ULL, b0, 0u, new_id}); uniq_hashes.push_back(0ULL); row_rep[r] = new_id; }
                } else {
                    saw_dup = true;
                    row_rep[r] = empty_uid;
                }
            } else {
                add_bloom_str(nullptr, 0u);
            }
            continue;
        }

        const uint8_t *sp = in.bytes + b0;
        if (!dict_aborted && prev_uid != 0xFFFFFFFFu && blen == prev_len &&
            std::memcmp(sp, in.bytes + prev_off, blen) == 0) {
            saw_dup = true;
            row_rep[r] = prev_uid;
            continue;
        }
        if (!dict_aborted) {
            uint64_t p8 = 0ULL, local_asc = 0ULL;
            const uint64_t h = FastDedupHashPrefixAscii64(sp, blen, p8, local_asc);
            if (!has_valid) { min_p8 = max_p8 = p8; has_valid = true; }
            else { if (p8 < min_p8) min_p8 = p8; if (p8 > max_p8) max_p8 = p8; }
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
                    prev_uid = new_id; prev_off = b0; prev_len = blen;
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
                        (blen <= 8u || std::memcmp(in.bytes + u.off + 8u, sp + 8u, blen - 8u) == 0)) {
                        saw_dup = true;
                        row_rep[r] = uid;
                        prev_uid = uid; prev_off = u.off; prev_len = blen;
                        break;
                    }
                }
                slot = (slot + 1u) & mask;
            }
        } else {
            const uint64_t p8 = TzdbStrPrefix8At(sp, blen, 0u);
            if (!has_valid) { min_p8 = max_p8 = p8; has_valid = true; }
            else { if (p8 < min_p8) min_p8 = p8; if (p8 > max_p8) max_p8 = p8; }
            has_non_empty = true;
            add_bloom_str(sp, blen);
            if ((ascii_or & 0x8080808080808080ULL) == 0ULL) ascii_or |= AccumAsciiMaskBytes(sp, blen);
        }
    }

    for (size_t ui = 0u; ui < uniques.size() && !bloom_sat; ++ui) {
        const UniqueStrRef &u = uniques[ui];
        add_bloom_str((u.len > 0u) ? (in.bytes + u.off) : nullptr, u.len);
    }
    if (out_agg) { out_agg->empty_str_count = empty_cnt; out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT; }

    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if ((ascii_or & 0x8080808080808080ULL) == 0ULL) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        out_desc.zone_map.min_str8 = min_p8;
        out_desc.zone_map.max_str8 = max_p8;
    }
    if (!has_valid) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_bytes.clear();
        if (out_subpage) InitWholeRgSubPageEntry(n, 0u, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        return;
    }

    const uint64_t valid_count = static_cast<uint64_t>(n) - null_count;
    if (is_sorted_asc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_ASC;
    if (is_sorted_desc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_DESC;
    bool is_unique_exact = (valid_count == 1ULL || is_strict_asc || is_strict_desc ||
                            (!dict_aborted && uniques.size() == valid_count));
    if (!is_unique_exact && dict_aborted && !saw_dup && num_valid_runs == valid_count) {
        is_unique_exact = CheckExactUniqueVarchar(in, valid_count);
    }
    if (is_unique_exact) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE;
        out_desc.zone_map.distinct_count = valid_count;
    } else if (!dict_aborted) {
        out_desc.zone_map.distinct_count = static_cast<uint64_t>(uniques.size());
    } else {
        out_desc.zone_map.distinct_count = std::min<uint64_t>(valid_count, num_valid_runs);
    }

    RawPodBuf<uint8_t> &inner = tl.inner_buf;

    // 1. Single unique string -> TZDB_INNER_VARCHAR_CONSTANT.
    if (!dict_aborted && uniques.size() == 1u) {
        const bool need_vbits = (null_count > 0ULL);
        const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
        const UniqueStrRef &u = uniques[0];
        TzdbInnerVarcharConstHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = n;
        hdr.str_len = u.len;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + u.len;
        const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0, tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        if (u.len > 0u) std::memcpy(inner.data() + sizeof(hdr), in.bytes + u.off, u.len);
        if (need_vbits) std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_desc.extra_u32_0 = 2u;
        out_desc.extra_u32_1 = u.len;
        out_desc.zone_map.distinct_count = 1ULL;
        out_desc.uncompressed_bytes = total;
        std::vector<uint32_t> sub_ends(1u, total);
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes, out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        if (out_subpage) InitWholeRgSubPageEntry(n, out_desc.compressed_bytes, TZDB_INNER_VARCHAR_CONSTANT, *out_subpage);
        return;
    }

    // 2. High-uniqueness columns (>85% unique) -> FSST + prefix-stripping vs VARCHAR_RAW tournament.
    if (dict_aborted || total_dict_bytes > 0x7FFFFFFFULL) {
        const bool need_vbits = (null_count > 0ULL);
        const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
        TzdbInnerVarcharRawHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = n;
        hdr.total_bytes = in.bytes_len;
        const size_t off_bytes = (static_cast<size_t>(n) + 1u) * sizeof(uint32_t);
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr) + off_bytes + in.bytes_len);
        const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0, tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        std::memcpy(inner.data() + sizeof(hdr), in.offsets, off_bytes);
        if (in.bytes_len > 0u) std::memcpy(inner.data() + sizeof(hdr) + off_bytes, in.bytes, in.bytes_len);
        if (need_vbits) std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        std::vector<uint32_t> sub_ends;
        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr) + off_bytes));
        sub_ends.push_back(total);
        std::vector<uint8_t> raw_comp;
        uint8_t raw_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, raw_comp, raw_oc);

        std::vector<uint8_t> fsst_comp;
        uint8_t fsst_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        uint32_t fsst_uncomp = 0u;
        const bool fsst_ok = TryBuildVarcharFsst(in, null_count, outer_codec_pref, fsst_comp,
                                                 fsst_oc, fsst_uncomp);
        if (fsst_ok && fsst_comp.size() < raw_comp.size()) {
            out_bytes.swap(fsst_comp);
            out_desc.inner_codec = TZDB_INNER_VARCHAR_FSST;
            out_desc.outer_codec = fsst_oc;
            out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
            out_desc.extra_u32_0 = n + 1u;
            out_desc.extra_u32_1 = in.bytes_len;
            out_desc.uncompressed_bytes = fsst_uncomp;
            out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
            if (out_subpage) InitWholeRgSubPageEntry(n, out_desc.compressed_bytes, TZDB_INNER_VARCHAR_FSST, *out_subpage);
            return;
        }
        out_desc.inner_codec = TZDB_INNER_VARCHAR_RAW;
        out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_desc.extra_u32_0 = n + 1u;
        out_desc.extra_u32_1 = in.bytes_len;
        out_desc.uncompressed_bytes = total;
        if (emit_subpage_index && out_subpage) {
            CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                                   out_desc, true, out_bytes, out_desc.outer_codec,
                                                   out_subpage);
        } else {
            out_bytes.swap(raw_comp);
            out_desc.outer_codec = raw_oc;
            if (out_subpage) InitWholeRgSubPageEntry(n, static_cast<uint32_t>(out_bytes.size()), TZDB_INNER_VARCHAR_RAW, *out_subpage);
        }
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    // 3. Sorted Dictionary: Front-Coded VARCHAR_DICT_SUBSTREAM + bit-packed VARCHAR_SORTED_FC_DICT.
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
    const uint32_t code_bw = tzdb_bits_required_u64(dict_entries - 1u);
    const uint32_t dict_bytes_u32 = static_cast<uint32_t>(total_dict_bytes);
    const uint32_t codes_total = code_bytes * n;

    // Build 16-entry Front-Coded sorted dictionary when worthwhile (or when FC_DICT bit-packing applies).
    const bool want_fc_dict_bp = (code_bw >= 1u && code_bw * 4u <= code_bytes * 8u * 3u);
    const bool build_fc = (want_fc_dict_bp || (num_u >= 16u && dict_bytes_u32 >= 512u));
    uint32_t fc_num_groups = 0u;
    uint32_t fc_stream_bytes = 0u;
    bool fc_meaningful = false;
    bool use_fc_substream = false;
    if (build_fc) {
        BuildFrontCodedDict(uniques, in.bytes, dict_entries, tl.fc_buf, tl.fc_ro, tl.fc_roo);
        fc_num_groups = static_cast<uint32_t>(tl.fc_ro.size());
        fc_stream_bytes = static_cast<uint32_t>(tl.fc_buf.size());
        const uint32_t raw_ends_b = (max_str_len <= 65535u) ? (dict_entries * 2u) : (dict_entries * 4u);
        fc_meaningful = (fc_stream_bytes * 100ULL <= static_cast<uint64_t>(dict_bytes_u32) * 75ULL);
        if (fc_meaningful && dict_bytes_u32 >= 32768u &&
            static_cast<uint64_t>(fc_num_groups) * 8ULL + fc_stream_bytes <
                static_cast<uint64_t>(raw_ends_b) + dict_bytes_u32) {
            use_fc_substream = true;
        }
    }

    // Build VARCHAR_DICT_SUBSTREAM candidate (ends_mode=2 FC when smaller, else ends_mode=1/0).
    uint32_t ends_bytes = 0u, ends_padded = 0u, dict_payload_padded = 0u;
    TzdbInnerVarcharDictSubstreamHeader sh;
    std::memset(&sh, 0, sizeof(sh));
    sh.num_rows = n;
    sh.dict_entries = dict_entries;
    sh.total_dict_bytes = dict_bytes_u32;
    sh.empty_code = empty_code;
    sh.code_bytes = code_bytes;
    sh.has_null = (null_count > 0ULL) ? 1u : 0u;
    if (use_fc_substream) {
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
    const uint32_t total = static_cast<uint32_t>(sizeof(sh)) + ends_padded + dict_payload_padded + codes_total;
    inner.resize(total);
    std::memcpy(inner.data(), &sh, sizeof(sh));
    uint8_t *ends_ptr = inner.data() + sizeof(sh);
    uint8_t *dict_ptr = ends_ptr + ends_padded;
    uint8_t *codes_ptr = dict_ptr + dict_payload_padded;
    if (ends_padded > ends_bytes) std::memset(ends_ptr + ends_bytes, 0, ends_padded - ends_bytes);
    if (use_fc_substream) {
        const size_t ro_bytes = static_cast<size_t>(fc_num_groups) * 4u;
        std::memcpy(ends_ptr, tl.fc_ro.data(), ro_bytes);
        std::memcpy(ends_ptr + ro_bytes, tl.fc_roo.data(), ro_bytes);
        if (fc_stream_bytes > 0u) std::memcpy(dict_ptr, tl.fc_buf.data(), fc_stream_bytes);
        if (dict_payload_padded > fc_stream_bytes) std::memset(dict_ptr + fc_stream_bytes, 0, dict_payload_padded - fc_stream_bytes);
    } else {
        if (dict_payload_padded > dict_bytes_u32) std::memset(dict_ptr + dict_bytes_u32, 0, dict_payload_padded - dict_bytes_u32);
        uint32_t cum = 0u;
        if (sh.ends_mode == 1u) {
            uint16_t *lens = reinterpret_cast<uint16_t *>(ends_ptr);
            lens[0] = 0u;
            for (uint32_t i = 0u; i < num_u; ++i) {
                const uint32_t len = uniques[i].len;
                lens[i + 1u] = static_cast<uint16_t>(len);
                cum += len;
                if (len > 0u) std::memcpy(dict_ptr + (dict_bytes_u32 - cum), in.bytes + uniques[i].off, len);
            }
        } else {
            uint32_t *ends = reinterpret_cast<uint32_t *>(ends_ptr);
            ends[0] = 0u;
            for (uint32_t i = 0u; i < num_u; ++i) {
                const uint32_t len = uniques[i].len;
                cum += len;
                ends[i + 1u] = cum;
                if (len > 0u) std::memcpy(dict_ptr + (dict_bytes_u32 - cum), in.bytes + uniques[i].off, len);
            }
        }
    }
    if (code_bytes == 1u) {
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            codes_ptr[r] = (uid == 0xFFFFFFFFu) ? 0u : static_cast<uint8_t>(uid_to_code[uid]);
        }
    } else if (code_bytes == 2u) {
        uint8_t *p0 = codes_ptr, *p1 = codes_ptr + n;
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            const uint32_t c = (uid == 0xFFFFFFFFu) ? 0u : uid_to_code[uid];
            p0[r] = static_cast<uint8_t>(c & 0xFFu);
            p1[r] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
        }
    } else {
        uint8_t *p0 = codes_ptr, *p1 = codes_ptr + n, *p2 = codes_ptr + static_cast<size_t>(n) * 2u;
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            const uint32_t c = (uid == 0xFFFFFFFFu) ? 0u : uid_to_code[uid];
            p0[r] = static_cast<uint8_t>(c & 0xFFu);
            p1[r] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
            p2[r] = static_cast<uint8_t>((c >> 16u) & 0xFFu);
        }
    }

    std::vector<uint32_t> sub_ends;
    const uint32_t off_bytes = static_cast<uint32_t>(sizeof(sh)) + ends_padded;
    const uint32_t off_codes = off_bytes + dict_payload_padded;
    sub_ends.push_back(off_bytes);
    if (dict_payload_padded > 0u) sub_ends.push_back(off_codes);
    for (uint32_t b = 0u; b < code_bytes; ++b) sub_ends.push_back(off_codes + (b + 1u) * n);

    std::vector<uint8_t> sub_comp;
    uint8_t sub_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, sub_comp, sub_oc);

    // 3b. Compare TZDB_INNER_VARCHAR_SORTED_FC_DICT: bit-packed codes when >= 25% tighter, OR
    //     contiguous byte-aligned uint16 codes (bw=16) under outer compression when contiguous
    //     2-byte code matching beats byte-split code planes!
    bool pick_fc_bp = false;
    std::vector<uint8_t> fc_bp_inner;
    std::vector<uint32_t> fc_bp_sub_ends;
    std::vector<uint8_t> fc_bp_comp;
    uint8_t fc_bp_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    const bool try_fc_u16 =
        (outer_codec_pref != TENZZA_TZDB_OUTER_PREF_NONE && code_bytes == 2u && use_fc_substream &&
         dict_entries > 256u);
    if ((want_fc_dict_bp && build_fc && fc_meaningful) || try_fc_u16) {
        const uint32_t eff_fc_bw =
            (outer_codec_pref != TENZZA_TZDB_OUTER_PREF_NONE && code_bytes == 2u && code_bw >= 10u)
                ? 16u
                : code_bw;
        const uint32_t fc_padded4 = tzdb_align_up_u32(fc_stream_bytes, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, eff_fc_bw);
        const uint32_t ro_bytes = fc_num_groups * 4u;
        const uint32_t fc_off_codes = static_cast<uint32_t>(sizeof(TzdbInnerVarcharFcDictHeader)) +
                                      ro_bytes * 2u + fc_padded4;
        const uint32_t fc_total = fc_off_codes + pbytes;
        TzdbInnerVarcharFcDictHeader fh;
        std::memset(&fh, 0, sizeof(fh));
        fh.dict_entries = dict_entries;
        fh.has_null = (null_count > 0ULL) ? 1u : 0u;
        fh.empty_code = empty_code;
        fh.total_dict_bytes = dict_bytes_u32;
        fh.fc_stream_bytes = fc_stream_bytes;
        fh.bit_width = eff_fc_bw;
        fh.codes_bytes = pbytes;
        fh.restart_interval = TZDB_FC_RESTART_INTERVAL;

        fc_bp_inner.assign(fc_total, 0u);
        std::memcpy(fc_bp_inner.data(), &fh, sizeof(fh));
        std::memcpy(fc_bp_inner.data() + sizeof(fh), tl.fc_ro.data(), ro_bytes);
        std::memcpy(fc_bp_inner.data() + sizeof(fh) + ro_bytes, tl.fc_roo.data(), ro_bytes);
        if (fc_stream_bytes > 0u) {
            std::memcpy(fc_bp_inner.data() + sizeof(fh) + ro_bytes * 2u, tl.fc_buf.data(), fc_stream_bytes);
        }
        std::vector<uint32_t> flat_codes(n, 0u);
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            flat_codes[r] = (uid == 0xFFFFFFFFu) ? 0u : uid_to_code[uid];
        }
        PackCodesU32(flat_codes.data(), n, eff_fc_bw, fc_bp_inner.data() + fc_off_codes);
        fc_bp_sub_ends.push_back(fc_off_codes);
        fc_bp_sub_ends.push_back(fc_total);
        CompressOuterSubstreamsCpu(fc_bp_inner.data(), fc_total, fc_bp_sub_ends, outer_codec_pref,
                                   fc_bp_comp, fc_bp_oc);
        if (fc_bp_comp.size() < sub_comp.size() ||
            (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE && fc_bp_comp.size() <= sub_comp.size())) {
            pick_fc_bp = true;
        }
    }

    // 3c. Under CODEC 'none' on high-cardinality strings (>50% unique), also compare FSST.
    if (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE && num_u * 2u > valid_count &&
        in.bytes_len >= 4096u) {
        std::vector<uint8_t> fsst_comp;
        uint8_t fsst_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        uint32_t fsst_uncomp = 0u;
        const size_t cur_best = pick_fc_bp ? fc_bp_comp.size() : sub_comp.size();
        if (TryBuildVarcharFsst(in, null_count, outer_codec_pref, fsst_comp, fsst_oc, fsst_uncomp) &&
            fsst_comp.size() < cur_best) {
            out_bytes.swap(fsst_comp);
            out_desc.inner_codec = TZDB_INNER_VARCHAR_FSST;
            out_desc.outer_codec = fsst_oc;
            out_desc.validity_mode = (null_count > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
            out_desc.extra_u32_0 = n + 1u;
            out_desc.extra_u32_1 = in.bytes_len;
            out_desc.uncompressed_bytes = fsst_uncomp;
            out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
            if (out_subpage) InitWholeRgSubPageEntry(n, out_desc.compressed_bytes, TZDB_INNER_VARCHAR_FSST, *out_subpage);
            return;
        }
    }

    out_desc.validity_mode = (null_count > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = dict_entries;
    out_desc.extra_u32_1 = dict_bytes_u32;
    out_desc.zone_map.distinct_count = num_u;

    if (pick_fc_bp) {
        out_desc.inner_codec = TZDB_INNER_VARCHAR_SORTED_FC_DICT;
        out_desc.uncompressed_bytes = static_cast<uint32_t>(fc_bp_inner.size());
        if (emit_subpage_index && out_subpage) {
            CompressOuterSubstreamsWithSubPagesCpu(fc_bp_inner.data(), out_desc.uncompressed_bytes,
                                                   fc_bp_sub_ends, outer_codec_pref, out_desc, true,
                                                   out_bytes, out_desc.outer_codec, out_subpage);
        } else {
            out_bytes.swap(fc_bp_comp);
            out_desc.outer_codec = fc_bp_oc;
            if (out_subpage) InitWholeRgSubPageEntry(n, static_cast<uint32_t>(out_bytes.size()), TZDB_INNER_VARCHAR_SORTED_FC_DICT, *out_subpage);
        }
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    out_desc.inner_codec = TZDB_INNER_VARCHAR_DICT_SUBSTREAM;
    out_desc.uncompressed_bytes = total;
    if (emit_subpage_index && out_subpage) {
        CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                               out_desc, true, out_bytes, out_desc.outer_codec,
                                               out_subpage);
    } else {
        out_bytes.swap(sub_comp);
        out_desc.outer_codec = sub_oc;
        if (out_subpage) InitWholeRgSubPageEntry(n, static_cast<uint32_t>(out_bytes.size()), TZDB_INNER_VARCHAR_DICT_SUBSTREAM, *out_subpage);
    }
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
}

// ============================================================================
// Order-Independent Depth-1 Cross-Column Ref DAG & Encoders
// ============================================================================

namespace {

uint64_t ScoreFixedRefPair(const std::vector<FlattenedColumn> &cols,
                           const std::vector<TzdbColSchema> &schemas, uint32_t c, uint32_t ref,
                           uint32_t rg_rows, const uint32_t *s_rows, const uint64_t *s_cvals,
                           uint32_t n_samp, uint32_t c_bytes_eff, uint64_t c_range,
                           uint64_t c_scale, uint64_t c_mad_scaled) {
    const uint32_t eb = schemas[c].type_width;
    const bool is_signed = IsTzdbFixedSigned(schemas[c].logical_type);
    const FlattenedColumn &rfc = cols[ref];
    const uint8_t *rdata = rfc.fixed_bytes.data();
    const bool r_has_null = rfc.has_null;
    const uint64_t *r_vbits = r_has_null ? rfc.valid_bits.data() : nullptr;

    uint32_t co_valid = 0u, eq_cnt = 0u, const_diff_cnt = 0u;
    int64_t first_d = 0LL;
    int64_t min_d = std::numeric_limits<int64_t>::max(), max_d = std::numeric_limits<int64_t>::min();
    uint64_t d_gcd = 0ULL;
    int64_t s_diffs[128];

    for (uint32_t i = 0u; i < n_samp; ++i) {
        const uint32_t r = s_rows[i];
        if (r_has_null && !BitValid(r_vbits, r)) continue;
        const uint64_t rv = LoadFixedU64Cpu(rdata + static_cast<size_t>(r) * eb, eb, is_signed);
        const uint64_t diff_u = s_cvals[i] - rv;
        const int64_t d = (eb == 4u) ? static_cast<int64_t>(static_cast<int32_t>(diff_u & 0xFFFFFFFFULL))
                                     : static_cast<int64_t>(diff_u);
        s_diffs[co_valid] = d;
        if (d == 0LL) ++eq_cnt;
        if (co_valid == 0u) {
            first_d = min_d = max_d = d;
            const_diff_cnt = 1u;
        } else {
            if (d == first_d) ++const_diff_cnt;
            if (d != first_d && d_gcd != 1ULL) {
                const uint64_t ad = (d >= first_d) ? (static_cast<uint64_t>(d) - static_cast<uint64_t>(first_d))
                                                   : (static_cast<uint64_t>(first_d) - static_cast<uint64_t>(d));
                d_gcd = (d_gcd == 0ULL) ? ad : (((ad % d_gcd) == 0ULL) ? d_gcd : FastGcdRefU64(d_gcd, ad));
            }
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
        }
        ++co_valid;
    }
    if (co_valid < 16u || co_valid * 2u < n_samp) return 0ULL;
    const uint64_t d_range = static_cast<uint64_t>(max_d) - static_cast<uint64_t>(min_d);
    const uint64_t eff_scale = (c_scale > 1ULL) ? c_scale : 1ULL;
    const uint32_t d_bytes_eff = ActiveBytesForMaxU64(d_range / eff_scale, eb);

    const uint64_t onesided_bonus = (min_d >= 0LL) ? 105ULL : 100ULL;
    if (const_diff_cnt * 100u >= co_valid * 75u) {
        return ((static_cast<uint64_t>(rg_rows) * c_bytes_eff * 85ULL) / 100ULL) * onesided_bonus / 100ULL + const_diff_cnt;
    }
    if (eq_cnt * 100u >= co_valid * 50u) {
        return ((static_cast<uint64_t>(rg_rows) * c_bytes_eff * 60ULL) / 100ULL) * onesided_bonus / 100ULL + eq_cnt;
    }
    if (d_bytes_eff < c_bytes_eff && d_range * 100ULL <= c_range * 85ULL) {
        return ((static_cast<uint64_t>(rg_rows) * (c_bytes_eff - d_bytes_eff) * 80ULL) / 100ULL) * onesided_bonus / 100ULL;
    }
    // Dispersion / IQR reduction check: catches correlated columns where outliers keep active
    // bytes equal (e.g. narrow spreads or tax/markup residuals). Quadratic weighting ensures
    // high-reduction stars strongly outrank weak noisy correlations.
    if (c_mad_scaled > 0ULL && co_valid >= 24u) {
        std::sort(s_diffs, s_diffs + co_valid);
        const int64_t d_med = s_diffs[co_valid >> 1u];
        uint64_t d_dev_sum = 0ULL;
        const uint32_t trim = co_valid >> 3u;
        const uint32_t lo = trim, hi = co_valid - trim;
        for (uint32_t i = lo; i < hi; ++i) {
            const uint64_t ad = (s_diffs[i] >= d_med)
                                    ? (static_cast<uint64_t>(s_diffs[i]) - static_cast<uint64_t>(d_med))
                                    : (static_cast<uint64_t>(d_med) - static_cast<uint64_t>(s_diffs[i]));
            d_dev_sum += ad / eff_scale;
        }
        const uint64_t d_mad = (hi > lo) ? (d_dev_sum / (hi - lo)) : 0ULL;
        if (d_mad * 100ULL <= c_mad_scaled * 58ULL) {
            const uint64_t red_pct = 100ULL - (d_mad * 100ULL) / c_mad_scaled;
            (void)d_gcd;
            return ((static_cast<uint64_t>(rg_rows) * c_bytes_eff * red_pct * red_pct) / 20000ULL) *
                   onesided_bonus / 100ULL;
        }
    }
    return 0ULL;
}

uint64_t ScoreVarcharRefPair(const std::vector<FlattenedColumn> &cols, uint32_t c, uint32_t ref,
                             uint32_t rg_rows) {
    const FlattenedColumn &fc = cols[c];
    const FlattenedColumn &rfc = cols[ref];
    const bool c_has_null = fc.has_null, r_has_null = rfc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint64_t *r_vbits = r_has_null ? rfc.valid_bits.data() : nullptr;
    const uint32_t *c_offs = fc.str_offsets.data(), *r_offs = rfc.str_offsets.data();
    const uint8_t *c_bytes = fc.str_bytes.data();
    const uint8_t *r_bytes = rfc.str_bytes.empty() ? nullptr : rfc.str_bytes.data();
    const uint32_t kSamples = 64u, stride = rg_rows / kSamples;

    uint64_t samp_bytes = 0ULL, eq_ref_bytes = 0ULL;
    uint32_t match_or_empty = 0u;
    for (uint32_t i = 0u; i < kSamples; ++i) {
        const uint32_t r = i * stride;
        if (r >= rg_rows) break;
        if (c_has_null && !BitValid(c_vbits, r)) { ++match_or_empty; continue; }
        const uint32_t cl0 = c_offs[r], clen = c_offs[r + 1u] - cl0;
        samp_bytes += clen;
        if (clen == 0u) { ++match_or_empty; continue; }
        if (!r_has_null || BitValid(r_vbits, r)) {
            const uint32_t rl0 = r_offs[r], rlen = r_offs[r + 1u] - rl0;
            if (rlen == clen && std::memcmp(c_bytes + cl0, r_bytes + rl0, clen) == 0) {
                eq_ref_bytes += clen;
                ++match_or_empty;
            }
        }
        if (i == 31u && eq_ref_bytes == 0ULL && match_or_empty == 0u) return 0ULL;
    }
    if (samp_bytes > 0ULL && eq_ref_bytes * 100ULL >= samp_bytes * 20ULL && match_or_empty >= 16u) {
        return (eq_ref_bytes * static_cast<uint64_t>(rg_rows)) / kSamples;
    }
    return 0ULL;
}

} // namespace

// Order-independent depth-1 DAG solver (supports forward refs ref > c AND stars with multiple leaves).
void ResolveRefDagTargets(const std::vector<FlattenedColumn> &cols,
                          const std::vector<TzdbColSchema> &schemas, uint32_t rg_rows,
                          const std::vector<uint32_t> &fixed_cols,
                          const std::vector<uint32_t> &varchar_cols,
                          std::vector<int> &out_ref_target) {
    const uint32_t num_cols = static_cast<uint32_t>(schemas.size());
    out_ref_target.assign(num_cols, -1);
    if (rg_rows < 256u || num_cols < 2u) return;

    struct RefEdge { uint32_t leaf; uint32_t root; uint64_t saved; };
    std::vector<RefEdge> edges;

    // 1. Score all fixed pairs (c != r, BOTH r < c and r > c, including nullable roots!).
    for (size_t fi = 0u; fi < fixed_cols.size(); ++fi) {
        const uint32_t c = fixed_cols[fi];
        const TzdbColSchema &sc = schemas[c];
        const uint32_t eb = sc.type_width;
        if ((eb != 4u && eb != 8u) || IsTzdbFixedFloating(sc.logical_type)) continue;
        const FlattenedColumn &fc = cols[c];
        if (fc.all_null || fc.all_constant) continue;

        const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
        const uint8_t *cdata = fc.fixed_bytes.data();
        const bool c_has_null = fc.has_null;
        const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;

        const uint32_t kSamples = 128u, stride = rg_rows / kSamples;
        uint32_t s_rows[128], n_samp = 0u;
        uint64_t s_cvals[128], c_min_u = std::numeric_limits<uint64_t>::max(), c_max_u = 0ULL, c_gcd = 0ULL;
        int64_t c_min_s = std::numeric_limits<int64_t>::max(), c_max_s = std::numeric_limits<int64_t>::min();
        for (uint32_t i = 0u; i < kSamples; ++i) {
            const uint32_t jitter = ((i * 2654435761u) >> 24u) % (stride > 0u ? stride : 1u);
            const uint32_t r = (i * stride + jitter) % rg_rows;
            if (c_has_null && !BitValid(c_vbits, r)) continue;
            const uint64_t cv = LoadFixedU64Cpu(cdata + static_cast<size_t>(r) * eb, eb, is_signed);
            s_rows[n_samp] = r;
            s_cvals[n_samp] = cv;
            if (n_samp > 0u && c_gcd != 1ULL && cv != s_cvals[0]) {
                const uint64_t ad = (cv >= s_cvals[0]) ? (cv - s_cvals[0]) : (s_cvals[0] - cv);
                c_gcd = (c_gcd == 0ULL) ? ad : (((ad % c_gcd) == 0ULL) ? c_gcd : FastGcdRefU64(c_gcd, ad));
            }
            if (is_signed) { const int64_t sv = static_cast<int64_t>(cv); if (sv < c_min_s) c_min_s = sv; if (sv > c_max_s) c_max_s = sv; }
            else { if (cv < c_min_u) c_min_u = cv; if (cv > c_max_u) c_max_u = cv; }
            ++n_samp;
        }
        if (n_samp < 24u) continue;
        const uint64_t c_range = is_signed ? (static_cast<uint64_t>(c_max_s) - static_cast<uint64_t>(c_min_s)) : (c_max_u - c_min_u);
        const uint64_t c_scale = (c_gcd > 1ULL) ? c_gcd : 1ULL;
        const uint32_t c_bytes_eff = ActiveBytesForMaxU64(c_range / c_scale, eb);
        if (c_bytes_eff <= 1u) continue;

        uint64_t c_mad_scaled = 0ULL;
        {
            uint64_t c_sorted[128];
            const uint64_t c_base = is_signed ? static_cast<uint64_t>(c_min_s) : c_min_u;
            for (uint32_t i = 0u; i < n_samp; ++i) c_sorted[i] = (s_cvals[i] - c_base) / c_scale;
            std::sort(c_sorted, c_sorted + n_samp);
            const uint64_t c_med = c_sorted[n_samp >> 1u];
            const uint32_t trim = n_samp >> 3u;
            const uint32_t lo = trim, hi = n_samp - trim;
            uint64_t sum = 0ULL;
            for (uint32_t i = lo; i < hi; ++i) {
                sum += (c_sorted[i] >= c_med) ? (c_sorted[i] - c_med) : (c_med - c_sorted[i]);
            }
            c_mad_scaled = (hi > lo) ? (sum / (hi - lo)) : 0ULL;
        }

        for (size_t fj = 0u; fj < fixed_cols.size(); ++fj) {
            const uint32_t ref = fixed_cols[fj];
            if (ref == c) continue;
            const TzdbColSchema &rsc = schemas[ref];
            if (rsc.type_width != eb || rsc.logical_type != sc.logical_type ||
                rsc.type_scale != sc.type_scale || IsTzdbFixedFloating(rsc.logical_type) ||
                IsTzdbFixedSigned(rsc.logical_type) != is_signed) continue;
            const FlattenedColumn &rfc = cols[ref];
            if (rfc.all_null || rfc.all_constant) continue;
            const uint64_t saved = ScoreFixedRefPair(cols, schemas, c, ref, rg_rows, s_rows, s_cvals,
                                                     n_samp, c_bytes_eff, c_range, c_scale, c_mad_scaled);
            if (saved > 0ULL) edges.push_back(RefEdge{c, ref, saved});
        }
    }

    // 2. Score all VARCHAR pairs (c != r, BOTH r < c and r > c!).
    for (size_t vi = 0u; vi < varchar_cols.size(); ++vi) {
        const uint32_t c = varchar_cols[vi];
        if (cols[c].all_null || cols[c].all_constant || cols[c].str_bytes.size() < 16384u) continue;
        for (size_t vj = 0u; vj < varchar_cols.size(); ++vj) {
            const uint32_t ref = varchar_cols[vj];
            if (ref == c || cols[ref].all_null || cols[ref].all_constant) continue;
            const uint64_t saved = ScoreVarcharRefPair(cols, c, ref, rg_rows);
            if (saved > 0ULL) edges.push_back(RefEdge{c, ref, saved});
        }
    }
    if (edges.empty()) return;

    // 3. Star-aware depth-1 DAG solver: role 0=UNDECIDED, 1=ROOT, 2=LEAF.
    std::vector<uint8_t> role(num_cols, 0u);
    for (;;) {
        std::vector<uint64_t> best_saved_for_leaf(num_cols, 0ULL);
        std::vector<int> best_root_for_leaf(num_cols, -1);
        for (size_t i = 0u; i < edges.size(); ++i) {
            const RefEdge &e = edges[i];
            if (role[e.leaf] != 0u || role[e.root] == 2u) continue;
            if (e.saved > best_saved_for_leaf[e.leaf]) {
                best_saved_for_leaf[e.leaf] = e.saved;
                best_root_for_leaf[e.leaf] = static_cast<int>(e.root);
            }
        }
        std::vector<uint64_t> star_gain(num_cols, 0ULL);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            if (best_root_for_leaf[c] >= 0) {
                star_gain[static_cast<uint32_t>(best_root_for_leaf[c])] += best_saved_for_leaf[c];
            }
        }
        int best_r = -1;
        uint64_t best_gain = 0ULL;
        for (uint32_t r = 0u; r < num_cols; ++r) {
            if (role[r] != 2u && star_gain[r] > best_gain) {
                best_gain = star_gain[r];
                best_r = static_cast<int>(r);
            }
        }
        if (best_r < 0) break;
        const uint32_t ru = static_cast<uint32_t>(best_r);
        role[ru] = 1u;
        bool assigned_any = false;
        for (uint32_t c = 0u; c < num_cols; ++c) {
            if (c != ru && role[c] == 0u && best_root_for_leaf[c] == best_r) {
                out_ref_target[c] = best_r;
                role[c] = 2u;
                assigned_any = true;
            }
        }
        if (!assigned_any) break;
    }
    // Enforce strict depth-1 invariant (no self-ref, no chains, no cycles).
    for (uint32_t c = 0u; c < num_cols; ++c) {
        const int r = out_ref_target[c];
        if (r >= 0 && (static_cast<uint32_t>(r) == c || out_ref_target[static_cast<uint32_t>(r)] >= 0)) {
            out_ref_target[c] = -1;
        }
    }
}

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
    const uint32_t kSamples = 64u, stride = rg_rows / kSamples;
    uint32_t s_rows[64], n_samp = 0u;
    uint64_t s_cvals[64], c_min_u = std::numeric_limits<uint64_t>::max(), c_max_u = 0ULL, c_gcd = 0ULL;
    int64_t c_min_s = std::numeric_limits<int64_t>::max(), c_max_s = std::numeric_limits<int64_t>::min();
    for (uint32_t i = 0u; i < kSamples; ++i) {
        const uint32_t jitter = ((i * 2654435761u) >> 24u) % (stride > 0u ? stride : 1u);
        const uint32_t r = (i * stride + jitter) % rg_rows;
        if (c_has_null && !BitValid(c_vbits, r)) continue;
        const uint64_t cv = LoadFixedU64Cpu(cdata + static_cast<size_t>(r) * eb, eb, is_signed);
        s_rows[n_samp] = r; s_cvals[n_samp] = cv;
        if (n_samp > 0u && c_gcd != 1ULL && cv != s_cvals[0]) {
            const uint64_t ad = (cv >= s_cvals[0]) ? (cv - s_cvals[0]) : (s_cvals[0] - cv);
            c_gcd = (c_gcd == 0ULL) ? ad : (((ad % c_gcd) == 0ULL) ? c_gcd : FastGcdRefU64(c_gcd, ad));
        }
        if (is_signed) { const int64_t sv = static_cast<int64_t>(cv); if (sv < c_min_s) c_min_s = sv; if (sv > c_max_s) c_max_s = sv; }
        else { if (cv < c_min_u) c_min_u = cv; if (cv > c_max_u) c_max_u = cv; }
        ++n_samp;
    }
    if (n_samp < 32u) return -1;
    const uint64_t c_range = is_signed ? (static_cast<uint64_t>(c_max_s) - static_cast<uint64_t>(c_min_s)) : (c_max_u - c_min_u);
    const uint32_t c_bytes_eff = ActiveBytesForMaxU64(c_range / ((c_gcd > 1ULL) ? c_gcd : 1ULL), eb);
    if (c_bytes_eff <= 1u) return -1;

    int best_ref = -1;
    uint64_t best_score = 0ULL;
    for (uint32_t ref = 0u; ref < c; ++ref) {
        if (is_ref_col[ref] != 0u) continue;
        const TzdbColSchema &rsc = schemas[ref];
        if (rsc.type_width != eb || IsTzdbFixedFloating(rsc.logical_type)) continue;
        if (cols[ref].all_null || cols[ref].all_constant || cols[ref].has_null) continue;
        const uint64_t sc_val =
            ScoreFixedRefPair(cols, schemas, c, ref, rg_rows, s_rows, s_cvals, n_samp,
                              c_bytes_eff, c_range, (c_gcd > 1ULL) ? c_gcd : 1ULL, 0ULL);
        if (sc_val > best_score) { best_score = sc_val; best_ref = static_cast<int>(ref); }
    }
    return best_ref;
}

bool EncodeFixedRefDeltaWithDecodedBase(const std::vector<FlattenedColumn> &cols,
                                        const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                        uint32_t ref_idx, const uint8_t *decoded_base_data,
                                        uint32_t rg_rows, uint32_t outer_codec_pref,
                                        std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                        TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage) {
    const TzdbColSchema &sc = schemas[c];
    const uint32_t eb = sc.type_width;
    const FlattenedColumn &fc = cols[c];
    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
    const uint8_t *cdata = fc.fixed_bytes.data();
    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint8_t *rdata = decoded_base_data ? decoded_base_data : cols[ref_idx].fixed_bytes.data();

    const bool want_agg = (out_agg != nullptr);
    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    RawPodBuf<uint8_t> &res_raw = tl.ref_scratch0;
    res_raw.assign_zero(static_cast<size_t>(rg_rows) * eb);

    uint64_t null_count = 0ULL, bloom = 0ULL, sum_lo = 0ULL, min_u64 = std::numeric_limits<uint64_t>::max(), max_u64 = 0ULL;
    int64_t sum_hi = 0LL, min_i64 = std::numeric_limits<int64_t>::max(), max_i64 = std::numeric_limits<int64_t>::min();
    uint32_t min_count = 0u, max_count = 0u, num_valid_runs = 0u;
    bool bloom_sat = false, has_valid = false, is_sorted_asc = true, is_sorted_desc = true;
    bool is_strict_asc = true, is_strict_desc = true;
    uint64_t prev_raw = 0ULL;
    uint64_t first_diff_u = 0ULL, prev_diff_u = 0ULL;
    bool has_first_diff = false;

    for (uint32_t r = 0u; r < rg_rows; ++r) {
        if (c_has_null && !BitValid(c_vbits, r)) {
            ++null_count;
            if (has_first_diff) {
                if (eb == 4u) {
                    const uint32_t d32 = static_cast<uint32_t>(prev_diff_u);
                    std::memcpy(res_raw.data() + static_cast<size_t>(r) * 4u, &d32, 4u);
                } else {
                    std::memcpy(res_raw.data() + static_cast<size_t>(r) * 8u, &prev_diff_u, 8u);
                }
            }
            continue;
        }
        const uint8_t *cvp = cdata + static_cast<size_t>(r) * eb;
        const uint8_t *rvp = rdata + static_cast<size_t>(r) * eb;
        const uint64_t raw = LoadFixedU64Cpu(cvp, eb, is_signed);
        if (!bloom_sat) {
            const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_mix64(raw));
            if (nb != bloom) { bloom = nb; if (TzdbPopcount64(bloom) >= 60u) { bloom = ~0ULL; bloom_sat = true; } }
        }
        if (!has_valid) {
            num_valid_runs = 1u;
            if (is_signed) { min_i64 = max_i64 = static_cast<int64_t>(raw); }
            else { min_u64 = max_u64 = raw; }
            min_count = max_count = 1u;
            has_valid = true;
        } else {
            if (is_signed) {
                const int64_t sv = static_cast<int64_t>(raw), ps = static_cast<int64_t>(prev_raw);
                if (sv != ps) { ++num_valid_runs; if (sv < ps) is_sorted_asc = is_strict_asc = false; else is_sorted_desc = is_strict_desc = false; }
                else is_strict_asc = is_strict_desc = false;
                if (want_agg) {
                    if (sv < min_i64) { min_i64 = sv; min_count = 1u; } else if (sv == min_i64) ++min_count;
                    if (sv > max_i64) { max_i64 = sv; max_count = 1u; } else if (sv == max_i64) ++max_count;
                } else { if (sv < min_i64) min_i64 = sv; if (sv > max_i64) max_i64 = sv; }
            } else {
                if (raw != prev_raw) { ++num_valid_runs; if (raw < prev_raw) is_sorted_asc = is_strict_asc = false; else is_sorted_desc = is_strict_desc = false; }
                else is_strict_asc = is_strict_desc = false;
                if (want_agg) {
                    if (raw < min_u64) { min_u64 = raw; min_count = 1u; } else if (raw == min_u64) ++min_count;
                    if (raw > max_u64) { max_u64 = raw; max_count = 1u; } else if (raw == max_u64) ++max_count;
                } else { if (raw < min_u64) min_u64 = raw; if (raw > max_u64) max_u64 = raw; }
            }
        }
        if (want_agg) {
            if (is_signed) AddSignedTo128(sum_lo, sum_hi, static_cast<int64_t>(raw));
            else AddUnsignedTo128(sum_lo, sum_hi, raw);
        }
        prev_raw = raw;

        uint64_t diff_store = 0ULL;
        if (eb == 4u) {
            uint32_t cv32 = 0u, rv32 = 0u;
            std::memcpy(&cv32, cvp, 4u); std::memcpy(&rv32, rvp, 4u);
            const uint32_t diff32 = cv32 - rv32;
            diff_store = static_cast<uint64_t>(diff32);
            std::memcpy(res_raw.data() + static_cast<size_t>(r) * 4u, &diff32, 4u);
        } else {
            uint64_t cv64 = 0ULL, rv64 = 0ULL;
            std::memcpy(&cv64, cvp, 8u); std::memcpy(&rv64, rvp, 8u);
            diff_store = cv64 - rv64;
            std::memcpy(res_raw.data() + static_cast<size_t>(r) * 8u, &diff_store, 8u);
        }
        if (!has_first_diff) {
            first_diff_u = diff_store;
            has_first_diff = true;
            // Backfill leading NULLs with first_diff_u so leading NULL gaps merge seamlessly into run 0.
            for (uint32_t k = 0u; k < r; ++k) {
                if (eb == 4u) {
                    const uint32_t d32 = static_cast<uint32_t>(first_diff_u);
                    std::memcpy(res_raw.data() + static_cast<size_t>(k) * 4u, &d32, 4u);
                } else {
                    std::memcpy(res_raw.data() + static_cast<size_t>(k) * 8u, &first_diff_u, 8u);
                }
            }
        }
        prev_diff_u = diff_store;
    }
    if (!has_valid) return false;

    // Encode residual (outer NONE here; outer compress once below).
    TzdbFixedEncodeInput res_in;
    std::memset(&res_in, 0, sizeof(res_in));
    res_in.data = res_raw.data();
    res_in.row_count = rg_rows;
    res_in.elem_bytes = eb;
    res_in.logical_type = (eb == 4u) ? TZDB_TYPE_INT32 : TZDB_TYPE_INT64;
    res_in.is_signed = 1u;
    std::vector<uint8_t> res_inner;
    TzdbChunkDesc res_desc;
    EncodeFixedRgFastCpu(res_in, TENZZA_TZDB_OUTER_PREF_NONE, res_inner, res_desc, nullptr);
    if (res_desc.inner_codec == TZDB_INNER_RAW_FIXED || res_inner.empty()) return false;

    const bool need_vbits = (null_count > 0ULL);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(rg_rows) : 0u;

    auto wrap_and_compress_ref = [&](const std::vector<uint8_t> &r_in_bytes, uint8_t r_codec,
                                     uint32_t plane_stride, uint32_t num_planes,
                                     std::vector<uint8_t> &comp_out, uint8_t &oc_out,
                                     uint32_t &uncomp_out) {
        TzdbInnerFixedRefDeltaHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = rg_rows;
        hdr.elem_bytes = eb;
        hdr.ref_col_idx = ref_idx;
        hdr.residual_bytes = static_cast<uint32_t>(r_in_bytes.size());
        hdr.residual_codec = r_codec;
        hdr.residual_val_mode = TZDB_VAL_ALL_VALID;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + hdr.residual_bytes;
        const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        RawPodBuf<uint8_t> &inner = tl.ref_scratch1;
        inner.resize_uninit(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0, tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        std::memcpy(inner.data() + sizeof(hdr), r_in_bytes.data(), r_in_bytes.size());
        if (need_vbits) std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), c_vbits, vbytes);
        std::vector<uint32_t> sub_ends;
        if (num_planes > 0u) {
            const uint32_t base_off = static_cast<uint32_t>(sizeof(hdr) + sizeof(TzdbInnerByteSplitHeader));
            for (uint32_t p = 0u; p < num_planes; ++p) {
                sub_ends.push_back(base_off + (p + 1u) * plane_stride);
            }
        } else {
            sub_ends.push_back(data_bytes);
        }
        if (need_vbits) sub_ends.push_back(total);
        uncomp_out = total;
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, comp_out, oc_out);
    };

    std::vector<uint8_t> ref_comp;
    uint8_t ref_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    uint32_t total = 0u;
    wrap_and_compress_ref(res_inner, res_desc.inner_codec, 0u, 0u, ref_comp, ref_oc, total);

    // When outer compression is active, compare GCD-scaled BYTE_SPLIT (with 0-fill on NULLs)
    // and RLE (when residual has runs, e.g. sparse discounts) directly under outer Zstd/LZ4!
    if (outer_codec_pref != TENZZA_TZDB_OUTER_PREF_NONE &&
        res_desc.inner_codec != TZDB_INNER_CONSTANT) {
        int64_t rmin = std::numeric_limits<int64_t>::max();
        int64_t rmax = std::numeric_limits<int64_t>::min();
        uint64_t rgcd = 0ULL;
        uint32_t rruns = 0u;
        int64_t rfirst = 0LL, rprev = 0LL;
        bool has_rf = false;
        for (uint32_t r = 0u; r < rg_rows; ++r) {
            const int64_t v = static_cast<int64_t>(
                LoadFixedU64Cpu(res_raw.data() + static_cast<size_t>(r) * eb, eb, true));
            if (!has_rf) {
                rfirst = rprev = rmin = rmax = v;
                rruns = 1u;
                has_rf = true;
            } else {
                if (v != rprev) { ++rruns; rprev = v; }
                if (v < rmin) rmin = v;
                if (v > rmax) rmax = v;
                if (rgcd != 1ULL && v != rfirst) {
                    const uint64_t ad = (v >= rfirst) ? (static_cast<uint64_t>(v) - static_cast<uint64_t>(rfirst))
                                                      : (static_cast<uint64_t>(rfirst) - static_cast<uint64_t>(v));
                    rgcd = (rgcd == 0ULL) ? ad : (((ad % rgcd) == 0ULL) ? rgcd : FastGcdRefU64(rgcd, ad));
                }
            }
        }
        const uint64_t rscale = (rgcd > 1ULL) ? rgcd : 1ULL;
        const uint64_t rbase = static_cast<uint64_t>(rmin);
        const uint64_t rspan = (static_cast<uint64_t>(rmax) - rbase) / rscale;
        const uint32_t rab = ActiveBytesForMaxU64(rspan, eb);
        TzdbInnerByteSplitHeader bsh;
        std::memset(&bsh, 0, sizeof(bsh));
        bsh.base_val = rbase;
        bsh.num_rows = rg_rows;
        bsh.elem_bytes = eb;
        bsh.active_bytes = rab;
        bsh.flags = (rscale > 1ULL) ? TZDB_BS_FLAG_SCALED : 0u;
        bsh.scale_factor = (rscale > 1ULL) ? rscale : 0ULL;
        std::vector<uint8_t> bs_res(sizeof(bsh) + static_cast<size_t>(rab) * rg_rows, 0u);
        std::memcpy(bs_res.data(), &bsh, sizeof(bsh));
        uint8_t *pl = bs_res.data() + sizeof(bsh);
        for (uint32_t r = 0u; r < rg_rows; ++r) {
            uint64_t d = 0ULL;
            if (!need_vbits || BitValid(c_vbits, r)) {
                d = LoadFixedU64Cpu(res_raw.data() + static_cast<size_t>(r) * eb, eb, true) - rbase;
                if (rscale > 1ULL) d /= rscale;
            }
            for (uint32_t b = 0u; b < rab; ++b) {
                pl[static_cast<size_t>(b) * rg_rows + r] = static_cast<uint8_t>((d >> (b * 8u)) & 0xFFu);
            }
        }
        std::vector<uint8_t> bs_comp;
        uint8_t bs_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        uint32_t bs_uncomp = 0u;
        wrap_and_compress_ref(bs_res, TZDB_INNER_BYTE_SPLIT, rg_rows, rab, bs_comp, bs_oc, bs_uncomp);
        if (bs_comp.size() < ref_comp.size()) {
            ref_comp.swap(bs_comp);
            ref_oc = bs_oc;
            total = bs_uncomp;
        }
        if (res_desc.inner_codec != TZDB_INNER_RLE && rruns * 100u <= rg_rows * 55u) {
            TzdbInnerRleHeader rh;
            std::memset(&rh, 0, sizeof(rh));
            rh.num_runs = rruns;
            rh.elem_bytes = eb;
            rh.num_rows = rg_rows;
            const uint32_t vp = tzdb_align_up_u32(rruns * eb, 4u);
            std::vector<uint8_t> rle_res(sizeof(rh) + vp + rruns * 4u, 0u);
            std::memcpy(rle_res.data(), &rh, sizeof(rh));
            uint8_t *rvp = rle_res.data() + sizeof(rh);
            uint32_t *rlp = reinterpret_cast<uint32_t *>(rvp + vp);
            uint32_t ri = 0u, rs = 0u;
            uint8_t cur_b[8];
            std::memcpy(cur_b, res_raw.data(), eb);
            for (uint32_t r = 1u; r < rg_rows; ++r) {
                const uint8_t *p = res_raw.data() + static_cast<size_t>(r) * eb;
                if (std::memcmp(p, cur_b, eb) != 0) {
                    std::memcpy(rvp + static_cast<size_t>(ri) * eb, cur_b, eb);
                    rlp[ri++] = r - rs;
                    rs = r;
                    std::memcpy(cur_b, p, eb);
                }
            }
            std::memcpy(rvp + static_cast<size_t>(ri) * eb, cur_b, eb);
            rlp[ri] = rg_rows - rs;
            std::vector<uint8_t> rle_comp;
            uint8_t rle_oc = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            uint32_t rle_uncomp = 0u;
            wrap_and_compress_ref(rle_res, TZDB_INNER_RLE, 0u, 0u, rle_comp, rle_oc, rle_uncomp);
            if (rle_comp.size() < ref_comp.size()) {
                ref_comp.swap(rle_comp);
                ref_oc = rle_oc;
                total = rle_uncomp;
            }
        }
    }

    // Exact safety verification against standalone encoding: ref-delta MUST genuinely shrink size!
    TzdbFixedEncodeInput std_in;
    std::memset(&std_in, 0, sizeof(std_in));
    std_in.data = fc.fixed_bytes.data();
    std_in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
    std_in.row_count = rg_rows;
    std_in.elem_bytes = eb;
    std_in.logical_type = sc.logical_type;
    std_in.is_signed = is_signed ? 1u : 0u;
    std_in.has_null = fc.has_null ? 1u : 0u;
    std::vector<uint8_t> std_comp;
    TzdbChunkDesc std_desc;
    EncodeFixedRgFastCpu(std_in, outer_codec_pref, std_comp, std_desc, out_agg, out_subpage,
                         out_subpage != nullptr);
    if (ref_comp.size() + 64u >= std_comp.size()) {
        out_bytes.swap(std_comp);
        out_desc = std_desc;
        return true;
    }

    out_bytes.swap(ref_comp);
    std::memset(&out_desc, 0, sizeof(out_desc));
    out_desc.row_start = 0ULL;
    out_desc.row_count = rg_rows;
    out_desc.inner_codec = TZDB_INNER_FIXED_REF_DELTA;
    out_desc.outer_codec = ref_oc;
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = ref_idx;
    out_desc.extra_u32_1 = eb;
    out_desc.uncompressed_bytes = total;
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    out_desc.zone_map = std_desc.zone_map;
    if (out_agg) {
        std::memset(out_agg, 0, sizeof(*out_agg));
        out_agg->sum_lo = sum_lo; out_agg->sum_hi = sum_hi;
        out_agg->min_count = min_count; out_agg->max_count = max_count;
        out_agg->ref_col_idx = ref_idx;
        out_agg->flags = TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT | TZDB_RG_AGG_FLAG_HAS_REF_COL;
    }
    if (out_subpage) InitWholeRgSubPageEntry(rg_rows, out_desc.compressed_bytes, TZDB_INNER_FIXED_REF_DELTA, *out_subpage);
    return true;
}

bool EncodeFixedRefDeltaWithTarget(const std::vector<FlattenedColumn> &cols,
                                   const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                   uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                   std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                   TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage) {
    return EncodeFixedRefDeltaWithDecodedBase(cols, schemas, c, ref_idx, nullptr, rg_rows,
                                              outer_codec_pref, out_bytes, out_desc, out_agg,
                                              out_subpage);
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

int SelectVarcharRefMaskTarget(const std::vector<FlattenedColumn> &cols,
                               const std::vector<TzdbColSchema> &schemas, uint32_t c,
                               uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col) {
    if (rg_rows < 256u || c == 0u) return -1;
    const FlattenedColumn &fc = cols[c];
    if (fc.all_null || fc.all_constant || fc.str_bytes.size() < 16384u) return -1;
    int best_ref = -1;
    uint64_t best_saved = 0ULL;
    for (uint32_t ref = 0u; ref < c; ++ref) {
        if (is_ref_col[ref] != 0u || schemas[ref].logical_type != TZDB_TYPE_VARCHAR) continue;
        if (cols[ref].all_null || cols[ref].all_constant) continue;
        const uint64_t saved = ScoreVarcharRefPair(cols, c, ref, rg_rows);
        if (saved > best_saved) { best_saved = saved; best_ref = static_cast<int>(ref); }
    }
    return best_ref;
}

bool EncodeVarcharRefMaskWithTarget(const std::vector<FlattenedColumn> &cols, uint32_t c,
                                    uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                    std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                    TzdbRgAggStats *out_agg, TzdbRgSubPageEntry *out_subpage) {
    const FlattenedColumn &fc = cols[c], &rfc = cols[ref_idx];
    const bool c_has_null = fc.has_null, r_has_null = rfc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint64_t *r_vbits = r_has_null ? rfc.valid_bits.data() : nullptr;
    const uint32_t *c_offs = fc.str_offsets.data(), *r_offs = rfc.str_offsets.data();
    const uint8_t *c_bytes = fc.str_bytes.data();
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

    uint64_t null_count = 0ULL, bloom = 0ULL, ascii_or = 0ULL;
    bool bloom_sat = false, has_valid = false;
    bool is_sorted_asc = true, is_sorted_desc = true, is_strict_asc = true, is_strict_desc = true;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max(), max_p8 = 0ULL;
    uint32_t empty_cnt = 0u, num_valid_runs = 0u, prev_off = 0u, prev_len = 0u;

    for (uint32_t r = 0u; r < rg_rows; ++r) {
        uint8_t code = 0u;
        if (c_has_null && !BitValid(c_vbits, r)) {
            ++null_count;
        } else {
            const uint32_t cl0 = c_offs[r], clen = c_offs[r + 1u] - cl0;
            const uint8_t *cp = (clen > 0u) ? (c_bytes + cl0) : nullptr;
            if (clen == 0u && out_agg) ++empty_cnt;
            if (clen > 0u && (ascii_or & 0x8080808080808080ULL) == 0ULL) ascii_or |= AccumAsciiMaskBytes(cp, clen);
            if (!bloom_sat) {
                const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(cp, clen));
                if (nb != bloom) { bloom = nb; if (TzdbPopcount64(bloom) >= 60u) { bloom = ~0ULL; bloom_sat = true; } }
            }
            const uint64_t p8 = (clen > 0u) ? TzdbStrPrefix8At(cp, clen, 0u) : 0ULL;
            if (!has_valid) {
                min_p8 = max_p8 = p8; has_valid = true; num_valid_runs = 1u;
            } else {
                if (p8 < min_p8) min_p8 = p8;
                if (p8 > max_p8) max_p8 = p8;
                const uint8_t *pp = (prev_len > 0u) ? (c_bytes + prev_off) : nullptr;
                if (is_sorted_asc || is_sorted_desc) {
                    const int cmp = CompareStrBytesLex(cp, clen, pp, prev_len);
                    if (cmp != 0) { ++num_valid_runs; if (cmp < 0) is_sorted_asc = is_strict_asc = false; else is_sorted_desc = is_strict_desc = false; }
                    else is_strict_asc = is_strict_desc = false;
                } else if (clen != prev_len || (clen > 0u && std::memcmp(cp, pp, clen) != 0)) {
                    ++num_valid_runs;
                }
            }
            prev_off = cl0; prev_len = clen;
            if (!r_has_null || BitValid(r_vbits, r)) {
                const uint32_t rl0 = r_offs[r], rlen = r_offs[r + 1u] - rl0;
                if (rlen == clen && (clen == 0u || std::memcmp(cp, r_bytes + rl0, clen) == 0)) code = 1u;
            }
            if (code == 0u) {
                if (clen == 0u) code = 2u;
                else { code = 3u; exc_bytes.append_raw(cp, clen); exc_offs.push_back(static_cast<uint32_t>(exc_bytes.size())); }
            }
        }
        sel[r >> 2u] |= static_cast<uint8_t>(code << ((r & 3u) * 2u));
    }
    if (!has_valid || exc_bytes.size() * 100ULL > fc.str_bytes.size() * 72ULL) return false;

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
        ein.row_count = num_exc;
        ein.bytes_len = static_cast<uint32_t>(exc_bytes.size());
        EncodeVarcharRgFastCpu(ein, TENZZA_TZDB_OUTER_PREF_NONE, exc_inner, exc_desc, nullptr);
    }

    TzdbInnerVarcharRefMaskHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = rg_rows; hdr.ref_col_idx = ref_idx;
    hdr.num_exceptions = num_exc;
    hdr.exc_inner_bytes = static_cast<uint32_t>(exc_inner.size());
    hdr.total_raw_bytes = static_cast<uint32_t>(fc.str_bytes.size());
    hdr.exc_inner_codec = exc_desc.inner_codec;
    hdr.exc_val_mode = exc_desc.validity_mode;

    const uint32_t total = static_cast<uint32_t>(sizeof(hdr)) + sel_padded + hdr.exc_inner_bytes;
    RawPodBuf<uint8_t> &inner = tl.inner_buf;
    inner.resize_uninit(total);
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + sizeof(hdr), sel.data(), sel_padded);
    if (!exc_inner.empty()) std::memcpy(inner.data() + sizeof(hdr) + sel_padded, exc_inner.data(), exc_inner.size());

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
    if ((ascii_or & 0x8080808080808080ULL) == 0ULL) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    if (is_sorted_asc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_ASC;
    if (is_sorted_desc) out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_SORTED_DESC;
    const uint64_t valid_count = static_cast<uint64_t>(rg_rows) - null_count;
    if (valid_count == 1ULL || is_strict_asc || is_strict_desc) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE;
        out_desc.zone_map.distinct_count = valid_count;
    } else {
        out_desc.zone_map.distinct_count = std::min<uint64_t>(valid_count, num_valid_runs);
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
    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes, out_desc.outer_codec);
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    if (out_subpage) InitWholeRgSubPageEntry(rg_rows, out_desc.compressed_bytes, TZDB_INNER_VARCHAR_REF_MASK, *out_subpage);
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
