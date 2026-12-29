// SPDX-License-Identifier: Apache-2.0
// Outer substream compressor and CPU fallback/fast fixed-width RG encoders for `.tzdb`.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {
namespace tzdb_detail {

// ============================================================================
// CPU Fallback Fixed Encoder (Exact ZoneMap + Bloom64 Match With GPU Encoders)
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

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool has_valid = false;
    bool all_same = true;
    uint8_t first_val_bytes[16];
    std::memset(first_val_bytes, 0, sizeof(first_val_bytes));

    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max();
    uint64_t max_u64 = 0ULL;
    double min_f64 = std::numeric_limits<double>::infinity();
    double max_f64 = -std::numeric_limits<double>::infinity();
    bool has_float_mm = false;
    bool hugeint_fits_i64 = (eb == 16u);
    uint64_t sum_lo = 0ULL;
    int64_t sum_hi = 0LL;
    double sum_f64 = 0.0;
    bool float_non_finite = false;
    uint32_t min_count = 0u;
    uint32_t max_count = 0u;
    bool has_num_mm = false;

    for (uint32_t r = 0u; r < in.row_count; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        if (!valid) {
            ++null_count;
            continue;
        }
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        if (!has_valid) {
            std::memcpy(first_val_bytes, vp, eb);
            has_valid = true;
        } else if (all_same && std::memcmp(first_val_bytes, vp, eb) != 0) {
            all_same = false;
        }

        if (eb == 16u) {
            const uint64_t h = tzdb_hash_bytes64(vp, 16u);
            bloom = tzdb_bloom64_add_hash(bloom, h);
            uint64_t lo = 0ULL;
            int64_t hi = 0;
            std::memcpy(&lo, vp, 8u);
            std::memcpy(&hi, vp + 8u, 8u);
            const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
            if (hi != expected_hi) {
                hugeint_fits_i64 = false;
            } else if (hugeint_fits_i64) {
                const int64_t sv = static_cast<int64_t>(lo);
                if (sv < min_i64) min_i64 = sv;
                if (sv > max_i64) max_i64 = sv;
            }
        } else {
            const uint64_t raw_u64 = LoadFixedRawU64Host(data, eb, r, is_signed_int);
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_mix64(raw_u64));
            if (in.is_floating != 0u) {
                double dv = 0.0;
                if (eb == 4u) {
                    float fv = 0.0f;
                    std::memcpy(&fv, vp, 4u);
                    dv = static_cast<double>(fv);
                } else {
                    std::memcpy(&dv, vp, 8u);
                }
                if (!std::isfinite(dv)) {
                    float_non_finite = true;
                } else {
                    sum_f64 += dv;
                }
                if (!std::isnan(dv)) {
                    if (!has_float_mm) {
                        min_f64 = dv;
                        max_f64 = dv;
                        min_count = 1u;
                        max_count = 1u;
                        has_float_mm = true;
                    } else {
                        if (dv < min_f64) {
                            min_f64 = dv;
                            min_count = 1u;
                        } else if (dv == min_f64) {
                            ++min_count;
                        }
                        if (dv > max_f64) {
                            max_f64 = dv;
                            max_count = 1u;
                        } else if (dv == max_f64) {
                            ++max_count;
                        }
                    }
                }
            } else if (is_signed_int) {
                const int64_t sv = static_cast<int64_t>(raw_u64);
                AddSignedTo128(sum_lo, sum_hi, sv);
                if (!has_num_mm) {
                    min_i64 = sv;
                    max_i64 = sv;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else {
                    if (sv < min_i64) {
                        min_i64 = sv;
                        min_count = 1u;
                    } else if (sv == min_i64) {
                        ++min_count;
                    }
                    if (sv > max_i64) {
                        max_i64 = sv;
                        max_count = 1u;
                    } else if (sv == max_i64) {
                        ++max_count;
                    }
                }
            } else {
                AddUnsignedTo128(sum_lo, sum_hi, raw_u64);
                if (!has_num_mm) {
                    min_u64 = raw_u64;
                    max_u64 = raw_u64;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else {
                    if (raw_u64 < min_u64) {
                        min_u64 = raw_u64;
                        min_count = 1u;
                    } else if (raw_u64 == min_u64) {
                        ++min_count;
                    }
                    if (raw_u64 > max_u64) {
                        max_u64 = raw_u64;
                        max_count = 1u;
                    } else if (raw_u64 == max_u64) {
                        ++max_count;
                    }
                }
            }
        }
    }

    if (out_agg) {
        if (eb <= 8u) {
            if (in.is_floating != 0u) {
                if (!float_non_finite) {
                    std::memcpy(&out_agg->sum_lo, &sum_f64, 8u);
                    out_agg->sum_hi = 0LL;
                    out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64);
                }
                if (has_float_mm || !has_valid) {
                    out_agg->min_count = min_count;
                    out_agg->max_count = max_count;
                    out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
                }
            } else {
                out_agg->sum_lo = sum_lo;
                out_agg->sum_hi = sum_hi;
                out_agg->min_count = min_count;
                out_agg->max_count = max_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        }
    }

    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (!has_valid && in.row_count > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        if (out_subpage) {
            InitWholeRgSubPageEntry(in.row_count, 0u, TZDB_INNER_CONSTANT, *out_subpage);
        }
        return;
    }

    if (has_valid) {
        if (in.is_floating != 0u) {
            out_desc.zone_map.is_floating = 1u;
            if (has_float_mm) {
                out_desc.zone_map.has_min_max = 1u;
                out_desc.zone_map.min_f64 = min_f64;
                out_desc.zone_map.max_f64 = max_f64;
            }
        } else if (eb == 16u) {
            if (hugeint_fits_i64) {
                out_desc.zone_map.has_min_max = 1u;
                out_desc.zone_map.min_i64 = min_i64;
                out_desc.zone_map.max_i64 = max_i64;
            }
        } else if (is_signed_int) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = min_i64;
            out_desc.zone_map.max_i64 = max_i64;
        } else {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.is_unsigned = 1u;
            std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u);
            std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u);
        }
    }

    const bool need_vbits = (null_count > 0ULL);
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;

    if (has_valid && all_same && in.row_count > 0u) {
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), first_val_bytes, eb);
        if (need_vbits) {
            std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
    } else {
        out_desc.inner_codec = TZDB_INNER_RAW_FIXED;
        TzdbInnerRawFixedHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = in.row_count;
        hdr.elem_bytes = eb;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + in.row_count * eb;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
        if (in.row_count > 0u) {
            std::memcpy(out_bytes.data() + sizeof(hdr), data, static_cast<size_t>(in.row_count) * eb);
        }
        if (need_vbits) {
            std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
    }
    out_desc.uncompressed_bytes = static_cast<uint32_t>(out_bytes.size());
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    if (out_subpage) {
        if (emit_subpage_index) {
            BuildTzdbSubPageEntryForUncompressedInner(
                out_desc, out_bytes.empty() ? nullptr : out_bytes.data(),
                out_desc.uncompressed_bytes, *out_subpage);
        } else {
            InitWholeRgSubPageEntry(in.row_count, out_desc.compressed_bytes, out_desc.inner_codec,
                                    *out_subpage);
        }
    }
}

// ============================================================================
// Fast General CPU Inner + 64 KiB Substream Zstd/LZ4 Outer Fixed Encoders
// ============================================================================

namespace {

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
    if (distinct >= 216u && sum_sq < 1680u && match4 == 0u) return -1;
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

} // namespace

void CompressOuterSubstreamsCpu(const uint8_t *inner, uint32_t inner_len,
                                const std::vector<uint32_t> &substream_ends,
                                uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                uint8_t &out_outer_codec) {
    out_outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    if (inner_len == 0u) {
        out_bytes.clear();
        return;
    }
    if (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE || inner_len < 512u) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    const bool use_zstd = (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_AUTO ||
                           outer_codec_pref == TENZZA_TZDB_OUTER_PREF_ZSTD);
    const uint8_t target_codec =
        use_zstd ? static_cast<uint8_t>(TENZZA_CODEC_ZSTD) : static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);

    // Split each substream into <= max_blk_bytes: large Zstd chunks (>= 256 KiB) use 512 KiB
    // blocks with windowLog=19 (dedicated CCtx) for strong cross-string LZ77 dictionary sharing,
    // while smaller blocks (<= 128 KiB) stay L2-cache-hot with windowLog=17 (dedicated small CCtx,
    // eliminating per-chunk ZSTD_CCtx hash-table resets/reallocations!).
    constexpr uint32_t kTzdbZstdBlockBytes = 524288u; // 512 KiB (matches windowLog=19)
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
        const int base_lvl = GetTzdbZstdLevel();
        if (large_zstd) {
            cctx_large = tl.EnsureCCtx(base_lvl, 19);
        }
        cctx_small = tl.EnsureSmallCCtx(base_lvl < 1 ? base_lvl : 1);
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
            if (rlen >= 65536u) {
                // Fast ~100-200 ns 2x512-byte entropy & 4-byte-repeat classifier skips the 4 KiB
                // ZSTD_compress2 probe on both clearly compressible (~85%) and maximally uniform
                // random (~13%) blocks; falls back to probe_cctx only on rare borderline blocks.
                const int cls = FastBlockCompressibilityClass(src_p, rlen);
                if (cls < 0) {
                    return false;
                }
                if (cls == 0 && probe_cctx) {
                    constexpr uint32_t kProbeBytes = 4096u;
                    const size_t p1 = duckdb_zstd::ZSTD_compress2(
                        probe_cctx, scratch.data(), scratch.size(), src_p, kProbeBytes);
                    if (duckdb_zstd::ZSTD_isError(p1) || p1 * 100u > kProbeBytes * 97u) {
                        const uint8_t *mid_p = src_p + (rlen >> 1u) - (kProbeBytes >> 1u);
                        const size_t p2 = duckdb_zstd::ZSTD_compress2(
                            probe_cctx, scratch.data(), scratch.size(), mid_p, kProbeBytes);
                        if (duckdb_zstd::ZSTD_isError(p2) || p2 * 100u > kProbeBytes * 97u) {
                            return false;
                        }
                    }
                }
            }
            const size_t zrc = duckdb_zstd::ZSTD_compress2(cctx, dst_p, dst_cap, src_p, rlen);
            if (!duckdb_zstd::ZSTD_isError(zrc) && zrc + 16u < static_cast<size_t>(rlen) &&
                zrc * 100u <= static_cast<size_t>(rlen) * 92u) {
                out_clen = static_cast<uint32_t>(zrc);
                out_codec = target_codec;
                return true;
            }
            return false;
        }
        if (!use_zstd) {
            const int lrc = duckdb_lz4::LZ4_compress_default(
                reinterpret_cast<const char *>(src_p), reinterpret_cast<char *>(dst_p),
                static_cast<int>(rlen), static_cast<int>(dst_cap));
            if (lrc > 0 && static_cast<uint32_t>(lrc) + 16u < rlen &&
                static_cast<size_t>(lrc) * 100u <= static_cast<size_t>(rlen) * 92u) {
                out_clen = static_cast<uint32_t>(lrc);
                out_codec = target_codec;
                return true;
            }
        }
        return false;
    };

    // Fast 1-block path (most numeric & small VARCHAR chunks): skip intermediate `payload` buffer!
    if (num_blocks == 1u) {
        const uint32_t off = ranges[0].first;
        const uint32_t rlen = ranges[0].second;
        uint32_t clen = rlen;
        uint8_t bcodec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        const bool ok = try_compress_block(inner + off, rlen, scratch.data(), scratch.size(), clen,
                                           bcodec);
        const size_t framed_total = hdr_total + static_cast<size_t>(clen);
        if (!ok || framed_total + 32u >= inner_len ||
            framed_total * 100u > static_cast<size_t>(inner_len) * 90u) {
            out_bytes.assign(inner, inner + inner_len);
            return;
        }
        TzdbOuterFrameHeader fhdr;
        std::memset(&fhdr, 0, sizeof(fhdr));
        fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
        fhdr.num_blocks = 1u;
        fhdr.uncompressed_bytes = inner_len;
        fhdr.block_size = max_blk_bytes;

        TzdbOuterBlockDesc bd;
        std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = 0u;
        bd.compressed_bytes = clen;
        bd.uncompressed_bytes = rlen;
        bd.codec = bcodec;

        out_bytes.clear();
        out_bytes.reserve(framed_total);
        const uint8_t *fhdr_p = reinterpret_cast<const uint8_t *>(&fhdr);
        const uint8_t *bd_p = reinterpret_cast<const uint8_t *>(&bd);
        out_bytes.insert(out_bytes.end(), fhdr_p, fhdr_p + sizeof(fhdr));
        out_bytes.insert(out_bytes.end(), bd_p, bd_p + sizeof(bd));
        out_bytes.insert(out_bytes.end(), scratch.data(), scratch.data() + clen);
        out_outer_codec = target_codec;
        return;
    }

    // Multi-block path: compress directly into `tl.comp_payload` (zero scratch->payload memcpy!).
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
        framed_total * 100u > static_cast<size_t>(inner_len) * 90u) {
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

namespace {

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

// Fast typed zero-division single-pass scanner for non-null integer fixed columns (eliminates
// per-row switch(eb), memcmp, and r % sample_stride hardware divides across all fixed cols).
// When kComputeAgg == false (default), omits 128-bit sum and boundary-count tracking completely.
template <typename T, bool kSigned, bool kComputeAgg>
void ScanNonNullFixedTyped(const uint8_t *data, uint32_t n, uint32_t sample_stride,
                           uint8_t first_val_bytes[16], bool &has_valid, bool &all_same,
                           uint64_t &bloom, uint32_t &scale_mask, int64_t &min_i64,
                           int64_t &max_i64, uint64_t &min_u64, uint64_t &max_u64,
                           uint64_t &sum_lo, int64_t &sum_hi, uint32_t &min_count,
                           uint32_t &max_count, bool &has_num_mm, uint32_t &num_runs,
                           uint64_t &max_zz_delta, bool delta_ok, uint64_t sample_ht[2048],
                           uint8_t sample_used[2048], uint32_t &sample_seen,
                           uint32_t &sample_uniq) {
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
    uint32_t cur_run_len = 1u;
    uint32_t cur_scale = (sizeof(T) >= 4u) ? 0xFu : 0u;
    uint64_t cur_max_zz = 0ULL;
    T prev_t = first_t;
    uint64_t prev_raw = first_raw;
    const bool do_sample = (sizeof(T) >= 2u);
    uint32_t next_sample = 0u;

    for (uint32_t r = 0u; r < n; ++r) {
        const T v = vals[r];
        if (r > 0u) {
            if (v != prev_t) {
                ++cur_runs;
                cur_run_len = 1u;
                all_same = false;
            } else if (cur_run_len == 65535u) {
                // Cap individual RLE runs to <= 65535 so GPU u16 RLE run lengths never overflow.
                ++cur_runs;
                cur_run_len = 1u;
            } else {
                ++cur_run_len;
            }
        }
        const uint64_t raw =
            kSigned ? static_cast<uint64_t>(static_cast<int64_t>(v))
                    : static_cast<uint64_t>(v);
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

        if (sizeof(T) >= 4u && cur_scale != 0u && v != first_t) {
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
            if ((adiff & 1ULL) != 0ULL) {
                cur_scale = 0u;
            } else if ((cur_scale & 1u) != 0u && (adiff & 63ULL) == 0ULL &&
                       (adiff % 1000000ULL) == 0ULL) {
                // Divisible by 10^6 -> also divisible by 10^3, 10^2, 10.
            } else {
                cur_scale &= ~1u;
                if ((cur_scale & 2u) != 0u && (adiff & 7ULL) == 0ULL &&
                    (adiff % 1000ULL) == 0ULL) {
                    // Divisible by 10^3 -> also divisible by 10^2, 10.
                } else {
                    cur_scale &= ~2u;
                    if ((cur_scale & 4u) != 0u && (adiff & 3ULL) == 0ULL &&
                        (adiff % 100ULL) == 0ULL) {
                        // Divisible by 10^2 -> also divisible by 10.
                    } else {
                        cur_scale &= ~4u;
                        if ((adiff % 10ULL) != 0ULL) {
                            cur_scale = 0u;
                        }
                    }
                }
            }
        }

        if (kSigned) {
            const int64_t sv = static_cast<int64_t>(v);
            if (kComputeAgg) {
                AddSignedTo128(cur_sum_lo, cur_sum_hi, sv);
                if (sv < lo_s) {
                    lo_s = sv;
                    cur_min_cnt = 1u;
                } else if (sv == lo_s) {
                    ++cur_min_cnt;
                }
                if (sv > hi_s) {
                    hi_s = sv;
                    cur_max_cnt = 1u;
                } else if (sv == hi_s) {
                    ++cur_max_cnt;
                }
            } else {
                if (sv < lo_s) lo_s = sv;
                if (sv > hi_s) hi_s = sv;
            }
        } else {
            const uint64_t uv = static_cast<uint64_t>(v);
            if (kComputeAgg) {
                AddUnsignedTo128(cur_sum_lo, cur_sum_hi, uv);
                if (uv < lo_u) {
                    lo_u = uv;
                    cur_min_cnt = 1u;
                } else if (uv == lo_u) {
                    ++cur_min_cnt;
                }
                if (uv > hi_u) {
                    hi_u = uv;
                    cur_max_cnt = 1u;
                } else if (uv == hi_u) {
                    ++cur_max_cnt;
                }
            } else {
                if (uv < lo_u) lo_u = uv;
                if (uv > hi_u) hi_u = uv;
            }
        }

        if (sizeof(T) >= 2u && delta_ok && r > 0u) {
            const int64_t d = static_cast<int64_t>(raw - prev_raw);
            const uint64_t zz =
                (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
            if (zz > cur_max_zz) cur_max_zz = zz;
        }
        prev_t = v;
        prev_raw = raw;

        if (do_sample && r == next_sample && sample_seen < 1024u) {
            next_sample += sample_stride;
            ++sample_seen;
            uint32_t slot = static_cast<uint32_t>(tzdb_mix64(raw)) & 2047u;
            for (uint32_t p = 0u; p < 64u; ++p) {
                if (!sample_used[slot]) {
                    sample_used[slot] = 1u;
                    sample_ht[slot] = raw;
                    ++sample_uniq;
                    break;
                }
                if (sample_ht[slot] == raw) break;
                slot = (slot + 1u) & 2047u;
            }
        }
    }

    bloom = cur_bloom;
    scale_mask = cur_scale;
    min_i64 = lo_s;
    max_i64 = hi_s;
    min_u64 = lo_u;
    max_u64 = hi_u;
    sum_lo = cur_sum_lo;
    sum_hi = cur_sum_hi;
    min_count = cur_min_cnt;
    max_count = cur_max_cnt;
    num_runs = cur_runs;
    max_zz_delta = cur_max_zz;
}

} // namespace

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

    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max();
    uint64_t max_u64 = 0ULL;
    double min_f64 = std::numeric_limits<double>::infinity();
    double max_f64 = -std::numeric_limits<double>::infinity();
    bool has_float_mm = false;
    bool hugeint_fits_i64 = (eb == 16u);
    uint64_t sum_lo = 0ULL;
    int64_t sum_hi = 0LL;
    double sum_f64 = 0.0;
    bool float_non_finite = false;
    uint32_t min_count = 0u;
    uint32_t max_count = 0u;
    bool has_num_mm = false;

    // General power-of-10 GCD scaling detection for 4B/8B integer & timestamp columns
    // (e.g. microsecond/millisecond timestamps, scaled integer units).
    uint32_t scale_mask = ((eb == 4u || eb == 8u) && in.is_floating == 0u) ? 0xFu : 0u;
    uint64_t first_valid_raw = 0ULL;

    uint32_t num_runs = (n > 0u) ? 1u : 0u;
    uint64_t prev_raw = 0ULL;
    uint64_t max_zz_delta = 0ULL;
    bool delta_ok = (eb >= 2u && eb <= 8u && in.is_floating == 0u && in.has_null == 0u && n > 1u);

    // ~1% lightweight sample hash set (2048 slots) for BtrBlocks-style dict cardinality estimate.
    uint64_t sample_ht[2048];
    uint8_t sample_used[2048];
    if (eb >= 2u && in.is_floating == 0u) {
        std::memset(sample_used, 0, sizeof(sample_used));
    }
    const uint32_t sample_stride = (n >= 1024u) ? (n / 1024u) : 1u;
    uint32_t sample_seen = 0u;
    uint32_t sample_uniq = 0u;

    const bool want_agg = (out_agg != nullptr);
    if (in.has_null == 0u && in.is_floating == 0u &&
        (eb == 1u || eb == 2u || eb == 4u || eb == 8u)) {
#define TENZZA_DISPATCH_SCAN_TYPED(T, SGN)                                                      \
    do {                                                                                      \
        if (want_agg) {                                                                       \
            ScanNonNullFixedTyped<T, SGN, true>(                                              \
                data, n, sample_stride, first_val_bytes, has_valid, all_same, bloom,          \
                scale_mask, min_i64, max_i64, min_u64, max_u64, sum_lo, sum_hi, min_count,    \
                max_count, has_num_mm, num_runs, max_zz_delta, delta_ok, sample_ht,           \
                sample_used, sample_seen, sample_uniq);                                       \
        } else {                                                                              \
            ScanNonNullFixedTyped<T, SGN, false>(                                             \
                data, n, sample_stride, first_val_bytes, has_valid, all_same, bloom,          \
                scale_mask, min_i64, max_i64, min_u64, max_u64, sum_lo, sum_hi, min_count,    \
                max_count, has_num_mm, num_runs, max_zz_delta, delta_ok, sample_ht,           \
                sample_used, sample_seen, sample_uniq);                                       \
        }                                                                                     \
    } while (0)
        if (eb == 1u) {
            if (is_signed_int) {
                TENZZA_DISPATCH_SCAN_TYPED(int8_t, true);
            } else {
                TENZZA_DISPATCH_SCAN_TYPED(uint8_t, false);
            }
        } else if (eb == 2u) {
            if (is_signed_int) {
                TENZZA_DISPATCH_SCAN_TYPED(int16_t, true);
            } else {
                TENZZA_DISPATCH_SCAN_TYPED(uint16_t, false);
            }
        } else if (eb == 4u) {
            if (is_signed_int) {
                TENZZA_DISPATCH_SCAN_TYPED(int32_t, true);
            } else {
                TENZZA_DISPATCH_SCAN_TYPED(uint32_t, false);
            }
        } else {
            if (is_signed_int) {
                TENZZA_DISPATCH_SCAN_TYPED(int64_t, true);
            } else {
                TENZZA_DISPATCH_SCAN_TYPED(uint64_t, false);
            }
        }
#undef TENZZA_DISPATCH_SCAN_TYPED
    } else {
    uint32_t next_sample = 0u;
    uint32_t cur_run_len = 1u;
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
    for (uint32_t r = 0u; r < n; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        if (r > 0u) {
            if (std::memcmp(vp, vp - eb, eb) != 0 || cur_run_len == 65535u) {
                ++num_runs;
                cur_run_len = 1u;
            } else {
                ++cur_run_len;
            }
        }
        if (!valid) {
            ++null_count;
            continue;
        }
        const bool was_first = !has_valid;
        if (was_first) {
            std::memcpy(first_val_bytes, vp, eb);
            has_valid = true;
        } else if (all_same && std::memcmp(first_val_bytes, vp, eb) != 0) {
            all_same = false;
        }

        if (eb == 16u) {
            if (!bloom_sat) {
                add_bloom_hash(tzdb_hash_bytes64(vp, 16u));
            }
            uint64_t lo = 0ULL;
            int64_t hi = 0;
            std::memcpy(&lo, vp, 8u);
            std::memcpy(&hi, vp + 8u, 8u);
            const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
            if (hi != expected_hi) {
                hugeint_fits_i64 = false;
            } else if (hugeint_fits_i64) {
                const int64_t sv = static_cast<int64_t>(lo);
                if (sv < min_i64) min_i64 = sv;
                if (sv > max_i64) max_i64 = sv;
            }
        } else if (in.is_floating != 0u) {
            double dv = 0.0;
            if (eb == 4u) {
                float fv = 0.0f;
                std::memcpy(&fv, vp, 4u);
                dv = static_cast<double>(fv);
            } else {
                std::memcpy(&dv, vp, 8u);
            }
            if (want_agg) {
                if (!std::isfinite(dv)) {
                    float_non_finite = true;
                } else {
                    sum_f64 += dv;
                }
            }
            if (!std::isnan(dv)) {
                if (!has_float_mm) {
                    min_f64 = dv;
                    max_f64 = dv;
                    min_count = 1u;
                    max_count = 1u;
                    has_float_mm = true;
                } else if (want_agg) {
                    if (dv < min_f64) {
                        min_f64 = dv;
                        min_count = 1u;
                    } else if (dv == min_f64) {
                        ++min_count;
                    }
                    if (dv > max_f64) {
                        max_f64 = dv;
                        max_count = 1u;
                    } else if (dv == max_f64) {
                        ++max_count;
                    }
                } else {
                    if (dv < min_f64) min_f64 = dv;
                    if (dv > max_f64) max_f64 = dv;
                }
            }
            if (!bloom_sat) {
                uint64_t bits = 0ULL;
                std::memcpy(&bits, vp, eb);
                add_bloom_hash(tzdb_mix64(bits));
            }
        } else {
            const uint64_t raw = LoadFixedU64Cpu(vp, eb, is_signed_int);
            if (!bloom_sat) {
                add_bloom_hash(tzdb_mix64(raw));
            }
            if (was_first) {
                first_valid_raw = raw;
            } else if (scale_mask != 0u && raw != first_valid_raw) {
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
                if ((adiff % 10ULL) != 0ULL) {
                    scale_mask = 0u;
                } else {
                    if ((scale_mask & 1u) != 0u && (adiff % 1000000ULL) != 0ULL) scale_mask &= ~1u;
                    if ((scale_mask & 2u) != 0u && (adiff % 1000ULL) != 0ULL) scale_mask &= ~2u;
                    if ((scale_mask & 4u) != 0u && (adiff % 100ULL) != 0ULL) scale_mask &= ~4u;
                }
            }
            if (is_signed_int) {
                const int64_t sv = static_cast<int64_t>(raw);
                if (want_agg) AddSignedTo128(sum_lo, sum_hi, sv);
                if (!has_num_mm) {
                    min_i64 = sv;
                    max_i64 = sv;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else if (want_agg) {
                    if (sv < min_i64) {
                        min_i64 = sv;
                        min_count = 1u;
                    } else if (sv == min_i64) {
                        ++min_count;
                    }
                    if (sv > max_i64) {
                        max_i64 = sv;
                        max_count = 1u;
                    } else if (sv == max_i64) {
                        ++max_count;
                    }
                } else {
                    if (sv < min_i64) min_i64 = sv;
                    if (sv > max_i64) max_i64 = sv;
                }
            } else {
                if (want_agg) AddUnsignedTo128(sum_lo, sum_hi, raw);
                if (!has_num_mm) {
                    min_u64 = raw;
                    max_u64 = raw;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else if (want_agg) {
                    if (raw < min_u64) {
                        min_u64 = raw;
                        min_count = 1u;
                    } else if (raw == min_u64) {
                        ++min_count;
                    }
                    if (raw > max_u64) {
                        max_u64 = raw;
                        max_count = 1u;
                    } else if (raw == max_u64) {
                        ++max_count;
                    }
                } else {
                    if (raw < min_u64) min_u64 = raw;
                    if (raw > max_u64) max_u64 = raw;
                }
            }
            if (delta_ok) {
                if (r > 0u) {
                    const int64_t d = static_cast<int64_t>(raw - prev_raw);
                    const uint64_t zz =
                        (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
                    if (zz > max_zz_delta) max_zz_delta = zz;
                }
                prev_raw = raw;
            }
            if (r == next_sample && sample_seen < 1024u) {
                next_sample += sample_stride;
                ++sample_seen;
                uint32_t slot = static_cast<uint32_t>(tzdb_mix64(raw)) & 2047u;
                for (uint32_t p = 0u; p < 64u; ++p) {
                    if (!sample_used[slot]) {
                        sample_used[slot] = 1u;
                        sample_ht[slot] = raw;
                        ++sample_uniq;
                        break;
                    }
                    if (sample_ht[slot] == raw) break;
                    slot = (slot + 1u) & 2047u;
                }
            }
        }
    }
    }

    if (out_agg) {
        if (eb <= 8u) {
            if (in.is_floating != 0u) {
                if (!float_non_finite) {
                    std::memcpy(&out_agg->sum_lo, &sum_f64, 8u);
                    out_agg->sum_hi = 0LL;
                    out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64);
                }
                if (has_float_mm || !has_valid) {
                    out_agg->min_count = min_count;
                    out_agg->max_count = max_count;
                    out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
                }
            } else {
                out_agg->sum_lo = sum_lo;
                out_agg->sum_hi = sum_hi;
                out_agg->min_count = min_count;
                out_agg->max_count = max_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        }
    }

    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (eb == 16u) {
        if (has_valid && hugeint_fits_i64) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = min_i64;
            out_desc.zone_map.max_i64 = max_i64;
        }
    } else if (in.is_floating != 0u) {
        if (has_float_mm) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.is_floating = 1u;
            out_desc.zone_map.min_f64 = min_f64;
            out_desc.zone_map.max_f64 = max_f64;
        }
    } else if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        if (is_signed_int) {
            out_desc.zone_map.min_i64 = min_i64;
            out_desc.zone_map.max_i64 = max_i64;
        } else {
            out_desc.zone_map.is_unsigned = 1u;
            std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u);
            std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u);
        }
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

    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    RawPodBuf<uint8_t> &inner = tl.inner_buf;
    std::vector<uint32_t> sub_ends;

    if (has_valid && all_same && n > 0u) {
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), first_val_bytes, eb);
        if (need_vbits) {
            std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits,
                        vbytes);
        }
        out_desc.uncompressed_bytes = total;
        out_desc.compressed_bytes = total;
        if (out_subpage) {
            InitWholeRgSubPageEntry(n, total, TZDB_INNER_CONSTANT, *out_subpage);
        }
        return;
    }

    // 1. General cost-based RLE when run payload saves >= 30% over flat width (enables both
    //    smaller disk/VRAM footprint and O(num_runs) GPU RLE run-weight execution).
    if (n > 0u &&
        static_cast<uint64_t>(num_runs) * static_cast<uint64_t>(eb + 4u) * 10ULL <=
            static_cast<uint64_t>(n) * static_cast<uint64_t>(eb) * 7ULL) {
        out_desc.inner_codec = TZDB_INNER_RLE;
        TzdbInnerRleHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_runs = num_runs;
        hdr.elem_bytes = eb;
        hdr.num_rows = n;
        const uint32_t vals_padded = tzdb_align_up_u32(num_runs * eb, 4u);
        const uint32_t lens_bytes = num_runs * 4u;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + vals_padded + lens_bytes;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (vals_padded > num_runs * eb) {
            std::memset(inner.data() + sizeof(hdr) + num_runs * eb, 0, vals_padded - num_runs * eb);
        }
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0, tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        uint8_t *rv = inner.data() + sizeof(hdr);
        uint32_t *rl = reinterpret_cast<uint32_t *>(rv + vals_padded);
        if (eb == 1u) {
            uint32_t run_i = 0u, run_start = 0u;
            uint8_t cur_v = data[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (data[r] != cur_v || (r - run_start) == 65535u) {
                    rv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = data[r];
                }
            }
            rv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else if (eb == 2u) {
            const uint16_t *sv = reinterpret_cast<const uint16_t *>(data);
            uint16_t *dv = reinterpret_cast<uint16_t *>(rv);
            uint32_t run_i = 0u, run_start = 0u;
            uint16_t cur_v = sv[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (sv[r] != cur_v || (r - run_start) == 65535u) {
                    dv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = sv[r];
                }
            }
            dv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else if (eb == 4u) {
            const uint32_t *sv = reinterpret_cast<const uint32_t *>(data);
            uint32_t *dv = reinterpret_cast<uint32_t *>(rv);
            uint32_t run_i = 0u, run_start = 0u;
            uint32_t cur_v = sv[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (sv[r] != cur_v || (r - run_start) == 65535u) {
                    dv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = sv[r];
                }
            }
            dv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else if (eb == 8u) {
            const uint64_t *sv = reinterpret_cast<const uint64_t *>(data);
            uint64_t *dv = reinterpret_cast<uint64_t *>(rv);
            uint32_t run_i = 0u, run_start = 0u;
            uint64_t cur_v = sv[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (sv[r] != cur_v || (r - run_start) == 65535u) {
                    dv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = sv[r];
                }
            }
            dv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else {
            uint32_t run_i = 0u;
            uint32_t run_start = 0u;
            for (uint32_t r = 1u; r <= n; ++r) {
                if (r == n || (r - run_start) == 65535u ||
                    std::memcmp(data + static_cast<size_t>(r) * eb,
                                data + static_cast<size_t>(run_start) * eb, eb) != 0) {
                    std::memcpy(rv + static_cast<size_t>(run_i) * eb,
                                data + static_cast<size_t>(run_start) * eb, eb);
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                }
            }
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + vals_padded);
        sub_ends.push_back(total);
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                   out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        if (out_subpage) {
            InitWholeRgSubPageEntry(n, out_desc.compressed_bytes, TZDB_INNER_RLE, *out_subpage);
        }
        return;
    }

    // 2. General integer codecs (FOR_BP, DICT_BYTE_SPLIT up to 64K, scaled/unscaled BYTE_SPLIT)
    if (eb <= 8u && in.is_floating == 0u && n > 0u) {
        const uint64_t base_u = is_signed_int ? static_cast<uint64_t>(min_i64) : min_u64;
        const uint64_t range_u =
            is_signed_int ? (static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64))
                          : (max_u64 - min_u64);
        const uint32_t for_bits = tzdb_bits_required_u64(range_u);
        const uint32_t for_bytes = ActiveBytesForMaxU64(range_u, eb);

        uint64_t scale_factor = 1ULL;
        if ((scale_mask & 1u) != 0u) scale_factor = 1000000ULL;
        else if ((scale_mask & 2u) != 0u) scale_factor = 1000ULL;
        else if ((scale_mask & 4u) != 0u) scale_factor = 100ULL;
        else if ((scale_mask & 8u) != 0u) scale_factor = 10ULL;

        const uint64_t scaled_range_u =
            (scale_factor > 1ULL) ? (range_u / scale_factor) : range_u;
        const uint32_t eff_for_bytes = ActiveBytesForMaxU64(scaled_range_u, eb);
        const bool use_scale = (scale_factor > 1ULL && eff_for_bytes < for_bytes);
        const uint64_t chosen_scale = use_scale ? scale_factor : 1ULL;

        // 2a. Narrow bit-widths (<= 6 bits) or 1-byte columns -> compact FOR_BP.
        if (eb == 1u || for_bits <= 6u) {
            out_desc.inner_codec = TZDB_INNER_FOR_BP;
            TzdbInnerForBpHeader hdr;
            std::memset(&hdr, 0, sizeof(hdr));
            std::memcpy(&hdr.base_val, &base_u, 8u);
            hdr.bit_width = for_bits;
            hdr.num_rows = n;
            hdr.elem_bytes = eb;
            hdr.flags = is_signed_int ? 0u : 1u;
            const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, for_bits);
            const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
            const uint32_t total =
                need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
            inner.resize(total);
            if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
                std::memset(inner.data() + data_bytes, 0,
                            tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
            }
            std::memcpy(inner.data(), &hdr, sizeof(hdr));
            if (for_bits > 0u) {
                tl.fixed_deltas.resize(n);
                uint64_t *deltas = tl.fixed_deltas.data();
                for (uint32_t r = 0u; r < n; ++r) {
                    if (!need_vbits || BitValid(in.valid_bits, r)) {
                        const uint64_t v =
                            LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                        deltas[r] = v - base_u;
                    } else {
                        deltas[r] = 0ULL;
                    }
                }
                PackForBitsU64(deltas, n, for_bits, inner.data() + sizeof(hdr));
            }
            if (need_vbits) {
                std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits,
                            vbytes);
            }
            sub_ends.push_back(total);
            out_desc.uncompressed_bytes = total;
            CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                                   out_desc, emit_subpage_index, out_bytes,
                                                   out_desc.outer_codec, out_subpage);
            out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
            return;
        }

        // 2b. High-skew columns -> DICT_BYTE_SPLIT up to exact mathematical cost ceiling:
        //     `100 * (nd * eb + cbytes * n) < 90 * eff_for_bytes * n`.
        //     Since `sample_uniq <= nd` strictly, we skip impossible candidates up-front with 0%
        //     ratio loss, abort immediately if `nd > max_win_nd`, and size the generation-stamped
        //     hash table to fit L1/L2 cache instead of always scattering across 2.5 MiB L3!
        uint32_t max_win_nd = 0u;
        if (eff_for_bytes == 2u) {
            const uint64_t num = static_cast<uint64_t>(n) * 80ULL;
            const uint64_t lim = (num > 0ULL) ? ((num - 1ULL) / (100ULL * eb)) : 0ULL;
            max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(256ULL, lim));
        } else if (eff_for_bytes >= 3u) {
            const uint64_t coeff = static_cast<uint64_t>(eff_for_bytes) * 90ULL - 200ULL;
            const uint64_t num = static_cast<uint64_t>(n) * coeff;
            const uint64_t lim = (num > 0ULL) ? ((num - 1ULL) / (100ULL * eb)) : 0ULL;
            max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(65536ULL, lim));
            if (max_win_nd < 256u) {
                const uint64_t num1 =
                    static_cast<uint64_t>(n) * (static_cast<uint64_t>(eff_for_bytes) * 90ULL - 100ULL);
                const uint64_t lim1 = (num1 > 0ULL) ? ((num1 - 1ULL) / (100ULL * eb)) : 0ULL;
                max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(256ULL, lim1));
            }
        }
        const bool try_dict =
            (max_win_nd > 0u && sample_seen > 0u && sample_uniq <= max_win_nd &&
             sample_uniq * 10u < sample_seen * 9u);
        if (try_dict) {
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

            auto rehash_fixed_ht = [&](uint32_t new_cap) {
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
                uint64_t v = base_u;
                if (!need_vbits || BitValid(in.valid_bits, r)) {
                    if (eb == 4u) {
                        if (is_signed_int) {
                            v = static_cast<uint64_t>(
                                static_cast<int64_t>(reinterpret_cast<const int32_t *>(data)[r]));
                        } else {
                            v = static_cast<uint64_t>(reinterpret_cast<const uint32_t *>(data)[r]);
                        }
                    } else if (eb == 8u) {
                        v = reinterpret_cast<const uint64_t *>(data)[r];
                    } else if (eb == 2u) {
                        if (is_signed_int) {
                            v = static_cast<uint64_t>(
                                static_cast<int64_t>(reinterpret_cast<const int16_t *>(data)[r]));
                        } else {
                            v = static_cast<uint64_t>(reinterpret_cast<const uint16_t *>(data)[r]);
                        }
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
                            rehash_fixed_ht(ncap);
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
            if (dict_ok && !dict_vals.empty()) {
                const uint32_t nd = static_cast<uint32_t>(dict_vals.size());
                const uint32_t cbytes_per_row = (nd <= 256u) ? 1u : 2u;
                const uint64_t dict_cost = static_cast<uint64_t>(nd) * eb +
                                           static_cast<uint64_t>(cbytes_per_row) * n;
                const uint64_t for_cost = static_cast<uint64_t>(eff_for_bytes) * n;
                if (dict_cost * 100ULL < for_cost * 90ULL) {
                    out_desc.inner_codec = TZDB_INNER_DICT_BYTE_SPLIT;
                    out_desc.zone_map.distinct_count = nd;
                    TzdbInnerDictBsHeader hdr;
                    std::memset(&hdr, 0, sizeof(hdr));
                    hdr.num_dict = nd;
                    hdr.elem_bytes = eb;
                    hdr.code_bytes = cbytes_per_row;
                    hdr.num_rows = n;
                    const uint32_t dict_padded = tzdb_align_up_u32(nd * eb, 8u);
                    const uint32_t code_total = cbytes_per_row * n;
                    const uint32_t data_bytes =
                        static_cast<uint32_t>(sizeof(hdr)) + dict_padded + code_total;
                    const uint32_t total =
                        need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
                    inner.resize(total);
                    if (dict_padded > nd * eb) {
                        std::memset(inner.data() + sizeof(hdr) + nd * eb, 0, dict_padded - nd * eb);
                    }
                    if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
                        std::memset(inner.data() + data_bytes, 0,
                                    tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
                    }
                    std::memcpy(inner.data(), &hdr, sizeof(hdr));
                    uint8_t *dv_out = inner.data() + sizeof(hdr);
                    for (uint32_t d = 0u; d < nd; ++d) {
                        std::memcpy(dv_out + static_cast<size_t>(d) * eb, &dict_vals[d], eb);
                    }
                    uint8_t *cp0 = dv_out + dict_padded;
                    if (cbytes_per_row == 1u) {
                        for (uint32_t r = 0u; r < n; ++r) cp0[r] = static_cast<uint8_t>(codes[r]);
                        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
                        sub_ends.push_back(total);
                    } else {
                        uint8_t *cp1 = cp0 + n;
                        for (uint32_t r = 0u; r < n; ++r) {
                            cp0[r] = static_cast<uint8_t>(codes[r] & 0xFFu);
                            cp1[r] = static_cast<uint8_t>((codes[r] >> 8u) & 0xFFu);
                        }
                        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
                        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded + n);
                        sub_ends.push_back(total);
                    }
                    if (need_vbits) {
                        std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u),
                                    in.valid_bits, vbytes);
                    }
                    out_desc.uncompressed_bytes = total;
                    CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends,
                                                           outer_codec_pref, out_desc,
                                                           emit_subpage_index, out_bytes,
                                                           out_desc.outer_codec, out_subpage);
                    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
                    return;
                }
            }
        }

        // 2c. ZigZag-Delta + Byte-Split (with optional GCD scaling) when adjacent deltas fit in
        //     fewer byte planes than FOR range.
        const bool scaled_delta_ok =
            delta_ok &&
            (!use_scale || range_u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
        uint64_t eff_max_zz = max_zz_delta;
        if (scaled_delta_ok && use_scale) {
            const uint64_t max_d_abs = (max_zz_delta + 1ULL) >> 1u;
            const uint64_t max_sd_abs = max_d_abs / chosen_scale;
            eff_max_zz = max_sd_abs << 1u;
        }
        const uint32_t zz_bytes =
            scaled_delta_ok ? ActiveBytesForMaxU64(eff_max_zz, eb) : eb;
        if (scaled_delta_ok && zz_bytes < eff_for_bytes) {
            out_desc.inner_codec = TZDB_INNER_BYTE_SPLIT;
            TzdbInnerByteSplitHeader hdr;
            std::memset(&hdr, 0, sizeof(hdr));
            hdr.base_val = LoadFixedU64Cpu(data, eb, is_signed_int);
            hdr.num_rows = n;
            hdr.elem_bytes = eb;
            hdr.active_bytes = zz_bytes;
            hdr.flags = TZDB_BS_FLAG_ZIGZAG_DELTA | (use_scale ? TZDB_BS_FLAG_SCALED : 0u);
            hdr.scale_factor = use_scale ? chosen_scale : 0ULL;
            const uint32_t pbytes = zz_bytes * n;
            const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
            inner.resize(data_bytes);
            std::memcpy(inner.data(), &hdr, sizeof(hdr));
            uint8_t *planes = inner.data() + sizeof(hdr);
            for (uint32_t b = 0u; b < zz_bytes; ++b) {
                planes[static_cast<size_t>(b) * n] = 0u;
            }
            uint64_t prev = hdr.base_val;
            const int64_t s_div = static_cast<int64_t>(chosen_scale);
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t cur =
                    LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                int64_t d = static_cast<int64_t>(cur - prev);
                if (use_scale) d /= s_div;
                const uint64_t zz =
                    (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
                for (uint32_t b = 0u; b < zz_bytes; ++b) {
                    planes[static_cast<size_t>(b) * n + r] =
                        static_cast<uint8_t>((zz >> (b * 8u)) & 0xFFu);
                }
                prev = cur;
            }
            for (uint32_t b = 0u; b < zz_bytes; ++b) {
                sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
            }
            out_desc.uncompressed_bytes = data_bytes;
            CompressOuterSubstreamsCpu(inner.data(), data_bytes, sub_ends, outer_codec_pref,
                                       out_bytes, out_desc.outer_codec);
            out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
            if (out_subpage) {
                InitWholeRgSubPageEntry(n, out_desc.compressed_bytes, TZDB_INNER_BYTE_SPLIT,
                                        *out_subpage);
            }
            return;
        }

        // 2d. General FOR + Byte-Split (with optional GCD scaling).
        out_desc.inner_codec = TZDB_INNER_BYTE_SPLIT;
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
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        uint8_t *planes = inner.data() + sizeof(hdr);
        if (use_scale) {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint64_t delta =
                    (!need_vbits || BitValid(in.valid_bits, r))
                        ? ((LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int) -
                            base_u) /
                           chosen_scale)
                        : 0ULL;
                for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                    planes[static_cast<size_t>(b) * n + r] =
                        static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                }
            }
        } else if (!need_vbits && (eb == 2u || eb == 4u || eb == 8u)) {
            // 64-row L1 stack-tiled transpose avoids 4 KiB set-aliasing stalls when n is a
            // multiple of 4096 (e.g. 122,880 = 30 * 4096) and enables sequential cache-line stores.
            uint8_t tile[8][64];
            if (eb == 4u) {
                if (is_signed_int) {
                    const int32_t *sv = reinterpret_cast<const int32_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta =
                                static_cast<uint64_t>(static_cast<int64_t>(sv[r0 + i])) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                } else {
                    const uint32_t *uv = reinterpret_cast<const uint32_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta = static_cast<uint64_t>(uv[r0 + i]) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                }
            } else if (eb == 8u) {
                const uint64_t *uv = reinterpret_cast<const uint64_t *>(data);
                for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                    const uint32_t take = std::min<uint32_t>(64u, n - r0);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint64_t delta = uv[r0 + i] - base_u;
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                        }
                    }
                    for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                        std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                    }
                }
            } else {
                if (is_signed_int) {
                    const int16_t *sv = reinterpret_cast<const int16_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta =
                                static_cast<uint64_t>(static_cast<int64_t>(sv[r0 + i])) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                } else {
                    const uint16_t *uv = reinterpret_cast<const uint16_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta = static_cast<uint64_t>(uv[r0 + i]) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                }
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint64_t delta =
                    (!need_vbits || BitValid(in.valid_bits, r))
                        ? (LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int) -
                           base_u)
                        : 0ULL;
                for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                    planes[static_cast<size_t>(b) * n + r] =
                        static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                }
            }
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
            sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
        }
        if (need_vbits) sub_ends.push_back(total);
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                               out_desc, emit_subpage_index, out_bytes,
                                               out_desc.outer_codec, out_subpage);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());

        // 2e. Wide incompressible 64-bit integers with exact span <= 62 bits -> exact-width FOR_BP
        //     (saves >= 2 bits/row vs 8-byte uncompressed BYTE_SPLIT; GPU & CPU support <= 64b).
        if (out_desc.outer_codec == TENZZA_CODEC_NONE && !use_scale && eb == 8u &&
            for_bits >= 33u && for_bits <= 62u && (eff_for_bytes * 8u - for_bits) >= 2u) {
            const uint32_t fpbytes = tzdb_bitpack_bytes_u64(n, for_bits);
            const uint32_t fdata_bytes =
                static_cast<uint32_t>(sizeof(TzdbInnerForBpHeader)) + fpbytes;
            const uint32_t ftotal =
                need_vbits ? (tzdb_align_up_u32(fdata_bytes, 8u) + vbytes) : fdata_bytes;
            if (ftotal < out_bytes.size()) {
                TzdbInnerForBpHeader fhdr;
                std::memset(&fhdr, 0, sizeof(fhdr));
                std::memcpy(&fhdr.base_val, &base_u, 8u);
                fhdr.bit_width = for_bits;
                fhdr.num_rows = n;
                fhdr.elem_bytes = eb;
                fhdr.flags = is_signed_int ? 0u : 1u;
                out_bytes.resize(ftotal);
                if (need_vbits && tzdb_align_up_u32(fdata_bytes, 8u) > fdata_bytes) {
                    std::memset(out_bytes.data() + fdata_bytes, 0,
                                tzdb_align_up_u32(fdata_bytes, 8u) - fdata_bytes);
                }
                std::memcpy(out_bytes.data(), &fhdr, sizeof(fhdr));
                tl.fixed_deltas.resize(n);
                uint64_t *deltas = tl.fixed_deltas.data();
                for (uint32_t r = 0u; r < n; ++r) {
                    if (!need_vbits || BitValid(in.valid_bits, r)) {
                        const uint64_t v =
                            LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                        deltas[r] = v - base_u;
                    } else {
                        deltas[r] = 0ULL;
                    }
                }
                PackForBitsU64(deltas, n, for_bits, out_bytes.data() + sizeof(fhdr));
                if (need_vbits) {
                    std::memcpy(out_bytes.data() + tzdb_align_up_u32(fdata_bytes, 8u),
                                in.valid_bits, vbytes);
                }
                out_desc.inner_codec = TZDB_INNER_FOR_BP;
                out_desc.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                out_desc.uncompressed_bytes = ftotal;
                out_desc.compressed_bytes = ftotal;
                if (out_subpage) {
                    if (emit_subpage_index) {
                        BuildTzdbSubPageEntryForUncompressedInner(out_desc, out_bytes.data(),
                                                                  ftotal, *out_subpage);
                    } else {
                        InitWholeRgSubPageEntry(n, ftotal, TZDB_INNER_FOR_BP, *out_subpage);
                    }
                }
            }
        }
        return;
    }

    // 3. Floats, Doubles, Hugeints -> General BYTE_STREAM_SPLIT + 128 KiB Zstd/LZ4.
    if (eb >= 2u && n > 0u) {
        out_desc.inner_codec = TZDB_INNER_BYTE_SPLIT;
        TzdbInnerByteSplitHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.base_val = 0ULL;
        hdr.num_rows = n;
        hdr.elem_bytes = eb;
        hdr.active_bytes = eb;
        hdr.flags = 0u;
        const uint32_t pbytes = eb * n;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        uint8_t *planes = inner.data() + sizeof(hdr);
        for (uint32_t r = 0u; r < n; ++r) {
            const uint8_t *vp = data + static_cast<size_t>(r) * eb;
            for (uint32_t b = 0u; b < eb; ++b) {
                planes[static_cast<size_t>(b) * n + r] = vp[b];
            }
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        for (uint32_t b = 0u; b < eb; ++b) {
            sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
        }
        if (need_vbits) sub_ends.push_back(total);
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsWithSubPagesCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                               out_desc, emit_subpage_index, out_bytes,
                                               out_desc.outer_codec, out_subpage);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    EncodeFixedRgCpuFallback(in, out_bytes, out_desc, out_agg, out_subpage, emit_subpage_index);
}

} // namespace tzdb_detail
} // namespace tenzza
} // namespace duckdb
