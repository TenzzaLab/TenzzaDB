// SPDX-License-Identifier: Apache-2.0
// Backward-compatible optional per-RG Split-Block Bloom & Trigram skip-index builder,
// serializer, lazy per-column loader, and predicate pruner for `.tzdb` files.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_skip_index.hpp"
#include "storage/split_block_bloom.hpp"
#include "storage/tzdb_store_internal.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

namespace {

static const uint32_t kTzdbSkipBloomMinBlocks = 128u; // 4 KiB
static const uint32_t kTzdbSkipBloomMaxBlocks = 512u; // 16 KiB
static const uint32_t kTzdbSkipBloomMaxNdv = 16384u;
static const uint32_t kSkipFrameBlockBytes = 65536u;

inline uint8_t AsciiLowerByte(uint8_t b) {
    return (b >= static_cast<uint8_t>('A') && b <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(b + 32u)
               : b;
}

inline bool IsPureAscii(const uint8_t *p, size_t len) {
    for (size_t i = 0u; i < len; ++i) {
        if ((p[i] & 0x80u) != 0u) {
            return false;
        }
    }
    return true;
}

inline void TrigramHashBits(uint8_t b0, uint8_t b1, uint8_t b2, uint32_t bit_mask,
                            uint32_t &bit0, uint32_t &bit1) {
    const uint32_t tri = static_cast<uint32_t>(b0) |
                         (static_cast<uint32_t>(b1) << 8u) |
                         (static_cast<uint32_t>(b2) << 16u);
    uint64_t h = (static_cast<uint64_t>(tri) + 0x9E3779B97F4A7C15ULL) * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 30u;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31u;
    bit0 = static_cast<uint32_t>(h) & bit_mask;
    bit1 = static_cast<uint32_t>(h >> 16u) & bit_mask;
}

inline void SetBit(uint8_t *bits, uint32_t bit_idx) {
    bits[bit_idx >> 3u] |= static_cast<uint8_t>(1u << (bit_idx & 7u));
}

inline bool TestBit(const uint8_t *bits, uint32_t bit_idx) {
    return (bits[bit_idx >> 3u] & static_cast<uint8_t>(1u << (bit_idx & 7u))) != 0u;
}

void InsertStringTrigrams(const uint8_t *sp, size_t slen, uint8_t *exact_bits, uint8_t *lower_bits) {
    if (!sp || slen < 3u) {
        return;
    }
    const uint32_t bit_mask = static_cast<uint32_t>(kTzdbTrigramBytesPerRg) * 8u - 1u;
    for (size_t i = 0u; i + 2u < slen; ++i) {
        const uint8_t b0 = sp[i];
        const uint8_t b1 = sp[i + 1u];
        const uint8_t b2 = sp[i + 2u];
        uint32_t e0 = 0u, e1 = 0u;
        TrigramHashBits(b0, b1, b2, bit_mask, e0, e1);
        SetBit(exact_bits, e0);
        SetBit(exact_bits, e1);

        const uint8_t l0 = AsciiLowerByte(b0);
        const uint8_t l1 = AsciiLowerByte(b1);
        const uint8_t l2 = AsciiLowerByte(b2);
        uint32_t lb0 = 0u, lb1 = 0u;
        TrigramHashBits(l0, l1, l2, bit_mask, lb0, lb1);
        SetBit(lower_bits, lb0);
        SetBit(lower_bits, lb1);
    }
}

void BuildSplitBlockBloomFromHashes(const std::unordered_set<uint64_t> &hashes,
                                    std::vector<uint8_t> &out_bloom) {
    out_bloom.clear();
    const size_t ndv = hashes.size();
    if (ndv < 2u || ndv > kTzdbSkipBloomMaxNdv) {
        return;
    }
    uint32_t num_blocks = static_cast<uint32_t>((ndv * 10u + 255u) / 256u);
    if (num_blocks < kTzdbSkipBloomMinBlocks) num_blocks = kTzdbSkipBloomMinBlocks;
    if (num_blocks > kTzdbSkipBloomMaxBlocks) num_blocks = kTzdbSkipBloomMaxBlocks;
    out_bloom.assign(static_cast<size_t>(num_blocks) * 32u, 0u);
    uint32_t *words = reinterpret_cast<uint32_t *>(out_bloom.data());
    for (std::unordered_set<uint64_t>::const_iterator it = hashes.begin(); it != hashes.end();
         ++it) {
        SplitBlockBloomInsertHash(words, num_blocks, *it);
    }
}

// Always frames `raw` in a valid TzdbOuterFrameHeader ("TZMB") when codec == TENZZA_CODEC_LZ4_RAW
// so `DecompressTzdbOuterCpuSerial` decodes both bloom and trigram blobs unambiguously under
// `TzdbColSkipIndexEntry::outer_codec`.
bool CompressSkipBlobFramed(const std::vector<uint8_t> &raw, uint8_t outer_codec,
                            std::vector<uint8_t> &out_blob, std::string &err) {
    out_blob.clear();
    if (raw.empty()) {
        return true;
    }
    if (raw.size() > 0xFFFFFFFFULL) {
        err = "tzdb skip-index blob exceeds 32-bit size limit";
        return false;
    }
    if (outer_codec == TENZZA_CODEC_NONE) {
        out_blob = raw;
        return true;
    }

    const uint32_t total = static_cast<uint32_t>(raw.size());
    const uint32_t num_blocks = (total + kSkipFrameBlockBytes - 1u) / kSkipFrameBlockBytes;
    std::vector<TzdbOuterBlockDesc> bdescs(num_blocks);
    std::vector<uint8_t> payload;
    payload.reserve(total);

    std::vector<uint8_t> scratch;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        const uint32_t off = b * kSkipFrameBlockBytes;
        const uint32_t rlen = std::min<uint32_t>(kSkipFrameBlockBytes, total - off);
        const uint8_t *src_p = raw.data() + off;

        const int max_dst = duckdb_lz4::LZ4_compressBound(static_cast<int>(rlen));
        if (max_dst > 0 && scratch.size() < static_cast<size_t>(max_dst)) {
            scratch.resize(static_cast<size_t>(max_dst));
        }

        uint32_t clen = rlen;
        uint8_t bcodec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        if (max_dst > 0) {
            const int lrc = duckdb_lz4::LZ4_compress_default(
                reinterpret_cast<const char *>(src_p),
                reinterpret_cast<char *>(scratch.data()), static_cast<int>(rlen), max_dst);
            if (lrc > 0 && static_cast<uint32_t>(lrc) < rlen) {
                clen = static_cast<uint32_t>(lrc);
                bcodec = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);
            }
        }

        TzdbOuterBlockDesc &bd = bdescs[b];
        std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = static_cast<uint32_t>(payload.size());
        bd.compressed_bytes = clen;
        bd.uncompressed_bytes = rlen;
        bd.codec = bcodec;

        if (bcodec == TENZZA_CODEC_LZ4_RAW) {
            payload.insert(payload.end(), scratch.data(), scratch.data() + clen);
        } else {
            payload.insert(payload.end(), src_p, src_p + rlen);
        }
    }

    TzdbOuterFrameHeader fhdr;
    std::memset(&fhdr, 0, sizeof(fhdr));
    fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
    fhdr.num_blocks = num_blocks;
    fhdr.uncompressed_bytes = total;
    fhdr.block_size = kSkipFrameBlockBytes;

    const size_t bdesc_bytes = static_cast<size_t>(num_blocks) * sizeof(TzdbOuterBlockDesc);
    const size_t framed_total = sizeof(fhdr) + bdesc_bytes + payload.size();
    if (framed_total > 0xFFFFFFFFULL) {
        err = "tzdb compressed skip-index blob exceeds 32-bit size limit";
        return false;
    }

    out_blob.reserve(framed_total);
    const uint8_t *fh_p = reinterpret_cast<const uint8_t *>(&fhdr);
    const uint8_t *bd_p = reinterpret_cast<const uint8_t *>(bdescs.data());
    out_blob.insert(out_blob.end(), fh_p, fh_p + sizeof(fhdr));
    out_blob.insert(out_blob.end(), bd_p, bd_p + bdesc_bytes);
    out_blob.insert(out_blob.end(), payload.begin(), payload.end());
    return true;
}

bool ExtractCanonicalFixedBytes(const TzdbColSchema &schema, const LogicalType &col_type,
                                const Value &val, uint8_t out_bytes[16], size_t &out_len) {
    out_len = 0u;
    if (val.IsNull() || schema.logical_type == TZDB_TYPE_VARCHAR || schema.type_width == 0u ||
        schema.type_width > 16u) {
        return false;
    }
    Value cv;
    try {
        cv = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
    } catch (...) {
        return false;
    }
    if (cv.IsNull()) {
        return false;
    }
    std::memset(out_bytes, 0, 16u);
    switch (schema.logical_type) {
    case TZDB_TYPE_BOOL: {
        const uint8_t b = cv.GetValueUnsafe<bool>() ? 1u : 0u;
        out_bytes[0] = b;
        out_len = 1u;
        return true;
    }
    case TZDB_TYPE_INT8: {
        const int8_t v = cv.GetValueUnsafe<int8_t>();
        std::memcpy(out_bytes, &v, 1u);
        out_len = 1u;
        return true;
    }
    case TZDB_TYPE_UINT8: {
        const uint8_t v = cv.GetValueUnsafe<uint8_t>();
        std::memcpy(out_bytes, &v, 1u);
        out_len = 1u;
        return true;
    }
    case TZDB_TYPE_INT16:
    case TZDB_TYPE_DECIMAL_16: {
        const int16_t v = cv.GetValueUnsafe<int16_t>();
        std::memcpy(out_bytes, &v, 2u);
        out_len = 2u;
        return true;
    }
    case TZDB_TYPE_UINT16: {
        const uint16_t v = cv.GetValueUnsafe<uint16_t>();
        std::memcpy(out_bytes, &v, 2u);
        out_len = 2u;
        return true;
    }
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE:
    case TZDB_TYPE_DECIMAL_32: {
        const int32_t v = cv.GetValueUnsafe<int32_t>();
        std::memcpy(out_bytes, &v, 4u);
        out_len = 4u;
        return true;
    }
    case TZDB_TYPE_UINT32: {
        const uint32_t v = cv.GetValueUnsafe<uint32_t>();
        std::memcpy(out_bytes, &v, 4u);
        out_len = 4u;
        return true;
    }
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_DECIMAL_64: {
        const int64_t v = cv.GetValueUnsafe<int64_t>();
        std::memcpy(out_bytes, &v, 8u);
        out_len = 8u;
        return true;
    }
    case TZDB_TYPE_UINT64: {
        const uint64_t v = cv.GetValueUnsafe<uint64_t>();
        std::memcpy(out_bytes, &v, 8u);
        out_len = 8u;
        return true;
    }
    case TZDB_TYPE_FLOAT: {
        float fv = cv.GetValueUnsafe<float>();
        if (std::isnan(fv)) return false;
        if (fv == 0.0f) fv = 0.0f; // Canonicalize -0.0f to +0.0f
        std::memcpy(out_bytes, &fv, 4u);
        out_len = 4u;
        return true;
    }
    case TZDB_TYPE_DOUBLE: {
        double dv = cv.GetValueUnsafe<double>();
        if (std::isnan(dv)) return false;
        if (dv == 0.0) dv = 0.0; // Canonicalize -0.0 to +0.0
        std::memcpy(out_bytes, &dv, 8u);
        out_len = 8u;
        return true;
    }
    case TZDB_TYPE_HUGEINT: {
        if (cv.type().InternalType() != PhysicalType::INT128) return false;
        const hugeint_t hv = cv.GetValueUnsafe<hugeint_t>();
        std::memcpy(out_bytes, &hv, 16u);
        out_len = 16u;
        return true;
    }
    default:
        return false;
    }
}

bool ProbeLikePatternTrigrams(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                              const std::string &pat, bool case_insensitive) {
    // Split SQL LIKE / ILIKE pattern on '%' and '_' into maximal literal segments; probe every
    // segment with len >= 3 bytes. For ILIKE, skip (fail-open) any segment with non-ASCII bytes.
    size_t pos = 0u;
    const size_t n = pat.size();
    while (pos < n) {
        while (pos < n && (pat[pos] == '%' || pat[pos] == '_')) {
            ++pos;
        }
        const size_t start = pos;
        while (pos < n && pat[pos] != '%' && pat[pos] != '_') {
            ++pos;
        }
        const size_t seg_len = pos - start;
        if (seg_len >= 3u) {
            const uint8_t *sp = reinterpret_cast<const uint8_t *>(pat.data() + start);
            if (!case_insensitive || IsPureAscii(sp, seg_len)) {
                if (!tz.MayContainTrigram(col_idx, rg_idx, sp, seg_len, case_insensitive)) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool MayMatchValueEquality(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                           const Value &val, const LogicalType &col_type) {
    if (val.IsNull()) {
        return false;
    }
    const TzdbColSchema &sc = tz.col_schema(col_idx);
    if (sc.logical_type == TZDB_TYPE_VARCHAR) {
        if (val.type().id() != LogicalTypeId::VARCHAR) {
            return true;
        }
        const std::string &sv = StringValue::Get(val);
        const uint8_t *sp = sv.empty() ? nullptr : reinterpret_cast<const uint8_t *>(sv.data());
        return tz.MayContainBloomStr(col_idx, rg_idx, sp, sv.size());
    }
    uint8_t raw[16];
    size_t raw_len = 0u;
    if (!ExtractCanonicalFixedBytes(sc, col_type, val, raw, raw_len)) {
        return true; // Fail open on uncastable or NaN value
    }
    return tz.MayContainBloomFixed(col_idx, rg_idx, raw, raw_len);
}

} // namespace

bool TzdbDefaultEmitSkipIndex() {
    const char *env = std::getenv("TENZZA_TZDB_EMIT_SKIP_INDEX");
    if (!env || env[0] == '\0') {
        return false;
    }
    const std::string v = ToLowerAscii(std::string(env));
    return (v == "1" || v == "true" || v == "yes" || v == "on");
}

void BuildFixedRgSkipIndex(const TzdbFixedEncodeInput &in, const TzdbChunkDesc &desc,
                           TzdbRgSkipIndexData &out) {
    out.Clear();
    if (in.row_count == 0u || in.data == nullptr || in.elem_bytes == 0u || in.elem_bytes > 16u ||
        desc.validity_mode == TZDB_VAL_ALL_NULL || desc.inner_codec == TZDB_INNER_CONSTANT) {
        return;
    }

    const uint8_t *data = static_cast<const uint8_t *>(in.data);
    const uint32_t eb = in.elem_bytes;
    const bool is_float = (in.is_floating != 0u);

    std::unordered_set<uint64_t> uniq_hashes;
    uniq_hashes.reserve(std::min<size_t>(in.row_count, 2048u));
    uint8_t norm_buf[16];

    for (uint32_t r = 0u; r < in.row_count; ++r) {
        if (in.has_null != 0u && !BitValid(in.valid_bits, r)) {
            continue;
        }
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        if (is_float) {
            if (eb == 4u) {
                float fv = 0.0f;
                std::memcpy(&fv, vp, 4u);
                if (std::isnan(fv)) continue;
                if (fv == 0.0f) fv = 0.0f;
                std::memcpy(norm_buf, &fv, 4u);
                vp = norm_buf;
            } else if (eb == 8u) {
                double dv = 0.0;
                std::memcpy(&dv, vp, 8u);
                if (std::isnan(dv)) continue;
                if (dv == 0.0) dv = 0.0;
                std::memcpy(norm_buf, &dv, 8u);
                vp = norm_buf;
            }
        }
        const uint64_t h = ParquetXxHash64(vp, eb, 0ULL);
        uniq_hashes.insert(h);
        if (uniq_hashes.size() > kTzdbSkipBloomMaxNdv) {
            return; // High-NDV RG: emit 0B Split-Block Bloom
        }
    }

    BuildSplitBlockBloomFromHashes(uniq_hashes, out.bloom_bytes);
}

void BuildVarcharConstantRgSkipIndex(bool all_null, const std::string &const_val,
                                     TzdbRgSkipIndexData &out) {
    out.Clear();
    out.trigram_exact.assign(kTzdbTrigramBytesPerRg, 0u);
    out.trigram_lower.assign(kTzdbTrigramBytesPerRg, 0u);
    if (!all_null && const_val.size() >= 3u) {
        InsertStringTrigrams(reinterpret_cast<const uint8_t *>(const_val.data()), const_val.size(),
                             out.trigram_exact.data(), out.trigram_lower.data());
    }
}

void BuildVarcharRgSkipIndex(const TzdbVarcharEncodeInput &in, const TzdbChunkDesc &desc,
                             TzdbRgSkipIndexData &out) {
    out.Clear();
    out.trigram_exact.assign(kTzdbTrigramBytesPerRg, 0u);
    out.trigram_lower.assign(kTzdbTrigramBytesPerRg, 0u);
    if (in.row_count == 0u || in.offsets == nullptr || desc.validity_mode == TZDB_VAL_ALL_NULL) {
        return;
    }

    const bool skip_bloom = (desc.inner_codec == TZDB_INNER_VARCHAR_CONSTANT);
    bool bloom_aborted = skip_bloom;
    std::unordered_set<uint64_t> bloom_hashes;
    if (!skip_bloom) {
        bloom_hashes.reserve(std::min<size_t>(in.row_count, 2048u));
    }
    std::unordered_set<uint64_t> seen_tri_hashes;
    seen_tri_hashes.reserve(std::min<size_t>(in.row_count, 2048u));
    static const size_t kMaxTriDedupHashes = 32768u;
    static const uint8_t kEmptyDummy = 0u;

    for (uint32_t r = 0u; r < in.row_count; ++r) {
        if (in.has_null != 0u && !BitValid(in.valid_bits, r)) {
            continue;
        }
        const uint32_t o0 = in.offsets[r];
        const uint32_t o1 = in.offsets[r + 1u];
        const uint32_t slen = (o1 >= o0) ? (o1 - o0) : 0u;
        const uint8_t *sp = (slen > 0u && in.bytes != nullptr) ? (in.bytes + o0) : &kEmptyDummy;
        const uint64_t h = ParquetXxHash64(sp, slen, 0ULL);

        if (!bloom_aborted) {
            bloom_hashes.insert(h);
            if (bloom_hashes.size() > kTzdbSkipBloomMaxNdv) {
                bloom_aborted = true;
                bloom_hashes.clear();
            }
        }

        if (slen >= 3u) {
            bool need_tri = true;
            if (seen_tri_hashes.size() < kMaxTriDedupHashes) {
                need_tri = seen_tri_hashes.insert(h).second;
            }
            if (need_tri) {
                InsertStringTrigrams(sp, slen, out.trigram_exact.data(), out.trigram_lower.data());
            }
        }
    }

    if (!bloom_aborted) {
        BuildSplitBlockBloomFromHashes(bloom_hashes, out.bloom_bytes);
    }
}

bool SerializeColumnSkipIndexBlobs(const std::vector<TzdbRgSkipIndexData> &rg_skips,
                                   bool is_varchar, uint32_t meta_codec_pref,
                                   TzdbColSkipIndexEntry &out_entry,
                                   std::vector<uint8_t> &out_bloom_blob,
                                   std::vector<uint8_t> &out_trigram_blob, std::string &err) {
    std::memset(&out_entry, 0, sizeof(out_entry));
    out_bloom_blob.clear();
    out_trigram_blob.clear();

    const uint32_t total_rgs = static_cast<uint32_t>(rg_skips.size());
    if (total_rgs == 0u) {
        out_entry.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        return true;
    }

    const uint8_t outer_codec =
        (meta_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE)
            ? static_cast<uint8_t>(TENZZA_CODEC_NONE)
            : static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);
    out_entry.outer_codec = outer_codec;

    // 1. Serialize per-RG Split-Block Bloom blob if at least one RG emitted a Bloom bitset.
    uint64_t bloom_payload_bytes = 0ULL;
    for (uint32_t rg = 0u; rg < total_rgs; ++rg) {
        bloom_payload_bytes += rg_skips[rg].bloom_bytes.size();
    }
    if (bloom_payload_bytes > 0ULL) {
        const uint64_t offs_bytes = (static_cast<uint64_t>(total_rgs) + 1ULL) * sizeof(uint32_t);
        if (offs_bytes + bloom_payload_bytes > 0xFFFFFFFFULL) {
            err = "tzdb column bloom skip-index exceeds 32-bit size limit";
            return false;
        }
        std::vector<uint8_t> bloom_raw(static_cast<size_t>(offs_bytes + bloom_payload_bytes), 0u);
        uint32_t *offs = reinterpret_cast<uint32_t *>(bloom_raw.data());
        uint32_t cur = 0u;
        uint8_t *dst_pay = bloom_raw.data() + offs_bytes;
        for (uint32_t rg = 0u; rg < total_rgs; ++rg) {
            offs[rg] = cur;
            const std::vector<uint8_t> &bb = rg_skips[rg].bloom_bytes;
            if (!bb.empty()) {
                std::memcpy(dst_pay + cur, bb.data(), bb.size());
                cur += static_cast<uint32_t>(bb.size());
            }
        }
        offs[total_rgs] = cur;

        if (!CompressSkipBlobFramed(bloom_raw, outer_codec, out_bloom_blob, err)) {
            return false;
        }
        out_entry.bloom_uncompressed_bytes = static_cast<uint32_t>(bloom_raw.size());
        out_entry.bloom_compressed_bytes = static_cast<uint32_t>(out_bloom_blob.size());
        out_entry.flags |= TZDB_SKIP_FLAG_HAS_BLOOM;
    }

    // 2. Serialize per-RG Trigram Bloom blob for VARCHAR columns.
    if (is_varchar) {
        const uint64_t rg_stride = static_cast<uint64_t>(kTzdbTrigramBytesPerRg) * 2ULL;
        const uint64_t tri_total = static_cast<uint64_t>(total_rgs) * rg_stride;
        if (tri_total > 0xFFFFFFFFULL) {
            err = "tzdb column trigram skip-index exceeds 32-bit size limit";
            return false;
        }
        std::vector<uint8_t> tri_raw(static_cast<size_t>(tri_total), 0u);
        for (uint32_t rg = 0u; rg < total_rgs; ++rg) {
            uint8_t *dst_rg = tri_raw.data() + static_cast<size_t>(rg) * rg_stride;
            if (rg_skips[rg].trigram_exact.size() == kTzdbTrigramBytesPerRg) {
                std::memcpy(dst_rg, rg_skips[rg].trigram_exact.data(), kTzdbTrigramBytesPerRg);
            }
            if (rg_skips[rg].trigram_lower.size() == kTzdbTrigramBytesPerRg) {
                std::memcpy(dst_rg + kTzdbTrigramBytesPerRg, rg_skips[rg].trigram_lower.data(),
                            kTzdbTrigramBytesPerRg);
            }
        }
        if (!CompressSkipBlobFramed(tri_raw, outer_codec, out_trigram_blob, err)) {
            return false;
        }
        out_entry.trigram_uncompressed_bytes = static_cast<uint32_t>(tri_raw.size());
        out_entry.trigram_compressed_bytes = static_cast<uint32_t>(out_trigram_blob.size());
        out_entry.trigram_bytes_per_rg = kTzdbTrigramBytesPerRg;
        out_entry.flags |=
            static_cast<uint8_t>(TZDB_SKIP_FLAG_HAS_TRIGRAM_EXACT | TZDB_SKIP_FLAG_HAS_TRIGRAM_LOWER);
    }

    return true;
}

// ============================================================================
// TzdbTableHandle Lazy Skip-Index Loader & Probe Methods
// ============================================================================

bool TzdbTableHandle::HasSkipIndexForCol(uint32_t col_idx) const {
    return has_skip_index_ && col_idx < col_skip_entries_.size() &&
           col_skip_entries_[col_idx].flags != 0u;
}

bool TzdbTableHandle::EnsureColumnSkipIndexLoaded(uint32_t col_idx, std::string &err) const {
    if (!has_skip_index_ || col_idx >= sb_.num_cols || col_idx >= col_skip_entries_.size()) {
        return false;
    }
    if (col_skip_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }

    std::lock_guard<std::mutex> lk(col_load_mus_[col_idx % kColLoadLockStripes]);
    if (col_skip_loaded_[col_idx].load(std::memory_order_relaxed) != 0u) {
        return true;
    }

    const TzdbColSkipIndexEntry &se = col_skip_entries_[col_idx];
    std::shared_ptr<TzdbColSkipIndexLoaded> loaded(new TzdbColSkipIndexLoaded());
    loaded->flags = se.flags;
    loaded->trigram_bytes_per_rg = se.trigram_bytes_per_rg;
    loaded->total_rgs = total_rgs_;

    auto read_and_decomp = [&](uint64_t foff, uint32_t cbytes, uint32_t ubytes,
                               std::vector<uint8_t> &raw_out) -> bool {
        raw_out.resize(ubytes);
        if (ubytes == 0u) return true;
        if (se.outer_codec == TENZZA_CODEC_NONE) {
            if (cbytes != ubytes) {
                err = "tzdb uncompressed skip-index blob size mismatch";
                return false;
            }
            return PreadAll(fd_buffered_, raw_out.data(), ubytes, foff, err);
        }
        std::vector<uint8_t> comp(cbytes);
        if (!PreadAll(fd_buffered_, comp.data(), cbytes, foff, err)) {
            return false;
        }
        return DecompressTzdbOuterCpuSerial(se.outer_codec, comp.data(), cbytes, raw_out.data(),
                                            ubytes, err);
    };

    if ((se.flags & TZDB_SKIP_FLAG_HAS_BLOOM) != 0u && se.bloom_uncompressed_bytes > 0u) {
        std::vector<uint8_t> bloom_raw;
        if (!read_and_decomp(se.bloom_blob_offset, se.bloom_compressed_bytes,
                             se.bloom_uncompressed_bytes, bloom_raw)) {
            return false;
        }
        const size_t offs_bytes = (static_cast<size_t>(total_rgs_) + 1u) * sizeof(uint32_t);
        if (bloom_raw.size() < offs_bytes) {
            err = "tzdb bloom skip-index truncated";
            return false;
        }
        loaded->bloom_offsets.resize(static_cast<size_t>(total_rgs_) + 1u);
        std::memcpy(loaded->bloom_offsets.data(), bloom_raw.data(), offs_bytes);
        const size_t pay_len = bloom_raw.size() - offs_bytes;
        for (uint32_t rg = 0u; rg < total_rgs_; ++rg) {
            const uint32_t o0 = loaded->bloom_offsets[rg];
            const uint32_t o1 = loaded->bloom_offsets[rg + 1u];
            if (o1 < o0 || o1 > pay_len || ((o1 - o0) & 31u) != 0u) {
                err = "tzdb bloom skip-index offset table corrupt";
                return false;
            }
        }
        loaded->bloom_data.assign(bloom_raw.begin() + static_cast<std::ptrdiff_t>(offs_bytes),
                                  bloom_raw.end());
    }

    const uint32_t num_tri_planes =
        (((se.flags & TZDB_SKIP_FLAG_HAS_TRIGRAM_EXACT) != 0u) ? 1u : 0u) +
        (((se.flags & TZDB_SKIP_FLAG_HAS_TRIGRAM_LOWER) != 0u) ? 1u : 0u);
    if (num_tri_planes > 0u && se.trigram_uncompressed_bytes > 0u) {
        const uint64_t expected_tri = static_cast<uint64_t>(total_rgs_) *
                                      static_cast<uint64_t>(se.trigram_bytes_per_rg) *
                                      static_cast<uint64_t>(num_tri_planes);
        if (se.trigram_bytes_per_rg == 0u ||
            (se.trigram_bytes_per_rg & (se.trigram_bytes_per_rg - 1u)) != 0u ||
            expected_tri != static_cast<uint64_t>(se.trigram_uncompressed_bytes)) {
            err = "tzdb trigram skip-index header invalid";
            return false;
        }
        if (!read_and_decomp(se.trigram_blob_offset, se.trigram_compressed_bytes,
                             se.trigram_uncompressed_bytes, loaded->trigram_data)) {
            return false;
        }
    }

    col_skip_data_[col_idx] = loaded;
    col_skip_loaded_[col_idx].store(1u, std::memory_order_release);
    return true;
}

bool TzdbTableHandle::MayContainBloomFixed(uint32_t col_idx, uint32_t rg_idx,
                                           const void *val_bytes, size_t len) const {
    if (!val_bytes || len == 0u || rg_idx >= total_rgs_ || !HasSkipIndexForCol(col_idx)) {
        return true;
    }
    if ((col_skip_entries_[col_idx].flags & TZDB_SKIP_FLAG_HAS_BLOOM) == 0u) {
        return true;
    }
    std::string err;
    if (!EnsureColumnSkipIndexLoaded(col_idx, err)) {
        return true; // Fail open on load error
    }
    const std::shared_ptr<TzdbColSkipIndexLoaded> &sk = col_skip_data_[col_idx];
    if (!sk || rg_idx + 1u >= sk->bloom_offsets.size()) {
        return true;
    }
    const uint32_t o0 = sk->bloom_offsets[rg_idx];
    const uint32_t o1 = sk->bloom_offsets[rg_idx + 1u];
    const uint32_t bbytes = o1 - o0;
    if (bbytes == 0u || (bbytes & 31u) != 0u || o1 > sk->bloom_data.size()) {
        return true; // 0B bloom for this RG (constant / high-NDV) -> fail open
    }
    const uint64_t h = ParquetXxHash64(static_cast<const uint8_t *>(val_bytes), len, 0ULL);
    const uint32_t *blocks = reinterpret_cast<const uint32_t *>(sk->bloom_data.data() + o0);
    return SplitBlockBloomCheckHash(blocks, bbytes >> 5u, h);
}

bool TzdbTableHandle::MayContainBloomStr(uint32_t col_idx, uint32_t rg_idx, const uint8_t *ptr,
                                         size_t len) const {
    if (rg_idx >= total_rgs_ || !HasSkipIndexForCol(col_idx)) {
        return true;
    }
    if ((col_skip_entries_[col_idx].flags & TZDB_SKIP_FLAG_HAS_BLOOM) == 0u) {
        return true;
    }
    std::string err;
    if (!EnsureColumnSkipIndexLoaded(col_idx, err)) {
        return true;
    }
    const std::shared_ptr<TzdbColSkipIndexLoaded> &sk = col_skip_data_[col_idx];
    if (!sk || rg_idx + 1u >= sk->bloom_offsets.size()) {
        return true;
    }
    const uint32_t o0 = sk->bloom_offsets[rg_idx];
    const uint32_t o1 = sk->bloom_offsets[rg_idx + 1u];
    const uint32_t bbytes = o1 - o0;
    if (bbytes == 0u || (bbytes & 31u) != 0u || o1 > sk->bloom_data.size()) {
        return true;
    }
    static const uint8_t kEmptyDummy = 0u;
    const uint64_t h = ParquetXxHash64((ptr != nullptr) ? ptr : &kEmptyDummy, len, 0ULL);
    const uint32_t *blocks = reinterpret_cast<const uint32_t *>(sk->bloom_data.data() + o0);
    return SplitBlockBloomCheckHash(blocks, bbytes >> 5u, h);
}

bool TzdbTableHandle::MayContainTrigram(uint32_t col_idx, uint32_t rg_idx, const uint8_t *needle,
                                        size_t len, bool case_insensitive) const {
    if (!needle || len < 3u || rg_idx >= total_rgs_ || !HasSkipIndexForCol(col_idx)) {
        return true;
    }
    if (case_insensitive && !IsPureAscii(needle, len)) {
        return true; // Fail open on non-ASCII case-insensitive probes
    }
    const uint8_t want_flag =
        case_insensitive ? TZDB_SKIP_FLAG_HAS_TRIGRAM_LOWER : TZDB_SKIP_FLAG_HAS_TRIGRAM_EXACT;
    if ((col_skip_entries_[col_idx].flags & want_flag) == 0u) {
        return true;
    }
    std::string err;
    if (!EnsureColumnSkipIndexLoaded(col_idx, err)) {
        return true;
    }
    const std::shared_ptr<TzdbColSkipIndexLoaded> &sk = col_skip_data_[col_idx];
    if (!sk || sk->trigram_bytes_per_rg == 0u || sk->trigram_data.empty()) {
        return true;
    }
    const bool has_exact = (sk->flags & TZDB_SKIP_FLAG_HAS_TRIGRAM_EXACT) != 0u;
    const bool has_lower = (sk->flags & TZDB_SKIP_FLAG_HAS_TRIGRAM_LOWER) != 0u;
    const size_t nbytes = static_cast<size_t>(sk->trigram_bytes_per_rg);
    const size_t num_planes = (has_exact ? 1u : 0u) + (has_lower ? 1u : 0u);
    const size_t plane_idx = (case_insensitive && has_exact) ? 1u : 0u;
    const size_t off = (static_cast<size_t>(rg_idx) * num_planes + plane_idx) * nbytes;
    if (off + nbytes > sk->trigram_data.size()) {
        return true;
    }

    const uint8_t *bits = sk->trigram_data.data() + off;
    const uint32_t bit_mask = static_cast<uint32_t>(nbytes) * 8u - 1u;
    for (size_t i = 0u; i + 2u < len; ++i) {
        const uint8_t b0 = case_insensitive ? AsciiLowerByte(needle[i]) : needle[i];
        const uint8_t b1 = case_insensitive ? AsciiLowerByte(needle[i + 1u]) : needle[i + 1u];
        const uint8_t b2 = case_insensitive ? AsciiLowerByte(needle[i + 2u]) : needle[i + 2u];
        uint32_t bit0 = 0u, bit1 = 0u;
        TrigramHashBits(b0, b1, b2, bit_mask, bit0, bit1);
        if (!TestBit(bits, bit0) || !TestBit(bits, bit1)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Pruner Integration Helpers
// ============================================================================

bool TzdbSkipIndexMayMatchTableFilter(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                      const TableFilter &filter, const LogicalType &col_type) {
    if (!tz.HasSkipIndexForCol(col_idx)) {
        return true;
    }
    switch (filter.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = filter.Cast<OptionalFilter>();
        return !opt.child_filter ||
               TzdbSkipIndexMayMatchTableFilter(tz, col_idx, rg_idx, *opt.child_filter, col_type);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = filter.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] &&
                !TzdbSkipIndexMayMatchTableFilter(tz, col_idx, rg_idx, *conj.child_filters[i],
                                                  col_type)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &conj = filter.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) {
            return true;
        }
        for (size_t i = 0u; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] ||
                TzdbSkipIndexMayMatchTableFilter(tz, col_idx, rg_idx, *conj.child_filters[i],
                                                 col_type)) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cf = filter.Cast<ConstantFilter>();
        if (cf.comparison_type != ExpressionType::COMPARE_EQUAL) {
            return true;
        }
        return MayMatchValueEquality(tz, col_idx, rg_idx, cf.constant, col_type);
    }
    case TableFilterType::IN_FILTER: {
        const auto &inf = filter.Cast<InFilter>();
        if (inf.values.empty()) {
            return false;
        }
        for (size_t i = 0u; i < inf.values.size(); ++i) {
            if (MayMatchValueEquality(tz, col_idx, rg_idx, inf.values[i], col_type)) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::EXPRESSION_FILTER: {
        if (tz.col_schema(col_idx).logical_type != TZDB_TYPE_VARCHAR) {
            return true;
        }
        const auto &ef = filter.Cast<ExpressionFilter>();
        if (!ef.expr || ef.expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return true; // Fail open on NOT(...) or non-function expressions
        }
        const auto &fn = ef.expr->Cast<BoundFunctionExpression>();
        // Strictly require 2-arg form on bare column reference (fail open on wrapped
        // expressions like lower(col), 3-arg LIKE ... ESCAPE ..., or NOT LIKE).
        if (fn.children.size() != 2u || !fn.children[0] ||
            fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF ||
            !fn.children[1] ||
            fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return true;
        }
        const Value &pat_val = fn.children[1]->Cast<BoundConstantExpression>().value;
        if (pat_val.IsNull() || pat_val.type().id() != LogicalTypeId::VARCHAR) {
            return true;
        }
        const std::string &pat = StringValue::Get(pat_val);
        const std::string fname = CanonicalFuncName(fn);
        if (fname == "contains" || fname == "prefix" || fname == "suffix") {
            if (pat.size() >= 3u) {
                return tz.MayContainTrigram(col_idx, rg_idx,
                                            reinterpret_cast<const uint8_t *>(pat.data()),
                                            pat.size(), /*case_insensitive=*/false);
            }
            return true;
        }
        if (fname == "~~") {
            return ProbeLikePatternTrigrams(tz, col_idx, rg_idx, pat, /*case_insensitive=*/false);
        }
        if (fname == "~~*") {
            return ProbeLikePatternTrigrams(tz, col_idx, rg_idx, pat, /*case_insensitive=*/true);
        }
        // Fail open on "!~~", "!~~*", and any other function.
        return true;
    }
    default:
        return true;
    }
}

bool TzdbSkipIndexMayMatchFixedI64(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                   int64_t val) {
    if (!tz.HasSkipIndexForCol(col_idx)) {
        return true;
    }
    const TzdbColSchema &sc = tz.col_schema(col_idx);
    uint8_t le[8];
    size_t len = 0u;
    switch (sc.logical_type) {
    case TZDB_TYPE_BOOL:
        if (val != 0LL && val != 1LL) return false;
        le[0] = static_cast<uint8_t>(val);
        len = 1u;
        break;
    case TZDB_TYPE_INT8: {
        if (val < -128LL || val > 127LL) return false;
        const int8_t v = static_cast<int8_t>(val);
        std::memcpy(le, &v, 1u);
        len = 1u;
        break;
    }
    case TZDB_TYPE_UINT8: {
        if (val < 0LL || val > 255LL) return false;
        const uint8_t v = static_cast<uint8_t>(val);
        std::memcpy(le, &v, 1u);
        len = 1u;
        break;
    }
    case TZDB_TYPE_INT16:
    case TZDB_TYPE_DECIMAL_16: {
        if (val < -32768LL || val > 32767LL) return false;
        const int16_t v = static_cast<int16_t>(val);
        std::memcpy(le, &v, 2u);
        len = 2u;
        break;
    }
    case TZDB_TYPE_UINT16: {
        if (val < 0LL || val > 65535LL) return false;
        const uint16_t v = static_cast<uint16_t>(val);
        std::memcpy(le, &v, 2u);
        len = 2u;
        break;
    }
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE:
    case TZDB_TYPE_DECIMAL_32: {
        if (val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
            val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
        const int32_t v = static_cast<int32_t>(val);
        std::memcpy(le, &v, 4u);
        len = 4u;
        break;
    }
    case TZDB_TYPE_UINT32: {
        if (val < 0LL || val > 4294967295LL) return false;
        const uint32_t v = static_cast<uint32_t>(val);
        std::memcpy(le, &v, 4u);
        len = 4u;
        break;
    }
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_DECIMAL_64: {
        std::memcpy(le, &val, 8u);
        len = 8u;
        break;
    }
    case TZDB_TYPE_UINT64: {
        if (val < 0LL) return true; // Fail open if caller stored high-bit u64 as negative i64
        const uint64_t v = static_cast<uint64_t>(val);
        std::memcpy(le, &v, 8u);
        len = 8u;
        break;
    }
    default:
        return true;
    }
    return tz.MayContainBloomFixed(col_idx, rg_idx, le, len);
}

bool TzdbSkipIndexMayMatchFixedInI64(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                     const std::vector<int64_t> &vals, bool seed_has_null,
                                     bool rg_has_null) {
    if (!tz.HasSkipIndexForCol(col_idx)) {
        return true;
    }
    if (seed_has_null && rg_has_null) {
        return true;
    }
    if (vals.empty()) {
        return false;
    }
    for (size_t i = 0u; i < vals.size(); ++i) {
        if (TzdbSkipIndexMayMatchFixedI64(tz, col_idx, rg_idx, vals[i])) {
            return true;
        }
    }
    return false;
}

bool TzdbSkipIndexMayMatchStringFunc(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                     const std::string &func_name, const std::string &pattern) {
    if (!tz.HasSkipIndexForCol(col_idx) || col_idx >= tz.num_cols() ||
        tz.col_schema(col_idx).logical_type != TZDB_TYPE_VARCHAR) {
        return true;
    }
    if (func_name == "contains" || func_name == "prefix" || func_name == "suffix") {
        if (pattern.size() >= 3u) {
            return tz.MayContainTrigram(col_idx, rg_idx,
                                        reinterpret_cast<const uint8_t *>(pattern.data()),
                                        pattern.size(), /*case_insensitive=*/false);
        }
        return true;
    }
    if (func_name == "~~") {
        return ProbeLikePatternTrigrams(tz, col_idx, rg_idx, pattern, /*case_insensitive=*/false);
    }
    if (func_name == "~~*") {
        return ProbeLikePatternTrigrams(tz, col_idx, rg_idx, pattern, /*case_insensitive=*/true);
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
