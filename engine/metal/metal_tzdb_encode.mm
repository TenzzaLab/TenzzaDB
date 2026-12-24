// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon .tzdb Fixed & VARCHAR RG Encoders with LZ4_RANS / RANS_32 / LZ4_RAW outer compression.
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

inline bool bitValid(const uint64_t *bits, uint32_t r) {
    return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
}

inline int64_t loadSignedVal(const uint8_t *p, uint32_t eb) {
    if (eb == 1u) { int8_t v = 0; std::memcpy(&v, p, 1u); return v; }
    if (eb == 2u) { int16_t v = 0; std::memcpy(&v, p, 2u); return v; }
    if (eb == 4u) { int32_t v = 0; std::memcpy(&v, p, 4u); return v; }
    int64_t v = 0; std::memcpy(&v, p, 8u); return v;
}

inline uint64_t loadUnsignedVal(const uint8_t *p, uint32_t eb) {
    if (eb == 1u) return p[0];
    if (eb == 2u) { uint16_t v = 0; std::memcpy(&v, p, 2u); return v; }
    if (eb == 4u) { uint32_t v = 0; std::memcpy(&v, p, 4u); return v; }
    uint64_t v = 0; std::memcpy(&v, p, 8u); return v;
}

void encodeOneFixedInner(const TzdbFixedEncodeInput &in, std::vector<uint8_t> &inner, TzdbChunkDesc &desc) {
    std::memset(&desc, 0, sizeof(desc));
    desc.row_start = in.row_start;
    desc.row_count = in.row_count;
    desc.outer_codec = TENZZA_CODEC_NONE;
    desc.extra_u32_1 = in.elem_bytes;

    const auto *data = static_cast<const uint8_t *>(in.data);
    const uint32_t eb = in.elem_bytes;
    const bool isSigned = (in.is_signed != 0u) && (in.is_floating == 0u);

    uint64_t nullCnt = 0ull;
    uint64_t bloom = 0ull;
    bool hasValid = false;
    bool allSame = true;
    uint8_t firstVal[16]{};

    int64_t minI64 = std::numeric_limits<int64_t>::max();
    int64_t maxI64 = std::numeric_limits<int64_t>::min();
    uint64_t minU64 = std::numeric_limits<uint64_t>::max();
    uint64_t maxU64 = 0ull;
    double minF64 = std::numeric_limits<double>::infinity();
    double maxF64 = -std::numeric_limits<double>::infinity();
    bool hasFloatMm = false;
    bool hugeFitsI64 = (eb == 16u);

    for (uint32_t r = 0u; r < in.row_count; ++r) {
        if (in.has_null && !bitValid(in.valid_bits, r)) {
            ++nullCnt;
            continue;
        }
        const uint8_t *vp = data + size_t(r) * eb;
        if (!hasValid) {
            std::memcpy(firstVal, vp, eb);
            hasValid = true;
        } else if (allSame && std::memcmp(firstVal, vp, eb) != 0) {
            allSame = false;
        }

        if (eb == 16u) {
            uint64_t lo = 0ull;
            int64_t hi = 0ll;
            std::memcpy(&lo, vp, 8u);
            std::memcpy(&hi, vp + 8u, 8u);
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_mix64(lo ^ uint64_t(hi)));
            const int64_t sLo = static_cast<int64_t>(lo);
            if ((sLo < 0ll && hi != -1ll) || (sLo >= 0ll && hi != 0ll)) {
                hugeFitsI64 = false;
            } else {
                minI64 = std::min(minI64, sLo);
                maxI64 = std::max(maxI64, sLo);
            }
        } else if (in.is_floating != 0u) {
            double dv = 0.0;
            if (eb == 4u) { float fv = 0.0f; std::memcpy(&fv, vp, 4u); dv = double(fv); }
            else { std::memcpy(&dv, vp, 8u); }
            uint64_t dbits = 0ull;
            if (dv == 0.0) dv = 0.0;
            std::memcpy(&dbits, &dv, 8u);
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_mix64(dbits));
            if (!std::isnan(dv)) {
                minF64 = hasFloatMm ? std::min(minF64, dv) : dv;
                maxF64 = hasFloatMm ? std::max(maxF64, dv) : dv;
                hasFloatMm = true;
            }
        } else if (isSigned) {
            const int64_t sv = loadSignedVal(vp, eb);
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_mix64(uint64_t(sv)));
            minI64 = std::min(minI64, sv);
            maxI64 = std::max(maxI64, sv);
        } else {
            const uint64_t uv = loadUnsignedVal(vp, eb);
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_mix64(uv));
            minU64 = std::min(minU64, uv);
            maxU64 = std::max(maxU64, uv);
        }
    }

    desc.zone_map.null_count = nullCnt;
    desc.zone_map.bloom64 = bloom;
    if (!hasValid && in.row_count > 0u) {
        desc.validity_mode = TZDB_VAL_ALL_NULL;
        desc.inner_codec = TZDB_INNER_CONSTANT;
        desc.uncompressed_bytes = 0u;
        desc.compressed_bytes = 0u;
        inner.clear();
        return;
    }

    if (hasValid) {
        if (in.is_floating != 0u) {
            desc.zone_map.is_floating = 1u;
            if (hasFloatMm) {
                desc.zone_map.has_min_max = 1u;
                desc.zone_map.min_f64 = minF64;
                desc.zone_map.max_f64 = maxF64;
            }
        } else if (eb == 16u) {
            if (hugeFitsI64) {
                desc.zone_map.has_min_max = 1u;
                desc.zone_map.min_i64 = minI64;
                desc.zone_map.max_i64 = maxI64;
            }
        } else if (isSigned) {
            desc.zone_map.has_min_max = 1u;
            desc.zone_map.min_i64 = minI64;
            desc.zone_map.max_i64 = maxI64;
        } else {
            desc.zone_map.has_min_max = 1u;
            desc.zone_map.is_unsigned = 1u;
            std::memcpy(&desc.zone_map.min_i64, &minU64, 8u);
            std::memcpy(&desc.zone_map.max_i64, &maxU64, 8u);
        }
    }

    const bool needVbits = (nullCnt > 0ull);
    desc.validity_mode = needVbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    const uint32_t vbytes = needVbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;

    if (hasValid && allSame && in.row_count > 0u) {
        desc.inner_codec = TZDB_INNER_CONSTANT;
        const uint32_t dBytes = (eb == 16u) ? 16u : 8u;
        const uint32_t tot = needVbits ? (tzdb_align_up_u32(dBytes, 8u) + vbytes) : dBytes;
        inner.assign(tot, 0u);
        std::memcpy(inner.data(), firstVal, eb);
        if (needVbits) std::memcpy(inner.data() + tzdb_align_up_u32(dBytes, 8u), in.valid_bits, vbytes);
    } else {
        desc.inner_codec = TZDB_INNER_RAW_FIXED;
        TzdbInnerRawFixedHeader hdr{};
        hdr.num_rows = in.row_count;
        hdr.elem_bytes = eb;
        const uint32_t dBytes = uint32_t(sizeof(hdr)) + in.row_count * eb;
        const uint32_t tot = needVbits ? (tzdb_align_up_u32(dBytes, 8u) + vbytes) : dBytes;
        inner.assign(tot, 0u);
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        if (in.row_count > 0u) std::memcpy(inner.data() + sizeof(hdr), data, size_t(in.row_count) * eb);
        if (needVbits) std::memcpy(inner.data() + tzdb_align_up_u32(dBytes, 8u), in.valid_bits, vbytes);
    }
    desc.uncompressed_bytes = uint32_t(inner.size());
    desc.compressed_bytes = uint32_t(inner.size());
}

void encodeOneVarcharInner(const TzdbVarcharEncodeInput &in, std::vector<uint8_t> &inner, TzdbChunkDesc &desc) {
    std::memset(&desc, 0, sizeof(desc));
    desc.row_start = in.row_start;
    desc.row_count = in.row_count;
    desc.outer_codec = TENZZA_CODEC_NONE;

    uint64_t nullCnt = 0ull;
    uint64_t bloom = 0ull;
    bool hasValid = false;
    uint64_t minP8 = std::numeric_limits<uint64_t>::max();
    uint64_t maxP8 = 0ull;
    for (uint32_t r = 0u; r < in.row_count; ++r) {
        if (in.has_null && !bitValid(in.valid_bits, r)) {
            ++nullCnt;
            continue;
        }
        const uint32_t b0 = in.offsets[r];
        const uint32_t blen = in.offsets[r + 1u] - b0;
        const uint8_t *sp = (blen > 0u) ? (in.bytes + b0) : nullptr;
        bloom = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(sp, blen));
        const uint64_t p8 = tzdb_str_prefix8_be(sp, blen);
        if (!hasValid) {
            minP8 = maxP8 = p8;
            hasValid = true;
        } else {
            minP8 = std::min(minP8, p8);
            maxP8 = std::max(maxP8, p8);
        }
    }
    desc.zone_map.null_count = nullCnt;
    desc.zone_map.bloom64 = bloom;
    if (hasValid) {
        desc.zone_map.has_min_max = 1u;
        desc.zone_map.min_str8 = minP8;
        desc.zone_map.max_str8 = maxP8;
    }
    if (!hasValid && in.row_count > 0u) {
        desc.validity_mode = TZDB_VAL_ALL_NULL;
        desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        desc.uncompressed_bytes = 0u;
        desc.compressed_bytes = 0u;
        inner.clear();
        return;
    }

    const bool needVbits = (nullCnt > 0ull);
    const uint32_t vbytes = needVbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;
    TzdbInnerVarcharRawHeader hdr{};
    hdr.num_rows = in.row_count;
    hdr.total_bytes = in.bytes_len;

    const size_t offBytes = (size_t(in.row_count) + 1u) * sizeof(uint32_t);
    const uint32_t dBytes = uint32_t(sizeof(hdr) + offBytes + size_t(in.bytes_len));
    const uint32_t tot = needVbits ? (tzdb_align_up_u32(dBytes, 8u) + vbytes) : dBytes;
    inner.assign(tot, 0u);
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + sizeof(hdr), in.offsets, offBytes);
    if (in.bytes_len > 0u && in.bytes) {
        std::memcpy(inner.data() + sizeof(hdr) + offBytes, in.bytes, in.bytes_len);
    }
    if (needVbits) {
        std::memcpy(inner.data() + tzdb_align_up_u32(dBytes, 8u), in.valid_bits, vbytes);
    }
    desc.inner_codec = TZDB_INNER_VARCHAR_RAW;
    desc.validity_mode = needVbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    desc.extra_u32_0 = in.row_count + 1u;
    desc.extra_u32_1 = in.bytes_len;
    desc.uncompressed_bytes = tot;
    desc.compressed_bytes = tot;
}

} // namespace

extern "C" int32_t tenzza_tzdb_encode_fixed_batch(const TzdbFixedEncodeInput *inputs,
                                                  uint32_t numCols,
                                                  uint32_t outerPref,
                                                  uint32_t ioFlags,
                                                  TenzzaStream stream,
                                                  uint8_t *dstBuf,
                                                  size_t dstCap,
                                                  TzdbChunkDesc *outDescs,
                                                  size_t *outTotalWritten) try {
    if (outTotalWritten) *outTotalWritten = 0u;
    if (!numCols) return TENZZA_CODEC_OK;
    if (!inputs || !outDescs || ioFlags > 3u) return TENZZA_CODEC_ERR_INVALID_ARG;

    std::vector<std::vector<uint8_t>> chunks(numCols);
    size_t totalNeeded = 0u;
    for (uint32_t c = 0u; c < numCols; ++c) {
        std::vector<uint8_t> inner;
        encodeOneFixedInner(inputs[c], inner, outDescs[c]);
        if (!inner.empty()) {
            chunks[c].resize(inner.size() + 4096u);
            uint8_t outCodec = TENZZA_CODEC_NONE;
            uint32_t outComp = 0u;
            int32_t rc = tenzza_tzdb_compress_outer_blob(
                inner.data(), uint32_t(inner.size()), outerPref, stream,
                chunks[c].data(), chunks[c].size(), &outCodec, &outComp);
            if (rc != TENZZA_CODEC_OK) return rc;
            chunks[c].resize(outComp);
            outDescs[c].outer_codec = outCodec;
            outDescs[c].compressed_bytes = outComp;
        }
        outDescs[c].file_offset = totalNeeded;
        totalNeeded += chunks[c].size();
    }
    if (outTotalWritten) *outTotalWritten = totalNeeded;
    if (totalNeeded > dstCap) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    if (totalNeeded > 0u && !dstBuf) return TENZZA_CODEC_ERR_INVALID_ARG;
    for (uint32_t c = 0u; c < numCols; ++c) {
        if (!chunks[c].empty()) {
            std::memcpy(dstBuf + outDescs[c].file_offset, chunks[c].data(), chunks[c].size());
        }
    }
    return TENZZA_CODEC_OK;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}

extern "C" int32_t tenzza_tzdb_encode_varchar_rg(const TzdbVarcharEncodeInput *input,
                                                 uint32_t outerPref,
                                                 uint32_t ioFlags,
                                                 TenzzaStream stream,
                                                 uint8_t *dstBuf,
                                                 size_t dstCap,
                                                 TzdbChunkDesc *outDesc) try {
    if (!input || !outDesc || ioFlags > 3u) return TENZZA_CODEC_ERR_INVALID_ARG;
    std::vector<uint8_t> inner;
    encodeOneVarcharInner(*input, inner, *outDesc);
    if (inner.empty()) return TENZZA_CODEC_OK;
    std::vector<uint8_t> comp(inner.size() + 4096u);
    uint8_t outCodec = TENZZA_CODEC_NONE;
    uint32_t outComp = 0u;
    int32_t rc = tenzza_tzdb_compress_outer_blob(
        inner.data(), uint32_t(inner.size()), outerPref, stream,
        comp.data(), comp.size(), &outCodec, &outComp);
    if (rc != TENZZA_CODEC_OK) return rc;
    outDesc->outer_codec = outCodec;
    outDesc->compressed_bytes = outComp;
    if (outComp > dstCap) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    if (outComp > 0u && !dstBuf) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (outComp > 0u) std::memcpy(dstBuf, comp.data(), outComp);
    return TENZZA_CODEC_OK;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}
