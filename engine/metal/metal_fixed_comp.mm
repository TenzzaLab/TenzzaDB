// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4 GPU Compressed Fixed-Column Uploaders (DuckDB Segments + Zero-Copy .tzdb).
#include "metal_fixed_comp.hpp"
#include "metal_column_store.hpp"
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace {

constexpr int kInvalid = TENZZA_AGG_ERR_INVALID_ARG;
constexpr int kUnsupported = TENZZA_AGG_ERR_UNSUPPORTED;
constexpr int kAlloc = TENZZA_AGG_ERR_DEVICE_ALLOC;

struct DevBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t n) {
        bytes = std::max<size_t>(16u, n);
        return tenzza_device_alloc(bytes, &ptr, 0) == 0 && ptr != nullptr;
    }
};

struct DuckFixedSegGpu {
    uint64_t rowStart;
    uint64_t payloadOff;
    uint64_t validOff;
    int64_t constVal;
    uint32_t rowCount;
    uint32_t encoding;
    uint32_t srcWidth;
    uint32_t isSigned;
    uint32_t validKind;
    uint32_t entryCount;
    uint32_t auxOff;
    uint32_t rlePrefixOff;
};
static_assert(sizeof(DuckFixedSegGpu) == 64u);

struct DuckBpGroupTile {
    uint32_t segIdx;
    uint32_t groupIdx;
};
static_assert(sizeof(DuckBpGroupTile) == 8u);

struct TzdbTileDesc {
    uint32_t jobIdx;
    uint32_t localStart;
    uint32_t localCount;
    uint32_t pad;
};
static_assert(sizeof(TzdbTileDesc) == 16u);

bool decodeTzdbLogicalType(int32_t colType, uint32_t &srcWidth, bool &isSigned, bool &isFloat) {
    isFloat = false;
    switch (colType) {
        case TZDB_TYPE_BOOL:
        case TZDB_TYPE_UINT8:   srcWidth = 1u; isSigned = false; return true;
        case TZDB_TYPE_INT8:    srcWidth = 1u; isSigned = true;  return true;
        case TZDB_TYPE_UINT16:  srcWidth = 2u; isSigned = false; return true;
        case TZDB_TYPE_INT16:
        case TZDB_TYPE_DECIMAL_16: srcWidth = 2u; isSigned = true; return true;
        case TZDB_TYPE_UINT32:  srcWidth = 4u; isSigned = false; return true;
        case TZDB_TYPE_INT32:
        case TZDB_TYPE_DATE:
        case TZDB_TYPE_DECIMAL_32: srcWidth = 4u; isSigned = true; return true;
        case TZDB_TYPE_FLOAT:   srcWidth = 4u; isSigned = false; isFloat = true; return true;
        case TZDB_TYPE_UINT64:  srcWidth = 8u; isSigned = false; return true;
        case TZDB_TYPE_INT64:
        case TZDB_TYPE_TIMESTAMP:
        case TZDB_TYPE_TIMESTAMP_S:
        case TZDB_TYPE_TIMESTAMP_MS:
        case TZDB_TYPE_TIMESTAMP_NS:
        case TZDB_TYPE_DECIMAL_64: srcWidth = 8u; isSigned = true; return true;
        case TZDB_TYPE_DOUBLE:  srcWidth = 8u; isSigned = false; isFloat = true; return true;
        default: return false;
    }
}

} // namespace

namespace m8 {

int uploadFixedComp(TenzzaColKey key, const TenzzaFixedCompSegInput *segs, uint32_t numSegs,
                    uint64_t totalRows, int32_t srcWidthBytes, int32_t isSigned,
                    int32_t hasNull) try {
    if (totalRows != key.row_count || totalRows > INT32_MAX ||
        (numSegs && !segs) ||
        (srcWidthBytes != 1 && srcWidthBytes != 2 && srcWidthBytes != 4 && srcWidthBytes != 8)) {
        return kInvalid;
    }
    const uint32_t w = static_cast<uint32_t>(srcWidthBytes);
    const size_t flatBytes = static_cast<size_t>(totalRows) * size_t(w);
    const size_t validWords = hasNull ? static_cast<size_t>((totalRows + 63ULL) >> 6) : 0u;
    const size_t validBytes = validWords * sizeof(uint64_t);

    if (totalRows == 0u || numSegs == 0u) {
        void *dFlat = nullptr;
        void *dBits = nullptr;
        return installGpuFixedColumn(key, dFlat, 0u, dBits, 0u, 0u, w, isSigned != 0, false,
                                     numSegs, TENZZA_COL_FIXED_COMP);
    }

    // 1. Validate segments & compute packed payload / validity / RLE prefix sizes.
    size_t totPayload = 16u;
    size_t totValidSrc = 16u;
    size_t totRlePrefix = 4u;
    for (uint32_t i = 0; i < numSegs; ++i) {
        const auto &s = segs[i];
        if (s.row_start > totalRows || s.row_count > totalRows - s.row_start) return kInvalid;
        if (s.encoding < TENZZA_FIXED_SEG_CONST_VAL || s.encoding > TENZZA_FIXED_SEG_UNCOMPRESSED) {
            return kUnsupported;
        }
        if (s.encoding == TENZZA_FIXED_SEG_RLE || s.encoding == TENZZA_FIXED_SEG_BITPACKING ||
            s.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            if (s.payload_bytes && !s.payload_ptr) return kInvalid;
            totPayload += (size_t(s.payload_bytes) + 7u) & ~size_t(7u);
        }
        if (s.encoding == TENZZA_FIXED_SEG_RLE && s.entry_count > 0u) {
            totRlePrefix += size_t(s.entry_count) + 1u;
        }
        if (s.valid_kind == TENZZA_VALID_BITMASK && s.valid_bytes > 0u) {
            if (!s.valid_bits_ptr) return kInvalid;
            totValidSrc += (size_t(s.valid_bytes) + 7u) & ~size_t(7u);
        }
    }

    DevBuf segsBuf, payBuf, validSrcBuf, rlePrefBuf;
    if (!segsBuf.alloc(size_t(numSegs) * sizeof(DuckFixedSegGpu)) ||
        !payBuf.alloc(totPayload) ||
        !validSrcBuf.alloc(totValidSrc) ||
        !rlePrefBuf.alloc(totRlePrefix * sizeof(uint32_t))) {
        return kAlloc;
    }

    auto *gSegs = static_cast<DuckFixedSegGpu *>(segsBuf.ptr);
    auto *gPay = static_cast<uint8_t *>(payBuf.ptr);
    auto *gValSrc = static_cast<uint8_t *>(validSrcBuf.ptr);
    auto *gRlePref = static_cast<uint32_t *>(rlePrefBuf.ptr);
    std::vector<DuckBpGroupTile> bpGroups;
    std::vector<TzdbTileDesc> otherTiles;

    size_t payOff = 0u, valOff = 0u;
    uint32_t rleOff = 0u;
    for (uint32_t i = 0; i < numSegs; ++i) {
        const auto &s = segs[i];
        DuckFixedSegGpu gs{};
        gs.rowStart = s.row_start;
        gs.rowCount = s.row_count;
        gs.encoding = static_cast<uint32_t>(s.encoding);
        gs.srcWidth = w;
        gs.isSigned = isSigned ? 1u : 0u;
        gs.validKind = s.valid_kind;
        gs.constVal = s.const_val;
        gs.entryCount = s.entry_count;
        gs.auxOff = s.aux_off;

        if ((s.encoding == TENZZA_FIXED_SEG_RLE || s.encoding == TENZZA_FIXED_SEG_BITPACKING ||
             s.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) && s.payload_bytes > 0u) {
            gs.payloadOff = payOff;
            std::memcpy(gPay + payOff, s.payload_ptr, s.payload_bytes);
            payOff += (size_t(s.payload_bytes) + 7u) & ~size_t(7u);
        }
        if (s.encoding == TENZZA_FIXED_SEG_RLE && s.entry_count > 0u) {
            if (size_t(s.aux_off) + size_t(s.entry_count) * sizeof(uint16_t) > s.payload_bytes) {
                return kInvalid;
            }
            gs.rlePrefixOff = rleOff;
            const auto *runLens = reinterpret_cast<const uint16_t *>(s.payload_ptr + s.aux_off);
            uint32_t acc = 0u;
            gRlePref[rleOff++] = 0u;
            for (uint32_t r = 0; r < s.entry_count; ++r) {
                acc += uint32_t(runLens[r]);
                gRlePref[rleOff++] = acc;
            }
        }
        if (s.valid_kind == TENZZA_VALID_BITMASK && s.valid_bytes > 0u) {
            gs.validOff = valOff;
            std::memcpy(gValSrc + valOff, s.valid_bits_ptr, s.valid_bytes);
            valOff += (size_t(s.valid_bytes) + 7u) & ~size_t(7u);
        }
        gSegs[i] = gs;

        if (!s.row_count) continue;
        if (s.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            const uint32_t nGroups = (s.row_count + 2047u) / 2048u;
            if (size_t(nGroups) * 4u > size_t(s.aux_off) || size_t(s.aux_off) > s.payload_bytes) {
                return kInvalid;
            }
            for (uint32_t g = 0; g < nGroups; ++g) {
                bpGroups.push_back(DuckBpGroupTile{i, g});
            }
        } else {
            for (uint32_t off = 0; off < s.row_count; off += 4096u) {
                uint32_t cnt = std::min<uint32_t>(4096u, s.row_count - off);
                otherTiles.push_back(TzdbTileDesc{i, off, cnt, 0u});
            }
        }
    }

    // 2. Allocate transient flat GPU buffer + resident valid bitmap, then decode on Metal 4 GPU!
    void *dFlat = nullptr;
    void *dBits = nullptr;
    auto cleanup = [&] {
        if (dFlat) { tenzza_device_free(dFlat, 0); dFlat = nullptr; }
        if (dBits) { tenzza_device_free(dBits, 0); dBits = nullptr; }
    };
    if (tenzza_device_alloc(std::max<size_t>(16u, flatBytes), &dFlat, 0) != 0 || !dFlat) {
        return kAlloc;
    }
    if (validBytes) {
        if (m8::allocStore(validBytes, &dBits) != 0 || !dBits) {
            cleanup();
            return kAlloc;
        }
    }

    if (!bpGroups.empty()) {
        DevBuf grpBuf;
        if (!grpBuf.alloc(bpGroups.size() * sizeof(DuckBpGroupTile))) { cleanup(); return kAlloc; }
        std::memcpy(grpBuf.ptr, bpGroups.data(), bpGroups.size() * sizeof(DuckBpGroupTile));
        if (!m8::dispatchGroups("fixed_comp_unpack_duckdb_bp", bpGroups.size(), 256u,
                                {segsBuf.ptr, grpBuf.ptr, payBuf.ptr, dFlat})) {
            cleanup();
            return kAlloc;
        }
    }
    if (!otherTiles.empty()) {
        DevBuf tileBuf;
        if (!tileBuf.alloc(otherTiles.size() * sizeof(TzdbTileDesc))) { cleanup(); return kAlloc; }
        std::memcpy(tileBuf.ptr, otherTiles.data(), otherTiles.size() * sizeof(TzdbTileDesc));
        if (!m8::dispatchGroups("fixed_comp_unpack_duckdb_other", otherTiles.size(), 256u,
                                {segsBuf.ptr, tileBuf.ptr, payBuf.ptr, rlePrefBuf.ptr, dFlat})) {
            cleanup();
            return kAlloc;
        }
    }
    if (validWords > 0u) {
        uint32_t nSegsParam = numSegs;
        if (!m8::dispatch("fixed_comp_write_duckdb_valid", validWords,
                          {segsBuf.ptr, validSrcBuf.ptr, dBits}, &nSegsParam, sizeof(nSegsParam))) {
            cleanup();
            return kAlloc;
        }
    }
    if (!m8::flush()) {
        cleanup();
        return kAlloc;
    }

    // 3. Compress flat GPU buffer -> compact 32-row-aligned FOR+BP COL_FIXED_COMP & install!
    int rc = installGpuFixedColumn(key, dFlat, flatBytes, dBits, validBytes, totalRows, w,
                                   isSigned != 0, true, numSegs, TENZZA_COL_FIXED_COMP);
    cleanup();
    return rc;
} catch (...) {
    return kAlloc;
}

int uploadTzdbFixedCol(TenzzaColKey key, const TzdbFixedDecodeChunkDesc *chunks, uint32_t numChunks,
                       const uint8_t *srcBuf, size_t srcTotalBytes, uint64_t totalRows,
                       int32_t hasNull, int32_t colType) try {
    if (totalRows != key.row_count || totalRows > INT32_MAX || (numChunks && !chunks)) {
        return kInvalid;
    }
    uint32_t w = 0u;
    bool isSigned = false, isFloat = false;
    if (!decodeTzdbLogicalType(colType, w, isSigned, isFloat)) return kUnsupported;

    const size_t flatBytes = static_cast<size_t>(totalRows) * size_t(w);
    const size_t validWords = hasNull ? static_cast<size_t>((totalRows + 63ULL) >> 6) : 0u;
    const size_t validBytes = validWords * sizeof(uint64_t);
    if (totalRows == 0u || numChunks == 0u) {
        void *dFlat = nullptr, *dBits = nullptr;
        return installGpuFixedColumn(key, dFlat, 0u, dBits, 0u, 0u, w, isSigned, false,
                                     numChunks, TENZZA_COL_FIXED_COMP);
    }

    void *dFlat = nullptr;
    void *dBits = nullptr;
    auto cleanup = [&] {
        if (dFlat) { tenzza_device_free(dFlat, 0); dFlat = nullptr; }
        if (dBits) { tenzza_device_free(dBits, 0); dBits = nullptr; }
    };
    if (tenzza_device_alloc(std::max<size_t>(16u, flatBytes), &dFlat, 0) != 0 || !dFlat) {
        return kAlloc;
    }
    if (validBytes) {
        if (m8::allocStore(validBytes, &dBits) != 0 || !dBits) { cleanup(); return kAlloc; }
        std::memset(dBits, 0xFF, validBytes);
    }

    int32_t rc = tenzza_tzdb_decode_fixed_batch(
        chunks, numChunks, srcBuf, srcTotalBytes, dFlat, flatBytes,
        static_cast<uint64_t *>(dBits), validBytes, TENZZA_CODEC_FLAG_DST_DEVICE, nullptr);
    if (rc != TENZZA_CODEC_OK) {
        cleanup();
        return kAlloc;
    }

    int irc = installGpuFixedColumn(key, dFlat, flatBytes, dBits, validBytes, totalRows, w,
                                    isSigned, !isFloat, numChunks, TENZZA_COL_FIXED_COMP);
    cleanup();
    return irc;
} catch (...) {
    return kAlloc;
}

int uploadTzdbFixedStream(TenzzaColKey key, const TzdbFixedDecodeChunkDesc *chunks,
                          uint32_t numChunks, uint64_t totalRows, int32_t hasNull, int32_t colType,
                          TenzzaTzdbFixedWaveReadFn waveReadFn, void *waveCtx) try {
    if (totalRows != key.row_count || totalRows > INT32_MAX ||
        (numChunks && (!chunks || !waveReadFn))) {
        return kInvalid;
    }
    uint32_t w = 0u;
    bool isSigned = false, isFloat = false;
    if (!decodeTzdbLogicalType(colType, w, isSigned, isFloat)) return kUnsupported;

    const size_t flatBytes = static_cast<size_t>(totalRows) * size_t(w);
    const size_t validWords = hasNull ? static_cast<size_t>((totalRows + 63ULL) >> 6) : 0u;
    const size_t validBytes = validWords * sizeof(uint64_t);
    if (totalRows == 0u || numChunks == 0u) {
        void *dFlat = nullptr, *dBits = nullptr;
        return installGpuFixedColumn(key, dFlat, 0u, dBits, 0u, 0u, w, isSigned, false,
                                     numChunks, TENZZA_COL_FIXED_COMP);
    }

    // Determine max single chunk size so our UMA wave buffer always fits >= 1 RG cleanly.
    size_t maxChunkBytes = 0u;
    for (uint32_t i = 0; i < numChunks; ++i) {
        const size_t cb = (chunks[i].validity_mode == TZDB_VAL_ALL_NULL)
                              ? 0u
                              : size_t(chunks[i].outer_codec == TENZZA_CODEC_ZSTD
                                           ? std::max(chunks[i].compressed_bytes, chunks[i].uncompressed_bytes)
                                           : chunks[i].compressed_bytes);
        maxChunkBytes = std::max(maxChunkBytes, cb);
    }
    constexpr size_t kDefaultWaveCap = 64ULL << 20;
    const size_t waveCap =
        std::max<size_t>(kDefaultWaveCap, ((maxChunkBytes + 65535u) & ~size_t(65535u)) + 4096u);

    // Zero-copy Apple UMA wave buffer: waveReadFn reads directly into shared MTLBuffer!
    DevBuf waveBuf;
    if (!waveBuf.alloc(waveCap)) return kAlloc;

    void *dFlat = nullptr;
    void *dBits = nullptr;
    auto cleanup = [&] {
        if (dFlat) { tenzza_device_free(dFlat, 0); dFlat = nullptr; }
        if (dBits) { tenzza_device_free(dBits, 0); dBits = nullptr; }
    };
    if (tenzza_device_alloc(std::max<size_t>(16u, flatBytes), &dFlat, 0) != 0 || !dFlat) {
        return kAlloc;
    }
    if (validBytes) {
        if (m8::allocStore(validBytes, &dBits) != 0 || !dBits) { cleanup(); return kAlloc; }
        std::memset(dBits, 0xFF, validBytes);
    }

    const size_t targetWaveBytes = (waveCap >= (8ULL << 20)) ? (waveCap - (4ULL << 20)) : waveCap;
    std::vector<TzdbFixedDecodeChunkDesc> waveDescs;
    uint32_t rg = 0u;
    while (rg < numChunks) {
        const uint32_t rgBegin = rg;
        size_t est = 0u;
        while (rg < numChunks) {
            const size_t rawB = (chunks[rg].outer_codec == TENZZA_CODEC_ZSTD)
                                    ? std::max(chunks[rg].compressed_bytes, chunks[rg].uncompressed_bytes)
                                    : chunks[rg].compressed_bytes;
            const size_t cb = (chunks[rg].validity_mode == TZDB_VAL_ALL_NULL)
                                  ? 0u
                                  : ((size_t(rawB) + 4095u) & ~size_t(4095u));
            if (rg > rgBegin && est + cb > targetWaveBytes) break;
            est += cb;
            ++rg;
        }
        const uint32_t wn = rg - rgBegin;
        waveDescs.assign(chunks + rgBegin, chunks + rg);
        size_t bytesWritten = 0u;
        int rrc = waveReadFn(waveCtx, rgBegin, rg, static_cast<uint8_t *>(waveBuf.ptr), waveCap,
                             waveDescs.data(), &bytesWritten);
        if (rrc != 0 || bytesWritten > waveCap) {
            cleanup();
            return kAlloc;
        }
        int32_t drc = tenzza_tzdb_decode_fixed_batch(
            waveDescs.data(), wn, static_cast<const uint8_t *>(waveBuf.ptr), bytesWritten, dFlat,
            flatBytes, static_cast<uint64_t *>(dBits), validBytes,
            TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE, nullptr);
        if (drc != TENZZA_CODEC_OK) {
            cleanup();
            return kAlloc;
        }
    }

    int irc = installGpuFixedColumn(key, dFlat, flatBytes, dBits, validBytes, totalRows, w,
                                    isSigned, !isFloat, numChunks, TENZZA_COL_FIXED_COMP);
    cleanup();
    return irc;
} catch (...) {
    return kAlloc;
}

} // namespace m8
