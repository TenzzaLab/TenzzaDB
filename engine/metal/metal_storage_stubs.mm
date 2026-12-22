// SPDX-License-Identifier: Apache-2.0
// Apple Silicon Metal 4 / UMA Storage, Lakehouse Direct I/O, Parquet Page Decode & TZDB Bridge.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

int32_t tenzza_lakehouse_io_probe_transport(int32_t device) {
    if (device) return TENZZA_ERR_INVALID_ARG;
    return TENZZA_IO_TRANSPORT_PREAD;
}

int32_t tenzza_lakehouse_io_read_batch(const TenzzaLakehouseIoReadReq *requests, uint32_t count,
                                       TenzzaStream, int32_t *transport, int32_t device) {
    if (device || (count && !requests)) return TENZZA_ERR_INVALID_ARG;
    if (transport) *transport = TENZZA_IO_TRANSPORT_PREAD;
    for (uint32_t index = 0; index < count; ++index) {
        const auto &request = requests[index];
        if (!request.byte_length) continue;
        size_t offset = 0;
        auto buffer = m8::resolve(request.d_dst_buf, offset);
        if (!buffer || request.flags || request.byte_length > buffer.length - offset ||
            request.file_offset > INT64_MAX - request.byte_length) return TENZZA_ERR_INVALID_ARG;
        auto dst = static_cast<uint8_t *>(buffer.contents) + offset;
        uint64_t done = 0;
        while (done < request.byte_length) {
            if (m8::cancelled()) return TENZZA_ERR_CANCELLED;
            ssize_t nread = pread(request.fd, dst + done, request.byte_length - done,
                                  request.file_offset + done);
            if (nread < 0 && errno == EINTR) continue;
            if (nread <= 0) return TENZZA_ERR_CORRUPT_INPUT;
            done += static_cast<uint64_t>(nread);
        }
    }
    return TENZZA_OK;
}

void tenzza_lakehouse_io_release_fd(int32_t) {
    // macOS pread transport does not retain per-fd handles beyond the caller's fd.
}

uint32_t tenzza_codec_probe() { return TENZZA_CODEC_CAP_SNAPPY | TENZZA_CODEC_CAP_LZ4_RAW; }
namespace m8 { const TenzzaColumnStoreAPI *residentStore(); }
const TenzzaColumnStoreAPI *tenzza_storage_column_store_api() { return m8::residentStore(); }
void tenzza_storage_local_dict_weights_destroy(void *) {}

int32_t tenzza_codec_decompress_batch(const TenzzaCodecPageDesc *pages, uint32_t count,
    const uint8_t *src, size_t srcSize, uint8_t *dst, size_t dstSize, uint32_t flags,
    TenzzaStream, uint32_t *actual, int32_t *status) try {
    if (!count) return 0;
    if (!pages || !src || !dst || flags > 3) return TENZZA_CODEC_ERR_INVALID_ARG;
    std::vector<std::pair<size_t, size_t>> spans;
    for (uint32_t idx = 0; idx < count; ++idx) {
        auto &page = pages[idx];
        if (page.flags || page.src_offset > srcSize || page.compressed_bytes > srcSize - page.src_offset ||
            page.dst_offset > dstSize || page.expected_uncompressed_bytes > dstSize - page.dst_offset)
            return TENZZA_CODEC_ERR_INVALID_ARG;
        if (page.codec < 0 || page.codec > TENZZA_CODEC_LZ4_RAW) return TENZZA_CODEC_ERR_UNSUPPORTED;
        if (page.expected_uncompressed_bytes) {
            spans.emplace_back(page.dst_offset, page.dst_offset + page.expected_uncompressed_bytes);
        }
    }
    std::sort(spans.begin(), spans.end());
    for (size_t idx = 1; idx < spans.size(); ++idx)
        if (spans[idx].first < spans[idx - 1].second) return TENZZA_CODEC_ERR_INVALID_ARG;
    struct Scratch {
        void *ptr = nullptr;
        ~Scratch() { if (ptr) tenzza_device_free(ptr, 0); }
        bool alloc(size_t bytes) { return !tenzza_device_alloc(std::max<size_t>(bytes, 1), &ptr, 0); }
    } descriptors, source, output, results;
    static_assert(sizeof(*pages) == 32);
    if (!descriptors.alloc(sizeof(*pages) * count) || !source.alloc(srcSize) || !output.alloc(dstSize) ||
        !results.alloc(count * sizeof(int32_t))) return TENZZA_CODEC_ERR_DEVICE;
    size_t offset = 0;
    if (flags & TENZZA_CODEC_FLAG_SRC_DEVICE) {
        auto buffer = m8::resolve(src, offset);
        if (!buffer || srcSize > buffer.length - offset) return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (flags & TENZZA_CODEC_FLAG_DST_DEVICE) {
        auto buffer = m8::resolve(dst, offset);
        if (!buffer || dstSize > buffer.length - offset) return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    std::memcpy(descriptors.ptr, pages, sizeof(*pages) * count);
    std::memcpy(source.ptr, src, srcSize);
    if (!m8::dispatch("decode_pages", count, {descriptors.ptr, source.ptr, output.ptr, results.ptr}))
        return TENZZA_CODEC_ERR_DEVICE;
    int result = 0;
    for (uint32_t idx = 0; idx < count; ++idx) {
        auto &page = pages[idx];
        int rc = static_cast<int32_t *>(results.ptr)[idx];
        if (status) status[idx] = rc;
        if (actual) actual[idx] = rc ? 0 : page.expected_uncompressed_bytes;
        if (rc) result = rc;
        else std::memcpy(dst + page.dst_offset, static_cast<uint8_t *>(output.ptr) + page.dst_offset,
                         page.expected_uncompressed_bytes);
    }
    return result;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}

int32_t tenzza_codec_compress_batch(const TenzzaCodecCompressPageDesc *, uint32_t, const uint8_t *,
                                    size_t, uint8_t *, size_t, uint32_t, TenzzaStream, uint32_t *,
                                    int32_t *) {
    return TENZZA_CODEC_ERR_UNSUPPORTED;
}

// ============================================================================
// TZDB Storage Codec & Delta Bitmask Support on Apple Silicon UMA
// ============================================================================

int32_t tenzza_tzdb_encode_fixed_batch(const TzdbFixedEncodeInput *, uint32_t, uint32_t, uint32_t,
                                       TenzzaStream, uint8_t *, size_t, TzdbChunkDesc *, size_t *) {
    // Signal tzdb_parallel_writer to use its built-in multi-core CPU encoder cleanly.
    return TENZZA_CODEC_ERR_DEVICE;
}

int32_t tenzza_tzdb_encode_varchar_rg(const TzdbVarcharEncodeInput *, uint32_t, uint32_t,
                                      TenzzaStream, uint8_t *, size_t, TzdbChunkDesc *) {
    // Signal tzdb_parallel_writer to use its built-in multi-core CPU encoder cleanly.
    return TENZZA_CODEC_ERR_DEVICE;
}

int32_t tenzza_tzdb_decode_fixed_batch(const TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
                                       const uint8_t *src_buf, size_t src_total_bytes,
                                       void *dst_values, size_t dst_values_bytes,
                                       uint64_t *dst_valid_bits, size_t dst_valid_bytes,
                                       uint32_t, TenzzaStream) try {
    if (!num_chunks) return TENZZA_CODEC_OK;
    if (!chunks || !src_buf || !dst_values) return TENZZA_CODEC_ERR_INVALID_ARG;
    m8::flush();
    for (uint32_t i = 0; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.src_offset > src_total_bytes || c.compressed_bytes > src_total_bytes - c.src_offset) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        const size_t val_off = size_t(c.dst_row_offset) * c.elem_bytes;
        const size_t val_len = size_t(c.row_count) * c.elem_bytes;
        if (val_off > dst_values_bytes || val_len > dst_values_bytes - val_off) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        uint64_t *v_dst = nullptr;
        std::vector<uint64_t> tmp_valid;
        if (dst_valid_bits) {
            if ((c.dst_row_offset & 63ull) == 0ull) {
                const size_t woff = size_t(c.dst_row_offset >> 6u);
                const size_t wneed = ((size_t(c.row_count) + 63u) / 64u) * 8u;
                if (woff * 8u + wneed > dst_valid_bytes) return TENZZA_CODEC_ERR_INVALID_ARG;
                v_dst = dst_valid_bits + woff;
            } else {
                tmp_valid.assign((size_t(c.row_count) + 63u) / 64u, 0ull);
                v_dst = tmp_valid.data();
            }
        }
        int32_t rc = tenzza_cpu_tzdb_decode_fixed_chunk(
            &c, src_buf + c.src_offset, static_cast<uint8_t *>(dst_values) + val_off, v_dst);
        if (rc != TENZZA_CODEC_OK) return rc;
        if (dst_valid_bits && !tmp_valid.empty()) {
            for (uint32_t r = 0; r < c.row_count; ++r) {
                const bool bit = ((tmp_valid[r >> 6u] >> (r & 63u)) & 1ull) != 0ull;
                const uint64_t gr = c.dst_row_offset + r;
                if (bit) dst_valid_bits[gr >> 6u] |= (1ull << (gr & 63u));
                else dst_valid_bits[gr >> 6u] &= ~(1ull << (gr & 63u));
            }
        }
    }
    return TENZZA_CODEC_OK;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}

int32_t tenzza_tzdb_decode_varchar_batch(const TzdbVarcharDecodeChunkDesc *, uint32_t,
                                         const uint8_t *, size_t, TzdbVarcharDecodedBatchOut *,
                                         uint32_t, TenzzaStream) {
    return TENZZA_CODEC_ERR_DEVICE;
}

int32_t tenzza_tzdb_compress_outer_blob(const uint8_t *, uint32_t, uint32_t, TenzzaStream,
                                        uint8_t *, size_t, uint8_t *, uint32_t *) {
    return TENZZA_CODEC_ERR_DEVICE;
}

int32_t tenzza_storage_arena_pool_stats(TenzzaArenaPoolStats *stats_out) {
    if (!stats_out) return TENZZA_ERR_INVALID_ARG;
    std::memset(stats_out, 0, sizeof(*stats_out));
    return TENZZA_OK;
}

int32_t tenzza_storage_local_dict_weights_prepare(uint64_t, uint64_t, uint32_t, const uint64_t *,
                                                  uint64_t, uint64_t, TenzzaLocalDictWeightsPlan *,
                                                  void **, int32_t) {
    return TENZZA_ERR_UNSUPPORTED;
}

int32_t tenzza_storage_local_dict_weights_materialize(void *, void *, uint32_t *, uint32_t *,
                                                      uint64_t *, int64_t *, int32_t) {
    return TENZZA_ERR_UNSUPPORTED;
}

int32_t tenzza_tzdb_delta_build_alive_row_ids(const uint64_t *d_delete_bits, uint64_t row_offset,
                                              uint64_t row_count, uint32_t *d_alive_row_ids_out,
                                              uint64_t *h_alive_count_out, int32_t device_id) {
    if (device_id || !h_alive_count_out || (row_count && !d_alive_row_ids_out)) {
        return TENZZA_ERR_INVALID_ARG;
    }
    m8::flush();
    uint64_t count = 0;
    for (uint64_t r = 0; r < row_count; ++r) {
        const uint64_t gr = row_offset + r;
        const bool deleted = d_delete_bits && (((d_delete_bits[gr >> 6u] >> (gr & 63u)) & 1ull) != 0ull);
        if (!deleted) {
            d_alive_row_ids_out[count++] = static_cast<uint32_t>(r);
        }
    }
    *h_alive_count_out = count;
    return TENZZA_OK;
}

int32_t tenzza_tzdb_delta_mask_filter_bits(uint64_t *d_filter_bits_inout,
                                           const uint64_t *d_delete_bits, uint64_t row_offset,
                                           uint64_t row_count, int32_t device_id) {
    if (device_id || (row_count && !d_filter_bits_inout)) return TENZZA_ERR_INVALID_ARG;
    if (!row_count || !d_delete_bits) return TENZZA_OK;
    m8::flush();
    for (uint64_t r = 0; r < row_count; ++r) {
        const uint64_t gr = row_offset + r;
        if (((d_delete_bits[gr >> 6u] >> (gr & 63u)) & 1ull) != 0ull) {
            d_filter_bits_inout[r >> 6u] &= ~(1ull << (r & 63u));
        }
    }
    return TENZZA_OK;
}

// ============================================================================
// Direct UMA Parquet Inner Page Batch Decoder (Zero Host Bounce on Apple UMA)
// ============================================================================

namespace {

bool pqReadUleb128(const uint8_t *buf, size_t len, size_t &pos, uint64_t &out) {
    out = 0;
    unsigned shift = 0;
    while (pos < len && shift < 64u) {
        uint8_t b = buf[pos++];
        out |= uint64_t(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) return true;
        shift += 7u;
    }
    return false;
}

bool pqReadZigzag(const uint8_t *buf, size_t len, size_t &pos, int64_t &out) {
    uint64_t u = 0;
    if (!pqReadUleb128(buf, len, pos, u)) return false;
    out = static_cast<int64_t>((u >> 1u) ^ (~(u & 1ull) + 1ull));
    return true;
}

bool pqDecodeRleBitpacked(const uint8_t *buf, size_t len, uint32_t bitWidth, uint32_t maxValues,
                          std::vector<uint32_t> &out) {
    out.clear();
    out.reserve(maxValues);
    if (bitWidth == 0u) {
        out.assign(maxValues, 0u);
        return true;
    }
    if (bitWidth > 32u) return false;
    const uint64_t mask = (bitWidth == 32u) ? 0xFFFFFFFFull : ((1ull << bitWidth) - 1ull);
    size_t pos = 0;
    while (out.size() < maxValues && pos < len) {
        uint64_t hdr = 0;
        if (!pqReadUleb128(buf, len, pos, hdr)) return false;
        if ((hdr & 1ull) == 0ull) {
            const uint32_t runLen = static_cast<uint32_t>(hdr >> 1u);
            const uint32_t nBytes = (bitWidth + 7u) / 8u;
            if (pos + nBytes > len) return false;
            uint32_t val = 0;
            for (uint32_t b = 0; b < nBytes; ++b) val |= uint32_t(buf[pos++]) << (b * 8u);
            const uint32_t take = std::min<uint32_t>(runLen, maxValues - uint32_t(out.size()));
            out.insert(out.end(), take, val);
        } else {
            const uint32_t groups = static_cast<uint32_t>(hdr >> 1u);
            const uint64_t totalVals = uint64_t(groups) * 8ull;
            const size_t needBytes = size_t((totalVals * bitWidth + 7ull) / 8ull);
            if (pos + needBytes > len) return false;
            uint64_t bitBuf = 0;
            unsigned bitsInBuf = 0;
            size_t bpos = pos;
            for (uint64_t i = 0; i < totalVals && out.size() < maxValues; ++i) {
                while (bitsInBuf < bitWidth && bpos < pos + needBytes) {
                    bitBuf |= uint64_t(buf[bpos++]) << bitsInBuf;
                    bitsInBuf += 8u;
                }
                out.push_back(static_cast<uint32_t>(bitBuf & mask));
                bitBuf >>= bitWidth;
                bitsInBuf -= bitWidth;
            }
            pos += needBytes;
        }
    }
    return out.size() == maxValues;
}

bool pqDecodeDeltaBinaryPacked(const uint8_t *buf, size_t len, uint32_t expectedVals,
                               std::vector<int64_t> &out) {
    out.clear();
    if (!expectedVals) return true;
    size_t pos = 0;
    uint64_t blockSize = 0, miniBlocksPerBlock = 0, totalCount = 0;
    int64_t firstVal = 0;
    if (!pqReadUleb128(buf, len, pos, blockSize) ||
        !pqReadUleb128(buf, len, pos, miniBlocksPerBlock) ||
        !pqReadUleb128(buf, len, pos, totalCount) ||
        !pqReadZigzag(buf, len, pos, firstVal)) {
        return false;
    }
    if (!miniBlocksPerBlock || (blockSize % miniBlocksPerBlock) != 0u) return false;
    const uint64_t valsPerMini = blockSize / miniBlocksPerBlock;
    out.reserve(expectedVals);
    out.push_back(firstVal);
    int64_t cur = firstVal;
    while (out.size() < expectedVals && pos < len) {
        int64_t minDelta = 0;
        if (!pqReadZigzag(buf, len, pos, minDelta)) return false;
        if (pos + miniBlocksPerBlock > len) return false;
        const uint8_t *bwArr = buf + pos;
        pos += static_cast<size_t>(miniBlocksPerBlock);
        for (uint64_t mb = 0; mb < miniBlocksPerBlock && out.size() < expectedVals; ++mb) {
            const uint32_t bw = bwArr[mb];
            if (bw > 64u) return false;
            const size_t mbBytes = size_t((valsPerMini * bw + 7ull) / 8ull);
            if (pos + mbBytes > len) return false;
            uint64_t bitBuf = 0;
            unsigned bitsInBuf = 0;
            size_t bpos = pos;
            for (uint64_t i = 0; i < valsPerMini && out.size() < expectedVals; ++i) {
                uint64_t delta = 0;
                if (bw > 0u) {
                    uint32_t rem = bw;
                    unsigned shift = 0;
                    while (rem > 0u) {
                        if (bitsInBuf == 0u) {
                            bitBuf = buf[bpos++];
                            bitsInBuf = 8u;
                        }
                        const unsigned take = std::min<unsigned>(rem, bitsInBuf);
                        const uint64_t m = (take == 64u) ? ~0ull : ((1ull << take) - 1ull);
                        delta |= (bitBuf & m) << shift;
                        bitBuf >>= take;
                        bitsInBuf -= take;
                        shift += take;
                        rem -= take;
                    }
                }
                cur = static_cast<int64_t>(uint64_t(cur) + uint64_t(minDelta) + delta);
                out.push_back(cur);
            }
            pos += mbBytes;
        }
    }
    return out.size() == expectedVals;
}

size_t dtypeWidthBytes(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return 1;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16: return 2;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32: return 4;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64: return 8;
    case TENZZA_DTYPE_I128: return 16;
    default: return 0;
    }
}

void writeFixedElem(uint8_t *dstBase, uint64_t row, int32_t dstDtype,
                    const uint8_t *srcElem, uint16_t physWidth, bool isFlba) {
    const size_t dstW = dtypeWidthBytes(dstDtype);
    uint8_t *dp = dstBase + row * dstW;
    if (isFlba && dstDtype == TENZZA_DTYPE_I128) {
        // Big-endian signed two's complement Parquet FLBA decimal -> little-endian int128
        const bool neg = physWidth > 0u && (srcElem[0] & 0x80u) != 0u;
        std::memset(dp, neg ? 0xFF : 0x00, 16);
        const uint16_t n = std::min<uint16_t>(physWidth, 16u);
        for (uint16_t i = 0; i < n; ++i) dp[i] = srcElem[n - 1u - i];
        return;
    }
    if (isFlba && (dstDtype == TENZZA_DTYPE_I64 || dstDtype == TENZZA_DTYPE_I32)) {
        const bool neg = physWidth > 0u && (srcElem[0] & 0x80u) != 0u;
        int64_t v = neg ? -1LL : 0LL;
        for (uint16_t i = 0; i < physWidth; ++i) v = (v << 8) | srcElem[i];
        std::memcpy(dp, &v, dstW);
        return;
    }
    if (physWidth == dstW) {
        std::memcpy(dp, srcElem, dstW);
    } else if (physWidth == 4u && dstW == 8u) {
        int32_t v32 = 0;
        std::memcpy(&v32, srcElem, 4);
        int64_t v64 = (dstDtype == TENZZA_DTYPE_U64) ? int64_t(uint32_t(v32)) : int64_t(v32);
        std::memcpy(dp, &v64, 8);
    } else if (physWidth == 4u && dstW < 4u) {
        std::memcpy(dp, srcElem, dstW);
    } else {
        std::memset(dp, 0, dstW);
        std::memcpy(dp, srcElem, std::min<size_t>(physWidth, dstW));
    }
}

} // namespace

int32_t tenzza_parquet_decode_page_batch(const TenzzaParquetPageDecodeReq *pages,
                                         uint32_t num_pages,
                                         const TenzzaParquetColDecodeOut *col_out,
                                         TenzzaStream, int32_t device_id) try {
    if (device_id || !col_out || (num_pages && !pages)) return TENZZA_ERR_INVALID_ARG;
    m8::flush();
    if (col_out->h_out_null_count) *col_out->h_out_null_count = 0ull;
    if (!num_pages || !col_out->total_rows) return TENZZA_OK;

    const bool isVarchar = (col_out->dst_dtype == TENZZA_DTYPE_VARCHAR);
    const bool emitDictCodesOnly = isVarchar && ((col_out->flags & 1u) != 0u);
    const size_t dstW = isVarchar ? 0u : dtypeWidthBytes(col_out->dst_dtype);
    if (!isVarchar && !dstW) return TENZZA_ERR_UNSUPPORTED;

    // Pre-parse VARCHAR dictionary table once if needed for flat emission
    std::vector<uint32_t> dictOffs, dictLens;
    if (isVarchar && !emitDictCodesOnly && col_out->d_dict_bytes && col_out->dict_num_values) {
        dictOffs.resize(col_out->dict_num_values);
        dictLens.resize(col_out->dict_num_values);
        size_t pos = 0;
        for (uint32_t d = 0; d < col_out->dict_num_values; ++d) {
            if (pos + 4u > col_out->dict_byte_len) return TENZZA_ERR_CORRUPT_INPUT;
            uint32_t sl = 0;
            std::memcpy(&sl, col_out->d_dict_bytes + pos, 4);
            pos += 4u;
            if (pos + sl > col_out->dict_byte_len) return TENZZA_ERR_CORRUPT_INPUT;
            dictOffs[d] = uint32_t(pos);
            dictLens[d] = sl;
            pos += sl;
        }
    }

    if (col_out->d_out_valid_bits) {
        std::memset(col_out->d_out_valid_bits, 0xFF,
                    size_t((col_out->total_rows + 63ull) / 64ull) * 8u);
    }

    uint64_t totalNulls = 0ull;
    uint64_t strWritePos = 0ull;

    for (uint32_t pi = 0; pi < num_pages; ++pi) {
        const auto &p = pages[pi];
        if (!p.num_values) continue;
        if (uint64_t(p.row_offset) + p.num_values > col_out->total_rows) return TENZZA_ERR_INVALID_ARG;
        if (p.encoding > TENZZA_PQ_ENC_BYTE_STREAM_SPLIT) return TENZZA_ERR_UNSUPPORTED;
        if (emitDictCodesOnly && p.encoding != TENZZA_PQ_ENC_RLE_DICTIONARY) return TENZZA_ERR_UNSUPPORTED;

        const bool hasNulls = (p.flags & 1u) != 0u;
        const bool isV2Def = (p.flags & 2u) != 0u;
        const bool isFlba = (p.flags & 4u) != 0u;

        std::vector<uint32_t> defLevels;
        uint32_t nonNullCount = p.num_values;
        if (hasNulls && p.d_def_bytes && p.def_byte_len > 0u) {
            const uint8_t *defPtr = p.d_def_bytes;
            size_t defLen = p.def_byte_len;
            if (!isV2Def) {
                if (defLen < 4u) return TENZZA_ERR_CORRUPT_INPUT;
                uint32_t l32 = 0;
                std::memcpy(&l32, defPtr, 4);
                defPtr += 4u;
                defLen = std::min<size_t>(defLen - 4u, l32);
            }
            if (!pqDecodeRleBitpacked(defPtr, defLen, 1u, p.num_values, defLevels)) {
                return TENZZA_ERR_CORRUPT_INPUT;
            }
            nonNullCount = 0u;
            for (uint32_t i = 0; i < p.num_values; ++i) {
                if (defLevels[i]) {
                    ++nonNullCount;
                } else {
                    ++totalNulls;
                    if (col_out->d_out_valid_bits) {
                        const uint64_t gr = uint64_t(p.row_offset) + i;
                        col_out->d_out_valid_bits[gr >> 6u] &= ~(1ull << (gr & 63u));
                    }
                }
            }
        }

        if (p.encoding == TENZZA_PQ_ENC_RLE_DICTIONARY) {
            if (!p.d_page_bytes && nonNullCount > 0u) return TENZZA_ERR_INVALID_ARG;
            uint32_t bw = p.dict_bit_width;
            const uint8_t *rlePtr = p.d_page_bytes;
            size_t rleLen = p.page_byte_len;
            if (nonNullCount > 0u && bw == 0u) {
                if (rleLen < 1u) return TENZZA_ERR_CORRUPT_INPUT;
                bw = rlePtr[0];
                ++rlePtr;
                --rleLen;
            }
            std::vector<uint32_t> codes;
            if (nonNullCount > 0u && !pqDecodeRleBitpacked(rlePtr, rleLen, bw, nonNullCount, codes)) {
                return TENZZA_ERR_CORRUPT_INPUT;
            }
            uint32_t ci = 0u;
            if (emitDictCodesOnly) {
                for (uint32_t i = 0; i < p.num_values; ++i) {
                    const uint64_t gr = uint64_t(p.row_offset) + i;
                    const bool valid = defLevels.empty() || defLevels[i] != 0u;
                    col_out->d_out_offsets[gr] = valid ? codes[ci++] : 0xFFFFFFFFu;
                }
            } else if (isVarchar) {
                auto *dstBytes = static_cast<uint8_t *>(col_out->d_out_data);
                for (uint32_t i = 0; i < p.num_values; ++i) {
                    const uint64_t gr = uint64_t(p.row_offset) + i;
                    col_out->d_out_offsets[gr] = uint32_t(strWritePos);
                    const bool valid = defLevels.empty() || defLevels[i] != 0u;
                    if (!valid) {
                        if (col_out->d_out_lengths) col_out->d_out_lengths[gr] = 0u;
                        continue;
                    }
                    const uint32_t c = codes[ci++];
                    if (c >= col_out->dict_num_values) return TENZZA_ERR_CORRUPT_INPUT;
                    const uint32_t sl = dictLens[c];
                    if (strWritePos + sl > col_out->out_data_cap_bytes) return TENZZA_ERR_BUFFER_TOO_SMALL;
                    if (sl) std::memcpy(dstBytes + strWritePos, col_out->d_dict_bytes + dictOffs[c], sl);
                    strWritePos += sl;
                    if (col_out->d_out_lengths) col_out->d_out_lengths[gr] = sl;
                }
            } else {
                const uint16_t pw = p.physical_byte_width ? p.physical_byte_width : uint16_t(dstW);
                auto *dstBase = static_cast<uint8_t *>(col_out->d_out_data);
                for (uint32_t i = 0; i < p.num_values; ++i) {
                    const uint64_t gr = uint64_t(p.row_offset) + i;
                    const bool valid = defLevels.empty() || defLevels[i] != 0u;
                    if (!valid) {
                        std::memset(dstBase + gr * dstW, 0, dstW);
                        continue;
                    }
                    const uint32_t c = codes[ci++];
                    if (c >= col_out->dict_num_values || uint64_t(c + 1u) * pw > col_out->dict_byte_len) {
                        return TENZZA_ERR_CORRUPT_INPUT;
                    }
                    writeFixedElem(dstBase, gr, col_out->dst_dtype,
                                   col_out->d_dict_bytes + size_t(c) * pw, pw, isFlba);
                }
            }
        } else if (p.encoding == TENZZA_PQ_ENC_PLAIN) {
            if (isVarchar) {
                auto *dstBytes = static_cast<uint8_t *>(col_out->d_out_data);
                size_t pos = 0;
                for (uint32_t i = 0; i < p.num_values; ++i) {
                    const uint64_t gr = uint64_t(p.row_offset) + i;
                    col_out->d_out_offsets[gr] = uint32_t(strWritePos);
                    const bool valid = defLevels.empty() || defLevels[i] != 0u;
                    if (!valid) {
                        if (col_out->d_out_lengths) col_out->d_out_lengths[gr] = 0u;
                        continue;
                    }
                    if (pos + 4u > p.page_byte_len) return TENZZA_ERR_CORRUPT_INPUT;
                    uint32_t sl = 0;
                    std::memcpy(&sl, p.d_page_bytes + pos, 4);
                    pos += 4u;
                    if (pos + sl > p.page_byte_len) return TENZZA_ERR_CORRUPT_INPUT;
                    if (strWritePos + sl > col_out->out_data_cap_bytes) return TENZZA_ERR_BUFFER_TOO_SMALL;
                    if (sl) std::memcpy(dstBytes + strWritePos, p.d_page_bytes + pos, sl);
                    pos += sl;
                    strWritePos += sl;
                    if (col_out->d_out_lengths) col_out->d_out_lengths[gr] = sl;
                }
            } else if (col_out->dst_dtype == TENZZA_DTYPE_BOOL) {
                auto *dstBase = static_cast<uint8_t *>(col_out->d_out_data);
                uint32_t vi = 0u;
                for (uint32_t i = 0; i < p.num_values; ++i) {
                    const uint64_t gr = uint64_t(p.row_offset) + i;
                    const bool valid = defLevels.empty() || defLevels[i] != 0u;
                    if (!valid) {
                        dstBase[gr] = 0u;
                    } else {
                        if ((vi >> 3u) >= p.page_byte_len) return TENZZA_ERR_CORRUPT_INPUT;
                        dstBase[gr] = (p.d_page_bytes[vi >> 3u] >> (vi & 7u)) & 1u;
                        ++vi;
                    }
                }
            } else {
                const uint16_t pw = p.physical_byte_width ? p.physical_byte_width : uint16_t(dstW);
                auto *dstBase = static_cast<uint8_t *>(col_out->d_out_data);
                uint32_t vi = 0u;
                for (uint32_t i = 0; i < p.num_values; ++i) {
                    const uint64_t gr = uint64_t(p.row_offset) + i;
                    const bool valid = defLevels.empty() || defLevels[i] != 0u;
                    if (!valid) {
                        std::memset(dstBase + gr * dstW, 0, dstW);
                    } else {
                        if (size_t(vi + 1u) * pw > p.page_byte_len) return TENZZA_ERR_CORRUPT_INPUT;
                        writeFixedElem(dstBase, gr, col_out->dst_dtype,
                                       p.d_page_bytes + size_t(vi) * pw, pw, isFlba);
                        ++vi;
                    }
                }
            }
        } else if (p.encoding == TENZZA_PQ_ENC_DELTA_BINARY_PACKED) {
            if (isVarchar) return TENZZA_ERR_UNSUPPORTED;
            std::vector<int64_t> vals;
            if (!pqDecodeDeltaBinaryPacked(p.d_page_bytes, p.page_byte_len, nonNullCount, vals)) {
                return TENZZA_ERR_CORRUPT_INPUT;
            }
            auto *dstBase = static_cast<uint8_t *>(col_out->d_out_data);
            uint32_t vi = 0u;
            for (uint32_t i = 0; i < p.num_values; ++i) {
                const uint64_t gr = uint64_t(p.row_offset) + i;
                const bool valid = defLevels.empty() || defLevels[i] != 0u;
                if (!valid) {
                    std::memset(dstBase + gr * dstW, 0, dstW);
                } else {
                    const int64_t v = vals[vi++];
                    std::memcpy(dstBase + gr * dstW, &v, std::min<size_t>(dstW, 8u));
                }
            }
        } else if (p.encoding == TENZZA_PQ_ENC_BYTE_STREAM_SPLIT) {
            if (isVarchar) return TENZZA_ERR_UNSUPPORTED;
            const uint16_t pw = p.physical_byte_width ? p.physical_byte_width : uint16_t(dstW);
            if (size_t(nonNullCount) * pw > p.page_byte_len) return TENZZA_ERR_CORRUPT_INPUT;
            auto *dstBase = static_cast<uint8_t *>(col_out->d_out_data);
            uint8_t elem[16]{};
            uint32_t vi = 0u;
            for (uint32_t i = 0; i < p.num_values; ++i) {
                const uint64_t gr = uint64_t(p.row_offset) + i;
                const bool valid = defLevels.empty() || defLevels[i] != 0u;
                if (!valid) {
                    std::memset(dstBase + gr * dstW, 0, dstW);
                } else {
                    for (uint16_t b = 0; b < pw && b < 16u; ++b) {
                        elem[b] = p.d_page_bytes[size_t(b) * nonNullCount + vi];
                    }
                    writeFixedElem(dstBase, gr, col_out->dst_dtype, elem, pw, isFlba);
                    ++vi;
                }
            }
        }
    }

    if (isVarchar && !emitDictCodesOnly && col_out->d_out_offsets) {
        col_out->d_out_offsets[col_out->total_rows] = uint32_t(strWritePos);
    }
    if (col_out->h_out_null_count) *col_out->h_out_null_count = totalNulls;
    return TENZZA_OK;
} catch (...) {
    return TENZZA_ERR_DEVICE_ALLOC;
}
