// SPDX-License-Identifier: Apache-2.0
// The floating-point metadata changes are licensed under LicenseRef-MITNAR-1.0.
// Public `.tzdb` type/codec helpers, CPU chunk decoders, vector writers, and column statistics.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_float_bounds.hpp"
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

// ============================================================================
// Public Type, Codec & Formatting Helpers
// ============================================================================

bool LogicalTypeToTzdbSchema(const std::string &col_name, const LogicalType &lt,
                             TzdbColSchema &out, std::string &err) {
    std::memset(&out, 0, sizeof(out));
    if (col_name.size() >= TZDB_COL_NAME_MAX) {
        err = "tzdb column name exceeds 127 bytes: " + col_name;
        return false;
    }
    std::memcpy(out.name, col_name.data(), col_name.size());
    out.name[col_name.size()] = '\0';
    out.nullable = 1u;

    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN:
        out.logical_type = TZDB_TYPE_BOOL;
        out.type_width = 1u;
        return true;
    case LogicalTypeId::TINYINT:
        out.logical_type = TZDB_TYPE_INT8;
        out.type_width = 1u;
        return true;
    case LogicalTypeId::SMALLINT:
        out.logical_type = TZDB_TYPE_INT16;
        out.type_width = 2u;
        return true;
    case LogicalTypeId::INTEGER:
        out.logical_type = TZDB_TYPE_INT32;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::BIGINT:
        out.logical_type = TZDB_TYPE_INT64;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::UTINYINT:
        out.logical_type = TZDB_TYPE_UINT8;
        out.type_width = 1u;
        return true;
    case LogicalTypeId::USMALLINT:
        out.logical_type = TZDB_TYPE_UINT16;
        out.type_width = 2u;
        return true;
    case LogicalTypeId::UINTEGER:
        out.logical_type = TZDB_TYPE_UINT32;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::UBIGINT:
        out.logical_type = TZDB_TYPE_UINT64;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::FLOAT:
        out.logical_type = TZDB_TYPE_FLOAT;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::DOUBLE:
        out.logical_type = TZDB_TYPE_DOUBLE;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::DATE:
        out.logical_type = TZDB_TYPE_DATE;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::TIMESTAMP:
        out.logical_type = TZDB_TYPE_TIMESTAMP;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::TIMESTAMP_SEC:
        out.logical_type = TZDB_TYPE_TIMESTAMP_S;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::TIMESTAMP_MS:
        out.logical_type = TZDB_TYPE_TIMESTAMP_MS;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::TIMESTAMP_NS:
        out.logical_type = TZDB_TYPE_TIMESTAMP_NS;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::VARCHAR:
        out.logical_type = TZDB_TYPE_VARCHAR;
        out.type_width = 0u;
        return true;
    case LogicalTypeId::HUGEINT:
        out.logical_type = TZDB_TYPE_HUGEINT;
        out.type_width = 16u;
        return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t width = DecimalType::GetWidth(lt);
        const uint8_t scale = DecimalType::GetScale(lt);
        out.type_precision = width;
        out.type_scale = scale;
        switch (lt.InternalType()) {
        case PhysicalType::INT16:
            out.logical_type = TZDB_TYPE_DECIMAL_16;
            out.type_width = 2u;
            return true;
        case PhysicalType::INT32:
            out.logical_type = TZDB_TYPE_DECIMAL_32;
            out.type_width = 4u;
            return true;
        case PhysicalType::INT64:
            out.logical_type = TZDB_TYPE_DECIMAL_64;
            out.type_width = 8u;
            return true;
        case PhysicalType::INT128:
            out.logical_type = TZDB_TYPE_HUGEINT;
            out.type_width = 16u;
            return true;
        default:
            break;
        }
        break;
    }
    default:
        break;
    }
    err = "unsupported DuckDB logical type for .tzdb column '" + col_name + "': " + lt.ToString();
    return false;
}

LogicalType TzdbSchemaToLogicalType(const TzdbColSchema &schema) {
    switch (static_cast<TzdbLogicalType>(schema.logical_type)) {
    case TZDB_TYPE_BOOL:
        return LogicalType::BOOLEAN;
    case TZDB_TYPE_INT8:
        return LogicalType::TINYINT;
    case TZDB_TYPE_INT16:
        return LogicalType::SMALLINT;
    case TZDB_TYPE_INT32:
        return LogicalType::INTEGER;
    case TZDB_TYPE_INT64:
        return LogicalType::BIGINT;
    case TZDB_TYPE_UINT8:
        return LogicalType::UTINYINT;
    case TZDB_TYPE_UINT16:
        return LogicalType::USMALLINT;
    case TZDB_TYPE_UINT32:
        return LogicalType::UINTEGER;
    case TZDB_TYPE_UINT64:
        return LogicalType::UBIGINT;
    case TZDB_TYPE_FLOAT:
        return LogicalType::FLOAT;
    case TZDB_TYPE_DOUBLE:
        return LogicalType::DOUBLE;
    case TZDB_TYPE_DATE:
        return LogicalType::DATE;
    case TZDB_TYPE_TIMESTAMP:
        return LogicalType::TIMESTAMP;
    case TZDB_TYPE_TIMESTAMP_S:
        return LogicalType::TIMESTAMP_S;
    case TZDB_TYPE_TIMESTAMP_MS:
        return LogicalType::TIMESTAMP_MS;
    case TZDB_TYPE_TIMESTAMP_NS:
        return LogicalType::TIMESTAMP_NS;
    case TZDB_TYPE_VARCHAR:
        return LogicalType::VARCHAR;
    case TZDB_TYPE_HUGEINT:
        if (schema.type_precision > 0u) {
            return LogicalType::DECIMAL(schema.type_precision, schema.type_scale);
        }
        return LogicalType::HUGEINT;
    case TZDB_TYPE_DECIMAL_16:
    case TZDB_TYPE_DECIMAL_32:
    case TZDB_TYPE_DECIMAL_64:
        return LogicalType::DECIMAL(schema.type_precision, schema.type_scale);
    default:
        return LogicalType::INVALID;
    }
}

const char *TzdbLogicalTypeName(uint8_t logical_type) {
    switch (static_cast<TzdbLogicalType>(logical_type)) {
    case TZDB_TYPE_BOOL: return "BOOLEAN";
    case TZDB_TYPE_INT8: return "TINYINT";
    case TZDB_TYPE_INT16: return "SMALLINT";
    case TZDB_TYPE_INT32: return "INTEGER";
    case TZDB_TYPE_INT64: return "BIGINT";
    case TZDB_TYPE_UINT8: return "UTINYINT";
    case TZDB_TYPE_UINT16: return "USMALLINT";
    case TZDB_TYPE_UINT32: return "UINTEGER";
    case TZDB_TYPE_UINT64: return "UBIGINT";
    case TZDB_TYPE_FLOAT: return "FLOAT";
    case TZDB_TYPE_DOUBLE: return "DOUBLE";
    case TZDB_TYPE_DATE: return "DATE";
    case TZDB_TYPE_TIMESTAMP: return "TIMESTAMP";
    case TZDB_TYPE_TIMESTAMP_S: return "TIMESTAMP_S";
    case TZDB_TYPE_TIMESTAMP_MS: return "TIMESTAMP_MS";
    case TZDB_TYPE_TIMESTAMP_NS: return "TIMESTAMP_NS";
    case TZDB_TYPE_VARCHAR: return "VARCHAR";
    case TZDB_TYPE_HUGEINT: return "HUGEINT";
    case TZDB_TYPE_DECIMAL_16: return "DECIMAL";
    case TZDB_TYPE_DECIMAL_32: return "DECIMAL";
    case TZDB_TYPE_DECIMAL_64: return "DECIMAL";
    default: return "UNKNOWN";
    }
}

std::string TzdbSchemaLogicalTypeString(const TzdbColSchema &schema) {
    if (schema.logical_type == TZDB_TYPE_DECIMAL_16 ||
        schema.logical_type == TZDB_TYPE_DECIMAL_32 ||
        schema.logical_type == TZDB_TYPE_DECIMAL_64 ||
        (schema.logical_type == TZDB_TYPE_HUGEINT && schema.type_precision > 0u)) {
        std::ostringstream oss;
        oss << "DECIMAL(" << static_cast<unsigned>(schema.type_precision) << ","
            << static_cast<unsigned>(schema.type_scale) << ")";
        return oss.str();
    }
    return std::string(TzdbLogicalTypeName(schema.logical_type));
}

const char *TzdbInnerCodecName(uint8_t inner_codec) {
    switch (static_cast<TzdbInnerCodec>(inner_codec)) {
    case TZDB_INNER_CONSTANT: return "CONSTANT";
    case TZDB_INNER_RLE: return "RLE";
    case TZDB_INNER_FOR_BP: return "FOR_BP";
    case TZDB_INNER_DELTA_FOR_BP: return "DELTA_FOR_BP";
    case TZDB_INNER_DICT_BP: return "DICT_BP";
    case TZDB_INNER_BYTE_SPLIT: return "BYTE_SPLIT";
    case TZDB_INNER_DICT_BYTE_SPLIT: return "DICT_BYTE_SPLIT";
    case TZDB_INNER_FIXED_REF_DELTA: return "FIXED_REF_DELTA";
    case TZDB_INNER_ALP: return "ALP";
    case TZDB_INNER_FIXED_128_DELTA: return "FIXED_128_DELTA";
    case TZDB_INNER_RAW_FIXED: return "RAW_FIXED";
    case TZDB_INNER_VARCHAR_CONSTANT: return "VARCHAR_CONSTANT";
    case TZDB_INNER_VARCHAR_SORTED_FC_DICT: return "VARCHAR_SORTED_FC_DICT";
    case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: return "VARCHAR_DICT_SUBSTREAM";
    case TZDB_INNER_VARCHAR_REF_MASK: return "VARCHAR_REF_MASK";
    case TZDB_INNER_VARCHAR_FSST: return "VARCHAR_FSST";
    case TZDB_INNER_VARCHAR_RAW: return "VARCHAR_RAW";
    default: return "UNKNOWN";
    }
}

const char *TzdbOuterCodecName(uint8_t outer_codec) {
    switch (static_cast<TenzzaBlockCodecKind>(outer_codec)) {
    case TENZZA_CODEC_NONE: return "NONE";
    case TENZZA_CODEC_SNAPPY: return "SNAPPY";
    case TENZZA_CODEC_LZ4_RAW: return "LZ4_RAW";
    case TENZZA_CODEC_ZSTD: return "ZSTD";
    case TENZZA_CODEC_GZIP: return "GZIP";
    case TENZZA_CODEC_RANS_32: return "RANS_32";
    case TENZZA_CODEC_LZ4_RANS: return "LZ4_RANS";
    default: return "UNKNOWN";
    }
}

bool ParseTzdbOuterCodecPref(const std::string &spec, uint32_t &out_pref, std::string &err) {
    const std::string low = ToLowerAscii(TrimAscii(spec));
    if (low.empty() || low == "auto") {
        out_pref = TENZZA_TZDB_OUTER_PREF_AUTO;
        return true;
    }
    if (low == "lz4_rans") {
        out_pref = TENZZA_TZDB_OUTER_PREF_LZ4_RANS;
        return true;
    }
    if (low == "lz4" || low == "lz4_raw") {
        out_pref = TENZZA_TZDB_OUTER_PREF_LZ4_RAW;
        return true;
    }
    if (low == "rans" || low == "rans_32") {
        out_pref = TENZZA_TZDB_OUTER_PREF_RANS_32;
        return true;
    }
    if (low == "zstd") {
        out_pref = TENZZA_TZDB_OUTER_PREF_ZSTD;
        return true;
    }
    if (low == "none") {
        out_pref = TENZZA_TZDB_OUTER_PREF_NONE;
        return true;
    }
    err = "invalid outer_codec '" + spec + "'; expected auto, zstd, lz4_rans, lz4, rans, or none";
    return false;
}

const char *TzdbOuterCodecPrefName(uint32_t outer_codec_pref) {
    switch (outer_codec_pref) {
    case TENZZA_TZDB_OUTER_PREF_AUTO:
        return "auto";
    case TENZZA_TZDB_OUTER_PREF_LZ4_RANS:
        return "lz4_rans";
    case TENZZA_TZDB_OUTER_PREF_LZ4_RAW:
        return "lz4";
    case TENZZA_TZDB_OUTER_PREF_RANS_32:
        return "rans";
    case TENZZA_TZDB_OUTER_PREF_ZSTD:
        return "zstd";
    case TENZZA_TZDB_OUTER_PREF_NONE:
        return "none";
    default:
        return "auto";
    }
}

bool IsTzdbFixedSigned(uint8_t logical_type) {
    switch (static_cast<TzdbLogicalType>(logical_type)) {
    case TZDB_TYPE_INT8:
    case TZDB_TYPE_INT16:
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_DATE:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_HUGEINT:
    case TZDB_TYPE_DECIMAL_16:
    case TZDB_TYPE_DECIMAL_32:
    case TZDB_TYPE_DECIMAL_64:
        return true;
    default:
        return false;
    }
}

bool IsTzdbFixedFloating(uint8_t logical_type) {
    return logical_type == TZDB_TYPE_FLOAT || logical_type == TZDB_TYPE_DOUBLE;
}

// ============================================================================
// CPU Chunk Decode & Vector Write Helpers
// ============================================================================

bool DecompressTzdbOuterCpu(uint8_t outer_codec, const uint8_t *src, uint32_t src_bytes,
                            uint8_t *dst, uint32_t expected_uncompressed_bytes, std::string &err,
                            bool allow_parallel_blocks) {
    if (expected_uncompressed_bytes == 0u) {
        if (src_bytes != 0u) {
            err = "tzdb outer blob expected 0 bytes but received non-empty payload";
            return false;
        }
        return true;
    }
    if (!src || !dst) {
        err = "tzdb outer decompress received null buffer";
        return false;
    }
    if (outer_codec == TENZZA_CODEC_NONE) {
        if (src_bytes != expected_uncompressed_bytes) {
            err = "tzdb raw outer payload size mismatch";
            return false;
        }
        std::memcpy(dst, src, src_bytes);
        return true;
    }

    if (outer_codec != TENZZA_CODEC_ZSTD && outer_codec != TENZZA_CODEC_LZ4_RAW) {
        const TenzzaTzdbCodecAPI *api = NativeEngineBackend::IsFastScanReadyNow()
                                          ? NativeEngineBackend::TzdbCodecAPI()
                                          : nullptr;
        if (api && api->cpu_decompress_outer) {
            const int32_t rc = api->cpu_decompress_outer(outer_codec, src, src_bytes, dst,
                                                         expected_uncompressed_bytes);
            if (rc != TENZZA_CODEC_OK) {
                err = "tenzza_cpu_tzdb_decompress_outer failed with status " + std::to_string(rc);
                return false;
            }
            return true;
        }
    }

    // Self-contained fallback when shared library is absent.
    if (src_bytes < sizeof(TzdbOuterFrameHeader)) {
        err = "tzdb outer frame truncated";
        return false;
    }
    TzdbOuterFrameHeader fhdr;
    std::memcpy(&fhdr, src, sizeof(fhdr));
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        fhdr.uncompressed_bytes != expected_uncompressed_bytes) {
        err = "tzdb outer frame header invalid";
        return false;
    }
    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > src_bytes) {
        err = "tzdb outer frame block table truncated";
        return false;
    }
    const uint8_t *pay_base = src + hdr_total;
    const uint64_t pay_avail = static_cast<uint64_t>(src_bytes) - hdr_total;
    if (allow_parallel_blocks && fhdr.num_blocks >= 4u) {
        struct BlkJob {
            const uint8_t *s;
            uint32_t slen;
            uint8_t *d;
            uint32_t dlen;
            uint8_t codec;
        };
        std::vector<BlkJob> jobs(fhdr.num_blocks);
        uint32_t dst_pos = 0u;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd;
            std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
                err = "tzdb outer micro-block out of bounds";
                return false;
            }
            jobs[b] = BlkJob{pay_base + bd.payload_offset, bd.compressed_bytes, dst + dst_pos,
                             bd.uncompressed_bytes, bd.codec};
            dst_pos += bd.uncompressed_bytes;
        }
        if (dst_pos != expected_uncompressed_bytes) {
            err = "tzdb outer decompress byte count mismatch";
            return false;
        }
        std::atomic<int32_t> first_rc(TENZZA_CODEC_OK);
        TzdbDecompPool().ParallelFor(jobs.size(), [&](size_t b) {
            if (first_rc.load(std::memory_order_acquire) != TENZZA_CODEC_OK) return;
            const int32_t rc = FallbackCpuBlockDecompress(static_cast<int32_t>(jobs[b].codec),
                                                          jobs[b].s, jobs[b].slen, jobs[b].d,
                                                          jobs[b].dlen);
            if (rc != TENZZA_CODEC_OK) {
                int32_t exp = TENZZA_CODEC_OK;
                (void)first_rc.compare_exchange_strong(exp, rc, std::memory_order_acq_rel);
            }
        });
        const int32_t rc = first_rc.load(std::memory_order_acquire);
        if (rc != TENZZA_CODEC_OK) {
            err = "tzdb parallel CPU outer decompress failed with status " + std::to_string(rc);
            return false;
        }
        return true;
    }

    uint32_t dst_pos = 0u;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        TzdbOuterBlockDesc bd;
        std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
            err = "tzdb outer micro-block out of bounds";
            return false;
        }
        const int32_t rc = FallbackCpuBlockDecompress(
            static_cast<int32_t>(bd.codec), pay_base + bd.payload_offset, bd.compressed_bytes,
            dst + dst_pos, bd.uncompressed_bytes);
        if (rc != TENZZA_CODEC_OK) {
            err = "tzdb fallback CPU outer decompress failed with status " + std::to_string(rc);
            return false;
        }
        dst_pos += bd.uncompressed_bytes;
    }
    if (dst_pos != expected_uncompressed_bytes) {
        err = "tzdb outer decompress byte count mismatch";
        return false;
    }
    return true;
}

namespace {

int32_t FallbackDecodeFixedVNext(const TzdbFixedDecodeChunkDesc *desc, const uint8_t *src_chunk,
                                 void *dst_values, uint64_t *dst_valid_bits,
                                 bool allow_parallel_blocks) {
    const uint32_t eb = desc->elem_bytes;
    if (desc->row_count == 0u) return TENZZA_CODEC_OK;
    if (!dst_values) return TENZZA_CODEC_ERR_INVALID_ARG;
    uint8_t *out = static_cast<uint8_t *>(dst_values);
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(out, 0, static_cast<size_t>(desc->row_count) * eb);
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TENZZA_CODEC_OK;
    }
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TENZZA_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        std::string oerr;
        if (!DecompressTzdbOuterCpu(desc->outer_codec, src_chunk, desc->compressed_bytes,
                                    inner.data(), desc->uncompressed_bytes, oerr,
                                    allow_parallel_blocks)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;
    const uint32_t vbytes =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
    if (vbytes > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    const uint8_t *vptr =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
    WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);

    if (desc->inner_codec == TZDB_INNER_ALP) {
        if (eb != 4u && eb != 8u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerAlpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t count = (hdr.sub_mode == TZDB_ALP_SUBMODE_FOR_BP)
                                   ? hdr.num_rows
                                   : ((hdr.num_rows > 1u) ? (hdr.num_rows - 1u) : 0u);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            hdr.exp_e > TZDB_ALP_MAX_EXP || hdr.fac_f > TZDB_ALP_MAX_EXP ||
            hdr.num_exceptions > hdr.num_rows || hdr.sub_mode > TZDB_ALP_SUBMODE_DELTA_FOR_BP ||
            hdr.packed_bytes != tzdb_bitpack_bytes_u64(count, hdr.bit_width)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint64_t off_p = sizeof(hdr);
        const uint64_t off_ep = off_p + tzdb_align_up_u64(hdr.packed_bytes, 8u);
        const uint64_t off_ev =
            off_ep + tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_exceptions) * 4ULL, 8u);
        const uint64_t dend = off_ev + static_cast<uint64_t>(hdr.num_exceptions) * eb;
        if (((vbytes > 0u) ? (tzdb_align_up_u64(dend, 8u) + vbytes) : dend) > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *packed = in + off_p;
        uint64_t base_u = 0ULL;
        std::memcpy(&base_u, &hdr.base_val, 8u);
        auto emit = [&](uint32_t r, int64_t enc) {
            if (eb == 4u) {
                const float fv = tzdb_alp_decode_f32(enc, hdr.exp_e, hdr.fac_f);
                std::memcpy(out + static_cast<size_t>(r) * 4u, &fv, 4u);
            } else {
                const double dv = tzdb_alp_decode_f64(enc, hdr.exp_e, hdr.fac_f);
                std::memcpy(out + static_cast<size_t>(r) * 8u, &dv, 8u);
            }
        };
        if (hdr.sub_mode == TZDB_ALP_SUBMODE_FOR_BP) {
            for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
                emit(r, static_cast<int64_t>(base_u + tzdb_unpack_u64(packed, r, hdr.bit_width)));
            }
        } else {
            uint64_t md = 0ULL;
            std::memcpy(&md, &hdr.min_delta, 8u);
            uint64_t acc = base_u;
            emit(0u, static_cast<int64_t>(acc));
            for (uint32_t r = 1u; r < hdr.num_rows; ++r) {
                acc += md + tzdb_unpack_u64(packed, r - 1u, hdr.bit_width);
                emit(r, static_cast<int64_t>(acc));
            }
        }
        const uint8_t *ep = in + off_ep;
        const uint8_t *ev = in + off_ev;
        for (uint32_t e = 0u; e < hdr.num_exceptions; ++e) {
            const uint32_t pos = tzdb_read_u32_le(ep + static_cast<size_t>(e) * 4u);
            if (pos >= hdr.num_rows) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(pos) * eb, ev + static_cast<size_t>(e) * eb, eb);
        }
        return TENZZA_CODEC_OK;
    }

    if (desc->inner_codec == TZDB_INNER_FIXED_128_DELTA) {
        if (eb != 16u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerFixed128DeltaHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t dend = static_cast<uint64_t>(sizeof(hdr)) + hdr.payload_bytes;
        if (hdr.num_rows != desc->row_count || hdr.sub_mode > TZDB_F128_SUBMODE_DICT_BS ||
            ((vbytes > 0u) ? (tzdb_align_up_u64(dend, 8u) + vbytes) : dend) > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *pay = in + sizeof(hdr);
        const uint64_t sc = (hdr.scale_factor > 1ULL) ? hdr.scale_factor : 1ULL;
        auto w128 = [&](uint32_t r, uint64_t d) {
            const uint64_t ds = (sc > 1ULL) ? (d * sc) : d;
            const uint64_t lo = hdr.base_lo + ds;
            const uint64_t hi = hdr.base_hi + ((lo < hdr.base_lo) ? 1ULL : 0ULL);
            uint8_t *dst = out + static_cast<size_t>(r) * 16u;
            std::memcpy(dst, &lo, 8u);
            std::memcpy(dst + 8u, &hi, 8u);
        };
        if (hdr.sub_mode == TZDB_F128_SUBMODE_FOR_BP) {
            if (hdr.param0 > 64u ||
                tzdb_bitpack_bytes_u64(hdr.num_rows, hdr.param0) > hdr.payload_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
                w128(r, tzdb_unpack_u64(pay, r, hdr.param0));
            }
            return TENZZA_CODEC_OK;
        }
        if (hdr.sub_mode == TZDB_F128_SUBMODE_DELTA_FOR_BP) {
            const uint32_t nd = (hdr.num_rows > 1u) ? (hdr.num_rows - 1u) : 0u;
            if (hdr.param0 > 64u ||
                16ULL + tzdb_bitpack_bytes_u64(nd, hdr.param0) > hdr.payload_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            uint64_t acc = tzdb_read_u64_le(pay);
            const uint64_t ms = tzdb_read_u64_le(pay + 8u);
            const uint8_t *pk = pay + 16u;
            w128(0u, acc);
            for (uint32_t r = 1u; r < hdr.num_rows; ++r) {
                acc += ms + tzdb_unpack_u64(pk, r - 1u, hdr.param0);
                w128(r, acc);
            }
            return TENZZA_CODEC_OK;
        }
        if (hdr.sub_mode == TZDB_F128_SUBMODE_BYTE_SPLIT) {
            const uint32_t ab = hdr.param0;
            if (ab == 0u || ab > 8u ||
                static_cast<uint64_t>(ab) * hdr.num_rows > hdr.payload_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
                uint64_t d = 0ULL;
                for (uint32_t b = 0u; b < ab; ++b) {
                    d |= static_cast<uint64_t>(pay[static_cast<size_t>(b) * hdr.num_rows + r])
                         << (b * 8u);
                }
                w128(r, d);
            }
            return TENZZA_CODEC_OK;
        }
        const uint32_t nd = hdr.param0;
        const uint32_t cb = hdr.param1;
        const uint64_t dbytes = static_cast<uint64_t>(nd) * 8ULL;
        const uint64_t cbytes = static_cast<uint64_t>(cb) * hdr.num_rows;
        if (nd == 0u || nd > 65536u || (cb != 1u && cb != 2u) ||
            dbytes + cbytes > hdr.payload_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *cp = pay + dbytes;
        for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
            uint32_t code = static_cast<uint32_t>(cp[r]);
            if (cb >= 2u) code |= static_cast<uint32_t>(cp[static_cast<size_t>(hdr.num_rows) + r]) << 8u;
            if (code >= nd) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            w128(r, tzdb_read_u64_le(pay + static_cast<size_t>(code) * 8u));
        }
        return TENZZA_CODEC_OK;
    }
    return TENZZA_CODEC_ERR_UNSUPPORTED;
}

int32_t FallbackDecodeVarcharFsst(const TzdbVarcharDecodeChunkDesc *desc, const uint8_t *src_chunk,
                                  uint32_t *dst_offsets, uint8_t *dst_bytes, size_t dst_bytes_cap,
                                  uint64_t *dst_valid_bits, size_t *out_total_bytes,
                                  bool allow_parallel_blocks) {
    *out_total_bytes = 0u;
    if (desc->row_count == 0u) {
        dst_offsets[0] = 0u;
        return TENZZA_CODEC_OK;
    }
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_offsets, 0, (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TENZZA_CODEC_OK;
    }
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TENZZA_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        std::string oerr;
        if (!DecompressTzdbOuterCpu(desc->outer_codec, src_chunk, desc->compressed_bytes,
                                    inner.data(), desc->uncompressed_bytes, oerr,
                                    allow_parallel_blocks)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;
    const uint32_t vbytes =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
    TzdbInnerVarcharFsstHeader hdr;
    if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    std::memcpy(&hdr, in, sizeof(hdr));
    if (hdr.num_rows != desc->row_count || hdr.num_symbols > 255u ||
        (hdr.raw_len_bytes != 1u && hdr.raw_len_bytes != 2u && hdr.raw_len_bytes != 4u) ||
        (hdr.num_symbols == 0u ? (hdr.comp_len_bytes != 0u)
                               : (hdr.comp_len_bytes != 1u && hdr.comp_len_bytes != 2u &&
                                  hdr.comp_len_bytes != 4u))) {
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    const uint64_t off_p = sizeof(hdr);
    const uint64_t off_s = off_p + tzdb_align_up_u64(hdr.prefix_len, 8u);
    const uint64_t off_rl = off_s + ((hdr.num_symbols > 0u) ? static_cast<uint64_t>(TZDB_FSST_TABLE_BYTES) : 0ULL);
    const uint64_t off_cl = off_rl + tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_rows) * hdr.raw_len_bytes, 8u);
    const uint64_t off_pay =
        off_cl + ((hdr.num_symbols > 0u)
                      ? tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_rows) * hdr.comp_len_bytes, 8u)
                      : 0ULL);
    const uint64_t dend = off_pay + hdr.total_comp_bytes;
    if (((vbytes > 0u) ? (tzdb_align_up_u64(dend, 8u) + vbytes) : dend) > in_len) {
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    *out_total_bytes = hdr.total_raw_bytes;
    if (hdr.total_raw_bytes > 0u && (!dst_bytes || dst_bytes_cap < hdr.total_raw_bytes)) {
        return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    }
    const uint8_t *vptr =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
    WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
    const uint8_t *pfx = in + off_p;
    const uint8_t *slens = (hdr.num_symbols > 0u) ? (in + off_s) : nullptr;
    const uint8_t *sbytes = (hdr.num_symbols > 0u) ? (in + off_s + 256u) : nullptr;
    const uint8_t *rlp = in + off_rl;
    const uint8_t *clp = (hdr.num_symbols > 0u) ? (in + off_cl) : nullptr;
    const uint8_t *pay = in + off_pay;
    const uint64_t *vwords = reinterpret_cast<const uint64_t *>(vptr);
    auto rlen_at = [](const uint8_t *p, uint32_t i, uint8_t w) -> uint32_t {
        if (w == 1u) return static_cast<uint32_t>(p[i]);
        if (w == 2u) return static_cast<uint32_t>(ReadU16Le(p + static_cast<size_t>(i) * 2u));
        return tzdb_read_u32_le(p + static_cast<size_t>(i) * 4u);
    };
    uint32_t opos = 0u, cpos = 0u;
    dst_offsets[0] = 0u;
    for (uint32_t r = 0u; r < hdr.num_rows; ++r) {
        const uint32_t rl = rlen_at(rlp, r, hdr.raw_len_bytes);
        const bool valid =
            (desc->validity_mode != TZDB_VAL_BITMASK) || BitValid(vwords, r);
        if (!valid) {
            if (rl != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (hdr.num_symbols > 0u) {
                const uint32_t cl = rlen_at(clp, r, hdr.comp_len_bytes);
                if (cl > hdr.total_comp_bytes - cpos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                cpos += cl;
            }
            dst_offsets[r + 1u] = opos;
            continue;
        }
        if (rl < hdr.prefix_len || rl > hdr.total_raw_bytes - opos) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (hdr.prefix_len > 0u) std::memcpy(dst_bytes + opos, pfx, hdr.prefix_len);
        uint32_t cur = opos + hdr.prefix_len;
        const uint32_t rend = opos + rl;
        if (hdr.num_symbols == 0u) {
            const uint32_t sl = rl - hdr.prefix_len;
            if (sl > hdr.total_comp_bytes - cpos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (sl > 0u) std::memcpy(dst_bytes + cur, pay + cpos, sl);
            cpos += sl;
            cur += sl;
        } else {
            const uint32_t cl = rlen_at(clp, r, hdr.comp_len_bytes);
            if (cl > hdr.total_comp_bytes - cpos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            const uint32_t cend = cpos + cl;
            uint32_t p = cpos;
            while (p < cend) {
                const uint8_t code = pay[p++];
                if (code == TZDB_FSST_ESCAPE_CODE) {
                    if (p >= cend || cur >= rend) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    dst_bytes[cur++] = pay[p++];
                } else {
                    if (code >= hdr.num_symbols) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    const uint32_t sl = static_cast<uint32_t>(slens[code]);
                    if (sl == 0u || sl > 8u || sl > rend - cur) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    std::memcpy(dst_bytes + cur, sbytes + static_cast<size_t>(code) * 8u, sl);
                    cur += sl;
                }
            }
            cpos = cend;
        }
        if (cur != rend) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        opos = rend;
        dst_offsets[r + 1u] = opos;
    }
    return (opos == hdr.total_raw_bytes && cpos == hdr.total_comp_bytes)
               ? TENZZA_CODEC_OK
               : TENZZA_CODEC_ERR_CORRUPT_INPUT;
}

} // namespace

bool DecodeTzdbFixedChunkCpu(const TzdbChunkDesc &chunk, const TzdbColSchema &schema,
                             const uint8_t *src_bytes, void *dst_values, uint64_t *dst_valid_bits,
                             std::string &err, bool allow_parallel_blocks,
                             std::vector<uint8_t> *scratch_inner) {
    TzdbFixedDecodeChunkDesc d;
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.dst_row_offset = 0ULL;
    d.row_count = chunk.row_count;
    d.compressed_bytes = chunk.compressed_bytes;
    d.uncompressed_bytes = chunk.uncompressed_bytes;
    d.elem_bytes = schema.type_width;
    d.inner_codec = chunk.inner_codec;
    d.outer_codec = chunk.outer_codec;
    d.validity_mode = chunk.validity_mode;

    std::vector<uint8_t> local_inner;
    std::vector<uint8_t> &zstd_inner = scratch_inner ? *scratch_inner : local_inner;
    const uint8_t *eff_src = src_bytes;
    if (d.outer_codec == TENZZA_CODEC_ZSTD && d.validity_mode != TZDB_VAL_ALL_NULL &&
        d.uncompressed_bytes > 0u) {
        if (zstd_inner.size() < d.uncompressed_bytes) {
            zstd_inner.resize(d.uncompressed_bytes);
        }
        if (!DecompressTzdbOuterCpu(d.outer_codec, src_bytes, d.compressed_bytes,
                                    zstd_inner.data(), d.uncompressed_bytes, err,
                                    allow_parallel_blocks)) {
            return false;
        }
        d.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        d.compressed_bytes = d.uncompressed_bytes;
        eff_src = zstd_inner.data();
    }

    const TenzzaTzdbCodecAPI *api = NativeEngineBackend::IsFastScanReadyNow()
                                      ? NativeEngineBackend::TzdbCodecAPI()
                                      : nullptr;
    int32_t rc = TENZZA_CODEC_OK;
    if (api && api->cpu_decode_fixed_chunk) {
        rc = api->cpu_decode_fixed_chunk(&d, eff_src, dst_values, dst_valid_bits);
    } else if (d.inner_codec == TZDB_INNER_ALP || d.inner_codec == TZDB_INNER_FIXED_128_DELTA) {
        rc = FallbackDecodeFixedVNext(&d, eff_src, dst_values, dst_valid_bits,
                                      allow_parallel_blocks);
    } else {
        rc = FallbackCpuDecodeFixedChunk(&d, eff_src, dst_values, dst_valid_bits,
                                         allow_parallel_blocks);
    }
    if (rc != TENZZA_CODEC_OK) {
        err = "tzdb CPU fixed chunk decode failed with status " + std::to_string(rc);
        return false;
    }
    return true;
}

bool DecodeTzdbVarcharChunkCpu(const TzdbChunkDesc &chunk, const uint8_t *src_bytes,
                               std::vector<uint32_t> &dst_offsets,
                               std::vector<uint8_t> &dst_bytes,
                               std::vector<uint64_t> &dst_valid_bits, std::string &err,
                               bool allow_parallel_blocks, size_t *out_total_bytes,
                               std::vector<uint8_t> *scratch_inner) {
    TzdbVarcharDecodeChunkDesc d;
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.row_start = chunk.row_start;
    d.row_count = chunk.row_count;
    d.compressed_bytes = chunk.compressed_bytes;
    d.uncompressed_bytes = chunk.uncompressed_bytes;
    d.dict_entries = chunk.extra_u32_0;
    d.total_dict_bytes = chunk.extra_u32_1;
    d.inner_codec = chunk.inner_codec;
    d.outer_codec = chunk.outer_codec;
    d.validity_mode = chunk.validity_mode;

    dst_offsets.resize(static_cast<size_t>(chunk.row_count) + 1u, 0u);
    const uint32_t vwords = (chunk.row_count + 63u) / 64u;
    dst_valid_bits.resize(vwords, 0ULL);

    // Heuristic initial capacity to avoid a second pass for most chunks.
    size_t init_cap = std::max<size_t>(chunk.uncompressed_bytes, chunk.extra_u32_1);
    if (init_cap < 4096u) init_cap = 4096u;
    if (dst_bytes.size() < init_cap) {
        dst_bytes.resize(init_cap);
    }

    std::vector<uint8_t> local_inner;
    std::vector<uint8_t> &zstd_inner = scratch_inner ? *scratch_inner : local_inner;
    const uint8_t *eff_src = src_bytes;
    if (d.outer_codec == TENZZA_CODEC_ZSTD && d.validity_mode != TZDB_VAL_ALL_NULL &&
        d.uncompressed_bytes > 0u) {
        if (zstd_inner.size() < d.uncompressed_bytes) {
            zstd_inner.resize(d.uncompressed_bytes);
        }
        if (!DecompressTzdbOuterCpu(d.outer_codec, src_bytes, d.compressed_bytes,
                                    zstd_inner.data(), d.uncompressed_bytes, err,
                                    allow_parallel_blocks)) {
            return false;
        }
        d.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        d.compressed_bytes = d.uncompressed_bytes;
        eff_src = zstd_inner.data();
    }

    const TenzzaTzdbCodecAPI *api = NativeEngineBackend::IsFastScanReadyNow()
                                      ? NativeEngineBackend::TzdbCodecAPI()
                                      : nullptr;
    auto call_decode = [&](size_t &total_out) -> int32_t {
        if (api && api->cpu_decode_varchar_chunk) {
            return api->cpu_decode_varchar_chunk(
                &d, eff_src, dst_offsets.data(), dst_bytes.empty() ? nullptr : dst_bytes.data(),
                dst_bytes.size(), dst_valid_bits.empty() ? nullptr : dst_valid_bits.data(),
                &total_out);
        }
        if (d.inner_codec == TZDB_INNER_VARCHAR_FSST) {
            return FallbackDecodeVarcharFsst(
                &d, eff_src, dst_offsets.data(), dst_bytes.empty() ? nullptr : dst_bytes.data(),
                dst_bytes.size(), dst_valid_bits.empty() ? nullptr : dst_valid_bits.data(),
                &total_out, allow_parallel_blocks);
        }
        return FallbackCpuDecodeVarcharChunk(
            &d, eff_src, dst_offsets.data(), dst_bytes.empty() ? nullptr : dst_bytes.data(),
            dst_bytes.size(), dst_valid_bits.empty() ? nullptr : dst_valid_bits.data(), &total_out,
            allow_parallel_blocks);
    };

    size_t total_bytes = 0u;
    int32_t rc = call_decode(total_bytes);
    if (rc == TENZZA_CODEC_ERR_OUTPUT_OVERFLOW && total_bytes > dst_bytes.size()) {
        size_t grow = total_bytes;
        if (out_total_bytes != nullptr) {
            const size_t headroom = total_bytes >> 2u;
            if (grow <= std::numeric_limits<size_t>::max() - headroom) {
                grow += headroom;
            }
        }
        dst_bytes.resize(grow);
        rc = call_decode(total_bytes);
    }
    if (rc != TENZZA_CODEC_OK) {
        err = "tzdb CPU varchar chunk decode failed with status " + std::to_string(rc);
        return false;
    }
    if (out_total_bytes != nullptr) {
        // Preserve high-water buffer size across RGs to prevent shrink/double-decode thrashing.
        *out_total_bytes = total_bytes;
    } else {
        dst_bytes.resize(total_bytes);
    }
    return true;
}

bool DecodeTzdbVarcharDictChunkCpu(const TzdbChunkDesc &chunk, const uint8_t *src_bytes,
                                   TzdbVarcharDictRgDecoded &out_dict, bool &out_used_dict,
                                   std::string &err, bool allow_parallel_blocks,
                                   std::vector<uint8_t> *scratch_inner) {
    static_assert(sizeof(sel_t) == sizeof(uint32_t), "DuckDB sel_t must be 32-bit");
    out_used_dict = false;
    if ((chunk.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
         chunk.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT) ||
        chunk.row_count == 0u || chunk.validity_mode == TZDB_VAL_ALL_NULL) {
        return true;
    }

    std::vector<uint8_t> local_inner;
    const uint8_t *in = nullptr;
    const uint32_t in_len = chunk.uncompressed_bytes;
    if (chunk.outer_codec == TENZZA_CODEC_NONE) {
        if (chunk.compressed_bytes != in_len) {
            err = "tzdb raw varchar dict payload size mismatch";
            return false;
        }
        if (in_len > 0u && !src_bytes) {
            err = "tzdb raw varchar dict missing source buffer";
            return false;
        }
        in = src_bytes;
    } else {
        std::vector<uint8_t> &buf = scratch_inner ? *scratch_inner : local_inner;
        if (buf.size() < in_len) {
            buf.resize(in_len);
        }
        if (!DecompressTzdbOuterCpu(chunk.outer_codec, src_bytes, chunk.compressed_bytes,
                                    buf.data(), in_len, err, allow_parallel_blocks)) {
            return false;
        }
        in = buf.data();
    }

    const uint32_t nrows = chunk.row_count;

    if (chunk.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM header truncated";
            return false;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(nrows);
        if (sh.num_rows != nrows || sh.dict_entries == 0u ||
            sh.code_bytes < 1u || sh.code_bytes > 3u) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM header invalid";
            return false;
        }

        const size_t off_ends = sizeof(sh);
        std::vector<uint32_t> &dict_ends = out_dict.dict_ends_scratch;
        dict_ends.resize(sh.dict_entries);

        buffer_ptr<VectorBuffer> str_buf;
        uint8_t *str_dst = nullptr;
        if (sh.total_dict_bytes > 0u) {
            str_buf = make_buffer<VectorBuffer>(static_cast<idx_t>(sh.total_dict_bytes));
            str_dst = reinterpret_cast<uint8_t *>(str_buf->GetData());
        }

        const uint8_t *cp = nullptr;
        bool is_backwards = (sh.bytes_backwards != 0u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint32_t exp_ends_bytes = ng * 8u;
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                err = "tzdb VARCHAR_DICT_SUBSTREAM FC payload truncated";
                return false;
            }
            const uint8_t *fc = in + off_fc;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    err = "tzdb VARCHAR_DICT_SUBSTREAM FC restart offset out of range";
                    return false;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM FC entry truncated";
                        return false;
                    }
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) {
                            err = "tzdb VARCHAR_DICT_SUBSTREAM FC ext len truncated";
                            return false;
                        }
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM FC suffix out of bounds";
                        return false;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM FC dict overflow";
                        return false;
                    }
                    if (lcp > 0u) {
                        std::memcpy(str_dst + opos, str_dst + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(str_dst + opos + lcp, fc + fpos, slen);
                    }
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                    dict_ends[e] = opos;
                }
            }
            cp = in + off_codes;
            is_backwards = false;
        } else {
            const uint32_t exp_ends_bytes =
                (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
            const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
            if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                err = "tzdb VARCHAR_DICT_SUBSTREAM raw payload truncated";
                return false;
            }
            if (sh.ends_mode == 0u) {
                std::memcpy(dict_ends.data(), in + off_ends,
                            static_cast<size_t>(sh.dict_entries) * sizeof(uint32_t));
            } else {
                uint32_t acc = 0u;
                for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                    const uint32_t ln = static_cast<uint32_t>(
                        ReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                    if (ln > sh.total_dict_bytes - acc) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM lens overflow";
                        return false;
                    }
                    acc += ln;
                    dict_ends[e] = acc;
                }
            }
            if (sh.total_dict_bytes > 0u) {
                std::memcpy(str_dst, in + off_bytes, sh.total_dict_bytes);
            }
            cp = in + off_codes;
        }

        if (dict_ends[0] != 0u) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM sentinel entry 0 non-zero";
            return false;
        }
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            if (dict_ends[e] < dict_ends[e - 1u] || dict_ends[e] > sh.total_dict_bytes) {
                err = "tzdb VARCHAR_DICT_SUBSTREAM non-monotonic dict_ends";
                return false;
            }
        }

        out_dict.codes.resize(nrows);
        sel_t *dst_codes = out_dict.codes.data();
        uint32_t max_code = 0u;
        bool saw_null = false;
        if (sh.code_bytes == 1u) {
            for (uint32_t r = 0u; r < nrows; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp[r]);
                dst_codes[r] = c;
                if (c > max_code) max_code = c;
                if (c == 0u) saw_null = true;
            }
        } else if (sh.code_bytes == 2u) {
            const uint8_t *cp0 = cp;
            const uint8_t *cp1 = cp + nrows;
            for (uint32_t r = 0u; r < nrows; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp0[r]) |
                                   (static_cast<uint32_t>(cp1[r]) << 8u);
                dst_codes[r] = c;
                if (c > max_code) max_code = c;
                if (c == 0u) saw_null = true;
            }
        } else {
            const uint8_t *cp0 = cp;
            const uint8_t *cp1 = cp + nrows;
            const uint8_t *cp2 = cp + static_cast<size_t>(nrows) * 2u;
            for (uint32_t r = 0u; r < nrows; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp0[r]) |
                                   (static_cast<uint32_t>(cp1[r]) << 8u) |
                                   (static_cast<uint32_t>(cp2[r]) << 16u);
                dst_codes[r] = c;
                if (c > max_code) max_code = c;
                if (c == 0u) saw_null = true;
            }
        }
        if (max_code >= sh.dict_entries) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM row code out of range";
            return false;
        }

        auto dict_vec = make_uniq<Vector>(LogicalType::VARCHAR, static_cast<idx_t>(sh.dict_entries));
        FlatVector::Validity(*dict_vec).Reset(
            std::max<idx_t>(static_cast<idx_t>(sh.dict_entries), STANDARD_VECTOR_SIZE));
        string_t *dict_data = FlatVector::GetData<string_t>(*dict_vec);
        dict_data[0] = string_t("", 0u);
        if (saw_null) {
            FlatVector::SetNull(*dict_vec, 0, true);
        }
        bool any_non_inlined = false;
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            const uint32_t e0 = dict_ends[e - 1u];
            const uint32_t e1 = dict_ends[e];
            const uint32_t dlen = e1 - e0;
            if (dlen == 0u) {
                dict_data[e] = string_t("", 0u);
            } else {
                const uint8_t *sp =
                    is_backwards ? (str_dst + (sh.total_dict_bytes - e1)) : (str_dst + e0);
                dict_data[e] = string_t(reinterpret_cast<const char *>(sp), dlen);
                if (dlen > string_t::INLINE_LENGTH) {
                    any_non_inlined = true;
                }
            }
        }
        if (any_non_inlined && str_buf) {
            StringVector::AddBuffer(*dict_vec, std::move(str_buf));
        }

        out_dict.row_count = nrows;
        out_dict.dict_entries = sh.dict_entries;
        out_dict.has_null = saw_null;
        out_dict.dict_vec = std::move(dict_vec);
        out_used_dict = true;
        return true;
    }

    // TZDB_INNER_VARCHAR_SORTED_FC_DICT
    if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
        err = "tzdb VARCHAR_SORTED_FC_DICT header truncated";
        return false;
    }
    TzdbInnerVarcharFcDictHeader fh;
    std::memcpy(&fh, in, sizeof(fh));
    if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
        err = "tzdb VARCHAR_SORTED_FC_DICT header invalid";
        return false;
    }
    const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
    const size_t off_ro = sizeof(fh);
    const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
    const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
    const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
    if (off_codes + fh.codes_bytes > in_len ||
        fh.codes_bytes < tzdb_bitpack_bytes_u32(nrows, fh.bit_width)) {
        err = "tzdb VARCHAR_SORTED_FC_DICT payload truncated";
        return false;
    }

    std::vector<uint32_t> &dict_off = out_dict.dict_ends_scratch;
    dict_off.assign(static_cast<size_t>(fh.dict_entries) + 1u, 0u);
    buffer_ptr<VectorBuffer> str_buf;
    uint8_t *str_dst = nullptr;
    if (fh.total_dict_bytes > 0u) {
        str_buf = make_buffer<VectorBuffer>(static_cast<idx_t>(fh.total_dict_bytes));
        str_dst = reinterpret_cast<uint8_t *>(str_buf->GetData());
    }
    const uint8_t *fc = in + off_fc;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t e_begin = g * fh.restart_interval;
        const uint32_t e_end =
            std::min<uint32_t>(e_begin + fh.restart_interval, fh.dict_entries);
        uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
        uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
        if (fpos > fh.fc_stream_bytes || opos > fh.total_dict_bytes) {
            err = "tzdb VARCHAR_SORTED_FC_DICT restart offset out of range";
            return false;
        }
        uint32_t prev_off = 0u;
        uint32_t prev_len = 0u;
        for (uint32_t e = e_begin; e < e_end; ++e) {
            if (fpos + 2u > fh.fc_stream_bytes) {
                err = "tzdb VARCHAR_SORTED_FC_DICT entry truncated";
                return false;
            }
            const uint32_t lcp = fc[fpos++];
            uint32_t slen = fc[fpos++];
            if (slen == 255u) {
                if (fpos + 4u > fh.fc_stream_bytes) {
                    err = "tzdb VARCHAR_SORTED_FC_DICT ext len truncated";
                    return false;
                }
                slen = tzdb_read_u32_le(fc + fpos);
                fpos += 4u;
            }
            if (lcp > prev_len || slen > fh.fc_stream_bytes - fpos) {
                err = "tzdb VARCHAR_SORTED_FC_DICT suffix out of bounds";
                return false;
            }
            const uint32_t flen = lcp + slen;
            if (flen > fh.total_dict_bytes - opos) {
                err = "tzdb VARCHAR_SORTED_FC_DICT dict overflow";
                return false;
            }
            dict_off[e] = opos;
            if (lcp > 0u) std::memcpy(str_dst + opos, str_dst + prev_off, lcp);
            if (slen > 0u) std::memcpy(str_dst + opos + lcp, fc + fpos, slen);
            prev_off = opos;
            prev_len = flen;
            fpos += slen;
            opos += flen;
            dict_off[e + 1u] = opos;
        }
    }

    const uint8_t *packed = in + off_codes;
    out_dict.codes.resize(nrows);
    sel_t *dst_codes = out_dict.codes.data();
    uint32_t max_code = 0u;
    bool saw_null = false;
    for (uint32_t r = 0u; r < nrows; ++r) {
        const uint32_t c = tzdb_unpack_u32(packed, r, fh.bit_width);
        dst_codes[r] = c;
        if (c > max_code) max_code = c;
        if (c == 0u) saw_null = true;
    }
    if (max_code >= fh.dict_entries) {
        err = "tzdb VARCHAR_SORTED_FC_DICT row code out of range";
        return false;
    }

    auto dict_vec = make_uniq<Vector>(LogicalType::VARCHAR, static_cast<idx_t>(fh.dict_entries));
    FlatVector::Validity(*dict_vec).Reset(
        std::max<idx_t>(static_cast<idx_t>(fh.dict_entries), STANDARD_VECTOR_SIZE));
    string_t *dict_data = FlatVector::GetData<string_t>(*dict_vec);
    dict_data[0] = string_t("", 0u);
    if (saw_null) {
        FlatVector::SetNull(*dict_vec, 0, true);
    }
    bool any_non_inlined = false;
    for (uint32_t e = 1u; e < fh.dict_entries; ++e) {
        const uint32_t d0 = dict_off[e];
        const uint32_t dlen = dict_off[e + 1u] - d0;
        if (dlen == 0u) {
            dict_data[e] = string_t("", 0u);
        } else {
            dict_data[e] = string_t(reinterpret_cast<const char *>(str_dst + d0), dlen);
            if (dlen > string_t::INLINE_LENGTH) {
                any_non_inlined = true;
            }
        }
    }
    if (any_non_inlined && str_buf) {
        StringVector::AddBuffer(*dict_vec, std::move(str_buf));
    }

    out_dict.row_count = nrows;
    out_dict.dict_entries = fh.dict_entries;
    out_dict.has_null = saw_null;
    out_dict.dict_vec = std::move(dict_vec);
    out_used_dict = true;
    return true;
}

void WriteTzdbFixedSliceToVector(const TzdbColSchema &schema, const uint8_t *values,
                                 const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                 Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    validity.Reset(std::max<idx_t>(count, STANDARD_VECTOR_SIZE));
    const uint32_t eb = schema.type_width;

    if (schema.logical_type == TZDB_TYPE_BOOL) {
        bool *dst = FlatVector::GetData<bool>(vec);
        if (valid_bits == nullptr) {
            for (idx_t i = 0; i < count; ++i) {
                dst[i] = (values[src_offset + static_cast<uint32_t>(i)] != 0u);
            }
        } else {
            for (idx_t i = 0; i < count; ++i) {
                const uint32_t s = src_offset + static_cast<uint32_t>(i);
                if (!BitValid(valid_bits, s)) {
                    validity.SetInvalid(i);
                    dst[i] = false;
                } else {
                    dst[i] = (values[s] != 0u);
                }
            }
        }
        return;
    }

    uint8_t *dst = FlatVector::GetData<uint8_t>(vec);
    if (count > 0u) {
        std::memcpy(dst, values + static_cast<size_t>(src_offset) * eb,
                    static_cast<size_t>(count) * eb);
    }
    if (valid_bits != nullptr) {
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t s = src_offset + static_cast<uint32_t>(i);
            if (!BitValid(valid_bits, s)) {
                validity.SetInvalid(i);
            }
        }
    }
}

void WriteTzdbVarcharSliceToVector(const uint32_t *offsets, const uint8_t *bytes,
                                   const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                   Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    validity.Reset(std::max<idx_t>(count, STANDARD_VECTOR_SIZE));
    string_t *dst = FlatVector::GetData<string_t>(vec);
    if (valid_bits == nullptr) {
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t s = src_offset + static_cast<uint32_t>(i);
            const uint32_t b0 = offsets[s];
            const uint32_t b1 = offsets[s + 1u];
            const idx_t slen = static_cast<idx_t>(b1 - b0);
            const char *sptr = (slen > 0u) ? reinterpret_cast<const char *>(bytes + b0) : "";
            dst[i] = StringVector::AddString(vec, sptr, slen);
        }
        return;
    }
    for (idx_t i = 0; i < count; ++i) {
        const uint32_t s = src_offset + static_cast<uint32_t>(i);
        if (!BitValid(valid_bits, s)) {
            validity.SetInvalid(i);
            continue;
        }
        const uint32_t b0 = offsets[s];
        const uint32_t b1 = offsets[s + 1u];
        const idx_t slen = static_cast<idx_t>(b1 - b0);
        const char *sptr = (slen > 0u) ? reinterpret_cast<const char *>(bytes + b0) : "";
        dst[i] = StringVector::AddString(vec, sptr, slen);
    }
}

namespace {

struct TzdbColStatsCacheKey {
    uint64_t table_hash;
    uint64_t file_size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint32_t col_idx;

    bool operator==(const TzdbColStatsCacheKey &o) const {
        return table_hash == o.table_hash && file_size == o.file_size && mtime_sec == o.mtime_sec &&
               mtime_nsec == o.mtime_nsec && col_idx == o.col_idx;
    }
};

struct TzdbColStatsCacheKeyHash {
    size_t operator()(const TzdbColStatsCacheKey &k) const {
        uint64_t h = k.table_hash ^ (k.file_size * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(k.mtime_sec) * 0xBF58476D1CE4E5B9ULL) ^
                     (static_cast<uint64_t>(k.mtime_nsec) * 0x94D049BB133111EBULL) ^
                     (static_cast<uint64_t>(k.col_idx) << 32u);
        return static_cast<size_t>(tzdb_mix64(h));
    }
};

struct TzdbColStatsSummary {
    bool any_null;
    bool any_valid;
    bool all_valid_rgs_have_minmax;
    bool all_valid_rgs_have_distinct;
    uint64_t max_rg_distinct;
    uint64_t sum_rg_distinct;
    int64_t min_i64;
    int64_t max_i64;
    uint64_t min_u64;
    uint64_t max_u64;
    double min_f64;
    double max_f64;
    bool all_ascii;
    uint64_t min_str8;
    uint64_t max_str8;
    bool all_const_varchar;
    uint32_t max_const_str_len;
};

class TzdbColStatsSummaryCache {
public:
    static const size_t kMaxEntries = 4096u;

    bool Get(const TzdbColStatsCacheKey &key, TzdbColStatsSummary &out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) {
            return false;
        }
        out = it->second;
        return true;
    }

    void Put(const TzdbColStatsCacheKey &key, const TzdbColStatsSummary &val) {
        std::lock_guard<std::mutex> lk(mu_);
        if (map_.size() >= kMaxEntries && map_.find(key) == map_.end()) {
            map_.clear();
        }
        map_[key] = val;
    }

    void Clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
    }

private:
    std::mutex mu_;
    std::unordered_map<TzdbColStatsCacheKey, TzdbColStatsSummary, TzdbColStatsCacheKeyHash> map_;
};

inline TzdbColStatsSummaryCache &ColStatsCacheInstance() {
    static TzdbColStatsSummaryCache *inst = new TzdbColStatsSummaryCache();
    return *inst;
}

} // namespace

namespace tzdb_detail {
void ClearColStatsSummaryCache() {
    ColStatsCacheInstance().Clear();
}
} // namespace tzdb_detail

unique_ptr<BaseStatistics> BuildTzdbColumnStatistics(const TzdbTableHandle &handle,
                                                     uint32_t col_idx) {
    if (col_idx >= handle.num_cols()) {
        return nullptr;
    }
    const LogicalType &lt = handle.duckdb_types()[col_idx];
    const TzdbColSchema &sc = handle.col_schema(col_idx);
    const uint32_t num_rgs = handle.rg_count();
    if (num_rgs == 0u || handle.total_rows() == 0ULL) {
        return BaseStatistics::CreateUnknown(lt).ToUnique();
    }

    const bool is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
    const bool is_floating = IsTzdbFixedFloating(sc.logical_type);
    const bool is_signed = IsTzdbFixedSigned(sc.logical_type) ||
                           (sc.logical_type == TZDB_TYPE_HUGEINT);

    const TzdbColStatsCacheKey cache_key{handle.table_hash(), handle.file_size(),
                                         handle.mtime_sec(), handle.mtime_nsec(), col_idx};
    TzdbColStatsSummary sum;
    if (!ColStatsCacheInstance().Get(cache_key, sum)) {
        sum.any_null = false;
        sum.any_valid = false;
        sum.all_valid_rgs_have_minmax = true;
        sum.all_valid_rgs_have_distinct = true;
        sum.max_rg_distinct = 0ULL;
        sum.sum_rg_distinct = 0ULL;
        sum.min_i64 = std::numeric_limits<int64_t>::max();
        sum.max_i64 = std::numeric_limits<int64_t>::min();
        sum.min_u64 = std::numeric_limits<uint64_t>::max();
        sum.max_u64 = 0ULL;
        sum.min_f64 = std::numeric_limits<double>::infinity();
        sum.max_f64 = -std::numeric_limits<double>::infinity();
        sum.all_ascii = true;
        sum.min_str8 = std::numeric_limits<uint64_t>::max();
        sum.max_str8 = 0ULL;
        sum.all_const_varchar = true;
        sum.max_const_str_len = 0u;

        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
            if (cd.row_count == 0u) {
                continue;
            }
            const TzdbRgZoneMap &zm = cd.zone_map;
            const bool rg_has_null =
                (zm.null_count > 0ULL || cd.validity_mode == TZDB_VAL_ALL_NULL);
            const bool rg_has_valid =
                (cd.validity_mode != TZDB_VAL_ALL_NULL && zm.null_count < cd.row_count);
            if (rg_has_null) {
                sum.any_null = true;
            }
            if (!rg_has_valid) {
                continue;
            }
            sum.any_valid = true;

            if (zm.distinct_count > 0ULL) {
                if (zm.distinct_count > sum.max_rg_distinct) {
                    sum.max_rg_distinct = zm.distinct_count;
                }
                if (sum.sum_rg_distinct <= std::numeric_limits<uint64_t>::max() - zm.distinct_count) {
                    sum.sum_rg_distinct += zm.distinct_count;
                } else {
                    sum.sum_rg_distinct = std::numeric_limits<uint64_t>::max();
                }
            } else {
                sum.all_valid_rgs_have_distinct = false;
            }

            if (is_varchar) {
                if ((zm.reserved[0] & TZDB_ZM_FLAG_ALL_ASCII) == 0u) {
                    sum.all_ascii = false;
                }
                if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                    if (cd.extra_u32_1 > sum.max_const_str_len) {
                        sum.max_const_str_len = cd.extra_u32_1;
                    }
                } else {
                    sum.all_const_varchar = false;
                }
                if (zm.has_min_max) {
                    if (zm.min_str8 < sum.min_str8) sum.min_str8 = zm.min_str8;
                    if (zm.max_str8 > sum.max_str8) sum.max_str8 = zm.max_str8;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            } else if (is_floating) {
                if (TzdbFloatBoundsAreComplete(cd)) {
                    if (zm.min_f64 < sum.min_f64) sum.min_f64 = zm.min_f64;
                    if (zm.max_f64 > sum.max_f64) sum.max_f64 = zm.max_f64;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            } else if (is_signed) {
                if (zm.has_min_max && !zm.is_floating && !zm.is_unsigned) {
                    if (zm.min_i64 < sum.min_i64) sum.min_i64 = zm.min_i64;
                    if (zm.max_i64 > sum.max_i64) sum.max_i64 = zm.max_i64;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            } else {
                if (zm.has_min_max && !zm.is_floating && zm.is_unsigned) {
                    uint64_t lo = 0ULL;
                    uint64_t hi = 0ULL;
                    std::memcpy(&lo, &zm.min_i64, 8u);
                    std::memcpy(&hi, &zm.max_i64, 8u);
                    if (lo < sum.min_u64) sum.min_u64 = lo;
                    if (hi > sum.max_u64) sum.max_u64 = hi;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            }
        }
        ColStatsCacheInstance().Put(cache_key, sum);
    }

    const bool any_null = sum.any_null;
    const bool any_valid = sum.any_valid;
    const bool all_valid_rgs_have_minmax = sum.all_valid_rgs_have_minmax;
    const bool all_valid_rgs_have_distinct = sum.all_valid_rgs_have_distinct;
    const uint64_t max_rg_distinct = sum.max_rg_distinct;
    const uint64_t sum_rg_distinct = sum.sum_rg_distinct;
    const int64_t min_i64 = sum.min_i64;
    const int64_t max_i64 = sum.max_i64;
    const uint64_t min_u64 = sum.min_u64;
    const uint64_t max_u64 = sum.max_u64;
    const double min_f64 = sum.min_f64;
    const double max_f64 = sum.max_f64;
    const bool all_ascii = sum.all_ascii;
    const uint64_t min_str8 = sum.min_str8;
    const uint64_t max_str8 = sum.max_str8;
    const bool all_const_varchar = sum.all_const_varchar;
    const uint32_t max_const_str_len = sum.max_const_str_len;

    if (is_varchar) {
        if (!any_valid) {
            BaseStatistics stats = StringStats::CreateEmpty(lt);
            stats.Set(any_null ? StatsInfo::CAN_HAVE_NULL_VALUES
                               : StatsInfo::CANNOT_HAVE_NULL_VALUES);
            stats.Set(StatsInfo::CANNOT_HAVE_VALID_VALUES);
            stats.SetDistinctCount(any_null ? 1u : 0u);
            return stats.ToUnique();
        }
        BaseStatistics stats = all_valid_rgs_have_minmax
                                   ? StringStats::CreateEmpty(lt)
                                   : StringStats::CreateUnknown(lt);
        if (all_valid_rgs_have_minmax) {
            // Set unicode flag BEFORE StringStats::Update so Utf8Proc::Analyze does not
            // reject an 8-byte truncated multi-byte UTF-8 prefix.
            if (!all_ascii || (((min_str8 | max_str8) & 0x8080808080808080ULL) != 0ULL)) {
                StringStats::SetContainsUnicode(stats);
            }
            char min_buf[8];
            char max_buf[8];
            for (uint32_t k = 0u; k < 8u; ++k) {
                min_buf[k] = static_cast<char>((min_str8 >> (56u - k * 8u)) & 0xFFu);
                max_buf[k] = static_cast<char>((max_str8 >> (56u - k * 8u)) & 0xFFu);
            }
            StringStats::Update(stats, string_t(min_buf, 8u));
            StringStats::Update(stats, string_t(max_buf, 8u));
            if (all_const_varchar) {
                StringStats::SetMaxStringLength(stats, max_const_str_len);
            } else {
                StringStats::ResetMaxStringLength(stats);
            }
        }
        stats.Set(any_null ? StatsInfo::CAN_HAVE_NULL_VALUES : StatsInfo::CANNOT_HAVE_NULL_VALUES);
        stats.Set(StatsInfo::CAN_HAVE_VALID_VALUES);
        if (all_valid_rgs_have_distinct) {
            const uint64_t est =
                (max_rg_distinct == 1ULL && all_valid_rgs_have_minmax && min_str8 == max_str8 &&
                 all_const_varchar)
                    ? 1ULL
                    : std::min<uint64_t>(sum_rg_distinct, handle.total_rows());
            if (est > 0ULL) {
                stats.SetDistinctCount(static_cast<idx_t>(est));
            }
        }
        return stats.ToUnique();
    }

    BaseStatistics stats = NumericStats::CreateUnknown(lt);
    stats.Set(any_null ? StatsInfo::CAN_HAVE_NULL_VALUES : StatsInfo::CANNOT_HAVE_NULL_VALUES);
    stats.Set(any_valid ? StatsInfo::CAN_HAVE_VALID_VALUES : StatsInfo::CANNOT_HAVE_VALID_VALUES);

    bool min_eq_max = false;
    if (any_valid && all_valid_rgs_have_minmax) {
        switch (static_cast<TzdbLogicalType>(sc.logical_type)) {
        case TZDB_TYPE_BOOL:
            NumericStats::SetMin<bool>(stats, min_u64 != 0ULL);
            NumericStats::SetMax<bool>(stats, max_u64 != 0ULL);
            min_eq_max = ((min_u64 != 0ULL) == (max_u64 != 0ULL));
            break;
        case TZDB_TYPE_INT8:
            if (min_i64 >= std::numeric_limits<int8_t>::min() &&
                max_i64 <= std::numeric_limits<int8_t>::max()) {
                NumericStats::SetMin<int8_t>(stats, static_cast<int8_t>(min_i64));
                NumericStats::SetMax<int8_t>(stats, static_cast<int8_t>(max_i64));
                min_eq_max = (min_i64 == max_i64);
            }
            break;
        case TZDB_TYPE_INT16:
        case TZDB_TYPE_DECIMAL_16:
            if (min_i64 >= std::numeric_limits<int16_t>::min() &&
                max_i64 <= std::numeric_limits<int16_t>::max()) {
                NumericStats::SetMin<int16_t>(stats, static_cast<int16_t>(min_i64));
                NumericStats::SetMax<int16_t>(stats, static_cast<int16_t>(max_i64));
                min_eq_max = (min_i64 == max_i64);
            }
            break;
        case TZDB_TYPE_INT32:
        case TZDB_TYPE_DATE:
        case TZDB_TYPE_DECIMAL_32:
            if (min_i64 >= std::numeric_limits<int32_t>::min() &&
                max_i64 <= std::numeric_limits<int32_t>::max()) {
                NumericStats::SetMin<int32_t>(stats, static_cast<int32_t>(min_i64));
                NumericStats::SetMax<int32_t>(stats, static_cast<int32_t>(max_i64));
                min_eq_max = (min_i64 == max_i64);
            }
            break;
        case TZDB_TYPE_INT64:
        case TZDB_TYPE_TIMESTAMP:
        case TZDB_TYPE_TIMESTAMP_S:
        case TZDB_TYPE_TIMESTAMP_MS:
        case TZDB_TYPE_TIMESTAMP_NS:
        case TZDB_TYPE_DECIMAL_64:
            NumericStats::SetMin<int64_t>(stats, min_i64);
            NumericStats::SetMax<int64_t>(stats, max_i64);
            min_eq_max = (min_i64 == max_i64);
            break;
        case TZDB_TYPE_UINT8:
            if (max_u64 <= std::numeric_limits<uint8_t>::max()) {
                NumericStats::SetMin<uint8_t>(stats, static_cast<uint8_t>(min_u64));
                NumericStats::SetMax<uint8_t>(stats, static_cast<uint8_t>(max_u64));
                min_eq_max = (min_u64 == max_u64);
            }
            break;
        case TZDB_TYPE_UINT16:
            if (max_u64 <= std::numeric_limits<uint16_t>::max()) {
                NumericStats::SetMin<uint16_t>(stats, static_cast<uint16_t>(min_u64));
                NumericStats::SetMax<uint16_t>(stats, static_cast<uint16_t>(max_u64));
                min_eq_max = (min_u64 == max_u64);
            }
            break;
        case TZDB_TYPE_UINT32:
            if (max_u64 <= std::numeric_limits<uint32_t>::max()) {
                NumericStats::SetMin<uint32_t>(stats, static_cast<uint32_t>(min_u64));
                NumericStats::SetMax<uint32_t>(stats, static_cast<uint32_t>(max_u64));
                min_eq_max = (min_u64 == max_u64);
            }
            break;
        case TZDB_TYPE_UINT64:
            NumericStats::SetMin<uint64_t>(stats, min_u64);
            NumericStats::SetMax<uint64_t>(stats, max_u64);
            min_eq_max = (min_u64 == max_u64);
            break;
        case TZDB_TYPE_FLOAT: {
            const float lo_f = static_cast<float>(min_f64);
            const float hi_f = static_cast<float>(max_f64);
            if (std::isfinite(lo_f) && std::isfinite(hi_f)) {
                NumericStats::SetMin<float>(stats, lo_f);
                NumericStats::SetMax<float>(stats, hi_f);
                min_eq_max = (lo_f == hi_f);
            }
            break;
        }
        case TZDB_TYPE_DOUBLE:
            if (std::isfinite(min_f64) && std::isfinite(max_f64)) {
                NumericStats::SetMin<double>(stats, min_f64);
                NumericStats::SetMax<double>(stats, max_f64);
                min_eq_max = (min_f64 == max_f64);
            }
            break;
        case TZDB_TYPE_HUGEINT:
            NumericStats::SetMin<hugeint_t>(stats, hugeint_t(min_i64));
            NumericStats::SetMax<hugeint_t>(stats, hugeint_t(max_i64));
            min_eq_max = (min_i64 == max_i64);
            break;
        default:
            break;
        }
    }

    if (!any_valid) {
        stats.SetDistinctCount(any_null ? 1u : 0u);
    } else {
        uint64_t est_distinct = 0ULL;
        if (all_valid_rgs_have_distinct) {
            if (max_rg_distinct == 1ULL && all_valid_rgs_have_minmax && min_eq_max) {
                est_distinct = 1ULL;
            } else {
                est_distinct = std::min<uint64_t>(sum_rg_distinct, handle.total_rows());
            }
        }
        if (!is_floating && all_valid_rgs_have_minmax) {
            uint64_t span = std::numeric_limits<uint64_t>::max();
            if (is_signed && max_i64 >= min_i64) {
                span = static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64);
            } else if (!is_signed && max_u64 >= min_u64) {
                span = max_u64 - min_u64;
            }
            if (span < handle.total_rows()) {
                const uint64_t range_bound = span + 1ULL;
                if (est_distinct == 0ULL || range_bound < est_distinct) {
                    est_distinct = range_bound;
                }
            }
        }
        if (est_distinct > 0ULL) {
            stats.SetDistinctCount(static_cast<idx_t>(est_distinct));
        }
    }
    return stats.ToUnique();
}

bool TzdbDefaultEmitAggStats() {
    const char *env = std::getenv("TENZZA_TZDB_EMIT_AGG_STATS");
    if (!env || env[0] == '\0') {
        return false;
    }
    const std::string v = ToLowerAscii(TrimAscii(std::string(env)));
    return (v == "1" || v == "true" || v == "on" || v == "yes");
}

} // namespace tenzza
} // namespace duckdb
