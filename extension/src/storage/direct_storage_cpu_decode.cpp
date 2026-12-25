// SPDX-License-Identifier: Apache-2.0
// Pure storage-layer CPU fallback Parquet/Vortex page decoder, metadata-only ZoneMap
// evaluator, and batched GPU outer block decompression helper (strict -std=c++11).
// SC-12 invariant: zero dependencies on executor headers.

#include "storage/direct_storage_cpu_decode.hpp"

#include "abi/primitives_loader.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "storage/parquet_multi_file_adapter.hpp"
#include "storage/vortex_direct_adapter.hpp"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool FailReason(std::string &out, const std::string &msg) { out = msg; return false; }
bool FailOpt(std::string *out, const std::string &msg) { if (out) *out = msg; return false; }

uint32_t LoadLE32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

template <typename DstT, typename SrcT>
void WriteNumericSlice(const DecodedColumnBlock &col, const std::vector<SrcT> &src,
                       const uint32_t *sel_rows, idx_t count, Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    auto *dst = FlatVector::GetData<DstT>(vec);
    for (idx_t i = 0; i < count; ++i) {
        const uint32_t r = sel_rows[i];
        if (!col.IsValid(r)) { validity.SetInvalid(i); dst[i] = DstT(); }
        else { dst[i] = static_cast<DstT>(src[r]); }
    }
}

bool ExtractDoubleFromValue(const Value &val, const LogicalType &col_type, double &out) {
    if (val.IsNull()) { return false; }
    Value cast_v;
    try { cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type); }
    catch (...) { return false; }
    if (cast_v.IsNull()) { return false; }
    if (col_type.InternalType() == PhysicalType::FLOAT) { out = static_cast<double>(FloatValue::Get(cast_v)); return true; }
    if (col_type.InternalType() == PhysicalType::DOUBLE) { out = DoubleValue::Get(cast_v); return true; }
    return false;
}

template <typename T>
bool EvalRangeCmp(ExpressionType cmp, T cval, T mn, T mx) {
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:                return cval >= mn && cval <= mx;
    case ExpressionType::COMPARE_NOTEQUAL:             return !(mn == cval && mx == cval);
    case ExpressionType::COMPARE_LESSTHAN:             return mn < cval;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:    return mn <= cval;
    case ExpressionType::COMPARE_GREATERTHAN:          return mx > cval;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return mx >= cval;
    default: return true;
    }
}

// ============================================================================
// Parquet Binary Stream & Page Decoders
// ============================================================================

bool ReadUleb128(const uint8_t *src, size_t len, size_t &pos, uint64_t &out) {
    uint64_t res = 0ULL;
    for (unsigned sh = 0u; pos < len && sh < 64u; sh += 7u) {
        const uint8_t b = src[pos++];
        res |= static_cast<uint64_t>(b & 0x7Fu) << sh;
        if ((b & 0x80u) == 0u) { out = res; return true; }
    }
    return false;
}

bool ReadZigZagSleb128(const uint8_t *src, size_t len, size_t &pos, int64_t &out) {
    uint64_t u = 0ULL;
    if (!ReadUleb128(src, len, pos, u)) { return false; }
    const uint64_t dec = (u >> 1u) ^ (~(u & 1ULL) + 1ULL);
    std::memcpy(&out, &dec, sizeof(int64_t));
    return true;
}

bool DecodeRleBitPackedStreamLocal(const uint8_t *src, size_t len, uint8_t bit_width,
                                   uint32_t num_values, std::vector<uint32_t> &out,
                                   size_t *bytes_consumed, std::string *err) {
    out.clear();
    out.reserve(num_values);
    if (bytes_consumed) { *bytes_consumed = 0u; }
    if (num_values == 0u) { return true; }
    if (bit_width > 32u) { return FailOpt(err, "Parquet RLE/bitpacked bit_width > 32"); }
    if (bit_width == 0u && len == 0u) { out.assign(num_values, 0u); return true; }
    if (!src && len > 0u) { return FailOpt(err, "null Parquet RLE/bitpacked buffer"); }

    size_t pos = 0u;
    const uint32_t byte_w = (static_cast<uint32_t>(bit_width) + 7u) / 8u;
    const uint64_t vmask = (bit_width == 32u) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);

    while (out.size() < num_values) {
        uint64_t hdr = 0ULL;
        if (pos >= len || !ReadUleb128(src, len, pos, hdr)) {
            return FailOpt(err, "truncated/invalid Parquet RLE/bitpacked header");
        }
        if ((hdr & 1ULL) == 0ULL) {
            const uint64_t rlen = hdr >> 1u;
            if (rlen == 0ULL || byte_w > len - pos) { return FailOpt(err, "invalid Parquet RLE run"); }
            uint32_t val = 0u;
            for (uint32_t b = 0u; b < byte_w; ++b) { val |= static_cast<uint32_t>(src[pos++]) << (b * 8u); }
            val = static_cast<uint32_t>(static_cast<uint64_t>(val) & vmask);
            out.insert(out.end(), static_cast<size_t>(std::min<uint64_t>(rlen, num_values - out.size())), val);
        } else {
            const uint64_t ng = hdr >> 1u;
            const uint64_t pbytes = ng * static_cast<uint64_t>(bit_width);
            if (ng == 0ULL || pbytes > len - pos) { return FailOpt(err, "invalid Parquet bitpacked run"); }
            const uint8_t *rp = src + pos;
            pos += static_cast<size_t>(pbytes);
            const uint64_t emit = std::min<uint64_t>(ng * 8ULL, num_values - out.size());
            if (bit_width == 0u) {
                out.insert(out.end(), static_cast<size_t>(emit), 0u);
            } else {
                for (uint64_t k = 0ULL, bp = 0ULL; k < emit; ++k, bp += bit_width) {
                    const size_t bi = static_cast<size_t>(bp >> 3u);
                    uint64_t w = 0ULL;
                    std::memcpy(&w, rp + bi, std::min<size_t>(8u, static_cast<size_t>(pbytes) - bi));
                    out.push_back(static_cast<uint32_t>((w >> (bp & 7u)) & vmask));
                }
            }
        }
    }
    if (bytes_consumed) { *bytes_consumed = pos; }
    return true;
}

bool DecodeDeltaBinaryPackedLocal(const uint8_t *src, size_t len, uint32_t expected_values,
                                  bool wrap_i32, std::vector<int64_t> &out, std::string *err,
                                  size_t *bytes_consumed_out = nullptr) {
    out.clear();
    out.reserve(expected_values);
    if (expected_values == 0u) { return true; }
    if (!src || len == 0u) { return FailOpt(err, "empty DELTA_BINARY_PACKED payload"); }

    size_t pos = 0u;
    uint64_t blk_sz = 0ULL, mb_cnt = 0ULL, tot_cnt = 0ULL;
    int64_t first_val = 0;
    if (!ReadUleb128(src, len, pos, blk_sz) || !ReadUleb128(src, len, pos, mb_cnt) ||
        !ReadUleb128(src, len, pos, tot_cnt) || !ReadZigZagSleb128(src, len, pos, first_val) ||
        mb_cnt == 0ULL || blk_sz == 0ULL || (blk_sz % mb_cnt) != 0ULL || tot_cnt < expected_values) {
        return FailOpt(err, "invalid DELTA_BINARY_PACKED header");
    }
    const uint64_t vpm = blk_sz / mb_cnt;
    if ((vpm % 8ULL) != 0ULL) { return FailOpt(err, "DELTA_BINARY_PACKED miniblock not multiple of 8"); }

    auto push_val = [&](uint64_t u) {
        if (wrap_i32) {
            int32_t v32 = 0; const uint32_t u32 = static_cast<uint32_t>(u);
            std::memcpy(&v32, &u32, 4u);
            out.push_back(static_cast<int64_t>(v32));
        } else {
            int64_t s64 = 0; std::memcpy(&s64, &u, 8u);
            out.push_back(s64);
        }
    };
    uint64_t cur_u = static_cast<uint64_t>(first_val);
    push_val(cur_u);

    while (out.size() < expected_values) {
        int64_t min_delta = 0;
        if (!ReadZigZagSleb128(src, len, pos, min_delta) || mb_cnt > len - pos) {
            return FailOpt(err, "truncated DELTA_BINARY_PACKED block");
        }
        const uint8_t *widths = src + pos;
        pos += static_cast<size_t>(mb_cnt);
        for (uint64_t mb = 0ULL; mb < mb_cnt && out.size() < expected_values; ++mb) {
            const uint8_t bw = widths[mb];
            if (bw > 64u) { return FailOpt(err, "DELTA_BINARY_PACKED bit width > 64"); }
            const uint64_t mbb = (vpm * static_cast<uint64_t>(bw)) / 8ULL;
            if (mbb > len - pos) { return FailOpt(err, "truncated DELTA_BINARY_PACKED miniblock"); }
            const uint8_t *mp = src + pos;
            pos += static_cast<size_t>(mbb);
            const uint64_t mask = (bw == 64u) ? ~uint64_t(0) : ((1ULL << bw) - 1ULL);
            for (uint64_t i = 0ULL, bp = 0ULL; i < vpm && out.size() < expected_values; ++i) {
                uint64_t ud = 0ULL;
                if (bw > 0u) {
                    const size_t bi = static_cast<size_t>(bp >> 3u);
                    const unsigned bo = static_cast<unsigned>(bp & 7u);
                    uint64_t lo = 0ULL;
                    std::memcpy(&lo, mp + bi, std::min<size_t>(8u, static_cast<size_t>(mbb) - bi));
                    ud = lo >> bo;
                    if (bo + bw > 64u && bi + 8u < mbb) { ud |= static_cast<uint64_t>(mp[bi + 8u]) << (64u - bo); }
                    ud &= mask;
                    bp += bw;
                }
                cur_u += static_cast<uint64_t>(min_delta) + ud;
                push_val(cur_u);
            }
        }
    }
    if (bytes_consumed_out) { *bytes_consumed_out = pos; }
    return true;
}

bool DecodeBigEndianSigned128(const uint8_t *bytes, size_t len, hugeint_t &out) {
    if (!bytes || len == 0u) { return false; }
    const bool neg = (bytes[0] & 0x80u) != 0u;
    if (len > 16u) {
        const uint8_t sb = neg ? 0xFFu : 0x00u;
        for (size_t i = 0; i < len - 16u; ++i) { if (bytes[i] != sb) return false; }
        if (((bytes[len - 16u] & 0x80u) != 0u) != neg) { return false; }
    }
    uint8_t be[16];
    std::memset(be, neg ? 0xFF : 0x00, sizeof(be));
    const size_t take = (len > 16u) ? 16u : len;
    std::memcpy(be + (16u - take), bytes + (len - take), take);
    uint64_t hi = 0ULL, lo = 0ULL;
    for (size_t i = 0; i < 8u; ++i) {
        hi = (hi << 8u) | static_cast<uint64_t>(be[i]);
        lo = (lo << 8u) | static_cast<uint64_t>(be[8u + i]);
    }
    std::memcpy(&out.upper, &hi, sizeof(int64_t));
    out.lower = lo;
    return true;
}

bool DecodeBigEndianSigned64(const uint8_t *bytes, size_t len, int64_t &out) {
    hugeint_t h;
    if (!DecodeBigEndianSigned128(bytes, len, h)) { return false; }
    return Hugeint::TryCast<int64_t>(h, out);
}

struct DecodedParquetDict {
    bool initialized;
    uint32_t count;
    std::vector<int64_t> i64_vals;
    std::vector<uint64_t> u64_vals;
    std::vector<hugeint_t> i128_vals;
    std::vector<float> f32_vals;
    std::vector<double> f64_vals;
    std::vector<uint32_t> str_offsets;
    std::vector<uint8_t> str_bytes;
    DecodedParquetDict() : initialized(false), count(0u) {}
};

bool CheckPlainLen(size_t need, size_t len, bool exact) { return need <= len && (!exact || need == len); }

bool DecodeParquetPlainDense(const uint8_t *ptr, size_t len, uint32_t count,
                             const ParquetColumnInfo &ci, const LogicalType &col_type,
                             bool exact_end, DecodedParquetDict &out, std::string &fail_reason) {
    out = DecodedParquetDict();
    out.count = count;
    if (count == 0u) { out.initialized = true; return true; }
    if (!ptr) { return FailReason(fail_reason, "null Parquet PLAIN buffer"); }

    const PhysicalType dst_pt = col_type.InternalType();
    const ParquetPhysicalType pq_pt = ci.physical_type;

    if (dst_pt == PhysicalType::VARCHAR) {
        out.str_offsets.reserve(static_cast<size_t>(count) + 1u);
        out.str_offsets.push_back(0u);
        if (pq_pt == ParquetPhysicalType::BYTE_ARRAY) {
            size_t pos = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                if (pos + 4u > len) { return FailReason(fail_reason, "truncated PLAIN BYTE_ARRAY len"); }
                const uint32_t slen = LoadLE32(ptr + pos); pos += 4u;
                if (slen > len - pos) { return FailReason(fail_reason, "truncated PLAIN BYTE_ARRAY"); }
                if (slen > 0u) {
                    if (out.str_bytes.size() + slen > 0xFFFFFFFFULL) {
                        return FailReason(fail_reason, "Parquet string block > 4 GiB");
                    }
                    out.str_bytes.insert(out.str_bytes.end(), ptr + pos, ptr + pos + slen);
                    pos += slen;
                }
                out.str_offsets.push_back(static_cast<uint32_t>(out.str_bytes.size()));
            }
            if (exact_end && pos != len) { return FailReason(fail_reason, "PLAIN BYTE_ARRAY trailing bytes"); }
            out.initialized = true;
            return true;
        }
        if (pq_pt == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY && ci.type_length > 0) {
            const size_t tlen = static_cast<size_t>(ci.type_length);
            const size_t need = static_cast<size_t>(count) * tlen;
            if (!CheckPlainLen(need, len, exact_end)) { return FailReason(fail_reason, "PLAIN FLBA mismatch"); }
            out.str_bytes.assign(ptr, ptr + need);
            for (uint32_t i = 0u; i < count; ++i) { out.str_offsets.push_back(static_cast<uint32_t>((i + 1u) * tlen)); }
            out.initialized = true;
            return true;
        }
        return FailReason(fail_reason, "unsupported Parquet physical type for VARCHAR/BLOB");
    }

    if (dst_pt == PhysicalType::BOOL) {
        if (pq_pt != ParquetPhysicalType::BOOLEAN || !CheckPlainLen((static_cast<size_t>(count) + 7u) / 8u, len, exact_end)) {
            return FailReason(fail_reason, "Parquet PLAIN BOOLEAN mismatch");
        }
        out.i64_vals.resize(count);
        for (uint32_t i = 0u; i < count; ++i) { out.i64_vals[i] = static_cast<int64_t>((ptr[i >> 3u] >> (i & 7u)) & 1u); }
        out.initialized = true;
        return true;
    }

    if (dst_pt == PhysicalType::FLOAT) {
        const size_t need = static_cast<size_t>(count) * 4u;
        if (pq_pt != ParquetPhysicalType::FLOAT || !CheckPlainLen(need, len, exact_end)) {
            return FailReason(fail_reason, "Parquet PLAIN FLOAT mismatch");
        }
        out.f32_vals.resize(count);
        std::memcpy(out.f32_vals.data(), ptr, need);
        out.initialized = true;
        return true;
    }

    if (dst_pt == PhysicalType::DOUBLE) {
        if (pq_pt == ParquetPhysicalType::DOUBLE && CheckPlainLen(static_cast<size_t>(count) * 8u, len, exact_end)) {
            out.f64_vals.resize(count);
            std::memcpy(out.f64_vals.data(), ptr, static_cast<size_t>(count) * 8u);
            out.initialized = true;
            return true;
        }
        if (pq_pt == ParquetPhysicalType::FLOAT && CheckPlainLen(static_cast<size_t>(count) * 4u, len, exact_end)) {
            out.f64_vals.resize(count);
            for (uint32_t i = 0u; i < count; ++i) {
                float f = 0.0f; std::memcpy(&f, ptr + static_cast<size_t>(i) * 4u, 4u);
                out.f64_vals[i] = static_cast<double>(f);
            }
            out.initialized = true;
            return true;
        }
        return FailReason(fail_reason, "Parquet PLAIN DOUBLE mismatch");
    }

    if (dst_pt == PhysicalType::UINT8 || dst_pt == PhysicalType::UINT16 ||
        dst_pt == PhysicalType::UINT32 || dst_pt == PhysicalType::UINT64) {
        out.u64_vals.resize(count);
        if (pq_pt == ParquetPhysicalType::INT32 && CheckPlainLen(static_cast<size_t>(count) * 4u, len, exact_end)) {
            for (uint32_t i = 0u; i < count; ++i) { out.u64_vals[i] = LoadLE32(ptr + static_cast<size_t>(i) * 4u); }
            out.initialized = true;
            return true;
        }
        if (pq_pt == ParquetPhysicalType::INT64 && CheckPlainLen(static_cast<size_t>(count) * 8u, len, exact_end)) {
            std::memcpy(out.u64_vals.data(), ptr, static_cast<size_t>(count) * 8u);
            out.initialized = true;
            return true;
        }
        return FailReason(fail_reason, "Parquet PLAIN unsigned integer mismatch");
    }

    // Signed integer, DATE, TIME, TIMESTAMP*, DECIMAL(1..38), HUGEINT
    const bool is_i128 = (dst_pt == PhysicalType::INT128);
    if (is_i128) { out.i128_vals.resize(count); } else { out.i64_vals.resize(count); }

    if (pq_pt == ParquetPhysicalType::INT32 && CheckPlainLen(static_cast<size_t>(count) * 4u, len, exact_end)) {
        for (uint32_t i = 0u; i < count; ++i) {
            int32_t v = 0; std::memcpy(&v, ptr + static_cast<size_t>(i) * 4u, 4u);
            if (is_i128) { out.i128_vals[i] = hugeint_t(v); } else { out.i64_vals[i] = static_cast<int64_t>(v); }
        }
        out.initialized = true;
        return true;
    }
    if (pq_pt == ParquetPhysicalType::INT64 && CheckPlainLen(static_cast<size_t>(count) * 8u, len, exact_end)) {
        for (uint32_t i = 0u; i < count; ++i) {
            int64_t v = 0; std::memcpy(&v, ptr + static_cast<size_t>(i) * 8u, 8u);
            if (is_i128) { out.i128_vals[i] = hugeint_t(v); } else { out.i64_vals[i] = v; }
        }
        out.initialized = true;
        return true;
    }
    if ((pq_pt == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY || pq_pt == ParquetPhysicalType::BYTE_ARRAY) &&
        (ci.is_decimal || col_type.id() == LogicalTypeId::DECIMAL)) {
        size_t pos = 0u;
        const bool flba = (pq_pt == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY);
        if (flba && (ci.type_length <= 0 || !CheckPlainLen(static_cast<size_t>(count) * static_cast<size_t>(ci.type_length), len, exact_end))) {
            return FailReason(fail_reason, "PLAIN FLBA decimal size mismatch");
        }
        for (uint32_t i = 0u; i < count; ++i) {
            size_t slen = 0u;
            if (flba) {
                slen = static_cast<size_t>(ci.type_length);
            } else {
                if (pos + 4u > len) { return FailReason(fail_reason, "truncated BYTE_ARRAY decimal len"); }
                slen = static_cast<size_t>(LoadLE32(ptr + pos)); pos += 4u;
                if (slen > len - pos) { return FailReason(fail_reason, "truncated BYTE_ARRAY decimal"); }
            }
            const bool ok = is_i128 ? DecodeBigEndianSigned128(ptr + pos, slen, out.i128_vals[i])
                                    : DecodeBigEndianSigned64(ptr + pos, slen, out.i64_vals[i]);
            if (!ok) { return FailReason(fail_reason, "Parquet decimal overflows target integer width"); }
            pos += slen;
        }
        if (!flba && exact_end && pos != len) { return FailReason(fail_reason, "BYTE_ARRAY decimal trailing bytes"); }
        out.initialized = true;
        return true;
    }
    return FailReason(fail_reason, "unsupported Parquet physical type for column");
}

template <typename T>
bool AppendTypedScalarDense(const std::vector<uint8_t> &page_valid, const std::vector<T> &src,
                            const uint32_t *dict_indices, std::vector<T> &dst, const T &zero,
                            std::string &fail_reason) {
    uint32_t d = 0u;
    for (size_t i = 0; i < page_valid.size(); ++i) {
        if (page_valid[i] == 0u) {
            dst.push_back(zero);
        } else {
            const uint32_t idx = dict_indices ? dict_indices[d++] : d++;
            if (idx >= src.size()) { return FailReason(fail_reason, "Parquet dict/dense index OOB"); }
            dst.push_back(src[idx]);
        }
    }
    return true;
}

bool AppendDenseToDecodedBlock(const std::vector<uint8_t> &page_valid,
                               const DecodedParquetDict &dense, const uint32_t *dict_indices,
                               DecodedColumnBlock &dst, std::string &fail_reason) {
    dst.AppendValidityFlags(page_valid);
    bool ok = false;
    switch (dst.type.InternalType()) {
    case PhysicalType::BOOL: case PhysicalType::INT8: case PhysicalType::INT16:
    case PhysicalType::INT32: case PhysicalType::INT64:
        ok = AppendTypedScalarDense<int64_t>(page_valid, dense.i64_vals, dict_indices, dst.i64_vals, 0, fail_reason); break;
    case PhysicalType::UINT8: case PhysicalType::UINT16:
    case PhysicalType::UINT32: case PhysicalType::UINT64:
        ok = AppendTypedScalarDense<uint64_t>(page_valid, dense.u64_vals, dict_indices, dst.u64_vals, 0ULL, fail_reason); break;
    case PhysicalType::INT128:
        ok = AppendTypedScalarDense<hugeint_t>(page_valid, dense.i128_vals, dict_indices, dst.i128_vals, hugeint_t(0), fail_reason); break;
    case PhysicalType::FLOAT:
        ok = AppendTypedScalarDense<float>(page_valid, dense.f32_vals, dict_indices, dst.f32_vals, 0.0f, fail_reason); break;
    case PhysicalType::DOUBLE:
        ok = AppendTypedScalarDense<double>(page_valid, dense.f64_vals, dict_indices, dst.f64_vals, 0.0, fail_reason); break;
    case PhysicalType::VARCHAR: {
        uint32_t d = 0u;
        for (size_t i = 0; i < page_valid.size(); ++i) {
            if (page_valid[i] != 0u) {
                const uint32_t si = dict_indices ? dict_indices[d++] : d++;
                if (static_cast<size_t>(si) + 1u >= dense.str_offsets.size()) {
                    return FailReason(fail_reason, "Parquet VARCHAR dict/dense index OOB");
                }
                const uint32_t s = dense.str_offsets[si], e = dense.str_offsets[si + 1u];
                if (e > s) {
                    if (dst.str_bytes.size() + (e - s) > 0xFFFFFFFFULL) {
                        return FailReason(fail_reason, "Parquet string column > 4 GiB");
                    }
                    dst.str_bytes.insert(dst.str_bytes.end(), dense.str_bytes.begin() + s,
                                         dense.str_bytes.begin() + e);
                }
            }
            dst.str_offsets.push_back(static_cast<uint32_t>(dst.str_bytes.size()));
        }
        ok = true;
        break;
    }
    default: return FailReason(fail_reason, "unsupported physical type in Parquet append");
    }
    if (ok) { dst.row_count += static_cast<uint32_t>(page_valid.size()); }
    return ok;
}

bool DecodeParquetPagePayload(const StorageChunkView &chunk, const uint8_t *val_ptr, size_t val_len,
                              const std::vector<uint8_t> &page_valid, uint32_t non_null,
                              const ParquetColumnInfo &ci, const LogicalType &col_type,
                              const DecodedParquetDict *dict, bool strict_end,
                              DecodedColumnBlock &dst, std::string &fail_reason) {
    if (non_null == 0u) { dst.AppendNullRows(chunk.row_count); return true; }

    if (chunk.encoding == StorageEncodingTag::CONSTANT) {
        DecodedParquetDict dense;
        dense.count = 1u;
        const PhysicalType pt = col_type.InternalType();
        if (pt == PhysicalType::VARCHAR) {
            dense.str_offsets.push_back(0u);
            if (chunk.bytes_ptr != nullptr && chunk.bytes_len > 0u) {
                dense.str_bytes.assign(chunk.bytes_ptr, chunk.bytes_ptr + chunk.bytes_len);
            }
            dense.str_offsets.push_back(static_cast<uint32_t>(dense.str_bytes.size()));
        } else if (pt == PhysicalType::FLOAT) {
            const uint32_t bits = static_cast<uint32_t>(chunk.const_i64);
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            dense.f32_vals.assign(1u, f);
        } else if (pt == PhysicalType::DOUBLE) {
            double d = 0.0;
            std::memcpy(&d, &chunk.const_i64, sizeof(double));
            dense.f64_vals.assign(1u, d);
        } else if (pt == PhysicalType::UINT8 || pt == PhysicalType::UINT16 ||
                   pt == PhysicalType::UINT32 || pt == PhysicalType::UINT64) {
            dense.u64_vals.assign(1u, static_cast<uint64_t>(chunk.const_i64));
        } else if (pt == PhysicalType::INT128) {
            dense.i128_vals.assign(1u, hugeint_t(chunk.const_i64));
        } else {
            dense.i64_vals.assign(1u, chunk.const_i64);
        }
        dense.initialized = true;
        std::vector<uint32_t> zeros(non_null, 0u);
        return AppendDenseToDecodedBlock(page_valid, dense, zeros.data(), dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::PARQUET_BYTE_STREAM_SPLIT) {
        uint32_t width = ci.value_width_bytes;
        if (ci.physical_type == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY && ci.type_length > 0) {
            width = static_cast<uint32_t>(ci.type_length);
        } else if (width == 0u) {
            width = chunk.value_width_bytes;
        }
        std::vector<uint8_t> interleaved;
        std::string bss_err;
        if (!DecodeParquetByteStreamSplit(val_ptr, val_len, non_null, width, interleaved,
                                          &bss_err)) {
            return FailReason(fail_reason,
                              bss_err.empty() ? "BYTE_STREAM_SPLIT decode failed" : bss_err);
        }
        DecodedParquetDict dense;
        return DecodeParquetPlainDense(interleaved.data(), interleaved.size(), non_null, ci,
                                       col_type, strict_end, dense, fail_reason) &&
               AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::UNCOMPRESSED_FIXED ||
        chunk.encoding == StorageEncodingTag::UNCOMPRESSED_VARCHAR_FORWARD) {
        DecodedParquetDict dense;
        return DecodeParquetPlainDense(val_ptr, val_len, non_null, ci, col_type, strict_end, dense,
                                       fail_reason) &&
               AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::PARQUET_RLE_DICT) {
        if (!dict || !dict->initialized) { return FailReason(fail_reason, "missing Parquet dict page"); }
        if (!val_ptr || val_len < 1u) { return FailReason(fail_reason, "missing RLE_DICT bit_width"); }
        std::vector<uint32_t> indices;
        size_t consumed = 0u;
        std::string err;
        if (!DecodeRleBitPackedStreamLocal(val_ptr + 1u, val_len - 1u, val_ptr[0], non_null,
                                           indices, &consumed, &err)) {
            return FailReason(fail_reason, err);
        }
        if (strict_end && consumed != val_len - 1u) { return FailReason(fail_reason, "RLE_DICT trailing bytes"); }
        for (uint32_t i = 0u; i < non_null; ++i) {
            if (indices[i] >= dict->count) { return FailReason(fail_reason, "RLE_DICT index OOB"); }
        }
        return AppendDenseToDecodedBlock(page_valid, *dict, indices.data(), dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::PARQUET_DELTA_BP) {
        const bool wrap_i32 = (ci.physical_type == ParquetPhysicalType::INT32);
        std::vector<int64_t> dvals;
        std::string err;
        if (!DecodeDeltaBinaryPackedLocal(val_ptr, val_len, non_null, wrap_i32, dvals, &err)) {
            return FailReason(fail_reason, err);
        }
        DecodedParquetDict dense;
        dense.count = non_null;
        const PhysicalType pt = col_type.InternalType();
        if (pt == PhysicalType::UINT8 || pt == PhysicalType::UINT16 ||
            pt == PhysicalType::UINT32 || pt == PhysicalType::UINT64) {
            dense.u64_vals.resize(non_null);
            for (uint32_t i = 0u; i < non_null; ++i) {
                dense.u64_vals[i] = wrap_i32 ? static_cast<uint64_t>(static_cast<uint32_t>(dvals[i]))
                                             : static_cast<uint64_t>(dvals[i]);
            }
        } else if (pt == PhysicalType::INT128) {
            dense.i128_vals.resize(non_null);
            for (uint32_t i = 0u; i < non_null; ++i) { dense.i128_vals[i] = hugeint_t(dvals[i]); }
        } else {
            dense.i64_vals.swap(dvals);
        }
        return AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::RLE) {
        if (col_type.InternalType() != PhysicalType::BOOL || !val_ptr || val_len < 4u) {
            return FailReason(fail_reason, "invalid Parquet RLE boolean payload");
        }
        const uint32_t rle_len = LoadLE32(val_ptr);
        if (static_cast<size_t>(rle_len) > val_len - 4u) { return FailReason(fail_reason, "RLE boolean OOB"); }
        std::vector<uint32_t> bvals;
        std::string err;
        if (!DecodeRleBitPackedStreamLocal(val_ptr + 4u, rle_len, 1u, non_null, bvals, nullptr, &err)) {
            return FailReason(fail_reason, err);
        }
        DecodedParquetDict dense;
        dense.count = non_null;
        dense.i64_vals.resize(non_null);
        for (uint32_t i = 0u; i < non_null; ++i) { dense.i64_vals[i] = (bvals[i] != 0u) ? 1 : 0; }
        return AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }
    if (chunk.encoding == StorageEncodingTag::PARQUET_DELTA_LEN_BA) {
        std::vector<int64_t> lens;
        size_t consumed = 0u;
        std::string err;
        if (!DecodeDeltaBinaryPackedLocal(val_ptr, val_len, non_null, true, lens, &err, &consumed)) {
            return FailReason(fail_reason, err);
        }
        DecodedParquetDict dense;
        dense.count = non_null;
        dense.str_offsets.resize(static_cast<size_t>(non_null) + 1u, 0u);
        uint64_t total_str_bytes = 0ULL;
        for (uint32_t i = 0u; i < non_null; ++i) {
            if (lens[i] < 0 || static_cast<uint64_t>(lens[i]) > val_len - consumed - total_str_bytes) {
                return FailReason(fail_reason, "DELTA_LENGTH_BYTE_ARRAY string OOB");
            }
            total_str_bytes += static_cast<uint64_t>(lens[i]);
            dense.str_offsets[static_cast<size_t>(i) + 1u] = static_cast<uint32_t>(total_str_bytes);
        }
        if (total_str_bytes > 0ULL) {
            dense.str_bytes.assign(val_ptr + consumed, val_ptr + consumed + total_str_bytes);
        }
        return AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }
    return FailReason(fail_reason, "unsupported Parquet StorageEncodingTag");
}

bool CheckV1AllValidDefPrefix(const uint8_t *ptr, size_t len, uint8_t bw, uint8_t max_def,
                              uint32_t rows, uint32_t &def_len_out) {
    def_len_out = 0u;
    if (!ptr || len < 4u) { return false; }
    const uint32_t dlen = LoadLE32(ptr);
    if (static_cast<size_t>(dlen) > len - 4u) { return false; }
    std::vector<uint32_t> lvls;
    size_t consumed = 0u;
    if (!DecodeRleBitPackedStreamLocal(ptr + 4u, dlen, bw, rows, lvls, &consumed, nullptr) ||
        consumed != dlen || lvls.size() != rows) {
        return false;
    }
    for (uint32_t i = 0u; i < rows; ++i) { if (lvls[i] != static_cast<uint32_t>(max_def)) return false; }
    def_len_out = dlen;
    return true;
}

bool ExpectedFixedPlainBytes(const ParquetColumnInfo &ci, uint32_t non_null, size_t &out) {
    switch (ci.physical_type) {
    case ParquetPhysicalType::BOOLEAN: out = (static_cast<size_t>(non_null) + 7u) / 8u; return true;
    case ParquetPhysicalType::INT32: case ParquetPhysicalType::FLOAT: out = static_cast<size_t>(non_null) * 4u; return true;
    case ParquetPhysicalType::INT64: case ParquetPhysicalType::DOUBLE: out = static_cast<size_t>(non_null) * 8u; return true;
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY:
        if (ci.type_length <= 0) { return false; }
        out = static_cast<size_t>(non_null) * static_cast<size_t>(ci.type_length);
        return true;
    default: return false;
    }
}

bool DecodeParquetChunkIntoBlock(const StorageChunkView &chunk, const uint8_t *page_ptr,
                                 size_t page_len, const ParquetColumnInfo &ci,
                                 const LogicalType &col_type, const DecodedParquetDict *dict,
                                 DecodedColumnBlock &dst, std::string &fail_reason) {
    if (chunk.row_count == 0u) { return true; }
    if (chunk.validity.encoding == StorageValidityEncoding::ALL_NULL) {
        dst.AppendNullRows(chunk.row_count);
        return true;
    }

    std::vector<uint8_t> page_valid;
    const uint8_t *val_ptr = page_ptr;
    size_t val_len = page_len;
    bool maybe_v1_prefix = false;

    if (chunk.validity.encoding == StorageValidityEncoding::ALL_VALID) {
        page_valid.assign(chunk.row_count, 1u);
        maybe_v1_prefix = (chunk.outer_codec != TENZZA_CODEC_NONE && chunk.validity.max_def_level > 0u);
    } else if (chunk.validity.encoding == StorageValidityEncoding::BITMASK_LSB) {
        const size_t nw = (static_cast<size_t>(chunk.row_count) + 63u) / 64u;
        if (!chunk.validity.bitmask_words || static_cast<size_t>(chunk.validity.bitmask_bytes) < nw * 8u) {
            return FailReason(fail_reason, "truncated BITMASK_LSB buffer");
        }
        page_valid.resize(chunk.row_count);
        for (uint32_t i = 0u; i < chunk.row_count; ++i) {
            page_valid[i] = static_cast<uint8_t>((chunk.validity.bitmask_words[i >> 6u] >> (i & 63u)) & 1ULL);
        }
    } else if (chunk.validity.encoding == StorageValidityEncoding::PARQUET_DEF_LEVELS_RLE) {
        std::string err;
        if (chunk.validity.def_levels_ptr != nullptr) {
            if (!DecodeParquetDefLevelsRle(chunk.validity.def_levels_ptr, chunk.validity.def_levels_bytes,
                                           chunk.validity.bit_width, chunk.validity.max_def_level,
                                           chunk.row_count, page_valid, &err)) {
                return FailReason(fail_reason, err);
            }
        } else {
            if (!page_ptr || page_len < 4u) { return FailReason(fail_reason, "truncated V1 def_levels"); }
            const uint32_t dlen = LoadLE32(page_ptr);
            if (static_cast<size_t>(dlen) > page_len - 4u) { return FailReason(fail_reason, "V1 def_levels OOB"); }
            if (!DecodeParquetDefLevelsRle(page_ptr + 4u, dlen, chunk.validity.bit_width,
                                           chunk.validity.max_def_level, chunk.row_count, page_valid, &err)) {
                return FailReason(fail_reason, err);
            }
            val_ptr = page_ptr + 4u + dlen;
            val_len = page_len - 4u - dlen;
        }
    } else {
        return FailReason(fail_reason, "unsupported StorageValidityEncoding");
    }

    uint32_t non_null = 0u;
    for (uint32_t i = 0u; i < chunk.row_count; ++i) { non_null += (page_valid[i] != 0u) ? 1u : 0u; }

    auto run_payload = [&](const uint8_t *p, size_t l, bool strict, DecodedColumnBlock &tgt, std::string &err) {
        return DecodeParquetPagePayload(chunk, p, l, page_valid, non_null, ci, col_type, dict, strict, tgt, err);
    };

    if (maybe_v1_prefix) {
        size_t exact_plain = 0u;
        if (chunk.encoding == StorageEncodingTag::UNCOMPRESSED_FIXED &&
            ExpectedFixedPlainBytes(ci, non_null, exact_plain)) {
            if (page_len == exact_plain) { return run_payload(page_ptr, page_len, false, dst, fail_reason); }
            uint32_t dlen = 0u;
            if (CheckV1AllValidDefPrefix(page_ptr, page_len, chunk.validity.bit_width,
                                         chunk.validity.max_def_level, chunk.row_count, dlen)) {
                return run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, false, dst, fail_reason);
            }
            return FailReason(fail_reason, "compressed Parquet fixed page def-level framing mismatch");
        }
        uint32_t dlen = 0u;
        if (CheckV1AllValidDefPrefix(page_ptr, page_len, chunk.validity.bit_width,
                                     chunk.validity.max_def_level, chunk.row_count, dlen)) {
            DecodedColumnBlock trial; trial.Reserve(col_type, chunk.row_count);
            std::string tmp_err;
            if (run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, true, trial, tmp_err)) {
                return run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, true, dst, fail_reason);
            }
            trial.Reserve(col_type, chunk.row_count);
            if (run_payload(page_ptr, page_len, true, trial, tmp_err)) {
                return run_payload(page_ptr, page_len, true, dst, fail_reason);
            }
            return run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, false, dst, fail_reason);
        }
    }
    return run_payload(val_ptr, val_len, false, dst, fail_reason);
}

// ============================================================================
// Vortex Conversion & Batched GPU Decompression via gpu_codec.hip
// ============================================================================

bool ConvertVortexColumnToBlock(VortexDecodedColumn &vx, const LogicalType &col_type,
                                DecodedColumnBlock &out, std::string &fail_reason) {
    out = DecodedColumnBlock();
    out.type = col_type;
    out.row_count = static_cast<uint32_t>(vx.row_count);
    out.all_valid = vx.validity.empty();
    if (!out.all_valid) { out.valid.swap(vx.validity); }

    if (col_type.id() == LogicalTypeId::SQLNULL || vx.kind == VortexTypeKind::NULL_TYPE) {
        out.all_valid = false;
        out.valid.assign(out.row_count, 0u);
        return true;
    }
    if (vx.kind == VortexTypeKind::BOOL) {
        out.i64_vals.resize(out.row_count);
        for (uint32_t i = 0u; i < out.row_count; ++i) { out.i64_vals[i] = (vx.bool_values[i] != 0u) ? 1 : 0; }
        return true;
    }
    if (vx.kind == VortexTypeKind::UTF8 || vx.kind == VortexTypeKind::BINARY) {
        out.str_offsets.swap(vx.str_offsets);
        out.str_bytes.swap(vx.str_bytes);
        return true;
    }
    if (vx.kind == VortexTypeKind::PRIMITIVE) {
        if (VortexPTypeIsUnsignedInt(vx.ptype)) { out.u64_vals.swap(vx.u64_values); return true; }
        if (VortexPTypeIsSignedInt(vx.ptype))   { out.i64_vals.swap(vx.i64_values); return true; }
        if (vx.ptype == VortexPType::F32)       { out.f32_vals.swap(vx.f32_values); return true; }
        if (vx.ptype == VortexPType::F64)       { out.f64_vals.swap(vx.f64_values); return true; }
    }
    return FailReason(fail_reason, "unsupported Vortex column type conversion");
}



struct GpuDecompressBatch {
    std::vector<TenzzaCodecPageDesc> descs;
    std::vector<uint8_t> src_buf;
    std::vector<uint8_t> dst_buf;
    std::vector<uint32_t> actual_bytes;
    std::vector<int32_t> page_status;

    bool AddPage(TenzzaBlockCodecKind codec, const uint8_t *comp_ptr, uint64_t comp_bytes,
                 uint64_t uncomp_bytes, size_t &batch_idx_out, std::string &fail_reason) {
        const uint64_t max32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        if (comp_bytes > max32 || uncomp_bytes > max32) { return FailReason(fail_reason, "page > 4 GiB"); }
        if (comp_bytes > 0ULL && comp_ptr == nullptr) { return FailReason(fail_reason, "null page ptr"); }
        TenzzaCodecPageDesc desc;
        desc.src_offset = static_cast<uint64_t>(src_buf.size());
        desc.dst_offset = static_cast<uint64_t>(dst_buf.size());
        desc.compressed_bytes = static_cast<uint32_t>(comp_bytes);
        desc.expected_uncompressed_bytes = static_cast<uint32_t>(uncomp_bytes);
        desc.codec = static_cast<int32_t>(codec);
        desc.flags = 0u;
        if (comp_bytes > 0ULL) { src_buf.insert(src_buf.end(), comp_ptr, comp_ptr + static_cast<size_t>(comp_bytes)); }
        dst_buf.resize(dst_buf.size() + static_cast<size_t>(uncomp_bytes));
        batch_idx_out = descs.size();
        descs.push_back(desc);
        return true;
    }

    bool ExecuteOnGpu(uint64_t &gpu_decompressed_pages_inout, bool &used_gpu_codec_inout,
                      std::string &fail_reason) {
        if (descs.empty()) { return true; }
        const PrimitivesApiTable &api = GetPrimitivesApi();
        if (!api.HasGpuCodecApi()) { return FailReason(fail_reason, "GPU codec API unavailable in libtenzza_engine.so"); }
        const uint32_t caps = api.gpu_codec_probe();
        if (caps == static_cast<uint32_t>(TENZZA_CODEC_CAP_NONE)) {
            return FailReason(fail_reason, "no active GPU device reported by tenzza_codec_probe");
        }
        for (size_t i = 0; i < descs.size(); ++i) {
            const TenzzaBlockCodecKind ck = static_cast<TenzzaBlockCodecKind>(descs[i].codec);
            if (ck != TENZZA_CODEC_NONE && (caps & DirectStorageCodecKindToCapBit(ck)) == 0u) {
                return FailReason(fail_reason, "outer block codec unsupported by active GPU codec backend");
            }
        }
        const uint32_t num_pages = static_cast<uint32_t>(descs.size());
        actual_bytes.assign(num_pages, 0u);
        page_status.assign(num_pages, 0);
        const int32_t rc = api.gpu_decompress_batch(
            descs.data(), num_pages, src_buf.empty() ? nullptr : src_buf.data(), src_buf.size(),
            dst_buf.empty() ? nullptr : dst_buf.data(), dst_buf.size(), TENZZA_CODEC_FLAG_HOST_IO,
            nullptr, actual_bytes.data(), page_status.data());
        if (rc != TENZZA_CODEC_OK) { return FailReason(fail_reason, "tenzza_codec_decompress_batch failed: " + std::to_string(rc)); }
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (page_status[i] != TENZZA_CODEC_OK || actual_bytes[i] != descs[i].expected_uncompressed_bytes) {
                return FailReason(fail_reason, "GPU decompression page failure at index " + std::to_string(i));
            }
        }
        gpu_decompressed_pages_inout += static_cast<uint64_t>(num_pages);
        used_gpu_codec_inout = true;
        return true;
    }

    const uint8_t *PageData(size_t bi) const { return dst_buf.data() + static_cast<size_t>(descs[bi].dst_offset); }
    size_t PageLength(size_t bi) const { return static_cast<size_t>(actual_bytes[bi]); }
};

} // namespace

// ============================================================================
// DecodedColumnBlock & Vector Materialization
// ============================================================================

void DecodedColumnBlock::Reserve(const LogicalType &lt, uint32_t n) {
    *this = DecodedColumnBlock();
    type = lt;
    if (lt.id() == LogicalTypeId::SQLNULL) { all_valid = false; valid.reserve(n); return; }
    switch (lt.InternalType()) {
    case PhysicalType::BOOL: case PhysicalType::INT8: case PhysicalType::INT16:
    case PhysicalType::INT32: case PhysicalType::INT64: i64_vals.reserve(n); break;
    case PhysicalType::UINT8: case PhysicalType::UINT16:
    case PhysicalType::UINT32: case PhysicalType::UINT64: u64_vals.reserve(n); break;
    case PhysicalType::INT128: i128_vals.reserve(n); break;
    case PhysicalType::FLOAT: f32_vals.reserve(n); break;
    case PhysicalType::DOUBLE: f64_vals.reserve(n); break;
    case PhysicalType::VARCHAR:
        str_offsets.reserve(static_cast<size_t>(n) + 1u);
        str_offsets.push_back(0u);
        break;
    default: break;
    }
}

void DecodedColumnBlock::AppendNullRows(uint32_t count) {
    if (count == 0u) { return; }
    if (all_valid) { valid.assign(row_count, 1u); all_valid = false; }
    valid.insert(valid.end(), count, 0u);
    if (type.id() != LogicalTypeId::SQLNULL) {
        switch (type.InternalType()) {
        case PhysicalType::BOOL: case PhysicalType::INT8: case PhysicalType::INT16:
        case PhysicalType::INT32: case PhysicalType::INT64: i64_vals.insert(i64_vals.end(), count, 0); break;
        case PhysicalType::UINT8: case PhysicalType::UINT16:
        case PhysicalType::UINT32: case PhysicalType::UINT64: u64_vals.insert(u64_vals.end(), count, 0ULL); break;
        case PhysicalType::INT128: i128_vals.insert(i128_vals.end(), count, hugeint_t(0)); break;
        case PhysicalType::FLOAT: f32_vals.insert(f32_vals.end(), count, 0.0f); break;
        case PhysicalType::DOUBLE: f64_vals.insert(f64_vals.end(), count, 0.0); break;
        case PhysicalType::VARCHAR: str_offsets.insert(str_offsets.end(), count, static_cast<uint32_t>(str_bytes.size())); break;
        default: break;
        }
    }
    row_count += count;
}

void DecodedColumnBlock::AppendValidityFlags(const std::vector<uint8_t> &flags) {
    bool has_null = false;
    for (size_t i = 0; i < flags.size(); ++i) { if (flags[i] == 0u) { has_null = true; break; } }
    if (all_valid && !has_null) { return; }
    if (all_valid) { valid.assign(row_count, 1u); all_valid = false; }
    valid.insert(valid.end(), flags.begin(), flags.end());
}

bool IsSupportedDirectLogicalType(const LogicalType &lt) {
    if (lt.IsNested()) { return false; }
    switch (lt.id()) {
    case LogicalTypeId::SQLNULL: case LogicalTypeId::BOOLEAN: case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT: case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT: case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER: case LogicalTypeId::UBIGINT: case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE: case LogicalTypeId::DATE: case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ: case LogicalTypeId::DECIMAL:
    case LogicalTypeId::VARCHAR: case LogicalTypeId::BLOB:
        return true;
    default: return false;
    }
}

void WriteDecodedRowsToVector(const DecodedColumnBlock &col, const uint32_t *sel_rows, idx_t count,
                              Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    if (col.type.id() == LogicalTypeId::SQLNULL) { validity.SetAllInvalid(count); return; }
    validity.SetAllValid(count);
    switch (col.type.InternalType()) {
    case PhysicalType::BOOL: {
        auto *dst = FlatVector::GetData<bool>(vec);
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t r = sel_rows[i];
            if (!col.IsValid(r)) { validity.SetInvalid(i); dst[i] = false; }
            else { dst[i] = (col.i64_vals[r] != 0); }
        }
        return;
    }
    case PhysicalType::INT8:   WriteNumericSlice<int8_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT16:  WriteNumericSlice<int16_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT32:  WriteNumericSlice<int32_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT64:  WriteNumericSlice<int64_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT8:  WriteNumericSlice<uint8_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT16: WriteNumericSlice<uint16_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT32: WriteNumericSlice<uint32_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT64: WriteNumericSlice<uint64_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT128: WriteNumericSlice<hugeint_t>(col, col.i128_vals, sel_rows, count, vec); return;
    case PhysicalType::FLOAT:  WriteNumericSlice<float>(col, col.f32_vals, sel_rows, count, vec); return;
    case PhysicalType::DOUBLE: WriteNumericSlice<double>(col, col.f64_vals, sel_rows, count, vec); return;
    case PhysicalType::VARCHAR: {
        auto *dst = FlatVector::GetData<string_t>(vec);
        const bool is_blob = (col.type.id() == LogicalTypeId::BLOB);
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t r = sel_rows[i];
            if (!col.IsValid(r)) { validity.SetInvalid(i); continue; }
            const uint32_t s = col.str_offsets[r], e = col.str_offsets[r + 1u];
            const idx_t slen = static_cast<idx_t>(e - s);
            const char *sptr = (slen > 0u) ? reinterpret_cast<const char *>(col.str_bytes.data() + s) : "";
            dst[i] = is_blob ? StringVector::AddStringOrBlob(vec, sptr, slen)
                             : StringVector::AddString(vec, sptr, slen);
        }
        return;
    }
    default: return;
    }
}

uint32_t DirectStorageCodecKindToCapBit(TenzzaBlockCodecKind codec) {
    switch (codec) {
    case TENZZA_CODEC_SNAPPY:  return static_cast<uint32_t>(TENZZA_CODEC_CAP_SNAPPY);
    case TENZZA_CODEC_LZ4_RAW: return static_cast<uint32_t>(TENZZA_CODEC_CAP_LZ4_RAW);
    case TENZZA_CODEC_ZSTD:    return static_cast<uint32_t>(TENZZA_CODEC_CAP_ZSTD);
    case TENZZA_CODEC_GZIP:    return static_cast<uint32_t>(TENZZA_CODEC_CAP_GZIP);
    default:                   return static_cast<uint32_t>(TENZZA_CODEC_CAP_NONE);
    }
}

// ============================================================================
// Metadata-Only ZoneMap Row-Group Pruning
// ============================================================================

bool ExtractDirectScaledInt64FromValue(const Value &val, const LogicalType &col_type, int64_t &out) {
    if (val.IsNull()) { return false; }
    Value cast_v;
    try { cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type); }
    catch (...) { return false; }
    if (cast_v.IsNull()) { return false; }
    switch (col_type.InternalType()) {
    case PhysicalType::BOOL:   out = BooleanValue::Get(cast_v) ? 1 : 0; return true;
    case PhysicalType::INT8:   out = static_cast<int64_t>(TinyIntValue::Get(cast_v)); return true;
    case PhysicalType::INT16:  out = static_cast<int64_t>(SmallIntValue::Get(cast_v)); return true;
    case PhysicalType::INT32:  out = static_cast<int64_t>(IntegerValue::Get(cast_v)); return true;
    case PhysicalType::INT64:  out = BigIntValue::Get(cast_v); return true;
    case PhysicalType::UINT8:  out = static_cast<int64_t>(UTinyIntValue::Get(cast_v)); return true;
    case PhysicalType::UINT16: out = static_cast<int64_t>(USmallIntValue::Get(cast_v)); return true;
    case PhysicalType::UINT32: out = static_cast<int64_t>(UIntegerValue::Get(cast_v)); return true;
    case PhysicalType::UINT64: {
        const uint64_t u = UBigIntValue::Get(cast_v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return false; }
        out = static_cast<int64_t>(u);
        return true;
    }
    default: return false;
    }
}

// Sound ZoneMap evaluation: returns true = KEEP block, false = PRUNE block.
bool EvalStorageTableFilterOnBlockStats(const TableFilter &tf, const StorageBlockStats &st,
                                 const LogicalType &col_type) {
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter || EvalStorageTableFilterOnBlockStats(*opt.child_filter, st, col_type);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] && !EvalStorageTableFilterOnBlockStats(*conj.child_filters[i], st, col_type)) { return false; }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) { return true; }
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] || EvalStorageTableFilterOnBlockStats(*conj.child_filters[i], st, col_type)) { return true; }
        }
        return false;
    }
    case TableFilterType::IS_NULL:     return st.has_null;
    case TableFilterType::IS_NOT_NULL: return !st.all_null;
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cmp = tf.Cast<ConstantFilter>();
        const ExpressionType op = cmp.comparison_type;
        if (op != ExpressionType::COMPARE_EQUAL && op != ExpressionType::COMPARE_NOTEQUAL &&
            op != ExpressionType::COMPARE_LESSTHAN && op != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            op != ExpressionType::COMPARE_GREATERTHAN && op != ExpressionType::COMPARE_GREATERTHANOREQUALTO) { return true; }
        if (cmp.constant.IsNull() || st.all_null) { return false; }
        if (!st.has_min_max) { return true; }
        if (st.is_floating) {
            // Under DuckDB total-order float semantics, NaN > finite / >= finite / != finite
            // are TRUE, while Parquet/storage float min/max exclude NaN unless proven NaN-free.
            if (op == ExpressionType::COMPARE_GREATERTHAN ||
                op == ExpressionType::COMPARE_GREATERTHANOREQUALTO ||
                op == ExpressionType::COMPARE_NOTEQUAL) { return true; }
            double cval = 0.0;
            if (!ExtractDoubleFromValue(cmp.constant, col_type, cval) ||
                std::isnan(cval) || std::isnan(st.min_f64) || std::isnan(st.max_f64)) { return true; }
            return EvalRangeCmp(op, cval, st.min_f64, st.max_f64);
        }
        int64_t cval = 0;
        if (st.min_i64 > st.max_i64 || !ExtractDirectScaledInt64FromValue(cmp.constant, col_type, cval)) { return true; }
        return EvalRangeCmp(op, cval, st.min_i64, st.max_i64);
    }
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        if (st.all_null || inf.values.empty()) { return false; }
        if (!st.has_min_max) { return true; }
        for (idx_t i = 0; i < inf.values.size(); ++i) {
            if (inf.values[i].IsNull()) { continue; }
            if (st.is_floating) {
                double v = 0.0;
                if (std::isnan(st.min_f64) || std::isnan(st.max_f64) ||
                    !ExtractDoubleFromValue(inf.values[i], col_type, v) || std::isnan(v)) { return true; }
                if (v >= st.min_f64 && v <= st.max_f64) { return true; }
            } else {
                int64_t v = 0;
                if (st.min_i64 > st.max_i64 || !ExtractDirectScaledInt64FromValue(inf.values[i], col_type, v)) { return true; }
                if (v >= st.min_i64 && v <= st.max_i64) { return true; }
            }
        }
        return false;
    }
    default: return true;
    }
}

// ============================================================================
// Direct Storage Row-Group / Block CPU Fallback Decoder
// ============================================================================

bool DecodeDirectStorageBlockCpu(CompressedStorageSource &source, StorageBackendKind actual_backend,
                                 ParquetDirectAdapter *parquet_single,
                                 ParquetMultiFileAdapter *parquet_multi, uint32_t blk,
                                 uint32_t block_row_count,
                                 const std::vector<uint32_t> &needed_phys_cols,
                                 const vector<LogicalType> &returned_types,
                                 std::vector<DecodedColumnBlock> &decoded_cols_out,
                                 uint64_t &block_segs_out,
                                 uint64_t &gpu_decompressed_pages_inout,
                                 bool &used_gpu_codec_inout, std::string &fail_reason) {
    decoded_cols_out.clear();
    decoded_cols_out.resize(needed_phys_cols.size());
    block_segs_out = 0ULL;

    VortexDirectAdapter *vortex_adapter = (actual_backend == StorageBackendKind::VORTEX)
                                              ? dynamic_cast<VortexDirectAdapter *>(&source)
                                              : nullptr;
    if (actual_backend == StorageBackendKind::VORTEX && !vortex_adapter) {
        return FailReason(fail_reason, "VORTEX source is not VortexDirectAdapter");
    }

    if (actual_backend == StorageBackendKind::VORTEX) {
        std::vector<VortexDecodedColumn> vx_cols;
        std::string vx_err;
        if (!vortex_adapter->DecodeBlockColumnsBatch(blk, needed_phys_cols, vx_cols, &vx_err)) {
            return FailReason(fail_reason,
                              vx_err.empty() ? "Vortex DecodeBlockColumnsBatch failed" : vx_err);
        }
        if (vx_cols.size() != needed_phys_cols.size()) {
            return FailReason(fail_reason, "Vortex DecodeBlockColumnsBatch column count mismatch");
        }
        for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
            const uint32_t phys_col = needed_phys_cols[s];
            const LogicalType &col_type = returned_types[phys_col];
            if (vx_cols[s].row_count != static_cast<uint64_t>(block_row_count) ||
                !ConvertVortexColumnToBlock(vx_cols[s], col_type, decoded_cols_out[s], fail_reason)) {
                if (fail_reason.empty()) { fail_reason = "Vortex decoded row count mismatch"; }
                return false;
            }
        }
        block_segs_out = static_cast<uint64_t>(needed_phys_cols.size());
    } else {
        std::vector<std::pair<uint32_t, uint32_t> > blk_pairs;
        blk_pairs.reserve(needed_phys_cols.size());
        for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
            blk_pairs.push_back(std::make_pair(blk, needed_phys_cols[s]));
        }
        std::vector<std::vector<StorageChunkView> > pinned_cols;
        std::string pin_err;
        if (!source.PinCompressedSegmentsBatch(blk_pairs, pinned_cols, &pin_err)) {
            return FailReason(fail_reason,
                              pin_err.empty() ? "PinCompressedSegmentsBatch failed" : pin_err);
        }
        if (pinned_cols.size() != needed_phys_cols.size()) {
            return FailReason(fail_reason, "PinCompressedSegmentsBatch output size mismatch");
        }
        for (size_t s = 0; s < pinned_cols.size(); ++s) {
            for (size_t pi = 0; pi < pinned_cols[s].size(); ++pi) {
                if (pinned_cols[s][pi].encoding == StorageEncodingTag::UNSUPPORTED_FAIL_CLOSED) {
                    return FailReason(fail_reason, pinned_cols[s][pi].fail_reason.empty()
                                                       ? "unsupported segment encoding"
                                                       : pinned_cols[s][pi].fail_reason);
                }
            }
            block_segs_out += static_cast<uint64_t>(pinned_cols[s].size());
        }

        GpuDecompressBatch gpu_batch;
        std::vector<std::vector<int64_t> > data_batch_idx(needed_phys_cols.size());
        std::vector<int64_t> dict_batch_idx(needed_phys_cols.size(), -1);
        std::vector<ParquetDictionaryPageView> col_dict_views(needed_phys_cols.size());

        for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
            const auto &chunks = pinned_cols[s];
            data_batch_idx[s].assign(chunks.size(), -1);
            for (size_t pi = 0; pi < chunks.size(); ++pi) {
                const StorageChunkView &ch = chunks[pi];
                if (ch.encoding == StorageEncodingTag::PARQUET_RLE_DICT && !col_dict_views[s].present) {
                    ParquetDictionaryPageView dv;
                    if (!ParquetDirectAdapter::GetDictionaryPageForChunk(ch, dv) || !dv.present) {
                        return FailReason(fail_reason, "PARQUET_RLE_DICT missing dictionary page");
                    }
                    col_dict_views[s] = dv;
                    if (dv.outer_codec != TENZZA_CODEC_NONE) {
                        size_t bi = 0u;
                        if (!gpu_batch.AddPage(dv.outer_codec, dv.data_ptr, dv.compressed_bytes,
                                               dv.uncompressed_bytes, bi, fail_reason)) { return false; }
                        dict_batch_idx[s] = static_cast<int64_t>(bi);
                    }
                }
                if (ch.outer_codec != TENZZA_CODEC_NONE) {
                    size_t bi = 0u;
                    if (!gpu_batch.AddPage(ch.outer_codec, ch.data_ptr, ch.data_bytes,
                                           ch.uncompressed_bytes, bi, fail_reason)) { return false; }
                    data_batch_idx[s][pi] = static_cast<int64_t>(bi);
                }
            }
        }
        if (!gpu_batch.ExecuteOnGpu(gpu_decompressed_pages_inout, used_gpu_codec_inout, fail_reason)) { return false; }

        size_t multi_file_idx = 0u;
        uint32_t multi_local_rg = 0u;
        if (parquet_multi &&
            !parquet_multi->ResolveBlockToFileRowGroup(blk, multi_file_idx,
                                                              multi_local_rg)) {
            return FailReason(fail_reason, "ParquetMultiFileAdapter block resolve failed");
        }
        (void)multi_local_rg;

        for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
            const uint32_t phys_col = needed_phys_cols[s];
            const LogicalType &col_type = returned_types[phys_col];
            ParquetColumnInfo dummy_ci;
            const ParquetColumnInfo *ci_ptr = &dummy_ci;
            bool is_synthetic_col = false;
            if (parquet_single) {
                ci_ptr = parquet_single->GetColumnInfo(phys_col);
                if (!ci_ptr) { return FailReason(fail_reason, "ParquetColumnInfo OOB"); }
            } else if (parquet_multi) {
                MultiFileColumnMapping m;
                if (!parquet_multi->GetColumnMapping(multi_file_idx, phys_col, m)) {
                    return FailReason(fail_reason, "ParquetMultiFileAdapter column mapping OOB");
                }
                if (m.kind == MultiFileColumnSourceKind::PHYSICAL) {
                    std::shared_ptr<ParquetDirectAdapter> fad =
                        parquet_multi->GetFileAdapter(multi_file_idx);
                    ci_ptr = fad ? fad->GetColumnInfo(m.phys_col_idx) : nullptr;
                    if (!ci_ptr) { return FailReason(fail_reason, "ParquetColumnInfo OOB"); }
                } else {
                    is_synthetic_col = true;
                }
            }
            const ParquetColumnInfo &ci = *ci_ptr;
            DecodedParquetDict decoded_dict;
            const DecodedParquetDict *dict_ptr = nullptr;
            if (!is_synthetic_col && col_dict_views[s].present) {
                const uint8_t *db = (dict_batch_idx[s] >= 0)
                                        ? gpu_batch.PageData(static_cast<size_t>(dict_batch_idx[s]))
                                        : col_dict_views[s].data_ptr;
                const size_t dl = (dict_batch_idx[s] >= 0)
                                      ? gpu_batch.PageLength(static_cast<size_t>(dict_batch_idx[s]))
                                      : static_cast<size_t>(col_dict_views[s].uncompressed_bytes);
                if (!DecodeParquetPlainDense(db, dl, col_dict_views[s].num_values, ci, col_type,
                                             false, decoded_dict, fail_reason)) { return false; }
                dict_ptr = &decoded_dict;
            }
            decoded_cols_out[s].Reserve(col_type, block_row_count);
            for (size_t pi = 0; pi < pinned_cols[s].size(); ++pi) {
                const StorageChunkView &ch = pinned_cols[s][pi];
                const uint8_t *pp = (data_batch_idx[s][pi] >= 0)
                                        ? gpu_batch.PageData(static_cast<size_t>(data_batch_idx[s][pi]))
                                        : ch.data_ptr;
                const size_t pl = (data_batch_idx[s][pi] >= 0)
                                      ? gpu_batch.PageLength(static_cast<size_t>(data_batch_idx[s][pi]))
                                      : static_cast<size_t>(ch.data_bytes);
                if (!DecodeParquetChunkIntoBlock(ch, pp, pl, ci, col_type, dict_ptr,
                                                 decoded_cols_out[s], fail_reason)) { return false; }
            }
            if (decoded_cols_out[s].row_count != block_row_count) {
                return FailReason(fail_reason, "Parquet row count mismatch");
            }
        }
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
