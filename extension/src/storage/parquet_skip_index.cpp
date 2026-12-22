// SPDX-License-Identifier: Apache-2.0
// Lazy-loaded, cached Parquet Split-Block Bloom Filter and Page Index (ColumnIndex / OffsetIndex)
// skipping & selective page pinning.
// Strict -std=c++11; uses DuckDB's in-tree Parquet Thrift headers/symbols with zero patches.

#include "storage/parquet_skip_index.hpp"

#include "storage/local_file_metadata_cache.hpp"
#include "storage/split_block_bloom.hpp"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "parquet_types.h"
#include "thrift/protocol/TCompactProtocol.h"
#include "thrift/transport/TVirtualTransport.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kMaxBloomBitsetBytes = 64ULL * 1024ULL * 1024ULL;
static const uint64_t kMaxPageIndexBytes = 32ULL * 1024ULL * 1024ULL;
static const uint64_t kBloomHeaderProbeBytes = 128ULL;

class SkipReadSliceTransport
    : public apache::thrift::transport::TVirtualTransport<SkipReadSliceTransport> {
public:
    SkipReadSliceTransport(const uint8_t *data, uint32_t len)
        : data_(data), len_(len), pos_(0u) {}
    bool isOpen() const override { return true; }
    bool peek() override { return pos_ < len_; }

    uint32_t read(uint8_t *buf, uint32_t len) {
        const uint32_t avail = len_ - pos_;
        const uint32_t take = (len < avail) ? len : avail;
        if (take > 0u) {
            std::memcpy(buf, data_ + pos_, take);
            pos_ += take;
        }
        return take;
    }

    uint32_t readAll(uint8_t *buf, uint32_t len) {
        if (len > len_ - pos_) {
            throw std::runtime_error("unexpected EOF decoding Parquet skip-index Thrift struct");
        }
        if (len > 0u) {
            std::memcpy(buf, data_ + pos_, len);
            pos_ += len;
        }
        return len;
    }

    uint32_t Position() const { return pos_; }

private:
    const uint8_t *data_;
    uint32_t len_;
    uint32_t pos_;
};

bool ParseBloomFromBuffer(const uint8_t *buf, size_t len, ParquetCachedBloomFilter &out) {
    out = ParquetCachedBloomFilter();
    if (!buf || len < 4u || len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    duckdb_parquet::BloomFilterHeader hdr;
    uint32_t hdr_len = 0u;
    try {
        std::shared_ptr<SkipReadSliceTransport> slice(
            new SkipReadSliceTransport(buf, static_cast<uint32_t>(len)));
        apache::thrift::protocol::TCompactProtocolT<SkipReadSliceTransport> proto(slice);
        hdr.read(&proto);
        hdr_len = slice->Position();
    } catch (...) {
        return false;
    }
    if (!hdr.algorithm.__isset.BLOCK || !hdr.hash.__isset.XXHASH ||
        !hdr.compression.__isset.UNCOMPRESSED) {
        return false;
    }
    if (hdr.numBytes <= 0 || (hdr.numBytes % 32) != 0) {
        return false;
    }
    const uint64_t bitset_bytes = static_cast<uint64_t>(hdr.numBytes);
    if (bitset_bytes > kMaxBloomBitsetBytes || hdr_len > len ||
        bitset_bytes > static_cast<uint64_t>(len - hdr_len)) {
        return false;
    }
    const uint32_t num_words = static_cast<uint32_t>(bitset_bytes / 4ULL);
    out.bitset_u32.resize(num_words);
    std::memcpy(out.bitset_u32.data(), buf + hdr_len, static_cast<size_t>(bitset_bytes));
    out.num_blocks = static_cast<uint32_t>(bitset_bytes / 32ULL);
    out.present = (out.num_blocks > 0u);
    return out.present;
}

bool EncodeSignedBigEndian(hugeint_t val, size_t width_bytes, std::vector<uint8_t> &out) {
    if (width_bytes == 0u || width_bytes > 16u) {
        return false;
    }
    uint8_t full[16];
    uint64_t hi = 0ULL;
    std::memcpy(&hi, &val.upper, sizeof(uint64_t));
    const uint64_t lo = val.lower;
    for (size_t i = 0u; i < 8u; ++i) {
        full[i] = static_cast<uint8_t>((hi >> ((7u - i) * 8u)) & 0xFFULL);
        full[8u + i] = static_cast<uint8_t>((lo >> ((7u - i) * 8u)) & 0xFFULL);
    }
    const bool neg = (val.upper < 0);
    const uint8_t expected_sign = neg ? 0xFFu : 0x00u;
    const size_t skip = 16u - width_bytes;
    for (size_t i = 0u; i < skip; ++i) {
        if (full[i] != expected_sign) {
            return false;
        }
    }
    if (((full[skip] & 0x80u) != 0u) != neg) {
        return false;
    }
    out.assign(full + skip, full + 16u);
    return true;
}

bool HashValueForParquetBloom(const Value &val, const LogicalType &col_type,
                              const ParquetColumnInfo &col_info, uint64_t &hash_out) {
    if (val.IsNull()) {
        return false;
    }
    Value cast_v;
    try {
        cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
    } catch (...) {
        return false;
    }
    if (cast_v.IsNull()) {
        return false;
    }

    switch (col_info.physical_type) {
    case ParquetPhysicalType::INT32: {
        uint32_t raw32 = 0u;
        switch (col_type.InternalType()) {
        case PhysicalType::INT8: {
            const int32_t v = static_cast<int32_t>(TinyIntValue::Get(cast_v));
            std::memcpy(&raw32, &v, 4u);
            break;
        }
        case PhysicalType::INT16: {
            const int32_t v = static_cast<int32_t>(SmallIntValue::Get(cast_v));
            std::memcpy(&raw32, &v, 4u);
            break;
        }
        case PhysicalType::INT32: {
            const int32_t v = IntegerValue::Get(cast_v);
            std::memcpy(&raw32, &v, 4u);
            break;
        }
        case PhysicalType::UINT8:
            raw32 = static_cast<uint32_t>(UTinyIntValue::Get(cast_v));
            break;
        case PhysicalType::UINT16:
            raw32 = static_cast<uint32_t>(USmallIntValue::Get(cast_v));
            break;
        case PhysicalType::UINT32:
            raw32 = UIntegerValue::Get(cast_v);
            break;
        default:
            return false;
        }
        uint8_t buf[4];
        std::memcpy(buf, &raw32, 4u);
        hash_out = ParquetXxHash64(buf, 4u, 0ULL);
        return true;
    }
    case ParquetPhysicalType::INT64: {
        uint64_t raw64 = 0ULL;
        switch (col_type.InternalType()) {
        case PhysicalType::INT8: {
            const int64_t v = static_cast<int64_t>(TinyIntValue::Get(cast_v));
            std::memcpy(&raw64, &v, 8u);
            break;
        }
        case PhysicalType::INT16: {
            const int64_t v = static_cast<int64_t>(SmallIntValue::Get(cast_v));
            std::memcpy(&raw64, &v, 8u);
            break;
        }
        case PhysicalType::INT32: {
            const int64_t v = static_cast<int64_t>(IntegerValue::Get(cast_v));
            std::memcpy(&raw64, &v, 8u);
            break;
        }
        case PhysicalType::INT64: {
            const int64_t v = BigIntValue::Get(cast_v);
            std::memcpy(&raw64, &v, 8u);
            break;
        }
        case PhysicalType::UINT8:
            raw64 = static_cast<uint64_t>(UTinyIntValue::Get(cast_v));
            break;
        case PhysicalType::UINT16:
            raw64 = static_cast<uint64_t>(USmallIntValue::Get(cast_v));
            break;
        case PhysicalType::UINT32:
            raw64 = static_cast<uint64_t>(UIntegerValue::Get(cast_v));
            break;
        case PhysicalType::UINT64:
            raw64 = UBigIntValue::Get(cast_v);
            break;
        default:
            return false;
        }
        uint8_t buf[8];
        std::memcpy(buf, &raw64, 8u);
        hash_out = ParquetXxHash64(buf, 8u, 0ULL);
        return true;
    }
    case ParquetPhysicalType::FLOAT: {
        if (col_type.InternalType() != PhysicalType::FLOAT) {
            return false;
        }
        const float f = FloatValue::Get(cast_v);
        if (std::isnan(f) || f == 0.0f) {
            // Fail-open on NaN and +/-0.0 bit sign edge cases.
            return false;
        }
        uint8_t buf[4];
        std::memcpy(buf, &f, 4u);
        hash_out = ParquetXxHash64(buf, 4u, 0ULL);
        return true;
    }
    case ParquetPhysicalType::DOUBLE: {
        if (col_type.InternalType() != PhysicalType::DOUBLE) {
            return false;
        }
        const double d = DoubleValue::Get(cast_v);
        if (std::isnan(d) || d == 0.0) {
            return false;
        }
        uint8_t buf[8];
        std::memcpy(buf, &d, 8u);
        hash_out = ParquetXxHash64(buf, 8u, 0ULL);
        return true;
    }
    case ParquetPhysicalType::BYTE_ARRAY: {
        if (col_info.is_decimal || col_type.InternalType() != PhysicalType::VARCHAR) {
            return false;
        }
        const std::string s = StringValue::Get(cast_v);
        hash_out = ParquetXxHash64(reinterpret_cast<const uint8_t *>(s.data()), s.size(), 0ULL);
        return true;
    }
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY: {
        if (!col_info.is_decimal || col_info.type_length <= 0 || col_info.type_length > 16) {
            return false;
        }
        hugeint_t h(0);
        switch (col_type.InternalType()) {
        case PhysicalType::INT16:
            h = hugeint_t(SmallIntValue::Get(cast_v));
            break;
        case PhysicalType::INT32:
            h = hugeint_t(IntegerValue::Get(cast_v));
            break;
        case PhysicalType::INT64:
            h = hugeint_t(BigIntValue::Get(cast_v));
            break;
        case PhysicalType::INT128:
            h = HugeIntValue::Get(cast_v);
            break;
        default:
            return false;
        }
        std::vector<uint8_t> be;
        if (!EncodeSignedBigEndian(h, static_cast<size_t>(col_info.type_length), be)) {
            return false;
        }
        hash_out = ParquetXxHash64(be.data(), be.size(), 0ULL);
        return true;
    }
    default:
        return false;
    }
}

bool DecodeBigEndianSigned64Local(const uint8_t *bytes, size_t len, int64_t &out) {
    if (!bytes || len == 0u) {
        return false;
    }
    const bool neg = (bytes[0] & 0x80u) != 0u;
    if (len > 8u) {
        const uint8_t sb = neg ? 0xFFu : 0x00u;
        for (size_t i = 0u; i < len - 8u; ++i) {
            if (bytes[i] != sb) {
                return false;
            }
        }
        if (((bytes[len - 8u] & 0x80u) != 0u) != neg) {
            return false;
        }
    }
    uint64_t acc = neg ? ~uint64_t(0) : uint64_t(0);
    const size_t start = (len > 8u) ? (len - 8u) : 0u;
    for (size_t i = start; i < len; ++i) {
        acc = (acc << 8u) | static_cast<uint64_t>(bytes[i]);
    }
    std::memcpy(&out, &acc, sizeof(int64_t));
    return true;
}

bool ExtractPageMinMaxNumeric(const ParquetColumnInfo &col, const std::string &min_bytes,
                              const std::string &max_bytes, StorageBlockStats &out) {
    if (min_bytes.empty() || max_bytes.empty()) {
        return false;
    }
    const uint8_t *mn_p = reinterpret_cast<const uint8_t *>(min_bytes.data());
    const uint8_t *mx_p = reinterpret_cast<const uint8_t *>(max_bytes.data());
    const size_t mn_n = min_bytes.size();
    const size_t mx_n = max_bytes.size();

    if (col.is_decimal &&
        (col.physical_type == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY ||
         col.physical_type == ParquetPhysicalType::BYTE_ARRAY)) {
        int64_t mn = 0;
        int64_t mx = 0;
        if (!DecodeBigEndianSigned64Local(mn_p, mn_n, mn) ||
            !DecodeBigEndianSigned64Local(mx_p, mx_n, mx) || mn > mx) {
            return false;
        }
        out.is_floating = false;
        out.min_i64 = mn;
        out.max_i64 = mx;
        out.has_min_max = true;
        return true;
    }

    switch (col.physical_type) {
    case ParquetPhysicalType::BOOLEAN: {
        if (mn_n != 1u || mx_n != 1u) {
            return false;
        }
        const int64_t mn = (mn_p[0] != 0u) ? 1 : 0;
        const int64_t mx = (mx_p[0] != 0u) ? 1 : 0;
        if (mn > mx) {
            return false;
        }
        out.is_floating = false;
        out.min_i64 = mn;
        out.max_i64 = mx;
        out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::INT32: {
        if (mn_n != 4u || mx_n != 4u) {
            return false;
        }
        if (col.is_signed) {
            int32_t mn = 0;
            int32_t mx = 0;
            std::memcpy(&mn, mn_p, 4u);
            std::memcpy(&mx, mx_p, 4u);
            if (mn > mx) {
                return false;
            }
            out.min_i64 = static_cast<int64_t>(mn);
            out.max_i64 = static_cast<int64_t>(mx);
        } else {
            uint32_t mn = 0u;
            uint32_t mx = 0u;
            std::memcpy(&mn, mn_p, 4u);
            std::memcpy(&mx, mx_p, 4u);
            if (mn > mx) {
                return false;
            }
            out.min_i64 = static_cast<int64_t>(mn);
            out.max_i64 = static_cast<int64_t>(mx);
        }
        out.is_floating = false;
        out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::INT64: {
        if (mn_n != 8u || mx_n != 8u) {
            return false;
        }
        if (col.is_signed) {
            int64_t mn = 0;
            int64_t mx = 0;
            std::memcpy(&mn, mn_p, 8u);
            std::memcpy(&mx, mx_p, 8u);
            if (mn > mx) {
                return false;
            }
            out.min_i64 = mn;
            out.max_i64 = mx;
        } else {
            uint64_t mn = 0ULL;
            uint64_t mx = 0ULL;
            std::memcpy(&mn, mn_p, 8u);
            std::memcpy(&mx, mx_p, 8u);
            const uint64_t lim = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            if (mn > mx || mn > lim || mx > lim) {
                return false;
            }
            out.min_i64 = static_cast<int64_t>(mn);
            out.max_i64 = static_cast<int64_t>(mx);
        }
        out.is_floating = false;
        out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::FLOAT: {
        if (mn_n != 4u || mx_n != 4u) {
            return false;
        }
        float mn = 0.0f;
        float mx = 0.0f;
        std::memcpy(&mn, mn_p, 4u);
        std::memcpy(&mx, mx_p, 4u);
        if (std::isnan(mn) || std::isnan(mx) || mn > mx) {
            return false;
        }
        out.is_floating = true;
        out.min_f64 = static_cast<double>(mn);
        out.max_f64 = static_cast<double>(mx);
        out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::DOUBLE: {
        if (mn_n != 8u || mx_n != 8u) {
            return false;
        }
        double mn = 0.0;
        double mx = 0.0;
        std::memcpy(&mn, mn_p, 8u);
        std::memcpy(&mx, mx_p, 8u);
        if (std::isnan(mn) || std::isnan(mx) || mn > mx) {
            return false;
        }
        out.is_floating = true;
        out.min_f64 = mn;
        out.max_f64 = mx;
        out.has_min_max = true;
        return true;
    }
    default:
        return false;
    }
}

bool ExtractInt64FromDuckValue(const Value &val, const LogicalType &col_type, int64_t &out) {
    if (val.IsNull()) {
        return false;
    }
    Value cast_v;
    try {
        cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
    } catch (...) {
        return false;
    }
    if (cast_v.IsNull()) {
        return false;
    }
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
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(u);
        return true;
    }
    default:
        return false;
    }
}

bool ExtractDoubleFromDuckValue(const Value &val, const LogicalType &col_type, double &out) {
    if (val.IsNull()) {
        return false;
    }
    Value cast_v;
    try {
        cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
    } catch (...) {
        return false;
    }
    if (cast_v.IsNull()) {
        return false;
    }
    if (col_type.InternalType() == PhysicalType::FLOAT) {
        out = static_cast<double>(FloatValue::Get(cast_v));
        return true;
    }
    if (col_type.InternalType() == PhysicalType::DOUBLE) {
        out = DoubleValue::Get(cast_v);
        return true;
    }
    return false;
}

template <typename T>
bool EvalOrderedBoundKeep(ExpressionType op, T cval, T mn, T mx) {
    switch (op) {
    case ExpressionType::COMPARE_EQUAL:                return cval >= mn && cval <= mx;
    case ExpressionType::COMPARE_NOTEQUAL:             return !(mn == cval && mx == cval);
    case ExpressionType::COMPARE_LESSTHAN:             return mn < cval;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:    return mn <= cval;
    case ExpressionType::COMPARE_GREATERTHAN:          return mx > cval;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return mx >= cval;
    default:                                           return true;
    }
}

int CompareUnsignedBytes(const std::string &a, const std::string &b) {
    const size_t n = std::min(a.size(), b.size());
    if (n > 0u) {
        const int c = std::memcmp(a.data(), b.data(), n);
        if (c != 0) {
            return c;
        }
    }
    if (a.size() < b.size()) {
        return -1;
    }
    if (a.size() > b.size()) {
        return 1;
    }
    return 0;
}

struct PageFilterStatsView {
    StorageBlockStats num_stats;
    bool has_str_bounds;
    std::string min_str;
    std::string max_str;

    PageFilterStatsView() : has_str_bounds(false) {}
};

bool EvalStrBoundKeep(ExpressionType op, const std::string &cval,
                      const std::string &mn, const std::string &mx) {
    // Note: Parquet ColumnIndex string bounds may be truncated (min <= real_min, max >= real_max),
    // so never prune COMPARE_NOTEQUAL on string bounds.
    switch (op) {
    case ExpressionType::COMPARE_EQUAL:
        return CompareUnsignedBytes(cval, mn) >= 0 && CompareUnsignedBytes(cval, mx) <= 0;
    case ExpressionType::COMPARE_LESSTHAN:
        return CompareUnsignedBytes(mn, cval) < 0;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        return CompareUnsignedBytes(mn, cval) <= 0;
    case ExpressionType::COMPARE_GREATERTHAN:
        return CompareUnsignedBytes(mx, cval) > 0;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return CompareUnsignedBytes(mx, cval) >= 0;
    default:
        return true;
    }
}

bool EvalTableFilterOnPage(const TableFilter &tf, const PageFilterStatsView &pv,
                           const LogicalType &col_type) {
    const StorageBlockStats &st = pv.num_stats;
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const OptionalFilter &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter || EvalTableFilterOnPage(*opt.child_filter, pv, col_type);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &conj = tf.Cast<ConjunctionAndFilter>();
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] && !EvalTableFilterOnPage(*conj.child_filters[i], pv, col_type)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) {
            return true;
        }
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] || EvalTableFilterOnPage(*conj.child_filters[i], pv, col_type)) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::IS_NULL:
        return st.has_null;
    case TableFilterType::IS_NOT_NULL:
        return !st.all_null;
    case TableFilterType::CONSTANT_COMPARISON: {
        const ConstantFilter &cmp = tf.Cast<ConstantFilter>();
        const ExpressionType op = cmp.comparison_type;
        if (op != ExpressionType::COMPARE_EQUAL && op != ExpressionType::COMPARE_NOTEQUAL &&
            op != ExpressionType::COMPARE_LESSTHAN && op != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            op != ExpressionType::COMPARE_GREATERTHAN &&
            op != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return true;
        }
        if (cmp.constant.IsNull() || st.all_null) {
            return false;
        }
        if (pv.has_str_bounds && col_type.InternalType() == PhysicalType::VARCHAR) {
            Value cast_v;
            try {
                cast_v = (cmp.constant.type() == col_type) ? cmp.constant
                                                           : cmp.constant.DefaultCastAs(col_type);
            } catch (...) {
                return true;
            }
            if (cast_v.IsNull()) {
                return false;
            }
            return EvalStrBoundKeep(op, StringValue::Get(cast_v), pv.min_str, pv.max_str);
        }
        if (!st.has_min_max) {
            return true;
        }
        if (st.is_floating) {
            // Parquet float min/max omit NaN; under DuckDB total-order float semantics,
            // NaN > finite, NaN >= finite, and NaN != finite are TRUE, so fail open.
            if (op == ExpressionType::COMPARE_GREATERTHAN ||
                op == ExpressionType::COMPARE_GREATERTHANOREQUALTO ||
                op == ExpressionType::COMPARE_NOTEQUAL) {
                return true;
            }
            double cval = 0.0;
            if (!ExtractDoubleFromDuckValue(cmp.constant, col_type, cval) || std::isnan(cval) ||
                std::isnan(st.min_f64) || std::isnan(st.max_f64)) {
                return true;
            }
            return EvalOrderedBoundKeep(op, cval, st.min_f64, st.max_f64);
        }
        int64_t cval = 0;
        if (st.min_i64 > st.max_i64 || !ExtractInt64FromDuckValue(cmp.constant, col_type, cval)) {
            return true;
        }
        return EvalOrderedBoundKeep(op, cval, st.min_i64, st.max_i64);
    }
    case TableFilterType::IN_FILTER: {
        const InFilter &inf = tf.Cast<InFilter>();
        if (st.all_null || inf.values.empty()) {
            return false;
        }
        if (!st.has_min_max && !pv.has_str_bounds) {
            return true;
        }
        for (idx_t i = 0; i < inf.values.size(); ++i) {
            if (inf.values[i].IsNull()) {
                continue;
            }
            if (pv.has_str_bounds && col_type.InternalType() == PhysicalType::VARCHAR) {
                Value cast_v;
                try {
                    cast_v = (inf.values[i].type() == col_type)
                                 ? inf.values[i]
                                 : inf.values[i].DefaultCastAs(col_type);
                } catch (...) {
                    return true;
                }
                if (!cast_v.IsNull() &&
                    EvalStrBoundKeep(ExpressionType::COMPARE_EQUAL, StringValue::Get(cast_v),
                                     pv.min_str, pv.max_str)) {
                    return true;
                }
            } else if (st.has_min_max) {
                if (st.is_floating) {
                    double v = 0.0;
                    if (std::isnan(st.min_f64) || std::isnan(st.max_f64) ||
                        !ExtractDoubleFromDuckValue(inf.values[i], col_type, v) || std::isnan(v)) {
                        return true;
                    }
                    if (v >= st.min_f64 && v <= st.max_f64) {
                        return true;
                    }
                } else {
                    int64_t v = 0;
                    if (st.min_i64 > st.max_i64 ||
                        !ExtractInt64FromDuckValue(inf.values[i], col_type, v)) {
                        return true;
                    }
                    if (v >= st.min_i64 && v <= st.max_i64) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
    default:
        return true;
    }
}

bool RangesOverlap(uint64_t a_start, uint64_t a_end,
                   const std::vector<ParquetRowRange> &ranges) {
    for (size_t i = 0u; i < ranges.size(); ++i) {
        if (ranges[i].row_start < a_end && a_start < ranges[i].row_end) {
            return true;
        }
    }
    return false;
}

} // namespace

// ============================================================================
// Split-Block Bloom Filter Lazy Loader & Probe
// ============================================================================

std::shared_ptr<const ParquetCachedBloomFilter> LoadParquetBloomFilter(
    const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx) {
    std::shared_ptr<const ParquetCachedMetadata> meta = adapter.GetCachedMetadata();
    if (!meta || rg_idx >= meta->file_meta.row_groups.size() ||
        col_idx >= meta->columns.size() ||
        col_idx >= meta->file_meta.row_groups[rg_idx].columns.size()) {
        return std::shared_ptr<const ParquetCachedBloomFilter>();
    }
    std::shared_ptr<const ParquetCachedBloomFilter> cached = meta->FindBloomFilter(rg_idx, col_idx);
    if (cached) {
        return cached;
    }

    std::shared_ptr<ParquetCachedBloomFilter> result(new ParquetCachedBloomFilter());
    const duckdb_parquet::ColumnChunk &cc = meta->file_meta.row_groups[rg_idx].columns[col_idx];
    if (!cc.__isset.meta_data || !cc.meta_data.__isset.bloom_filter_offset ||
        cc.meta_data.bloom_filter_offset < 4) {
        meta->StoreBloomFilter(rg_idx, col_idx, result);
        return result;
    }

    const uint64_t file_size = adapter.FileSizeBytes();
    const uint64_t bf_off = static_cast<uint64_t>(cc.meta_data.bloom_filter_offset);
    if (bf_off >= file_size) {
        meta->StoreBloomFilter(rg_idx, col_idx, result);
        return result;
    }

    uint64_t read_len = 0ULL;
    const bool has_exact_len =
        cc.meta_data.__isset.bloom_filter_length && cc.meta_data.bloom_filter_length > 0;
    if (has_exact_len) {
        read_len = static_cast<uint64_t>(cc.meta_data.bloom_filter_length);
        if (read_len > kMaxBloomBitsetBytes + 1024ULL || read_len > file_size - bf_off) {
            meta->StoreBloomFilter(rg_idx, col_idx, result);
            return result;
        }
    } else {
        read_len = std::min<uint64_t>(kBloomHeaderProbeBytes, file_size - bf_off);
    }

    std::vector<std::pair<uint64_t, uint64_t> > spans;
    spans.push_back(std::make_pair(bf_off, read_len));
    std::vector<std::vector<uint8_t> > bufs;
    if (!adapter.ReadFileSpansCoalesced(spans, bufs, nullptr) || bufs.empty()) {
        meta->StoreBloomFilter(rg_idx, col_idx, result);
        return result;
    }

    if (has_exact_len) {
        (void)ParseBloomFromBuffer(bufs[0].data(), bufs[0].size(), *result);
    } else {
        // Parse header first to find bitset size, then fetch full header + bitset.
        duckdb_parquet::BloomFilterHeader hdr;
        uint32_t hdr_len = 0u;
        bool parsed_hdr = false;
        try {
            std::shared_ptr<SkipReadSliceTransport> slice(new SkipReadSliceTransport(
                bufs[0].data(), static_cast<uint32_t>(bufs[0].size())));
            apache::thrift::protocol::TCompactProtocolT<SkipReadSliceTransport> proto(slice);
            hdr.read(&proto);
            hdr_len = slice->Position();
            parsed_hdr = true;
        } catch (...) {
            parsed_hdr = false;
        }
        if (parsed_hdr && hdr.algorithm.__isset.BLOCK && hdr.hash.__isset.XXHASH &&
            hdr.compression.__isset.UNCOMPRESSED && hdr.numBytes > 0 && (hdr.numBytes % 32) == 0 &&
            static_cast<uint64_t>(hdr.numBytes) <= kMaxBloomBitsetBytes) {
            const uint64_t need_total =
                static_cast<uint64_t>(hdr_len) + static_cast<uint64_t>(hdr.numBytes);
            if (need_total <= bufs[0].size()) {
                (void)ParseBloomFromBuffer(bufs[0].data(), bufs[0].size(), *result);
            } else if (need_total <= file_size - bf_off) {
                std::vector<std::pair<uint64_t, uint64_t> > full_spans;
                full_spans.push_back(std::make_pair(bf_off, need_total));
                std::vector<std::vector<uint8_t> > full_bufs;
                if (adapter.ReadFileSpansCoalesced(full_spans, full_bufs, nullptr) &&
                    !full_bufs.empty()) {
                    (void)ParseBloomFromBuffer(full_bufs[0].data(), full_bufs[0].size(), *result);
                }
            }
        }
    }

    meta->StoreBloomFilter(rg_idx, col_idx, result);
    return result;
}

void PrefetchParquetBloomFilters(
    const ParquetDirectAdapter &adapter,
    const std::vector<std::pair<uint32_t, uint32_t> > &rg_col_pairs) {
    std::shared_ptr<const ParquetCachedMetadata> meta = adapter.GetCachedMetadata();
    if (!meta || rg_col_pairs.empty()) {
        return;
    }
    const uint64_t file_size = adapter.FileSizeBytes();
    std::vector<std::pair<uint32_t, uint32_t> > to_fetch;
    std::vector<std::pair<uint64_t, uint64_t> > spans;
    for (size_t i = 0u; i < rg_col_pairs.size(); ++i) {
        const uint32_t rg = rg_col_pairs[i].first;
        const uint32_t col = rg_col_pairs[i].second;
        if (rg >= meta->file_meta.row_groups.size() || col >= meta->columns.size() ||
            col >= meta->file_meta.row_groups[rg].columns.size()) {
            continue;
        }
        if (meta->FindBloomFilter(rg, col)) {
            continue;
        }
        const duckdb_parquet::ColumnChunk &cc = meta->file_meta.row_groups[rg].columns[col];
        if (!cc.__isset.meta_data || !cc.meta_data.__isset.bloom_filter_offset ||
            cc.meta_data.bloom_filter_offset < 4 || !cc.meta_data.__isset.bloom_filter_length ||
            cc.meta_data.bloom_filter_length <= 0) {
            continue;
        }
        const uint64_t off = static_cast<uint64_t>(cc.meta_data.bloom_filter_offset);
        const uint64_t len = static_cast<uint64_t>(cc.meta_data.bloom_filter_length);
        if (off >= file_size || len > file_size - off || len > kMaxBloomBitsetBytes + 1024ULL) {
            continue;
        }
        to_fetch.push_back(std::make_pair(rg, col));
        spans.push_back(std::make_pair(off, len));
    }
    if (spans.empty()) {
        return;
    }
    std::vector<std::vector<uint8_t> > bufs;
    if (!adapter.ReadFileSpansCoalesced(spans, bufs, nullptr) || bufs.size() != to_fetch.size()) {
        return;
    }
    for (size_t i = 0u; i < to_fetch.size(); ++i) {
        std::shared_ptr<ParquetCachedBloomFilter> entry(new ParquetCachedBloomFilter());
        (void)ParseBloomFromBuffer(bufs[i].data(), bufs[i].size(), *entry);
        meta->StoreBloomFilter(to_fetch[i].first, to_fetch[i].second, entry);
    }
}

bool ParquetBloomMayContainValue(const ParquetDirectAdapter &adapter, uint32_t rg_idx,
                                 uint32_t col_idx, const Value &val,
                                 const LogicalType &col_type) {
    const ParquetColumnInfo *col_info = adapter.GetColumnInfo(col_idx);
    if (!col_info) {
        return true;
    }
    std::shared_ptr<const ParquetCachedBloomFilter> bf =
        LoadParquetBloomFilter(adapter, rg_idx, col_idx);
    if (!bf || !bf->present || bf->num_blocks == 0u || bf->bitset_u32.empty()) {
        return true;
    }
    uint64_t h = 0ULL;
    if (!HashValueForParquetBloom(val, col_type, *col_info, h)) {
        return true;
    }
    return SplitBlockBloomCheckHash(bf->bitset_u32.data(), bf->num_blocks, h);
}

// ============================================================================
// Page Index (ColumnIndex + OffsetIndex) Lazy Loader, Pruning & Selective Pin
// ============================================================================

static void ParsePageIndexBuffers(const std::vector<uint8_t> *ci_buf,
                                  const std::vector<uint8_t> *oi_buf,
                                  ParquetCachedPageIndex &out) {
    out = ParquetCachedPageIndex();
    if (oi_buf && !oi_buf->empty() &&
        oi_buf->size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        try {
            std::shared_ptr<SkipReadSliceTransport> slice(new SkipReadSliceTransport(
                oi_buf->data(), static_cast<uint32_t>(oi_buf->size())));
            apache::thrift::protocol::TCompactProtocolT<SkipReadSliceTransport> proto(slice);
            out.offset_index.read(&proto);
            out.has_offset_index = !out.offset_index.page_locations.empty();
        } catch (...) {
            out.has_offset_index = false;
        }
    }
    if (out.has_offset_index && ci_buf && !ci_buf->empty() &&
        ci_buf->size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        try {
            std::shared_ptr<SkipReadSliceTransport> slice(new SkipReadSliceTransport(
                ci_buf->data(), static_cast<uint32_t>(ci_buf->size())));
            apache::thrift::protocol::TCompactProtocolT<SkipReadSliceTransport> proto(slice);
            out.column_index.read(&proto);
            const size_t np = out.offset_index.page_locations.size();
            out.has_column_index =
                (out.column_index.null_pages.size() == np &&
                 out.column_index.min_values.size() == np &&
                 out.column_index.max_values.size() == np);
        } catch (...) {
            out.has_column_index = false;
        }
    }
}

void PrefetchParquetPageIndices(
    const ParquetDirectAdapter &adapter,
    const std::vector<std::pair<uint32_t, uint32_t> > &rg_col_pairs) {
    std::shared_ptr<const ParquetCachedMetadata> meta = adapter.GetCachedMetadata();
    if (!meta || rg_col_pairs.empty()) {
        return;
    }
    const uint64_t file_size = adapter.FileSizeBytes();

    struct PendingIdx {
        uint32_t rg_idx;
        uint32_t col_idx;
        int64_t ci_span;
        int64_t oi_span;
        PendingIdx() : rg_idx(0u), col_idx(0u), ci_span(-1), oi_span(-1) {}
    };

    std::vector<PendingIdx> pending;
    std::vector<std::pair<uint64_t, uint64_t> > spans;
    for (size_t i = 0u; i < rg_col_pairs.size(); ++i) {
        const uint32_t rg = rg_col_pairs[i].first;
        const uint32_t col = rg_col_pairs[i].second;
        if (rg >= meta->file_meta.row_groups.size() || col >= meta->columns.size() ||
            col >= meta->file_meta.row_groups[rg].columns.size()) {
            continue;
        }
        if (meta->FindPageIndex(rg, col)) {
            continue;
        }
        const duckdb_parquet::ColumnChunk &cc = meta->file_meta.row_groups[rg].columns[col];
        PendingIdx pi;
        pi.rg_idx = rg;
        pi.col_idx = col;
        if (cc.__isset.offset_index_offset && cc.__isset.offset_index_length &&
            cc.offset_index_offset >= 4 && cc.offset_index_length > 0) {
            const uint64_t off = static_cast<uint64_t>(cc.offset_index_offset);
            const uint64_t len = static_cast<uint64_t>(cc.offset_index_length);
            if (off < file_size && len <= file_size - off && len <= kMaxPageIndexBytes) {
                pi.oi_span = static_cast<int64_t>(spans.size());
                spans.push_back(std::make_pair(off, len));
            }
        }
        if (pi.oi_span >= 0 && cc.__isset.column_index_offset && cc.__isset.column_index_length &&
            cc.column_index_offset >= 4 && cc.column_index_length > 0) {
            const uint64_t off = static_cast<uint64_t>(cc.column_index_offset);
            const uint64_t len = static_cast<uint64_t>(cc.column_index_length);
            if (off < file_size && len <= file_size - off && len <= kMaxPageIndexBytes) {
                pi.ci_span = static_cast<int64_t>(spans.size());
                spans.push_back(std::make_pair(off, len));
            }
        }
        if (pi.oi_span < 0) {
            std::shared_ptr<ParquetCachedPageIndex> empty_entry(new ParquetCachedPageIndex());
            meta->StorePageIndex(rg, col, empty_entry);
            continue;
        }
        pending.push_back(pi);
    }
    if (pending.empty()) {
        return;
    }

    std::vector<std::vector<uint8_t> > bufs;
    if (!adapter.ReadFileSpansCoalesced(spans, bufs, nullptr) || bufs.size() != spans.size()) {
        return;
    }
    for (size_t i = 0u; i < pending.size(); ++i) {
        std::shared_ptr<ParquetCachedPageIndex> entry(new ParquetCachedPageIndex());
        const std::vector<uint8_t> *ci_buf =
            (pending[i].ci_span >= 0) ? &bufs[static_cast<size_t>(pending[i].ci_span)] : nullptr;
        const std::vector<uint8_t> *oi_buf =
            (pending[i].oi_span >= 0) ? &bufs[static_cast<size_t>(pending[i].oi_span)] : nullptr;
        ParsePageIndexBuffers(ci_buf, oi_buf, *entry);
        meta->StorePageIndex(pending[i].rg_idx, pending[i].col_idx, entry);
    }
}

std::shared_ptr<const ParquetCachedPageIndex> LoadParquetPageIndex(
    const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx) {
    std::shared_ptr<const ParquetCachedMetadata> meta = adapter.GetCachedMetadata();
    if (!meta || rg_idx >= meta->file_meta.row_groups.size() ||
        col_idx >= meta->columns.size() ||
        col_idx >= meta->file_meta.row_groups[rg_idx].columns.size()) {
        return std::shared_ptr<const ParquetCachedPageIndex>();
    }
    std::shared_ptr<const ParquetCachedPageIndex> cached = meta->FindPageIndex(rg_idx, col_idx);
    if (cached) {
        return cached;
    }
    std::vector<std::pair<uint32_t, uint32_t> > single;
    single.push_back(std::make_pair(rg_idx, col_idx));
    PrefetchParquetPageIndices(adapter, single);
    return meta->FindPageIndex(rg_idx, col_idx);
}

bool PrunePagesForRowGroup(const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx,
                           const TableFilter &filter, const LogicalType &col_type,
                           ParquetPagePruneResult &out, std::string *fail_reason) {
    out = ParquetPagePruneResult();
    std::shared_ptr<const ParquetCachedMetadata> meta = adapter.GetCachedMetadata();
    if (!meta || rg_idx >= meta->file_meta.row_groups.size() ||
        col_idx >= meta->columns.size()) {
        if (fail_reason) {
            *fail_reason = "parquet RowGroup or column index out of range in PrunePagesForRowGroup";
        }
        return false;
    }

    const duckdb_parquet::RowGroup &rg = meta->file_meta.row_groups[rg_idx];
    const uint64_t rg_rows = static_cast<uint64_t>(rg.num_rows);
    const ParquetColumnInfo &col = meta->columns[col_idx];
    if (rg_rows == 0ULL) {
        out.used_page_index = true;
        return true;
    }

    std::shared_ptr<const ParquetCachedPageIndex> pidx =
        LoadParquetPageIndex(adapter, rg_idx, col_idx);
    if (!pidx || !pidx->has_offset_index || !pidx->has_column_index ||
        col.is_nested || col.physical_type == ParquetPhysicalType::INT96) {
        out.used_page_index = false;
        out.surviving_row_ranges.push_back(ParquetRowRange(0ULL, rg_rows));
        return true;
    }

    const duckdb_parquet::OffsetIndex &oi = pidx->offset_index;
    const duckdb_parquet::ColumnIndex &ci = pidx->column_index;
    const size_t num_pages = oi.page_locations.size();
    out.used_page_index = true;
    out.total_pages = static_cast<uint32_t>(num_pages);

    const bool has_null_counts =
        ci.__isset.null_counts && ci.null_counts.size() == num_pages;
    const bool is_str_col =
        (col.physical_type == ParquetPhysicalType::BYTE_ARRAY && !col.is_decimal);

    for (size_t p = 0u; p < num_pages; ++p) {
        const int64_t p_start_i = oi.page_locations[p].first_row_index;
        if (p_start_i < 0 || static_cast<uint64_t>(p_start_i) >= rg_rows) {
            // Corrupt OffsetIndex: fail-open to full RowGroup.
            out.used_page_index = false;
            out.surviving_page_indices.clear();
            out.surviving_row_ranges.clear();
            out.surviving_row_ranges.push_back(ParquetRowRange(0ULL, rg_rows));
            return true;
        }
        const uint64_t p_start = static_cast<uint64_t>(p_start_i);
        uint64_t p_end = rg_rows;
        if (p + 1u < num_pages) {
            const int64_t next_i = oi.page_locations[p + 1u].first_row_index;
            if (next_i < p_start_i || static_cast<uint64_t>(next_i) > rg_rows) {
                out.used_page_index = false;
                out.surviving_page_indices.clear();
                out.surviving_row_ranges.clear();
                out.surviving_row_ranges.push_back(ParquetRowRange(0ULL, rg_rows));
                return true;
            }
            p_end = static_cast<uint64_t>(next_i);
        }

        PageFilterStatsView pv;
        pv.num_stats.row_start = meta->row_group_row_starts[rg_idx] + p_start;
        pv.num_stats.row_count = static_cast<uint32_t>(p_end - p_start);
        pv.num_stats.is_floating = col.is_floating;
        pv.num_stats.committed_exact = true;
        pv.num_stats.all_null = ci.null_pages[p];
        if (ci.null_pages[p]) {
            pv.num_stats.has_null = true;
        } else if (has_null_counts) {
            pv.num_stats.has_null = (ci.null_counts[p] > 0);
            if (p_end > p_start &&
                static_cast<uint64_t>(ci.null_counts[p]) >= (p_end - p_start)) {
                pv.num_stats.all_null = true;
            }
        } else {
            pv.num_stats.has_null = (col.max_def_level > 0u);
        }

        if (!pv.num_stats.all_null) {
            if (is_str_col) {
                pv.has_str_bounds = true;
                pv.min_str = ci.min_values[p];
                pv.max_str = ci.max_values[p];
            } else {
                (void)ExtractPageMinMaxNumeric(col, ci.min_values[p], ci.max_values[p],
                                               pv.num_stats);
            }
        }

        if (EvalTableFilterOnPage(filter, pv, col_type)) {
            out.surviving_page_indices.push_back(static_cast<uint32_t>(p));
            if (!out.surviving_row_ranges.empty() &&
                out.surviving_row_ranges.back().row_end >= p_start) {
                if (p_end > out.surviving_row_ranges.back().row_end) {
                    out.surviving_row_ranges.back().row_end = p_end;
                }
            } else {
                out.surviving_row_ranges.push_back(ParquetRowRange(p_start, p_end));
            }
        }
    }

    out.surviving_pages = static_cast<uint32_t>(out.surviving_page_indices.size());
    return true;
}

std::vector<ParquetRowRange> IntersectParquetRowRanges(
    const std::vector<ParquetRowRange> &lhs, const std::vector<ParquetRowRange> &rhs) {
    std::vector<ParquetRowRange> out;
    size_t i = 0u;
    size_t j = 0u;
    while (i < lhs.size() && j < rhs.size()) {
        const uint64_t s = std::max(lhs[i].row_start, rhs[j].row_start);
        const uint64_t e = std::min(lhs[i].row_end, rhs[j].row_end);
        if (s < e) {
            if (!out.empty() && out.back().row_end >= s) {
                if (e > out.back().row_end) {
                    out.back().row_end = e;
                }
            } else {
                out.push_back(ParquetRowRange(s, e));
            }
        }
        if (lhs[i].row_end < rhs[j].row_end) {
            ++i;
        } else {
            ++j;
        }
    }
    return out;
}

bool PinParquetSelectedPages(const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx,
                             const std::vector<ParquetRowRange> &required_row_ranges,
                             std::vector<StorageChunkView> &out_chunks,
                             bool *used_selective_io_out, std::string *fail_reason) {
    out_chunks.clear();
    if (used_selective_io_out) {
        *used_selective_io_out = false;
    }
    if (required_row_ranges.empty()) {
        if (used_selective_io_out) {
            *used_selective_io_out = true;
        }
        return true;
    }

    std::shared_ptr<const ParquetCachedMetadata> meta = adapter.GetCachedMetadata();
    if (!meta || rg_idx >= meta->file_meta.row_groups.size() ||
        col_idx >= meta->columns.size() ||
        col_idx >= meta->file_meta.row_groups[rg_idx].columns.size()) {
        if (fail_reason) {
            *fail_reason = "parquet RowGroup or column index out of range";
        }
        return false;
    }

    std::shared_ptr<const ParquetCachedPageIndex> pidx =
        LoadParquetPageIndex(adapter, rg_idx, col_idx);
    if (!pidx || !pidx->has_offset_index) {
        return adapter.PinCompressedSegment(rg_idx, col_idx, out_chunks, fail_reason);
    }

    const duckdb_parquet::RowGroup &rg = meta->file_meta.row_groups[rg_idx];
    const duckdb_parquet::ColumnChunk &cc = rg.columns[col_idx];
    if (!cc.__isset.meta_data) {
        if (fail_reason) {
            *fail_reason = "missing ColumnMetaData";
        }
        return false;
    }
    const duckdb_parquet::ColumnMetaData &cmd = cc.meta_data;
    const duckdb_parquet::OffsetIndex &oi = pidx->offset_index;
    const size_t total_pages = oi.page_locations.size();
    const uint64_t rg_rows = static_cast<uint64_t>(rg.num_rows);
    const uint64_t file_size = adapter.FileSizeBytes();

    std::vector<size_t> selected;
    for (size_t p = 0u; p < total_pages; ++p) {
        const int64_t p_start_i = oi.page_locations[p].first_row_index;
        if (p_start_i < 0 || static_cast<uint64_t>(p_start_i) >= rg_rows) {
            return adapter.PinCompressedSegment(rg_idx, col_idx, out_chunks, fail_reason);
        }
        const uint64_t p_start = static_cast<uint64_t>(p_start_i);
        const uint64_t p_end =
            (p + 1u < total_pages) ? static_cast<uint64_t>(oi.page_locations[p + 1u].first_row_index)
                                   : rg_rows;
        if (p_end < p_start || p_end > rg_rows) {
            return adapter.PinCompressedSegment(rg_idx, col_idx, out_chunks, fail_reason);
        }
        if (RangesOverlap(p_start, p_end, required_row_ranges)) {
            selected.push_back(p);
        }
    }

    if (selected.empty()) {
        if (used_selective_io_out) {
            *used_selective_io_out = true;
        }
        return true;
    }

    // Fall back to full sequential ColumnChunk pin if > 60% of pages survive.
    if (selected.size() * 10u > total_pages * 6u) {
        return adapter.PinCompressedSegment(rg_idx, col_idx, out_chunks, fail_reason);
    }

    std::vector<std::pair<uint64_t, uint64_t> > spans;
    bool has_dict_span = false;
    uint64_t dict_off = 0ULL;
    if (cmd.__isset.dictionary_page_offset && cmd.dictionary_page_offset >= 4 &&
        cmd.dictionary_page_offset < cmd.data_page_offset) {
        const uint64_t d_off = static_cast<uint64_t>(cmd.dictionary_page_offset);
        const uint64_t d_len = static_cast<uint64_t>(cmd.data_page_offset - cmd.dictionary_page_offset);
        if (d_off >= file_size || d_len > file_size - d_off) {
            return adapter.PinCompressedSegment(rg_idx, col_idx, out_chunks, fail_reason);
        }
        has_dict_span = true;
        dict_off = d_off;
        spans.push_back(std::make_pair(d_off, d_len));
    }

    std::vector<uint64_t> page_file_offs;
    std::vector<uint64_t> page_first_rows;
    page_file_offs.reserve(selected.size());
    page_first_rows.reserve(selected.size());
    for (size_t i = 0u; i < selected.size(); ++i) {
        const duckdb_parquet::PageLocation &loc = oi.page_locations[selected[i]];
        if (loc.offset < 4 || loc.compressed_page_size <= 0) {
            return adapter.PinCompressedSegment(rg_idx, col_idx, out_chunks, fail_reason);
        }
        const uint64_t off = static_cast<uint64_t>(loc.offset);
        const uint64_t len = static_cast<uint64_t>(loc.compressed_page_size);
        if (off >= file_size || len > file_size - off) {
            return adapter.PinCompressedSegment(rg_idx, col_idx, out_chunks, fail_reason);
        }
        spans.push_back(std::make_pair(off, len));
        page_file_offs.push_back(off);
        page_first_rows.push_back(static_cast<uint64_t>(loc.first_row_index));
    }

    std::vector<std::vector<uint8_t> > bufs;
    if (!adapter.ReadFileSpansCoalesced(spans, bufs, fail_reason)) {
        return false;
    }

    const std::vector<uint8_t> *dict_buf = has_dict_span ? &bufs[0] : nullptr;
    const size_t page_start_idx = has_dict_span ? 1u : 0u;
    std::vector<std::vector<uint8_t> > page_bufs;
    page_bufs.reserve(selected.size());
    for (size_t i = 0u; i < selected.size(); ++i) {
        page_bufs.push_back(std::move(bufs[page_start_idx + i]));
    }

    if (!adapter.ParseSelectedPageBuffers(rg_idx, col_idx, dict_buf, dict_off, page_bufs,
                                          page_file_offs, page_first_rows, out_chunks,
                                          fail_reason)) {
        return false;
    }
    if (used_selective_io_out) {
        *used_selective_io_out = true;
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
