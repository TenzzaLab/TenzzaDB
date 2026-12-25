// SPDX-License-Identifier: Apache-2.0
// Physical representation shared by planning, expression lowering, scans and the
// DuckDB vector bridge. The original LogicalType always travels with the column.
#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "tenzza_primitives_api.h"

namespace duckdb {
namespace tenzza {

enum class ColumnValueEncoding : uint8_t {
    UNSUPPORTED, NATIVE, DECIMAL, NULL_VALUE, TEXT, BINARY, NESTED,
    UUID, BIASED_U128, INTERVAL_FIELDS, TIME_TZ_BITS, NESTED_NATIVE
};

enum class ResidentLayout : uint8_t {
    NONE, TEXT, INTEGER, RAW_BITS, WIDE_BITS
};

struct ColumnTypeInfo {
    TenzzaDType dtype;
    ColumnValueEncoding encoding;
    uint8_t precision, scale;

    ColumnTypeInfo(TenzzaDType dt = TENZZA_DTYPE_I64, ColumnValueEncoding enc = ColumnValueEncoding::UNSUPPORTED,
                uint8_t w = 0u, uint8_t s = 0u)
        : dtype(dt), encoding(enc), precision(w), scale(s) {}

    bool Supported() const { return encoding != ColumnValueEncoding::UNSUPPORTED; }
    bool UsesKeyEncoding() const {
        switch (encoding) {
        case ColumnValueEncoding::UUID:
        case ColumnValueEncoding::BIASED_U128:
        case ColumnValueEncoding::TIME_TZ_BITS:
        case ColumnValueEncoding::INTERVAL_FIELDS:
        case ColumnValueEncoding::BINARY:
        case ColumnValueEncoding::NESTED:
        case ColumnValueEncoding::NESTED_NATIVE:
            return true;
        default:
            return false;
        }
    }
    bool IsNativeNested() const {
        return encoding == ColumnValueEncoding::NESTED_NATIVE;
    }
    bool InlineFixed64() const {
        return Supported() && !UsesKeyEncoding() && encoding != ColumnValueEncoding::NULL_VALUE &&
               dtype != TENZZA_DTYPE_VARCHAR && dtype != TENZZA_DTYPE_I128;
    }

    // A packed column is a separate capability. In particular, a supported
    // flat type need not have a lossless resident-column representation.
    tenzza::ResidentLayout ResidentLayout() const {
        if (encoding == ColumnValueEncoding::TEXT) return tenzza::ResidentLayout::TEXT;
        if (Supported() && dtype == TENZZA_DTYPE_I128) return tenzza::ResidentLayout::WIDE_BITS;
        if (!InlineFixed64()) return tenzza::ResidentLayout::NONE;
        switch (dtype) {
        case TENZZA_DTYPE_F32:
        case TENZZA_DTYPE_F64:
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_U16:
        case TENZZA_DTYPE_U32:
        case TENZZA_DTYPE_U64:
            return tenzza::ResidentLayout::RAW_BITS;
        default:
            return tenzza::ResidentLayout::INTEGER;
        }
    }
};

inline bool IsNativeNestedDType(TenzzaDType dtype) {
    return dtype == TENZZA_DTYPE_LIST || dtype == TENZZA_DTYPE_STRUCT ||
           dtype == TENZZA_DTYPE_MAP || dtype == TENZZA_DTYPE_FIXED_VECTOR;
}

// Native Arrow-style nested columns preserve raw IEEE-754 float/double bit patterns
// directly in GPU VRAM while keeping non-binary nested VARCHAR collations fail-closed.
inline bool HasReversibleNestedKey(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return HasReversibleNestedKey(ListType::GetChildType(type));
    case LogicalTypeId::ARRAY:
        return !ArrayType::IsAnySize(type) && ArrayType::GetSize(type) > 0u &&
               HasReversibleNestedKey(ArrayType::GetChildType(type));
    case LogicalTypeId::STRUCT:
        for (const auto &field : StructType::GetChildTypes(type)) {
            if (!HasReversibleNestedKey(field.second)) return false;
        }
        return true;
    case LogicalTypeId::VARCHAR:
        return StringType::GetCollation(type).empty();
    case LogicalTypeId::SQLNULL:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::BLOB:
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::UUID:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIME_TZ:
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::DECIMAL:
        return true;
    default:
        return false;
    }
}

inline ColumnTypeInfo ResolveColumnType(const LogicalType &type) {
    using E = ColumnValueEncoding;
    switch (type.id()) {
    case LogicalTypeId::SQLNULL: return {TENZZA_DTYPE_I64, E::NULL_VALUE};
    case LogicalTypeId::BOOLEAN: return {TENZZA_DTYPE_BOOL, E::NATIVE};
    case LogicalTypeId::TINYINT: return {TENZZA_DTYPE_I8, E::NATIVE};
    case LogicalTypeId::SMALLINT: return {TENZZA_DTYPE_I16, E::NATIVE};
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return {TENZZA_DTYPE_I32, E::NATIVE};
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ: return {TENZZA_DTYPE_I64, E::NATIVE};
    case LogicalTypeId::HUGEINT: return {TENZZA_DTYPE_I128, E::NATIVE};
    case LogicalTypeId::UTINYINT: return {TENZZA_DTYPE_U8, E::NATIVE};
    case LogicalTypeId::USMALLINT: return {TENZZA_DTYPE_U16, E::NATIVE};
    case LogicalTypeId::UINTEGER: return {TENZZA_DTYPE_U32, E::NATIVE};
    case LogicalTypeId::UBIGINT: return {TENZZA_DTYPE_U64, E::NATIVE};
    case LogicalTypeId::FLOAT: return {TENZZA_DTYPE_F32, E::NATIVE};
    case LogicalTypeId::DOUBLE: return {TENZZA_DTYPE_F64, E::NATIVE};
    case LogicalTypeId::VARCHAR: return {TENZZA_DTYPE_VARCHAR, E::TEXT};
    case LogicalTypeId::DECIMAL: {
        const uint8_t w = DecimalType::GetWidth(type);
        return {w <= 18u ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128, E::DECIMAL, w, DecimalType::GetScale(type)};
    }
    case LogicalTypeId::BLOB: return {TENZZA_DTYPE_VARCHAR, E::BINARY};
    case LogicalTypeId::UUID: return {TENZZA_DTYPE_I128, E::UUID};
    case LogicalTypeId::UHUGEINT: return {TENZZA_DTYPE_I128, E::BIASED_U128};
    case LogicalTypeId::TIME_TZ: return {TENZZA_DTYPE_I64, E::TIME_TZ_BITS};
    case LogicalTypeId::INTERVAL: return {TENZZA_DTYPE_I128, E::INTERVAL_FIELDS};
    case LogicalTypeId::LIST:
        if (HasReversibleNestedKey(type)) return {TENZZA_DTYPE_LIST, E::NESTED_NATIVE};
        break;
    case LogicalTypeId::STRUCT:
        if (HasReversibleNestedKey(type)) return {TENZZA_DTYPE_STRUCT, E::NESTED_NATIVE};
        break;
    case LogicalTypeId::MAP:
        if (HasReversibleNestedKey(type)) return {TENZZA_DTYPE_MAP, E::NESTED_NATIVE};
        break;
    case LogicalTypeId::ARRAY:
        if (HasReversibleNestedKey(type)) {
            const LogicalType &child = ArrayType::GetChildType(type);
            const ColumnTypeInfo cinfo = ResolveColumnType(child);
            const bool fixed_scalar = cinfo.Supported() && !child.IsNested() &&
                                      cinfo.dtype != TENZZA_DTYPE_VARCHAR &&
                                      child.id() != LogicalTypeId::SQLNULL;
            return {fixed_scalar ? TENZZA_DTYPE_FIXED_VECTOR : TENZZA_DTYPE_LIST,
                    E::NESTED_NATIVE};
        }
        break;
    default:
        break;
    }
    return {};
}

} // namespace tenzza
} // namespace duckdb
