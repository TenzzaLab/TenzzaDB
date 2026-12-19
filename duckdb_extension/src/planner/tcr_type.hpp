// SPDX-License-Identifier: Apache-2.0
// Physical representation shared by planning, expression lowering, scans and the
// DuckDB vector bridge. The original LogicalType always travels with the column.
#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "tqex_tcr_primitives_c_api.h"

namespace duckdb {
namespace tqex {

enum class TcrValueEncoding : uint8_t {
    UNSUPPORTED, NATIVE, DECIMAL, NULL_VALUE, TEXT, BINARY, NESTED,
    UUID, BIASED_U128, INTERVAL_FIELDS, TIME_TZ_BITS
};

enum class TcrResidentLayout : uint8_t {
    NONE, TEXT, INTEGER, RAW_BITS, WIDE_BITS
};

struct TcrTypeInfo {
    TqexTcrDType dtype;
    TcrValueEncoding encoding;
    uint8_t precision, scale;

    TcrTypeInfo(TqexTcrDType dt = TQEX_TCR_I64, TcrValueEncoding enc = TcrValueEncoding::UNSUPPORTED,
                uint8_t w = 0u, uint8_t s = 0u)
        : dtype(dt), encoding(enc), precision(w), scale(s) {}

    bool Supported() const { return encoding != TcrValueEncoding::UNSUPPORTED; }
    bool UsesKeyEncoding() const {
        switch (encoding) {
        case TcrValueEncoding::UUID:
        case TcrValueEncoding::BIASED_U128:
        case TcrValueEncoding::TIME_TZ_BITS:
        case TcrValueEncoding::INTERVAL_FIELDS:
        case TcrValueEncoding::BINARY:
        case TcrValueEncoding::NESTED:
            return true;
        default:
            return false;
        }
    }
    bool InlineFixed64() const {
        return Supported() && !UsesKeyEncoding() && encoding != TcrValueEncoding::NULL_VALUE &&
               dtype != TQEX_TCR_VARCHAR && dtype != TQEX_TCR_I128;
    }

    // A packed column is a separate capability. In particular, a supported
    // flat type need not have a lossless resident-column representation.
    TcrResidentLayout ResidentLayout() const {
        if (encoding == TcrValueEncoding::TEXT) return TcrResidentLayout::TEXT;
        if (Supported() && dtype == TQEX_TCR_I128) return TcrResidentLayout::WIDE_BITS;
        if (!InlineFixed64()) return TcrResidentLayout::NONE;
        switch (dtype) {
        case TQEX_TCR_F32:
        case TQEX_TCR_F64:
        case TQEX_TCR_U8:
        case TQEX_TCR_U16:
        case TQEX_TCR_U32:
        case TQEX_TCR_U64:
            return TcrResidentLayout::RAW_BITS;
        default:
            return TcrResidentLayout::INTEGER;
        }
    }
};

// The reversible binary sort-key bridge requires equality, order and round
// trip to agree for every nested field. Exclude lossy canonicalizations.
inline bool HasReversibleNestedKey(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return HasReversibleNestedKey(ListType::GetChildType(type));
    case LogicalTypeId::ARRAY:
        return !ArrayType::IsAnySize(type) && HasReversibleNestedKey(ArrayType::GetChildType(type));
    case LogicalTypeId::STRUCT:
        for (const auto &field : StructType::GetChildTypes(type)) {
            if (!HasReversibleNestedKey(field.second)) return false;
        }
        return true;
    case LogicalTypeId::VARCHAR:
        return StringType::GetCollation(type).empty();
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
    case LogicalTypeId::DECIMAL:
        return true;
    default:
        return false;
    }
}

inline TcrTypeInfo ResolveTcrType(const LogicalType &type) {
    using E = TcrValueEncoding;
    switch (type.id()) {
    case LogicalTypeId::SQLNULL: return {TQEX_TCR_I64, E::NULL_VALUE};
    case LogicalTypeId::BOOLEAN: return {TQEX_TCR_BOOL, E::NATIVE};
    case LogicalTypeId::TINYINT: return {TQEX_TCR_I8, E::NATIVE};
    case LogicalTypeId::SMALLINT: return {TQEX_TCR_I16, E::NATIVE};
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return {TQEX_TCR_I32, E::NATIVE};
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ: return {TQEX_TCR_I64, E::NATIVE};
    case LogicalTypeId::HUGEINT: return {TQEX_TCR_I128, E::NATIVE};
    case LogicalTypeId::UTINYINT: return {TQEX_TCR_U8, E::NATIVE};
    case LogicalTypeId::USMALLINT: return {TQEX_TCR_U16, E::NATIVE};
    case LogicalTypeId::UINTEGER: return {TQEX_TCR_U32, E::NATIVE};
    case LogicalTypeId::UBIGINT: return {TQEX_TCR_U64, E::NATIVE};
    case LogicalTypeId::FLOAT: return {TQEX_TCR_F32, E::NATIVE};
    case LogicalTypeId::DOUBLE: return {TQEX_TCR_F64, E::NATIVE};
    case LogicalTypeId::VARCHAR: return {TQEX_TCR_VARCHAR, E::TEXT};
    case LogicalTypeId::DECIMAL: {
        const uint8_t w = DecimalType::GetWidth(type);
        return {w <= 18u ? TQEX_TCR_I64 : TQEX_TCR_I128, E::DECIMAL, w, DecimalType::GetScale(type)};
    }
    case LogicalTypeId::BLOB: return {TQEX_TCR_VARCHAR, E::BINARY};
    case LogicalTypeId::UUID: return {TQEX_TCR_I128, E::UUID};
    case LogicalTypeId::UHUGEINT: return {TQEX_TCR_I128, E::BIASED_U128};
    case LogicalTypeId::TIME_TZ: return {TQEX_TCR_I64, E::TIME_TZ_BITS};
    case LogicalTypeId::INTERVAL: return {TQEX_TCR_I128, E::INTERVAL_FIELDS};
    case LogicalTypeId::STRUCT:
    case LogicalTypeId::LIST:
    case LogicalTypeId::ARRAY:
    case LogicalTypeId::MAP:
        if (HasReversibleNestedKey(type)) return {TQEX_TCR_VARCHAR, E::NESTED};
        break;
    default:
        break;
    }
    return {};
}

} // namespace tqex
} // namespace duckdb
