// SPDX-License-Identifier: Apache-2.0
// Admission and recursive execution share the typed VARCHAR conversion domains.
#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "tqex_string_engine_c_api.h"

namespace duckdb {
namespace tqex {

inline bool ResolveTextFormat(const LogicalType &type, TqexTextFormat &format) {
    format = TqexTextFormat();
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT: format.domain = TQEX_TEXT_INT_OR_BOOL; break;
    case LogicalTypeId::DECIMAL:
        format.domain = TQEX_TEXT_DECIMAL;
        format.precision = DecimalType::GetWidth(type);
        format.scale = DecimalType::GetScale(type);
        break;
    case LogicalTypeId::HUGEINT: format.domain = TQEX_TEXT_HUGEINT; break;
    case LogicalTypeId::UHUGEINT: format.domain = TQEX_TEXT_BIASED_UHUGEINT; break;
    case LogicalTypeId::UUID: format.domain = TQEX_TEXT_UUID; break;
    case LogicalTypeId::DATE: format.domain = TQEX_TEXT_DATE_DAYS; break;
    case LogicalTypeId::TIME: format.domain = TQEX_TEXT_TIME_US; break;
    case LogicalTypeId::TIMESTAMP_SEC: format.domain = TQEX_TEXT_TIMESTAMP_S; break;
    case LogicalTypeId::TIMESTAMP_MS: format.domain = TQEX_TEXT_TIMESTAMP_MS; break;
    case LogicalTypeId::TIMESTAMP: format.domain = TQEX_TEXT_TIMESTAMP_US; break;
    case LogicalTypeId::TIMESTAMP_NS: format.domain = TQEX_TEXT_TIMESTAMP_NS; break;
    case LogicalTypeId::BLOB: format.domain = TQEX_TEXT_BLOB; break;
    default: return false;
    }
    return true;
}

} // namespace tqex
} // namespace duckdb
