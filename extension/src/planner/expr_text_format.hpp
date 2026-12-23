// SPDX-License-Identifier: Apache-2.0
// Admission and recursive execution share the typed VARCHAR conversion domains.
#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "tenzza_string_api.h"

namespace duckdb {
namespace tenzza {

inline bool ResolveTextFormat(const LogicalType &type, TenzzaTextFormat &format) {
    format = TenzzaTextFormat();
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT: format.domain = TENZZA_TEXT_INT_OR_BOOL; break;
    case LogicalTypeId::DECIMAL:
        format.domain = TENZZA_TEXT_DECIMAL;
        format.precision = DecimalType::GetWidth(type);
        format.scale = DecimalType::GetScale(type);
        break;
    case LogicalTypeId::FLOAT: format.domain = TENZZA_TEXT_FLOAT32; break;
    case LogicalTypeId::DOUBLE: format.domain = TENZZA_TEXT_FLOAT64; break;
    case LogicalTypeId::HUGEINT: format.domain = TENZZA_TEXT_HUGEINT; break;
    case LogicalTypeId::UHUGEINT: format.domain = TENZZA_TEXT_BIASED_UHUGEINT; break;
    case LogicalTypeId::UUID: format.domain = TENZZA_TEXT_UUID; break;
    case LogicalTypeId::DATE: format.domain = TENZZA_TEXT_DATE_DAYS; break;
    case LogicalTypeId::TIME: format.domain = TENZZA_TEXT_TIME_US; break;
    case LogicalTypeId::TIMESTAMP_SEC: format.domain = TENZZA_TEXT_TIMESTAMP_S; break;
    case LogicalTypeId::TIMESTAMP_MS: format.domain = TENZZA_TEXT_TIMESTAMP_MS; break;
    case LogicalTypeId::TIMESTAMP: format.domain = TENZZA_TEXT_TIMESTAMP_US; break;
    case LogicalTypeId::TIMESTAMP_NS: format.domain = TENZZA_TEXT_TIMESTAMP_NS; break;
    case LogicalTypeId::BLOB: format.domain = TENZZA_TEXT_BLOB; break;
    default: return false;
    }
    return true;
}

inline bool ResolveTextFormatWithTz(const LogicalType &type, int32_t tz_offset_min,
                                    TenzzaTextFormat &format) {
    if (ResolveTextFormat(type, format)) return true;
    if (type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        format = TenzzaTextFormat();
        format.domain = TENZZA_TEXT_TIMESTAMPTZ_US;
        const uint16_t enc = static_cast<uint16_t>(tz_offset_min + 1000);
        format.precision = static_cast<uint8_t>(enc & 0xFFu);
        format.scale = static_cast<uint8_t>((enc >> 8u) & 0xFFu);
        return true;
    }
    return false;
}

} // namespace tenzza
} // namespace duckdb
