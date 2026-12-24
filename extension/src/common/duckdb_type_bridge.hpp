// SPDX-License-Identifier: Apache-2.0
// Pure leaf DuckDB <-> pure-C11 TenzzaDType scalar bridge helpers (strict -std=c++11).
// ZERO includes of plan/, optimizer/, planner/, executor/, storage/, or abi/.
#pragma once

#include "tenzza_types.h"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/string_type.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

inline bool MapDuckDbScalarTypeToTenzzaDType(const LogicalType &type,
                                             TenzzaDType &out_dtype) {
    switch (type.id()) {
    case LogicalTypeId::SQLNULL:
        out_dtype = TENZZA_DTYPE_I64;
        return true;
    case LogicalTypeId::BOOLEAN:
        out_dtype = TENZZA_DTYPE_BOOL;
        return true;
    case LogicalTypeId::TINYINT:
        out_dtype = TENZZA_DTYPE_I8;
        return true;
    case LogicalTypeId::SMALLINT:
        out_dtype = TENZZA_DTYPE_I16;
        return true;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        out_dtype = TENZZA_DTYPE_I32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIME_TZ:
        out_dtype = TENZZA_DTYPE_I64;
        return true;
    case LogicalTypeId::UTINYINT:
        out_dtype = TENZZA_DTYPE_U8;
        return true;
    case LogicalTypeId::USMALLINT:
        out_dtype = TENZZA_DTYPE_U16;
        return true;
    case LogicalTypeId::UINTEGER:
        out_dtype = TENZZA_DTYPE_U32;
        return true;
    case LogicalTypeId::UBIGINT:
        out_dtype = TENZZA_DTYPE_U64;
        return true;
    case LogicalTypeId::FLOAT:
        out_dtype = TENZZA_DTYPE_F32;
        return true;
    case LogicalTypeId::DOUBLE:
        out_dtype = TENZZA_DTYPE_F64;
        return true;
    case LogicalTypeId::VARCHAR:
    case LogicalTypeId::BLOB:
        out_dtype = TENZZA_DTYPE_VARCHAR;
        return true;
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::UUID:
    case LogicalTypeId::INTERVAL:
        out_dtype = TENZZA_DTYPE_I128;
        return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t width = DecimalType::GetWidth(type);
        out_dtype = (width <= 18u) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128;
        return true;
    }
    default:
        return false;
    }
}

inline bool IsBinaryVarcharType(const LogicalType &type) {
    if (type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const std::string raw = StringType::GetCollation(type);
    if (raw.empty()) {
        return true;
    }
    const std::string lowered = StringUtil::Lower(raw);
    return lowered == "binary" || lowered == "posix" || lowered == "c";
}

inline size_t DuckDbScalarByteWidth(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::UTINYINT:
        return 1u;
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::USMALLINT:
        return 2u;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::FLOAT:
        return 4u;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIME_TZ:
        return 8u;
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::UUID:
    case LogicalTypeId::INTERVAL:
        return 16u;
    case LogicalTypeId::DECIMAL:
        switch (type.InternalType()) {
        case PhysicalType::INT16:
            return 2u;
        case PhysicalType::INT32:
            return 4u;
        case PhysicalType::INT64:
            return 8u;
        case PhysicalType::INT128:
            return 16u;
        default:
            return 0u;
        }
    default:
        return 0u;
    }
}

} // namespace tenzza
} // namespace duckdb
