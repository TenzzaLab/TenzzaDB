// SPDX-License-Identifier: Apache-2.0
// A physical carrier does not identify the SQL conversion to perform.
#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "planner/tcr_type.hpp"
#include "../../../native/expr_engine/expr_cast_spec.hpp"

namespace duckdb {
namespace tqex {

inline bool GpuCastDomain(const LogicalType &t, tqex_expr_cast::Domain &kind) {
    namespace tc = tqex_expr_cast;
    switch (t.id()) {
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
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
        kind = tc::NUMBER;
        return true;
    case LogicalTypeId::DECIMAL: kind = tc::DECIMAL; return true;
    case LogicalTypeId::DATE: kind = tc::DATE; return true;
    case LogicalTypeId::TIME: kind = tc::TIME; return true;
    case LogicalTypeId::TIMESTAMP_SEC: kind = tc::SECONDS; return true;
    case LogicalTypeId::TIMESTAMP_MS: kind = tc::MILLIS; return true;
    case LogicalTypeId::TIMESTAMP: kind = tc::MICROS; return true;
    case LogicalTypeId::TIMESTAMP_NS: kind = tc::NANOS; return true;
    default:
        // Includes session-dependent TIMESTAMPTZ and extension-provided casts.
        return false;
    }
}

inline bool PlanGpuCast(const LogicalType &src, const LogicalType &dst, uint64_t &metadata) {
    namespace tc = tqex_expr_cast;
    metadata = 0u;
    if (ResolveTcrType(src).UsesKeyEncoding() || ResolveTcrType(dst).UsesKeyEncoding()) return false;
    tc::Spec spec = {};
    if (!GpuCastDomain(src, spec.src) || !GpuCastDomain(dst, spec.dst)) return false;
    if (src == dst || (spec.src == tc::NUMBER && spec.dst == tc::NUMBER)) return true;
    if (spec.src == tc::DECIMAL) {
        spec.src_width = DecimalType::GetWidth(src);
        spec.src_scale = DecimalType::GetScale(src);
    }
    if (spec.dst == tc::DECIMAL) {
        spec.dst_width = DecimalType::GetWidth(dst);
        spec.dst_scale = DecimalType::GetScale(dst);
    }
    metadata = tc::Encode(spec);
    return true;
}

inline bool PlanTemporalKey(const std::string &name, LogicalTypeId src, LogicalTypeId dst,
                            uint64_t &metadata) {
    namespace tc = tqex_expr_cast;
    tc::Spec s = {};
    if (name == "timetz_byte_comparable" && src == LogicalTypeId::TIME_TZ &&
        dst == LogicalTypeId::UBIGINT) {
        s.src = s.dst = tc::TIMETZ_KEY;
    } else if (name == "normalized_interval" && src == LogicalTypeId::INTERVAL &&
               dst == LogicalTypeId::INTERVAL) {
        s.src = s.dst = tc::INTERVAL_KEY;
    } else {
        return false;
    }
    metadata = tc::Encode(s);
    return true;
}

inline bool IsInlineGpuCast(const LogicalType &src, const LogicalType &dst) {
    uint64_t metadata = 0u;
    return src.InternalType() != PhysicalType::INT128 && dst.InternalType() != PhysicalType::INT128 &&
           PlanGpuCast(src, dst, metadata);
}

} // namespace tqex
} // namespace duckdb
