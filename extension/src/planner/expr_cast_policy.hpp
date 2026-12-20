// SPDX-License-Identifier: Apache-2.0
// Logical SQL cast wire encoding for TenzzaExprInstr CAST/TRY_CAST (strict -std=c++11).
#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "planner/column_type.hpp"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

namespace expr_cast {

static const uint8_t kLogicalCast = 0x08u;

enum Domain : uint8_t {
    NUMBER = 0,
    DECIMAL = 1,
    DATE = 2,
    TIME = 3,
    SECONDS = 4,
    MILLIS = 5,
    MICROS = 6,
    NANOS = 7,
    TIMETZ_KEY = 8,
    INTERVAL_KEY = 9
};

struct Spec {
    Domain src;
    Domain dst;
    uint8_t src_width;
    uint8_t src_scale;
    uint8_t dst_width;
    uint8_t dst_scale;
};

inline uint64_t Encode(Spec v) {
    return static_cast<uint64_t>(v.src) | (static_cast<uint64_t>(v.dst) << 8u) |
           (static_cast<uint64_t>(v.src_width) << 16u) |
           (static_cast<uint64_t>(v.src_scale) << 24u) |
           (static_cast<uint64_t>(v.dst_width) << 32u) |
           (static_cast<uint64_t>(v.dst_scale) << 40u);
}

inline Spec Decode(uint64_t v) {
    Spec s;
    s.src = static_cast<Domain>(v & 255u);
    s.dst = static_cast<Domain>((v >> 8u) & 255u);
    s.src_width = static_cast<uint8_t>(v >> 16u);
    s.src_scale = static_cast<uint8_t>(v >> 24u);
    s.dst_width = static_cast<uint8_t>(v >> 32u);
    s.dst_scale = static_cast<uint8_t>(v >> 40u);
    return s;
}

} // namespace expr_cast

inline bool GpuCastDomain(const LogicalType &t, expr_cast::Domain &kind) {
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
        kind = expr_cast::NUMBER;
        return true;
    case LogicalTypeId::DECIMAL:
        kind = expr_cast::DECIMAL;
        return true;
    case LogicalTypeId::DATE:
        kind = expr_cast::DATE;
        return true;
    case LogicalTypeId::TIME:
        kind = expr_cast::TIME;
        return true;
    case LogicalTypeId::TIMESTAMP_SEC:
        kind = expr_cast::SECONDS;
        return true;
    case LogicalTypeId::TIMESTAMP_MS:
        kind = expr_cast::MILLIS;
        return true;
    case LogicalTypeId::TIMESTAMP:
        kind = expr_cast::MICROS;
        return true;
    case LogicalTypeId::TIMESTAMP_NS:
        kind = expr_cast::NANOS;
        return true;
    default:
        // Includes session-dependent TIMESTAMPTZ and extension-provided casts.
        return false;
    }
}

inline bool PlanGpuCast(const LogicalType &src, const LogicalType &dst, uint64_t &metadata) {
    metadata = 0u;
    if (ResolveColumnType(src).UsesKeyEncoding() || ResolveColumnType(dst).UsesKeyEncoding()) {
        return false;
    }
    expr_cast::Spec spec = {};
    if (!GpuCastDomain(src, spec.src) || !GpuCastDomain(dst, spec.dst)) {
        return false;
    }
    if (src == dst || (spec.src == expr_cast::NUMBER && spec.dst == expr_cast::NUMBER)) {
        return true;
    }
    if (spec.src == expr_cast::DECIMAL) {
        spec.src_width = DecimalType::GetWidth(src);
        spec.src_scale = DecimalType::GetScale(src);
    }
    if (spec.dst == expr_cast::DECIMAL) {
        spec.dst_width = DecimalType::GetWidth(dst);
        spec.dst_scale = DecimalType::GetScale(dst);
    }
    metadata = expr_cast::Encode(spec);
    return true;
}

inline bool PlanTemporalKey(const std::string &name, LogicalTypeId src, LogicalTypeId dst,
                            uint64_t &metadata) {
    expr_cast::Spec s = {};
    if (name == "timetz_byte_comparable" && src == LogicalTypeId::TIME_TZ &&
        dst == LogicalTypeId::UBIGINT) {
        s.src = s.dst = expr_cast::TIMETZ_KEY;
    } else if (name == "normalized_interval" && src == LogicalTypeId::INTERVAL &&
               dst == LogicalTypeId::INTERVAL) {
        s.src = s.dst = expr_cast::INTERVAL_KEY;
    } else {
        return false;
    }
    metadata = expr_cast::Encode(s);
    return true;
}

inline bool IsInlineGpuCast(const LogicalType &src, const LogicalType &dst) {
    uint64_t metadata = 0u;
    return src.InternalType() != PhysicalType::INT128 &&
           dst.InternalType() != PhysicalType::INT128 &&
           PlanGpuCast(src, dst, metadata);
}

} // namespace tenzza
} // namespace duckdb
