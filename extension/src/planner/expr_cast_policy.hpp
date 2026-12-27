// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Timestamp range analysis is licensed under LicenseRef-MITNAR-1.0.
#pragma once
#include "plan/expr_cast_policy.hpp"

namespace duckdb {
namespace tenzza {

// DuckDB 1.3 uses throwing timestamp casts even under TRY_CAST.
// TIME rejects infinity, and coarse timestamps can require a checked
// intermediate conversion to microseconds before extracting the date.
inline bool TimestampCastMayThrow(const LogicalType &src, const LogicalType &dst) {
    expr_cast::Domain from, to;
    if (!GpuCastDomain(src, from) || !GpuCastDomain(dst, to) || from < expr_cast::SECONDS) return false;
    return to == expr_cast::TIME || (to == expr_cast::DATE && from < expr_cast::MICROS) ||
           (from < to && to <= expr_cast::NANOS);
}

} // namespace tenzza
} // namespace duckdb
