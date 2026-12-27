// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "tenzza_tzdb_format.h"

#include <cmath>

namespace duckdb {
namespace tenzza {

// TZDB0001 writers can omit NaNs when computing both extrema. DuckDB sorts
// NaN above all numeric values, so even equal finite extrema do not prove a
// constant range. Only the constant encoding or a single valid value proves
// the finite bounds cover the entire chunk without decoding its values.
// Individual row-group filters may still exploit one-sided comparisons.
inline bool TzdbFloatBoundsAreComplete(const TzdbChunkDesc &chunk) {
    const auto &zm = chunk.zone_map;
    return zm.has_min_max && zm.is_floating && std::isfinite(zm.min_f64) &&
           std::isfinite(zm.max_f64) && zm.min_f64 == zm.max_f64 &&
           chunk.row_count > zm.null_count &&
           (chunk.inner_codec == TZDB_INNER_CONSTANT || chunk.row_count - zm.null_count == 1u);
}

} // namespace tenzza
} // namespace duckdb
