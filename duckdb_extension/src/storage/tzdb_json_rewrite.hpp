// SPDX-License-Identifier: Apache-2.0
// Optimizer pass that rewrites DuckDB JSON extraction expressions (`->>`, `json_extract_string`,
// and safe numeric casts) on companion `.tzdb` tables with a JSON subcolumn catalog into direct
// physical `.tzdb` subcolumn projections and storage filters.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "duckdb/common/unique_ptr.hpp"

namespace duckdb {

class ClientContext;
class LogicalOperator;
class LogicalGet;

namespace tqex {

// Rewrites eligible JSON-path scans over companion `.tzdb` JSON tables in-place before
// native GPU plan lowering and fragment pushdown. Returns the number of LogicalGet scans
// rewritten into physical subcolumn projections.
uint32_t RewriteTzdbJsonPathScans(ClientContext &ctx, unique_ptr<LogicalOperator> &plan);

// Returns true if `get` has already been rewritten to physical `.tzdb` subcolumn layout
// (as opposed to unrewritten logical JSON column layout requiring document reconstruction).
bool IsLogicalGetProjectedTzdbJson(const LogicalGet &get);

} // namespace tqex
} // namespace duckdb
