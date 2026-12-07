// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace duckdb {
namespace tqex {

enum class NativePlanKind : uint8_t {
    CONSTANT_ROW,
    EMPTY_RESULT,
    FILTERED_SCAN,
    ORDERED_FILTERED_SCAN,
    UNGROUPED_AGGREGATE_SCAN,
    GROUPED_AGGREGATE_SCAN,
    LINEAR_AGGREGATE_SCAN,
    JOIN_UNGROUPED_AGGREGATE,
    PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE,
    STAGE_GRAPH,
};

} // namespace tqex
} // namespace duckdb
