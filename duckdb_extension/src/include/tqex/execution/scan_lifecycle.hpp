// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex/native_plan_kind.hpp"

namespace duckdb {
namespace tqex {

// Global and local scan states must follow the same decision. A resident
// replay owns input tensors and must not initialize a storage scan state.
inline bool NeedsPrimaryScanInitialization(NativePlanKind kind, bool resident_hit) {
    if (resident_hit) {
        return false;
    }
    switch (kind) {
    case NativePlanKind::UNGROUPED_AGGREGATE_SCAN:
    case NativePlanKind::GROUPED_AGGREGATE_SCAN:
    case NativePlanKind::LINEAR_AGGREGATE_SCAN:
    case NativePlanKind::FILTERED_SCAN:
    case NativePlanKind::ORDERED_FILTERED_SCAN:
        return true;
    default:
        return false;
    }
}

} // namespace tqex
} // namespace duckdb
