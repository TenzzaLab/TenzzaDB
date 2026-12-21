// SPDX-License-Identifier: Apache-2.0
// Tier-1 General Standard SQL Window Evaluator declarations:
//   - Bounded RANGE (O(log P) parallel binary search, ASC/DESC, NULLS FIRST/LAST, IEEE-754 & I128)
//   - Bounded GROUPS (O(1) peer-group table indexing)
//   - Bounded & Unbounded ROWS / FULL_PARTITION
//   - EXCLUDE {NO_OTHERS, CURRENT_ROW, GROUP, TIES}
//   - IGNORE NULLS (O(1) compacted non-null rank index for LAG/LEAD/FIRST/LAST/NTH)
//   - Window FILTER (WHERE ...) bitmask gating for all aggregates
// Host-safe header: zero vendor GPU runtime, CUB, or rocPRIM includes.
#pragma once

#include "tenzza_window_api.h"

#include <cstdint>

namespace tenzza::window::general {

// Normalized extended frame configuration resolved from TenzzaWindowSpec + TenzzaWindowExtFrameSpec.
struct GeneralFrameConfig {
    int32_t frame_kind;
    int32_t start_kind;
    int32_t end_kind;
    int32_t exclude_kind;
    uint8_t ignore_nulls;
    uint8_t offset_is_float;
    uint8_t has_filter;
    uint8_t has_numeric_range_offset;
    int64_t start_offset_i64;
    int64_t end_offset_i64;
    double start_offset_f64;
    double end_offset_f64;
    const uint64_t *d_filter_bits;
};

// Evaluates any standard SQL window function with full frame, EXCLUDE, IGNORE NULLS, and FILTER
// semantics using O(N log N) / O(N) branch-free GPU primitives (zero O(N^2) loops).
int32_t EvalWindowGeneral(const TenzzaTableDesc *input_table,
                          const TenzzaWindowSpec *spec,
                          const TenzzaWindowExtFrameSpec *ext_frame,
                          TenzzaColumnView *dst_out,
                          int32_t device_id);

} // namespace tenzza::window::general
