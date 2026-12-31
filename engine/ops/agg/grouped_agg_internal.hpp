// SPDX-License-Identifier: Apache-2.0
// Thin umbrella header for Pure native GPU GPU Grouped Aggregation Engine.
// Includes split internal headers in exact dependency order.
#pragma once

#include "ops/agg/agg_common_helpers.hpp"
#include "ops/agg/agg_descriptors.hpp"
#include "ops/agg/agg_value_access.hpp"
#include "ops/agg/agg_key_encoding.hpp"
#include "ops/agg/agg_atomics.hpp"
#include "ops/agg/agg_smem_combiner.hpp"
#include "ops/agg/agg_local_combiner.hpp"
#include "ops/agg/agg_host_plan.hpp"

namespace tenzza::agg {

// Zero-decode GPU RLE/CONST weighted (run_val, run_len) aggregation directly over resident
// TENZZA_STORAGE_FIXED_COMP_REF columns (unfiltered & filtered via portable 64-bit __popcll,
// ungrouped A0 & grouped, exact I192/I128 SUM/AVG + MIN/MAX/ANY_VALUE/BIT_AND/BIT_OR/BIT_XOR).
// Sets handled_out = true when executed (or on terminal error); false declines cleanly with
// zero flat N-row decode.
int32_t RunFixedCompRleWeightedAgg(const TenzzaTableDesc *input_table,
                                   const TenzzaAggPlanDesc *plan,
                                   TenzzaAggResultDesc *result,
                                   int32_t device_id,
                                   hipStream_t caller_stream_or_null,
                                   ScratchBudgetTracker &tracker,
                                   bool &handled_out);

// Host eligibility probe (O(num_keys + num_aggs), zero flat N-row decode) checking whether
// a table/plan references resident RLE/CONST FIXED_COMP_REF columns handled by
// RunFixedCompRleWeightedAgg.
bool CanRunFixedCompRleWeightedAgg(const TenzzaTableDesc *input_table,
                                   const TenzzaAggPlanDesc *plan,
                                   int32_t device_id);

} // namespace tenzza::agg
