// SPDX-License-Identifier: Apache-2.0
// Static deterministic GPU-Based Scheduler eligibility classifier ([OWNER:OPTIMIZER_ROUTE]).
// Produces identical classification under both Tier1Base (DS=1) and Tier2Spec (DS=0).
// Performs metadata/handle lookups only (zero table data I/O).
// Strict -std=c++11; ZERO executor/ includes.
#pragma once

#include "plan/exec_ir.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;

namespace tenzza {

// Classifies an ExecNode tree for GPU-Based Scheduler routing and stamps
// `phys_plan.gpu_sched_route`, `phys_plan.gpu_sched_supports_spill`, and
// `phys_plan.gpu_sched_ineligible_reason` deterministically onto `root` (and
// participating spine nodes when eligible).
//
// Optional `vram_budget_bytes` (0 = unspecified) allows identifying tight-VRAM
// spill candidates (`GpuSpillAgg`) without introducing any execution-tier bias.
// Note: Static eligibility here does not bypass runtime arbitration; `AqeRuntimeDriver`
// (`S5b`) still enforces Spec §2.1.1 3-way `auto` precedence over live residency and
// `MemoryArbitrator` headroom at execution time.
GpuSchedulerRouteKind ClassifyGpuSchedulerEligibility(ClientContext *client_opt,
                                                      ExecNode &root,
                                                      uint64_t vram_budget_bytes = 0ULL);

// Returns true iff `root` or any node in `root`'s subtree has a non-CpuOnly
// `gpu_sched_route`.
bool SubtreeHasGpuSchedulerRoute(const ExecNode &root);

} // namespace tenzza
} // namespace duckdb
