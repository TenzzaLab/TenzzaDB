// SPDX-License-Identifier: Apache-2.0
// Multi-stream overlapped MorselDriver coordinating AsyncIo/H2D -> Decode -> Compute -> Spill
// with per-morsel CancellationToken (<2ms abort) and MemoryArbitrator pressure checkpoints.
// Preserves zero-overhead single-shot whole-table execution when adaptive_resident_fast_path == 1.
// Portable across NVIDIA CUDA and AMD ROCm HIP.
#pragma once

#include "pipeline/morsel_scheduler.hpp"
#include "pipeline/pipeline_operator.hpp"
#include "tenzza_primitives_api.h"

#include <cstdint>

namespace tenzza::pipeline {

struct MorselDriverConfig {
    int32_t device_id = 0;
    uint64_t query_id = 0ULL;
    uint64_t cancel_token_handle = 0ULL;
    uint64_t spill_pressure_threshold_pct = 85ULL;
    bool bind_cancel_token_to_thread = true;
    bool fence_default_stream = true;
};

struct MorselDriverStats {
    uint32_t morsels_planned = 0u;
    uint32_t morsels_completed = 0u;
    uint64_t total_rows_processed = 0ULL;
    uint64_t total_bytes_staged = 0ULL;
    uint64_t total_bytes_spilled = 0ULL;
    uint32_t reclaim_triggers = 0u;
    bool used_resident_fast_path = false;
    bool cancelled = false;
};

class MorselDriver {
public:
    MorselDriver() noexcept = default;
    ~MorselDriver() = default;

    // Executes `op` according to `plan` using either the zero-overhead resident whole-table
    // fast path or a 2..3-stream overlapped StreamRing with cooperative cancellation and
    // MemoryArbitrator pressure checkpoints.
    int32_t Run(const TenzzaMorselPlan &plan,
                PipelineOperator &op,
                const MorselDriverConfig &cfg,
                MorselDriverStats *stats_out = nullptr) const;
};

} // namespace tenzza::pipeline
