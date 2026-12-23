// SPDX-License-Identifier: Apache-2.0
// Hardware-grounded GPU Cost Model (DeviceProfile HBM/L2/SM/PCIe + generic column/RG stats).
// Drives GPU join reordering, Star-Join ZeroMat detection, SIP pushdown, morsel sizing,
// and VRAM quota estimation for GpuAdmissionGate. Zero table/column/query hardcoding.
// Strict -std=c++11.
#pragma once

#include "tenzza_version.h"

#include <cstdint>

namespace duckdb {

class LogicalOperator;

namespace tenzza {

struct ExecNode;

// Hardware-derived cost coefficients populated from tenzza_device_info() (never hardcoded GPU models).
struct GpuHardwareCostProfile {
    int32_t device_id;
    int32_t backend_kind;
    uint64_t total_vram_bytes;
    uint64_t l2_cache_bytes;
    uint32_t sm_count;
    uint32_t warp_size;
    uint32_t max_shared_mem_bytes;
    bool unified_memory;
    double est_hbm_bw_gbps;
    double est_pcie_bw_gbps;

    GpuHardwareCostProfile()
        : device_id(0),
          backend_kind(TENZZA_BACKEND_UNKNOWN),
          total_vram_bytes(0ULL),
          l2_cache_bytes(0ULL),
          sm_count(0u),
          warp_size(32u),
          max_shared_mem_bytes(49152u),
          unified_memory(false),
          est_hbm_bw_gbps(500.0),
          est_pcie_bw_gbps(24.0) {}
};

// Operator-level cost & resource estimate produced by GpuCostModel.
struct GpuCostEstimate {
    double estimated_ms;
    uint64_t estimated_vram_bytes;
    uint64_t estimated_rows_out;
    uint64_t recommended_morsel_rows;
    bool prefer_morsel_pipeline;
    bool prefer_zeromat_star;
    bool prefer_sip_pushdown;

    GpuCostEstimate()
        : estimated_ms(0.0),
          estimated_vram_bytes(0ULL),
          estimated_rows_out(0ULL),
          recommended_morsel_rows(0ULL),
          prefer_morsel_pipeline(false),
          prefer_zeromat_star(false),
          prefer_sip_pushdown(false) {}
};

// Queries live hardware profile for device_id via tenzza_device_info() (cached per device).
GpuHardwareCostProfile QueryGpuHardwareCostProfile(int32_t device_id);

// Estimates GPU hash-join execution cost (ms) for (build_rows, probe_rows, payload bytes).
double EstimateGpuHashJoinCostMs(const GpuHardwareCostProfile &hw,
                                 uint64_t build_rows,
                                 uint64_t probe_rows,
                                 uint32_t build_row_bytes,
                                 uint32_t probe_row_bytes,
                                 uint32_t num_join_keys);

// Returns true when swapping left/right of an INNER/SEMI-equivalent join reduces GPU cost.
bool ShouldSwapJoinBuildSideForGpu(const GpuHardwareCostProfile &hw,
                                   uint64_t left_rows,
                                   uint64_t right_rows,
                                   uint32_t left_row_bytes,
                                   uint32_t right_row_bytes,
                                   uint32_t num_join_keys);

// Evaluates whether a join->agg subtree benefits from ZeroMat star-join fusion on GPU.
bool EvaluateStarZeroMatBenefit(const GpuHardwareCostProfile &hw,
                                uint64_t probe_rows,
                                uint64_t total_build_rows,
                                uint32_t num_dimension_joins);

// Evaluates whether build-side Bloom/MinMax SIP pushdown reduces probe-side I/O and compute.
bool EvaluateSipPushdownBenefit(const GpuHardwareCostProfile &hw,
                                uint64_t build_rows,
                                uint64_t probe_rows);

// M5 Hardware-Parameterized Routing Helpers (strictly driven by DeviceInfo & generic stats):
// Returns true when estimated groups exceed L2 / (2 * slot_bytes), favoring L2-radix partitioning.
bool ShouldUseL2RadixAgg(const GpuHardwareCostProfile &hw,
                         uint64_t estimated_groups,
                         uint32_t slot_bytes);

// Returns true when build working set exceeds L2 / 2, favoring partitioned zero-mat join-agg.
bool ShouldUsePartitionedZeroMatJoin(const GpuHardwareCostProfile &hw,
                                     uint64_t build_rows,
                                     uint32_t build_row_bytes,
                                     uint64_t probe_rows);

// Selects L2-cache-adaptive radix partition bit count in [min_bits, max_bits] from hardware
// L2 cache size, SM count, and shared memory capacity (CUDA, ROCm, and Metal 4 portable).
uint32_t SelectAdaptiveL2RadixPartBits(const GpuHardwareCostProfile &hw,
                                       uint64_t estimated_working_items,
                                       uint32_t bytes_per_item,
                                       uint32_t min_bits,
                                       uint32_t max_bits);

// Returns true when a filtered probe/build branch is small enough that direct hash/probe is
// strictly cheaper than heavy Bloom + Compact + Radix partition setup.
bool ShouldBypassHeavyJoinSetupForSmallBranch(const GpuHardwareCostProfile &hw,
                                              uint64_t build_rows,
                                              uint64_t probe_rows,
                                              uint32_t num_keys);

// Returns true when rewriting a residual SEMI/ANTI/MARK join via a build-side GROUP BY
// (extremal/distinct-2 reduction or build-tuple dedup) is profitable for the GPU profile.
// Discrete high-CU GPUs (!unified_memory && sm_count >= 24) sustain L2/HBM radix aggregation
// across all build cardinalities; UMA or low-CU GPUs restrict the extra build-side GROUP BY
// to L2-resident build working sets to avoid amplifying shared-DRAM bandwidth traffic.
bool ShouldUseResidualJoinBuildGroupRewrite(const GpuHardwareCostProfile &hw,
                                            uint64_t build_rows,
                                            uint64_t probe_rows);

// Returns true when verified integer/date/bool domain [min_val, max_val] fits in 64b or 256b bitmask.
bool EvaluateBitmaskDistinctEligibility(int64_t min_val,
                                        int64_t max_val,
                                        bool is_signed,
                                        uint16_t &max_span_out);

// Returns true when column max byte length is verified <= 15 bytes for ShortStrKey128 packing.
bool IsShortStringKey128Eligible(uint64_t max_str_len, uint64_t row_count);

// Estimates peak query working-set VRAM bytes & morsel recommendation for an ExecNode tree.
GpuCostEstimate EstimateExecTreeGpuCost(const ExecNode &root, int32_t device_id);

// Estimates peak query working-set VRAM bytes from a LogicalOperator plan tree.
uint64_t EstimateLogicalPlanVramBytes(const LogicalOperator &root, int32_t device_id);

} // namespace tenzza
} // namespace duckdb
