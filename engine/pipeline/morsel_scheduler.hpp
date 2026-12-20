// SPDX-License-Identifier: Apache-2.0
// VRAM-aware RowGroup-aligned MorselScheduler & adaptive resident whole-table fast-path planner.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_primitives_api.h"

#include <cstdint>
#include <vector>

namespace tenzza::pipeline {

class MorselScheduler {
public:
    static constexpr uint64_t kRowGroupRows = 122880ULL;        // Standard columnar RowGroup size
    static constexpr uint64_t kGpuBlockAlignRows = 65536ULL;    // GPU block-multiple fallback align
    static constexpr uint64_t kMinNormalMorselRows = 1048576ULL; // 1 Mi rows
    static constexpr uint64_t kMaxNormalMorselRows = 4194304ULL; // 4 Mi rows
    static constexpr uint64_t kMinTightMorselRows = 262144ULL;   // 256 Ki rows under tight VRAM
    static constexpr uint64_t kWorkingSetFactor = 3ULL;
    static constexpr uint64_t kResidentFastPathPct = 65ULL;

    // Computes a VRAM-aware morsel plan using live MemoryArbitrator stats & DeviceProfile.
    static int32_t ComputePlan(int32_t device_id,
                               uint64_t total_rows,
                               uint32_t bytes_per_row,
                               bool is_vram_resident,
                               bool force_morsel,
                               TenzzaMorselPlan *plan_out) noexcept;

    explicit MorselScheduler(const TenzzaMorselPlan &plan) noexcept;

    const TenzzaMorselPlan &Plan() const noexcept { return plan_; }
    uint32_t TotalMorsels() const noexcept { return total_morsels_; }
    uint32_t Cursor() const noexcept { return next_morsel_idx_; }
    bool HasNext() const noexcept { return next_morsel_idx_ < total_morsels_; }

    // Produces the next morsel range and advances the internal cursor.
    bool Next(TenzzaMorselRange *range_out) noexcept;

    // Resets iteration back to morsel 0.
    void Reset() noexcept;

    // Materializes all planned morsel ranges into a vector.
    std::vector<TenzzaMorselRange> MaterializeRanges() const;

private:
    TenzzaMorselPlan plan_{};
    uint64_t step_rows_ = 0ULL;
    uint32_t num_streams_ = 1u;
    uint32_t total_morsels_ = 0u;
    uint32_t next_morsel_idx_ = 0u;
    uint64_t next_row_offset_ = 0ULL;
};

} // namespace tenzza::pipeline
