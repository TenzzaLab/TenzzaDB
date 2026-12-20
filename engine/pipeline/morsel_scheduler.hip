// SPDX-License-Identifier: Apache-2.0
// VRAM-aware RowGroup-aligned MorselScheduler implementation & C ABI export (1 symbol).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "pipeline/morsel_scheduler.hpp"
#include "runtime/device_context.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/primitives_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace tenzza::pipeline {
namespace {

constexpr uint64_t kRowGroupMinInRange = 9ULL * MorselScheduler::kRowGroupRows;  // 1,105,920
constexpr uint64_t kRowGroupMaxInRange = 34ULL * MorselScheduler::kRowGroupRows; // 4,177,920

uint64_t ParseEnvU64OrZero(const char *name) noexcept {
    const char *raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return 0ULL;
    char *end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (end == raw || end == nullptr || *end != '\0') return 0ULL;
    return static_cast<uint64_t>(val);
}

inline uint64_t SaturatingAdd(uint64_t a, uint64_t b) noexcept {
    return (b > std::numeric_limits<uint64_t>::max() - a) ? std::numeric_limits<uint64_t>::max()
                                                          : (a + b);
}

inline uint64_t SaturatingMul(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    return (a > std::numeric_limits<uint64_t>::max() / b) ? std::numeric_limits<uint64_t>::max()
                                                          : (a * b);
}

inline uint64_t PercentOf(uint64_t value, uint64_t pct) noexcept {
    return (value / 100ULL) * pct + ((value % 100ULL) * pct) / 100ULL;
}

class ScopedDeviceGuard {
public:
    explicit ScopedDeviceGuard(int32_t target_dev) noexcept : prev_dev_(-1), switched_(false) {
        if (target_dev < 0) return;
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess) {
            prev_dev_ = cur;
            if (cur != target_dev) {
                if (hipSetDevice(target_dev) == hipSuccess) {
                    switched_ = true;
                } else {
                    (void)hipGetLastError();
                }
            }
        } else {
            (void)hipGetLastError();
            if (hipSetDevice(target_dev) != hipSuccess) {
                (void)hipGetLastError();
            }
        }
    }

    ~ScopedDeviceGuard() noexcept {
        if (switched_ && prev_dev_ >= 0) {
            if (hipSetDevice(prev_dev_) != hipSuccess) {
                (void)hipGetLastError();
            }
        }
    }

    ScopedDeviceGuard(const ScopedDeviceGuard &) = delete;
    ScopedDeviceGuard &operator=(const ScopedDeviceGuard &) = delete;

private:
    int prev_dev_;
    bool switched_;
};

uint64_t QueryAvailableVramBytes(int32_t device_id) noexcept {
    auto &ctx = runtime::GetDeviceContext(device_id);
    TenzzaMemoryArbitratorStats stats{};
    ctx.Arbitrator().GetStats(&stats);

    const uint64_t effective_budget =
        (stats.effective_budget_bytes > 0ULL) ? stats.effective_budget_bytes : ctx.TotalVramBytes();
    const uint64_t non_reclaimable = SaturatingAdd(
        SaturatingAdd(stats.query_live_bytes, stats.scratch_live_bytes), stats.store_pinned_bytes);
    const uint64_t budget_avail =
        (effective_budget > non_reclaimable) ? (effective_budget - non_reclaimable) : 0ULL;

    size_t free_b = 0u;
    size_t total_b = 0u;
    bool mem_ok = false;
    {
        ScopedDeviceGuard dev_guard(device_id);
        mem_ok = (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u);
        if (!mem_ok) {
            (void)hipGetLastError();
        }
    }
    if (!mem_ok) {
        return budget_avail;
    }

    const uint64_t unpinned_store =
        (stats.store_live_bytes > stats.store_pinned_bytes)
            ? (stats.store_live_bytes - stats.store_pinned_bytes)
            : 0ULL;
    const uint64_t phys_avail = SaturatingAdd(
        SaturatingAdd(static_cast<uint64_t>(free_b), stats.query_pool_cached_bytes),
        unpinned_store);
    return (effective_budget > 0ULL) ? std::min<uint64_t>(budget_avail, phys_avail) : phys_avail;
}

uint64_t ComputeAlignedMorselRows(uint64_t available_vram_bytes,
                                  uint64_t working_bytes_per_row) noexcept {
    if (working_bytes_per_row == 0ULL) return kRowGroupMinInRange;
    // Target per-morsel working set ~1/8 of available VRAM so 2..3 overlapped in-flight
    // morsels stay within ~25..37.5% of available VRAM with ample hash/sort headroom.
    const uint64_t target_morsel_bytes = available_vram_bytes / 8ULL;
    const uint64_t raw_rows = target_morsel_bytes / working_bytes_per_row;
    if (raw_rows >= MorselScheduler::kMinNormalMorselRows) {
        const uint64_t aligned =
            (raw_rows / MorselScheduler::kRowGroupRows) * MorselScheduler::kRowGroupRows;
        return std::clamp<uint64_t>(aligned, kRowGroupMinInRange, kRowGroupMaxInRange);
    }
    const uint64_t aligned =
        (raw_rows / MorselScheduler::kGpuBlockAlignRows) * MorselScheduler::kGpuBlockAlignRows;
    const uint64_t tight_max =
        MorselScheduler::kMinNormalMorselRows - MorselScheduler::kGpuBlockAlignRows;
    return std::clamp<uint64_t>(aligned, MorselScheduler::kMinTightMorselRows, tight_max);
}

} // namespace

int32_t MorselScheduler::ComputePlan(int32_t device_id,
                                     uint64_t total_rows,
                                     uint32_t bytes_per_row,
                                     bool is_vram_resident,
                                     bool force_morsel,
                                     TenzzaMorselPlan *plan_out) noexcept {
    if (plan_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(plan_out, 0, sizeof(*plan_out));

    const int32_t dev_rc = runtime::prim_core::ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    const uint64_t eff_bpr = std::max<uint64_t>(8ULL, static_cast<uint64_t>(bytes_per_row));
    const uint64_t working_bpr = eff_bpr * kWorkingSetFactor;
    const uint64_t estimated_vram = SaturatingMul(total_rows, working_bpr);
    const uint64_t available_vram = QueryAvailableVramBytes(device_id);
    const uint64_t resident_threshold = PercentOf(available_vram, kResidentFastPathPct);

    const uint64_t env_morsel_rows = ParseEnvU64OrZero("TENZZA_MORSEL_ROWS");
    const bool env_forced = (env_morsel_rows > 0ULL);

    plan_out->total_rows = total_rows;
    plan_out->estimated_vram_bytes = estimated_vram;
    plan_out->available_vram_bytes = available_vram;

    if (!env_forced && !force_morsel && is_vram_resident &&
        estimated_vram <= resident_threshold) {
        plan_out->adaptive_resident_fast_path = 1u;
        plan_out->force_morsel_mode = 0u;
        plan_out->morsel_rows = total_rows;
        plan_out->num_streams = 1u;
        return TENZZA_PRIM_OK;
    }

    plan_out->adaptive_resident_fast_path = 0u;
    plan_out->force_morsel_mode = (force_morsel || env_forced) ? 1u : 0u;
    const uint64_t morsel_rows =
        env_forced ? env_morsel_rows : ComputeAlignedMorselRows(available_vram, working_bpr);
    plan_out->morsel_rows = morsel_rows;
    const bool use_three_streams = (morsel_rows > 0ULL) && ((total_rows / morsel_rows) >= 2ULL);
    plan_out->num_streams = use_three_streams ? 3u : 2u;
    return TENZZA_PRIM_OK;
}

MorselScheduler::MorselScheduler(const TenzzaMorselPlan &plan) noexcept : plan_(plan) {
    num_streams_ = std::max<uint32_t>(1u, plan_.num_streams);
    if (plan_.total_rows == 0ULL) {
        step_rows_ = 0ULL;
        total_morsels_ = 0u;
        return;
    }
    if (plan_.adaptive_resident_fast_path != 0u) {
        step_rows_ = plan_.total_rows;
        total_morsels_ = 1u;
        return;
    }
    step_rows_ = (plan_.morsel_rows > 0ULL) ? plan_.morsel_rows : plan_.total_rows;
    const uint64_t cnt = 1ULL + ((plan_.total_rows - 1ULL) / step_rows_);
    total_morsels_ = (cnt > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
                         ? std::numeric_limits<uint32_t>::max()
                         : static_cast<uint32_t>(cnt);
}

bool MorselScheduler::Next(TenzzaMorselRange *range_out) noexcept {
    if (range_out == nullptr || next_morsel_idx_ >= total_morsels_ ||
        next_row_offset_ >= plan_.total_rows) {
        return false;
    }
    const uint64_t rem = plan_.total_rows - next_row_offset_;
    const uint64_t count = (step_rows_ > 0ULL) ? std::min<uint64_t>(step_rows_, rem) : rem;
    range_out->morsel_idx = next_morsel_idx_;
    range_out->stream_slot = next_morsel_idx_ % num_streams_;
    range_out->row_offset = next_row_offset_;
    range_out->row_count = count;
    ++next_morsel_idx_;
    next_row_offset_ += count;
    return true;
}

void MorselScheduler::Reset() noexcept {
    next_morsel_idx_ = 0u;
    next_row_offset_ = 0ULL;
}

std::vector<TenzzaMorselRange> MorselScheduler::MaterializeRanges() const {
    std::vector<TenzzaMorselRange> out;
    out.reserve(static_cast<size_t>(total_morsels_));
    MorselScheduler copy(plan_);
    TenzzaMorselRange r{};
    while (copy.Next(&r)) {
        out.push_back(r);
    }
    return out;
}

} // namespace tenzza::pipeline

// ============================================================================
// Pure-C ABI Export: MorselScheduler (1 symbol)
// ============================================================================

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_morsel_plan_compute(
    int32_t device_id,
    uint64_t total_rows,
    uint32_t bytes_per_row,
    uint8_t is_vram_resident,
    uint8_t force_morsel,
    TenzzaMorselPlan *plan_out) {
    return tenzza::pipeline::MorselScheduler::ComputePlan(
        device_id, total_rows, bytes_per_row, is_vram_resident != 0u, force_morsel != 0u, plan_out);
}
