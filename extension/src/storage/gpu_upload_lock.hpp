// SPDX-License-Identifier: Apache-2.0
// Global shared GPU column upload stripe locks (strict -std=c++11).
// Enforces global lock ordering: upload_stripes[ascending_idx] -> PinnedRingPool -> Scratch().mu -> Store().mu.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace duckdb {
namespace tenzza {

static const size_t kGpuUploadStripeCount = 64u;

std::mutex &GpuUploadStripe(size_t stripe_idx);
size_t GpuUploadStripeIndex(uint64_t table_hash, uint32_t col_idx);

struct ScopedGpuUploadStripes {
    std::vector<std::unique_lock<std::mutex> > locks;

    ScopedGpuUploadStripes(uint64_t table_hash, const std::vector<uint32_t> &col_idxs);
    ScopedGpuUploadStripes(uint64_t table_hash, uint32_t single_col_idx);
    ScopedGpuUploadStripes(const ScopedGpuUploadStripes &) = delete;
    ScopedGpuUploadStripes &operator=(const ScopedGpuUploadStripes &) = delete;
};

} // namespace tenzza
} // namespace duckdb
