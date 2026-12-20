// SPDX-License-Identifier: Apache-2.0
#include "storage/gpu_upload_lock.hpp"

#include <algorithm>

namespace duckdb {
namespace tenzza {

std::mutex &GpuUploadStripe(size_t stripe_idx) {
    static std::mutex upload_stripes[kGpuUploadStripeCount];
    return upload_stripes[stripe_idx % kGpuUploadStripeCount];
}

size_t GpuUploadStripeIndex(uint64_t table_hash, uint32_t col_idx) {
    const uint64_t mixed =
        table_hash ^ (static_cast<uint64_t>(col_idx) * 0x9E3779B97F4A7C15ULL);
    return static_cast<size_t>(mixed % static_cast<uint64_t>(kGpuUploadStripeCount));
}

ScopedGpuUploadStripes::ScopedGpuUploadStripes(uint64_t table_hash,
                                               const std::vector<uint32_t> &col_idxs) {
    if (col_idxs.empty()) {
        return;
    }
    std::vector<size_t> indices;
    indices.reserve(col_idxs.size());
    for (size_t i = 0; i < col_idxs.size(); ++i) {
        indices.push_back(GpuUploadStripeIndex(table_hash, col_idxs[i]));
    }
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    locks.reserve(indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        locks.push_back(std::unique_lock<std::mutex>(GpuUploadStripe(indices[i])));
    }
}

ScopedGpuUploadStripes::ScopedGpuUploadStripes(uint64_t table_hash, uint32_t single_col_idx) {
    locks.reserve(1u);
    locks.push_back(std::unique_lock<std::mutex>(
        GpuUploadStripe(GpuUploadStripeIndex(table_hash, single_col_idx))));
}

} // namespace tenzza
} // namespace duckdb
