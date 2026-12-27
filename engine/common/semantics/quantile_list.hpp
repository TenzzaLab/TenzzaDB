// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Private planner-to-engine encoding for a single, unsplit floating list.
// Public M4 modes retain one binary64 probability per point. The tagged
// form counts actual doubles in h_quantiles_or_null, including metadata.
// No secondary pointers, type punning or out-of-band reads are required.
#pragma once

#include "quantile_rank.hpp"
#include "tenzza_agg_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tenzza {
namespace common {
namespace quantile {

constexpr int32_t kBoundListV1 = 1 << 8;
constexpr int32_t kDescendingList = 1 << 9;
constexpr int32_t kWindowList = 1 << 10;
constexpr int32_t kStreaming = 1 << 11;
constexpr int32_t kScalarResult = 1 << 12;
constexpr uint32_t kFieldsPerPoint = 3u;

inline int32_t BoundListKind(int32_t kind, bool descending, const TenzzaAggExtSpec &spec) {
    return kind | kBoundListV1 | (descending ? kDescendingList : 0) |
           (IsWindowFrame(spec) ? kWindowList : 0);
}

template <class Order>
inline bool EncodeList(const std::vector<TenzzaAggExtSpec> &ranks, const Order &order,
                       std::vector<double> &encoded) {
    if (ranks.size() > UINT32_MAX / kFieldsPerPoint || ranks.size() != order.size()) return false;
    encoded.clear();
    encoded.reserve(kFieldsPerPoint * ranks.size());
    for (const auto slot : order) {
        if (slot >= ranks.size()) return false;
        const auto &rank = ranks[slot];
        // A 32-bit denominator and 6-bit scale are exact as one double.
        const uint64_t meta = IsDecimal(rank)
            ? (static_cast<uint64_t>(rank._pad[1]) << 32u) | rank.order_col_idx : 0u;
        encoded.push_back(rank.quantile_q);
        encoded.push_back(static_cast<double>(meta));
        encoded.push_back(static_cast<double>(slot));
    }
    return true;
}

struct ListPlan {
    bool continuous = false;
    bool descending = false;
    bool window = false;
    bool streaming = false;
    bool scalar = false;
    int32_t child = TENZZA_DTYPE_F64;
    uint32_t count = 0;
    uint64_t overflow = uint64_t(1) << 32u;
    std::vector<TenzzaAggExtSpec> ranks;
    std::vector<uint32_t> order;

    bool Decode(const TenzzaMultiQuantileModeSpec &spec) {
        const int32_t kind = spec.mode_kind;
        const int32_t dtype = spec.value_col->dtype;
        const bool bound = (kind & kBoundListV1) != 0;
        descending = (kind & kDescendingList) != 0;
        window = (kind & kWindowList) != 0;
        streaming = (kind & kStreaming) != 0;
        scalar = (kind & kScalarResult) != 0;
        if (scalar && !streaming) return false;
        if (streaming && (window || spec.num_groups != 1u || spec.d_group_ids_or_null)) return false;
        const int32_t mode = bound ? kind & ~(kBoundListV1 | kDescendingList | kWindowList |
                                               kStreaming | kScalarResult) : kind;
        continuous = mode == TENZZA_MQM_QUANTILE_CONT_LIST;
        if (!continuous && mode != TENZZA_MQM_QUANTILE_DISC_LIST) return false;
        if (bound && dtype != TENZZA_DTYPE_F32 && dtype != TENZZA_DTYPE_F64) return false;
        child = continuous && !bound ? TENZZA_DTYPE_F64 : dtype;
        const uint32_t width = bound ? kFieldsPerPoint : 1u;
        if (!spec.num_quantiles || spec.num_quantiles % width || !spec.h_quantiles_or_null) return false;
        count = spec.num_quantiles / width;
        if (scalar && count != 1u) return false;
        ranks.assign(count, TenzzaAggExtSpec{});
        order.resize(count);
        std::vector<uint8_t> seen(bound ? count : 0u);
        const double *p = spec.h_quantiles_or_null;
        for (uint32_t i = 0; i < count; ++i, p += width) {
            if (!(p[0] >= 0.0 && p[0] <= 1.0)) return false;
            uint32_t slot = i;
            if (bound) {
                if (!(p[2] >= 0.0 && p[2] < count) || std::floor(p[2]) != p[2]) return false;
                slot = static_cast<uint32_t>(p[2]);
                if (seen[slot]) return false;
                seen[slot] = 1u;
                if (i && p[0] < ranks[order[i - 1u]].quantile_q) return false;
                if (p[1] != 0.0) {
                    if (continuous || !(p[1] > 0.0 && p[1] < double(uint64_t(39) << 32u)) ||
                        std::floor(p[1]) != p[1]) return false;
                    const uint64_t meta = static_cast<uint64_t>(p[1]);
                    ranks[slot].order_col_idx = static_cast<uint32_t>(meta);
                    ranks[slot]._pad[0] = 1u;
                    ranks[slot]._pad[1] = static_cast<uint8_t>(meta >> 32u);
                    if (!IsDecimal(ranks[slot])) return false;
                    overflow = std::min(overflow, FirstOverflowCount(ranks[slot]));
                }
            }
            ranks[slot].quantile_desc = descending ? 1u : 0u;
            ranks[slot].quantile_q = p[0];
            order[i] = slot;
        }
        if (!bound)
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return ranks[a].quantile_q < ranks[b].quantile_q;
            });
        return true;
    }
};

} // namespace quantile
} // namespace common
} // namespace tenzza
