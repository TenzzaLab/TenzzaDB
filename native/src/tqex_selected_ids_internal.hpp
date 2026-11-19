// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

// The C API rows are already on the host. Larger windows retain their
// existing device validator; the sorted copy never changes output order.
inline bool ValidateShortHostGroupIds(const int64_t *ids, int64_t count,
                                      int64_t active, const char *range_error) {
    std::array<int64_t, 64> ordered;
    if (count > static_cast<int64_t>(ordered.size())) {
        return false;
    }
    for (int64_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= active) {
            throw std::out_of_range(range_error);
        }
        ordered[i] = ids[i];
    }
    const auto end = ordered.begin() + count;
    std::sort(ordered.begin(), end);
    if (std::adjacent_find(ordered.begin(), end) != end) {
        throw std::invalid_argument("selected group ids must not contain duplicates");
    }
    return true;
}
