// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tqex_prepared_index {
inline void Require(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(message);
}
inline int64_t CheckedBytes(__int128 bytes) {
    Require(bytes >= 0 && bytes <= std::numeric_limits<int64_t>::max(), "prepared index byte overflow");
    return static_cast<int64_t>(bytes);
}
inline bool SameTensor(const at::Tensor &a, const at::Tensor &b) {
    return a.defined() && b.defined() &&
           a.storage().unsafeGetStorageImpl() == b.storage().unsafeGetStorageImpl() &&
           a.storage_offset() == b.storage_offset() && a.sizes() == b.sizes() &&
           a.strides() == b.strides() && a.device() == b.device() && a.scalar_type() == b.scalar_type();
}
// Prepare-only exact lexicographic grouping. Returns original-row group IDs
// and representatives in key order; supports empty input and signed extremes.
inline std::pair<at::Tensor, at::Tensor> LexGroups(const std::vector<at::Tensor> &columns) {
    const auto n = columns.front().numel();
    auto order = at::arange(n, columns.front().options().dtype(at::kLong));
    for (auto it = columns.rbegin(); it != columns.rend(); ++it) {
        order = order.index_select(0, at::argsort(it->index_select(0, order), true, -1, false));
    }
    auto boundary = at::ones({n}, order.options().dtype(at::kBool));
    if (n > 1) {
        auto differ = at::zeros({n - 1}, boundary.options());
        for (const auto &column : columns) {
            const auto sorted = column.index_select(0, order);
            differ.logical_or_(sorted.slice(0, 1).ne(sorted.slice(0, 0, n - 1)));
        }
        boundary.slice(0, 1).copy_(differ);
    }
    auto ids = at::empty_like(order);
    ids.index_copy_(0, order, boundary.to(at::kLong).cumsum(0) - 1);
    return {ids, order.index_select(0, boundary.nonzero().reshape({-1}))};
}
} // namespace tqex_prepared_index
