// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// DuckDB 1.3.0 BinaryAggregateHeap, minmax_n_helpers.hpp. ORDER BY controls
// insertion order. Only the primary key participates in heap comparisons.
#pragma once

#include "tenzza_window_api.h"
#include <algorithm>
#include <cstdint>
#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
#include "../port/gpu_qualifiers.hpp"
#endif

namespace tenzza {
namespace common {
namespace arg_topk {

// Private qualifier shared by the executor and engine. value_col_idx names
// the 1-based dense primary rank within each partition (lower is better).
constexpr int32_t OrderedHeapRank = 0x4152474b;

inline bool Valid(const TenzzaTableDesc &t, const TenzzaWindowSpec &s, int64_t k,
                  uint8_t strict, const TenzzaColumnView *out) {
    if (t.row_count > INT32_MAX || !t.cols || s.value_col_idx >= t.num_cols || !s.num_order_keys ||
        s.num_order_keys > TENZZA_WINDOW_MAX_KEYS || s.num_partition_keys > TENZZA_WINDOW_MAX_KEYS ||
        s.frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION || s.collation_is_non_binary ||
        s.has_exclude_clause || s.has_filter_clause || s.ignore_nulls ||
        k <= 0 || k >= 1000000 || strict || out) return false;
    const auto &rank = t.cols[s.value_col_idx];
    return rank.dtype == TENZZA_DTYPE_I64 && rank.storage_kind == TENZZA_STORAGE_FLAT &&
           !rank.d_indexed_row_ids && !rank.has_nulls && rank.row_count == t.row_count &&
           (!t.row_count || rank.d_data);
}

#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
struct Heap {
    uint32_t *rows;
    const int64_t *rank;

    TENZZA_DEV bool Better(uint32_t a, uint32_t b) const { return rank[a] < rank[b]; }

    // Preserve the platform's tie behavior in both insertion and extraction.
#if defined(_LIBCPP_VERSION) && !defined(__CUDACC__) && !defined(__HIPCC__)
    void Push(uint32_t n) const {
        std::push_heap(rows, rows + n, [this](uint32_t a, uint32_t b) { return Better(a, b); });
    }
    void Pop(uint32_t n) const {
        std::pop_heap(rows, rows + n, [this](uint32_t a, uint32_t b) { return Better(a, b); });
    }
#else
    TENZZA_DEV void SiftUp(uint32_t slot, uint32_t row) const {
        while (slot) {
            const uint32_t parent = (slot - 1u) / 2u;
            if (!Better(rows[parent], row)) break;
            rows[slot] = rows[parent];
            slot = parent;
        }
        rows[slot] = row;
    }

    TENZZA_DEV void Push(uint32_t n) const { SiftUp(n - 1u, rows[n - 1u]); }

    TENZZA_DEV void Pop(uint32_t n) const {
        if (n <= 1u) return;
        const uint32_t last = rows[--n];
        rows[n] = rows[0];
        // libstdc++ takes the right child on a tie, descends to a leaf,
        // then sifts the saved tail back up from there.
        uint32_t slot = 0;
        while (slot < n / 2u) {
            uint32_t child = 2u * slot + 1u;
            if (child + 1u < n && !Better(rows[child + 1u], rows[child])) ++child;
            rows[slot] = rows[child];
            slot = child;
        }
        SiftUp(slot, last);
    }
#endif

    template <class Cancelled>
    TENZZA_DEV bool Select(uint32_t size, uint32_t k, Cancelled cancelled) const {
        const uint32_t kept = size < k ? size : k;
        for (uint32_t i = 1u; i < kept; ++i) {
            if (!(i & 255u) && cancelled()) return false;
            Push(i + 1u);
        }
        for (uint32_t i = kept; i < size && rank[rows[0]] > 1; ++i) {
            if (!(i & 255u) && cancelled()) return false;
            if (Better(rows[i], rows[0])) {
                Pop(kept);
                rows[kept - 1u] = rows[i];
                Push(kept);
            }
        }
        for (uint32_t i = kept; i > 1u; --i) {
            if (!(i & 255u) && cancelled()) return false;
            Pop(i);
        }
        return true;
    }
};
#endif

} // namespace arg_topk
} // namespace common
} // namespace tenzza
