// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// DuckDB 1.3 uses std::nth_element, with operator<, on the active inputs.
// Equal signed zeros have different payloads. Selection is observable when
// both signs occur, as well as when NaN makes operator< a partial order.
#pragma once

#include "common/semantics/duckdb_semantics.hpp"
#include "common/semantics/quantile_rank.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace tenzza::common::quantile {

TENZZA_HD inline uint32_t SelectionFlags(double value) {
    if (value != value) return 4u;
    if (value != 0.0) return 0u;
    return (semantics::DoubleToBits(value) >> 63u) ? 2u : 1u;
}

TENZZA_HD inline bool NeedsSelection(uint32_t flags) {
    return (flags & 4u) != 0 || (flags & 3u) == 3u;
}

struct SelectionRanks {
    uint32_t lo;
    uint32_t hi;
    double fraction;
};

template <class Spec>
TENZZA_HD inline SelectionRanks Ranks(uint32_t n, bool continuous, const Spec &spec) {
    if (!continuous) {
        const uint32_t rank = Index(n, spec, true);
        return {rank, rank, 0.0};
    }
    const volatile double rn = static_cast<double>(n - 1u) * spec.quantile_q;
    const uint32_t lo = static_cast<uint32_t>(rn);
    const double fraction = rn - static_cast<double>(lo);
    return {lo, lo + static_cast<uint32_t>(fraction > 0.0), fraction};
}

// On Metal, match the system libc++ used by the native DuckDB build.
template <class Less>
inline void SelectHost(std::vector<uint32_t> &rows, uint32_t begin, SelectionRanks rank, Less less) {
    std::nth_element(rows.begin() + begin, rows.begin() + rank.lo, rows.end(), less);
    if (rank.lo != rank.hi)
        std::nth_element(rows.begin() + rank.lo, rows.begin() + rank.hi, rows.end(), less);
}

// Linux GPU builds reproduce the observable tie choices of libstdc++
// introselect. Keep the pivot, depth bound and tail rules in common code
// so that the block-parallel and single-lane ranges agree.
TENZZA_HD inline unsigned SelectionDepth(uint32_t n) {
    unsigned depth = 0u;
    for (; n > 1u; n >>= 1u) depth += 2u;
    return depth;
}

TENZZA_HD inline void ExchangeRows(uint32_t &a, uint32_t &b) {
    const uint32_t tmp = a;
    a = b;
    b = tmp;
}

template <class Less>
TENZZA_HD inline void MovePivot(uint32_t *rows, uint32_t n, Less less) {
    uint32_t low = 1u, high = n / 2u;
    if (!less(rows[low], rows[high])) ExchangeRows(low, high);
    const uint32_t last = n - 1u;
    const uint32_t median = less(rows[high], rows[last]) ? high
        : (less(rows[low], rows[last]) ? last : low);
    ExchangeRows(rows[0], rows[median]);
}

// A heap with a right-biased choice of equal children, followed by
// insertion from the leaf, preserves the depth-exhaustion permutation.
template <class Less>
TENZZA_HD inline void FillHeapHole(uint32_t *rows, uint32_t n, uint32_t root, uint32_t item, Less less) {
    uint32_t i = root;
    while (i < n / 2u) {
        uint32_t child = 2u * i + 1u;
        if (child + 1u < n && !less(rows[child + 1u], rows[child])) ++child;
        rows[i] = rows[child];
        i = child;
    }
    while (i != root) {
        const uint32_t parent = (i - 1u) / 2u;
        if (!less(rows[parent], item)) break;
        rows[i] = rows[parent];
        i = parent;
    }
    rows[i] = item;
}

template <class Less>
TENZZA_HD inline void SelectTail(uint32_t *rows, uint32_t n, uint32_t target, unsigned depth, Less less) {
    while (n > 3u && depth) {
        --depth;
        MovePivot(rows, n, less);
        uint32_t left = 1u, right = n - 1u;
        for (;;) {
            while (left < n && less(rows[left], rows[0])) ++left;
            while (right && less(rows[0], rows[right])) --right;
            if (left >= right) break;
            ExchangeRows(rows[left], rows[right]);
            ++left;
            --right;
        }
        if (left <= target) {
            rows += left;
            n -= left;
            target -= left;
        } else {
            n = left;
        }
    }
    if (n > 3u) {
        const uint32_t size = target + 1u;
        for (uint32_t i = size / 2u; i > 0; --i)
            FillHeapHole(rows, size, i - 1u, rows[i - 1u], less);
        for (uint32_t i = size; i < n; ++i) {
            if (less(rows[i], rows[0])) {
                ExchangeRows(rows[i], rows[0]);
                FillHeapHole(rows, size, 0u, rows[0], less);
            }
        }
        ExchangeRows(rows[0], rows[target]);
    } else {
        for (uint32_t i = 1u; i < n; ++i) {
            // Comparing with the first element before the preceding
            // one matters when a NaN lies between two ordered values.
            if (less(rows[i], rows[0])) {
                const uint32_t item = rows[i];
                for (uint32_t j = i; j; --j) rows[j] = rows[j - 1u];
                rows[0] = item;
            } else if (i > 1u && less(rows[i], rows[i - 1u])) {
                ExchangeRows(rows[i], rows[i - 1u]);
            }
        }
    }
}

} // namespace tenzza::common::quantile
