// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace tqex_int_distinct {
struct Group {
    int64_t key;
    unsigned long long sum, avg_sum;
    unsigned rows, sum_n, avg_n, distinct, has_zero;
    unsigned occupied; // bit 0: occupied, bit 1: is_null
};
constexpr unsigned Batch = 1u << 16;
struct API {
    void *(*create)(unsigned workers, unsigned rows, uint64_t budget);
    int (*push)(void *, unsigned, unsigned, const int64_t *, const int64_t *, const int64_t *,
                const int64_t *, const uint8_t *, bool);
    int (*finish)(void *, unsigned, bool, Group *, unsigned *);
    void (*destroy)(void *);
};
} // namespace tqex_int_distinct
extern "C" const tqex_int_distinct::API *tqex_rocm_int_distinct_v1();
