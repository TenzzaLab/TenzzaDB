// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace tqex_pair_stats {
constexpr unsigned BatchRows = 1u << 18;
constexpr unsigned MaxRows = 1u << 24;
constexpr unsigned MaxWindow = 32;

// Keys with a cleared validity bit must carry zero. Payload values are
// ignored when their bits are clear.
struct Input {
    int64_t wide_key;
    int32_t narrow_key;
    int16_t sum_value;
    int16_t avg_value;
    uint8_t valid; // bits: wide key, narrow key, SUM, AVG
};

struct Result {
    Input key;
    int64_t sum;
    int64_t avg_sum;
    uint32_t count;
    uint32_t sum_count;
    uint32_t avg_count;
};

struct API {
    // 1 asks the caller to retry with its ordinary scan; -1 signals a HIP error.
    void *(*create)(uint64_t budget);
    // Concurrent producers are allowed. Finish only after every producer joins.
    int (*push)(void *, const Input *, unsigned);
    int (*finish)(void *, unsigned window, Result *, unsigned *);
    void (*destroy)(void *);
};
} // namespace tqex_pair_stats

extern "C" const tqex_pair_stats::API *tqex_rocm_pair_stats_v1();
