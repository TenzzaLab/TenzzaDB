// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace tqex_fixed_scan_reduce {
constexpr unsigned PacketRows = 1u << 20;
constexpr unsigned MaxWorkers = 8;
constexpr unsigned MaxTemporalRows = 1u << 20;
constexpr unsigned MaxTemporalBins = 1u << 17;
struct SumCount {
    int64_t sum;
    uint64_t count;
};
struct API {
    void *(*create_sum)(unsigned workers, unsigned input_bytes);
    // Each worker submits at most one packet at a time and may reuse it on return.
    int (*push_sum)(void *, unsigned worker, const void *, const uint8_t *valid, unsigned rows);
    int (*finish_sum)(void *, SumCount *);
    void (*destroy_sum)(void *);
    // Input bin numbers are in [0, bins). The last bin may represent NULL.
    int (*histogram)(const uint32_t *, unsigned rows, unsigned bins, uint32_t *counts);
};
}
extern "C" const tqex_fixed_scan_reduce::API *tqex_rocm_fixed_scan_reduce_v1();
