// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace tqex_numeric_count {
struct NCRow {
    int64_t key;
    uint32_t count, null_key;
};
constexpr unsigned NCRows = 1 << 18, NCWindow = 2048, MaxRows = 1u << 27;
struct API {
    void *(*create)(unsigned slots, unsigned workers, unsigned bound);
    // One submitting thread per worker. Optional validity: zero means SQL NULL.
    // Input packets are reusable on return. 1 means discard state and retry.
    int (*push)(void *, unsigned, const int64_t *, const uint8_t *, unsigned);
    // Called once after all workers join. Output must hold k rows.
    int (*finish)(void *, unsigned k, NCRow *, unsigned *);
    void (*destroy)(void *);
};
} // namespace tqex_numeric_count
extern "C" const tqex_numeric_count::API *tqex_rocm_numeric_count_v1();
