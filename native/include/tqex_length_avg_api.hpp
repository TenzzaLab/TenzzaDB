// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace tqex_length_avg {
struct FLRow {
    int64_t key;
    unsigned long long sum, count;
    unsigned occupied; // bit 0: occupied, bit 1: is_null
    unsigned _pad;
};
// The high bit of end denotes a NULL group key. Empty spans do not pass <> ''.
struct FLEntry {
    int64_t key;
    uint32_t end;
    uint32_t _pad;
};
constexpr unsigned FLRows = 1u << 16, FLBytes = 4u << 20, FLWindow = 1024;
struct API {
    void *(*create)(unsigned slots, unsigned workers);
    // Exactly one caller per worker. Host packets may be reused after return.
    int (*push)(void *, unsigned, const FLEntry *, unsigned, const uint8_t *, unsigned);
    // Called after all workers join. Output must hold FLWindow rows.
    // Returns 0 on success, 1 on capacity exhaustion, -1 on error.
    int (*finish)(void *, unsigned long long, bool, FLRow *, unsigned *);
    void (*destroy)(void *);
};
} // namespace tqex_length_avg
extern "C" const tqex_length_avg::API *tqex_rocm_length_avg_v1();

// The byte-length API receives one length per entry and no byte payload.
extern "C" const tqex_length_avg::API *tqex_rocm_byte_length_avg_v1();
