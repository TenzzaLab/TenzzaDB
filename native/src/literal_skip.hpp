// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace tqex_literal {
struct Pattern {
    uint8_t bytes[64];
    uint8_t shift[16];
    uint8_t size;
};

// Caller has checked 1 <= size <= 64. Low-nibble collisions only shorten
// a skip: the rightmost prior byte in the bucket wins.
inline Pattern Prepare(const uint8_t *bytes, unsigned size) {
    Pattern p{};
    p.size = static_cast<uint8_t>(size);
    for (auto &s : p.shift) s = p.size;
    for (unsigned i = 0; i < size; ++i) {
        p.bytes[i] = bytes[i];
        if (i + 1 < size) p.shift[bytes[i] & 15] = static_cast<uint8_t>(size - i - 1);
    }
    return p;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline bool Contains(const Pattern &p, const uint8_t *data, unsigned size) {
    // The C ABI caps a whole packet at 8 MiB; pos + shift cannot overflow.
    for (unsigned pos = p.size - 1; pos < size;) {
        const auto tail = data[pos];
        if (tail == p.bytes[p.size - 1]) {
            unsigned i = 0;
            const auto first = pos + 1 - p.size;
            while (i + 1 < p.size && data[first + i] == p.bytes[i]) ++i;
            if (i + 1 == p.size) return true;
        }
        pos += p.shift[tail & 15];
    }
    return false;
}
} // namespace tqex_literal
