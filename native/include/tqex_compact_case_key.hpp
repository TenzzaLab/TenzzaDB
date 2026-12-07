// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define TQEX_KEY_INLINE __host__ __device__ inline
#else
#define TQEX_KEY_INLINE inline
#endif

namespace tqex_compact_case {
// Raw layout: logical extent (u32), integer count (u8), validity (u16),
// direct text length (u32), signed integers (i64), direct text, CASE input.
// The first two integers supply the zero comparisons. NULL has no payload.
constexpr uint32_t header = 11, max_integers = 8;
template<class T> TQEX_KEY_INLINE T read(const uint8_t *p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
template<class T> TQEX_KEY_INLINE void put(uint8_t *p, T v) {
    __builtin_memcpy(p, &v, sizeof(v));
}
TQEX_KEY_INLINE uint32_t prefix(unsigned count) { return header + count * sizeof(int64_t); }
TQEX_KEY_INLINE bool valid_layout(const uint8_t *p, uint32_t extent) {
    if (extent < header || p[4] < 2 || p[4] > max_integers) return false;
    const auto fixed = prefix(p[4]);
    if (extent < fixed) return false;
    const auto direct = read<uint32_t>(p + 7);
    return direct <= extent - fixed && (direct == 0 || (read<uint16_t>(p + 5) & (1u << p[4])));
}
// The caller validates each extent before launch. Predicates follow SQL
// three-valued logic: only two valid zeroes select the THEN branch.
TQEX_KEY_INLINE void normalize(uint8_t *p, uint32_t extent) {
    const unsigned n = p[4];
    const uint16_t text_bit = uint16_t(1u << n), case_bit = uint16_t(text_bit << 1);
    uint16_t flags = read<uint16_t>(p + 5) & ((case_bit << 1) - 1u);
    for (unsigned i = 0; i < n; ++i)
        if (!(flags & (1u << i))) put<int64_t>(p + header + i * 8, 0);
    const bool take_then = (flags & 3u) == 3u && read<int64_t>(p + header) == 0 &&
                           read<int64_t>(p + header + 8) == 0;
    if (!take_then) flags |= case_bit; // ELSE is the non-NULL empty string.
    const auto base = prefix(n) + read<uint32_t>(p + 7);
    put<uint16_t>(p + 5, flags);
    put<uint32_t>(p, take_then && (flags & case_bit) ? extent : base);
}
} // namespace tqex_compact_case
#undef TQEX_KEY_INLINE
