// SPDX-License-Identifier: Apache-2.0
// Private, architecture-neutral encoding in the existing CAST/TRY_CAST instruction.
#pragma once

#include "tenzza_primitives_api.h"
#include <cstdint>

namespace tenzza::expr::cast {

constexpr uint8_t kLogicalCast = 0x08u;
enum Domain : uint8_t {
    NUMBER, DECIMAL, DATE, TIME, SECONDS, MILLIS, MICROS, NANOS, TIMETZ_KEY, INTERVAL_KEY
};

struct Spec {
    Domain src;
    Domain dst;
    uint8_t src_width;
    uint8_t src_scale;
    uint8_t dst_width;
    uint8_t dst_scale;
};

inline uint64_t Encode(Spec v) {
    return uint64_t(v.src) | (uint64_t(v.dst) << 8u) |
           (uint64_t(v.src_width) << 16u) | (uint64_t(v.src_scale) << 24u) |
           (uint64_t(v.dst_width) << 32u) | (uint64_t(v.dst_scale) << 40u);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline Spec Decode(uint64_t v) {
    return Spec{Domain(v & 255u), Domain((v >> 8u) & 255u), uint8_t(v >> 16u),
                uint8_t(v >> 24u), uint8_t(v >> 32u), uint8_t(v >> 40u)};
}

inline bool ValidDomain(Domain kind, uint8_t width, uint8_t scale, uint8_t dtype) {
    if (kind == DECIMAL) {
        return width && width <= 38u && scale <= width &&
               dtype == (width <= 18u ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128);
    }
    if (width || scale || kind > NANOS) return false;
    if (kind == NUMBER) return dtype != TENZZA_DTYPE_VARCHAR;
    return dtype == (kind == DATE ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64);
}

inline bool ValidSpec(uint64_t bits, uint8_t src_dt, uint8_t dst_dt) {
    const Spec s = Decode(bits);
    if (s.src == TIMETZ_KEY || s.src == INTERVAL_KEY) {
        if ((bits >> 16u) || s.dst != s.src) return false;
        return s.src == TIMETZ_KEY ? src_dt == TENZZA_DTYPE_I64 && dst_dt == TENZZA_DTYPE_U64
                                    : src_dt == TENZZA_DTYPE_I128 && dst_dt == TENZZA_DTYPE_I128;
    }
    return (bits >> 48u) == 0u && (s.src != NUMBER || s.dst != NUMBER) &&
           ValidDomain(s.src, s.src_width, s.src_scale, src_dt) &&
           ValidDomain(s.dst, s.dst_width, s.dst_scale, dst_dt);
}
} // namespace tenzza::expr::cast
