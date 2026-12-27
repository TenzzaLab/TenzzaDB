// SPDX-License-Identifier: Apache-2.0
// Pure C++20 single-source-of-truth 80-bit extended-precision integer AVG division
// matching DuckDB 1.3.0 AVG(BIGINT/HUGEINT/DECIMAL) 0-ULP bit-for-bit across
// host C++20, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal.
#ifndef TENZZA_COMMON_SEMANTICS_EXACT_AVG_HPP
#define TENZZA_COMMON_SEMANTICS_EXACT_AVG_HPP

#include "common/port/gpu_qualifiers.hpp"
#include "common/semantics/duckdb_semantics.hpp"

#include <cstdint>

namespace tenzza::common::semantics {

// Portable count-leading-zeros for non-zero uint64_t (CUDA, ROCm HIP, and Host C++).
TENZZA_HD inline int ClzU64Portable(uint64_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __clzll(static_cast<long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    if ((x >> 32u) == 0ULL) { n += 32; x <<= 32u; }
    if ((x >> 48u) == 0ULL) { n += 16; x <<= 16u; }
    if ((x >> 56u) == 0ULL) { n += 8; x <<= 8u; }
    if ((x >> 60u) == 0ULL) { n += 4; x <<= 4u; }
    if ((x >> 62u) == 0ULL) { n += 2; x <<= 2u; }
    if ((x >> 63u) == 0ULL) { n += 1; }
    return n;
#endif
}

// Exact 128-by-64 unsigned division for normalized divisor v >= 2^63 and u1 < v (Knuth Alg. D).
TENZZA_HD inline uint64_t DivMod128By64Norm(uint64_t u1, uint64_t u0, uint64_t v,
                                            uint64_t &rem_out) {
    constexpr uint64_t kBase32 = 1ULL << 32u;
    const uint64_t v1 = v >> 32u;
    const uint64_t v0 = v & 0xFFFFFFFFULL;
    const uint64_t un1 = u0 >> 32u;
    const uint64_t un0 = u0 & 0xFFFFFFFFULL;

    uint64_t q1 = u1 / v1;
    uint64_t rhat = u1 - q1 * v1;
    while (q1 >= kBase32 || q1 * v0 > (rhat << 32u) + un1) {
        --q1;
        rhat += v1;
        if (rhat >= kBase32) break;
    }
    const uint64_t un21 = (u1 << 32u) + un1 - q1 * v;

    uint64_t q0 = un21 / v1;
    rhat = un21 - q0 * v1;
    while (q0 >= kBase32 || q0 * v0 > (rhat << 32u) + un0) {
        --q0;
        rhat += v1;
        if (rhat >= kBase32) break;
    }
    rem_out = (un21 << 32u) + un0 - q0 * v;
    return (q1 << 32u) | q0;
}

// Portable 64-bit integer emulation of x86-64 80-bit long double (64-bit significand)
// division: round |sum| to 64-bit significand RNE -> 64-bit significand divide RNE ->
// 53-bit IEEE-754 binary64 RNE. Matches DuckDB 1.3.0 AVG(BIGINT/HUGEINT) 0-ULP bit-for-bit.
TENZZA_HD inline double DivI128ByU64ScaleToDoubleExact(
    SignedI128 sum, uint64_t cnt, uint64_t scale_bits) {
    if (cnt == 0ULL || (sum.hi == 0LL && sum.lo == 0ULL)) return 0.0;

    const bool neg = (sum.hi < 0LL);
    uint64_t lo = sum.lo;
    uint64_t hi = static_cast<uint64_t>(sum.hi);
    if (neg) {
        lo = 0ULL - lo;
        hi = ~hi + static_cast<uint64_t>(lo == 0ULL);
    }

    // Step 1: Round |sum| (128-bit) to 64-bit significand RNE (Hugeint::Cast<long double>).
    const int n_msb = (hi != 0ULL) ? (127 - ClzU64Portable(hi)) : (63 - ClzU64Portable(lo));
    uint64_t m64 = lo;
    int shift_sum = 0;
    if (n_msb >= 64) {
        const uint32_t drop = static_cast<uint32_t>(n_msb - 63);
        shift_sum = static_cast<int>(drop);
        uint64_t q = 0ULL;
        uint64_t half = 0ULL;
        bool sticky = false;
        if (drop == 64u) {
            q = hi;
            half = (lo >> 63u) & 1ULL;
            sticky = (lo & 0x7FFFFFFFFFFFFFFFULL) != 0ULL;
        } else {
            q = (hi << (64u - drop)) | (lo >> drop);
            half = (lo >> (drop - 1u)) & 1ULL;
            sticky = (drop > 1u) && ((lo & ((1ULL << (drop - 1u)) - 1ULL)) != 0ULL);
        }
        if (half != 0ULL && (sticky || ((q & 1ULL) != 0ULL))) {
            ++q;
            if (q == 0ULL) {
                q = 1ULL << 63u;
                ++shift_sum;
            }
        }
        m64 = q;
    }

    // Step 2: Divide 64-bit significand m64 by 64-bit cnt with 64-bit significand RNE.
    const int m_msb = 63 - ClzU64Portable(m64);
    int d_msb = 63 - ClzU64Portable(cnt);
    const uint64_t m_norm = m64 << static_cast<uint32_t>(63 - m_msb);
    uint64_t d_norm = cnt << static_cast<uint32_t>(63 - d_msb);
    if (scale_bits != 0x3FF0000000000000ULL) {
        constexpr uint64_t half = 1ULL << 63u;
        const uint64_t factor = half | (scale_bits << 11u);
        uint64_t tail, mantissa;
        MulU64Wide(d_norm, factor, tail, mantissa);
        d_msb += static_cast<int>(scale_bits >> 52u) - 1023;
        if (mantissa & half) {
            ++d_msb;
        } else {
            mantissa = (mantissa << 1u) | (tail >> 63u);
            tail <<= 1u;
        }
        if (tail > half || (tail == half && (mantissa & 1ULL))) {
            if (++mantissa == 0ULL) {
                mantissa = half;
                ++d_msb;
            }
        }
        d_norm = mantissa;
    }
    int exp_q = (m_msb + shift_sum) - d_msb;

    uint64_t num_hi = 0ULL;
    uint64_t num_lo = 0ULL;
    if (m_norm >= d_norm) {
        num_hi = m_norm >> 1u;
        num_lo = m_norm << 63u;
    } else {
        num_hi = m_norm;
        num_lo = 0ULL;
        --exp_q;
    }

    uint64_t rem = 0ULL;
    uint64_t q64 = DivMod128By64Norm(num_hi, num_lo, d_norm, rem);
    const uint64_t rhs = d_norm - rem;
    if (rem > rhs || (rem == rhs && ((q64 & 1ULL) != 0ULL))) {
        ++q64;
        if (q64 == 0ULL) {
            q64 = 1ULL << 63u;
            ++exp_q;
        }
    }

    // Step 3: Round 64-bit extended significand to 53-bit IEEE-754 binary64 RNE.
    uint64_t sig53 = q64 >> 11u;
    const uint64_t rem11 = q64 & 0x7FFULL;
    if (rem11 > 0x400ULL || (rem11 == 0x400ULL && ((sig53 & 1ULL) != 0ULL))) {
        ++sig53;
        if (sig53 >= (1ULL << 53u)) {
            sig53 >>= 1u;
            ++exp_q;
        }
    }

    const int biased = exp_q + 1023;
    const uint64_t sign_bits = neg ? (1ULL << 63u) : 0ULL;
    if (biased >= 2047) {
        return BitsToDouble(sign_bits | 0x7FF0000000000000ULL);
    }
    if (biased <= 0) {
        const int rshift = 1 - biased;
        if (rshift >= 54) return BitsToDouble(sign_bits);
        return BitsToDouble(sign_bits | (sig53 >> static_cast<uint32_t>(rshift)));
    }
    const uint64_t bits =
        sign_bits | (static_cast<uint64_t>(biased) << 52u) | (sig53 & 0x000FFFFFFFFFFFFFULL);
    return BitsToDouble(bits);
}

} // namespace tenzza::common::semantics

namespace tenzza::agg {

using tenzza::common::semantics::ClzU64Portable;
using tenzza::common::semantics::DivMod128By64Norm;
using tenzza::common::semantics::DivI128ByU64ScaleToDoubleExact;

// Defined in tenzza::agg to satisfy the forward declaration in agg_local_combiner.hpp
// and re-exported into tenzza::common::semantics with zero ADL ambiguity.
TENZZA_HD inline double DivI128ByU64ToDoubleExact(
    tenzza::common::semantics::SignedI128 sum, uint64_t cnt) {
    return tenzza::common::semantics::DivI128ByU64ScaleToDoubleExact(
        sum, cnt, 0x3FF0000000000000ULL);
}

} // namespace tenzza::agg

namespace tenzza::common::semantics {

using tenzza::agg::DivI128ByU64ToDoubleExact;

} // namespace tenzza::common::semantics

#endif // TENZZA_COMMON_SEMANTICS_EXACT_AVG_HPP
