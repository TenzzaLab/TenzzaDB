// SPDX-License-Identifier: Apache-2.0
// Backend-agnostic host/device qualifier macros and portable 64-bit math intrinsics.
// Pure C++20 on host (zero CUDA/HIP/Metal runtime headers); maps cleanly onto nvcc/hipcc.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_HD __host__ __device__
#define TENZZA_DEV __device__
#define TENZZA_FORCEINLINE __forceinline__
#define TENZZA_DEV_CONST static __device__ __constant__ const
#else
#define TENZZA_HD
#define TENZZA_DEV
#define TENZZA_FORCEINLINE inline
#define TENZZA_DEV_CONST inline constexpr
#endif

#ifndef TENZZA_SEM_HD
#define TENZZA_SEM_HD TENZZA_HD
#endif
#ifndef TENZZA_SEM_DEV
#define TENZZA_SEM_DEV TENZZA_DEV
#endif
#ifndef TENZZA_SEM_INLINE
#define TENZZA_SEM_INLINE TENZZA_FORCEINLINE
#endif

namespace tenzza::common::port {

// High 64 bits of unsigned 64x64 -> 128-bit product.
TENZZA_HD TENZZA_FORCEINLINE uint64_t Umul64Hi(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __umul64hi(a, b);
#elif defined(__SIZEOF_INT128__)
    __extension__ const unsigned __int128 p =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return static_cast<uint64_t>(p >> 64u);
#else
    const uint64_t a0 = a & 0xFFFFFFFFULL;
    const uint64_t a1 = a >> 32u;
    const uint64_t b0 = b & 0xFFFFFFFFULL;
    const uint64_t b1 = b >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    return p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
#endif
}

// High 64 bits of signed 64x64 -> 128-bit product.
TENZZA_HD TENZZA_FORCEINLINE int64_t Smul64Hi(int64_t a, int64_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<int64_t>(__mul64hi(static_cast<long long>(a), static_cast<long long>(b)));
#elif defined(__SIZEOF_INT128__)
    __extension__ const __int128 p = static_cast<__int128>(a) * static_cast<__int128>(b);
    return static_cast<int64_t>(p >> 64);
#else
    uint64_t hi = Umul64Hi(static_cast<uint64_t>(a), static_cast<uint64_t>(b));
    if (a < 0) hi -= static_cast<uint64_t>(b);
    if (b < 0) hi -= static_cast<uint64_t>(a);
    return static_cast<int64_t>(hi);
#endif
}

} // namespace tenzza::common::port

namespace tenzza::common {
using port::Smul64Hi;
using port::Umul64Hi;
} // namespace tenzza::common
