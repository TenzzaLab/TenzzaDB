// SPDX-License-Identifier: Apache-2.0
// Tuple hash continuation and nested sequence changes are licensed under LicenseRef-MITNAR-1.0.
// General Multi-Arg HASH (ALL types matching DuckDB 1.3.0), SHA256, MD5_NUMBER,
// HEX/TO_HEX, UNHEX/FROM_HEX, BASE64/FROM_BASE64, BIN/TO_BINARY, URL_ENCODE/DECODE,
// and DECODE (UTF-8 validation) GPU kernels (CUDA & AMD ROCm HIP portable).
#pragma once

#include "common/hash_and_keys/hash_primitives.hpp"
#include "common/hash_and_keys/hash_chain.hpp"
#include "runtime/cancellation.hpp"
#include "tenzza_version.h"
#include "common/semantics/duckdb_semantics.hpp"
#include "string/string_extended_ops_common.hpp"
#define TENZZA_DICT_TRANSFORMS_CORE_ONLY 1
#include "string/string_dict_transforms.hpp"
#undef TENZZA_DICT_TRANSFORMS_CORE_ONLY

namespace tenzza::string::ext {
namespace r7_hash_enc {

constexpr uint64_t kNullHashConst = tenzza::common::hash::kDuckDbNullHash;
constexpr uint32_t kHashMaxArgs = tenzza::common::hash::kTupleHashInputs;

// Tag byte per argument in h_sep_or_null for TENZZA_STR_DYN_HASH_MULTI:
//   0 = native scalar (I8..U64, BOOL, F32, F64, I128 HUGEINT/UUID)
//   1 = VARCHAR or BLOB (supports Flat / StoreRef / FSST / Dict)
//   2 = BIASED_U128 (UHUGEINT stored with hi ^ (1ULL<<63))
//   3 = INTERVAL (TenzzaI128 packed months/days/micros)
//   4 = SQLNULL
//   5 = DECIMAL physical I16 (stored widened as I64)
//   6 = DECIMAL physical I32 (stored widened as I64)
struct HashArgDev {
    ExtStrInputDev str{};
    tenzza::common::hash::SequenceHashes sequence{};
    const void *d_data = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    uint64_t row_count = 0ULL;
    uint8_t dtype = 0u;
    uint8_t tag = 0u;
    uint8_t const_null = 0u;
    uint8_t _pad[5]{};
};

__device__ __forceinline__ uint64_t HashBytesSpanDev(const ExtStrRowRawOrFsst &sp) {
    if (!sp.is_fsst) {
        return tenzza::common::hash::DuckDbHashBytes64(sp.ptr, sp.len);
    }
    const uint64_t len = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
    uint64_t h = 0xe17a1465ULL ^ (len * 0xc6a4a7935bd1e995ULL);
    ExtFsstCursor cur{};
    uint64_t acc = 0ULL;
    uint32_t shift = 0u;
    uint8_t b = 0u;
    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
        acc |= static_cast<uint64_t>(b) << shift;
        shift += 8u;
        if (shift == 64u) {
            h ^= acc;
            h *= 0xd6e8feb86659fd93ULL;
            acc = 0ULL;
            shift = 0u;
        }
    }
    if (shift > 0u) {
        h ^= acc;
        h *= 0xd6e8feb86659fd93ULL;
    }
    return tenzza::common::hash::MurmurHash64(h);
}

__device__ __forceinline__ uint64_t HashOneArgDev(const HashArgDev &arg, uint64_t row) {
    if (arg.tag == 4u || arg.const_null != 0u || arg.row_count == 0ULL) return kNullHashConst;
    if (arg.tag == 1u) {
        ExtStrRowRawOrFsst sp{};
        if (!ReadExtStrRowSpanCachedDev(arg.str, row, nullptr, sp)) return kNullHashConst;
        return HashBytesSpanDev(sp);
    }
    const uint64_t r = (arg.row_count == 1ULL) ? 0ULL : row;
    if (!tenzza::runtime::prim::BitmaskRowValid(arg.d_valid_bits, r)) return kNullHashConst;
    if (arg.tag == tenzza::common::hash::kTupleHashPrefix) return static_cast<const uint64_t *>(arg.d_data)[r];
    if (arg.tag == 5u) {
        const int16_t v = static_cast<int16_t>(static_cast<const int64_t *>(arg.d_data)[r]);
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }
    if (arg.tag == 6u) {
        const int32_t v = static_cast<int32_t>(static_cast<const int64_t *>(arg.d_data)[r]);
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }
    if (arg.tag == 2u) {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(arg.d_data)[r];
        const uint64_t hi = static_cast<uint64_t>(v.hi) ^ (1ULL << 63u);
        return tenzza::common::hash::MurmurHash64(v.lo) ^ tenzza::common::hash::MurmurHash64(hi);
    }
    if (arg.tag == 3u) {
        const TenzzaI128 bits = static_cast<const TenzzaI128 *>(arg.d_data)[r];
        const int64_t upper = static_cast<int64_t>(static_cast<uint64_t>(bits.hi) >> 32u);
        int64_t months = bits.hi < 0 ? (upper - 4294967296LL) : upper;
        int64_t days = static_cast<int64_t>(static_cast<uint32_t>(bits.hi)) - 2147483648LL;
        int64_t micros = static_cast<int64_t>(bits.lo ^ (1ULL << 63u));
        const int64_t extra_days = micros / 86400000000LL;
        micros -= extra_days * 86400000000LL;
        days += extra_days;
        const int64_t extra_months = days / 30LL;
        days -= extra_months * 30LL;
        months += extra_months;
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(days)) ^
               tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(months)) ^
               tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(micros));
    }
    switch (arg.dtype) {
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_I8: {
        const int8_t v = static_cast<const int8_t *>(arg.d_data)[r];
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }
    case TENZZA_DTYPE_I16: {
        const int16_t v = static_cast<const int16_t *>(arg.d_data)[r];
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }
    case TENZZA_DTYPE_I32: {
        const int32_t v = static_cast<const int32_t *>(arg.d_data)[r];
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }
    case TENZZA_DTYPE_I64:
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<const int64_t *>(arg.d_data)[r]));
    case TENZZA_DTYPE_U8:
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<const uint8_t *>(arg.d_data)[r]));
    case TENZZA_DTYPE_U16:
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<const uint16_t *>(arg.d_data)[r]));
    case TENZZA_DTYPE_U32:
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(static_cast<const uint32_t *>(arg.d_data)[r]));
    case TENZZA_DTYPE_U64:
        return tenzza::common::hash::MurmurHash64(static_cast<const uint64_t *>(arg.d_data)[r]);
    case TENZZA_DTYPE_F32: {
        const uint32_t raw_bits = static_cast<const uint32_t *>(arg.d_data)[r];
        const uint32_t bits = tenzza::common::semantics::FloatToBits(
            tenzza::common::semantics::CanonicalizeF32(
                tenzza::common::semantics::BitsToFloat(raw_bits)));
        return tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(bits));
    }
    case TENZZA_DTYPE_F64: {
        const uint64_t raw_bits = static_cast<const uint64_t *>(arg.d_data)[r];
        const uint64_t bits = tenzza::common::semantics::DoubleToBits(
            tenzza::common::semantics::CanonicalizeF64(
                tenzza::common::semantics::BitsToDouble(raw_bits)));
        return tenzza::common::hash::MurmurHash64(bits);
    }
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(arg.d_data)[r];
        return tenzza::common::hash::MurmurHash64(v.lo) ^ tenzza::common::hash::MurmurHash64(static_cast<uint64_t>(v.hi));
    }
    default:
        return kNullHashConst;
    }
}

struct HashCancelled {
    const volatile uint32_t *flag;
    __device__ bool operator()() const { return tenzza::runtime::DeviceCancelFlagTripped(flag); }
};

__global__ void MultiArgHashKernel(const HashArgDev *__restrict__ args, uint32_t num_args,
                                   const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
                                   uint64_t *__restrict__ dst_u64, uint32_t *invalid, HashCancelled cancelled) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_filter_bits != nullptr &&
            !tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row)) {
            dst_u64[row] = 0ULL;
            continue;
        }
        uint64_t h = 0;
        for (uint32_t k = 0; k < num_args; ++k) {
            const auto &arg = args[k];
            if (arg.tag == tenzza::common::hash::kTupleHashSequence) {
                if (!arg.sequence.Fold(arg.row_count == 1u ? 0u : row, !k, h, cancelled)) {
                    atomicOr(invalid, 1u);
                    return;
                }
            } else {
                const uint64_t value = HashOneArgDev(arg, row);
                h = k ? tenzza::common::hash::DuckDbCombineHash64(h, value) : value;
            }
        }
        dst_u64[row] = h;
    }
}

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (streaming raw + FSST) & RFC 1321 MD5_NUMBER
// ---------------------------------------------------------------------------

static __device__ __constant__ const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

struct Sha256Dev {
    uint32_t st[8];
    uint8_t blk[64];
    uint32_t filled;
    uint64_t total_len;

    __device__ __forceinline__ static uint32_t RotR(uint32_t x, uint32_t s) {
        return (x >> s) | (x << (32u - s));
    }

    __device__ __forceinline__ void Init() {
        st[0] = 0x6a09e667u; st[1] = 0xbb67ae85u; st[2] = 0x3c6ef372u; st[3] = 0xa54ff53au;
        st[4] = 0x510e527fu; st[5] = 0x9b05688cu; st[6] = 0x1f83d9abu; st[7] = 0x5be0cd19u;
        filled = 0u;
        total_len = 0ULL;
    }

    __device__ __forceinline__ void Transform(const uint8_t *b) {
        uint32_t w[64];
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t o = i << 2u;
            w[i] = (static_cast<uint32_t>(b[o]) << 24u) |
                   (static_cast<uint32_t>(b[o + 1u]) << 16u) |
                   (static_cast<uint32_t>(b[o + 2u]) << 8u) |
                   static_cast<uint32_t>(b[o + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = RotR(w[i - 15u], 7u) ^ RotR(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = RotR(w[i - 2u], 17u) ^ RotR(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = st[0], bv = st[1], c = st[2], d = st[3];
        uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
        for (uint32_t i = 0u; i < 64u; ++i) {
            const uint32_t S1 = RotR(e, 6u) ^ RotR(e, 11u) ^ RotR(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = RotR(a, 2u) ^ RotR(a, 13u) ^ RotR(a, 22u);
            const uint32_t maj = (a & bv) ^ (a & c) ^ (bv & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = bv; bv = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bv; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }

    __device__ __forceinline__ void UpdateByte(uint8_t v) {
        blk[filled++] = v;
        ++total_len;
        if (filled == 64u) { Transform(blk); filled = 0u; }
    }

    __device__ __forceinline__ void UpdateSpan(const ExtStrRowRawOrFsst &sp) {
        if (!sp.is_fsst) {
            for (uint32_t i = 0u; i < sp.len; ++i) UpdateByte(sp.ptr[i]);
        } else {
            ExtFsstCursor cur{};
            uint8_t b = 0u;
            while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) UpdateByte(b);
        }
    }

    __device__ __forceinline__ void FinishWords8(uint32_t out8[8]) {
        const uint64_t bit_len = total_len << 3u;
        blk[filled++] = 0x80u;
        if (filled > 56u) {
            while (filled < 64u) blk[filled++] = 0u;
            Transform(blk);
            filled = 0u;
        }
        while (filled < 56u) blk[filled++] = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            blk[56u + i] = static_cast<uint8_t>((bit_len >> ((7u - i) << 3u)) & 0xFFu);
        }
        Transform(blk);
        for (uint32_t w = 0u; w < 8u; ++w) out8[w] = st[w];
    }

    __device__ __forceinline__ void FinishHex64(uint8_t *out64) {
        uint32_t dig[8];
        FinishWords8(dig);
        static constexpr char kHex[17] = "0123456789abcdef";
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t v = dig[w];
            for (uint32_t i = 0u; i < 8u; ++i) {
                out64[(w << 3u) + i] = static_cast<uint8_t>(kHex[(v >> ((7u - i) << 2u)) & 0xFu]);
            }
        }
    }
};

static __device__ __constant__ const uint32_t kMd5K[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
    0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
    0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
    0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
    0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
    0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u
};
static __device__ __constant__ const uint8_t kMd5S[16] = {
    7u, 12u, 17u, 22u, 5u, 9u, 14u, 20u, 4u, 11u, 16u, 23u, 6u, 10u, 15u, 21u
};

struct Md5NumDev {
    uint32_t st[4];
    uint8_t blk[64];
    uint32_t filled;
    uint64_t total_len;

    __device__ __forceinline__ static uint32_t RotL(uint32_t x, uint32_t s) {
        return (x << s) | (x >> (32u - s));
    }

    __device__ __forceinline__ void Init() {
        st[0] = 0x67452301u; st[1] = 0xefcdab89u; st[2] = 0x98badcfeu; st[3] = 0x10325476u;
        filled = 0u; total_len = 0ULL;
    }

    __device__ __forceinline__ void Transform(const uint8_t *b64) {
        uint32_t m[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t o = i << 2u;
            m[i] = static_cast<uint32_t>(b64[o]) | (static_cast<uint32_t>(b64[o + 1u]) << 8u) |
                   (static_cast<uint32_t>(b64[o + 2u]) << 16u) | (static_cast<uint32_t>(b64[o + 3u]) << 24u);
        }
        uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t f, g;
            if (i < 16u) { f = d ^ (b & (c ^ d)); g = i; }
            else if (i < 32u) { f = c ^ (d & (b ^ c)); g = (5u * i + 1u) & 15u; }
            else if (i < 48u) { f = b ^ c ^ d; g = (3u * i + 5u) & 15u; }
            else { f = c ^ (b | ~d); g = (7u * i) & 15u; }
            const uint32_t nxt = b + RotL(a + f + kMd5K[i] + m[g], kMd5S[((i >> 4u) << 2u) | (i & 3u)]);
            a = d; d = c; c = b; b = nxt;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    }

    __device__ __forceinline__ void UpdateByte(uint8_t v) {
        blk[filled++] = v;
        ++total_len;
        if (filled == 64u) { Transform(blk); filled = 0u; }
    }

    __device__ __forceinline__ void Finish(uint64_t &lo_le_out, uint64_t &hi_le_out) {
        const uint64_t bits = total_len << 3u;
        blk[filled++] = 0x80u;
        if (filled > 56u) {
            while (filled < 64u) blk[filled++] = 0u;
            Transform(blk);
            filled = 0u;
        }
        while (filled < 56u) blk[filled++] = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) blk[56u + i] = static_cast<uint8_t>((bits >> (i << 3u)) & 0xFFu);
        Transform(blk);
        // DuckDB md5_number: digest[0..7] LE = lower64 of uhugeint (also md5_number_upper!),
        // digest[8..15] LE = upper64 of uhugeint (also md5_number_lower!).
        lo_le_out = static_cast<uint64_t>(st[0]) | (static_cast<uint64_t>(st[1]) << 32u);
        hi_le_out = static_cast<uint64_t>(st[2]) | (static_cast<uint64_t>(st[3]) << 32u);
    }
};

__global__ void Sha256MeasureKernel(ExtStrInputDev src, const uint64_t *__restrict__ d_filter_bits,
                                    uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                    uint32_t *__restrict__ dst_offsets,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags,
                                    unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                out_len = 64u;
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void DictSha256MeasureKernel(DictPushdownDev dp,
                                        const uint64_t *__restrict__ d_filter_bits,
                                        uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                        uint32_t *__restrict__ dst_offsets,
                                        uint64_t *__restrict__ dst_valid,
                                        uint32_t *__restrict__ d_flags,
                                        unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            uint32_t eid = 0u;
            if (!active || !LookupRowDictEntryDev(dp, row, &s_cache, eid)) {
                l_null = 1u;
            } else {
                vf = 1u;
                out_len = 64u;
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void DictSha256EvalChunkKernel(DictPushdownDev dp, uint32_t e_lo, uint32_t e_cnt,
                                          uint32_t *__restrict__ d_digests) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_seg_uniform;
    __shared__ uint32_t s_seg_base;
    __shared__ VarcharNativeSegDesc s_seg_desc;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint32_t tid = threadIdx.x;
    const bool check_fsst = (dp.is_global_dict == 0u && dp.has_dict_fsst != 0u);
    const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t br = blockIdx.x * kBlockThreads; br < e_cnt; br += stride) {
        const uint32_t base_eid = e_lo + br;
        if (check_fsst) {
            __syncthreads();
            if (tid == 0u) {
                uint32_t lo = 0u, hi = nsegs;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (dp.d_seg_entry_base[mid] <= base_eid) lo = mid;
                    else hi = mid;
                }
                const uint32_t bend = (br + kBlockThreads < e_cnt) ? (e_lo + br + kBlockThreads)
                                                                   : (e_lo + e_cnt);
                const VarcharNativeSegDesc seg = dp.d_segs[dp.seg_lo + lo];
                if (bend <= dp.d_seg_entry_base[lo + 1u] &&
                    tenzza::storage::IsDictFsstSeg(seg) && seg.has_symtable) {
                    s_seg_uniform = 1u;
                    s_seg_base = dp.d_seg_entry_base[lo];
                    s_seg_desc = seg;
                } else {
                    s_seg_uniform = 0u;
                }
            }
            __syncthreads();
            if (s_seg_uniform != 0u) {
                s_fsst.Load(dp.d_fsst_syms, dp.d_fsst_slens, s_seg_desc.fsst_seg_id,
                            loaded_fsst_seg);
            }
        }
        const uint32_t rel = br + tid;
        if (rel < e_cnt) {
            const uint32_t eid = e_lo + rel;
            ExtStrRowRawOrFsst sp{};
            bool has_val = false;
            if (check_fsst && s_seg_uniform != 0u) {
                const uint32_t code = eid - s_seg_base;
                const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
                    s_seg_desc, nullptr, dp.d_idx, dp.d_bytes, dp.d_local_weights, nullptr,
                    dp.d_fsst_syms, dp.d_fsst_slens);
                if (!sv.IsNullCode(code) && !sv.IsUnreferenced(code)) {
                    const auto rsp = sv.ReadEntryRaw(code);
                    if (!rsp.is_null) {
                        sp.ptr = rsp.ptr;
                        sp.len = rsp.len;
                        if (rsp.is_fsst != 0u) {
                            sp.is_fsst = 1u;
                            sp.fsst_syms = s_fsst.sym;
                            sp.fsst_slens = s_fsst.slen;
                        }
                        has_val = true;
                    }
                }
            } else {
                has_val = ReadDictEntrySpanDev(dp, eid, sp);
            }
            uint32_t *dst8 = d_digests + static_cast<uint64_t>(rel) * 8ULL;
            if (has_val) {
                Sha256Dev ctx{};
                ctx.Init();
                ctx.UpdateSpan(sp);
                ctx.FinishWords8(dst8);
            } else {
                for (uint32_t w = 0u; w < 8u; ++w) dst8[w] = 0u;
            }
        }
    }
}

__global__ void DictSha256BroadcastChunkKernel(DictPushdownDev dp, uint32_t e_lo, uint32_t e_hi,
                                               const uint32_t *__restrict__ d_digests,
                                               const uint32_t *__restrict__ dst_offsets,
                                               const uint32_t *__restrict__ d_row_len,
                                               uint64_t row_count,
                                               uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_cache;
    static constexpr char kHex[17] = "0123456789abcdef";
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] == 64u) {
            uint32_t eid = 0u;
            if (LookupRowDictEntryDev(dp, row, &s_cache, eid) && eid >= e_lo && eid < e_hi) {
                const uint32_t *dig = d_digests + static_cast<uint64_t>(eid - e_lo) * 8ULL;
                uint8_t *out64 = dst_chars + dst_offsets[row];
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t v = dig[w];
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        out64[(w << 3u) + i] =
                            static_cast<uint8_t>(kHex[(v >> ((7u - i) << 2u)) & 0xFu]);
                    }
                }
            }
        }
    }
}

__global__ void Sha256WriteKernel(ExtStrInputDev src, const uint32_t *__restrict__ dst_offsets,
                                  const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                  uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] == 64u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                Sha256Dev ctx{};
                ctx.Init();
                ctx.UpdateSpan(sp);
                ctx.FinishHex64(dst_chars + dst_offsets[row]);
            }
        }
    }
}

struct Md5NumDictI128Op {
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, TenzzaI128 &out_v,
                                               uint8_t & /*err_m*/) const {
        Md5NumDev md5{};
        md5.Init();
        if (!sp.is_fsst) {
            for (uint32_t i = 0u; i < sp.len; ++i) md5.UpdateByte(sp.ptr[i]);
        } else {
            ExtFsstCursor cur{};
            uint8_t b = 0u;
            while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                md5.UpdateByte(b);
            }
        }
        uint64_t lo_le = 0ULL, hi_le = 0ULL;
        md5.Finish(lo_le, hi_le);
        out_v = TenzzaI128{lo_le, static_cast<int64_t>(hi_le ^ (1ULL << 63u))};
        return true;
    }
};

struct Md5NumDictU64Op {
    uint32_t submode;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, uint64_t &out_v,
                                               uint8_t & /*err_m*/) const {
        Md5NumDev md5{};
        md5.Init();
        if (!sp.is_fsst) {
            for (uint32_t i = 0u; i < sp.len; ++i) md5.UpdateByte(sp.ptr[i]);
        } else {
            ExtFsstCursor cur{};
            uint8_t b = 0u;
            while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                md5.UpdateByte(b);
            }
        }
        uint64_t lo_le = 0ULL, hi_le = 0ULL;
        md5.Finish(lo_le, hi_le);
        out_v = (submode == 1u) ? hi_le : lo_le;
        return true;
    }
};

__global__ void Md5NumberKernel(ExtStrInputDev src, uint32_t submode,
                                const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
                                void *__restrict__ dst_data, uint64_t *__restrict__ dst_valid,
                                uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
                if (submode == 0u) static_cast<TenzzaI128 *>(dst_data)[row] = TenzzaI128{0ULL, 0LL};
                else static_cast<uint64_t *>(dst_data)[row] = 0ULL;
            } else {
                vf = 1u;
                Md5NumDev md5{};
                md5.Init();
                if (!sp.is_fsst) {
                    for (uint32_t i = 0u; i < sp.len; ++i) md5.UpdateByte(sp.ptr[i]);
                } else {
                    ExtFsstCursor cur{};
                    uint8_t b = 0u;
                    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                        md5.UpdateByte(b);
                    }
                }
                uint64_t lo_le = 0ULL, hi_le = 0ULL;
                md5.Finish(lo_le, hi_le);
                if (submode == 0u) {
                    // Tenzza BIASED_U128 stores upper ^ (1ULL << 63).
                    static_cast<TenzzaI128 *>(dst_data)[row] =
                        TenzzaI128{lo_le, static_cast<int64_t>(hi_le ^ (1ULL << 63u))};
                } else if (submode == 1u) {
                    // DuckDB md5_number_lower returns digest[8..15] LE = hi_le!
                    static_cast<uint64_t *>(dst_data)[row] = hi_le;
                } else {
                    // DuckDB md5_number_upper returns digest[0..7] LE = lo_le!
                    static_cast<uint64_t *>(dst_data)[row] = lo_le;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
}

// ---------------------------------------------------------------------------
// HEX / UNHEX / BASE64 / FROM_BASE64 / BIN / URL_ENCODE / URL_DECODE / DECODE
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t HexNibDev(uint8_t c) {
    if (c >= '0' && c <= '9') return static_cast<int32_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<int32_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<int32_t>(c - 'A' + 10);
    return -1;
}

__device__ __forceinline__ int32_t Base64ValDev(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return static_cast<int32_t>(c - 'A');
    if (c >= 'a' && c <= 'z') return static_cast<int32_t>(c - 'a' + 26);
    if (c >= '0' && c <= '9') return static_cast<int32_t>(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

__device__ __forceinline__ bool IsUrlUnreservedDev(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '-' || c == '_' || c == '.' || c == '~';
}

__device__ __forceinline__ bool IsValidUtf8BytesDev(const uint8_t *p, uint32_t len) {
    uint32_t i = 0u;
    while (i < len) {
        const uint8_t b0 = p[i];
        if (b0 < 0x80u) { ++i; continue; }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len) return false;
            const uint8_t b1 = p[i + 1u], b2 = p[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) return false;
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len) return false;
            const uint8_t b1 = p[i + 1u], b2 = p[i + 2u], b3 = p[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 > 0x8Fu)) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

constexpr uint32_t kEncFlagInvalidUtf8Url = 8u;
constexpr uint32_t kEncFlagInvalidUtf8Decode = 16u;

__device__ __forceinline__ bool FeedUtf8ByteDev(uint8_t b, uint32_t &need, uint8_t &lead) {
    if (need == 0u) {
        if (b < 0x80u) return true;
        if (b >= 0xC2u && b <= 0xDFu) { need = 1u; lead = b; return true; }
        if (b >= 0xE0u && b <= 0xEFu) { need = 2u; lead = b; return true; }
        if (b >= 0xF0u && b <= 0xF4u) { need = 3u; lead = b; return true; }
        return false;
    }
    if ((b & 0xC0u) != 0x80u) return false;
    if (lead != 0u) {
        if (lead == 0xE0u && b < 0xA0u) return false;
        if (lead == 0xEDu && b >= 0xA0u) return false;
        if (lead == 0xF0u && b < 0x90u) return false;
        if (lead == 0xF4u && b >= 0x90u) return false;
        lead = 0u;
    }
    --need;
    return true;
}

__device__ __forceinline__ uint32_t MeasureEncodeRowDev(const uint8_t *p, uint32_t len, uint8_t mode,
                                                        uint32_t &out_len) {
    // Returns 0 on OK, or error flag bit (kDynFlagRangeErr / kEncFlagInvalidUtf8Url / kEncFlagInvalidUtf8Decode).
    out_len = 0u;
    if (mode == TENZZA_STR_DYN_HEX) {
        if (len > (kMaxU32 >> 1u)) return kDynFlagRangeErr;
        out_len = len << 1u;
        return 0u;
    }
    if (mode == TENZZA_STR_DYN_UNHEX) {
        for (uint32_t i = 0u; i < len; ++i) {
            if (HexNibDev(p[i]) < 0) return kDynFlagRangeErr;
        }
        out_len = (len + 1u) >> 1u;
        return 0u;
    }
    if (mode == TENZZA_STR_DYN_BASE64_ENC) {
        if (len == 0u) return 0u;
        const uint64_t enc = ((static_cast<uint64_t>(len) + 2ULL) / 3ULL) * 4ULL;
        if (enc > kMaxU32) return kDynFlagRangeErr;
        out_len = static_cast<uint32_t>(enc);
        return 0u;
    }
    if (mode == TENZZA_STR_DYN_BASE64_DEC) {
        if (len == 0u) return 0u;
        if ((len & 3u) != 0u) return kDynFlagRangeErr;
        uint32_t pad = 0u;
        if (p[len - 1u] == '=') ++pad;
        if (len >= 2u && p[len - 2u] == '=') ++pad;
        for (uint32_t i = 0u; i < len - pad; ++i) {
            if (Base64ValDev(p[i]) < 0) return kDynFlagRangeErr;
        }
        out_len = (len >> 2u) * 3u - pad;
        return 0u;
    }
    if (mode == TENZZA_STR_DYN_URL_ENCODE) {
        uint64_t n = 0ULL;
        for (uint32_t i = 0u; i < len; ++i) n += IsUrlUnreservedDev(p[i]) ? 1ULL : 3ULL;
        if (n > kMaxU32) return kDynFlagRangeErr;
        out_len = static_cast<uint32_t>(n);
        return 0u;
    }
    if (mode == TENZZA_STR_DYN_URL_DECODE) {
        // DuckDB 1.3.0 url_decode: incomplete/non-hex '%' passes through verbatim; decoded output
        // must be valid UTF-8 (else InvalidInputException "decoded value is invalid UTF8").
        uint32_t n = 0u;
        uint32_t utf8_need = 0u;
        uint8_t utf8_lead = 0u;
        for (uint32_t i = 0u; i < len; ++i) {
            uint8_t db = p[i];
            if (db == '%' && i + 2u < len) {
                const int32_t hi = HexNibDev(p[i + 1u]);
                const int32_t lo = HexNibDev(p[i + 2u]);
                if (hi >= 0 && lo >= 0) {
                    db = static_cast<uint8_t>((hi << 4) | lo);
                    i += 2u;
                }
            }
            if (!FeedUtf8ByteDev(db, utf8_need, utf8_lead)) return kEncFlagInvalidUtf8Url;
            ++n;
        }
        if (utf8_need != 0u) return kEncFlagInvalidUtf8Url;
        out_len = n;
        return 0u;
    }
    if (mode == TENZZA_STR_DYN_DECODE_UTF8) {
        if (!IsValidUtf8BytesDev(p, len)) return kEncFlagInvalidUtf8Decode;
        out_len = len;
        return 0u;
    }
    return kDynFlagRangeErr;
}

__device__ __forceinline__ void WriteEncodeRowDev(const uint8_t *p, uint32_t len, uint8_t mode,
                                                  uint8_t *dst) {
    static constexpr char kHexUp[17] = "0123456789ABCDEF";
    static constexpr char kB64[65] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (mode == TENZZA_STR_DYN_HEX) {
        for (uint32_t i = 0u; i < len; ++i) {
            dst[i << 1u] = static_cast<uint8_t>(kHexUp[p[i] >> 4u]);
            dst[(i << 1u) | 1u] = static_cast<uint8_t>(kHexUp[p[i] & 0x0Fu]);
        }
        return;
    }
    if (mode == TENZZA_STR_DYN_UNHEX) {
        uint32_t pos = 0u, o = 0u;
        if ((len & 1u) != 0u) {
            dst[o++] = static_cast<uint8_t>(HexNibDev(p[0]));
            pos = 1u;
        }
        for (; pos < len; pos += 2u) {
            dst[o++] = static_cast<uint8_t>((HexNibDev(p[pos]) << 4) | HexNibDev(p[pos + 1u]));
        }
        return;
    }
    if (mode == TENZZA_STR_DYN_BASE64_ENC) {
        uint32_t i = 0u, o = 0u;
        for (; i + 3u <= len; i += 3u) {
            const uint32_t v = (static_cast<uint32_t>(p[i]) << 16u) |
                               (static_cast<uint32_t>(p[i + 1u]) << 8u) |
                               static_cast<uint32_t>(p[i + 2u]);
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 18u) & 63u]);
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 12u) & 63u]);
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 6u) & 63u]);
            dst[o++] = static_cast<uint8_t>(kB64[v & 63u]);
        }
        const uint32_t rem = len - i;
        if (rem == 1u) {
            const uint32_t v = static_cast<uint32_t>(p[i]) << 16u;
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 18u) & 63u]);
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 12u) & 63u]);
            dst[o++] = '=';
            dst[o++] = '=';
        } else if (rem == 2u) {
            const uint32_t v = (static_cast<uint32_t>(p[i]) << 16u) |
                               (static_cast<uint32_t>(p[i + 1u]) << 8u);
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 18u) & 63u]);
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 12u) & 63u]);
            dst[o++] = static_cast<uint8_t>(kB64[(v >> 6u) & 63u]);
            dst[o++] = '=';
        }
        return;
    }
    if (mode == TENZZA_STR_DYN_BASE64_DEC) {
        uint32_t o = 0u;
        for (uint32_t i = 0u; i < len; i += 4u) {
            const uint32_t a = static_cast<uint32_t>(Base64ValDev(p[i]));
            const uint32_t b = static_cast<uint32_t>(Base64ValDev(p[i + 1u]));
            dst[o++] = static_cast<uint8_t>((a << 2u) | (b >> 4u));
            if (p[i + 2u] != '=') {
                const uint32_t c = static_cast<uint32_t>(Base64ValDev(p[i + 2u]));
                dst[o++] = static_cast<uint8_t>(((b & 15u) << 4u) | (c >> 2u));
                if (p[i + 3u] != '=') {
                    const uint32_t d = static_cast<uint32_t>(Base64ValDev(p[i + 3u]));
                    dst[o++] = static_cast<uint8_t>(((c & 3u) << 6u) | d);
                }
            }
        }
        return;
    }
    if (mode == TENZZA_STR_DYN_URL_ENCODE) {
        uint32_t o = 0u;
        for (uint32_t i = 0u; i < len; ++i) {
            const uint8_t c = p[i];
            if (IsUrlUnreservedDev(c)) {
                dst[o++] = c;
            } else {
                dst[o++] = '%';
                dst[o++] = static_cast<uint8_t>(kHexUp[c >> 4u]);
                dst[o++] = static_cast<uint8_t>(kHexUp[c & 0x0Fu]);
            }
        }
        return;
    }
    if (mode == TENZZA_STR_DYN_URL_DECODE) {
        uint32_t o = 0u;
        for (uint32_t i = 0u; i < len; ++i) {
            if (p[i] == '%' && i + 2u < len) {
                const int32_t hi = HexNibDev(p[i + 1u]);
                const int32_t lo = HexNibDev(p[i + 2u]);
                if (hi >= 0 && lo >= 0) {
                    dst[o++] = static_cast<uint8_t>((hi << 4) | lo);
                    i += 2u;
                    continue;
                }
            }
            dst[o++] = p[i];
        }
        return;
    }
    if (mode == TENZZA_STR_DYN_DECODE_UTF8) {
        for (uint32_t i = 0u; i < len; ++i) dst[i] = p[i];
    }
}

template <bool SrcFsst>
__global__ void StringEncodeMeasureKernel(ExtStrInputDev src, uint8_t mode,
                                          const uint64_t *__restrict__ d_filter_bits,
                                          uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                } else {
                    const uint32_t merr = MeasureEncodeRowDev(ptr, slen, mode, out_len);
                    if (merr != 0u) l_err |= merr;
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void StringEncodeWriteKernel(ExtStrInputDev src, uint8_t mode,
                                        const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                        uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                            SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    WriteEncodeRowDev(ptr, slen, mode, dst_chars + dst_offsets[row]);
                }
            }
        }
    }
}

// Integer TO_HEX / TO_BINARY (BIN) supporting I8..U64 + HUGEINT/UHUGEINT (TenzzaI128).
__device__ __forceinline__ void ReadInt128BitsDev(const void *d_data, uint8_t dtype,
                                                  uint8_t is_biased_u128, uint64_t r,
                                                  uint64_t &lo_out, uint64_t &hi_out,
                                                  bool &is_128_out) {
    hi_out = 0ULL;
    is_128_out = false;
    switch (dtype) {
    case TENZZA_DTYPE_I8:
        lo_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(d_data)[r]));
        return;
    case TENZZA_DTYPE_I16:
        lo_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(d_data)[r]));
        return;
    case TENZZA_DTYPE_I32:
        lo_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(d_data)[r]));
        return;
    case TENZZA_DTYPE_I64:
        lo_out = static_cast<uint64_t>(static_cast<const int64_t *>(d_data)[r]);
        return;
    case TENZZA_DTYPE_U8:
        lo_out = static_cast<uint64_t>(static_cast<const uint8_t *>(d_data)[r]);
        return;
    case TENZZA_DTYPE_U16:
        lo_out = static_cast<uint64_t>(static_cast<const uint16_t *>(d_data)[r]);
        return;
    case TENZZA_DTYPE_U32:
        lo_out = static_cast<uint64_t>(static_cast<const uint32_t *>(d_data)[r]);
        return;
    case TENZZA_DTYPE_U64:
        lo_out = static_cast<const uint64_t *>(d_data)[r];
        return;
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(d_data)[r];
        lo_out = v.lo;
        hi_out = static_cast<uint64_t>(v.hi) ^ (is_biased_u128 ? (1ULL << 63u) : 0ULL);
        is_128_out = true;
        return;
    }
    default:
        lo_out = 0ULL;
        return;
    }
}

__device__ __forceinline__ uint32_t FormatIntBaseDev(uint64_t lo, uint64_t hi, bool is_128,
                                                     uint32_t shift, uint8_t *dst) {
    static constexpr char kHexUp[17] = "0123456789ABCDEF";
    const uint32_t mask = (1u << shift) - 1u;
    if (lo == 0ULL && (!is_128 || hi == 0ULL)) {
        if (dst) dst[0] = '0';
        return 1u;
    }
    uint8_t tmp[128];
    uint32_t n = 0u;
    if (!is_128 || hi == 0ULL) {
        uint64_t x = lo;
        while (x != 0ULL) {
            tmp[n++] = static_cast<uint8_t>(kHexUp[x & mask]);
            x >>= shift;
        }
    } else {
        uint64_t x = lo;
        const uint32_t lo_digits = 64u / shift;
        for (uint32_t i = 0u; i < lo_digits; ++i) {
            tmp[n++] = static_cast<uint8_t>(kHexUp[x & mask]);
            x >>= shift;
        }
        uint64_t y = hi;
        while (y != 0ULL) {
            tmp[n++] = static_cast<uint8_t>(kHexUp[y & mask]);
            y >>= shift;
        }
    }
    if (dst) {
        for (uint32_t i = 0u; i < n; ++i) dst[i] = tmp[n - 1u - i];
    }
    return n;
}

__global__ void IntBaseMeasureKernel(const void *d_data, const uint64_t *d_valid, uint64_t src_rows,
                                     uint8_t dtype, uint8_t is_biased_u128, uint32_t shift,
                                     const uint64_t *d_filter_bits, uint64_t row_count,
                                     uint32_t *d_row_len, uint32_t *dst_offsets,
                                     uint64_t *dst_valid, uint32_t *d_flags,
                                     unsigned long long *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active || d_data == nullptr || !tenzza::runtime::prim::BitmaskRowValid(d_valid, sr)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint64_t lo = 0ULL, hi = 0ULL;
                bool is_128 = false;
                ReadInt128BitsDev(d_data, dtype, is_biased_u128, sr, lo, hi, is_128);
                out_len = FormatIntBaseDev(lo, hi, is_128, shift, nullptr);
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void IntBaseWriteKernel(const void *d_data, uint64_t src_rows, uint8_t dtype,
                                   uint8_t is_biased_u128, uint32_t shift,
                                   const uint32_t *dst_offsets, const uint32_t *d_row_len,
                                   uint64_t row_count, uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
        uint64_t lo = 0ULL, hi = 0ULL;
        bool is_128 = false;
        ReadInt128BitsDev(d_data, dtype, is_biased_u128, sr, lo, hi, is_128);
        (void)FormatIntBaseDev(lo, hi, is_128, shift, dst_chars + dst_offsets[row]);
    }
}

__global__ void ExtractUhugeintHalf64Kernel(const TenzzaI128 *__restrict__ d_in,
                                             const uint64_t *__restrict__ d_in_valid,
                                             uint64_t in_rows,
                                             const uint64_t *__restrict__ d_filter_bits,
                                             uint64_t row_count, bool extract_high,
                                             uint64_t *__restrict__ dst_u64,
                                             uint64_t *__restrict__ dst_valid,
                                             uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint64_t src_r = (in_rows == 1ULL) ? 0ULL : row;
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            const bool valid = active && (d_in != nullptr) &&
                               tenzza::runtime::prim::BitmaskRowValid(d_in_valid, src_r);
            if (!valid) {
                dst_u64[row] = 0ULL;
                l_null = 1u;
            } else {
                vf = 1u;
                const TenzzaI128 v = d_in[src_r];
                dst_u64[row] = extract_high ? (static_cast<uint64_t>(v.hi) ^ (1ULL << 63u)) : v.lo;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
}

inline int32_t EvalHashAndEncodeOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                        uint8_t mode, const char *h_sep_or_null, uint32_t sep_len,
                                        uint8_t sep_is_null, TenzzaColumnView *dst_out,
                                        int32_t device_id) {
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    // 1. General multi-arg HASH
    if (mode == TENZZA_STR_DYN_HASH_MULTI) {
        ResetOutView(dst_out, TENZZA_DTYPE_U64);
        if (op_in == 0u || op_in > kHashMaxArgs) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (h_sep_or_null != nullptr && sep_len < op_in) return TENZZA_STRING_ERR_INVALID_ARG;
        std::vector<std::shared_ptr<GpuColEntry>> pinned;
        std::vector<HashArgDev> h_args(op_in);
        bool any_zero = false, sequences = false;
        uint64_t nrows = has_fv ? fr : 0ULL;
        for (uint32_t i = 0u; i < op_in; ++i) {
            const uint8_t tag = (h_sep_or_null != nullptr)
                                    ? static_cast<uint8_t>(h_sep_or_null[i])
                                    : ((inputs[i].dtype == TENZZA_DTYPE_VARCHAR) ? 1u : 0u);
            if (tag == tenzza::common::hash::kTupleHashPrefix && (i || inputs[i].dtype != TENZZA_DTYPE_U64))
                return TENZZA_STRING_ERR_INVALID_ARG;
            h_args[i].tag = tag;
            h_args[i].dtype = static_cast<uint8_t>(inputs[i].dtype);
            h_args[i].row_count = inputs[i].row_count;
            if (inputs[i].row_count == 0ULL) any_zero = true;
            if (inputs[i].row_count > nrows) nrows = inputs[i].row_count;
            if (tag == tenzza::common::hash::kTupleHashSequence) {
                if (!h_args[i].sequence.Bind(inputs[i])) return TENZZA_STRING_ERR_INVALID_ARG;
                sequences = true;
            } else if (tag == 4u) {
                h_args[i].const_null = 1u;
            } else if (tag == 1u) {
                const int32_t rrc = ResolveStringInput(inputs[i], h_args[i].str, pinned);
                if (rrc != TENZZA_STRING_OK) return rrc;
            } else {
                if (inputs[i].storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
                if (inputs[i].row_count == 1ULL && inputs[i].has_nulls != 0u &&
                    !inputs[i].d_data && !inputs[i].d_valid_bits) {
                    h_args[i].const_null = 1u;
                } else {
                    if (inputs[i].row_count > 0ULL && !inputs[i].d_data) {
                        return TENZZA_STRING_ERR_INVALID_ARG;
                    }
                    h_args[i].d_data = inputs[i].d_data;
                    h_args[i].d_valid_bits = inputs[i].d_valid_bits;
                }
            }
        }
        if (any_zero || nrows == 0ULL) return TENZZA_STRING_OK;
        for (uint32_t i = 0u; i < op_in; ++i) {
            if (h_args[i].row_count != nrows && h_args[i].row_count != 1ULL) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
        }
        ScopedDeviceBuf b_data(device_id);
        if (!b_data.Alloc(nrows * sizeof(uint64_t))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        const size_t arg_bytes = AlignUp(op_in * sizeof(HashArgDev)) + (sequences ? kScratchAlign : 0u);
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, arg_bytes, device_id);
        if (!sc || !sc.Ensure(arg_bytes, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_args = ba.Alloc<HashArgDev>(op_in);
        if (!d_args) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        auto *invalid = sequences ? ba.Alloc<uint32_t>(1u) : nullptr;
        if (sequences && !invalid) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (sequences && HipFail(hipMemsetAsync(invalid, 0, sizeof(uint32_t), stream)))
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (HipFail(hipMemcpyAsync(d_args, h_args.data(), op_in * sizeof(HashArgDev),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        MultiArgHashKernel<<<GridBlocksFor(nrows), kBlockThreads, 0, stream>>>(
            d_args, op_in, d_fb, nrows, b_data.As<uint64_t>(), invalid,
            HashCancelled{sequences ? tenzza::runtime::GetActiveThreadCancelFlag() : nullptr});
        if (HipFail(hipGetLastError()) ||
            (sequences && HipFail(hipMemcpyAsync(sc.h_meta(), invalid, sizeof(uint32_t), hipMemcpyDeviceToHost, stream))) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (sequences) {
            if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
            uint32_t bad = 0;
            std::memcpy(&bad, sc.h_meta(), sizeof(bad));
            if (bad) return TENZZA_STRING_ERR_INVALID_ARG;
        }
        dst_out->d_data = b_data.Release();
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;

    // 2. Integer TO_HEX (mode == HEX && sep_len >= 1) or BIN / TO_BINARY
    if ((mode == TENZZA_STR_DYN_HEX && sep_len >= 1u) || mode == TENZZA_STR_DYN_BIN) {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        const TenzzaColumnView &in0 = inputs[0];
        if (in0.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
        uint64_t nrows = in0.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (in0.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;
        const uint32_t shift = (mode == TENZZA_STR_DYN_BIN) ? 1u : 4u;
        const uint8_t is_biased = ((mode == TENZZA_STR_DYN_HEX && sep_len == 2u) ||
                                   (mode == TENZZA_STR_DYN_BIN && sep_len == 2u)) ? 1u : 0u;
        const size_t scan_count = static_cast<size_t>(nrows);
        size_t temp_bytes = 0u;
        if (HipFail(tenzza::runtime::prim::InclusiveSum(
                nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        ScopedDeviceBuf b_offs(device_id), b_lens(device_id), b_valid(device_id), b_data(device_id);
        if (!b_offs.Alloc((nrows + 1ULL) * sizeof(uint32_t)) ||
            !b_lens.Alloc(nrows * sizeof(uint32_t)) ||
            !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
                            AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        if (!d_meta || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        IntBaseMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            in0.d_data, in0.d_valid_bits, in0.row_count, static_cast<uint8_t>(in0.dtype),
            is_biased, shift, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                    b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        if (total_bytes > 0ULL) {
            if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            guard.dirty = true;
            IntBaseWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                in0.d_data, in0.row_count, static_cast<uint8_t>(in0.dtype), is_biased, shift,
                b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            guard.dirty = false;
        }
        dst_out->d_data = b_data.Release();
        dst_out->d_offs = b_offs.As<uint32_t>(); b_offs.Release();
        dst_out->d_lens = b_lens.As<uint32_t>(); b_lens.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        dst_out->byte_count = total_bytes;
        return TENZZA_STRING_OK;
    }

    // 2b. Biased UHUGEINT (TENZZA_DTYPE_I128) upper/lower 64-bit slice (supports CSE-hoisted
    //     DuckDB md5_number_lower / md5_number_upper macro on an already-computed UHUGEINT).
    if (mode == TENZZA_STR_DYN_MD5_NUMBER && inputs[0].dtype == TENZZA_DTYPE_I128 &&
        (sep_len == 1u || sep_len == 2u)) {
        const TenzzaColumnView &in0 = inputs[0];
        uint64_t nrows = in0.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        ResetOutView(dst_out, TENZZA_DTYPE_U64);
        if (nrows == 0ULL || in0.row_count == 0ULL) return TENZZA_STRING_OK;
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * sizeof(uint64_t)) ||
            !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        ExtractUhugeintHalf64Kernel<<<GridBlocksFor(nrows), kBlockThreads, 0, stream>>>(
            static_cast<const TenzzaI128 *>(in0.d_data), in0.d_valid_bits, in0.row_count, d_fb,
            nrows, sep_len == 1u, b_data.As<uint64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    // 3. String/Blob input ops: SHA256, MD5_NUMBER, HEX/UNHEX/BASE64/FROM_BASE64/URL/DECODE
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
    std::shared_ptr<GpuVarcharDictCol> vdict;
    ExtStrInputDev src{};
    const int32_t s_rc = ResolveStringInput(inputs[0], src, pinned, &vnative, &vdict);
    if (s_rc != TENZZA_STRING_OK) return s_rc;
    uint64_t nrows = src.row_count;
    if (has_fv && fr > nrows) nrows = fr;
    if (src.row_count == 0ULL || nrows == 0ULL) {
        ResetOutView(dst_out, (mode == TENZZA_STR_DYN_MD5_NUMBER)
                                  ? ((sep_len == 0u) ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_U64)
                                  : TENZZA_DTYPE_VARCHAR);
        return TENZZA_STRING_OK;
    }
    const uint32_t grid = GridBlocksFor(nrows);

    if (mode == TENZZA_STR_DYN_MD5_NUMBER) {
        const int32_t out_dt = (sep_len == 0u) ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_U64;
        ResetOutView(dst_out, out_dt);
        uint32_t dict_err = 0u;
        const int32_t drc_dict =
            (sep_len == 0u)
                ? TryEvalUnaryFixedOpOnVNativeDict<TenzzaI128>(
                      src, vnative, vdict, d_fb, nrows, Md5NumDictI128Op{}, dict_err, dst_out,
                      device_id)
                : TryEvalUnaryFixedOpOnVNativeDict<uint64_t>(
                      src, vnative, vdict, d_fb, nrows, Md5NumDictU64Op{sep_len}, dict_err,
                      dst_out, device_id);
        if (drc_dict != kDictPushdownFallback) return drc_dict;
        const size_t esz = (sep_len == 0u) ? sizeof(TenzzaI128) : sizeof(uint64_t);
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * esz) || !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        Md5NumberKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, sep_len, d_fb, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    // String output ops (SHA256 + encodings)
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    if (mode == TENZZA_STR_DYN_SHA256 && src.row_count == nrows) {
        const size_t scan_count_d = static_cast<size_t>(nrows);
        size_t temp_bytes_d = 0u;
        if (!HipFail(tenzza::runtime::prim::InclusiveSum(
                nullptr, temp_bytes_d, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), scan_count_d, nullptr))) {
            const size_t need_d = AlignUp(sizeof(DynStringMeasureMeta)) +
                                  AlignUp(temp_bytes_d == 0u ? kScratchAlign : temp_bytes_d);
            DefaultStreamFence fence_d;
            auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_d),
                                                                         need_d, device_id);
            if (sc_d && sc_d.Ensure(need_d, kScratchAlign, device_id) &&
                fence_d.Wait(sc_d.stream())) {
                hipStream_t st_d = sc_d.stream();
                DictPushdownHost dph(device_id);
                ScopedDeviceBuf b_offs_d(device_id), b_lens_d(device_id), b_valid_d(device_id),
                    b_data_d(device_id), b_dig(device_id);
                StreamSyncGuard guard_d(st_d);
                if (PrepareDictPushdownHost(src, vnative, vdict, nrows, false, device_id, st_d, dph,
                                            true)) {
                    const uint32_t n_ent = dph.dev.total_entries;
                    const uint32_t max_chunk_ent = std::max<uint32_t>(
                        4u << 20u,
                        static_cast<uint32_t>(MaxDictMaterializeBytes(device_id) / 32ULL));
                    const uint32_t chunk_cap = std::min<uint32_t>(n_ent, max_chunk_ent);
                    BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                    auto *d_meta_d = ba_d.Alloc<DynStringMeasureMeta>(1u);
                    void *d_temp_d = ba_d.AllocBytes(temp_bytes_d == 0u ? kScratchAlign : temp_bytes_d);
                    if (d_meta_d && d_temp_d &&
                        b_offs_d.Alloc((nrows + 1ULL) * sizeof(uint32_t)) &&
                        b_lens_d.Alloc(nrows * sizeof(uint32_t)) &&
                        b_valid_d.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
                        guard_d.dirty = true;
                        if (HipFail(hipMemsetAsync(d_meta_d, 0, sizeof(*d_meta_d), st_d))) {
                            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                        }
                        DictSha256MeasureKernel<<<grid, kBlockThreads, 0, st_d>>>(
                            dph.dev, d_fb, nrows, b_lens_d.As<uint32_t>(), b_offs_d.As<uint32_t>(),
                            b_valid_d.As<uint64_t>(), d_meta_d->flags, &d_meta_d->total_bytes);
                        auto *hm_d = reinterpret_cast<DynStringMeasureMeta *>(sc_d.h_meta());
                        if (!FinishDynStringMeasure(st_d, d_temp_d, temp_bytes_d,
                                                    b_lens_d.As<uint32_t>(),
                                                    b_offs_d.As<uint32_t>(), scan_count_d, d_meta_d,
                                                    hm_d)) {
                            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                        }
                        guard_d.dirty = false;
                        if (hm_d->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                        const uint64_t total_b = static_cast<uint64_t>(hm_d->total_bytes);
                        if (total_b > 0ULL) {
                            if (!b_data_d.Alloc(total_b) ||
                                !b_dig.Alloc(static_cast<uint64_t>(chunk_cap) * 8ULL *
                                             sizeof(uint32_t))) {
                                return TENZZA_STRING_ERR_DEVICE_ALLOC;
                            }
                            for (uint32_t e_lo = 0u; e_lo < n_ent; e_lo += chunk_cap) {
                                const uint32_t e_cnt =
                                    std::min<uint32_t>(chunk_cap, n_ent - e_lo);
                                guard_d.dirty = true;
                                DictSha256EvalChunkKernel<<<GridBlocksFor(e_cnt), kBlockThreads, 0,
                                                            st_d>>>(
                                    dph.dev, e_lo, e_cnt, b_dig.As<uint32_t>());
                                DictSha256BroadcastChunkKernel<<<grid, kBlockThreads, 0, st_d>>>(
                                    dph.dev, e_lo, e_lo + e_cnt, b_dig.As<uint32_t>(),
                                    b_offs_d.As<uint32_t>(), b_lens_d.As<uint32_t>(), nrows,
                                    b_data_d.As<uint8_t>());
                                if (HipFail(hipGetLastError()) ||
                                    HipFail(hipStreamSynchronize(st_d))) {
                                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                                }
                                guard_d.dirty = false;
                            }
                        }
                        dst_out->d_data = b_data_d.Release();
                        dst_out->d_offs = b_offs_d.As<uint32_t>(); b_offs_d.Release();
                        dst_out->d_lens = b_lens_d.As<uint32_t>(); b_lens_d.Release();
                        if (hm_d->flags[0] != 0u) {
                            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid_d.Release());
                            dst_out->has_nulls = 1u;
                        }
                        dst_out->row_count = nrows;
                        dst_out->byte_count = total_b;
                        return TENZZA_STRING_OK;
                    }
                }
            }
        }
    }
    const size_t scan_count = static_cast<size_t>(nrows);
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    ScopedDeviceBuf b_offs(device_id), b_lens(device_id), b_valid(device_id), b_data(device_id);
    if (!b_offs.Alloc((nrows + 1ULL) * sizeof(uint32_t)) ||
        !b_lens.Alloc(nrows * sizeof(uint32_t)) ||
        !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
                        AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (!d_meta || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const bool has_fsst = (src.kind == kInVNativeFsst);
    if (mode == TENZZA_STR_DYN_SHA256) {
        Sha256MeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else if (has_fsst) {
        StringEncodeMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src, mode, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else {
        StringEncodeMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src, mode, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kEncFlagInvalidUtf8Decode) != 0u) {
        dst_out->has_nulls = 6u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kEncFlagInvalidUtf8Url) != 0u) {
        dst_out->has_nulls = 5u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kDynFlagRangeErr) != 0u) {
        dst_out->has_nulls = 2u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (mode == TENZZA_STR_DYN_SHA256) {
            Sha256WriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
        } else if (has_fsst) {
            StringEncodeWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, mode, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
        } else {
            StringEncodeWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, mode, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = b_offs.As<uint32_t>(); b_offs.Release();
    dst_out->d_lens = b_lens.As<uint32_t>(); b_lens.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

} // namespace r7_hash_enc
} // namespace tenzza::string::ext
